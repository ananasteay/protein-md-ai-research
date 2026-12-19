"""Confirmatory Stage A: the cell grid, the runner and the pre-specified analysis.

The runner refuses to start unless the protocol file says status = "frozen", and it reads the dev trajectory only;
the test trajectory belongs to a separate `final` step that is not implemented here. The analysis is a pure function of
the rows so it can be validated on synthetic data before any real confirmatory row exists."""
import json
import multiprocessing
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as root_config
from ..provenance import git_state, hardware, sha256, utc_now, write_json
from . import config as sel_config
from . import design, freeze, inference, pool, summary

PROTOCOL_PATH = sel_config.DEFAULT_PROTOCOL

SCOPE = {
    "conditional_on": "all inference is conditional on the fixed reference trajectories: every pool is a Monte-Carlo draw of "
                      "real frames from the same training trajectories, and their alpha_L material is the few visits listed "
                      "under provenance",
    "unit_of_analysis": "pool draw; pools are not independent molecular simulations and add no independent alpha_L events",
    "interval_meaning": "95% bootstrap intervals measure Monte-Carlo variation over pool draws from these trajectories, "
                        "not variation over trajectories, molecules or simulations",
    "allowed_wording": "on pools built from these trajectories, selector a recovered alpha_L more (or less, or equally often) than b",
    "not_allowed": ["new simulations", "other molecules or alpha_L pathways", "populations or equilibrium", "binding or docking performance",
                    "acceleration of sampling", "an independent replication of the pilot"],
    "pool_ci_coverage_if_between_trajectory_sd_tau_exists": "2 Phi(1.96 se / sqrt(tau^2 + se^2)) - 1, falling as pools are added",
}


def cells(protocol: dict) -> list[dict]:
    """Primary cell first, then the descriptive grid (features.full x alpha_l_fractions_full), all at every k_full."""
    conf, prim = protocol["confirmatory"], protocol["confirmatory"]["primary"]
    out = [{"features": prim["features"], "alpha_l_fraction": prim["alpha_l_fraction"], "n_pools": prim["n_pools"],
            "role": "primary"}]
    for feat in protocol["features"]["full"]:
        for p in protocol["pool"]["alpha_l_fractions_full"]:
            if (feat, p) != (prim["features"], prim["alpha_l_fraction"]):
                out.append({"features": feat, "alpha_l_fraction": p, "n_pools": conf["secondary_n_pools"],
                            "role": "secondary"})
    return out


def cell_jobs(protocol: dict, cell: dict, selector_names: list[str]) -> list[tuple]:
    conf = protocol["confirmatory"]
    return [(i, cell["alpha_l_fraction"], protocol["pool"]["k_full"], cell["features"], conf["flow_seeds"],
             conf["seed_base"] + i, selector_names) for i in range(cell["n_pools"])]


def estimate_hours(protocol: dict, seconds_per_job: float, workers: int) -> float:
    """Wall-clock estimate from a measured per-(pool, p, features) job time; every job covers all k."""
    return sum(c["n_pools"] for c in cells(protocol)) * seconds_per_job / workers / 3600.0


def _cell_file(out: Path, cell: dict) -> Path:
    return out / f"rows_{cell['features']}_p{cell['alpha_l_fraction']}.json"


def run(protocol: dict, workers: int = 2, out: Path | None = None, freeze_path: Path = freeze.FREEZE_PATH,
        protocol_path: Path = PROTOCOL_PATH) -> Path:
    if protocol["status"] != "frozen":
        raise PermissionError("the confirmatory run starts only from a protocol with status = 'frozen'")
    record = freeze.load(freeze_path)
    drift = freeze.mismatches(record, protocol, protocol_path)
    if drift:
        raise PermissionError(f"files changed since the freeze record was written: {drift}")
    from . import selectors, study  # these import OpenMM and torch

    ctx = study.prepare(protocol)
    names = list(selectors.SELECTORS) + list(selectors.SECONDARY)
    out = out or root_config.path(protocol["output_dir"]) / "confirmatory"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    # spawn, not fork: forking after torch has started its thread pool can deadlock (Linux); macOS already spawns
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"), initializer=study._init,
                             initargs=(ctx,)) as ex:
        for cell in cells(protocol):
            target = _cell_file(out, cell)
            if target.exists():  # resume: a finished cell is never recomputed
                continue
            rows = [r for part in ex.map(study.run_pool, cell_jobs(protocol, cell, names), chunksize=1) for r in part]
            target.write_text(json.dumps(rows))
    conf = protocol["confirmatory"]
    runs = pool.alpha_l_runs({i: ctx["trajs"][i] for i in ctx["train"]})
    post = freeze.mismatches(record, protocol, protocol_path)
    write_json(out / "manifest.json", {
        "stage": "A-confirmatory", "finished": utc_now(), "wall_seconds_last_invocation": round(time.time() - started, 1),
        "protocol_sha256": sha256(protocol_path), "freeze_record_sha256": sha256(freeze_path), "post_run_mismatches": post,
        "git": git_state(root_config.ROOT), "hardware": hardware(),
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "thinning_stride_frames": ctx["stride"], "test_trajectory_read": False, "cells": cells(protocol),
        "seed_set": [conf["seed_base"], conf["seed_base"] + conf["primary"]["n_pools"] - 1],
        "rows_sha256": {f.name: sha256(f) for f in sorted(out.glob("rows_*.json"))},
        "alpha_l_source": {"visits": runs, "thinning_stride_frames": ctx["stride"],
                           "independent_frame_equivalents": round(sum(r["length_frames"] for r in runs) / ctx["stride"], 1)}})
    if post:
        raise RuntimeError(f"files changed during the run: {post}")
    return out


def load_per_pool(out: Path) -> pd.DataFrame:
    parts = []
    for f in sorted(out.glob("rows_*.json")):
        rows = pd.DataFrame(json.loads(f.read_text()))
        parts.append(summary.per_pool(rows[rows.kind == "selection"].drop(columns="kind")))
    return pd.concat(parts, ignore_index=True)


def _cell(pp: pd.DataFrame, feat: str, p: float, k: int) -> pd.DataFrame:
    sub = pp[(pp.features == feat) & (pp.alpha_l_fraction == p) & (pp.k == k)]
    return sub.pivot(index="pool", columns="selector", values="crr_recall")


def family(wide: pd.DataFrame, pairs: list[list[str]], margin: float, sens: list[float], n_boot: int,
           alpha: float, seed: int = 0) -> list[dict]:
    """Paired contrasts on one cell with Holm adjustment over the whole family; per-contrast verdicts."""
    rows = []
    for a, b in pairs:
        d = (wide[a] - wide[b]).to_numpy()
        r = {"a": a, "b": b, "sd": float(d.std(ddof=1)), **inference.paired_bootstrap(d, n_boot, seed)}
        r["ci_half_width"] = (r["ci95"][1] - r["ci95"][0]) / 2
        rows.append(r)
    for r, adj in zip(rows, inference.holm([r["p"] for r in rows])):
        r["p_holm"] = adj
        sig = adj < alpha
        r["verdict"] = ("flow higher" if r["mean"] > 0 else "flow lower") if sig else "no difference detected"
        r["inside_margin"] = inference.equivalent(r["ci95"], margin)
        r["inside_sensitivity_margins"] = {str(m): inference.equivalent(r["ci95"], m) for m in sens}
    return rows


def positive_criterion(results: dict, protocol: dict) -> dict:
    """Stage A positive result, fixed in advance: at the primary k and at least one consistency k, flow-guided beats
    GMM and farthest-point (Holm-adjusted p < alpha in that cell's family, flow higher); and at the primary k it is
    non-inferior to PCA + K-means (lower 95% CI limit of the difference above -margin)."""
    stats, prim = protocol["statistics"], protocol["confirmatory"]["primary"]

    def beats(rows):
        by = {r["b"]: r for r in rows}
        return all(by[b]["verdict"] == "flow higher" for b in ("gmm", "farthest_point"))

    by_k = {int(k): beats(v["contrasts"]) for k, v in results["primary_cell"].items()}
    pk = prim["k"]
    ni_b = stats["non_inferiority_pair"][1]
    ni = {r["b"]: r for r in results["primary_cell"][str(pk)]["contrasts"]}[ni_b]
    non_inferior = ni["ci95"][0] > -stats["equivalence_margin"]
    others = [k for k in by_k if k != pk]
    return {"beats_gmm_and_farthest_point_by_k": by_k, "non_inferior_to_pca_at_primary_k": bool(non_inferior),
            "positive": bool(by_k[pk] and any(by_k[k] for k in others) and non_inferior)}


def equivalence_block(eq: dict, recall: dict, margin: float, b: str) -> dict:
    """Equivalence reading of flow-guided against `b`, plus descriptive quantities that do not depend on the margin."""
    lo, hi = eq["ci95"]
    ref = recall[b]
    out = {
        "ci95": eq["ci95"], "mean": eq["mean"], "margin": margin, "equivalent": bool(eq["inside_margin"]),
        "difference_detected": eq["verdict"] != "no difference detected",
        "not_higher_than_margin": bool(hi < margin), "not_lower_than_margin": bool(lo > -margin),
        "reading": ("practically equivalent" if eq["inside_margin"] else
                    "flow lower" if hi < -margin else "flow higher" if lo > margin else "inconclusive"),
        "smallest_margin_declaring_equivalence": float(max(abs(lo), abs(hi))),
        "reference_recall": ref, "flow_recall": recall["flow_guided"],
        "lower_margin_exceeds_reference_recall": bool(ref <= margin)}
    if ref > 0:
        out["flow_recall_at_upper_limit_over_reference_recall"] = float((ref + hi) / ref)
    return out


def analyze(pp: pd.DataFrame, protocol: dict, n_boot: int | None = None, provenance: dict | None = None) -> dict:
    stats, conf = protocol["statistics"], protocol["confirmatory"]
    prim = conf["primary"]
    n_boot = n_boot or stats["n_boot"]
    margin, sens, alpha = stats["equivalence_margin"], stats["sensitivity_margins"], stats["alpha"]
    pairs = stats["contrasts"]
    seed = stats["bootstrap_seed"]
    res: dict = {"protocol_status": protocol["status"], "margin": margin, "bootstrap_seed": seed, "n_boot": n_boot,
                 "inference_scope": SCOPE, "provenance": provenance or {}, "primary_cell": {}, "secondary_cells": []}
    for k in [prim["k"], *conf["consistency_k"]]:
        wide = _cell(pp, prim["features"], prim["alpha_l_fraction"], k)
        fam = family(wide, pairs, margin, sens, n_boot, alpha, seed)
        res["primary_cell"][str(k)] = {"n_pools": int(len(wide)), "contrasts": fam,
                                       "recall": wide.mean().round(4).to_dict()}
    eq_b = stats["equivalence_pair"][1]
    eq = {r["b"]: r for r in res["primary_cell"][str(prim["k"])]["contrasts"]}[eq_b]
    res["equivalence_flow_vs_" + eq_b] = equivalence_block(eq, res["primary_cell"][str(prim["k"])]["recall"], margin, eq_b)
    res["positive_criterion"] = positive_criterion(res, protocol)
    sd = max(r["sd"] for r in res["primary_cell"][str(prim["k"])]["contrasts"] if r["b"] == eq_b)
    n = res["primary_cell"][str(prim["k"])]["n_pools"]
    res["design_check"] = {"observed_sd_flow_vs_" + eq_b: sd, "n_pools": n, "ci_half_width": design.half_width(sd, n),
                           "equivalence_power_at_observed_sd": design.equivalence_power(sd, n, margin)}
    for (feat, p), g in pp.groupby(["features", "alpha_l_fraction"]):
        if (feat, p) == (prim["features"], prim["alpha_l_fraction"]):
            continue
        for k in sorted(g.k.unique()):
            wide = _cell(pp, feat, p, int(k))
            res["secondary_cells"].append({
                "features": feat, "alpha_l_fraction": float(p), "k": int(k), "n_pools": int(len(wide)),
                "recall": wide.mean().round(4).to_dict(),
                "descriptive_contrasts": [{"a": a, "b": b, **inference.paired_bootstrap((wide[a] - wide[b]).to_numpy(), n_boot, seed)}
                                          for a, b in pairs], "status": "descriptive, not adjusted, no claims"})
    return res
