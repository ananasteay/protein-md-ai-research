"""Pilot-extension report: per-selector tables for each (features, p), paired contrasts, precision at candidate pool
counts and the equivalence margin check. Reads rows written by `selection.cli pilot`; never reads the test split."""
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import design, inference, summary

PLANNED_CONTRASTS = [["flow_guided", "pca_kmeans"], ["flow_guided", "gmm"], ["flow_guided", "farthest_point"]]
EXPLORATORY_CONTRASTS = [["flow_guided", "random"], ["flow_guided", "kde_inverse"], ["flow_guided", "flow_kcenter"],
                         ["gmm", "random"], ["pca_kmeans", "random"]]


def random_recall(size: int, n_alpha_l: int, k: int) -> float:
    """P(a uniformly random k-subset of the pool contains at least one alpha_L frame) (hypergeometric)."""
    return 1.0 - math.comb(size - n_alpha_l, k) / math.comb(size, k)


def combine(dirs: list[Path]) -> pd.DataFrame:
    parts = []
    for d in dirs:
        sel, _ = summary.load_rows(d)
        parts.append(summary.per_pool(sel))
    pp = pd.concat(parts, ignore_index=True)
    key = ["pool", "alpha_l_fraction", "k", "features", "selector"]
    if pp.duplicated(key).any():
        raise ValueError("the same (pool, p, k, features, selector) appears in more than one run directory")
    return pp


def selector_table(pp: pd.DataFrame, metric: str = "crr_recall") -> pd.DataFrame:
    g = pp.groupby(["features", "alpha_l_fraction", "selector"])[metric]
    t = g.agg(["mean", "std", "count"])
    t["sem"] = t["std"] / np.sqrt(t["count"])
    return t.reset_index()


def contrast_rows(pp: pd.DataFrame, features: str, p: float, pairs: list[list[str]], metric: str, n_boot: int,
                  margin: float | None = None) -> list[dict]:
    sub = pp[(pp.features == features) & (pp.alpha_l_fraction == p)]
    wide = sub.pivot(index="pool", columns="selector", values=metric)
    rows = []
    for a, b in pairs:
        d = (wide[a] - wide[b]).to_numpy()
        r = {"a": a, "b": b, "features": features, "alpha_l_fraction": p, "metric": metric, "sd": float(d.std(ddof=1)),
             **inference.paired_bootstrap(d, n_boot)}
        if margin is not None:
            r["equivalent"] = inference.equivalent(r["ci95"], margin)
        rows.append(r)
    return rows


def feature_effect(pp: pd.DataFrame, p: float, metric: str, n_boot: int) -> list[dict]:
    """Paired (same pool, same seed) F-dist minus F-tor, per selector."""
    sub = pp[pp.alpha_l_fraction == p]
    rows = []
    for sel, g in sub.groupby("selector"):
        wide = g.pivot(index="pool", columns="features", values=metric)
        if {"F-dist", "F-tor"} <= set(wide.columns):
            rows.append({"selector": sel, "alpha_l_fraction": p, "metric": metric,
                         **inference.paired_bootstrap((wide["F-dist"] - wide["F-tor"]).to_numpy(), n_boot)})
    return rows


def with_holm(rows: list[dict]) -> list[dict]:
    for r, adj in zip(rows, inference.holm([r["p"] for r in rows])):
        r["p_holm"] = adj
    return rows


def precision_summary(sd_values: dict[str, float], margin: float, n_values: list[int]) -> dict:
    return {name: {"sd": sd, "required_pools_80pct_equivalence": design.pools_for_equivalence(sd, margin),
                   "table": design.precision_table(sd, margin, n_values)} for name, sd in sd_values.items()}


def report(dirs: list[Path], out: Path, margin: float, n_boot: int = 10000, pool_size: int = 500, k: int = 5) -> dict:
    pp = combine(dirs)
    out.mkdir(parents=True, exist_ok=True)
    result = {"margin": margin, "n_pools": int(pp.pool.nunique()),
              "random_expected_recall": {str(p): random_recall(pool_size, int(round(p * pool_size)), k)
                                         for p in sorted(pp.alpha_l_fraction.unique())},
              "tables": {}, "contrasts": {}, "floor_ceiling": {}}
    for m in ("crr_recall", "coverage_rmsd_mean_nm", "feature_coverage"):
        result["tables"][m] = selector_table(pp, m).to_dict("records")
    for (feat, p), g in pp.groupby(["features", "alpha_l_fraction"]):
        key = f"{feat}|{p}"
        planned = with_holm(contrast_rows(pp, feat, p, PLANNED_CONTRASTS, "crr_recall", n_boot, margin))
        explor = contrast_rows(pp, feat, p, EXPLORATORY_CONTRASTS, "crr_recall", n_boot, margin)
        result["contrasts"][key] = {"planned": planned, "exploratory": explor}
        result["floor_ceiling"][key] = summary.floor_ceiling(g)[float(p)]
    result["feature_effect"] = {str(p): feature_effect(pp, p, "crr_recall", n_boot) for p in sorted(pp.alpha_l_fraction.unique())}
    (out / "report.json").write_text(json.dumps(result, indent=1))
    return result
