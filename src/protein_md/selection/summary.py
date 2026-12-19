"""Aggregation of Stage A rows: flow seeds are averaged within a pool, the pool is the unit of analysis."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import inference

METRICS = ["crr_recall", "coverage_rmsd_mean_nm", "coverage_rmsd_p95_nm", "feature_coverage",
           "hit_alpha_R", "hit_beta_C7eq"]


def load_rows(path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = pd.DataFrame(json.loads((path / "rows.json").read_text()))
    return rows[rows.kind == "selection"].drop(columns="kind"), rows[rows.kind == "density"].drop(columns="kind")


def per_pool(sel: pd.DataFrame) -> pd.DataFrame:
    """One row per (pool, p, k, features, selector): the mean over flow seeds."""
    keys = ["pool", "alpha_l_fraction", "k", "features", "selector"]
    return sel.groupby(keys, as_index=False)[METRICS + ["seconds"]].mean()


def table(pp: pd.DataFrame, metric: str) -> pd.DataFrame:
    g = pp.groupby(["alpha_l_fraction", "selector"])[metric]
    out = g.agg(["mean", "std", "count"])
    out["sem"] = out["std"] / np.sqrt(out["count"])
    return out.reset_index()


def paired(pp: pd.DataFrame, metric: str, a: str, b: str, p: float, n_boot: int = 10000, seed: int = 0) -> dict:
    sub = pp[pp.alpha_l_fraction == p].pivot(index="pool", columns="selector", values=metric)
    return inference.paired_bootstrap((sub[a] - sub[b]).to_numpy(), n_boot, seed)


def contrasts(pp: pd.DataFrame, metric: str, pairs: list[list[str]], p: float, n_boot: int = 10000) -> list[dict]:
    res = [{"a": a, "b": b, "alpha_l_fraction": p, **paired(pp, metric, a, b, p, n_boot)} for a, b in pairs]
    for r, adj in zip(res, inference.holm([r["p"] for r in res])):
        r["p_holm"] = adj
    return res


def floor_ceiling(pp: pd.DataFrame, metric: str = "crr_recall", tol: float = 0.05) -> dict:
    """Per p: selectors at the floor (mean <= tol) or ceiling (mean >= 1 - tol). A metric where every selector sits
    at one end cannot rank them, which is the pre-registered reason to move the primary p."""
    out = {}
    for p, g in pp.groupby("alpha_l_fraction"):
        m = g.groupby("selector")[metric].mean()
        out[float(p)] = {"floor": sorted(m[m <= tol].index), "ceiling": sorted(m[m >= 1 - tol].index),
                         "all_at_extreme": bool(((m <= tol) | (m >= 1 - tol)).all())}
    return out
