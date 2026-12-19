"""Ensemble score fusion and the scaffold-cluster bootstrap for retrospective screening."""
import numpy as np

from .metrics import average_ranks


def reciprocal_rank_fusion(scores: np.ndarray, constant: float = 60.0) -> np.ndarray:
    """scores: (n_ligands, n_receptors), higher = more likely active, NaN = failed dock.
    Each receptor ranks all ligands (rank 1 = best, ties averaged); a ligand's fused score is
    sum_r 1 / (constant + rank_r). A failed dock contributes nothing, i.e. it is ranked last for that receptor."""
    fused = np.zeros(len(scores))
    for r in range(scores.shape[1]):
        col = scores[:, r]
        ok = ~np.isnan(col)
        rank = np.full(len(col), np.inf)
        rank[ok] = average_ranks(-col[ok])
        fused += 1.0 / (constant + rank)
    return fused


def min_score_fusion(scores: np.ndarray) -> np.ndarray:
    """Best score over receptors (higher = better); NaNs ignored. Raises if a ligand failed on every receptor."""
    if np.isnan(scores).all(1).any():
        raise ValueError("a ligand has no valid score for any receptor")
    return np.nanmax(scores, axis=1)


def cluster_bootstrap(labels: np.ndarray, scores: dict[str, np.ndarray], clusters: np.ndarray, metric,
                      n_boot: int, seed: int, baseline: str) -> dict:
    """Resample scaffold clusters with replacement (all ligands of a drawn cluster enter together), so analogues
    stay together and the CI reflects the number of chemotypes rather than the number of ligands.
    Returns, per arm, the metric with its 95% CI and, for every non-baseline arm, the paired difference to `baseline`
    on the same resamples."""
    labels = np.asarray(labels, bool)
    clusters = np.asarray(clusters)
    ids = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in ids}
    rng = np.random.default_rng(seed)
    values = {a: [] for a in scores}
    while len(values[baseline]) < n_boot:
        idx = np.concatenate([members[c] for c in rng.choice(ids, size=len(ids), replace=True)])
        if labels[idx].all() or not labels[idx].any():
            continue
        for a, s in scores.items():
            values[a].append(metric(labels[idx], s[idx]))
    out = {}
    base = np.array(values[baseline])
    for a, v in values.items():
        v = np.array(v)
        entry = {"point": float(metric(labels, scores[a])), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        if a != baseline:
            d = v - base
            entry["diff_vs_baseline"] = {"mean": float(d.mean()), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}
        out[a] = entry
    return out
