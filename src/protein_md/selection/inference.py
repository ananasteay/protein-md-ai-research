"""Paired comparison across pools: bootstrap CIs, Holm adjustment and the TOST-style equivalence check."""
import numpy as np


def paired_bootstrap(diff: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean paired difference over pools, percentile 95% CI, and a two-sided bootstrap p-value
    p = 2 min(P*(d <= 0), P*(d >= 0)) with a +1 correction so that p is never exactly 0."""
    diff = np.asarray(diff, float)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(len(diff), size=(n_boot, len(diff)))].mean(1)
    p = 2 * min(((means <= 0).sum() + 1) / (n_boot + 1), ((means >= 0).sum() + 1) / (n_boot + 1))
    return {"mean": float(diff.mean()), "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "p": float(min(p, 1.0)), "n_pools": int(len(diff))}


def holm(p: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, monotone and capped at 1."""
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj.tolist()


def equivalent(ci95: list[float], margin: float) -> bool:
    """CI-inclusion equivalence: the 95% CI lies inside (-margin, +margin)."""
    return ci95[0] > -margin and ci95[1] < margin


def pools_for_half_width(sd: float, half_width: float, z: float = 1.96) -> int:
    """Pools needed so that the CI half-width of a paired mean difference with SD `sd` is at most `half_width`."""
    return int(np.ceil((z * sd / half_width) ** 2))
