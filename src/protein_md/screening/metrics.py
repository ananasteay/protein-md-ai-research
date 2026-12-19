import numpy as np


def average_ranks(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    sx = x[order]
    start = 0
    for i in range(1, len(x) + 1):
        if i == len(x) or sx[i] != sx[start]:
            ranks[order[start:i]] = 0.5 * (start + 1 + i)
            start = i
    return ranks


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Scores are 'higher = more likely active'. Mann-Whitney formulation."""
    labels = np.asarray(labels, bool)
    n_pos, n_neg = labels.sum(), (~labels).sum()
    if n_pos == 0 or n_neg == 0:
        raise ValueError("need both actives and decoys")
    r = average_ranks(np.asarray(scores, float))
    return float((r[labels].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    """Step-wise area under the precision-recall curve, evaluated at distinct score thresholds (tie-aware)."""
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, float)
    order = np.argsort(-scores, kind="mergesort")
    hits, sorted_scores = labels[order], scores[order]
    last_of_group = np.r_[np.diff(sorted_scores) != 0, True]
    tp = np.cumsum(hits)[last_of_group]
    n = (np.arange(1, len(hits) + 1))[last_of_group]
    precision, recall = tp / n, tp / labels.sum()
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def enrichment_factor(labels: np.ndarray, scores: np.ndarray, fraction: float) -> float:
    """Active rate in the top `fraction` of the ranked list divided by the overall active rate. Compounds tied at the
    cut-off contribute their expected share under random tie-breaking."""
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, float)
    n_top = max(1, int(np.ceil(fraction * len(labels))))
    cutoff = np.sort(scores)[::-1][n_top - 1]
    above = scores > cutoff
    tied = scores == cutoff
    expected_hits = labels[above].sum() + labels[tied].sum() * (n_top - above.sum()) / tied.sum()
    return float(expected_hits / n_top / labels.mean())


def paired_bootstrap(labels: np.ndarray, scores_a: np.ndarray, scores_b: np.ndarray, metric, n_boot: int,
                     seed: int) -> dict:
    """Difference metric(a) - metric(b) on resampled compounds, same resample for both methods."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, bool)
    diffs = []
    while len(diffs) < n_boot:
        idx = rng.integers(len(labels), size=len(labels))
        if labels[idx].all() or not labels[idx].any():
            continue
        diffs.append(metric(labels[idx], scores_a[idx]) - metric(labels[idx], scores_b[idx]))
    diffs = np.array(diffs)
    return {"mean": float(diffs.mean()), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}


def aggregate_docking_scores(scores: np.ndarray, rule: str = "best") -> np.ndarray:
    """Vina-style scores in kcal/mol (more negative is better) for (n_ligands, n_receptors), failed docks as NaN.
    Returns 'higher = more likely active' values, so the sign is flipped. The rule must be fixed before evaluation."""
    if rule == "best":
        agg = np.nanmin(scores, axis=1)
    elif rule == "mean":
        agg = np.nanmean(scores, axis=1)
    else:
        raise ValueError(f"unknown aggregation rule {rule!r}")
    return -agg
