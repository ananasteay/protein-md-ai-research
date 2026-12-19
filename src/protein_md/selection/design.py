"""Design-stage arithmetic for the confirmatory run: precision of a paired pool-level mean difference, and the
equivalence margin and pool count that follow from pilot variability. Normal approximation on pool-level paired
differences; pools are treated as independent, which the alpha_L construction only approximates (deviation D1)."""
import math

import numpy as np

Z_CI = 1.959964  # two-sided 95 percent


def _phi(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def half_width(sd: float, n_pools: int) -> float:
    return Z_CI * sd / math.sqrt(n_pools)


def equivalence_power(sd: float, n_pools: int, margin: float, true_diff: float = 0.0) -> float:
    """P(95% CI of the mean paired difference lies inside +-margin) when the true difference is `true_diff`.
    The CI is mean +- z se with mean ~ N(true_diff, se); inclusion needs |mean| < margin - z se."""
    se = sd / math.sqrt(n_pools)
    bound = margin - Z_CI * se
    if bound <= 0:
        return 0.0
    return _phi((bound - true_diff) / se) - _phi((-bound - true_diff) / se)


def pools_for_equivalence(sd: float, margin: float, power: float = 0.8) -> int:
    """Smallest n with equivalence_power(sd, n, margin) >= power at zero true difference."""
    lo, hi = 2, 2
    while equivalence_power(sd, hi, margin) < power:
        hi *= 2
        if hi > 10**7:
            raise ValueError("margin unreachable at this SD")
    while lo < hi:
        mid = (lo + hi) // 2
        if equivalence_power(sd, mid, margin) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


def precision_table(sd: float, margin: float, n_values: list[int]) -> list[dict]:
    return [{"n_pools": n, "ci_half_width": half_width(sd, n), "equivalence_power": equivalence_power(sd, n, margin)}
            for n in n_values]


def binary_recall_sd_bound(p_a: float, p_b: float, rho: float = 0.0) -> float:
    """SD of a paired difference of two Bernoulli outcomes with marginal means p_a, p_b and correlation rho."""
    va, vb = p_a * (1 - p_a), p_b * (1 - p_b)
    return math.sqrt(max(va + vb - 2 * rho * math.sqrt(va * vb), 0.0))


def smallest_detectable_difference(sd: float, n_pools: int) -> float:
    """Mean difference whose 95% CI just excludes zero if observed exactly."""
    return half_width(sd, n_pools)
