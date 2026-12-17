import numpy as np


def integrated_autocorrelation_time(series: np.ndarray, c: float = 5.0) -> float:
    """Sokal's automatic windowing; `series` is (T,) or (T, chains) and the chains' autocorrelations are averaged."""
    x = np.atleast_2d(series.T).astype(float)  # (chains, T)
    x = x - x.mean(axis=1, keepdims=True)
    n = x.shape[1]
    f = np.fft.rfft(x, n=2 * n, axis=1)
    acf = np.fft.irfft(f * np.conj(f), axis=1)[:, :n].mean(axis=0)
    if acf[0] <= 0:
        return float("nan")
    rho = acf / acf[0]
    tau = 2 * np.cumsum(rho) - 1
    window = np.arange(n) < c * tau
    cut = np.argmin(window) if not window.all() else n - 1
    return float(max(tau[cut], 1.0))


def circular_free_energy(angles: np.ndarray, weights: np.ndarray | None, bins: int) -> tuple[np.ndarray, np.ndarray]:
    """2D free energy F = -ln p in units of kT on a (-pi, pi)^2 grid; angles has shape (n, 2)."""
    edges = np.linspace(-np.pi, np.pi, bins + 1)
    hist, _, _ = np.histogram2d(angles[:, 0], angles[:, 1], bins=[edges, edges], weights=weights)
    p = hist / hist.sum()
    with np.errstate(divide="ignore"):
        f = -np.log(p)
    return f - np.nanmin(f[np.isfinite(f)]), p


def jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    p, q = p.ravel() / p.sum(), q.ravel() / q.sum()
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])))

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


STATES = {
    # rectangular (phi, psi) regions in radians; coarse and fixed a priori, not tuned to any result
    "alpha_R": (-np.pi, 0.0, -1.75, 0.87),
    "beta_C7eq": (-np.pi, 0.0, 0.87, np.pi),
    "alpha_L": (0.0, np.pi, -np.pi, np.pi),
}


def state_masks(angles: np.ndarray) -> dict[str, np.ndarray]:
    phi, psi = angles[:, 0], angles[:, 1]
    masks = {}
    for name, (p0, p1, s0, s1) in STATES.items():
        masks[name] = (phi >= p0) & (phi < p1) & (psi >= s0) & (psi < s1)
    masks["beta_C7eq"] |= (phi >= -np.pi) & (phi < 0.0) & (psi >= -np.pi) & (psi < -1.75)
    return masks


def state_populations(angles: np.ndarray, weights: np.ndarray | None = None) -> dict[str, float]:
    w = np.ones(len(angles)) if weights is None else weights
    return {k: float(w[m].sum() / w.sum()) for k, m in state_masks(angles).items()}


def bootstrap_populations(angles, weights, n_boot: int, rng) -> dict[str, tuple[float, float]]:
    n = len(angles)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(n, size=n)
        draws.append(state_populations(angles[idx], weights[idx] if weights is not None else None))
    return {k: (float(np.mean([d[k] for d in draws])), float(np.std([d[k] for d in draws]))) for k in STATES}
