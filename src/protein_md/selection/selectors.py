"""Six selectors, each returning k distinct indices of real pool frames. All operate on standardised features
`z` of shape (n, d); the flow-guided selector additionally trains a RealNVP on `z`."""
import hashlib
import json
from collections import OrderedDict
from typing import Callable

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KernelDensity



_FLOWS: OrderedDict = OrderedDict()
_FLOW_CACHE_SIZE = 8


def trained_flow(z: np.ndarray, seed: int, flow_cfg: dict | None):
    """Feature flow for (z, seed, config), trained at most once per process while it stays in a small LRU cache.
    Training is a deterministic function of exactly these inputs, so a cache hit returns what a fresh fit would;
    the flow-guided selector, the latent k-center variant, every k and the held-out NLL therefore share one fit."""
    from .density import FeatureFlow  # torch is not installed in md-research; only the flow selectors need it

    key = (hashlib.sha256(np.ascontiguousarray(z, dtype=np.float64).tobytes()).hexdigest(), int(seed),
           json.dumps(flow_cfg or {}, sort_keys=True))
    if key in _FLOWS:
        _FLOWS.move_to_end(key)
    else:
        _FLOWS[key] = FeatureFlow.train(z, seed, **(flow_cfg or {}))
        while len(_FLOWS) > _FLOW_CACHE_SIZE:
            _FLOWS.popitem(last=False)
    return _FLOWS[key]


def _flow_latent(z: np.ndarray, seed: int, flow_cfg: dict | None) -> np.ndarray:
    return trained_flow(z, seed, flow_cfg).latent(z)


def nearest(z: np.ndarray, points: np.ndarray, exclude: set[int] | None = None) -> np.ndarray:
    """Index of the pool frame nearest to each point, without repeats."""
    taken = set(exclude or ())
    out = []
    for p in points:
        d = np.linalg.norm(z - p, axis=1)
        for j in np.argsort(d):
            if int(j) not in taken:
                taken.add(int(j)); out.append(int(j)); break
    return np.array(out)


def fill_farthest(z: np.ndarray, chosen: list[int], k: int) -> list[int]:
    """Greedy k-center completion: add the frame farthest from the chosen set until k frames are chosen."""
    chosen = list(chosen)
    d = np.full(len(z), np.inf) if not chosen else np.min(np.linalg.norm(z[:, None] - z[chosen][None], axis=-1), axis=1)
    while len(chosen) < k:
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, np.linalg.norm(z - z[j], axis=1))
    return chosen


def random_select(z, k, seed):
    return np.random.default_rng(seed).choice(len(z), k, replace=False)


def pca_kmeans(z, k, seed, n_components: int = 5):
    e = PCA(min(n_components, z.shape[1]), random_state=seed).fit_transform(z)
    km = KMeans(k, n_init=10, random_state=seed).fit(e)
    return nearest(e, km.cluster_centers_)


def farthest_point(z, k, seed):
    """Greedy k-center from the frame closest to the pool mean (deterministic given the pool)."""
    return np.array(fill_farthest(z, [int(np.argmin(np.linalg.norm(z - z.mean(0), axis=1)))], k))


def gmm_select(z, k, seed, max_components: int = 10):
    """Number of components by BIC; the frame nearest to each component mean, components in decreasing weight;
    completed by k-center if BIC picks fewer than k components. Density-following by construction."""
    models = [GaussianMixture(n, covariance_type="full", reg_covar=1e-4, random_state=seed).fit(z)
              for n in range(1, min(max_components, len(z) // 10) + 1)]
    g = min(models, key=lambda m: m.bic(z))
    order = np.argsort(-g.weights_)[:k]
    picked = list(nearest(z, g.means_[order]))
    return np.array(fill_farthest(z, picked, k))


def kde_inverse(z, k, seed):
    """Inverse-density weighted K-means: Gaussian KDE (Scott bandwidth) gives p(z_i); weights 1/p flatten the
    density before clustering, so sparse regions attract centroids."""
    n, d = z.shape
    log_p = KernelDensity(bandwidth=n ** (-1.0 / (d + 4))).fit(z).score_samples(z)
    w = np.exp(-(log_p - log_p.min()))
    km = KMeans(k, n_init=10, random_state=seed).fit(z, sample_weight=w / w.sum())
    return nearest(z, km.cluster_centers_)


def kmeanspp_latent(u: np.ndarray, k: int, rng: np.random.Generator) -> list[int]:
    """k-means++ seeding: first point uniform, then proportional to squared distance to the chosen set."""
    chosen = [int(rng.integers(len(u)))]
    d2 = np.linalg.norm(u - u[chosen[0]], axis=1) ** 2
    while len(chosen) < k:
        j = int(rng.choice(len(u), p=d2 / d2.sum()))
        chosen.append(j)
        d2 = np.minimum(d2, np.linalg.norm(u - u[j], axis=1) ** 2)
    return chosen


def flow_guided(z, k, seed, flow_cfg: dict | None = None):
    """k-means++ seeding in the flow's latent space, snapped to the nearest pool frame. Trained on the pool only."""
    u = _flow_latent(z, seed, flow_cfg)
    return np.array(kmeanspp_latent(u, k, np.random.default_rng(seed)))


def flow_kcenter(z, k, seed, flow_cfg: dict | None = None):
    """Secondary variant: greedy k-center in the latent space."""
    u = _flow_latent(z, seed, flow_cfg)
    return np.array(fill_farthest(u, [int(np.argmin(np.linalg.norm(u, axis=1)))], k))


SELECTORS: dict[str, Callable] = {"random": random_select, "pca_kmeans": pca_kmeans, "farthest_point": farthest_point,
                                  "gmm": gmm_select, "kde_inverse": kde_inverse, "flow_guided": flow_guided}
SECONDARY: dict[str, Callable] = {"flow_kcenter": flow_kcenter}
FLOW_BASED = {"flow_guided", "flow_kcenter"}
