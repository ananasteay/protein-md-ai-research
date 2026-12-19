import time
from dataclasses import dataclass

import mdtraj as md
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score


@dataclass
class Embedding:
    mean: np.ndarray
    scale: np.ndarray
    pca: PCA

    def transform(self, features: np.ndarray) -> np.ndarray:
        return self.pca.transform((features - self.mean) / self.scale)


def fit_embedding(development: np.ndarray, n_components: int, seed: int = 0) -> Embedding:
    """Standardisation and PCA are fitted on development frames only."""
    mean = development.mean(0)
    scale = development.std(0)
    scale[scale == 0] = 1.0
    pca = PCA(n_components=min(n_components, *development.shape), random_state=seed).fit((development - mean) / scale)
    return Embedding(mean, scale, pca)


def kmeans_representatives(embedded: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """K-means labels and, per cluster, the index of the real frame nearest to its centroid."""
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(embedded)
    reps = np.array([np.flatnonzero(km.labels_ == c)[np.argmin(
        np.linalg.norm(embedded[km.labels_ == c] - km.cluster_centers_[c], axis=1))] for c in range(k)])
    return km.labels_, reps


def random_representatives(n_frames: int, k: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(n_frames, size=k, replace=False)


def nearest_rmsd(evaluation: md.Trajectory, representatives: md.Trajectory, atom_indices: np.ndarray) -> np.ndarray:
    """Per evaluation frame, the RMSD (nm) to the closest representative structure."""
    best = np.full(evaluation.n_frames, np.inf)
    for r in range(representatives.n_frames):
        best = np.minimum(best, md.rmsd(evaluation, representatives, frame=r, atom_indices=atom_indices))
    return best


def coverage_rmsd(evaluation: md.Trajectory, representatives: md.Trajectory, atom_indices: np.ndarray) -> float:
    """Mean over evaluation frames of the RMSD (nm) to the closest representative structure."""
    return float(nearest_rmsd(evaluation, representatives, atom_indices).mean())


def stability(embedded: np.ndarray, k: int, seeds: list[int]) -> float:
    """Mean pairwise adjusted Rand index of K-means labelings over seeds (1 = identical partitions)."""
    labels = [KMeans(n_clusters=k, n_init=1, random_state=s).fit_predict(embedded) for s in seeds]
    pairs = [(i, j) for i in range(len(labels)) for j in range(i + 1, len(labels))]
    return float(np.mean([adjusted_rand_score(labels[i], labels[j]) for i, j in pairs]))


def compare_strategies(dev: md.Trajectory, test: md.Trajectory, features_dev: dict[str, np.ndarray],
                       atom_indices: np.ndarray, k: int, n_components: int, seed: int, n_random: int) -> dict:
    """Pick k real frames from `dev` with each feature set (and at random) and score them on held-out `test`
    frames by mean RMSD to the nearest representative; lower is better coverage."""
    results = {}
    for name, feats in features_dev.items():
        t0 = time.time()
        emb = fit_embedding(feats, n_components, seed)
        z = emb.transform(feats)
        _, reps = kmeans_representatives(z, k, seed)
        elapsed = time.time() - t0
        results[name] = {"representatives": reps.tolist(), "seconds": elapsed,
                         "coverage_rmsd_nm": coverage_rmsd(test, dev[reps], atom_indices),
                         "stability_ari": stability(z, k, list(range(seed, seed + 5))),
                         "explained_variance_ratio": emb.pca.explained_variance_ratio_.tolist()}
    random_cov = np.array([coverage_rmsd(test, dev[random_representatives(dev.n_frames, k, seed + 1000 + r)], atom_indices)
                           for r in range(n_random)])
    results["random"] = {"n_draws": n_random, "coverage_rmsd_nm_mean": float(random_cov.mean()),
                         "coverage_rmsd_nm_std": float(random_cov.std(ddof=1)),
                         "coverage_rmsd_nm_percentiles_5_50_95": np.percentile(random_cov, [5, 50, 95]).tolist()}
    for name in features_dev:
        results[name]["fraction_of_random_draws_with_lower_coverage_rmsd"] = float(
            (random_cov < results[name]["coverage_rmsd_nm"]).mean())
    return results
