"""Feature maps fixed before any selector is run. Both are fitted on the pool only."""
import math
from dataclasses import dataclass

import numpy as np

TWO_PI = 2 * math.pi
EPS = 1e-6


@dataclass
class Standardized:
    mean: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, x: np.ndarray) -> "Standardized":
        scale = x.std(0)
        scale[scale == 0] = 1.0
        return cls(x.mean(0), scale)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mean) / self.scale


def torsion_cuts(angles: np.ndarray, bins: int = 72) -> np.ndarray:
    """Periodic cut of each torsion in its lowest-density bin, so no basin is split by the branch cut."""
    edges = np.linspace(-math.pi, math.pi, bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cuts = []
    for col in angles.T:
        hist, _ = np.histogram(col, bins=edges)
        hist = np.convolve(np.r_[hist[-1], hist, hist[0]], np.ones(3) / 3, mode="valid")
        cuts.append(centers[int(np.argmin(hist))])
    return np.array(cuts)


def logit_torsions(angles: np.ndarray, cuts: np.ndarray) -> np.ndarray:
    """Angle -> (0, 1) after cutting at `cuts` -> logit. A density on the circle is degenerate in sin/cos;
    this gives an unconstrained, injective coordinate away from the cut."""
    s = np.clip(np.mod(angles - cuts, TWO_PI) / TWO_PI, EPS, 1 - EPS)
    return np.log(s) - np.log1p(-s)


@dataclass
class FeatureMap:
    name: str
    standardizer: Standardized
    cuts: np.ndarray | None
    heavy: np.ndarray | None

    def raw(self, frames: np.ndarray, angles: np.ndarray) -> np.ndarray:
        if self.name == "F-tor":
            return logit_torsions(angles, self.cuts)
        iu = np.triu_indices(len(self.heavy), 1)
        xyz = frames[:, self.heavy]
        d = np.linalg.norm(xyz[:, :, None] - xyz[:, None], axis=-1)
        return d[:, iu[0], iu[1]]

    def __call__(self, frames: np.ndarray, angles: np.ndarray) -> np.ndarray:
        return self.standardizer(self.raw(frames, angles))


def fit_feature_map(name: str, frames: np.ndarray, angles: np.ndarray, heavy: np.ndarray) -> FeatureMap:
    """F-tor: logit-mapped (phi, psi). F-dist: heavy-atom pairwise distances. Standardisation uses pool frames only."""
    if name not in ("F-tor", "F-dist"):
        raise ValueError(f"unknown feature set {name!r}")
    fm = FeatureMap(name, Standardized(np.zeros(1), np.ones(1)), torsion_cuts(angles) if name == "F-tor" else None,
                    heavy if name == "F-dist" else None)
    fm.standardizer = Standardized.fit(fm.raw(frames, angles))
    return fm
