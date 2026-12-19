"""Selection outcomes that do not use the flow: CRR recall, basin recall and structural coverage."""
import numpy as np

from ..generative.stats import state_masks


def kabsch_rmsd(frames: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """RMSD (same units as input) of each (n_atoms, 3) frame to `reference` after optimal rotation and translation.
    E_min = (|a|^2 + |b|^2 - 2 * sum(S)) / N with S the singular values of the covariance, the last one sign-corrected
    by det(U V^T) so reflections are excluded."""
    a = frames - frames.mean(1, keepdims=True)
    b = reference - reference.mean(0)
    u, s, vt = np.linalg.svd(np.einsum("nai,aj->nij", a, b))
    sign = np.sign(np.linalg.det(u) * np.linalg.det(vt))
    s[:, -1] *= sign
    msd = ((a**2).sum((1, 2)) + (b**2).sum() - 2 * s.sum(1)) / frames.shape[1]
    return np.sqrt(np.maximum(msd, 0.0))


def coverage(eval_frames: np.ndarray, selected: np.ndarray, heavy: np.ndarray) -> dict:
    """Heavy-atom RMSD (nm) from each held-out frame to its nearest selected structure: mean and 95th percentile."""
    d = np.min([kabsch_rmsd(eval_frames[:, heavy], s[heavy]) for s in selected], axis=0)
    return {"coverage_rmsd_mean_nm": float(d.mean()), "coverage_rmsd_p95_nm": float(np.percentile(d, 95))}


def crr_recall(selected_idx: np.ndarray, is_alpha_l: np.ndarray) -> float:
    """1 if the selection contains at least one alpha_L frame, else 0. The mean over pools is the CRR recall."""
    return float(is_alpha_l[selected_idx].any())


def basins_hit(angles: np.ndarray, selected_idx: np.ndarray) -> dict:
    masks = state_masks(angles[selected_idx])
    return {f"hit_{k}": float(m.any()) for k, m in masks.items()}


def feature_coverage(z_eval: np.ndarray, z_selected: np.ndarray) -> float:
    """Mean distance in standardised feature space from held-out frames to the nearest selected frame."""
    return float(np.min(np.linalg.norm(z_eval[:, None] - z_selected[None], axis=-1), axis=1).mean())
