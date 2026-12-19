"""Candidate pools for the conformer-selection study: real MD frames, thinned to near-independence, with the
αL prevalence set by the experimenter (controlled rare-state resampling, CRR)."""
from dataclasses import dataclass

import numpy as np

from ..generative import stats

BACKBONE = ("phi", "psi")


def dihedral(p: np.ndarray) -> np.ndarray:
    """Dihedral angle (rad, IUPAC sign) of four atoms; p has shape (n, 4, 3)."""
    b0, b1, b2 = p[:, 0] - p[:, 1], p[:, 2] - p[:, 1], p[:, 3] - p[:, 2]
    b1 = b1 / np.linalg.norm(b1, axis=1, keepdims=True)
    v = b0 - (b0 * b1).sum(1, keepdims=True) * b1
    w = b2 - (b2 * b1).sum(1, keepdims=True) * b1
    return np.arctan2((np.cross(b1, v) * w).sum(1), (v * w).sum(1))


def phi_psi(xyz: np.ndarray, quads: dict[str, tuple[int, int, int, int]]) -> np.ndarray:
    return np.stack([dihedral(xyz[:, list(quads[k])]) for k in BACKBONE], axis=1)


@dataclass
class Trajectory:
    index: int
    xyz: np.ndarray  # (frames, atoms, 3) nm
    angles: np.ndarray  # (frames, 2) phi, psi in rad
    states: dict[str, np.ndarray]  # basin name -> boolean frame mask


def load_trajectories(cfg: dict, indices: list[int], quads) -> dict[int, Trajectory]:
    from ..generative import reference  # imports OpenMM, which the md-research environment does not install

    out = {}
    for i in indices:
        xyz = np.load(reference.trajectory_path(cfg, i))["xyz"].astype(np.float64)
        ang = phi_psi(xyz, quads)
        out[i] = Trajectory(i, xyz, ang, stats.state_masks(ang))
    return out


def alpha_l_tally(trajs: dict[int, Trajectory], splits: dict[str, list[int]]) -> list[dict]:
    """Frames per basin for each trajectory, tagged with its split."""
    split_of = {i: s for s, ids in splits.items() for i in ids}
    rows = []
    for i, t in sorted(trajs.items()):
        n = len(t.angles)
        row = {"trajectory": i, "split": split_of.get(i, "-"), "frames": n}
        for name, m in t.states.items():
            row[name] = int(m.sum())
            row[f"{name}_fraction"] = float(m.mean())
        rows.append(row)
    return rows


def alpha_l_runs(trajs: dict[int, Trajectory]) -> list[dict]:
    """Contiguous alpha_L visits per trajectory (start frame, length). The independent information in the rare state is
    the number of such visits, not the number of frames."""
    runs = []
    for i, t in sorted(trajs.items()):
        m = np.concatenate([[False], t.states["alpha_L"], [False]])
        edges = np.flatnonzero(m[1:] != m[:-1])
        for a, b in zip(edges[::2], edges[1::2]):
            runs.append({"trajectory": int(i), "start_frame": int(a), "length_frames": int(b - a)})
    return runs


def autocorrelation_stride(series: np.ndarray, c: float = 5.0) -> int:
    """Thinning stride = ceil(2 tau_int) of a scalar series, so kept frames are approximately independent."""
    return int(np.ceil(2 * stats.integrated_autocorrelation_time(series, c)))


def thinning_stride(trajs: dict[int, Trajectory]) -> int:
    """Median over trajectories of the larger of the phi and psi decorrelation strides. The median, not the
    maximum, because one trajectory (the one carrying alpha_L) has a transition time several-fold above the rest
    and would otherwise leave too few frames for any pool."""
    per_traj = []
    for t in trajs.values():
        s = [autocorrelation_stride(np.cos(t.angles[:, c] - np.angle(np.exp(1j * t.angles[:, c]).mean()))) for c in range(2)]
        per_traj.append(max(s))
    return int(np.median(per_traj))


@dataclass
class Pool:
    frames: np.ndarray  # (n, atoms, 3)
    angles: np.ndarray  # (n, 2)
    source: np.ndarray  # trajectory index per frame
    is_alpha_l: np.ndarray
    alpha_l_fraction: float


def build_pool(trajs: dict[int, Trajectory], train: list[int], stride: int, size: int, alpha_l_fraction: float,
               rng: np.random.Generator, alpha_l_stride: int = 1) -> Pool:
    """Draw `size` real frames from the training trajectories such that exactly round(p * size) are alpha_L.
    Non-alpha_L candidates are thinned with `stride` (random phase per pool). alpha_L candidates default to all
    frames: the basin is visited in one trajectory, so thinning to independence would leave a handful of frames,
    and the alpha_L members of one pool are therefore correlated (see experiments/conformer_selection/deviations.md).
    Only real frames are used: resampling changes prevalence, not the frames."""
    phase = int(rng.integers(stride))
    frames, angles, source = [], [], []
    for i in train:
        t = trajs[i]
        al = t.states["alpha_L"]
        keep = al & (np.arange(len(al)) % alpha_l_stride == 0) | (~al & (np.arange(len(al)) % stride == phase))
        idx = np.flatnonzero(keep)
        frames.append(t.xyz[idx]); angles.append(t.angles[idx]); source.append(np.full(len(idx), i))
    frames, angles, source = np.concatenate(frames), np.concatenate(angles), np.concatenate(source)
    al = stats.state_masks(angles)["alpha_L"]
    n_al = int(round(alpha_l_fraction * size))
    if n_al > al.sum() or size - n_al > (~al).sum():
        raise ValueError(f"pool of {size} with {n_al} alpha_L frames exceeds the {al.sum()} / {(~al).sum()} available")
    pick = np.concatenate([rng.choice(np.flatnonzero(al), n_al, replace=False),
                           rng.choice(np.flatnonzero(~al), size - n_al, replace=False)])
    pick = pick[rng.permutation(len(pick))]
    return Pool(frames[pick], angles[pick], source[pick], al[pick], n_al / size)
