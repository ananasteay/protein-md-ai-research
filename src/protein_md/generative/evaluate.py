import time
from dataclasses import dataclass

import numpy as np
import torch

from . import reweighting as rw
from . import stats
from .data import backbone_angles
from .energy import OpenMMEnergy
from .model import InternalFlow


@dataclass
class Samples:
    x: np.ndarray
    log_q: np.ndarray
    u: np.ndarray  # reduced potential U / kT
    valid: np.ndarray  # internal coordinates in range and finite energy and finite density
    seconds_sampling: float
    seconds_energy: float

    @property
    def log_w(self) -> np.ndarray:
        lw = np.full(len(self.u), -np.inf)
        lw[self.valid] = (-self.u - self.log_q)[self.valid]
        return lw


def draw_samples(model: InternalFlow, energy: OpenMMEnergy, n: int, batch: int, seed: int) -> Samples:
    gen = torch.Generator().manual_seed(seed)
    xs, lqs, us, oks = [], [], [], []
    t_sample = t_energy = 0.0
    for start in range(0, n, batch):
        b = min(batch, n - start)
        t0 = time.time()
        x, log_q, valid = model.sample(b, gen)
        t_sample += time.time() - t0
        t0 = time.time()
        u = energy.evaluate(x.numpy())[0]
        t_energy += time.time() - t0
        ok = valid.numpy() & np.isfinite(u) & np.isfinite(log_q.numpy())
        xs.append(x.numpy()), lqs.append(log_q.numpy()), us.append(u), oks.append(ok)
    return Samples(np.concatenate(xs), np.concatenate(lqs), np.concatenate(us), np.concatenate(oks), t_sample, t_energy)


def sample_and_summarize(model: InternalFlow, energy: OpenMMEnergy, topology, n: int, batch: int, seed: int, bins: int,
                         kt: float, ref_p: dict[str, np.ndarray], rng) -> tuple[Samples, np.ndarray, dict]:
    """Draw flow samples, evaluate their energies and summarize them; returns (samples, phi/psi per sample, summary).
    Rows of the angle array are NaN for samples without a finite weight."""
    s = draw_samples(model, energy, n, batch, seed)
    ok = s.valid & np.isfinite(s.log_w)
    angles = np.full((len(s.valid), 2), np.nan)
    if ok.any():
        angles[ok] = backbone_angles(torch.as_tensor(s.x[ok]), topology)
    return s, angles, summarize(s, angles, bins, kt, ref_p, rng)


def summarize(samples: Samples, angles: np.ndarray, bins: int, kt: float, ref_p: dict[str, np.ndarray], rng) -> dict:
    ok = samples.valid & np.isfinite(samples.log_w)
    if not ok.any():
        return {"n_samples": int(len(samples.valid)), "valid_fraction": 0.0, "ess": 0.0,
                "note": "no valid finite-weight samples"}
    log_w = samples.log_w[ok]
    w = rw.normalized_weights(log_w)
    ess = rw.effective_sample_size(log_w)
    _, p_unw = stats.circular_free_energy(angles[ok], None, bins)
    _, p_w = stats.circular_free_energy(angles[ok], w, bins)
    u_kj = samples.u[ok] * kt
    return {
        "n_samples": int(len(samples.valid)),
        "valid_fraction": float(samples.valid.mean()),
        "finite_weight_fraction": float(ok.mean()),
        "ess": ess,
        "ess_fraction_of_valid": ess / int(ok.sum()),
        "max_normalized_weight": float(w.max()),
        **{f"js_{kind}_vs_{name}": stats.jensen_shannon(p, rp)
           for name, rp in ref_p.items() for kind, p in (("unweighted", p_unw), ("reweighted", p_w))},
        "populations_unweighted": stats.bootstrap_populations(angles[ok], None, 200, rng),
        "populations_reweighted": stats.bootstrap_populations(angles[ok], w, 200, rng),
        "mean_potential_kj_mol_unweighted": float(u_kj.mean()),
        "mean_potential_kj_mol_reweighted": float(np.sum(w * u_kj)),
        "seconds_sampling": samples.seconds_sampling,
        "seconds_energy": samples.seconds_energy,
    }


def reference_summary(cfg: dict, topology, datasets: dict, bins: int, kt: float) -> dict:
    from . import reference

    angles = {k: backbone_angles(d.xyz, topology) for k, d in datasets.items()}
    per_traj, all_angles = [], []
    for i in range(cfg["reference"]["n_trajectories"]):
        x = torch.as_tensor(np.load(reference.trajectory_path(cfg, i))["xyz"], dtype=torch.float64)
        a = backbone_angles(x, topology)
        all_angles.append(a)
        per_traj.append({"index": i, "populations": stats.state_populations(a),
                         "phi_tau_frames": stats.integrated_autocorrelation_time(np.cos(a[:, 0])),
                         "psi_tau_frames": stats.integrated_autocorrelation_time(np.cos(a[:, 1]))})
    states = list(stats.STATES)
    pops = {s: (float(np.mean([t["populations"][s] for t in per_traj])), float(np.std([t["populations"][s] for t in per_traj], ddof=1)))
            for s in states}
    _, p_train = stats.circular_free_energy(angles["train"], None, bins)
    _, p_test = stats.circular_free_energy(angles["test"], None, bins)
    pooled = np.concatenate(all_angles)
    _, p_pooled = stats.circular_free_energy(pooled, None, bins)
    floor = {f"traj_{i}": stats.jensen_shannon(stats.circular_free_energy(a, None, bins)[1], p_pooled)
             for i, a in enumerate(all_angles)}
    return {"per_trajectory": per_traj, "populations_mean_std_over_trajectories": pops,
            "js_test_vs_train_noise_floor": stats.jensen_shannon(p_test, p_train),
            "js_single_trajectory_vs_pooled": floor,
            "angles": {**angles, "pooled": pooled}}
