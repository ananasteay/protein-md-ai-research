"""Feature-space RealNVP: density model on the (standardised) selection features. It is trained on the pool
and used for selection, and separately evaluated by held-out negative log-likelihood (layer L2: no Boltzmann
weights and no ESS)."""
from dataclasses import dataclass

import numpy as np
import torch

from ..generative.flows import RealNVP


@dataclass
class FeatureFlow:
    flow: RealNVP
    history: list[float]

    @classmethod
    def train(cls, z: np.ndarray, seed: int, n_layers: int = 6, hidden: int = 64, epochs: int = 300,
              lr: float = 2e-3, weight_decay: float = 1e-5, batch_size: int = 256, threads: int = 1) -> "FeatureFlow":
        """Fixed-budget maximum likelihood (no early stopping: a pool has no spare frames to hold out).
        Float64 throughout; the seed fixes initialisation and mini-batch order."""
        torch.set_num_threads(threads)
        g = torch.Generator().manual_seed(seed)
        torch.manual_seed(seed)
        x = torch.as_tensor(z, dtype=torch.float64)
        flow = RealNVP(x.shape[1], n_layers, hidden).double()
        opt = torch.optim.Adam(flow.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=lr * 0.01)
        hist = []
        for _ in range(epochs):
            losses = []
            for idx in torch.randperm(len(x), generator=g).split(batch_size):
                loss = -flow.log_prob(x[idx]).mean()
                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(flow.parameters(), 10.0)
                opt.step(); losses.append(loss.item())
            sched.step(); hist.append(float(np.mean(losses)))
        return cls(flow.eval(), hist)

    @torch.no_grad()
    def latent(self, z: np.ndarray) -> np.ndarray:
        return self.flow(torch.as_tensor(z, dtype=torch.float64))[0].numpy()

    @torch.no_grad()
    def nll(self, z: np.ndarray) -> float:
        """Mean negative log-likelihood in the feature measure (nats per frame)."""
        return float(-self.flow.log_prob(torch.as_tensor(z, dtype=torch.float64)).mean())


def latent_gaussianity(u: np.ndarray) -> dict:
    """How close the latents are to N(0, I): mean norm of the means and the Frobenius gap of the covariance."""
    return {"mean_abs": float(np.abs(u.mean(0)).max()), "cov_frobenius_gap": float(np.linalg.norm(np.cov(u.T) - np.eye(u.shape[1])))}
