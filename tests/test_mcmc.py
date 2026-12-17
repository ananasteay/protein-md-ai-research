import math
import unittest

import numpy as np

try:
    import torch
    from protein_md.generative.internal import InternalCoordinates, build_zmatrix
    from protein_md.generative.mcmc import latent_metropolis
    from protein_md.generative.model import InternalFlow
except ImportError:
    torch = None


class HarmonicWater:
    """Three-atom molecule with harmonic bonds and angle, evaluated from Cartesian coordinates."""

    K_R, R0, K_T, T0 = 800.0, 0.1, 40.0, 1.9

    def evaluate(self, x):
        d1, d2 = x[:, 0] - x[:, 1], x[:, 2] - x[:, 1]
        r1, r2 = np.linalg.norm(d1, axis=-1), np.linalg.norm(d2, axis=-1)
        theta = np.arccos(np.clip((d1 * d2).sum(-1) / (r1 * r2), -1, 1))
        u = 0.5 * self.K_R * ((r1 - self.R0) ** 2 + (r2 - self.R0) ** 2) + 0.5 * self.K_T * (theta - self.T0) ** 2
        return u, np.zeros_like(x)


@unittest.skipIf(torch is None, "torch not installed")
class LatentMetropolisTest(unittest.TestCase):
    def test_chain_reproduces_quadrature_of_exact_boltzmann_distribution(self):
        # atom 1 is the vertex; the Z-matrix BFS from atom 0 places 0, 1, 2 with bond refs 0 -> 1 -> 2
        zm = build_zmatrix([(0, 1), (1, 2)], 3)
        ic = InternalCoordinates(zm)
        h = HarmonicWater
        g = torch.Generator().manual_seed(0)
        train = torch.stack([h.R0 + 0.03 * torch.randn(2000, generator=g, dtype=torch.float64),
                             h.R0 + 0.03 * torch.randn(2000, generator=g, dtype=torch.float64),
                             h.T0 + 0.3 * torch.randn(2000, generator=g, dtype=torch.float64)], dim=-1)
        model = InternalFlow(zm, train, n_layers=2, hidden=8)
        res = latent_metropolis(model, h(), n_chains=200, n_steps=800, step_size=0.3, burn_in=200, generator=g)
        x = torch.as_tensor(res["x"].reshape(-1, 3, 3))
        cos_theta = torch.cos(ic.to_internal(x)[:, 2]).numpy()

        r = np.linspace(0.02, 0.3, 300)
        th = np.linspace(0.05, math.pi - 0.05, 300)
        R1, R2, TH = np.meshgrid(r, r, th, indexing="ij")
        w = np.exp(-0.5 * h.K_R * ((R1 - h.R0) ** 2 + (R2 - h.R0) ** 2) - 0.5 * h.K_T * (TH - h.T0) ** 2) * R1**2 * R2**2 * np.sin(TH)
        exact = (w * np.cos(TH)).sum() / w.sum()
        self.assertAlmostEqual(cos_theta.mean(), exact, delta=0.01)
        self.assertGreater(res["acceptance"], 0.1)
        self.assertLess(res["acceptance"], 0.7)


if __name__ == "__main__":
    unittest.main()
