import math
import unittest

import numpy as np

try:
    import torch
    from protein_md.generative import reweighting as rw
    from protein_md.generative.internal import InternalCoordinates, build_zmatrix
    from protein_md.generative.model import InternalFlow, Standardizer
except ImportError:
    torch = None

BONDS = [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5), (5, 6)]


def toy_internal(ic, n=4000, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = torch.empty(n, ic.zmat.dim, dtype=torch.float64)
    nb, na, nt = (int((ic.kind == k).sum()) for k in range(3))
    out[:, ic.kind == 0] = 0.11 + 0.01 * torch.randn(n, nb, generator=g, dtype=torch.float64)
    out[:, ic.kind == 1] = 1.9 + 0.1 * torch.randn(n, na, generator=g, dtype=torch.float64)
    mix = torch.where(torch.rand(n, nt, generator=g, dtype=torch.float64) < 0.7, 1.0, -2.0)
    out[:, ic.kind == 2] = mix + 0.3 * torch.randn(n, nt, generator=g, dtype=torch.float64)
    return out


def randomised(flow, scale=0.05, seed=1):
    g = torch.Generator().manual_seed(seed)
    for layer in flow.flow.layers:
        for p in layer.net[-1].parameters():
            p.data = scale * torch.randn(p.shape, generator=g, dtype=p.dtype)
    return flow


@unittest.skipIf(torch is None, "torch not installed")
class StandardizerTest(unittest.TestCase):
    def setUp(self):
        self.ic = InternalCoordinates(build_zmatrix(BONDS, 7))
        self.data = toy_internal(self.ic)
        self.std = Standardizer(self.ic.kind, self.data)

    def test_decode_inverts_encode(self):
        y, _ = self.std.encode(self.data[:50])
        back, _ = self.std.decode(y)
        d = back - self.data[:50]
        d[:, self.ic.kind == 2] = torch.remainder(d[:, self.ic.kind == 2] + math.pi, 2 * math.pi) - math.pi
        self.assertLess(d.abs().max().item(), 1e-8)

    def test_log_det_matches_autograd(self):
        x = self.data[:1]
        jac = torch.autograd.functional.jacobian(lambda v: self.std.encode(v[None])[0][0], x[0])
        self.assertAlmostEqual(torch.slogdet(jac)[1].item(), self.std.encode(x)[1].item(), places=5)

    def test_decode_log_det_is_negative_encode(self):
        y, ld_enc = self.std.encode(self.data[:20])
        _, ld_dec = self.std.decode(y)
        self.assertLess((ld_enc + ld_dec).abs().max().item(), 1e-8)

    def test_torsion_cut_avoids_density_peaks(self):
        cuts = self.std.cut
        self.assertTrue(((cuts < -2.6) | (cuts > 2.6) | ((cuts > -0.6) & (cuts < 0.3))).all().item())


@unittest.skipIf(torch is None, "torch not installed")
class FlowDensityTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        zm = build_zmatrix(BONDS, 7)
        self.data = toy_internal(InternalCoordinates(zm))
        self.model = randomised(InternalFlow(zm, self.data, n_layers=4, hidden=32))

    def test_sampling_and_density_evaluation_agree(self):
        z = self.model.base_noise(200)
        x, log_q, valid = self.model.transform(z)
        self.assertTrue(valid.all().item())
        with torch.no_grad():
            recomputed = self.model.log_prob(x)
        self.assertLess((recomputed - log_q).abs().max().item(), 1e-6)

    def test_log_prob_internal_matches_autograd_chain(self):
        internal = self.data[:1]
        jac = torch.autograd.functional.jacobian(
            lambda v: self.model.flow(self.model.standardizer.encode(v[None])[0])[0][0], internal[0])
        _, ld_enc = self.model.standardizer.encode(internal)
        _, ld_flow = self.model.flow(self.model.standardizer.encode(internal)[0])
        self.assertAlmostEqual(torch.slogdet(jac)[1].item(), (ld_enc + ld_flow).item(), places=6)


@unittest.skipIf(torch is None, "torch not installed")
class ImportanceSamplingTest(unittest.TestCase):
    """Three-atom harmonic molecule: reweighted flow samples must reproduce quadrature of the exact
    Cartesian-measure Boltzmann distribution, which checks the Jacobian bookkeeping end to end."""

    K_R, R0, K_T, T0 = 800.0, 0.1, 40.0, 1.9

    def energy(self, internal):
        r = internal[:, 0:1]
        r2 = internal[:, 2:3]
        return 0.5 * self.K_R * ((r - self.R0) ** 2 + (r2 - self.R0) ** 2).sum(-1) + 0.5 * self.K_T * ((internal[:, 3] - self.T0) ** 2)

    def test_reweighted_observable_matches_quadrature(self):
        zm = build_zmatrix([(0, 1), (1, 2)], 3)
        ic = InternalCoordinates(zm)
        self.assertEqual(ic.kind.tolist(), [0, 0, 1])
        # layout: [r1, r2, theta2]
        def u(internal):
            r1, r2, th = internal[:, 0], internal[:, 1], internal[:, 2]
            return 0.5 * self.K_R * ((r1 - self.R0) ** 2 + (r2 - self.R0) ** 2) + 0.5 * self.K_T * (th - self.T0) ** 2

        g = torch.Generator().manual_seed(0)
        train = torch.stack([self.R0 + 0.03 * torch.randn(3000, generator=g, dtype=torch.float64),
                             self.R0 + 0.03 * torch.randn(3000, generator=g, dtype=torch.float64),
                             self.T0 + 0.3 * torch.randn(3000, generator=g, dtype=torch.float64)], dim=-1)
        model = InternalFlow(zm, train, n_layers=2, hidden=8)
        x, log_q, valid = model.sample(200000, generator=g)
        internal = ic.to_internal(x)[valid]
        log_w = (-u(internal) - log_q[valid]).numpy()
        obs = torch.cos(internal[:, 2]).numpy()
        estimate = rw.weighted_mean(obs, log_w)

        r = np.linspace(0.02, 0.3, 400)
        th = np.linspace(0.05, math.pi - 0.05, 400)
        R1, R2, TH = np.meshgrid(r, r, th, indexing="ij")
        density = np.exp(-0.5 * self.K_R * ((R1 - self.R0) ** 2 + (R2 - self.R0) ** 2) - 0.5 * self.K_T * (TH - self.T0) ** 2)
        density *= R1**2 * R2**2 * np.sin(TH)
        exact = (density * np.cos(TH)).sum() / density.sum()
        ess = rw.effective_sample_size(log_w)
        self.assertGreater(ess, 5000)
        self.assertAlmostEqual(estimate, exact, delta=0.01)


if __name__ == "__main__":
    unittest.main()
