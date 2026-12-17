import tomllib
import unittest

import numpy as np

from protein_md import config

try:
    import torch
    from protein_md.generative.energy import OpenMMEnergy, reduced_energy, soft_cap
    from protein_md.generative.data import zmatrix_for
    from protein_md.generative.internal import InternalCoordinates
except ImportError:
    torch = None

CFG = config.path("configs/alanine_dipeptide/experiment.toml")


@unittest.skipIf(torch is None, "torch/openmm not installed")
class EnergyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(CFG, "rb") as f:
            cls.cfg = tomllib.load(f)
        cls.energy = OpenMMEnergy(cls.cfg)
        from protein_md.generative import systems
        _, _, pos = systems.build(cls.cfg)
        cls.x0 = np.array(pos.value_in_unit(pos.unit))

    def test_gradient_matches_finite_difference(self):
        rng = np.random.default_rng(0)
        x = self.x0 + 0.005 * rng.standard_normal(self.x0.shape)
        _, grad = self.energy.evaluate(x[None])
        h = 2e-4
        for atom, axis in [(0, 0), (8, 1), (14, 2), (20, 0)]:
            xp, xm = x.copy(), x.copy()
            xp[atom, axis] += h
            xm[atom, axis] -= h
            fd = (self.energy.evaluate(xp[None])[0][0] - self.energy.evaluate(xm[None])[0][0]) / (2 * h)
            self.assertAlmostEqual(grad[0, atom, axis], fd, delta=1e-2 * max(1.0, abs(fd)))

    def test_energy_is_invariant_to_rigid_motion_and_internal_round_trip(self):
        zm, _ = zmatrix_for(self.cfg)
        ic = InternalCoordinates(zm)
        x = torch.as_tensor(self.x0[None], dtype=torch.float64)
        back = ic.to_cartesian(ic.to_internal(x))
        e0 = self.energy.evaluate(x.numpy())[0]
        e1 = self.energy.evaluate(back.numpy())[0]
        self.assertAlmostEqual(float(e0[0]), float(e1[0]), delta=1e-3)

    def test_cpu_platform_agrees_with_double_precision_reference(self):
        rng = np.random.default_rng(1)
        x = self.x0[None] + 0.01 * rng.standard_normal((8, *self.x0.shape))
        double = OpenMMEnergy(self.cfg, platform="Reference")
        diff = np.abs(self.energy.evaluate(x)[0] - double.evaluate(x)[0])
        self.assertLess(diff.max(), 1e-3)

    def test_autograd_function_returns_reduced_gradient(self):
        x = torch.as_tensor(self.x0[None], dtype=torch.float64).requires_grad_()
        u = reduced_energy(x, self.energy)
        u.sum().backward()
        _, grad = self.energy.evaluate(self.x0[None])
        np.testing.assert_allclose(x.grad.numpy(), grad, rtol=1e-9)

    def test_soft_cap_is_identity_below_cap_and_monotone_above(self):
        u = torch.tensor([-5.0, 10.0, 100.0, 1e4, 1e8], dtype=torch.float64)
        c = soft_cap(u, 100.0)
        self.assertTrue(torch.equal(c[:3], u[:3]))
        self.assertTrue((c[1:] > c[:-1]).all().item())
        self.assertLess(c[-1].item(), 150.0)


if __name__ == "__main__":
    unittest.main()
