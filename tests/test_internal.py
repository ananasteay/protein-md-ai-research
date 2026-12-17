import math
import unittest

try:
    import torch
    from protein_md.generative.internal import InternalCoordinates, build_zmatrix
except ImportError:
    torch = None

# neopentane-like branched chain plus a ring-free tail; 8 heavy-atom graph is enough to exercise branching
BONDS = [(0, 1), (1, 2), (1, 3), (1, 4), (4, 5), (5, 6), (5, 7), (7, 8), (8, 9), (8, 10)]


def random_molecule(n=11, batch=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    zm = build_zmatrix(BONDS, n)
    ic = InternalCoordinates(zm)
    internal = torch.empty(batch, zm.dim, dtype=torch.float64)
    internal[:, ic.kind == 0] = 0.1 + 0.05 * torch.rand(batch, int((ic.kind == 0).sum()), generator=g, dtype=torch.float64)
    internal[:, ic.kind == 1] = 1.2 + 1.2 * torch.rand(batch, int((ic.kind == 1).sum()), generator=g, dtype=torch.float64)
    internal[:, ic.kind == 2] = (torch.rand(batch, int((ic.kind == 2).sum()), generator=g, dtype=torch.float64) - 0.5) * 2 * math.pi
    return ic, internal


@unittest.skipIf(torch is None, "torch not installed")
class InternalCoordinatesTest(unittest.TestCase):
    def test_round_trip_internal(self):
        ic, internal = random_molecule()
        back = ic.to_internal(ic.to_cartesian(internal))
        diff = (back - internal)[:, ic.kind == 2]
        diff = torch.remainder(diff + math.pi, 2 * math.pi) - math.pi
        self.assertLess(diff.abs().max().item(), 1e-9)
        self.assertLess((back - internal)[:, ic.kind < 2].abs().max().item(), 1e-9)

    def test_invariant_to_rigid_motion(self):
        ic, internal = random_molecule()
        x = ic.to_cartesian(internal)
        q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
        if torch.det(q) < 0:
            q[:, 0] *= -1
        moved = x @ q.T + torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
        self.assertLess((ic.to_internal(moved) - ic.to_internal(x)).abs().max().item(), 1e-9)

    def test_mirror_image_flips_torsion_sign(self):
        ic, internal = random_molecule()
        x = ic.to_cartesian(internal)
        mirror = x * torch.tensor([1.0, 1.0, -1.0], dtype=torch.float64)
        t, tm = ic.to_internal(x)[:, ic.kind == 2], ic.to_internal(mirror)[:, ic.kind == 2]
        d = torch.remainder(t + tm + math.pi, 2 * math.pi) - math.pi
        self.assertLess(d.abs().max().item(), 1e-9)

    def test_log_jacobian_matches_autograd_with_frame_factors(self):
        ic, internal = random_molecule(batch=1)
        n = ic.zmat.n_atoms

        def f(v):
            return ic.to_cartesian(v[None])[0].flatten()

        jac = torch.autograd.functional.jacobian(f, internal[0])
        order = ic.zmat.order
        removed = [3 * order[0] + i for i in range(3)] + [3 * order[1], 3 * order[1] + 1, 3 * order[2] + 1]
        rows = [i for i in range(3 * n) if i not in removed]
        fixed_frame = torch.linalg.slogdet(jac[rows])[1]
        r, th = internal[0][ic.kind == 0], internal[0][ic.kind == 1]
        # fixed frame lacks the Haar factors r1^2 * r2 * sin(theta_2) of the removed rotational degrees of freedom
        frame = 2 * torch.log(r[0]) + torch.log(r[1]) + torch.log(torch.sin(th[0]))
        self.assertAlmostEqual((ic.log_jacobian(internal)[0] - frame).item(), fixed_frame.item(), places=8)


if __name__ == "__main__":
    unittest.main()
