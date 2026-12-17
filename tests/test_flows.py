import unittest

try:
    import torch
    from protein_md.generative.flows import RealNVP
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "torch not installed")
class RealNVPTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.flow = RealNVP(dim=6, n_layers=4, hidden=32).double()
        for p in self.flow.parameters():  # leave the identity initialisation
            torch.nn.init.normal_(p, std=0.2)

    def test_inverse_recovers_input(self):
        x = torch.randn(32, 6, dtype=torch.double)
        z, _ = self.flow(x)
        x_back, _ = self.flow.inverse(z)
        torch.testing.assert_close(x_back, x)

    def test_log_det_matches_autograd_jacobian(self):
        x = torch.randn(6, dtype=torch.double)
        jac = torch.autograd.functional.jacobian(lambda v: self.flow(v)[0], x)
        _, log_det = self.flow(x)
        self.assertAlmostEqual(log_det.item(), torch.linalg.slogdet(jac)[1].item(), places=8)

    def test_forward_and_inverse_log_dets_cancel(self):
        x = torch.randn(16, 6, dtype=torch.double)
        z, ld_fwd = self.flow(x)
        _, ld_inv = self.flow.inverse(z)
        torch.testing.assert_close(ld_fwd + ld_inv, torch.zeros_like(ld_fwd))

    def test_initial_flow_is_standard_normal(self):
        flow = RealNVP(dim=3, n_layers=2, hidden=8).double()
        x = torch.randn(10, 3, dtype=torch.double)
        expected = -0.5 * (x**2).sum(-1) - 1.5 * torch.log(torch.tensor(2 * torch.pi, dtype=torch.double))
        torch.testing.assert_close(flow.log_prob(x), expected)
