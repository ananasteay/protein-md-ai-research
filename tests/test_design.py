import unittest

import numpy as np

from protein_md.selection import design, inference


class DesignTest(unittest.TestCase):
    def test_half_width_matches_inference_helper(self):
        n = inference.pools_for_half_width(0.4, 0.05)
        self.assertLessEqual(design.half_width(0.4, n), 0.05 + 1e-9)
        self.assertGreater(design.half_width(0.4, n - 1), 0.05)

    def test_power_monotone_in_pools_and_zero_below_threshold(self):
        p = [design.equivalence_power(0.4, n, 0.1) for n in (50, 100, 200, 400, 800)]
        self.assertEqual(p, sorted(p))
        self.assertEqual(design.equivalence_power(0.4, 10, 0.1), 0.0)

    def test_power_at_boundary_difference_is_low(self):
        self.assertLess(design.equivalence_power(0.3, 400, 0.1, true_diff=0.1), 0.05)

    def test_pools_for_equivalence_is_smallest(self):
        n = design.pools_for_equivalence(0.4, 0.1)
        self.assertGreaterEqual(design.equivalence_power(0.4, n, 0.1), 0.8)
        self.assertLess(design.equivalence_power(0.4, n - 1, 0.1), 0.8)

    def test_power_matches_simulation(self):
        rng = np.random.default_rng(0)
        sd, n, m = 0.4, 150, 0.1
        d = rng.normal(0, sd, (4000, n))
        mean, se = d.mean(1), d.std(1, ddof=1) / np.sqrt(n)
        sim = np.mean(np.abs(mean) + design.Z_CI * se < m)
        self.assertAlmostEqual(sim, design.equivalence_power(sd, n, m), delta=0.03)

    def test_binary_sd(self):
        self.assertAlmostEqual(design.binary_recall_sd_bound(0.5, 0.5, 0.0), np.sqrt(0.5))
        self.assertEqual(design.binary_recall_sd_bound(0.5, 0.5, 1.0), 0.0)


if __name__ == "__main__":
    unittest.main()
