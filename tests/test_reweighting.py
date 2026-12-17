import unittest

import numpy as np

from protein_md.generative import reweighting as rw


class ReweightingTest(unittest.TestCase):
    def test_uniform_weights_give_full_ess(self):
        self.assertAlmostEqual(rw.effective_sample_size(np.zeros(500)), 500.0)

    def test_single_dominant_weight_gives_ess_one(self):
        log_w = np.full(100, -1e3)
        log_w[7] = 0.0
        self.assertAlmostEqual(rw.effective_sample_size(log_w), 1.0, places=6)

    def test_log_space_is_stable_for_extreme_values(self):
        log_w = np.array([1e4, 1e4 - 1.0, 1e4 - 2.0])
        w = rw.normalized_weights(log_w)
        self.assertAlmostEqual(w.sum(), 1.0)
        self.assertTrue(np.all(np.isfinite(w)))

    def test_weighted_mean_recovers_target_expectation(self):
        # proposal N(0, 2^2), target N(0, 1): E_target[x^2] = 1
        rng = np.random.default_rng(0)
        x = rng.normal(0.0, 2.0, size=200_000)
        log_q = -0.5 * (x / 2.0) ** 2 - np.log(2.0)
        u = 0.5 * x**2
        log_w = rw.log_weights(u, log_q)
        self.assertAlmostEqual(rw.weighted_mean(x**2, log_w), 1.0, delta=0.03)
