import unittest

import numpy as np

from protein_md.screening import metrics as M

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except ImportError:
    roc_auc_score = None


def synthetic(n=400, seed=0, shift=1.0):
    rng = np.random.default_rng(seed)
    labels = rng.random(n) < 0.15
    scores = rng.normal(size=n) + shift * labels
    scores = np.round(scores, 1)  # ties on purpose
    return labels, scores


class MetricsTest(unittest.TestCase):
    @unittest.skipIf(roc_auc_score is None, "scikit-learn not installed")
    def test_auc_and_average_precision_match_scikit_learn(self):
        for seed in range(3):
            labels, scores = synthetic(seed=seed)
            self.assertAlmostEqual(M.roc_auc(labels, scores), roc_auc_score(labels, scores), places=12)
            self.assertAlmostEqual(M.average_precision(labels, scores), average_precision_score(labels, scores), places=12)

    def test_auc_extremes(self):
        labels = np.array([1, 1, 0, 0, 0], bool)
        self.assertEqual(M.roc_auc(labels, np.array([5, 4, 3, 2, 1.0])), 1.0)
        self.assertEqual(M.roc_auc(labels, np.array([1, 2, 3, 4, 5.0])), 0.0)
        self.assertEqual(M.roc_auc(labels, np.zeros(5)), 0.5)

    def test_enrichment_factor_by_hand(self):
        labels = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 0], bool)
        scores = np.arange(10, 0, -1.0)
        self.assertAlmostEqual(M.enrichment_factor(labels, scores, 0.1), 1 / 0.2)
        self.assertAlmostEqual(M.enrichment_factor(labels, scores, 0.3), (2 / 3) / 0.2)
        self.assertAlmostEqual(M.enrichment_factor(labels, scores, 1.0), 1.0)

    def test_enrichment_factor_averages_over_ties_at_the_cutoff(self):
        labels = np.array([1, 0, 0, 1, 0, 0, 0, 0, 0, 0], bool)
        scores = np.array([3, 2, 2, 2, 1, 1, 1, 1, 1, 1.0])
        # top 2: one strictly better active + one slot shared by three tied compounds, one of which is active
        self.assertAlmostEqual(M.enrichment_factor(labels, scores, 0.2), (1 + 1 / 3) / 2 / 0.2)

    def test_aggregation_flips_sign_and_ignores_failed_docks(self):
        s = np.array([[-8.0, -9.5, np.nan], [-6.0, np.nan, np.nan]])
        np.testing.assert_allclose(M.aggregate_docking_scores(s, "best"), [9.5, 6.0])
        np.testing.assert_allclose(M.aggregate_docking_scores(s, "mean"), [8.75, 6.0])
        with self.assertRaises(ValueError):
            M.aggregate_docking_scores(s, "median")

    def test_paired_bootstrap_detects_better_scorer(self):
        labels, good = synthetic(shift=2.0, seed=1)
        _, bad = synthetic(shift=0.0, seed=2)
        out = M.paired_bootstrap(labels, good, bad, M.roc_auc, 300, seed=0)
        self.assertGreater(out["mean"], 0.2)
        self.assertGreater(out["ci95"][0], 0.0)


if __name__ == "__main__":
    unittest.main()
