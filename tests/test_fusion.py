import unittest

import numpy as np

from protein_md.screening import fusion
from protein_md.screening import metrics as M


def clustered_screen(seed, n_clusters=60, per_cluster=8, signal=0.0):
    """Ligands in scaffold clusters; scores share a cluster-level random effect (analogue bias) plus noise.
    `signal` adds a true activity effect to arm 'a' only."""
    rng = np.random.default_rng(seed)
    clusters = np.repeat(np.arange(n_clusters), per_cluster)
    active_cluster = rng.random(n_clusters) < 0.2
    labels = active_cluster[clusters] & (rng.random(len(clusters)) < 0.9)
    shared = rng.normal(size=n_clusters)[clusters]
    a = shared + rng.normal(size=len(clusters)) + signal * labels
    b = shared + rng.normal(size=len(clusters))
    return labels, {"a": a, "b": b}, clusters


class FusionTest(unittest.TestCase):
    def test_rrf_by_hand(self):
        s = np.array([[3.0, 1.0], [2.0, 3.0], [1.0, 2.0]])  # receptor 0 ranks 0>1>2; receptor 1 ranks 1>2>0
        expected = np.array([1 / 61 + 1 / 63, 1 / 62 + 1 / 61, 1 / 63 + 1 / 62])
        np.testing.assert_allclose(fusion.reciprocal_rank_fusion(s), expected)

    def test_rrf_is_invariant_to_monotone_rescaling_per_receptor_but_min_score_is_not(self):
        rng = np.random.default_rng(0)
        s = rng.normal(size=(50, 4))
        t = s.copy(); t[:, 0] = np.exp(3 * t[:, 0])
        np.testing.assert_allclose(fusion.reciprocal_rank_fusion(s), fusion.reciprocal_rank_fusion(t))
        self.assertFalse(np.allclose(fusion.min_score_fusion(s), fusion.min_score_fusion(t)))

    def test_failed_dock_contributes_nothing(self):
        s = np.array([[3.0, np.nan], [2.0, 1.0]])
        fused = fusion.reciprocal_rank_fusion(s)
        self.assertAlmostEqual(fused[0], 1 / 61)
        self.assertAlmostEqual(fused[1], 1 / 62 + 1 / 61)

    def test_ties_get_average_rank(self):
        fused = fusion.reciprocal_rank_fusion(np.array([[1.0], [1.0], [0.0]]))
        np.testing.assert_allclose(fused, [1 / 61.5, 1 / 61.5, 1 / 63])

    def test_min_score_fusion_and_all_nan_error(self):
        np.testing.assert_allclose(fusion.min_score_fusion(np.array([[1.0, 3.0], [np.nan, 2.0]])), [3.0, 2.0])
        with self.assertRaises(ValueError):
            fusion.min_score_fusion(np.array([[np.nan, np.nan]]))

    def test_fusion_of_noisy_receptors_beats_a_single_receptor_on_synthetic_data(self):
        rng = np.random.default_rng(1)
        labels = rng.random(600) < 0.1
        scores = labels[:, None] * 0.8 + rng.normal(size=(600, 5))
        single = M.roc_auc(labels, scores[:, 0])
        self.assertGreater(M.roc_auc(labels, fusion.reciprocal_rank_fusion(scores)), single)


class ClusterBootstrapTest(unittest.TestCase):
    def test_cluster_ci_is_wider_than_ligand_ci_under_analogue_correlation(self):
        labels, scores, clusters = clustered_screen(0, signal=0.5)
        auc = M.roc_auc
        by_cluster = fusion.cluster_bootstrap(labels, scores, clusters, auc, 600, 1, "b")["a"]["ci95"]
        by_ligand = fusion.cluster_bootstrap(labels, scores, np.arange(len(labels)), auc, 600, 1, "b")["a"]["ci95"]
        self.assertGreater(by_cluster[1] - by_cluster[0], by_ligand[1] - by_ligand[0])

    def test_null_difference_ci_contains_zero_most_of_the_time(self):
        covered = []
        for s in range(40):
            labels, scores, clusters = clustered_screen(s, signal=0.0)
            d = fusion.cluster_bootstrap(labels, scores, clusters, M.roc_auc, 300, s, "b")["a"]["diff_vs_baseline"]["ci95"]
            covered.append(d[0] <= 0 <= d[1])
        self.assertGreater(np.mean(covered), 0.8)

    def test_real_effect_is_detected_and_resampling_is_seeded(self):
        labels, scores, clusters = clustered_screen(3, signal=1.5)
        r1 = fusion.cluster_bootstrap(labels, scores, clusters, M.roc_auc, 400, 5, "b")
        r2 = fusion.cluster_bootstrap(labels, scores, clusters, M.roc_auc, 400, 5, "b")
        self.assertEqual(r1, r2)
        self.assertGreater(r1["a"]["diff_vs_baseline"]["ci95"][0], 0.0)

    def test_whole_clusters_enter_together(self):
        seen = []

        def metric(y, s):
            seen.append(len(y))
            return M.roc_auc(y, s)

        labels, scores, clusters = clustered_screen(4)
        fusion.cluster_bootstrap(labels, scores, clusters, metric, 20, 0, "b")
        self.assertTrue(all(n % 8 == 0 for n in seen))


if __name__ == "__main__":
    unittest.main()
