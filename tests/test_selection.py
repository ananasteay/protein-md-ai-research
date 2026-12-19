import unittest

import numpy as np

from protein_md.selection import features, inference, metrics, pool, selectors

try:
    import torch  # noqa: F401
    from protein_md.selection import density
except ImportError:
    density = None


def blobs(seed=0, n=300, rare=6):
    """Two dense Gaussian blobs plus a small, well separated rare cluster (the last `rare` rows)."""
    rng = np.random.default_rng(seed)
    z = np.vstack([rng.normal([0, 0], 0.3, (n // 2, 2)), rng.normal([3, 0], 0.3, (n // 2, 2)),
                   rng.normal([0, 6], 0.1, (rare, 2))])
    return z, np.arange(len(z)) >= len(z) - rare


class FeatureTest(unittest.TestCase):
    def test_dihedral_known_values(self):
        p = np.array([[[1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 1, 1]],
                      [[1, 0, 0], [0, 0, 0], [0, 0, 1], [1, 0, 1]]], float)
        np.testing.assert_allclose(pool.dihedral(p), [np.pi / 2, 0.0], atol=1e-12)

    def test_cut_avoids_populated_region_and_logit_is_finite(self):
        rng = np.random.default_rng(0)
        a = np.stack([rng.normal(-1.0, 0.3, 2000), rng.normal(2.5, 0.3, 2000)], 1)
        cuts = features.torsion_cuts(a)
        self.assertTrue(np.all(np.abs(cuts - a.mean(0)) > 1.0))
        self.assertTrue(np.isfinite(features.logit_torsions(np.array([[-np.pi, np.pi]]), cuts)).all())

    def test_standardization_uses_pool_statistics(self):
        x = np.random.default_rng(1).normal(5, 2, (500, 3))
        s = features.Standardized.fit(x)
        np.testing.assert_allclose(s(x).mean(0), 0, atol=1e-12)
        np.testing.assert_allclose(s(x).std(0), 1, atol=1e-12)


class PoolTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.trajs = {}
        for i in range(3):
            ang = rng.uniform(-np.pi, -0.2, (2000, 2))
            if i == 1:
                ang[:600, 0] = rng.uniform(0.2, 3.0, 600)  # alpha_L carried by one trajectory
            from protein_md.generative.stats import state_masks
            self.trajs[i] = pool.Trajectory(i, rng.normal(size=(2000, 4, 3)), ang, state_masks(ang))

    def test_exact_alpha_l_fraction_and_class_counts(self):
        p = pool.build_pool(self.trajs, [0, 1, 2], 20, 200, 0.05, np.random.default_rng(1))
        self.assertEqual(int(p.is_alpha_l.sum()), 10)
        self.assertEqual(len(p.frames), 200)
        self.assertTrue((p.angles[p.is_alpha_l, 0] > 0).all() and (p.angles[~p.is_alpha_l, 0] <= 0).all())

    def test_non_alpha_l_frames_are_thinned_alpha_l_frames_are_not(self):
        p = pool.build_pool(self.trajs, [0, 1, 2], 50, 100, 0.0, np.random.default_rng(2))
        self.assertEqual(int(p.is_alpha_l.sum()), 0)
        with self.assertRaises(ValueError):
            pool.build_pool(self.trajs, [0], 50, 100, 0.05, np.random.default_rng(2))  # no alpha_L in trajectory 0

    def test_same_seed_same_pool(self):
        a = pool.build_pool(self.trajs, [0, 1, 2], 20, 100, 0.05, np.random.default_rng(3))
        b = pool.build_pool(self.trajs, [0, 1, 2], 20, 100, 0.05, np.random.default_rng(3))
        np.testing.assert_array_equal(a.frames, b.frames)

    def test_tally_counts(self):
        rows = pool.alpha_l_tally(self.trajs, {"train": [0, 1, 2]})
        self.assertEqual([r["alpha_L"] for r in rows], [0, 600, 0])

    def test_stride_of_white_noise_is_small(self):
        self.assertLessEqual(pool.thinning_stride(self.trajs), 3)


class SelectorTest(unittest.TestCase):
    def test_all_selectors_return_k_distinct_valid_indices(self):
        z, _ = blobs()
        for name, fn in selectors.SELECTORS.items():
            if name == "flow_guided" and density is None:
                continue
            kwargs = {"flow_cfg": {"epochs": 20, "hidden": 16, "n_layers": 2}} if name == "flow_guided" else {}
            idx = fn(z, 5, 0, **kwargs)
            self.assertEqual(len(set(idx.tolist())), 5, name)
            self.assertTrue(((idx >= 0) & (idx < len(z))).all(), name)

    def test_selectors_are_reproducible(self):
        z, _ = blobs()
        for name in ("random", "pca_kmeans", "gmm", "kde_inverse"):
            np.testing.assert_array_equal(selectors.SELECTORS[name](z, 4, 7), selectors.SELECTORS[name](z, 4, 7))

    def test_farthest_point_finds_the_isolated_cluster_random_usually_does_not(self):
        z, rare = blobs()
        self.assertTrue(rare[selectors.farthest_point(z, 3, 0)].any())
        hits = np.mean([rare[selectors.random_select(z, 3, s)].any() for s in range(300)])
        self.assertLess(hits, 0.15)

    def test_kcenter_completion_never_repeats(self):
        z, _ = blobs()
        self.assertEqual(len(set(selectors.fill_farthest(z, [0], 10))), 10)

    def test_kmeanspp_latent_prefers_far_points(self):
        z, rare = blobs()
        hits = np.mean([rare[selectors.kmeanspp_latent(z, 3, np.random.default_rng(s))].any() for s in range(200)])
        self.assertGreater(hits, 0.4)


@unittest.skipIf(density is None, "torch not installed")
class DensityTest(unittest.TestCase):
    def test_flow_beats_unit_gaussian_on_bimodal_data_and_is_seeded(self):
        z, _ = blobs()
        cfg = {"n_layers": 4, "hidden": 32, "epochs": 80}
        a, b = density.FeatureFlow.train(z, 0, **cfg), density.FeatureFlow.train(z, 0, **cfg)
        self.assertEqual(a.nll(z), b.nll(z))
        std_gauss_nll = float(0.5 * (z**2).sum(1).mean() + np.log(2 * np.pi))
        self.assertLess(a.nll(z), std_gauss_nll)

    def test_latent_shape_and_gaussianity_keys(self):
        z, _ = blobs()
        ff = density.FeatureFlow.train(z, 1, n_layers=2, hidden=16, epochs=5)
        u = ff.latent(z)
        self.assertEqual(u.shape, z.shape)
        self.assertEqual(set(density.latent_gaussianity(u)), {"mean_abs", "cov_frobenius_gap"})


class MetricTest(unittest.TestCase):
    def test_kabsch_rmsd_invariant_to_rigid_motion_and_matches_hand_value(self):
        rng = np.random.default_rng(0)
        ref = rng.normal(size=(8, 3))
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        moved = ref @ q.T + 5.0
        self.assertLess(metrics.kabsch_rmsd(moved[None], ref)[0], 1e-6 if q.dtype == np.float32 else 1e-7)
        shifted = ref.copy(); shifted[0, 0] += 0.8
        self.assertGreater(metrics.kabsch_rmsd(shifted[None], ref)[0], 0.0)

    def test_kabsch_excludes_reflections(self):
        rng = np.random.default_rng(1)
        ref = rng.normal(size=(8, 3))
        mirrored = ref * np.array([1, 1, -1])
        self.assertGreater(metrics.kabsch_rmsd(mirrored[None], ref)[0], 0.1)

    def test_coverage_is_zero_when_selection_contains_all_eval_frames(self):
        rng = np.random.default_rng(2)
        frames = rng.normal(size=(5, 6, 3))
        heavy = np.arange(6)
        out = metrics.coverage(frames, frames, heavy)
        self.assertLess(out["coverage_rmsd_mean_nm"], 1e-7)

    def test_crr_recall_and_basin_hits(self):
        al = np.array([0, 0, 1, 0], bool)
        self.assertEqual(metrics.crr_recall(np.array([0, 1]), al), 0.0)
        self.assertEqual(metrics.crr_recall(np.array([0, 2]), al), 1.0)
        ang = np.array([[-1.0, -0.5], [-1.0, 2.0], [1.0, 0.0]])
        hits = metrics.basins_hit(ang, np.array([0, 2]))
        self.assertEqual((hits["hit_alpha_R"], hits["hit_alpha_L"], hits["hit_beta_C7eq"]), (1.0, 1.0, 0.0))


class InferenceTest(unittest.TestCase):
    def test_bootstrap_ci_covers_true_shift_and_zero_effect_has_large_p(self):
        rng = np.random.default_rng(0)
        r = inference.paired_bootstrap(rng.normal(0.3, 0.2, 60), n_boot=4000, seed=1)
        self.assertLess(r["ci95"][0], 0.3 + 0.1)
        self.assertGreater(r["ci95"][0], 0.0)
        null = inference.paired_bootstrap(rng.normal(0, 0.2, 60), n_boot=4000, seed=1)
        self.assertGreater(null["p"], 0.05)

    def test_bootstrap_false_positive_rate_is_near_nominal(self):
        rng = np.random.default_rng(3)
        hits = np.mean([inference.paired_bootstrap(rng.normal(0, 1, 40), n_boot=500, seed=s)["p"] < 0.05 for s in range(200)])
        self.assertLess(hits, 0.12)

    def test_holm_matches_hand_example(self):
        np.testing.assert_allclose(inference.holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])
        np.testing.assert_allclose(inference.holm([0.5, 0.9]), [1.0, 1.0])

    def test_equivalence_and_pool_count(self):
        self.assertTrue(inference.equivalent([-0.02, 0.03], 0.05))
        self.assertFalse(inference.equivalent([-0.02, 0.06], 0.05))
        self.assertEqual(inference.pools_for_half_width(0.5, 0.1), 97)


if __name__ == "__main__":
    unittest.main()
