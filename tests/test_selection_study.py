import unittest

import numpy as np

try:
    import pandas as pd
    from protein_md.generative.stats import state_masks
    from protein_md.selection import config as sel_config
    from protein_md.selection import pool, study, summary
    import torch  # noqa: F401
except ImportError:
    pd = None


def fake_context(seed=0, n_traj=3, n_frames=1500, n_atoms=6):
    rng = np.random.default_rng(seed)
    trajs = {}
    for i in range(n_traj):
        ang = np.stack([rng.uniform(-np.pi, -0.3, n_frames), rng.uniform(-np.pi, np.pi, n_frames)], 1)
        if i == 1:
            ang[:300, 0] = rng.uniform(0.3, 3.0, 300)
        xyz = rng.normal(size=(n_frames, n_atoms, 3)) * 0.1 + np.arange(n_atoms)[None, :, None] * 0.15
        trajs[i] = pool.Trajectory(i, xyz, ang, state_masks(ang))
    proto = {"pool": {"size": 120, "alpha_l_stride": 1},
             "flow": {"n_layers": 2, "hidden": 8, "epochs": 5, "lr": 2e-3, "weight_decay": 1e-5, "batch_size": 64}}
    return {"protocol": proto, "trajs": trajs, "train": [0, 1, 2], "stride": 10, "heavy": np.arange(n_atoms),
            "eval_frames": trajs[0].xyz[::50], "eval_angles": trajs[0].angles[::50]}


@unittest.skipIf(pd is None, "needs pandas, scikit-learn and torch")
class StudyTest(unittest.TestCase):
    def setUp(self):
        study._init(fake_context())

    def rows(self, seed=3):
        return study.run_pool((0, 0.05, [3], "F-tor", 2, seed, ["random", "pca_kmeans", "flow_guided"]))

    def test_row_counts_and_kinds(self):
        rows = self.rows()
        sel = [r for r in rows if r["kind"] == "selection"]
        self.assertEqual(len(sel), 1 + 1 + 2)  # flow selector runs once per flow seed
        self.assertEqual(len([r for r in rows if r["kind"] == "density"]), 2)
        self.assertTrue(all(0.0 <= r["crr_recall"] <= 1.0 for r in sel))

    def test_deterministic_given_seed_except_wall_time(self):
        strip = lambda rows: [{k: v for k, v in r.items() if k != "seconds"} for r in rows]
        self.assertEqual(strip(self.rows(3)), strip(self.rows(3)))
        self.assertNotEqual(strip(self.rows(3)), strip(self.rows(4)))

    def test_flow_cache_reuses_the_fit_and_matches_a_fresh_one(self):
        from protein_md.selection import density, selectors

        ctx = fake_context()
        z = np.random.default_rng(1).normal(size=(120, 3))
        cfg = ctx["protocol"]["flow"]
        a = selectors.trained_flow(z, 7, cfg)
        self.assertIs(a, selectors.trained_flow(z, 7, cfg))
        self.assertIsNot(a, selectors.trained_flow(z, 8, cfg))
        np.testing.assert_array_equal(a.latent(z), density.FeatureFlow.train(z, 7, **cfg).latent(z))

    def test_several_k_in_one_job_share_the_pool_and_the_flow_fits(self):
        ctx = fake_context()
        study._init(ctx)
        rows = study.run_pool((0, 0.05, [3, 4], "F-tor", 2, 11, ["random", "flow_guided", "flow_kcenter"]))
        sel = [r for r in rows if r["kind"] == "selection"]
        self.assertEqual({r["k"] for r in sel}, {3, 4})
        single = study.run_pool((0, 0.05, [4], "F-tor", 2, 11, ["random", "flow_guided", "flow_kcenter"]))
        pick = lambda rs: sorted((r["selector"], r["flow_seed"], r["crr_recall"], r["coverage_rmsd_mean_nm"]) for r in rs
                                 if r["kind"] == "selection" and r["k"] == 4)
        self.assertEqual(pick(rows), pick(single))

    def test_test_split_is_refused(self):
        with self.assertRaises(ValueError):
            study.prepare({"reference_config": "configs/alanine_dipeptide/experiment.toml", "evaluation": {"heldout_split": "test", "heldout_stride": 10}})

    def test_protocol_seed_sets_are_disjoint_and_default_protocol_loads(self):
        proto = sel_config.load()
        self.assertNotEqual(proto["pilot"]["seed_base"], proto["confirmatory"]["seed_base"])
        pilot_seeds = set(range(proto["pilot"]["seed_base"], proto["pilot"]["seed_base"] + proto["pilot"]["n_pools"]))
        conf_seeds = set(range(proto["confirmatory"]["seed_base"], proto["confirmatory"]["seed_base"] + proto["confirmatory"]["primary"]["n_pools"]))
        self.assertFalse(pilot_seeds & conf_seeds)
        self.assertEqual(proto["statistics"]["equivalence_margin"], 0.10)
        self.assertIn(proto["status"], ("pilot", "frozen"))


@unittest.skipIf(pd is None, "needs pandas")
class SummaryTest(unittest.TestCase):
    def frame(self):
        rng = np.random.default_rng(0)
        rows = []
        for pool_id in range(30):
            for sel, base in (("a", 0.8), ("b", 0.4), ("c", 1.0)):
                for fs in range(2):
                    rows.append({"pool": pool_id, "alpha_l_fraction": 0.05, "k": 5, "features": "F-tor", "selector": sel,
                                 "flow_seed": fs, "seconds": 0.1, "crr_recall": float(rng.random() < base),
                                 "coverage_rmsd_mean_nm": 0.03, "coverage_rmsd_p95_nm": 0.05, "feature_coverage": 0.5,
                                 "hit_alpha_R": 1.0, "hit_beta_C7eq": 1.0})
        return pd.DataFrame(rows)

    def test_flow_seeds_are_averaged_within_pool(self):
        pp = summary.per_pool(self.frame())
        self.assertEqual(len(pp), 30 * 3)

    def test_floor_ceiling_and_contrast_direction(self):
        pp = summary.per_pool(self.frame())
        fc = summary.floor_ceiling(pp)[0.05]
        self.assertIn("c", fc["ceiling"])
        self.assertFalse(fc["all_at_extreme"])
        res = summary.contrasts(pp, "crr_recall", [["a", "b"], ["a", "c"]], 0.05, n_boot=2000)
        self.assertGreater(res[0]["mean"], 0)
        self.assertLess(res[1]["mean"], 0)
        self.assertTrue(all(r["p_holm"] >= r["p"] - 1e-12 for r in res))


if __name__ == "__main__":
    unittest.main()
