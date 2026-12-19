import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from protein_md import config as root_config
from protein_md.selection import config as sel_config
from protein_md.selection import confirmatory

SELECTORS = ["random", "pca_kmeans", "gmm", "farthest_point", "flow_guided"]
needs_reference = unittest.skipUnless(root_config.path("results/alanine_dipeptide/reference/traj_00.npz").exists(),
                                      "git-ignored reference trajectories missing (python -m protein_md bg reference)")


def synthetic(protocol, probs, n_pools=60, seed=0, rho=0.0):
    """Per-pool rows for the primary cell and the consistency k; probs maps selector -> hit probability."""
    rng = np.random.default_rng(seed)
    prim, rows = protocol["confirmatory"]["primary"], []
    for k in [prim["k"], *protocol["confirmatory"]["consistency_k"]]:
        for pool in range(n_pools):
            shared = rng.random()
            for s in SELECTORS:
                u = rho * shared + (1 - rho) * rng.random()
                rows.append({"pool": pool, "alpha_l_fraction": prim["alpha_l_fraction"], "k": k,
                             "features": prim["features"], "selector": s, "crr_recall": float(u < probs[s])})
    return pd.DataFrame(rows)


class ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.proto = sel_config.load()

    def test_cells_cover_the_grid(self):
        self.assertIn(self.proto["status"], ("pilot", "frozen"))
        cs = confirmatory.cells(self.proto)
        self.assertEqual(cs[0]["role"], "primary")
        self.assertEqual(cs[0]["n_pools"], 320)
        grid = len(self.proto["features"]["full"]) * len(self.proto["pool"]["alpha_l_fractions_full"])
        self.assertEqual(len(cs), grid)
        self.assertEqual(len({(c["features"], c["alpha_l_fraction"]) for c in cs}), grid)

    def test_four_declared_contrasts_include_random(self):
        self.assertEqual(len(self.proto["statistics"]["contrasts"]), 4)
        self.assertIn(["flow_guided", "random"], self.proto["statistics"]["contrasts"])

    def test_runner_refuses_an_unfrozen_protocol(self):
        unfrozen = copy.deepcopy(self.proto)
        unfrozen["status"] = "pilot"
        with tempfile.TemporaryDirectory() as d, self.assertRaises(PermissionError):
            confirmatory.run(unfrozen, out=Path(d))

    def test_validation_rejects_inconsistent_protocols(self):
        for edit in (lambda c: c["confirmatory"]["primary"].update(k=3),
                     lambda c: c["confirmatory"].update(consistency_k=[5, 8]),
                     lambda c: c["statistics"].update(equivalence_pair=["flow_guided", "kde_inverse"]),
                     lambda c: c["statistics"].update(sensitivity_margins=[0.10]),
                     lambda c: c["statistics"].update(bootstrap_seed="0"),
                     lambda c: c["statistics"].update(contrasts=c["statistics"]["contrasts"][:2] * 2),
                     lambda c: c.update(status="frozen") or c["statistics"].update(equivalence_margin="unset")):
            bad = copy.deepcopy(self.proto)
            edit(bad)
            with self.assertRaises(ValueError):
                sel_config.validate(bad)

    def test_time_estimate_scales_with_pools(self):
        h = confirmatory.estimate_hours(self.proto, 20.0, 2)
        self.assertAlmostEqual(h, sum(c["n_pools"] for c in confirmatory.cells(self.proto)) * 10.0 / 3600)


class AnalysisTest(unittest.TestCase):
    def setUp(self):
        self.proto = sel_config.load()

    def test_pilot_like_truth_gives_a_negative_result(self):
        pp = synthetic(self.proto, {"random": 0.1, "pca_kmeans": 1.0, "gmm": 0.7, "farthest_point": 1.0, "flow_guided": 0.12}, 200)
        res = confirmatory.analyze(pp, self.proto, n_boot=1000)
        self.assertFalse(res["positive_criterion"]["positive"])
        rows = {r["b"]: r for r in res["primary_cell"]["5"]["contrasts"]}
        self.assertEqual(rows["gmm"]["verdict"], "flow lower")
        self.assertEqual(rows["random"]["verdict"], "no difference detected")
        self.assertEqual(len(res["primary_cell"]), 3)

    def test_superior_flow_is_detected_and_holm_is_over_four(self):
        pp = synthetic(self.proto, {"random": 0.1, "pca_kmeans": 0.5, "gmm": 0.5, "farthest_point": 0.5, "flow_guided": 0.95}, 120)
        res = confirmatory.analyze(pp, self.proto, n_boot=1000)
        self.assertTrue(res["positive_criterion"]["positive"])
        fam = res["primary_cell"]["5"]["contrasts"]
        self.assertEqual(len(fam), 4)
        self.assertTrue(all(r["p_holm"] >= r["p"] for r in fam))

    def test_equivalence_needs_the_ci_inside_the_margin(self):
        same = {"random": 0.3, "pca_kmeans": 1.0, "gmm": 1.0, "farthest_point": 1.0, "flow_guided": 0.3}
        res = confirmatory.analyze(synthetic(self.proto, same, 1500, rho=0.9), self.proto, n_boot=500)
        e = res["equivalence_flow_vs_random"]
        self.assertEqual(e["equivalent"], e["ci95"][0] > -0.10 and e["ci95"][1] < 0.10)
        small = confirmatory.analyze(synthetic(self.proto, same, 20), self.proto, n_boot=500)["equivalence_flow_vs_random"]
        self.assertFalse(small["equivalent"])
        self.assertEqual(small["reading"], "inconclusive")

    def test_equivalence_block_reports_margin_free_quantities_and_the_scope(self):
        probs = {"random": 0.1, "pca_kmeans": 1.0, "gmm": 0.7, "farthest_point": 1.0, "flow_guided": 0.1}
        res = confirmatory.analyze(synthetic(self.proto, probs, 400, rho=0.9), self.proto, n_boot=500, provenance={"x": 1})
        e = res["equivalence_flow_vs_random"]
        self.assertAlmostEqual(e["smallest_margin_declaring_equivalence"], max(abs(e["ci95"][0]), abs(e["ci95"][1])))
        self.assertEqual(e["equivalent"], e["smallest_margin_declaring_equivalence"] < 0.10)
        self.assertEqual(e["equivalent"], e["not_higher_than_margin"] and e["not_lower_than_margin"])
        self.assertTrue(e["lower_margin_exceeds_reference_recall"])
        self.assertGreater(e["flow_recall_at_upper_limit_over_reference_recall"], 0)
        self.assertEqual(res["provenance"], {"x": 1})
        text = " ".join(str(v) for v in res["inference_scope"].values()).lower()
        for phrase in ("conditional", "not independent molecular simulations", "not variation over trajectories"):
            self.assertIn(phrase, text)
        self.assertIn("an independent replication of the pilot", res["inference_scope"]["not_allowed"])

    def test_bootstrap_seed_is_read_from_the_protocol_and_decides_the_p_value(self):
        pp = synthetic(self.proto, {"random": 0.2, "pca_kmeans": 0.5, "gmm": 0.5, "farthest_point": 0.5, "flow_guided": 0.3}, 40)
        a = confirmatory.analyze(pp, self.proto, n_boot=300)
        again = confirmatory.analyze(pp, self.proto, n_boot=300)
        other = copy.deepcopy(self.proto)
        other["statistics"]["bootstrap_seed"] = 7
        b = confirmatory.analyze(pp, other, n_boot=300)
        self.assertEqual(a["primary_cell"], again["primary_cell"])
        self.assertEqual(b["bootstrap_seed"], 7)
        self.assertNotEqual(a["primary_cell"]["5"]["contrasts"][0]["ci95"], b["primary_cell"]["5"]["contrasts"][0]["ci95"])

    def test_false_positive_rate_of_the_family_is_controlled(self):
        hits = 0
        for s in range(60):
            pp = synthetic(self.proto, {x: 0.4 for x in SELECTORS}, 80, seed=s)
            fam = confirmatory.analyze(pp, self.proto, n_boot=300)["primary_cell"]["5"]["contrasts"]
            hits += any(r["verdict"] != "no difference detected" for r in fam)
        self.assertLessEqual(hits / 60, 0.15)


class CliTest(unittest.TestCase):
    def test_plan_runs_nothing_and_analyze_writes_json(self):
        import contextlib
        import io
        import json

        from protein_md.selection import cli

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cli.main(["confirmatory", "--plan"])
        plan = json.loads(buf.getvalue())
        self.assertEqual(plan["jobs"], 320 + 7 * 100)
        proto = sel_config.load()
        rng = np.random.default_rng(0)
        rows = []
        for k in (3, 5, 8):
            for pool in range(40):
                for s in ("random", "pca_kmeans", "gmm", "farthest_point", "flow_guided"):
                    rows.append({"kind": "selection", "pool": pool, "alpha_l_fraction": 0.02, "k": k, "features": "F-tor",
                                 "selector": s, "flow_seed": 0, "seconds": 0.0, "crr_recall": float(rng.random() < 0.3),
                                 "coverage_rmsd_mean_nm": 0.03, "coverage_rmsd_p95_nm": 0.05, "feature_coverage": 1.0,
                                 "hit_alpha_R": 1.0, "hit_beta_C7eq": 1.0})
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "rows_F-tor_p0.02.json").write_text(json.dumps(rows))
            with contextlib.redirect_stdout(io.StringIO()):
                cli.main(["analyze", "--rows", d])
            res = json.loads((Path(d) / "analysis.json").read_text())
        self.assertFalse(res["positive_criterion"]["positive"])
        self.assertEqual(res["protocol_status"], proto["status"])


class FreezeTest(unittest.TestCase):
    def setUp(self):
        self.proto = copy.deepcopy(sel_config.load())
        self.proto["status"] = "frozen"

    def _frozen_copy(self, d):
        path = Path(d) / "protocol.toml"
        text = sel_config.DEFAULT_PROTOCOL.read_text()
        path.write_text(text.replace('status = "pilot"', 'status = "frozen"'))
        return path, sel_config.load(path)

    def test_record_lists_train_and_dev_inputs_and_never_the_test_trajectory(self):
        from protein_md.generative import config as gen_config
        from protein_md.selection import freeze

        cfg = gen_config.load(root_config.path(self.proto["reference_config"]))
        files = [p.name for p in freeze.input_trajectories(cfg)]
        for i in cfg["reference"]["train"] + cfg["reference"]["dev"]:
            self.assertIn(f"traj_{i:02d}.npz", files)
        for i in cfg["reference"]["test"]:
            self.assertFalse(any(f.startswith(f"traj_{i:02d}.") for f in files))

    def test_seed_record_is_disjoint_from_the_pilot_and_fully_determined(self):
        from protein_md.selection import freeze

        a, b = freeze.seed_record(self.proto), freeze.seed_record(self.proto)
        self.assertEqual(a, b)
        self.assertTrue(a["disjoint"])
        self.assertEqual(a["confirmatory_pool_seeds"], [810000, 810319])

    def test_unfrozen_protocol_cannot_be_recorded(self):
        from protein_md.selection import freeze

        unfrozen = copy.deepcopy(self.proto)
        unfrozen["status"] = "pilot"
        with tempfile.TemporaryDirectory() as d, self.assertRaises(PermissionError):
            freeze.write(unfrozen, Path(d) / "r.json")

    @needs_reference
    def test_any_edit_to_a_hashed_file_is_reported_and_blocks_a_run(self):
        from protein_md.selection import freeze

        with tempfile.TemporaryDirectory() as d:
            path, proto = self._frozen_copy(d)
            rec_path = Path(d) / "record.json"
            record = freeze.write(proto, rec_path, path)
            self.assertEqual(freeze.mismatches(record, proto, path), [])
            self.assertFalse(record["test_trajectory"]["opened"])
            self.assertFalse(record["test_trajectory"]["hashed"])
            path.write_text(path.read_text() + "# edited after the freeze\n")
            self.assertEqual(freeze.mismatches(record, proto, path), ["protocol:sha256"])
            with self.assertRaises(PermissionError):
                confirmatory.run(proto, out=Path(d) / "out", freeze_path=rec_path, protocol_path=path)

    def test_run_without_a_record_is_refused(self):
        with tempfile.TemporaryDirectory() as d, self.assertRaises(PermissionError):
            confirmatory.run(self.proto, out=Path(d), freeze_path=Path(d) / "missing.json")


class AlphaLRunsTest(unittest.TestCase):
    def test_visits_are_contiguous_runs_not_frames(self):
        from protein_md.selection import pool

        mask = np.zeros(30, bool)
        mask[[3, 10, 11, 12, 29]] = True
        t = pool.Trajectory(2, np.zeros((30, 1, 3)), np.zeros((30, 2)), {"alpha_L": mask})
        runs = pool.alpha_l_runs({2: t})
        self.assertEqual([(r["start_frame"], r["length_frames"]) for r in runs], [(3, 1), (10, 3), (29, 1)])


try:
    import openmm  # noqa: F401
    import torch  # noqa: F401
    HAVE_BG = True
except ImportError:
    HAVE_BG = False


@needs_reference
@unittest.skipUnless(HAVE_BG, "needs torch and openmm (bg-research)")
class RunnerTest(unittest.TestCase):
    def test_tiny_frozen_run_resumes_and_never_reads_the_test_split(self):
        import json

        from protein_md.selection import freeze

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "protocol.toml"
        path.write_text(sel_config.DEFAULT_PROTOCOL.read_text().replace('status = "pilot"', 'status = "frozen"'))
        proto = sel_config.load(path)
        proto["features"]["full"] = ["F-tor"]
        proto["pool"]["alpha_l_fractions_full"] = [0.02, 0.05]
        proto["pool"]["k_full"] = [3, 5, 8]
        proto["confirmatory"].update(secondary_n_pools=1, flow_seeds=1)
        proto["confirmatory"]["primary"]["n_pools"] = 2
        proto["flow"]["epochs"] = 5
        record = Path(tmp.name) / "record.json"
        freeze.write(proto, record, path)
        with tempfile.TemporaryDirectory() as d:
            out = confirmatory.run(proto, workers=1, out=Path(d), freeze_path=record, protocol_path=path)
            first = {f.name: f.stat().st_mtime_ns for f in out.glob("rows_*.json")}
            self.assertEqual(len(first), 2)
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertFalse(manifest["test_trajectory_read"])
            self.assertEqual(manifest["post_run_mismatches"], [])
            self.assertEqual(set(manifest["rows_sha256"]), set(first))
            self.assertGreaterEqual(len(manifest["alpha_l_source"]["visits"]), 1)
            confirmatory.run(proto, workers=1, out=Path(d), freeze_path=record, protocol_path=path)
            self.assertEqual(first, {f.name: f.stat().st_mtime_ns for f in out.glob("rows_*.json")})
            pp = confirmatory.load_per_pool(out)
            self.assertEqual(sorted(pp.k.unique()), [3, 5, 8])
            self.assertEqual(pp[pp.alpha_l_fraction == 0.02].pool.nunique(), 2)


if __name__ == "__main__":
    unittest.main()
