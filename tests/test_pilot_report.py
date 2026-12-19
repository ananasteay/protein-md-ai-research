import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from protein_md.selection import pilot_report


def fake_rows(path: Path, feat: str, p: float, n_pools: int = 12, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for pool in range(n_pools):
        for sel, prob in (("random", 0.2), ("flow_guided", 0.3), ("gmm", 0.7), ("pca_kmeans", 0.9), ("farthest_point", 1.0),
                          ("kde_inverse", 1.0), ("flow_kcenter", 0.5)):
            for fs in range(2 if sel.startswith("flow") else 1):
                rows.append({"kind": "selection", "pool": pool, "alpha_l_fraction": p, "k": 5, "features": feat,
                             "selector": sel, "flow_seed": fs, "seconds": 0.0, "crr_recall": float(rng.random() < prob),
                             "coverage_rmsd_mean_nm": 0.03, "coverage_rmsd_p95_nm": 0.05, "feature_coverage": 1.0,
                             "hit_alpha_R": 1.0, "hit_beta_C7eq": 1.0})
    path.mkdir(parents=True)
    (path / "rows.json").write_text(json.dumps(rows))


class PilotReportTest(unittest.TestCase):
    def test_random_recall_hypergeometric(self):
        self.assertAlmostEqual(pilot_report.random_recall(500, 10, 5), 1 - (490 / 500) * (489 / 499) * (488 / 498)
                               * (487 / 497) * (486 / 496))
        self.assertEqual(pilot_report.random_recall(10, 10, 3), 1.0)

    def test_report_runs_and_rejects_duplicates(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            fake_rows(d / "a", "F-tor", 0.02)
            fake_rows(d / "b", "F-dist", 0.02, seed=1)
            res = pilot_report.report([d / "a", d / "b"], d / "out", margin=0.1, n_boot=200)
            self.assertEqual(res["n_pools"], 12)
            self.assertIn("F-tor|0.02", res["contrasts"])
            row = res["contrasts"]["F-tor|0.02"]["planned"][1]
            self.assertEqual((row["a"], row["b"]), ("flow_guided", "gmm"))
            self.assertLess(row["mean"], 0)
            fe = {r["selector"]: r for r in res["feature_effect"]["0.02"]}
            self.assertLess(fe["gmm"]["n_pools"], 13)
            with self.assertRaises(ValueError):
                pilot_report.combine([d / "a", d / "a"])


if __name__ == "__main__":
    unittest.main()
