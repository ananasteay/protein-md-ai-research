import tomllib
import unittest

from protein_md.analysis import cli


class ReplicaPathTest(unittest.TestCase):
    def test_config_paths_follow_the_replica_layout_of_the_run_stage(self):
        with open(cli.DEFAULT_CONFIG, "rb") as f:
            cfg = tomllib.load(f)
        cfg = cli.expand_replica(cfg, 3)
        self.assertEqual(cfg["input"]["topology"], "results/factor_xa/replicas/r03/md/md.gro")
        self.assertEqual(cfg["input"]["trajectory"], "results/factor_xa/replicas/r03/md/md.xtc")
        self.assertEqual(cfg["output"]["dir"], "results/factor_xa/analysis/r03")

    def test_expansion_does_not_mutate_the_loaded_config(self):
        cfg = {"input": {"topology": "a/r{replica:02d}", "trajectory": "b/r{replica:02d}"}, "output": {"dir": "c/r{replica:02d}"}}
        cli.expand_replica(cfg, 2)
        self.assertIn("{replica", cfg["input"]["topology"])


class ParserTest(unittest.TestCase):
    def test_replica_is_accepted_before_or_after_the_subcommand(self):
        p = cli.build_parser()
        self.assertEqual(p.parse_args(["ca-site", "--replica", "3"]).replica, 3)
        self.assertEqual(p.parse_args(["--replica", "2", "run"]).replica, 2)
        self.assertEqual(p.parse_args(["run"]).replica, 1)


if __name__ == "__main__":
    unittest.main()
