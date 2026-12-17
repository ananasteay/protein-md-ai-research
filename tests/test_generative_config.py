import copy
import unittest

from protein_md import config
from protein_md.generative import config as bg_config


class ConfigValidationTest(unittest.TestCase):
    def setUp(self):
        self.cfg = bg_config.load(config.path("configs/alanine_dipeptide/experiment.toml"))

    def test_shipped_configs_are_valid(self):
        for name in ("experiment.toml", "experiment_4traj.toml"):
            bg_config.load(config.path(f"configs/alanine_dipeptide/{name}"))

    def test_overlapping_splits_are_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["reference"]["test"] = [cfg["reference"]["train"][0]]
        with self.assertRaises(ValueError):
            bg_config.validate(cfg)

    def test_out_of_range_index_is_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["reference"]["dev"] = [cfg["reference"]["n_trajectories"]]
        with self.assertRaises(ValueError):
            bg_config.validate(cfg)

    def test_empty_split_is_rejected(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["reference"]["dev"] = []
        with self.assertRaises(ValueError):
            bg_config.validate(cfg)


if __name__ == "__main__":
    unittest.main()
