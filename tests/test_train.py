import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

try:
    import torch
    from protein_md.generative import train
    from protein_md.generative.internal import InternalCoordinates, build_zmatrix
    from test_model import BONDS, toy_internal
except ImportError:
    torch = None


class QuadraticEnergy:
    """Stand-in for OpenMMEnergy: harmonic well around the origin."""

    def evaluate(self, x):
        return 0.5 * 50.0 * (x**2).sum((1, 2)), 50.0 * x


def make_cfg(tmp: str, epochs: int) -> dict:
    return {"model": {"n_layers": 2, "hidden": 16, "seed": 0},
            "reference": {"train": [], "dev": [], "test": [], "output_dir": tmp},
            "train": {"output_dir": tmp, "batch_size": 64, "seed": 0,
                      "nll": {"epochs": epochs, "lr": 1e-3, "weight_decay": 0.0, "patience": 50},
                      "mixed": {"iterations": 6, "lr": 1e-4, "batch_size": 16, "nll_weight": 1.0, "kl_weight": 0.1,
                                "energy_cap": 100.0, "log_every": 3}}}


def toy_data():
    zm = build_zmatrix(BONDS, 7)
    data = toy_internal(InternalCoordinates(zm), n=640)
    return zm, data[:512], data[512:]


def epochs_of(path: Path) -> list[dict]:
    return [r for r in map(json.loads, path.read_text().splitlines()) if r.get("event") == "epoch"]


@unittest.skipIf(torch is None, "torch not installed")
class TrainingTest(unittest.TestCase):
    def test_resume_after_interruption_matches_uninterrupted_run(self):
        zm, tr, dev = toy_data()
        with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
            cfg_a, cfg_b = make_cfg(a, 4), make_cfg(b, 4)
            train.fit_nll(cfg_a, train.build_model(cfg_a, zm, tr), tr, dev)
            real_nll, calls = train.nll, {"n": 0}

            def flaky(*args, **kwargs):
                calls["n"] += 1
                if calls["n"] == 3:
                    raise KeyboardInterrupt
                return real_nll(*args, **kwargs)

            with mock.patch.object(train, "nll", flaky):
                with self.assertRaises(KeyboardInterrupt):
                    train.fit_nll(cfg_b, train.build_model(cfg_b, zm, tr), tr, dev)
            self.assertFalse((Path(b) / "nll" / "complete.json").exists())
            train.fit_nll(cfg_b, train.build_model(cfg_b, zm, tr), tr, dev)
            ea, eb = epochs_of(Path(a) / "nll" / "log.jsonl"), epochs_of(Path(b) / "nll" / "log.jsonl")
            self.assertEqual([e["epoch"] for e in eb], [1, 2, 3, 4])
            np.testing.assert_allclose([e["dev_nll"] for e in ea], [e["dev_nll"] for e in eb], rtol=1e-10)

    def test_best_checkpoint_loads_and_reproduces_dev_nll(self):
        zm, tr, dev = toy_data()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp, 3)
            best = train.fit_nll(cfg, train.build_model(cfg, zm, tr), tr, dev)
            ckpt = torch.load(best, weights_only=False)
            model = train.InternalFlow(zm, tr, 2, 16)
            model.load_state_dict(ckpt["model"])
            self.assertAlmostEqual(train.nll(model, dev), ckpt["dev_nll"], places=10)
            self.assertLess(ckpt["dev_nll"], train.nll(train.build_model(cfg, zm, tr), dev))

    def test_mixed_training_runs_with_gradient_from_energy(self):
        zm, tr, dev = toy_data()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = make_cfg(tmp, 2)
            model = train.build_model(cfg, zm, tr)
            final = train.fit_mixed(cfg, model, tr, QuadraticEnergy())
            self.assertTrue(final.exists())
            rows = [json.loads(line) for line in (Path(tmp) / "mixed" / "log.jsonl").read_text().splitlines()]
            self.assertTrue(all(np.isfinite(r["kl"]) for r in rows if r.get("event") == "iteration"))
            self.assertTrue((Path(tmp) / "mixed" / "complete.json").exists())


if __name__ == "__main__":
    unittest.main()
