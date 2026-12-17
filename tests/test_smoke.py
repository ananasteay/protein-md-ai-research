import unittest

from protein_md import cli, config, smoke

try:
    from protein_md.generative import config as bg_config
except ImportError:
    bg_config = None


class SmokeTest(unittest.TestCase):
    def test_checkout_is_detected(self):
        config.require_checkout()

    def test_smoke_is_dispatched(self):
        self.assertIn("smoke", cli.COMMAND_GROUPS)

    @unittest.skipIf(bg_config is None, "needs the bg-research environment")
    def test_tiny_config_is_a_valid_experiment(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as tmp:
            bg_config.validate(smoke.tiny_config(Path(tmp)))
