import ast
import json
import os
import re
import tempfile
import unittest
from unittest import mock
from pathlib import Path

try:
    from protein_md import notebook
except ImportError:
    notebook = None

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))


def cells(path):
    return json.loads(path.read_text())["cells"]


class NotebookStructureTest(unittest.TestCase):
    def test_notebooks_present(self):
        self.assertGreaterEqual(len(NOTEBOOKS), 5)

    def test_executed_without_errors(self):
        for path in NOTEBOOKS:
            for i, cell in enumerate(c for c in cells(path) if c["cell_type"] == "code"):
                with self.subTest(notebook=path.name, cell=i):
                    self.assertIsNotNone(cell["execution_count"], "cell was never executed")
                    self.assertFalse([o for o in cell["outputs"] if o["output_type"] == "error"])

    def test_code_cells_parse_and_have_no_placeholders(self):
        for path in NOTEBOOKS:
            for cell in cells(path):
                text = "".join(cell["source"])
                with self.subTest(notebook=path.name):
                    self.assertNotIn("filled after execution", text)
                    if cell["cell_type"] == "code":
                        ast.parse("\n".join(l for l in text.splitlines() if not l.lstrip().startswith(("%", "!"))))

    def test_precomputed_artifacts_exist(self):
        for path in NOTEBOOKS:
            for cell in cells(path):
                for ref in re.findall(r"experiments/[\w./-]+\.(?:jsonl|json)", "".join(cell["source"])):
                    with self.subTest(notebook=path.name, ref=ref):
                        self.assertTrue((ROOT / ref).exists())

    def test_outputs_fit_github_preview(self):
        for path in NOTEBOOKS:
            self.assertLess(path.stat().st_size, 2_000_000, path.name)


@unittest.skipIf(notebook is None, "needs the bg-research environment (matplotlib, openmm, torch)")
class NotebookSupportTest(unittest.TestCase):
    def test_load_precomputed_reports_hash(self):
        data = notebook.load_precomputed("experiments/alanine_dipeptide/baselines/series_B_12traj/evaluation.json")
        self.assertIsInstance(data, dict)

    def test_missing_precomputed_raises(self):
        with self.assertRaises(FileNotFoundError):
            notebook.load_precomputed("experiments/does_not_exist.json")

    def test_describe_artifact(self):
        with tempfile.NamedTemporaryFile() as f:
            f.write(b"abc"); f.flush()
            info = notebook.describe_artifact(Path(f.name))
        self.assertEqual(info["bytes"], 3)

    def test_config_redirects_training_outputs(self):
        cfg = notebook.load_config()
        self.assertIn("notebooks", str(cfg["train"]["output_dir"]))


if __name__ == "__main__":
    unittest.main()

    def test_switch_reads_environment(self):
        with mock.patch.dict(os.environ, {"PROTEIN_MD_TEST_SWITCH": "1"}):
            self.assertTrue(notebook.switch("PROTEIN_MD_TEST_SWITCH"))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("PROTEIN_MD_TEST_SWITCH", None)
            self.assertFalse(notebook.switch("PROTEIN_MD_TEST_SWITCH"))

    def test_missing_reference_is_never_generated_implicitly(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"reference": {"output_dir": tmp, "n_trajectories": 2, "production_ps": 1}}
            with self.assertRaises(FileNotFoundError) as ctx:
                notebook.ensure_reference(cfg)
            self.assertIn("PROTEIN_MD_GENERATE_REFERENCE", str(ctx.exception))
