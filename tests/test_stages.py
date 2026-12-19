import copy
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gmx_fixtures import write_validated_system_json
from protein_md.gromacs import config, stages

EM_LOG = "Steepest Descents converged to Fmax < 1000 in 850 steps\nFinished mdrun on rank 0\n"
MD_LOG = "Performance:       42.5        0.565\nFinished mdrun on rank 0\n"


class FakeGmx:
    """Stands in for gmx: grompp creates a tpr, mdrun writes the log/outputs a real run would."""

    def __init__(self, log_text: str, returncode: int = 0, interrupted: bool = False):
        self.log_text, self.returncode, self.interrupted = log_text, returncode, interrupted
        self.mdrun_calls = []

    def version(self):
        return "fake"

    def run(self, args, cwd, log, stdin=None):
        Path(args[args.index("-o") + 1]).write_bytes(b"tpr")

    def mdrun(self, args, cwd, log):
        self.mdrun_calls.append(list(args))
        name = args[args.index("-deffnm") + 1]
        (cwd / f"{name}.log").write_text(self.log_text if not self.interrupted else "partial\n")
        (cwd / f"{name}.cpt").write_bytes(b"cpt")
        if self.returncode == 0 and not self.interrupted:
            (cwd / f"{name}.gro").write_text("gro")
        return self.returncode, self.interrupted


class StageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        cfg = config.load_protocol()
        cfg = copy.deepcopy(cfg)
        cfg["system"]["output_dir"] = str(root / "system")
        cfg["system"]["approved"] = True
        cfg["run"]["output_dir"] = str(root / "run")
        self.cfg, self.root = cfg, root
        (root / "system").mkdir()
        (root / "system" / "topol.top").write_text("top")
        (root / "system" / "solv_ions.gro").write_text("gro")
        write_validated_system_json(root / "system")
        patcher = mock.patch.object(stages, "record_dir", return_value=root / "records")
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.tmp.cleanup)

    def test_parsers(self):
        self.assertEqual(stages.parse_ns_per_day(MD_LOG), 42.5)
        self.assertIsNone(stages.parse_ns_per_day("no performance line"))
        self.assertTrue(stages.EM_CONVERGED.search(EM_LOG))

    def test_unapproved_system_is_refused(self):
        self.cfg["system"]["approved"] = False
        with self.assertRaises(PermissionError):
            stages.run_stage(self.cfg, FakeGmx(EM_LOG), "em", 4)

    def test_em_success_writes_completion_marker_and_record(self):
        self.assertTrue(stages.run_stage(self.cfg, FakeGmx(EM_LOG), "em", 4))
        self.assertTrue(stages.is_complete(self.cfg, "em"))
        self.assertEqual(len(list((self.root / "records" / "runs").glob("*-em.json"))), 1)

    def test_em_without_convergence_is_not_complete(self):
        self.assertFalse(stages.run_stage(self.cfg, FakeGmx("Finished mdrun\n"), "em", 4))
        self.assertFalse(stages.is_complete(self.cfg, "em"))

    def test_next_stage_requires_previous_completion(self):
        with self.assertRaisesRegex(RuntimeError, "must complete"):
            stages.run_stage(self.cfg, FakeGmx(MD_LOG), "nvt", 4, replica=1)

    def test_interrupted_run_resumes_from_checkpoint(self):
        stages.run_stage(self.cfg, FakeGmx(EM_LOG, interrupted=True), "em", 4)
        self.assertFalse(stages.is_complete(self.cfg, "em"))
        resumed = FakeGmx(EM_LOG)
        self.assertTrue(stages.run_stage(self.cfg, resumed, "em", 4))
        self.assertIn("-cpi", resumed.mdrun_calls[0])

    def test_changed_inputs_block_resume_until_restart(self):
        stages.run_stage(self.cfg, FakeGmx(EM_LOG, interrupted=True), "em", 4)
        (self.root / "system" / "topol.top").write_text("changed")
        write_validated_system_json(self.root / "system")
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            stages.run_stage(self.cfg, FakeGmx(EM_LOG), "em", 4)
        self.assertTrue(stages.run_stage(self.cfg, FakeGmx(EM_LOG), "em", 4, restart=True))
        self.assertEqual(len(list((self.root / "run").glob("em.attempt-*"))), 1)

    def test_equilibration_passes_restraint_reference_and_checkpoint_to_grompp(self):
        em = stages.stage_dir(self.cfg, "em")
        em.mkdir(parents=True)
        (em / "complete.json").write_text("{}")
        (em / "em.gro").write_text("gro")
        args = stages.grompp_args(self.cfg, "nvt", Path("nvt.tpr"), 1)
        self.assertIn("-r", args)
        self.assertNotIn("-t", args)
        nvt = stages.stage_dir(self.cfg, "nvt", 1)
        nvt.mkdir(parents=True)
        (nvt / "nvt.gro").write_text("gro")
        (nvt / "nvt.cpt").write_text("cpt")
        args = stages.grompp_args(self.cfg, "npt", Path("npt.tpr"), 1)
        self.assertEqual(args[args.index("-t") + 1], nvt / "nvt.cpt")
