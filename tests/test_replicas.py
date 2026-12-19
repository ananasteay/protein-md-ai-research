import copy
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gmx_fixtures import write_validated_system_json
from protein_md.gromacs import cli, config, mdp, stages

EM_LOG = "Steepest Descents converged to Fmax < 1000 in 850 steps\nFinished mdrun on rank 0\n"
MD_LOG = "Performance:       42.5        0.565\nFinished mdrun on rank 0\n"
GROMPP_LOG = "Number of degrees of freedom in T-Coupling group Protein is 11071.59\n" \
             "Number of degrees of freedom in T-Coupling group non-Protein is 70428.41\n"


class FakeGmx:
    def __init__(self, log_text: str = MD_LOG, interrupted: bool = False):
        self.log_text, self.interrupted = log_text, interrupted
        self.grompp_calls, self.mdrun_calls = [], []

    def version(self):
        return "fake"

    def run(self, args, cwd, log, stdin=None):
        self.grompp_calls.append([str(a) for a in args])
        Path(args[args.index("-o") + 1]).write_bytes(b"tpr")
        Path(log).write_text(GROMPP_LOG)

    def mdrun(self, args, cwd, log):
        self.mdrun_calls.append(list(args))
        name = args[args.index("-deffnm") + 1]
        (cwd / f"{name}.log").write_text("partial\n" if self.interrupted else self.log_text)
        (cwd / f"{name}.cpt").write_bytes(b"cpt-" + str(len(self.mdrun_calls)).encode())
        if not self.interrupted:
            (cwd / f"{name}.gro").write_text("gro")
        return 0, self.interrupted


class ReplicaTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = copy.deepcopy(config.load_protocol())
        self.cfg["system"].update(output_dir=str(self.root / "system"), approved=True)
        self.cfg["run"]["output_dir"] = str(self.root / "run")
        system = self.root / "system"
        system.mkdir()
        (system / "topol.top").write_text("top")
        (system / "solv_ions.gro").write_text("gro")
        write_validated_system_json(system)
        em = stages.stage_dir(self.cfg, "em")
        em.mkdir(parents=True)
        (em / "complete.json").write_text("{}")
        (em / "em.gro").write_text("gro")
        patcher = mock.patch.object(stages, "record_dir", return_value=self.root / "records")
        patcher.start()
        self.addCleanup(patcher.stop)

    def nvt(self, replica, gmx=None, **kw):
        gmx = gmx or FakeGmx()
        return stages.run_stage(self.cfg, gmx, "nvt", 4, replica=replica, **kw), gmx


class ReplicaIsolationTest(ReplicaTestCase):
    def test_replicas_write_to_separate_directories_and_share_only_em(self):
        self.assertTrue(self.nvt(1)[0])
        self.assertFalse(stages.is_complete(self.cfg, "nvt", 2))
        self.assertTrue(self.nvt(2)[0])
        d1, d2 = stages.stage_dir(self.cfg, "nvt", 1), stages.stage_dir(self.cfg, "nvt", 2)
        self.assertNotEqual(d1, d2)
        self.assertEqual(d1.parent.name, "r01")
        self.assertEqual(d2.parent.name, "r02")
        self.assertEqual(stages.stage_dir(self.cfg, "em", 1), stages.stage_dir(self.cfg, "em", 2))
        self.assertTrue(set(p.name for p in d1.iterdir()) == set(p.name for p in d2.iterdir()))
        self.assertEqual({p.name for p in (self.root / "run" / "replicas").iterdir()}, {"r01", "r02"})

    def test_per_replica_stage_requires_replica_and_rejects_unknown_ids(self):
        with self.assertRaisesRegex(ValueError, "per-replica"):
            stages.stage_dir(self.cfg, "nvt")
        with self.assertRaisesRegex(ValueError, "not defined"):
            stages.stage_dir(self.cfg, "nvt", 99)

    def test_next_stage_follows_its_own_replica_only(self):
        self.nvt(1)
        with self.assertRaisesRegex(RuntimeError, "must complete"):
            stages.run_stage(self.cfg, FakeGmx(), "npt", 4, replica=2)
        self.assertTrue(stages.run_stage(self.cfg, FakeGmx(), "npt", 4, replica=1))
        args = stages.grompp_args(self.cfg, "npt", Path("x.tpr"), 1)
        self.assertEqual(args[args.index("-t") + 1], stages.stage_dir(self.cfg, "nvt", 1) / "nvt.cpt")

    def test_interrupting_one_replica_leaves_the_other_untouched(self):
        self.nvt(1, FakeGmx(interrupted=True))
        fresh = FakeGmx()
        self.nvt(2, fresh)
        self.assertNotIn("-cpi", fresh.mdrun_calls[0])
        self.assertFalse(stages.is_complete(self.cfg, "nvt", 1))

    def test_records_name_the_replica(self):
        self.nvt(2)
        files = list((self.root / "records" / "runs").glob("*-nvt-r02.json"))
        self.assertEqual(len(files), 1)
        self.assertEqual(json.loads(files[0].read_text())["replica"], 2)

    def test_approval_gate_still_blocks_every_replica(self):
        self.cfg["system"]["approved"] = False
        with self.assertRaises(PermissionError):
            self.nvt(1)
        self.assertFalse((self.root / "run" / "replicas").exists())


class SeedHandlingTest(ReplicaTestCase):
    def seeds(self, replica, name="nvt"):
        return {k: v for k, v in mdp.parse(stages.rendered_mdp(self.cfg, name, replica)).items() if k.endswith("seed")}

    def test_velocity_seed_comes_from_protocol_and_is_distinct_per_replica(self):
        gen = [self.seeds(r)["gen_seed"] for r in (1, 2, 3)]
        self.assertEqual(gen, [str(s) for s in self.cfg["replicas"]["gen_seeds"]])
        self.assertEqual(len(set(gen)), 3)

    def test_no_dynamic_stage_is_left_with_a_random_seed(self):
        for name in ("nvt", "npt", "md"):
            seeds = self.seeds(1, name)
            self.assertEqual(set(seeds), {"gen_seed", "ld_seed"}, name)
            self.assertTrue(all(int(v) > 0 for v in seeds.values()), name)

    def test_minimisation_has_no_seeds(self):
        self.assertEqual(mdp.parse(stages.rendered_mdp(self.cfg, "em", None)).keys() & {"gen_seed", "ld_seed"}, set())

    def test_thermostat_seeds_differ_by_replica_and_stage_and_are_reproducible(self):
        ld = {(r, n): stages.ld_seed(self.cfg, r, n) for r in (1, 2) for n in ("nvt", "npt", "md")}
        self.assertEqual(len(set(ld.values())), 6)
        self.assertEqual(ld, {(r, n): stages.ld_seed(self.cfg, r, n) for r in (1, 2) for n in ("nvt", "npt", "md")})
        self.assertTrue(all(0 < v < 2**31 - 1 for v in ld.values()))

    def test_seeds_are_recorded_in_every_artifact(self):
        self.nvt(2)
        sd = stages.stage_dir(self.cfg, "nvt", 2)
        expected = {"gen_seed": stages.gen_seed(self.cfg, 2), "ld_seed": stages.ld_seed(self.cfg, 2, "nvt")}
        self.assertEqual(json.loads((sd / "inputs.json").read_text())["overrides"], expected)
        self.assertEqual(json.loads((sd / "complete.json").read_text())["seeds"], expected)
        self.assertEqual(mdp.parse((sd / "nvt.mdp").read_text())["gen_seed"], str(expected["gen_seed"]))
        meta = json.loads((sd.parent / "replica.json").read_text())
        self.assertEqual(meta["gen_seed"], expected["gen_seed"])
        self.assertEqual(meta["ld_seeds"]["nvt"], expected["ld_seed"])
        self.assertEqual(set(meta["ld_seeds"]), {"nvt", "npt", "md"})
        self.assertIn("protocol_sha256", meta)

    def test_rendering_replaces_a_seed_that_is_already_in_the_source(self):
        text = mdp.render("gen_vel = yes\ngen-seed = -1 ; random\ndt = 0.002\n", {"gen_seed": 5})
        params = mdp.parse(text)
        self.assertEqual(params["gen_seed"], "5")
        self.assertEqual([l for l in text.splitlines() if "seed" in l.split(";")[0]], ["gen_seed                = 5"])

    def test_changed_protocol_seeds_cannot_reuse_an_existing_replica(self):
        self.nvt(1)
        self.cfg["replicas"]["gen_seeds"][0] += 1
        with self.assertRaisesRegex(RuntimeError, "gen_seed"):
            stages.ensure_replica(self.cfg, FakeGmx(), 1)

    def test_approving_the_protocol_does_not_change_its_digest(self):
        before = stages.protocol_digest(self.cfg)
        self.cfg["system"]["approved"] = not self.cfg["system"]["approved"]
        self.assertEqual(stages.protocol_digest(self.cfg), before)
        self.cfg["system"]["salt_molar"] = 0.2
        self.assertNotEqual(stages.protocol_digest(self.cfg), before)

    def test_seeds_must_be_distinct_integers(self):
        text = config.DEFAULT_PROTOCOL.read_text()
        for bad in ("[1, 1]", "[]", "[1.5]", "[0]", "[2147483647]"):
            path = self.root / "bad.toml"
            path.write_text(re.sub(r"gen_seeds = \[.*\]", f"gen_seeds = {bad}", text))
            with self.assertRaisesRegex(ValueError, "gen_seeds"):
                config.load_protocol(path)


class ProductionLengthTest(ReplicaTestCase):
    def test_length_sets_nsteps_for_production_only(self):
        params = mdp.parse(stages.rendered_mdp(self.cfg, "md", 1, 5.0))
        self.assertEqual(params["nsteps"], "2500000")
        with self.assertRaisesRegex(ValueError, "production"):
            stages.rendered_mdp(self.cfg, "nvt", 1, 5.0)

    def test_length_must_be_a_whole_number_of_steps(self):
        with self.assertRaises(ValueError):
            mdp.nsteps_for_length({"dt": "0.002"}, 0.0000015)
        self.assertEqual(mdp.nsteps_for_length({"dt": "0.002"}, 100), 50_000_000)

    def test_without_length_the_mdp_default_is_unchanged(self):
        source = stages.source_params(self.cfg, "md")
        self.assertEqual(mdp.parse(stages.rendered_mdp(self.cfg, "md", 1))["nsteps"], source["nsteps"])

    def test_changing_length_after_start_requires_restart(self):
        for name in ("nvt", "npt"):
            self.assertTrue(stages.run_stage(self.cfg, FakeGmx(), name, 4, replica=1))
        stages.run_stage(self.cfg, FakeGmx(interrupted=True), "md", 4, replica=1, length_ns=2.0)
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            stages.run_stage(self.cfg, FakeGmx(), "md", 4, replica=1, length_ns=3.0)


class CheckpointRecoveryTest(ReplicaTestCase):
    def test_resume_uses_checkpoint_and_does_not_regenerate_inputs(self):
        first = FakeGmx(interrupted=True)
        self.nvt(1, first)
        sd = stages.stage_dir(self.cfg, "nvt", 1)
        tpr, mdp_text, state = (sd / "nvt.tpr").read_bytes(), (sd / "nvt.mdp").read_text(), (sd / "inputs.json").read_text()
        second = FakeGmx()
        ok, _ = self.nvt(1, second)
        self.assertTrue(ok)
        self.assertEqual(second.grompp_calls, [])
        self.assertEqual(second.mdrun_calls[0][second.mdrun_calls[0].index("-cpi") + 1], "nvt.cpt")
        self.assertEqual((sd / "nvt.tpr").read_bytes(), tpr)
        self.assertEqual((sd / "nvt.mdp").read_text(), mdp_text)
        self.assertEqual((sd / "inputs.json").read_text(), state)

    def test_run_records_show_the_resume_and_the_checkpoint_it_started_from(self):
        self.nvt(1, FakeGmx(interrupted=True))
        self.nvt(1)
        files = sorted((self.root / "records" / "runs").glob("*-nvt-r01*.json"))
        first, second = sorted((json.loads(p.read_text()) for p in files), key=lambda r: r["resumed_from_checkpoint"])
        self.assertFalse(first["resumed_from_checkpoint"])
        self.assertIsNone(first["checkpoint_sha256_at_start"])
        self.assertTrue(second["resumed_from_checkpoint"])
        self.assertIsNotNone(second["checkpoint_sha256_at_start"])
        self.assertEqual(first["seeds"], second["seeds"])

    def test_completed_stage_is_not_rerun(self):
        self.nvt(1)
        again = FakeGmx()
        self.assertTrue(self.nvt(1, again)[0])
        self.assertEqual(again.mdrun_calls, [])

    def test_checkpoint_without_tpr_is_refused(self):
        sd = stages.stage_dir(self.cfg, "nvt", 1)
        self.nvt(1, FakeGmx(interrupted=True))
        (sd / "nvt.tpr").unlink()
        with self.assertRaisesRegex(RuntimeError, "checkpoint without tpr"):
            self.nvt(1)

    def test_changed_inputs_block_resume_and_a_modified_topology_blocks_restart(self):
        self.nvt(1, FakeGmx(interrupted=True))
        (self.root / "system" / "topol.top").write_text("changed")
        with self.assertRaisesRegex(RuntimeError, "inputs changed"):
            self.nvt(1)
        with self.assertRaisesRegex(RuntimeError, "changed after `prepare`"):
            self.nvt(1, restart=True)

    def test_restart_keeps_the_same_seeds(self):
        self.nvt(1, FakeGmx(interrupted=True))
        before = (stages.stage_dir(self.cfg, "nvt", 1) / "nvt.mdp").read_text()
        self.nvt(1, restart=True)
        self.assertEqual((stages.stage_dir(self.cfg, "nvt", 1) / "nvt.mdp").read_text(), before)


class AnalysisLayoutTest(unittest.TestCase):
    def test_analysis_inputs_are_where_the_production_stage_writes_them(self):
        import tomllib

        from protein_md import config as root
        from protein_md.analysis import cli as analysis_cli

        cfg = config.load_protocol()
        with open(analysis_cli.DEFAULT_CONFIG, "rb") as f:
            analysis = analysis_cli.expand_replica(tomllib.load(f), 2)
        md_dir = stages.stage_dir(cfg, "md", 2)
        self.assertEqual(root.path(analysis["input"]["topology"]), md_dir / "md.gro")
        self.assertEqual(root.path(analysis["input"]["trajectory"]), md_dir / "md.xtc")


class CommandLineTest(ReplicaTestCase):
    def test_per_replica_stage_without_replica_is_an_error(self):
        with mock.patch.object(cli, "load_protocol", return_value=self.cfg):
            self.assertEqual(cli.main(["run", "nvt", "--ntomp", "2"]), 2)

    def test_unapproved_protocol_is_refused_from_the_command_line(self):
        self.cfg["system"]["approved"] = False
        with mock.patch.object(cli, "load_protocol", return_value=self.cfg):
            self.assertEqual(cli.main(["run", "em", "--ntomp", "2"]), 2)
            self.assertEqual(cli.main(["run", "nvt", "--replica", "1", "--ntomp", "2"]), 2)

    def test_shipped_mdps_validate_whether_or_not_the_protocol_is_approved(self):
        for approved in (False, True):
            cfg = copy.deepcopy(config.load_protocol())
            cfg["system"]["approved"] = approved
            with mock.patch.object(cli, "load_protocol", return_value=cfg):
                self.assertEqual(cli.main(["validate-mdp"]), 0)
                self.assertEqual(cli.main(["status"]), 0)


if __name__ == "__main__":
    unittest.main()


class ValidatedSystemGateTest(unittest.TestCase):
    def test_system_without_topology_checks_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = {"system": {"output_dir": tmp}}
            (Path(tmp) / "system.json").write_text(json.dumps({"topology_fingerprint": "x"}))
            with self.assertRaisesRegex(RuntimeError, "topology_checks"):
                stages.require_validated_system(cfg, None)

    def test_edited_topology_cannot_run(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "topol.top").write_text("[ molecules ]\nSOL 1\n")
            info = {k: {} for k in ("topology_checks", "charge", "calcium_ligand_distances_nm", "compiled_topology", "topology_dependencies")}
            (Path(tmp) / "system.json").write_text(json.dumps({**info, "topology_fingerprint": "stale"}))
            with self.assertRaisesRegex(RuntimeError, "changed"):
                stages.require_validated_system({"system": {"output_dir": tmp}}, None)
