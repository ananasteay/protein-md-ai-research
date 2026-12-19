import copy
import json
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from protein_md import config as root_config
from protein_md.gromacs import config, mdp, stages, system
from protein_md.gromacs.gmx import Gmx

V2 = root_config.path("configs/factor_xa/protocol_v2.toml")
HAS_GMX = bool(os.environ.get("GMX") or shutil.which("gmx"))


@unittest.skipUnless(HAS_GMX, "gmx not available")
class PrepareIntegrationTest(unittest.TestCase):
    def test_prepare_builds_neutral_system_with_calcium(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(config.load_protocol(V2))
            cfg["system"]["output_dir"] = str(Path(tmp) / "system")
            sysdir = system.prepare(cfg, Gmx())
            info = __import__("json").loads((sysdir / "system.json").read_text())
            self.assertEqual(info["molecules"]["CA"], 1)
            self.assertEqual(info["kept_ions"], ["CA"])
            self.assertEqual(info["molecules"]["Protein_chain_A"], 1)
            self.assertGreater(info["molecules"]["SOL"], 5000)
            gro = (sysdir / "solv_ions.gro").read_text().splitlines()
            self.assertEqual(int(gro[1]), info["atoms"])
            self.assertTrue(any(re.match(r"\s*\d+CA\s+CA\s", line) for line in gro))


@unittest.skipUnless(HAS_GMX, "gmx not available")
class PocketMappingTest(unittest.TestCase):
    def test_crystal_pocket_maps_onto_prepared_topology(self):
        try:
            import mdtraj as md
            from protein_md.analysis import features, pipeline
        except ImportError:
            self.skipTest("mdtraj not installed")
        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(config.load_protocol(V2))
            cfg["system"]["output_dir"] = str(Path(tmp) / "system")
            sysdir = system.prepare(cfg, Gmx())
            top = features.normalize_residue_names(md.load(str(sysdir / "solv_ions.gro"))).topology
            pocket = {"crystal_pdb": cfg["system"]["source_pdb"], "chains": cfg["system"]["chains"],
                      "ligand_resname": "Z34", "cutoff_nm": 0.5}
            residues = pipeline.crystal_pocket({"pocket": pocket}, top)
            found = {f"{top.residue(r).name}{top.residue(r).resSeq}" for r in residues}
            # S1/S4 pocket residues of Factor Xa
            self.assertTrue({"ASP189", "SER195", "TRP215", "TYR99", "PHE174", "HIS57"} <= found)


@unittest.skipUnless(HAS_GMX, "gmx not available")
class ReplicaIntegrationTest(unittest.TestCase):
    """Real pdb2gmx/solvate/genion/grompp on 1FJS; no mdrun, so the approval gate is not involved."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.cfg = copy.deepcopy(config.load_protocol(V2))
        cls.cfg["system"]["output_dir"] = str(Path(cls.tmp.name) / "system")
        cls.cfg["run"]["output_dir"] = str(Path(cls.tmp.name) / "run")
        cls.sysdir = system.prepare(cls.cfg, Gmx())
        cls.info = json.loads((cls.sysdir / "system.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_build_records_seed_groups_and_ion_shell(self):
        self.assertEqual(self.info["genion_seed"], self.cfg["system"]["genion_seed"])
        sizes = self.info["thermostat_groups"]["sizes"]
        self.assertEqual(sum(sizes.values()), self.info["atoms"])
        self.assertEqual(self.info["thermostat_groups"]["kept_ion_atoms"].__len__(), 1)
        self.assertEqual(self.info["crystal_waters_retained"], 1)
        self.assertEqual(self.info["retained_water_check"]["waters_in_shell"], 1)
        self.assertEqual(self.info["molecules"]["SOL"], self.info["retained_water_check"]["waters_total"])
        self.assertLess(self.info["ion_shell_waters_at_t0_nm"][0], 0.2)

    def test_all_crystal_disulfides_charge_and_calcium_shell_are_validated(self):
        checks = self.info["topology_checks"]
        self.assertEqual(len(checks["disulfides"]), 8)
        self.assertEqual(checks["free_cysteines"], [])
        self.assertLess(max(checks["ss_distance_nm"].values()), 0.26)
        self.assertEqual(self.info["charge"]["net"], 0)
        self.assertEqual(self.info["charge"]["per_type"]["CA"], 2)
        self.assertEqual(len(self.info["calcium_ligand_distances_nm"]), 5)

    def test_compiled_topology_has_the_crystal_disulfides_with_force_field_parameters(self):
        sc = self.cfg["system"]
        protein = [l for l in (self.sysdir / "protein.pdb").read_text().splitlines() if l.startswith(("ATOM", "HETATM"))]
        expected = system.expected_disulfides(root_config.path(sc["source_pdb"]), sc["chains"])
        compiled = system.check_compiled(self.sysdir / "final.tpr", Gmx(), protein, expected, sc["force_field"])
        self.assertEqual((compiled["disulfide_bonds"], compiled["sulfur_atoms"]), (8, 16))
        with self.assertRaisesRegex(RuntimeError, "compiled disulfides"):
            system.check_compiled(self.sysdir / "final.tpr", Gmx(), protein, set(list(expected)[1:]), sc["force_field"])

    def test_every_included_topology_file_is_hashed_and_a_changed_one_blocks_runs(self):
        deps = self.info["topology_dependencies"]
        self.assertTrue({"charmm27.ff/ffbonded.itp", "charmm27.ff/tip3p.itp", "system/posre.itp"} <= set(deps))
        stages.require_validated_system(self.cfg, Gmx())
        posre = self.sysdir / "posre.itp"
        posre.write_text(posre.read_text() + "; edited\n")
        try:
            with self.assertRaisesRegex(RuntimeError, "posre.itp"):
                stages.require_validated_system(self.cfg, Gmx())
        finally:
            posre.write_text(posre.read_text().replace("; edited\n", ""))

    def test_gromacs_default_specbond_is_rejected(self):
        stock = Path(self.tmp.name) / "stock_specbond.dat"
        stock.write_text("1\nCYS\tSG\t1\tCYS\tSG\t1\t0.2\tCYS2\tCYS2\n")
        cfg = copy.deepcopy(self.cfg)
        cfg["system"].update(output_dir=str(Path(self.tmp.name) / "stock"), specbond=str(stock))
        with self.assertRaisesRegex(RuntimeError, "disulfides in topology"):
            system.prepare(cfg, Gmx())

    def test_retained_water_is_a_single_tip3p_molecule_in_the_topology(self):
        gmx = Gmx()
        work = Path(self.tmp.name) / "dump"
        work.mkdir()
        gro = self.sysdir / "solv_ions.gro"
        gmx.run(["grompp", "-f", root_config.path("configs/factor_xa/mdp/emin.mdp"), "-c", gro, "-p", self.sysdir / "topol.top",
                 "-o", "em.tpr", "-maxwarn", "0"], work, work / "grompp.log")
        gmx.run(["dump", "-s", "em.tpr"], work, work / "dump.txt")
        text = (work / "dump.txt").read_text()
        self.assertEqual(re.findall(r'moltype\s+=\s+\d+ "SOL"\s+#molecules\s+=\s+(\d+)', text), [str(self.info["molecules"]["SOL"])])
        self.assertIn("doh= 9.57200006e-02", text)

    def test_rebuilding_with_the_same_seed_reproduces_the_system(self):
        again = copy.deepcopy(self.cfg)
        again["system"]["output_dir"] = str(Path(self.tmp.name) / "system_again")
        other = system.prepare(again, Gmx())
        again_info = json.loads((other / "system.json").read_text())
        self.assertEqual(self.info["files"]["solv_ions.gro"], again_info["files"]["solv_ions.gro"])
        self.assertEqual(self.info["topology_fingerprint"], again_info["topology_fingerprint"])

    def test_grompp_accepts_the_thermostat_groups_and_both_replicas_get_their_seeds(self):
        gmx = Gmx()
        outputs = {}
        for replica in (1, 2):
            work = Path(self.tmp.name) / f"grompp_r{replica}"
            work.mkdir()
            (work / "nvt.mdp").write_text(stages.rendered_mdp(self.cfg, "nvt", replica))
            gro = self.sysdir / "solv_ions.gro"
            gmx.run(["grompp", "-f", "nvt.mdp", "-c", gro, "-r", gro, "-p", self.sysdir / "topol.top",
                     "-o", "nvt.tpr", "-po", "out.mdp", "-maxwarn", "0"], work, work / "grompp.log")
            dof = mdp.coupling_groups((work / "grompp.log").read_text())
            self.assertEqual({k.lower() for k in dof}, {"protein", "non-protein"})
            outputs[replica] = mdp.parse((work / "out.mdp").read_text())
        for replica, params in outputs.items():
            self.assertEqual(params["gen_seed"], str(stages.gen_seed(self.cfg, replica)))
            self.assertEqual(params["ld_seed"], str(stages.ld_seed(self.cfg, replica, "nvt")))
        self.assertNotEqual(outputs[1]["gen_seed"], outputs[2]["gen_seed"])


@unittest.skipUnless(HAS_GMX, "gmx not available")
class DropWaterIntegrationTest(unittest.TestCase):
    def test_drop_rule_leaves_the_ion_shell_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(config.load_protocol(V2))
            cfg["system"]["output_dir"] = str(Path(tmp) / "system")
            cfg["system"]["hetatm"]["HOH"] = "drop"
            sysdir = system.prepare(cfg, Gmx())
            info = json.loads((sysdir / "system.json").read_text())
            self.assertEqual(info["crystal_waters_retained"], 0)
            self.assertEqual(info["ion_shell_waters_at_t0_nm"], [])
            self.assertIsNone(info["retained_water_check"])
            self.assertEqual(sum(info["thermostat_groups"]["sizes"].values()), info["atoms"])
