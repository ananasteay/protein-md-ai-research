import copy
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path

from protein_md.gromacs import config, system
from protein_md.gromacs.gmx import Gmx

HAS_GMX = bool(os.environ.get("GMX") or shutil.which("gmx"))


@unittest.skipUnless(HAS_GMX, "gmx not available")
class PrepareIntegrationTest(unittest.TestCase):
    def test_prepare_builds_neutral_system_with_calcium(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = copy.deepcopy(config.load_protocol())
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
            cfg = copy.deepcopy(config.load_protocol())
            cfg["system"]["output_dir"] = str(Path(tmp) / "system")
            sysdir = system.prepare(cfg, Gmx())
            top = features.normalize_residue_names(md.load(str(sysdir / "solv_ions.gro"))).topology
            pocket = {"crystal_pdb": cfg["system"]["source_pdb"], "chains": cfg["system"]["chains"],
                      "ligand_resname": "Z34", "cutoff_nm": 0.5}
            residues = pipeline.crystal_pocket({"pocket": pocket}, top)
            found = {f"{top.residue(r).name}{top.residue(r).resSeq}" for r in residues}
            # S1/S4 pocket residues of Factor Xa
            self.assertTrue({"ASP189", "SER195", "TRP215", "TYR99", "PHE174", "HIS57"} <= found)
