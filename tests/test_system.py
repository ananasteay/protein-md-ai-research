import tempfile
import unittest
from pathlib import Path

from protein_md.gromacs import system

PDB = """\
ATOM      1  N   HIS A  57      10.000  10.000  10.000  1.00 10.00           N
ATOM      2  CA  HIS A  57      11.000  10.000  10.000  1.00 10.00           C
ATOM      3  N   GLY A  58      12.000  10.000  10.000  1.00 10.00           N
ATOM      4  N   HIS L 101      13.000  10.000  10.000  1.00 10.00           N
ATOM      5  N   ALA B   1      14.000  10.000  10.000  1.00 10.00           N
HETATM    6 CA    CA A 507      13.015  31.688  29.262  1.00 29.50          CA
HETATM    7  O   HOH A 612       1.000   1.000   1.000  1.00 10.00           O
"""


class SystemTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pdb = Path(self.tmp.name) / "x.pdb"
        self.pdb.write_text(PDB)

    def tearDown(self):
        self.tmp.cleanup()

    def test_split_keeps_selected_chains_and_ions(self):
        protein, ions = system.split_pdb(self.pdb, ["A", "L"], {"CA": "keep", "HOH": "drop"})
        self.assertEqual(len(protein), 4)
        self.assertEqual(len(ions), 1)

    def test_unlisted_hetatm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "HOH"):
            system.split_pdb(self.pdb, ["A"], {"CA": "keep"})

    def test_rule_for_absent_residue_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "absent"):
            system.split_pdb(self.pdb, ["A"], {"CA": "keep", "HOH": "drop", "GOL": "drop"})

    def test_unmapped_ion_cannot_be_kept(self):
        with self.assertRaisesRegex(ValueError, "cannot be kept"):
            system.split_pdb(self.pdb, ["A"], {"CA": "drop", "HOH": "keep"})

    def test_histidine_prompt_order_follows_file(self):
        protein, _ = system.split_pdb(self.pdb, ["A", "L"], {"CA": "keep", "HOH": "drop"})
        stdin = system.histidine_stdin(protein, {"A:57": "HSD", "L:101": "HSP"})
        self.assertEqual(stdin, "0\n2\n")

    def test_histidine_states_must_cover_every_residue(self):
        protein, _ = system.split_pdb(self.pdb, ["A", "L"], {"CA": "keep", "HOH": "drop"})
        with self.assertRaises(ValueError):
            system.histidine_stdin(protein, {"A:57": "HSD"})

    def test_append_ions_updates_gro_and_topology(self):
        d = Path(self.tmp.name)
        (d / "processed.gro").write_text("t\n    2\n    1ALA      N    1   0.100   0.200   0.300\n"
                                         "    1ALA     CA    2   0.150   0.200   0.300\n   5.0   5.0   5.0\n")
        (d / "topol.top").write_text("[ molecules ]\nProtein_chain_A     1\n")
        _, ions = system.split_pdb(self.pdb, ["A"], {"CA": "keep", "HOH": "drop"})
        system.append_ions(d, ions)
        gro = (d / "processed.gro").read_text().splitlines()
        self.assertEqual(gro[1].strip(), "3")
        self.assertEqual(gro[-2], "    2CA      CA    3   1.302   3.169   2.926")
        self.assertEqual(system.molecule_counts(d / "topol.top"), {"Protein_chain_A": 1, "CA": 1})
