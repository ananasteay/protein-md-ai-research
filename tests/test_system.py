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
HETATM    8  O   HOH A 613      14.500  31.688  29.262  1.00 10.00           O
HETATM    9  O   HOH A 614      30.000  31.688  29.262  1.00 10.00           O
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


def gro_text(rows, box="   5.0   5.0   5.0"):
    atoms = [f"{r:5d}{res:<5}{name:>5}{i:5d}{x:8.3f}{y:8.3f}{z:8.3f}" for i, (r, res, name, x, y, z) in enumerate(rows, 1)]
    return "\n".join(["t", f"{len(atoms):5d}", *atoms, box]) + "\n"


class IonShellWaterTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.pdb = self.dir / "x.pdb"
        self.pdb.write_text(PDB)

    def test_keep_coordinating_keeps_only_waters_inside_the_cutoff(self):
        protein, ions = system.split_pdb(self.pdb, ["A", "L"], {"CA": "keep", "HOH": "keep_coordinating"}, 3.0)
        waters = [l for l in protein if l.startswith("HETATM")]
        self.assertEqual([l[22:26].strip() for l in waters], ["613"])
        self.assertEqual(len(ions), 1)

    def test_cutoff_is_a_parameter(self):
        protein, _ = system.split_pdb(self.pdb, ["A", "L"], {"CA": "keep", "HOH": "keep_coordinating"}, 1.0)
        self.assertFalse(any(l.startswith("HETATM") for l in protein))

    def test_keep_coordinating_is_for_water_only(self):
        with self.assertRaisesRegex(ValueError, "HOH only"):
            system.split_pdb(self.pdb, ["A"], {"CA": "keep_coordinating", "HOH": "drop"})

    def test_ions_are_inserted_before_retained_water_so_solvent_stays_contiguous(self):
        (self.dir / "processed.gro").write_text(gro_text([
            (1, "ALA", "N", .1, .2, .3), (1, "ALA", "CA", .15, .2, .3), (612, "HOH", "OW", 1, 1, 1),
            (612, "HOH", "HW1", 1.1, 1, 1), (612, "HOH", "HW2", 1, 1.1, 1)]))
        (self.dir / "topol.top").write_text("[ molecules ]\nProtein_chain_A     1\nSOL                 1\n")
        _, ions = system.split_pdb(self.pdb, ["A"], {"CA": "keep", "HOH": "drop"})
        system.append_ions(self.dir, ions)
        atoms = system.read_gro(self.dir / "processed.gro")
        self.assertEqual([(r, n, i) for r, n, i, _ in atoms], [("ALA", "N", 1), ("ALA", "CA", 2), ("CA", "CA", 3),
                                                              ("HOH", "OW", 4), ("HOH", "HW1", 5), ("HOH", "HW2", 6)])
        self.assertEqual(list(system.molecule_counts(self.dir / "topol.top")), ["Protein_chain_A", "CA", "SOL"])

    def retained_system(self, dup=False, topology_sol=2, extra_close=False):
        rows = [(1, "ALA", "N", .1, .1, .1), (2, "CA", "CA", 1.0, 1.0, 1.0),
                (3, "SOL", "OW", 1.2, 1.0, 1.0), (3, "SOL", "HW1", 1.3, 1.0, 1.0), (3, "SOL", "HW2", 1.2, 1.1, 1.0),
                (4, "SOL", "OW", 3.0, 3.0, 3.0) if not dup else (4, "SOL", "OW", 1.2, 1.0, 1.0),
                (4, "SOL", "HW1", 3.1, 3.0, 3.0), (4, "SOL", "HW2", 3.0, 3.1, 3.0)]
        if extra_close:
            rows[5:8] = [(4, "SOL", "OW", 1.3, 1.0, 1.0), (4, "SOL", "HW1", 1.4, 1.0, 1.0), (4, "SOL", "HW2", 1.3, 1.1, 1.0)]
        (self.dir / "solv_ions.gro").write_text(gro_text(rows))
        (self.dir / "topol.top").write_text(f"[ molecules ]\nProtein_chain_A 1\nCA 1\nSOL 1\nSOL {topology_sol - 1}\n")

    def test_retained_water_checks_pass_for_one_intact_water_counted_once(self):
        self.retained_system()
        info = system.verify_retained_waters(self.dir, 1, "CA", 0.3)
        self.assertEqual((info["waters_total"], info["waters_in_shell"]), (2, 1))

    def test_duplicated_or_overlapping_waters_are_rejected(self):
        self.retained_system(dup=True)
        with self.assertRaisesRegex(RuntimeError, "duplicated|expected 1"):
            system.verify_retained_waters(self.dir, 1, "CA", 0.3)
        self.retained_system(extra_close=True)
        with self.assertRaisesRegex(RuntimeError, "overlapping|expected 1"):
            system.verify_retained_waters(self.dir, 1, "CA", 0.3)

    def test_topology_and_structure_water_counts_must_agree(self):
        self.retained_system(topology_sol=5)
        with self.assertRaisesRegex(RuntimeError, "topology lists 5"):
            system.verify_retained_waters(self.dir, 1, "CA", 0.3)

    def test_missing_shell_water_is_rejected(self):
        self.retained_system()
        with self.assertRaisesRegex(RuntimeError, "expected 2"):
            system.verify_retained_waters(self.dir, 2, "CA", 0.3)

    def test_split_molecule_lines_are_summed(self):
        (self.dir / "t.top").write_text("[ molecules ]\nSOL 1\nCA 1\nSOL 10 ; solvate\n")
        self.assertEqual(system.molecule_counts(self.dir / "t.top"), {"SOL": 11, "CA": 1})

    def test_ion_shell_waters_reports_distances_inside_the_cutoff(self):
        gro = self.dir / "s.gro"
        gro.write_text(gro_text([(1, "CA", "CA", 1, 1, 1), (2, "SOL", "OW", 1.226, 1, 1), (2, "SOL", "HW1", 1.3, 1, 1),
                                 (3, "SOL", "OW", 2, 1, 1), (4, "HOH", "OW", 1, 1.25, 1)]))
        self.assertEqual(system.ion_shell_waters(gro, "CA", 0.30), [0.226, 0.25])
        self.assertEqual(system.ion_shell_waters(gro, "CA", 0.20), [])

    def test_index_groups_must_partition_the_system_and_hold_the_ions(self):
        (self.dir / "solv_ions.gro").write_text(gro_text([
            (1, "ALA", "N", .1, .1, .1), (2, "CA", "CA", .2, .2, .2), (3, "SOL", "OW", .3, .3, .3), (3, "SOL", "HW1", .4, .4, .4)]))

        class Gmx:
            def __init__(self, ndx):
                self.ndx = ndx

            def run(self, args, cwd, log, stdin=None):
                (cwd / "index.ndx").write_text(self.ndx)

        good = "[ Protein ]\n 1\n[ non-Protein ]\n 2 3 4\n"
        info = system.check_thermostat_groups(self.dir, Gmx(good), ("Protein", "Non-Protein"), {"CA"})
        self.assertEqual(info["sizes"], {"Protein": 1, "Non-Protein": 3})
        self.assertEqual(info["kept_ion_atoms"], [2])
        with self.assertRaisesRegex(RuntimeError, "partition"):
            system.check_thermostat_groups(self.dir, Gmx("[ Protein ]\n 1 2\n[ non-Protein ]\n 2 3 4\n"), ("Protein", "Non-Protein"), {"CA"})
        with self.assertRaisesRegex(RuntimeError, "not in the Non-Protein"):
            system.check_thermostat_groups(self.dir, Gmx("[ Protein ]\n 1 2\n[ non-Protein ]\n 3 4\n"), ("Protein", "Non-Protein"), {"CA"})
        with self.assertRaisesRegex(RuntimeError, "not found"):
            system.check_thermostat_groups(self.dir, Gmx("[ Protein ]\n 1\n"), ("Protein", "Non-Protein"), {"CA"})


if __name__ == "__main__":
    unittest.main()


SSBOND = """\
SSBOND   1 CYS A   22    CYS A   27                          1555   1555  2.30
SSBOND   2 CYS A  122    CYS L  132                          1555   1555  2.45
SSBOND   3 CYS B    1    CYS B    2                          1555   1555  2.30
"""
RESIDUES = """\
ATOM      1  SG  CYS A  22      10.000  10.000  10.000  1.00 10.00           S
ATOM      2  SG  CYS A  27      12.300  10.000  10.000  1.00 10.00           S
"""
GRO = "t\n    2\n   22CYS     SG    1   1.000   1.000   1.000\n   27CYS     SG    2   1.230   1.000   1.000\n   5.0   5.0   5.0\n"


def topology(bond: bool, rtp: str, sulfur: str) -> str:
    return (f"[ moleculetype ]\n; Name nrexcl\nProtein_chain_A 3\n[ atoms ]\n"
            f"; residue 22 CYS rtp {rtp} q 0.0\n 1 {sulfur} 22 CYS SG 1 -0.1 32.06\n"
            f"; residue 27 CYS rtp {rtp} q 0.0\n 2 {sulfur} 27 CYS SG 2 -0.1 32.06\n"
            f"[ bonds ]\n{' 1 2 1' if bond else ''}\n[ system ]\nx\n[ molecules ]\nProtein_chain_A 1\n")


class TopologyCheckTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        (self.dir / "processed.gro").write_text(GRO)
        self.protein = RESIDUES.splitlines()
        self.expected = {frozenset({"A:22", "A:27"})}

    def tearDown(self):
        self.tmp.cleanup()

    def check(self, **kw):
        (self.dir / "topol.top").write_text(topology(**kw))
        return system.check_topology(self.dir, self.protein, {}, self.expected)

    def test_ssbond_records_give_cross_chain_pairs_and_ignore_other_chains(self):
        pdb = self.dir / "x.pdb"
        pdb.write_text(SSBOND)
        self.assertEqual(system.expected_disulfides(pdb, ["A", "L"]),
                         {frozenset({"A:22", "A:27"}), frozenset({"A:122", "L:132"})})

    def test_bonded_disulfide_is_accepted(self):
        self.assertEqual(self.check(bond=True, rtp="CYS2", sulfur="SM")["disulfides"], ["A:22-A:27"])

    def test_missing_bond_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "disulfides in topology"):
            self.check(bond=False, rtp="CYS", sulfur="S")

    def test_bond_with_thiol_building_block_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "sulfur type"):
            self.check(bond=True, rtp="CYS", sulfur="S")

    def test_stretched_disulfide_is_rejected(self):
        (self.dir / "processed.gro").write_text(GRO.replace("1.230", "1.400"))
        with self.assertRaisesRegex(RuntimeError, "exceed"):
            self.check(bond=True, rtp="CYS2", sulfur="SM")
