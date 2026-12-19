import unittest

import numpy as np

try:
    import mdtraj as md
    from protein_md.analysis import ca_site
except ImportError:
    md = None

CFG = {"ca_site": {"ion_resname": "CA", "ligands": ["ASP:70:OD2", "ASN:72:O"], "shell_cutoff_nm": 0.30,
                   "resolve_cutoff_nm": 0.30, "lost_ligand_nm": 0.35}}


def site(n_frames, lig_d=(0.22, 0.23), water_d=((0.25,),), decoy=True):
    """Ca at the origin; two ligands at lig_d(t); waters at water_d(t); a same-numbered decoy residue 1 nm away."""
    top = md.Topology()
    chain_a, chain_l, solvent = top.add_chain(), top.add_chain(), top.add_chain()
    top.add_atom("CA", md.element.calcium, top.add_residue("CA", chain_a, resSeq=507))
    ligs = [top.add_atom(n, md.element.oxygen, top.add_residue(r, chain_a, resSeq=s))
            for r, s, n in (("ASP", 70, "OD2"), ("ASN", 72, "O"))]
    if decoy:
        for r, s, n in (("ASP", 70, "OD2"), ("ASN", 72, "O")):
            top.add_atom(n, md.element.oxygen, top.add_residue(r, chain_l, resSeq=s))
    n_w = len(water_d(0)) if callable(water_d) else len(water_d[0])
    waters = [top.add_atom("O", md.element.oxygen, top.add_residue("HOH", solvent, resSeq=900 + i)) for i in range(n_w)]
    xyz = np.zeros((n_frames, top.n_atoms, 3), dtype=np.float32)
    for t in range(n_frames):
        d = lig_d(t) if callable(lig_d) else lig_d
        for k, a in enumerate(ligs):
            xyz[t, a.index] = (d[k], 0, 0)
        if decoy:
            xyz[t, ligs[-1].index + 1 :, 0] = 1.0
            xyz[t, ligs[-1].index + 1 :, 1] = 1.0
        wd = water_d(t) if callable(water_d) else water_d[0]
        for w, dist in zip(waters, wd):
            xyz[t, w.index] = (0, dist, 0)
    xyz[:, [a.index for a in waters], 0] += 0.0
    traj = md.Trajectory(xyz, top, time=np.arange(n_frames, dtype=float))
    return traj


@unittest.skipIf(md is None, "mdtraj not installed")
class CaSiteTest(unittest.TestCase):
    def test_stable_site_has_constant_coordination(self):
        r = ca_site.analyze(site(10), CFG)
        self.assertEqual(r["coordination_number_fraction"], {3: 1.0})
        self.assertFalse(r["any_ligand_lost"])
        self.assertAlmostEqual(r["ligands"]["ASP:70:OD2"]["mean_nm"], 0.22, places=5)
        self.assertEqual(r["water_exchange"], {"joined": 0, "left": 0, "distinct_waters": 1})
        self.assertEqual(r["protein_ligands_in_shell_fraction"], 1.0)

    def test_empty_site_is_reported_as_lower_coordination(self):
        r = ca_site.analyze(site(5, water_d=((0.9,),)), CFG)
        self.assertEqual(r["coordination_number_fraction"], {2: 1.0})
        self.assertEqual(r["waters_in_shell"]["frames_with_none"], 5)
        self.assertAlmostEqual(r["nearest_water_nm"]["mean"], 0.9, places=5)

    def test_lost_ligand_and_water_exchange_are_counted(self):
        lig = lambda t: (0.22, 0.22 if t < 6 else 0.5)
        water = lambda t: (0.25, 0.9) if t < 4 else (0.9, 0.25)
        r = ca_site.analyze(site(10, lig_d=lig, water_d=water), CFG)
        self.assertTrue(r["any_ligand_lost"])
        self.assertEqual(r["ligands"]["ASN:72:O"]["frames_beyond_lost_cutoff"], 4)
        self.assertEqual(r["water_exchange"], {"joined": 1, "left": 1, "distinct_waters": 2})
        self.assertAlmostEqual(r["protein_ligands_in_shell_fraction"], 0.6)

    def test_ligand_resolution_picks_the_residue_nearest_the_ion_not_the_first(self):
        traj = site(1)
        top = traj.topology
        ion = int(top.select("resname CA")[0])
        found = ca_site.resolve_ligands(traj, ion, ["ASP:70:OD2"], 0.3)
        self.assertEqual(top.atom(found[0]).residue.chain.index, 0)

    def test_unresolvable_or_distant_ligands_raise(self):
        traj = site(1)
        ion = int(traj.topology.select("resname CA")[0])
        with self.assertRaisesRegex(ValueError, "not found"):
            ca_site.resolve_ligands(traj, ion, ["GLU:77:OE2"], 0.3)
        with self.assertRaisesRegex(ValueError, "nm from the ion"):
            ca_site.resolve_ligands(traj, ion, ["ASP:70:OD2"], 0.1)

    def test_minimum_image_is_applied_in_periodic_boxes(self):
        traj = site(3, decoy=False)
        traj.unitcell_lengths = np.full((3, 3), 2.0, dtype=np.float32)
        traj.unitcell_angles = np.full((3, 3), 90.0, dtype=np.float32)
        traj.xyz[:, 1, 0] = 2.0 - 0.22  # ligand sits across the box boundary
        r = ca_site.analyze(traj, CFG)
        self.assertAlmostEqual(r["ligands"]["ASP:70:OD2"]["max_nm"], 0.22, places=4)


if __name__ == "__main__":
    unittest.main()
