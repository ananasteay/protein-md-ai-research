import importlib.util
import unittest
from pathlib import Path

import numpy as np

try:
    import mdtraj as md
    from protein_md.analysis import features as F
    from protein_md.analysis import selection as S
except ImportError:
    md = None


def toy_topology(n_residues: int, atoms=("N", "CA", "C", "O")):
    top = md.Topology()
    chain = top.add_chain()
    for i in range(n_residues):
        res = top.add_residue("ALA", chain, resSeq=i + 1)
        for name in atoms:
            top.add_atom(name, md.element.get_by_symbol(name[0]), res)
    return top


def random_trajectory(n_frames=40, n_residues=6, noise=0.02, seed=0, rotate=False):
    rng = np.random.default_rng(seed)
    top = toy_topology(n_residues)
    base = rng.normal(scale=0.5, size=(top.n_atoms, 3))
    xyz = base[None] + noise * rng.normal(size=(n_frames, top.n_atoms, 3))
    if rotate:
        for f in range(n_frames):
            q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
            q *= np.sign(np.linalg.det(q))
            xyz[f] = xyz[f] @ q.T + rng.normal(size=3)
    return md.Trajectory(xyz.astype(np.float32), top), base


@unittest.skipIf(md is None, "mdtraj not installed")
class GeometryTest(unittest.TestCase):
    def test_rmsd_and_rmsf_ignore_rigid_motion(self):
        fixed, _ = random_trajectory(rotate=False)
        moved, _ = random_trajectory(rotate=True)
        atoms = np.arange(fixed.n_atoms)
        self.assertLess(abs(F.rmsd(moved, moved, atoms)[1:].mean() - F.rmsd(fixed, fixed, atoms)[1:].mean()), 5e-3)
        self.assertLess(abs(F.rmsf(moved, atoms).mean() - F.rmsf(fixed, atoms).mean()), 5e-3)

    def test_preprocess_makes_molecules_whole_and_aligns_frames(self):
        top = md.Topology()
        chain = top.add_chain()
        res = top.add_residue("ALA", chain)
        n, ca, c = (top.add_atom(name, md.element.get_by_symbol(name[0]), res) for name in ("N", "CA", "C"))
        top.add_bond(n, ca), top.add_bond(ca, c)
        box = 3.0
        frames = np.array([[[0.05, 1, 1], [2.95, 1, 1], [2.85, 1.1, 1]],    # molecule straddles the periodic boundary
                           [[1.00, 1, 1], [1.10, 1, 1], [1.20, 1.1, 1]]], dtype=np.float32)
        traj = md.Trajectory(frames, top, unitcell_lengths=np.full((2, 3), box), unitcell_angles=np.full((2, 3), 90.0))
        out = F.preprocess(traj)
        bond = np.linalg.norm(out.xyz[:, 0] - out.xyz[:, 1], axis=-1)
        np.testing.assert_allclose(bond, 0.1, atol=1e-4)
        self.assertLess(F.rmsd(out, out, np.arange(3), 0)[1], 1e-3)

    def test_rmsf_of_isotropic_noise(self):
        traj, _ = random_trajectory(n_frames=4000, noise=0.03, seed=1)
        expected = 0.03 * np.sqrt(3)
        self.assertAlmostEqual(F.rmsf(traj, np.arange(traj.n_atoms), align=False).mean(), expected, delta=0.002)

    def test_radius_of_gyration_of_sphere(self):
        rng = np.random.default_rng(2)
        pts = rng.normal(size=(400, 3))
        pts = 0.8 * pts / np.linalg.norm(pts, axis=1, keepdims=True)
        top = md.Topology()
        res = top.add_residue("UNK", top.add_chain())
        for _ in pts:
            top.add_atom("C", md.element.carbon, res)
        traj = md.Trajectory(pts[None].astype(np.float32), top)
        self.assertAlmostEqual(float(F.radius_of_gyration(traj, np.arange(len(pts)))[0]), 0.8, delta=0.02)

    def test_hydrogen_bond_geometric_criteria(self):
        top = md.Topology()
        chain = top.add_chain()
        r0, r1 = top.add_residue("ALA", chain), top.add_residue("ALA", chain)
        n = top.add_atom("N", md.element.nitrogen, r0)
        h = top.add_atom("H", md.element.hydrogen, r0)
        top.add_bond(n, h)
        top.add_atom("O", md.element.oxygen, r1)
        frames = np.array([
            [[0, 0, 0], [0.10, 0, 0], [0.29, 0, 0]],      # linear, H...A = 0.19 nm -> bonded
            [[0, 0, 0], [0.10, 0, 0], [0.40, 0, 0]],      # H...A = 0.30 nm -> too far
            [[0, 0, 0], [0.10, 0, 0], [0.10, 0.19, 0]],   # D-H...A = 90 deg -> bad angle
        ], dtype=np.float32)
        hb, triplets = F.hydrogen_bonds(md.Trajectory(frames, top))
        self.assertEqual(hb.shape, (3, 1))
        self.assertEqual(hb[:, 0].tolist(), [True, False, False])
        self.assertEqual(triplets.tolist(), [[0, 1, 2]])

    def test_residue_contacts_use_closest_heavy_atoms(self):
        top = toy_topology(5, atoms=("CA", "CB"))
        xyz = np.zeros((1, top.n_atoms, 3), dtype=np.float32)
        for i in range(5):
            xyz[0, 2 * i] = [0.6 * i, 0.0, 0.0]
            xyz[0, 2 * i + 1] = [0.6 * i, 0.3, 0.0]
        xyz[0, 2 * 4 + 1] = [0.0, 0.3 + 0.2, 0.0]  # residue 4 side chain placed 0.2 nm from residue 0 side chain
        traj = md.Trajectory(xyz, top)
        dist, pairs, freq = F.residue_contacts(traj, cutoff=0.45, min_separation=3)
        pair = {tuple(p): d for p, d in zip(pairs.tolist(), dist[0])}
        self.assertAlmostEqual(pair[(0, 4)], 0.2, places=5)
        self.assertNotIn((0, 2), pair)
        self.assertEqual(freq[pairs.tolist().index([0, 4])], 1.0)

    def test_pocket_features_are_invariant_to_rigid_motion(self):
        fixed, _ = random_trajectory(n_frames=3, n_residues=6, noise=0.05, seed=4)
        moved, _ = random_trajectory(n_frames=3, n_residues=6, noise=0.05, seed=4, rotate=True)
        residues = np.array([0, 2, 3, 5])
        a = F.pocket_features(fixed, residues)
        self.assertEqual(a.shape, (3, 6 + 6 + 1))
        # frames differ only by independent rotations, so compare against the same frames rotated explicitly
        rng = np.random.default_rng(0)
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        rotated = md.Trajectory(fixed.xyz @ q.T + 1.5, fixed.topology)
        np.testing.assert_allclose(F.pocket_features(rotated, residues), a, atol=1e-5)

    def test_pocket_residues_by_distance(self):
        top = toy_topology(4, atoms=("CA", "CB"))
        xyz = np.zeros((1, top.n_atoms + 1, 3), dtype=np.float32)
        top_l = md.Topology.from_dataframe(*top.to_dataframe())
        res = top_l.add_residue("LIG", top_l.add_chain())
        top_l.add_atom("C1", md.element.carbon, res)
        for i in range(4):
            xyz[0, 2 * i] = [1.0 * i, 0, 0]
            xyz[0, 2 * i + 1] = [1.0 * i, 0.1, 0]
        xyz[0, -1] = [1.0, 0.4, 0.0]
        crystal = md.Trajectory(xyz, top_l)
        ligand = np.array([top_l.n_atoms - 1])
        self.assertEqual(F.pocket_residues(crystal, ligand, [0, 1, 2, 3], cutoff=0.5), [1])
        self.assertEqual(F.pocket_residues(crystal, ligand, [0, 1, 2, 3], cutoff=1.2), [0, 1, 2])


@unittest.skipIf(md is None, "mdtraj not installed")
class SelectionTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        centers = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], dtype=float)
        self.x = np.vstack([c + 0.2 * rng.normal(size=(60, 3)) for c in centers])
        self.truth = np.repeat(np.arange(3), 60)

    def test_embedding_is_fit_on_development_frames_only(self):
        dev, other = self.x[:90], self.x[90:] + 50.0
        emb = S.fit_embedding(dev, 2)
        np.testing.assert_allclose(emb.mean, dev.mean(0))
        self.assertGreater(np.abs(emb.transform(other)).max(), 20)

    def test_representatives_are_real_frames_one_per_cluster(self):
        labels, reps = S.kmeans_representatives(self.x, 3, seed=0)
        self.assertEqual(len(set(self.truth[reps])), 3)
        for c, r in enumerate(reps):
            self.assertEqual(labels[r], c)

    def test_selection_is_reproducible_and_random_baseline_is_seeded(self):
        a = S.kmeans_representatives(self.x, 3, seed=1)[1]
        b = S.kmeans_representatives(self.x, 3, seed=1)[1]
        np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(S.random_representatives(100, 5, 7), S.random_representatives(100, 5, 7))
        self.assertEqual(len(set(S.random_representatives(100, 5, 7))), 5)

    def test_stability_is_one_for_well_separated_clusters(self):
        self.assertAlmostEqual(S.stability(self.x, 3, [0, 1, 2]), 1.0)

    def test_coverage_is_zero_for_identical_structures(self):
        traj, _ = random_trajectory(n_frames=5, noise=0.0)
        self.assertAlmostEqual(S.coverage_rmsd(traj, traj[:2], np.arange(traj.n_atoms)), 0.0, places=3)


def _adk():
    spec = importlib.util.find_spec("MDAnalysisTests") if importlib.util.find_spec("MDAnalysis") else None
    if spec is None or not spec.submodule_search_locations:
        return None
    data = Path(list(spec.submodule_search_locations)[0]) / "data"
    return data if (data / "adk_oplsaa.xtc").exists() else None


@unittest.skipIf(md is None or _adk() is None, "needs mdtraj, MDAnalysis and MDAnalysisTests (optional, GPL data not redistributed)")
class CrossValidationTest(unittest.TestCase):
    """Compares the implementations with MDAnalysis on the public AdK test trajectory. Validation data only."""

    @classmethod
    def setUpClass(cls):
        import MDAnalysis as mda

        data = _adk()
        t = md.load(str(data / "adk_oplsaa.xtc"), top=str(data / "adk_oplsaa.pdb"))
        cls.traj = t.atom_slice(t.topology.select("protein"))
        cls.u = mda.Universe(str(data / "adk_oplsaa.pdb"), str(data / "adk_oplsaa.xtc"))
        cls.protein = cls.u.select_atoms("protein")
        cls.data = data

    def test_rmsf_matches_mdanalysis_and_published_reference(self):
        from MDAnalysis.analysis import rms

        ca = self.traj.topology.select("name CA")
        ours = F.rmsf(self.traj, ca, align=False) * 10
        theirs = rms.RMSF(self.protein.select_atoms("name CA")).run().results.rmsf
        np.testing.assert_allclose(ours, theirs, atol=1e-4)
        np.testing.assert_allclose(ours, np.load(self.data / "adk_oplsaa_CA_rmsf.npy"), atol=1e-4)

    def test_rmsd_matches_mdanalysis(self):
        from MDAnalysis.analysis import rms

        bb = self.traj.topology.select("backbone")
        ours = F.rmsd(self.traj, self.traj, bb, 0) * 10
        theirs = rms.RMSD(self.u, self.u, select="backbone", ref_frame=0).run().results.rmsd[:, 2]
        np.testing.assert_allclose(ours, theirs, atol=0.02)

    def test_radius_of_gyration_matches_mdanalysis_with_unit_masses(self):
        n = self.traj.n_atoms
        ours = F.radius_of_gyration(self.traj, np.arange(n), masses=np.ones(n)) * 10
        self.protein.masses = 1.0
        theirs = np.array([self.protein.radius_of_gyration() for _ in self.u.trajectory])
        np.testing.assert_allclose(ours, theirs, atol=1e-3)

    def test_phi_psi_match_mdanalysis_reference_ramachandran(self):
        residues, phi, psi = F.backbone_dihedrals(self.traj)
        rama = np.load(self.data / "adk_oplsaa_rama.npy")
        wrap = lambda d: (d + 180) % 360 - 180
        self.assertEqual(rama.shape[:2], phi.shape)
        self.assertLess(np.abs(wrap(np.degrees(phi) - rama[:, :, 0])).max(), 1e-2)
        self.assertLess(np.abs(wrap(np.degrees(psi) - rama[:, :, 1])).max(), 1e-2)

    def test_backbone_hydrogen_bonds_match_mdanalysis(self):
        from MDAnalysis.analysis.hydrogenbonds import HydrogenBondAnalysis

        hba = HydrogenBondAnalysis(self.u, donors_sel="protein and name N", hydrogens_sel="protein and name H",
                                   acceptors_sel="protein and name O", d_a_cutoff=5.0, d_h_a_angle_cutoff=120.0)
        hba.run()
        theirs = {(int(f), int(d), int(h), int(a)) for f, d, h, a, _, _ in hba.results.hbonds if True}
        theirs = {(f, h, a) for f, d, h, a in theirs
                  if np.linalg.norm(self._pos(f, h) - self._pos(f, a)) < 2.5}
        hb, trip = F.hydrogen_bonds(self.traj, 0.25, 120.0)
        mine = set()
        for f in range(hb.shape[0]):
            for t in np.flatnonzero(hb[f]):
                d, h, a = trip[t]
                # MDAnalysis does not pair the N-terminal ammonium hydrogens with their donor in this file
                if self.traj.topology.atom(d).name == "N" and self.traj.topology.atom(a).name == "O" and \
                        self.traj.topology.atom(h).name == "H" and self.traj.topology.atom(h).residue.index > 0:
                    mine.add((f, int(h), int(a)))
        self.assertEqual(mine, theirs)

    def _pos(self, frame, index):
        return self.traj.xyz[frame, index] * 10


if __name__ == "__main__":
    unittest.main()
