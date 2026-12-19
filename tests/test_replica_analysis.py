import unittest

import mdtraj as md
import numpy as np

from protein_md.analysis import replicas
from protein_md.analysis.selection import coverage_rmsd, nearest_rmsd

CELL = np.array([[4.0, 0, 0], [0, 4.0, 0], [2.0, 2.0, 2.828]])


def chain_topology(n: int) -> md.Topology:
    top = md.Topology()
    residue = top.add_residue("ALA", top.add_chain())
    for i in range(n):
        top.add_atom(f"C{i}", md.element.carbon, residue)
    return top


class MinimumImageTest(unittest.TestCase):
    def test_triclinic_wrap_uses_the_tilted_box_vectors(self):
        v = CELL[2] + np.array([0.1, 0.0, 0.0])
        np.testing.assert_allclose(replicas._min_image(v, CELL), [0.1, 0.0, 0.0], atol=1e-12)

    def test_nearest_image_finds_a_neighbour_the_fractional_wrap_misses(self):
        v = np.array([[1.9, 1.9, 1.3]])
        near = replicas._nearest_image(v, CELL[None])[0]
        self.assertLessEqual(np.linalg.norm(near), np.linalg.norm(v[0]) + 1e-12)
        shifts = (near - v[0]) @ np.linalg.inv(CELL)
        np.testing.assert_allclose(shifts, np.round(shifts), atol=1e-9)


class UnwrapTest(unittest.TestCase):
    def test_chain_split_across_a_triclinic_boundary_becomes_whole_and_continuous(self):
        top = chain_topology(6)
        whole = np.array([[1.0 + 0.15 * i, 0.5, 0.5] for i in range(6)])
        xyz = np.stack([whole, whole + [0.0, 0.0, 0.1]])
        wrapped = xyz.copy()
        wrapped[:, 3:] += CELL[2]
        cell = np.stack([CELL, CELL])
        out = replicas._unwrap(wrapped, cell, top)
        np.testing.assert_allclose(np.diff(out[:, :, 0], axis=1), 0.15, atol=1e-9)
        np.testing.assert_allclose(out[1] - out[0], np.tile([0.0, 0.0, 0.1], (6, 1)), atol=1e-9)


class StatisticsTest(unittest.TestCase):
    def test_block_mean_of_a_constant_has_zero_error(self):
        self.assertEqual(replicas.block_mean(np.full(100, 2.5)), (2.5, 0.0))

    def test_block_mean_error_tracks_block_to_block_spread(self):
        mean, sem = replicas.block_mean(np.repeat([1.0, 2.0, 3.0, 4.0, 5.0], 20))
        self.assertAlmostEqual(mean, 3.0)
        self.assertAlmostEqual(sem, np.sqrt(2.5 / 5))

    def test_rmsip_is_one_for_the_same_subspace_and_zero_for_orthogonal_ones(self):
        eye = np.eye(6)
        self.assertAlmostEqual(replicas.rmsip(eye[:, :3], eye[:, :3]), 1.0)
        self.assertAlmostEqual(replicas.rmsip(eye[:, :3], eye[:, 3:]), 0.0)
        rotated = eye[:, [2, 0, 1]]
        self.assertAlmostEqual(replicas.rmsip(eye[:, :3], rotated[:, :3]), 1.0)


class NearestRmsdTest(unittest.TestCase):
    def test_distance_to_the_closest_representative_and_its_mean(self):
        top = chain_topology(3)
        base = np.array([[0.0, 0, 0], [0.15, 0, 0], [0.3, 0, 0]])
        reps = md.Trajectory(base[None], top)
        shifted = base.copy()
        shifted[2, 1] = 0.3
        evaluation = md.Trajectory(np.stack([base, shifted]), top)
        atoms = np.arange(3)
        d = nearest_rmsd(evaluation, reps, atoms)
        self.assertAlmostEqual(d[0], 0.0, places=6)
        self.assertGreater(d[1], 0.01)
        self.assertAlmostEqual(coverage_rmsd(evaluation, reps, atoms), d.mean())


if __name__ == "__main__":
    unittest.main()
