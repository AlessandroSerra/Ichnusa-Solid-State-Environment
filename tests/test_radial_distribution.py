"""Regression tests for the native RDF histogram and its Python interface."""
import unittest
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from isse import _cpp
from isse.helpers.geometry import _is_orthorhombic
from isse.helpers.minkowski_reduce import minkowski_reduce
from isse.radial_distribution import calculate_rdf
from isse.structures import Atoms, Trajectory


def reference_counts(positions, cell, cutoff, nbins):
    """Enumerate nearby images in the original basis of these test cells."""
    total = np.zeros((len(positions), nbins))
    translations = np.array(list(product(range(-2, 3), repeat=3))) @ cell
    for f, frame in enumerate(positions):
        for i in range(len(frame)):
            for j in range(i + 1, len(frame)):
                fractional = np.linalg.solve(cell.T, frame[j] - frame[i])
                fractional -= np.rint(fractional)
                distance = np.linalg.norm(fractional @ cell + translations, axis=1).min()
                if distance < cutoff:
                    b = int(distance / (cutoff / nbins))
                    total[f, b] += 2
    return total


class RDFTests(unittest.TestCase):
    def test_hexagonal_cell_counts_nearest_periodic_image(self):
        sqrt_three = np.sqrt(3.0)
        cell = np.array([[1.0, 0.0, 0.0], [-0.5, sqrt_three / 2, 0.0], [0.0, 0.0, 2.0]])
        displacement = 0.49 * cell[0] - 0.48 * cell[1]
        atoms = Atoms(
            symbols=["Si", "Si"],
            cell=cell,
            positions=np.array([[0.0, 0.0, 0.0], displacement]),
        )

        result = calculate_rdf(atoms, r_max=0.5, n_bins=5)

        # The nearest image is displacement - cell[0], at about 0.496 Å.
        # The pair contributes two counts in the last shell, and the ideal
        # ordered count there is twice the shell-to-cell volume ratio.
        shell_volume = (4 * np.pi / 3) * (0.5**3 - 0.4**3)
        expected = np.array([0.0, 0.0, 0.0, 0.0, sqrt_three / shell_volume])
        assert_allclose(result["g_r"], expected)

    def test_native_rdf_against_independent_reference(self):
        rng = np.random.default_rng(42)
        cells = np.array([np.diag([8., 9., 10.]),
                          [[8., 0., 0.], [1.5, 9., 0.], [.5, 1., 10.]]])
        for cell in cells:
            reduced_cell, _ = minkowski_reduce(cell)
            orthorhombic = _is_orthorhombic(reduced_cell)
            with self.subTest(orthorhombic=orthorhombic):
                positions = rng.uniform(-1, 2, (2, 19, 3)) @ cell
                _, actual = _cpp.compute_rdf(
                    positions, reduced_cell, np.linalg.inv(reduced_cell),
                    orthorhombic, 3.7, 13, n_threads=2,
                )
                counts = reference_counts(positions, cell, 3.7, 13)
                edges = np.linspace(0.0, 3.7, 14)
                shell_volumes = (4 * np.pi / 3) * np.diff(edges**3)
                n_atoms = positions.shape[1]
                expected = counts * abs(np.linalg.det(cell)) / (
                    n_atoms * (n_atoms - 1) * shell_volumes
                )
                assert_allclose(actual, expected, rtol=1e-14, atol=0.)

    def test_cutoff_bins_and_periodic_boundary(self):
        cell = np.eye(3) * 16
        # Distances 0, 1 (an exact bin edge), 2 (excluded cutoff), and
        # 15.5 (wrapped to 0.5).
        positions = np.array([[[0., 0., 0.], [0., 0., 0.], [1., 0., 0.],
                               [2., 0., 0.], [15.5, 0., 0.]]])
        centers, g_r = _cpp.compute_rdf(positions, cell, np.linalg.inv(cell), True, 2., 2)
        assert_array_equal(centers, [0.5, 1.5])
        shell_volumes = (4 * np.pi / 3) * np.array([1., 7.])
        assert_allclose(g_r, np.array([[6., 8.]]) * 16**3 / (5 * 4 * shell_volumes))

    def test_single_frame_normalization(self):
        atoms = Atoms(symbols=['Si', 'O', 'Si'], cell=np.eye(3) * 8,
                      positions=np.array([[0., 0., 0.], [1., 0., 0.], [3., 0., 0.]]))
        result = calculate_rdf(atoms, 4., 4)
        shells = 4 * np.pi / 3 * np.diff(np.arange(5.) ** 3)
        assert_allclose(result['g_r'], np.array([0, 2, 2, 2]) * 512 / (6 * shells))

    def test_clamped_centers_and_normalization(self):
        atoms = Atoms(symbols=['Si', 'Si'], cell=np.eye(3) * 10,
                      positions=np.array([[0., 0., 0.], [2.75, 0., 0.]]))
        result = calculate_rdf(atoms, 6., 2)
        assert_array_equal(result['r'], [1.25, 3.75])
        shell = (4 * np.pi / 3) * (5.**3 - 2.5**3)
        assert_allclose(result['g_r'], [0., 1000 / shell])

    def test_batch_invariance(self):
        frames = [Atoms(symbols=['Si', 'O', 'Si'], cell=np.eye(3) * 8,
                        positions=np.array([[0., 0., 0.], [1. + i * .1, 0., 0.],
                                            [3., 0., 0.]])) for i in range(3)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'trajectory'
            path.touch()
            trajectory = Trajectory(path, range(len(frames)), lambda path, offset: frames[offset])
            for partial, shape in ((False, (3, 8)), (True, (3, 3, 8))):
                with self.subTest(partial=partial):
                    first = calculate_rdf(trajectory, 4., 8, batch_size=1, partial=partial)
                    second = calculate_rdf(
                        trajectory, 4., 8, batch_size=3, partial=partial, n_threads=2
                    )
                    assert_array_equal(first['r'], second['r'])
                    assert_array_equal(first['g_r'], second['g_r'])
                    self.assertEqual(first['g_r'].shape, shape)

    def test_varying_cell_across_batches(self):
        frames = [Atoms(symbols=['Si', 'Si'], cell=np.eye(3) * length,
                        positions=np.array([[0., 0., 0.], [1., 0., 0.]]))
                  for length in (8, 9)]
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'trajectory'
            path.touch()
            trajectory = Trajectory(path, range(len(frames)), lambda path, offset: frames[offset])
            with self.assertRaisesRegex(ValueError, 'fixed cell'):
                calculate_rdf(trajectory, 3., 4, batch_size=1)

    def test_partial_pair_order_and_normalization(self):
        atoms = Atoms(symbols=['Si', 'O', 'Si'], cell=np.eye(3) * 8,
                      positions=np.array([[0., 0., 0.], [0.5, 0., 0.], [1.5, 0., 0.]]))
        result = calculate_rdf(
            atoms, 3., 3, partial=True,
            species_pairs=[('O', 'Si'), ('Si', 'O'), ('Si', 'Si'), ('O', 'O')],
        )
        self.assertEqual(result['pairs'], (('O', 'Si'), ('Si', 'Si'), ('O', 'O')))
        shell_volumes = (4 * np.pi / 3) * np.diff(np.arange(4.)**3)
        expected = 512 / shell_volumes * np.array([[0.5, 0.5, 0.], [0., 1., 0.], [0., 0., 0.]])
        assert_allclose(result['g_r'], expected)

        with self.assertRaisesRegex(ValueError, 'requires explicit partial=True'):
            calculate_rdf(atoms, 3., 3, species_pairs=[('Si', 'O')])

    def test_single_atom(self):
        atoms = Atoms(symbols=['Si'], cell=np.eye(3) * 8, positions=np.zeros((1, 3)))
        with self.assertRaisesRegex(ValueError, 'less than two atoms'):
            calculate_rdf(atoms, 3., 6)


if __name__ == '__main__':
    unittest.main()
