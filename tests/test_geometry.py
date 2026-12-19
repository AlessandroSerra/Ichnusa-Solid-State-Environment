import numpy as np
import pytest

from isse._cpp import minimum_image_displacement
from isse.helpers.geometry import (
    _is_orthorhombic,
    displacements_mic,
    dist_mic,
)
from isse.helpers.minkowski_reduce import minkowski_reduce


def test_dist_mic_in_hexagonal_cell():
    cell = np.array([[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 2]])
    displacement = np.array([0.49, -0.48, 0]) @ cell
    expected = np.linalg.norm(displacement - cell[0])
    positions = np.array([displacement, np.zeros(3)])

    np.testing.assert_allclose(
        dist_mic(positions, cell), [[0, expected], [expected, 0]]
    )


def test_dist_mic_returns_symmetric_matrix_and_optional_reduced_cell():
    cell = 10 * np.eye(3)
    positions = np.array([[0, 0, 0], [9, 0, 0], [2, 0, 0]], dtype=np.float64)
    expected = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype=np.float64)

    distances, reduced = dist_mic(positions, cell, return_reduced_cell=True)

    np.testing.assert_allclose(distances, expected)
    np.testing.assert_array_equal(reduced, minkowski_reduce(cell)[0])


def test_orthorhombic_shortcut_matches_neighbor_search_for_rotated_cell():
    cell = np.array([[3, 4, 0], [-4, 3, 0], [0, 0, 6]], dtype=np.float64)
    reduced, _ = minkowski_reduce(cell)
    reduced_inv = np.linalg.inv(reduced)
    displacement = np.array([0.8, -0.3, 0.6]) @ reduced

    assert _is_orthorhombic(reduced)
    fast = minimum_image_displacement(
        displacement, reduced, reduced_inv, is_orthorhombic=True
    )
    general = minimum_image_displacement(
        displacement, reduced, reduced_inv, is_orthorhombic=False
    )
    np.testing.assert_allclose(np.linalg.norm(fast), np.linalg.norm(general))


def test_dist_mic_accepts_strided_and_empty_positions():
    cell = 10 * np.eye(3)
    padded = np.array([[0, 0, 0, 0, 0, 0], [9, 0, 0, 0, 0, 0]], dtype=np.float64)
    positions = padded[:, ::2]

    np.testing.assert_allclose(dist_mic(positions, cell), [[0, 1], [1, 0]])
    assert dist_mic(positions[:0], cell).shape == (0, 0)


def test_displacements_mic_in_anisotropic_cell():
    cell = np.array([[1., 0, 0], [4, 1e9, 0], [0, 0, 1e9]])
    positions = np.array([0.4 * cell[1], np.zeros(3)])

    vectors = displacements_mic(positions, cell)

    np.testing.assert_allclose(vectors[0, 1], [-0.4, 4e8, 0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(vectors, -vectors.swapaxes(0, 1))
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=-1), dist_mic(positions, cell))


@pytest.mark.parametrize("function", [dist_mic, displacements_mic])
def test_mic_rejects_non_float64_inputs(function):
    positions = np.zeros((2, 3))
    cell = np.eye(3)

    with pytest.raises(TypeError, match="float64"):
        function(positions.astype(np.float32), cell)
    with pytest.raises(TypeError, match="float64"):
        function(positions, cell.astype(np.float32))
