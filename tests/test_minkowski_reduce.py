from itertools import product

import numpy as np
import pytest

from isse.helpers import minkowski_reduce


@pytest.mark.parametrize(
    ("cell", "expected_squared_lengths"),
    [
        (np.array([[2, 0, 0], [-1, 2, 0], [1, 1, 2]]), [4, 5, 5]),
        (np.array([[1, 0, 0], [1000, 1, 0], [0, 0, 2]]), [1, 1, 4]),
    ],
)
def test_minkowski_reduce_preserves_lattice(cell, expected_squared_lengths):
    reduced, transform = minkowski_reduce(cell)

    assert np.issubdtype(transform.dtype, np.integer)
    assert abs(np.linalg.det(transform)) == pytest.approx(1.0)
    np.testing.assert_allclose(reduced, transform @ cell, atol=1e-12)
    np.testing.assert_allclose(np.sum(reduced**2, axis=1), expected_squared_lengths)


@pytest.mark.parametrize("cell", [np.eye(2), np.zeros((3, 3)), np.diag([1, 1, np.inf])])
def test_minkowski_reduce_rejects_invalid_cells(cell):
    with pytest.raises(ValueError):
        minkowski_reduce(cell)


def test_anisotropic_reduction_keeps_nearest_image_in_neighbor_cells():
    cell = np.array([[1, 0, 0], [4, 1e9, 0], [0, 0, 1e9]])
    displacement = 0.4 * cell[1]
    expected = displacement - 2 * cell[0]

    reduced, _ = minkowski_reduce(cell)
    # First center the displacement in the reduced basis, then search its neighbors.
    fractional = np.linalg.solve(reduced.T, displacement)
    centered = displacement - np.rint(fractional) @ reduced
    shifts = np.array(list(product((-1, 0, 1), repeat=3)))
    corrections = -shifts @ reduced
    images = centered + corrections

    # Compare squared distances relative to the centered vector. A direct norm
    # comparison rounds away differences in x when the y component is 4e8.
    distance_changes = np.sum(corrections * (2 * centered + corrections), axis=1)
    nearest = images[np.argmin(distance_changes)]
    np.testing.assert_allclose(nearest, expected, rtol=0, atol=1e-12)
