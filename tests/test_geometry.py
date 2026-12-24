import itertools

import numpy as np
import pytest

from isse._cpp import mic_displacements
from isse.helpers import minimum_image_distances, unwrap_trajectory, wrap_positions
from isse.helpers.geometry import (
    _is_orthorhombic,
    minimum_image_displacements,
    pairwise_displacements_mic,
    pairwise_distances_mic,
)
from isse.helpers.minkowski_reduce import minkowski_reduce

_OFFSETS = np.array(list(itertools.product((-1, 0, 1), repeat=3)), dtype=np.float64)


def _reference_mic(displacements, reduced):
    """Riferimento indipendente: arrotonda in coordinate frazionarie, poi
    prova le 27 immagini vicine e tiene quella di norma minima."""
    base = np.rint(displacements @ np.linalg.inv(reduced))
    start = displacements - base @ reduced
    candidates = start[:, None, :] - _OFFSETS @ reduced
    best = np.linalg.norm(candidates, axis=-1).argmin(axis=1)
    return candidates[np.arange(len(displacements)), best]


def _reduced_cell(cell):
    reduced, _ = minkowski_reduce(np.asarray(cell, dtype=np.float64))
    return reduced, np.linalg.inv(reduced)


def test_pairwise_distances_mic_in_hexagonal_cell():
    cell = np.array([[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 2]])
    displacement = np.array([0.49, -0.48, 0]) @ cell
    expected = np.linalg.norm(displacement - cell[0])
    positions = np.array([displacement, np.zeros(3)])

    np.testing.assert_allclose(
        pairwise_distances_mic(positions, cell), [[0, expected], [expected, 0]]
    )


def test_pairwise_distances_mic_returns_symmetric_matrix_and_optional_reduced_cell():
    cell = 10 * np.eye(3)
    positions = np.array([[0, 0, 0], [9, 0, 0], [2, 0, 0]], dtype=np.float64)
    expected = np.array([[0, 1, 2], [1, 0, 3], [2, 3, 0]], dtype=np.float64)

    distances, reduced = pairwise_distances_mic(
        positions, cell, return_reduced_cell=True
    )

    np.testing.assert_allclose(distances, expected)
    np.testing.assert_array_equal(reduced, minkowski_reduce(cell)[0])


def test_orthorhombic_shortcut_matches_neighbor_search_for_rotated_cell():
    cell = np.array([[3, 4, 0], [-4, 3, 0], [0, 0, 6]], dtype=np.float64)
    reduced, reduced_inv = _reduced_cell(cell)
    displacement = (np.array([0.8, -0.3, 0.6]) @ reduced).reshape(1, 3)

    assert _is_orthorhombic(reduced)
    fast = mic_displacements(displacement, reduced, reduced_inv, is_orthorhombic=True)
    general = mic_displacements(
        displacement, reduced, reduced_inv, is_orthorhombic=False
    )

    assert fast.shape == general.shape == (1, 3)
    np.testing.assert_allclose(np.linalg.norm(fast), np.linalg.norm(general))
    np.testing.assert_allclose(
        np.linalg.norm(fast),
        np.linalg.norm(_reference_mic(displacement, reduced)),
    )


@pytest.mark.parametrize(
    "cell",
    [
        np.array([[3, 4, 0], [-4, 3, 0], [0, 0, 6]]),  # ortorombica ruotata
        np.array([[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 2]]),  # esagonale
        np.array([[2, 0, 0], [0.7, 1.9, 0], [0.4, 0.3, 2.5]]),  # triclinica
    ],
)
def test_mic_displacements_matches_numpy_reference(cell):
    reduced, reduced_inv = _reduced_cell(cell)
    rng = np.random.default_rng(0)
    # coordinate frazionarie fino a +-3 celle, per esercitare il wrapping
    displacements = rng.uniform(-3, 3, size=(200, 3)) @ reduced

    result = mic_displacements(
        displacements, reduced, reduced_inv, is_orthorhombic=_is_orthorhombic(reduced)
    )
    expected = _reference_mic(displacements, reduced)

    assert result.shape == displacements.shape
    # le norme coincidono (i vettori possono differire solo in caso di parita')
    np.testing.assert_allclose(
        np.linalg.norm(result, axis=1), np.linalg.norm(expected, axis=1), atol=1e-12
    )
    # il risultato differisce dall'input per un vettore di reticolo intero
    shift = (displacements - result) @ reduced_inv
    np.testing.assert_allclose(shift, np.rint(shift), atol=1e-9)


def test_mic_displacements_preserves_order_and_handles_small_batches():
    cell = 10 * np.eye(3)
    reduced, reduced_inv = _reduced_cell(cell)
    displacements = np.array([[9, 0, 0], [0, -6, 0], [1, 2, 3]], dtype=np.float64)
    expected = np.array([[-1, 0, 0], [0, 4, 0], [1, 2, 3]], dtype=np.float64)

    result = mic_displacements(
        displacements, reduced, reduced_inv, is_orthorhombic=True
    )
    np.testing.assert_allclose(result, expected)

    one = mic_displacements(
        displacements[:1], reduced, reduced_inv, is_orthorhombic=True
    )
    assert one.shape == (1, 3)
    np.testing.assert_allclose(one, expected[:1])

    empty = mic_displacements(
        displacements[:0], reduced, reduced_inv, is_orthorhombic=True
    )
    assert empty.shape == (0, 3)


def test_mic_displacements_norms_match_pairwise_distances_mic():
    cell = np.array([[2, 0, 0], [0.7, 1.9, 0], [0.4, 0.3, 2.5]])
    reduced, reduced_inv = _reduced_cell(cell)
    rng = np.random.default_rng(1)
    positions = rng.uniform(-2, 2, size=(20, 3)) @ cell

    diffs = (positions[:, None, :] - positions[None, :, :]).reshape(-1, 3)
    result = mic_displacements(
        diffs, reduced, reduced_inv, is_orthorhombic=_is_orthorhombic(reduced)
    )

    np.testing.assert_allclose(
        np.linalg.norm(result, axis=1).reshape(20, 20),
        pairwise_distances_mic(positions, cell),
        atol=1e-12,
    )


def test_pairwise_distances_mic_accepts_strided_and_empty_positions():
    cell = 10 * np.eye(3)
    padded = np.array([[0, 0, 0, 0, 0, 0], [9, 0, 0, 0, 0, 0]], dtype=np.float64)
    positions = padded[:, ::2]

    np.testing.assert_allclose(
        pairwise_distances_mic(positions, cell), [[0, 1], [1, 0]]
    )
    assert pairwise_distances_mic(positions[:0], cell).shape == (0, 0)


def test_minimum_image_displacements_can_shift_two_cells_from_floor_wrapping():
    cell = np.array([[1.0, 0, 0], [-0.49, 10, 0], [-0.49, -4.9, 100]])
    displacement = np.array([0.99, 0.30, 0.51]) @ cell

    # The unique nearest image has lattice shift (-2, -1, -1).
    # A 27-neighbor search centered by floor cannot reach it.
    np.testing.assert_allclose(
        minimum_image_displacements(displacement, cell),
        [-0.4269, -4.599, -49.0],
        rtol=0,
        atol=1e-12,
    )


def test_pairwise_displacements_mic_in_anisotropic_cell():
    cell = np.array([[1.0, 0, 0], [4, 1e9, 0], [0, 0, 1e9]])
    positions = np.array([0.4 * cell[1], np.zeros(3)])

    vectors = pairwise_displacements_mic(positions, cell)

    np.testing.assert_allclose(vectors[0, 1], [-0.4, 4e8, 0], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(vectors, -vectors.swapaxes(0, 1))
    np.testing.assert_allclose(
        np.linalg.norm(vectors, axis=-1), pairwise_distances_mic(positions, cell)
    )


@pytest.mark.parametrize(
    "function", [pairwise_distances_mic, pairwise_displacements_mic]
)
def test_mic_rejects_non_float64_inputs(function):
    positions = np.zeros((2, 3))
    cell = np.eye(3)

    with pytest.raises(TypeError, match="float64"):
        function(positions.astype(np.float32), cell)
    with pytest.raises(TypeError, match="float64"):
        function(positions, cell.astype(np.float32))


def test_minimum_image_distances_preserves_batch_shape_in_skewed_cell():
    cell = np.array([[1, 0, 0], [-0.5, np.sqrt(3) / 2, 0], [0, 0, 2]])
    displacement = np.array([0.49, -0.48, 0]) @ cell
    expected = np.linalg.norm(displacement - cell[0])
    displacements = np.array([[displacement, cell[2]], [-displacement, cell[0]]])

    np.testing.assert_allclose(
        minimum_image_distances(displacements, cell),
        [[expected, 0], [expected, 0]],
        atol=1e-14,
    )
    distance = minimum_image_distances(displacement, cell)
    assert np.isscalar(distance)
    assert distance == pytest.approx(expected)


def test_wrap_positions_respects_periodic_lattice_directions():
    cell = np.array([[4., 0., 0.], [1., 6., 0.], [0.5, 0.75, 8.]])
    fractional = np.array([[-0.25, 1.25, 1.50]])
    positions = fractional @ cell

    for pbc, expected in (
        (None, [[0.75, 0.25, 0.5]]),
        ([True, False, True], [[0.75, 1.25, 0.5]]),
        ([False, False, False], fractional),
    ):
        np.testing.assert_allclose(
            wrap_positions(positions, cell, pbc=pbc), np.asarray(expected) @ cell,
            rtol=0., atol=1e-14,
        )


@pytest.mark.parametrize("changing_cell", [False, True])
def test_unwrap_positions_uses_the_instantaneous_cell(changing_cell):
    cell = 10.0 * np.eye(3)
    lengths = np.array([10.0, 12.0, 14.0]) if changing_cell else np.full(3, 10.0)
    cells = lengths[:, None, None] * np.eye(3) if changing_cell else cell
    wrapped = np.zeros((3, 1, 3))
    wrapped[:, 0, 0] = np.array([0.9, 0.1, 0.3]) * lengths
    expected = np.zeros_like(wrapped)
    expected[:, 0, 0] = np.array([0.9, 1.1, 1.3]) * lengths

    np.testing.assert_allclose(unwrap_trajectory(wrapped, cells), expected)
