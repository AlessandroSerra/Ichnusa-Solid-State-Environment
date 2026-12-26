import numpy as np
import numpy.testing as npt
import pytest

from isse.core.structures import Atoms, Trajectory
from isse.helpers.geometry import pairwise_distances_mic


def test_atoms_normalizes_physical_fields_to_float64():
    positions = np.array([[0, 0, 0], [9, 0, 0]], dtype=np.int64)
    velocities = np.array([[0.5, 0, 0], [0, -0.5, 0]], dtype=np.float32)
    physical_fields = {
        "cell": [[10, 0, 0], [0, 10, 0], [0, 0, 10]],
        "positions": positions,
        "unwrapped_positions": [[0, 0, 0], [-1, 0, 0]],
        "velocities": velocities,
        "forces": [[0, 0, 0], [0, 0, 0]],
        "masses": [1, 1],
    }
    atoms = Atoms(symbols=["H", "H"], **physical_fields)

    for name, value in physical_fields.items():
        stored = getattr(atoms, name)
        assert stored.dtype == np.float64
        npt.assert_array_equal(stored, value)
    assert not np.shares_memory(atoms.positions, positions)
    assert not np.shares_memory(atoms.velocities, velocities)
    distances = pairwise_distances_mic(atoms.positions, atoms.cell)
    npt.assert_array_equal(np.diag(distances), [0, 0])
    # The fractional-coordinate calculation uses the nonexact reciprocal 1/10.
    npt.assert_allclose(distances[[0, 1], [1, 0]], 1, rtol=0, atol=4 * np.finfo(float).eps)


def test_atoms_reuses_float64_arrays_without_requiring_contiguity():
    cell = np.eye(3)
    positions = np.zeros((2, 6))[:, ::2]
    assert not positions.flags.c_contiguous
    atoms = Atoms(symbols=["H", "H"], cell=cell, positions=positions)

    assert atoms.cell is cell
    assert atoms.positions is positions
    assert atoms.velocities is None


@pytest.mark.parametrize("value", [True, "1", 1 + 0j, object()])
def test_atoms_rejects_non_real_numeric_dtypes(value):
    with pytest.raises(TypeError, match="positions.*real numeric"):
        Atoms(symbols=["H"], cell=np.eye(3), positions=np.full((1, 3), value))


@pytest.mark.parametrize("pbc", [
    [True, False, True], (True, np.bool_(False), True), np.array([True, False, True]),
])
def test_atoms_normalizes_pbc_to_python_booleans(pbc):
    atoms = Atoms(symbols=["H"], cell=np.eye(3), positions=np.zeros((1, 3)), pbc=pbc)
    assert isinstance(atoms.pbc, list)
    assert atoms.pbc == [True, False, True]
    assert all(type(flag) is bool for flag in atoms.pbc)


def test_atoms_preserves_unspecified_pbc():
    atoms = Atoms(symbols=["H"], cell=np.eye(3), positions=np.zeros((1, 3)), pbc=None)
    assert atoms.pbc is None


@pytest.mark.parametrize("pbc, error", [
    ([True, False], ValueError),
    ([True, False, True, False], ValueError),
    (np.array([[True, False, True]]), ValueError),
    (np.array(True), ValueError),
    (["False", False, True], TypeError),
    ([1, False, True], TypeError),
    (np.array([1, 0, 1]), TypeError),
    ("TFT", TypeError),
    (True, TypeError),
])
def test_atoms_rejects_malformed_pbc(pbc, error):
    with pytest.raises(error, match="pbc"):
        Atoms(symbols=["H"], cell=np.eye(3), positions=np.zeros((1, 3)), pbc=pbc)


@pytest.mark.parametrize("selection, expected", [
    (slice(1, 4), [1, 2, 3]), (slice(None, None, -2), [4, 2, 0]), (slice(3, 3), []),
])
def test_single_file_slicing_preserves_laziness_and_batch_reader(tmp_path, selection, expected):
    path = tmp_path / "frames.xyz"
    path.touch()
    requests = []

    def read_batch(filepath, offsets, n_threads):
        requests.append((filepath, list(offsets), n_threads))
        return [Atoms(["H"], np.eye(3), [[i, 0, 0]]) for i in offsets]

    def read_frame(filepath, offset):
        pytest.fail("Expected slicing to be lazy and loading to use the batch reader")

    trajectory = Trajectory(path, range(5), read_frame, batch_reader=read_batch)
    selected = trajectory[selection]
    assert requests == []
    assert selected.paths == ((path,) if expected else ())
    assert [f.positions[0, 0] for f in selected.read_frames(n_threads=2)] == expected
    assert requests == ([(path, expected, 2)] if expected else [])


def test_atoms_checks_shape_of_array_like_input():
    with pytest.raises(ValueError, match=r"masses must have shape \(n_atoms,\)"):
        Atoms(symbols=["H"], cell=np.eye(3), positions=np.zeros((1, 3)), masses=[[1]])
