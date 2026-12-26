from logging import INFO, WARNING

import numpy as np
import pytest

from isse.core.structures import Atoms
from isse.io import read, write
from isse.io.convert import _replicate_atoms, convert, run_equivalence_tests


@pytest.fixture
def original():
    return Atoms(
        symbols=["Si", "O", "Si"],
        cell=10.0 * np.eye(3),
        positions=np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 5.0], [4.0, 5.0, 6.0]]),
        arrays={"id": np.array([9, 3, 7], dtype=np.int64)},
    )


def test_convert_extxyz_to_lammps_preserves_fractional_physical_time(tmp_path, original):
    source = tmp_path / "timed.xyz"
    target = tmp_path / "timed.dump"
    original.info["time"] = "0.5"
    write(source, original, format="extxyz")

    convert(source, target, "extxyz", "lammps-dump", output_units="metal")

    restored = read(target, format="lammps-dump", units="metal")[0]
    assert restored.info == {"timestep": "0", "time": "0.5"}


def test_equivalence_rejects_changed_positions(tmp_path, original, caplog, capsys):
    path = tmp_path / "shifted.xyz"
    shifted = Atoms(
        symbols=original.symbols, cell=original.cell, positions=original.positions + 2.0,
    )
    write(path, shifted, format="extxyz")

    caplog.set_level("INFO", logger="isse.io.convert")
    assert run_equivalence_tests(original, path, "extxyz") is False
    assert ("isse.io.convert", INFO, "[PASS] frame count: 1") in caplog.record_tuples
    assert ("isse.io.convert", WARNING, "[FAIL] fractional positions differ") in caplog.record_tuples
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("pbc", "reference_y", "converted_y", "expected"),
    [
        pytest.param([True, True, True], 1e-12, 1 - 1e-12, True, id="across-boundary"),
        pytest.param([True, True, True], 0.25, 1.25, True, id="whole-periodic-shift"),
        pytest.param([True, False, True], 0.25, 1.25, False, id="nonperiodic-shift"),
        pytest.param(None, 0.25, 1.25, True, id="unspecified-pbc"),
        pytest.param([True, True, True], 0.8, 0.80000005, True, id="within-absolute-tolerance"),
        pytest.param([True, True, True], 0.8, 0.800005, False, id="above-absolute-tolerance"),
    ],
)
def test_equivalence_compares_fractional_differences_in_a_triclinic_cell(
    tmp_path, pbc, reference_y, converted_y, expected
):
    cell = np.array([[10., 0., 0.], [2., 8., 0.], [1., 1., 7.]])
    reference = Atoms(
        symbols=["Si"], cell=cell, positions=np.array([[0.2, reference_y, 0.3]]) @ cell,
        pbc=pbc,
    )
    converted = Atoms(
        symbols=["Si"], cell=cell, positions=np.array([[0.2, converted_y, 0.3]]) @ cell,
        pbc=pbc,
    )
    path = tmp_path / "triclinic.xyz"
    write(path, converted, format="extxyz")

    assert run_equivalence_tests(reference, path, "extxyz") is expected


def test_equivalence_accepts_poscar_species_grouping(tmp_path, original):
    path = tmp_path / "POSCAR"
    write(path, original, format="poscar")

    assert run_equivalence_tests(original, path, "poscar") is True


def test_equivalence_accepts_dump_ordered_by_atom_id(tmp_path, original):
    path = tmp_path / "atoms.dump"
    write(path, original, format="lammps-dump", units="metal")

    assert run_equivalence_tests(original, path, "lammps-dump", output_units="metal") is True


def test_equivalence_rejects_different_atom_counts(tmp_path, original):
    path = tmp_path / "shortened.xyz"
    shortened = Atoms(
        symbols=original.symbols[:2], cell=original.cell, positions=original.positions[:2],
    )
    write(path, shortened, format="extxyz")

    assert run_equivalence_tests(original, path, "extxyz") is False


def test_replication_preserves_per_atom_array_order_and_global_metadata():
    tensors = np.array([[[1, 2]], [[3, 4]]], dtype=np.int16)
    metadata = {"labels": ["not", "per-atom", "data"]}
    original = Atoms(
        ["Si", "O"], 10. * np.eye(3), [[1., 1., 1.], [2., 2., 2.]],
        arrays={
            "id": np.array([5, 2]), "custom": tensors,
            "groups": np.array([3, 8], dtype=np.int64), "type": np.array([2, 1]),
        },
        info=metadata,
    )
    result = _replicate_atoms(original, (2, 1, 2))
    shifts = np.array([[0, 0, 0], [0, 0, 10], [10, 0, 0], [10, 0, 10]])
    np.testing.assert_allclose(
        result.positions, (original.positions[None] + shifts[:, None]).reshape(-1, 3),
        rtol=0., atol=4e-15,
    )
    assert result.symbols == ["Si", "O"] * 4
    np.testing.assert_array_equal(result.arrays["id"], np.arange(1, 9, dtype=np.int64), strict=True)
    np.testing.assert_array_equal(result.arrays["groups"], [3, 8] * 4)
    np.testing.assert_array_equal(result.arrays["type"], [2, 1] * 4)
    np.testing.assert_array_equal(result.arrays["custom"], np.concatenate([tensors] * 4), strict=True)
    assert result.info is not metadata
    assert result.info["labels"] is metadata["labels"]


@pytest.mark.parametrize("value", [np.array(1), [1, 2, 3], np.ones((2, 2))])
def test_replication_rejects_invalid_per_atom_array(original, value):
    original.arrays["custom"] = value
    with pytest.raises(ValueError, match=r"'custom'.*NumPy array.*3"):
        _replicate_atoms(original, (2, 1, 1))


@pytest.fixture
def slab_xyz(tmp_path):
    path = tmp_path / "slab.xyz"
    path.write_text(
        '1\nLattice="4 0 0 1 6 0 0.5 0.75 8" Properties=species:S:1:pos:R:3 '
        'pbc="T F T" Time=0\nSi 0.375 7.6875 2\n',
        encoding="utf-8",
    )
    return path


def test_replication_preserves_periodic_boundary_flags(slab_xyz):
    original = read(slab_xyz, format="extxyz")[0]

    replicated = _replicate_atoms(original, (2, 1, 1))

    assert replicated.pbc == [True, False, True]
    assert replicated.pbc is not original.pbc


def test_conversion_replication_does_not_wrap_nonperiodic_direction(slab_xyz, tmp_path):
    path = tmp_path / "replicated.xyz"

    convert(slab_xyz, path, "extxyz", "extxyz", replicate=(2, 1, 1))

    replicated = read(path, format="extxyz")[0]
    np.testing.assert_allclose(
        replicated.positions, [[8.375, 7.6875, 2.], [4.375, 7.6875, 2.]],
        rtol=0., atol=1e-14,
    )
