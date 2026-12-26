import numpy as np
import pytest

from isse.io import read


@pytest.fixture
def poscar_with_selective_dynamics(tmp_path):
    path = tmp_path / "POSCAR"

    def write(mode):
        path.write_text(
            "Silicon cell\n2\n2 0 0\n1 3 0\n0 0 4\nSi\n1\n"
            f"Selective dynamics\n{mode}\n0.25 0.50 0.75 T F T\n",
            encoding="utf-8",
        )
        return path

    return write


@pytest.mark.parametrize("mode", ["Scaled", "Selective dynamics"])
def test_poscar_rejects_unsupported_mode_after_selective_dynamics(
    poscar_with_selective_dynamics, mode, caplog
):
    path = poscar_with_selective_dynamics(mode)

    with pytest.raises(ValueError, match="not a valid POSCAR coordinate format"):
        read(path, format="vasp")

    assert not caplog.messages


@pytest.mark.parametrize(
    ("mode", "expected"),
    [("Direct", [2.0, 3.0, 6.0]), ("Cartesian", [0.5, 1.0, 1.5]), ("K", [0.5, 1.0, 1.5])],
)
def test_poscar_reads_coordinates_and_warns_about_ignored_selective_dynamics(
    poscar_with_selective_dynamics, mode, expected, caplog
):
    path = poscar_with_selective_dynamics(mode)

    atoms = read(path, format="vasp")

    np.testing.assert_array_equal(atoms.positions, [expected])
    assert caplog.messages.count("Selective dynamics flags are ignored.") == 1


def test_poscar_rejects_negative_species_count_even_with_positive_total(tmp_path):
    path = tmp_path / "POSCAR"
    path.write_text(
        "Silicon and oxygen cell\n1\n2 0 0\n0 2 0\n0 0 2\nSi O\n-1 2\n"
        "Direct\n0.25 0.50 0.75\n0.50 0.50 0.50\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="POSCAR species counts must be non-negative"):
        read(path, format="vasp")


def test_poscar_accepts_zero_count_for_one_species(tmp_path):
    path = tmp_path / "POSCAR"
    path.write_text(
        "Silicon and oxygen cell\n1\n2 0 0\n0 2 0\n0 0 2\nSi O\n0 1\n"
        "Direct\n0.25 0.50 0.75\n",
        encoding="utf-8",
    )

    atoms = read(path, format="vasp")

    assert atoms.symbols == ["O"]
    np.testing.assert_array_equal(atoms.positions, [[0.5, 1.0, 1.5]])


@pytest.mark.parametrize(
    ("last_row", "message"),
    [
        pytest.param("", "Missing POSCAR position row for ion 2", id="eof"),
        pytest.param("0.1 0.2\n", "ion 2 must contain at least three coordinates", id="short"),
        pytest.param("\n", "ion 2 must contain at least three coordinates", id="blank"),
    ],
)
def test_poscar_rejects_incomplete_position_rows(tmp_path, last_row, message):
    path = tmp_path / "POSCAR"
    path.write_text(
        "Silicon cell\n1\n2 0 0\n0 2 0\n0 0 2\nSi\n2\nDirect\n0.25 0.50 0.75\n"
        + last_row,
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=message):
        read(path, format="vasp")


def test_poscar_accepts_complete_last_position_without_newline(tmp_path):
    path = tmp_path / "POSCAR"
    path.write_text(
        "Silicon cell\n1\n2 0 0\n0 2 0\n0 0 2\nSi\n2\nDirect\n"
        "0.25 0.50 0.75\n0.125 0.25 0.5 T F T",
        encoding="utf-8",
    )

    atoms = read(path, format="vasp")

    np.testing.assert_array_equal(atoms.positions, [[0.5, 1.0, 1.5], [0.25, 0.5, 1.0]])
