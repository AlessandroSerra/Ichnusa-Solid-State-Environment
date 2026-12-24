import numpy as np
import pytest

from isse.core.structures import Atoms
from isse.io import parse_lammps_data, parse_lammps_dump, write_lammps_data


_DATA = """LAMMPS data file

2 atoms
2 atom types

0 10 xlo xhi
0 10 ylo yhi
0 10 zlo zhi

Masses

1 28.085
2 15.999

Atoms # atomic

9 2 4 5 6
3 1 1 2 3
"""


@pytest.mark.parametrize("separator", ["", "\n", "\n\n# Velocities by atom ID\n"])
def test_data_matches_velocities_by_id(tmp_path, separator):
    path = tmp_path / "atoms.data"
    path.write_text(_DATA + separator + "Velocities\n\n3 1 2 3\n9 4 5 6\n")

    atoms = parse_lammps_data(path, units="metal", symbols=["Si", "O"])

    assert atoms.symbols == ["Si", "O"]
    np.testing.assert_array_equal(atoms.positions, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(
        atoms.velocities, [[0.001, 0.002, 0.003], [0.004, 0.005, 0.006]]
    )


@pytest.mark.parametrize("second_id", [3, 10])
def test_data_rejects_duplicate_or_unknown_velocity_ids(tmp_path, second_id):
    path = tmp_path / "atoms.data"
    path.write_text(_DATA + f"\nVelocities\n\n3 1 2 3\n{second_id} 4 5 6\n")

    with pytest.raises(ValueError, match="ID"):
        parse_lammps_data(path, units="real")


def test_data_distinguishes_absent_and_truncated_velocities(tmp_path):
    path = tmp_path / "atoms.data"
    path.write_text(_DATA + "\n")
    assert parse_lammps_data(path, units="real").velocities is None

    path.write_text(_DATA + "\nVelocities\n\n3 1 2 3\n")
    with pytest.raises(ValueError, match="Velocities"):
        parse_lammps_data(path, units="real")


def test_data_writer_separates_velocity_section(tmp_path):
    path = tmp_path / "atoms.data"
    atoms = Atoms(
        symbols=["Si"],
        cell=10 * np.eye(3),
        positions=np.array([[1.0, 2.0, 3.0]]),
        velocities=np.array([[0.1, 0.2, 0.3]]),
    )
    write_lammps_data(path, atoms, units="real")
    assert "\n\nVelocities\n\n" in path.read_text()
    np.testing.assert_array_equal(parse_lammps_data(path).velocities, atoms.velocities)


def _dump_frame(step, columns, rows):
    return f"""ITEM: TIMESTEP
{step}
ITEM: NUMBER OF ATOMS
2
ITEM: BOX BOUNDS pp pp pp
0 10
0 10
0 10
ITEM: ATOMS {columns}
{rows}
"""


def test_dump_keeps_all_fields_aligned_across_shuffled_frames(tmp_path):
    path = tmp_path / "atoms.dump"
    columns = "id type mass x y z xu yu zu vx vy vz fx fy fz"
    first = "3 1 28.085 1 0 0 11 0 0 1 0 0 2 0 0"
    second = "9 2 15.999 4 0 0 14 0 0 4 0 0 5 0 0"
    path.write_text(
        _dump_frame(0, columns, f"{first}\n{second}")
        + _dump_frame(1, columns, f"{second}\n{first}")
    )

    trajectory = parse_lammps_dump(path, units="metal")
    for frame in trajectory:
        assert frame.symbols == ["Si", "O"]
        np.testing.assert_array_equal(frame.arrays["id"], [3, 9])
        np.testing.assert_array_equal(frame.arrays["type"], [1, 2])
        np.testing.assert_array_equal(frame.masses, [28.085, 15.999])
        np.testing.assert_array_equal(frame.positions[:, 0], [1, 4])
        np.testing.assert_array_equal(frame.unwrapped_positions[:, 0], [11, 14])
        np.testing.assert_array_equal(frame.velocities[:, 0], [0.001, 0.004])
        np.testing.assert_array_equal(frame.forces[:, 0], [2, 5])


def test_dump_without_ids_preserves_file_order(tmp_path):
    path = tmp_path / "atoms.dump"
    path.write_text(_dump_frame(0, "type xs ys zs", "2 0.4 0 0\n1 0.1 0 0"))
    frame = parse_lammps_dump(path, units="real", symbols=["Si", "O"])[0]
    assert frame.symbols == ["O", "Si"]
    np.testing.assert_array_equal(frame.positions[:, 0], [4, 1])


def test_dump_rejects_duplicate_ids_when_reading_frame(tmp_path):
    path = tmp_path / "atoms.dump"
    path.write_text(_dump_frame(0, "id type x y z", "3 1 1 0 0\n3 1 4 0 0"))
    trajectory = parse_lammps_dump(path, units="real", symbols=["Si"])
    with pytest.raises(ValueError, match="ID"):
        trajectory[0]
