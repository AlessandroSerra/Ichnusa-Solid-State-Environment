import numpy as np
import pytest

from isse.core.structures import Atoms
from isse.io import parse_lammps_data, parse_lammps_dump, read, write_lammps_data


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


def test_data_reads_named_headers_and_sections_with_comments(tmp_path):
    path = tmp_path / "layout.data"
    path.write_text("""LAMMPS data file (units real)
# Header entries may be reordered and comments ignored.
0 bonds
2 atom types # two chemical species

-3 7 zlo zhi
0 angles
2 atoms
-1 9 xlo xhi
1.5 -2 0.5 xy xz yz # restricted triclinic
-2 8 ylo yhi

Pair Coeffs # not imported by the atomic reader

1 1.0 1.0
2 1.0 1.0
Atoms # atomic

9 2 4 5 6 0 0 0 # optional image flags
3 1 1 2 3

Velocities # Cartesian
ignored separator line
9 4 5 6
3 1 2 3
Masses # amu

2 15.999
1 28.085
""")
    atoms = read(path, format="lammps-data", symbols=["Si", "O"])
    assert atoms.symbols == ["Si", "O"]
    np.testing.assert_array_equal(atoms.cell, [[10, 0, 0], [1.5, 10, 0], [-2, 0.5, 10]])
    np.testing.assert_array_equal(atoms.positions, [[2, 4, 6], [5, 7, 9]])
    np.testing.assert_array_equal(atoms.velocities, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(atoms.masses, [28.085, 15.999])


def test_data_reads_masses_with_trailing_comment(tmp_path):
    path = tmp_path / "mass_comment.data"
    path.write_text(_DATA.replace("Masses\n", "Masses # amu\n"))
    atoms = parse_lammps_data(path, units="real")
    np.testing.assert_array_equal(atoms.masses, [28.085, 15.999])


@pytest.mark.parametrize("data, message", [
    (_DATA.replace("2 atoms\n", ""), "atoms"),
    (_DATA.replace("0 10 ylo yhi\n", ""), "ylo yhi"),
    (_DATA.replace("2 15.999\n", ""), "Masses row 2"),
    (_DATA.replace("3 1 1 2 3\n", ""), "Atoms row 2"),
    (_DATA + "\nMasses\n\n1 28.085\n2 15.999\n", "Duplicate.*Masses"),
])
def test_data_reports_malformed_header_or_section(tmp_path, data, message):
    path = tmp_path / "malformed.data"
    path.write_text(data)
    with pytest.raises(ValueError, match=message):
        parse_lammps_data(path, units="real")


def test_data_preserves_order_and_velocity_association_for_64_bit_ids(tmp_path):
    large_id = 2**40 + 1
    path = tmp_path / "large_ids.data"
    data = _DATA.replace("9 2 4 5 6", f"{large_id} 2 4 5 6")
    path.write_text(data + f"\nVelocities\n\n{large_id} 4 5 6\n3 1 2 3\n")
    atoms = parse_lammps_data(path, units="real", symbols=["Si", "O"])
    assert atoms.symbols == ["Si", "O"]
    np.testing.assert_array_equal(atoms.positions, [[1, 2, 3], [4, 5, 6]])
    np.testing.assert_array_equal(atoms.velocities, [[1, 2, 3], [4, 5, 6]])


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


@pytest.mark.parametrize(
    ("title", "units", "expected_vx"),
    [
        ("Transition metal oxide", "real", 1.0),
        ("Silicon realization", "metal", 0.001),
        ("ISSE LAMMPS data file (units real)", None, 1.0),
        ("ISSE LAMMPS data file (units metal)", None, 0.001),
    ],
)
def test_data_prefers_explicit_units_and_falls_back_to_title(
    tmp_path, title, units, expected_vx
):
    path = tmp_path / "atoms.data"
    data = _DATA.replace("LAMMPS data file", title, 1)
    path.write_text(data + "\nVelocities\n\n3 1 0 0\n9 2 0 0\n")

    atoms = read(path, format="lammps-data", units=units)

    np.testing.assert_array_equal(atoms.velocities[:, 0], [expected_vx, 2 * expected_vx])


def test_data_rejects_unsupported_explicit_units_despite_title(tmp_path):
    path = tmp_path / "atoms.data"
    path.write_text(_DATA.replace("LAMMPS data file", "LAMMPS data file (units metal)", 1))

    with pytest.raises(ValueError, match="Unsupported LAMMPS units"):
        parse_lammps_data(path, units="lj")


def test_data_requires_units_when_title_has_no_unit_hint(tmp_path):
    path = tmp_path / "atoms.data"
    path.write_text(_DATA + "\nVelocities\n\n3 1 0 0\n9 2 0 0\n")

    with pytest.raises(ValueError, match="No valid units reference"):
        parse_lammps_data(path)


@pytest.mark.parametrize("atom_type", [0, -1, 3])
@pytest.mark.parametrize("with_masses", [False, True])
def test_data_rejects_atom_types_outside_declared_range(tmp_path, atom_type, with_masses):
    path = tmp_path / "atoms.data"
    data = _DATA.replace("3 1 1 2 3", f"3 {atom_type} 1 2 3")
    if not with_masses:
        data = data.replace("Masses\n\n1 28.085\n2 15.999\n\n", "")
    path.write_text(data)

    with pytest.raises(ValueError, match=rf"Invalid LAMMPS atom type {atom_type}\b"):
        parse_lammps_data(path, units="metal", symbols=["Si", "O"])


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


@pytest.mark.parametrize("first_mass", [32.065, 15.999])
def test_dump_prefers_explicit_symbols_without_replacing_masses(tmp_path, first_mass):
    path = tmp_path / "atoms.dump"
    path.write_text(_dump_frame(
        0, "id type mass x y z", f"9 2 15.999 4 0 0\n3 1 {first_mass} 1 0 0",
    ))

    atoms = read(path, format="lammps-dump", units="real", symbols=["S", "O"])[0]

    assert atoms.symbols == ["S", "O"]
    np.testing.assert_array_equal(atoms.arrays["type"], [1, 2])
    np.testing.assert_array_equal(atoms.masses, [first_mass, 15.999])


def test_dump_rejects_incomplete_explicit_symbols_even_with_masses(tmp_path):
    path = tmp_path / "atoms.dump"
    path.write_text(_dump_frame(
        0, "id type mass x y z", "3 1 32.06 1 0 0\n9 2 15.999 4 0 0",
    ))
    trajectory = parse_lammps_dump(path, units="real", symbols=["S"])

    with pytest.raises(ValueError, match="No chemical symbol.*atom type 2"):
        trajectory[0]


def test_dump_without_types_still_infers_symbols_from_masses(tmp_path):
    path = tmp_path / "atoms.dump"
    path.write_text(_dump_frame(0, "id mass x y z", "3 32.06 1 0 0\n9 15.999 4 0 0"))

    atoms = parse_lammps_dump(path, units="real", symbols=["O", "S"])[0]

    assert atoms.symbols == ["S", "O"]
    np.testing.assert_array_equal(atoms.masses, [32.06, 15.999])


@pytest.mark.parametrize("atom_type", [0, -1])
@pytest.mark.parametrize("with_masses", [False, True])
def test_dump_rejects_nonpositive_atom_types(tmp_path, atom_type, with_masses):
    path = tmp_path / "atoms.dump"
    if with_masses:
        path.write_text(_dump_frame(
            0, "id type mass x y z", f"3 {atom_type} 28.085 1 0 0\n9 2 15.999 4 0 0",
        ))
        symbols = None
    else:
        path.write_text(_dump_frame(0, "id type x y z", f"3 {atom_type} 1 0 0\n9 2 4 0 0"))
        symbols = ["Si", "O"]
    trajectory = parse_lammps_dump(path, units="metal", symbols=symbols)

    with pytest.raises(ValueError, match=rf"Invalid LAMMPS atom type {atom_type}\b"):
        trajectory[0]


def test_dump_rejects_type_missing_from_symbol_map(tmp_path):
    path = tmp_path / "atoms.dump"
    path.write_text(_dump_frame(0, "id type x y z", "3 3 1 0 0\n9 2 4 0 0"))
    trajectory = parse_lammps_dump(path, units="metal", symbols=["Si", "O"])

    with pytest.raises(ValueError, match="No chemical symbol.*atom type 3"):
        trajectory[0]


def test_dump_rejects_duplicate_ids_when_reading_frame(tmp_path):
    path = tmp_path / "atoms.dump"
    path.write_text(_dump_frame(0, "id type x y z", "3 1 1 0 0\n3 1 4 0 0"))
    trajectory = parse_lammps_dump(path, units="real", symbols=["Si"])
    with pytest.raises(ValueError, match="ID"):
        trajectory[0]
