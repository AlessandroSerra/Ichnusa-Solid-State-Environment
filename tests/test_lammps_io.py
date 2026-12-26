import numpy as np
import pytest

from isse.core.structures import Atoms, Trajectory
from isse.io import parse_lammps_data, parse_lammps_dump, read, write, write_lammps_data


def test_dump_writer_preserves_per_atom_masses(tmp_path):
    masses = np.array([np.nextafter(28.0, np.inf), 30.0])
    atoms = Atoms(
        symbols=["Si", "Si"], positions=np.array([[0., 0., 0.], [1., 0., 0.]]),
        cell=5 * np.eye(3), masses=masses,
    )
    path = tmp_path / "isotopes.dump"
    write(path, atoms, format="lammps-dump", units="metal")

    restored = read(path, format="lammps-dump", units="metal", symbols=["Si"])[0]
    np.testing.assert_array_equal(restored.masses, masses)
    np.testing.assert_array_equal(restored.arrays["type"], [1, 1])


@pytest.mark.parametrize("second_mass", [30., np.nextafter(28., np.inf)])
def test_data_writer_rejects_mixed_masses_within_type(tmp_path, second_mass):
    atoms = Atoms(
        symbols=["Si", "Si"], positions=np.array([[0., 0., 0.], [1., 0., 0.]]),
        cell=5 * np.eye(3), masses=np.array([28., second_mass]),
    )
    path = tmp_path / "isotopes.data"
    path.write_text("existing file\n")

    with pytest.raises(ValueError, match="different masses.*Si"):
        write(path, atoms, format="lammps-data", units="metal")
    assert path.read_text() == "existing file\n"


@pytest.mark.parametrize("file_format", ["lammps-data", "lammps-dump"])
@pytest.mark.parametrize("explicit", [False, True])
def test_lammps_writers_use_uniform_or_tabulated_masses(tmp_path, file_format, explicit):
    masses = np.array([30., 17., 30.]) if explicit else None
    atoms = Atoms(
        symbols=["Si", "O", "Si"], positions=np.zeros((3, 3)),
        cell=5 * np.eye(3), masses=masses,
    )
    path = tmp_path / "uniform.lammps"
    write(path, atoms, format=file_format, units="metal")
    restored = read(path, format=file_format, units="metal", symbols=["Si", "O"])
    if file_format == "lammps-dump":
        restored = restored[0]
    expected = masses if explicit else [28.085, 15.999, 28.085]
    np.testing.assert_array_equal(restored.masses, expected)


@pytest.mark.parametrize("fractional", [False, True])
def test_dump_writer_round_trips_base_and_unwrapped_positions(tmp_path, fractional):
    cell = np.array([[4., 0., 0.], [1., 6., 0.], [0.5, 0.75, 8.]])
    positions = np.array([[1., 2., 3.]])
    unwrapped = positions + np.array([[2, -1, 1]]) @ cell
    frames = [
        Atoms(
            symbols=["Si"], positions=positions, cell=cell,
            unwrapped_positions=images,
        )
        for images in (unwrapped, None)
    ]
    path = tmp_path / "images.dump"
    write(path, frames, format="lammps-dump", units="metal", fractional=fractional)

    headers = [line.split()[2:] for line in path.read_text().splitlines()
               if line.startswith("ITEM: ATOMS ")]
    base_columns = ["xs", "ys", "zs"] if fractional else ["x", "y", "z"]
    assert headers == [
        ["id", "type", "mass", *base_columns, "xu", "yu", "zu"],
        ["id", "type", "mass", *base_columns],
    ]
    trajectory = read(path, format="lammps-dump", units="metal", symbols=["Si"])
    np.testing.assert_allclose(trajectory[0].positions, positions, rtol=0., atol=1e-14)
    np.testing.assert_array_equal(trajectory[0].unwrapped_positions, unwrapped)
    assert trajectory[1].unwrapped_positions is None


@pytest.mark.parametrize("triclinic", [False, True])
def test_dump_round_trips_periodicity_per_frame(tmp_path, triclinic):
    cell = np.array([[4., 0., 0.], [1., 6., 0.], [0.5, 0.75, 8.]])
    if not triclinic:
        cell = np.diag(cell.diagonal())
    frames = [
        Atoms(symbols=["Si"], positions=np.zeros((1, 3)), cell=cell, pbc=pbc)
        for pbc in ([True, False, True], [False, False, False], None)
    ]
    path = tmp_path / "periodicity.dump"
    write(path, frames, format="lammps-dump", units="metal")
    boundary_fields = [line.split()[-3:] for line in path.read_text().splitlines()
                       if line.startswith("ITEM: BOX BOUNDS")]
    assert boundary_fields == [["pp", "ff", "pp"], ["ff", "ff", "ff"], ["pp", "pp", "pp"]]
    restored = list(read(path, format="lammps-dump", units="metal", symbols=["Si"]))
    assert [frame.pbc for frame in restored] == [
        [True, False, True], [False, False, False], [True, True, True],
    ]
    for frame in restored:
        np.testing.assert_array_equal(frame.cell, cell)


@pytest.mark.parametrize("flags, expected", [(" pp fm sm", [True, False, False]), ("", None)])
def test_dump_reads_mixed_boundary_styles_and_missing_flags(tmp_path, flags, expected):
    path = tmp_path / "boundary.dump"
    frame = _dump_frame(0, "id type x y z", "1 1 1 2 3\n2 1 2 3 4")
    path.write_text(frame.replace("ITEM: BOX BOUNDS pp pp pp", f"ITEM: BOX BOUNDS{flags}"))
    restored = read(path, format="lammps-dump", units="metal", symbols=["Si"])[0]
    assert restored.pbc == expected


def test_dump_writer_assigns_stable_type_ids_in_one_pass(tmp_path):
    frames = [
        Atoms(
            symbols=symbols, positions=np.zeros((len(symbols), 3)), cell=5 * np.eye(3),
            arrays={"id": np.array(ids)},
        )
        for symbols, ids in (
            (["Si", "O"], [1, 2]),
            (["O", "Si"], [2, 1]),
            (["C", "O"], [3, 2]),
            (["C", "Si"], [3, 1]),
        )
    ]
    source = tmp_path / "source"
    source.touch()
    reads = []

    def read_frame(path, offset):
        reads.append(offset)
        return frames[offset]

    trajectory = Trajectory(source, range(len(frames)), read_frame)
    target = tmp_path / "stable_types.dump"
    write(target, trajectory, format="lammps-dump", units="metal")
    assert reads == [0, 1, 2, 3]

    restored = list(read(target, format="lammps-dump", units="metal", symbols=["Si", "O", "C"]))
    assert [frame.arrays["type"].tolist() for frame in restored] == [[1, 2], [1, 2], [2, 3], [1, 3]]
    assert [frame.symbols for frame in restored] == [["Si", "O"], ["Si", "O"], ["O", "C"], ["Si", "C"]]


@pytest.mark.parametrize("units, file_time", [("real", "0.5"), ("metal", "0.0005")])
def test_lammps_dump_round_trips_physical_time_and_step(tmp_path, units, file_time):
    source = tmp_path / "timed.xyz"
    source.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 Time=0.5\n'
        "Si 1 2 3\n"
    )
    frame = read(source, format="extxyz")[0]
    frame.info["timestep"] = "9007199254740993.0"
    path = tmp_path / "timed.dump"
    write(path, frame, format="lammps-dump", units=units)
    assert path.read_text().splitlines()[:4] == [
        "ITEM: TIME", file_time, "ITEM: TIMESTEP", "9007199254740993",
    ]
    restored = read(path, format="lammps-dump", units=units, symbols=["Si"])[0]
    assert float(restored.info["time"]) == 0.5
    assert restored.info["timestep"] == "9007199254740993"
    np.testing.assert_array_equal(restored.positions, frame.positions)
    output = tmp_path / "restored.xyz"
    write(output, restored, format="extxyz")
    assert float(read(output, format="extxyz")[0].info["time"]) == 0.5


def test_dump_index_handles_optional_time_per_frame(tmp_path):
    first = _dump_frame(17, "id type x y z", "1 1 1 2 3\n2 1 2 3 4")
    second = first.replace("TIMESTEP\n17", "TIMESTEP\n18")
    path = tmp_path / "mixed_time.dump"
    path.write_text(first + "ITEM: TIME\n0.0005\n" + second)
    trajectory = read(path, format="lammps-dump", units="metal", symbols=["Si"])
    assert len(trajectory) == 2
    assert float(trajectory[1].info["time"]) == 0.5
    assert trajectory[0].info == {"timestep": "17"}
    assert trajectory[1].info["timestep"] == "18"


@pytest.mark.parametrize("value", ["nan", "not-a-time", "1e308"])
def test_dump_reads_invalid_physical_time_only_when_frame_is_requested(tmp_path, value):
    frame = _dump_frame(17, "id type x y z", "1 1 1 2 3\n2 1 2 3 4")
    path = tmp_path / "invalid_time.dump"
    path.write_text(f"ITEM: TIME\n{value}\n{frame}")
    trajectory = read(path, format="lammps-dump", units="metal", symbols=["Si"])
    assert len(trajectory) == 1
    with pytest.raises(ValueError, match="time must be finite and numeric"):
        trajectory[0]


def test_dump_writer_assigns_frame_index_when_step_is_missing(tmp_path):
    frames = [
        Atoms(symbols=["Si"], positions=np.zeros((1, 3)), cell=np.eye(3), info={"time": time})
        for time in ("0.0", "0.5")
    ]
    path = tmp_path / "inferred_steps.dump"
    write(path, frames, format="lammps-dump", units="metal")
    restored = list(read(path, format="lammps-dump", units="metal", symbols=["Si"]))
    assert [frame.info["timestep"] for frame in restored] == ["0", "1"]
    assert [float(frame.info["time"]) for frame in restored] == [0., 0.5]


@pytest.mark.parametrize("step", [0.5, "0.5", "1.000000000000000001", "nan", np.inf, True])
def test_dump_writer_rejects_nonintegral_step_counters(tmp_path, step):
    atoms = Atoms(
        symbols=["Si"], positions=np.zeros((1, 3)), cell=np.eye(3), info={"timestep": step},
    )
    path = tmp_path / "invalid_step.dump"
    with pytest.raises(ValueError, match=r"Frame 0.*timestep.*integer"):
        write(path, atoms, format="lammps-dump", units="metal")
    assert not path.exists() or path.read_bytes() == b""


@pytest.mark.parametrize("file_format", ["lammps-data", "lammps-dump"])
@pytest.mark.parametrize(
    "cell, message",
    [
        (np.diag([-2., -3., 4.]), "positive"),
        (np.diag([2., 0., 4.]), "positive"),
        (np.diag([2., 3., np.nan]), "finite"),
        (np.diag([np.inf, 3., 4.]), "finite"),
        (np.array([[2., 0., 0.], [np.inf, 3., 0.], [0., 0., 4.]]), "finite"),
    ],
)
def test_lammps_writers_reject_invalid_box_lengths_or_tilts(tmp_path, file_format, cell, message):
    atoms = Atoms(symbols=["Si"], positions=np.zeros((1, 3)), cell=cell)
    path = tmp_path / "box.lammps"
    if file_format == "lammps-data":
        path.write_text("existing file\n")
    with pytest.raises(ValueError, match=rf"LAMMPS.*cell.*{message}"):
        write(path, atoms, format=file_format, units="metal")
    if file_format == "lammps-data":
        assert path.read_text() == "existing file\n"
    else:
        assert not path.exists() or path.read_bytes() == b""


def test_dump_writer_keeps_completed_frames_when_later_box_is_invalid(tmp_path):
    cell = np.array([[4., 0., 0.], [-1., 6., 0.], [0.5, -0.75, 8.]])
    first = Atoms(symbols=["Si"], positions=np.zeros((1, 3)), cell=cell)
    invalid = Atoms(
        symbols=["Si"], positions=np.zeros((1, 3)), cell=np.diag([4., 6., 0.]),
        info={"time": "0.5"},
    )
    path = tmp_path / "negative_tilt.dump"
    with pytest.raises(ValueError, match="positive"):
        write(path, [first, invalid], format="lammps-dump", units="metal")
    trajectory = read(path, format="lammps-dump", units="metal", symbols=["Si"])
    assert len(trajectory) == 1
    assert "ITEM: TIME\n" not in path.read_text()
    np.testing.assert_array_equal(trajectory[0].cell, cell)


def test_dump_wraps_unwrapped_only_positions_without_rounding_to_upper_bound(tmp_path):
    path = tmp_path / "unwrapped.dump"
    path.write_text("""ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
1
ITEM: BOX BOUNDS pp pp ff
0 10
0 10
0 10
ITEM: ATOMS id type xu yu zu
1 1 -1e-16 0 12
""")
    frame = read(path, format="lammps-dump", units="metal", symbols=["Si"])[0]
    assert frame.pbc == [True, True, False]
    np.testing.assert_array_equal(frame.positions[0, :2], [0., 0.])
    # The fractional/cartesian round trip may round the nonperiodic component.
    np.testing.assert_allclose(frame.positions[0, 2], 12., rtol=4 * np.finfo(float).eps, atol=0.)
    np.testing.assert_array_equal(frame.unwrapped_positions, [[-1e-16, 0., 12.]])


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
