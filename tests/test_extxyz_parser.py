import errno
import os
from pathlib import Path

import numpy as np
import numpy.testing as npt
import pytest

from isse import _cpp
from isse.core.structures import Atoms, Trajectory
from isse.io import read, read_extxyz, write


@pytest.fixture
def filepath(tmp_path: Path) -> Path:
    example_file_content = """2
Lattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 Time=10
Si 0.0 0.0 0.0
Si 1.25 1.25 1.25
"""
    filepath = tmp_path / "example.xyz"
    filepath.write_text(example_file_content, encoding="utf-8")
    return filepath


@pytest.mark.parametrize("entry_point", ["read", "read_extxyz"])
def test_parser(
    filepath: Path, entry_point: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    exp_n_frames = 1
    exp_n_atoms = 2
    exp_symbols = ["Si", "Si"]
    exp_cell = np.eye(3, dtype=np.float64) * 5
    exp_time = 10.0
    exp_positions = np.array([[0.0, 0.0, 0.0], [1.25, 1.25, 1.25]], dtype=np.float64)

    read_frame = _cpp.read_frame
    reads = []

    def track_read(filename: str, offset: int) -> _cpp.FrameData:
        reads.append(offset)
        return read_frame(filename, offset)

    monkeypatch.setattr(_cpp, "read_frame", track_read)
    if entry_point == "read":
        trajectory = read(filepath, format="extxyz")
    else:
        trajectory = read_extxyz(filepath)
    assert len(trajectory) == exp_n_frames
    assert reads == []
    atoms = trajectory[0]
    assert len(reads) == 1
    assert len(atoms) == exp_n_atoms
    assert atoms.symbols == exp_symbols
    assert float(atoms.info["time"]) == exp_time
    assert "timestep" not in atoms.info
    npt.assert_array_equal(atoms.cell, exp_cell)
    npt.assert_array_equal(atoms.positions, exp_positions)


def test_extxyz_reports_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.xyz"

    with pytest.raises(FileNotFoundError) as error:
        read_extxyz(path)

    assert error.value.errno == errno.ENOENT
    assert error.value.filename == str(path)


@pytest.mark.parametrize("parallel", [False, True])
def test_extxyz_reports_file_moved_after_indexing(
    filepath: Path, parallel: bool
) -> None:
    frame = filepath.read_bytes()
    filepath.write_bytes(frame * 2)
    trajectory = read_extxyz(filepath)
    filepath.rename(filepath.with_name("moved.xyz"))

    with pytest.raises(FileNotFoundError) as error:
        if parallel:
            trajectory.read_frames(n_threads=2)
        else:
            trajectory[0]

    assert error.value.errno == errno.ENOENT
    assert error.value.filename == str(filepath)


def test_extxyz_reports_permission_denied(filepath: Path) -> None:
    mode = filepath.stat().st_mode
    filepath.chmod(0)
    try:
        try:
            with filepath.open("rb"):
                pass
        except PermissionError as system_error:
            expected_errno = system_error.errno
        else:
            pytest.skip("This environment can open the file despite its mode")

        with pytest.raises(PermissionError) as error:
            read_extxyz(filepath)
        assert error.value.errno == expected_errno
        assert error.value.filename == str(filepath)
    finally:
        filepath.chmod(mode)


def test_extxyz_accepts_indented_atom_counts(filepath: Path) -> None:
    valid = filepath.read_text(encoding="utf-8")
    first = "  " + valid
    second = "\t2 \t\n" + valid.split("\n", 1)[1].replace("Si 0.0", "Si 2.0", 1)
    filepath.write_bytes((first + second).replace("\n", "\r\n").encode("utf-8"))

    trajectory = read_extxyz(filepath)

    assert len(trajectory) == 2
    npt.assert_array_equal(trajectory[0].positions[0], [0.0, 0.0, 0.0])
    npt.assert_array_equal(trajectory[1].positions[0], [2.0, 0.0, 0.0])


def test_extxyz_rejects_text_after_atom_count(filepath: Path) -> None:
    valid = filepath.read_text(encoding="utf-8")
    filepath.write_text("\t2 atoms\n" + valid.split("\n", 1)[1], encoding="utf-8")

    with pytest.raises(ValueError, match="integer field"):
        read_extxyz(filepath)
    with pytest.raises(ValueError, match="integer field"):
        _cpp.read_frame(str(filepath), 0)


@pytest.mark.parametrize("tail", [b"\n", b" \t\r\n\r\n", b" \t"])
def test_extxyz_index_accepts_trailing_blank_lines(filepath: Path, tail: bytes) -> None:
    first = filepath.read_bytes()
    second = first.replace(b"Time=10", b"Time=20", 1)
    filepath.write_bytes(first + second + tail)

    index = _cpp.index_frames(str(filepath))
    assert list(index.offsets) == [0, len(first)]
    trajectory = read_extxyz(filepath)
    assert len(trajectory) == 2
    assert float(trajectory[1].info["time"]) == 20.0


def test_extxyz_index_rejects_blank_line_between_frames(filepath: Path) -> None:
    frame = filepath.read_bytes()
    filepath.write_bytes(frame + b"\n" + frame)

    with pytest.raises(ValueError):
        read_extxyz(filepath)


def test_extxyz_index_rejects_whitespace_only_file(filepath: Path) -> None:
    filepath.write_bytes(b"\n \t\r\n")

    with pytest.raises(ValueError):
        read_extxyz(filepath)


@pytest.mark.parametrize(
    "metadata", ['Comment="Time step omitted"', "SimulationTime=10"]
)
def test_extxyz_index_requires_exact_time_key(
    filepath: Path, caplog: pytest.LogCaptureFixture, metadata: str
) -> None:
    timed = filepath.read_text(encoding="utf-8")
    untimed = timed.replace("Time=10", metadata, 1)
    filepath.write_text(timed + untimed + timed, encoding="utf-8")

    trajectory = read_extxyz(filepath)

    assert len(trajectory) == 3
    assert "Missing time information in ExtXYZ trajectory" in caplog.messages
    assert "time" not in trajectory[1].info
    assert float(trajectory[2].info["time"]) == 10.0


@pytest.mark.parametrize(
    "header",
    [
        'Comment="Lattice not provided" Properties=species:S:1:pos:R:3',
        'Lattice="5 0 0 0 5 0 0 0 5" OtherProperties=species:S:1:pos:R:3',
    ],
)
def test_extxyz_index_requires_exact_structural_keys(
    tmp_path: Path, header: str
) -> None:
    path = tmp_path / "missing_key.xyz"
    path.write_text(f"1\n{header}\nSi 1 2 3\n", encoding="utf-8")

    with pytest.raises(ValueError, match="without Properties or Lattice field"):
        read_extxyz(path)


def test_extxyz_index_rejects_malformed_header(filepath: Path) -> None:
    valid = filepath.read_text(encoding="utf-8")
    invalid = valid.replace("Time=10", 'Time=10 Comment="unclosed', 1)
    filepath.write_text(invalid, encoding="utf-8")

    with pytest.raises(ValueError, match="Unclosed quotation mark in ExtXYZ header"):
        read_extxyz(filepath)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
@pytest.mark.parametrize(
    ("prefix", "original"),
    [
        pytest.param('Lattice="', "5", id="cell"),
        pytest.param("Time=", "10", id="time"),
        pytest.param("Si ", "1", id="position"),
        pytest.param("3 ", "4", id="velocity"),
        pytest.param("6 ", "7", id="force"),
        pytest.param("9 ", "10", id="unwrapped-position"),
        pytest.param("12 ", "28.085", id="mass"),
    ],
)
def test_extxyz_rejects_non_finite_fields_on_frame_read(
    tmp_path: Path, prefix: str, original: str, value: str
) -> None:
    valid = (
        '1\nLattice="5 0 0 0 5 0 0 0 5" '
        "Properties=species:S:1:pos:R:3:vel:R:3:force:R:3:"
        "unwrapped_position:R:3:mass:R:1 Time=10\n"
        "Si 1 2 3 4 5 6 7 8 9 10 11 12 28.085\n"
    )
    invalid = valid.replace(prefix + original, prefix + value, 1)
    path = tmp_path / "non_finite.xyz"
    path.write_text(valid + invalid, encoding="utf-8")

    trajectory = read_extxyz(path)
    assert len(trajectory) == 2
    npt.assert_array_equal(trajectory[0].positions, [[1.0, 2.0, 3.0]])
    with pytest.raises(ValueError, match="Non-finite floating-point field"):
        trajectory[1]
    with pytest.raises(ValueError, match="Non-finite floating-point field"):
        trajectory.read_frames(n_threads=2)


def test_dispatcher_rejects_fractional_extxyz_without_overwriting(
    tmp_path: Path,
) -> None:
    atoms = Atoms(
        symbols=["Si"],
        cell=np.diag([2.0, 4.0, 8.0]),
        positions=np.array([[1.0, 2.0, 3.0]]),
    )
    path = tmp_path / "existing.xyz"
    write(path, atoms, format="extxyz")
    original = path.read_bytes()
    npt.assert_array_equal(read(path, format="extxyz")[0].positions, atoms.positions)
    different = Atoms(symbols=["Si"], cell=atoms.cell, positions=np.zeros((1, 3)))
    with pytest.raises(ValueError, match="fractional=True.*extxyz"):
        write(path, different, format="extxyz", fractional=True)
    assert path.read_bytes() == original


@pytest.mark.parametrize("opening, closing", [("'", "'"), ("{", "}")])
@pytest.mark.parametrize(
    "field, value", [("pbc", "T F T"), ("Lattice", "5 0 0 0 5 0 0 0 5")]
)
def test_extxyz_accepts_legacy_array_delimiters(
    tmp_path, opening, closing, field, value
):
    fields = {"Lattice": '"5 0 0 0 5 0 0 0 5"', "pbc": '"T F T"'}
    fields[field] = f"{opening}{value}{closing}"
    header = " ".join(f"{key}={value}" for key, value in fields.items())
    path = tmp_path / "legacy_array.xyz"
    path.write_text(f"1\nProperties=species:S:1:pos:R:3 {header} Time=0.5\nSi 1 2 3\n")
    trajectory = read(path, format="extxyz")
    frame = trajectory[0]
    assert frame.pbc == [True, False, True]
    npt.assert_array_equal(frame.cell, 5 * np.eye(3))
    assert float(frame.info["time"]) == 0.5


@pytest.mark.parametrize(
    "field, message",
    [
        ("pbc='T F T", "Unclosed legacy array"),
        ("pbc={T F T'", "Unclosed legacy array"),
        ("pbc={T F T}Time=0.5", "Expected whitespace after legacy array"),
        ("pbc='T F T'extra", "Expected whitespace after legacy array"),
    ],
)
def test_extxyz_rejects_malformed_legacy_array_delimiters(tmp_path, field, message):
    path = tmp_path / "legacy_array.xyz"
    path.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 '
        f"{field}\nSi 1 2 3\n"
    )
    with pytest.raises(ValueError, match=message):
        read(path, format="extxyz")


@pytest.mark.parametrize(
    "value, expected",
    [
        ("T F T", [True, False, True]),
        ("True false TRUE", [True, False, True]),
        ("FALSE true False", [False, True, False]),
    ],
)
def test_extxyz_accepts_documented_pbc_booleans(tmp_path, value, expected):
    path = tmp_path / "pbc.xyz"
    path.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 '
        f'pbc="{value}" Time=0\nSi 1 2 3\n'
    )
    assert read(path, format="extxyz")[0].pbc == expected


@pytest.mark.parametrize("value", ["1 0 1", "TrUe F T", "True False", "T F T F"])
def test_extxyz_rejects_malformed_pbc_booleans(tmp_path, value):
    path = tmp_path / "pbc.xyz"
    path.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 '
        f'pbc="{value}" Time=0\nSi 1 2 3\n'
    )
    trajectory = read(path, format="extxyz")
    with pytest.raises(ValueError):
        trajectory[0]


@pytest.mark.parametrize(
    "comment", [r'Comment="said \"two words\" aloud"', r'Comment="folder\\"']
)
def test_extxyz_accepts_escapes_inside_double_quoted_comment(tmp_path, comment):
    path = tmp_path / "escaped.xyz"
    path.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 '
        f"{comment} Time=0.5\nSi 1 2 3\n"
    )
    trajectory = read(path, format="extxyz")
    assert len(trajectory) == 1
    frame = trajectory[0]
    npt.assert_array_equal(frame.positions, [[1.0, 2.0, 3.0]])
    assert float(frame.info["time"]) == 0.5


def test_extxyz_rejects_escape_in_place_of_closing_quote(tmp_path):
    path = tmp_path / "unclosed_escape.xyz"
    path.write_text(
        '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 '
        r'Comment="unterminated \"'
        "\nSi 1 2 3\n"
    )
    with pytest.raises(ValueError, match="Unclosed quotation mark in ExtXYZ header"):
        read(path, format="extxyz")


def test_extxyz_decodes_newline_escape_in_quoted_value(tmp_path):
    path = tmp_path / "escaped_newline.xyz"
    path.write_text(
        "1\n"
        r'Lattice="5 0 0\n0 5 0\n0 0 5"'
        " Properties=species:S:1:pos:R:3 Time=0\n"
        "Si 1 2 3\n"
    )
    npt.assert_array_equal(read(path, format="extxyz")[0].cell, 5 * np.eye(3))


@pytest.mark.parametrize(
    "cpus, affinity, n_frames, requested, effective",
    [
        (2, None, 4, 8, 2),
        (8, None, 3, 5, 3),
        (None, None, 4, 3, 1),
        (8, None, 4, 2, 2),
        (None, {1, 3}, 4, 8, 2),
    ],
)
def test_extxyz_limits_read_workers_via_python_logger(
    tmp_path,
    monkeypatch,
    caplog,
    capfd,
    cpus,
    affinity,
    n_frames,
    requested,
    effective,
):
    path = tmp_path / "frames.xyz"
    path.write_text(
        "".join(
            '1\nLattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3 '
            f"Time={i}\nSi {i} 0 0\n"
            for i in range(n_frames)
        )
    )
    monkeypatch.setattr(os, "process_cpu_count", lambda: cpus, raising=False)
    # Make the fallback cases independent of the test host.
    if affinity is None:
        monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    else:
        monkeypatch.delattr(os, "process_cpu_count")
        monkeypatch.setattr(
            os, "sched_getaffinity", lambda pid: affinity, raising=False
        )
    monkeypatch.setattr(os, "cpu_count", lambda: cpus if affinity is None else 8)
    native_read_frames = _cpp.read_frames
    requests = []

    def record_request(filename, offsets, n_threads):
        requests.append(n_threads)
        return native_read_frames(filename, offsets, n_threads=n_threads)

    monkeypatch.setattr(_cpp, "read_frames", record_request)
    frames = read(path, format="extxyz").read_frames(n_threads=requested)
    assert requests == [effective]
    assert [frame.positions[0, 0] for frame in frames] == list(range(n_frames))
    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    if effective < requested:
        assert len(warnings) == 1
        assert f"requested {requested}" in warnings[0]
        assert f"using {effective}" in warnings[0]
    else:
        assert warnings == []
    assert capfd.readouterr() == ("", "")


def test_read_write_extxyz_round_trip(tmp_path: Path) -> None:
    frames = [
        Atoms(
            symbols=["Si"],
            cell=5 * np.eye(3),
            positions=np.array([[float(index), 0.0, 0.0]]),
            info={"time": str(index * 10)},
        )
        for index in range(2)
    ]
    path = tmp_path / "round_trip.xyz"
    write(path, frames, format="extxyz")
    trajectory = read(path, format="extxyz")

    assert isinstance(trajectory, Trajectory)
    assert len(trajectory) == 2
    for actual, expected in zip(trajectory, frames, strict=True):
        assert actual.symbols == expected.symbols
        assert float(actual.info["time"]) == float(expected.info["time"])
        npt.assert_array_equal(actual.positions, expected.positions)
        npt.assert_array_equal(actual.cell, expected.cell)


def test_read_extxyz_exposes_integer_groups(tmp_path: Path) -> None:
    max_group = np.iinfo(np.int64).max
    path = tmp_path / "groups.xyz"
    path.write_text(
        '2\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3:group:I:1 Time=0\n'
        f"Si 0 0 0 0\nSi 1 0 0 {max_group}\n"
        '1\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3 Time=1\n'
        "Si 0 0 0\n"
    )
    trajectory = read(path, format="extxyz")
    parallel_frames = trajectory.read_frames(n_threads=2)
    expected = np.array([0, max_group], dtype=np.int64)
    for frame in (trajectory[0], parallel_frames[0]):
        npt.assert_array_equal(frame.arrays["groups"], expected, strict=True)
    assert "groups" not in parallel_frames[1].arrays


@pytest.mark.parametrize(
    "token, error",
    [
        ("-1", ValueError),
        ("1.0", ValueError),
        (str(2**63), OverflowError),
    ],
)
def test_read_extxyz_keeps_existing_group_token_rules(
    tmp_path: Path, token, error
) -> None:
    path = tmp_path / "invalid_group.xyz"
    path.write_text(
        '1\nLattice="1 0 0 0 1 0 0 0 1" Properties=species:S:1:pos:R:3:group:I:1 Time=0\n'
        f"Si 0 0 0 {token}\n"
    )
    with pytest.raises(error):
        read(path, format="extxyz")[0]


def test_write_extxyz_round_trips_normalized_time(tmp_path: Path) -> None:
    frames = [
        Atoms(
            symbols=["Si"],
            cell=np.eye(3),
            positions=np.zeros((1, 3)),
            info=info,
        )
        for info in (
            {"time": " 1.25 "},
            {"time": np.float64(-0.5)},
            {"timestep": "100"},
        )
    ]
    path = tmp_path / "time.xyz"
    write(path, frames, format="extxyz")
    times = [float(frame.info["time"]) for frame in read(path, format="extxyz")]
    assert times == [1.25, -0.5, 2.0]


@pytest.mark.parametrize(
    "time",
    [
        None,
        "abc",
        "1 extra=value",
        True,
        np.bool_(False),
        np.nan,
        np.inf,
        "1e400",
        10**400,
    ],
    ids=[
        "none",
        "text",
        "header-suffix",
        "bool",
        "numpy-bool",
        "nan",
        "inf",
        "exponent",
        "int-overflow",
    ],
)
def test_write_extxyz_rejects_invalid_time_before_writing_frame(
    tmp_path: Path, time
) -> None:
    atoms = Atoms(
        symbols=["Si"],
        cell=np.eye(3),
        positions=np.zeros((1, 3)),
        info={"time": time},
    )
    path = tmp_path / "invalid_time.xyz"
    with pytest.raises(ValueError, match=r"Frame 0.*time.*finite"):
        write(path, atoms, format="extxyz")
    assert not path.exists() or path.read_bytes() == b""


@pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint32, np.uint64])
def test_write_extxyz_round_trips_integer_groups(tmp_path: Path, dtype) -> None:
    groups = np.array([0, min(np.iinfo(dtype).max, 2**63 - 1)], dtype=dtype)
    atoms = Atoms(
        symbols=["Si", "Si"],
        cell=np.eye(3),
        positions=np.zeros((2, 3)),
        arrays={"groups": groups},
    )
    path = tmp_path / "groups.xyz"
    write(path, atoms, format="extxyz")
    trajectory = read(path, format="extxyz")
    expected = groups.astype(np.int64)
    npt.assert_array_equal(trajectory[0].arrays["groups"], expected, strict=True)

    rewritten = tmp_path / "groups_rewritten.xyz"
    write(rewritten, trajectory, format="extxyz")
    npt.assert_array_equal(
        read(rewritten, format="extxyz")[0].arrays["groups"],
        expected,
        strict=True,
    )


@pytest.mark.parametrize(
    "groups, message",
    [
        (np.array([[0], [1]]), "shape"),
        (np.array([0]), "shape"),
        (np.array([-1, 0]), "range"),
        (np.array([2**63, 0], dtype=np.uint64), "range"),
        (np.array([1.0, 0.0]), "integer dtype"),
        (np.array([1.9, 0.0]), "integer dtype"),
        (np.array([True, False]), "integer dtype"),
    ],
)
def test_write_extxyz_rejects_invalid_groups(
    tmp_path: Path, groups, message: str
) -> None:
    atoms = Atoms(
        symbols=["Si", "Si"],
        cell=np.eye(3),
        positions=np.zeros((2, 3)),
        arrays={"groups": groups},
    )
    path = tmp_path / "invalid_groups.xyz"
    with pytest.raises(ValueError, match=rf"Frame 0.*groups.*{message}"):
        write(path, atoms, format="extxyz")
    assert not path.exists() or path.read_bytes() == b""


@pytest.mark.parametrize("count, extra_properties, message", [
    (2**63 - 1, "", "atom count"),
    (1, f":a:I:{2**63 - 1}:b:I:{2**63 - 1}", "column count"),
])
def test_native_extxyz_rejects_unrepresentable_dimensions(
    tmp_path, count, extra_properties, message,
):
    path = tmp_path / "oversized.xyz"
    path.write_text(
        f'{count}\nLattice="1 0 0 0 1 0 0 0 1" '
        f'Properties=species:S:1:pos:R:3{extra_properties} Time=0\nSi 0 0 0\n'
    )
    with pytest.raises(OverflowError, match=message):
        _cpp.read_frame(str(path), 0)


def test_write_extxyz_preserves_per_frame_periodicity(tmp_path: Path) -> None:
    frames = [
        Atoms(symbols=["Si"], cell=np.eye(3), positions=np.zeros((1, 3)), pbc=pbc)
        for pbc in ([True, True, False], [False, False, False], None)
    ]
    path = tmp_path / "periodicity.xyz"
    write(path, frames, format="extxyz")

    trajectory = read(path, format="extxyz")
    assert [frame.pbc for frame in trajectory] == [
        [True, True, False],
        [False, False, False],
        [True, True, True],
    ]
    headers = path.read_text().splitlines()[1::3]
    assert 'pbc="T T F"' in headers[0]
    assert 'pbc="F F F"' in headers[1]
    assert "pbc=" not in headers[2]
