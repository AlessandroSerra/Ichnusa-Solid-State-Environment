import errno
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
    assert float(atoms.info["timestep"]) == exp_time
    npt.assert_array_equal(atoms.cell, exp_cell)
    npt.assert_array_equal(atoms.positions, exp_positions)


def test_extxyz_reports_missing_file(tmp_path: Path) -> None:
    path = tmp_path / "missing.xyz"

    with pytest.raises(FileNotFoundError) as error:
        read_extxyz(path)

    assert error.value.errno == errno.ENOENT
    assert error.value.filename == str(path)


@pytest.mark.parametrize("parallel", [False, True])
def test_extxyz_reports_file_moved_after_indexing(filepath: Path, parallel: bool) -> None:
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
    assert float(trajectory[1].info["timestep"]) == 20.0


def test_extxyz_index_rejects_blank_line_between_frames(filepath: Path) -> None:
    frame = filepath.read_bytes()
    filepath.write_bytes(frame + b"\n" + frame)

    with pytest.raises(ValueError):
        read_extxyz(filepath)


def test_extxyz_index_rejects_whitespace_only_file(filepath: Path) -> None:
    filepath.write_bytes(b"\n \t\r\n")

    with pytest.raises(ValueError):
        read_extxyz(filepath)


@pytest.mark.parametrize("metadata", ['Comment="Time step omitted"', "SimulationTime=10"])
def test_extxyz_index_requires_exact_time_key(
    filepath: Path, caplog: pytest.LogCaptureFixture, metadata: str
) -> None:
    timed = filepath.read_text(encoding="utf-8")
    untimed = timed.replace("Time=10", metadata, 1)
    filepath.write_text(timed + untimed + timed, encoding="utf-8")

    trajectory = read_extxyz(filepath)

    assert len(trajectory) == 3
    assert "Missing timestep information in ExtXYZ trajectory" in caplog.messages
    assert "timestep" not in trajectory[1].info
    assert float(trajectory[2].info["timestep"]) == 10.0


@pytest.mark.parametrize(
    "header",
    [
        'Comment="Lattice not provided" Properties=species:S:1:pos:R:3',
        'Lattice="5 0 0 0 5 0 0 0 5" OtherProperties=species:S:1:pos:R:3',
    ],
)
def test_extxyz_index_requires_exact_structural_keys(tmp_path: Path, header: str) -> None:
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


def test_read_write_extxyz_round_trip(tmp_path: Path) -> None:
    frames = [
        Atoms(
            symbols=["Si"],
            cell=5 * np.eye(3),
            positions=np.array([[float(index), 0.0, 0.0]]),
            info={"timestep": str(index * 10)},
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
        assert float(actual.info["timestep"]) == float(expected.info["timestep"])
        npt.assert_array_equal(actual.positions, expected.positions)
        npt.assert_array_equal(actual.cell, expected.cell)
