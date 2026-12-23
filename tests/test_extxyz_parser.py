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
