from pathlib import Path
import gc

import numpy as np
import numpy.testing as npt
import pytest

_cpp = pytest.importorskip("isse._cpp")


@pytest.fixture
def filepath(tmp_path: Path) -> Path:
    frames = []

    for i in range(5):
        frame = f"""2
Lattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3:vel:R:3:force:R:3:unwrapped_position:R:3:mass:R:1:group:I:1 Time={i * 10}
Si {i * 0.1} 0.0 0.0 0.1 0.2 0.3 1.0 2.0 3.0 {i * 0.1} 0.0 0.0 28.085 0
Si {1.25 + i * 0.1} 1.25 1.25 0.4 0.5 0.6 4.0 5.0 6.0 {1.25 + i * 0.1} 1.25 1.25 28.085 1
"""
        frames.append(frame)

    filepath = tmp_path / "trajectory.xyz"
    filepath.write_text("".join(frames), encoding="utf-8")

    return filepath


@pytest.mark.parametrize("n_threads", [1, 2, 3, 5, 8])
def test_read_frames(filepath: Path, n_threads: int) -> None:
    # Arrange
    filename = str(filepath)
    index = _cpp.index_frames(filename)
    offsets = index.offsets

    expected = [_cpp.read_frame(filename, offset) for offset in offsets]

    # Act
    frames = _cpp.read_frames(
        filename,
        offsets,
        n_threads=n_threads,
    )

    # Assert
    assert len(frames) == len(expected) == 5

    for frame, exp_frame in zip(frames, expected, strict=True):
        assert frame.n_atoms == exp_frame.n_atoms
        assert frame.symbols == exp_frame.symbols
        assert frame.timestep == exp_frame.timestep

        npt.assert_array_equal(frame.cell, exp_frame.cell)
        npt.assert_array_equal(frame.positions, exp_frame.positions)
        npt.assert_array_equal(frame.velocities, exp_frame.velocities)
        npt.assert_array_equal(frame.forces, exp_frame.forces)
        npt.assert_array_equal(
            frame.unwrapped_positions,
            exp_frame.unwrapped_positions,
        )
        npt.assert_array_equal(frame.masses, exp_frame.masses)
        npt.assert_array_equal(frame.groups, np.array([0, 1], dtype=np.int64), strict=True)
        npt.assert_array_equal(frame.groups, exp_frame.groups, strict=True)


def test_native_read_frames_clamps_to_frame_count_silently(filepath: Path, capfd) -> None:
    filename = str(filepath)
    offsets = _cpp.index_frames(filename).offsets[:2]
    frames = _cpp.read_frames(filename, offsets, n_threads=8)
    assert [frame.timestep for frame in frames] == [0., 10.]
    assert capfd.readouterr() == ("", "")


def test_zero_threads(filepath: Path) -> None:
    filename = str(filepath)
    index = _cpp.index_frames(filename)
    offsets = index.offsets

    with pytest.raises(ValueError, match="Number of threads"):
        _cpp.read_frames(filename, offsets, n_threads=0)


@pytest.mark.parametrize("n_threads", [1, 2, 3, 5, 8])
def test_empty_offsets(filepath: Path, n_threads: int) -> None:
    filename = str(filepath)
    offsets = []

    with pytest.raises(ValueError, match="Offsets vector cannot be empty"):
        _cpp.read_frames(filename, offsets, n_threads=n_threads)


@pytest.mark.parametrize("n_threads", [1, 2])
def test_frame_parsing_error(
    tmp_path: Path,
    n_threads: int,
) -> None:

    frames = []

    for i in range(2):
        mass = "28.085" if i == 0 else "invalid"

        frame = f"""2
Lattice="5 0 0 0 5 0 0 0 5" Properties=species:S:1:pos:R:3:vel:R:3:force:R:3:unwrapped_position:R:3:mass:R:1:group:I:1 Time={i * 10}
Si {i * 0.1} 0.0 0.0 0.1 0.2 0.3 1.0 2.0 3.0 {i * 0.1} 0.0 0.0 {mass} 0
Si {1.25 + i * 0.1} 1.25 1.25 0.4 0.5 0.6 4.0 5.0 6.0 {1.25 + i * 0.1} 1.25 1.25 28.085 1
"""
        frames.append(frame)

    filepath = tmp_path / "trajectory.xyz"
    filepath.write_text("".join(frames), encoding="utf-8")
    filename = str(filepath)
    index = _cpp.index_frames(filename)
    offsets = index.offsets

    with pytest.raises(ValueError, match="Invalid floating-point field"):
        _cpp.read_frames(filename, offsets, n_threads=n_threads)


def test_read_frame_reports_seek_failure(filepath: Path) -> None:
    with pytest.raises(OSError, match="Unable to seek to frame offset"):
        _cpp.read_frame(str(filepath), -1)


def test_numpy_buffer_lifetime(filepath: Path) -> None:
    # Arrange
    filename = str(filepath)
    offsets = _cpp.index_frames(filename).offsets
    frames = _cpp.read_frames(filename, offsets, n_threads=2)

    positions = frames[0].positions
    other_positions = frames[0].positions

    # Verify shared memory
    assert np.shares_memory(positions, other_positions)
    assert not positions.flags.owndata

    expected = positions.copy()

    # Remove references to the original objects
    del other_positions
    del frames
    gc.collect()

    # Verify buffer validity
    npt.assert_array_equal(positions, expected)
