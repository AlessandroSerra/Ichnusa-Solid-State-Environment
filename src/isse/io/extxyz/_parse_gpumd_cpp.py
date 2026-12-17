from __future__ import annotations

from collections.abc import Sequence
from logging import getLogger
from pathlib import Path

from ... import _cpp
from ...core.structures import Atoms, Trajectory

logger = getLogger("isse.io._parse_gpumd_cpp")


def parse_gpumd_dump(filename: str | Path) -> Trajectory:
    """
    Parse a GPUMD dump file as a lazy trajectory.

    GPUMD dump quantities are interpreted using the following units:
        - time: fs
        - positions and cell vectors: angstrom
        - velocities: angstrom / fs
        - forces: eV / angstrom
        - masses: atomic mass units

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the GPUMD dump file.

    Returns
    -------
    Trajectory
        Lazy trajectory supporting individual and batch frame reading.
    """

    filepath = Path(filename)

    index = _cpp.index_frames(str(filepath))

    if not index.has_time:
        logger.warning("Missing timestep information in GPUMD trajectory")

    return Trajectory(
        path=filepath,
        offsets=index.offsets,
        reader=_read_frame_gpumd_dump,
        batch_reader=_read_frames_gpumd_dump,
    )


def _frame_to_atoms(frame: _cpp.FrameData) -> Atoms:
    """
    Convert a native C++ frame into an Atoms object.

    Parameters
    ----------
    frame : _cpp.FrameData
        Parsed atomistic configuration from the C++ backend.

    Returns
    -------
    Atoms
        Atomistic configuration.
    """

    groups = frame.groups
    timestep = frame.timestep

    return Atoms(
        symbols=frame.symbols,
        cell=frame.cell,
        positions=frame.positions,
        unwrapped_positions=frame.unwrapped_positions,
        velocities=frame.velocities,
        masses=frame.masses,
        forces=frame.forces,
        arrays={"groups": groups} if groups is not None else {},
        info={"timestep": str(timestep)} if timestep is not None else {},
    )


def _read_frame_gpumd_dump(filepath: Path, offset: int) -> Atoms:
    """
    Read one frame from a GPUMD dump file.

    Parameters
    ----------
    filepath : pathlib.Path
        Path to the GPUMD dump file.
    offset : int
        Byte offset marking the beginning of the frame.

    Returns
    -------
    Atoms
        Parsed atomistic configuration.
    """

    frame = _cpp.read_frame(str(filepath), offset)

    return _frame_to_atoms(frame)


def _read_frames_gpumd_dump(
    filepath: Path,
    offsets: Sequence[int],
    n_threads: int = 1,
) -> list[Atoms]:
    """
    Read multiple frames from a GPUMD dump file.

    Frame parsing is performed by the native C++ backend.
    When multiple threads are requested, frames are parsed
    concurrently.

    Parameters
    ----------
    filepath : pathlib.Path
        Path to the GPUMD dump file.
    offsets : Sequence[int]
        Byte offsets marking the beginning of the requested frames.
    n_threads : int, default=1
        Number of threads used for frame parsing.

    Returns
    -------
    list[Atoms]
        Parsed atomistic configurations in the order of the
        requested offsets.

    Raises
    ------
    ValueError
        If the number of threads is not positive, the offsets
        sequence is empty, or a requested frame is malformed.
    """

    if n_threads < 1:
        raise ValueError("Number of threads must be positive")

    frames = _cpp.read_frames(
        str(filepath),
        offsets,
        n_threads=n_threads,
    )

    return [_frame_to_atoms(frame) for frame in frames]
