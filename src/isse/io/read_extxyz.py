"""Read Extended XYZ trajectories through the native parser."""

from __future__ import annotations

from collections.abc import Sequence
from logging import getLogger
from pathlib import Path

from .. import _cpp
from ..core.structures import Atoms, Trajectory

logger = getLogger(__name__)


def read_extxyz(filename: str | Path) -> Trajectory:
    """
    Parse a ExtXYZ file as a lazy trajectory.

    The supported ExtXYZ fields are interpreted using the following units:
        - time: fs
        - positions and cell vectors: angstrom
        - velocities: angstrom / fs
        - forces: eV / angstrom
        - masses: atomic mass units

    Indexing validates the header syntax and requires the ``Lattice`` and
    ``Properties`` keys in every frame. ``Time`` is optional. Blank lines
    are allowed after the last frame, but not between frames. Field values
    are checked when the affected frame is read: supported floating-point
    fields must be finite, and ``NaN`` and infinities raise ``ValueError``.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the ExtXYZ file.

    Returns
    -------
    Trajectory
        Lazy trajectory supporting individual and batch frame reading.

    Raises
    ------
    OSError
        If opening, seeking, or reading the file fails, either during
        indexing or when a frame is read later. Missing files raise
        ``FileNotFoundError`` and denied access raises ``PermissionError``.
    """

    filepath = Path(filename)

    index = _cpp.index_frames(str(filepath))

    if not index.has_time:
        logger.warning("Missing timestep information in ExtXYZ trajectory")

    return Trajectory(
        path=filepath,
        offsets=index.offsets,
        reader=_read_frame_extxyz,
        batch_reader=_read_frames_extxyz,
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

    arrays = {}
    info = {}
    groups = frame.groups
    timestep = frame.timestep
    pbc = frame.pbc
    if groups is not None:
        arrays["groups"] = groups
    if timestep is not None:
        info["timestep"] = str(timestep)
    if pbc is None:
        pbc = [True, True, True]

    return Atoms(
        pbc=pbc,
        symbols=frame.symbols,
        cell=frame.cell,
        positions=frame.positions,
        unwrapped_positions=frame.unwrapped_positions,
        velocities=frame.velocities,
        masses=frame.masses,
        forces=frame.forces,
        arrays=arrays,
        info=info,
    )


def _read_frame_extxyz(filepath: Path, offset: int) -> Atoms:
    """
    Read one frame from a ExtXYZ file.

    Parameters
    ----------
    filepath : pathlib.Path
        Path to the ExtXYZ file.
    offset : int
        Byte offset marking the beginning of the frame.

    Returns
    -------
    Atoms
        Parsed atomistic configuration.
    """

    frame = _cpp.read_frame(str(filepath), offset)

    return _frame_to_atoms(frame)


def _read_frames_extxyz(
    filepath: Path,
    offsets: Sequence[int],
    n_threads: int = 1,
) -> list[Atoms]:
    """
    Read multiple frames from a ExtXYZ file.

    Frame parsing is performed by the native C++ backend.
    When multiple threads are requested, frames are parsed
    concurrently.

    Parameters
    ----------
    filepath : pathlib.Path
        Path to the ExtXYZ file.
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
