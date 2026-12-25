"""Read Extended XYZ trajectories through the native parser."""

from __future__ import annotations

import os
from collections.abc import Sequence
from logging import getLogger
from operator import index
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
    ``Properties`` keys in every frame. Optional ``Time`` in fs is exposed as
    ``Atoms.info["time"]``. Double-quoted header values support backslash
    escapes, including embedded quotes and ``\\n``. Legacy header arrays
    such as ``Lattice`` and ``pbc`` can also use single quotes or braces
    around whitespace-separated values. Blank lines are allowed after the
    last frame, but not between frames. Field values
    are checked when the affected frame is read: supported floating-point
    fields must be finite, and ``NaN`` and infinities raise ``ValueError``.
    Frames without a ``pbc`` field are treated as fully periodic. If present,
    ``pbc`` must contain three booleans. The accepted spellings are ``T``,
    ``true``, ``True``, ``TRUE`` and ``F``, ``false``, ``False``, ``FALSE``.
    A ``group:I:1`` column is exposed through ``Atoms.arrays["groups"]`` as
    an ``int64`` array. Group IDs must be non-negative and fit the native
    parser's ``int`` range.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the ExtXYZ file.

    Returns
    -------
    Trajectory
        Lazy trajectory supporting individual and batch frame reading. In
        ``read_frames``, ``n_threads`` is a maximum request; ExtXYZ caps it
        at the frame count and the available logical CPUs.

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
        logger.warning("Missing time information in ExtXYZ trajectory")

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
    time = frame.timestep
    pbc = frame.pbc
    if groups is not None:
        arrays["groups"] = groups
    if time is not None:
        info["time"] = str(time)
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


def _available_cpus() -> int:
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        count = process_cpu_count()
        if count:
            return count

    # On older Python versions, Linux can still report process affinity.
    get_affinity = getattr(os, "sched_getaffinity", None)
    if get_affinity is not None:
        try:
            affinity = get_affinity(0)
        except OSError:
            pass
        else:
            if affinity:
                return len(affinity)

    return os.cpu_count() or 1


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
        Maximum number of threads requested for frame parsing.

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

    n_threads = index(n_threads)
    if n_threads < 1:
        raise ValueError("Number of threads must be positive")
    n_frames = len(offsets)
    if n_frames == 0:
        raise ValueError("Offsets vector cannot be empty")

    workers = min(n_threads, n_frames)
    if workers > 1:
        workers = min(workers, _available_cpus())
    if workers < n_threads:
        logger.warning(
            "ExtXYZ requested %d threads to read %d frames from %s; using %d.",
            n_threads, n_frames, filepath, workers,
        )

    frames = _cpp.read_frames(str(filepath), offsets, n_threads=workers)

    return [_frame_to_atoms(frame) for frame in frames]
