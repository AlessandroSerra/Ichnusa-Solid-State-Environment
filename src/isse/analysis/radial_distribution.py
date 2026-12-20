from __future__ import annotations

from collections.abc import Iterator, Sequence

import numpy as np
from numpy.typing import NDArray

from ..core.structures import Atoms, Trajectory


def calculate_rdf(
    trajectory: Trajectory | Atoms,
    r_max: float,
    n_bins: int,
    batch_size: int = 100,
    partial: bool = False,
    species_pairs: Sequence[tuple[str, str]] | None = None,
    *,
    n_threads: int = 1,
) -> dict[str, NDArray[np.float64]]:
    """
    Calculate the total radial distribution function using the C++ extension.

    Parameters
    ----------
    trajectory : Trajectory or Atoms
        Lazy trajectory with a fixed cell, or a single configuration.
        Each configuration must contain at least two atoms.
    r_max : float
        Requested cutoff. The kernel caps it at half the shortest nonzero
        lattice translation.
    n_bins : int
        Number of radial bins.
    batch_size : int, optional
        Maximum number of trajectory frames processed in each batch.
    partial : bool, optional
        Reserved for partial RDFs. Passing True raises ValueError.
    species_pairs : sequence of tuple[str, str], optional
        Reserved for partial RDFs. Passing species pairs raises ValueError.
    n_threads : int, optional
        Number of C++ workers requested, defaulting to one.

    Returns
    -------
    dict
        Bin centers in ``"r"`` and the total RDF in ``"g_r"``. The shape of
        ``"g_r"`` is ``(n_bins,)`` for a single configuration or
        ``(n_frames, n_bins)`` for a trajectory.
    """
    if not np.isfinite(r_max) or r_max <= 0.0:
        raise ValueError(f"r_max must be finite and positive, found {r_max}.")

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, found {batch_size}.")

    if n_bins < 1:
        raise ValueError(f"n_bins must be positive, found {n_bins}.")

    if partial or species_pairs is not None:
        raise ValueError("The C++ RDF kernel supports only total RDFs.")

    try:
        from .._cpp import compute_rdf
    except ImportError as exc:
        raise ImportError("calculate_rdf requires the ISSE C++ RDF extension.") from exc

    from ..helpers.geometry import _is_orthorhombic
    from ..helpers.minkowski_reduce import minkowski_reduce

    rdf_batches: list[NDArray[np.float64]] = []
    reference_cell = None
    bin_centers = None

    for positions, cells in _iter_position_batches(trajectory, batch_size):
        if reference_cell is None:
            reference_cell = cells[0].copy()
            reduced_cell, _ = minkowski_reduce(reference_cell)
            reduced_cell_inv = np.ascontiguousarray(np.linalg.inv(reduced_cell))
            is_orthorhombic = _is_orthorhombic(reduced_cell)
        if not np.all(cells == reference_cell):
            raise ValueError("The C++ RDF kernel requires a fixed cell.")

        bin_centers, batch_rdf = compute_rdf(
            positions,
            reduced_cell,
            reduced_cell_inv,
            is_orthorhombic,
            r_max,
            n_bins,
            n_threads,
        )
        rdf_batches.append(batch_rdf)

    if bin_centers is None:
        raise ValueError("No trajectory frames were read.")

    g_r = (
        rdf_batches[0] if len(rdf_batches) == 1 else np.concatenate(rdf_batches, axis=0)
    )
    if isinstance(trajectory, Atoms):
        g_r = g_r[0]

    return {"r": bin_centers, "g_r": g_r}


def _iter_position_batches(
    trajectory: Trajectory | Atoms,
    batch_size: int,
) -> Iterator[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    """
    Yield batches of positions and cells from a trajectory or single frame.

    Yields
    ------
    positions : numpy.ndarray
        Cartesian positions with shape ``(nframes_batch, natoms, 3)``.
    cells : numpy.ndarray
        Cell matrices with shape ``(nframes_batch, 3, 3)``.
    """
    position_batch: list[NDArray[np.float64]] = []
    cell_batch: list[NDArray[np.float64]] = []
    symbols: tuple[str, ...] | None = None
    natoms: int | None = None
    frames = (trajectory,) if isinstance(trajectory, Atoms) else trajectory

    for iframe, atoms in enumerate(frames):
        positions = atoms.positions
        cell = atoms.cell

        if positions.ndim != 2 or positions.shape[1] != 3:
            raise ValueError(
                f"Frame {iframe} positions must have shape (n_atoms, 3), "
                f"found {positions.shape}."
            )

        if cell.shape != (3, 3):
            raise ValueError(
                f"Frame {iframe} cell must have shape (3, 3), found {cell.shape}."
            )

        frame_symbols = tuple(atoms.symbols)
        if natoms is None:
            natoms = positions.shape[0]
            symbols = frame_symbols
        elif positions.shape[0] != natoms:
            raise ValueError(
                "All trajectory frames must contain the same number of atoms: "
                f"expected {natoms}, found {positions.shape[0]} in frame {iframe}."
            )
        elif frame_symbols != symbols:
            raise ValueError("All trajectory frames must contain the same symbols.")

        position_batch.append(positions)
        cell_batch.append(cell)

        if len(position_batch) == batch_size:
            yield (
                np.ascontiguousarray(position_batch, dtype=np.float64),
                np.ascontiguousarray(cell_batch, dtype=np.float64),
            )
            position_batch.clear()
            cell_batch.clear()

    if position_batch:
        yield (
            np.ascontiguousarray(position_batch, dtype=np.float64),
            np.ascontiguousarray(cell_batch, dtype=np.float64),
        )
