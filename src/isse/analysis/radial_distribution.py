from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import chain, combinations_with_replacement
from logging import getLogger

import numpy as np
from numpy.typing import NDArray

from .._cpp import compute_partial_rdf, compute_rdf
from ..core.structures import Atoms, Trajectory
from ..helpers.geometry import _is_orthorhombic
from ..helpers.minkowski_reduce import minkowski_reduce

logger = getLogger(__name__)

_CELL_ATOL = 1e-12
_DEFAULT_READ_BATCH_SIZE = 256


def calculate_rdf(
    trajectory: Trajectory | Atoms,
    r_max: float,
    n_bins: int,
    batch_size: int = -1,
    partial: bool = False,
    species_pairs: Sequence[tuple[str, str]] | None = None,
    *,
    n_threads: int = 1,
) -> dict[str, NDArray[np.float64] | tuple[tuple[str, str], ...]]:
    """
    Calculate the total or partial radial distribution function using the C++ extension.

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
        Maximum number of trajectory frames processed in each batch. Pass ``-1``
        to process all frames in a single batch. Default is -1.
    partial : bool, optional
        Compute partial RDF for each pair in ``species_pairs``.
    species_pairs : sequence of tuple[str, str], optional
        Species pairs for partial RDFs. When ``partial=True`` and omitted,
        defaults to all unordered pairs with replacement. Equivalent unordered
        pairs (e.g. ``("O", "H")`` and ``("H", "O")``) are deduplicated, keeping
        the first occurrence.
    n_threads : int, optional
        Maximum workers requested for the C++ histogram and, when supported,
        for reading frames in batches. The two stages run separately. Defaults
        to one.

    Returns
    -------
    dict
        Bin centers in ``"r"`` and RDF values in ``"g_r"``.
        For total RDF: ``(n_bins,)`` for ``Atoms`` or ``(n_frames, n_bins)`` for ``Trajectory``.
        For partial RDF: ``(n_pairs, n_bins)`` for ``Atoms`` or ``(n_frames, n_pairs, n_bins)``
        for ``Trajectory``, plus ``"pairs"`` with the ordered pair labels.
    """
    if not np.isfinite(r_max) or r_max <= 0.0:
        raise ValueError(f"r_max must be finite and positive, found {r_max}.")
    if n_bins < 1:
        raise ValueError(f"n_bins must be positive, found {n_bins}.")
    if batch_size != -1 and batch_size <= 0:
        raise ValueError(f"batch_size must be positive or -1, found {batch_size}.")
    if n_threads < 1:
        raise ValueError(f"n_threads must be positive, found {n_threads}.")
    if not partial and species_pairs is not None:
        raise ValueError("species_pairs requires explicit partial=True.")
    if species_pairs is not None and len(species_pairs) == 0:
        raise ValueError("species_pairs must contain at least one pair.")

    frames = _iter_rdf_frames(trajectory, batch_size, n_threads)
    first_frame = next(frames, None)
    if first_frame is None:
        raise ValueError("No trajectory frames were read.")

    symbols = tuple(first_frame.symbols)
    if len(symbols) < 2:
        raise ValueError(
            f"Unable to compute RDF with less than two atoms, found {len(symbols)}."
        )

    reference_cell = np.array(first_frame.cell, dtype=np.float64, copy=True)
    reduced_cell, _ = minkowski_reduce(reference_cell)
    reduced_cell = np.require(reduced_cell, dtype=np.float64, requirements=("C", "A"))
    reduced_cell_inv = np.require(
        np.linalg.inv(reduced_cell), dtype=np.float64, requirements=("C", "A")
    )
    is_orthorhombic = _is_orthorhombic(reduced_cell)

    # Minkowski reduction puts the shortest lattice vector first.
    min_cell_vector_norm = np.float64(np.linalg.norm(reduced_cell[0]))
    r_lim = 0.5 * min_cell_vector_norm

    if r_max > r_lim:
        logger.warning(
            "Requested RDF r_max=%.3g exceeds the cell limit; using r_max=%.3g.",
            r_max, r_lim,
        )
        r_max = r_lim

    species_ids: NDArray[np.int64] | None = None
    pair_matrix: NDArray[np.int64] | None = None
    effective_pairs: list[tuple[str, str]] = []
    n_species = 0
    n_pairs = 0

    if partial:
        species_ids, species_to_id = _prepare_species_ids(symbols)
        n_species = len(species_to_id)
        raw_pairs = (
            list(combinations_with_replacement(species_to_id.keys(), 2))
            if species_pairs is None
            else list(species_pairs)
        )
        pair_matrix, effective_pairs = _prepare_pair_index_and_pairs(
            species_to_id, raw_pairs
        )
        n_pairs = len(effective_pairs)

    rdf_batches: list[NDArray[np.float64]] = []
    bin_centers: NDArray[np.float64] | None = None

    for positions in _iter_position_batches(
        first_frame, frames, symbols, reference_cell, batch_size
    ):
        n_frames_batch = positions.shape[0]
        effective_n_threads = min(n_threads, n_frames_batch)
        if effective_n_threads < n_threads:
            logger.warning(
                "RDF requested %d threads for a batch of %d frames; using %d.",
                n_threads, n_frames_batch, effective_n_threads,
            )

        if species_ids is not None and pair_matrix is not None:
            bin_centers, batch_rdf = compute_partial_rdf(
                positions,
                reduced_cell,
                reduced_cell_inv,
                is_orthorhombic,
                r_max,
                n_bins,
                species_ids,
                pair_matrix,
                n_species,
                n_pairs,
                effective_n_threads,
            )
        else:
            bin_centers, batch_rdf = compute_rdf(
                positions,
                reduced_cell,
                reduced_cell_inv,
                is_orthorhombic,
                r_max,
                n_bins,
                effective_n_threads,
            )

        rdf_batches.append(batch_rdf)

    if bin_centers is None:
        raise ValueError("No trajectory frames were read.")

    g_r = (
        rdf_batches[0] if len(rdf_batches) == 1 else np.concatenate(rdf_batches, axis=0)
    )
    if isinstance(trajectory, Atoms):
        g_r = g_r[0]

    result: dict[str, NDArray[np.float64] | tuple[tuple[str, str], ...]] = {
        "r": bin_centers,
        "g_r": g_r,
    }
    if partial:
        result["pairs"] = tuple(effective_pairs)
    return result


def _iter_rdf_frames(
    trajectory: Trajectory | Atoms, batch_size: int, n_threads: int,
) -> Iterator[Atoms]:
    if isinstance(trajectory, Atoms):
        yield trajectory
    elif isinstance(trajectory, Trajectory) and trajectory._batch_reader is not None:
        read_size = _DEFAULT_READ_BATCH_SIZE if batch_size == -1 else batch_size
        for start in range(0, len(trajectory), read_size):
            chunk = trajectory[start:start + read_size]
            yield from chunk.read_frames(n_threads=min(n_threads, len(chunk)))
    else:
        yield from trajectory


def _iter_position_batches(
    first_frame: Atoms,
    frames: Iterator[Atoms],
    symbols: tuple[str, ...],
    reference_cell: NDArray[np.float64],
    batch_size: int,
) -> Iterator[NDArray[np.float64]]:
    """Yield contiguous, aligned ``(n_frames_batch, n_atoms, 3)`` position batches."""
    natoms = len(symbols)
    position_batch: list[NDArray[np.float64]] = []

    for iframe, atoms in enumerate(chain((first_frame,), frames)):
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
        if positions.shape[0] != natoms:
            raise ValueError(
                "All trajectory frames must contain the same number of atoms: "
                f"expected {natoms}, found {positions.shape[0]} in frame {iframe}."
            )
        if tuple(atoms.symbols) != symbols:
            raise ValueError(
                "All trajectory frames must contain the same symbols "
                f"(mismatch in frame {iframe})."
            )
        if iframe > 0 and not np.allclose(
            cell, reference_cell, rtol=0.0, atol=_CELL_ATOL
        ):
            raise ValueError(
                f"Frame {iframe} cell differs from frame 0; "
                "the C++ RDF kernel requires a fixed cell."
            )

        position_batch.append(positions)

        if batch_size != -1 and len(position_batch) == batch_size:
            yield np.require(position_batch, dtype=np.float64, requirements=("C", "A"))
            position_batch.clear()

    if position_batch:
        yield np.require(position_batch, dtype=np.float64, requirements=("C", "A"))


def _prepare_species_ids(
    symbols: Sequence[str],
) -> tuple[NDArray[np.int64], dict[str, int]]:
    species_to_id = {species: idx for idx, species in enumerate(dict.fromkeys(symbols))}
    atom_species_ids = np.require(
        [species_to_id[s] for s in symbols],
        dtype=np.int64,
        requirements=("C", "A"),
    )
    return atom_species_ids, species_to_id


def _prepare_pair_index_and_pairs(
    species_to_id: dict[str, int],
    species_pairs: Sequence[tuple[str, str]],
) -> tuple[NDArray[np.int64], list[tuple[str, str]]]:
    """
    Build a symmetric (n_species, n_species) pair-ID matrix.

    Unselected pairs are marked with -1; selected pairs (normalized so
    (a, b) and (b, a) share the same ID) receive contiguous IDs 0, 1, ...
    """
    n_species = len(species_to_id)
    pair_matrix = np.full((n_species, n_species), -1, dtype=np.int64)
    ordered_pairs: list[tuple[str, str]] = []

    next_pair_id = 0
    for sym_a, sym_b in species_pairs:
        if sym_a not in species_to_id or sym_b not in species_to_id:
            raise ValueError(
                f"Unknown species in species_pairs: ({sym_a!r}, {sym_b!r}). "
                f"Available: {tuple(species_to_id.keys())}."
            )
        i, j = species_to_id[sym_a], species_to_id[sym_b]
        a, b = (i, j) if i <= j else (j, i)
        if pair_matrix[a, b] == -1:
            pair_matrix[a, b] = next_pair_id
            pair_matrix[b, a] = next_pair_id
            ordered_pairs.append((sym_a, sym_b))
            next_pair_id += 1

    return np.require(
        pair_matrix, dtype=np.int64, requirements=("C", "A")
    ), ordered_pairs
