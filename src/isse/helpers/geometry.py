"""Geometric operations for three-dimensional periodic systems."""

from collections.abc import Sequence
from typing import cast

import numpy as np
from numpy.typing import NDArray

from .._cpp import (
    mic_displacements,
    mic_pairwise_distances,
    mic_pairwise_displacements,
)
from .minkowski_reduce import minkowski_reduce


_ORTHOGONALITY_TOLERANCE = 10 * np.finfo(np.float64).eps


def _is_orthorhombic(cell: NDArray[np.float64]) -> bool:
    """Check whether the cell vectors are mutually orthogonal."""

    a = cell[0] / np.linalg.norm(cell[0])
    b = cell[1] / np.linalg.norm(cell[1])
    c = cell[2] / np.linalg.norm(cell[2])

    tol = _ORTHOGONALITY_TOLERANCE

    return bool(abs(a @ b) < tol and abs(a @ c) < tol and abs(b @ c) < tol)


def _prepare_mic_cell(
    cell: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], bool]:
    """Prepare the lattice basis for minimum-image calculations."""

    if cell.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), found {cell.shape}")

    if cell.dtype != np.float64:
        raise TypeError("cell must have dtype float64")

    if not np.isfinite(cell).all():
        raise ValueError("cell must contain only finite values")

    reduced_cell, _ = minkowski_reduce(cell)

    reduced_cell_inv = np.asarray(
        np.linalg.inv(reduced_cell),
        dtype=np.float64,
    )

    is_orthorhombic = _is_orthorhombic(reduced_cell)

    return reduced_cell, reduced_cell_inv, is_orthorhombic


def get_scaled_positions(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Convert Cartesian positions to fractional coordinates.

    Parameters
    ----------
    positions : numpy.ndarray
        Cartesian positions with shape ``(..., 3)`` for a fixed cell
        or ``(n_frames, n_atoms, 3)`` for time-dependent cells.
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)`` or time-dependent
        cells with shape ``(n_frames, 3, 3)``.
        Lattice vectors are stored as rows.

    Returns
    -------
    numpy.ndarray
        Fractional coordinates with the same shape as ``positions``
        and dtype ``float64``.

    Raises
    ------
    ValueError
        If ``positions`` or ``cell`` have incompatible shapes
        or contain non-finite values.
    numpy.linalg.LinAlgError
        If any simulation cell is singular.

    Notes
    -----
    Fractional coordinates are expressed relative to the supplied
    lattice basis. No lattice reduction or periodic wrapping is
    performed.
    """
    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)

    if positions.ndim == 0 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (..., 3)")

    if not np.isfinite(positions).all():
        raise ValueError("positions must contain only finite values")

    if not np.isfinite(cell).all():
        raise ValueError("cell must contain only finite values")

    if cell.shape == (3, 3):
        fractional = np.linalg.solve(
            cell.T,
            positions.reshape(-1, 3).T,
        ).T.reshape(positions.shape)

    elif positions.ndim == 3 and cell.shape == (positions.shape[0], 3, 3):
        fractional = np.linalg.solve(
            cell.swapaxes(-1, -2),
            positions.swapaxes(-1, -2),
        ).swapaxes(-1, -2)

    else:
        raise ValueError(
            "cell must have shape (3, 3) or (n_frames, 3, 3) compatible with positions"
        )

    return np.asarray(fractional, dtype=np.float64)


def pairwise_distances_mic(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    *,
    return_reduced_cell: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute all pairwise minimum-image distances.

    Parameters
    ----------
    positions : numpy.ndarray
        Cartesian particle positions with shape ``(N, 3)``
        and dtype ``float64``.
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)`` and dtype
        ``float64``, with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    distances : numpy.ndarray
        Symmetric matrix of minimum-image distances with
        shape ``(N, N)``.
    reduced_cell : numpy.ndarray, optional
        Minkowski-reduced cell, returned only if
        ``return_reduced_cell`` is True.

    Raises
    ------
    ValueError
        If ``positions`` or ``cell`` have incompatible shapes,
        contain non-finite values, or the cell is invalid.
    TypeError
        If ``positions`` or ``cell`` do not have dtype ``float64``.

    Notes
    -----
    Minimum-image distances are computed using a Minkowski-reduced
    lattice basis and the native C++ backend.
    """
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), found {positions.shape}")

    if positions.dtype != np.float64:
        raise TypeError("positions must have dtype float64")

    if not np.isfinite(positions).all():
        raise ValueError("positions must contain only finite values")

    reduced_cell, reduced_cell_inv, is_orthorhombic = _prepare_mic_cell(cell)

    distances = mic_pairwise_distances(
        np.require(positions, requirements=("C", "A")),
        reduced_cell,
        reduced_cell_inv,
        is_orthorhombic=is_orthorhombic,
    )

    if return_reduced_cell:
        return distances, reduced_cell

    return distances


def pairwise_displacements_mic(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    *,
    return_reduced_cell: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute all pairwise minimum-image displacement vectors.

    Parameters
    ----------
    positions : numpy.ndarray
        Cartesian particle positions with shape ``(N, 3)``
        and dtype ``float64``.
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)`` and dtype
        ``float64``, with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    displacements : numpy.ndarray
        Antisymmetric array of minimum-image displacement
        vectors with shape ``(N, N, 3)``.
        Element ``[i, j]`` represents the displacement from j to i.
    reduced_cell : numpy.ndarray, optional
        Minkowski-reduced cell, returned only if
        ``return_reduced_cell`` is True.

    Raises
    ------
    ValueError
        If ``positions`` or ``cell`` have incompatible shapes,
        contain non-finite values, or the cell is invalid.
    TypeError
        If ``positions`` or ``cell`` do not have dtype ``float64``.

    Notes
    -----
    Minimum-image displacements are computed using a
    Minkowski-reduced lattice basis and the native C++ backend.
    """
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), found {positions.shape}")

    if positions.dtype != np.float64:
        raise TypeError("positions must have dtype float64")

    if not np.isfinite(positions).all():
        raise ValueError("positions must contain only finite values")

    reduced_cell, reduced_cell_inv, is_orthorhombic = _prepare_mic_cell(cell)

    displacements = mic_pairwise_displacements(
        np.require(positions, requirements=("C", "A")),
        reduced_cell,
        reduced_cell_inv,
        is_orthorhombic=is_orthorhombic,
    )

    if return_reduced_cell:
        return displacements, reduced_cell

    return displacements


def minimum_image_displacements(
    displacements: NDArray[np.float64],
    cell: NDArray[np.float64],
    *,
    return_reduced_cell: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute the minimum-image vector of each Cartesian displacement.

    Parameters
    ----------
    displacements : numpy.ndarray
        Cartesian displacement vectors with shape ``(..., 3)``
        and dtype ``float64``.
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)`` and dtype
        ``float64``, with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    images : numpy.ndarray
        Minimum-image displacement vectors with the same shape
        as ``displacements`` and dtype ``float64``.
    reduced_cell : numpy.ndarray, optional
        Minkowski-reduced cell, returned only if
        ``return_reduced_cell`` is True.

    Raises
    ------
    ValueError
        If ``displacements`` or ``cell`` have incompatible shapes,
        contain non-finite values, or the cell is invalid.
    TypeError
        If ``displacements`` or ``cell`` do not have dtype
        ``float64``.

    Notes
    -----
    Each displacement is processed independently using a
    Minkowski-reduced lattice basis and the native C++ backend.

    Arbitrary leading dimensions are supported. All displacement
    vectors are processed using the same simulation cell.

    No pairwise displacement matrix is constructed.
    """
    if displacements.ndim == 0 or displacements.shape[-1] != 3:
        raise ValueError(
            f"displacements must have shape (..., 3), found {displacements.shape}"
        )

    if displacements.dtype != np.float64:
        raise TypeError("displacements must have dtype float64")

    if not np.isfinite(displacements).all():
        raise ValueError("displacements must contain only finite values")

    reduced_cell, reduced_cell_inv, is_orthorhombic = _prepare_mic_cell(cell)

    images = mic_displacements(
        np.require(displacements.reshape(-1, 3), requirements=("C", "A")),
        reduced_cell,
        reduced_cell_inv,
        is_orthorhombic=is_orthorhombic,
    )
    images = images.reshape(displacements.shape)

    if return_reduced_cell:
        return images, reduced_cell

    return images


def minimum_image_distances(
    displacements: NDArray[np.float64],
    cell: NDArray[np.float64],
) -> NDArray[np.float64] | np.float64:
    """
    Compute the minimum-image distance of each Cartesian displacement.

    Parameters
    ----------
    displacements : numpy.ndarray
        Cartesian displacement vectors with shape ``(..., 3)``.
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)``, with lattice vectors
        stored as rows.

    Returns
    -------
    numpy.ndarray or numpy.float64
        Minimum-image distances with shape ``displacements.shape[:-1]``
        and dtype ``float64``. A single vector with shape ``(3,)``
        yields a scalar.

    Raises
    ------
    ValueError
        If ``displacements`` or ``cell`` have incompatible shapes,
        contain non-finite values, or the cell is invalid.

    Notes
    -----
    Inputs are converted to ``float64`` for backward compatibility.

    Each distance is the Euclidean norm of the corresponding vector
    returned by ``minimum_image_displacements``.

    All displacement vectors are processed using the same simulation cell.
    """
    displacements = np.asarray(displacements, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)

    images = cast(
        NDArray[np.float64],
        minimum_image_displacements(displacements, cell, return_reduced_cell=False),
    )
    return np.linalg.norm(images, axis=-1)


def wrap_positions(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    *,
    pbc: Sequence[bool] | NDArray[np.bool_] | None = None,
) -> NDArray[np.float64]:
    """
    Wrap Cartesian positions along periodic lattice directions.

    Positions are converted to fractional coordinates, wrapped into
    [0, 1) along periodic directions, and converted back to Cartesian
    coordinates. Nonperiodic components are not wrapped.

    Parameters
    ----------
    positions : numpy.ndarray
        Cartesian positions with shape ``(..., 3)`` for a fixed cell
        or ``(n_frames, n_atoms, 3)`` for time-dependent cells.
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)`` or time-dependent
        cells with shape ``(n_frames, 3, 3)``.
        Lattice vectors are stored as rows.
    pbc : sequence of bool or None, optional
        Three periodicity flags, one per lattice vector, shared by all
        frames. If ``None``, every direction is periodic.

    Returns
    -------
    numpy.ndarray
        Wrapped Cartesian positions with the same shape as
        ``positions`` and dtype ``float64``.

    Raises
    ------
    ValueError
        If ``positions`` or ``cell`` have incompatible shapes or contain
        non-finite values, or if ``pbc`` is not a sequence of three booleans.
    numpy.linalg.LinAlgError
        If any simulation cell is singular.

    Notes
    -----
    The algorithm is valid for general triclinic cells.

    For time-dependent cells, positions are wrapped into the
    instantaneous simulation cell of each frame.
    """
    cell = np.asarray(cell, dtype=np.float64)

    fractional = get_scaled_positions(positions, cell)
    periodic = None if pbc is None else np.asarray(pbc)
    if periodic is not None and (periodic.shape != (3,) or periodic.dtype != np.bool_):
        raise ValueError("pbc must contain three booleans.")

    wrapped = fractional if periodic is None else fractional[..., periodic]
    wrapped %= 1.0

    # Restore the half-open interval in floating-point arithmetic.
    wrapped[wrapped >= 1.0] = 0.0
    if periodic is not None:
        fractional[..., periodic] = wrapped

    return fractional @ cell


def unwrap_trajectory(
    positions: NDArray[np.float64],
    cells: NDArray[np.float64],
) -> NDArray[np.float64]:
    """
    Unwrap a trajectory of periodically wrapped Cartesian positions.

    Periodic boundary crossings are reconstructed in fractional
    coordinates by tracking integer lattice image indices between
    consecutive frames.

    Parameters
    ----------
    positions : numpy.ndarray
        Wrapped Cartesian positions with shape
        ``(n_frames, n_atoms, 3)``.
    cells : numpy.ndarray
        Simulation cell or cells, with lattice vectors stored as rows.
        Accepted shapes are ``(3, 3)`` for a fixed cell and
        ``(n_frames, 3, 3)`` for a time-dependent cell.

    Returns
    -------
    numpy.ndarray
        Unwrapped Cartesian positions with shape
        ``(n_frames, n_atoms, 3)`` and dtype ``float64``.

    Raises
    ------
    ValueError
        If ``positions`` or ``cells`` have incompatible shapes
        or contain non-finite values.
    numpy.linalg.LinAlgError
        If any simulation cell is singular.

    Notes
    -----
    The algorithm assumes that the actual fractional displacement
    along each lattice direction is strictly smaller than half a
    period between consecutive stored frames.

    If frames are too sparse, periodic boundary crossings cannot
    be reconstructed unambiguously.

    For time-dependent cells, a lattice-preserving (LAT) unwrapping
    convention is used. Accumulated periodic images are transformed
    using the instantaneous simulation cell.

    This convention may introduce artifacts in mean squared
    displacement and diffusion calculations for fluctuating cells.

    Periodic boundary conditions are assumed along all three
    lattice directions.
    """
    positions = np.asarray(positions, dtype=np.float64)
    cells = np.asarray(cells, dtype=np.float64)

    if positions.ndim != 3 or positions.shape[-1] != 3:
        raise ValueError("positions must have shape (n_frames, n_atoms, 3)")

    fractional = get_scaled_positions(positions, cells)

    if positions.shape[0] == 0:
        return np.empty_like(positions)

    jumps = -np.rint(np.diff(fractional, axis=0)).astype(np.int64)

    image_indices = np.zeros(positions.shape, dtype=np.int64)
    np.cumsum(jumps, axis=0, out=image_indices[1:])

    return positions + image_indices @ cells
