"""Pairwise distances and displacements in a three-dimensional periodic cell."""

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


def dist_mic(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    *,
    return_reduced_cell: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute all pairwise minimum-image distances.

    Parameters
    --------
    positions : ndarray of float64, shape (N, 3)
        Cartesian particle positions.
    cell : ndarray of float64, shape (3, 3)
        Cell matrix with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    distances : ndarray, shape (N, N)
        Symmetric matrix of minimum-image distances.
    reduced_cell : ndarray of float64, shape (3, 3), optional
        Minkowski-reduced cell.

    Raises
    ------
    ValueError
        If the cell matrix does not have shape (3, 3) or
        the positions array does not have shape (N, 3).
    TypeError
        If positions or cell do not have dtype float64.
    """
    if cell.shape != (3, 3):
        raise ValueError(f"Cell matrix must have dimension (3,3), found {cell.shape}\n")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Positions must have shape (N, 3), found {positions.shape}.")

    if positions.dtype != np.float64 or cell.dtype != np.float64:
        raise TypeError("positions and cell must have dtype float64")

    reduced_cell, _ = minkowski_reduce(cell)
    reduced_cell_inv = np.asarray(np.linalg.inv(reduced_cell), dtype=np.float64)

    is_orthorhombic = _is_orthorhombic(reduced_cell)

    distances = mic_pairwise_distances(
        np.require(positions, requirements=("C", "A")),
        reduced_cell,
        reduced_cell_inv,
        is_orthorhombic=is_orthorhombic,
    )

    if return_reduced_cell:
        return distances, reduced_cell

    return distances


def displacements_mic(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    *,
    return_reduced_cell: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Compute all pairwise minimum-image displacement vectors.

    Parameters
    ----------
    positions : ndarray of float64, shape (N, 3)
        Cartesian particle positions.
    cell : ndarray of float64, shape (3, 3)
        Cell matrix with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    displacements : ndarray, shape (N, N, 3)
        Antisymmetric array of minimum-image displacement vectors.
        Element [i, j] represents the displacement from j to i.
    reduced_cell : ndarray of float64, shape (3, 3), optional
        Minkowski-reduced cell.

    Raises
    ------
    ValueError
        If the cell matrix does not have shape (3, 3) or
        the positions array does not have shape (N, 3).
    TypeError
        If positions or cell do not have dtype float64.
    """

    if cell.shape != (3, 3):
        raise ValueError(f"Cell matrix must have dimension (3,3), found {cell.shape}\n")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Positions must have shape (N, 3), found {positions.shape}.")

    if positions.dtype != np.float64 or cell.dtype != np.float64:
        raise TypeError("positions and cell must have dtype float64")

    reduced_cell, _ = minkowski_reduce(cell)
    reduced_cell_inv = np.asarray(np.linalg.inv(reduced_cell), dtype=np.float64)

    is_orthorhombic = _is_orthorhombic(reduced_cell)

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
    """Return one minimum-image vector per Cartesian displacement.

    Parameters
    ----------
    displacements : ndarray of float64, shape (M, 3)
        Cartesian displacement vectors.
    cell : ndarray of float64, shape (3, 3)
        Cell matrix with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    images : ndarray of float64, shape (M, 3)
        Minimum-image vectors in the same order as the input.
    reduced_cell : ndarray of float64, shape (3, 3), optional
        Minkowski-reduced cell.
    """
    if cell.shape != (3, 3):
        raise ValueError(f"Cell matrix must have shape (3, 3), found {cell.shape}.")
    if displacements.ndim != 2 or displacements.shape[1] != 3:
        raise ValueError(
            f"Displacements must have shape (M, 3), found {displacements.shape}."
        )
    if displacements.dtype != np.float64 or cell.dtype != np.float64:
        raise TypeError("displacements and cell must have dtype float64")

    reduced_cell, _ = minkowski_reduce(cell)
    reduced_cell_inv = np.asarray(np.linalg.inv(reduced_cell), dtype=np.float64)
    is_orthorhombic = _is_orthorhombic(reduced_cell)

    images = mic_displacements(
        np.require(displacements, requirements=("C", "A")),
        reduced_cell,
        reduced_cell_inv,
        is_orthorhombic=is_orthorhombic,
    )

    if return_reduced_cell:
        return images, reduced_cell

    return images
