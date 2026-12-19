"""Pairwise distances and displacements in a three-dimensional periodic cell."""

import numpy as np
from numpy.typing import NDArray

from .minkowski_reduce import minkowski_reduce

_ORTHOGONALITY_TOLERANCE = 10 * np.finfo(np.float64).eps

N_LIST = [
    (-1, -1, -1),
    (-1, -1, 0),
    (-1, -1, 1),
    (-1, 0, -1),
    (-1, 0, 0),
    (-1, 0, 1),
    (-1, 1, -1),
    (-1, 1, 0),
    (-1, 1, 1),
    (0, -1, -1),
    (0, -1, 0),
    (0, -1, 1),
    (0, 0, -1),
    (0, 0, 0),
    (0, 0, 1),
    (0, 1, -1),
    (0, 1, 0),
    (0, 1, 1),
    (1, -1, -1),
    (1, -1, 0),
    (1, -1, 1),
    (1, 0, -1),
    (1, 0, 0),
    (1, 0, 1),
    (1, 1, -1),
    (1, 1, 0),
    (1, 1, 1),
]


def _is_orthorhombic(cell: NDArray[np.float64]) -> bool:
    """Check whether the cell vectors are mutually orthogonal."""

    a = cell[0] / np.linalg.norm(cell[0])
    b = cell[1] / np.linalg.norm(cell[1])
    c = cell[2] / np.linalg.norm(cell[2])

    tol = _ORTHOGONALITY_TOLERANCE

    return bool(abs(a @ b) < tol and abs(a @ c) < tol and abs(b @ c) < tol)


def _minimum_image_displacement(
    delta_cart: NDArray[np.float64],
    reduced_cell: NDArray[np.float64],
    reduced_cell_inv: NDArray[np.float64],
    *,
    is_orthorhombic: bool,
) -> NDArray[np.float64]:
    """Find the nearest Cartesian displacement in a prepared cell."""

    delta_red = delta_cart @ reduced_cell_inv

    # avoids recursive search for orthorhombic cells
    if is_orthorhombic:
        delta_red -= np.rint(delta_red)
        return delta_red @ reduced_cell

    wrapped = delta_cart - np.floor(delta_red) @ reduced_cell

    best = wrapped
    best_offset = (0, 0, 0)

    for offset in N_LIST:
        correction = np.subtract(offset, best_offset) @ reduced_cell
        delta_squared = correction @ (2.0 * best + correction)

        if delta_squared < 0.0:
            best = wrapped + offset @ reduced_cell
            best_offset = offset

    return best


try:
    from .._cpp import minimum_image_displacement as _mic_kernel
except ImportError:
    _mic_kernel = _minimum_image_displacement


try:
    from .._cpp import pairwise_mic_distances as _dist_mic_batch
except ImportError:
    _dist_mic_batch = None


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
    positions : ndarray, shape (N, 3)
        Cartesian particle positions.
    cell : ndarray, shape (3, 3)
        Cell matrix with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    distances : ndarray, shape (N, N)
        Symmetric matrix of minimum-image distances.
    reduced_cell : ndarray, shape (3, 3), optional
        Minkowski-reduced cell.

    Raises
    ------
    ValueError
        If the cell matrix does not have shape (3, 3) or
        the positions array does not have shape (N, 3).
    """
    if cell.shape != (3, 3):
        raise ValueError(f"Cell matrix must have dimension (3,3), found {cell.shape}\n")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Positions must have shape (N, 3), found {positions.shape}.")

    mic_kernel = (
        _mic_kernel if positions.dtype == np.float64 else _minimum_image_displacement
    )
    reduced_cell, _ = minkowski_reduce(cell)
    reduced_cell_inv = np.asarray(np.linalg.inv(reduced_cell), dtype=np.float64)

    is_orthorhombic = _is_orthorhombic(reduced_cell)

    if _dist_mic_batch is not None and positions.dtype == np.float64:
        distances = _dist_mic_batch(
            np.require(positions, requirements=("C", "A")),
            reduced_cell,
            reduced_cell_inv,
            is_orthorhombic=is_orthorhombic,
        )
    else:
        n_particles = len(positions)

        distances = np.zeros(
            (n_particles, n_particles),
            dtype=np.float64,
        )

        for i in range(n_particles):
            for j in range(i + 1, n_particles):
                delta_cart = positions[i] - positions[j]

                displacement = mic_kernel(
                    delta_cart,
                    reduced_cell,
                    reduced_cell_inv,
                    is_orthorhombic=is_orthorhombic,
                )

                distance = np.linalg.norm(displacement)

                distances[i, j] = distance
                distances[j, i] = distance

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
    positions : ndarray, shape (N, 3)
        Cartesian particle positions.
    cell : ndarray, shape (3, 3)
        Cell matrix with lattice vectors stored as rows.
    return_reduced_cell : bool, optional
        Whether to also return the Minkowski-reduced cell.

    Returns
    -------
    displacements : ndarray, shape (N, N, 3)
        Antisymmetric array of minimum-image displacement vectors.
        Element [i, j] represents the displacement from j to i.
    reduced_cell : ndarray, shape (3, 3), optional
        Minkowski-reduced cell.

    Raises
    ------
    ValueError
        If the cell matrix does not have shape (3, 3) or
        the positions array does not have shape (N, 3).
    """

    if cell.shape != (3, 3):
        raise ValueError(f"Cell matrix must have dimension (3,3), found {cell.shape}\n")
    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"Positions must have shape (N, 3), found {positions.shape}.")

    mic_kernel = (
        _mic_kernel if positions.dtype == np.float64 else _minimum_image_displacement
    )

    reduced_cell, _ = minkowski_reduce(cell)
    reduced_cell_inv = np.asarray(np.linalg.inv(reduced_cell), dtype=np.float64)

    is_orthorhombic = _is_orthorhombic(reduced_cell)

    n_particles = len(positions)

    displacements = np.zeros(
        (n_particles, n_particles, 3),
        dtype=np.float64,
    )

    for i in range(n_particles):
        for j in range(i + 1, n_particles):
            delta_cart = positions[i] - positions[j]

            displacement = mic_kernel(
                delta_cart,
                reduced_cell,
                reduced_cell_inv,
                is_orthorhombic=is_orthorhombic,
            )

            displacements[i, j] = displacement
            displacements[j, i] = -displacement

    if return_reduced_cell:
        return displacements, reduced_cell

    return displacements
