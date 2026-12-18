"""Minkowski reduction of three-dimensional lattice bases."""

from itertools import product

import numpy as np
from numpy.typing import ArrayLike, NDArray


# Each move adds earlier basis vectors to the row being shortened.
_MOVES = (
    (1, (0,), ()),
    (2, (0,), ()),
    (2, (1,), ()),
    *((2, (0, 1), signs) for signs in product((-1, 1), repeat=2)),
)

# Allow for roundoff in the terms of the squared-length change.
_RELATIVE_TOLERANCE = 10 * np.finfo(np.float64).eps


def minkowski_reduce(
    cell: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Reduce a finite, numerically full-rank 3D lattice basis.

    Cell vectors are rows. Return the reduced cell and a unimodular integer
    matrix `transform` such that `reduced_cell = transform @ cell`.
    The basis vectors are ordered by length, and the orientation may change.

    For a length-ordered 3D basis, Minkowski's conditions bound each row's
    length by the lengths obtained by adding signed subsets of earlier rows.
    Each shortening move preserves the lattice. The acceptance tolerance
    uses the scale of the terms in the squared-length change.

    Raises
    ------
    ValueError
        If the input is not a finite, numerically full-rank (3, 3) cell.
    OverflowError
        If an integer transformation row cannot be represented in int64.
    """
    original = np.asarray(cell, dtype=np.float64)
    if original.shape != (3, 3) or not np.isfinite(original).all():
        raise ValueError("cell must be a finite array with shape (3, 3)")

    scale = np.max(np.abs(original))
    if scale == 0:
        raise ValueError("cell must have numerical rank 3")
    scaled = original / scale
    if np.linalg.matrix_rank(scaled) != 3:
        raise ValueError("cell must have numerical rank 3")

    basis = scaled.copy()
    transform = np.eye(3, dtype=np.int64)
    while True:
        squared_norms = np.einsum("ij,ij->i", basis, basis)
        order = np.argsort(squared_norms, kind="stable")
        basis = basis[order]
        transform = transform[order]
        squared_norms = squared_norms[order]

        for row, sources, coefficients in _MOVES:
            if len(sources) == 1:
                source = sources[0]
                # Apply the best integer step along this row in one move.
                projection = (basis[row] @ basis[source]) / squared_norms[source]
                coefficients = (round(projection) * -1,)

            correction = np.zeros(3, dtype=np.float64)
            for source, coefficient in zip(sources, coefficients, strict=True):
                correction += coefficient * basis[source]

            # Evaluate the change directly so large unchanged components cancel.
            cross_terms = 2 * basis[row] * correction
            correction_norm_sq = correction @ correction
            change = np.sum(cross_terms) + correction_norm_sq
            tolerance = _RELATIVE_TOLERANCE * (
                np.sum(np.abs(cross_terms)) + correction_norm_sq
            )
            if change < -tolerance:
                transform[row] = [
                    int(transform[row, column])
                    + sum(
                        coefficient * int(transform[source, column])
                        for source, coefficient in zip(
                            sources, coefficients, strict=True
                        )
                    )
                    for column in range(3)
                ]
                basis[row] += correction
                break
        else:
            return basis * scale, transform
