"""Symmetry and crystallographic operations for periodic systems."""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray
from spglib import standardize_cell

from .geometry import get_scaled_positions

if TYPE_CHECKING:
    from spglib import SpgCell

try:
    from spglib.error import SpglibError

    _SpglibError: type[Exception] = SpglibError

except ImportError:

    class _SpglibErrorFallback(Exception):
        """Compatibility placeholder for older spglib versions."""

    _SpglibError = _SpglibErrorFallback


logger = logging.getLogger(__name__)


def find_primitive_cell(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    symbols: Sequence[str],
    tolerance: float = 1e-5,
    *,
    idealize: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[str]]:
    """
    Determine the primitive cell of an atomistic configuration using spglib.

    Parameters
    ----------
    positions : numpy.ndarray
        Cartesian atomic positions with shape ``(N, 3)``.
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)``, with lattice vectors
        stored as rows.
    symbols : sequence of str
        Chemical symbols associated with the atomic positions.
    tolerance : float, optional
        Symmetry-search tolerance in Cartesian distance units.
        The default is ``1e-5``.
    idealize : bool, optional
        Whether to idealize the lattice vectors and atomic positions
        according to the detected crystal symmetry. The default is
        ``False``, which preserves the Cartesian orientation of
        the input structure.

    Returns
    -------
    primitive_positions : numpy.ndarray
        Cartesian atomic positions in the primitive cell with shape
        ``(N_prim, 3)`` and dtype ``float64``.
    primitive_cell : numpy.ndarray
        Primitive-cell matrix with shape ``(3, 3)`` and dtype
        ``float64``, with lattice vectors stored as rows.
    primitive_symbols : list of str
        Chemical symbols of the atoms in the primitive cell.

    Raises
    ------
    ValueError
        If the input shapes are invalid, the input contains non-finite
        values, the number of symbols does not match the number of
        positions, the tolerance is invalid, or spglib cannot determine
        a primitive cell.
    numpy.linalg.LinAlgError
        If the simulation cell is singular.

    Notes
    -----
    With ``idealize=False``, no symmetry-based idealization is
    performed, and the Cartesian orientation of the input lattice
    is preserved. The input and primitive cells are expected to be
    related by an integer transformation within numerical accuracy.

    Atomic ordering and the choice of origin may differ from those
    of the input structure. Correspondence between atomic sites
    should account for periodic translations, possible origin shifts,
    and numerical tolerances.

    With ``idealize=True``, lattice vectors and atomic positions
    may be modified according to the detected symmetry. The Cartesian
    orientation may also change, so the returned positions should not
    be compared directly with the input positions without accounting
    for the corresponding transformations.

    If the input structure is already primitive, the corresponding
    primitive representation is returned without raising an exception.

    The returned positions are expressed in Cartesian coordinates.
    """

    positions = np.asarray(positions, dtype=np.float64)
    cell = np.asarray(cell, dtype=np.float64)

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), found {positions.shape}")

    if positions.shape[0] == 0:
        raise ValueError("positions must contain at least one atom")

    if cell.shape != (3, 3):
        raise ValueError(f"cell must have shape (3, 3), found {cell.shape}")

    if len(symbols) != positions.shape[0]:
        raise ValueError("The number of symbols must match the number of positions")

    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance must be finite and strictly positive")

    scaled_positions = get_scaled_positions(positions, cell)

    # Map chemical species to integer identifiers required by spglib.
    symbol_to_number = {
        symbol: index for index, symbol in enumerate(dict.fromkeys(symbols), start=1)
    }

    numbers = np.array(
        [symbol_to_number[symbol] for symbol in symbols],
        dtype=np.int32,
    )

    spglib_cell = cast(
        "SpgCell",
        (cell, scaled_positions, numbers),
    )

    logger.info(
        "Searching for primitive cell from %d atoms with tolerance %.3e (idealize=%s)",
        len(numbers),
        tolerance,
        idealize,
    )

    try:
        primitive = standardize_cell(
            spglib_cell,
            to_primitive=True,
            no_idealize=not idealize,
            symprec=tolerance,
        )
    except _SpglibError as error:
        raise ValueError("spglib could not determine a primitive cell") from error

    if primitive is None:
        raise ValueError("spglib could not determine a primitive cell")

    primitive_cell, primitive_scaled_positions, primitive_numbers = primitive

    # Recover the original chemical symbols.
    number_to_symbol = {number: symbol for symbol, number in symbol_to_number.items()}

    primitive_symbols = [number_to_symbol[int(number)] for number in primitive_numbers]

    primitive_cell = np.asarray(primitive_cell, dtype=np.float64)

    primitive_positions = (
        np.asarray(primitive_scaled_positions, dtype=np.float64) @ primitive_cell
    )

    starting_volume = abs(np.linalg.det(cell))
    primitive_volume = abs(np.linalg.det(primitive_cell))

    logger.debug(
        "Input cell volume: %.8f; primitive cell volume: %.8f",
        starting_volume,
        primitive_volume,
    )

    logger.info(
        "Primitive cell found: %d -> %d atoms, volume reduction factor: %.6f",
        len(numbers),
        len(primitive_numbers),
        starting_volume / primitive_volume,
    )

    if len(primitive_numbers) == len(numbers):
        logger.info(
            "No cell reduction was performed. "
            "The input may already be primitive, or its translational "
            "symmetry may not be detected within tolerance %.3e.",
            tolerance,
        )

    return primitive_positions, primitive_cell, primitive_symbols


def _integer_determinant(matrix: NDArray[np.int64]) -> int:
    """Compute the exact determinant of a 3x3 integer matrix."""
    a, b, c = matrix.tolist()

    return (
        a[0] * (b[1] * c[2] - b[2] * c[1])
        - a[1] * (b[0] * c[2] - b[2] * c[0])
        + a[2] * (b[0] * c[1] - b[1] * c[0])
    )


def _get_supercell_transform_matrix(
    supercell: NDArray[np.float64],
    primitive_cell: NDArray[np.float64],
    tolerance: float = 1e-6,
) -> NDArray[np.int64]:
    """
    Determine the integer transformation matrix relating a primitive
    cell to a supercell.

    Lattice vectors are stored as rows, according to

    ``supercell = transformation @ primitive_cell``.

    Parameters
    ----------
    supercell : numpy.ndarray
        Supercell matrix with shape ``(3, 3)``.
    primitive_cell : numpy.ndarray
        Primitive-cell matrix with shape ``(3, 3)``.
    tolerance : float, optional
        Absolute tolerance used to verify that the transformation
        matrix is integer-valued. The default is ``1e-6``.

    Returns
    -------
    numpy.ndarray
        Non-singular integer supercell transformation matrix with
        shape ``(3, 3)`` and dtype ``numpy.int64``.

    Raises
    ------
    ValueError
        If either cell has an invalid shape, the input contains
        non-finite values, the tolerance is invalid, or the supercell
        is not related to the primitive cell by a non-singular
        integer transformation.
    numpy.linalg.LinAlgError
        If the primitive cell is singular.
    OverflowError
        If the transformation matrix cannot be represented using
        ``numpy.int64``.

    Notes
    -----
    The absolute determinant of the transformation matrix corresponds
    to the ratio between the supercell and primitive-cell volumes.
    The determinant is computed exactly using Python integers to avoid
    floating-point rounding errors and fixed-width integer overflow.
    """
    supercell = np.asarray(supercell, dtype=np.float64)
    primitive_cell = np.asarray(primitive_cell, dtype=np.float64)

    if supercell.shape != (3, 3):
        raise ValueError(f"supercell must have shape (3, 3), found {supercell.shape}")

    if primitive_cell.shape != (3, 3):
        raise ValueError(
            f"primitive_cell must have shape (3, 3), found {primitive_cell.shape}"
        )

    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative")

    transformation = get_scaled_positions(supercell, primitive_cell)

    if not np.all(np.isfinite(transformation)):
        raise ValueError("The transformation matrix contains non-finite values")

    rounded = np.rint(transformation)

    if not np.allclose(
        transformation,
        rounded,
        rtol=0.0,
        atol=tolerance,
    ):
        raise ValueError(
            "The simulation cell is not an integer supercell of the primitive cell"
        )

    if np.any(rounded < -(2**63)) or np.any(rounded >= 2**63):
        raise OverflowError("The transformation matrix exceeds the int64 range")

    integer_transformation = np.asarray(rounded, dtype=np.int64)

    if _integer_determinant(integer_transformation) == 0:
        raise ValueError("The supercell transformation matrix is singular")

    return integer_transformation


def _generate_qpoints(
    supercell: NDArray[np.int32],
) -> NDArray[np.float64]:
    """
    Generate q-points commensurate with an integer supercell supercell.

    For lattice vectors stored by row, the commensurate reduced q-points
    satisfy

    ``supercell_supercell.T @ q = integer_vector``.

    The number of distinct q-points is equal to

    ``abs(det(supercell_supercell))``.

    Parameters
    ----------
    supercell_supercell : numpy.ndarray
        Integer supercell supercell with shape ``(3, 3)``.
    centered : bool, optional
        If True, return reduced q-point coordinates in ``[-0.5, 0.5)``.
        Otherwise, return them in ``[0, 1)``. The default is True.
    decimals : int, optional
        Number of decimal places used when identifying equivalent q-points.
        The default is 12.

    Returns
    -------
    numpy.ndarray
        Commensurate reduced q-point coordinates with shape
        ``(n_qpoints, 3)``, where
        ``n_qpoints = abs(det(supercell_supercell))``.

    Raises
    ------
    ValueError
        If the supercell has an invalid shape, is not integer-valued, is
        singular, or the expected number of q-points cannot be generated.
    """

    if supercell.shape != (3, 3):
        raise ValueError(
            f"supercell_supercell must have shape (3, 3), found {supercell.shape}"
        )

    rounded = np.rint(supercell)

    if not np.allclose(supercell, rounded, rtol=0.0, atol=0.0):
        raise ValueError("supercell_supercell must contain integer values")

    supercell = np.asarray(rounded, dtype=np.int32)

    determinant = round(np.linalg.det(supercell))
    nqpoints = abs(determinant)

    if nqpoints == 0:
        raise ValueError("supercell_supercell is singular")

    generators = np.linalg.inv(supercell.T)

    zero = np.zeros(3, dtype=np.float64)
    zero_key: tuple[float, float, float] = (
        float(zero[0]),
        float(zero[1]),
        float(zero[2]),
    )

    qpoints_by_key: dict[
        tuple[float, float, float],
        NDArray[np.float64],
    ] = {zero_key: zero}

    pending = deque([zero])

    while pending:
        qpoint = pending.popleft()

        for generator in generators.T:
            candidate = (qpoint + generator) % 1.0
            candidate = np.round(candidate, decimals=10)
            candidate %= 1.0

            key: tuple[float, float, float] = (
                float(candidate[0]),
                float(candidate[1]),
                float(candidate[2]),
            )
            if key not in qpoints_by_key:
                qpoints_by_key[key] = candidate
                pending.append(candidate)

    if len(qpoints_by_key) != nqpoints:
        raise ValueError(
            "Failed to generate the expected number of q-points: "
            f"found {len(qpoints_by_key)}, expected {nqpoints}"
        )

    qpoints = np.asarray(
        list(qpoints_by_key.values()),
        dtype=np.float64,
    )
    qpoints_centered = (qpoints + 0.5) % 1.0 - 0.5
    qpoints_centered = np.round(qpoints_centered, decimals=10)

    order = np.lexsort(
        (
            qpoints_centered[:, 2],
            qpoints_centered[:, 1],
            qpoints_centered[:, 0],
        )
    )

    return np.ascontiguousarray(
        qpoints_centered[order],
        dtype=np.float64,
    )


def map_atoms_to_primitive(
    atoms: Atoms,
    primitive_cell: NDArray[np.float64] | None = None,
    basis: NDArray[np.float64] | None = None,
    tolerance: float = 1e-3,
) -> tuple[
    tuple[NDArray[np.int32], NDArray[np.int32]],
    NDArray[np.float64],
]:
    """
    Map atoms to primitive-cell translations and basis sites.

    Each Cartesian atomic position is represented as

    ``position = (cell_index + basis[basis_index]) @ primitive_cell``

    within the specified tolerance. The primitive cell and its basis may be
    supplied explicitly. If both are omitted, they are determined from the
    input structure using spglib.

    Parameters
    ----------
    atoms : Atoms
        Atomistic configuration containing Cartesian positions.
    primitive_cell : numpy.ndarray or None, optional
        Primitive-cell matrix with shape ``(3, 3)``. Cell vectors are stored
        by row. It must be provided together with ``basis``. If omitted, the
        primitive cell is determined automatically using spglib.
    basis : numpy.ndarray or None, optional
        Basis-site positions in scaled coordinates relative to
        ``primitive_cell``, with shape ``(n_basis, 3)``. It must be provided
        together with ``primitive_cell``.
    tolerance : float, optional
        Maximum allowed Cartesian mapping residual, in the same length units
        as the atomic positions and cell vectors. It is also used as the
        spglib symmetry tolerance when the primitive structure is determined
        automatically. The default is ``1e-3``.

    Returns
    -------
    mapping : tuple of numpy.ndarray
        Tuple containing:

        - ``cell_indices`` with shape ``(n_atoms, 3)``, giving the integer
          primitive-cell translation associated with each atom;
        - ``basis_indices`` with shape ``(n_atoms,)``, giving the corresponding
          primitive basis-site index.
    residuals : numpy.ndarray
        Cartesian mapping residual for each atom, with shape ``(n_atoms,)``.

    Raises
    ------
    ValueError
        If atomic positions are absent, only one of ``primitive_cell`` and
        ``basis`` is supplied, the supplied arrays have invalid shapes, the
        atom count is incompatible with the number of basis sites, the mapping
        residual exceeds ``tolerance``, or the basis-site populations are
        inconsistent.
    ImportError
        If the primitive structure must be determined automatically but
        spglib is not installed.
    """
    positions = atoms.positions

    if positions is None:
        raise ValueError("Atoms object contains no positions")

    if (primitive_cell is None) != (basis is None):
        raise ValueError("primitive_cell and basis must be provided together")

    if primitive_cell is None and basis is None:
        logger.info(
            "Primitive cell and basis not provided; determining them with spglib"
        )

        primitive_atoms = find_primitive_cell(
            atoms,
            tolerance=tolerance,
        )

        primitive_positions = primitive_atoms.positions
        primitive_cell = primitive_atoms.cell
        basis = get_scaled_positions(primitive_positions, primitive_cell)
    else:
        logger.info("Using user-provided primitive cell and basis")

    assert primitive_cell is not None
    assert basis is not None

    positions = np.asarray(positions, dtype=np.float64)
    primitive_cell = np.asarray(primitive_cell, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)

    if primitive_cell.shape != (3, 3):
        raise ValueError(
            f"primitive_cell must have shape (3, 3), found {primitive_cell.shape}"
        )

    if basis.ndim != 2 or basis.shape[1] != 3:
        raise ValueError(f"basis must have shape (n_basis, 3), found {basis.shape}")

    natoms = len(positions)
    nbasis = len(basis)

    if nbasis == 0:
        raise ValueError("basis must contain at least one site")

    if natoms % nbasis != 0:
        raise ValueError(f"{natoms} atoms are not divisible by {nbasis} basis sites")

    scaled_positions = get_scaled_positions(
        positions,
        primitive_cell,
    )

    cell_indices = np.empty((natoms, 3), dtype=np.int32)
    basis_indices = np.empty(natoms, dtype=np.int32)
    residuals = np.empty(natoms, dtype=np.float64)

    for atom_index, scaled_position in enumerate(scaled_positions):
        deltas = scaled_position - basis
        candidate_cells = np.rint(deltas).astype(np.int32)

        fractional_residuals = deltas - candidate_cells
        cartesian_residuals = fractional_residuals @ primitive_cell
        candidate_residuals = np.linalg.norm(
            cartesian_residuals,
            axis=1,
        )

        basis_index = int(np.argmin(candidate_residuals))

        cell_indices[atom_index] = candidate_cells[basis_index]
        basis_indices[atom_index] = basis_index
        residuals[atom_index] = candidate_residuals[basis_index]

    maximum_residual = float(residuals.max())

    if maximum_residual > tolerance:
        raise ValueError(
            "Unreliable primitive mapping: "
            f"maximum residual = {maximum_residual:.6e} "
            f"> {tolerance:.6e}"
        )

    ncells = natoms // nbasis
    counts = np.bincount(
        basis_indices,
        minlength=nbasis,
    )
    expected = np.full(
        nbasis,
        ncells,
        dtype=np.int32,
    )

    if not np.array_equal(counts, expected):
        raise ValueError(
            f"Unexpected basis-site populations: {counts}; expected {expected}"
        )

    logger.info(
        f"Mapped {natoms} atoms onto {nbasis} basis sites "
        f"across {ncells} primitive cells; "
        f"maximum residual {maximum_residual:.3e}"
    )

    return (cell_indices, basis_indices), residuals
