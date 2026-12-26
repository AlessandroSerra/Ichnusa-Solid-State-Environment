"""Symmetry and crystallographic operations for periodic systems."""

from __future__ import annotations

import logging
from collections import deque, Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray
from spglib import standardize_cell

from .._cpp import mic_displacements
from .geometry import _prepare_mic_cell, get_scaled_positions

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
        dtype=np.int64,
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
    supercell: NDArray[np.int64],
    centered: bool = True,
) -> NDArray[np.float64]:
    """
    Generate q-points commensurate with an integer supercell transform matrix.

    For row-stored lattice vectors satisfying ``cell = supercell @ primitive_cell``,
    the commensurate reduced q-points satisfy

    ``supercell @ q = integer_vector``.

    The number of distinct q-points equals ``abs(det(supercell))``.

    Parameters
    ----------
    supercell : numpy.ndarray
        Supercell transformation matrix with shape ``(3, 3)`` and dtype
        ``numpy.int64``.
    centered : bool, optional
        If True, return reduced q-point coordinates in ``[-0.5, 0.5)``.
        Otherwise, return them in ``[0, 1)``. The default is True.

    Returns
    -------
    numpy.ndarray
        Commensurate reduced q-point coordinates with shape
        ``(n_qpoints, 3)``, where ``n_qpoints = abs(det(supercell))``.

    Raises
    ------
    TypeError
        If ``supercell`` does not have dtype ``numpy.int64``.
    ValueError
        If ``supercell`` has an invalid shape, is singular, or the expected
        number of q-points cannot be generated.
    """

    if supercell.shape != (3, 3):
        raise ValueError(f"supercell must have shape (3, 3), found {supercell.shape}")
    if supercell.dtype != np.int64:
        raise TypeError("supercell must have dtype int64")

    a, b, c = supercell.tolist()
    # Columns of adjugate(S) satisfy S @ col = det(S) * e_i.
    g0 = (
        b[1] * c[2] - b[2] * c[1],
        b[2] * c[0] - b[0] * c[2],
        b[0] * c[1] - b[1] * c[0],
    )
    g1 = (
        c[1] * a[2] - c[2] * a[1],
        c[2] * a[0] - c[0] * a[2],
        c[0] * a[1] - c[1] * a[0],
    )
    g2 = (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )

    determinant = a[0] * g0[0] + a[1] * g0[1] + a[2] * g0[2]
    nqpoints = abs(determinant)
    if nqpoints == 0:
        raise ValueError("supercell is singular")

    generators = tuple(
        (g[0] % nqpoints, g[1] % nqpoints, g[2] % nqpoints) for g in (g0, g1, g2)
    )

    zero = (0, 0, 0)
    visited: set[tuple[int, int, int]] = {zero}
    pending: deque[tuple[int, int, int]] = deque([zero])

    while pending:
        q0, q1, q2 = pending.popleft()
        for d0, d1, d2 in generators:
            cand = (
                (q0 + d0) % nqpoints,
                (q1 + d1) % nqpoints,
                (q2 + d2) % nqpoints,
            )
            if cand not in visited:
                visited.add(cand)
                pending.append(cand)

    if len(visited) != nqpoints:
        raise ValueError(
            "Failed to generate the expected number of q-points: "
            f"found {len(visited)}, expected {nqpoints}"
        )

    if centered:
        # Exact integer mapping from [0, N) to [-N/2, N/2) -> [-0.5, 0.5).
        integer_qpoints = [
            tuple(m - nqpoints if 2 * m >= nqpoints else m for m in pt)
            for pt in visited
        ]
    else:
        integer_qpoints = list(visited)

    integer_qpoints.sort()

    qpoints = np.array(
        [
            [m0 / nqpoints, m1 / nqpoints, m2 / nqpoints]
            for m0, m1, m2 in integer_qpoints
        ],
        dtype=np.float64,
    )

    return np.ascontiguousarray(qpoints, dtype=np.float64)


def map_atoms_to_primitive(
    positions: NDArray[np.float64],
    cell: NDArray[np.float64],
    primitive_cell: NDArray[np.float64],
    basis: NDArray[np.float64],
    symbols: Sequence[str],
    basis_symbols: Sequence[str],
    tolerance: float = 1e-3,
) -> tuple[
    tuple[NDArray[np.int64], NDArray[np.int64]],
    NDArray[np.float64],
]:
    """
    Map atoms to primitive-cell translations and basis sites of matching species.

    An assigned site has Cartesian position

    ``(cell_index + basis[basis_index]) @ primitive_cell``.

    Its distance from the input position must be within ``tolerance``, and its
    chemical symbol must match ``basis_symbols[basis_index]``. Each site is
    assigned once modulo the supercell translations.

    Parameters
    ----------
    positions : numpy.ndarray
        Cartesian positions of the system, with shape ``(n_atoms, 3)``.
    cell : numpy.ndarray
        Simulation supercell, with shape ``(3, 3)`` and vectors stored by row.
    primitive_cell : numpy.ndarray
        Primitive-cell matrix with shape ``(3, 3)``. Cell vectors are stored
        by row.
    basis : numpy.ndarray
        Basis-site positions in scaled coordinates relative to
        ``primitive_cell``, with shape ``(n_basis, 3)``.
    symbols : sequence of str
        Chemical symbols in position order.
    basis_symbols : sequence of str
        Expected chemical symbol for each site in ``basis``.
    tolerance : float, optional
        Maximum allowed Cartesian mapping residual, in the same length units
        as the atomic positions and cell vectors. It must be smaller than half
        the length of the shortest nonzero primitive lattice translation.

    Returns
    -------
    mapping : tuple of numpy.ndarray
        Tuple containing:

        - ``cell_indices`` with shape ``(n_atoms, 3)``, giving the integer
          primitive-cell translation associated with each atom;
        - ``basis_indices`` with shape ``(n_atoms,)``, giving the corresponding
          primitive basis-site index.
    residuals : numpy.ndarray
        Norm of the Cartesian mapping residual for each atom, with shape
        ``(n_atoms,)``.

    Raises
    ------
    TypeError
        If ``symbols`` or ``basis_symbols`` is passed as a bare string/bytes.
    ValueError
        If the input is invalid, the stoichiometry does not match, an atom has
        zero or multiple matching-species sites within ``tolerance``, a
        translation cannot be recovered as an integer, or more than one atom
        maps to the same periodic site.
    OverflowError
        If a primitive-cell translation exceeds the int64 range.
    """

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError(f"positions must have shape (N, 3), found {positions.shape}")
    if primitive_cell.shape != (3, 3):
        raise ValueError(
            f"primitive_cell must have shape (3, 3), found {primitive_cell.shape}"
        )
    if basis.ndim != 2 or basis.shape[1] != 3:
        raise ValueError(f"basis must have shape (n_basis, 3), found {basis.shape}")
    if not np.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Mapping tolerance must be finite and non-negative")
    if isinstance(symbols, (str, bytes)) or isinstance(basis_symbols, (str, bytes)):
        raise TypeError("symbols and basis_symbols must be sequences of str, not str")

    natoms = len(positions)
    nbasis = len(basis)

    if nbasis == 0:
        raise ValueError("basis must contain at least one site")
    if len(symbols) != natoms:
        raise ValueError("symbols must contain one entry per position")
    if len(basis_symbols) != nbasis:
        raise ValueError("basis_symbols must contain one entry per basis site")
    if not np.isfinite(positions).all() or not np.isfinite(basis).all():
        raise ValueError("positions and basis must contain only finite values")

    transform = _get_supercell_transform_matrix(cell, primitive_cell)
    n_cells = abs(_integer_determinant(transform))
    if n_cells == 0:
        raise ValueError("Supercell transform matrix is singular")
    if natoms != n_cells * nbasis:
        raise ValueError(
            "Atom count is inconsistent with the primitive basis and supercell"
        )

    expected_counts = {
        symbol: count * n_cells for symbol, count in Counter(basis_symbols).items()
    }
    actual_counts = Counter(symbols)
    if actual_counts != expected_counts:
        raise ValueError(
            "Chemical composition is inconsistent with the primitive basis "
            f"and supercell: expected {dict(expected_counts)}, "
            f"found {dict(actual_counts)}"
        )

    reduced, reduced_inv, is_orthorhombic = _prepare_mic_cell(primitive_cell)
    if tolerance >= 0.5 * np.min(np.linalg.norm(reduced, axis=1)):
        raise ValueError(
            "Mapping tolerance must be smaller than half the shortest "
            "primitive lattice translation"
        )
    basis_cart = basis @ primitive_cell
    primitive_inv = np.linalg.inv(primitive_cell)

    grouped_basis: dict[str, list[int]] = {}
    for basis_idx, sym in enumerate(basis_symbols):
        grouped_basis.setdefault(sym, []).append(basis_idx)
    basis_indices_by_symbol = {
        sym: np.asarray(indices, dtype=np.int64)
        for sym, indices in grouped_basis.items()
    }
    basis_cart_by_symbol = {
        sym: basis_cart[indices] for sym, indices in basis_indices_by_symbol.items()
    }

    # Multiplication by the adjugate modulo |det(S)| identifies each
    # translation's class modulo the rows of the supercell transform S.
    a, b, c = transform.astype(object)
    adjugate = np.column_stack((np.cross(b, c), np.cross(c, a), np.cross(a, b)))
    occupied: set[tuple[int, tuple[int, ...]]] = set()

    cell_indices = np.empty((natoms, 3), dtype=np.int64)
    basis_indices = np.empty(natoms, dtype=np.int64)
    residuals = np.empty(natoms, dtype=np.float64)

    for atom_index, (position, symbol) in enumerate(zip(positions, symbols)):
        candidate_indices = basis_indices_by_symbol[symbol]
        candidate_cart = basis_cart_by_symbol[symbol]

        deltas = np.require(
            position - candidate_cart, dtype=np.float64, requirements=("C", "A")
        )
        images = mic_displacements(
            deltas, reduced, reduced_inv, is_orthorhombic=is_orthorhombic
        )
        distances = np.linalg.norm(images, axis=1)
        matches = np.flatnonzero(distances <= tolerance)
        if matches.size != 1:
            if matches.size == 0:
                all_deltas = np.require(
                    position - basis_cart, dtype=np.float64, requirements=("C", "A")
                )
                all_images = mic_displacements(
                    all_deltas, reduced, reduced_inv, is_orthorhombic=is_orthorhombic
                )
                all_distances = np.linalg.norm(all_images, axis=1)
                wrong_species = np.flatnonzero(all_distances <= tolerance)
                if wrong_species.size > 0:
                    found = sorted({basis_symbols[int(i)] for i in wrong_species})
                    raise ValueError(
                        f"Atom {atom_index} ({symbol}) has no '{symbol}' primitive "
                        f"site within tolerance {tolerance:.6e}, but matches "
                        f"site(s) of species {found}"
                    )
            raise ValueError(
                f"Atom {atom_index} ({symbol}) has {matches.size} '{symbol}' "
                f"primitive sites within tolerance {tolerance:.6e}"
            )

        local_index = int(matches[0])
        basis_index = int(candidate_indices[local_index])

        # Recover the periodic translation in the original primitive basis.
        fractional = (deltas[local_index] - images[local_index]) @ primitive_inv
        rounded = np.rint(fractional)
        if not np.allclose(fractional, rounded, rtol=0.0, atol=1e-6):
            raise ValueError(
                f"Atom {atom_index} ({symbol}): MIC translation is not integer-valued"
            )
        if np.any(rounded < -(2**63)) or np.any(rounded >= 2**63):
            raise OverflowError(
                f"Atom {atom_index} ({symbol}): MIC translation exceeds the int64 range"
            )
        translation = rounded.astype(np.int64)
        image_class = tuple((translation.astype(object) @ adjugate) % n_cells)
        key = (basis_index, image_class)
        if key in occupied:
            raise ValueError(
                f"Atom {atom_index} ({symbol}) maps to an already occupied periodic site"
            )
        occupied.add(key)

        cell_indices[atom_index] = translation
        basis_indices[atom_index] = basis_index
        residuals[atom_index] = distances[local_index]

    logger.info(
        f"Mapped {natoms} atoms onto {nbasis} basis sites "
        f"across {n_cells} primitive cells; "
        f"maximum residual {residuals.max():.3e}"
    )

    return (cell_indices, basis_indices), residuals
