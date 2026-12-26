from __future__ import annotations

from logging import getLogger
from pathlib import Path

import numpy as np

from ..core.constants import mass_from_symbol
from ..core.structures import Atoms

logger = getLogger(__name__)


def parse_poscar(filename: str | Path) -> Atoms:
    """
    Parse a POSCAR file.

    POSCAR quantities are interpreted using the following units:
        - cell vectors: angstrom
        - Cartesian positions: angstrom
        - masses: atomic mass units

    Direct coordinates are interpreted as fractional coordinates and are
    converted to Cartesian coordinates using the POSCAR cell. This reader
    requires a coordinate mode starting with ``D`` (Direct) or ``C``/``K``
    (Cartesian), case-insensitively. Unlike VASP, it does not interpret other
    mode names as Direct. If the optional Selective dynamics line is present,
    the position flags are ignored and a warning is logged.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the POSCAR file.

    Returns
    -------
    Atoms
        Atoms object representing the POSCAR configuration.

    Raises
    ------
    ValueError
        If a species count is negative, the coordinate type is invalid,
        or a position row is missing or incomplete.
    """
    filepath = Path(filename)

    with filepath.open("r") as file:
        header = file.readline().strip()
        cell_scaling_factor = float(file.readline().strip())
        if cell_scaling_factor <= 0.0:
            raise NotImplementedError(
                "Only positive POSCAR scaling factors are currently supported."
            )

        cell = (
            np.asarray(
                [list(map(float, file.readline().split())) for _ in range(3)],
                dtype=np.float64,
            )
            * cell_scaling_factor
        )

        species = file.readline().split()
        atoms_per_species = list(map(int, file.readline().split()))
        if any(count < 0 for count in atoms_per_species):
            raise ValueError("POSCAR species counts must be non-negative.")
        n_atoms = int(sum(atoms_per_species))

        coords_type = file.readline().strip().lower()
        has_selective_dynamics = coords_type.startswith("s")
        if has_selective_dynamics:
            coords_type = file.readline().strip().lower()

        if not coords_type.startswith(("d", "c", "k")):
            raise ValueError(f"{coords_type!r} is not a valid POSCAR coordinate format.")

        position_rows: list[list[float]] = []
        for ion_index in range(1, n_atoms + 1):
            line = file.readline()
            if not line:
                raise ValueError(f"Missing POSCAR position row for ion {ion_index}.")
            fields = line.split()
            if len(fields) < 3:
                raise ValueError(
                    f"POSCAR position row for ion {ion_index} must contain at least three coordinates."
                )
            position_rows.append(list(map(float, fields[:3])))
        raw_positions = np.asarray(position_rows, dtype=np.float64)

    symbols: list[str] = []

    for symbol, count in zip(species, atoms_per_species, strict=True):
        symbols.extend([symbol] * count)

    masses = np.asarray(
        [mass_from_symbol(symbol) for symbol in symbols],
        dtype=np.float64,
    )

    if coords_type.startswith("d"):
        positions = raw_positions @ cell
    else:
        positions = raw_positions * cell_scaling_factor

    atoms = Atoms(
        symbols=symbols,
        cell=cell,
        positions=positions,
        masses=masses,
        info={"header": header},
    )
    if has_selective_dynamics:
        logger.warning("Selective dynamics flags are ignored.")
    logger.info(f"Succesfully loaded atomic configuration from {filepath}")
    return atoms
