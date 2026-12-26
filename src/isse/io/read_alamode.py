from __future__ import annotations

import re
from math import isfinite
from pathlib import Path

import numpy as np

from ..core.constants import BOHR_TO_ANGSTROM


def read_alamode_evec(
    filename: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Read phonon eigenvalues and eigenvectors from an ALAMODE ``.evec`` file.

    The number of q-points must be positive, and the number of modes must be
    a positive multiple of three. Section headers may have leading whitespace.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the ALAMODE eigenvector file.

    Returns
    -------
    primitive_cell : numpy.ndarray
        Primitive-cell lattice vectors with shape ``(3, 3)``, expressed in
        angstrom.
    qpoints : numpy.ndarray
        Fractional q-point coordinates with shape ``(nq, 3)``.
    eigenvalues : numpy.ndarray
        Phonon eigenvalues with shape ``(nq, nmodes)``, expressed in
        Rydberg atomic units.
    eigenvectors : numpy.ndarray
        Complex phonon eigenvectors with shape ``(nq, nmodes, n_atoms, 3)``.
        Every component must have two finite columns (real and imaginary).

    Raises
    ------
    ValueError
        If the header or a lattice or eigenvector block is incomplete, an
        eigenvector component or declared count is invalid, or the file contains
        an inconsistent number or ordering of q-points and modes.
    """

    with open(filename, encoding="utf-8") as handle:
        lines = handle.readlines()

    primitive_cell = None
    nmodes = None
    nq = None

    for i, line in enumerate(lines):
        if line.lstrip().startswith("# Lattice vectors"):
            lattice_lines = lines[i + 1 : i + 4]
            if len(lattice_lines) != 3:
                raise ValueError(f"Incomplete ALAMODE lattice block at line {i + 1}.")
            primitive_cell = (
                np.array(
                    [[float(value) for value in row.split()] for row in lattice_lines],
                    dtype=np.float64,
                )
                * BOHR_TO_ANGSTROM
            )
        elif "Number of phonon modes" in line:
            nmodes = int(line.split(":", maxsplit=1)[1])
        elif "Number of k points" in line:
            nq = int(line.split(":", maxsplit=1)[1])

    if primitive_cell is None or nmodes is None or nq is None:
        raise ValueError("Could not read the ALAMODE header.")
    if nmodes <= 0 or nmodes % 3 != 0:
        raise ValueError(f"Invalid number of phonon modes: {nmodes} (expected a positive multiple of 3).")
    if nq <= 0:
        raise ValueError(f"Invalid number of q-points: {nq} (expected a positive integer).")

    nat_primitive = nmodes // 3
    qpoints = np.empty((nq, 3), dtype=np.float64)
    eigenvalues = np.empty((nq, nmodes), dtype=np.float64)
    eigenvectors = np.empty((nq, nmodes, nat_primitive, 3), dtype=np.complex128)

    kpoint_re = re.compile(
        r"## kpoint\s+\d+\s*:\s*"
        r"([-+0-9.eE]+)\s+([-+0-9.eE]+)\s+([-+0-9.eE]+)"
    )
    mode_re = re.compile(r"### mode\s+\d+\s*:\s*([-+0-9.eE]+)")

    iq = -1
    imode = 0
    i = 0

    while i < len(lines):
        header = lines[i].lstrip()
        k_match = kpoint_re.match(header)
        if k_match:
            if iq >= 0 and imode != nmodes:
                raise ValueError("Incomplete mode block in ALAMODE file.")
            iq += 1
            imode = 0
            if iq >= nq:
                raise ValueError("More q-points found than declared in header.")
            qpoints[iq] = np.asarray(k_match.groups(), dtype=np.float64)
            i += 1
            continue

        mode_match = mode_re.match(header)
        if mode_match:
            if iq < 0 or imode >= nmodes:
                raise ValueError("Malformed mode ordering in ALAMODE file.")

            component_lines = lines[i + 1 : i + 1 + nmodes]
            if len(component_lines) != nmodes:
                raise ValueError(
                    f"Incomplete ALAMODE eigenvector block at q-point {iq + 1}, "
                    f"mode {imode + 1} (line {i + 1})."
                )
            eigenvalues[iq, imode] = float(mode_match.group(1))
            components = eigenvectors[iq, imode].reshape(-1)
            for index, row in enumerate(component_lines):
                line_number = i + index + 2
                components[index] = _parse_eigenvector_component(
                    row, line_number=line_number, qpoint=iq + 1, mode=imode + 1,
                )
            imode += 1
            i += nmodes + 1
            continue

        i += 1

    if imode != nmodes:
        raise ValueError("Incomplete mode block in ALAMODE file.")
    if iq + 1 != nq:
        raise ValueError(f"Read {iq + 1} q-points; expected {nq}.")

    return primitive_cell, qpoints, eigenvalues, eigenvectors


def _parse_eigenvector_component(row: str, *, line_number: int, qpoint: int, mode: int) -> complex:
    try:
        real, imaginary = map(float, row.split())
    except ValueError as exc:
        raise ValueError(
            f"ALAMODE q-point {qpoint}, mode {mode}, line {line_number}: "
            "expected two finite numbers for an eigenvector component."
        ) from exc
    if not (isfinite(real) and isfinite(imaginary)):
        raise ValueError(
            f"ALAMODE q-point {qpoint}, mode {mode}, line {line_number}: "
            "expected two finite numbers for an eigenvector component."
        )
    return complex(real, imaginary)
