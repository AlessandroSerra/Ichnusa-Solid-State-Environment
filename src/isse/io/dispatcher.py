"""Dispatch file reads and writes to the selected atomistic format."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Literal

from ..core.structures import Atoms, Trajectory
from .read_extxyz import read_extxyz
from .read_lammps import parse_lammps
from .read_vasp import parse_poscar
from .write_extxyz import write_extxyz
from .write_lammps import write_lammps_data, write_lammps_dump
from .write_vasp import write_poscar

SUPPORTED_FORMATS = {
    "poscar": "single",
    "vasp": "single",
    "lammps-data": "single",
    "lammps-dump": "trajectory",
    "lammpstrj": "trajectory",
    "extxyz": "trajectory",
}
_IOFormat = Literal["extxyz", "lammps-dump", "lammps-data", "vasp"]


def read(
    filename: str | Path,
    *,
    format: _IOFormat,
    units: Literal["metal", "real"] | None = None,
    symbols: Sequence[str] | None = None,
) -> Atoms | Trajectory:
    """Read an atomic configuration or a lazy trajectory.

    Parameters
    ----------
    filename : str or pathlib.Path
        Input file path.
    format : {"extxyz", "lammps-dump", "lammps-data", "vasp"}
        File format. The native ExtXYZ reader supports the GPUMD-compatible
        subset. The VASP reader accepts POSCAR files.
    units : {"metal", "real"} or None, optional
        Required for LAMMPS dumps and used as a fallback for LAMMPS data files.
    symbols : sequence of str or None, optional
        Chemical symbols in LAMMPS atom-type order when required by the file.

    Returns
    -------
    Atoms or Trajectory
        An atomic configuration for LAMMPS data or VASP POSCAR, or a lazy
        trajectory for ExtXYZ or LAMMPS dump.

    Raises
    ------
    ValueError
        If the format is unsupported or required format options are missing.
    """
    return read_file(filename, file_type=format, units=units, symbols=symbols)


def read_file(
    filename: str | Path,
    file_type: str,
    *,
    units: str | None = None,
    symbols: Sequence[str] | None = None,
) -> Atoms | Trajectory:
    """
    Read a supported file.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path of the input file.
    file_type : str
        Input format name.
    units : {"metal", "real"} or None, optional
        LAMMPS unit style. Required for LAMMPS dump input and used as fallback
        for LAMMPS data input.
    symbols : sequence of str or None, optional
        Chemical symbols in LAMMPS atom-type order when required by the input
        format.

    Returns
    -------
    Atoms or Trajectory
        Parsed atomic configuration or lazy trajectory.
    """
    file_type = _normalize_format(file_type)

    if file_type in ("poscar", "vasp"):
        return parse_poscar(filename)

    if file_type == "lammps-data":
        return parse_lammps(filename, format="data", units=units, symbols=symbols)

    if file_type in ("lammps-dump", "lammpstrj"):
        return parse_lammps(filename, format="dump", units=units, symbols=symbols)

    if file_type == "extxyz":
        return read_extxyz(filename)

    raise ValueError(f"Unsupported input format {file_type!r}.")


def write(
    filename: str | Path,
    data: Atoms | Trajectory | list[Atoms],
    *,
    format: _IOFormat,
    units: Literal["metal", "real"] | None = None,
    fractional: bool = False,
) -> None:
    """Write an atomic configuration or trajectory.

    Parameters
    ----------
    filename : str or pathlib.Path
        Output file path.
    data : Atoms, Trajectory, or list of Atoms
        Frames to write. VASP and LAMMPS data accept exactly one frame.
    format : {"extxyz", "lammps-dump", "lammps-data", "vasp"}
        File format. ExtXYZ output uses the GPUMD-compatible subset.
    units : {"metal", "real"} or None, optional
        Required for LAMMPS output.
    fractional : bool, optional
        Write fractional coordinates for VASP or scaled coordinates for
        LAMMPS dumps. The default is ``False``. ExtXYZ and LAMMPS data
        reject ``True``.
    """
    write_file(filename, data, file_type=format, units=units, fractional=fractional)


def write_file(
    filename: str | Path,
    atoms_or_trajectory: Atoms | Trajectory | list[Atoms],
    file_type: str,
    *,
    units: str | None = None,
    fractional: bool = False,
) -> None:
    """
    Write an atomic configuration or trajectory to a supported format.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path of the output file.
    atoms_or_trajectory : Atoms, Trajectory, or list of Atoms
        Data to write. Single-frame formats require exactly one ``Atoms``
        object. Trajectory formats expect a ``Trajectory``; an in-memory list
        of ``Atoms`` is accepted for generated data such as replicated frames.
    file_type : str
        Output format name.
    units : {"metal", "real"} or None, optional
        LAMMPS unit style for LAMMPS outputs. Required when writing LAMMPS
        output formats.
    fractional : bool, optional
        Write fractional coordinates for VASP or scaled coordinates for
        LAMMPS dumps. The default is ``False``. ExtXYZ and LAMMPS data
        reject ``True``.

    Returns
    -------
    None
        The function writes the file and returns ``None``.
    """
    file_type = _normalize_format(file_type)

    if file_type in ("poscar", "vasp"):
        atoms = _single_atoms(atoms_or_trajectory, file_type)
        write_poscar(filename, atoms, direct=fractional)
        return

    if file_type == "lammps-data":
        atoms = _single_atoms(atoms_or_trajectory, file_type)
        if fractional:
            raise ValueError("fractional=True is not supported for lammps-data output.")
        write_lammps_data(filename, atoms, units=_require_lammps_units(units))
        return

    if file_type in ("lammps-dump", "lammpstrj"):
        write_lammps_dump(
            filename,
            atoms_or_trajectory,
            units=_require_lammps_units(units),
            fractional=fractional,
        )
        return

    if file_type == "extxyz":
        if fractional:
            raise ValueError("fractional=True is not supported for extxyz output.")
        write_extxyz(filename, atoms_or_trajectory)
        return

    raise ValueError(f"Unsupported output format {file_type!r}.")


def _require_lammps_units(units: str | None) -> str:
    if units not in ("metal", "real"):
        raise ValueError(
            "LAMMPS units must be specified explicitly as either 'metal' or 'real'."
        )
    return units


def _normalize_format(file_type: str) -> str:
    aliases = {
        "data": "lammps-data",
        "lammps_data": "lammps-data",
        "dump": "lammps-dump",
        "lammps_dump": "lammps-dump",
        "xyz": "extxyz",
        "gpumd": "extxyz",
        "gpumd-dump": "extxyz",
    }
    normalized = aliases.get(file_type.lower(), file_type.lower())
    if normalized not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format {file_type!r}. Supported formats: "
            + ", ".join(sorted(SUPPORTED_FORMATS))
        )
    return normalized


def _single_atoms(
    data: Atoms | Trajectory | list[Atoms],
    file_type: str,
) -> Atoms:
    if isinstance(data, Atoms):
        return data

    if len(data) != 1:
        raise ValueError(
            f"Output format {file_type!r} supports only one frame. "
            "Select a single frame before writing."
        )
    return data[0]
