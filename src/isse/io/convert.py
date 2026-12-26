from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from logging import getLogger
from pathlib import Path

import numpy as np

from ..core.structures import Atoms, Trajectory
from ..helpers.geometry import wrap_positions
from .dispatcher import (
    SUPPORTED_FORMATS as SUPPORTED_FORMATS,
    _normalize_format,
    _require_lammps_units,
    read as read,
    read_file as read_file,
    write as write,
    write_file as write_file,
)
from .write_vasp import _poscar_species_groups

logger = getLogger(__name__)


# -----------------------------------------------------------------------------
# Public conversion API
# -----------------------------------------------------------------------------


def convert(
    infile: str | Path,
    outfile: str | Path,
    infile_type: str,
    outfile_type: str,
    *,
    input_units: str | None = None,
    output_units: str | None = None,
    symbols: Sequence[str] | None = None,
    replicate: tuple[int, int, int] | None = None,
    fractional: bool = False,
    frame: int | None = None,
) -> Atoms | Trajectory:
    """
    Convert an atomistic file using only ISSE data structures and I/O modules.

    Supported input formats are those currently parsed by ISSE:
    ``poscar``/``vasp``, ``lammps-data``, ``lammps-dump``/``lammpstrj`` and
    ``extxyz``. Supported output formats are the same family.

    Parameters
    ----------
    infile : str or pathlib.Path
        Input path.
    outfile : str or pathlib.Path
        Output path.
    infile_type : str
        Explicit input format name.
    outfile_type : str
        Explicit output format name.
    input_units : {"metal", "real"} or None, optional
        LAMMPS input unit style. Required for LAMMPS dump input and used as
        fallback for LAMMPS data input.
    output_units : {"metal", "real"} or None, optional
        LAMMPS output unit style. Required when writing LAMMPS output formats.
    symbols : sequence of str or None, optional
        Chemical symbols in LAMMPS atom-type order when required by I/O modules.
    replicate : tuple of int or None, optional
        Optional ``(nx, ny, nz)`` supercell replication applied to every
        written frame. Replication preserves the input periodicity and wraps
        positions only along periodic lattice directions before writing.
        Per-atom entries in ``Atoms.arrays`` must be NumPy arrays with one
        row per atom; they are repeated in position order, except ``id``,
        which is regenerated. Global metadata in ``Atoms.info`` is copied
        shallowly without transforming its values.
    fractional : bool, optional
        Write fractional/scaled coordinates when supported. For POSCAR this
        writes Direct coordinates; for LAMMPS dump this writes ``xs ys zs``.
        LAMMPS data files are always written with Cartesian coordinates.
    frame : int or None, optional
        Select one frame from a trajectory input. Required when writing a
        single-configuration output from a trajectory with more than one frame.

    Returns
    -------
    Atoms or Trajectory
        The parsed input object before writing. Trajectory frames are still
        loaded lazily.
    """
    infile_type = _normalize_format(infile_type)
    outfile_type = _normalize_format(outfile_type)

    parsed = read_file(
        infile,
        infile_type,
        units=input_units,
        symbols=symbols,
    )

    atoms_or_trajectory = _select_data(parsed, frame=frame)
    if replicate is not None:
        atoms_or_trajectory = _replicate_data(atoms_or_trajectory, replicate)

    write_file(
        outfile,
        atoms_or_trajectory,
        outfile_type,
        units=output_units,
        fractional=fractional,
    )

    return parsed


# -----------------------------------------------------------------------------
# Equivalence checks
# -----------------------------------------------------------------------------


def run_equivalence_tests(
    original: Atoms | Trajectory,
    output_path: str | Path,
    output_type: str,
    *,
    output_units: str | None = None,
    symbols: Sequence[str] | None = None,
    frame: int | None = None,
    replicate: tuple[int, int, int] | None = None,
) -> bool:
    """
    Run lightweight dependency-free checks on a converted file.

    Passed checks are logged at INFO and failed checks at WARNING.

    Positions must match in the order expected after reading the converted
    file: POSCAR groups atoms by species, and LAMMPS dumps are read in atom-ID
    order. Other formats are checked in the original row order. Fractional
    position differences must be at most ``1e-7`` in absolute value along each
    lattice direction. Differences are taken modulo integer shifts along
    periodic directions of the reference; if its ``pbc`` is ``None``, all
    directions are considered periodic.

    Parameters
    ----------
    original : Atoms or Trajectory
        Original data before conversion.
    output_path : str or pathlib.Path
        Path of the converted file.
    output_type : str
        Format name of the converted file.
    output_units : {"metal", "real"} or None, optional
        LAMMPS unit style used for reading converted LAMMPS output. Required
        when checking LAMMPS output formats.
    symbols : sequence of str or None, optional
        Chemical symbols in LAMMPS atom-type order when required to read the
        converted file.
    frame : int or None, optional
        Frame selected from the original trajectory during conversion.
    replicate : tuple of int or None, optional
        Replication applied during conversion.

    Returns
    -------
    bool
        ``True`` if all mandatory checks pass, otherwise ``False``.
    """
    output_type = _normalize_format(output_type)

    original_frames = list(_iter_atoms(_select_data(original, frame=frame)))
    if replicate is not None:
        original_frames = [_replicate_atoms(atoms, replicate) for atoms in original_frames]

    read_symbols = symbols
    if read_symbols is None and output_type == "lammps-data" and original_frames:
        _, read_symbols = _type_ids_from_symbols(original_frames[0].symbols)

    if output_type in ("lammps-data", "lammps-dump", "lammpstrj"):
        output_units = _require_lammps_units(output_units)

    converted = read_file(output_path, output_type, units=output_units, symbols=read_symbols)
    converted_frames = list(_iter_atoms(converted))

    ok = True
    if len(original_frames) != len(converted_frames):
        logger.warning("[FAIL] frame count: %d != %d", len(original_frames), len(converted_frames))
        return False

    logger.info("[PASS] frame count: %d", len(converted_frames))

    for iframe, (ref, conv) in enumerate(zip(original_frames, converted_frames)):
        prefix = f"frame {iframe}: " if len(original_frames) > 1 else ""
        frame_ok = _check_atoms_equivalent(ref, conv, output_type=output_type, prefix=prefix)
        ok = ok and frame_ok

    return ok


def _check_atoms_equivalent(
    ref: Atoms, conv: Atoms, *, output_type: str, prefix: str = ""
) -> bool:
    if len(ref) != len(conv):
        logger.warning("[FAIL] %satom count: %d != %d", prefix, len(ref), len(conv))
        return False

    logger.info("[PASS] %satom count: %d", prefix, len(ref))
    ok = True

    if Counter(ref.symbols) == Counter(conv.symbols):
        logger.info("[PASS] %scomposition", prefix)
    else:
        logger.warning("[FAIL] %scomposition", prefix)
        ok = False

    if np.allclose(ref.cell, conv.cell, atol=1e-6):
        logger.info("[PASS] %scell", prefix)
    else:
        logger.warning("[FAIL] %scell", prefix)
        ok = False

    reference_positions = _scaled_positions(ref)
    if output_type in ("poscar", "vasp"):
        groups = _poscar_species_groups(ref.symbols)
        order = [index for indices in groups.values() for index in indices]
        reference_positions = reference_positions[order]
    elif output_type in ("lammps-dump", "lammpstrj") and "id" in ref.arrays:
        # The dump writer preserves supplied IDs; the reader sorts by them.
        ids = np.asarray(ref.arrays["id"], dtype=np.int64)
        reference_positions = reference_positions[np.argsort(ids, kind="stable")]

    delta = _scaled_positions(conv) - reference_positions
    periodic = np.ones(3, dtype=bool) if ref.pbc is None else np.asarray(ref.pbc, dtype=bool)
    delta[:, periodic] -= np.rint(delta[:, periodic])
    if np.allclose(delta, 0.0, atol=1e-7, rtol=0.0):
        logger.info("[PASS] %sfractional positions", prefix)
    else:
        logger.warning("[FAIL] %sfractional positions differ", prefix)
        ok = False

    return ok


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------


def derive_output(input_path: str | Path, outfile_type: str) -> str:
    """Derive an output path from an input path and an output format."""
    outfile_type = _normalize_format(outfile_type)
    suffixes = {
        "poscar": "POSCAR",
        "vasp": "POSCAR",
        "lammps-data": "lmp",
        "lammps-dump": "lammpstrj",
        "lammpstrj": "lammpstrj",
        "extxyz": "xyz",
    }
    path = Path(input_path)
    suffix = suffixes[outfile_type]
    if suffix == "POSCAR":
        return str(path.with_name(path.stem + ".POSCAR"))
    return str(path.with_suffix("." + suffix))


def _select_data(data: Atoms | Trajectory, *, frame: int | None) -> Atoms | Trajectory:
    if isinstance(data, Atoms):
        if frame is not None and frame != 0:
            raise IndexError("Single-configuration input only has frame 0.")
        return data

    if frame is not None:
        return data[frame]

    return data


def _iter_atoms(data: Atoms | Trajectory | list[Atoms]) -> tuple[Atoms, ...] | list[Atoms] | Trajectory:
    if isinstance(data, Atoms):
        return (data,)
    return data


def _replicate_data(
    data: Atoms | Trajectory,
    replicate: tuple[int, int, int],
) -> Atoms | list[Atoms]:
    if isinstance(data, Atoms):
        return _replicate_atoms(data, replicate)
    return [_replicate_atoms(atoms, replicate) for atoms in data]



def _scaled_positions(atoms: Atoms) -> np.ndarray:
    return np.linalg.solve(atoms.cell.T, atoms.positions.T).T


def _replicate_atoms(atoms: Atoms, replicate: tuple[int, int, int]) -> Atoms:
    if any(n < 1 for n in replicate):
        raise ValueError(f"Replication factors must be positive, found {replicate}.")

    nx, ny, nz = replicate
    shifts = np.array(
        [[ix, iy, iz] for ix in range(nx) for iy in range(ny) for iz in range(nz)],
        dtype=np.float64,
    )
    nrep = len(shifts)
    natoms = len(atoms)
    new_arrays = {}
    for name, values in atoms.arrays.items():
        if name == "id":
            continue
        if not isinstance(values, np.ndarray) or values.ndim == 0 or values.shape[0] != natoms:
            raise ValueError(
                f"Atoms.arrays[{name!r}] must be a NumPy array with first dimension {natoms}"
            )
        new_arrays[name] = np.tile(values, (nrep,) + (1,) * (values.ndim - 1))
    new_arrays["id"] = np.arange(1, natoms * nrep + 1, dtype=np.int64)

    new_cell = atoms.cell.copy()
    new_cell[0] *= nx
    new_cell[1] *= ny
    new_cell[2] *= nz

    new_positions = np.empty((natoms * nrep, 3), dtype=np.float64)
    new_unwrapped_positions = (
        np.empty((natoms * nrep, 3), dtype=np.float64)
        if atoms.unwrapped_positions is not None
        else None
    )
    for irep, shift in enumerate(shifts):
        start = irep * natoms
        stop = start + natoms
        cartesian_shift = shift @ atoms.cell
        new_positions[start:stop] = atoms.positions + cartesian_shift
        if new_unwrapped_positions is not None:
            assert atoms.unwrapped_positions is not None
            new_unwrapped_positions[start:stop] = atoms.unwrapped_positions + cartesian_shift

    pbc = None if atoms.pbc is None else list(atoms.pbc)
    return Atoms(
        symbols=atoms.symbols * nrep,
        cell=new_cell,
        positions=wrap_positions(new_positions, new_cell, pbc=pbc),
        pbc=pbc,
        unwrapped_positions=new_unwrapped_positions,
        velocities=_tile_optional_atoms_array(atoms.velocities, nrep),
        masses=_tile_optional_atoms_array(atoms.masses, nrep),
        forces=_tile_optional_atoms_array(atoms.forces, nrep),
        arrays=new_arrays,
        info=dict(atoms.info),
    )


def _tile_optional_atoms_array(array: np.ndarray | None, nrep: int) -> np.ndarray | None:
    if array is None:
        return None
    return np.tile(array, (nrep,) + (1,) * (array.ndim - 1))



def _type_ids_from_symbols(symbols: Sequence[str]) -> tuple[np.ndarray, list[str]]:
    type_symbols: list[str] = []
    type_ids = np.empty(len(symbols), dtype=np.int64)
    for index, symbol in enumerate(symbols):
        if symbol not in type_symbols:
            type_symbols.append(symbol)
        type_ids[index] = type_symbols.index(symbol) + 1
    return type_ids, type_symbols


