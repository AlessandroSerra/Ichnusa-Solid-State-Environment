from __future__ import annotations

from functools import partial
from itertools import chain
from logging import getLogger
from pathlib import Path
from collections.abc import Iterator, Sequence
from typing import BinaryIO, TextIO

import numpy as np

from ..core.constants import (
    KCAL_MOL_TO_EV,
    PS_TO_FS,
    mass_from_symbol,
    symbol_from_mass,
)
from ..core.structures import Atoms, Trajectory

logger = getLogger(__name__)

DUMP_HEADER_NLINES = 9


def parse_lammps(
    filename: str | Path,
    *,
    format: str,
    symbols: Sequence[str] | None = None,
    units: str | None = None,
) -> Atoms | Trajectory:
    """
    Parse a LAMMPS file by explicitly selecting the file format.

    This is a convenience dispatcher around ``parse_lammps_dump`` and
    ``parse_lammps_data``. LAMMPS dump files are returned as lazy
    trajectories, while LAMMPS data files are returned as single
    ``Atoms`` objects.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the LAMMPS file.
    format : {"dump", "data"}
        LAMMPS file format to parse. Use ``"dump"`` for LAMMPS dump
        trajectories and ``"data"`` for LAMMPS data files.
    symbols : Sequence[str] or None, optional
        Chemical symbols in LAMMPS atom-type order. For example,
        ``["Si", "O"]`` maps type 1 to Si and type 2 to O. For dumps with
        a ``type`` column, this mapping takes precedence over mass inference.
    units : {"metal", "real"} or None, optional
        LAMMPS unit style. Required for ``format="dump"``. For
        ``format="data"``, explicit units take precedence over the first line
        of the file, which is used as a hint only if ``units`` is ``None``.

    Returns
    -------
    Atoms or Trajectory
        ``Trajectory`` for ``format="dump"`` and ``Atoms`` for
        ``format="data"``.

    Raises
    ------
    ValueError
        If ``format`` is not ``"dump"`` or ``"data"``, if ``units`` is
        unsupported, or if the unit style cannot be resolved.
    """

    if format == "data":
        return parse_lammps_data(filename, symbols=symbols, units=units)

    elif format == "dump":
        if units not in ("real", "metal"):
            raise ValueError(
                "Unrecognized or absent LAMMPS unit style. "
                "Specify either 'metal' or 'real'."
            )
        else:
            return parse_lammps_dump(filename, symbols=symbols, units=units)
    else:
        raise ValueError(
            f"{format} is not a supported LAMMPS format. Specify either 'dump' or 'data'"
        )


def _atom_id_order(ids: np.ndarray, section: str) -> np.ndarray:
    """Return the permutation to ascending atom IDs, rejecting ambiguous rows."""
    order = np.argsort(ids)
    sorted_ids = ids[order]
    if np.any(sorted_ids[1:] == sorted_ids[:-1]):
        raise ValueError(f"Duplicate atom ID in LAMMPS {section}")
    return order


_DATA_BOX_FIELDS = ("xlo xhi", "ylo yhi", "zlo zhi", "xy xz yz")
_DATA_IGNORED_COUNTS = {
    "bonds", "angles", "dihedrals", "impropers", "bond types", "angle types",
    "dihedral types", "improper types", "ellipsoids", "lines", "triangles", "bodies",
}
_DATA_SECTION_NAMES = {"masses": "Masses", "atoms": "Atoms", "velocities": "Velocities"}


def _read_data_header(file: TextIO) -> tuple[int, int, list[str], str]:
    """Read the fields needed by the atomic reader and return the first section line."""
    counts = {}
    bounds = {}
    first_section = ""
    for line in file:
        fields = line.partition("#")[0].split()
        if not fields:
            continue
        label = " ".join(fields[1:])
        if label in ("atoms", "atom types"):
            if label in counts:
                raise ValueError(f"Duplicate {label!r} count in LAMMPS data header")
            counts[label] = int(fields[0])
            if counts[label] < 0:
                raise ValueError(f"LAMMPS data header {label!r} count cannot be negative")
        elif label in _DATA_IGNORED_COUNTS:
            continue
        else:
            for box_field in _DATA_BOX_FIELDS:
                labels = box_field.split()
                if fields[-len(labels):] == labels:
                    if len(fields) != 2 * len(labels) or box_field in bounds:
                        raise ValueError(f"Invalid or duplicate {box_field!r} in LAMMPS data header")
                    bounds[box_field] = " ".join(fields)
                    break
            else:
                first_section = line
                break

    for label in ("atoms", "atom types"):
        if label not in counts:
            raise ValueError(f"Missing {label!r} count in LAMMPS data header")
    for label in _DATA_BOX_FIELDS[:3]:
        if label not in bounds:
            raise ValueError(f"Missing {label!r} in LAMMPS data header")
    box_lines = [bounds[label] for label in _DATA_BOX_FIELDS if label in bounds]
    return counts["atoms"], counts["atom types"], box_lines, first_section


def _read_data_rows(
    file: TextIO, section: str, n_rows: int, widths: tuple[int, ...],
) -> Iterator[tuple[int, list[str]]]:
    # LAMMPS skips one physical line after the section keyword, even if nonblank.
    next(file, "")
    for index in range(n_rows):
        fields = next(file, "").partition("#")[0].split()
        if len(fields) not in widths:
            raise ValueError(f"Invalid {section} row {index + 1} in LAMMPS data file")
        yield index, fields


def parse_lammps_data(
    filename: str | Path,
    symbols: Sequence[str] | None = None,
    units: str | None = None,
) -> Atoms:
    """
    Parse a LAMMPS data file as a single atomistic configuration.

    The parser currently supports ``atom_style atomic`` data files, with
    optional ``Masses`` and ``Velocities`` sections and an orthogonal or
    restricted-triclinic box. Header entries are located by keyword, and
    trailing comments and blank lines between sections are ignored. As in
    LAMMPS, the line immediately after a section keyword is skipped.
    Other sections and optional atomic image flags are not imported.
    Numeric atom types must be between 1 and the number of types declared
    in the file. The result is sorted by signed 64-bit LAMMPS atom IDs.

    Parsed quantities are converted to the internal units used by the
    package:

        - positions and cell vectors: angstrom
        - velocities: angstrom / fs
        - masses: atomic mass units

    For ``units="metal"``, velocities are converted from angstrom / ps to
    angstrom / fs. For ``units="real"``, velocities are already interpreted
    as angstrom / fs.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the LAMMPS data file.
    symbols : Sequence[str] or None, optional
        Chemical symbols in LAMMPS atom-type order. For example,
        ``["Si", "O"]`` maps type 1 to Si and type 2 to O. Required if the
        data file does not contain a ``Masses`` section. If masses are present
        and ``symbols`` is not provided, atoms are labeled as ``"type_1"``,
        ``"type_2"``, etc.
    units : {"metal", "real"} or None, optional
        LAMMPS unit style. Explicit units take precedence over the file title.
        If ``None``, the parser looks for a unit hint in the first line. If
        no hint is found, the unit style must be provided explicitly.

    Returns
    -------
    Atoms
        Atoms object containing the configuration read from the data file.

    Raises
    ------
    ValueError
        If the box section, ``Atoms`` section, unit style, or symbol/mass
        information is invalid or incomplete.
    NotImplementedError
        If the data file declares an atom style other than ``atomic``.
    """
    filepath = Path(filename)
    masses_by_type: dict[int, float] | None = None
    velocities: np.ndarray | None = None

    with filepath.open("r") as file:
        header = file.readline().strip()
        n_atoms, n_atom_types, box_lines, first_section = _read_data_header(file)
        atom_types: list[int] = []
        atom_ids: list[int] = []
        seen_sections: set[str] = set()

        for line in chain((first_section,), file):
            keyword, _, comment = line.partition("#")
            section = _DATA_SECTION_NAMES.get(keyword.strip().lower())
            if section is None:
                continue
            if section in seen_sections:
                raise ValueError(f"Duplicate {section} section in LAMMPS data file")
            seen_sections.add(section)

            if section == "Masses":
                masses_by_type = {}
                for _, fields in _read_data_rows(file, section, n_atom_types, (2,)):
                    atom_type = int(fields[0])
                    if not 1 <= atom_type <= n_atom_types or atom_type in masses_by_type:
                        raise ValueError(f"Invalid or duplicate atom type {atom_type} in Masses section")
                    masses_by_type[atom_type] = float(fields[1])
            elif section == "Atoms":
                style = comment.strip().lower().split(maxsplit=1)
                if style and style[0] != "atomic":
                    raise NotImplementedError(
                        f"{style[0]!r} atom style not implemented. "
                        "Only 'atomic' is currently supported."
                    )
                positions = np.empty((n_atoms, 3), dtype=np.float64)
                for index, fields in _read_data_rows(file, section, n_atoms, (5, 8)):
                    atom_type = int(fields[1])
                    if not 1 <= atom_type <= n_atom_types:
                        raise ValueError(
                            f"Invalid LAMMPS atom type {atom_type} in Atoms section; "
                            f"expected 1 to {n_atom_types}."
                        )
                    atom_ids.append(int(fields[0]))
                    atom_types.append(atom_type)
                    positions[index] = fields[2:5]
            else:
                velocity_ids = np.empty(n_atoms, dtype=np.int64)
                velocities = np.empty((n_atoms, 3), dtype=np.float64)
                for index, fields in _read_data_rows(file, section, n_atoms, (4,)):
                    velocity_ids[index] = int(fields[0])
                    velocities[index] = fields[1:4]

    if "Atoms" not in seen_sections:
        raise ValueError("Missing Atoms section in LAMMPS data file")
    ids = np.asarray(atom_ids, dtype=np.int64)
    order = _atom_id_order(ids, "Atoms section")
    if velocities is not None:
        velocity_order = _atom_id_order(velocity_ids, "Velocities section")
        if not np.array_equal(velocity_ids[velocity_order], ids[order]):
            raise ValueError("Atom IDs in Velocities must match the Atoms section")
        velocities = velocities[velocity_order]

    if units is None:
        title = header.lower()
        if "metal" in title:
            units = "metal"
        elif "real" in title:
            units = "real"
        else:
            raise ValueError(
                "No valid units reference found in data file. "
                "Please specify units='real' or units='metal'."
            )
    elif units not in ("real", "metal"):
        raise ValueError(f"Unsupported LAMMPS units {units!r}; expected 'real' or 'metal'.")

    time_factor = PS_TO_FS if units == "metal" else 1.0

    cell, origin = _parse_lammps_data_box(box_lines)

    atom_types_ordered = np.asarray(atom_types, dtype=np.int32)[order]
    positions_ordered = np.ascontiguousarray(
        positions[order] - origin, dtype=np.float64
    )

    if velocities is not None:
        velocities /= time_factor

    if symbols is not None:
        if len(symbols) != n_atom_types:
            raise ValueError(f"Expected {n_atom_types} symbols, found {len(symbols)}.")

        symbols_ordered = [
            symbols[int(atom_type) - 1] for atom_type in atom_types_ordered
        ]
    else:
        symbols_ordered = [f"type_{int(atom_type)}" for atom_type in atom_types_ordered]

    if masses_by_type is not None:
        masses = np.asarray(
            [masses_by_type[int(atom_type)] for atom_type in atom_types_ordered],
            dtype=np.float64,
        )
    else:
        if symbols is None:
            raise ValueError(
                "LAMMPS data file does not contain a Masses section. "
                "Please provide symbols in LAMMPS atom-type order."
            )
        logger.warning("No masses found in data file, using symbols.")
        masses = np.asarray(
            [mass_from_symbol(symbol) for symbol in symbols_ordered],
            dtype=np.float64,
        )
    return Atoms(
        symbols=symbols_ordered,
        cell=cell,
        positions=positions_ordered,
        velocities=velocities,
        masses=masses,
    )


def parse_lammps_dump(
    filename: str | Path, units: str, symbols: Sequence[str] | None = None
) -> Trajectory:
    """
    Parse a LAMMPS dump file as a lazy trajectory.

    Each frame is sorted by atom ID when the dump includes an ``id`` column.
    Otherwise, file order is preserved and atom identity across frames depends
    on the order supplied by the simulation. If a ``type`` column is present,
    it must contain positive integers. Recognized box boundary flags become
    ``Atoms.pbc``; the specific nonperiodic styles are not retained. The
    step counter is stored in ``info["timestep"]``. Optional ``ITEM: TIME``
    is stored separately in ``info["time"]`` in fs.

    LAMMPS dump quantities are interpreted using the following units:
        - physical time: fs
        - positions and cell vectors: angstrom
        - velocities: angstrom / fs
        - forces: eV / angstrom
        - masses: atomic mass units

    Parameters
    ----------
    filename : str or pathlib.Path
        Path to the LAMMPS dump file.
    units : {"metal", "real"}
        LAMMPS unit style. Required to avoid silent unit assumptions. For
        ``"metal"``, velocities are converted from angstrom / ps to angstrom / fs.
        For ``"real"``, velocities are interpreted as angstrom / fs and forces
        are converted from kcal / mol / angstrom to eV / angstrom.
    symbols : Sequence[str] or None, optional
        Chemical symbols in LAMMPS atom-type order. For example,
        ``["Si", "O"]`` maps type 1 to Si and type 2 to O. If the dump
        has a ``type`` column, this mapping takes precedence over inferring
        symbols from masses. The masses read from the dump are preserved.
        The mapping is required if the dump contains types but no masses.
        Without a ``type`` column, symbols are inferred from masses.

    Returns
    -------
    Trajectory
        Lazy trajectory providing access to individual frames.

    Raises
    ------
    ValueError
        If a frame header is incomplete, if no valid frames are found, or if
        chemical symbols cannot be inferred from masses or atom types.
    """

    if units not in ("real", "metal"):
        raise ValueError(
            "Unrecognized or absent LAMMPS unit style. "
            "Specify either 'metal' or 'real'."
        )

    filepath = Path(filename)
    offsets: list[int] = []
    first_properties: list[str] | None = None

    with filepath.open("rb") as f:
        while True:
            offset = f.tell()
            frame_header = _read_lammps_dump_header(f, offset)
            if frame_header is None:
                break
            header, _ = frame_header

            natoms = int(header[3])
            offsets.append(offset)

            if first_properties is None:
                first_properties = header[8].decode("utf-8").split()[2:]

            for _ in range(natoms):
                if not f.readline():
                    raise ValueError(f"Incomplete LAMMPS frame at byte offset {offset}")

    if not offsets:
        raise ValueError("No LAMMPS dump frames found")

    assert first_properties is not None

    has_masses = "mass" in first_properties
    has_types = "type" in first_properties

    if not has_masses and not has_types:
        raise ValueError(
            "Cannot determine chemical symbols because neither "
            "'mass' nor 'type' is present"
        )

    if not has_masses and has_types and symbols is None:
        raise ValueError(
            "The dump contains atom types but no masses. "
            "Provide symbols in LAMMPS type order"
        )

    frame_reader = partial(_read_frame_lammps_dump, type_symbols=symbols, units=units)

    logger.info(f"Successfully loaded {len(offsets)} frames from {filepath}")

    return Trajectory(
        path=filepath,
        offsets=offsets,
        reader=frame_reader,
    )


def _read_lammps_dump_header(
    file: BinaryIO, offset: int,
) -> tuple[list[bytes], bytes | None] | None:
    first_line = file.readline()
    if not first_line:
        return None

    time = None
    if first_line.rstrip() == b"ITEM: TIME":
        time = file.readline()
        first_line = file.readline()
        if not time or not first_line:
            raise ValueError(f"Incomplete LAMMPS time header at byte offset {offset}")

    if first_line.rstrip() != b"ITEM: TIMESTEP":
        raise ValueError(f"Invalid LAMMPS frame at byte offset {offset}")

    header = [first_line] + [file.readline() for _ in range(DUMP_HEADER_NLINES - 1)]
    if any(not line for line in header):
        raise ValueError(f"Incomplete LAMMPS dump header at byte offset {offset}")
    return header, time


def _read_frame_lammps_dump(
    filepath: Path,
    offset: int,
    *,
    units: str,
    type_symbols: Sequence[str] | None = None,
) -> Atoms:
    """
    Read one frame from a LAMMPS dump file.

    The frame is read from a byte offset previously collected by
    ``parse_lammps_dump``. Positions, velocities, forces, masses, atom IDs
    and atom types are parsed when present in the dump columns.

    Parameters
    ----------
    filepath : pathlib.Path
        Path to the LAMMPS dump file.
    offset : int
        Byte offset marking the beginning of the frame.
    type_symbols : Sequence[str] or None, optional
        Chemical symbols in LAMMPS atom-type order. If supplied and a
        ``type`` column is present, this mapping takes precedence over
        inferring symbols from masses.
    units : {"metal", "real"}
        LAMMPS unit style, validated by ``parse_lammps_dump`` before this
        callback is created.

    Returns
    -------
    Atoms
        Parsed atomistic configuration for the requested frame.

    Raises
    ------
    ValueError
        If the frame header is invalid or incomplete, if no supported
        position fields are present, or if chemical symbols cannot be inferred.
    """

    if units == "real":
        time_factor = 1
        energy_factor = KCAL_MOL_TO_EV
    else:
        time_factor = PS_TO_FS
        energy_factor = 1

    with filepath.open("rb") as file:
        file.seek(offset)

        frame_header = _read_lammps_dump_header(file, offset)
        if frame_header is None:
            raise ValueError(f"Incomplete LAMMPS dump header at byte offset {offset}")
        header, time_token = frame_header

        timestep = int(header[1])
        info = {"timestep": str(timestep)}
        if time_token is not None:
            message = f"LAMMPS dump time must be finite and numeric at byte offset {offset}"
            try:
                time = float(time_token) * time_factor
            except ValueError as exc:
                raise ValueError(message) from exc
            if not np.isfinite(time):
                raise ValueError(message)
            info["time"] = str(time)
        natoms = int(header[3])

        box_header = header[4].decode("utf-8").strip()
        box_lines = [line.decode("utf-8").strip() for line in header[5:8]]

        properties = header[8].decode("utf-8").split()[2:]

        atom_lines = [file.readline() for _ in range(natoms)]

    if any(not line for line in atom_lines):
        raise ValueError(f"Incomplete LAMMPS dump frame at timestep {timestep}")

    cell, origin, pbc = _parse_lammps_dump_box(
        box_header,
        box_lines,
    )

    columns = {name: index for index, name in enumerate(properties)}

    has_positions = all(name in columns for name in ("x", "y", "z"))
    has_scaled_positions = all(name in columns for name in ("xs", "ys", "zs"))
    has_unwrapped_positions = all(name in columns for name in ("xu", "yu", "zu"))
    has_velocities = all(name in columns for name in ("vx", "vy", "vz"))
    has_forces = all(name in columns for name in ("fx", "fy", "fz"))
    has_masses = "mass" in columns
    has_types = "type" in columns
    has_ids = "id" in columns

    if not any(
        (
            has_positions,
            has_scaled_positions,
            has_unwrapped_positions,
        )
    ):
        raise ValueError("No supported position fields found in LAMMPS dump")

    if not has_masses and not has_types:
        raise ValueError(
            "Cannot determine chemical symbols because neither "
            "'mass' nor 'type' is present"
        )

    if not has_masses and type_symbols is None:
        raise ValueError(
            "The dump contains atom types but no masses. "
            "Provide symbols in LAMMPS type order"
        )

    if has_positions:
        position_columns = tuple(columns[name] for name in ("x", "y", "z"))
        positions_raw = np.empty(
            (natoms, 3),
            dtype=np.float64,
        )

    if has_scaled_positions:
        scaled_position_columns = tuple(columns[name] for name in ("xs", "ys", "zs"))
        scaled_positions_raw = np.empty(
            (natoms, 3),
            dtype=np.float64,
        )

    if has_unwrapped_positions:
        unwrapped_position_columns = tuple(columns[name] for name in ("xu", "yu", "zu"))
        unwrapped_positions_raw = np.empty(
            (natoms, 3),
            dtype=np.float64,
        )

    velocities = None
    if has_velocities:
        velocity_columns = tuple(columns[name] for name in ("vx", "vy", "vz"))
        velocities = np.empty(
            (natoms, 3),
            dtype=np.float64,
        )

    forces = None
    if has_forces:
        force_columns = tuple(columns[name] for name in ("fx", "fy", "fz"))
        forces = np.empty(
            (natoms, 3),
            dtype=np.float64,
        )

    masses = None
    if has_masses:
        masses = np.empty(
            natoms,
            dtype=np.float64,
        )

    if has_ids:
        ids = np.empty(
            natoms,
            dtype=np.int64,
        )

    if has_types:
        types = np.empty(
            natoms,
            dtype=np.int64,
        )

    atom_symbols: list[str] = []

    for atom_index, line in enumerate(atom_lines):
        values = line.split()

        if len(values) != len(properties):
            raise ValueError(
                "Unexpected number of columns at "
                f"timestep {timestep}, atom row {atom_index}"
            )

        if has_positions:
            positions_raw[atom_index] = [
                float(values[column]) for column in position_columns
            ]

        if has_scaled_positions:
            scaled_positions_raw[atom_index] = [
                float(values[column]) for column in scaled_position_columns
            ]

        if has_unwrapped_positions:
            unwrapped_positions_raw[atom_index] = [
                float(values[column]) for column in unwrapped_position_columns
            ]

        if has_velocities:
            velocities[atom_index] = [
                (float(values[column]) / time_factor) for column in velocity_columns
            ]

        if has_forces:
            forces[atom_index] = [
                (float(values[column]) * energy_factor) for column in force_columns
            ]

        if has_ids:
            ids[atom_index] = int(values[columns["id"]])

        if has_types:
            atom_type = int(values[columns["type"]])
            if atom_type < 1:
                raise ValueError(
                    f"Invalid LAMMPS atom type {atom_type} at timestep {timestep}; "
                    "expected a positive integer."
                )
            types[atom_index] = atom_type

        if masses is not None:
            masses[atom_index] = float(values[columns["mass"]])

        if has_types and type_symbols is not None:
            if atom_type > len(type_symbols):
                raise ValueError(
                    f"No chemical symbol was provided for LAMMPS atom type {atom_type}"
                )
            atom_symbols.append(type_symbols[atom_type - 1])
        else:
            assert masses is not None
            atom_symbols.append(symbol_from_mass(masses[atom_index]))

    unwrapped_positions = (
        unwrapped_positions_raw - origin if has_unwrapped_positions else None
    )
    if has_positions:
        positions = positions_raw - origin
    elif has_scaled_positions:
        positions = scaled_positions_raw @ cell
    elif unwrapped_positions is not None:
        scaled_positions = np.linalg.solve(
            cell.T,
            unwrapped_positions.T,
        ).T
        positions = (scaled_positions % 1.0) @ cell
    else:
        raise ValueError(
            f"No supported position format found in {filepath} LAMMPS dump"
        )

    positions = np.asarray(positions, dtype=np.float64)

    arrays: dict[str, np.ndarray] = {}

    if has_ids:
        arrays["id"] = ids
    if has_types:
        arrays["type"] = types

    # Already sorted dumps can reuse the parsed arrays without copying them.
    if has_ids and np.any(ids[1:] <= ids[:-1]):
        order = _atom_id_order(ids, f"dump frame at timestep {timestep}")
        arrays = {name: values[order] for name, values in arrays.items()}
        atom_symbols = [atom_symbols[index] for index in order]
        positions = positions[order]
        if unwrapped_positions is not None:
            unwrapped_positions = unwrapped_positions[order]
        if velocities is not None:
            velocities = velocities[order]
        if masses is not None:
            masses = masses[order]
        if forces is not None:
            forces = forces[order]

    return Atoms(
        symbols=atom_symbols,
        cell=cell,
        positions=positions,
        unwrapped_positions=unwrapped_positions,
        velocities=velocities,
        masses=masses,
        forces=forces,
        arrays=arrays,
        pbc=pbc,
        info=info,
    )


def _parse_lammps_dump_box(
    box_header: str,
    box_lines: list[str],
) -> tuple[np.ndarray, np.ndarray, list[bool] | None]:
    """
    Parse orthogonal or triclinic box bounds from a LAMMPS dump frame.

    LAMMPS dump files report triclinic boxes using bounded box limits and
    tilt factors. For triclinic boxes, this function converts the bounded
    limits to the lower box origin and the corresponding cell matrix.

    Parameters
    ----------
    box_header : str
        ``ITEM: BOX BOUNDS`` header line. The presence of ``xy``, ``xz`` and
        ``yz`` is used to detect a triclinic box.
    box_lines : list of str
        Three box-bound lines from the dump frame. Orthogonal boxes contain
        ``lo hi`` values. Triclinic boxes contain ``lo_bound hi_bound tilt``
        values.

    Returns
    -------
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)`` and lattice vectors stored by row.
    origin : numpy.ndarray
        Lower box origin with shape ``(3,)``.
    pbc : list of bool or None
        Periodicity along each cell direction, if boundary flags are recognized.
    """

    values = [list(map(float, line.split())) for line in box_lines]
    box_fields = box_header.split()[3:]
    tilts = ("xy", "xz", "yz")
    triclinic = all(tilt in box_fields for tilt in tilts)
    boundary = box_fields
    if triclinic:
        boundary = [field for field in box_fields if field not in tilts]
    pbc = None
    if len(boundary) == 3 and all(
        flag == "pp" or (len(flag) == 2 and all(face in "fsm" for face in flag))
        for flag in boundary
    ):
        pbc = [flag == "pp" for flag in boundary]

    if triclinic:
        xlo_bound, xhi_bound, xy = values[0]
        ylo_bound, yhi_bound, xz = values[1]
        zlo, zhi, yz = values[2]

        xlo = xlo_bound - min(0.0, xy, xz, xy + xz)
        xhi = xhi_bound - max(0.0, xy, xz, xy + xz)

        ylo = ylo_bound - min(0.0, yz)
        yhi = yhi_bound - max(0.0, yz)
    else:
        xlo, xhi = values[0][:2]
        ylo, yhi = values[1][:2]
        zlo, zhi = values[2][:2]

        xy = 0.0
        xz = 0.0
        yz = 0.0

    cell = np.array(
        [
            [xhi - xlo, 0.0, 0.0],
            [xy, yhi - ylo, 0.0],
            [xz, yz, zhi - zlo],
        ],
        dtype=np.float64,
    )

    origin = np.array([xlo, ylo, zlo], dtype=np.float64)

    return cell, origin, pbc


def _parse_lammps_data_box(
    box_lines: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Parse orthogonal or triclinic box bounds from a LAMMPS data file.

    The first three lines define the lower and upper bounds along the
    Cartesian axes. If a fourth line is present and contains ``xy xz yz``,
    it is interpreted as the triclinic tilt-factor line.

    Parameters
    ----------
    box_lines : list of str
        Box-bound lines from a LAMMPS data file. The first three lines must
        contain ``xlo xhi``, ``ylo yhi`` and ``zlo zhi``. An optional fourth
        line may contain ``xy xz yz``.

    Returns
    -------
    cell : numpy.ndarray
        Simulation cell with shape ``(3, 3)`` and lattice vectors stored by
        row.
    origin : numpy.ndarray
        Lower box origin with shape ``(3,)``.
    """
    xlo, xhi = map(float, box_lines[0].split()[:2])
    ylo, yhi = map(float, box_lines[1].split()[:2])
    zlo, zhi = map(float, box_lines[2].split()[:2])

    xy = 0.0
    xz = 0.0
    yz = 0.0

    if len(box_lines) > 3:
        fields = box_lines[3].split()

        if len(fields) >= 6 and fields[3:6] == ["xy", "xz", "yz"]:
            xy, xz, yz = map(float, fields[:3])

    cell = np.array(
        [
            [xhi - xlo, 0.0, 0.0],
            [xy, yhi - ylo, 0.0],
            [xz, yz, zhi - zlo],
        ],
        dtype=np.float64,
    )

    origin = np.array([xlo, ylo, zlo], dtype=np.float64)

    return cell, origin
