from __future__ import annotations

from pathlib import Path

import numpy as np

from ..core.structures import Atoms, Trajectory
from ._time import parse_physical_time

_MAX_GROUP_ID = np.iinfo(np.int64).max

def write_extxyz(
    filename: str | Path,
    trajectory: Atoms | Trajectory | list[Atoms],
) -> None:
    """
    Write a trajectory in Extended XYZ format.

    Parameters
    ----------
    filename : str or pathlib.Path
        Path of the output file.
    trajectory : Atoms, Trajectory, or list of Atoms
        Atomic configuration or trajectory whose frames are written in
        the supported ExtXYZ subset. A list of ``Atoms`` is accepted for
        in-memory trajectories. Each frame must provide symbols, cell and
        Cartesian positions. Optional velocities, forces, unwrapped positions,
        masses, groups, physical time, and periodic boundary flags are
        written when present. If ``pbc`` is ``None``, the field is omitted;
        ISSE reads an omitted field as fully periodic. If present, ``groups``
        must be an integer array of shape ``(n_atoms,)`` containing non-negative
        IDs within the signed 64-bit range. The reader returns them
        as ``int64``. ``info["time"]``, when present, must be a finite real
        number or a numeric string in fs, not a boolean. If omitted, the
        zero-based frame index is written as ``Time`` for compatibility.
        ``info["timestep"]`` is a step counter and is not used by this writer.

    Returns
    -------
    None
        The function writes the file and returns ``None``.

    Raises
    ------
    ValueError
        If a frame contains invalid group IDs or physical time metadata.
    """
    with Path(filename).open("w") as file:
        for iframe, atoms in enumerate(_iter_trajectory(trajectory)):
            properties = ["species:S:1", "pos:R:3"]
            if atoms.velocities is not None:
                properties.append("vel:R:3")
            if atoms.forces is not None:
                properties.append("force:R:3")
            if atoms.unwrapped_positions is not None:
                properties.append("unwrapped_position:R:3")
            if atoms.masses is not None:
                properties.append("mass:R:1")
            groups = None
            if "groups" in atoms.arrays:
                groups = np.asarray(atoms.arrays["groups"])
                if groups.shape != (len(atoms),):
                    raise ValueError(
                        f"Frame {iframe} groups must have shape (n_atoms,)"
                    )
                if groups.dtype.kind not in ("i", "u"):
                    raise ValueError(f"Frame {iframe} groups must have an integer dtype")
                if np.any(groups < 0) or np.any(groups > _MAX_GROUP_ID):
                    raise ValueError(
                        f"Frame {iframe} groups must be in the range [0, {_MAX_GROUP_ID}]"
                    )
                properties.append("group:I:1")

            time = (
                repr(parse_physical_time(atoms.info["time"], iframe))
                if "time" in atoms.info
                else str(iframe)
            )
            lattice = " ".join(f"{value:.16g}" for value in atoms.cell.reshape(-1))
            header = (
                f'Lattice="{lattice}" Properties={":".join(properties)} Time={time}'
            )
            if atoms.pbc is not None:
                flags = " ".join("T" if periodic else "F" for periodic in atoms.pbc)
                header += f' pbc="{flags}"'
            file.write(f"{len(atoms)}\n{header}\n")

            for iatom, symbol in enumerate(atoms.symbols):
                values = [symbol]
                values.extend(f"{value:.16g}" for value in atoms.positions[iatom])
                if atoms.velocities is not None:
                    values.extend(f"{value:.16g}" for value in atoms.velocities[iatom])
                if atoms.forces is not None:
                    values.extend(f"{value:.16g}" for value in atoms.forces[iatom])
                if atoms.unwrapped_positions is not None:
                    values.extend(
                        f"{value:.16g}" for value in atoms.unwrapped_positions[iatom]
                    )
                if atoms.masses is not None:
                    values.append(f"{atoms.masses[iatom]:.16g}")
                if groups is not None:
                    values.append(str(groups[iatom]))
                file.write(" ".join(values) + "\n")


def _iter_trajectory(
    trajectory: Atoms | Trajectory | list[Atoms],
) -> tuple[Atoms, ...] | list[Atoms] | Trajectory:
    if isinstance(trajectory, Atoms):
        return (trajectory,)
    return trajectory
