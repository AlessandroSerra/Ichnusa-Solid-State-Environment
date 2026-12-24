"""Public API for the Ichnusa Solid State Environment package."""

from __future__ import annotations

import sys as _sys
from importlib import import_module as _import_module

from .analysis.mean_squared_displacement import calculate_msd
from .analysis.radial_distribution import calculate_rdf
from .analysis.spectral import (
    calculate_vdos,
    velocity_autocorrelation,
    vibrational_density_of_states,
)
from .core.constants import (
    AMU_A2_FS2_TO_EV,
    ANGSTROM_TO_BOHR,
    ATOMIC_MASSES,
    BOHR_TO_ANGSTROM,
    THZ_TO_CM,
    KB_EV_K,
    KCAL_MOL_TO_EV,
    PS_TO_FS,
    mass_from_symbol,
    masses_from_symbols,
    symbol_from_mass,
    symbols_from_masses,
)
from .phonons.phonon_modes import PhononModes
from .phonons.phonon_temperatures import calculate_temperature
from .phonons.project_displacements import project_displacements
from .phonons.project_velocities import project_velocities

# Preserve the original module paths for imports and serialized references.
for _module_path in (
    "analysis.mean_squared_displacement",
    "analysis.radial_distribution",
    "analysis.spectral",
    "core.constants",
    "core.structures",
    "io.convert",
    "phonons.phonon_modes",
    "phonons.phonon_temperatures",
    "phonons.project_displacements",
    "phonons.project_velocities",
):
    _module = _import_module(f".{_module_path}", __name__)
    _old_name = _module_path.rsplit(".", 1)[-1]
    _sys.modules[f"{__name__}.{_old_name}"] = _module
    globals().setdefault(_old_name, _module)

del _module_path, _module, _old_name

__all__ = [
    "AMU_A2_FS2_TO_EV",
    "ANGSTROM_TO_BOHR",
    "ATOMIC_MASSES",
    "BOHR_TO_ANGSTROM",
    "THZ_TO_CM",
    "KB_EV_K",
    "KCAL_MOL_TO_EV",
    "PS_TO_FS",
    "PhononModes",
    "calculate_msd",
    "calculate_rdf",
    "calculate_temperature",
    "calculate_vdos",
    "mass_from_symbol",
    "masses_from_symbols",
    "project_displacements",
    "project_velocities",
    "symbol_from_mass",
    "symbols_from_masses",
    "velocity_autocorrelation",
    "vibrational_density_of_states",
]
