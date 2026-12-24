from __future__ import annotations

from logging import getLogger

import numpy as np
from numpy.typing import NDArray

from ..core.constants import AMU_A2_FS2_TO_EV, KB_EV_K
from .phonon_modes import PhononModes
from .project_velocities import project_velocities
from ..core.structures import Atoms, Trajectory

logger = getLogger("isse.phonon_temperatures")


def calculate_temperature(
    trajectory: Trajectory,
    reference_atoms: Atoms,
    modes: PhononModes,
    selected_iqs: NDArray[np.int32] | None = None,
    batch_size: int = 100,
    parseval_tolerance: float | None = 1e-6,
) -> dict[str, NDArray[np.float64] | float]:
    """
    Project a trajectory onto phonon modes and compute modal temperatures.

    This is a standalone, end-to-end entry point: it runs the velocity
    projection and then derives all the thermodynamic quantities from it.

    Parameters
    ----------
    trajectory : Trajectory
        Lazy trajectory yielding one ``Atoms`` object per frame.
    reference_atoms : Atoms
        Reference structure corresponding to the supercell used for the
        molecular dynamics simulation.
    modes : PhononModes
        Phonon data with the primitive in its original atom order. Partial
        projections require parseval_tolerance=None; their temperatures are
        kinetic-equivalent quantities, not a reconstructed system temperature.
    selected_iqs : numpy.ndarray, optional
        Indices of q-points for which the instantaneous modal temperature
        time series is also returned. The default is ``None`` (skipped).
    batch_size : int, optional
        Maximum number of trajectory frames processed in each batch.
        The default is ``100``.
    parseval_tolerance : float, optional
        If provided, raise a ``RuntimeError`` as soon as any frame's
        relative Parseval error exceeds this value. The default is
        ``1e-6``. Pass ``None`` to disable this check.

    Returns
    -------
    dict
        Dictionary with the following keys:
        - ``"qpoints"``: used qpoints, shape
          ``(nqpoints, 3)``.
        - ``"mode_temperatures"``: modal kinetic temperatures, shape
          ``(nqpoints, nmodes)``.
        - ``"mean_mode_temperature"``: for complete mode lists, excludes the
          first three modes at Gamma (legacy acoustic-first assumption). For
          partial mode lists, includes all supplied modes because acoustic
          identities are unknown, and logs a warning when Gamma is present.
        - ``"selected_mode_temperatures"``: instantaneous modal
          temperature time series at ``selected_iqs``, shape
          ``(nframes, nselected, nmodes)``. Present only if
          ``selected_iqs`` is not ``None``.

        ``reconstructed_temperature`` is an internal diagnostic, not a
        returned value. It is undefined and not computed for a single atom
        because there are no thermal degrees of freedom after excluding
        translations. Modal temperatures are still returned.
    """
    qpoints, qdot2, atomic_norms, parseval_errors = project_velocities(
        trajectory,
        reference_atoms,
        modes,
        batch_size=batch_size,
        parseval_tolerance=parseval_tolerance,
    )

    natoms = len(reference_atoms)

    mean_qdot2 = qdot2.mean(axis=0)
    mode_temperatures = mean_qdot2 * AMU_A2_FS2_TO_EV / KB_EV_K

    thermal_mask = np.ones_like(mode_temperatures, dtype=bool)
    gamma = np.all(np.isclose(qpoints, np.rint(qpoints), atol=1e-8), axis=1)
    complete_mode_set = qdot2.shape[2] == 3 * len(modes.primitive)
    # Only complete mode lists retain the legacy acoustic-first assumption.
    # A partial list has no source mode indices: its first entries may be optical.
    if complete_mode_set:
        thermal_mask[gamma, :3] = False
    elif np.any(gamma):
        logger.warning(
            "Partial Gamma mode set: acoustic mode identities are unknown; "
            "retaining all supplied modes in mean_mode_temperature."
        )
    mean_mode_temperature = (
        float(mode_temperatures[thermal_mask].mean())
        if thermal_mask.any()
        else float("nan")
    )

    ndof = 3 * natoms - 3
    reconstructed_temperature = (
        float(mean_qdot2.sum() * AMU_A2_FS2_TO_EV / (ndof * KB_EV_K))
        if ndof > 0
        else None
    )

    temperature_rtol = 1e-6

    relative_temperature_difference = (
        abs(mean_mode_temperature - reconstructed_temperature) / mean_mode_temperature
        if reconstructed_temperature is not None and mean_mode_temperature > 0
        else float("nan")
    )

    if (
        parseval_tolerance is not None
        and relative_temperature_difference > temperature_rtol
    ):
        logger.warning(
            "Potential residual drift present in the trajectory. "
            "Mean thermal mode temperature and reconstructed temperature differ "
            f"by {relative_temperature_difference:.2e} relative "
            f"(tolerance: {temperature_rtol:.1e})."
        )

    results: dict[str, NDArray[np.float64] | float] = {
        "qpoints": qpoints,
        "mode_temperatures": mode_temperatures,
        "mean_mode_temperature": mean_mode_temperature,
    }

    if selected_iqs is not None:
        nframes, _, nmodes = qdot2.shape
        if selected_iqs.size == 0:
            results["selected_mode_temperatures"] = np.empty(
                (nframes, 0, nmodes), dtype=np.float64
            )
        else:
            results["selected_mode_temperatures"] = (
                qdot2[:, selected_iqs, :] * AMU_A2_FS2_TO_EV / KB_EV_K
            )

    label = (
        "Reconstructed temperature"
        if parseval_tolerance is not None
        else "Projected kinetic-equivalent temperature contribution (not a system temperature)"
    )
    nonzero_errors = parseval_errors[atomic_norms != 0.0]
    max_error = float(nonzero_errors.max()) if nonzero_errors.size else float("nan")
    reconstructed_summary = (
        f"{reconstructed_temperature:.2f} K"
        if reconstructed_temperature is not None
        else "undefined (zero thermal degrees of freedom)"
    )
    logger.info(
        f"{label}: {reconstructed_summary} (mean thermal mode: "
        f"{mean_mode_temperature:.2f} K, max Parseval error: {max_error:.3e})"
    )
    return results
