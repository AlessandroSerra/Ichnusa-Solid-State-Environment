from __future__ import annotations

from collections.abc import Iterator, Sequence
from itertools import chain

import numpy as np
from numpy.typing import NDArray
from numba import njit, prange

from ..core.constants import THZ_TO_CM, PS_TO_FS, masses_from_symbols
from ..core.structures import Atoms, Trajectory

TWO_PI = 2.0 * np.pi

_VacfVector = Sequence[float] | NDArray[np.floating]
_VdosInput = Trajectory | Sequence[Atoms] | _VacfVector | tuple[_VacfVector, _VacfVector]


def velocity_autocorrelation(
    trajectory: Trajectory | Sequence[Atoms],
    *,
    atom_groups: Sequence[int] | NDArray[np.int32] | None = None,
    group: int | None = None,
    max_correlation_len: int | None = None,
    mass_weighted: bool = False,
    remove_com: bool = True,
    time_step: float | None = None,
    batch_size: int = 100,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Calculate a velocity autocorrelation function using an FFT algorithm.

    Parameters
    ----------
    trajectory
        Lazy :class:`~isse.structures.Trajectory` or in-memory sequence of
        ``Atoms`` with at least two frames. Each frame must contain finite
        velocities.
    atom_groups
        Optional per-atom group labels with shape ``(n_atoms,)``. For example,
        ``[0, 1, 2, 0, 1]`` assigns atoms 0 and 3 to group 0, atoms 1 and 4 to
        group 1, and atom 2 to group 2.
    group
        Group label to select from ``atom_groups``. If ``None``, all atoms are
        used.
    max_correlation_len
        Number of correlation points to return. Defaults to ``n_frames``.
    mass_weighted
        If ``True``, calculate the autocorrelation of ``sqrt(mass) * velocity``.
        The masses of the selected atoms must be finite and strictly positive.
    remove_com
        If ``True``, remove the instantaneous center-of-mass velocity of all
        atoms before selecting ``group``. All atomic masses must then be finite
        and strictly positive.
    time_step
        Optional finite, positive time step between frames, in fs. If provided,
        the function returns ``(time, vacf)``.
    batch_size
        Maximum number of frames materialized per call to
        ``Trajectory.read_frames()``. Reading uses one thread. This option
        has no effect on in-memory frame sequences. The FFT still requires
        the velocity time series to be held in memory.

    Notes
    -----
    The VACF is always normalized by its value at zero lag and each lag is
    averaged over the corresponding number of available time origins
    ``n_frames - lag``.

    Returns
    -------
    NDArray[np.float64] or tuple[NDArray[np.float64], NDArray[np.float64]]
        Returns ``vacf`` when ``time_step`` is not provided. Returns
        ``(time, vacf)`` when ``time_step`` is provided.
    """
    if time_step is not None:
        _validate_time_step(time_step)

    n_frames = len(trajectory)
    if n_frames < 2:
        raise ValueError("trajectory must contain at least two frames")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    if isinstance(trajectory, Trajectory):
        batches = (
            trajectory[start : start + batch_size].read_frames()
            for start in range(0, n_frames, batch_size)
        )
        frames = chain.from_iterable(batches)
    else:
        # Preserve frame-by-frame access for existing indexable inputs.
        frames = (trajectory[i] for i in range(n_frames))
    first = next(frames)
    indices = _select_group_indices(
        atom_groups=atom_groups, group=group, n_atoms=len(first),
    )
    mass_selection = None
    if remove_com or (mass_weighted and indices is None):
        mass_selection = slice(None)
    elif mass_weighted:
        mass_selection = indices

    velocities, masses = _collect_velocities_and_masses(
        frames, first, n_frames=n_frames, mass_selection=mass_selection,
    )

    if remove_com:
        velocities = _remove_com_velocity(velocities, masses)
    else:
        velocities = velocities.copy()

    if indices is not None:
        velocities = velocities[:, indices, :]
        masses = masses[indices]

    vacf = _vacf_fft_core(
        velocities,
        masses=masses if mass_weighted else None,
        max_correlation_len=max_correlation_len,
    )

    if time_step is None:
        return vacf
    return _prepare_time_axis(time_step=time_step, n=vacf.size), vacf


def vibrational_density_of_states(
    data: _VdosInput,
    time_step: float,
    *,
    atom_groups: Sequence[int] | NDArray[np.int32] | None = None,
    group: int | None = None,
    max_correlation_len: int | None = None,
    mass_weighted: bool = False,
    remove_com: bool = True,
    batch_size: int = 100,
    gaussian_filter_width: float | None = None,
    method: str = "fft",
    frequency_step: float | None = None,
    frequency_max: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Calculate a vibrational spectrum from a trajectory or from a precomputed VACF.

    Parameters
    ----------
    data
        A lazy :class:`~isse.structures.Trajectory`, a non-empty sequence of
        ``Atoms``, a finite VACF array, or a ``(time, vacf)`` tuple containing
        two one-dimensional vectors of equal length. The time values in the
        tuple are ignored; pass ``time_step`` explicitly.
    time_step
        Finite, positive time step between frames or VACF points, in fs.
    atom_groups, group, max_correlation_len, mass_weighted, remove_com
        Options for calculating a VACF from trajectory frames. The internally
        calculated VACF is normalized and averaged over available time origins.
    batch_size
        Read batch size for a lazy ``Trajectory``; no effect on in-memory frames.
    gaussian_filter_width
        Optional dimensionless Gaussian damping width. For ``method="fft"`` it
        is applied as a Gaussian window before the real FFT; for
        ``method="filon"`` it follows the archived Fortran-style
        implementation.
    method
        Transform backend. ``"fft"`` is the fast default and scales as
        O(N log N). ``"filon"`` keeps the legacy Filon cosine transform and
        scales as O(N * M) for N VACF samples and M output frequencies.
    frequency_step
        Positive, finite output spacing in cm^-1 (Filon only). If only
        ``frequency_max`` is supplied, defaults to inverse retained VACF duration.
    frequency_max
        Finite, non-negative upper bound in cm^-1 (Filon only). If only
        ``frequency_step`` is supplied, defaults to Nyquist:
        ``THZ_TO_CM / (2 * time_step / PS_TO_FS)``. Explicit bounds above
        Nyquist raise ValueError. The grid starts at zero and stops at the
        last spacing multiple not exceeding the bound. If both options are
        None, the legacy grid, including its above-Nyquist range, is unchanged.

    Notes
    -----
    Finer Filon spacing directly samples the finite-time cosine transform more
    densely, without interpolation or padding. It does not improve physical
    spectral resolution, which is set by VACF duration. Frequencies above
    Nyquist do not represent independent physical information. Filon retains
    an even number of intervals, dropping the last VACF point if necessary.

    Examples
    --------
    Evaluate a VACF sampled every 0.1 fs on a 50 cm^-1 grid:

    >>> frequency, spectrum = vibrational_density_of_states(
    ...     np.ones(1000), time_step=0.1, method="filon",
    ...     frequency_step=50.0, frequency_max=5000.0,
    ... )
    >>> frequency.size
    101

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        ``(frequency, spectrum)``, with ``frequency`` in cm^-1.
    """
    _validate_time_step(time_step)
    method_normalized = method.lower()
    if method_normalized not in ("fft", "filon"):
        raise ValueError("method must be 'fft' or 'filon'")
    if frequency_step is not None:
        if not np.isfinite(frequency_step) or frequency_step <= 0:
            raise ValueError("frequency_step must be finite and strictly positive")
    if frequency_max is not None:
        if not np.isfinite(frequency_max) or frequency_max < 0:
            raise ValueError("frequency_max must be finite and non-negative")
    if method_normalized == "fft" and (
        frequency_step is not None or frequency_max is not None
    ):
        raise ValueError("custom frequency grids require method='filon', not 'fft'")

    corr, times = _prepare_vdos_input(
        data,
        time_step=time_step,
        atom_groups=atom_groups,
        group=group,
        max_correlation_len=max_correlation_len,
        mass_weighted=mass_weighted,
        remove_com=remove_com,
        batch_size=batch_size,
    )
    if corr.shape[0] < 3:
        raise ValueError("vacf must contain at least three points")
    if times.shape != corr.shape:
        raise ValueError("time axis and vacf must have the same length")

    dt = times[1] - times[0]
    if not np.allclose(np.diff(times), dt, rtol=1.0e-8, atol=1.0e-12):
        raise ValueError("time axis must be uniformly spaced")
    if dt <= 0:
        raise ValueError("time axis must be strictly increasing")

    corr = corr.copy()
    dt_ps = float(dt) / PS_TO_FS

    if method_normalized == "fft":
        return _vdos_fft(
            corr,
            dt_ps=dt_ps,
            gaussian_filter_width=gaussian_filter_width,
        )
    return _vdos_filon(
        corr,
        dt_ps=dt_ps,
        gaussian_filter_width=gaussian_filter_width,
        frequency_step=frequency_step,
        frequency_max=frequency_max,
    )


def calculate_vdos(
    corr_values: Sequence[float] | NDArray[np.floating],
    time_step: float,
    *,
    gaussian_filter_width: float | None = None,
    method: str = "fft",
    frequency_step: float | None = None,
    frequency_max: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compatibility wrapper around :func:`vibrational_density_of_states`.

    ``time_step`` is in fs. Keyword-only ``frequency_step`` and
    ``frequency_max`` are in cm^-1 and require ``method="filon"``; defaults,
    Nyquist restrictions and finite-duration resolution are documented there.
    """
    return vibrational_density_of_states(
        corr_values,
        time_step,
        gaussian_filter_width=gaussian_filter_width,
        method=method,
        frequency_step=frequency_step,
        frequency_max=frequency_max,
    )


def _vdos_fft(
    corr: NDArray[np.float64],
    *,
    dt_ps: float,
    gaussian_filter_width: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if dt_ps <= 0:
        raise ValueError("time step must be positive")
    if gaussian_filter_width is not None and gaussian_filter_width < 0:
        raise ValueError("gaussian_filter_width must be non-negative")

    values = np.asarray(corr, dtype=np.float64).copy()
    n_points = values.size
    if n_points < 3:
        raise ValueError("FFT transform requires at least three points")

    if gaussian_filter_width is not None:
        indices = np.arange(n_points, dtype=np.float64)
        window = np.exp(
            -0.5 * (0.5 * float(gaussian_filter_width) * indices / (n_points - 1)) ** 2
        )
        values *= window

    # One-sided cosine transform with trapezoidal endpoint weights:
    # spectrum(f) = 2 * int_0^T C(t) cos(2*pi*f*t) dt.
    values[0] *= 0.5
    values[-1] *= 0.5
    spectrum = 2.0 * dt_ps * np.real(np.fft.rfft(values))
    frequency = np.fft.rfftfreq(n_points, d=dt_ps) * THZ_TO_CM
    return frequency.astype(np.float64, copy=False), spectrum.astype(
        np.float64, copy=False
    )


def _vdos_filon(
    corr: NDArray[np.float64],
    *,
    dt_ps: float,
    gaussian_filter_width: float | None,
    frequency_step: float | None = None,
    frequency_max: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if dt_ps <= 0:
        raise ValueError("time step must be positive")

    n_intervals = corr.size - 1
    if n_intervals % 2 != 0:
        n_intervals -= 1
        corr = corr[: n_intervals + 1].copy()
    else:
        corr = corr.copy()

    if n_intervals < 2:
        raise ValueError("Filon transform requires at least two time intervals")

    t_max_ps = float(n_intervals) * dt_ps
    delta_omega = TWO_PI / t_max_ps
    if frequency_step is None and frequency_max is None:
        # Preserve the legacy grid, including its above-Nyquist range.
        angular_frequency = np.arange(n_intervals + 1, dtype=np.float64) * delta_omega
        frequency = angular_frequency / TWO_PI * THZ_TO_CM
    else:
        nyquist_frequency = THZ_TO_CM / (2.0 * dt_ps)
        if frequency_max is None:
            frequency_max = nyquist_frequency
        elif frequency_max > nyquist_frequency:
            raise ValueError("frequency_max must not exceed the Nyquist frequency")
        if frequency_step is None:
            frequency_step = THZ_TO_CM / t_max_ps
        delta_omega = TWO_PI * frequency_step / THZ_TO_CM
        # Try one extra multiple to handle division roundoff, then enforce
        # the requested upper bound on the actual floating-point grid.
        n_frequencies = int(np.floor(frequency_max / frequency_step)) + 1
        frequency = np.arange(n_frequencies + 1, dtype=np.float64) * frequency_step
        frequency = frequency[frequency <= frequency_max]

    if gaussian_filter_width is not None:
        if gaussian_filter_width < 0:
            raise ValueError("gaussian_filter_width must be non-negative")
        indices = np.arange(n_intervals + 1, dtype=np.float64)
        window = np.exp(
            -0.5 * (0.5 * float(gaussian_filter_width) * indices / n_intervals) ** 2
        )
        corr *= window

    spectrum = np.zeros(frequency.size, dtype=np.float64)
    _filon_cosine_transform(
        dt_ps,
        delta_omega,
        n_intervals,
        corr,
        spectrum,
    )

    return frequency, spectrum


def _prepare_vdos_input(
    data: _VdosInput,
    *,
    time_step: float,
    atom_groups: Sequence[int] | NDArray[np.int32] | None,
    group: int | None,
    max_correlation_len: int | None,
    mass_weighted: bool,
    remove_com: bool,
    batch_size: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if isinstance(data, Trajectory) or (
        isinstance(data, Sequence) and len(data) > 0
        and all(isinstance(frame, Atoms) for frame in data)
    ):
        vacf_results = velocity_autocorrelation(
            data,
            atom_groups=atom_groups,
            group=group,
            max_correlation_len=max_correlation_len,
            mass_weighted=mass_weighted,
            remove_com=remove_com,
            time_step=time_step,
            batch_size=batch_size,
        )
        times, corr = vacf_results
        return np.asarray(corr, dtype=np.float64).reshape(-1), np.asarray(
            times, dtype=np.float64
        ).reshape(-1)

    has_vacf_options = (
        any(option is not None for option in (atom_groups, group, max_correlation_len))
        or mass_weighted
        or not remove_com
        or batch_size != 100
    )
    if has_vacf_options:
        raise ValueError("VACF calculation options require trajectory frames as input")

    if isinstance(data, tuple) and len(data) == 2:
        time, vacf = (np.asarray(item) for item in data)
        if time.ndim != 0 or vacf.ndim != 0:
            if time.ndim != 1 or vacf.ndim != 1 or time.shape != vacf.shape:
                raise ValueError("(time, vacf) must contain two one-dimensional vectors of the same length")
            data = vacf
    corr = np.asarray(data, dtype=np.float64).reshape(-1)
    if not np.isfinite(corr).all():
        raise ValueError("vacf must contain only finite values")
    times = _prepare_time_axis(time_step=time_step, n=corr.size)
    return corr, times


def _collect_velocities_and_masses(
    frames: Iterator[Atoms],
    first: Atoms,
    *,
    n_frames: int,
    mass_selection: slice | NDArray[np.int32] | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    reference_symbols = list(first.symbols)
    n_atoms = len(first)

    velocities = np.empty((n_frames, n_atoms, 3), dtype=np.float64)
    masses = (
        np.asarray(first.masses, dtype=np.float64)
        if first.masses is not None
        else np.asarray(masses_from_symbols(first.symbols), dtype=np.float64)
    )
    if masses.shape != (n_atoms,):
        raise ValueError("masses must have shape (n_atoms,)")
    if mass_selection is not None:
        _validate_vacf_masses(masses[mass_selection], iframe=0)

    for iframe, (atoms, velocity_frame) in enumerate(
        zip(chain((first,), frames), velocities, strict=True)
    ):
        if list(atoms.symbols) != reference_symbols:
            raise ValueError(f"frame {iframe} has a different atom/symbol ordering")
        if atoms.velocities is None:
            raise ValueError(f"frame {iframe} does not contain velocities")
        if atoms.velocities.shape != (n_atoms, 3):
            raise ValueError(f"frame {iframe} velocities have invalid shape")

        frame_masses = (
            np.asarray(atoms.masses, dtype=np.float64)
            if atoms.masses is not None
            else np.asarray(masses_from_symbols(atoms.symbols), dtype=np.float64)
        )
        if frame_masses.shape != (n_atoms,):
            raise ValueError(f"frame {iframe} masses have invalid shape")
        if not np.allclose(frame_masses, masses, rtol=0.0, atol=0.0):
            if mass_selection is not None:
                _validate_vacf_masses(frame_masses[mass_selection], iframe=iframe)
            raise ValueError("frame-dependent masses are not supported")
        velocity_frame[:] = atoms.velocities
        if not np.isfinite(velocity_frame).all():
            raise ValueError(f"frame {iframe} contains non-finite velocities")

    return velocities, masses


def _validate_vacf_masses(masses: NDArray[np.float64], *, iframe: int) -> None:
    if not np.isfinite(masses).all() or np.any(masses <= 0.0):
        raise ValueError(f"frame {iframe}: VACF requires finite, strictly positive masses")


def _select_group_indices(
    *,
    atom_groups: Sequence[int] | NDArray[np.int32] | None,
    group: int | None,
    n_atoms: int,
) -> NDArray[np.int32] | None:
    if group is None:
        if atom_groups is not None:
            raise ValueError("group must be specified when atom_groups is provided")
        return None

    if atom_groups is None:
        raise ValueError("atom_groups is required when group is specified")

    groups = np.asarray(atom_groups, dtype=np.int32).reshape(-1)
    if groups.shape != (n_atoms,):
        raise ValueError("atom_groups must have shape (n_atoms,)")

    indices = np.nonzero(groups == int(group))[0].astype(np.int32, copy=False)
    if indices.size == 0:
        raise ValueError(f"no atoms found for group {group}")
    return indices


def _remove_com_velocity(
    velocities: NDArray[np.float64], masses: NDArray[np.float64]
) -> NDArray[np.float64]:
    total_mass = np.sum(masses)
    if total_mass <= 0:
        raise ValueError("total mass must be positive")
    com_velocity = np.sum(velocities * masses.reshape(1, -1, 1), axis=1) / total_mass
    return velocities - com_velocity.reshape(-1, 1, 3)


def _vacf_fft_core(
    velocities: NDArray[np.float64],
    *,
    masses: NDArray[np.float64] | None,
    max_correlation_len: int | None,
) -> NDArray[np.float64]:
    vel = np.asarray(velocities, dtype=np.float64)
    if vel.ndim != 3 or vel.shape[2] != 3:
        raise ValueError("velocities must have shape (n_frames, n_atoms, 3)")

    n_frames, n_atoms, ndim = vel.shape
    corr_len = n_frames if max_correlation_len is None else int(max_correlation_len)
    if corr_len < 1:
        raise ValueError("max_correlation_len must be positive")
    if corr_len > n_frames:
        raise ValueError("max_correlation_len cannot exceed the number of frames")

    vel_flat = vel.reshape(n_frames, n_atoms * ndim).copy()
    if masses is not None:
        masses = np.asarray(masses, dtype=np.float64)
        if masses.shape != (n_atoms,):
            raise ValueError("masses must have shape (n_atoms,)")
        vel_flat *= np.sqrt(np.repeat(masses, ndim)).reshape(1, -1)

    n_fft = 1
    while n_fft < 2 * n_frames:
        n_fft <<= 1

    spectrum = np.fft.rfft(vel_flat, n=n_fft, axis=0)
    autocorr = np.fft.irfft(spectrum * np.conjugate(spectrum), n=n_fft, axis=0)[
        :corr_len
    ].real
    vacf = autocorr.sum(axis=1)

    vacf /= np.arange(n_frames, n_frames - corr_len, -1, dtype=np.float64)

    if vacf[0] == 0.0:
        raise ValueError("cannot normalize a VACF with zero value at t=0")
    vacf /= vacf[0]

    return vacf.astype(np.float64, copy=False)


def _validate_time_step(time_step: float) -> None:
    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("time_step must be finite and positive")


def _prepare_time_axis(
    *,
    time_step: float,
    n: int,
) -> NDArray[np.float64]:
    return np.arange(n, dtype=np.float64) * float(time_step)


@njit(cache=True, parallel=True)
def _filon_cosine_transform(
    dt: float,
    delta_omega: float,
    n_intervals: int,
    corr: NDArray[np.float64],
    out: NDArray[np.float64],
) -> None:
    if n_intervals % 2 != 0:
        raise ValueError("n_intervals must be even for the Filon transform")
    if corr.shape[0] != n_intervals + 1:
        raise ValueError("corr length must be n_intervals + 1")
    t_max = float(n_intervals) * dt

    for nu in prange(out.size):
        omega = float(nu) * delta_omega
        theta = omega * dt
        theta2 = theta * theta
        theta3 = theta2 * theta

        if abs(theta) < 0.1:
            # The trigonometric numerators cancel near zero. Evaluate the
            # Taylor series in theta**2 after factoring theta**3 from alpha.
            alpha = theta3 * (
                2.0 / 45.0 + theta2 * (
                    -2.0 / 315.0 + theta2 * (
                        2.0 / 4725.0 + theta2 * (
                            -8.0 / 467775.0 + theta2 * (4.0 / 8513505.0)
                        )
                    )
                )
            )
            beta = 2.0 / 3.0 + theta2 * (
                2.0 / 15.0 + theta2 * (
                    -4.0 / 105.0 + theta2 * (
                        2.0 / 567.0 + theta2 * (
                            -4.0 / 22275.0 + theta2 * (4.0 / 675675.0)
                        )
                    )
                )
            )
            gamma = 4.0 / 3.0 + theta2 * (
                -2.0 / 15.0 + theta2 * (
                    1.0 / 210.0 + theta2 * (
                        -1.0 / 11340.0 + theta2 * (
                            1.0 / 997920.0 - theta2 / 129729600.0
                        )
                    )
                )
            )
        else:
            sin_theta = np.sin(theta)
            cos_theta = np.cos(theta)
            alpha = (
                theta2 + theta * sin_theta * cos_theta - 2.0 * sin_theta**2
            ) / theta3
            beta = (
                2.0
                * (theta * (1.0 + cos_theta**2) - 2.0 * sin_theta * cos_theta)
                / theta3
            )
            gamma = 4.0 * (sin_theta - theta * cos_theta) / theta3

        even_sum = 0.0
        for tau in range(0, n_intervals + 1, 2):
            even_sum += corr[tau] * np.cos(theta * float(tau))
        even_sum -= 0.5 * (
            corr[0] + corr[n_intervals] * np.cos(theta * float(n_intervals))
        )

        odd_sum = 0.0
        for tau in range(1, n_intervals, 2):
            odd_sum += corr[tau] * np.cos(theta * float(tau))

        out[nu] = (
            2.0
            * (
                alpha * corr[n_intervals] * np.sin(omega * t_max)
                + beta * even_sum
                + gamma * odd_sum
            )
            * dt
        )
