# Vibrational spectra and Filon frequency grids

`isse.analysis.vibrational_spectra.vibrational_density_of_states` accepts a
lazy trajectory, a non-empty sequence of in-memory `Atoms` frames, a VACF
array, or a `(time, vacf)` tuple. Both tuple entries must be one-dimensional
and have the same length. The time values are ignored: pass a finite,
positive sampling interval explicitly as `time_step` in **fs**.
Non-finite VACF samples and trajectory velocities raise `ValueError`.
`velocity_autocorrelation` also requires a finite, positive `time_step` when
provided; omit it to return the VACF without a time axis. Internally the
transform uses ps; returned frequencies are in **cm⁻¹**.

For a VACF computed from a trajectory, center-of-mass removal requires finite,
strictly positive masses for all atoms, before group selection. If only mass
weighting is enabled, this requirement applies to the selected atoms.

For a lazy `Trajectory`, `batch_size` sets the maximum number of frames
materialized in a single read. It has no effect on in-memory frame sequences.
Each slice uses `Trajectory.read_frames()` with one thread,
including the native batch reader when available. It does not bound the
memory of the full velocity time series used by the VACF FFT.

```python
from isse.analysis.vibrational_spectra import vibrational_density_of_states

frequency, vdos = vibrational_density_of_states(
    trajectory,
    time_step=0.1,
    atom_groups=atom_groups,
    group=1,
    mass_weighted=False,
    remove_com=True,
    batch_size=1000,
    gaussian_filter_width=None,
    method="filon",
    frequency_step=50.0,
    frequency_max=5000.0,
)
```

This evaluates Filon quadrature directly at 101 frequencies from 0 to 5000
cm⁻¹, regardless of the VACF sample count. There is no spectrum interpolation,
zero-padding, or added smoothing. Output frequency and spectrum arrays have
identical shapes. `calculate_vdos` exposes the same keyword-only grid options
for precomputed VACFs.

## Grid defaults and limits

- Both options omitted (`None`): use the original Filon grid, including its
  historical above-Nyquist frequency range. FFT is unchanged.
- Only `frequency_step`: use this positive, finite spacing and stop at the
  last multiple at or below Nyquist.
- Only `frequency_max`: retain the original Filon spacing, `THZ_TO_CM / T_ps`,
  but stop at the last multiple at or below the requested maximum.
- Both supplied: start at zero and include each spacing multiple not exceeding
  the maximum. A maximum of zero returns just the zero-frequency value.

`frequency_max` must be finite and non-negative. Custom grids are supported
only with `method="filon"`; supplying either option to FFT raises `ValueError`.
Explicit custom maxima above Nyquist also raise `ValueError`. In these unit
conventions the Nyquist wavenumber is
`THZ_TO_CM / (2 * time_step / PS_TO_FS)`. Frequencies above it do not represent
independent physical information from the sampled VACF.

## Grid spacing is not spectral resolution

A finer grid samples the finite-duration cosine transform more densely, but
**does not improve intrinsic spectral resolution**, whose scale is set by
inverse VACF duration (`THZ_TO_CM / T_ps` in cm⁻¹). A short VACF still produces
broad or unresolved peaks even on a finely sampled grid.

Filon integration retains an even number of time intervals: for an even
sample count it drops the final VACF sample, as before. `T_ps` is the retained
duration. Filon integrates the piecewise quadratic interpolant against the
cosine kernel. When the phase advance per time step `theta = omega * dt`
satisfies `abs(theta) < 0.1`, the coefficients are evaluated via Taylor
series to avoid subtracting nearly equal trigonometric terms. This changes
neither the quadrature rule nor its endpoint treatment, Gaussian damping,
or spectral normalization. Runtime scales as the number of retained samples
times the number of requested frequencies.
