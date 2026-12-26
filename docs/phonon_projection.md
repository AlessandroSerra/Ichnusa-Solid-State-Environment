# Normal-mode velocity projection

`PhononModes` uses `isse.structures.Atoms` and requires no additional ISSE
dependencies. Install ALAMODE 2.0 and its `anphon` Python package separately
if using the ALAMODE adapter. Neither ASE nor ALAMODE is required for legacy
files or directly supplied arrays. Numba is a required ISSE runtime dependency
and the only projection contraction implementation; there is no NumPy fallback
or backend-selection argument.

## Data contract

`isse.PhononModes(primitive, qpoints, frequencies, eigenvectors)` is independent
of the phonon solver. Its fields are:

| Field | Shape | Convention |
|---|---|---|
| `primitive` | ISSE `Atoms`, `nprim` atoms | Å, masses in amu; cell vectors by row |
| `qpoints` | `(nq, 3)` | Reduced reciprocal coordinates; phase includes 2π |
| `frequencies` | `(nq, nmodes)` | cm⁻¹; imaginary frequencies are negative |
| `eigenvectors` | `(nq, nmodes, nprim, 3)` | Complex, dimensionless, mode-first |

Eigenvectors are orthonormal eigenvectors of the **mass-weighted dynamical
matrix**, not Cartesian displacement patterns already divided by sqrt(mass).
At each q their flattened rows satisfy `e.conj() @ e.T = identity`. Validation
uses absolute tolerance 1e-6; it never silently normalizes input. Fewer than
`3*nprim` modes are allowed. Shapes, finiteness, positive masses, and a
nonsingular primitive cell are checked. Constructor inputs are copied.
The primitive must contain explicit `masses`; they are never silently inferred
from element symbols. ISSE's POSCAR parser populates masses from its element
table; replace them explicitly if ALAMODE uses different masses or isotopes.

**Ordering and gauge matter.** `primitive` must use the phonon source's exact
atom order, cell orientation, origin, and basis images. Do not sort atoms or
wrap/reimage primitive sites independently of the eigenvectors. The convention
is `u_li ~ e_i exp(+2πi q.R_l) / sqrt(m_i)`, where `R_l` is an integer primitive
cell translation. Full-position (`R_l + tau_i`) gauge eigenvectors must be
converted by their source adapter before construction. The projection engine
uses

```text
qdot[q, mode] = sum_li sqrt(m_i) e[q, mode, i]* . v_li
               * exp(-2πi q.R_l) / sqrt(Ncells)
```

The star is complex conjugation. No extra basis-position phase is inserted.
The explicit-data path maps reference atoms to this supplied primitive,
checks species, masses, integer supercell geometry, site populations and
absence of duplicate sites using exact integer translation classes modulo
supercell translations. Trajectory atoms must remain in reference order,
with velocities in Å/fs. The reference must
be the equilibrium structure, not a thermally distorted MD frame.

Both projection workflows validate **every frame** before batching: its species
sequence must match the reference, and its finite simulation cell must agree
within 1e-8 Å absolute tolerance (no relative tolerance). Variable-cell
trajectories must be transformed explicitly before either projection.
Projection masses come from the reference or, if absent there, from the first
frame. Each trajectory frame is read once, including when the first frame
supplies the masses. Later frame mass metadata is optional, but every supplied mass array
must be finite, positive, correctly shaped and agree with projection masses
within absolute and relative tolerances of 1e-6. You do not need masses in both
the reference and every frame.

**Species checks cannot detect permutations between atoms of the same chemical
element.** Matching symbols, masses, or Parseval norms do not establish atomic
identity. The caller must preserve reference atom identities/order throughout
the trajectory (for example by maintaining a stable atom-ID ordering). No
reordering is inferred or performed.

## ALAMODE `.evec` files

Load the file with `PhononModes.from_evec` before projecting. The file
contains eigenvectors and the primitive lattice. Supply primitive positions,
species, and masses in the order used to generate those eigenvectors.
Parseval alone cannot detect all ordering errors.

```python
from isse import PhononModes, project_velocities
from isse.io import parse_poscar

primitive = parse_poscar("source_ordered_primitive.POSCAR")  # verified against ALAMODE
primitive.masses = primitive_masses  # source-ordered masses in amu, including overrides
modes = PhononModes.from_evec("modes.evec", primitive=primitive)
q, qdot2, norms, errors = project_velocities(trajectory, reference, modes=modes)
```

`from_evec` checks the lattice against the supplied primitive. Text eigenvalues
are signed squared frequencies in Rydberg units: conversion is
`sign(omega2) * sqrt(abs(omega2)) * RY_TO_CM`, where `RY_TO_CM` is the
CODATA 2022 Rydberg constant in cm⁻¹ (`109737.31568157`). Frequencies are metadata;
they are not used to scale velocity projections. Truncated mode blocks now
raise an error rather than leaving uninitialized eigenvectors.

## ALAMODE 2.0 Python API / Gamma-only example

```python
import anphon
from isse import PhononModes, project_velocities
from isse.io import read_extxyz, parse_poscar

ph = anphon.Phonon("harmonic.h5")
primitive = parse_poscar("source_ordered_primitive.POSCAR")
# IMPORTANT: verify primitive against harmonic.h5 /PrimitiveCell metadata:
# lattice (check units), fractional coordinates including basis images,
# atomic kinds/elements and their order. Set primitive masses to the masses
# used by anphon, including any general={"MASS": ...} overrides/isotopes.
# An arbitrary symmetry-equivalent POSCAR is not sufficient.
modes = PhononModes.from_anphon(
    ph, [[0.0, 0.0, 0.0]], primitive=primitive,
    source_order_confirmed=True,
)
reference = parse_poscar("supercell.POSCAR")
trajectory = read_extxyz("production.xyz")
q, qdot2, norms, deficits, qdot = project_velocities(
    trajectory, reference, modes=modes,
    parseval_tolerance=None,  # Gamma is incomplete for a multi-cell supercell
    return_complex=True,
    batch_size=50,
)
```

The adapter makes one call to `ph.frequencies(qpoints, eigenvectors=True)`.
The public API does **not** provide primitive ordering/mass metadata; hence
`primitive` and the explicit `source_order_confirmed=True` acknowledgement
are required. ISSE does not infer order from a matching atom count. The caller
must check the source metadata; this adapter does not automatically read the
force-constant HDF5 file. The source primitive's masses and mapped MD masses
must agree (relative tolerance 1e-6).

There are no ISSE-generated intermediate legacy files. Note that the verified
ALAMODE implementation itself runs its solver in a temporary directory and
reads an `.evec.h5` internally. It is currently serial-only and does not apply
LO–TO splitting exactly at Gamma, even when nonanalytic corrections are enabled.

## Direct NumPy arrays

```python
import numpy as np
from isse import PhononModes, project_velocities
from isse.structures import Atoms

primitive = Atoms(
    symbols=["H"], cell=np.eye(3), positions=np.zeros((1, 3)), masses=np.ones(1),
)
modes = PhononModes(
    primitive=primitive,
    qpoints=np.array([[0., 0., 0.]]),
    frequencies=np.zeros((1, 3)),
    eigenvectors=np.eye(3, dtype=complex).reshape(1, 3, 1, 3),
)
reference = Atoms(
    symbols=["H"], cell=np.eye(3), positions=np.zeros((1, 3)),
    masses=np.ones(1), velocities=np.array([[1., 2., 3.]]),
)
q, squared, norms, errors, complex_velocity = project_velocities(
    [reference], reference, modes=modes, return_complex=True,
)
# complex_velocity[0, 0] == [1, 2, 3]; squared[0, 0] == [1, 4, 9]
# norms[0] == 14; errors[0] == 0
```

## Outputs, completeness and interpretation

Default outputs remain `(qpoints, qdot2, atomic_norms, parseval_errors)`.
`return_complex=True` appends `qdot`, preserving phase across all batches. Both modal arrays have shape `(nframes, nq, nmodes)`.

- `qdot`: sqrt(amu) Å/fs, complex128.
- `qdot2 = abs(qdot)**2`: amu Å²/fs², float64.
- `atomic_norms = sum_atoms mass * abs(velocity)**2`: amu Å²/fs².
- `parseval_errors`: dimensionless relative norm difference; NaN for a frame
  with zero velocity norm. For a partial basis this measures the missing norm,
  not an error in the contraction.

A full basis requires all `3*nprim` modes at all `Ncells` orthogonal,
commensurate q-points. The explicit-data path checks these conditions when
Parseval validation is enabled (default tolerance 1e-6), then validates each
frame. For partial q/mode selections, including Gamma-only in a supercell,
**pass `parseval_tolerance=None`**. No rescaling recovers the missing norm.
Noncommensurate projections can also be explicitly requested with validation
disabled, but do not form a periodic-supercell normal-mode decomposition.

Disabling Parseval tolerance disables only the completeness/equality test,
**not numerical-integrity checks**. Non-finite squared moduli, atomic norms,
requested complex amplitudes, summed norms or nonzero-frame relative errors
raise `RuntimeError`, including overflow from finite inputs. A NaN Parseval
error is intentional only for a finite zero atomic norm with zero modal norm;
such frames are excluded from the maximum relative error. All-zero batches
are valid and keep their NaN error convention.

Half the squared modal velocity, multiplied by `AMU_A2_FS2_TO_EV`, is a modal
**kinetic** energy in eV. It is not the total harmonic energy: velocity
projection alone does not compute normal coordinates or potential energies.
Displacement projection, described below, returns normal coordinates but does
not compute energies automatically. `calculate_temperature` also
accepts `modes=` with the same Parseval controls. Individual modal temperatures
use the original projected velocities, with no center-of-mass subtraction.

For a complete supercell basis (all commensurate, mutually orthogonal
q-points and all `3*nprim` modes per q-point), `mean_mode_temperature` is the
internal kinetic temperature:

$$
\mathbf{v}_{\mathrm{CM}} = \frac{\sum_i m_i\mathbf{v}_i}{\sum_i m_i},
\qquad
T_{\mathrm{int}} = \frac{\mathrm{AMU\_A2\_FS2\_TO\_EV}}{(3N-3)\,k_B}
\left\langle \sum_i m_i\lVert\mathbf{v}_i-\mathbf{v}_{\mathrm{CM}}\rVert^2
\right\rangle_{\mathrm{frames}}.
$$

Here masses are in amu, velocities in Å/fs, and `KB_EV_K` is in eV/K.
The center of mass is calculated per frame using the same masses as the
projection. This removes rigid translation without assuming a mode order
or identifying particular eigenvectors at Γ. Completeness is checked even
with `parseval_tolerance=None`. For a partial basis,
`mean_mode_temperature` instead averages all supplied modal temperatures;
it is not a system temperature.

Pass `selected_iqs` as a one-dimensional sequence or array of integer
q-point indices to return instantaneous modal temperatures for that selection.
Negative indices count from the end; order and repetitions are retained.
An empty selection returns a zero-length q-point axis, while `None` omits the
instantaneous selection from the result.

The logged temperature diagnostic uses $3N-3$ degrees of freedom for $N$
atoms. It represents an internal kinetic temperature only if the summed
modal energy has no center-of-mass contribution. With a single atom there
are no internal degrees of freedom, so the diagnostic is undefined. The
modal kinetic-equivalent temperatures are still returned, but
`mean_mode_temperature` is NaN because there are no internal degrees of freedom.

The eigenvector's arbitrary global phase changes individual complex modal
velocities. Fix the eigenbasis across frames/runs when analyzing coherence.
Within a degenerate subspace even the individual eigenvectors are arbitrary
up to unitary rotations. The summed `abs(qdot)**2` over that subspace is
invariant; individual amplitudes/phases are not. Compare subspace-invariant
quantities or explicitly align bases before comparing independent solvers.
Trajectory sampling, not the MD integration step, sets the projection time axis.

## Displacement projection / complex normal coordinates

`project_displacements` and `project_velocities` share mapping, coefficients,
the batched Numba kernel and Parseval controls in `phonons/mode_projection.py`.
Each public workflow supplies its own vector-batch iterator and takes a
`PhononModes` object. Displacement projection uses positions and does
**not** require frame velocities.

With an equilibrium supercell `reference` and the source-ordered `modes` above:

```python
from isse import project_displacements

q, q2, displacement_norms, deficits, Q = project_displacements(
    trajectory, reference, modes=modes,
    return_complex=True,
    parseval_tolerance=None,  # for Gamma-only or other incomplete bases
    position_mode="minimum_image",
    batch_size=50,
)
# Q.shape == (nframes, nq, nmodes); q2 == abs(Q)**2
```

The normal coordinate is

```text
u_li(t) = r_li(t) - r_li(reference)  # with image handling chosen below
Q[q, mode] = sum_li sqrt(m_i) e[q, mode, i]* . u_li
            * exp(-2πi q.R_l) / sqrt(Ncells)
```

The default four outputs are `(qpoints, q2, atomic_norms, parseval_errors)`;
`return_complex=True` appends `Q`, retaining the sign and complex phase rather
than only a squared amplitude. Units:

- `Q`: sqrt(amu) Å, complex128, shape `(nframes, nq, nmodes)`.
- `q2 = abs(Q)**2`: amu Å², same shape, float64; **not an energy**.
- `atomic_norms = sum_atoms mass * abs(displacement)**2`: amu Å²,
  shape `(nframes,)`.
- `parseval_errors`: dimensionless norm difference; NaN for zero displacement.

Full-basis Parseval is `sum(abs(Q)**2) == sum(mass * abs(u)**2)`. Its validation
is enabled by default; disable it explicitly for partial bases, without any
renormalization. Source ordering, masses, phases, and degenerate-subspace
limitations are identical to those for velocity projection.

### Reference and periodic-image handling

Use a **fixed equilibrium supercell**, not a thermally distorted initial frame
unless that is deliberately the displacement origin. Frame atom order and
symbols must match the reference. Every frame cell must equal the reference
cell within an absolute tolerance of 1e-8 Å. Variable-cell trajectories raise
an error: affine strain removal and a co-deforming basis are not silently
assumed or implemented. No COM translation, rotation, or trajectory-average
position is subtracted.

Choose one explicit `position_mode`, consistently across all frames:

- **`"minimum_image"` (default):** difference `frame.positions - reference.positions`,
  minimum-imaged with the **supercell**, not the primitive cell. Handles wrapped
  boundary crossings for small vibrational excursions. The MIC kernel uses a
  Minkowski-reduced supercell and searches neighboring lattice images for the
  shortest Cartesian displacement. This mode is appropriate when that image
  is the intended one relative to the reference; it does not track diffusion
  or perform temporal unwrapping.
- **`"unwrapped"`:** require `frame.unwrapped_positions` for every frame. Subtract
  `reference.unwrapped_positions` if supplied, otherwise `reference.positions`.
  No MIC is applied. The caller must align the trajectory's unwrapped origin
  with the reference images; diffusion/large translations are retained.
- **`"cartesian"`:** subtract `positions` directly, without MIC or unwrapping.
  Use this only for already image-aligned Cartesian positions.

For example, if the trajectory includes consistent unwrapped positions:

```python
q, q2, norms, errors, Q = project_displacements(
    trajectory, reference, modes=modes,
    position_mode="unwrapped", return_complex=True,
    parseval_tolerance=None,  # only if the supplied basis is incomplete
)
```

With a fixed reference/basis and continuous, consistent images, `dQ/dt` is the
complex modal velocity returned by `project_velocities` in the **same** basis.
Minimum-image branch changes can make `Q` discontinuous and break that derivative
relation. Consistent eigenvector phases and aligned degenerate bases are essential
when comparing Q with qdot or comparing independent calculations. The sums of
`abs(Q)**2` over degenerate subspaces are invariant under unitary basis rotations.

## Verification and tests

Conventions were checked against official ALAMODE documentation and source at
commit [`57346cd6e00bd6277ef5a4a28f31e7c7fb2a932f`](https://github.com/ttadano/alamode/tree/57346cd6e00bd6277ef5a4a28f31e7c7fb2a932f):

- `docs/source/anphon_python.rst`, `python/anphon/_api.py`: API, units,
  mode-first layout, no public primitive accessor.
- `anphon/system.cpp`, `docs/source/hdf5_format.rst`: PrimitiveCell coordinates,
  kinds and ordering loaded from force-constant HDF5 metadata.
- `anphon/dynamical.cpp` (`calc_analytic_k`): positive translation Bloch phase,
  mass-divided force constants; normalized Hermitian eigenproblem.
- `anphon/write_phonons.cpp`: legacy signed omega² and cell-translation phase
  in generated mode patterns.

Synthetic tests cover analytic complex Fourier projections using the required
Numba kernel, full Parseval, Gamma/partial modes, explicit atomic order, malformed data and
equivalence between modes loaded from `.evec` and modes constructed from arrays.
Displacement regressions also cover wrapped boundary
crossings, explicit unwrapped origins, large excursions, triclinic cells,
lazy batch invariance, zero displacement, fixed-cell/atom-order validation and
an analytic coherent oscillation with matching modal velocities.
The adapter contract is tested with a stub; no live
ALAMODE installation, expensive phonon calculation or MD simulation is required.
Run with ISSE's standard dependencies installed:

```bash
NUMBA_NUM_THREADS=2 python -m unittest discover -s tests -v
```
