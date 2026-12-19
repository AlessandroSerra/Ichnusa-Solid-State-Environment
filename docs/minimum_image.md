# Minimum-image geometry

The minimum-image convention (MIC) selects the shortest Cartesian displacement
between a particle and the periodic images of another particle. This module
assumes periodicity along all three lattice vectors.

## Python interface

The two entry points are in [`isse.helpers.geometry`](../src/isse/helpers/geometry.py).

```python
from isse.helpers.geometry import dist_mic, displacements_mic

distances = dist_mic(positions, cell)
vectors, reduced_cell = displacements_mic(
    positions, cell, return_reduced_cell=True
)
```

- `positions` contains finite Cartesian coordinates with shape `(N, 3)`.
  Providing finite positions is the caller's responsibility. The geometry
  functions check the shape. Workflows using a parser can validate coordinates
  at that boundary, and callers constructing arrays directly must satisfy the
  same precondition.
- `cell` has shape `(3, 3)`, stores lattice vectors by row, and must be finite
  and numerically full rank. Cartesian and fractional coordinates satisfy
  `cartesian = fractional @ cell`.
- `dist_mic` returns a symmetric `float64` array of shape `(N, N)`.
  `displacements_mic` returns an antisymmetric `float64` array of shape
  `(N, N, 3)`, with `vectors[i, j]` pointing from particle `j` to particle
  `i` through the selected periodic image. Both diagonals are zero and both
  outputs use the units of the input positions and cell.
- With `return_reduced_cell=True`, either function returns a tuple containing
  its result and the reduced basis used for the calculation.

Both results use quadratic storage in the number of particles. The vector
array contains three times as many elements as the distance matrix. The phonon
projections currently use the separate displacement helper in
[`periodic.py`](../src/isse/helpers/periodic.py).

## Image selection

Python prepares one reduced basis for the entire call.
[`minkowski_reduce`](../src/isse/helpers/minkowski_reduce.py) returns a basis
`B` and an integer unimodular transform `U`. In exact arithmetic,
`B = U @ cell`, so changing the basis preserves the periodic lattice. The
reduction compares the change in squared length directly. This preserves
shortening moves in anisotropic cells when the original and candidate squared
norms would round to the same value.

The geometry functions compute the inverse of `B` once and check orthogonality
using the normalized dot products of its rows. The current absolute threshold
on the cosines is ten times the machine epsilon of `float64`. It is a numerical
criterion for choosing the fast path.

- For an orthogonal basis, the squared Cartesian distance separates into three
  independent terms. The kernel subtracts the nearest integer from each
  fractional coordinate with `rint`.
- For an oblique basis, the kernel wraps the fractional coordinates into the
  reduced cell with `floor` and enumerates its 27 neighboring offsets, including
  the origin. To decide whether a candidate improves on the current vector
  `best`, it evaluates the squared-length change as
  `h @ (2 * best + h)`, where `h` is the difference between the two lattice
  translations. Large components shared by both candidates then contribute
  zero to the comparison. The strict improvement rule keeps the incumbent
  when the computed change is zero.

Several images can have the same distance at a periodic boundary. The vector
matrix enforces antisymmetry by selecting an image for `i < j` and storing its
negative for the reverse pair.

## Python and C++ boundary

The [nanobind module](../cpp/bindings/mic_kernel.cpp) exposes two operations.
`pairwise_mic_distances` computes the complete scalar distance matrix in
a single call. `minimum_image_displacement` returns one three-component
vector. The batch function calls the
[same C++ vector kernel](../cpp/helpers/mic_kernel.cpp) internally.
`displacements_mic` still loops over pairs in Python and can call the
single-pair binding for each pair.

Python prepares the reduced cell and its inverse in either case. The C++
kernel operates on fixed-size vectors and matrices using the standard library
and has no direct BLAS, LAPACK, or Accelerate dependency. The low-level
bindings validate the expected shapes, dtype, contiguity, and alignment.

For `dist_mic`, the current Python dispatch selects the batch when the binding
is available and positions have dtype `float64`. The remaining path keeps the
Python loop, with the single-pair binding where applicable and the Python
kernel as a fallback. The two bindings are registered together in the current
build. The separate imports also accommodate an older extension that exposes
only the single-pair binding.

### Position dtype and layout

[`Atoms.positions`](../src/isse/core/structures.py) is annotated as
`NDArray[np.float64]`. The current constructor validates its shape, and dtype
normalization is a proposed change. To make `float64` a construction-time
guarantee, normalize `positions` in `Atoms.__post_init__` with
`np.asarray(self.positions, dtype=np.float64)`. This reuses a plain NumPy array
already in the requested dtype and converts other compatible inputs.
The guarantee would apply at construction. Direct callers of the geometry API
supply their own arrays.

Dtype, memory layout, and alignment are separate properties. For example, a
strided view can still have shape `(N, 3)` and dtype `float64`. The batch
dispatch uses `np.require(positions, requirements=("C", "A"))` once per call to
obtain C-contiguous, aligned positions. It only needs to copy when the input
does not satisfy those requirements. A construction-time dtype guarantee in
`Atoms` would leave this layout requirement in place.

## Local benchmark

The figures below compare the native kernel called once per pair with the
native batch called once per matrix. Both paths include cell preparation and
matrix allocation. The benchmark used synthetic positions, one warm-up per
variant, and seven timed calls in randomized order on macOS arm64 with Python
3.14.10 and NumPy 2.4.6.

| Cell | Particles | Per-pair binding | Batch binding |
| --- | ---: | ---: | ---: |
| Orthorhombic | 192 | 33.72 ms | 0.183 ms |
| Oblique | 192 | 35.89 ms | 1.732 ms |

These are medians from one machine and two cells. The largest absolute
difference between the matrices in the benchmark was approximately
`1.8e-15` in the input length units.
