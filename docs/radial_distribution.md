# Radial distribution function

`isse.calculate_rdf` computes total and species-resolved radial distribution functions of a
three-dimensional periodic system. It requires the ISSE C++ extension and
accepts either one `Atoms` configuration or a lazy `Trajectory` with a fixed
cell. Every frame must contain at least two atoms, with the same atom count
and sequence of chemical symbols throughout the trajectory. Cell matrix
entries must match the first frame within an absolute tolerance of
`1e-12` in the input length unit, or the calculation raises `ValueError`.

## Python interface

```python
import numpy as np

from isse import calculate_rdf
from isse.structures import Atoms

atoms = Atoms(
    symbols=["Si", "Si"],
    positions=np.array([[0.0, 0.0, 0.0], [2.75, 0.0, 0.0]]),
    cell=10.0 * np.eye(3),
)
rdf = calculate_rdf(atoms, r_max=6.0, n_bins=2)
```

| Key | Shape | Meaning |
| --- | --- | --- |
| `r` | `(n_bins,)` | Centers of the radial shells in the input length unit |
| `g_r` | `(n_bins,)` or `(n_frames, n_bins)` | Dimensionless RDF for one configuration or one row per trajectory frame |

Positions are Cartesian and have shape `(n_atoms, 3)`. Lattice vectors are
the rows of the `(3, 3)` cell matrix. The cell must be finite and numerically
full rank. Both RDF kernels reject non-finite positions with `ValueError`
instead of silently dropping pairs. Use the same length unit for the positions,
cell, and `r_max`. For coordinates in ångströms, `r_max` and `r` are also in
ångströms.

## Periodic distances and radial shells

Python prepares the Minkowski-reduced cell once and reuses its inverse across
all batches. The C++ kernel uses the same [minimum-image calculation](minimum_image.md#image-selection)
as the geometry helpers. For each distinct pair `i < j`, it finds the length of
the shortest periodic displacement and adds two counts to the corresponding
bin, one for each direction of the pair. Self pairs are excluded.

Let $\lambda_{\min}$ be the length of the shortest nonzero lattice translation.
The effective cutoff is

$$
r_* = \min(r_{\max}, \lambda_{\min}/2).
$$

Below this cutoff, two displacements inside the cutoff sphere cannot differ
by a nonzero lattice translation. Their difference would have length strictly
less than $2r_* \leq \lambda_{\min}$. This lets the RDF use the full spherical
shell volumes without counting overlapping periodic images.

For `n_bins` shells, $\Delta r = r_* / \text{n\_bins}$. Bin $k$ covers
$[k\Delta r, (k+1)\Delta r)$ and has center $(k+\tfrac12)\Delta r$. A pair at the
effective cutoff is excluded. In the example, the requested cutoff of 6 is
reduced to 5. The centers are `[1.25, 3.75]` and the raw counts are `[0, 2]`.

## Normalization

For $N$ atoms in a cell of volume $V = |\det(\mathrm{cell})|$, a uniformly
distributed neighbor falls in shell $k$ with probability $\Delta V_k/V$,
where

$$
\Delta V_k = \frac{4\pi}{3}\left(\bigl((k+1)\Delta r\bigr)^3
                                    - \bigl(k\Delta r\bigr)^3\right).
$$

There are $N(N-1)$ ordered pairs after excluding self pairs. The C++ kernel converts
the raw count $C_{f,k}$ for frame $f$ into

$$
g_f(r_k) = \frac{C_{f,k}}{N(N-1)\,\Delta V_k/V}.
$$

This finite-size normalization gives an expected value of one for independently
and uniformly distributed positions within the supported radial range.
Normalization uses the effective shell width even when `r_max` is reduced.
Trajectory rows are normalized individually. Take `rdf["g_r"].mean(axis=0)`
when you want an equally weighted average over trajectory frames.

## Partial RDFs

Pass `partial=True` to compute all unordered species pairs. To compute a
subset in a specific order, pass both `partial=True` and
`species_pairs=[("O", "Si"), ("Si", "Si")]`. Reversed
duplicates share a slot and retain the label from the first request. The
returned `pairs` tuple labels the pair axis of `g_r`, which has shape
`(n_pairs, n_bins)` for one configuration or `(n_frames, n_pairs, n_bins)`
for a trajectory.

The same shell-volume normalization applies. The number of ordered pairs is
$N_a(N_a-1)$ for two atoms of the same species and $2N_aN_b$ for distinct
species. A requested pair with zero available atom pairs gives a row of zeros.

## Batching and native arrays

`batch_size` sets how many frames Python packs for each histogram call. The
default `-1` packs all frames into one histogram batch; a positive value
bounds the number of frames packed together. When a trajectory supplies a
batch reader, frames are also loaded in batches. With `batch_size=-1`, the
reader loads at most 256 frames at a time. Otherwise the read size is capped
by `batch_size`. Trajectories without a batch reader are read sequentially.

`n_threads` is the maximum worker count requested for both batch reading
(where available) and the C++ histogram. The stages do not overlap. The
returned array contains all frame rows. Each frame visits every distinct
pair, so pair enumeration scales as
$O(N^2)$ per frame.

The [native binding](../cpp/bindings/compute_rdf.cpp) accepts aligned,
C-contiguous NumPy `float64` inputs with shapes `(batch_frames, n_atoms, 3)` for
positions and `(3, 3)` for the reduced cell and its inverse. The partial
binding also takes aligned, C-contiguous NumPy `int64` arrays for per-atom
species IDs and the symmetric species-pair table. Both bindings read the input
buffers directly and return bin centers of shape `(n_bins,)` and normalized
RDF values of shape `(batch_frames, n_bins)` for the total or
`(batch_frames, n_pairs, n_bins)` for partials. The two arrays share a capsule
that owns the C++ result and keeps both buffers alive.

Both bindings release the Python GIL during the native computation and
reacquire it before constructing the output arrays. Callers must avoid
modifying the input arrays from other threads while the kernel reads them.
The public Python wrapper handles cell preparation and batch assembly.
