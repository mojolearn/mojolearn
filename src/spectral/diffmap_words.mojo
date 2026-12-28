# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The diffusion map's own arithmetic (lane sc-graph-1, 2026-11-28; Scanpy
`tl.diffmap`, `Neighbors.compute_transitions` with `density_normalize`, then
`compute_eigen` on the symmetric transitions), shared word for word by the
device arm (`spectral/impl/preprocessing/detail/diffmap.mojo`) and the host
column (`spectral/host/spectral_oracle.mojo`), so the two agree bit for bit.
No GPU import: the host binding compiles this file.

Scanpy forms K = Q W Q with Q = diag(1 / q), q the degrees of W (the
density normalization), then T = Z K Z with Z = diag(1 / sqrt(rowsum K)),
and takes the eigenpairs of T of largest MAGNITUDE (`eigsh(..., which="LM")`:
a negative eigenvalue of T can be kept before a small positive one), listed in
decreasing order (`spectral/impl/sparse/solver/lanczos_types.mojo`
LANCZOS_LM_PLUS_ONE). T is I - L_sym(K), the identity minus
the normalized Laplacian of K, so its eigenvectors are the Laplacian's and
its eigenvalues 1 - lambda: the spectral embedding's Laplacian and Lanczos
on K are the eigen solver (the largest eigenpairs of -L_sym(K), Ritz value
r = -lambda, eigenvalue of T = 1 + r)."""
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt

#: One float32 word of an eigenvector block or a distance row, the same type on the device kernels and the host
#: closures (a host caller casts its list's pointer to MutAnyOrigin).
comptime DptPtr = MutPointer[Float32, MutAnyOrigin]

#: Scanpy's split of the components in `Neighbors._get_dpt_row` (`eigen_values[l] < 0.9994`, "account for
#: float32 precision"): a component whose eigenvalue is below it enters weighted by lambda / (1 - lambda); one at
#: or above it (the stationary component, one per connected component of the graph) enters unweighted. Compared
#: in float32, as Scanpy's float32 eigenvalues compare. A NaN eigenvalue enters neither sum, as in Scanpy.
comptime DPT_STATIONARY = Float32(0.9994)

#: The scale's start: every distance is >= +0, so -1 marks "no finite distance seen".
comptime DPT_NO_SCALE = Float32(-1)


@always_inline
def diffmap_density_value(w: Float32, qr: Float32, qc: Float32) -> Float32:
    """K's entry w / (q_r q_c): one pinned product, one pinned quotient,
    each flushed. A zero denominator (an explicit zero weight on an
    isolated node) gives 0, not Scanpy's NaN."""
    var den = ftz(identical_mul(qr, qc))
    if den == Float32(0):
        return Float32(0)
    return ftz(identical_div(w, den))


@always_inline
def diffmap_eigenvalue(ritz: Float32) -> Float32:
    """The eigenvalue of T from the Ritz value of -L_sym(K): 1 + r, flushed."""
    return ftz(Float32(1) + ritz)


# ---------------------------------------------------------------- diffusion pseudotime (lane sc-dpt-1, 2026-11-28)
# Haghverdi et al. 2016 (Nature Methods 13, 845), supplement Eq. 15, as Scanpy computes it for `tl.dpt` with
# n_branchings = 0 (`Neighbors._get_dpt_row`, `DPT._set_pseudotime`): the DPT distance of cell x to the root r is
#     sqrt( sum_{l: lambda_l < 0.9994} ((lambda_l / (1 - lambda_l)) (psi_l(r) - psi_l(x)))^2
#           + sum_{l: lambda_l >= 0.9994} (psi_l(r) - psi_l(x))^2 )
# over the first n_dcs components of the map (the stationary one included, unweighted, as Scanpy keeps it), and
# the pseudotime is that distance divided by the largest finite one. Every word here is the device kernels'
# (spectral/impl/preprocessing/detail/diffmap.mojo) and the host column's (spectral/host/spectral_oracle.mojo):
# one fixed fold per cell, components ascending, the weighted sum first and the stationary sum second (Scanpy's
# two `sum(...)` generators in that order), every product and quotient through the IDENTICAL seams, every word
# flushed. The scale is a maximum, which is exact in any grouping.


@always_inline
def _dpt_sub(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) - ftz(b))


@always_inline
def _dpt_add(a: Float32, b: Float32) -> Float32:
    return ftz(ftz(a) + ftz(b))


@always_inline
def _dpt_mul(a: Float32, b: Float32) -> Float32:
    return ftz(identical_mul(ftz(a), ftz(b)))


@always_inline
def dpt_weight(v: Float32) -> Float32:
    """A weighted component's coefficient lambda / (1 - lambda), one pinned quotient, flushed (used only where
    `v < DPT_STATIONARY`)."""
    return ftz(identical_div(ftz(v), _dpt_sub(Float32(1), v)))


def dpt_weights(lam: DptPtr, k: Int) -> List[Float32]:
    """The first `k` components' coefficients (`dpt_weight`), formed ONCE per call on the host and read by every
    cell (lane loop-audit-10: each cell divided them again, k quotients per cell, on both columns). A stationary
    or NaN component's word is never read."""
    var w = List[Float32](length=k if k > 0 else 1, fill=Float32(0))
    for l in range(k):  # driver-loop: over the map's components (n_dcs words)
        w[l] = dpt_weight(lam[unsafe_offset=l])
    return w^


@always_inline
def dpt_distance_cell(psi: DptPtr, lam: DptPtr, wts: DptPtr, stride: Int, k: Int, root: Int, x: Int) -> Float32:
    """The DPT distance of cell `x` to cell `root`: `psi` the n x stride row-major eigenvectors, `lam` the
    eigenvalues, `wts` their coefficients (`dpt_weights`), the first `k` components (k <= stride). Reads only;
    one cell per call."""
    var r = root * stride
    var p = x * stride
    var weighted = Float32(0)
    for l in range(k):  # the fold over the components, ascending (Scanpy's first generator)
        var v = lam[unsafe_offset=l]
        if v < DPT_STATIONARY:
            var c = wts[unsafe_offset=l]
            var t = _dpt_mul(c, _dpt_sub(psi[unsafe_offset=r + l], psi[unsafe_offset=p + l]))
            weighted = _dpt_add(weighted, _dpt_mul(t, t))
    var stationary = Float32(0)
    for l in range(k):  # the stationary components, ascending (Scanpy's second generator)
        var v = lam[unsafe_offset=l]
        if v >= DPT_STATIONARY:
            var d = _dpt_sub(psi[unsafe_offset=r + l], psi[unsafe_offset=p + l])
            stationary = _dpt_add(stationary, _dpt_mul(d, d))
    return identical_sqrt(_dpt_add(weighted, stationary))


@always_inline
def dpt_finite(d: Float32) -> Bool:
    """`d < inf` (Scanpy's `pseudotime < np.inf`): false for +inf and NaN."""
    return d < bitcast[DType.float32](UInt32(0x7F800000))


@always_inline
def dpt_max_step(m: Float32, d: Float32) -> Float32:
    """The running scale after distance `d`: the larger of `m` and a finite `d`; a non-finite `d` is skipped."""
    if dpt_finite(d) and d > m:
        return d
    return m


@always_inline
def dpt_max_pair(a: Float32, b: Float32) -> Float32:
    """Two partial scales folded (each finite or DPT_NO_SCALE): the larger."""
    return b if b > a else a


@always_inline
def dpt_scale(d: Float32, m: Float32) -> Float32:
    """The pseudotime of distance `d` under scale `m` (> 0 or 0; a caller refuses DPT_NO_SCALE): d / m, flushed.
    A non-finite `d` is +inf (returned as its word: inf / m = inf) or NaN, which comes back as the one quiet NaN
    word (audit-8, 2026-11-28: a NaN distance, from a non-finite eigenvector word of a map whose `embedding_`
    was set by hand, carried the sign and payload each vendor's arithmetic gave it), and with m = 0 (every
    finite distance is 0) a finite `d` gives that same word (0 / 0), so no vendor's NaN spelling reaches it."""
    if not dpt_finite(d):
        if (bitcast[DType.uint32](d) & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):  # NaN, by its bits
            return bitcast[DType.float32](UInt32(0x7FC00000))
        return d
    if m == Float32(0):
        return bitcast[DType.float32](UInt32(0x7FC00000))
    return ftz(identical_div(d, m))
