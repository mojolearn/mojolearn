# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The scalar steps of one Lanczos step (lane cpu2-l8-decomp, 2026-10-04),
shared by the device route (x_decomp/lanczos_dev.mojo) and its host twin
(x_decomp/lanczos_host.mojo) so the two give the same words: every value
through the cells' flush-to-zero arithmetic (x_decomp/cells.mojo `add`,
`sub`, `mul`, `div0`, `sqrt0`, correctly rounded under IDENTICAL), the
products through the kit's gemm. No device code: both bindings import it."""
from x_decomp.cells import add, div0, mul, sqrt0, sub
from checks.numerics import ftz


@always_inline
def lz_alpha(prev: Float32, c: Float32, second: Bool) -> Float32:
    """alpha_j after a Gram-Schmidt pass: c[j] on the first pass, the
    running alpha plus c[j] on the second (float32, one rounding)."""
    if second:
        return add(prev, c)
    return ftz(c)


@always_inline
def lz_w(w: Float32, t: Float32) -> Float32:
    """w - Q^T c, one value."""
    return sub(w, t)


@always_inline
def lz_beta(dot: Float32) -> Float32:
    """beta_j = sqrt(max(w . w, 0)) (0 for a NaN dot)."""
    return sqrt0(dot)


#: The breakdown rule (lane nf-leftovers, 2026-12-02; the rule
#: r17-diffmap-lanczos gave the spectral Lanczos, one rule on every column).
#: Before, a step stopped the whole solve when beta_j <= 1e-30 max(1, |alpha_j|):
#: an absolute test (the `1` made it depend on the matrix's scale), and a stop
#: at an invariant subspace returned the Ritz values found so far, so a
#: direction q_0 did not reach (a repeated eigenvalue's second vector) was
#: never seen. Now beta_j is kept only when it is above LZ_BREAK_REL times the
#: step's own scale max(|alpha_j|, beta_{j-1}) (||A q_j|| to within sqrt 3, no
#: extra product); below it w is rounding noise of an invariant subspace, beta_j
#: is stored as an exact 0 (T decouples there) and q_{j+1} is the fixed
#: breakdown vector `lz_break_word(LZ_BREAK_SALT + j + 1, i)` orthogonalized
#: twice against q_0 .. q_j and normalized. Only an exhausted basis (that
#: vector inside span(Q)) stops, with beta_j = LZ_EXHAUSTED.
#: The step's two Gram-Schmidt passes were already there. Above the threshold the
#: second pass leaves q_{j+1} orthogonal to eps + eps^2 ||A q_j|| / beta_j
#: (about 1.4e-5 at the threshold), and truncating a beta below it moves a Ritz
#: value by at most 1e-9 of the scale, 100 times inside the 1e-7 residual test.
comptime LZ_BREAK_REL = Float32(1e-9)
#: The breakdown vector's orthogonalized norm below which the basis is exhausted
#: (the fixed vector has norm about 0.29 sqrt(n); the spectral rule's 1e-6).
comptime LZ_EXHAUST_NORM = Float32(1e-6)
#: beta_j's word for an exhausted basis: the drivers stop there, and T never
#: reads it (T takes betas 0 .. j - 2 of a j-step basis).
comptime LZ_EXHAUSTED = Float32(-1)
#: The breakdown vector's salt (`spectral/.../lanczos.mojo` LANCZOS_BREAKDOWN_SALT).
comptime LZ_BREAK_SALT = UInt64(0xD1B54A32D192ED03)
#: The top-k solves' residual test and basis limit (`kpca_owner.mojo` `_lanczos_top`, `mani_decomp_run.mojo`
#: `mani_lanczos_top`): the largest residual over the largest eigenvalue below which float32 has nothing left to
#: gain, and the most basis vectors.
comptime LZ_TOP_TOL = 1e-7
comptime LZ_TOP_MAX_BASIS = 600


def lz_top_width(n: Int, nc: Int) -> Int:
    """The first round's basis: ARPACK's default ncv, max(2 k + 1, 20), at most n."""
    return min(n, max(2 * nc + 1, 20))


def lz_top_cap(n: Int, nc: Int, max_iter: Int) -> Int:
    """The basis limit of a top-k solve of `max_iter` rounds (scikit-learn's max_iter, ARPACK's maxiter; 0: None, no
    limit of the caller's own). A round takes the Lanczos steps up to the current basis width and makes the Ritz test;
    the next one doubles the width. Read as a width before the solve, so the solve's loop tests nothing new. One call
    per solve."""
    var most = min(n, LZ_TOP_MAX_BASIS)
    if max_iter <= 0:
        return most
    var width = min(most, lz_top_width(n, nc))
    var left = max_iter - 1
    while left > 0 and width < most:  # small-loop(the doublings up to 600 basis vectors: at most five)
        width = min(most, 2 * width)
        left -= 1
    return width


def lz_top_tol(tol: Float64) -> Float64:
    """The residual test of a stated tol: a larger one stops earlier; 0 (ARPACK's machine precision) and anything
    under float32's reach is LZ_TOP_TOL. One call per solve."""
    return tol if tol > LZ_TOP_TOL else LZ_TOP_TOL


@always_inline
def lz_kept(beta: Float32, alpha: Float32, beta_prev: Float32) -> Float32:
    """beta_j as stored: beta, or an exact 0 at a breakdown (beta <=
    LZ_BREAK_REL max(|alpha_j|, beta_{j-1}); beta_{-1} = 0)."""
    var a = abs(ftz(alpha))
    var m = a if a > beta_prev else beta_prev
    if beta > mul(LZ_BREAK_REL, m):
        return beta
    return Float32(0)


@always_inline
def lz_inv(kept: Float32) -> Float32:
    """1 / beta_j, or 0 at a breakdown (q_{j+1} is then the breakdown
    vector, written after the step)."""
    if kept > Float32(0):
        return div0(Float32(1), kept)
    return Float32(0)


@always_inline
def lz_break_word(seed: UInt64, i: Int) -> Float32:
    """The breakdown vector's element i: the splitmix hash of (seed, i), the
    top 24 bits minus 2^23, times 2^-24 (exact, in [-0.5, 0.5); the spectral
    `lanczos_breakdown_kernel` words)."""
    var z = seed * UInt64(0x9E3779B97F4A7C15) + UInt64(i) + UInt64(1)
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    z = z ^ (z >> 31)
    var top = Int32(Int((z >> 40) & UInt64(0xFFFFFF))) - Int32(8388608)
    return Float32(top) * Float32(5.9604644775390625e-08)


@always_inline
def lz_break_inv(dot: Float32) -> Float32:
    """1 / ||u|| for the orthogonalized breakdown vector u (dot = u . u), or 0
    when the basis is exhausted (||u|| <= LZ_EXHAUST_NORM)."""
    var b = sqrt0(dot)
    if b > LZ_EXHAUST_NORM:
        return div0(Float32(1), b)
    return Float32(0)


@always_inline
def lz_q(w: Float32, s: Float32) -> Float32:
    """q_{j+1} = w / beta as w times 1 / beta (the kit's `scale` cell)."""
    return mul(w, s)
