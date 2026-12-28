# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CELLS OF A LEAST-SQUARES PROBLEM, ONE DATA POINT AT A TIME (lane w749b, 2026-12-23; AGENTS.md part 2 "a GPU
request is never silently served on the CPU"): what one device thread or one host task computes for ONE residual of
scipy.optimize's least_squares and curve_fit. The device kernels (optimize/lsq_device.mojo) and their host twin
(optimize/lsq_point.mojo) call these same cells in the same order, so the two columns write the same words.

  lsq_point_term   the residual r_e = T (program_e(x) - y_e) of point e and its TERM of the cost: r_e^2 under the
                   linear loss, rho((r_e / f_scale)^2) under a robust one (the cost is half the terms' sum, times
                   f_scale^2 with a loss). A residual that is not finite gives a NaN term, so the sum says it.
  lsq_point_row    row e of [J | r]: the derivatives of r_e along the n unknowns (one forward-mode sweep each,
                   usermodel/point.mojo) and r_e, scaled for the loss as scipy's
                   `scale_for_robust_loss_function` scales them (J's row by sqrt(rho' + 2 rho'' z), r by
                   rho' over it), or r_e as it is for the answer's `fun`.
  lsq_block_sum    one block of a sum: `block` consecutive words added in ascending order. The blocks' sums are
                   summed the same way, level after level (THE SUM below).
  lsq_rho          scipy's loss functions (rho, rho', rho'').

THE SUM of m terms (the cost of a trial point) has ONE order on every column: the terms in blocks of LSQ_SUM_BLOCK
consecutive words, each block added ascending by one thread or task; the blocks' sums in blocks again, until at most
LSQ_SUM_BLOCK words are left, which the caller adds ascending. It is fixed by m alone.

T is none or one factor a point (curve_fit's sigma as one number or one a point). A full covariance matrix couples
the points and is not a cell of one point: optimize/lsq_whole.mojo.

No launch, no allocation, no Python: the caller owns the point plan's words, the point's scratch (`lsq_point_scratch`:
T values, T tangents, the loss's three words) and the destination.
"""
from astro.math import as_atan
from checks.numerics import _nd_add, _nd_sub, _nd_mul, _nd_div, _nd_nan, identical_log1p, ftz
from optimize.linalg_body import PF, PI, opt_abs, opt_sqrt, opt_max, opt_dot_strided
from usermodel.eval import um_header
from usermodel.point import um_point_load, um_point_forward, um_point_tangent
from usermodel.words import UH_SLOTS

#: float32's epsilon, 2^-23
comptime LSQ_EPS = Float32(1.1920928955078125e-07)

comptime LOSS_LINEAR = 0
comptime LOSS_SOFT_L1 = 1
comptime LOSS_HUBER = 2
comptime LOSS_CAUCHY = 3
comptime LOSS_ARCTAN = 4

comptime WEIGHT_NONE = 0
comptime WEIGHT_ROWS = 1   # one factor a residual (1 / sigma)
comptime WEIGHT_LOWER = 2  # L of the covariance L L^T, solved against (m x m, row-major)

#: the words one thread or task adds (THE SUM); a constant of the order, the same on every column
comptime LSQ_SUM_BLOCK = 256

#: a point's flags (`lsq_point_term`, `lsq_point_row`)
comptime LSQ_HAS_Y = 1      # the data y is subtracted (curve_fit)
comptime LSQ_HAS_W = 2      # one factor a point (WEIGHT_ROWS)
comptime LSQ_SCALED_R = 4   # `lsq_point_row` writes r scaled for the loss (the model's), else r itself
comptime LSQ_LOWER = 8      # the triangle of a covariance is solved against the rows (optimize/lsq_whole.mojo)


@always_inline
def lsq_at(address: Int) -> PF:
    """The words at the address of a list its owner keeps for the whole solve."""
    return PF(unsafe_from_address=address)


@always_inline
def lsq_ints_at(address: Int) -> PI:
    """The int32 words at the address of a list its owner keeps for the whole call."""
    return PI(unsafe_from_address=address)


@always_inline
def lsq_rho(loss: Int, z: Float32, rho: PF):
    """scipy's loss functions of `least_squares.py`: rho, rho', rho'' at z into rho[0..2]."""
    if loss == LOSS_HUBER:
        if z <= Float32(1):
            rho[unsafe_offset=0] = z
            rho[unsafe_offset=1] = Float32(1)
            rho[unsafe_offset=2] = Float32(0)
            return
        var root = opt_sqrt(z)
        rho[unsafe_offset=0] = _nd_sub(_nd_mul(Float32(2), root), Float32(1))
        rho[unsafe_offset=1] = _nd_div(Float32(1), root)
        rho[unsafe_offset=2] = _nd_div(_nd_mul(Float32(-0.5), rho[unsafe_offset=1]), z)
        return
    if loss == LOSS_ARCTAN:
        var q = _nd_add(Float32(1), _nd_mul(z, z))
        rho[unsafe_offset=0] = as_atan(z)
        rho[unsafe_offset=1] = _nd_div(Float32(1), q)
        rho[unsafe_offset=2] = _nd_div(_nd_mul(Float32(-2), z), _nd_mul(q, q))
        return
    var t = _nd_add(Float32(1), z)
    if loss == LOSS_SOFT_L1:
        var root = opt_sqrt(t)
        rho[unsafe_offset=0] = _nd_mul(Float32(2), _nd_sub(root, Float32(1)))
        rho[unsafe_offset=1] = _nd_div(Float32(1), root)
        rho[unsafe_offset=2] = _nd_div(_nd_mul(Float32(-0.5), rho[unsafe_offset=1]), t)
        return
    rho[unsafe_offset=0] = ftz(identical_log1p(z))  # LOSS_CAUCHY
    rho[unsafe_offset=1] = _nd_div(Float32(1), t)
    rho[unsafe_offset=2] = _nd_div(Float32(-1), _nd_mul(t, t))


@always_inline
def _point_residual(pp: PF, scr: PF, x: PF, e: Int, y: PF, w: PF, flags: Int) -> Float32:
    """r_e at x: the program's word e (its values left in scr for the sweeps), less y_e, times the point's factor."""
    um_point_load(pp, scr, x)
    var r = um_point_forward(pp, scr, e)
    if (flags & LSQ_HAS_Y) != 0:
        r = _nd_sub(r, y[unsafe_offset=e])
    if (flags & LSQ_HAS_W) != 0:
        r = _nd_mul(w[unsafe_offset=e], r)
    return r


@always_inline
def lsq_point_scratch(slots: Int) -> Int:
    """The scratch words of one point of a point plan of T = `slots` compact words: T values, T tangents, the loss's
    three words of rho."""
    return 2 * slots + 3


@always_inline
def lsq_point_term(pp: PF, scr: PF, x: PF, e: Int, y: PF, w: PF, flags: Int, loss: Int, f_scale: Float32) -> Float32:
    """Point e's term of the cost at x (module note); NaN when its residual is not finite (a NaN, or past float32's
    largest number). scr: the point's `lsq_point_scratch` words, its own."""
    return lsq_term_of(_point_residual(pp, scr, x, e, y, w, flags), loss, f_scale, scr.unsafe_offset(2 * um_header(pp, UH_SLOTS)))


@always_inline
def lsq_term_of(r: Float32, loss: Int, f_scale: Float32, rho: PF) -> Float32:
    """The term of the cost a residual makes; NaN when it is not finite. rho: three words of its own."""
    if not (opt_abs(r) <= Float32(3.4028234663852886e+38)):
        return _nd_nan()
    if loss == LOSS_LINEAR:
        return _nd_mul(r, r)
    var u = _nd_div(r, f_scale)
    lsq_rho(loss, _nd_mul(u, u), rho)
    return rho[unsafe_offset=0]


@always_inline
def _loss_scale(r: Float32, loss: Int, f_scale: Float32, rho: PF) -> Float32:
    """scipy's `scale_for_robust_loss_function`: what a row of J is multiplied by; the residual's own factor is rho[1] over
    it. rho: three words of the row's own."""
    var u = _nd_div(r, f_scale)
    var z = _nd_mul(u, u)
    lsq_rho(loss, z, rho)
    # rho'' / f_scale^2 times r^2 is rho'' z
    return opt_sqrt(opt_max(_nd_add(rho[unsafe_offset=1], _nd_mul(Float32(2), _nd_mul(rho[unsafe_offset=2], z))), LSQ_EPS))


@always_inline
def lsq_row_scaled(row: PF, n: Int, loss: Int, f_scale: Float32, rho: PF, scaled_r: Bool):
    """A finished row [J | r] scaled for the loss; `scaled_r`: its residual too."""
    if loss == LOSS_LINEAR:
        return
    var s = _loss_scale(row[unsafe_offset=n], loss, f_scale, rho)
    for k in range(n):  # the unknowns
        row[unsafe_offset=k] = _nd_mul(s, row[unsafe_offset=k])
    if scaled_r:
        row[unsafe_offset=n] = _nd_mul(row[unsafe_offset=n], _nd_div(rho[unsafe_offset=1], s))


@always_inline
def lsq_point_row(pp: PF, scr: PF, x: PF, e: Int, n: Int, y: PF, w: PF, flags: Int, loss: Int, f_scale: Float32,
                  row: PF):
    """Row e of [J | r] at x into row[0 .. n] (module note). scr: the point's `lsq_point_scratch` words, its own."""
    var slots = um_header(pp, UH_SLOTS)
    var tan = scr.unsafe_offset(slots)
    var rho = scr.unsafe_offset(2 * slots)
    var r = _point_residual(pp, scr, x, e, y, w, flags)
    var s = Float32(1)
    var r_model = r
    if loss != LOSS_LINEAR:
        s = _loss_scale(r, loss, f_scale, rho)
        r_model = _nd_mul(r, _nd_div(rho[unsafe_offset=1], s))
    var weighted = (flags & LSQ_HAS_W) != 0
    for k in range(n):  # the unknowns: one forward-mode sweep each
        var d = um_point_tangent(pp, scr, tan, e, k)
        if weighted:
            d = _nd_mul(w[unsafe_offset=e], d)
        if loss != LOSS_LINEAR:
            d = _nd_mul(s, d)
        row[unsafe_offset=k] = d
    row[unsafe_offset=n] = r_model if (flags & LSQ_SCALED_R) != 0 else r


# ---------------------------------------------------------------- nnls with no more rows than columns
# A is m x n row major, m <= n (optimize/lsq_body.mojo `nnls_wide`). The active-set loop asks the data four things,
# each one thread or task a row or a column:


@always_inline
def nnls_column_norm(A: PF, j: Int, m: Int, n: Int) -> Float32:
    """|A_j|_2, the squares added in ascending row order."""
    var acc = Float32(0)
    for i in range(m):  # one column's rows, ascending
        var v = A[unsafe_offset=i * n + j]
        acc = _nd_add(acc, _nd_mul(v, v))
    return opt_sqrt(acc)


#: The numbers of b one part of |b|^2 adds (lane w922): a unit each, the parts then added in their order, on every column. It is
#: the grain of the sum, not a threshold: no route, kernel or method is chosen by it, and every m is cut the same way (up to
#: this many numbers there is one part, so the sum is then the plain ascending one). Its size is a cost: a device thread's
#: chain of 512 dependent additions takes a few microseconds, less than the launch around it, and what the host adds up and
#: reads back is a 512th of b; from 128 to 2048 either cost stays small beside the launch, for any b
comptime NNLS_SIZE_PART = 512


@always_inline
def nnls_size_part(b: PF, t: Int, m: Int) -> Float32:
    """Part t of b's m squares, ascending."""
    var at = t * NNLS_SIZE_PART
    return opt_dot_strided(b.unsafe_offset(at), 1, b.unsafe_offset(at), min(NNLS_SIZE_PART, m - at))


@always_inline
def nnls_row_residual(A: PF, b: PF, passive: PI, xp: PF, k: Int, i: Int, n: Int) -> Float32:
    """(b - A x)_i over the k passive columns (their numbers ascending in `passive`, their values in xp): every other
    column's x is 0."""
    var acc = b[unsafe_offset=i]
    for t in range(k):  # the passive columns, ascending
        acc = _nd_sub(acc, _nd_mul(A[unsafe_offset=i * n + Int(passive[unsafe_offset=t])], xp[unsafe_offset=t]))
    return acc


@always_inline
def nnls_column_dual(A: PF, r: PF, j: Int, m: Int, n: Int) -> Float32:
    """(A^T r)_j: column j against the residual, ascending."""
    return opt_dot_strided(A.unsafe_offset(j), n, r, m)


@always_inline
def nnls_gather_row(A: PF, b: PF, passive: PI, k: Int, i: Int, m: Int, n: Int, row: PF):
    """Row i of the passive set's system [A_P | b], k + 1 words; row m, one past A's last, is zeros (it makes the
    system tall enough for the QR when the passive set has as many columns as A has rows, and changes no R)."""
    if i >= m:
        for t in range(k + 1):  # the zero row
            row[unsafe_offset=t] = Float32(0)
        return
    for t in range(k):  # the passive columns, ascending
        row[unsafe_offset=t] = A[unsafe_offset=i * n + Int(passive[unsafe_offset=t])]
    row[unsafe_offset=k] = b[unsafe_offset=i]


@always_inline
def lsq_block_sum(src: PF, t: Int, count: Int) -> Float32:
    """Block t of THE SUM over `count` words at src: words t B .. min(count, (t + 1) B) - 1 added ascending,
    B = LSQ_SUM_BLOCK."""
    var acc = Float32(0)
    var last = min(count, (t + 1) * LSQ_SUM_BLOCK)
    for i in range(t * LSQ_SUM_BLOCK, last):  # one block's words, ascending
        acc = _nd_add(acc, src[unsafe_offset=i])
    return acc
