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

THE WORD (lane S10e). The cells of a problem are written once over the word W of pkpd/width_steps.mojo: DType.float32, or
DType.uint64, a binary64 in 64 bits. An instance holds no trace of the other. (nnls, below them, is float32.)

No launch, no allocation, no Python: the caller owns the point plan's words, the point's scratch (`lsq_point_scratch`:
T values, T tangents, the loss's three words) and the destination.
"""
from astro.math import as_atan
from checks.numerics import _nd_add, _nd_sub, _nd_mul
from core.atan_d64 import datan_pos
from core.width_words import uabs, ule, ulog1p, ult, unan, uneg, upos_inf
from optimize.linalg_body import PF, PI, opt_sqrt, opt_dot_strided
from optimize.width_vectors import wmax, wone, wzero
from pkpd.width_steps import WPtr, oa, om, onum, oq, os, osqrt
from usermodel.eval import um_header
from usermodel.point import um_point_load, um_point_forward, um_point_tangent, um_point_word
from usermodel.words import UH_SLOTS

#: float32's epsilon, 2^-23
comptime LSQ_EPS = Float32(1.1920928955078125e-07)


@always_inline
def lsq_eps[W: DType]() -> Scalar[W]:
    """The word's epsilon: LSQ_EPS, or 2^-52."""
    comptime if W == DType.uint64:
        return onum[W, 2.220446049250313e-16]()
    else:
        return rebind[Scalar[W]](LSQ_EPS)


#: a solve's status: a residual at the start is not finite (the entry refuses in scipy's words)
comptime LSQ_BAD_START = -2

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
#: the program's values at x stand where the last cost's terms left them (`LsqProblem.model_queue`): they are not made again
comptime LSQ_STANDING = 16


@always_inline
def lsq_at(address: Int) -> PF:
    """The words at the address of a list its owner keeps for the whole solve."""
    return PF(unsafe_from_address=address)


@always_inline
def lsq_ints_at(address: Int) -> PI:
    """The int32 words at the address of a list its owner keeps for the whole call."""
    return PI(unsafe_from_address=address)


@always_inline
def _atan[W: DType](z: Scalar[W]) -> Scalar[W]:
    """atan z, z >= 0."""
    comptime if W == DType.uint64:
        return rebind[Scalar[W]](datan_pos(rebind[UInt64](z)))
    else:
        return rebind[Scalar[W]](as_atan(rebind[Float32](z)))


@always_inline
def lsq_rho[W: DType, //](loss: Int, z: Scalar[W], rho: WPtr[W]):
    """scipy's loss functions of `least_squares.py`: rho, rho', rho'' at z into rho[0..2]."""
    var one = wone[W]()
    if loss == LOSS_HUBER:
        if ule(z, one):
            rho[unsafe_offset=0] = z
            rho[unsafe_offset=1] = one
            rho[unsafe_offset=2] = wzero[W]()
            return
        var root = osqrt(z)
        rho[unsafe_offset=0] = os(om(onum[W, 2.0](), root), one)
        rho[unsafe_offset=1] = oq(one, root)
        rho[unsafe_offset=2] = oq(om(onum[W, -0.5](), rho[unsafe_offset=1]), z)
        return
    if loss == LOSS_ARCTAN:
        var q = oa(one, om(z, z))
        rho[unsafe_offset=0] = _atan(z)
        rho[unsafe_offset=1] = oq(one, q)
        rho[unsafe_offset=2] = oq(om(onum[W, -2.0](), z), om(q, q))
        return
    var t = oa(one, z)
    if loss == LOSS_SOFT_L1:
        var root = osqrt(t)
        rho[unsafe_offset=0] = om(onum[W, 2.0](), os(root, one))
        rho[unsafe_offset=1] = oq(one, root)
        rho[unsafe_offset=2] = oq(om(onum[W, -0.5](), rho[unsafe_offset=1]), t)
        return
    rho[unsafe_offset=0] = ulog1p(z)  # LOSS_CAUCHY
    rho[unsafe_offset=1] = oq(one, t)
    rho[unsafe_offset=2] = oq(uneg(one), om(t, t))


@always_inline
def _point_residual[W: DType, //](pp: WPtr[W], scr: WPtr[W], x: WPtr[W], e: Int, y: WPtr[W], w: WPtr[W], flags: Int) -> Scalar[W]:
    """r_e at x: the program's word e (its values left in scr for the sweeps), less y_e, times the point's factor."""
    var r: Scalar[W]
    if (flags & LSQ_STANDING) != 0:
        r = um_point_word(pp, scr, e)
    else:
        um_point_load(pp, scr, x)
        r = um_point_forward(pp, scr, e)
    if (flags & LSQ_HAS_Y) != 0:
        r = os(r, y[unsafe_offset=e])
    if (flags & LSQ_HAS_W) != 0:
        r = om(w[unsafe_offset=e], r)
    return r


@always_inline
def lsq_point_scratch(slots: Int) -> Int:
    """The scratch words of one point of a point plan of T = `slots` compact words: T values, T tangents, the loss's
    three words of rho."""
    return 2 * slots + 3


@always_inline
def lsq_point_term[W: DType, //](pp: WPtr[W], scr: WPtr[W], x: WPtr[W], e: Int, y: WPtr[W], w: WPtr[W], flags: Int, loss: Int,
                                 f_scale: Scalar[W]) -> Scalar[W]:
    """Point e's term of the cost at x (module note); NaN when its residual is not finite (a NaN, or past the word's
    largest number). scr: the point's `lsq_point_scratch` words, its own."""
    return lsq_term_of(_point_residual(pp, scr, x, e, y, w, flags), loss, f_scale, scr.unsafe_offset(2 * um_header[W](pp, UH_SLOTS)))


@always_inline
def lsq_term_of[W: DType, //](r: Scalar[W], loss: Int, f_scale: Scalar[W], rho: WPtr[W]) -> Scalar[W]:
    """The term of the cost a residual makes; NaN when it is not finite. rho: three words of its own."""
    if not ult(uabs(r), upos_inf[W]()):
        return unan[W]()
    if loss == LOSS_LINEAR:
        return om(r, r)
    var u = oq(r, f_scale)
    lsq_rho(loss, om(u, u), rho)
    return rho[unsafe_offset=0]


@always_inline
def _loss_scale[W: DType, //](r: Scalar[W], loss: Int, f_scale: Scalar[W], rho: WPtr[W]) -> Scalar[W]:
    """scipy's `scale_for_robust_loss_function`: what a row of J is multiplied by; the residual's own factor is rho[1] over
    it. rho: three words of the row's own."""
    var u = oq(r, f_scale)
    var z = om(u, u)
    lsq_rho(loss, z, rho)
    # rho'' / f_scale^2 times r^2 is rho'' z
    return osqrt(wmax(oa(rho[unsafe_offset=1], om(onum[W, 2.0](), om(rho[unsafe_offset=2], z))), lsq_eps[W]()))


@always_inline
def lsq_row_scaled[W: DType, //](row: WPtr[W], n: Int, loss: Int, f_scale: Scalar[W], rho: WPtr[W], scaled_r: Bool):
    """A finished row [J | r] scaled for the loss; `scaled_r`: its residual too."""
    if loss == LOSS_LINEAR:
        return
    var s = _loss_scale(row[unsafe_offset=n], loss, f_scale, rho)
    for k in range(n):  # the unknowns
        row[unsafe_offset=k] = om(s, row[unsafe_offset=k])
    if scaled_r:
        row[unsafe_offset=n] = om(row[unsafe_offset=n], oq(rho[unsafe_offset=1], s))


@always_inline
def lsq_point_row[W: DType, //](pp: WPtr[W], scr: WPtr[W], x: WPtr[W], e: Int, n: Int, y: WPtr[W], w: WPtr[W], flags: Int, loss: Int,
                                f_scale: Scalar[W], row: WPtr[W]):
    """Row e of [J | r] at x into row[0 .. n] (module note). scr: the point's `lsq_point_scratch` words, its own."""
    var slots = um_header[W](pp, UH_SLOTS)
    var tan = scr.unsafe_offset(slots)
    var rho = scr.unsafe_offset(2 * slots)
    var r = _point_residual(pp, scr, x, e, y, w, flags)
    var s = wone[W]()
    var r_model = r
    if loss != LOSS_LINEAR:
        s = _loss_scale(r, loss, f_scale, rho)
        r_model = om(r, oq(rho[unsafe_offset=1], s))
    var weighted = (flags & LSQ_HAS_W) != 0
    for k in range(n):  # the unknowns: one forward-mode sweep each
        var d = um_point_tangent(pp, scr, tan, e, k)
        if weighted:
            d = om(w[unsafe_offset=e], d)
        if loss != LOSS_LINEAR:
            d = om(s, d)
        row[unsafe_offset=k] = d
    row[unsafe_offset=n] = r_model if (flags & LSQ_SCALED_R) != 0 else r


# ---------------------------------------------------------------- nnls with no more rows than columns
# A is m x n row major, m <= n (optimize/lsq_body.mojo `nnls_wide`). What the active-set loop asks of the data beside the
# passive set's factor (optimize/passive_qr.mojo), each one thread or task a row or a column; and the row of a reduction:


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
    """(b - A x)_i over the k passive columns (their numbers in `passive`, as they entered, their values in xp): every
    other column's x is 0."""
    var acc = b[unsafe_offset=i]
    for t in range(k):  # the passive columns, in their order
        acc = _nd_sub(acc, _nd_mul(A[unsafe_offset=i * n + Int(passive[unsafe_offset=t])], xp[unsafe_offset=t]))
    return acc


@always_inline
def nnls_column_dual(A: PF, r: PF, j: Int, m: Int, n: Int) -> Float32:
    """(A^T r)_j: column j against the residual, ascending."""
    return opt_dot_strided(A.unsafe_offset(j), n, r, m)


@always_inline
def nnls_gather_row(A: PF, b: PF, i: Int, n: Int, row: PF):
    """Row i of [A | b], n + 1 words."""
    for j in range(n):  # the columns
        row[unsafe_offset=j] = A[unsafe_offset=i * n + j]
    row[unsafe_offset=n] = b[unsafe_offset=i]


@always_inline
def lsq_block_sum[W: DType, //](src: WPtr[W], t: Int, count: Int) -> Scalar[W]:
    """Block t of THE SUM over `count` words at src: words t B .. min(count, (t + 1) B) - 1 added ascending,
    B = LSQ_SUM_BLOCK."""
    var acc = wzero[W]()
    var last = min(count, (t + 1) * LSQ_SUM_BLOCK)
    for i in range(t * LSQ_SUM_BLOCK, last):  # one block's words, ascending
        acc = oa(acc, src[unsafe_offset=i])
    return acc
