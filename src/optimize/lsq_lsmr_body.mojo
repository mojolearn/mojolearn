# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""least_squares(tr_solver='lsmr') (lane w787; scipy/optimize/_lsq/trf.py and dogbox.py): the trust-region subproblem
without a factorization, for `lsq_trf` and `lsq_dogbox` (optimize/lsq_drive.mojo), which queue the plane's stages below
between the column's products and LSMR's solve (lane w1328: before, two host structs over host lists).

trf     the subproblem is solved in the plane of the scaled gradient and of LSMR's Gauss-Newton step (Byrd, Schnabel
        and Shultz, 1988; scipy's `solve_trust_region_2d`). With `regularize` the least squares get the term
        sqrt(-q / delta^2) I, q the model's value at its least point along the gradient inside the region.
dogbox  the Newton step over the free variables is LSMR's, in the variables divided by their scales.

LSMR and the products of J are the column's own device's (optimize/lsq_products.mojo; optimize/lsq_model.mojo `curves`);
its damping is the diagonal block below the Jacobian, which bounds put there anyway. A reduced model [R | Q^T r]
(optimize/lsq_body.mojo) gives it the products of the whole Jacobian, since Q is orthogonal. What stands here works on
vectors of n words and on the plane: its 2 x 2 matrix is split by one Jacobi rotation, and the multiplier that puts the
step on the border found by Newton's iteration on 1 / |p| - 1 / delta between bounds that shrink (scipy: the roots of a
quartic; the same point, since the matrix has no negative direction). Cells of every column (in a GPU library thread 0 of
a stage's launch, optimize/lsq_drive_cells.mojo); every operation a seam of checks/numerics.mojo, sums ascending. No
launch, no state."""
from checks.numerics import _nd_add, _nd_div, _nd_inf, _nd_mul, _nd_sub
from optimize.linalg_body import PF, opt_abs, opt_dot, opt_max, opt_min, opt_sqrt
from optimize.lsq_body import _curve, _least_on
from optimize.lsq_cells import LSQ_EPS
from optimize.lsq_drive_words import (
    DH_BENT, DH_DELTA, DH_PLANE, DH_P_B00, DH_P_B01, DH_P_B11, DH_P_G0, DH_P_G1, DH_P_GG, DH_P_SIZE, DH_P_TWO, DH_STATUS,
    DS_BOUNDED, DS_DAMP, DS_REGULARIZE, DV_C, DV_DIAG, DV_GH, DV_PH, DV_Q0, DV_Q1, dv_at,
)
from optimize.lsq_products import LsmrAsk
from optimize.simplex_body import VF
from pmx.words import pmx_jacobi_cs, pmx_jacobi_init, pmx_rotate_cols, pmx_rotate_rows

comptime _BORDER_TRIALS = 60


@fieldwise_init
struct LsmrSettings(Copyable, Movable):
    """tr_solver and tr_options: `on` for 'lsmr'; maxiter 0 is LSMR's own, the unknowns or the residuals, whichever
    are fewer."""

    var on: Bool
    var damp: Float32
    var atol: Float32
    var btol: Float32
    var conlim: Float32
    var maxiter: Int
    var regularize: Bool


def lsmr_defaults(on: Bool) -> LsmrSettings:
    """scipy's: damp 0, atol and btol 1e-6, conlim 1e8, regularize."""
    return LsmrSettings(on, Float32(0), Float32(1e-6), Float32(1e-6), Float32(1e8), 0, True)


def _asked(t: LsmrSettings, own_iterations: Int) -> LsmrAsk:
    """LSMR's own keywords; at most `own_iterations` where the caller gave no maxiter: the smaller side of the matrix scipy
    hands LSMR."""
    return LsmrAsk(t.atol, t.btol, t.conlim, t.maxiter if t.maxiter > 0 else max(own_iterations, 1))


@always_inline
def plane_step(b: PF, g0: Float32, g1: Float32, delta: Float32, dst: PF, own: PF):
    """The least 1/2 y^T B y + g . y with |y| <= delta, B = b (2 x 2, no negative direction to rounding; used up) into
    dst (2 words). own: 8 words."""
    for i in range(2):  # small-loop(two)
        for j in range(2):  # small-loop(two)
            pmx_jacobi_init(b, own, 2, i, j)
    if b[unsafe_offset=1] != Float32(0):
        var cs = pmx_jacobi_cs(b[unsafe_offset=0], b[unsafe_offset=3], b[unsafe_offset=1])
        for k in range(2):  # small-loop(two)
            pmx_rotate_cols(b, 2, k, 0, 1, cs[0], cs[1])
        for k in range(2):  # small-loop(two)
            pmx_rotate_rows(b, 2, k, 0, 1, cs[0], cs[1])
            pmx_rotate_cols(own, 2, k, 0, 1, cs[0], cs[1])
    var e = own.unsafe_offset(4)   # the two curvatures, at least 0, and the gradient along them
    var g = own.unsafe_offset(6)
    var size = Float32(0)
    for k in range(2):  # small-loop(two)
        e[unsafe_offset=k] = opt_max(b[unsafe_offset=3 * k], Float32(0))
        g[unsafe_offset=k] = _nd_add(_nd_mul(own[unsafe_offset=k], g0), _nd_mul(own[unsafe_offset=2 + k], g1))
        size = _nd_add(size, _nd_mul(g[unsafe_offset=k], g[unsafe_offset=k]))
    size = opt_sqrt(size)
    var lost = _nd_mul(LSQ_EPS, opt_max(e[unsafe_offset=0], e[unsafe_offset=1]))
    dst[unsafe_offset=0] = Float32(0)
    dst[unsafe_offset=1] = Float32(0)
    if not (size > Float32(0)):
        return
    var lower = Float32(0)
    var upper = _nd_div(size, delta)  # there |y| <= delta, whatever the curvatures
    var shift = Float32(0)
    if not (opt_min(e[unsafe_offset=0], e[unsafe_offset=1]) > lost):  # no step inside is told from rounding: the border
        shift = _nd_mul(Float32(1e-3), upper)
    var y0 = Float32(0)
    var y1 = Float32(0)
    var norm = Float32(0)
    for _ in range(_BORDER_TRIALS):  # small-loop(a cap: the bounds close in)
        var s0 = _nd_add(e[unsafe_offset=0], shift)
        var s1 = _nd_add(e[unsafe_offset=1], shift)
        y0 = -_nd_div(g[unsafe_offset=0], s0)
        y1 = -_nd_div(g[unsafe_offset=1], s1)
        norm = opt_sqrt(_nd_add(_nd_mul(y0, y0), _nd_mul(y1, y1)))
        var over = _nd_sub(norm, delta)
        if shift == Float32(0) and over <= Float32(0):
            break  # the step inside
        if opt_abs(over) <= _nd_mul(Float32(1e-6), delta):
            break
        if over < Float32(0):
            if shift <= lost:
                break  # inside at a shift that is rounding: g has nothing along the flat direction
            upper = shift
        else:
            lower = shift
        var slope = _nd_add(_nd_div(_nd_mul(y0, y0), s0), _nd_div(_nd_mul(y1, y1), s1))  # -|y| d|y| / dshift
        var next_ = _nd_add(shift, _nd_mul(_nd_div(_nd_mul(norm, norm), slope), _nd_div(over, delta)))
        if not (next_ > lower and next_ < upper):
            next_ = opt_max(_nd_mul(Float32(1e-3), upper), opt_sqrt(_nd_mul(lower, upper)))
        if next_ == shift:
            break
        shift = next_
    var keep = Float32(1)
    if shift > Float32(0) and norm > _nd_mul(Float32(0.999), delta):
        keep = _nd_div(delta, norm)  # on the border exactly (a shorter one is the least point inside, and stays)
    dst[unsafe_offset=0] = _nd_mul(keep, _nd_add(_nd_mul(own[unsafe_offset=0], y0), _nd_mul(own[unsafe_offset=1], y1)))
    dst[unsafe_offset=1] = _nd_mul(keep, _nd_add(_nd_mul(own[unsafe_offset=2], y0), _nd_mul(own[unsafe_offset=3], y1)))


# ---------------------------------------------------------------- the plane's stages (lane w1328)
# The plane, made once an iteration and solved at each radius, as cells over the solve's strip
# (optimize/lsq_drive_words.mojo), between which the column makes the products and LSMR's solve where the strip lies
# (optimize/lsq_drive.mojo `_plane_open`): in a GPU library thread 0 of one launch each. A cell of a solve that has ended
# does nothing. dogbox's Newton step by LSMR is `dog_top_cell`'s and `dog_newton_cell`'s (optimize/lsq_drive_cells.mojo).


@always_inline
def _plane_vec(w: VF, n: Int, v: Int) -> VF:
    return w.words_from(dv_at(n, v))


@always_inline
def plane_a_cell(w: VF, n: Int):
    """The scaled gradient's size, and the plane's first direction."""
    if w[DH_STATUS] >= Float32(0):
        return
    var gh = _plane_vec(w, n, DV_GH)
    var q0 = _plane_vec(w, n, DV_Q0)
    var gg = opt_dot(gh.raw(), gh.raw(), n)
    var size = opt_sqrt(gg)
    w[DH_P_GG] = gg
    w[DH_P_SIZE] = size
    for k in range(n):  # small-loop(over the unknowns)
        q0[k] = _nd_div(gh[k], size) if size > Float32(0) else Float32(0)


@always_inline
def plane_b_cell(w: VF, work: VF, n: Int, pairs_at: Int):
    """The ridge of trf's regularize (the product |J D g|^2 at `pairs_at` where it was asked for) and of LSMR's damp, and
    the diagonal block below the Jacobian."""
    if w[DH_STATUS] >= Float32(0):
        return
    var gh = _plane_vec(w, n, DV_GH)
    var diag = _plane_vec(w, n, DV_DIAG)
    var c = _plane_vec(w, n, DV_C)
    var bounded = w[DS_BOUNDED] != Float32(0)
    var size = w[DH_P_SIZE]
    var delta = w[DH_DELTA]
    var ridge = Float32(0)
    if w[DS_REGULARIZE] != Float32(0) and size > Float32(0):
        var a = _nd_mul(Float32(0.5), _curve(work[pairs_at], diag.raw(), bounded, gh.raw(), gh.raw(), n))
        var value = Float32(0)
        _ = _least_on(a, -w[DH_P_GG], Float32(0), _nd_div(delta, size), Float32(0), value)
        ridge = -_nd_div(_nd_div(value, delta), delta)
    ridge = _nd_add(ridge, _nd_mul(w[DS_DAMP], w[DS_DAMP]))
    for k in range(n):  # small-loop(over the unknowns)
        c[k] = opt_sqrt(_nd_add(diag[k], ridge) if bounded else ridge)


@always_inline
def plane_c_cell(w: VF, n: Int):
    """LSMR's step made the plane's second direction: what of it is not along the first, to one length."""
    if w[DH_STATUS] >= Float32(0):
        return
    var q0 = _plane_vec(w, n, DV_Q0)
    var q1 = _plane_vec(w, n, DV_Q1)
    var whole = opt_sqrt(opt_dot(q1.raw(), q1.raw(), n))
    for _ in range(2):  # small-loop(twice is enough)
        var along = opt_dot(q0.raw(), q1.raw(), n)
        for k in range(n):  # small-loop(over the unknowns)
            q1[k] = _nd_sub(q1[k], _nd_mul(along, q0[k]))
    var left = opt_sqrt(opt_dot(q1.raw(), q1.raw(), n))
    var two = left > _nd_mul(_nd_mul(Float32(10 * n), LSQ_EPS), whole) and left < _nd_inf()
    for k in range(n):  # small-loop(over the unknowns)
        q1[k] = _nd_div(q1[k], left) if two else Float32(0)
    w[DH_P_TWO] = Float32(1) if two else Float32(0)


@always_inline
def plane_d_cell(w: VF, work: VF, n: Int, pairs_at: Int):
    """The plane's 2 x 2 matrix from the products of its directions' images (at `pairs_at`), and the gradient in it."""
    if w[DH_STATUS] >= Float32(0):
        return
    var gh = _plane_vec(w, n, DV_GH)
    var diag = _plane_vec(w, n, DV_DIAG)
    var q0 = _plane_vec(w, n, DV_Q0)
    var q1 = _plane_vec(w, n, DV_Q1)
    var bounded = w[DS_BOUNDED] != Float32(0)
    w[DH_P_B00] = _curve(work[pairs_at], diag.raw(), bounded, q0.raw(), q0.raw(), n)
    w[DH_P_B01] = _curve(work[pairs_at + 1], diag.raw(), bounded, q0.raw(), q1.raw(), n)
    w[DH_P_B11] = _curve(work[pairs_at + 2], diag.raw(), bounded, q1.raw(), q1.raw(), n)
    w[DH_P_G0] = opt_dot(gh.raw(), q0.raw(), n)
    w[DH_P_G1] = opt_dot(gh.raw(), q1.raw(), n)


@always_inline
def plane_step_cell(w: VF, n: Int):
    """The step of the radius DH_DELTA in the plane, into DV_PH; its image's square is not known (DH_BENT -1)."""
    if w[DH_STATUS] >= Float32(0):
        return
    var q0 = _plane_vec(w, n, DV_Q0)
    var q1 = _plane_vec(w, n, DV_Q1)
    var ph = _plane_vec(w, n, DV_PH)
    var b = w.words_from(DH_PLANE)
    var y = b.words_from(4)
    b[0] = w[DH_P_B00]
    b[1] = w[DH_P_B01]
    b[2] = w[DH_P_B01]
    # (one direction: the other has no gradient, any curvature does)
    b[3] = w[DH_P_B11] if w[DH_P_TWO] != Float32(0) else w[DH_P_B00]
    plane_step(b.raw(), w[DH_P_G0], w[DH_P_G1], w[DH_DELTA], y.raw(), y.words_from(2).raw())
    for k in range(n):  # small-loop(over the unknowns)
        ph[k] = _nd_add(_nd_mul(y[0], q0[k]), _nd_mul(y[1], q1[k]))
    w[DH_BENT] = Float32(-1)


