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
a stage's launch, optimize/lsq_drive_cells.mojo); every operation a seam of checks/numerics.mojo, sums ascending, over the
numbers of the solve's word W (lane S10e: core/width_num.mojo). No launch, no state."""
from core.width_num import Num, NumWords, nabs as opt_abs, neps, nfix, ninf as _nd_inf, nint
from optimize.lsq_drive_words import (
    DH_BENT, DH_DELTA, DH_PLANE, DH_P_B00, DH_P_B01, DH_P_B11, DH_P_G0, DH_P_G1, DH_P_GG, DH_P_SIZE, DH_P_TWO, DH_STATUS,
    DS_BOUNDED, DS_DAMP, DS_REGULARIZE, DV_C, DV_DIAG, DV_GH, DV_PH, DV_Q0, DV_Q1, dv_at,
)
from optimize.lsq_products import LsmrAsk
from optimize.lsq_steps import curve_of as _curve, least_on as _least_on
from optimize.width_numbers import (
    nadd as _nd_add, ndiv as _nd_div, ndot as opt_dot, nmax as opt_max, nmin as opt_min, nmul as _nd_mul, nsqrt as opt_sqrt, nsub as _nd_sub,
)
from pmx.words import pmx_jacobi_cs, pmx_jacobi_init, pmx_rotate_cols, pmx_rotate_rows

comptime _BORDER_TRIALS = 60


@fieldwise_init
struct LsmrSettings[W: DType](Copyable, Movable):
    """tr_solver and tr_options: `on` for 'lsmr'; maxiter 0 is LSMR's own, the unknowns or the residuals, whichever
    are fewer."""

    var on: Bool
    var damp: Scalar[Self.W]
    var atol: Scalar[Self.W]
    var btol: Scalar[Self.W]
    var conlim: Scalar[Self.W]
    var maxiter: Int
    var regularize: Bool


def lsmr_defaults[W: DType](on: Bool) -> LsmrSettings[W]:
    """scipy's: damp 0, atol and btol 1e-6, conlim 1e8, regularize."""
    var tol = nfix[W, 1e-6]().w
    return LsmrSettings[W](on, nint[W](0).w, tol, tol, nfix[W, 1e8]().w, 0, True)


def _asked[W: DType](t: LsmrSettings[W], own_iterations: Int) -> LsmrAsk[W]:
    """LSMR's own keywords; at most `own_iterations` where the caller gave no maxiter: the smaller side of the matrix scipy
    hands LSMR."""
    return LsmrAsk[W](t.atol, t.btol, t.conlim, t.maxiter if t.maxiter > 0 else max(own_iterations, 1))


@always_inline
def _border_tol[W: DType]() -> Num[W]:
    """How near the border a step counts as on it, in units of the radius, before it is put there exactly: 1e-6, and for binary64 1e-13. Between
    the two a step would be another point of the border than the least one, by as much."""
    comptime if W == DType.uint64:
        return nfix[W, 1e-13]()
    else:
        return nfix[W, 1e-6]()


@always_inline
def plane_step[W: DType](b: NumWords[W], g0: Num[W], g1: Num[W], delta: Num[W], dst: NumWords[W], own: NumWords[W]):
    """The least 1/2 y^T B y + g . y with |y| <= delta, B = b (2 x 2, no negative direction to rounding; used up) into
    dst (2 words). own: 8 words."""
    for i in range(2):  # small-loop(two)
        for j in range(2):  # small-loop(two)
            pmx_jacobi_init[W](b.raw(), own.raw(), 2, i, j)
    if b[1] != nint[W](0):
        var cs = pmx_jacobi_cs[W](b[0].w, b[3].w, b[1].w)
        for k in range(2):  # small-loop(two)
            pmx_rotate_cols[W](b.raw(), 2, k, 0, 1, cs[0], cs[1])
        for k in range(2):  # small-loop(two)
            pmx_rotate_rows[W](b.raw(), 2, k, 0, 1, cs[0], cs[1])
            pmx_rotate_cols[W](own.raw(), 2, k, 0, 1, cs[0], cs[1])
    var e = own.words_from(4)   # the two curvatures, at least 0, and the gradient along them
    var g = own.words_from(6)
    var size = nint[W](0)
    for k in range(2):  # small-loop(two)
        e[k] = opt_max(b[3 * k], nint[W](0))
        g[k] = _nd_add(_nd_mul(own[k], g0), _nd_mul(own[2 + k], g1))
        size = _nd_add(size, _nd_mul(g[k], g[k]))
    size = opt_sqrt(size)
    var lost = _nd_mul(neps[W](), opt_max(e[0], e[1]))
    dst[0] = nint[W](0)
    dst[1] = nint[W](0)
    if not (size > nint[W](0)):
        return
    var lower = nint[W](0)
    var upper = _nd_div(size, delta)  # there |y| <= delta, whatever the curvatures
    var shift = nint[W](0)
    if not (opt_min(e[0], e[1]) > lost):  # no step inside is told from rounding: the border
        shift = _nd_mul(nfix[W, 1e-3](), upper)
    var y0 = nint[W](0)
    var y1 = nint[W](0)
    var norm = nint[W](0)
    for _ in range(_BORDER_TRIALS):  # small-loop(a cap: the bounds close in)
        var s0 = _nd_add(e[0], shift)
        var s1 = _nd_add(e[1], shift)
        y0 = -_nd_div(g[0], s0)
        y1 = -_nd_div(g[1], s1)
        norm = opt_sqrt(_nd_add(_nd_mul(y0, y0), _nd_mul(y1, y1)))
        var over = _nd_sub(norm, delta)
        if shift == nint[W](0) and over <= nint[W](0):
            break  # the step inside
        if opt_abs(over) <= _nd_mul(_border_tol[W](), delta):
            break
        if over < nint[W](0):
            if shift <= lost:
                break  # inside at a shift that is rounding: g has nothing along the flat direction
            upper = shift
        else:
            lower = shift
        var slope = _nd_add(_nd_div(_nd_mul(y0, y0), s0), _nd_div(_nd_mul(y1, y1), s1))  # -|y| d|y| / dshift
        var next_ = _nd_add(shift, _nd_mul(_nd_div(_nd_mul(norm, norm), slope), _nd_div(over, delta)))
        if not (next_ > lower and next_ < upper):
            next_ = opt_max(_nd_mul(nfix[W, 1e-3](), upper), opt_sqrt(_nd_mul(lower, upper)))
        if next_ == shift:
            break
        shift = next_
    var keep = nint[W](1)
    if shift > nint[W](0) and norm > _nd_mul(nfix[W, 0.999](), delta):
        keep = _nd_div(delta, norm)  # on the border exactly (a shorter one is the least point inside, and stays)
    dst[0] = _nd_mul(keep, _nd_add(_nd_mul(own[0], y0), _nd_mul(own[1], y1)))
    dst[1] = _nd_mul(keep, _nd_add(_nd_mul(own[2], y0), _nd_mul(own[3], y1)))


# ---------------------------------------------------------------- the plane's stages (lane w1328)
# The plane, made once an iteration and solved at each radius, as cells over the solve's strip
# (optimize/lsq_drive_words.mojo), between which the column makes the products and LSMR's solve where the strip lies
# (optimize/lsq_drive.mojo `_plane_open`): in a GPU library thread 0 of one launch each. A cell of a solve that has ended
# does nothing. dogbox's Newton step by LSMR is `dog_top_cell`'s and `dog_newton_cell`'s (optimize/lsq_drive_cells.mojo).


@always_inline
def _plane_vec[W: DType](w: NumWords[W], n: Int, v: Int) -> NumWords[W]:
    return w.words_from(dv_at(n, v))


@always_inline
def plane_a_cell[W: DType](w: NumWords[W], n: Int):
    """The scaled gradient's size, and the plane's first direction."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var gh = _plane_vec(w, n, DV_GH)
    var q0 = _plane_vec(w, n, DV_Q0)
    var gg = opt_dot(gh, gh, n)
    var size = opt_sqrt(gg)
    w[DH_P_GG] = gg
    w[DH_P_SIZE] = size
    for k in range(n):  # small-loop(over the unknowns)
        q0[k] = _nd_div(gh[k], size) if size > nint[W](0) else nint[W](0)


@always_inline
def plane_b_cell[W: DType](w: NumWords[W], work: NumWords[W], n: Int, pairs_at: Int):
    """The ridge of trf's regularize (the product |J D g|^2 at `pairs_at` where it was asked for) and of LSMR's damp, and
    the diagonal block below the Jacobian."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var gh = _plane_vec(w, n, DV_GH)
    var diag = _plane_vec(w, n, DV_DIAG)
    var c = _plane_vec(w, n, DV_C)
    var bounded = w[DS_BOUNDED] != nint[W](0)
    var size = w[DH_P_SIZE]
    var delta = w[DH_DELTA]
    var ridge = nint[W](0)
    if w[DS_REGULARIZE] != nint[W](0) and size > nint[W](0):
        var a = _nd_mul(nfix[W, 0.5](), _curve(work[pairs_at], diag, bounded, gh, gh, n))
        var value = nint[W](0)
        _ = _least_on(a, -w[DH_P_GG], nint[W](0), _nd_div(delta, size), nint[W](0), value)
        ridge = -_nd_div(_nd_div(value, delta), delta)
    ridge = _nd_add(ridge, _nd_mul(w[DS_DAMP], w[DS_DAMP]))
    for k in range(n):  # small-loop(over the unknowns)
        c[k] = opt_sqrt(_nd_add(diag[k], ridge) if bounded else ridge)


@always_inline
def plane_c_cell[W: DType](w: NumWords[W], n: Int):
    """LSMR's step made the plane's second direction: what of it is not along the first, to one length."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var q0 = _plane_vec(w, n, DV_Q0)
    var q1 = _plane_vec(w, n, DV_Q1)
    var whole = opt_sqrt(opt_dot(q1, q1, n))
    for _ in range(2):  # small-loop(twice is enough)
        var along = opt_dot(q0, q1, n)
        for k in range(n):  # small-loop(over the unknowns)
            q1[k] = _nd_sub(q1[k], _nd_mul(along, q0[k]))
    var left = opt_sqrt(opt_dot(q1, q1, n))
    var two = left > _nd_mul(_nd_mul(nint[W](10 * n), neps[W]()), whole) and left < _nd_inf[W]()
    for k in range(n):  # small-loop(over the unknowns)
        q1[k] = _nd_div(q1[k], left) if two else nint[W](0)
    w[DH_P_TWO] = nint[W](1) if two else nint[W](0)


@always_inline
def plane_d_cell[W: DType](w: NumWords[W], work: NumWords[W], n: Int, pairs_at: Int):
    """The plane's 2 x 2 matrix from the products of its directions' images (at `pairs_at`), and the gradient in it."""
    if w[DH_STATUS] >= nint[W](0):
        return
    var gh = _plane_vec(w, n, DV_GH)
    var diag = _plane_vec(w, n, DV_DIAG)
    var q0 = _plane_vec(w, n, DV_Q0)
    var q1 = _plane_vec(w, n, DV_Q1)
    var bounded = w[DS_BOUNDED] != nint[W](0)
    w[DH_P_B00] = _curve(work[pairs_at], diag, bounded, q0, q0, n)
    w[DH_P_B01] = _curve(work[pairs_at + 1], diag, bounded, q0, q1, n)
    w[DH_P_B11] = _curve(work[pairs_at + 2], diag, bounded, q1, q1, n)
    w[DH_P_G0] = opt_dot(gh, q0, n)
    w[DH_P_G1] = opt_dot(gh, q1, n)


@always_inline
def plane_step_cell[W: DType](w: NumWords[W], n: Int):
    """The step of the radius DH_DELTA in the plane, into DV_PH; its image's square is not known (DH_BENT -1)."""
    if w[DH_STATUS] >= nint[W](0):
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
    b[3] = w[DH_P_B11] if w[DH_P_TWO] != nint[W](0) else w[DH_P_B00]
    plane_step(b, w[DH_P_G0], w[DH_P_G1], w[DH_DELTA], y, y.words_from(2))
    for k in range(n):  # small-loop(over the unknowns)
        ph[k] = _nd_add(_nd_mul(y[0], q0[k]), _nd_mul(y[1], q1[k]))
    w[DH_BENT] = nint[W](-1)
