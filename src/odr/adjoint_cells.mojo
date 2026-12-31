# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENT of a number in the data of an orthogonal distance regression, one function a launch, by the implicit function theorem
(docs/families/odr.md derives it). At the solution half the gradient of the sum of squares is 0 in the free parameters and corrections z:
g(z; data) = 0, so a gradient zb in z gives H lam = zb with H = dg/dz, the WHOLE Hessian, and -(dg/ddata)' lam in the data. H has the shape of
the solver's matrix: a block of the parameters, and one of each observation's corrections.

  OC_CURVE   observation i's blocks, J_i' We J_i + (0, Wd) + sum over l of (We eps)_l (the Hessian of f_l), and its corrections taken out
  OC_SOLVE   lam of the parameters
  OC_PULL    lam of observation i's corrections, and its part of the gradient in y, x, args and the weights

The Jacobians and the elimination are in float64. The second derivatives of the program are usermodel/eval.mojo's reverse pass and that pass
differentiated along a direction, over its float32 plan (`one`: the unit's float32 words): they stand beside We eps, which is small where a
model fits. A model that calls functions of the library has its pull and no such pass: they are differences of two pulls, asked and replayed
(`adjoint_asked_cell`; odr/asked.mojo). No allocation, no state."""
from cholesky.chol_cell import chol_backward_d64, chol_factor_d64, chol_forward_d64
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfma, dfrom_f32, dgt, dmax, dmul, dneg, dsub, dto_f32,
)
from odr.cells import PW, odr_row, oh
from odr.words import (
    OC_CURVE, OC_SOLVE, OH_F, OH_FB, OH_FD, OH_FD_STEP, OH_LD, OH_LD_STEP, OH_LE, OH_LE_STEP, OH_M, OH_N, OH_NARGS, OH_P, OH_Q, OH_V,
    WF_DIAGONAL, WF_DIAGONALS, WF_NONE, WF_NUMBER, WF_POINTS,
)
from optimize.points_asked_cells import EV_ASK, pa_begin, pa_forward, pa_rounded
from optimize.quad_words import QuadArgs
from usermodel.arith import UF32P
from usermodel.eval import um_backward, um_forward, um_header, um_hessian_product
from usermodel.words import UH_OUT, UH_SLOTS


@always_inline
def curve_words(p: Int) -> Int:
    """One observation's block for the parameters: the lower triangle, the right-hand side, and whether its corrections have no minimum."""
    return p * (p + 1) // 2 + p + 1


@always_inline
def grad_weight_words(form: Int, k: Int) -> Int:
    """The numbers one observation gives the gradient in a weight of `form` (odr/words.mojo WF_*)."""
    if form == WF_NONE:
        return 0
    if form == WF_NUMBER:
        return 1
    if form == WF_DIAGONAL or form == WF_DIAGONALS or form == WF_POINTS:
        return k
    return k * k


@always_inline
def _times(l: PW, k: Int, v: PW, work: PW, dst: PW):
    """L L' v into dst; `work` k words."""
    for c in range(k):  # L' v
        var s = D64_ZERO
        for b in range(k):  # the rows
            s = dfma(l[unsafe_offset=b * k + c], v[unsafe_offset=b], s)
        work[unsafe_offset=c] = s
    for r in range(k):  # L of it
        var s = D64_ZERO
        for c in range(k):  # the columns
            s = dfma(l[unsafe_offset=r * k + c], work[unsafe_offset=c], s)
        dst[unsafe_offset=r] = s


@always_inline
def _seeded(plan: UF32P, one: UF32P, seeds: PW, q: Int):
    """The adjoints of every value of the evaluation in `one` from the answer's, `seeds`."""
    var slots = um_header(plan, UH_SLOTS)
    for e in range(slots):  # every adjoint starts at zero
        one[unsafe_offset=slots + e] = Float32(0.0)
    var answer = slots + um_header(plan, UH_OUT)
    for l in range(q):  # the response
        one[unsafe_offset=answer + l] = dto_f32(seeds[unsafe_offset=l])
    um_backward(plan, one)


@always_inline
def _evaluated(u: Int, a: QuadArgs, plan: UF32P, w: PW, scr: PW, one: UF32P, d: Int):
    """The program at observation u in float32: its inputs, `d` words, through `scr`."""
    odr_row(u, a, w, scr)
    for k in range(d):  # the inputs
        one[unsafe_offset=k] = dto_f32(scr[unsafe_offset=k])
    um_forward(plan, one)


@always_inline
def _curve(u: Int, a: QuadArgs, plans: UF32P, w: PW, scr: PW, one: UF32P):
    """OC_CURVE. i0 beta, i1 delta, i2 eps; i3 E^-1 [B | the corrections' given gradient], m rows of p + 1 words an observation; i4 the blocks;
    i5 the given gradient in delta (-1: none); i7, i8, i9 the program (odr/cells.mojo `odr_row`)."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var both = p + m
    var d = both + oh(w, OH_NARGS) + a.i7
    var plan = plans.unsafe_offset(a.i9)
    var slots = um_header(plan, UH_SLOTS)
    _evaluated(u, a, plan, w, scr, one, d)
    var j = scr  # the rows L_e' [F V]
    var pull = j.unsafe_offset(q * both)
    var work = pull.unsafe_offset(q)
    var le = w.unsafe_offset(oh(w, OH_LE) + u * oh(w, OH_LE_STEP))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    _times(le, q, w.unsafe_offset(a.i2 + u * q), work, pull)
    _seeded(plan, one, pull, q)
    _weighted_rows(u, w, j)
    var direction = one.unsafe_offset(4 * slots)
    var product = direction.unsafe_offset(d)
    for c in range(both):  # the unknowns, a pass each
        var free = (fb[unsafe_offset=c] if c < p else fd[unsafe_offset=c - p]) != UInt64(0)
        if free:
            for k in range(d):  # a unit vector
                direction[unsafe_offset=k] = Float32(1.0) if k == c else Float32(0.0)
            um_hessian_product(plan, one, one.unsafe_offset(2 * slots), direction, product)
        _curve_column[DType.float32](u, c, free, a, w, scr, product)
    _curve_ended(u, a, w, scr)


@always_inline
def _wide[T: DType](x: Scalar[T]) -> D64:
    """A number of a derivative of the program in float64: float32 from the point evaluator, float64 already from two replays."""
    comptime if T == DType.float32:
        return dfrom_f32(rebind[Float32](x))
    else:
        return rebind[D64](x)


@always_inline
def _weighted_rows(u: Int, w: PW, j: PW):
    """The rows L_e' [F V] of observation u, 0 in what is held."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var both = p + m
    var le = w.unsafe_offset(oh(w, OH_LE) + u * oh(w, OH_LE_STEP))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    var f = w.unsafe_offset(oh(w, OH_F) + u * q * p)
    var v = w.unsafe_offset(oh(w, OH_V) + u * q * m)
    for r in range(q):  # the response
        for c in range(both):  # the unknowns
            var s = D64_ZERO
            if (fb[unsafe_offset=c] if c < p else fd[unsafe_offset=c - p]) != UInt64(0):
                for b in range(q):  # the rows
                    s = dfma(le[unsafe_offset=b * q + r], f[unsafe_offset=b * p + c] if c < p else v[unsafe_offset=b * m + c - p], s)
            j[unsafe_offset=r * both + c] = s


@always_inline
def _curve_column[T: DType](u: Int, c: Int, free: Bool, a: QuadArgs, w: PW, scr: PW, product: MutPointer[Scalar[T], MutAnyOrigin]):
    """Column c of observation u's Hessian, from the diagonal down. scr: the weighted rows, then E at _curve's `ee`; `product`: the second
    derivatives of We eps . f along unknown c."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var both = p + m
    var j = scr
    var ee = q * both + 2 * q
    var ld = w.unsafe_offset(oh(w, OH_LD) + u * oh(w, OH_LD_STEP))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    var rows = a.i3 + u * m * (p + 1)
    var block = w.unsafe_offset(a.i4 + u * curve_words(p))
    for r in range(c, both):  # the rows from the diagonal down
        var s = D64_ONE if r == c and c >= p else D64_ZERO  # (a correction that is held: an equation of its own)
        if free and (fb[unsafe_offset=r] if r < p else fd[unsafe_offset=r - p]) != UInt64(0):
            s = _wide[T](product[unsafe_offset=r])
            for l in range(q):  # the response
                s = dfma(j[unsafe_offset=l * both + r], j[unsafe_offset=l * both + c], s)
            if c >= p:
                for b in range(m):  # Wd
                    s = dfma(ld[unsafe_offset=(r - p) * m + b], ld[unsafe_offset=(c - p) * m + b], s)
        if c >= p:
            scr[unsafe_offset=ee + (r - p) * m + c - p] = s
        elif r >= p:
            w[unsafe_offset=rows + (r - p) * (p + 1) + c] = s
        else:
            block[unsafe_offset=r * (r + 1) // 2 + c] = s


@always_inline
def _curve_ended(u: Int, a: QuadArgs, w: PW, scr: PW):
    """Observation u's corrections taken out of its block."""
    var p = oh(w, OH_P)
    var m = oh(w, OH_M)
    var ee = oh(w, OH_Q) * (p + m) + 2 * oh(w, OH_Q)
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    var rows = a.i3 + u * m * (p + 1)
    var block = w.unsafe_offset(a.i4 + u * curve_words(p))
    for r in range(m):  # the corrections' given gradient
        var given = a.i5 >= 0 and fd[unsafe_offset=r] != UInt64(0)
        w[unsafe_offset=rows + r * (p + 1) + p] = w[unsafe_offset=a.i5 + u * m + r] if given else D64_ZERO
    var none = chol_factor_d64(scr, ee, ee, m) != 0
    for c in range(p + 1):  # half of E^-1 [B | g]
        chol_forward_d64(scr, ee, m, w, rows + c, p + 1, rows + c, p + 1)
    for r in range(p + 1):  # B' E^-1 [B | g] taken from the block
        for c in range(min(r + 1, p)):  # the lower triangle; row p is the right-hand side
            var at = r * (r + 1) // 2 + c
            var s = block[unsafe_offset=at] if r < p else D64_ZERO
            for e in range(m):  # the corrections
                s = trsm_term_d64(w[unsafe_offset=rows + e * (p + 1) + r], w[unsafe_offset=rows + e * (p + 1) + c], s)
            block[unsafe_offset=at] = s
    block[unsafe_offset=curve_words(p) - 1] = D64_ONE if none else D64_ZERO
    for c in range(p + 1):  # the other half
        chol_backward_d64(scr, ee, m, w, rows + c, p + 1, rows + c, p + 1)


@always_inline
def _solve(a: QuadArgs, w: PW, scr: PW):
    """OC_SOLVE. i0 the blocks' sum, i1 the given gradient in the parameters, i2 their lam and then an integer: 1 where the solution is no
    strict minimum."""
    var p = oh(w, OH_P)
    var block = w.unsafe_offset(a.i0)
    for r in range(p):  # the parameters
        var free = w[unsafe_offset=oh(w, OH_FB) + r] != UInt64(0)
        for c in range(r + 1):  # the lower triangle
            scr[unsafe_offset=r * p + c] = block[unsafe_offset=r * (r + 1) // 2 + c]
        if not free:
            scr[unsafe_offset=r * p + r] = D64_ONE
        w[unsafe_offset=a.i2 + r] = dadd(w[unsafe_offset=a.i1 + r], block[unsafe_offset=p * (p + 1) // 2 + r]) if free else D64_ZERO
    var none = not deq(block[unsafe_offset=curve_words(p) - 1], D64_ZERO)
    if chol_factor_d64(scr, 0, 0, p) != 0:
        none = True
    else:
        chol_forward_d64(scr, 0, p, w, a.i2, 1, a.i2, 1)
        chol_backward_d64(scr, 0, p, w, a.i2, 1, a.i2, 1)
    w[unsafe_offset=a.i2 + p] = UInt64(1) if none else UInt64(0)


@always_inline
def _outer(dst: PW, form: Int, k: Int, x: PW, y: PW):
    """The gradient in a weight of `form` from minus x y', its symmetric part."""
    if form == WF_NUMBER:
        var s = D64_ZERO
        for r in range(k):  # the trace
            s = trsm_term_d64(x[unsafe_offset=r], y[unsafe_offset=r], s)
        dst[unsafe_offset=0] = s
        return
    var whole = grad_weight_words(form, k) != k or k == 1
    for r in range(k):  # the rows
        for c in range(k):  # the columns
            if whole:
                dst[unsafe_offset=r * k + c] = dneg(dmul(D64_HALF, dfma(x[unsafe_offset=r], y[unsafe_offset=c], dmul(x[unsafe_offset=c], y[unsafe_offset=r]))))
            elif r == c:
                dst[unsafe_offset=r] = dneg(dmul(x[unsafe_offset=r], y[unsafe_offset=r]))


@always_inline
def _pull(u: Int, a: QuadArgs, plans: UF32P, w: PW, scr: PW, one: UF32P):
    """OC_PULL. i0 beta, i1 delta, i2 eps, i3 OC_CURVE's rows, i4 lam of the parameters; i5 the gradients: n m words of x's, n q of y's, n nargs of
    args', then each weight's (i6, i10 their forms), an observation's together; i7, i8, i9 the program."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var d = p + m + oh(w, OH_NARGS) + a.i7
    var plan = plans.unsafe_offset(a.i9)
    var slots = um_header(plan, UH_SLOTS)
    _evaluated(u, a, plan, w, scr, one, d)
    var near = scr  # lam of the corrections
    var moved = near.unsafe_offset(m)  # J lam
    var seeds = moved.unsafe_offset(q)
    var work = seeds.unsafe_offset(q)
    var taken = work.unsafe_offset(q)
    var eps = w.unsafe_offset(a.i2 + u * q)
    var le = w.unsafe_offset(oh(w, OH_LE) + u * oh(w, OH_LE_STEP))
    var far = w.unsafe_offset(a.i4)
    _near_moved(u, a, w, scr)
    var direction = one.unsafe_offset(4 * slots)
    var product = direction.unsafe_offset(d)
    for turn in range(2):  # the pass of We eps and its derivative along lam, then the pass of We J lam
        for l in range(q):  # the response
            taken[unsafe_offset=l] = eps[unsafe_offset=l] if turn == 0 else moved[unsafe_offset=l]
        _times(le, q, taken, work, seeds)
        _seeded(plan, one, seeds, q)
        if turn == 0:
            for k in range(d):  # lam
                direction[unsafe_offset=k] = dto_f32(far[unsafe_offset=k]) if k < p else (
                    dto_f32(near[unsafe_offset=k - p]) if k < p + m else Float32(0.0))
            um_hessian_product(plan, one, one.unsafe_offset(2 * slots), direction, product)
    # (the inputs are the first words of the scratch: their adjoints the first of the adjoints)
    _pull_ended[DType.float32](u, a, w, scr, one.unsafe_offset(slots), product)


@always_inline
def _near_moved(u: Int, a: QuadArgs, w: PW, scr: PW):
    """lam of observation u's corrections, m words of scr, and behind them J lam, q words."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var near = scr
    var moved = near.unsafe_offset(m)
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    var far = w.unsafe_offset(a.i4)
    for r in range(m):  # lam of the corrections
        var row = w.unsafe_offset(a.i3 + (u * m + r) * (p + 1))
        var s = row[unsafe_offset=p]
        for c in range(p):  # the parameters
            s = trsm_term_d64(row[unsafe_offset=c], far[unsafe_offset=c], s)
        near[unsafe_offset=r] = s
    for r in range(q):  # J lam
        var s = D64_ZERO
        for c in range(p):  # the parameters
            if fb[unsafe_offset=c] != UInt64(0):
                s = dfma(w[unsafe_offset=oh(w, OH_F) + (u * q + r) * p + c], far[unsafe_offset=c], s)
        for c in range(m):  # x's numbers
            if fd[unsafe_offset=c] != UInt64(0):
                s = dfma(w[unsafe_offset=oh(w, OH_V) + (u * q + r) * m + c], near[unsafe_offset=c], s)
        moved[unsafe_offset=r] = s


@always_inline
def _pull_ended[T: DType](u: Int, a: QuadArgs, w: PW, scr: PW, adjoint: MutPointer[Scalar[T], MutAnyOrigin],
                          product: MutPointer[Scalar[T], MutAnyOrigin]):
    """Observation u's part of the gradients. scr: `_near_moved`'s words, then We J lam; `adjoint`: the pull of f by We J lam, a number an input
    of the program; `product`: the second derivatives of We eps . f along lam."""
    var n = oh(w, OH_N)
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var nargs = oh(w, OH_NARGS)
    var near = scr
    var moved = near.unsafe_offset(m)
    var seeds = moved.unsafe_offset(q)
    var eps = w.unsafe_offset(a.i2 + u * q)
    var gx = w.unsafe_offset(a.i5 + u * m)
    var gy = w.unsafe_offset(a.i5 + n * m + u * q)
    var ga = w.unsafe_offset(a.i5 + n * (m + q) + u * nargs)
    for k in range(m + nargs):  # x's numbers, then args
        var g = dneg(dadd(_wide[T](adjoint[unsafe_offset=p + k]), _wide[T](product[unsafe_offset=p + k])))
        if k < m:
            gx[unsafe_offset=k] = g
        else:
            ga[unsafe_offset=k - m] = g
    for l in range(q):  # the response
        gy[unsafe_offset=l] = seeds[unsafe_offset=l]
    var ge = a.i5 + n * (m + q + nargs)
    var we = grad_weight_words(a.i6, q)
    if we > 0:
        _outer(w.unsafe_offset(ge + u * we), a.i6, q, moved, eps)
    var wd = grad_weight_words(a.i10, m)
    if wd > 0:
        _outer(w.unsafe_offset(ge + n * we + u * wd), a.i10, m, near, w.unsafe_offset(a.i1 + u * m))


# ---------------------------------------------------------------- of a model that calls functions of the library (lane w1265)


@always_inline
def adjoint_asks(p: Int, m: Int) -> Int:
    """The evaluations an observation asks: two along each unknown in OC_CURVE; two along lam and one at the point in OC_PULL."""
    return max(2 * (p + m), 3)


@always_inline
def _reach(size: D64) -> D64:
    """How far a point of a difference of two pulls lies from its middle, a number of that size: eps^(1/3) of float32, the word a replay answers
    in, times max(1, |size|)."""
    var most = dabs(size)
    return dmul(dfrom_f32(Float32(4.92156660115185e-03)), most if dgt(most, D64_ONE) else D64_ONE)


@always_inline
def _curve_asked[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, ask: PW):
    """`_curve` by replays: the second derivatives of We eps . f along unknown c are the difference of two pulls by We eps, a step above and a step
    below, over their distance: about four digits, of a part of H that is as small as the errors left. `plan`: the model's slopes
    weighed by an input behind its own (optimize/points_form.mojo). `ask`: the evaluations' words, d of a product, then `_curve`'s."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var both = p + m
    var d = both + oh(w, OH_NARGS)
    var product = ask.unsafe_offset(um_header[DType.uint64](plan, UH_SLOTS))
    var scr = product.unsafe_offset(d)
    var le = w.unsafe_offset(oh(w, OH_LE) + u * oh(w, OH_LE_STEP))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    var answer = ask.unsafe_offset(d + q)
    odr_row(u, a, w, ask)
    comptime if EV == EV_ASK:
        _times(le, q, w.unsafe_offset(a.i2 + u * q), scr, ask.unsafe_offset(d))
    else:
        _weighted_rows(u, w, scr)
    for c in range(both):  # the unknowns, two pulls each
        var free = (fb[unsafe_offset=c] if c < p else fd[unsafe_offset=c - p]) != UInt64(0)
        var z = ask[unsafe_offset=c]
        var h = _reach(z)
        var above = dadd(z, h)
        var below = dsub(z, h)
        comptime if EV == EV_ASK:
            if free:
                ask[unsafe_offset=c] = above
                pa_forward[EV, DType.uint64](plan, ask, 2 * c)
                ask[unsafe_offset=c] = below
                pa_forward[EV, DType.uint64](plan, ask, 2 * c + 1)
                ask[unsafe_offset=c] = z
        else:
            if free:
                var width = dsub(pa_rounded[DType.uint64](above), pa_rounded[DType.uint64](below))
                pa_forward[EV, DType.uint64](plan, ask, 2 * c)
                for k in range(both):  # the unknowns
                    product[unsafe_offset=k] = answer[unsafe_offset=k]
                pa_forward[EV, DType.uint64](plan, ask, 2 * c + 1)
                for k in range(both):  # the unknowns
                    product[unsafe_offset=k] = ddiv(dsub(product[unsafe_offset=k], answer[unsafe_offset=k]), width)
            _curve_column[DType.uint64](u, c, free, a, w, scr, product)
    comptime if EV != EV_ASK:
        _curve_ended(u, a, w, scr)


@always_inline
def _pull_asked[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, ask: PW):
    """`_pull` by replays: the second derivatives of We eps . f along lam are the difference of two pulls by We eps, at t lam above and below the
    point, over 2 t; the pull by We J lam is the third. `plan` and `ask`: `_curve_asked`'s."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var both = p + m
    var d = both + oh(w, OH_NARGS)
    var product = ask.unsafe_offset(um_header[DType.uint64](plan, UH_SLOTS))
    var scr = product.unsafe_offset(d)
    var near = scr
    var moved = near.unsafe_offset(m)
    var seeds = moved.unsafe_offset(q)
    var work = seeds.unsafe_offset(q)
    var le = w.unsafe_offset(oh(w, OH_LE) + u * oh(w, OH_LE_STEP))
    var far = w.unsafe_offset(a.i4)
    var answer = ask.unsafe_offset(d + q)
    _near_moved(u, a, w, scr)
    odr_row(u, a, w, ask)
    var size = D64_ZERO
    var length = D64_ZERO
    for k in range(both):  # the largest of the point and of lam
        var along = far[unsafe_offset=k] if k < p else near[unsafe_offset=k - p]
        size = dmax(size, dabs(ask[unsafe_offset=k]))
        length = dmax(length, dabs(along))
    var t = _reach(size)
    if dgt(length, D64_ZERO):
        t = ddiv(t, length)
    comptime if EV == EV_ASK:
        _times(le, q, w.unsafe_offset(a.i2 + u * q), work, ask.unsafe_offset(d))
        for side in range(2):  # above, then below
            odr_row(u, a, w, ask)
            for k in range(both):  # the unknowns
                var along = dmul(t, far[unsafe_offset=k] if k < p else near[unsafe_offset=k - p])
                var z = ask[unsafe_offset=k]
                ask[unsafe_offset=k] = dadd(z, along) if side == 0 else dsub(z, along)
            pa_forward[EV, DType.uint64](plan, ask, side)
        odr_row(u, a, w, ask)
        _times(le, q, moved, work, ask.unsafe_offset(d))
        pa_forward[EV, DType.uint64](plan, ask, 2)
    else:
        _times(le, q, moved, work, seeds)
        pa_forward[EV, DType.uint64](plan, ask, 0)
        for k in range(d):  # the inputs
            product[unsafe_offset=k] = answer[unsafe_offset=k]
        pa_forward[EV, DType.uint64](plan, ask, 1)
        for k in range(d):  # the inputs
            product[unsafe_offset=k] = ddiv(dsub(product[unsafe_offset=k], answer[unsafe_offset=k]), dadd(t, t))
        pa_forward[EV, DType.uint64](plan, ask, 2)
        _pull_ended[DType.uint64](u, a, w, scr, answer, product)


@always_inline
def adjoint_asked_cell[CELL: Int, EV: Int](u: Int, a: QuadArgs, plans: PW, w: PW, ask: PW):
    """Unit u of OC_CURVE or OC_PULL of a model that calls functions of the library, by the evaluator EV; i9 its weighed slopes."""
    var plan = plans.unsafe_offset(a.i9)
    comptime if EV == EV_ASK:
        pa_begin[DType.uint64](plan, ask, adjoint_asks(oh(w, OH_P), oh(w, OH_M)))
    comptime if CELL == OC_CURVE:
        _curve_asked[EV](u, a, plan, w, ask)
    else:
        _pull_asked[EV](u, a, plan, w, ask)


@always_inline
def adjoint_slots(p: Int, q: Int, m: Int, inputs: Int) -> Int:
    """The 64-bit words of a unit of OC_CURVE or OC_PULL."""
    return max(max(q * (p + m) + 2 * q + m * m, inputs), m + 4 * q)


@always_inline
def adjoint_singles(slots: Int, inputs: Int) -> Int:
    """And its float32 words: the values, their adjoints, the tangents of both, a direction and a product."""
    return 4 * slots + 2 * inputs


@always_inline
def adjoint_cell[CELL: Int](u: Int, a: QuadArgs, plans: UF32P, w: PW, scr: PW, one: UF32P):
    """Unit u of OC_CURVE, OC_SOLVE or OC_PULL."""
    comptime if CELL == OC_CURVE:
        _curve(u, a, plans, w, scr, one)
    elif CELL == OC_SOLVE:
        _solve(a, w, scr)
    else:
        _pull(u, a, plans, w, scr, one)
