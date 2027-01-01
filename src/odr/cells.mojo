# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ARITHMETIC of the orthogonal distance regression, one function a launch: `odr_cell` is the one function a host task's turn and a
device thread run (odr/host_run.mojo, odr/device.mojo). A unit is one observation, one run of ODR_RUN of them, or one join of runs. The driver:
odr/solve.mojo; the mathematics: docs/families/odr.md.

THE STEP of the Levenberg-Marquardt method for the parameters beta and the n corrections delta_i,
  min |L_e'(F_i s + V_i t_i + eps_i)|^2 + |L_d'(t_i + delta_i)|^2 + alpha (|S s|^2 + |T_i t_i|^2),   We_i = L_e L_e', Wd_i = L_d L_d',
is solved by taking each t_i out by itself (P. Boggs, R. Byrd and R. Schnabel, SIAM J. Sci. Stat. Comput. 8, 1987, 1052-1078). With
  K = L_e' V,  E = Wd + alpha T^2,  G = K E^-1,  C = I + G K' = R R',  d = Wd delta,
observation i leaves q rows on the parameters, [R^-1 L_e' F | R^-1 (L_e' eps - G d)]; and t = -E^-1 (d + K' R^-T (those rows at s)). C is at
least the identity, so no difference is formed: a weight as large as an implicit model's penalty costs no digit. The rows go into a
triangle by plane rotations, never into a product of the matrix with itself, a run of observations into one, then triangles into
one. No m n + p columns are ever formed.

THE SAME ELIMINATION answers H z = D^2 (the step), H the matrix above: rows [.. | -R^-1 G d] with d = -T^2 t, and S^2 s added to the
right-hand side of the parameters. It gives the derivative of the step's length in alpha (J. More, 1978).

float64 words in one fixed order (core/d64_words.mojo; the programs over 64-bit words too: usermodel/eval.mojo). No allocation, no
state. `scr`: the unit's own words."""
from cholesky.chol_cell import chol_backward_d64, chol_factor_d64, chol_forward_d64
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfma, dfrom_int, dgt, disnan, dlt, dmax, dmul, dneg, dsqrt, dsub,
)
from odr.words import (
    CK_BEARS, CK_WEIGHTS, NU_ALPHA, OC_BACK, OC_CHECK, OC_CORE, OC_COSTS, OC_COVARIANCE, OC_DIFFER, OC_FLAGS, OC_JOIN, OC_LEAF, OC_MATRIX, OC_NORMS,
    OC_PLUS, OC_QUOTIENTS, OC_SCALE, OC_SLOPES, OC_SPAN, OC_SUM, OC_TRIAL, OC_VALUES, OC_WEIGHT, ODR_DEPENDENT, ODR_JOIN, ODR_RUN, OH_ARGS, OH_F, OH_FB,
    OH_FD, OH_FD_STEP, OH_KEPT, OH_LD, OH_LD_STEP, OH_LE, OH_LE_STEP, OH_M, OH_N, OH_NARGS, OH_NUM, OH_OUT, OH_P, OH_Q, OH_S, OH_S2, OH_SB, OH_SD,
    OH_SD_STEP, OH_SUMS, OH_T, OH_T2, OH_TRI, OH_V, OH_X, OH_Y, OU_CROSS, OU_DEFICIENT, OU_SIZE, OU_STEP, WF_DIAGONAL, WF_DIAGONALS,
    WF_MATRIX, WF_NONE, WF_NUMBER, WF_POINTS, WK_COVARIANCE, WK_DEVIATION, tri_at, tri_words,
)
from optimize.points_asked_cells import EV_ASK, EV_PLAN, pa_begin, pa_forward, pa_gradient
from optimize.quad_words import QuadArgs
from usermodel.eval import um_forward, um_header, um_jacobian_column, um_ref
from usermodel.words import UH_D, UH_OUT, UH_SLOTS

comptime PW = MutPointer[UInt64, MutAnyOrigin]

comptime _TEN = UInt64(0x4024000000000000)
#: two Jacobians' entries agree within this part of their sizes
comptime _DIFFERS = UInt64(0x3F20000000000000)  # 2^-13


@always_inline
def oh(w: PW, field: Int) -> Int:
    """A size, or a part's place."""
    return Int(w[unsafe_offset=field])


@always_inline
def _sum_in(s: D64, x: D64, y: D64) -> D64:
    """s + x y in one rounding, asked for by name."""
    return dfma(x, y, s)


@always_inline
def odr_row(u: Int, a: QuadArgs, w: PW, scr: PW):
    """The inputs of a program at observation u, the first words of its evaluation: beta (i0), x + delta (i1), args, and the program's own
    numbers of the observation (i7 of them, their place i8: odr/observation.mojo)."""
    var p = oh(w, OH_P)
    var m = oh(w, OH_M)
    var nargs = oh(w, OH_NARGS)
    var x = w.unsafe_offset(oh(w, OH_X) + u * m)
    var delta = w.unsafe_offset(a.i1 + u * m)
    var args = w.unsafe_offset(oh(w, OH_ARGS))
    var own = w.unsafe_offset(a.i8 + u * a.i7)
    for k in range(p):  # the parameters
        scr[unsafe_offset=k] = w[unsafe_offset=a.i0 + k]
    for j in range(m):  # x's numbers
        scr[unsafe_offset=p + j] = dadd(x[unsafe_offset=j], delta[unsafe_offset=j])
    for k in range(nargs):  # args
        scr[unsafe_offset=p + m + k] = args[unsafe_offset=k]
    for k in range(a.i7):  # the program's own numbers
        scr[unsafe_offset=p + m + nargs + k] = own[unsafe_offset=k]


@always_inline
def _values[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """OC_VALUES. i2 the answers, i4 of them an observation; i3: 1 where y is taken from them; i9 the program."""
    odr_row(u, a, w, scr)
    var own = plan.unsafe_offset(a.i9)
    pa_forward[EV, DType.uint64](own, scr, 0)
    comptime if EV == EV_ASK:
        return
    var f = um_ref[DType.uint64](own, scr, um_header[DType.uint64](own, UH_OUT))
    var dst = w.unsafe_offset(a.i2 + u * a.i4)
    var y = w.unsafe_offset(oh(w, OH_Y) + u * a.i4)
    for l in range(a.i4):  # the response
        dst[unsafe_offset=l] = dsub(f[unsafe_offset=l], y[unsafe_offset=l]) if a.i3 != 0 else f[unsafe_offset=l]


@always_inline
def _slopes(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """OC_SLOPES. F and V, exact: one forward sweep a free unknown. i5, i6: which of the two is made; i9 the program."""
    var p = oh(w, OH_P)
    var m = oh(w, OH_M)
    var q = oh(w, OH_Q)
    odr_row(u, a, w, scr)
    var own = plan.unsafe_offset(a.i9)
    um_forward[DType.uint64](own, scr)
    var slots = um_header[DType.uint64](own, UH_SLOTS)
    var tangent = scr.unsafe_offset(slots)
    var column = tangent.unsafe_offset(slots)
    var f = w.unsafe_offset(oh(w, OH_F) + u * q * p)
    var v = w.unsafe_offset(oh(w, OH_V) + u * q * m)
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    for k in range(p + m):  # the unknowns, a sweep each
        var wanted = a.i5 != 0 and fb[unsafe_offset=k] != UInt64(0) if k < p else a.i6 != 0 and fd[unsafe_offset=k - p] != UInt64(0)
        if wanted:
            um_jacobian_column[DType.uint64](own, scr, tangent, k, column)
            for l in range(q):  # the response
                if k < p:
                    f[unsafe_offset=l * p + k] = column[unsafe_offset=l]
                else:
                    v[unsafe_offset=l * m + k - p] = column[unsafe_offset=l]


@always_inline
def _slopes_asked[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """`_slopes` of a program that calls functions of the library (optimize/points_asked_cells.mojo): the numbers of F and V are the replay's
    own derivative, a row a number of the response, whose first p are the parameters' and next m x's."""
    var own = plan.unsafe_offset(a.i9)
    comptime if EV == EV_ASK:
        odr_row(u, a, w, scr)
        pa_forward[EV, DType.uint64](own, scr, 0)
    else:
        var p = oh(w, OH_P)
        var m = oh(w, OH_M)
        var q = oh(w, OH_Q)
        var fb = w.unsafe_offset(oh(w, OH_FB))
        var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
        for l in range(q):  # the response
            var slope = pa_gradient[DType.uint64](own, scr, 0).unsafe_offset(l * um_header[DType.uint64](own, UH_D))
            var f = w.unsafe_offset(oh(w, OH_F) + (u * q + l) * p)
            var v = w.unsafe_offset(oh(w, OH_V) + (u * q + l) * m)
            for k in range(p if a.i5 != 0 else 0):  # the parameters
                if fb[unsafe_offset=k] != UInt64(0):
                    f[unsafe_offset=k] = slope[unsafe_offset=k]
            for j in range(m if a.i6 != 0 else 0):  # x's numbers
                if fd[unsafe_offset=j] != UInt64(0):
                    v[unsafe_offset=j] = slope[unsafe_offset=p + j]


@always_inline
def _quotients[EV: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """OC_QUOTIENTS. F and V by differences (i5, i6: which of the two), as ODRPACK takes them: an unknown z moves by its relative step times
    |z|, away from 0, or, where it is 0, times one over its scale; the step counts as the numbers moved it. i2 the parameters' steps, i3 x's,
    i4 words from one observation's to the next's; i10: 1 the central difference, else the forward one; i9 the program."""
    var p = oh(w, OH_P)
    var m = oh(w, OH_M)
    var q = oh(w, OH_Q)
    odr_row(u, a, w, scr)
    var own = plan.unsafe_offset(a.i9)
    var other = scr.unsafe_offset(um_header[DType.uint64](own, UH_SLOTS))  # the answer the next one is taken from
    var answer = um_ref[DType.uint64](own, scr, um_header[DType.uint64](own, UH_OUT))
    var f = w.unsafe_offset(oh(w, OH_F) + u * q * p)
    var v = w.unsafe_offset(oh(w, OH_V) + u * q * m)
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + u * oh(w, OH_FD_STEP))
    var sb = w.unsafe_offset(oh(w, OH_SB))
    var sd = w.unsafe_offset(oh(w, OH_SD) + u * oh(w, OH_SD_STEP))
    var central = a.i10 != 0
    for turn in range(2 * (p + m) + 1):  # the evaluations: the point, then of each unknown the point above and the one below
        var k = (turn - 1) // 2 if turn > 0 else 0
        var below = turn > 0 and (turn - 1) - 2 * k == 1
        var z = scr[unsafe_offset=k]
        var above = z
        var under = z
        if turn == 0:
            if central:
                continue
        else:
            var wanted = a.i5 != 0 and fb[unsafe_offset=k] != UInt64(0) if k < p else a.i6 != 0 and fd[unsafe_offset=k - p] != UInt64(0)
            if not wanted or (below and not central):
                continue
            var step = w[unsafe_offset=a.i2 + k] if k < p else w[unsafe_offset=a.i3 + u * a.i4 + k - p]
            var scale = sb[unsafe_offset=k] if k < p else sd[unsafe_offset=k - p]
            step = ddiv(step, scale) if deq(z, D64_ZERO) else dmul(step, z)  # (z's own sign)
            above = dadd(z, step)
            if central:
                under = dsub(z, step)
            scr[unsafe_offset=k] = under if below else above
        pa_forward[EV, DType.uint64](own, scr, turn)
        comptime if EV == EV_ASK:
            scr[unsafe_offset=k] = z
            continue
        var first = turn == 0 or (central and not below)
        var width = dsub(above, under)
        for l in range(q):  # the response
            if first:
                other[unsafe_offset=l] = answer[unsafe_offset=l]
                continue
            var rise = dsub(other[unsafe_offset=l], answer[unsafe_offset=l]) if central else dsub(answer[unsafe_offset=l], other[unsafe_offset=l])
            if k < p:
                f[unsafe_offset=l * p + k] = ddiv(rise, width)
            else:
                v[unsafe_offset=l * m + k - p] = ddiv(rise, width)
        scr[unsafe_offset=k] = z  # (after the answer is read: it may be this input)


# ---------------------------------------------------------------- the weights


@always_inline
def _given(src: PW, form: Int, k: Int, n: Int, u: Int, r: Int, c: Int) -> D64:
    """Entry (r, c) of observation u's k x k weight (odr/words.mojo WF_*), a matrix by its symmetric part."""
    if form == WF_MATRIX:
        return dmul(D64_HALF, dadd(src[unsafe_offset=r * k + c], src[unsafe_offset=c * k + r]))
    if form > WF_DIAGONALS:
        return dmul(D64_HALF, dadd(src[unsafe_offset=(r * k + c) * n + u], src[unsafe_offset=(c * k + r) * n + u]))
    if r != c:
        return D64_ZERO
    if form == WF_NONE:
        return D64_ONE
    if form == WF_NUMBER:
        return src[unsafe_offset=0]
    if form == WF_DIAGONAL:
        return src[unsafe_offset=r]
    if form == WF_POINTS:
        return src[unsafe_offset=u]
    return src[unsafe_offset=r * n + u]


@always_inline
def _weight(u: Int, a: QuadArgs, w: PW, scr: PW):
    """OC_WEIGHT. A factor L of W = L L' of i4 rows, at i1 + u i4^2: i0 the numbers, i2 their form, i3 their kind, i5 n; i6: 1 where W must be
    positive definite, else a semidefinite one is taken. A weight that is none starts with NaN (OC_CHECK)."""
    var k = a.i4
    var src = w.unsafe_offset(a.i0)
    var dst = a.i1 + u * k * k
    var l = w.unsafe_offset(dst)
    var wrong = False
    if a.i3 == WK_COVARIANCE:  # W = C^-1 = G^-T G^-1 with C = G G'
        for r in range(k):  # the rows
            for c in range(k):  # the columns
                scr[unsafe_offset=r * k + c] = _given(src, a.i2, k, a.i5, u, r, c)
        wrong = chol_factor_d64(scr, 0, 0, k) != 0
        for r in range(k):  # the columns of G^-1, each a row of its transpose
            for c in range(k):  # a unit vector
                l[unsafe_offset=r * k + c] = D64_ONE if c == r else D64_ZERO
            if not wrong:
                chol_forward_d64(scr, 0, k, w, dst + r * k, 1, dst + r * k, 1)
    elif a.i2 != WF_MATRIX and a.i2 <= WF_DIAGONALS:
        for r in range(k):  # the rows
            for c in range(k):  # the columns
                l[unsafe_offset=r * k + c] = D64_ZERO
            var v = _given(src, a.i2, k, a.i5, u, r, r)
            wrong = wrong or not dlt(v, D64_INF) or dlt(v, D64_ZERO) or (deq(v, D64_ZERO) and (a.i6 != 0 or a.i3 == WK_DEVIATION))
            l[unsafe_offset=r * k + r] = ddiv(D64_ONE, v) if a.i3 == WK_DEVIATION else dsqrt(v)
    else:
        for r in range(k):  # the rows
            for c in range(k):  # the columns
                l[unsafe_offset=r * k + c] = _given(src, a.i2, k, a.i5, u, r, c) if c <= r else D64_ZERO
        for j in range(k):  # the columns: a pivot that is 0 to rounding leaves a column of zeros
            var whole = l[unsafe_offset=j * k + j]
            var rest = whole
            for e in range(j):  # the columns before
                rest = trsm_term_d64(l[unsafe_offset=j * k + e], l[unsafe_offset=j * k + e], rest)
            var least = dmul(ODR_DEPENDENT, dabs(whole))
            var none = not dgt(rest, least)
            wrong = wrong or disnan(rest) or dlt(rest, dneg(least)) or (none and a.i6 != 0)
            var root = D64_ZERO if none else dsqrt(rest)
            l[unsafe_offset=j * k + j] = root
            for i in range(j + 1, k):  # the rows below
                var t = l[unsafe_offset=i * k + j]
                for e in range(j):  # the columns before
                    t = trsm_term_d64(l[unsafe_offset=i * k + e], l[unsafe_offset=j * k + e], t)
                if none:
                    wrong = wrong or dgt(dmul(t, t), dmul(ODR_DEPENDENT, dmul(dabs(l[unsafe_offset=i * k + i]), dabs(l[unsafe_offset=i * k + i]))))
                l[unsafe_offset=i * k + j] = D64_ZERO if none else trsm_pivot_d64(t, root)
    if wrong:
        l[unsafe_offset=0] = D64_NAN


@always_inline
def _matrix(u: Int, a: QuadArgs, w: PW):
    """OC_MATRIX. W = L L' of the factor at i0 (i2 rows) into i1: its diagonal (i3: 1), or all of it."""
    var k = a.i2
    var l = w.unsafe_offset(a.i0 + u * k * k)
    var dst = w.unsafe_offset(a.i1 + u * (k if a.i3 != 0 else k * k))
    for r in range(k):  # the rows
        for c in range(k):  # the columns
            if a.i3 != 0 and c != r:
                continue
            var s = D64_ZERO
            for e in range(k):  # the factor's columns
                s = _sum_in(s, l[unsafe_offset=r * k + e], l[unsafe_offset=c * k + e])
            dst[unsafe_offset=r if a.i3 != 0 else r * k + c] = s


@always_inline
def _bears(i: Int, w: PW) -> Bool:
    """Whether a derivative of observation i, weighted, in a free parameter or in a free number of x is not 0: the observations that the
    degrees of freedom count (ODRPACK)."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var le = w.unsafe_offset(oh(w, OH_LE) + i * oh(w, OH_LE_STEP))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + i * oh(w, OH_FD_STEP))
    var f = w.unsafe_offset(oh(w, OH_F) + i * q * p)
    var v = w.unsafe_offset(oh(w, OH_V) + i * q * m)
    for c in range(p + m):  # the parameters, then x's numbers
        if (fb[unsafe_offset=c] if c < p else fd[unsafe_offset=c - p]) == UInt64(0):
            continue
        for r in range(q):  # the rows of L_e' F and L_e' V
            var s = D64_ZERO
            for b in range(q):  # the response
                s = _sum_in(s, le[unsafe_offset=b * q + r], f[unsafe_offset=b * p + c] if c < p else v[unsafe_offset=b * m + c - p])
            if not deq(s, D64_ZERO):
                return True  # (the first one decides)
    return False


@always_inline
def _check(u: Int, a: QuadArgs, w: PW):
    """OC_CHECK. Run u of the i2 blocks of i1 words at i0: two counts into its sums. i3 CK_WEIGHTS: the blocks that start with NaN, and those
    not all 0; CK_BEARS: 0, and the observations `_bears` names; else the words that are not positive and finite."""
    var first = D64_ZERO
    var second = D64_ZERO
    for i in range(u * ODR_RUN, min((u + 1) * ODR_RUN, a.i2)):  # the run
        if a.i3 == CK_BEARS:
            if _bears(i, w):
                second = dadd(second, D64_ONE)
            continue
        var block = w.unsafe_offset(a.i0 + i * a.i1)
        var some = False
        for e in range(a.i1):  # the block
            var v = block[unsafe_offset=e]
            some = some or not deq(v, D64_ZERO)
            if a.i3 != CK_WEIGHTS and not (dgt(v, D64_ZERO) and dlt(v, D64_INF)):
                first = dadd(first, D64_ONE)
        if a.i3 == CK_WEIGHTS and disnan(block[unsafe_offset=0]):
            first = dadd(first, D64_ONE)
        if some:
            second = dadd(second, D64_ONE)
    var dst = w.unsafe_offset(oh(w, OH_SUMS) + 2 * u)
    dst[unsafe_offset=0] = first
    dst[unsafe_offset=1] = second


# ---------------------------------------------------------------- the scales


@always_inline
def _span(u: Int, w: PW):
    """OC_SPAN. Of each column of x over run u: the largest |x|, and the largest 1 / |x| of those not 0."""
    var m = oh(w, OH_M)
    var x = w.unsafe_offset(oh(w, OH_X))
    var dst = w.unsafe_offset(oh(w, OH_SUMS) + 2 * u * m)
    for j in range(m):  # the columns
        var most = D64_ZERO
        var inverse = D64_ZERO
        for i in range(u * ODR_RUN, min((u + 1) * ODR_RUN, oh(w, OH_N))):  # the run
            var v = dabs(x[unsafe_offset=i * m + j])
            most = dmax(most, v)
            if not deq(v, D64_ZERO):
                inverse = dmax(inverse, ddiv(D64_ONE, v))
        dst[unsafe_offset=2 * j] = most
        dst[unsafe_offset=2 * j + 1] = inverse


@always_inline
def odr_scale(size: D64, most: D64, inverse: D64) -> D64:
    """ODRPACK's scale of a number of size |v| in a group whose largest is `most` and whose smallest that is not 0 is 1 / inverse: 1 / |v| where the
    group spans a factor of ten, else 1 / most; ten times the smallest one's for a 0; 1 where all are 0."""
    if deq(most, D64_ZERO):
        return D64_ONE
    if deq(size, D64_ZERO):
        return dmul(_TEN, inverse)
    return ddiv(D64_ONE, most if dlt(dmul(most, inverse), _TEN) else size)


@always_inline
def _scale(u: Int, w: PW):
    """OC_SCALE. The scales of observation u's corrections, out of the columns' spans."""
    var m = oh(w, OH_M)
    var span = w.unsafe_offset(oh(w, OH_SUMS))
    for j in range(m):  # the columns
        w[unsafe_offset=oh(w, OH_SD) + u * m + j] = odr_scale(dabs(w[unsafe_offset=oh(w, OH_X) + u * m + j]), span[unsafe_offset=2 * j],
                                                              span[unsafe_offset=2 * j + 1])


# ---------------------------------------------------------------- the sums


@always_inline
def _turned(l: PW, k: Int, column: Int, v: PW) -> D64:
    """Number `column` of L' v."""
    var s = D64_ZERO
    for b in range(k):  # the rows
        s = _sum_in(s, l[unsafe_offset=b * k + column], v[unsafe_offset=b])
    return s


@always_inline
def _costs(u: Int, a: QuadArgs, w: PW):
    """OC_COSTS. Run u's sums of eps' We eps, delta' Wd delta and |T delta|^2: i1 delta, i2 eps."""
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var far = D64_ZERO
    var near = D64_ZERO
    var size = D64_ZERO
    for i in range(u * ODR_RUN, min((u + 1) * ODR_RUN, oh(w, OH_N))):  # the run
        var le = w.unsafe_offset(oh(w, OH_LE) + i * oh(w, OH_LE_STEP))
        var ld = w.unsafe_offset(oh(w, OH_LD) + i * oh(w, OH_LD_STEP))
        var scale = w.unsafe_offset(oh(w, OH_SD) + i * oh(w, OH_SD_STEP))
        var eps = w.unsafe_offset(a.i2 + i * q)
        var delta = w.unsafe_offset(a.i1 + i * m)
        for l in range(q):  # the response
            var v = _turned(le, q, l, eps)
            far = _sum_in(far, v, v)
        for j in range(m):  # x's numbers
            var v = _turned(ld, m, j, delta)
            near = _sum_in(near, v, v)
            var t = dmul(scale[unsafe_offset=j], delta[unsafe_offset=j])
            size = _sum_in(size, t, t)
    var dst = w.unsafe_offset(oh(w, OH_SUMS) + 3 * u)
    dst[unsafe_offset=0] = far
    dst[unsafe_offset=1] = near
    dst[unsafe_offset=2] = size


@always_inline
def _sum(u: Int, a: QuadArgs, w: PW):
    """OC_SUM. Join u: of the i3 blocks of i1 words at i0, i2 apart by now, ODR_JOIN into the first, ascending: their sums, or (i4: 1) the
    largest."""
    var first = u * ODR_JOIN * a.i2
    var into = w.unsafe_offset(a.i0 + first * a.i1)
    for c in range(1, ODR_JOIN):  # the blocks after the first
        var at = first + c * a.i2
        if at >= a.i3:
            return
        var block = w.unsafe_offset(a.i0 + at * a.i1)
        for e in range(a.i1):  # the block
            var v = into[unsafe_offset=e]
            into[unsafe_offset=e] = dmax(v, block[unsafe_offset=e]) if a.i4 != 0 else dadd(v, block[unsafe_offset=e])


# ---------------------------------------------------------------- the step


@always_inline
def odr_kept(p: Int, q: Int, m: Int) -> Int:
    """The words an observation's elimination is kept in: the rows, K, G, E, C and d."""
    return q * (p + 1) + 2 * q * m + m * m + q * q + m


@always_inline
def _reduced(i: Int, w: PW, scr: PW, own: PW, eps: Int, delta: Int):
    """The module note's elimination at observation i: its q rows of p + 1 words at scr[0], then K, G, E (factored), C (factored) and d.
    own: m words."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var wide = p + 1
    var kk = q * wide
    var gg = kk + q * m
    var ee = gg + q * m
    var cc = ee + m * m
    var dd = cc + q * q
    var le = w.unsafe_offset(oh(w, OH_LE) + i * oh(w, OH_LE_STEP))
    var ld = w.unsafe_offset(oh(w, OH_LD) + i * oh(w, OH_LD_STEP))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var fd = w.unsafe_offset(oh(w, OH_FD) + i * oh(w, OH_FD_STEP))
    var scale = w.unsafe_offset(oh(w, OH_SD) + i * oh(w, OH_SD_STEP))
    var f = w.unsafe_offset(oh(w, OH_F) + i * q * p)
    var v = w.unsafe_offset(oh(w, OH_V) + i * q * m)
    var alpha = w[unsafe_offset=oh(w, OH_NUM) + NU_ALPHA]
    for r in range(q):  # L_e' F, L_e' V and L_e' eps
        for c in range(p):  # the parameters
            var s = D64_ZERO
            if fb[unsafe_offset=c] != UInt64(0):
                for b in range(q):  # the response
                    s = _sum_in(s, le[unsafe_offset=b * q + r], f[unsafe_offset=b * p + c])
            scr[unsafe_offset=r * wide + c] = s
        for c in range(m):  # x's numbers
            var s = D64_ZERO
            if fd[unsafe_offset=c] != UInt64(0):
                for b in range(q):  # the response
                    s = _sum_in(s, le[unsafe_offset=b * q + r], v[unsafe_offset=b * m + c])
            scr[unsafe_offset=kk + r * m + c] = s
        scr[unsafe_offset=r * wide + p] = _turned(le, q, r, w.unsafe_offset(eps + i * q))
    for c in range(m):  # L_d' delta
        own[unsafe_offset=c] = _turned(ld, m, c, w.unsafe_offset(delta + i * m))
    for r in range(m):  # E and d; a correction that is held is an equation of its own, t = 0
        var free = fd[unsafe_offset=r] != UInt64(0)
        for c in range(r + 1):  # the lower triangle
            var s = D64_ONE if r == c else D64_ZERO
            if free and fd[unsafe_offset=c] != UInt64(0):
                s = dmul(alpha, dmul(scale[unsafe_offset=r], scale[unsafe_offset=r])) if r == c else D64_ZERO
                for b in range(m):  # the factor's columns
                    s = _sum_in(s, ld[unsafe_offset=r * m + b], ld[unsafe_offset=c * m + b])
            scr[unsafe_offset=ee + r * m + c] = s
        var d = D64_ZERO
        if free:
            for b in range(m):  # the factor's columns
                d = _sum_in(d, ld[unsafe_offset=r * m + b], own[unsafe_offset=b])
        scr[unsafe_offset=dd + r] = d
    _ = chol_factor_d64(scr, ee, ee, m)  # (definite: Wd is, by OC_CHECK)
    for r in range(q):  # G, a row a solve
        chol_forward_d64(scr, ee, m, scr, kk + r * m, 1, gg + r * m, 1)
        chol_backward_d64(scr, ee, m, scr, gg + r * m, 1, gg + r * m, 1)
    for r in range(q):  # C, and what d takes from the right-hand side
        for c in range(r + 1):  # the lower triangle
            var s = D64_ONE if r == c else D64_ZERO
            for j in range(m):  # x's numbers
                s = _sum_in(s, scr[unsafe_offset=gg + r * m + j], scr[unsafe_offset=kk + c * m + j])
            scr[unsafe_offset=cc + r * q + c] = s
        var t = scr[unsafe_offset=r * wide + p]
        for j in range(m):  # x's numbers
            t = trsm_term_d64(scr[unsafe_offset=gg + r * m + j], scr[unsafe_offset=dd + j], t)
        scr[unsafe_offset=r * wide + p] = t
    _ = chol_factor_d64(scr, cc, cc, q)
    for c in range(wide):  # R^-1 of every column
        chol_forward_d64(scr, cc, q, scr, c, wide, c, wide)


@always_inline
def _reduced_again(i: Int, w: PW, scr: PW):
    """What `_reduced` left at scr[0] for the right-hand side D^2 (the step) at the same alpha: d and the rows' last column, all that differs."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var wide = p + 1
    var gg = q * wide + q * m
    var cc = gg + q * m + m * m
    var dd = cc + q * q
    var fd = w.unsafe_offset(oh(w, OH_FD) + i * oh(w, OH_FD_STEP))
    var scale = w.unsafe_offset(oh(w, OH_SD) + i * oh(w, OH_SD_STEP))
    for r in range(m):  # d
        var d = D64_ZERO
        if fd[unsafe_offset=r] != UInt64(0):
            d = dneg(dmul(dmul(scale[unsafe_offset=r], scale[unsafe_offset=r]), w[unsafe_offset=oh(w, OH_T) + i * m + r]))
        scr[unsafe_offset=dd + r] = d
    for r in range(q):  # what d takes from a right-hand side of 0
        var t = D64_ZERO
        for j in range(m):  # x's numbers
            t = trsm_term_d64(scr[unsafe_offset=gg + r * m + j], scr[unsafe_offset=dd + j], t)
        scr[unsafe_offset=r * wide + p] = t
    chol_forward_d64(scr, cc, q, scr, p, wide, p, wide)


@always_inline
def _turn_in(tri: PW, row: PW, first: Int, p: Int):
    """One row of p + 1 words, 0 before `first`, into the triangle by plane rotations."""
    for k in range(first, p + 1):  # the row's words
        var b = row[unsafe_offset=k]
        if deq(b, D64_ZERO):
            continue
        var a = tri[unsafe_offset=tri_at(k, k, p)]
        var r = dsqrt(_sum_in(dmul(a, a), b, b))
        var cosine = ddiv(a, r)
        var sine = ddiv(b, r)
        tri[unsafe_offset=tri_at(k, k, p)] = r
        for c in range(k + 1, p + 1):  # the columns after
            var t = tri[unsafe_offset=tri_at(k, c, p)]
            var v = row[unsafe_offset=c]
            tri[unsafe_offset=tri_at(k, c, p)] = _sum_in(dmul(cosine, t), sine, v)
            row[unsafe_offset=c] = trsm_term_d64(sine, t, dmul(cosine, v))


@always_inline
def _leaf(u: Int, a: QuadArgs, w: PW, scr: PW):
    """OC_LEAF. Run u's reduced rows as its triangle: i1 delta, i2 eps, i3 the second right-hand side, for the alpha of the launch before. The
    eliminations are kept (OH_KEPT): every factor of them is the same for both right-hand sides and for OC_BACK. scr: max(m, p + 1) words."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var each = odr_kept(p, q, oh(w, OH_M))
    var tri = w.unsafe_offset(oh(w, OH_TRI) + u * tri_words(p))
    for e in range(tri_words(p)):  # an empty triangle
        tri[unsafe_offset=e] = D64_ZERO
    for i in range(u * ODR_RUN, min((u + 1) * ODR_RUN, oh(w, OH_N))):  # the run
        var kept = w.unsafe_offset(oh(w, OH_KEPT) + i * each)
        if a.i3 != 0:
            _reduced_again(i, w, kept)
        else:
            _reduced(i, w, kept, scr, a.i2, a.i1)
        for r in range(q):  # the observation's rows, which the rotations use up
            for c in range(p + 1):  # the row
                scr[unsafe_offset=c] = kept[unsafe_offset=r * (p + 1) + c]
            _turn_in(tri, scr, 0, p)


@always_inline
def _join(u: Int, a: QuadArgs, w: PW, scr: PW):
    """OC_JOIN. ODR_JOIN of the i3 triangles, i2 apart by now, into the first, ascending."""
    var p = oh(w, OH_P)
    var words = tri_words(p)
    var first = u * ODR_JOIN * a.i2
    var into = w.unsafe_offset(oh(w, OH_TRI) + first * words)
    for c in range(1, ODR_JOIN):  # the triangles after the first
        var at = first + c * a.i2
        if at >= a.i3:
            return
        var tri = w.unsafe_offset(oh(w, OH_TRI) + at * words)
        for r in range(p + 1):  # its rows
            for e in range(r, p + 1):  # the row
                scr[unsafe_offset=e] = tri[unsafe_offset=tri_at(r, e, p)]
            _turn_in(into, scr, r, p)


@always_inline
def _held_rows(w: PW, tri: PW, scr: PW, alpha: D64):
    """What stands beside the observations' rows: s_k = 0 for a parameter that is held, sqrt(alpha) S_k s_k = 0 for a free one."""
    var p = oh(w, OH_P)
    var root = dsqrt(alpha)
    for k in range(p):  # the parameters
        var free = w[unsafe_offset=oh(w, OH_FB) + k] != UInt64(0)
        for e in range(k, p + 1):  # the row
            scr[unsafe_offset=e] = D64_ZERO
        scr[unsafe_offset=k] = dmul(root, w[unsafe_offset=oh(w, OH_SB) + k]) if free else D64_ONE
        _turn_in(tri, scr, k, p)


@always_inline
def _depends(tri: PW, k: Int, p: Int) -> Bool:
    """Whether the columns before column k of the triangle determine it, to rounding."""
    var length = D64_ZERO
    for r in range(k + 1):  # the column
        var v = tri[unsafe_offset=tri_at(r, k, p)]
        length = _sum_in(length, v, v)
    return not dgt(dabs(tri[unsafe_offset=tri_at(k, k, p)]), dmul(ODR_DEPENDENT, dsqrt(length)))


@always_inline
def _dropped(tri: PW, row: PW, p: Int):
    """Each column that the ones before it determine taken out of the triangle: what its row holds of the columns after it is turned into
    their rows, so that they are judged, and solved for, as if it were not there. Its own row is 0 from then on. row: p + 1 words."""
    for k in range(p):  # the parameters
        if not _depends(tri, k, p):
            continue
        for c in range(k, p + 1):  # the row
            row[unsafe_offset=c] = tri[unsafe_offset=tri_at(k, c, p)]
            tri[unsafe_offset=tri_at(k, c, p)] = D64_ZERO
        _turn_in(tri, row, k + 1, p)


@always_inline
def _core(a: QuadArgs, w: PW, scr: PW):
    """OC_CORE. The parameters' part of the step from the one triangle left, i3: 0 the step, R s = -c; 1 H^-1 D^2 of it, R z = R^-T S^2 s - c. One
    that the ones before it determine is not moved."""
    var p = oh(w, OH_P)
    var second = a.i3 != 0
    var tri = w.unsafe_offset(oh(w, OH_TRI))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var scale = w.unsafe_offset(oh(w, OH_SB))
    var told = w.unsafe_offset(oh(w, OH_OUT))
    var s = w.unsafe_offset(oh(w, OH_S))
    var x = w.unsafe_offset(oh(w, OH_S2) if second else oh(w, OH_S))
    _held_rows(w, tri, scr, w[unsafe_offset=oh(w, OH_NUM) + NU_ALPHA])
    _dropped(tri, scr, p)
    for k in range(p):  # the right-hand side, forward
        var t = D64_ZERO
        if second and not _depends(tri, k, p):
            t = dmul(dmul(scale[unsafe_offset=k], scale[unsafe_offset=k]), s[unsafe_offset=k])
            for r in range(k):  # the rows before
                t = trsm_term_d64(tri[unsafe_offset=tri_at(r, k, p)], scr[unsafe_offset=r], t)
            t = trsm_pivot_d64(t, tri[unsafe_offset=tri_at(k, k, p)])
        scr[unsafe_offset=k] = t
    var deficient = 0
    for back in range(p):  # the parameters, the last first
        var k = p - 1 - back
        if _depends(tri, k, p) or fb[unsafe_offset=k] == UInt64(0):
            deficient += 1 if fb[unsafe_offset=k] != UInt64(0) else 0
            x[unsafe_offset=k] = D64_ZERO
            continue
        var t = dsub(scr[unsafe_offset=k], tri[unsafe_offset=tri_at(k, p, p)])
        for c in range(k + 1, p):  # the solved ones
            t = trsm_term_d64(tri[unsafe_offset=tri_at(k, c, p)], x[unsafe_offset=c], t)
        x[unsafe_offset=k] = trsm_pivot_d64(t, tri[unsafe_offset=tri_at(k, k, p)])
    var length = D64_ZERO
    for k in range(p):  # the parameters
        var v = dmul(scale[unsafe_offset=k], s[unsafe_offset=k])
        length = _sum_in(length, v, dmul(scale[unsafe_offset=k], x[unsafe_offset=k]))
    if second:
        told[unsafe_offset=OU_CROSS] = length
    else:
        told[unsafe_offset=OU_STEP] = length
        told[unsafe_offset=OU_DEFICIENT] = UInt64(deficient)


@always_inline
def _back(i: Int, a: QuadArgs, w: PW, scr: PW):
    """OC_BACK. Observation i's part of the step (OC_CORE's i3), by the elimination that OC_LEAF kept of it. scr: m + q words."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var second = a.i3 != 0
    var kept = w.unsafe_offset(oh(w, OH_KEPT) + i * odr_kept(p, q, m))
    var wide = p + 1
    var kk = q * wide
    var ee = kk + 2 * q * m
    var cc = ee + m * m
    var dd = cc + q * q
    var y = m
    var s = w.unsafe_offset(oh(w, OH_S2) if second else oh(w, OH_S))
    var t = w.unsafe_offset((oh(w, OH_T2) if second else oh(w, OH_T)) + i * m)
    var fd = w.unsafe_offset(oh(w, OH_FD) + i * oh(w, OH_FD_STEP))
    for r in range(q):  # the rows at s
        var v = kept[unsafe_offset=r * wide + p]
        for c in range(p):  # the parameters
            v = _sum_in(v, kept[unsafe_offset=r * wide + c], s[unsafe_offset=c])
        scr[unsafe_offset=y + r] = v
    chol_backward_d64(kept, cc, q, scr, y, 1, y, 1)
    for j in range(m):  # d + K' of it
        var v = kept[unsafe_offset=dd + j]
        for r in range(q):  # the rows
            v = _sum_in(v, kept[unsafe_offset=kk + r * m + j], scr[unsafe_offset=y + r])
        scr[unsafe_offset=j] = v
    chol_forward_d64(kept, ee, m, scr, 0, 1, 0, 1)
    chol_backward_d64(kept, ee, m, scr, 0, 1, 0, 1)
    for j in range(m):  # x's numbers
        t[unsafe_offset=j] = dneg(scr[unsafe_offset=j]) if fd[unsafe_offset=j] != UInt64(0) else D64_ZERO


@always_inline
def _norms(u: Int, a: QuadArgs, w: PW, scr: PW):
    """OC_NORMS. Run u's part of |T t|^2 and of |J (the step)|^2; i3: of t' T^2 t2 instead."""
    var p = oh(w, OH_P)
    var q = oh(w, OH_Q)
    var m = oh(w, OH_M)
    var s = w.unsafe_offset(oh(w, OH_S))
    var length = D64_ZERO
    var moved = D64_ZERO
    var cross = D64_ZERO
    for i in range(u * ODR_RUN, min((u + 1) * ODR_RUN, oh(w, OH_N))):  # the run
        var scale = w.unsafe_offset(oh(w, OH_SD) + i * oh(w, OH_SD_STEP))
        var t = w.unsafe_offset(oh(w, OH_T) + i * m)
        if a.i3 != 0:
            var t2 = w.unsafe_offset(oh(w, OH_T2) + i * m)
            for j in range(m):  # x's numbers
                cross = _sum_in(cross, dmul(scale[unsafe_offset=j], t[unsafe_offset=j]), dmul(scale[unsafe_offset=j], t2[unsafe_offset=j]))
            continue
        var le = w.unsafe_offset(oh(w, OH_LE) + i * oh(w, OH_LE_STEP))
        var ld = w.unsafe_offset(oh(w, OH_LD) + i * oh(w, OH_LD_STEP))
        var fb = w.unsafe_offset(oh(w, OH_FB))
        var fd = w.unsafe_offset(oh(w, OH_FD) + i * oh(w, OH_FD_STEP))
        for r in range(q):  # F s + V t
            var v = D64_ZERO
            for c in range(p):  # the parameters
                if fb[unsafe_offset=c] != UInt64(0):
                    v = _sum_in(v, w[unsafe_offset=oh(w, OH_F) + (i * q + r) * p + c], s[unsafe_offset=c])
            for c in range(m):  # x's numbers
                if fd[unsafe_offset=c] != UInt64(0):
                    v = _sum_in(v, w[unsafe_offset=oh(w, OH_V) + (i * q + r) * m + c], t[unsafe_offset=c])
            scr[unsafe_offset=r] = v
        for r in range(q):  # the response
            var v = _turned(le, q, r, scr)
            moved = _sum_in(moved, v, v)
        for j in range(m):  # x's numbers
            var v = _turned(ld, m, j, t)
            moved = _sum_in(moved, v, v)
            var e = dmul(scale[unsafe_offset=j], t[unsafe_offset=j])
            length = _sum_in(length, e, e)
    var dst = w.unsafe_offset(oh(w, OH_SUMS) + 3 * u)
    dst[unsafe_offset=0] = length
    dst[unsafe_offset=1] = moved
    dst[unsafe_offset=2] = cross


@always_inline
def _trial(u: Int, a: QuadArgs, w: PW):
    """OC_TRIAL. i0 beta, i1 delta, and the step added: i2, i4. Unit n is the parameters'."""
    var p = oh(w, OH_P)
    var m = oh(w, OH_M)
    if u < oh(w, OH_N):
        for j in range(u * m, (u + 1) * m):  # x's numbers
            w[unsafe_offset=a.i4 + j] = dadd(w[unsafe_offset=a.i1 + j], w[unsafe_offset=oh(w, OH_T) + j])
        return
    var size = D64_ZERO
    for k in range(p):  # the parameters
        var v = dadd(w[unsafe_offset=a.i0 + k], w[unsafe_offset=oh(w, OH_S) + k])
        w[unsafe_offset=a.i2 + k] = v
        var scaled = dmul(w[unsafe_offset=oh(w, OH_SB) + k], v)
        size = _sum_in(size, scaled, scaled)
    w[unsafe_offset=oh(w, OH_OUT) + OU_SIZE] = size


# ---------------------------------------------------------------- at the end


@always_inline
def _covariance(a: QuadArgs, w: PW, scr: PW):
    """OC_COVARIANCE. (R'R)^-1 of the one triangle left, alpha 0, into i1 (p x p, 0 for a parameter that is held or not determined), then
    1 / (|R S^-1| |S R^-1|) in the largest column's sum, S the parameters' scales, over the parameters that are determined (0: none is), then an
    integer: how many are not."""
    var p = oh(w, OH_P)
    var tri = w.unsafe_offset(oh(w, OH_TRI))
    var fb = w.unsafe_offset(oh(w, OH_FB))
    var scale = w.unsafe_offset(oh(w, OH_SB))
    var dst = w.unsafe_offset(a.i1)
    var inverse = scr
    _held_rows(w, tri, scr.unsafe_offset(p * p), D64_ZERO)
    _dropped(tri, scr.unsafe_offset(p * p), p)
    var gone = scr.unsafe_offset(p * p)  # 1 where the columns before determine one: asked once a column, the row's words are free now
    for k in range(p):  # the parameters
        gone[unsafe_offset=k] = UInt64(1) if _depends(tri, k, p) else UInt64(0)
    var deficient = 0
    var most = D64_ZERO
    var most_inverse = D64_ZERO
    for c in range(p):  # the columns of R^-1
        for r in range(p):  # the column
            inverse[unsafe_offset=r * p + c] = D64_ZERO
        if fb[unsafe_offset=c] == UInt64(0):
            continue
        if gone[unsafe_offset=c] != UInt64(0):
            deficient += 1
            continue
        var length = D64_ZERO
        var length_inverse = D64_ZERO
        for back in range(c + 1):  # the rows, from the diagonal up
            var r = c - back
            length = dadd(length, dabs(tri[unsafe_offset=tri_at(r, c, p)]))
            if gone[unsafe_offset=r] != UInt64(0):
                continue
            var t = D64_ONE if r == c else D64_ZERO
            for e in range(r + 1, c + 1):  # the rows below
                t = trsm_term_d64(tri[unsafe_offset=tri_at(r, e, p)], inverse[unsafe_offset=e * p + c], t)
            t = trsm_pivot_d64(t, tri[unsafe_offset=tri_at(r, r, p)])
            inverse[unsafe_offset=r * p + c] = t
            length_inverse = dadd(length_inverse, dmul(scale[unsafe_offset=r], dabs(t)))
        most = dmax(most, ddiv(length, scale[unsafe_offset=c]))
        most_inverse = dmax(most_inverse, length_inverse)
    for r in range(p):  # R^-1 R^-T
        for c in range(r + 1):  # the lower triangle, and its mirror
            var s = D64_ZERO
            for e in range(r, p):  # the columns both rows have
                s = _sum_in(s, inverse[unsafe_offset=r * p + e], inverse[unsafe_offset=c * p + e])
            dst[unsafe_offset=r * p + c] = s
            dst[unsafe_offset=c * p + r] = s
    dst[unsafe_offset=p * p] = ddiv(D64_ONE, dmul(most, most_inverse)) if dgt(most, D64_ZERO) else D64_ZERO
    dst[unsafe_offset=p * p + 1] = UInt64(deficient)


@always_inline
def _plus(u: Int, a: QuadArgs, w: PW):
    """OC_PLUS. x + delta into i3 (i1 delta), and eps + y into i4 (i2 eps; i5: 1 where there is a y)."""
    var m = oh(w, OH_M)
    var q = oh(w, OH_Q)
    for j in range(u * m, (u + 1) * m):  # x's numbers
        w[unsafe_offset=a.i3 + j] = dadd(w[unsafe_offset=oh(w, OH_X) + j], w[unsafe_offset=a.i1 + j])
    for l in range(u * q, (u + 1) * q):  # the response
        var e = w[unsafe_offset=a.i2 + l]
        w[unsafe_offset=a.i4 + l] = dadd(e, w[unsafe_offset=oh(w, OH_Y) + l]) if a.i5 != 0 else e


@always_inline
def _differ(u: Int, a: QuadArgs, w: PW):
    """OC_DIFFER. Of the i2 observations of i3 words at i0 and at i1, how many entries of run u differ."""
    var count = 0
    for e in range(u * ODR_RUN * a.i3, min((u + 1) * ODR_RUN, a.i2) * a.i3):  # the run's entries
        var x = w[unsafe_offset=a.i0 + e]
        var y = w[unsafe_offset=a.i1 + e]
        if not deq(x, y) and not dlt(dabs(dsub(x, y)), dmul(_DIFFERS, dadd(dabs(x), dabs(y)))):
            count += 1
    w[unsafe_offset=oh(w, OH_SUMS) + u] = dfrom_int(count)


@always_inline
def odr_quotients_most(p: Int, m: Int) -> Int:
    """The evaluations of one observation's quotients: at it, then above and below each unknown."""
    return 2 * (p + m) + 1


@always_inline
def odr_cell[CELL: Int, EV: Int = EV_PLAN](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """Unit u of the launch CELL (odr/words.mojo OC_*): plan the programs, w the column's words, scr the unit's own. EV: the evaluator
    of the three launches that evaluate one (optimize/points_asked_cells.mojo; the columns that ask: odr/asked.mojo)."""
    comptime if EV == EV_ASK:
        pa_begin[DType.uint64](plan.unsafe_offset(a.i9), scr, odr_quotients_most(oh(w, OH_P), oh(w, OH_M)) if CELL == OC_QUOTIENTS else 1)
    comptime if CELL == OC_VALUES:
        _values[EV](u, a, plan, w, scr)
    elif CELL == OC_SLOPES:
        comptime if EV == EV_PLAN:
            _slopes(u, a, plan, w, scr)
        else:
            _slopes_asked[EV](u, a, plan, w, scr)
    elif CELL == OC_QUOTIENTS:
        _quotients[EV](u, a, plan, w, scr)
    elif CELL == OC_WEIGHT:
        _weight(u, a, w, scr)
    elif CELL == OC_CHECK:
        _check(u, a, w)
    elif CELL == OC_COSTS:
        _costs(u, a, w)
    elif CELL == OC_SUM:
        _sum(u, a, w)
    elif CELL == OC_LEAF:
        _leaf(u, a, w, scr)
    elif CELL == OC_JOIN:
        _join(u, a, w, scr)
    elif CELL == OC_CORE:
        _core(a, w, scr)
    elif CELL == OC_BACK:
        _back(u, a, w, scr)
    elif CELL == OC_NORMS:
        _norms(u, a, w, scr)
    elif CELL == OC_TRIAL:
        _trial(u, a, w)
    elif CELL == OC_SPAN:
        _span(u, w)
    elif CELL == OC_SCALE:
        _scale(u, w)
    elif CELL == OC_DIFFER:
        _differ(u, a, w)
    elif CELL == OC_COVARIANCE:
        _covariance(a, w, scr)
    elif CELL == OC_PLUS:
        _plus(u, a, w)
    elif CELL == OC_FLAGS:
        # word u of i0 as 0 or 1 into i1; i2: zeros, whatever it holds
        w[unsafe_offset=a.i1 + u] = UInt64(0) if a.i2 != 0 or deq(w[unsafe_offset=a.i0 + u], D64_ZERO) else UInt64(1)
    elif CELL == OC_MATRIX:
        _matrix(u, a, w)
