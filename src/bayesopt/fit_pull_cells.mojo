# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENT IN A FIT'S DATA, one function a launch (bayesopt/cells.mojo); the driver, with the implicit function: bayesopt/fit_pull.mojo.

Given the gradient in the model's numbers (bayesopt/words.mojo A MODEL), with M = L^-1, a = K^-1 (y - mu) and 1 the vector of ones,
    in M        K  <- -(M' Phi(Mb M') M), Phi the lower triangle with half the diagonal
    in alpha    b = K^-1 ab;    y <- b,    mu <- -1' b,    K <- -b a'
    in mu       c = mub / (1' K^-1 1);    y <- c K^-1 1,    K <- -c (K^-1 1) a'
    in the objective f = (log likelihood + priors) / n    y <- -a / n,    K <- (a a' - K^-1) / 2n
and K's symmetric gradient goes to the points, the logarithms of the lengthscales and of the scale, and the diagonal: a row a unit.
The last of the four alone is the gradient of f itself, which the driver's differences are taken of.
No allocation, no state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dfma, dfrom_int, dgt, dlt, dmul, dneg, dsub, dto_int
from optimize.quad_words import QuadArgs
from bayesopt.fit_cells import BO_NOISE_LEAST, bw
from bayesopt.kernel import BW, bo_distance2, bo_kernel
from bayesopt.words import (
    MR_MEAN, MR_NOISE, MR_VALUE, MR_YMEAN, MR_YSD, W_B2, W_BOX, W_BX, W_COEF, W_D, W_F2, W_FIXED, W_I, W_KBAR, W_KERNEL, W_M, W_MB, W_MU, W_N,
    W_NEGATED, W_NV, W_P2, W_Q2, W_R1, W_R2, W_SCALE_Y, W_STAND, W_STARTS, W_TH, W_U, W_X, W_XU, W_Y, W_YS, model_cols, model_rows,
)


@always_inline
def fp_row_words(d: Int) -> Int:
    """A point's gradients: d in it, d + 1 in the logarithms of the lengthscales and the scale, K_ii, y."""
    return 2 * d + 3


@always_inline
def _bar(w: BW, o: Int, row: Int) -> BW:
    """Row `row` of output o's part of the gradient that is given."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    return w.unsafe_offset(bw(w, W_MB) + (o * model_rows(n) + row) * model_cols(n, d))


@always_inline
def fp_low(u: Int, w: BW):
    """BC_FP_LOW. Row u % n of Phi(Mb M'), and number u % n of M ab."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var o = u // n
    var i = u - o * n
    var given = _bar(w, o, i).unsafe_offset(d)
    var inverse = w.unsafe_offset(bw(w, W_I) + o * n * n)
    var to = w.unsafe_offset(bw(w, W_P2) + u * n)
    for j in range(n):  # the row
        var t = D64_ZERO
        if j <= i:
            for k in range(j + 1):  # the row of M
                t = dfma(given[unsafe_offset=k], inverse[unsafe_offset=j * n + k], t)
            if j == i:
                t = dmul(D64_HALF, t)
        to[unsafe_offset=j] = t
    var first = D64_ZERO
    for k in range(i + 1):  # the row of M
        first = dfma(inverse[unsafe_offset=i * n + k], _bar(w, o, k)[unsafe_offset=d + n], first)
    w[unsafe_offset=bw(w, W_B2) + o * 3 * n + i] = first


@always_inline
def fp_next(u: Int, w: BW):
    """BC_FP_NEXT. Row u % n of that times M; numbers u % n of K^-1 ab and K^-1 1."""
    var n = bw(w, W_N)
    var o = u // n
    var i = u - o * n
    var inverse = w.unsafe_offset(bw(w, W_I) + o * n * n)
    var low = w.unsafe_offset(bw(w, W_P2) + u * n)
    var to = w.unsafe_offset(bw(w, W_Q2) + u * n)
    for j in range(n):  # the row
        var t = D64_ZERO
        for k in range(j, i + 1):  # both triangles
            t = dfma(low[unsafe_offset=k], inverse[unsafe_offset=k * n + j], t)
        to[unsafe_offset=j] = t
    var own = w.unsafe_offset(bw(w, W_B2) + o * 3 * n)
    var ones = w.unsafe_offset(bw(w, W_U) + o * 3 * n + n)
    var first = D64_ZERO
    var second = D64_ZERO
    for k in range(i, n):  # column i of M
        first = dfma(inverse[unsafe_offset=k * n + i], own[unsafe_offset=k], first)
        second = dfma(inverse[unsafe_offset=k * n + i], ones[unsafe_offset=k], second)
    own[unsafe_offset=n + i] = first
    own[unsafe_offset=2 * n + i] = second


@always_inline
def fp_mean(o: Int, w: BW):
    """BC_FP_MEAN. The gradient in output o's constant mean over 1' K^-1 1."""
    var n = bw(w, W_N)
    var own = w.unsafe_offset(bw(w, W_B2) + o * 3 * n + n)
    var ones = w.unsafe_offset(bw(w, W_U) + o * 3 * n + n)
    var total = _bar(w, o, n)[unsafe_offset=bw(w, W_D) + MR_MEAN]
    var below = D64_ZERO
    for i in range(n):  # the points
        total = dsub(total, own[unsafe_offset=i])
        below = dfma(ones[unsafe_offset=i], ones[unsafe_offset=i], below)
    w[unsafe_offset=bw(w, W_MU) + o] = ddiv(total, below)


@always_inline
def _objective_weight(w: BW, o: Int, settled: Bool) -> D64:
    var over = ddiv(D64_ONE, dfrom_int(bw(w, W_N)))
    return dmul(_bar(w, o, bw(w, W_N) + 1)[unsafe_offset=bw(w, W_D) + MR_VALUE], over) if settled else over


@always_inline
def fp_kbar(u: Int, a: QuadArgs, w: BW):
    """BC_FP_KBAR. Row u % n of the gradient in problem u // n's K. i0: 1 with all four parts of the module note, 0 the last one alone."""
    var n = bw(w, W_N)
    var p = u // n
    var i = u - p * n
    var o = p // bw(w, W_STARTS)
    var settled = a.i0 != 0
    var weight = dmul(D64_HALF, _objective_weight(w, o, settled))
    var inverse = w.unsafe_offset(bw(w, W_I) + p * n * n)
    var alpha = w.unsafe_offset(bw(w, W_U) + p * 3 * n + 2 * n)
    var next = w.unsafe_offset(bw(w, W_Q2) + o * n * n)
    var back = w.unsafe_offset(bw(w, W_B2) + o * 3 * n + n)
    var ones = w.unsafe_offset(bw(w, W_B2) + o * 3 * n + 2 * n)
    var to = w.unsafe_offset(bw(w, W_KBAR) + u * n)
    var mean = w[unsafe_offset=bw(w, W_MU) + o] if settled else D64_ZERO
    for j in range(n):  # the row
        var precision = D64_ZERO
        var twice = D64_ZERO
        for k in range(max(i, j), n):  # the rows of M below both
            precision = dfma(inverse[unsafe_offset=k * n + i], inverse[unsafe_offset=k * n + j], precision)
            if settled:
                twice = dfma(inverse[unsafe_offset=k * n + i], next[unsafe_offset=k * n + j], twice)
                twice = dfma(inverse[unsafe_offset=k * n + j], next[unsafe_offset=k * n + i], twice)
        var t = dmul(weight, dsub(dmul(alpha[unsafe_offset=i], alpha[unsafe_offset=j]), precision))
        if settled:
            twice = dfma(back[unsafe_offset=i], alpha[unsafe_offset=j], twice)
            twice = dfma(back[unsafe_offset=j], alpha[unsafe_offset=i], twice)
            var both = dadd(dmul(ones[unsafe_offset=i], alpha[unsafe_offset=j]), dmul(ones[unsafe_offset=j], alpha[unsafe_offset=i]))
            twice = dfma(mean, both, twice)
            t = dsub(t, dmul(D64_HALF, twice))
        to[unsafe_offset=j] = t


@always_inline
def fp_row(u: Int, a: QuadArgs, w: BW):
    """BC_FP_ROW. The gradients of point u % n of problem u // n (`fp_row_words`), out of its row of K's, to i1; i0 as BC_FP_KBAR's."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var p = u // n
    var i = u - p * n
    var o = p // bw(w, W_STARTS)
    var settled = a.i0 != 0
    var to = w.unsafe_offset(a.i1 + u * fp_row_words(d))
    for k in range(2 * d + 1):  # the numbers
        to[unsafe_offset=k] = D64_ZERO
    var th = w.unsafe_offset(bw(w, W_TH) + p * (d + 2))
    var x = w.unsafe_offset(bw(w, W_XU))
    var row = w.unsafe_offset(bw(w, W_KBAR) + u * n)
    var kind = bw(w, W_KERNEL)
    var scale = th[unsafe_offset=d]
    for j in range(n):  # the row
        var c = row[unsafe_offset=j]
        var slope = D64_ZERO
        var r2 = bo_distance2(x.unsafe_offset(i * d), x.unsafe_offset(j * d), th, d)
        var value = bo_kernel(kind, r2, scale, slope)
        to[unsafe_offset=2 * d] = dfma(c, value, to[unsafe_offset=2 * d])
        var part = dmul(c, slope)
        for k in range(d):  # the variables
            var z = ddiv(dsub(x[unsafe_offset=i * d + k], x[unsafe_offset=j * d + k]), th[unsafe_offset=k])
            to[unsafe_offset=k] = dfma(dneg(dmul(D64_TWO, part)), ddiv(z, th[unsafe_offset=k]), to[unsafe_offset=k])
            to[unsafe_offset=d + k] = dfma(part, dmul(z, z), to[unsafe_offset=d + k])
    to[unsafe_offset=2 * d + 1] = row[unsafe_offset=i]
    var alpha = w[unsafe_offset=bw(w, W_U) + p * 3 * n + 2 * n + i]
    var y = dneg(dmul(_objective_weight(w, o, settled), alpha))
    if settled:
        var own = w.unsafe_offset(bw(w, W_B2) + o * 3 * n)
        y = dadd(y, dadd(own[unsafe_offset=n + i], _bar(w, o, i)[unsafe_offset=d + n + 2]))
        y = dfma(w[unsafe_offset=bw(w, W_MU) + o], own[unsafe_offset=2 * n + i], y)
    to[unsafe_offset=2 * d + 2] = y


@always_inline
def fp_sum(p: Int, a: QuadArgs, w: BW):
    """BC_FP_SUM. Over the points of problem p, the d + 2 numbers behind the first d of their rows at i1; i0: 1 with the gradient given in the
    points' noise beside K_ii's."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var to = w.unsafe_offset(bw(w, W_F2) + p * (d + 2))
    for k in range(d + 2):  # the numbers
        var t = D64_ZERO
        for i in range(n):  # the points
            t = dadd(t, w[unsafe_offset=a.i1 + (p * n + i) * fp_row_words(d) + d + k])
            if a.i0 != 0 and k == d + 1:
                t = dadd(t, _bar(w, p, i)[unsafe_offset=d + n + 1])
        to[unsafe_offset=k] = t


@always_inline
def fp_join(u: Int, w: BW):
    """BC_FP_JOIN. Number u of the settled rows with what the fitted numbers' way adds: the difference of the output's two problems times COEF."""
    var each = bw(w, W_N) * fp_row_words(bw(w, W_D))
    var o = u // each
    var e = u - o * each
    var from_ = w.unsafe_offset(bw(w, W_R2) + 2 * o * each)
    var at = bw(w, W_R1) + u
    w[unsafe_offset=at] = dfma(w[unsafe_offset=bw(w, W_COEF) + o], dsub(from_[unsafe_offset=e], from_[unsafe_offset=each + e]), w[unsafe_offset=at])


@always_inline
def _noise_bar(w: BW, o: Int, i: Int) -> D64:
    """The gradient in the standardized noise of outcome o of point i, where it was given (the model's own noise is their mean)."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var own = dadd(w[unsafe_offset=bw(w, W_R1) + (o * n + i) * fp_row_words(d) + 2 * d + 1], _bar(w, o, i)[unsafe_offset=d + n + 1])
    return dadd(own, ddiv(_bar(w, o, n)[unsafe_offset=d + MR_NOISE], dfrom_int(n)))


@always_inline
def fp_outcomes(o: Int, w: BW):
    """BC_FP_OUTCOMES. The gradients in output o's mean and deviation; 0 in one that was not taken from the outcomes."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var sd = w[unsafe_offset=bw(w, W_STAND) + 2 * o + 1]
    var y = w.unsafe_offset(bw(w, W_Y) + o * n)
    var numbers = _bar(w, o, n + 1).unsafe_offset(d)
    var first = numbers[unsafe_offset=MR_YMEAN]
    var second = numbers[unsafe_offset=MR_YSD]
    var squares = D64_ZERO
    for i in range(n):  # the points
        var part = ddiv(w[unsafe_offset=bw(w, W_R1) + (o * n + i) * fp_row_words(d) + 2 * d + 2], sd)
        first = dsub(first, part)
        second = dsub(second, dmul(part, y[unsafe_offset=i]))
        squares = dfma(y[unsafe_offset=i], y[unsafe_offset=i], squares)
        if bw(w, W_FIXED) != 0:
            var noise = w[unsafe_offset=bw(w, W_NV) + o * n + i]
            if not deq(noise, BO_NOISE_LEAST):
                second = dsub(second, ddiv(dmul(dmul(D64_TWO, noise), _noise_bar(w, o, i)), sd))
    var taken = bw(w, W_SCALE_Y) != 0
    # (outcomes scaled to deviation 1 have squares that sum to n - 1; ones that did not move were left unscaled, and theirs to 0)
    var moved = taken and n > 1 and dgt(squares, dmul(D64_HALF, dfrom_int(n - 1)))
    var to = w.unsafe_offset(bw(w, W_YS) + 2 * o)
    to[unsafe_offset=0] = first if taken else D64_ZERO
    to[unsafe_offset=1] = second if moved else D64_ZERO


@always_inline
def fp_box(j: Int, a: QuadArgs, w: BW):
    """BC_FP_BOX. The gradients in the corner and the width of variable j's box, and the points that set them, the first of equal ones; i0: 0 where
    the box was given."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var to = w.unsafe_offset(bw(w, W_BX) + 4 * j)
    to[unsafe_offset=2] = dneg(D64_ONE)
    to[unsafe_offset=3] = dneg(D64_ONE)
    if a.i0 == 0:
        return
    var width = w[unsafe_offset=bw(w, W_BOX) + d + j]
    var corner = D64_ZERO
    var wide = D64_ZERO
    for o in range(bw(w, W_M)):  # the outputs
        corner = dadd(corner, _bar(w, o, n)[unsafe_offset=j])
        wide = dadd(wide, _bar(w, o, n + 1)[unsafe_offset=j])
        for i in range(n):  # the points
            var part = ddiv(w[unsafe_offset=bw(w, W_R1) + (o * n + i) * fp_row_words(d) + j], width)
            corner = dsub(corner, part)
            wide = dsub(wide, dmul(part, w[unsafe_offset=bw(w, W_XU) + i * d + j]))
    var x = w.unsafe_offset(bw(w, W_X) + j)
    var least = 0
    var most = 0
    for i in range(1, n):  # the points
        if dlt(x[unsafe_offset=i * d], x[unsafe_offset=least * d]):
            least = i
        if dgt(x[unsafe_offset=i * d], x[unsafe_offset=most * d]):
            most = i
    to[unsafe_offset=0] = corner
    to[unsafe_offset=1] = wide
    to[unsafe_offset=2] = dfrom_int(least)
    if dgt(x[unsafe_offset=most * d], x[unsafe_offset=least * d]):  # (a variable that does not move has the width 1)
        to[unsafe_offset=3] = dfrom_int(most)


@always_inline
def fp_x(t: Int, a: QuadArgs, w: BW):
    """BC_FP_X. The gradient in number t of the points, to i0 + t."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var i = t // d
    var j = t - i * d
    var total = D64_ZERO
    for o in range(bw(w, W_M)):  # the outputs
        total = dadd(total, w[unsafe_offset=bw(w, W_R1) + (o * n + i) * fp_row_words(d) + j])
    total = ddiv(total, w[unsafe_offset=bw(w, W_BOX) + d + j])
    var box = w.unsafe_offset(bw(w, W_BX) + 4 * j)
    var most = dto_int(box[unsafe_offset=3])
    if dto_int(box[unsafe_offset=2]) == i:
        total = dadd(total, box[unsafe_offset=0])
        if most >= 0:
            total = dsub(total, box[unsafe_offset=1])
    if most == i:
        total = dadd(total, box[unsafe_offset=1])
    w[unsafe_offset=a.i0 + t] = total


@always_inline
def fp_y(t: Int, a: QuadArgs, w: BW):
    """BC_FP_Y. The gradient in outcome t (point t // m, output t % m), to i0 + t."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var m = bw(w, W_M)
    var i = t // m
    var o = t - i * m
    var own = w[unsafe_offset=bw(w, W_R1) + (o * n + i) * fp_row_words(d) + 2 * d + 2]
    var total = ddiv(own, w[unsafe_offset=bw(w, W_STAND) + 2 * o + 1])
    var both = w.unsafe_offset(bw(w, W_YS) + 2 * o)
    total = dadd(total, ddiv(both[unsafe_offset=0], dfrom_int(n)))
    if n > 1:
        total = dadd(total, ddiv(dmul(both[unsafe_offset=1], w[unsafe_offset=bw(w, W_Y) + o * n + i]), dfrom_int(n - 1)))
    w[unsafe_offset=a.i0 + t] = dneg(total) if o == 0 and bw(w, W_NEGATED) != 0 else total


@always_inline
def fp_noise(t: Int, a: QuadArgs, w: BW):
    """BC_FP_NOISE. The gradient in the given variance of outcome t, to i0 + t; 0 in one that was raised to the least taken."""
    var n = bw(w, W_N)
    var m = bw(w, W_M)
    var i = t // m
    var o = t - i * m
    var sd = w[unsafe_offset=bw(w, W_STAND) + 2 * o + 1]
    var least = deq(w[unsafe_offset=bw(w, W_NV) + o * n + i], BO_NOISE_LEAST)
    w[unsafe_offset=a.i0 + t] = D64_ZERO if least else ddiv(_noise_bar(w, o, i), dmul(sd, sd))
