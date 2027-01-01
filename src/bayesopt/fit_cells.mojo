# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ARITHMETIC OF A PROCESS' FIT, one function a launch; a host task's turn and a device thread run the same ones (bayesopt/cells.mojo). The
driver: bayesopt/fit.mojo. The words: bayesopt/words.mojo.

A PROBLEM is one output from one start; every launch does all of them. With K = scale c(X, X) + noise,
    log likelihood = -1/2 (y - mu)' K^-1 (y - mu) - 1/2 log |K| - n / 2 log 2 pi,      mu = 1' K^-1 y / 1' K^-1 1,
mu the constant that makes it largest, so it moves with the others and adds nothing to their gradient,
    d / d theta = 1/2 sum_ij (alpha_i alpha_j - K^-1_ij) dK_ij / d theta,     theta the logarithms of the lengthscales, the scale and the noise.
What a search minimizes is minus that and the priors' logarithms, over n, as GPyTorch's exact likelihood is over its data.

THE FACTOR is made a column a launch, a row a unit: the unit of row j + 1, whose last entry before the diagonal is column j's, goes on to its
own pivot, so the next launch finds it and no launch is for the diagonal alone. The words are cholesky/chol_cell.mojo's `chol_factor_d64`'s. A pivot that is not above 0 is NaN from there on.
No allocation, no state."""
from checks.numerics import _nd_inf
from cholesky.chol_cell import chol_rest_d64
from cholesky.trsm_cell import trsm_pivot_d64, trsm_term_d64
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfma, dfrom_f32, dfrom_int, dgt, dlog, dlt, dmax, dmin, dmul, dneg,
    dsqrt, dsub, dto_f32,
)
from optimize.linalg_body import PF
from optimize.quad_words import QuadArgs
from usermodel.asked import ASK_PENDING, ask_pending, ask_pending_row, ask_row_at
from bayesopt.kernel import BW, bo_distance2, bo_kernel
from bayesopt.words import (
    FE_LEN, FE_MEAN, FE_STATUS, FE_VALUE, MODEL_MAGIC, MR_INFERRED, MR_KERNEL, MR_MAGIC, MR_MEAN, MR_NOISE, MR_SCALE, MR_STATUS, MR_VALUE,
    MR_YMEAN, MR_YSD, W_ACT, W_BOX, W_D, W_E, W_FIXED, W_FREE_SCALE, W_G, W_I, W_K, W_KERNEL, W_L, W_M, W_N, W_NEGATED, W_NV, W_OUT, W_PRIOR,
    W_SCALE_Y, W_STAND, W_STARTS, W_TH, W_U, W_X, W_XU, W_Y, W_YRAW, model_cols, model_rows,
)

comptime _HALF_LOG_2PI = UInt64(0x3FED67F1C864BEB5)   # 0.9189385332046728
comptime _SD_LEAST = UInt64(0x3E45798EE2308C3A)       # 1e-8: an outcome that does not move is left unscaled
comptime BO_NOISE_LEAST = UInt64(0x3E45798EE2308C3A)  # 1e-8 of the outcomes' variance: the least noise taken
#: the priors (C. Hvarfner, E. Hellsten and L. Nardi, 2024): log l ~ N(sqrt 2 + log(d) / 2, 3), log noise ~ N(-4, 1)
comptime _SQRT2 = UInt64(0x3FF6A09E667F3BCD)
comptime _THREE = UInt64(0x4008000000000000)
comptime _HALF_LOG_3 = UInt64(0x3FE193EA7AAD030B)     # 0.5493061443340549
comptime _NOISE_MIDDLE = UInt64(0xC010000000000000)   # -4


@always_inline
def bw(w: BW, field: Int) -> Int:
    """A size, or a part's place."""
    return Int(w[unsafe_offset=field])


@always_inline
def bo_on(w: BW, b: Int) -> Bool:
    """Whether anything is asked of problem or batch b (its place 0: of every one; the frame itself lies there)."""
    var at = bw(w, W_ACT)
    return at == 0 or w[unsafe_offset=at + b] != UInt64(0)


@always_inline
def bo_range(j: Int, w: BW):
    """BC_RANGE. Variable j's least number over the points and the width to its largest; 1 for one that does not move."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var x = w.unsafe_offset(bw(w, W_X))
    var least = x[unsafe_offset=j]
    var most = least
    for i in range(1, n):  # the points
        least = dmin(least, x[unsafe_offset=i * d + j])
        most = dmax(most, x[unsafe_offset=i * d + j])
    var width = dsub(most, least)
    var box = w.unsafe_offset(bw(w, W_BOX))
    box[unsafe_offset=j] = least
    box[unsafe_offset=d + j] = width if dgt(width, D64_ZERO) else D64_ONE


@always_inline
def _raw(w: BW, o: Int, i: Int) -> D64:
    var v = w[unsafe_offset=bw(w, W_YRAW) + i * bw(w, W_M) + o]
    return dneg(v) if o == 0 and bw(w, W_NEGATED) != 0 else v


@always_inline
def bo_stand(o: Int, w: BW):
    """BC_STAND. Output o's mean and its deviation over n - 1; 0 and 1 where the outcomes are left as they are."""
    var n = bw(w, W_N)
    var at = w.unsafe_offset(bw(w, W_STAND) + 2 * o)
    at[unsafe_offset=0] = D64_ZERO
    at[unsafe_offset=1] = D64_ONE
    if bw(w, W_SCALE_Y) == 0:
        return
    var total = D64_ZERO
    for i in range(n):  # the points
        total = dadd(total, _raw(w, o, i))
    var mean = ddiv(total, dfrom_int(n))
    at[unsafe_offset=0] = mean
    if n < 2:
        return
    var squares = D64_ZERO
    for i in range(n):  # the points
        var e = dsub(_raw(w, o, i), mean)
        squares = dfma(e, e, squares)
    var deviation = dsqrt(ddiv(squares, dfrom_int(n - 1)))
    if not dlt(deviation, _SD_LEAST):
        at[unsafe_offset=1] = deviation


@always_inline
def bo_unit(t: Int, a: QuadArgs, w: BW):
    """BC_UNIT. Number t of the points at i0, in the box whose corner stands at i2 and whose widths stand at i3, to i1."""
    var j = t % bw(w, W_D)
    w[unsafe_offset=a.i1 + t] = ddiv(dsub(w[unsafe_offset=a.i0 + t], w[unsafe_offset=a.i2 + j]), w[unsafe_offset=a.i3 + j])


@always_inline
def bo_outcome(t: Int, a: QuadArgs, w: BW):
    """BC_OUTCOME. Outcome t (point t // m, output t % m) standardized, and its variance (i0 the ones given, 0: none)."""
    var m = bw(w, W_M)
    var n = bw(w, W_N)
    var i = t // m
    var o = t - i * m
    var at = w.unsafe_offset(bw(w, W_STAND) + 2 * o)
    var sd = at[unsafe_offset=1]
    w[unsafe_offset=bw(w, W_Y) + o * n + i] = ddiv(dsub(_raw(w, o, i), at[unsafe_offset=0]), sd)
    var noise = D64_ZERO
    if a.i0 != 0:
        noise = dmax(ddiv(w[unsafe_offset=a.i0 + t], dmul(sd, sd)), BO_NOISE_LEAST)
    w[unsafe_offset=bw(w, W_NV) + o * n + i] = noise


# ---------------------------------------------------------------- one evaluation of every problem


@always_inline
def bo_theta(p: Int, a: QuadArgs, w: BW, s: PF):
    """BC_THETA. Problem p's lengthscales, scale and noise out of the logarithms its search asks at (i0 the tapes, i1 words each; i2 the states,
    i3 words each; i4 numbers a point)."""
    var d = bw(w, W_D)
    var state = s.unsafe_offset(a.i2 + p * a.i3)
    var asked = ask_pending(state) == ASK_PENDING
    w[unsafe_offset=bw(w, W_ACT) + p] = UInt64(1) if asked else UInt64(0)
    if not asked:
        return
    var point = s.unsafe_offset(a.i0 + p * a.i1 + ask_row_at(a.i4, 1 + a.i4, ask_pending_row(state)) + 1)
    var to = w.unsafe_offset(bw(w, W_TH) + p * (d + 2))
    to[unsafe_offset=d] = D64_ONE
    to[unsafe_offset=d + 1] = D64_ZERO
    for k in range(a.i4):  # the free numbers: the lengthscales, the scale, the noise
        var place = k
        if k >= d and bw(w, W_FREE_SCALE) == 0:
            place = d + 1
        to[unsafe_offset=place] = dexp(dfrom_f32(point[unsafe_offset=k]))


@always_inline
def bo_gram(u: Int, w: BW):
    """BC_GRAM. Row u % n of problem u // n's K, up to the diagonal."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var p = u // n
    if not bo_on(w, p):
        return
    var i = u - p * n
    var o = p // bw(w, W_STARTS)
    var th = w.unsafe_offset(bw(w, W_TH) + p * (d + 2))
    var x = w.unsafe_offset(bw(w, W_XU))
    var row = w.unsafe_offset(bw(w, W_K) + p * n * n + i * n)
    # (read once: the row's own stores are words of the same run, so nothing behind a pointer is held across them)
    var kind = bw(w, W_KERNEL)
    var scale = th[unsafe_offset=d]
    var slope = D64_ZERO
    for j in range(i):  # the points before
        var r2 = bo_distance2(x.unsafe_offset(i * d), x.unsafe_offset(j * d), th, d)
        row[unsafe_offset=j] = bo_kernel(kind, r2, scale, slope)
    row[unsafe_offset=i] = dadd(dadd(scale, th[unsafe_offset=d + 1]), w[unsafe_offset=bw(w, W_NV) + o * n + i])


@always_inline
def _factor_root(w: BW, a: QuadArgs, p: Int, at: Int, j: Int) -> D64:
    """The root on the diagonal of row j of factor p at `at`, whose entries before it are made."""
    var n = a.i3
    var diagonal = w[unsafe_offset=a.i1 + p * n * n + j * n + j]
    if a.i4 != 0:
        diagonal = dadd(diagonal, w[unsafe_offset=a.i4 + p])
    var pivot = chol_rest_d64(w, at + j * n, at + j * n, j, diagonal)
    return dsqrt(pivot) if dgt(pivot, D64_ZERO) else D64_NAN


@always_inline
def bo_factor(u: Int, a: QuadArgs, w: BW):
    """BC_FACTOR. Column i0 of the factors at i2 of the i3 x i3 matrices at i1 (their lower triangles; i4 is added to the diagonal, a word), a row
    a unit, and the next column's root (module note). i5: 1 where the frame says which matrices are asked."""
    var j = a.i0
    var n = a.i3
    var left = n - j
    var p = u // left
    var i = j + u - p * left
    if i == j and j > 0:  # (the launch before left it)
        return
    if a.i5 != 0 and not bo_on(w, p):
        return
    var at = a.i2 + p * n * n
    var root = _factor_root(w, a, p, at, 0) if j == 0 else w[unsafe_offset=at + j * n + j]
    if i == j:
        w[unsafe_offset=at] = root
        return
    w[unsafe_offset=at + i * n + j] = trsm_pivot_d64(
        chol_rest_d64(w, at + i * n, at + j * n, j, w[unsafe_offset=a.i1 + p * n * n + i * n + j]), root)
    if i == j + 1:
        w[unsafe_offset=at + i * n + i] = _factor_root(w, a, p, at, i)


@always_inline
def bo_inverse(u: Int, w: BW):
    """BC_INVERSE. Column u % n of L^-1: 0 above the diagonal."""
    var n = bw(w, W_N)
    var p = u // n
    if not bo_on(w, p):
        return
    var c = u - p * n
    var l = w.unsafe_offset(bw(w, W_L) + p * n * n)
    var to = w.unsafe_offset(bw(w, W_I) + p * n * n + c)
    for i in range(n):  # the column
        if i < c:
            to[unsafe_offset=i * n] = D64_ZERO
            continue
        var t = D64_ONE if i == c else D64_ZERO
        for k in range(c, i):  # the solved ones
            t = trsm_term_d64(l[unsafe_offset=i * n + k], to[unsafe_offset=k * n], t)
        to[unsafe_offset=i * n] = trsm_pivot_d64(t, l[unsafe_offset=i * n + i])


@always_inline
def bo_white(u: Int, w: BW):
    """BC_WHITE. Row u % n of L^-1 y and of L^-1 1."""
    var n = bw(w, W_N)
    var p = u // n
    if not bo_on(w, p):
        return
    var i = u - p * n
    var y = w.unsafe_offset(bw(w, W_Y) + (p // bw(w, W_STARTS)) * n)
    var row = w.unsafe_offset(bw(w, W_I) + p * n * n + i * n)
    var first = D64_ZERO
    var second = D64_ZERO
    for j in range(i + 1):  # the row
        first = dfma(row[unsafe_offset=j], y[unsafe_offset=j], first)
        second = dadd(second, row[unsafe_offset=j])
    var to = w.unsafe_offset(bw(w, W_U) + p * 3 * n)
    to[unsafe_offset=i] = first
    to[unsafe_offset=n + i] = second


@always_inline
def bo_fold(p: Int, w: BW):
    """BC_FOLD. Problem p's constant mean and log likelihood."""
    if not bo_on(w, p):
        return
    var n = bw(w, W_N)
    var u = w.unsafe_offset(bw(w, W_U) + p * 3 * n)
    var l = w.unsafe_offset(bw(w, W_L) + p * n * n)
    var top = D64_ZERO
    var below = D64_ZERO
    for i in range(n):  # the points
        top = dfma(u[unsafe_offset=n + i], u[unsafe_offset=i], top)
        below = dfma(u[unsafe_offset=n + i], u[unsafe_offset=n + i], below)
    var mean = ddiv(top, below)
    var square = D64_ZERO
    var logs = D64_ZERO
    for i in range(n):  # the points
        var e = trsm_term_d64(mean, u[unsafe_offset=n + i], u[unsafe_offset=i])
        square = dfma(e, e, square)
        logs = dadd(logs, dlog(l[unsafe_offset=i * n + i]))
    var to = w.unsafe_offset(bw(w, W_E) + p * FE_LEN)
    to[unsafe_offset=FE_MEAN] = mean
    to[unsafe_offset=FE_VALUE] = dneg(dadd(dadd(dmul(D64_HALF, square), logs), dmul(dfrom_int(n), _HALF_LOG_2PI)))


@always_inline
def bo_alpha(u: Int, w: BW):
    """BC_ALPHA. Number u % n of K^-1 (y - mean)."""
    var n = bw(w, W_N)
    var p = u // n
    if not bo_on(w, p):
        return
    var i = u - p * n
    var mean = w[unsafe_offset=bw(w, W_E) + p * FE_LEN + FE_MEAN]
    var white = w.unsafe_offset(bw(w, W_U) + p * 3 * n)
    var inverse = w.unsafe_offset(bw(w, W_I) + p * n * n)
    var t = D64_ZERO
    for k in range(i, n):  # column i of L^-1
        t = dfma(inverse[unsafe_offset=k * n + i], trsm_term_d64(mean, white[unsafe_offset=n + k], white[unsafe_offset=k]), t)
    white[unsafe_offset=2 * n + i] = t


@always_inline
def bo_slope(u: Int, w: BW):
    """BC_SLOPE. Row u % n's part of the gradient in the d + 2 logarithms: the entries before the diagonal twice."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var p = u // n
    if not bo_on(w, p):
        return
    var i = u - p * n
    var th = w.unsafe_offset(bw(w, W_TH) + p * (d + 2))
    var x = w.unsafe_offset(bw(w, W_XU))
    var alpha = w.unsafe_offset(bw(w, W_U) + p * 3 * n + 2 * n)
    var inverse = w.unsafe_offset(bw(w, W_I) + p * n * n)
    var g = w.unsafe_offset(bw(w, W_G) + u * (d + 2))
    for k in range(d + 2):  # the logarithms
        g[unsafe_offset=k] = D64_ZERO
    var kind = bw(w, W_KERNEL)
    var scale = th[unsafe_offset=d]
    var mine = alpha[unsafe_offset=i]
    var on_scale = D64_ZERO
    for j in range(i + 1):  # the row's entries
        var precision = D64_ZERO
        for k in range(i, n):  # K^-1 = L^-T L^-1
            precision = dfma(inverse[unsafe_offset=k * n + i], inverse[unsafe_offset=k * n + j], precision)
        var weight = dsub(dmul(mine, alpha[unsafe_offset=j]), precision)
        if j == i:
            weight = dmul(D64_HALF, weight)
            g[unsafe_offset=d] = dfma(weight, scale, on_scale)
            g[unsafe_offset=d + 1] = dmul(weight, th[unsafe_offset=d + 1])
            continue
        var slope = D64_ZERO
        var r2 = bo_distance2(x.unsafe_offset(i * d), x.unsafe_offset(j * d), th, d)
        var value = bo_kernel(kind, r2, scale, slope)
        on_scale = dfma(weight, value, on_scale)
        var part = dmul(weight, slope)
        for k in range(d):  # the lengthscales
            var e = ddiv(dsub(x[unsafe_offset=i * d + k], x[unsafe_offset=j * d + k]), th[unsafe_offset=k])
            g[unsafe_offset=k] = dfma(part, dmul(e, e), g[unsafe_offset=k])


@always_inline
def bo_answer(p: Int, a: QuadArgs, w: BW, s: PF):
    """BC_ANSWER. Problem p's objective, and into its tape (`bo_theta`'s words; i4 0: none) what is minimized with its gradient."""
    if not bo_on(w, p):
        return
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var over = ddiv(D64_ONE, dfrom_int(n))
    var th = w.unsafe_offset(bw(w, W_TH) + p * (d + 2))
    var told = w.unsafe_offset(bw(w, W_E) + p * FE_LEN + FE_VALUE)
    var prior = bw(w, W_PRIOR) != 0
    var total = told[unsafe_offset=0]
    var middle = dadd(_SQRT2, dmul(D64_HALF, dlog(dfrom_int(d))))
    if prior:
        for k in range(d):  # the lengthscales
            var t = dlog(th[unsafe_offset=k])
            var e = dsub(t, middle)
            total = dsub(total, dadd(dadd(t, ddiv(dmul(e, e), dmul(D64_TWO, _THREE))), dadd(_HALF_LOG_3, _HALF_LOG_2PI)))
        if bw(w, W_FIXED) == 0:
            var t = dlog(th[unsafe_offset=d + 1])
            var e = dsub(t, _NOISE_MIDDLE)
            total = dsub(total, dadd(dadd(t, dmul(D64_HALF, dmul(e, e))), _HALF_LOG_2PI))
    total = dmul(total, over)
    told[unsafe_offset=0] = total
    if a.i4 == 0:
        return
    var row = s.unsafe_offset(a.i0 + p * a.i1 + ask_row_at(a.i4, 1 + a.i4, ask_pending_row(s.unsafe_offset(a.i2 + p * a.i3))) + 1 + 2 * a.i4)
    var cost = dto_f32(dneg(total))
    var fine = cost < _nd_inf() and cost > -_nd_inf()
    row[unsafe_offset=0] = cost if fine else _nd_inf()
    for k in range(a.i4):  # the free numbers
        var place = k
        if k >= d and bw(w, W_FREE_SCALE) == 0:
            place = d + 1
        var t = D64_ZERO
        for i in range(n):  # the rows' parts
            t = dadd(t, w[unsafe_offset=bw(w, W_G) + (p * n + i) * (d + 2) + place])
        if prior and place != d:
            var e = dlog(th[unsafe_offset=place])
            var pull = ddiv(dsub(e, middle), _THREE) if place < d else dsub(e, _NOISE_MIDDLE)
            t = dsub(t, dadd(D64_ONE, pull))
        row[unsafe_offset=1 + k] = dto_f32(dneg(dmul(t, over))) if fine else Float32(0)


@always_inline
def bo_store(u: Int, w: BW):
    """BC_STORE. Row u % (n + 3) of output u // (n + 3)'s part of the model (bayesopt/words.mojo A MODEL), of the one problem an output has."""
    var n = bw(w, W_N)
    var d = bw(w, W_D)
    var o = u // model_rows(n)
    var i = u - o * model_rows(n)
    var th = w.unsafe_offset(bw(w, W_TH) + o * (d + 2))
    var stand = w.unsafe_offset(bw(w, W_STAND) + 2 * o)
    var told = w.unsafe_offset(bw(w, W_E) + o * FE_LEN)
    var row = w.unsafe_offset(bw(w, W_OUT) + u * model_cols(n, d))
    if i < n:
        var point = w.unsafe_offset(bw(w, W_XU) + i * d)
        var inverse = w.unsafe_offset(bw(w, W_I) + (o * n + i) * n)
        for j in range(d):  # the variables
            row[unsafe_offset=j] = point[unsafe_offset=j]
        for j in range(n):  # L^-1's row
            row[unsafe_offset=d + j] = inverse[unsafe_offset=j]
        row[unsafe_offset=d + n] = w[unsafe_offset=bw(w, W_U) + o * 3 * n + 2 * n + i]
        row[unsafe_offset=d + n + 1] = dadd(th[unsafe_offset=d + 1], w[unsafe_offset=bw(w, W_NV) + o * n + i])
        row[unsafe_offset=d + n + 2] = w[unsafe_offset=bw(w, W_Y) + o * n + i]
        return
    for j in range(model_cols(n, d)):  # the row
        row[unsafe_offset=j] = D64_ZERO
    var numbers = row.unsafe_offset(d)
    if i == n:
        for j in range(d):  # the variables
            row[unsafe_offset=j] = w[unsafe_offset=bw(w, W_BOX) + j]
        var noise = th[unsafe_offset=d + 1]
        if bw(w, W_FIXED) != 0:  # (of noises that are given, their mean: what a new observation is taken to have)
            var total = D64_ZERO
            for k in range(n):  # the points
                total = dadd(total, w[unsafe_offset=bw(w, W_NV) + o * n + k])
            noise = ddiv(total, dfrom_int(n))
        numbers[unsafe_offset=MR_MAGIC] = dfrom_int(MODEL_MAGIC)
        numbers[unsafe_offset=MR_SCALE] = th[unsafe_offset=d]
        numbers[unsafe_offset=MR_NOISE] = noise
        numbers[unsafe_offset=MR_MEAN] = told[unsafe_offset=FE_MEAN]
    elif i == n + 1:
        for j in range(d):  # the variables
            row[unsafe_offset=j] = w[unsafe_offset=bw(w, W_BOX) + d + j]
        numbers[unsafe_offset=MR_YMEAN] = stand[unsafe_offset=0]
        numbers[unsafe_offset=MR_YSD] = stand[unsafe_offset=1]
        numbers[unsafe_offset=MR_VALUE] = told[unsafe_offset=FE_VALUE]
        numbers[unsafe_offset=MR_INFERRED] = D64_ZERO if bw(w, W_FIXED) != 0 else D64_ONE
    else:
        for j in range(d):  # the variables
            row[unsafe_offset=j] = th[unsafe_offset=j]
        numbers[unsafe_offset=MR_KERNEL] = dfrom_int(bw(w, W_KERNEL))
        numbers[unsafe_offset=MR_STATUS] = told[unsafe_offset=FE_STATUS]


@always_inline
def bo_incumbent(a: QuadArgs, w: BW):
    """BC_INCUMBENT. Of the i1 observations of i2 outcomes at i0 the best one within the bounds at i3 (two an output, NaN: none), the first of equal
    ones: its first outcome times i4, its place, and 1, to i5. None within: the least such outcome, the place of the observation that passes its
    bounds by least, and 0."""
    var n = a.i1
    var m = a.i2
    var best = D64_ZERO
    var where_best = -1
    var least = D64_ZERO
    var near = D64_ZERO
    var where_near = 0
    for i in range(n):  # the observations
        var y = w.unsafe_offset(a.i0 + i * m)
        var v = dneg(y[unsafe_offset=0]) if a.i4 < 0 else y[unsafe_offset=0]
        var over = D64_ZERO
        for o in range(1, m):  # the bounded outcomes
            var low = w[unsafe_offset=a.i3 + 2 * o]
            var high = w[unsafe_offset=a.i3 + 2 * o + 1]
            if dlt(y[unsafe_offset=o], low):
                over = dadd(over, dsub(low, y[unsafe_offset=o]))
            if dgt(y[unsafe_offset=o], high):
                over = dadd(over, dsub(y[unsafe_offset=o], high))
        if not dgt(over, D64_ZERO) and (where_best < 0 or dgt(v, best)):
            best = v
            where_best = i
        if i == 0 or dlt(v, least):
            least = v
        if i == 0 or dlt(over, near):
            near = over
            where_near = i
    var to = w.unsafe_offset(a.i5)
    to[unsafe_offset=0] = best if where_best >= 0 else least
    to[unsafe_offset=1] = dfrom_int(where_best if where_best >= 0 else where_near)
    to[unsafe_offset=2] = D64_ONE if where_best >= 0 else D64_ZERO
