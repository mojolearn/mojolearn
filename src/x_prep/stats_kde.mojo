# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE GAUSSIAN KERNEL DENSITY AND OF THE SENSITIVITY INDICES (lane w810, 2026-12-24): scipy.stats.gaussian_kde and
sobol_indices in the prep lane's program model (x_prep/common.mojo). x_prep/stats_kde_entry.mojo stages them; their op words are rows
of x_prep/stats_nulls.mojo's table (SN_KDE + KD_*). The covariance is factored by x_prep/stats_vectors.mojo's stages.

THE DENSITY at x is the sum over the n data points of w_i times the normal density of covariance C = factor^2 S about x_i, S the weighted
sample covariance (divisor 1 - sum w^2) and the weights summing to 1. With C = L L' it is formed from the squared distances of L^-1 x and
L^-1 x_i: the points and the data are whitened once each, then a unit adds KD_BLOCK data points' terms for one point and another folds a
point's blocks. The logarithm keeps the largest term out of the sum, so it is right where every term underflows.
integrate_gaussian and integrate_kde are the same sum at another covariance (the two added).

THE NUMBERS are binary64 words, points and data in rows of d. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, ldi, p, st
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_vectors import sh_uniform
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_NEG_INF, dadd, ddiv, deq, dexp, dfrom_int, dge, dgt, dle, dlog, dlt, dmul, dneg,
    dsqrt, dsub, dw,
)
from cholesky.trsm_cell import trsm_term_d64
from core.special_d64 import sd_ndtr
from sensitivity.sobol_terms import sobol_index, sobol_squares, sobol_term

comptime KD_TAKE = 0
comptime KD_ROWS = 1
comptime KD_WEIGHT = 2
comptime KD_SUM = 3
comptime KD_FOLD = 4
comptime KD_FACTOR = 5
comptime KD_SPREAD = 6
comptime KD_INVERSE = 7
comptime KD_WHITEN = 8
comptime KD_PAIRS = 9
comptime KD_DENSITY = 10
comptime KD_BOX = 11
comptime KD_CUM = 12
comptime KD_PLACE = 13
comptime KD_SIDES = 14
comptime KD_PACK = 15
comptime KD_INDEX_SUM = 16
comptime KD_INDEX = 17
comptime KD_N = 18

#: data points (or function values) of one unit's sum (a launch-cost size)
comptime KD_BLOCK = 1024
#: KD_SUM's sums
comptime KDS_ONE = 0
comptime KDS_SQUARE = 1
comptime KDS_MEAN = 2
comptime KDS_PRODUCT = 3
#: KD_FACTOR's bandwidths
comptime KDF_SCOTT = 0
comptime KDF_SILVERMAN = 1
comptime KDF_GIVEN = 2
#: KD_INDEX_SUM's sums
comptime KDI_MEAN = 0
comptime KDI_SQUARE = 1
comptime KDI_FIRST = 2
comptime KDI_TOTAL = 3

comptime _LOG_2PI = dw(1.8378770664093454)


def kd_take_unit(t: Int, f: FP, q: IP):
    """q = [SRC, inner, s1, s2, OUT]: word t is word (t // inner) s1 + (t mod inner) s2 of SRC: a part of a matrix, or its transpose."""
    var inner = p(q, 1)
    _put_d(f, p(q, 4) + 2 * t, _get_d(f, p(q, 0) + 2 * ((t // inner) * p(q, 2) + (t % inner) * p(q, 3))))


def kd_rows_unit(t: Int, f: FP, q: IP):
    """q = [X, d, DIMS, k, OUT]; t = i k + e: coordinate DIMS[e] of data point i."""
    var k = p(q, 3)
    var i = t // k
    _put_d(f, p(q, 4) + 2 * t, _get_d(f, p(q, 0) + 2 * (i * p(q, 1) + ldi(f, p(q, 2) + t - i * k))))


def kd_weight_unit(t: Int, f: FP, q: IP):
    """q = [W, GIVEN, TOTAL, n, OUT, FLAG]: weight t over their sum, or 1 / n where none are given; FLAG 1 for one below 0 or no number.
    GIVEN 2: the logarithm of weight t alone, minus infinity of one not above 0 (TOTAL and FLAG are not read)."""
    if p(q, 1) == 2:
        var given = _get_d(f, p(q, 0) + 2 * t)
        _put_d(f, p(q, 4) + 2 * t, dlog(given) if dgt(given, D64_ZERO) else D64_NEG_INF)
        return
    if p(q, 1) == 0:
        _put_d(f, p(q, 4) + 2 * t, ddiv(D64_ONE, dfrom_int(p(q, 3))))
        st(f, p(q, 5) + t, 0.0)
        return
    var w = _get_d(f, p(q, 0) + 2 * t)
    _put_d(f, p(q, 4) + 2 * t, ddiv(w, _get_d(f, p(q, 2))))
    st(f, p(q, 5) + t, Float32(0.0) if dge(w, D64_ZERO) and deq(dsub(w, w), D64_ZERO) else Float32(1.0))


def kd_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, W, MEAN, d, n, nb, REC, WHAT]; t = e nb + b: block b's part of the sum of the weights (KDS_ONE), of their squares, of the
    weighted coordinate e, or of the weighted product of the coordinates e // d and e mod d <= e // d less their means (the others
    0: `kd_spread_unit` reads the lower triangle)."""
    var nb = p(q, 5)
    var e = t // nb
    var b = t - e * nb
    var d = p(q, 3)
    var what = p(q, 7)
    var i = e // d
    var j = e - i * d
    var s = D64_ZERO
    if what != KDS_PRODUCT or j <= i:
        for k in range(b * KD_BLOCK, min(p(q, 4), (b + 1) * KD_BLOCK)):  # one block's data points
            var w = _get_d(f, p(q, 1) + 2 * k)
            if what == KDS_SQUARE:
                w = dmul(w, w)
            elif what == KDS_MEAN:
                w = dmul(w, _get_d(f, p(q, 0) + 2 * (k * d + e)))
            elif what == KDS_PRODUCT:
                var a = dsub(_get_d(f, p(q, 0) + 2 * (k * d + i)), _get_d(f, p(q, 2) + 2 * i))
                var c = dsub(_get_d(f, p(q, 0) + 2 * (k * d + j)), _get_d(f, p(q, 2) + 2 * j))
                w = dmul(w, dmul(a, c))
            s = dadd(s, w)
    _put_d(f, p(q, 6) + 2 * t, s)


def kd_fold_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, OUT]: the sum of line t's blocks."""
    var s = D64_ZERO
    for b in range(p(q, 1)):  # the blocks
        s = dadd(s, _get_d(f, p(q, 0) + 2 * (t * p(q, 1) + b)))
    _put_d(f, p(q, 2) + 2 * t, s)


@always_inline
def kd_bandwidth(neff: D64, d: Int, method: Int) -> D64:
    """Scott's factor neff^(-1 / (d + 4)), or Silverman's, (neff (d + 2) / 4)^(-1 / (d + 4))."""
    var base = neff
    if method == KDF_SILVERMAN:
        base = dmul(neff, ddiv(dfrom_int(d + 2), dfrom_int(4)))
    return dexp(dneg(ddiv(dlog(base), dfrom_int(d + 4))))


def kd_factor_unit(t: Int, f: FP, q: IP):
    """q = [SQUARES, d, METHOD, VALUE, OUT]; t = 0: the bandwidth factor (`kd_bandwidth`, or VALUE) and neff, 1 over the sum of the
    squared weights."""
    var neff = ddiv(D64_ONE, _get_d(f, p(q, 0)))
    var given = p(q, 2) == KDF_GIVEN
    _put_d(f, p(q, 4), _get_d(f, p(q, 3)) if given else kd_bandwidth(neff, p(q, 1), p(q, 2)))
    _put_d(f, p(q, 4) + 2, neff)


def kd_spread_unit(t: Int, f: FP, q: IP):
    """q = [PRODUCTS, SQUARES, NUMBERS, d, OUT]; t = i d + j: the kernels' covariance, the weighted products over 1 less the sum of the
    squared weights, times the square of the factor (NUMBERS' first)."""
    var d = p(q, 3)
    var i = t // d
    var j = t - i * d
    var at = i * d + j if j <= i else j * d + i
    var factor = _get_d(f, p(q, 2))
    var r = ddiv(_get_d(f, p(q, 0) + 2 * at), dsub(D64_ONE, _get_d(f, p(q, 1))))
    _put_d(f, p(q, 4) + 2 * t, dmul(r, dmul(factor, factor)))


def kd_inverse_unit(t: Int, f: FP, q: IP):
    """q = [L, d, OUT]; t = column: column t of (L L')^-1 by the two substitutions, in place in its own row of OUT (the inverse is
    symmetric)."""
    var d = p(q, 1)
    var line = p(q, 2) + 2 * t * d
    for i in range(d):  # small-loop(the dimensions)
        var r = D64_ONE if i == t else D64_ZERO
        for j in range(i):  # small-loop(the dimensions before)
            r = trsm_term_d64(_get_d(f, p(q, 0) + 2 * (i * d + j)), _get_d(f, line + 2 * j), r)
        _put_d(f, line + 2 * i, ddiv(r, _get_d(f, p(q, 0) + 2 * (i * d + i))))
    for i in range(d - 1, -1, -1):  # small-loop(the dimensions, last first)
        var r = _get_d(f, line + 2 * i)
        for j in range(i + 1, d):  # small-loop(the dimensions after)
            r = trsm_term_d64(_get_d(f, p(q, 0) + 2 * (j * d + i)), _get_d(f, line + 2 * j), r)
        _put_d(f, line + 2 * i, ddiv(r, _get_d(f, p(q, 0) + 2 * (i * d + i))))


def kd_whiten_unit(t: Int, f: FP, q: IP):
    """q = [X, L, d, OUT]; t = point: L^-1 x, by substitution."""
    var d = p(q, 2)
    var z = p(q, 3) + 2 * t * d
    for i in range(d):  # the dimensions
        var r = _get_d(f, p(q, 0) + 2 * (t * d + i))
        for j in range(i):  # the dimensions before
            r = trsm_term_d64(_get_d(f, p(q, 1) + 2 * (i * d + j)), _get_d(f, z + 2 * j), r)
        _put_d(f, z + 2 * i, ddiv(r, _get_d(f, p(q, 1) + 2 * (i * d + i))))


@always_inline
def _added(v: D64, mut top: D64, mut total: D64):
    """e^v into e^top total, top the largest exponent so far."""
    if dgt(v, top):
        total = dadd(dmul(total, dexp(dsub(top, v))), D64_ONE) if dgt(top, D64_NEG_INF) else D64_ONE
        top = v
    elif dgt(v, D64_NEG_INF):
        total = dadd(total, dexp(dsub(v, top)))


def kd_pairs_unit(t: Int, f: FP, q: IP):
    """q = [POINTS, DATA, W, n, d, nb, LOG, REC]; t = m nb + b: block b's terms for point m, both whitened: the sum of w e^(-s / 2), s the
    squared distance; LOG: its logarithm's two words, the largest exponent and the sum over it, and W the weights' logarithms
    (`kd_weight_unit`, once a data point)."""
    var nb = p(q, 5)
    var d = p(q, 4)
    var m = t // nb
    var b = t - m * nb
    var point = p(q, 0) + 2 * m * d
    var logs = p(q, 6) != 0
    var top = D64_NEG_INF
    var total = D64_ZERO
    for i in range(b * KD_BLOCK, min(p(q, 3), (b + 1) * KD_BLOCK)):  # one block's data points
        var s = D64_ZERO
        for e in range(d):  # the dimensions
            var gap = dsub(_get_d(f, point + 2 * e), _get_d(f, p(q, 1) + 2 * (i * d + e)))
            s = dadd(s, dmul(gap, gap))
        var v = dneg(dmul(D64_HALF, s))
        var w = _get_d(f, p(q, 2) + 2 * i)
        if logs:
            _added(dadd(w, v), top, total)
        else:
            total = dadd(total, dmul(w, dexp(v)))
    _put_d(f, p(q, 7) + 4 * t, top)
    _put_d(f, p(q, 7) + 4 * t + 2, total)


def kd_density_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, DET, d, LOG, OUT]; t = point: its blocks folded, times the normal density's constant (DET the covariance's log
    determinant); LOG: the logarithm."""
    var nb = p(q, 1)
    var logs = p(q, 4) != 0
    var top = D64_NEG_INF
    var total = D64_ZERO
    for b in range(nb):  # the blocks
        var rec = p(q, 0) + 4 * (t * nb + b)
        if logs:
            var sum_ = _get_d(f, rec + 2)
            _added(dadd(_get_d(f, rec), dlog(sum_)) if dgt(sum_, D64_ZERO) else D64_NEG_INF, top, total)
        else:
            total = dadd(total, _get_d(f, rec + 2))
    var c = dneg(dmul(D64_HALF, dadd(dmul(dfrom_int(p(q, 3)), _LOG_2PI), _get_d(f, p(q, 2)))))
    var r = D64_NEG_INF
    if not logs:
        r = dmul(total, dexp(c))
    elif dgt(total, D64_ZERO):
        r = dadd(dadd(top, dlog(total)), c)
    _put_d(f, p(q, 5) + 2 * t, r)


def kd_box_unit(t: Int, f: FP, q: IP):
    """q = [X, W, n, COVARIANCE, ENDS, REC]; t = block: its data points' part of the density's integral between the two ENDS, one
    dimension."""
    var spread = dsqrt(_get_d(f, p(q, 3)))
    var low = _get_d(f, p(q, 4))
    var high = _get_d(f, p(q, 4) + 2)
    var s = D64_ZERO
    for i in range(t * KD_BLOCK, min(p(q, 2), (t + 1) * KD_BLOCK)):  # one block's data points
        var x = _get_d(f, p(q, 0) + 2 * i)
        # an interval above the point is read by its mirror image, below it: from two values next to 1 a far one kept 1e-16 of 1
        # (audit w1002a). Plain tails: both arguments are rounded quotients
        var from_ = ddiv(dsub(low, x), spread)
        var upto = ddiv(dsub(high, x), spread)
        if dgt(from_, D64_ZERO):
            var turned = dneg(from_)
            from_ = dneg(upto)
            upto = turned
        var inside = dsub(sd_ndtr(upto), sd_ndtr(from_))
        s = dadd(s, dmul(_get_d(f, p(q, 1) + 2 * i), inside))
    _put_d(f, p(q, 5) + 2 * t, s)


def kd_cum_unit(t: Int, f: FP, q: IP):
    """q = [W, n, OUT]; t = 0: the weights' running sums (n additions, each waiting on the one before)."""
    var s = D64_ZERO
    for i in range(p(q, 1)):  # the data points
        s = dadd(s, _get_d(f, p(q, 0) + 2 * i))
        _put_d(f, p(q, 2) + 2 * i, s)


def kd_place_unit(t: Int, f: FP, q: IP):
    """q = [X, CUM, n, d, size, DRAWS, SEED, OUT]; t = e size + s: coordinate e of sample s: that of a data point drawn by its weight
    (word d + 1 of the sample's stream: `SH_NORMAL` took the ones before) and its kernel's own draw."""
    var size = p(q, 4)
    var d = p(q, 3)
    var e = t // size
    var s = t - e * size
    var n = p(q, 2)
    var u = dmul(sh_uniform(_get_d(f, p(q, 6)), s, d + 1), _get_d(f, p(q, 1) + 2 * (n - 1)))
    var lo = 0
    var hi = n - 1
    while lo < hi:  # small-loop(a search of the running sums: at most 31 steps)
        var mid = (lo + hi) // 2
        if dle(_get_d(f, p(q, 1) + 2 * mid), u):
            lo = mid + 1
        else:
            hi = mid
    _put_d(f, p(q, 7) + 2 * t, dadd(_get_d(f, p(q, 0) + 2 * (lo * d + e)), _get_d(f, p(q, 5) + 2 * (s * d + e))))


def kd_sides_unit(t: Int, f: FP, q: IP):
    """q = [X, d, BOUNDS, OUT]; t = i d + e: a bound of coordinate e less data point i's."""
    _put_d(f, p(q, 3) + 2 * t, dsub(_get_d(f, p(q, 2) + 2 * (t % p(q, 1))), _get_d(f, p(q, 0) + 2 * t)))


def kd_pack_unit(t: Int, f: FP, q: IP):
    """q = [X, W, COVARIANCE, n, d, OUT]; t = r (n + d) + c: the kernels as one matrix: d rows of the data and the covariance, then a row
    of the weights and 0s."""
    var n = p(q, 3)
    var d = p(q, 4)
    var r = t // (n + d)
    var c = t - r * (n + d)
    var v = D64_ZERO
    if r < d:
        v = _get_d(f, p(q, 0) + 2 * (c * d + r)) if c < n else _get_d(f, p(q, 2) + 2 * (r * d + c - n))
    elif c < n:
        v = _get_d(f, p(q, 1) + 2 * c)
    _put_d(f, p(q, 5) + 2 * t, v)


# ---------------------------------------------------------------- sobol_indices


def kd_index_sum_unit(t: Int, f: FP, q: IP):
    """q = [A, B, AB, MEAN, s, n, nb, REC, WHAT]; t = o nb + b: block b's part, for output o < s of the function, of the sum of A and B
    (KDI_MEAN) or of the squares of both less the mean, and for o = j s + u, variable j and output u, of B (AB_j - A) (KDI_FIRST) or of
    (A - AB_j)^2, A and B less the output's mean: the estimators of sensitivity/sobol_terms.mojo, sensitivity.analyze.sobol's too."""
    var nb = p(q, 6)
    var n = p(q, 5)
    var o = t // nb
    var b = t - o * nb
    var what = p(q, 8)
    var u = o % p(q, 4)
    var a_at = p(q, 0) + 2 * u * n
    var b_at = p(q, 1) + 2 * u * n
    var ab_at = p(q, 2) + 2 * o * n
    var mean = D64_ZERO
    if what != KDI_MEAN:
        mean = _get_d(f, p(q, 3) + 2 * u)
    var s = D64_ZERO
    for i in range(b * KD_BLOCK, min(n, (b + 1) * KD_BLOCK)):  # one block's values
        var x = _get_d(f, a_at + 2 * i)
        var y = _get_d(f, b_at + 2 * i)
        if what == KDI_MEAN:
            s = dadd(s, dadd(x, y))
        elif what == KDI_SQUARE:
            s = dadd(s, sobol_squares(dsub(x, mean), dsub(y, mean)))
        else:
            var total = what == KDI_TOTAL
            s = dadd(s, sobol_term(dsub(_get_d(f, ab_at + 2 * i), x), D64_ZERO if total else dsub(y, mean), total))
    _put_d(f, p(q, 7) + 2 * t, s)


def kd_index_unit(t: Int, f: FP, q: IP):
    """q = [SUMS, SQUARES, s, d, n, WHAT, OUT]; t = u d + j: the mean output over A and B (KDI_MEAN: OUT is the means, t = u), or the index
    of variable j for output u: the mean product over the variance (half of it for the total one), 0 where that is no number."""
    if p(q, 5) == KDI_MEAN:
        _put_d(f, p(q, 6) + 2 * t, ddiv(_get_d(f, p(q, 0) + 2 * t), dfrom_int(2 * p(q, 4))))
        return
    var d = p(q, 3)
    var u = t // d
    var j = t - u * d
    var squares = _get_d(f, p(q, 1) + 2 * u)
    # (they are about the mean already: the values' own sum is 0)
    var r = sobol_index(D64_ZERO, squares, _get_d(f, p(q, 0) + 2 * (j * p(q, 2) + u)), p(q, 4), p(q, 5) == KDI_TOTAL)
    _put_d(f, p(q, 6) + 2 * t, r if deq(dsub(r, r), D64_ZERO) else D64_ZERO)


@always_inline
def run_kd_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == KD_TAKE:
        kd_take_unit(t, f, q)
    elif OP == KD_ROWS:
        kd_rows_unit(t, f, q)
    elif OP == KD_WEIGHT:
        kd_weight_unit(t, f, q)
    elif OP == KD_SUM:
        kd_sum_unit(t, f, q)
    elif OP == KD_FOLD:
        kd_fold_unit(t, f, q)
    elif OP == KD_FACTOR:
        kd_factor_unit(t, f, q)
    elif OP == KD_SPREAD:
        kd_spread_unit(t, f, q)
    elif OP == KD_INVERSE:
        kd_inverse_unit(t, f, q)
    elif OP == KD_WHITEN:
        kd_whiten_unit(t, f, q)
    elif OP == KD_PAIRS:
        kd_pairs_unit(t, f, q)
    elif OP == KD_DENSITY:
        kd_density_unit(t, f, q)
    elif OP == KD_BOX:
        kd_box_unit(t, f, q)
    elif OP == KD_CUM:
        kd_cum_unit(t, f, q)
    elif OP == KD_PLACE:
        kd_place_unit(t, f, q)
    elif OP == KD_SIDES:
        kd_sides_unit(t, f, q)
    elif OP == KD_PACK:
        kd_pack_unit(t, f, q)
    elif OP == KD_INDEX_SUM:
        kd_index_sum_unit(t, f, q)
    elif OP == KD_INDEX:
        kd_index_unit(t, f, q)
