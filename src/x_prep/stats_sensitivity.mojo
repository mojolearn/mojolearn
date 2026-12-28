# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF sobol_indices OF A FUNCTION AND OF ITS RESULT'S BOOTSTRAP (lane w816, 2026-12-24), in the prep lane's program model
(x_prep/common.mojo). x_prep/stats_sensitivity_entry.mojo stages them; their op words are rows of x_prep/stats_nulls.mojo's table
(SN_SENSITIVITY + SI_*). The indices of values are x_prep/stats_kde.mojo's (KD_INDEX_SUM, KD_INDEX).

THE POINTS (Saltelli 2010; scipy/stats/_sensitivity_analysis.py sample_A_B, sample_AB). n points A and n points B of d variables, held
a variable after another, A's n numbers and then B's; page j is A with variable j taken from B. The d + 2 blocks of n points are A, B
and the pages in order: point k of block b is row b n + k.

THE TWO NAMED FUNCTIONS:
  'ishigami'  sin(x1) + 7 sin(x2)^2 + 0.1 x3^4 sin(x1), three variables, each uniform on (-pi, pi) in the literature (Ishigami and Homma
              1990; SciPy's f_ishigami)
  'sobol_g'   the product over the variables of (|4 x_i - 2| + a_i) / (1 + a_i), each uniform on (0, 1), a = 0, 1, 4.5, 9 and then 99
              (Sobol' 1993, Saltelli and Sobol' 1995)

THE BOOTSTRAP (SciPy's SobolResult.bootstrap) resamples the n columns of f_A, f_B and f_AB, one draw of n numbers a replicate for all the
indices, and forms BCa intervals (scipy/stats/_resampling.py _bca_interval). The body departs from resample/resample_intervals.mojo's:
its statistic is no named one of that table, its words are binary64 where that one's are float32, and it is formed by units of one
program with the replicates instead of on the host.

THE NUMBERS are binary64 words. No state, no allocation, no launch."""
from x_prep.common import FP, IP, p
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_transforms import _place_of
from core.d64_math import dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, disnan, dmul, dsqrt, dsub, dw,
)
from core.resample_index_map import draw_row_index
from core.special_d64 import sd_ndtr, sd_ndtri

comptime SI_POINTS = 0
comptime SI_ISHIGAMI = 1
comptime SI_SOBOL_G = 2
comptime SI_BOOT_SUM = 3
comptime SI_BOOT_INDEX = 4
comptime SI_LEAVE = 5
comptime SI_GAPS = 6
comptime SI_LEVELS = 7
comptime SI_ERROR = 8
comptime SI_JOIN = 9
comptime SI_N = 10

#: function values of one unit's sum (a launch-cost size)
comptime SI_BLOCK = 1024

comptime _PI = dw(3.141592653589793)
comptime _SEVEN = dw(7.0)
comptime _TENTH = dw(0.1)
comptime _FOUR = dw(4.0)
comptime _FOUR_AND_HALF = dw(4.5)
comptime _NINE = dw(9.0)
comptime _FAR_WEIGHT = dw(99.0)
comptime _SIX = dw(6.0)


# ---------------------------------------------------------------- the points and the named functions


@always_inline
def _coordinate(f: FP, x: Int, n: Int, row: Int, i: Int) -> D64:
    """Variable i of point `row` (THE POINTS)."""
    var block = row // n
    var k = row - block * n
    var other = block == 1 or block == i + 2
    return _get_d(f, x + 2 * (2 * n * i + (n if other else 0) + k))


def si_points_unit(t: Int, f: FP, q: IP):
    """q = [X, n, d, OUT]; t = row d + i: the points by rows, as a program takes them."""
    var d = p(q, 2)
    var row = t // d
    _put_d(f, p(q, 3) + 2 * t, _coordinate(f, p(q, 0), p(q, 1), row, t - row * d))


def si_ishigami_unit(t: Int, f: FP, q: IP):
    """q = [X, n, OUT]; t = row."""
    var first = dsinpi(ddiv(_coordinate(f, p(q, 0), p(q, 1), t, 0), _PI))
    var second = dsinpi(ddiv(_coordinate(f, p(q, 0), p(q, 1), t, 1), _PI))
    var third = _coordinate(f, p(q, 0), p(q, 1), t, 2)
    var square = dmul(third, third)
    var v = dadd(first, dmul(_SEVEN, dmul(second, second)))
    _put_d(f, p(q, 2) + 2 * t, dadd(v, dmul(dmul(_TENTH, dmul(square, square)), first)))


def si_sobol_g_unit(t: Int, f: FP, q: IP):
    """q = [X, n, OUT, d]; t = row."""
    var v = D64_ONE
    for i in range(p(q, 3)):  # the variables
        var a = _FAR_WEIGHT
        if i == 0:
            a = D64_ZERO
        elif i == 1:
            a = D64_ONE
        elif i == 2:
            a = _FOUR_AND_HALF
        elif i == 3:
            a = _NINE
        var far = dabs(dsub(dmul(_FOUR, _coordinate(f, p(q, 0), p(q, 1), t, i)), D64_TWO))
        v = dmul(v, ddiv(dadd(far, a), dadd(D64_ONE, a)))
    _put_d(f, p(q, 2) + 2 * t, v)


# ---------------------------------------------------------------- the bootstrap


@always_inline
def _terms(f: FP, fa: Int, fb: Int, fab: Int, mean: Int, s: Int, n: Int, o: Int, i: Int) -> SIMD[DType.uint64, 2]:
    """Observation i's two terms of line o. The first s lines are the outputs' (u = o): what A and B add to the sum and to the sum of
    squares, less the output's mean. Line s (j + 1) + u: what variable j's first-order sum and total sum take, (AB - A) B and (AB - A)^2."""
    var lane = o // s
    var u = o - lane * s
    var m = _get_d(f, mean + 2 * u)
    var a = _get_d(f, fa + 2 * (u * n + i))
    var b = dsub(_get_d(f, fb + 2 * (u * n + i)), m)
    if lane == 0:
        var x = dsub(a, m)
        return SIMD[DType.uint64, 2](dadd(x, b), dadd(dmul(x, x), dmul(b, b)))
    var gap = dsub(_get_d(f, fab + 2 * ((o - s) * n + i)), a)
    return SIMD[DType.uint64, 2](dmul(gap, b), dmul(gap, gap))


@always_inline
def _index_of(plain: D64, squares: D64, part: D64, count: Int, total: Bool) -> D64:
    """The index of the sums over `count` observations: the mean product, or half of the mean square, over the variance of A and B."""
    var twice = dfrom_int(2 * count)
    var m = ddiv(plain, twice)
    var r = ddiv(ddiv(part, dfrom_int(count)), dsub(ddiv(squares, twice), dmul(m, m)))
    return dmul(D64_HALF, r) if total else r


def si_boot_sum_unit(t: Int, f: FP, q: IP):
    """q = [A, B, AB, MEAN, s, d, n, nb, KEY, r, REC, m]; t = L nb + b, L = replicate (s (d + 1)) + line: block b's part of the line's two
    sums (`_terms`) over the replicate's draws, those of number m + replicate of the stream (m were drawn by earlier calls); replicate r
    takes every observation once."""
    var nb = p(q, 7)
    var n = p(q, 6)
    var line = t // nb
    var b = t - line * nb
    var each = p(q, 4) * (p(q, 5) + 1)
    var rep = line // each
    var key = _get_d(f, p(q, 8))
    var one = D64_ZERO
    var two = D64_ZERO
    for k in range(b * SI_BLOCK, min(n, (b + 1) * SI_BLOCK)):  # one block's observations
        var i = k if rep == p(q, 9) else Int(draw_row_index(key, p(q, 11) + rep, k, Int32(n)))
        var v = _terms(f, p(q, 0), p(q, 1), p(q, 2), p(q, 3), p(q, 4), n, line - rep * each, i)
        one = dadd(one, v[0])
        two = dadd(two, v[1])
    _put_d(f, p(q, 10) + 2 * (2 * line * nb + b), one)
    _put_d(f, p(q, 10) + 2 * ((2 * line + 1) * nb + b), two)


def si_boot_index_unit(t: Int, f: FP, q: IP):
    """q = [SUMS, s, d, n, first, count, OUT]; t = v count + k: index v of replicate first + k. The indices are in the answer's order, the
    first-order ones of each output's variables and then the total ones: v = which (s d) + u d + j."""
    var s = p(q, 1)
    var d = p(q, 2)
    var count = p(q, 5)
    var v = t // count
    var at = p(q, 0) + 4 * (p(q, 4) + t - v * count) * s * (d + 1)
    var which = v // (s * d)
    var u = (v - which * s * d) // d
    var j = v - which * s * d - u * d
    var part = _get_d(f, at + 4 * ((j + 1) * s + u) + 2 * which)
    _put_d(f, p(q, 6) + 2 * t, _index_of(_get_d(f, at + 4 * u), _get_d(f, at + 4 * u + 2), part, p(q, 3), which == 1))


def si_join_unit(t: Int, f: FP, q: IP):
    """q = [FIRST, TOTAL, m, FRESH, r, half, OUT]; t = v (m + r) + k: index v of draw k, one of the m of earlier calls (FIRST, TOTAL: the two
    orders' `half` indices, m each) or one of this call's r (FRESH, `si_boot_index_unit`'s)."""
    var m = p(q, 2)
    var r = p(q, 4)
    var half = p(q, 5)
    var v = t // (m + r)
    var k = t - v * (m + r)
    var from_ = p(q, 3) + 2 * (v * r + k - m)
    if k < m:
        from_ = p(q, 0) + 2 * (v * m + k) if v < half else p(q, 1) + 2 * ((v - half) * m + k)
    _put_d(f, p(q, 6) + 2 * t, _get_d(f, from_))


def si_leave_unit(t: Int, f: FP, q: IP):
    """q = [A, B, AB, MEAN, SUMS, s, d, n, OUT]; t = v n + i: index v (`si_boot_index_unit`) without observation i, from the sums over all of
    them (SUMS) less its terms."""
    var s = p(q, 5)
    var d = p(q, 6)
    var n = p(q, 7)
    var v = t // n
    var i = t - v * n
    var which = v // (s * d)
    var u = (v - which * s * d) // d
    var o = (v - which * s * d - u * d + 1) * s + u
    var own = _terms(f, p(q, 0), p(q, 1), p(q, 2), p(q, 3), s, n, u, i)
    var mine = _terms(f, p(q, 0), p(q, 1), p(q, 2), p(q, 3), s, n, o, i)
    var at = p(q, 4)
    _put_d(f, p(q, 8) + 2 * t, _index_of(
        dsub(_get_d(f, at + 4 * u), own[0]), dsub(_get_d(f, at + 4 * u + 2), own[1]),
        dsub(_get_d(f, at + 4 * o + 2 * which), mine[1] if which == 1 else mine[0]), n - 1, which == 1))


def si_gaps_unit(t: Int, f: FP, q: IP):
    """q = [LEAVE, MEAN, n, lines, OUT]; t = v n + i: U = (n - 1) (the mean of line v - its value i), its square in line v and its cube in line
    lines + v."""
    var n = p(q, 2)
    var u = dmul(dfrom_int(n - 1), dsub(_get_d(f, p(q, 1) + 2 * (t // n)), _get_d(f, p(q, 0) + 2 * t)))
    var square = dmul(u, u)
    _put_d(f, p(q, 4) + 2 * t, square)
    _put_d(f, p(q, 4) + 2 * (p(q, 3) * n + t), dmul(square, u))


def si_levels_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, r, HAT, MOMENTS, lines, n, ALPHA, OUT]; t = index: the two probabilities BCa reads its distribution at. z0 is the quantile
    of the mean of the shares below and at most the estimate; a the sixth of the jackknife's third moment over its second's power 3/2.
    NaN where the jackknife does not vary, or the whole distribution is on one side."""
    var r = p(q, 1)
    var line = p(q, 0) + 2 * t * r
    var hat = _get_d(f, p(q, 2) + 2 * t)
    var low = D64_NAN
    var high = D64_NAN
    if not disnan(hat):
        var places = _place_of(f, line, r, hat, False) + _place_of(f, line, r, hat, True)
        var z0 = sd_ndtri(ddiv(dfrom_int(places), dfrom_int(2 * r)))
        var n = dfrom_int(p(q, 5))
        var square = ddiv(_get_d(f, p(q, 3) + 2 * t), dmul(n, n))
        var cube = ddiv(_get_d(f, p(q, 3) + 2 * (p(q, 4) + t)), dmul(dmul(n, n), n))
        var a = ddiv(ddiv(cube, dmul(square, dsqrt(square))), _SIX)
        var z = sd_ndtri(_get_d(f, p(q, 6)))
        var below = dadd(z0, z)
        var above = dsub(z0, z)
        # (plain tails: the arguments are rounded sums)
        low = sd_ndtr(dadd(z0, ddiv(below, dsub(D64_ONE, dmul(a, below)))))
        high = sd_ndtr(dadd(z0, ddiv(above, dsub(D64_ONE, dmul(a, above)))))
    _put_d(f, p(q, 7) + 4 * t, low)
    _put_d(f, p(q, 7) + 4 * t + 2, high)


def si_error_unit(t: Int, f: FP, q: IP):
    """q = [SQUARES, r, OUT]; t = index: the standard deviation of its r values (divisor r - 1) from their squares about the mean."""
    _put_d(f, p(q, 2) + 2 * t, dsqrt(ddiv(_get_d(f, p(q, 0) + 2 * t), dfrom_int(p(q, 1) - 1))))


@always_inline
def run_si_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SI_POINTS:
        si_points_unit(t, f, q)
    elif OP == SI_ISHIGAMI:
        si_ishigami_unit(t, f, q)
    elif OP == SI_SOBOL_G:
        si_sobol_g_unit(t, f, q)
    elif OP == SI_BOOT_SUM:
        si_boot_sum_unit(t, f, q)
    elif OP == SI_BOOT_INDEX:
        si_boot_index_unit(t, f, q)
    elif OP == SI_LEAVE:
        si_leave_unit(t, f, q)
    elif OP == SI_GAPS:
        si_gaps_unit(t, f, q)
    elif OP == SI_LEVELS:
        si_levels_unit(t, f, q)
    elif OP == SI_ERROR:
        si_error_unit(t, f, q)
    elif OP == SI_JOIN:
        si_join_unit(t, f, q)
