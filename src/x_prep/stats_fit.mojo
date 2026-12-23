# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNITS OF THE MAXIMUM-LIKELIHOOD FITS (lane w745, 2026-12-23): scipy.stats.<d>.fit of norm, expon, uniform, lognorm,
gamma, weibull_min, rayleigh, laplace, logistic and gumbel_r. The entry that stages them and forms the closed estimates
from their sums is x_prep/stats_fit_entry.mojo.

ONE LOG-LIKELIHOOD EQUATION, ONE STEP. The estimates with no closed form are one-dimensional roots. What anderson's fits
already solve is their body, not a copy (x_prep/stats_ktests.mojo): the Gumbel's scale (SK_AD_GUMBEL,
SK_AD_GUMBEL_STEP; a Weibull's reciprocal shape at a known location is that scale of -log(x - loc), so weibull_min runs
the same step over SF_GUMBEL_LOG's sums) and the logistic's two parameters (SK_AD_LOGISTIC, SK_AD_LOGISTIC_STEP). New here
are the roots with one parameter held: the Gumbel's scale at a given location, the logistic's scale at a given location and
its location at a given scale, and the Rayleigh's location. Each is a Newton step kept inside a bracket that the sign of
the equation narrows (`_bracketed`), a fixed number of rounds (a round after convergence moves nothing).

PRECISION AND ORDER. The sample is float32 (cast once by the core, as every test of x_prep/stats_ktests.mojo), each sum a
binary64 fold over fixed blocks of SK_BLOCK positions, the blocks folded ascending: the same words on every column.

THE STATE, SF_STATE float64 words, the first six SK_AD_STATE's: 0 the location, 1 the scale, 2 and 3 the Gumbel's bracket or
the logistic's theta and phi, 4 the centre, 5 the mean over the centre (Gumbel) or the unit (logistic); 6 the location the
logarithms are taken from or the step's lower bracket, 7 its upper one.

No state of its own, no allocation, no launch.
"""
from x_prep.common import FP, IP, p
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_ktests import SK_AD_REC, SK_BASE, SK_BLOCK, SK_N, _sorted_x
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dexp, dlog, dge, dgt, dle, dneg, dabs, dfrom_int,
)

#: The op range of these units: the last kinds of the stage table (its bound: x_prep/stage_split.mojo).
comptime SF_BASE = SK_BASE + SK_N
comptime SF_PUT = SF_BASE + 0
comptime SF_LINEAR = SF_BASE + 1
comptime SF_INVERSE = SF_BASE + 2
comptime SF_LOG = SF_BASE + 3
comptime SF_GUMBEL_LOG = SF_BASE + 4
comptime SF_FOLD = SF_BASE + 5
comptime SF_GUMBEL_LOC_STEP = SF_BASE + 6
comptime SF_LOGISTIC_LOC_STEP = SF_BASE + 7
comptime SF_LOGISTIC_SCALE_STEP = SF_BASE + 8
comptime SF_RAYLEIGH_STEP = SF_BASE + 9
comptime SF_N = 10

#: float64 words of the state, and of SF_FOLD's answer: the five sums, the smallest, the largest and the median value
comptime SF_STATE = 8
comptime SF_ANSWER = 8


@always_inline
def _median(f: FP, at: Int, n: Int) -> D64:
    """numpy.median of the n sorted values at `at`: the middle one, or the mean of the two middle ones."""
    var hi = _sorted_x(f, at + n // 2)
    if n % 2 == 1:
        return hi
    return dmul(D64_HALF, dadd(_sorted_x(f, at + n // 2 - 1), hi))


@always_inline
def _bracketed(x: D64, g: D64, slope: D64, mut lo: D64, mut hi: D64) -> D64:
    """One Newton step x - g / slope of an equation g that rises through its root in [lo, hi], which the sign of g at x
    narrows; the bracket's middle where the step leaves it or is no number."""
    if dgt(g, D64_ZERO):
        hi = x
    else:
        lo = x
    var next_ = dsub(x, ddiv(g, slope))
    if dge(next_, lo) and dle(next_, hi):
        return next_
    return dmul(D64_HALF, dadd(lo, hi))


def sf_put_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DST]; t = word: float64 word t of the parameters into the state, or of the state into an answer."""
    _put_d(f, p(q, 1) + 2 * t, _get_d(f, p(q, 0) + 2 * t))


def sf_linear_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, STATE, MEDIAN]; t = block. With y = x - c, c the state's centre or (MEDIAN) the sample's
    median: the sums of y, y^2 and |y|."""
    var n = p(q, 1)
    var at = p(q, 0)
    var c = _median(f, at, n) if p(q, 5) != 0 else _get_d(f, p(q, 4) + 8)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dsub(_sorted_x(f, at + i), c)
        s0 = dadd(s0, y)
        s1 = dadd(s1, dmul(y, y))
        s2 = dadd(s2, dabs(y))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)
    _put_d(f, rec + 6, D64_ZERO)
    _put_d(f, rec + 8, D64_ZERO)


def sf_inverse_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, STATE]; t = block. With y = x - loc, loc the state's: the sums of y, y^2, 1 / y and
    1 / y^2."""
    var n = p(q, 1)
    var loc = _get_d(f, p(q, 4))
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dsub(_sorted_x(f, p(q, 0) + i), loc)
        var r = ddiv(D64_ONE, y)
        s0 = dadd(s0, y)
        s1 = dadd(s1, dmul(y, y))
        s2 = dadd(s2, r)
        s3 = dadd(s3, dmul(r, r))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)
    _put_d(f, rec + 6, s3)


def sf_log_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, STATE]; t = block. With l = log(x - loc) - log(median - loc), loc the state's (the median
    keeps the squares small): the sums of l and l^2."""
    var n = p(q, 1)
    var at = p(q, 0)
    var loc = _get_d(f, p(q, 4))
    var m = dlog(dsub(_median(f, at, n), loc))
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var l = dsub(dlog(dsub(_sorted_x(f, at + i), loc)), m)
        s0 = dadd(s0, l)
        s1 = dadd(s1, dmul(l, l))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, D64_ZERO)
    _put_d(f, rec + 6, D64_ZERO)
    _put_d(f, rec + 8, D64_ZERO)


def sf_gumbel_log_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, STATE]; t = block. SK_AD_GUMBEL's sums (of e = exp(-y / s), y e and y^2 e, y = v - centre)
    over v = -log(x - loc), loc the state's word 6."""
    var n = p(q, 1)
    var state = p(q, 4)
    var scale = _get_d(f, state + 2)
    var centre = _get_d(f, state + 8)
    var loc = _get_d(f, state + 12)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dneg(dadd(dlog(dsub(_sorted_x(f, p(q, 0) + i), loc)), centre))
        var e = dexp(dneg(ddiv(y, scale)))
        var ye = dmul(y, e)
        s0 = dadd(s0, e)
        s1 = dadd(s1, ye)
        s2 = dadd(s2, dmul(y, ye))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)


def sf_fold_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, OUT]; t = 0. The five sums over the blocks, then the smallest, the largest and the median
    value."""
    var n = p(q, 1)
    var at = p(q, 0)
    var dst = p(q, 4)
    for k in range(SK_AD_REC):  # the record's five sums
        var s = D64_ZERO
        for b in range(p(q, 2)):  # the sample's blocks
            s = dadd(s, _get_d(f, p(q, 3) + 2 * (SK_AD_REC * b + k)))
        _put_d(f, dst + 2 * k, s)
    _put_d(f, dst + 10, _sorted_x(f, at))
    _put_d(f, dst + 12, _sorted_x(f, at + n - 1))
    _put_d(f, dst + 14, _median(f, at, n))


@always_inline
def _sum_of(f: FP, q: IP, k: Int) -> D64:
    """Sum k of the step units' records: q = [n, nb, REC, STATE, ..]."""
    var s = D64_ZERO
    for b in range(p(q, 1)):  # the sample's blocks
        s = dadd(s, _get_d(f, p(q, 2) + 2 * (SK_AD_REC * b + k)))
    return s


def sf_gumbel_loc_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE]; t = 0. One step to the Gumbel's scale s at the given location (the centre): the likelihood
    equation g(s) = s - mean(y) + mean(y e) = 0, y = x - loc, e = exp(-y / s), rises in s (g' = 1 + mean(y^2 e) / s^2) from
    at most 0 at 0 to above 0 at twice the largest |y|."""
    var n = dfrom_int(p(q, 0))
    var state = p(q, 3)
    var s = _get_d(f, state + 2)
    var lo = _get_d(f, state + 4)
    var hi = _get_d(f, state + 6)
    var g = dadd(dsub(s, _get_d(f, state + 10)), ddiv(_sum_of(f, q, 1), n))
    var slope = dadd(D64_ONE, ddiv(ddiv(_sum_of(f, q, 2), n), dmul(s, s)))
    s = _bracketed(s, g, slope, lo, hi)
    _put_d(f, state + 2, s)
    _put_d(f, state + 4, lo)
    _put_d(f, state + 6, hi)


def sf_logistic_loc_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE]; t = 0. One step to the logistic's location at the given scale, over phi = (loc - centre) /
    scale (theta = unit / scale held): -sum u = 0, u = tanh((theta y - phi) / 2), rises in phi at the rate sum w,
    w = (1 - u^2) / 2; the bracket is the sample's range over the scale."""
    var state = p(q, 3)
    var lo = _get_d(f, state + 12)
    var hi = _get_d(f, state + 14)
    var phi = _bracketed(_get_d(f, state + 6), dneg(_sum_of(f, q, 0)), _sum_of(f, q, 2), lo, hi)
    _put_d(f, state, dadd(_get_d(f, state + 8), dmul(phi, _get_d(f, state + 2))))
    _put_d(f, state + 6, phi)
    _put_d(f, state + 12, lo)
    _put_d(f, state + 14, hi)


def sf_logistic_scale_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE]; t = 0. One step to the logistic's scale at the given location (the centre, phi = 0), over
    theta = unit / scale: sum y u - n / theta = 0, y = (x - loc) / unit, u = tanh(theta y / 2), rises in theta at the rate
    n / theta^2 + sum y^2 w; it is above 0 from theta = 2 n / sum |y| (z tanh(z / 2) >= |z| - 1)."""
    var state = p(q, 3)
    var theta = _get_d(f, state + 4)
    var lo = _get_d(f, state + 12)
    var hi = _get_d(f, state + 14)
    var over = ddiv(dfrom_int(p(q, 0)), theta)
    var slope = dadd(ddiv(over, theta), _sum_of(f, q, 4))
    theta = _bracketed(theta, dsub(_sum_of(f, q, 1), over), slope, lo, hi)
    _put_d(f, state + 2, ddiv(_get_d(f, state + 10), theta))
    _put_d(f, state + 4, theta)
    _put_d(f, state + 12, lo)
    _put_d(f, state + 14, hi)


def sf_rayleigh_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE, HELD]; t = 0. One step to the Rayleigh's location, over d = smallest - loc > 0 (the centre is
    the smallest value): with the scale free sum y - sum y^2 sum 1/y / (2 n) = 0, with it given (HELD) sum y - scale^2
    sum 1/y = 0. Both are below 0 as d falls to 0 (1 / y of the smallest value) and above 0 from the entry's upper end."""
    var n = dfrom_int(p(q, 0))
    var state = p(q, 3)
    var d = dsub(_get_d(f, state + 8), _get_d(f, state))
    var lo = _get_d(f, state + 12)
    var hi = _get_d(f, state + 14)
    var s0 = _sum_of(f, q, 0)
    var r1 = _sum_of(f, q, 2)
    var r2 = _sum_of(f, q, 3)
    var g: D64
    var slope: D64
    if p(q, 4) != 0:
        var scale = _get_d(f, state + 2)
        var sq = dmul(scale, scale)
        g = dsub(s0, dmul(sq, r1))
        slope = dadd(n, dmul(sq, r2))
    else:
        # d/dd of y is 1: (sum y^2)' = 2 sum y, (sum 1/y)' = -sum 1/y^2
        var half = ddiv(_sum_of(f, q, 1), dmul(D64_TWO, n))
        g = dsub(s0, dmul(half, r1))
        slope = dsub(dadd(n, dmul(half, r2)), dmul(ddiv(s0, n), r1))
    d = _bracketed(d, g, slope, lo, hi)
    _put_d(f, state, dsub(_get_d(f, state + 8), d))
    _put_d(f, state + 12, lo)
    _put_d(f, state + 14, hi)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sf_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SF_PUT:
        sf_put_unit(t, f, q)
    elif OP == SF_LINEAR:
        sf_linear_unit(t, f, q)
    elif OP == SF_INVERSE:
        sf_inverse_unit(t, f, q)
    elif OP == SF_LOG:
        sf_log_unit(t, f, q)
    elif OP == SF_GUMBEL_LOG:
        sf_gumbel_log_unit(t, f, q)
    elif OP == SF_FOLD:
        sf_fold_unit(t, f, q)
    elif OP == SF_GUMBEL_LOC_STEP:
        sf_gumbel_loc_step_unit(t, f, q)
    elif OP == SF_LOGISTIC_LOC_STEP:
        sf_logistic_loc_step_unit(t, f, q)
    elif OP == SF_LOGISTIC_SCALE_STEP:
        sf_logistic_scale_step_unit(t, f, q)
    elif OP == SF_RAYLEIGH_STEP:
        sf_rayleigh_step_unit(t, f, q)
