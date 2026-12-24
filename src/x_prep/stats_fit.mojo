# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UNITS OF THE FITS (lane w745, 2026-12-23; rebuilt on mapped values by its audit w745a): scipy.stats.<d>.fit and nnlf. The
entry that stages them and forms the closed estimates from their sums is x_prep/stats_fit_entry.mojo.

ONE MAP, THEN ONE SET OF SUMS. A distribution's estimates are those of a simpler law of a map of the data (a Weibull's logs are
a Gumbel sample, a Fisk's a logistic one, an inverse gamma's reciprocals a gamma one). SF_MAP writes the mapped values once, as
float64 words, one kind a map (a compile-time choice of formula); every sum is then over those values, whatever the law.

ONE LOG-LIKELIHOOD EQUATION, ONE STEP. The estimates with no closed form are roots found in rounds of a sums stage and a step
stage. What anderson's fits already solve is their body, not a copy (x_prep/stats_ktests.mojo): the Gumbel's scale
(`sk_gumbel_sums`, SK_AD_GUMBEL_STEP) and the logistic's two parameters (`sk_logistic_sums`, SK_AD_LOGISTIC_STEP), here over
the mapped values. New here are the roots with one parameter held, the location of the Rayleigh and Maxwell laws and the
Cauchy law's location and scale. A step is a Newton step kept inside a bracket that the sign of the equation narrows
(`_bracketed`), or for the Cauchy law one round of Kent, Tyler and Vardi's reweighting, which never lowers the likelihood;
the rounds are a fixed number (a round after convergence moves nothing).

A SEARCH IN SEVERAL PARAMETERS (lane w774), for what those roots do not solve: Nelder and Mead's method as scipy.optimize.fmin
runs it, one iteration a round. nnlf's density stage evaluates the four points an iteration can ask for (or a new simplex's
vertices) together, `sf_search_step_unit` moves the simplex and writes the next points: the data stay where they are for
all the rounds of a program and no value goes to the host between two of them. The arithmetic and the decisions are
optimize's own (optimize/nelder_mead_cells.mojo).

PRECISION AND ORDER. The sample is float32 (cast once by the core, as every test of x_prep/stats_ktests.mojo; nnlf's values are
float64), each sum a binary64 fold over fixed blocks of SK_BLOCK positions, the blocks folded ascending: the same words on
every column.

THE STATE, SF_STATE float64 words, the first six SK_AD_STATE's: 0 the location, 1 the scale, 2 and 3 the Gumbel's bracket or
the logistic's theta and phi (the Rayleigh family's power k - 1 and k; 2 the Cauchy's last move), 4 the centre, 5
the mean over the centre (Gumbel) or the unit (logistic); 6 a step's lower bracket, 7 its upper one (the
Gumbel's sign: its sums read v = sign x).

No state of its own, no allocation, no launch.
"""
from x_prep.common import FP, IP, p
from x_prep.stats_measures import _get_d, _put_d
from x_prep.stats_ktests import (
    SK_AD_REC, SK_BASE, SK_BLOCK, SK_N, _sorted_x, sk_gumbel_sums, sk_logistic_sums, sk_value,
)
from std.memory import bitcast
from core.contin_d64 import _asinh
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_INF, D64_NAN, dadd, dsub, dmul, ddiv, dexp, dlog, dsqrt, dge, dgt, dle,
    dneg, dabs, disnan, dfrom_int, dto_int,
)
from optimize.nelder_mead_cells import NM_EXPAND, NM_REFLECT, nm_asks, nm_point, nm_shrunk, nm_takes
from core.special_d64 import sd_log1p, sd_logit
from core.special_elem_d64 import sx_sincos

#: The op range of these units: the last kinds of the stage table (its bound: x_prep/stage_split.mojo).
comptime SF_BASE = SK_BASE + SK_N
comptime SF_PUT = SF_BASE + 0
comptime SF_LINEAR = SF_BASE + 1
comptime SF_INVERSE = SF_BASE + 2
comptime SF_GUMBEL = SF_BASE + 3
comptime SF_LOGISTIC = SF_BASE + 4
comptime SF_CAUCHY = SF_BASE + 5
comptime SF_FOLD = SF_BASE + 6
comptime SF_GUMBEL_LOC_STEP = SF_BASE + 7
comptime SF_LOGISTIC_LOC_STEP = SF_BASE + 8
comptime SF_LOGISTIC_SCALE_STEP = SF_BASE + 9
comptime SF_POWER_STEP = SF_BASE + 10
comptime SF_CAUCHY_STEP = SF_BASE + 11
#: the maps, one kind each: SF_MAP + SFM_*
comptime SF_MAP = SF_BASE + 12
comptime SFM_SHIFT = 0     # x - loc
comptime SFM_LOG = 1       # log(x - loc)
comptime SFM_LOG_BELOW = 2  # log(loc - x)
comptime SFM_LOG_REST = 3  # log(1 - z), z = (x - loc) / scale
comptime SFM_LOGIT = 4     # log(z / (1 - z))
comptime SFM_ASINH = 5     # asinh(z)
comptime SFM_EXP = 6       # exp(z)
comptime SFM_INVERSE = 7   # 1 / (x - loc)
comptime SFM_COS = 8       # cos(x - loc), and sin(x - loc) beside it
comptime SFM_COUNT = 9
#: sin(x - loc): no kind of its own (audit w760: it was a second pass that formed every sine and cosine again); it follows
#: SFM_COS in a list of maps and names the values that stage writes beside its own
comptime SFM_SIN = SFM_COUNT
#: one step of the search in several parameters (`sf_search_step_unit`)
comptime SF_SEARCH_STEP = SF_MAP + SFM_COUNT
#: the location's equation of the lognormal, Pareto and power laws: its sums at many locations, and one narrowing of its bracket
comptime SF_EDGE = SF_MAP + SFM_COUNT + 1
comptime SF_EDGE_STEP = SF_MAP + SFM_COUNT + 2
comptime SF_N = 15 + SFM_COUNT

#: the laws of the location's equation
comptime SFE_LOGNORM = 0
comptime SFE_PARETO = 1
comptime SFE_POWER = 2
#: the points a narrowing evaluates together, and the float64 words of its state: the bracket's two ends, the centre c, the
#: held shape, the logarithm of the held scale
comptime SF_EDGE_POINTS = 32
comptime SF_EDGE_STATE = 5

#: THE SEARCH'S STATE, float64 words: the phase, the iterations made, the points evaluated; then the simplex, a row a vertex
#: (its value, then its coordinates), the best first; then the parameter rows the density stage reads (SK_DIST_NLL's five
#: words: the two shapes, loc, scale, the third shape; a sixth, the fourth shape, of the laws that have one), one a trial
#: point, and behind them the row of what is held.
comptime SF_SEARCH_HEAD = 3
comptime SF_SEARCH_ROW = SK_AD_REC
#: the phases: the points are the first simplex's vertices, an iteration's four, a shrunk simplex's vertices; ended
comptime SFS_FIRST = 0
comptime SFS_ITERATE = 1
comptime SFS_SHRUNK = 2
comptime SFS_ENDED = 3
#: scipy.optimize.fmin's xtol and ftol
comptime _SEARCH_CLOSE = bitcast[DType.uint64](Float64(1.0e-4))
#: what a value with no finite log density adds: 100 log(the largest float64), SciPy's `_nnlf_and_penalty`
comptime _SEARCH_PENALTY = bitcast[DType.uint64](Float64(70978.2712893384))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))


@always_inline
def sf_search_points(free: Int) -> Int:
    """The points evaluated together: an iteration's four, or the first simplex's free + 1."""
    return max(4, free + 1)


@always_inline
def sf_search_rows_at(free: Int) -> Int:
    """The float64 word of the state where the parameter rows start."""
    return SF_SEARCH_HEAD + (free + 1) * (free + 1)


@always_inline
def sf_search_words(free: Int, wide: Int = SF_SEARCH_ROW) -> Int:
    """The float64 words of the whole state, a parameter row being `wide` of them."""
    return sf_search_rows_at(free) + wide * (sf_search_points(free) + 1)

#: float64 words of the state, and of SF_FOLD's answer: the five sums; the first, last and median mapped value; the smallest
#: and the largest value of the sample
comptime SF_STATE = 8
comptime SF_ANSWER = 10


@always_inline
def _middle(f: FP, at: Int, n: Int) -> D64:
    """numpy.median of the n mapped values at `at`, in the sample's order (every map rises or falls, so their middle ones
    are its): the middle one, or the mean of the two middle ones."""
    var hi = sk_value[True](f, at, n // 2)
    if n % 2 == 1:
        return hi
    return dmul(D64_HALF, dadd(sk_value[True](f, at, n // 2 - 1), hi))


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


@always_inline
def _put_sums(f: FP, rec: Int, s0: D64, s1: D64, s2: D64, s3: D64):
    """A block's record: four sums, the fifth 0."""
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)
    _put_d(f, rec + 6, s3)
    _put_d(f, rec + 8, D64_ZERO)


def sf_put_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DST]; t = word: float64 word t of the parameters into the state, or of the state into an answer."""
    _put_d(f, p(q, 1) + 2 * t, _get_d(f, p(q, 0) + 2 * t))


@always_inline
def _map_block[MAP: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, V, STATE, BESIDE]; t = block: the float64 values V = map(x), loc and scale the state's first words;
    SFM_COS alone reads BESIDE and writes the sines there."""
    var at = p(q, 0)
    var dst = p(q, 2)
    var loc = _get_d(f, p(q, 3))
    var scale = _get_d(f, p(q, 3) + 2)
    for i in range(t * SK_BLOCK, min(p(q, 1), (t + 1) * SK_BLOCK)):  # one block's values
        var y = dsub(_sorted_x(f, at + i), loc)
        var v = y
        comptime if MAP == SFM_LOG:
            v = dlog(y)
        elif MAP == SFM_LOG_BELOW:
            v = dlog(dneg(y))
        elif MAP == SFM_LOG_REST:
            v = sd_log1p(dneg(ddiv(y, scale)))
        elif MAP == SFM_LOGIT:
            v = sd_logit(ddiv(y, scale))
        elif MAP == SFM_ASINH:
            v = _asinh(ddiv(y, scale))
        elif MAP == SFM_EXP:
            v = dexp(ddiv(y, scale))
        elif MAP == SFM_INVERSE:
            v = ddiv(D64_ONE, y)
        elif MAP == SFM_COS:
            var wave = sx_sincos(y)
            v = wave[1]
            _put_d(f, p(q, 4) + 2 * i, wave[0])
        _put_d(f, dst + 2 * i, v)


def sf_linear_unit(t: Int, f: FP, q: IP):
    """q = [V, n, nb, REC, CENTRE, AT, POWERS]; t = block. With y = v - c, c the values' median (CENTRE 1: it keeps the squares
    small), 0 (0) or the float64 word at AT (2): the sums of y, y^2 and |y|, and with POWERS y^3 and y^4; POWERS 2: y^5 for |y|;
    3: y^6 for it."""
    var n = p(q, 1)
    var at = p(q, 0)
    var c = D64_ZERO
    if p(q, 4) == 1:
        c = _middle(f, at, n)
    elif p(q, 4) == 2:
        c = _get_d(f, p(q, 5))
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dsub(sk_value[True](f, at, i), c)
        s0 = dadd(s0, y)
        s1 = dadd(s1, dmul(y, y))
        s2 = dadd(s2, dabs(y))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_sums(f, rec, s0, s1, s2, D64_ZERO)
    if p(q, 6) == 0:
        return
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    var s5 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dsub(sk_value[True](f, at, i), c)
        var y2 = dmul(y, y)
        var y4 = dmul(y2, y2)
        s3 = dadd(s3, dmul(y2, y))
        s4 = dadd(s4, y4)
        s5 = dadd(s5, dmul(y4, y))
    if p(q, 6) == 2:
        _put_d(f, rec + 4, s5)
    elif p(q, 6) == 3:  # (lane w816: a loop of its own, so that the other sums form no sixth power)
        var s6 = D64_ZERO
        for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
            var y = dsub(sk_value[True](f, at, i), c)
            var y2 = dmul(y, y)
            s6 = dadd(s6, dmul(dmul(y2, y2), y2))
        _put_d(f, rec + 4, s6)
    _put_d(f, rec + 6, s3)
    _put_d(f, rec + 8, s4)


def sf_inverse_unit(t: Int, f: FP, q: IP):
    """q = [V, n, nb, REC, STATE]; t = block. With y = v - loc, loc the state's: the sums of y, y^2, 1 / y and 1 / y^2."""
    var n = p(q, 1)
    var loc = _get_d(f, p(q, 4))
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dsub(sk_value[True](f, p(q, 0), i), loc)
        var r = ddiv(D64_ONE, y)
        s0 = dadd(s0, y)
        s1 = dadd(s1, dmul(y, y))
        s2 = dadd(s2, r)
        s3 = dadd(s3, dmul(r, r))
    _put_sums(f, p(q, 3) + 2 * SK_AD_REC * t, s0, s1, s2, s3)


def sf_cauchy_unit(t: Int, f: FP, q: IP):
    """q = [V, n, nb, REC, STATE]; t = block. With r = (v - loc) / scale and w = 1 / (1 + r^2): the sums of w, w r,
    r^2 w = 1 - w (formed on its own side) and w (1 - w)."""
    var n = p(q, 1)
    var loc = _get_d(f, p(q, 4))
    var scale = _get_d(f, p(q, 4) + 2)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var r = ddiv(dsub(sk_value[True](f, p(q, 0), i), loc), scale)
        var w: D64
        var rest: D64
        if dgt(dabs(r), D64_ONE):
            # through 1 / r, so a far value does not overflow
            var back = ddiv(D64_ONE, r)
            var b2 = dmul(back, back)
            rest = ddiv(D64_ONE, dadd(D64_ONE, b2))
            w = dmul(b2, rest)
            s1 = dadd(s1, dmul(back, rest))
        else:
            var r2 = dmul(r, r)
            w = ddiv(D64_ONE, dadd(D64_ONE, r2))
            rest = dmul(r2, w)
            s1 = dadd(s1, dmul(r, w))
        s0 = dadd(s0, w)
        s2 = dadd(s2, rest)
        s3 = dadd(s3, dmul(w, rest))
    _put_sums(f, p(q, 3) + 2 * SK_AD_REC * t, s0, s1, s2, s3)


def sf_fold_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, V, OUT]; t = which of the consecutive sets of nb records (and of answers). The five sums over
    the blocks, then (V not -1: one set) the first, the last and the median mapped value and the sample's smallest and
    largest."""
    var n = p(q, 1)
    var v = p(q, 4)
    var dst = p(q, 5) + 2 * SF_ANSWER * t
    var rec = p(q, 3) + 2 * SK_AD_REC * p(q, 2) * t
    for k in range(SK_AD_REC):  # the record's five sums
        var s = D64_ZERO
        for b in range(p(q, 2)):  # the sample's blocks
            s = dadd(s, _get_d(f, rec + 2 * (SK_AD_REC * b + k)))
        _put_d(f, dst + 2 * k, s)
    if v >= 0:
        _put_d(f, dst + 10, sk_value[True](f, v, 0))
        _put_d(f, dst + 12, sk_value[True](f, v, n - 1))
        _put_d(f, dst + 14, _middle(f, v, n))
        _put_d(f, dst + 16, _sorted_x(f, p(q, 0)))
        _put_d(f, dst + 18, _sorted_x(f, p(q, 0) + n - 1))


@always_inline
def _sum_of(f: FP, q: IP, k: Int) -> D64:
    """Sum k of the step units' records: q = [n, nb, REC, STATE, ..]."""
    var s = D64_ZERO
    for b in range(p(q, 1)):  # the sample's blocks
        s = dadd(s, _get_d(f, p(q, 2) + 2 * (SK_AD_REC * b + k)))
    return s


def sf_gumbel_loc_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE]; t = 0. One step to the Gumbel's scale s at the given location (the centre): the likelihood
    equation g(s) = s - mean(y) + mean(y e) = 0, y = v - loc, e = exp(-y / s), rises in s (g' = 1 + mean(y^2 e) / s^2) from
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
    theta = unit / scale: sum y u - n / theta = 0, y = (v - loc) / unit, u = tanh(theta y / 2), rises in theta at the rate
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


def sf_power_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE, HELD]; t = 0. One step to the location of the law with density y^m e^(-y^2 / (2 s^2)) of
    y = x - loc, k = m + 1 (the Rayleigh's m 1, the Maxwell's 2; the state's words 2 and 3), over d = smallest - loc > 0 (the
    centre is the smallest value): with the scale free sum y - m sum y^2 sum 1/y / (k n) = 0, with it given (HELD) sum y -
    m scale^2 sum 1/y = 0. Both are below 0 as d falls to 0 (1 / y of the smallest value) and above 0 from the entry's upper
    end."""
    var n = dfrom_int(p(q, 0))
    var state = p(q, 3)
    var m = _get_d(f, state + 4)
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
        var sq = dmul(m, dmul(scale, scale))
        g = dsub(s0, dmul(sq, r1))
        slope = dadd(n, dmul(sq, r2))
    else:
        # d/dd of y is 1: (sum y^2)' = 2 sum y, (sum 1/y)' = -sum 1/y^2
        var part = ddiv(m, dmul(_get_d(f, state + 6), n))
        var share = dmul(part, _sum_of(f, q, 1))
        g = dsub(s0, dmul(share, r1))
        slope = dsub(dadd(n, dmul(share, r2)), dmul(dmul(D64_TWO, dmul(part, s0)), r1))
    d = _bracketed(d, g, slope, lo, hi)
    _put_d(f, state, dsub(_get_d(f, state + 8), d))
    _put_d(f, state + 12, lo)
    _put_d(f, state + 14, hi)


def sf_cauchy_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE, HELD]; t = 0. HELD 0: one round of Kent, Tyler and Vardi's reweighting, loc' = loc + s d,
    s'^2 = s^2 (sum r^2 w / sum w - d^2), d = sum w r / sum w (a weighted mean and variance; at its fixed point sum w = n / 2 and
    sum w r = 0, the likelihood equations; it halves the error a round on a Cauchy sample). HELD 1 (the scale held): the
    location alone. HELD 2 (the location held; the half-Cauchy too): a step to the scale, sum w - n / 2 = 0, which rises in
    s at the rate 2 sum w (1 - w) / s from below 0 to above it at the largest |v - loc|."""
    var state = p(q, 3)
    var loc = _get_d(f, state)
    var s = _get_d(f, state + 2)
    var w = _sum_of(f, q, 0)
    if p(q, 4) == 2:
        var lo = _get_d(f, state + 12)
        var hi = _get_d(f, state + 14)
        var g = dsub(w, dmul(D64_HALF, dfrom_int(p(q, 0))))
        s = _bracketed(s, g, ddiv(dmul(D64_TWO, _sum_of(f, q, 3)), s), lo, hi)
        _put_d(f, state + 2, s)
        _put_d(f, state + 12, lo)
        _put_d(f, state + 14, hi)
        return
    var d = ddiv(_sum_of(f, q, 1), w)
    _put_d(f, state, dadd(loc, dmul(s, d)))
    if p(q, 4) == 0:
        var spread = dsub(ddiv(_sum_of(f, q, 2), w), dmul(d, d))
        if dgt(spread, D64_ZERO):
            _put_d(f, state + 2, dmul(s, dsqrt(spread)))
        _put_d(f, state + 4, dsub(D64_ONE, spread))  # how far the round still moved the scale (its square, relatively)


# ---------------------------------------------------------------- the location of the lognormal, Pareto and power laws


def sf_edge_unit(t: Int, f: FP, q: IP):
    """q = [V, n, nb, REC, POINTS, CENTRE]; t = c nb + b: block b of the values e = x - smallest at V, at the c-th distance d of
    the location below the smallest value. With y = e + d = x - loc and l = log(y / (CENTRE + d)): the sums of l, l^2, 1 / y
    and l / y. l is formed from (e - CENTRE) / (CENTRE + d) where that is small, so a location far away keeps its digits."""
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var d = _get_d(f, p(q, 4) + 2 * c)
    var centre = _get_d(f, p(q, 5))
    var whole = dadd(centre, d)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    for i in range(b * SK_BLOCK, min(p(q, 1), (b + 1) * SK_BLOCK)):  # one block's values
        var e = sk_value[True](f, p(q, 0), i)
        var y = dadd(e, d)
        var r = ddiv(dsub(e, centre), whole)
        var l = sd_log1p(r) if dgt(r, dneg(D64_HALF)) else dlog(ddiv(y, whole))
        var back = ddiv(D64_ONE, y)
        s0 = dadd(s0, l)
        s1 = dadd(s1, dmul(l, l))
        s2 = dadd(s2, back)
        s3 = dadd(s3, dmul(l, back))
    _put_sums(f, p(q, 3) + 2 * SK_AD_REC * t, s0, s1, s2, s3)


@always_inline
def sf_edge_shape(law: Int, held: Int, n: D64, s0: D64, s1: D64, shape: D64, log_scale: D64) -> D64:
    """What the law's shape is at a location of these sums, held (bit 0 of `held`) or the likeliest: the lognormal's as its
    square, about the logarithm of the scale over CENTRE + d (bit 1: held, `log_scale`)."""
    if law == SFE_LOGNORM:
        if held & 1 != 0:
            return dmul(shape, shape)
        var mean = ddiv(s0, n)
        var spread = dsub(ddiv(s1, n), dmul(mean, mean))
        if held & 2 == 0:
            return spread
        var off = dsub(mean, log_scale)
        return dadd(spread, dmul(off, off))
    if held & 1 != 0:
        return shape
    return ddiv(n, s0 if law == SFE_PARETO else dneg(s0))


@always_inline
def sf_edge_value(law: Int, held: Int, n: D64, s0: D64, s1: D64, s2: D64, s3: D64, d: D64, centre: D64, shape: D64,
                  log_scale: D64) -> D64:
    """The equation of SciPy's fit at a location d below the smallest value, from sf_edge_unit's sums: the lognormal's slope
    of the likelihood in loc at its best shape and scale; the Pareto's and the power law's difference of the slopes in loc
    and in scale where the support ends at the smallest (CENTRE 0) or the largest value (CENTRE the range). `log_scale`:
    the held scale's logarithm."""
    if law == SFE_LOGNORM:
        var over = dsub(log_scale, dlog(dadd(centre, d)))
        var square = sf_edge_shape(law, held, n, s0, s1, shape, over)
        var mean = over if held & 2 != 0 else ddiv(s0, n)
        return dadd(s2, ddiv(dsub(s3, dmul(mean, s2)), square))
    var a = sf_edge_shape(law, held, n, s0, s1, shape, log_scale)
    if law == SFE_PARETO:
        return dsub(dmul(dadd(a, D64_ONE), s2), ddiv(dmul(n, a), d))
    return dsub(dmul(dsub(a, D64_ONE), s2), ddiv(dmul(n, a), dadd(centre, d)))


@always_inline
def sf_side(v: D64) -> Int:
    """numpy.sign, 2 for a NaN."""
    if disnan(v):
        return 2
    if dgt(v, D64_ZERO):
        return 1
    return -1 if dgt(D64_ZERO, v) else 0


def sf_edge_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, POINTS, STATE, LAW, HELD, LAST, SIDE]; t = 0. The bracket [lo, hi] of d narrowed to the first of its
    SF_EDGE_POINTS + 1 equal parts over which the equation leaves the sign SIDE it has at lo, the next points written; LAST:
    every point the bracket's middle, the root."""
    var nb = p(q, 1)
    var state = p(q, 4)
    var lo = _get_d(f, state)
    var hi = _get_d(f, state + 2)
    var centre = _get_d(f, state + 4)
    var shape = _get_d(f, state + 6)
    var log_scale = _get_d(f, state + 8)
    var n = dfrom_int(p(q, 0))
    for c in range(SF_EDGE_POINTS):  # small-loop(the points: a fixed 32)
        var s0 = D64_ZERO
        var s1 = D64_ZERO
        var s2 = D64_ZERO
        var s3 = D64_ZERO
        for b in range(nb):  # the sample's blocks
            var rec = p(q, 2) + 2 * SK_AD_REC * (c * nb + b)
            s0 = dadd(s0, _get_d(f, rec))
            s1 = dadd(s1, _get_d(f, rec + 2))
            s2 = dadd(s2, _get_d(f, rec + 4))
            s3 = dadd(s3, _get_d(f, rec + 6))
        var d = _get_d(f, p(q, 3) + 2 * c)
        if sf_side(sf_edge_value(p(q, 5), p(q, 6), n, s0, s1, s2, s3, d, centre, shape, log_scale)) != p(q, 8):
            hi = d
            break
        lo = d
    _put_d(f, state, lo)
    _put_d(f, state + 2, hi)
    for c in range(SF_EDGE_POINTS):  # small-loop(the points: a fixed 32)
        _put_d(f, p(q, 3) + 2 * c, dmul(D64_HALF, dadd(lo, hi)) if p(q, 7) != 0 else sf_edge_point(lo, hi, c))


@always_inline
def sf_edge_point(lo: D64, hi: D64, c: Int) -> D64:
    """Point c of the SF_EDGE_POINTS between lo and hi, equally apart."""
    return dadd(lo, dmul(dsub(hi, lo), ddiv(dfrom_int(c + 1), dfrom_int(SF_EDGE_POINTS + 1))))


# ---------------------------------------------------------------- the search in several parameters


@always_inline
def _row_words(q: IP) -> Int:
    """The float64 words of a parameter row: six for a law with a fourth shape parameter (lane w810), else five."""
    return p(q, 7) if p(q, 7) != 0 else SF_SEARCH_ROW


@always_inline
def _point_value(f: FP, q: IP, c: Int, rows: Int) -> D64:
    """Trial point c's penalized negative log likelihood (SciPy's `_penalized_nnlf`): n log(scale) less the finite log
    densities, _SEARCH_PENALTY more for each value without one; +inf for a parameter outside its domain."""
    var nb = p(q, 1)
    var total = D64_ZERO
    var bad = D64_ZERO
    var outside = False
    for b in range(nb):  # the sample's blocks
        var rec = p(q, 2) + 2 * SK_AD_REC * (c * nb + b)
        total = dadd(total, _get_d(f, rec))
        bad = dadd(bad, dadd(_get_d(f, rec + 2), _get_d(f, rec + 4)))
        outside = outside or dgt(_get_d(f, rec + 6), D64_ZERO)
    if outside:
        return D64_INF
    var scale = _get_d(f, rows + 2 * (_row_words(q) * c + 3))
    var value = dsub(dmul(dfrom_int(p(q, 0)), dlog(scale)), total)
    value = dadd(value, dmul(bad, _SEARCH_PENALTY))
    return D64_INF if disnan(value) else value


@always_inline
def _place_of(q: IP, j: Int) -> Int:
    """The word of a parameter row that free parameter j is."""
    return (p(q, 5) >> (3 * j)) & 7


@always_inline
def _settle(f: FP, simplex: Int, width: Int, at: Int):
    """Vertex `at` moved up among the sorted ones before it, past every larger value: equal ones keep their order."""
    var k = at
    while k > 0 and dgt(_get_d(f, simplex + 2 * width * (k - 1)), _get_d(f, simplex + 2 * width * k)):  # small-loop(at most 5)
        for j in range(width):  # small-loop(a vertex's words: at most 6)
            var above = simplex + 2 * (width * (k - 1) + j)
            var below = simplex + 2 * (width * k + j)
            var held = _get_d(f, above)
            _put_d(f, above, _get_d(f, below))
            _put_d(f, below, held)
        k -= 1


@always_inline
def _simplex_close(f: FP, simplex: Int, width: Int) -> Bool:
    """Every vertex within xtol of the best one in each coordinate, its value within ftol (no for a NaN: two infinite
    values)."""
    for k in range(1, width):  # small-loop(the vertices but the best: at most 5)
        for j in range(width):  # small-loop(a vertex's words: at most 6)
            var apart = dabs(dsub(_get_d(f, simplex + 2 * (width * k + j)), _get_d(f, simplex + 2 * j)))
            if not dle(apart, _SEARCH_CLOSE):
                return False
    return True


@always_inline
def _leave_out(f: FP, rows: Int, wide: Int, c: Int):
    """Trial point c is not evaluated: a scale that is no number ends its density blocks at once."""
    _put_d(f, rows + 2 * (wide * c + 3), D64_NAN)


def sf_search_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE, FREE, PLACES, LIMIT, ROW (`_row_words`)]; t = 0. scipy.optimize.fmin over the FREE
    parameters, one iteration a round:
    the round's density stage has evaluated the points of the state's parameter rows (all four an iteration can ask for, in
    one launch), this step reads their values, moves the simplex and writes the next points. The arithmetic and the
    decisions are optimize/nelder_mead_cells.mojo's. PLACES: three bits a free parameter, its word of a row. LIMIT: SciPy's
    200 evaluations a free parameter, of the points its own order would have evaluated. Ended, it writes nothing more."""
    var state = p(q, 3)
    var phase = dto_int(_get_d(f, state))
    if phase == SFS_ENDED:
        return
    var free = p(q, 4)
    var width = free + 1
    var wide = _row_words(q)
    var points = sf_search_points(free)
    var simplex = state + 2 * SF_SEARCH_HEAD
    var rows = state + 2 * sf_search_rows_at(free)
    var made = dto_int(_get_d(f, state + 2))
    var tried = dto_int(_get_d(f, state + 4))
    var worst = simplex + 2 * width * free
    if phase == SFS_FIRST:
        for k in range(width):  # small-loop(the first vertices: at most 6)
            _put_d(f, simplex + 2 * width * k, _point_value(f, q, k, rows))
            for j in range(free):  # small-loop(over the free parameters: at most 5)
                _put_d(f, simplex + 2 * (width * k + 1 + j), _get_d(f, rows + 2 * (wide * k + _place_of(q, j))))
        tried += width
        for k in range(1, width):  # small-loop(over the vertices)
            _settle(f, simplex, width, k)
    elif phase == SFS_SHRUNK:
        for k in range(1, width):  # small-loop(over the vertices but the best)
            _put_d(f, simplex + 2 * width * k, _point_value(f, q, k - 1, rows))
        tried += free
        made += 1
        for k in range(1, width):  # small-loop(over the vertices)
            _settle(f, simplex, width, k)
    else:
        var value = _point_value(f, q, 0, rows)
        var largest = _get_d(f, worst)
        var asked = nm_asks[DType.uint64](value, _get_d(f, simplex), _get_d(f, simplex + 2 * width * (free - 1)), largest)
        var taken = 0
        tried += 1
        if asked != NM_REFLECT:
            tried += 1
            var which = 1 if asked == NM_EXPAND else asked  # the points' order: reflected, expanded, contracted outside, inside
            var second = _point_value(f, q, which, rows)
            if nm_takes[DType.uint64](asked, second, value, largest):
                taken = which
                value = second
            elif asked != NM_EXPAND:
                taken = -1
        if taken < 0:
            for k in range(1, width):  # small-loop(over the vertices but the best)
                for j in range(free):  # small-loop(over the free parameters)
                    var at = simplex + 2 * (width * k + 1 + j)
                    var v = nm_shrunk[DType.uint64](_get_d(f, simplex + 2 * (1 + j)), _get_d(f, at), D64_HALF)
                    _put_d(f, at, v)
                    _put_d(f, rows + 2 * (wide * (k - 1) + _place_of(q, j)), v)
            for c in range(free, points):  # small-loop(over the points a shrunk simplex has no vertex for)
                _leave_out(f, rows, wide, c)
            _put_d(f, state, dfrom_int(SFS_SHRUNK))
            _put_d(f, state + 4, dfrom_int(tried))
            return
        _put_d(f, worst, value)
        for j in range(free):  # small-loop(over the free parameters)
            _put_d(f, worst + 2 * (1 + j), _get_d(f, rows + 2 * (wide * taken + _place_of(q, j))))
        made += 1
        _settle(f, simplex, width, free)
    var ended = tried >= p(q, 6) or _simplex_close(f, simplex, width)
    _put_d(f, state, dfrom_int(SFS_ENDED if ended else SFS_ITERATE))
    _put_d(f, state + 2, dfrom_int(made))
    _put_d(f, state + 4, dfrom_int(tried))
    if ended:
        for c in range(points):  # small-loop(over the points)
            _leave_out(f, rows, wide, c)
        return
    var held_scale = _get_d(f, rows + 2 * (wide * points + 3))
    for c in range(4):  # small-loop(over an iteration's points)
        _put_d(f, rows + 2 * (wide * c + 3), held_scale)  # (back where a point was left out)
    for c in range(4, points):  # small-loop(over the points only the first simplex has)
        _leave_out(f, rows, wide, c)
    var share = ddiv(D64_ONE, dfrom_int(free))
    for j in range(free):  # small-loop(over the free parameters)
        var centre = D64_ZERO
        for k in range(free):  # small-loop(over the vertices but the worst, ascending)
            centre = dadd(centre, _get_d(f, simplex + 2 * (width * k + 1 + j)))
        centre = dmul(centre, share)
        var last = _get_d(f, worst + 2 * (1 + j))
        var at = rows + 2 * _place_of(q, j)
        var row = 2 * wide
        _put_d(f, at, nm_point[DType.uint64](D64_TWO, centre, D64_ONE, last))
        _put_d(f, at + row, nm_point[DType.uint64](_THREE, centre, D64_TWO, last))
        _put_d(f, at + 2 * row, nm_point[DType.uint64](_THREE_HALVES, centre, D64_HALF, last))
        _put_d(f, at + 3 * row, nm_point[DType.uint64](D64_HALF, centre, dneg(D64_HALF), last))


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sf_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SF_PUT:
        sf_put_unit(t, f, q)
    elif OP == SF_LINEAR:
        sf_linear_unit(t, f, q)
    elif OP == SF_INVERSE:
        sf_inverse_unit(t, f, q)
    elif OP == SF_GUMBEL:
        sk_gumbel_sums[True](t, f, q)
    elif OP == SF_LOGISTIC:
        sk_logistic_sums[True](t, f, q)
    elif OP == SF_CAUCHY:
        sf_cauchy_unit(t, f, q)
    elif OP == SF_FOLD:
        sf_fold_unit(t, f, q)
    elif OP == SF_GUMBEL_LOC_STEP:
        sf_gumbel_loc_step_unit(t, f, q)
    elif OP == SF_LOGISTIC_LOC_STEP:
        sf_logistic_loc_step_unit(t, f, q)
    elif OP == SF_LOGISTIC_SCALE_STEP:
        sf_logistic_scale_step_unit(t, f, q)
    elif OP == SF_POWER_STEP:
        sf_power_step_unit(t, f, q)
    elif OP == SF_CAUCHY_STEP:
        sf_cauchy_step_unit(t, f, q)
    elif OP == SF_SEARCH_STEP:
        sf_search_step_unit(t, f, q)
    elif OP == SF_EDGE:
        sf_edge_unit(t, f, q)
    elif OP == SF_EDGE_STEP:
        sf_edge_step_unit(t, f, q)
    elif OP >= SF_MAP and OP < SF_MAP + SFM_COUNT:
        _map_block[OP - SF_MAP](t, f, q)
