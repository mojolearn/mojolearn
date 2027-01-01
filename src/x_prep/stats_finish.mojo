# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE LAST STAGE OF THE STATISTICS THAT ENDED ON THE HOST (lane w1280, 2026-12-31), in the prep lane's program model
(x_prep/common.mojo): a test's binary64 answers from the words its score unit writes, one unit a test, so that a statistic computed
on the device is answered there. Their op words are the last rows of x_prep/stats_nulls.mojo's table (FI_BASE + FI_*,
core/prep_stage_words.mojo): no kind of launch is added.

The tails are core/tails_d64.mojo's, the bodies core/tails64.mojo names for host values: the same words as the host's pass over the
downloaded statistics gave, on every column. A NaN answer is the one quiet NaN word. No state, no allocation, no launch."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dexp, dfloor, dfrom_f32, dfrom_int, dge, dgt,
    disnan, dle, dlog, dlt, dmul, dneg, dsqrt, dsub, dto_int,
)
from core.prep_stage_words import FI_BASE, FI_WORDS
from core.tails_d64 import (
    D_TAIL_GREATER, D_TAIL_LESS, d_gammainccinv, d_gammaincinv, d_log_gamma_ratio, d_normal_p, d_stdtrit, d_student_p,
)
from x_prep.common import FP, IP, canonical_nan, is_nan, ldi, p, raw, st, sti
from x_prep.stats_kde import kd_bandwidth
from x_prep.stats_measures import _get_d, _put_d, _two_word, st_get64, st_put64

comptime FI_RANK = 0
comptime FI_T = 1
comptime FI_T_INTERVAL = 2
comptime FI_SHARES = 3
comptime FI_ANY = 4
comptime FI_COUNTS = 5
comptime FI_WHOLE = 6
comptime FI_PHI = 7
comptime FI_UNLESS = 8
comptime FI_NAN = 9
comptime FI_GATE = 10
comptime FI_TAKE = 11
comptime FI_MIDDLE = 12
comptime FI_BAYES = 13
comptime FI_MVS = 14
comptime FI_RISK = 15
comptime FI_ODDS_GOAL = 16
comptime FI_ODDS = 17
comptime FI_ELSE = 18
comptime FI_WITHIN = 19
comptime FI_BANDWIDTH = 20
comptime FI_ORDERED = 21
comptime FI_OVER = 22
comptime FI_MARGINS = 23
comptime FI_DRAWN = 24
comptime FI_N = 25

#: the largest count a table's cell may hold, 2^53 (exact in binary64)
comptime _MAX_COUNT = UInt64(0x4340000000000000)

#: the p-values one unit of FI_SHARES reads: a run long enough that few units do, short enough that a small set still spreads
comptime FI_CHUNK = 1024


@always_inline
def _wide(f: FP, at: Int) -> D64:
    """A float32 answer widened exactly."""
    var v = raw(f, at)
    return D64_NAN if is_nan(v) else dfrom_f32(v)


@always_inline
def _whole(f: FP, at: Int) -> D64:
    """The 64-bit integer (0 or more) at words at, at + 1 (low, high) as the nearest double: one rounding, on every column."""
    return _two_word(ldi(f, at + 1), ldi(f, at) & 0xFFFFFFFF)


@always_inline
def _ratio(f: FP, at: Int) -> D64:
    """An exact null's p-value: the count at `at` over the total behind it, clipped to 1 (NaN for a total of 0)."""
    var total = _whole(f, at + 2)
    if deq(total, D64_ZERO):
        return D64_NAN
    var share = ddiv(_whole(f, at), total)
    return share if dlt(share, D64_ONE) else D64_ONE


def fi_rank_unit(t: Int, f: FP, q: IP):
    """q = [OUT, d, ALT, DST, EXACT]; t = feature. A rank test's answers from THE TAIL WORDS at OUT (x_prep/stats_tests.mojo): d
    statistics, d p-values and d z statistics, binary64: the exact null's ratio where the feature's kind is EXACT, else the normal
    tail of z by the alternative."""
    var at = p(q, 0)
    var d = p(q, 1)
    var dst = p(q, 3) + 2 * t
    var z = _wide(f, at + 2 * d + t)
    _put_d(f, dst, _wide(f, at + t))
    _put_d(f, dst + 4 * d, z)
    var exact = ldi(f, at + d + t) == p(q, 4)
    _put_d(f, dst + 2 * d, _ratio(f, at + 3 * d + 4 * t) if exact else d_normal_p(z, p(q, 2)))


def fi_t_unit(t: Int, f: FP, q: IP):
    """q = [OUT, d, ALT, DST, NULL]; t = feature. A t-test's five answers, d binary64 words each: the statistic, the p-value, the
    degrees of freedom, the standard error and the estimate. NULL -1: Student's tail; else a resampled null's count and total, two
    64-bit integers a feature."""
    var at = p(q, 0)
    var d = p(q, 1)
    var dst = p(q, 3) + 2 * t
    var stat = _wide(f, at + t)
    var df = _wide(f, at + 2 * d + t)
    _put_d(f, dst, stat)
    _put_d(f, dst + 4 * d, df)
    _put_d(f, dst + 6 * d, _wide(f, at + 3 * d + t))
    _put_d(f, dst + 8 * d, _wide(f, at + 4 * d + t))
    _put_d(f, dst + 2 * d, _ratio(f, p(q, 4) + 4 * t) if p(q, 4) != -1 else d_student_p(stat, df, p(q, 2)))


def fi_t_interval_unit(t: Int, f: FP, q: IP):
    """q = [DF, ERROR, ESTIMATE, LEVEL, ALT, DST, n]; t = element. TtestResult.confidence_interval (SciPy's `_t_confidence_interval`):
    'two-sided' Student's quantile at (1 - level) / 2 and its mirror image (the law is symmetric), 'less' (-inf, the quantile at level),
    'greater' (the quantile at 1 - level, inf), each times the standard error plus the estimate: n low bounds, then n high ones. One
    inversion an element."""
    var df = _get_d(f, p(q, 0) + 2 * t)
    var error = _get_d(f, p(q, 1) + 2 * t)
    var estimate = _get_d(f, p(q, 2) + 2 * t)
    var level = _get_d(f, p(q, 3))
    var alt = p(q, 4)
    var less = alt == D_TAIL_LESS
    var at = level if less else dsub(D64_ONE, level)
    if not less and alt != D_TAIL_GREATER:
        at = dmul(D64_HALF, at)
    var quantile = d_stdtrit(df, at)
    var low = D64_NEG_INF if less else quantile
    var high = D64_INF
    if alt != D_TAIL_GREATER:
        high = quantile if less else dsub(D64_ZERO, quantile)  # (0 less it: no -0 at the median, a NaN as it is)
    _put_d(f, p(q, 5) + 2 * t, dadd(dmul(low, error), estimate))
    _put_d(f, p(q, 5) + 2 * (p(q, 6) + t), dadd(dmul(high, error), estimate))


def fi_shares_unit(t: Int, f: FP, q: IP):
    """q = [P, n, DST, nb]; t = chunk of FI_CHUNK binary64 values. DST[t] = 1 where one of them is no number in [0, 1], and
    DST[nb + t] = 1 where one is 0 (else 0: float words a sum tree reads)."""
    var outside = Float32(0)
    var zero = Float32(0)
    for i in range(t * FI_CHUNK, min((t + 1) * FI_CHUNK, p(q, 1))):  # one chunk's values
        var v = _get_d(f, p(q, 0) + 2 * i)
        if not (dge(v, D64_ZERO) and dle(v, D64_ONE)):
            outside = Float32(1)
        if deq(v, D64_ZERO):
            zero = Float32(1)
    st(f, p(q, 2) + t, outside)
    st(f, p(q, 2) + p(q, 3) + t, zero)


def fi_counts_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DST, FLAGS, n, WHOLE]; t = cell. A contingency table's binary64 cell as a count, its fraction dropped (SciPy reads int64).
    FLAGS[t] = 1 where it is no count (past 2^53, a NaN; WHOLE 1: a fraction), FLAGS[n + t] = 1 where it is negative (float words);
    such a cell is written as 0, so that the stages behind this one stay short until the entry refuses the call."""
    var v = _get_d(f, p(q, 0) + 2 * t)
    var counted = dge(v, dneg(_MAX_COUNT)) and dle(v, _MAX_COUNT) and (p(q, 4) == 0 or deq(dfloor(v), v))
    var negative = counted and dle(v, dneg(D64_ONE))
    _put_d(f, p(q, 1) + 2 * t, dfloor(v) if counted and dge(v, D64_ZERO) else D64_ZERO)
    st(f, p(q, 2) + t, Float32(0) if counted else Float32(1))
    st(f, p(q, 2) + p(q, 3) + t, Float32(1) if negative else Float32(0))


def fi_whole_unit(t: Int, f: FP, q: IP):
    """q = [STAT, SRC, DST, SAID]; t = which. Binary64 value t at SRC as a 64-bit integer where the statistic is a number, else as it is,
    and (t 0) the int word SAID: 1 where they are integers. binomtest's k and n of one test (SciPy's int(k))."""
    var whole = not disnan(_get_d(f, p(q, 0)))
    var v = _get_d(f, p(q, 1) + 2 * t)
    if whole:
        st_put64(f, p(q, 2) + 2 * t, dto_int(v))
    else:
        _put_d(f, p(q, 2) + 2 * t, v)
    if t == 0:
        sti(f, p(q, 3), 1 if whole else 0)


def fi_phi_unit(t: Int, f: FP, q: IP):
    """q = [STAT, TOTAL, BY, DST, OWN]; t = 0. contingency.association from a table's chi-square (binary64) and total (float32):
    sqrt(phi^2 / by), phi^2 = STAT / TOTAL; by the binary64 word BY (Cramer's, Tschuprow's), or 1 + phi^2 (OWN 1: Pearson's)."""
    var phi2 = ddiv(_get_d(f, p(q, 0)), _wide(f, p(q, 1)))
    var by = dadd(D64_ONE, phi2) if p(q, 4) != 0 else _get_d(f, p(q, 2))
    _put_d(f, p(q, 3), dsqrt(ddiv(phi2, by)))


def fi_unless_unit(t: Int, f: FP, q: IP):
    """q = [COUNTS, k, DST, SRC0, SRC1, ..]; t = which. Binary64 answer t, from its own word SRCt: NaN where one of the k 64-bit counts
    (the missing values of each sample) is above 0."""
    var any = False
    for j in range(p(q, 1)):  # the samples
        any = any or ldi(f, p(q, 0) + 2 * j) != 0 or ldi(f, p(q, 0) + 2 * j + 1) != 0
    _put_d(f, p(q, 2) + 2 * t, D64_NAN if any else _get_d(f, p(q, 3 + t)))


def fi_nan_unit(t: Int, f: FP, q: IP):
    """q = [DST]; t = value. A binary64 answer that is NaN by definition."""
    _put_d(f, p(q, 0) + 2 * t, D64_NAN)


def fi_gate_unit(t: Int, f: FP, q: IP):
    """q = [VALUES, FLAG]; t = value. NaN in place of binary64 value t where the float word FLAG is not 0 (a sample that holds a NaN)."""
    if raw(f, p(q, 1)) != Float32(0):
        _put_d(f, p(q, 0) + 2 * t, D64_NAN)


def fi_take_unit(t: Int, f: FP, q: IP):
    """q = [SRC, STRIDE, DST, COUNTS, OMIT]; t = line. The binary64 word at SRC + STRIDE t; with COUNTS (-1: none), line t's two 64-bit
    counts at COUNTS + STRIDE t, NaN for a line of no value, or of a NaN unless OMIT."""
    var at = p(q, 1) * t
    var v = _get_d(f, p(q, 0) + at)
    if p(q, 3) != -1:
        var counts = p(q, 3) + at
        var some = ldi(f, counts) != 0 or ldi(f, counts + 1) != 0
        var nans = ldi(f, counts + 2) != 0 or ldi(f, counts + 3) != 0
        if not some or (nans and p(q, 4) == 0):
            v = D64_NAN
    _put_d(f, p(q, 2) + 2 * t, v)


def fi_middle_unit(t: Int, f: FP, q: IP):
    """q = [ROOTS, STRIDE, DST]; t = 0, 1. An interval's ends, the lower first, from its two crossings, the upper first: the middle of
    each one's two binary64 words."""
    var root = p(q, 0) + p(q, 1) * (1 - t)
    _put_d(f, p(q, 2) + 2 * t, dmul(D64_HALF, dadd(_get_d(f, root), _get_d(f, root + 2))))


def fi_bayes_unit(t: Int, f: FP, q: IP):
    """q = [CENTRE, SQUARE, n, ALPHA, DST]; t = 0. scipy.stats.bayes_mvs from a sample's mean and its sum of the squares about it: the
    posterior mean and the two ends of the mean, of the variance and of the standard deviation, nine binary64 words
    (x_prep/stats_transforms_entry.mojo `_bayes_mvs` names the laws)."""
    var centre = _get_d(f, p(q, 0))
    var square = _get_d(f, p(q, 1))
    var n = p(q, 2)
    var df = dfrom_int(n - 1)
    var shape = dmul(D64_HALF, df)
    var half = dmul(D64_HALF, square)  # n C / 2
    var tail = dmul(D64_HALF, dsub(D64_ONE, _get_d(f, p(q, 3))))
    var wide = dmul(dneg(d_stdtrit(df, tail)), dsqrt(ddiv(square, dmul(dfrom_int(n), df))))
    var low = ddiv(half, d_gammainccinv(shape, tail))
    var high = ddiv(half, d_gammaincinv(shape, tail))
    var spread_mean = ddiv(half, dsub(shape, D64_ONE)) if n > 3 else D64_INF
    var root_mean = D64_INF
    if n > 2:
        # Gamma(shape - 1/2) / Gamma(shape) without the two large logarithms of a long sample
        root_mean = dmul(dexp(dneg(d_log_gamma_ratio(dsub(shape, D64_HALF), D64_HALF))), dsqrt(half))
    if disnan(square):
        spread_mean = D64_NAN
        root_mean = D64_NAN
    var dst = p(q, 4)
    _put_d(f, dst, centre if n > 2 or disnan(centre) else D64_INF)
    _put_d(f, dst + 2, dsub(centre, wide))
    _put_d(f, dst + 4, dadd(centre, wide))
    _put_d(f, dst + 6, spread_mean)
    _put_d(f, dst + 8, low)
    _put_d(f, dst + 10, high)
    _put_d(f, dst + 12, root_mean)
    _put_d(f, dst + 14, dsqrt(low))
    _put_d(f, dst + 16, dsqrt(high))


def fi_mvs_unit(t: Int, f: FP, q: IP):
    """q = [CENTRE, SQUARE, n, DST]; t = 0. scipy.stats.mvsdist's three laws from the same two sums: stats.t's (df, loc, scale), stats.invgamma's
    (a, loc, scale), stats.gengamma's (a, c, loc, scale), ten binary64 words."""
    var square = _get_d(f, p(q, 1))
    var n = p(q, 2)
    var df = dfrom_int(n - 1)
    var shape = dmul(D64_HALF, df)
    var half = dmul(D64_HALF, square)
    var dst = p(q, 3)
    _put_d(f, dst, df)
    _put_d(f, dst + 2, _get_d(f, p(q, 0)))
    _put_d(f, dst + 4, dsqrt(ddiv(square, dmul(dfrom_int(n), df))))
    _put_d(f, dst + 6, shape)
    _put_d(f, dst + 8, D64_ZERO)
    _put_d(f, dst + 10, half)
    _put_d(f, dst + 12, shape)
    _put_d(f, dst + 14, dneg(D64_TWO))
    _put_d(f, dst + 16, D64_ZERO)
    _put_d(f, dst + 18, dsqrt(half))


def fi_risk_unit(t: Int, f: FP, q: IP):
    """q = [COUNTS, Z, DST]; t = 0. Katz' interval of a relative risk from its four counts (a of m, b of n; binary64, a fraction dropped):
    the ratio times e to minus and plus z sqrt(1 / a - 1 / m + 1 / b - 1 / n)."""
    var a = dfloor(_get_d(f, p(q, 0)))
    var m = dfloor(_get_d(f, p(q, 0) + 2))
    var b = dfloor(_get_d(f, p(q, 0) + 4))
    var n = dfloor(_get_d(f, p(q, 0) + 6))
    var none_a = deq(a, D64_ZERO)
    var none_b = deq(b, D64_ZERO)
    var low = D64_NAN if none_b else D64_ZERO
    var high = D64_NAN if none_a else D64_INF
    if not none_a and not none_b:
        var ratio = ddiv(ddiv(a, m), ddiv(b, n))
        var square = dsub(dadd(dsub(ddiv(D64_ONE, a), ddiv(D64_ONE, m)), ddiv(D64_ONE, b)), ddiv(D64_ONE, n))
        var delta = dmul(_get_d(f, p(q, 1)), dsqrt(square))
        low = dmul(ratio, dexp(dneg(delta)))
        high = dmul(ratio, dexp(delta))
    _put_d(f, p(q, 2), low)
    _put_d(f, p(q, 2) + 2, high)


@always_inline
def _above(x: D64) -> Bool:
    return dgt(x, D64_ZERO)


@always_inline
def _odds_solved(a: D64, b: D64, c: D64, d: D64, kind: Int, alt: Int, t: Int) -> Bool:
    """Whether answer t of a 2 x 2 table's odds ratio is a solution of Fisher's noncentral law: the estimate (KIND 0) strictly inside the
    support of table[0, 0], an interval's lower end (KIND 1, t 0) or upper end (t 1) where the side asks for one and it is not 0 or inf."""
    if not (_above(dadd(a, b)) and _above(dadd(a, c)) and _above(dadd(c, d)) and _above(dadd(b, d))):
        return False  # (an empty row or column)
    if kind == 0:
        # a above max(0, a - d) and below min(a + b, a + c)
        return _above(a) and _above(d) and _above(b) and _above(c)
    if t == 0:
        return alt != D_TAIL_LESS and _above(a) and _above(d)
    return alt != D_TAIL_GREATER and _above(b) and _above(c)


def fi_odds_goal_unit(t: Int, f: FP, q: IP):
    """q = [CELLS, KIND, PAR, DST, ALT]; t = answer. The six words x_prep/stats_transforms.mojo SY_ODDS solves for answer t of a table's
    odds ratio (its counts binary64 at CELLS; PAR the interval's share); a small table's where t is no solution."""
    var a = _get_d(f, p(q, 0))
    var b = _get_d(f, p(q, 0) + 2)
    var c = _get_d(f, p(q, 0) + 4)
    var d = _get_d(f, p(q, 0) + 6)
    var kind = p(q, 1)
    var which = D64_ZERO
    var value = D64_ONE
    var count = D64_ZERO
    var total = dadd(D64_TWO, D64_TWO)
    var row = D64_TWO
    var column = D64_TWO
    if _odds_solved(a, b, c, d, kind, p(q, 4), t):
        total = dadd(dadd(a, b), dadd(c, d))
        row = dadd(a, b)
        column = dadd(a, c)
        if kind == 0:
            value = a
        else:
            value = _get_d(f, p(q, 2))
            which = D64_ONE if t == 0 else D64_TWO
            count = dsub(a, D64_ONE) if t == 0 else a
    var dst = p(q, 3) + 12 * t
    _put_d(f, dst, which)
    _put_d(f, dst + 2, value)
    _put_d(f, dst + 4, count)
    _put_d(f, dst + 6, total)
    _put_d(f, dst + 8, row)
    _put_d(f, dst + 10, column)


def fi_odds_unit(t: Int, f: FP, q: IP):
    """q = [CELLS, KIND, PAR, SOLVED, DST, ALT, SAMPLE]; t = answer. contingency.odds_ratio's statistic (KIND 0), or its interval's lower (t
    0) and upper end (KIND 1): the solution at SOLVED + 2 t, or what stands in its place; SAMPLE 1: of the sample's own ratio a d /
    (b c), and the normal interval of its logarithm (PAR's second word the quantile)."""
    var a = _get_d(f, p(q, 0))
    var b = _get_d(f, p(q, 0) + 2)
    var c = _get_d(f, p(q, 0) + 4)
    var d = _get_d(f, p(q, 0) + 6)
    var kind = p(q, 1)
    var alt = p(q, 5)
    var filled = _above(dadd(a, b)) and _above(dadd(a, c)) and _above(dadd(c, d)) and _above(dadd(b, d))
    var ratio = D64_INF if _above(a) and _above(d) else D64_NAN
    if _above(b) and _above(c):
        ratio = ddiv(dmul(a, d), dmul(b, c))
    var v: D64
    if kind == 0:
        v = D64_NAN
        if filled:
            if p(q, 6) != 0:
                v = ratio
            elif _odds_solved(a, b, c, d, 0, alt, t):
                v = _get_d(f, p(q, 3) + 2 * t)
            else:
                # at the support's lower end 0, else at its upper end
                v = D64_INF if _above(a) and _above(d) else D64_ZERO
    else:
        v = D64_ZERO if t == 0 else D64_INF
        if filled and p(q, 6) != 0:
            if (t == 0 and alt != D_TAIL_LESS) or (t == 1 and alt != D_TAIL_GREATER):
                var square = dadd(dadd(dadd(ddiv(D64_ONE, a), ddiv(D64_ONE, b)), ddiv(D64_ONE, c)), ddiv(D64_ONE, d))
                var reach = dmul(_get_d(f, p(q, 2) + 2), dsqrt(square))
                v = dexp(dsub(dlog(ratio), reach) if t == 0 else dadd(dlog(ratio), reach))
        elif filled and _odds_solved(a, b, c, d, 1, alt, t):
            v = _get_d(f, p(q, 3) + 2 * t)
    _put_d(f, p(q, 4) + 2 * t, v)


def fi_else_unit(t: Int, f: FP, q: IP):
    """q = [SRC, LOST, VALUE, DST]; t = value. Binary64 word t of SRC where word t of LOST is 0, else the one word VALUE."""
    _put_d(f, p(q, 3) + 2 * t, _get_d(f, p(q, 0) + 2 * t if deq(_get_d(f, p(q, 1) + 2 * t), D64_ZERO) else p(q, 2)))


def fi_within_unit(t: Int, f: FP, q: IP):
    """q = [SRC, ENDS, DST, FLAGS]; t = value. Binary64 value t of SRC where it is a number in [low, high], the two words ENDS, else low,
    and the float word FLAGS[t]: 1 where it is not (the entry then refuses the call)."""
    var v = _get_d(f, p(q, 0) + 2 * t)
    var low = _get_d(f, p(q, 1))
    var inside = dge(v, low) and dle(v, _get_d(f, p(q, 1) + 2))
    _put_d(f, p(q, 2) + 2 * t, v if inside else low)
    st(f, p(q, 3) + t, Float32(0) if inside else Float32(1))


def fi_bandwidth_unit(t: Int, f: FP, q: IP):
    """q = [NEFF, d, METHOD, DST, FLAG]; t = 0. gaussian_kde's bandwidth factor by its rule (x_prep/stats_kde.mojo `kd_bandwidth`) for the
    binary64 number of points at NEFF; the float word FLAG is 1 where that is not above 0."""
    var neff = _get_d(f, p(q, 0))
    _put_d(f, p(q, 3), kd_bandwidth(neff, p(q, 1), p(q, 2)))
    st(f, p(q, 4), Float32(0) if dgt(neff, D64_ZERO) else Float32(1))


def fi_ordered_unit(t: Int, f: FP, q: IP):
    """q = [LOW, LSTEP, HIGH, HSTEP, FLAGS]; t = pair. The float word FLAGS[t]: 0 where binary64 word LSTEP t of LOW is below word HSTEP t
    of HIGH (a step of 0: one number for every pair), else 1."""
    var low = _get_d(f, p(q, 0) + 2 * p(q, 1) * t)
    var high = _get_d(f, p(q, 2) + 2 * p(q, 3) * t)
    st(f, p(q, 4) + t, Float32(0) if dlt(low, high) else Float32(1))


def fi_over_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, DST]; t = value. Binary64 value t over the whole number n."""
    _put_d(f, p(q, 2) + 2 * t, ddiv(_get_d(f, p(q, 0) + 2 * t), dfrom_int(p(q, 1))))


def fi_margins_unit(t: Int, f: FP, q: IP):
    """q = [CELLS, r, c, ROWS, COLS]; t = margin: the sum of row t of an r x c table of binary64 counts, or (from r on) of column t - r:
    exact, first cell to last."""
    var r = p(q, 1)
    var c = p(q, 2)
    var row = t < r
    var at = p(q, 0) + 2 * (t * c if row else t - r)
    var total = D64_ZERO
    for k in range(c if row else r):  # small-loop(the table's cells in one row or column)
        total = dadd(total, _get_d(f, at + 2 * (k if row else k * c)))
    _put_d(f, p(q, 3) + 2 * t if row else p(q, 4) + 2 * (t - r), total)


def fi_drawn_unit(t: Int, f: FP, q: IP):
    """q = [SEEN, COUNT, B, DST]; t = 0. fisher_exact of a table compared with B drawn ones: its probability, e to its log mass at SEEN,
    and the p-value (COUNT + 1) / (B + 1), COUNT the 64-bit number of drawn tables that are at most as probable."""
    var mass = dexp(_get_d(f, p(q, 0)))
    _put_d(f, p(q, 3) + 2, ddiv(dfrom_int(st_get64(f, p(q, 1)) + 1), dfrom_int(p(q, 2) + 1)))
    _put_d(f, p(q, 3), mass if dlt(mass, D64_ONE) else D64_ONE)


def fi_any_unit(t: Int, f: FP, q: IP):
    """q = [ONE, OTHER, FLAG]; t = 0. The float word FLAG (`fi_gate_unit` reads it): 1 where one of the two 64-bit counts is not 0."""
    var some = ldi(f, p(q, 0)) != 0 or ldi(f, p(q, 0) + 1) != 0 or ldi(f, p(q, 1)) != 0 or ldi(f, p(q, 1) + 1) != 0
    st(f, p(q, 2), Float32(1) if some else Float32(0))


@always_inline
def run_fi_unit[OP: Int](t: Int, f: FP, q: IP):
    """The unit of word FI_BASE + OP."""
    comptime assert FI_N == FI_WORDS, "x_prep: set FI_WORDS of core/prep_stage_words.mojo to x_prep/stats_finish.mojo FI_N"
    comptime if OP == FI_RANK:
        fi_rank_unit(t, f, q)
    elif OP == FI_T:
        fi_t_unit(t, f, q)
    elif OP == FI_T_INTERVAL:
        fi_t_interval_unit(t, f, q)
    elif OP == FI_SHARES:
        fi_shares_unit(t, f, q)
    elif OP == FI_COUNTS:
        fi_counts_unit(t, f, q)
    elif OP == FI_WHOLE:
        fi_whole_unit(t, f, q)
    elif OP == FI_PHI:
        fi_phi_unit(t, f, q)
    elif OP == FI_UNLESS:
        fi_unless_unit(t, f, q)
    elif OP == FI_NAN:
        fi_nan_unit(t, f, q)
    elif OP == FI_GATE:
        fi_gate_unit(t, f, q)
    elif OP == FI_TAKE:
        fi_take_unit(t, f, q)
    elif OP == FI_MIDDLE:
        fi_middle_unit(t, f, q)
    elif OP == FI_BAYES:
        fi_bayes_unit(t, f, q)
    elif OP == FI_MVS:
        fi_mvs_unit(t, f, q)
    elif OP == FI_RISK:
        fi_risk_unit(t, f, q)
    elif OP == FI_ODDS_GOAL:
        fi_odds_goal_unit(t, f, q)
    elif OP == FI_ODDS:
        fi_odds_unit(t, f, q)
    elif OP == FI_ELSE:
        fi_else_unit(t, f, q)
    elif OP == FI_WITHIN:
        fi_within_unit(t, f, q)
    elif OP == FI_BANDWIDTH:
        fi_bandwidth_unit(t, f, q)
    elif OP == FI_ORDERED:
        fi_ordered_unit(t, f, q)
    elif OP == FI_OVER:
        fi_over_unit(t, f, q)
    elif OP == FI_ANY:
        fi_any_unit(t, f, q)
    elif OP == FI_MARGINS:
        fi_margins_unit(t, f, q)
    elif OP == FI_DRAWN:
        fi_drawn_unit(t, f, q)
