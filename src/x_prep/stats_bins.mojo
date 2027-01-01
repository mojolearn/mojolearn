# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE BINNED AND EMPIRICAL STATISTICS (lane w765b, 2026-12-23): scipy.stats `scoreatpercentile`, `cumfreq`,
`relfreq`, `ecdf` (its functions' values and confidence intervals), `binned_statistic`, `binned_statistic_2d` and
`binned_statistic_dd`, in the prep lane's program model (x_prep/common.mojo). x_prep/stats_bins_entry.mojo stages them. Their
op words are further rows of the summary statistics' kind of the stage table (x_prep/stats_summary.mojo,
x_prep/stage_split.mojo): no kind is added.

ONE BODY EACH (what the entry stages, and never copies): the sort, plain and within groups (THE RANK of
x_prep/sc_prep.mojo), the different values of a sample (x_prep/stats_ranks.mojo SR_HEAD, crosstab's).

THE CELLS. A cell of a binned statistic is a mixed-radix number over its dimensions, each with one bin more at both ends for
what lies outside (SciPy's binnumber). The values are sorted within their cells, so a cell is a run of the sorted values: its
median, least and greatest are read, its count is its ends'. Its sum is taken over the run's places before the first whole
block of SU_BLOCK, the blocks' own sums, then the places after the last: a run of any length costs one unit at most two blocks
of values, in one fixed order.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, ld, raw, ldi, sti, is_nan, canonical_nan
from x_prep.stats_measures import _dk, _get_d, _put_d, st_get64, st_put64
from x_prep.stats_summary import SU_BLOCK
from core.prep_stage_words import SB_BASE
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    disnan, dlt, dle, dgt, deq, dneg, dabs, dfrom_int, dfrom_f32, dfloor, dto_f32, dto_int, dmin, dmax,
)

comptime SB_LIMIT = SB_BASE + 0
comptime SB_SCORE = SB_BASE + 1
comptime SB_EDGES = SB_BASE + 2
comptime SB_FREQ = SB_BASE + 3
comptime SB_FREQ_FIN = SB_BASE + 4
comptime SB_ECDF = SB_BASE + 5
comptime SB_EVALUATE = SB_BASE + 6
comptime SB_HAZARD = SB_BASE + 7
comptime SB_REACH = SB_BASE + 8
comptime SB_DIGIT = SB_BASE + 9
comptime SB_CODE = SB_BASE + 10
comptime SB_RUN_SUM = SB_BASE + 11
comptime SB_CELL_SUM = SB_BASE + 12
comptime SB_RUN_SQUARE = SB_BASE + 13
#: a row a statistic: SB_CELL + SBS_*
comptime SB_CELL = SB_BASE + 14
comptime SBS_MEAN = 0
comptime SBS_STD = 1
comptime SBS_MEDIAN = 2
comptime SBS_COUNT = 3
comptime SBS_SUM = 4
comptime SBS_MIN = 5
comptime SBS_MAX = 6
comptime SBS_N = 7
comptime SB_STEP = SB_CELL + SBS_N
comptime SB_COPY = SB_STEP + 1
comptime SB_WIDTH = SB_STEP + 2
comptime SB_ROUND = SB_STEP + 3
comptime SB_N = 18 + SBS_N


# THE EDGES ARE COMPARED AT THE VALUES' PRECISION. The values are float32, as the core cast them; an edge, a limit or an
# argument is a float64 word. 0.3 given both as a value and as an edge must be one number, so the float64 side is rounded to
# float32 where the two meet (SciPy makes its edges in the sample's type); the edges returned are the ones given.
@always_inline
def _as_value(x: D64) -> D64:
    """x at the precision of the values, a binary64 word (a NaN stays one)."""
    return D64_NAN if disnan(x) else dfrom_f32(dto_f32(x))


# ---------------------------------------------------------------- scoreatpercentile


def sb_limit_unit(t: Int, f: FP, q: IP):
    """q = [X, PAR, OUT]; t = value. The value where PAR[0] <= x <= PAR[1], else NaN: left out of the sort."""
    var v = raw(f, p(q, 0) + t)
    var keep = False
    if not is_nan(v):
        var x = dfrom_f32(v)
        keep = dle(_as_value(_get_d(f, p(q, 1))), x) and dle(x, _as_value(_get_d(f, p(q, 1) + 2)))
    f.unsafe_store(p(q, 2) + t, v if keep else canonical_nan())


def sb_score_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, d, PER, METHOD, LIMITED, OUT]; t = j d + c. The score at percentile PER[j] of line c: at place
    per / 100 (n - 1) of its sorted values (n those within the limits when LIMITED), between two places by METHOD 0
    'fraction' their mixture, 1 'lower', 2 'higher'. A NaN stands after every value."""
    var d = p(q, 3)
    var j = t // d
    var c = t - j * d
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var n = m if p(q, 6) != 0 else p(q, 1)
    var at = p(q, 0) + c * p(q, 1)
    var r = D64_NAN
    if n > 0:
        var place = dmul(ddiv(_get_d(f, p(q, 4) + 2 * j), dfrom_int(100)), dfrom_int(n - 1))
        var below = dfloor(place)
        var i = dto_int(below)
        var part = dsub(place, below)
        var whole = deq(part, D64_ZERO)
        if not whole and p(q, 5) != 0:
            i += 1 if p(q, 5) == 2 else 0
            whole = True
        if whole:
            if i < m:
                r = dfrom_f32(ld(f, at + i))
        elif i + 1 < m:
            r = dadd(dmul(dfrom_f32(ld(f, at + i)), dsub(D64_ONE, part)), dmul(dfrom_f32(ld(f, at + i + 1)), part))
    _put_d(f, p(q, 7) + 2 * t, r)


# ---------------------------------------------------------------- the edges of the bins


@always_inline
def _finite_end(f: FP, at: Int, m: Int, last: Bool) -> D64:
    """The least (`last`: greatest) finite one of m sorted values, NaN for none."""
    var lo = -1
    var hi = m
    while hi - lo > 1:  # small-loop(a binary search past the infinite values of one end)
        var mid = (lo + hi) // 2
        var x = dfrom_f32(ld(f, at + mid))
        if (not deq(x, D64_INF)) if last else deq(x, D64_NEG_INF):
            lo = mid
        else:
            hi = mid
    var i = lo if last else hi
    if i < 0 or i >= m:
        return D64_NAN
    var x = dfrom_f32(ld(f, at + i))
    return D64_NAN if deq(dabs(x), D64_INF) else x


def sb_edges_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, START, PAR, GIVEN, bins, WIDER, OUT]; t = edge of the bins + 1. Evenly spaced edges from the least to the
    greatest finite value, or between the two of PAR (GIVEN). WIDER (the frequencies'): the range is half a step of bins - 1
    wider at both ends (one bin has no such step: its range is the values'); else (the binned statistics') a range of no width
    is one of width 1 about it."""
    var bins = p(q, 4)
    var low = _get_d(f, p(q, 2))
    var high = _get_d(f, p(q, 2) + 2)
    if p(q, 3) == 0:
        var m = ldi(f, p(q, 1) + 1)
        low = _finite_end(f, p(q, 0), m, False)
        high = _finite_end(f, p(q, 0), m, True)
        if p(q, 5) != 0 and bins > 1:
            var s = ddiv(dsub(high, low), dmul(D64_TWO, dfrom_int(bins - 1)))
            low = dsub(low, s)
            high = dadd(high, s)
    if p(q, 5) == 0 and deq(low, high):
        low = dsub(low, D64_HALF)
        high = dadd(high, D64_HALF)
    var r = high
    if t < bins:
        r = dadd(low, dmul(dfrom_int(t), ddiv(dsub(high, low), dfrom_int(bins))))
    _put_d(f, p(q, 6) + 2 * t, r)


@always_inline
def _edges_upto(f: FP, at: Int, count: Int, x: D64) -> Int:
    """How many of the `count` ascending edges are at most x, all of them words at the values' precision (`sb_copy_unit` rounds the edges,
    once a call)."""
    var lo = -1
    var hi = count
    while hi - lo > 1:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        if dle(_get_d(f, at + 2 * mid), x):
            lo = mid
        else:
            hi = mid
    return hi


@always_inline
def _values_below(f: FP, at: Int, m: Int, x: D64, upto: Bool) -> Int:
    """How many of m sorted float32 values are below x, or (`upto`) at most x."""
    var lo = -1
    var hi = m
    while hi - lo > 1:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        var v = dfrom_f32(ld(f, at + mid))
        if dlt(v, x) or (upto and deq(v, x)):
            lo = mid
        else:
            hi = mid
    return hi


# ---------------------------------------------------------------- cumfreq, relfreq


def sb_freq_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, START, EDGES, bins, BEFORE, HIST, INSIDE]; t = bin. The values from edge t up to and without the next (the
    last bin with its upper edge): their number, or (BEFORE >= 0: the weight before each sorted place) their weight; and how
    many they are, an integer."""
    var m = ldi(f, p(q, 1) + 1)
    var low = _as_value(_get_d(f, p(q, 2) + 2 * t))
    var high = _as_value(_get_d(f, p(q, 2) + 2 * t + 2))
    var a =_values_below(f, p(q, 0), m, low, False)
    var b = _values_below(f, p(q, 0), m, high, t == p(q, 3) - 1)
    var r = dfrom_int(b - a)
    if p(q, 4) >= 0:
        r = dsub(_get_d(f, p(q, 4) + 2 * b), _get_d(f, p(q, 4) + 2 * a))
    _put_d(f, p(q, 5) + 2 * t, r)
    st_put64(f, p(q, 6) + 2 * t, b - a)


def sb_freq_fin_unit(t: Int, f: FP, q: IP):
    """q = [HIST, INSIDE, EDGES, bins, RELATIVE, TOTAL, n, OUT, LOWER, SIZE, EXTRA]; t = 0. The frequencies summed from the
    left, or (RELATIVE) each over the total (TOTAL, a binary64 word); the lower limit, a bin's width, and how many of the n
    values are in no bin."""
    var s = D64_ZERO
    var inside = 0
    var total = _get_d(f, p(q, 5))
    for b in range(p(q, 3)):  # the bins
        var h = _get_d(f, p(q, 0) + 2 * b)
        s = dadd(s, h)
        inside += st_get64(f, p(q, 1) + 2 * b)
        _put_d(f, p(q, 7) + 2 * b, ddiv(h, total) if p(q, 4) != 0 else s)
    var low = _get_d(f, p(q, 2))
    _put_d(f, p(q, 8), low)
    _put_d(f, p(q, 9), dsub(_get_d(f, p(q, 2) + 2), low))
    st_put64(f, p(q, 10), p(q, 6) - inside)


# ---------------------------------------------------------------- ecdf


def sb_ecdf_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, HEAD, BEFORE, n, VALUE, CDF, SF, RISK, EVENTS]; t = place of the n sorted values. At the first place of a
    value (HEAD), the value's words at its number (BEFORE, the int scan of HEAD): the value, the share of the sample up to it
    and above it, how many are not below it and how many equal it."""
    if ldi(f, p(q, 1) + t) == 0:
        return
    var n = p(q, 3)
    var u = 2 * ldi(f, p(q, 2) + t)
    var v = dfrom_f32(ld(f, p(q, 0) + t))
    var end = _values_below(f, p(q, 0), n, v, True)
    var cdf = ddiv(dfrom_int(end), dfrom_int(n))
    _put_d(f, p(q, 4) + u, v)
    _put_d(f, p(q, 5) + u, cdf)
    _put_d(f, p(q, 6) + u, dsub(D64_ONE, cdf))
    _put_d(f, p(q, 7) + u, dfrom_int(n - t))
    _put_d(f, p(q, 8) + u, dfrom_int(end - t))


def sb_evaluate_unit(t: Int, f: FP, q: IP):
    """q = [QUANTILES, count, VALUES, FIRST, X, OUT]; t = argument (QUANTILES at the values' precision). A step function at x: its value at the last quantile not
    above x, FIRST (0 or 1) below them all (binary64 words throughout; NaN for NaN)."""
    var x = _get_d(f, p(q, 4) + 2 * t)
    var r = D64_NAN
    if not disnan(x):
        var i = _edges_upto(f, p(q, 0), p(q, 1), _as_value(x))
        r = dfrom_int(p(q, 3)) if i == 0 else _get_d(f, p(q, 2) + 2 * (i - 1))
    _put_d(f, p(q, 5) + 2 * t, r)


def sb_hazard_unit(t: Int, f: FP, q: IP):
    """q = [RISK, EVENTS, OUT]; t = quantile. Greenwood's term d / (n (n - d))."""
    var n = _get_d(f, p(q, 0) + 2 * t)
    var d = _get_d(f, p(q, 1) + 2 * t)
    _put_d(f, p(q, 2) + 2 * t, ddiv(d, dmul(n, dsub(n, d))))


def sb_reach_unit(t: Int, f: FP, q: IP):
    """q = [VALUES, SF, HAZARD, BEFORE, Z, LOGLOG, CDF, LOW, HIGH]; t = quantile. The bounds of the distribution (CDF) or
    survival function at the quantile: Greenwood's variance, the sum of its terms up to it (BEFORE + HAZARD), on the function
    itself or on log(-log) of the survival function, held to [0, 1]."""
    var total = dadd(_get_d(f, p(q, 3) + 2 * t), _get_d(f, p(q, 2) + 2 * t))
    var sf = _get_d(f, p(q, 1) + 2 * t)
    var z = _get_d(f, p(q, 4))
    var low: D64
    var high: D64
    if p(q, 5) == 0:
        var reach = dmul(z, dsqrt(dmul(dmul(sf, sf), total)))
        var y = _get_d(f, p(q, 0) + 2 * t)
        low = dsub(y, reach)
        high = dadd(y, reach)
    else:
        var l = dlog(sf) if dgt(sf, D64_ZERO) else D64_NEG_INF
        var reach = dmul(z, dsqrt(dmul(ddiv(D64_ONE, dmul(l, l)), total)))
        var at = D64_INF if deq(l, D64_NEG_INF) else dlog(dneg(l))
        low = dexp(dneg(dexp(dadd(at, reach))))
        high = dexp(dneg(dexp(dsub(at, reach))))
        if p(q, 6) != 0:
            var held = low
            low = dsub(D64_ONE, high)
            high = dsub(D64_ONE, held)
    _put_d(f, p(q, 7) + 2 * t, low if disnan(low) else dmin(dmax(low, D64_ZERO), D64_ONE))
    _put_d(f, p(q, 8) + 2 * t, high if disnan(high) else dmin(dmax(high, D64_ZERO), D64_ONE))


# ---------------------------------------------------------------- binned_statistic


def sb_step_unit(t: Int, f: FP, q: IP):
    """q = [EDGES, OUT]; t = bin. A float32 flag: the bin's upper edge is not above its lower one."""
    var up = dgt(_get_d(f, p(q, 0) + 2 * t + 2), _get_d(f, p(q, 0) + 2 * t))
    f.unsafe_store(p(q, 1) + t, Float32(0.0) if up else Float32(1.0))


def sb_copy_unit(t: Int, f: FP, q: IP):
    """q = [SRC, OUT, ROUNDED]; t = word. A binary64 word, as it is or (ROUNDED) at the values' precision."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    _put_d(f, p(q, 1) + 2 * t, _as_value(x) if p(q, 2) != 0 else x)


@always_inline
def _rint(x: D64) -> D64:
    """The nearest whole number, a half to the even one."""
    var below = dfloor(x)
    var rest = dsub(x, below)
    if dlt(rest, D64_HALF):
        return below
    var up = dadd(below, D64_ONE)
    if dgt(rest, D64_HALF):
        return up
    return below if deq(dmul(D64_TWO, dfloor(dmul(D64_HALF, below))), below) else up


def sb_width_unit(t: Int, f: FP, q: IP):
    """q = [EDGES, bins, OUT]; t = block of the bins. The least width of the block's bins."""
    var least = D64_INF
    for e in range(t * SU_BLOCK, min(p(q, 1), (t + 1) * SU_BLOCK)):  # one block's bins
        least = dmin(least, dsub(_get_d(f, p(q, 0) + 2 * e + 2), _get_d(f, p(q, 0) + 2 * e)))
    _put_d(f, p(q, 2) + 2 * t, least)


def sb_round_unit(t: Int, f: FP, q: IP):
    """q = [WIDTHS, nb, OUT]; t = 0. SciPy's precision of the edges, 10^(int(-log10(the least width)) + 6)."""
    var least = D64_INF
    for b in range(p(q, 1)):  # the blocks
        least = dmin(least, _get_d(f, p(q, 0) + 2 * b))
    var power = dfrom_int(1000000)
    var ten = dfrom_int(10)
    if dgt(least, D64_ZERO) and dlt(least, D64_INF):
        # (int() cuts toward 0: a width above 1 lowers the precision by its whole decades)
        while dle(dmul(least, ten), D64_ONE) and dlt(power, _dk[1e300]()):  # small-loop(the decades of the width)
            least = dmul(least, ten)
            power = dmul(power, ten)
        while not dlt(least, ten) and dgt(power, _dk[1e-300]()):  # small-loop(the decades of the width)
            least = ddiv(least, ten)
            power = ddiv(power, ten)
    _put_d(f, p(q, 2), power)


def sb_digit_unit(t: Int, f: FP, q: IP):
    """q = [X, EDGES, count, ROUND, OUT]; t = point (EDGES at the values' precision). The bin of the point in one dimension: 0 below the first edge, the edges
    up to it otherwise; a point on the last edge, or that rounds to it at the edges' own precision (ROUND, a power of ten),
    belongs to the last bin (SciPy's rule)."""
    var count = p(q, 2)
    var x = dfrom_f32(ld(f, p(q, 0) + t))
    var i = _edges_upto(f, p(q, 1), count, x)
    if i == count:
        var last = _get_d(f, p(q, 1) + 2 * (count - 1))
        var power = _get_d(f, p(q, 3))
        if deq(x, last) or deq(_rint(dmul(x, power)), _rint(dmul(last, power))):
            i -= 1
    st_put64(f, p(q, 4) + 2 * t, i)


def sb_code_unit(t: Int, f: FP, q: IP):
    """q = [DIGITS, D, N, WIDTHS, NUMBER, GROUP, CODE, sets]; t = point. The point's cell from its bins (DIGITS: D lines of N
    integers; WIDTHS the bins of each dimension with the two outer ones): an integer, a whole float32, and an int word for each
    of the `sets` of values."""
    var n = p(q, 2)
    var code = 0
    for k in range(p(q, 1)):  # small-loop(the dimensions)
        code = code * ldi(f, p(q, 3) + k) + st_get64(f, p(q, 0) + 2 * (k * n + t))
    st_put64(f, p(q, 4) + 2 * t, code)
    f.unsafe_store(p(q, 6) + t, Float32(code))
    for s in range(p(q, 7)):  # small-loop(the sets of values)
        sti(f, p(q, 5) + s * n + t, code)


def sb_run_sum_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, N, START, cells, nb, OUT]; t = v nb + b. The sum of block b of set v's values, sorted within their cells
    (START: cells + 1 int words a set)."""
    var nb = p(q, 4)
    var v = t // nb
    var b = t - v * nb
    var at = p(q, 0) + v * p(q, 1)
    var held = ldi(f, p(q, 2) + v * (p(q, 3) + 1) + p(q, 3))
    var s = D64_ZERO
    for i in range(b * SU_BLOCK, min(held, (b + 1) * SU_BLOCK)):  # one block's values
        s = dadd(s, dfrom_f32(ld(f, at + i)))
    _put_d(f, p(q, 5) + 2 * t, s)


@always_inline
def _run_total[SQUARED: Bool](f: FP, at: Int, lo: Int, hi: Int, blocks: Int, mean: D64) -> D64:
    """The sum over the places [lo, hi) of the values at `at` (SQUARED: of their squared distances from `mean`): the places
    before the first whole block, the whole blocks' own sums (`blocks`), the places after them."""
    var first = (lo + SU_BLOCK - 1) // SU_BLOCK
    var last = hi // SU_BLOCK
    var s = D64_ZERO
    var stop = min(hi, first * SU_BLOCK) if first < last else hi
    for i in range(lo, stop):  # the places before the first whole block, or all of a short run
        var x = dfrom_f32(ld(f, at + i))
        comptime if SQUARED:
            x = dsub(x, mean)
            x = dmul(x, x)
        s = dadd(s, x)
    if first < last:
        for b in range(first, last):  # the whole blocks
            s = dadd(s, _get_d(f, blocks + 2 * b))
        for i in range(last * SU_BLOCK, hi):  # the places after them
            var x = dfrom_f32(ld(f, at + i))
            comptime if SQUARED:
                x = dsub(x, mean)
                x = dmul(x, x)
            s = dadd(s, x)
    return s


def sb_cell_sum_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, N, START, cells, nb, BLOCKS, OUT]; t = v cells + c. The sum of cell c's values in set v."""
    var cells = p(q, 3)
    var v = t // cells
    var c = t - v * cells
    var start = p(q, 2) + v * (cells + 1)
    _put_d(f, p(q, 6) + 2 * t, _run_total[False](f, p(q, 0) + v * p(q, 1), ldi(f, start + c), ldi(f, start + c + 1),
                                                 p(q, 5) + 2 * v * p(q, 4), D64_ZERO))


def sb_run_square_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, N, START, cells, nb, SUMS, OUT]; t = v nb + b. For a block of set v that lies in one cell, the sum of the
    squared distances of its values from the cell's mean (SUMS over the cell's count); 0 for any other: no cell reads it."""
    var nb = p(q, 4)
    var v = t // nb
    var b = t - v * nb
    var cells = p(q, 3)
    var start = p(q, 2) + v * (cells + 1)
    var first = b * SU_BLOCK
    var s = D64_ZERO
    var lo = 0  # the last cell that starts at or before the block's first place
    var hi = cells
    while hi - lo > 1:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        if ldi(f, start + mid) <= first:
            lo = mid
        else:
            hi = mid
    var end = ldi(f, start + lo + 1)
    if end >= first + SU_BLOCK:
        var mean = ddiv(_get_d(f, p(q, 5) + 2 * (v * cells + lo)), dfrom_int(end - ldi(f, start + lo)))
        for i in range(first, first + SU_BLOCK):  # one block's values
            var x = dsub(dfrom_f32(ld(f, p(q, 0) + v * p(q, 1) + i)), mean)
            s = dadd(s, dmul(x, x))
    _put_d(f, p(q, 6) + 2 * t, s)


@always_inline
def _cell[STATISTIC: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, N, START, cells, nb, SUMS, SQUARES, CODES, HELD, WIDTHS, D, inner, OUT]; t = v inner + e. The statistic of
    set v's values in inner cell e (the cells between the outer bins, C order over WIDTHS less 2). CODES: the points' cells
    sorted, HELD their START: a cell with more points than sorted values holds a NaN, and its statistic, the count apart, is
    NaN; so is that of an empty cell, but for a count or sum of 0."""
    var inner = p(q, 11)
    var v = t // inner
    var rest = t - v * inner
    var cell = 0
    var span = inner
    for k in range(p(q, 10)):  # small-loop(the dimensions)
        var wide = ldi(f, p(q, 9) + k)
        span = span // (wide - 2)
        var digit = rest // span
        rest -= digit * span
        cell = cell * wide + digit + 1
    var code = dfrom_int(cell)
    var held = ldi(f, p(q, 8) + 1)
    var points = _values_below(f, p(q, 7), held, code, True) - _values_below(f, p(q, 7), held, code, False)
    var r = D64_NAN
    comptime if STATISTIC == SBS_COUNT:
        r = dfrom_int(points)
    else:
        var at = p(q, 0) + v * p(q, 1)
        var start = p(q, 2) + v * (p(q, 3) + 1)
        var lo = ldi(f, start + cell)
        var hi = ldi(f, start + cell + 1)
        var m = hi - lo
        if m == points:
            comptime if STATISTIC == SBS_SUM:
                r = _get_d(f, p(q, 5) + 2 * (v * p(q, 3) + cell))
            else:
                if m > 0:
                    comptime if STATISTIC == SBS_MEAN:
                        r = ddiv(_get_d(f, p(q, 5) + 2 * (v * p(q, 3) + cell)), dfrom_int(m))
                    elif STATISTIC == SBS_STD:
                        var mean = ddiv(_get_d(f, p(q, 5) + 2 * (v * p(q, 3) + cell)), dfrom_int(m))
                        var s = _run_total[True](f, at, lo, hi, p(q, 6) + 2 * v * p(q, 4), mean)
                        r = dsqrt(ddiv(s, dfrom_int(m)))
                    elif STATISTIC == SBS_MEDIAN:
                        r = dmul(D64_HALF, dadd(dfrom_f32(ld(f, at + lo + (m - 1) // 2)), dfrom_f32(ld(f, at + lo + m // 2))))
                    elif STATISTIC == SBS_MIN:
                        r = dfrom_f32(ld(f, at + lo))
                    else:
                        r = dfrom_f32(ld(f, at + hi - 1))
    _put_d(f, p(q, 12) + 2 * t, r)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sb_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SB_LIMIT:
        sb_limit_unit(t, f, q)
    elif OP == SB_SCORE:
        sb_score_unit(t, f, q)
    elif OP == SB_EDGES:
        sb_edges_unit(t, f, q)
    elif OP == SB_FREQ:
        sb_freq_unit(t, f, q)
    elif OP == SB_FREQ_FIN:
        sb_freq_fin_unit(t, f, q)
    elif OP == SB_ECDF:
        sb_ecdf_unit(t, f, q)
    elif OP == SB_EVALUATE:
        sb_evaluate_unit(t, f, q)
    elif OP == SB_HAZARD:
        sb_hazard_unit(t, f, q)
    elif OP == SB_REACH:
        sb_reach_unit(t, f, q)
    elif OP == SB_DIGIT:
        sb_digit_unit(t, f, q)
    elif OP == SB_CODE:
        sb_code_unit(t, f, q)
    elif OP == SB_RUN_SUM:
        sb_run_sum_unit(t, f, q)
    elif OP == SB_CELL_SUM:
        sb_cell_sum_unit(t, f, q)
    elif OP == SB_RUN_SQUARE:
        sb_run_square_unit(t, f, q)
    elif OP == SB_STEP:
        sb_step_unit(t, f, q)
    elif OP == SB_COPY:
        sb_copy_unit(t, f, q)
    elif OP == SB_WIDTH:
        sb_width_unit(t, f, q)
    elif OP == SB_ROUND:
        sb_round_unit(t, f, q)
    else:
        _cell[OP - SB_CELL](t, f, q)
