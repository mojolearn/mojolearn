# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE RANK ASSOCIATIONS AND THE CROSS TABLE (lane w765b, 2026-12-23): scipy.stats `page_trend_test`,
`weightedtau`, `chatterjeexi`, `somersd`, `QuantileTestResult.confidence_interval` and `contingency.crosstab`, in the prep
lane's program model (x_prep/common.mojo). x_prep/stats_ranks_entry.mojo stages them. Their op words are further rows of the
summary statistics' kind of the stage table (x_prep/stats_summary.mojo, x_prep/stage_split.mojo): no kind is added.

ONE BODY EACH (what these units call, or the entry stages, and never copies): the sort and the exact ranks (THE RANK of
x_prep/sc_prep.mojo and its `_rank_before`), the int scan (SP_SCAN_*), the pairs with a NaN (x_prep/stats_pairs.mojo
SV_PAIR_MASK), the binomial quantile (core/discrete_d64.mojo), the normal tail (core/tails_d64.mojo).

THE WEIGHTED EXCHANGES (Vigna 2015). With the pairs in the order of x, the weight of the discordant pairs is a merge sort by
y that carries, with each value, its weight, the weight before it in its run and what it has exchanged so far. One stage a
level, one unit a value: its place in the sibling run by binary search is its new place, and the sibling's weight before that
place adds to its own, so no level needs a scan. The sums the ties take out are formed value by value from the same
prefix weights.

PAGE'S EXACT NULL. The permutations of one row by their L: a table over the subsets of ranks placed so far, one stage a
column (a subset of s ranks is reached from its s subsets of s - 1), in place, since a stage reads what an earlier one
wrote; then one convolution a further row.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, ld, raw, ldi, sti, is_nan, canonical_nan
from x_prep.sc_prep import _rank_before, _rank_order
from x_prep.stats_measures import _carry, _get_d, _mul2_add, _put_d, _two_word, st_get64, st_put64
from x_prep.stats_shares import SW_BASE, SW_N
from x_prep.stats_summary import SU_BLOCK
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dlt, dgt, deq,
    dneg, dfrom_int, dfrom_f32, dto_f32, dto_int, dfloor, dmin, dmax, disnan,
)
from std.sys.info import is_apple_gpu
from core.discrete_d64 import DISC_BINOM, disc_quantile, disc_quantile_inlined
from core.tails_d64 import d_normal_p, D_TAIL_GREATER, D_TAIL_LESS

comptime SR_BASE = SW_BASE + SW_N
comptime SR_PAGE_SUM = SR_BASE + 0
comptime SR_PAGE_FIN = SR_BASE + 1
comptime SR_PERM_START = SR_BASE + 2
comptime SR_PERM_STEP = SR_BASE + 3
comptime SR_PERM_MASS = SR_BASE + 4
comptime SR_CONVOLVE = SR_BASE + 5
comptime SR_PAGE_TAIL = SR_BASE + 6
comptime SR_PAGE_EXACT = SR_BASE + 7
comptime SR_NUMBER = SR_BASE + 8
comptime SR_NAN = SR_BASE + 9
comptime SR_PLACE = SR_BASE + 10
comptime SR_COMPOSE = SR_BASE + 11
comptime SR_WEIGHT = SR_BASE + 12
comptime SR_SCAN_SUM = SR_BASE + 13
comptime SR_SCAN = SR_BASE + 14
#: two rows each: the pair's weight is the sum of its two (+ 0) or their product (+ 1)
comptime SR_TAU_SUMS = SR_BASE + 15
comptime SR_MERGE = SR_BASE + 17
comptime SR_TAU_TAIL = SR_BASE + 19
comptime SR_MERGE_START = SR_BASE + 21
comptime SR_TAU_FIN = SR_BASE + 22
comptime SR_MIDDLE = SR_BASE + 23
comptime SR_XI_PLACE = SR_BASE + 24
comptime SR_XI_SUM = SR_BASE + 25
comptime SR_XI_RUN = SR_BASE + 26
comptime SR_XI_SPREAD = SR_BASE + 27
comptime SR_XI_FIN = SR_BASE + 28
comptime SR_HEAD = SR_BASE + 29
comptime SR_UNIQUE = SR_BASE + 30
comptime SR_CODE = SR_BASE + 31
comptime SR_LEVEL = SR_BASE + 32
comptime SR_KEEP_WHOLE = SR_BASE + 33
comptime SR_CELL = SR_BASE + 34
comptime SR_GIVEN_CELL = SR_BASE + 35
comptime SR_ROW_RUN = SR_BASE + 36
comptime SR_COLUMN_RUN = SR_BASE + 37
comptime SR_SOMERS_ROW = SR_BASE + 38
comptime SR_SOMERS_FIN = SR_BASE + 39
comptime SR_NARROW = SR_BASE + 40
comptime SR_QUANTILE_CI = SR_BASE + 41
comptime SR_WHOLE = SR_BASE + 42
comptime SR_KEPT = SR_BASE + 43
comptime SR_MARGIN = SR_BASE + 44
comptime SR_N = 45

#: 64-bit words of a sum record: up to three sums and a count, or a sum and two counts
comptime SR_REC = 4
#: 64-bit words of one merged value: its key (a float32 word), its weight, the weight before it in its run, what it exchanged
comptime SR_RUN = 4


# ---------------------------------------------------------------- page_trend_test


def sr_page_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, n, cells, PAIRS, RANKED, PRED, REC]; t = block of the table's cells (rows of n). The sum of twice the
    predicted rank of the cell's column (PRED, int words) times the cell's average rank in its row (RANKED: the cell
    itself), a binary64 word; the NaNs; the cells outside [1, n]."""
    var n = p(q, 1)
    var ranked = p(q, 4) != 0
    var total = D64_ZERO
    var nans = 0
    var outside = 0
    for i in range(t * SU_BLOCK, min(p(q, 2), (t + 1) * SU_BLOCK)):  # one block's cells
        var row = i // n
        var v = ld(f, p(q, 0) + i)
        if is_nan(v):
            nans += 1
            continue
        var twice: D64
        if ranked:
            if v < Float32(1) or v > Float32(n):
                outside += 1
            twice = dmul(D64_TWO, dfrom_f32(v))
        else:
            var w = UInt64(_rank_order(v, False)) << 32
            var kb = p(q, 0) + row * n
            var pairs = p(q, 3) + 2 * row * n
            twice = dfrom_int(_rank_before(f, kb, -1, 0, pairs, n, UInt64(0), w)
                              + _rank_before(f, kb, -1, 0, pairs, n, UInt64(0), w | UInt64(0xFFFFFFFF)) + 1)
        total = dadd(total, dmul(dfrom_int(ldi(f, p(q, 5) + i - row * n)), twice))
    var rec = p(q, 6) + 2 * SR_REC * t
    _put_d(f, rec, total)
    st_put64(f, rec + 2, nans)
    st_put64(f, rec + 4, outside)


def sr_page_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, m, n, STAT, PV, COUNTS]; t = 0. Page's L and its normal p-value (greater); COUNTS: the NaNs and the
    cells that are no rank, two integers."""
    var total = D64_ZERO
    var nans = 0
    var outside = 0
    for b in range(p(q, 1)):  # the blocks
        var rec = p(q, 0) + 2 * SR_REC * b
        total = dadd(total, _get_d(f, rec))
        nans += st_get64(f, rec + 2)
        outside += st_get64(f, rec + 4)
    var stat = dmul(D64_HALF, total)
    var m = dfrom_int(p(q, 2))
    var n = dfrom_int(p(q, 3))
    var n1 = dadd(n, D64_ONE)
    var mean = ddiv(dmul(dmul(m, n), dmul(n1, n1)), dfrom_int(4))
    var spread = ddiv(dmul(dmul(dmul(m, dmul(n, n)), n1), dsub(dmul(n, n), D64_ONE)), dfrom_int(144))
    _put_d(f, p(q, 4), stat)
    _put_d(f, p(q, 5), d_normal_p(ddiv(dsub(stat, mean), dsqrt(spread)), D_TAIL_GREATER))
    st_put64(f, p(q, 6), nans)
    st_put64(f, p(q, 6) + 2, outside)


def sr_perm_start_unit(t: Int, f: FP, q: IP):
    """q = [TABLE]; t = cell. One way to place no rank with sum 0."""
    _put_d(f, p(q, 0) + 2 * t, D64_ONE if t == 0 else D64_ZERO)


def sr_perm_step_unit(t: Int, f: FP, q: IP):
    """q = [TABLE, width, s, n]; t = S width + v. For a set S of s ranks (bit r: rank r + 1): the ways to place them in the
    first s columns with sum of column times rank v, from the sets of s - 1 without the rank in column s; the other sets are
    another stage's."""
    var wide = p(q, 1)
    var s = p(q, 2)
    var ranks = t // wide
    var v = t - ranks * wide
    var held = 0
    for r in range(p(q, 3)):  # small-loop(the ranks, at most 12)
        held += (ranks >> r) & 1
    if held != s:
        return
    var ways = D64_ZERO
    for r in range(p(q, 3)):  # small-loop(the ranks, at most 12)
        var less = v - s * (r + 1)
        if ((ranks >> r) & 1) != 0 and less >= 0:
            ways = dadd(ways, _get_d(f, p(q, 0) + 2 * ((ranks - (1 << r)) * wide + less)))
    _put_d(f, p(q, 0) + 2 * t, ways)


def sr_perm_mass_unit(t: Int, f: FP, q: IP):
    """q = [WAYS, ORDERS, OUT]; t = value. The probability of one row's sum: its ways over the n! orders (a binary64
    word)."""
    _put_d(f, p(q, 2) + 2 * t, ddiv(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 1))))


def sr_convolve_unit(t: Int, f: FP, q: IP):
    """q = [OLD, len, ROW, w, OUT]; t = value. The probability of the sum of one row more: OLD (len values) with ROW (w)."""
    var s = D64_ZERO
    for u in range(max(0, t - p(q, 1) + 1), min(p(q, 3), t + 1)):  # small-loop(one row's sums: at most n (n^2 - 1) / 6)
        s = dadd(s, dmul(_get_d(f, p(q, 0) + 2 * (t - u)), _get_d(f, p(q, 2) + 2 * u)))
    _put_d(f, p(q, 4) + 2 * t, s)


def sr_page_tail_unit(t: Int, f: FP, q: IP):
    """q = [MASS, len, STAT, LOW, SUMS]; t = block. The mass of block t at sums of at least the whole part of the statistic
    (value v of MASS is the sum LOW + v)."""
    var least = dto_int(dfloor(_get_d(f, p(q, 2)))) - p(q, 3)
    var s = D64_ZERO
    for v in range(max(t * SU_BLOCK, least), min(p(q, 1), (t + 1) * SU_BLOCK)):  # one block's sums
        s = dadd(s, _get_d(f, p(q, 0) + 2 * v))
    _put_d(f, p(q, 4) + 2 * t, s)


def sr_page_exact_unit(t: Int, f: FP, q: IP):
    """q = [SUMS, nb, PV]; t = 0. The blocks' mass, at most 1."""
    var s = D64_ZERO
    for b in range(p(q, 1)):  # the blocks
        s = dadd(s, _get_d(f, p(q, 0) + 2 * b))
    _put_d(f, p(q, 2), dmin(s, D64_ONE))


# ---------------------------------------------------------------- orders


def sr_number_unit(t: Int, f: FP, q: IP):
    """q = [X, n, PAIRS, KEEP, OUT]; t = c n + i. The number of values of line c up to the value, a whole float32: equal
    values one number, in the values' order. A NaN stays one (KEEP) or takes 0, below every value."""
    var n = p(q, 1)
    var c = t // n
    var v = ld(f, p(q, 0) + t)
    var r = Float32(0)
    if is_nan(v):
        if p(q, 3) != 0:
            r = canonical_nan()
    else:
        var w = (UInt64(_rank_order(v, False)) << 32) | UInt64(0xFFFFFFFF)
        r = Float32(_rank_before(f, p(q, 0) + c * n, -1, 0, p(q, 2) + 2 * c * n, n, UInt64(0), w))
    f.unsafe_store(p(q, 4) + t, r)


def sr_nan_unit(t: Int, f: FP, q: IP):
    """q = [OUT]; t = word. A NaN (a place no value takes)."""
    f.unsafe_store(p(q, 0) + t, canonical_nan())


def sr_whole_unit(t: Int, f: FP, q: IP):
    """q = [n, START]; t = word, two a line. The START of lines that keep all their n values."""
    sti(f, p(q, 1) + t, p(q, 0) if (t & 1) != 0 else 0)


def sr_kept_unit(t: Int, f: FP, q: IP):
    """q = [X, OUT]; t = value. 1 where it is no NaN, an int word."""
    sti(f, p(q, 1) + t, 0 if is_nan(raw(f, p(q, 0) + t)) else 1)


def sr_place_unit(t: Int, f: FP, q: IP):
    """q = [SRC, POS, n, OUT]; t = c n + i. The word of value i to its place POS in line c (none below 0)."""
    var at = ldi(f, p(q, 1) + t)
    if at >= 0:
        f.unsafe_store(p(q, 3) + t // p(q, 2) * p(q, 2) + at, raw(f, p(q, 0) + t))


def sr_compose_unit(t: Int, f: FP, q: IP):
    """q = [FIRST, SECOND, n, OUT]; t = c n + i. The place of value i after two sorts: SECOND at its place in FIRST."""
    var at = ldi(f, p(q, 0) + t)
    sti(f, p(q, 3) + t, -1 if at < 0 else ldi(f, p(q, 1) + t // p(q, 2) * p(q, 2) + at))


# ---------------------------------------------------------------- weightedtau


def sr_weight_unit(t: Int, f: FP, q: IP):
    """q = [POS, n, START, MODE, NUMBER, OUT]; t = c n + i. The weight 1 / (1 + r) of value i at its place in the order of x,
    r its rank of importance: MODE 0 the places after its own; 1 the kept values before it in the line (NUMBER: the int
    scan of what is kept over all lines); 2 NUMBER itself, a float32 word."""
    var at = ldi(f, p(q, 0) + t)
    if at < 0:
        return
    var n = p(q, 1)
    var c = t // n
    var r: Int
    if p(q, 3) == 0:
        r = ldi(f, p(q, 2) + 2 * c + 1) - 1 - at
    elif p(q, 3) == 1:
        r = ldi(f, p(q, 4) + t) - ldi(f, p(q, 4) + c * n)
    else:
        r = Int(raw(f, p(q, 4) + t))
    _put_d(f, p(q, 5) + 2 * (c * n + at), ddiv(D64_ONE, dfrom_int(1 + r)))


def sr_scan_sum_unit(t: Int, f: FP, q: IP):
    """q = [W, n, START, nb, SUMS]; t = c nb + b. The sum of block b of line c's m binary64 words."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + 2 * c * p(q, 1)
    var s = D64_ZERO
    for i in range(b * SU_BLOCK, min(ldi(f, p(q, 2) + 2 * c + 1), (b + 1) * SU_BLOCK)):  # one block's words
        s = dadd(s, _get_d(f, at + 2 * i))
    _put_d(f, p(q, 4) + 2 * t, s)


def sr_scan_unit(t: Int, f: FP, q: IP):
    """q = [W, n, START, nb, SUMS, OUT]; t = c nb + b. The sum of line c's words before each place of block b: the blocks
    before it, then its own, ascending."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var s = D64_ZERO
    for u in range(b):  # the blocks before
        s = dadd(s, _get_d(f, p(q, 4) + 2 * (c * nb + u)))
    for i in range(b * SU_BLOCK, min(ldi(f, p(q, 2) + 2 * c + 1), (b + 1) * SU_BLOCK)):  # one block's words
        var at = 2 * (c * p(q, 1) + i)
        _put_d(f, p(q, 5) + at, s)
        s = dadd(s, _get_d(f, p(q, 0) + at))


@always_inline
def _first_equal(f: FP, at: Int, stride: Int, lo: Int, i: Int) -> Int:
    """The first place in [lo, i] holding the value of place i, the values there ascending."""
    var v = raw(f, at + stride * i)
    if i == lo or raw(f, at + stride * (i - 1)) != v:
        return i
    var a = lo - 1
    var z = i
    while z - a > 1:  # small-loop(a binary search)
        var mid = (a + z) // 2
        if raw(f, at + stride * mid) == v:
            z = mid
        else:
            a = mid
    return z


@always_inline
def _with_earlier[PRODUCT: Bool](w: D64, before: D64, count: Int) -> D64:
    """The weight of one value's pairs with `count` others of total weight `before`."""
    comptime if PRODUCT:
        return dmul(w, before)
    else:
        return dadd(dmul(w, dfrom_int(count)), before)


@always_inline
def _tau_sums[PRODUCT: Bool](t: Int, f: FP, q: IP):
    """q = [W, BEFORE, KX, KY, n, START, nb, REC]; t = c nb + b. Over block b of line c in the order of (x, y), the weight of
    each value's pairs with the values before it: all, those of equal x, those of equal x and y."""
    var n = p(q, 4)
    var nb = p(q, 6)
    var c = t // nb
    var b = t - c * nb
    var w = p(q, 0) + 2 * c * n
    var before = p(q, 1) + 2 * c * n
    var every = D64_ZERO
    var same_x = D64_ZERO
    var same = D64_ZERO
    for i in range(b * SU_BLOCK, min(ldi(f, p(q, 5) + 2 * c + 1), (b + 1) * SU_BLOCK)):  # one block's values
        var mine = _get_d(f, w + 2 * i)
        var run = _get_d(f, before + 2 * i)
        every = dadd(every, _with_earlier[PRODUCT](mine, run, i))
        var g = _first_equal(f, p(q, 2) + c * n, 1, 0, i)
        if g < i:
            same_x = dadd(same_x, _with_earlier[PRODUCT](mine, dsub(run, _get_d(f, before + 2 * g)), i - g))
            var h = _first_equal(f, p(q, 3) + c * n, 1, g, i)
            if h < i:
                same = dadd(same, _with_earlier[PRODUCT](mine, dsub(run, _get_d(f, before + 2 * h)), i - h))
    var rec = p(q, 7) + 2 * SR_REC * t
    _put_d(f, rec, every)
    _put_d(f, rec + 2, same_x)
    _put_d(f, rec + 4, same)


def sr_merge_start_unit(t: Int, f: FP, q: IP):
    """q = [KEY, W, OUT]; t = value. The runs of one value."""
    var at = p(q, 2) + 2 * SR_RUN * t
    f.unsafe_store(at, raw(f, p(q, 0) + t))
    f.unsafe_store(at + 1, Float32(0))
    _put_d(f, at + 2, _get_d(f, p(q, 1) + 2 * t))
    _put_d(f, at + 4, D64_ZERO)
    _put_d(f, at + 6, D64_ZERO)


@always_inline
def _run_weight(f: FP, run: Int, k: Int, size: Int) -> D64:
    """The weight of the first k of a run's `size` values."""
    if k < size:
        return _get_d(f, run + 2 * SR_RUN * k + 4)
    var last = run + 2 * SR_RUN * (size - 1)
    return dadd(_get_d(f, last + 4), _get_d(f, last + 2))


@always_inline
def _merge[PRODUCT: Bool](t: Int, f: FP, q: IP):
    """q = [OLD, NEW, n, START, s]; t = c n + i. Value i of line c from the runs of s values to those of 2 s: its place among
    the sibling run's values, equal ones in the order they stand; a value of the second run exchanges with the first run's
    greater ones."""
    var n = p(q, 2)
    var s = p(q, 4)
    var c = t // n
    var i = t - c * n
    var m = ldi(f, p(q, 3) + 2 * c + 1)
    if i >= m:
        return
    var line = p(q, 0) + 2 * SR_RUN * c * n
    var mine = line + 2 * SR_RUN * i
    var key = raw(f, mine)
    var w = _get_d(f, mine + 2)
    var before = _get_d(f, mine + 4)
    var moved = _get_d(f, mine + 6)
    var base = i // (2 * s) * (2 * s)
    var second = i - base >= s
    var other = base if second else base + s
    var size = s if second else min(m - other, s)
    var to = i
    if size > 0:
        var run = line + 2 * SR_RUN * other
        var lo = -1  # the last place whose value goes before mine
        var hi = size
        while hi - lo > 1:  # small-loop(a binary search)
            var mid = (lo + hi) // 2
            var v = raw(f, run + 2 * SR_RUN * mid)
            if v < key or (second and v == key):
                lo = mid
            else:
                hi = mid
        var ahead = _run_weight(f, run, hi, size)
        to = i + hi - (s if second else 0)
        before = dadd(before, ahead)
        if second and hi < size:
            moved = dadd(moved, _with_earlier[PRODUCT](w, dsub(_run_weight(f, run, size, size), ahead), size - hi))
    var at = p(q, 1) + 2 * SR_RUN * (c * n + to)
    f.unsafe_store(at, key)
    f.unsafe_store(at + 1, Float32(0))
    _put_d(f, at + 2, w)
    _put_d(f, at + 4, before)
    _put_d(f, at + 6, moved)


@always_inline
def _tau_tail[PRODUCT: Bool](t: Int, f: FP, q: IP):
    """q = [RUN, n, START, nb, REC]; t = c nb + b. Over block b of line c in the order of y: the weight of the pairs of equal
    y, and that of the exchanges."""
    var n = p(q, 1)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var line = p(q, 0) + 2 * SR_RUN * c * n
    var same_y = D64_ZERO
    var moved = D64_ZERO
    for i in range(b * SU_BLOCK, min(ldi(f, p(q, 2) + 2 * c + 1), (b + 1) * SU_BLOCK)):  # one block's values
        var at = line + 2 * SR_RUN * i
        moved = dadd(moved, _get_d(f, at + 6))
        var g = _first_equal(f, line, 2 * SR_RUN, 0, i)
        if g < i:
            var run = dsub(_get_d(f, at + 4), _get_d(f, line + 2 * SR_RUN * g + 4))
            same_y = dadd(same_y, _with_earlier[PRODUCT](_get_d(f, at + 2), run, i - g))
    var rec = p(q, 4) + 2 * SR_REC * t
    _put_d(f, rec, same_y)
    _put_d(f, rec + 2, moved)


def sr_tau_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, TAIL, nb, KX, RUN, n, START, NEED, OUT]; t = line. The weighted tau of the sums: concordant less discordant
    weight over the roots of the weights of the pairs apart in x and apart in y, within [-1, 1]. NaN where x or y has one
    value, or fewer than NEED values are kept."""
    var nb = p(q, 2)
    var n = p(q, 5)
    var m = ldi(f, p(q, 6) + 2 * t + 1)
    var r = D64_NAN
    var kx = p(q, 3) + t * n
    var run = p(q, 4) + 2 * SR_RUN * t * n
    if m > 1 and m >= p(q, 7) and raw(f, kx) != raw(f, kx + m - 1) and raw(f, run) != raw(f, run + 2 * SR_RUN * (m - 1)):
        var every = D64_ZERO
        var same_x = D64_ZERO
        var same = D64_ZERO
        var same_y = D64_ZERO
        var moved = D64_ZERO
        for b in range(nb):  # the line's blocks
            var rec = p(q, 0) + 2 * SR_REC * (t * nb + b)
            every = dadd(every, _get_d(f, rec))
            same_x = dadd(same_x, _get_d(f, rec + 2))
            same = dadd(same, _get_d(f, rec + 4))
            var tail = p(q, 1) + 2 * SR_REC * (t * nb + b)
            same_y = dadd(same_y, _get_d(f, tail))
            moved = dadd(moved, _get_d(f, tail + 2))
        var top = dsub(dsub(every, dsub(dadd(same_y, same_x), same)), dmul(D64_TWO, moved))
        r = ddiv(ddiv(top, dsqrt(dsub(every, same_x))), dsqrt(dsub(every, same_y)))
        r = dmax(dmin(r, D64_ONE), dneg(D64_ONE))
    _put_d(f, p(q, 8) + 2 * t, r)


def sr_middle_unit(t: Int, f: FP, q: IP):
    """q = [A, B, OUT]; t = line. The mean of two answers."""
    _put_d(f, p(q, 2) + 2 * t, dmul(D64_HALF, dadd(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 1) + 2 * t))))


# ---------------------------------------------------------------- chatterjeexi


def sr_xi_place_unit(t: Int, f: FP, q: IP):
    """q = [Y, n, PAIRS, START, POS, OUT]; t = c n + i. At the pair's place in the order of x, two int words: r, the values
    of y up to its own, and l, those not below it."""
    var at = ldi(f, p(q, 4) + t)
    if at < 0:
        return
    var n = p(q, 1)
    var c = t // n
    var kb = p(q, 0) + c * n
    var w = UInt64(_rank_order(ld(f, p(q, 0) + t), False)) << 32
    var pairs = p(q, 2) + 2 * c * n
    var to = p(q, 5) + 2 * (c * n + at)
    sti(f, to, _rank_before(f, kb, -1, 0, pairs, n, UInt64(0), w | UInt64(0xFFFFFFFF)))
    sti(f, to + 1, ldi(f, p(q, 3) + 2 * c + 1) - _rank_before(f, kb, -1, 0, pairs, n, UInt64(0), w))


def sr_xi_sum_unit(t: Int, f: FP, q: IP):
    """q = [RL, n, START, nb, REC]; t = c nb + b. Over block b of line c: the sum of |r_i - r_(i - 1)|, and that of
    l (m - l) (hi, lo), exact integers."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var line = p(q, 0) + 2 * c * p(q, 1)
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var steps = 0
    var hi_ = 0
    var lo_ = 0
    for i in range(b * SU_BLOCK, min(m, (b + 1) * SU_BLOCK)):  # one block's pairs
        if i > 0:
            steps += abs(ldi(f, line + 2 * i) - ldi(f, line + 2 * i - 2))
        var l = ldi(f, line + 2 * i + 1)
        _mul2_add(l, m - l, hi_, lo_)
    _carry(hi_, lo_)
    var rec = p(q, 4) + 2 * SR_REC * t
    st_put64(f, rec, steps)
    st_put64(f, rec + 2, hi_)
    st_put64(f, rec + 4, lo_)


@always_inline
def _upto_sorted(f: FP, at: Int, m: Int, i: Int) -> Int:
    """The values of the m sorted ones at `at` up to the value of place i."""
    var v = ld(f, at + i)
    if i + 1 == m or ld(f, at + i + 1) != v:
        return i + 1
    var lo = i + 1
    var hi = m
    while hi - lo > 1:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        if ld(f, at + mid) == v:
            lo = mid
        else:
            hi = mid
    return hi


def sr_xi_run_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, SUMS]; t = c nb + b. The sum of the ranks r over block b of line c's sorted y, an
    integer."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + c * p(q, 1)
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var s = 0
    var u = 0
    for i in range(b * SU_BLOCK, min(m, (b + 1) * SU_BLOCK)):  # one block's values
        if u <= i:
            u = _upto_sorted(f, at, m, i)
        s += u
    st_put64(f, p(q, 4) + 2 * t, s)


def sr_xi_spread_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, SUMS, REC]; t = c nb + b. With u_i the i-th smallest rank r of the m values and v_i the sum
    of the first i: the sums over block b of (2 m - 2 i + 1) u_i^2, (v_i + (m - i) u_i)^2 and (2 m - 2 i + 1) u_i."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + c * p(q, 1)
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var v = 0
    for k in range(b):  # the blocks before
        v += st_get64(f, p(q, 4) + 2 * (c * nb + k))
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    var u = 0
    for i in range(b * SU_BLOCK, min(m, (b + 1) * SU_BLOCK)):  # one block's values
        if u <= i:
            u = _upto_sorted(f, at, m, i)
        v += u
        var by = dfrom_int((2 * (m - i) - 1) * u)
        s1 = dadd(s1, dmul(by, dfrom_int(u)))
        s3 = dadd(s3, by)
        var e = dfrom_int(v + (m - i - 1) * u)
        s2 = dadd(s2, dmul(e, e))
    var rec = p(q, 5) + 2 * SR_REC * t
    _put_d(f, rec, s1)
    _put_d(f, rec + 2, s2)
    _put_d(f, rec + 4, s3)


def sr_xi_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, SPREAD, nb, n, START, CONTINUOUS, OMIT, STAT, PV]; t = line. Chatterjee's xi, with the formula for a y
    without ties (CONTINUOUS) or with them, and the normal upper tail of xi over its deviation under independence
    (Chatterjee 2021, theorems 2.1 and 2.2)."""
    var nb = p(q, 2)
    var m = ldi(f, p(q, 4) + 2 * t + 1)
    var xi = D64_NAN
    var pv = D64_NAN
    if m > 1 and (m == p(q, 3) or p(q, 6) != 0):
        var steps = 0
        var hi_ = 0
        var lo_ = 0
        for b in range(nb):  # the line's blocks
            var rec = p(q, 0) + 2 * SR_REC * (t * nb + b)
            steps += st_get64(f, rec)
            hi_ += st_get64(f, rec + 2)
            lo_ += st_get64(f, rec + 4)
        _carry(hi_, lo_)
        var mm = dfrom_int(m)
        var spread: D64
        if p(q, 5) != 0:
            xi = dsub(D64_ONE, ddiv(dfrom_int(3 * steps), dsub(dmul(mm, mm), D64_ONE)))
            spread = dsqrt(ddiv(ddiv(D64_TWO, dfrom_int(5)), mm))
        else:
            var within = _two_word(hi_, lo_)
            xi = dsub(D64_ONE, ddiv(dmul(mm, dfrom_int(steps)), dmul(D64_TWO, within)))
            var s1 = D64_ZERO
            var s2 = D64_ZERO
            var s3 = D64_ZERO
            for b in range(nb):  # the line's blocks
                var rec = p(q, 1) + 2 * SR_REC * (t * nb + b)
                s1 = dadd(s1, _get_d(f, rec))
                s2 = dadd(s2, _get_d(f, rec + 2))
                s3 = dadd(s3, _get_d(f, rec + 4))
            var cube = dmul(dmul(mm, mm), mm)
            var an = ddiv(ddiv(s1, cube), mm)
            var bn = ddiv(ddiv(s2, cube), dmul(mm, mm))
            var cn = ddiv(s3, cube)
            var dn = ddiv(within, cube)
            var tau2 = ddiv(dadd(dsub(an, dmul(D64_TWO, bn)), dmul(cn, cn)), dmul(dn, dn))
            spread = ddiv(dsqrt(tau2), dsqrt(mm))
        pv = d_normal_p(ddiv(xi, spread), D_TAIL_GREATER)
    _put_d(f, p(q, 7) + 2 * t, xi)
    _put_d(f, p(q, 8) + 2 * t, pv)


# ---------------------------------------------------------------- crosstab


def sr_head_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, START, HEAD]; t = place of one line. 1 where a value differs from the one before it, an int word."""
    var head = 0
    if t < ldi(f, p(q, 1) + 1) and (t == 0 or ld(f, p(q, 0) + t) != ld(f, p(q, 0) + t - 1)):
        head = 1
    sti(f, p(q, 2) + t, head)


def sr_unique_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, HEAD, BEFORE, n, OUT]; t = place, n for the word after the last value. The different values of the line,
    ascending, binary64 words, then one NaN (numpy.unique's: every NaN is one value, after the others)."""
    var n = p(q, 3)
    var at = p(q, 4) + 2 * ldi(f, p(q, 2) + t)
    if t == n:
        _put_d(f, at, D64_NAN)
    elif ldi(f, p(q, 1) + t) != 0:
        _put_d(f, at, dfrom_f32(ld(f, p(q, 0) + t)))


def sr_code_unit(t: Int, f: FP, q: IP):
    """q = [X, SORTED, START, BEFORE, n, KEEP, OUT]; t = value. Which of the line's different values it is, a whole float32; a
    NaN is the one after them, or (KEEP) stays."""
    var v = ld(f, p(q, 0) + t)
    var r = canonical_nan()
    if not is_nan(v):
        var lo = -1
        var hi = ldi(f, p(q, 2) + 1)
        while hi - lo > 1:  # small-loop(a binary search for the value's first place)
            var mid = (lo + hi) // 2
            if ld(f, p(q, 1) + mid) < v:
                lo = mid
            else:
                hi = mid
        r = Float32(ldi(f, p(q, 3) + hi))
    elif p(q, 5) == 0:
        r = Float32(ldi(f, p(q, 3) + p(q, 4)))
    f.unsafe_store(p(q, 6) + t, r)


def sr_level_unit(t: Int, f: FP, q: IP):
    """q = [X, LEVELS, levels, OUT]; t = value. The last of the levels given that equals it, a whole float32; NaN for none."""
    var v = ld(f, p(q, 0) + t)
    var r = canonical_nan()
    for k in range(p(q, 2)):  # the levels of one variable
        if ld(f, p(q, 1) + k) == v:
            r = Float32(k)
    f.unsafe_store(p(q, 3) + t, r)


def sr_keep_whole_unit(t: Int, f: FP, q: IP):
    """q = [CODES, vars, n]; t = observation. The codes of an observation (CODES: vars lines of n) are all NaN where one is:
    it is in no cell."""
    var lost = False
    for k in range(p(q, 1)):  # small-loop(the variables)
        if is_nan(raw(f, p(q, 0) + k * p(q, 2) + t)):
            lost = True
    if lost:
        for k in range(p(q, 1)):  # small-loop(the variables)
            f.unsafe_store(p(q, 0) + k * p(q, 2) + t, canonical_nan())


@always_inline
def _tuple_order(f: FP, codes: Int, vars: Int, n: Int, i: Int, dims: Int, cell: Int, size: Int) -> Int:
    """Whether observation i's codes stand before (-1), at (0) or after (1) the cell's coordinates."""
    var rest = cell
    var span = size
    for k in range(vars):  # small-loop(the variables)
        span = span // ldi(f, dims + k)
        var want = rest // span
        rest -= want * span
        var have = Int(raw(f, codes + k * n + i))
        if have != want:
            return -1 if have < want else 1
    return 0


def sr_cell_unit(t: Int, f: FP, q: IP):
    """q = [CODES, vars, n, m, DIMS, size, OUT]; t = cell. How many of the m observations, sorted by their codes (CODES: vars
    lines of n), are in the cell: two binary searches, an integer."""
    # (two scalars, not a two-word vector with a lane chosen by `side`: src/sequence/README.md, the fourth Apple constraint)
    var first = 0
    var after = 0
    for side in range(2):  # small-loop(the first at the cell, the first after it)
        first = after
        var lo = -1
        var hi = p(q, 3)
        while hi - lo > 1:  # small-loop(a binary search)
            var mid = (lo + hi) // 2
            if _tuple_order(f, p(q, 0), p(q, 1), p(q, 2), mid, p(q, 4), t, p(q, 5)) < side:
                lo = mid
            else:
                hi = mid
        after = hi
    st_put64(f, p(q, 6) + 2 * t, after - first)


def sr_margin_unit(t: Int, f: FP, q: IP):
    """q = [A, r, DESC, OUT]; t = index i of axis k, the axes one after the other (DESC: the r extents, then each axis's
    first t). The sum of the binary64 table's cells with index i on axis k, in C order."""
    var r = p(q, 1)
    var desc = p(q, 2)
    var k = 0
    var inner = 1
    var outer = 1
    for u in range(1, r):  # small-loop(the table's axes)
        if ldi(f, desc + u) > 0 and ldi(f, desc + r + u) <= t:
            k = u
    for u in range(r):  # small-loop(the table's axes)
        if u < k:
            outer *= ldi(f, desc + u)
        elif u > k:
            inner *= ldi(f, desc + u)
    var i = t - ldi(f, desc + r + k)
    var s = D64_ZERO
    for o in range(outer):  # the axes before k
        var at = p(q, 0) + 2 * (o * ldi(f, desc + k) + i) * inner
        for j in range(inner):  # the axes after k
            s = dadd(s, _get_d(f, at + 2 * j))
    _put_d(f, p(q, 3) + 2 * t, s)


# ---------------------------------------------------------------- somersd


def sr_given_cell_unit(t: Int, f: FP, q: IP):
    """q = [SRC, OUT, NEGATIVE, BROKEN, FILLED]; t = cell. A binary64 count as an integer; three float32 flags: below 0, no
    whole number (nor finite), not 0."""
    var v = _get_d(f, p(q, 0) + 2 * t)
    var whole = deq(dfloor(v), v) and dlt(v, D64_INF) and dgt(v, D64_NEG_INF)
    f.unsafe_store(p(q, 2) + t, Float32(1.0) if dlt(v, D64_ZERO) else Float32(0.0))
    f.unsafe_store(p(q, 3) + t, Float32(0.0) if whole else Float32(1.0))
    f.unsafe_store(p(q, 4) + t, Float32(0.0) if deq(v, D64_ZERO) else Float32(1.0))
    st_put64(f, p(q, 1) + 2 * t, dto_int(v) if whole else 0)


def sr_row_run_unit(t: Int, f: FP, q: IP):
    """q = [A, c, OUT]; t = row. The sums of the row's first 0 .. c counts."""
    var c = p(q, 1)
    var s = 0
    st_put64(f, p(q, 2) + 2 * t * (c + 1), 0)
    for j in range(c):  # the row's cells
        s += st_get64(f, p(q, 0) + 2 * (t * c + j))
        st_put64(f, p(q, 2) + 2 * (t * (c + 1) + j + 1), s)


def sr_column_run_unit(t: Int, f: FP, q: IP):
    """q = [ROWS, r, wide, OUT]; t = column of the `wide`. The counts of the table's first i rows and t columns, i = 0 ..
    r."""
    var s = 0
    st_put64(f, p(q, 3) + 2 * t, 0)
    for i in range(p(q, 1)):  # the table's rows
        s += st_get64(f, p(q, 0) + 2 * (i * p(q, 2) + t))
        st_put64(f, p(q, 3) + 2 * ((i + 1) * p(q, 2) + t), s)


def sr_somers_row_unit(t: Int, f: FP, q: IP):
    """q = [A, RUN, r, c, REC]; t = row. With D the counts concordant with a cell less the discordant ones (RUN, the counts
    of the first rows and columns): the row's sums of count D (an integer) and of count D^2, and its count squared."""
    var c = p(q, 3)
    var wide = c + 1
    var top = p(q, 1) + 2 * t * wide
    var under = top + 2 * wide
    var last = p(q, 1) + 2 * p(q, 2) * wide
    var s1 = 0
    var s2 = D64_ZERO
    for j in range(c):  # the row's cells
        var a = st_get64(f, p(q, 0) + 2 * (t * c + j))
        if a == 0:
            continue
        var concordant = (st_get64(f, top + 2 * j) + st_get64(f, last + 2 * c) - st_get64(f, under + 2 * c)
                          - st_get64(f, last + 2 * (j + 1)) + st_get64(f, under + 2 * (j + 1)))
        var discordant = (st_get64(f, top + 2 * c) - st_get64(f, top + 2 * (j + 1)) + st_get64(f, last + 2 * j)
                          - st_get64(f, under + 2 * j))
        var e = concordant - discordant
        s1 += a * e
        s2 = dadd(s2, dmul(dfrom_int(a), dmul(dfrom_int(e), dfrom_int(e))))
    var row = dfrom_int(st_get64(f, under + 2 * c) - st_get64(f, top + 2 * c))
    var rec = p(q, 4) + 2 * SR_REC * t
    st_put64(f, rec, s1)
    _put_d(f, rec + 2, s2)
    _put_d(f, rec + 4, dmul(row, row))


def sr_somers_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, r, c, TOTAL, ALT, STAT, PV]; t = 0. Somers' D(C|R) and the normal tail of its z under the hypothesis of no
    association. NaN for a table of one row or one column."""
    var stat = D64_NAN
    var pv = D64_NAN
    if p(q, 1) > 1 and p(q, 2) > 1:
        var s1 = 0
        var s2 = D64_ZERO
        var rows = D64_ZERO
        for i in range(p(q, 1)):  # the table's rows
            var rec = p(q, 0) + 2 * SR_REC * i
            s1 += st_get64(f, rec)
            s2 = dadd(s2, _get_d(f, rec + 2))
            rows = dadd(rows, _get_d(f, rec + 4))
        var total = dfrom_int(st_get64(f, p(q, 3)))
        var gap = dfrom_int(s1)
        stat = ddiv(gap, dsub(dmul(total, total), rows))
        var spread = dsub(s2, ddiv(dmul(gap, gap), total))
        pv = d_normal_p(ddiv(gap, dsqrt(dmul(dfrom_int(4), spread))), p(q, 4))
    _put_d(f, p(q, 5), stat)
    _put_d(f, p(q, 6), pv)


def sr_narrow_unit(t: Int, f: FP, q: IP):
    """q = [SRC, OUT]; t = value. A binary64 word rounded to float32 (any NaN the one quiet NaN)."""
    var v = _get_d(f, p(q, 0) + 2 * t)
    f.unsafe_store(p(q, 1) + t, canonical_nan() if disnan(v) else dto_f32(v))


# ---------------------------------------------------------------- the interval of a quantile


@always_inline
def _order_end(f: FP, at: Int, n: Int, alt: Int, rest: D64, nn: D64, prob: D64, lower: Bool) -> D64:
    """One end of `sr_quantile_ci_unit`'s interval, ONE ARM for the two (lane w953 round 4): the order statistic one below the
    binomial quantile at `rest` (`lower`), or at the quantile at 1 - rest; -inf or +inf where the alternative leaves that
    end open; NaN where the sample is too short for it. `lower` is a compile-time word but in an Apple kernel, where the two
    ends are two turns at one site."""
    if (alt == D_TAIL_LESS) if lower else (alt == D_TAIL_GREATER):
        return D64_NEG_INF if lower else D64_INF
    var level = rest if lower else dsub(D64_ONE, rest)
    var k: Int
    comptime if is_apple_gpu():
        k = dto_int(disc_quantile_inlined[DISC_BINOM](level, nn, prob, D64_ZERO))
    else:
        k = dto_int(disc_quantile[DISC_BINOM](level, nn, prob, D64_ZERO))
    if lower:
        k -= 1
        if k >= 0:
            return dfrom_f32(ld(f, at + k))
    elif k < n:
        return dfrom_f32(ld(f, at + k))
    return D64_NAN


def sr_quantile_ci_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, START, n, PAR, ALT, LOW, HIGH]; t = line. The order statistics that bound the quantile of probability
    PAR[0] with confidence PAR[1] (Conover 3.2): from the binomial quantiles of n trials. NaN where the sample is too short
    for the bound, for a line holding a NaN and for a probability outside (0, 1)."""
    var n = p(q, 2)
    var at = p(q, 0) + t * n
    var prob = _get_d(f, p(q, 3))
    var rest = dsub(D64_ONE, _get_d(f, p(q, 3) + 2))
    var alt = p(q, 4)
    var low = D64_NAN
    var high = D64_NAN
    if ldi(f, p(q, 1) + 2 * t + 1) == n and dgt(prob, D64_ZERO) and dlt(prob, D64_ONE):
        var nn = dfrom_int(n)
        if alt != D_TAIL_LESS and alt != D_TAIL_GREATER:
            rest = dmul(D64_HALF, rest)
        comptime if is_apple_gpu():
            # (lane w953 round 4: the two ends are two turns at ONE site of `_order_end`: the Mojo compiler's Metal path inlines
            # every call and the binomial quantile holds binom's tail, an incomplete beta)
            for leg in range(2):  # small-loop(the lower end, then the upper)
                var end = _order_end(f, at, n, alt, rest, nn, prob, leg == 0)
                if leg == 0:
                    low = end
                else:
                    high = end
        else:
            low = _order_end(f, at, n, alt, rest, nn, prob, True)
            high = _order_end(f, at, n, alt, rest, nn, prob, False)
    _put_d(f, p(q, 5) + 2 * t, low)
    _put_d(f, p(q, 6) + 2 * t, high)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sr_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SR_PAGE_SUM:
        sr_page_sum_unit(t, f, q)
    elif OP == SR_PAGE_FIN:
        sr_page_fin_unit(t, f, q)
    elif OP == SR_PERM_START:
        sr_perm_start_unit(t, f, q)
    elif OP == SR_PERM_STEP:
        sr_perm_step_unit(t, f, q)
    elif OP == SR_PERM_MASS:
        sr_perm_mass_unit(t, f, q)
    elif OP == SR_CONVOLVE:
        sr_convolve_unit(t, f, q)
    elif OP == SR_PAGE_TAIL:
        sr_page_tail_unit(t, f, q)
    elif OP == SR_PAGE_EXACT:
        sr_page_exact_unit(t, f, q)
    elif OP == SR_NUMBER:
        sr_number_unit(t, f, q)
    elif OP == SR_NAN:
        sr_nan_unit(t, f, q)
    elif OP == SR_PLACE:
        sr_place_unit(t, f, q)
    elif OP == SR_COMPOSE:
        sr_compose_unit(t, f, q)
    elif OP == SR_WEIGHT:
        sr_weight_unit(t, f, q)
    elif OP == SR_SCAN_SUM:
        sr_scan_sum_unit(t, f, q)
    elif OP == SR_SCAN:
        sr_scan_unit(t, f, q)
    elif OP < SR_MERGE:
        _tau_sums[OP == SR_TAU_SUMS + 1](t, f, q)
    elif OP < SR_TAU_TAIL:
        _merge[OP == SR_MERGE + 1](t, f, q)
    elif OP < SR_MERGE_START:
        _tau_tail[OP == SR_TAU_TAIL + 1](t, f, q)
    elif OP == SR_MERGE_START:
        sr_merge_start_unit(t, f, q)
    elif OP == SR_TAU_FIN:
        sr_tau_fin_unit(t, f, q)
    elif OP == SR_MIDDLE:
        sr_middle_unit(t, f, q)
    elif OP == SR_XI_PLACE:
        sr_xi_place_unit(t, f, q)
    elif OP == SR_XI_SUM:
        sr_xi_sum_unit(t, f, q)
    elif OP == SR_XI_RUN:
        sr_xi_run_unit(t, f, q)
    elif OP == SR_XI_SPREAD:
        sr_xi_spread_unit(t, f, q)
    elif OP == SR_XI_FIN:
        sr_xi_fin_unit(t, f, q)
    elif OP == SR_HEAD:
        sr_head_unit(t, f, q)
    elif OP == SR_UNIQUE:
        sr_unique_unit(t, f, q)
    elif OP == SR_CODE:
        sr_code_unit(t, f, q)
    elif OP == SR_LEVEL:
        sr_level_unit(t, f, q)
    elif OP == SR_KEEP_WHOLE:
        sr_keep_whole_unit(t, f, q)
    elif OP == SR_CELL:
        sr_cell_unit(t, f, q)
    elif OP == SR_GIVEN_CELL:
        sr_given_cell_unit(t, f, q)
    elif OP == SR_ROW_RUN:
        sr_row_run_unit(t, f, q)
    elif OP == SR_COLUMN_RUN:
        sr_column_run_unit(t, f, q)
    elif OP == SR_SOMERS_ROW:
        sr_somers_row_unit(t, f, q)
    elif OP == SR_SOMERS_FIN:
        sr_somers_fin_unit(t, f, q)
    elif OP == SR_NARROW:
        sr_narrow_unit(t, f, q)
    elif OP == SR_QUANTILE_CI:
        sr_quantile_ci_unit(t, f, q)
    elif OP == SR_WHOLE:
        sr_whole_unit(t, f, q)
    elif OP == SR_KEPT:
        sr_kept_unit(t, f, q)
    elif OP == SR_MARGIN:
        sr_margin_unit(t, f, q)
