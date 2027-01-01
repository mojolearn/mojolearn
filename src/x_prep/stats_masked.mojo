# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE STATISTICS OF MASKED ARRAYS (lane w1241, 2026-12-31): scipy.stats.mstats, in the prep lane's program model
(x_prep/common.mojo). x_prep/stats_masked_run.mojo and x_prep/stats_masked_entry.mojo stage them. Their op words are rows of
x_prep/stats_nulls.mojo's table (SN_MASKED + MA_*): no kind is added.

A MASKED ARRAY is values and a mask, a float32 word a value, 1 where the value does not count (-1 in the place of the mask's
offset: every value counts). Three things are done with one, and no statistic is written a second time for it:
  FILLED     MA_FILL writes a NaN where the mask is 1. The library's own function then runs with nan_policy='omit', whose NaNs
             are exactly the values that do not count. A NaN that does count is found by MA_TALLY, and its slices answer NaN
             (MA_BLANK)
  SORTED     MA_KEY gives each value the word whose unsigned order is its own (x_prep/stats_transforms.mojo SY_KEY), a NaN that
             counts after every number and a masked value after those. Sorted (x_prep/stats_nulls.mojo SN_MERGE), a line's first
             values are the ones that count: the quantiles, the medians and the trims read a line and how many it has (MA_COUNT
             writes SN_VALID's words)
  WEIGHTED   MA_HELD puts a value that adds nothing where the mask is 1 and MA_WEIGHT makes the weights 1 and 0, so that a sum of
             x_prep/stats_nulls.mojo SN_SUM over the line is the sum over what counts

THE NUMBERS are binary64 words, but for MA_FILL's float32 ones. Every product is pinned (`dmul`), a NaN answer is the one quiet NaN
word. No state, no allocation, no launch."""
from std.memory import bitcast
from x_prep.common import FP, IP, canonical_nan, is_nan, ldi, p, raw, st, sti
from x_prep.stats_measures import _get_d, _put_d, kt_finish, st_put64
from x_prep.stats_summary import SU_BLOCK
from x_prep.stats_transforms import _place_of, _put_raw
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfloor, dfrom_int, dgt, disnan, dle, dlt, dmin,
    dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from core.tails_d64 import d_betainc, d_normal_p, d_stdtrit

comptime MA_FILL = 0
comptime MA_FILL_WIDE = 1
comptime MA_TALLY = 2
comptime MA_WORDS = 3
comptime MA_BLANK = 4
comptime MA_HOLE = 5
comptime MA_KEY = 6
comptime MA_COUNT = 7
comptime MA_UNKEY = 8
comptime MA_BOUND = 9
comptime MA_CUT = 10
comptime MA_HELD = 11
comptime MA_WEIGHT = 12
comptime MA_SPREAD = 13
comptime MA_ENDS = 14
comptime MA_RANK = 15
comptime MA_TIES = 16
comptime MA_RUNS = 17
comptime MA_RUN_TAKE = 18
comptime MA_POSITION = 19
comptime MA_SIGN = 20
comptime MA_FOURTHS = 21
comptime MA_MEDIAN_CI = 22
comptime MA_MEDIAN_ERROR = 23
comptime MA_APART = 24
comptime MA_MEDIANS = 25
comptime MA_HISTOGRAM = 26
comptime MA_GROUPS = 27
comptime MA_JARRETT_FIN = 28
comptime MA_TILE = 29
comptime MA_DAVIS_VAR = 30
comptime MA_LEAVE = 31
comptime MA_LEAVE_TERMS = 32
comptime MA_LEAVE_MIX = 33
comptime MA_LEAVE_FIN = 34
comptime MA_SLOPE = 35
comptime MA_SEASON = 36
comptime MA_SEASON_PAIR = 37
comptime MA_SEASON_COV = 38
comptime MA_SEASON_FIN = 39
comptime MA_SEASON_ALL = 40
comptime MA_ROW = 41
comptime MA_KENDALL = 42
comptime MA_MIDDLE = 43
comptime MA_TRIM_ENDS = 44
comptime MA_NONE = 45
comptime MA_NO_NUMBER = 46
comptime MA_N = 47

#: MA_BOUND's and MA_CUT's FLAGS: a lower / an upper bound, each open (the bound itself is outside) or closed; a NaN is outside
comptime MA_LOW = 1
comptime MA_LOW_OPEN = 2
comptime MA_HIGH = 4
comptime MA_HIGH_OPEN = 8
comptime MA_NAN_OUTSIDE = 16
#: MA_CUT's: the share of a line at that end is rounded to the nearest count (inclusive=False), not down
comptime MA_ROUND_LOW = 2
comptime MA_ROUND_HIGH = 8
#: MA_CUT's: what is cut takes the nearest value kept (winsorize), and is not masked
comptime MA_REPLACE = 32

#: MA_SPREAD's forms: the mean; the variance; its root; the root over a share of the root of the line's length
comptime MA_MEAN = 0
comptime MA_VAR = 1
comptime MA_STD = 2
comptime MA_STDE = 3

#: the key of a masked value (last), of a NaN that counts (before it), and of the least NaN of either
comptime _MASKED = UInt64(0xFFFFFFFFFFFFFFFF)
comptime _MISSING = UInt64(0xFFFFFFFFFFFFFFFE)
comptime _SIGN = UInt64(0x8000000000000000)
#: 5 / 12, 6 / 5 and 1 / 5
comptime _FIVE_TWELFTHS = bitcast[DType.uint64](Float64(0.4166666666666667))
comptime _SIX_FIFTHS = bitcast[DType.uint64](Float64(1.2))
comptime _FIFTH = bitcast[DType.uint64](Float64(0.2))
#: the normal law's quantile at 0.995 (McKean and Schrader)
comptime _Z995 = bitcast[DType.uint64](Float64(2.5758293035489004))


@always_inline
def _masked(f: FP, mask: Int, i: Int) -> Bool:
    """Whether value i does not count (`mask` -1: every one does)."""
    return mask != -1 and raw(f, mask + i) != Float32(0)


# ---------------------------------------------------------------- filled


def ma_fill_unit(t: Int, f: FP, q: IP):
    """q = [X, M, M2, DST]; t = value: a float32 value, NaN where either mask is 1 (M2: the mask of the value it is paired with)."""
    f.unsafe_store(p(q, 3) + t, canonical_nan() if _masked(f, p(q, 1), t) or _masked(f, p(q, 2), t) else raw(f, p(q, 0) + t))


def ma_fill_wide_unit(t: Int, f: FP, q: IP):
    """`ma_fill_unit` of binary64 values."""
    _put_d(f, p(q, 3) + 2 * t, D64_NAN if _masked(f, p(q, 1), t) or _masked(f, p(q, 2), t) else _get_d(f, p(q, 0) + 2 * t))


def ma_tally_unit(t: Int, f: FP, q: IP):
    """q = [X, M, M2, count, WIDE, REC]; t = block: how many of its values count, and how many of those are NaN, two integers. WIDE:
    the values are binary64."""
    var kept = 0
    var missing = 0
    for i in range(t * SU_BLOCK, min(p(q, 3), (t + 1) * SU_BLOCK)):  # one block's values
        if _masked(f, p(q, 1), i) or _masked(f, p(q, 2), i):
            continue
        kept += 1
        if disnan(_get_d(f, p(q, 0) + 2 * i)) if p(q, 4) != 0 else is_nan(raw(f, p(q, 0) + i)):
            missing += 1
    st_put64(f, p(q, 5) + 4 * t, kept)
    st_put64(f, p(q, 5) + 4 * t + 2, missing)


def ma_words_unit(t: Int, f: FP, q: IP):
    """q = [SRC, DST]; t = 32-bit word, moved as an integer."""
    sti(f, p(q, 1) + t, ldi(f, p(q, 0) + t))


def ma_hole_unit(t: Int, f: FP, q: IP):
    """q = [X, M, M2, WIDE, DST]; t = value: NaN (a float32 word) for one that counts and is NaN, else 0."""
    var x_nan = disnan(_get_d(f, p(q, 0) + 2 * t)) if p(q, 3) != 0 else is_nan(raw(f, p(q, 0) + t))
    var here = x_nan and not _masked(f, p(q, 1), t) and not _masked(f, p(q, 2), t)
    f.unsafe_store(p(q, 4) + t, canonical_nan() if here else Float32(0))


def ma_blank_unit(t: Int, f: FP, q: IP):
    """q = [SRC, BAD, BAD2, DST, d]; t = answer: NaN where the word of BAD (or BAD2, unless -1) for its test, t mod d, is NaN."""
    var c = t % p(q, 4)
    var bad = disnan(_get_d(f, p(q, 1) + 2 * c)) or (p(q, 2) != -1 and disnan(_get_d(f, p(q, 2) + 2 * c)))
    _put_d(f, p(q, 3) + 2 * t, D64_NAN if bad else _get_d(f, p(q, 0) + 2 * t))


# ---------------------------------------------------------------- sorted


def ma_key_unit(t: Int, f: FP, q: IP):
    """q = [X, M, KEYS]; t = value: its key (module note SORTED)."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var u = _MASKED
    if deq(x, D64_ZERO):
        x = D64_ZERO  # (-0.0 equals 0.0: one key)
    if not _masked(f, p(q, 1), t):
        u = _MISSING if disnan(x) else (~x if (x & _SIGN) != 0 else (x | _SIGN))
    _put_raw(f, p(q, 2) + 2 * t, u)


@always_inline
def _value_of(u: UInt64) -> D64:
    """The value of a key; NaN for the two that are no number's."""
    if u >= _MISSING:
        return D64_NAN
    return (u & ~_SIGN) if (u & _SIGN) != 0 else ~u


@always_inline
def _keys_below(f: FP, line: Int, n: Int, u: UInt64, past: Bool) -> Int:
    """How many of the n sorted keys at `line` are below u, or (`past`) at most u."""
    var lo = 0
    var hi = n
    while lo < hi:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        var v = _get_d(f, line + 2 * mid)
        if (v <= u) if past else (v < u):
            lo = mid + 1
        else:
            hi = mid
    return lo


def ma_count_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, n, VALID, KEPT]; t = line of sorted keys. VALID, x_prep/stats_nulls.mojo SN_VALID's two words: how many of its
    values count, -1 where one of them is NaN; and 1, or 0 there. KEPT: how many count, the NaNs with them."""
    var n = p(q, 1)
    var line = p(q, 0) + 2 * t * n
    var numbers = _keys_below(f, line, n, _MISSING, False)
    var kept = _keys_below(f, line, n, _MASKED, False)
    sti(f, p(q, 2) + 2 * t, numbers if numbers == kept else -1)
    sti(f, p(q, 2) + 2 * t + 1, 1 if numbers == kept else 0)
    sti(f, p(q, 3) + t, kept)


def ma_unkey_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, DST]; t = value."""
    _put_d(f, p(q, 1) + 2 * t, _value_of(_get_d(f, p(q, 0) + 2 * t)))


def ma_groups_unit(t: Int, f: FP, q: IP):
    """q = [COUNTS, FOUND, MASKED, EXTRA, KEYS, last]; t = place 0 .. last of a line one longer than COUNTS: the t-th of the FOUND counts
    (64-bit integers) as the key of a number, masked past them. The last place holds the count MASKED (a binary64 word) where that is asked for
    (EXTRA) and above 0."""
    var u = _MASKED
    if t < ldi(f, p(q, 1)):
        u = _get_d(f, p(q, 0) + 2 * t)
        u = dfrom_int(Int(u)) | _SIGN
    elif t == p(q, 5) and p(q, 3) != 0:
        var none = dto_int(_get_d(f, p(q, 2)))
        if none > 0:
            u = dfrom_int(none) | _SIGN
    _put_raw(f, p(q, 4) + 2 * t, u)


# ---------------------------------------------------------------- the masks of the trims


def ma_bound_unit(t: Int, f: FP, q: IP):
    """q = [X, M, PAR, FLAGS, DST]; t = value: 1 (a float32 word) where it is masked or outside the bounds of PAR (two binary64
    words). A NaN is inside, or (MA_NAN_OUTSIDE) outside."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var flags = p(q, 3)
    var off = _masked(f, p(q, 1), t)
    if disnan(x):
        off = off or (flags & MA_NAN_OUTSIDE) != 0
    else:
        var low = _get_d(f, p(q, 2))
        var high = _get_d(f, p(q, 2) + 2)
        if (flags & MA_LOW) != 0 and (dlt(x, low) or ((flags & MA_LOW_OPEN) != 0 and deq(x, low))):
            off = True
        if (flags & MA_HIGH) != 0 and (dgt(x, high) or ((flags & MA_HIGH_OPEN) != 0 and deq(x, high))):
            off = True
    st(f, p(q, 4) + t, Float32(1) if off else Float32(0))


@always_inline
def _nearest(x: D64) -> D64:
    """To the nearest integer, a half to the even one (numpy.round)."""
    var low = dfloor(x)
    var part = dsub(x, low)
    if deq(part, D64_HALF):
        var half = dmul(D64_HALF, low)
        return low if deq(dfloor(half), half) else dadd(low, D64_ONE)
    return dadd(low, D64_ONE) if dgt(part, D64_HALF) else low


@always_inline
def _share_of(kept: Int, share: D64, rounded: Bool) -> Int:
    """How many of `kept` values the share is."""
    var many = dmul(share, dfrom_int(kept))
    return min(kept, dto_int(_nearest(many) if rounded else dfloor(many)))


def ma_cut_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, PLACES, n, KEPT, PAR, FLAGS, X, DST, DSTM]; t = c n + i: the value sorted to place i of line c, written where it came
    from. The first of the values that count are cut, the share PAR[0] of them, and the last, the share PAR[1] (MA_LOW, MA_HIGH:
    given): masked, or (MA_REPLACE) set to the nearest value kept. DST: the values (binary64); DSTM: 1 where one does not count."""
    var n = p(q, 2)
    var c = t // n
    var i = t - c * n
    var kept = ldi(f, p(q, 3) + c)
    var flags = p(q, 5)
    var first = _share_of(kept, _get_d(f, p(q, 4)), (flags & MA_ROUND_LOW) != 0) if (flags & MA_LOW) != 0 else 0
    var last = kept
    if (flags & MA_HIGH) != 0:
        last -= _share_of(kept, _get_d(f, p(q, 4) + 2), (flags & MA_ROUND_HIGH) != 0)
    var at = c * n + ldi(f, p(q, 1) + t)
    var value = _get_d(f, p(q, 6) + 2 * at)
    var off = i >= kept
    if not off and (i < first or i >= last):
        if (flags & MA_REPLACE) != 0:
            var near = min(first, kept - 1) if i < first else max(last - 1, 0)
            value = _value_of(_get_d(f, p(q, 0) + 2 * (c * n + near)))
        else:
            off = True
    _put_d(f, p(q, 7) + 2 * at, value)
    st(f, p(q, 8) + at, Float32(1) if off else Float32(0))


# ---------------------------------------------------------------- weighted


def ma_held_unit(t: Int, f: FP, q: IP):
    """q = [X, M, n, CENTRE, DST]; t = c n + i: a value that counts, else its line's word of CENTRE (-1: 0)."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    if _masked(f, p(q, 1), t):
        x = D64_ZERO if p(q, 3) == -1 else _get_d(f, p(q, 3) + 2 * (t // p(q, 2)))
    _put_d(f, p(q, 4) + 2 * t, x)


def ma_weight_unit(t: Int, f: FP, q: IP):
    """q = [M, DST]; t = value: 1 where it counts, else 0."""
    _put_d(f, p(q, 1) + 2 * t, D64_ZERO if _masked(f, p(q, 0), t) else D64_ONE)


def ma_spread_unit(t: Int, f: FP, q: IP):
    """q = [SUM, COUNT, PAR, FORM, DST, n]; t = line: from a line's sum (of its values, or of the squares about their mean) and how
    many count, one of MA_MEAN .. MA_STDE. PAR: ddof, and MA_STDE's share kept (below 0: its divisor is the root of how many count)."""
    var s = _get_d(f, p(q, 0) + 2 * t)
    var many = _get_d(f, p(q, 1) + 2 * t)
    var form = p(q, 3)
    var under = many if form == MA_MEAN else dsub(many, _get_d(f, p(q, 2)))
    var r = ddiv(s, under) if dgt(under, D64_ZERO) else D64_NAN
    if form >= MA_STD:
        r = dsqrt(r)
    if form == MA_STDE:
        var share = _get_d(f, p(q, 2) + 2)
        r = ddiv(r, dsqrt(many) if dlt(share, D64_ZERO) else dmul(share, dsqrt(dfrom_int(p(q, 5)))))
    _put_d(f, p(q, 4) + 2 * t, r)


def ma_ends_unit(t: Int, f: FP, q: IP):
    """q = [MIDDLE, ERROR, Z, DST, total]; t = value: the ends middle - z error, at DST[t], and middle + z error, at DST[total + t]."""
    var middle = _get_d(f, p(q, 0) + 2 * t)
    var width = dmul(_get_d(f, p(q, 2)), _get_d(f, p(q, 1) + 2 * t))
    _put_d(f, p(q, 3) + 2 * t, dsub(middle, width))
    _put_d(f, p(q, 3) + 2 * (p(q, 4) + t), dadd(middle, width))


# ---------------------------------------------------------------- ranks and ties


def ma_rank_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, PLACES, n, KEPT, FILLED, DST]; t = c n + i: the average rank, from 1, of the value sorted to place i, written where it
    came from. A NaN that counts equals nothing: its rank is its place. A masked value: 0, or (FILLED) the mean rank."""
    var n = p(q, 2)
    var c = t // n
    var i = t - c * n
    var line = p(q, 0) + 2 * c * n
    var kept = ldi(f, p(q, 3) + c)
    var u = _get_d(f, p(q, 0) + 2 * t)
    var r = dfrom_int(i + 1)
    if u == _MASKED:
        r = dmul(D64_HALF, dfrom_int(kept + 1)) if p(q, 4) != 0 else D64_ZERO
    elif u != _MISSING:
        r = dmul(D64_HALF, dfrom_int(_keys_below(f, line, kept, u, False) + _keys_below(f, line, kept, u, True) + 1))
    _put_d(f, p(q, 5) + 2 * (c * n + ldi(f, p(q, 1) + t)), r)


def ma_ties_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, n, KEPT, DST]; t = c n + i: how many other values of the line equal the one sorted to place i (over a line their sum is
    that of k (k - 1) over its groups of k equal values); 0 for a masked one."""
    var n = p(q, 1)
    var c = t // n
    var line = p(q, 0) + 2 * c * n
    var u = _get_d(f, p(q, 0) + 2 * t)
    var others = 0
    if u < _MISSING:
        var kept = ldi(f, p(q, 2) + c)
        others = _keys_below(f, line, kept, u, True) - _keys_below(f, line, kept, u, False) - 1
    _put_d(f, p(q, 3) + 2 * t, dfrom_int(others))


def ma_runs_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, n, KEPT, LEAST, DST]; t = place of the one line: 1 (a float32 word) where a run of at least LEAST equal keys begins,
    masked ones left out."""
    var u = _get_d(f, p(q, 0) + 2 * t)
    var first = t < ldi(f, p(q, 2)) and (t == 0 or _get_d(f, p(q, 0) + 2 * (t - 1)) != u)
    var far = t + p(q, 3) - 1
    if first and far > t:
        first = far < ldi(f, p(q, 2)) and _get_d(f, p(q, 0) + 2 * far) == u
    st(f, p(q, 4) + t, Float32(1) if first else Float32(0))


def ma_run_take_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, n, KEPT, STARTS, FOUND, VALUES, COUNTS]; t = run: the value of the t-th run (its first place an int word of STARTS)
    and its length, a 64-bit integer; nothing past FOUND of them."""
    if t >= ldi(f, p(q, 4)):
        return
    var at = ldi(f, p(q, 3) + t)
    var u = _get_d(f, p(q, 0) + 2 * at)
    _put_d(f, p(q, 5) + 2 * t, _value_of(u))
    st_put64(f, p(q, 6) + 2 * t, _keys_below(f, p(q, 0), ldi(f, p(q, 2)), u, True) - at)


def ma_position_unit(t: Int, f: FP, q: IP):
    """q = [PLACES, KEPT, PAR, DST]; t = place of the one line: (i - alpha) / (n + 1 - alpha - beta) of the i-th smallest of the n values
    that count, written where it came from; 0 for a masked one. PAR: alpha, beta."""
    var kept = ldi(f, p(q, 1))
    var r = D64_ZERO
    if t < kept:
        var alpha = _get_d(f, p(q, 2))
        r = ddiv(dsub(dfrom_int(t + 1), alpha), dsub(dsub(dfrom_int(kept + 1), alpha), _get_d(f, p(q, 2) + 2)))
    _put_d(f, p(q, 3) + 2 * ldi(f, p(q, 0) + t), r)


def ma_sign_unit(t: Int, f: FP, q: IP):
    """q = [X, M, DST]; t = value: -1, 0 or 1, 0 where it is masked; NaN for NaN."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var r = D64_ZERO
    if not _masked(f, p(q, 1), t):
        r = D64_NAN if disnan(x) else (D64_ONE if dgt(x, D64_ZERO) else (dneg(D64_ONE) if dlt(x, D64_ZERO) else D64_ZERO))
    _put_d(f, p(q, 2) + 2 * t, r)


# ---------------------------------------------------------------- order statistics


def ma_fourths_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, DST, d]; t = line: the ideal fourths, the lower at DST[t] and the upper at DST[d + t]; NaN below three
    values."""
    var kept = ldi(f, p(q, 2) + 2 * t)
    var low = D64_NAN
    var high = D64_NAN
    if kept >= 3:
        var line = p(q, 0) + 2 * t * p(q, 1)
        var at = dadd(ddiv(dfrom_int(kept), dfrom_int(4)), _FIVE_TWELFTHS)
        var whole = dfloor(at)
        var h = dsub(at, whole)
        var g = dsub(D64_ONE, h)
        var j = dto_int(whole)
        var k = kept - j
        low = dadd(dmul(g, _get_d(f, line + 2 * (j - 1))), dmul(h, _get_d(f, line + 2 * j)))
        high = dadd(dmul(g, _get_d(f, line + 2 * k)), dmul(h, _get_d(f, line + 2 * (k - 1))))
    _put_d(f, p(q, 3) + 2 * t, low)
    _put_d(f, p(q, 3) + 2 * (p(q, 4) + t), high)


def ma_median_ci_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, ALPHA, DST, d]; t = line: Hettmansperger and Sheather's interval of the median, the ends at DST[t] and
    DST[d + t]. k is the binomial law's quantile at alpha / 2 for n fair draws (one lower where the interval of the k-th values holds
    less than 1 - alpha), and each end lies between two order statistics.
    The binomial law's distribution function stands once in the loop: the search's turns come first, then the five values the
    interval reads (one site in an Apple kernel)."""
    var kept = ldi(f, p(q, 2) + 2 * t)
    var low = D64_NAN
    var high = D64_NAN
    if kept >= 1:
        var alpha = _get_d(f, p(q, 3))
        alpha = dmin(alpha, dsub(D64_ONE, alpha))
        var goal = dmul(D64_HALF, alpha)
        var lo = 0  # the search: the least k whose distribution function reaches the goal
        var hi = kept
        var k = 0
        var step = 0
        var upper = D64_ZERO
        var gk = D64_ZERO
        var gkk = D64_ZERO
        while step < 7:  # small-loop(a binary search, then seven values)
            if step == 0 and lo >= hi:
                k = lo
                step = 1
            var at = (lo + hi) // 2
            if step == 1:
                at = kept - k
            elif step == 2:
                at = k - 1
            elif step == 3:
                at = kept - k
            elif step == 4:
                at = k - 1
            elif step == 5:
                at = kept - k - 1
            elif step == 6:
                at = k
            var law = D64_ZERO
            if at >= kept:
                law = D64_ONE
            elif at >= 0:
                law = d_betainc(dfrom_int(kept - at), dfrom_int(at + 1), D64_HALF, D64_HALF)
            if step == 0:
                if dlt(law, goal):
                    lo = at + 1
                else:
                    hi = at
                continue
            if step == 1 or step == 3 or step == 5:
                upper = law
            elif step == 6:
                gkk = dsub(upper, law)
            else:
                gk = dsub(upper, law)
                if step == 2:
                    if dlt(gk, dsub(D64_ONE, alpha)):
                        k -= 1
                    else:
                        step = 4  # (the two values of k are the ones just read)
            step += 1
        if k >= 1 and k < kept:
            var line = p(q, 0) + 2 * t * p(q, 1)
            var share = ddiv(dadd(dsub(gk, D64_ONE), alpha), dsub(gk, gkk))
            var lam = ddiv(dmul(dfrom_int(kept - k), share), dadd(dfrom_int(k), dmul(dfrom_int(kept - 2 * k), share)))
            var rest = dsub(D64_ONE, lam)
            low = dadd(dmul(lam, _get_d(f, line + 2 * k)), dmul(rest, _get_d(f, line + 2 * (k - 1))))
            high = dadd(dmul(lam, _get_d(f, line + 2 * (kept - k - 1))), dmul(rest, _get_d(f, line + 2 * (kept - k))))
    _put_d(f, p(q, 4) + 2 * t, low)
    _put_d(f, p(q, 4) + 2 * (p(q, 5) + t), high)


def ma_median_error_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, DST]; t = line: McKean and Schrader's standard error of the median; NaN for a line too short to have both
    order statistics (below seven values)."""
    var kept = ldi(f, p(q, 2) + 2 * t)
    var r = D64_NAN
    if kept >= 1:
        var nn = dfrom_int(kept)
        var half = dmul(D64_HALF, dadd(nn, D64_ONE))
        var k = dto_int(_nearest(dsub(half, dmul(_Z995, dmul(D64_HALF, dsqrt(nn))))))
        if k >= 1:
            var line = p(q, 0) + 2 * t * p(q, 1)
            r = ddiv(dsub(_get_d(f, line + 2 * (kept - k)), _get_d(f, line + 2 * (k - 1))), dmul(D64_TWO, _Z995))
    _put_d(f, p(q, 3) + 2 * t, r)


def ma_medians_unit(t: Int, f: FP, q: IP):
    """q = [MED, ERR, MED2, ERR2, DST]; t = line: the normal law's upper tail at the medians' distance over its standard error."""
    var one = _get_d(f, p(q, 1) + 2 * t)
    var two = _get_d(f, p(q, 3) + 2 * t)
    var apart = dabs(dsub(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 2) + 2 * t)))
    var w = ddiv(apart, dsqrt(dadd(dmul(one, one), dmul(two, two))))
    _put_d(f, p(q, 4) + 2 * t, D64_NAN if disnan(w) else d_normal_p(w, 2))


def ma_histogram_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, VALID, FOURTHS, POINTS, PM, DST, DSTM, WIDTH, MAKE]; t = point: Rosenblatt's shifted histogram of the one sorted line
    there, over a half width of 1.2 times the ideal fourths' range over the fifth root of n; masked where the point is. MAKE 1, t = 0: that
    half width, at WIDTH, before the points read it."""
    var kept = ldi(f, p(q, 1))
    if p(q, 8) != 0:
        var h = D64_NAN
        if kept >= 3:
            h = ddiv(dmul(_SIX_FIFTHS, dsub(_get_d(f, p(q, 2) + 2), _get_d(f, p(q, 2)))), dpow(dfrom_int(kept), _FIFTH))
        _put_d(f, p(q, 7), h)
        return
    var off = _masked(f, p(q, 4), t)
    var r = D64_NAN
    if kept >= 3 and not off:
        var nn = dfrom_int(kept)
        var x = _get_d(f, p(q, 3) + 2 * t)
        var h = _get_d(f, p(q, 7))
        if not disnan(x):
            var many = _place_of(f, p(q, 0), kept, dadd(x, h), True) - _place_of(f, p(q, 0), kept, dsub(x, h), False)
            r = ddiv(dfrom_int(many), dmul(dmul(D64_TWO, nn), h))
    _put_d(f, p(q, 5) + 2 * t, r)
    st(f, p(q, 6) + t, Float32(1) if off else Float32(0))


# ---------------------------------------------------------------- Harrell and Davis' quantiles: what stands around x_prep/stats_nulls.mojo's


def ma_apart_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, CENTRE, m, DST]; t = (c m + k) n + i: the square of value i of line c about the k-th word of its CENTRE (-1: about
    0, m then 1)."""
    var n = p(q, 1)
    var row = t // n
    var c = row // p(q, 3)
    var x = _get_d(f, p(q, 0) + 2 * (c * n + t - row * n))
    if p(q, 2) != -1:
        x = dsub(x, _get_d(f, p(q, 2) + 2 * row))
    _put_d(f, p(q, 4) + 2 * t, dmul(x, x))


def ma_tile_unit(t: Int, f: FP, q: IP):
    """q = [VALID, m, DST]; t = c m + k: line c's two words of VALID for each of its m probabilities."""
    var c = t // p(q, 1)
    sti(f, p(q, 2) + 2 * t, ldi(f, p(q, 0) + 2 * c))
    sti(f, p(q, 2) + 2 * t + 1, ldi(f, p(q, 0) + 2 * c + 1))


def ma_davis_var_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, VAR, VALID, P, DST, total, BOTH]; t = quantile: the mean, NaN for fewer than two values; and with BOTH, at DST[total +
    t], the variance, which a probability of 0 or 1 does not have."""
    var short = ldi(f, p(q, 2) + 2 * t) < 2
    _put_d(f, p(q, 4) + 2 * t, D64_NAN if short else _get_d(f, p(q, 0) + 2 * t))
    if p(q, 6) != 0:
        var pr = _get_d(f, p(q, 3) + 2 * t)
        var none = short or deq(pr, D64_ZERO) or deq(pr, D64_ONE)
        _put_d(f, p(q, 4) + 2 * (p(q, 5) + t), D64_NAN if none else _get_d(f, p(q, 1) + 2 * t))


def ma_leave_unit(t: Int, f: FP, q: IP):
    """q = [n, VALID, P, DST]; t = r n + i: the distribution function, at the i-th of the n - 1 equal parts of [0, 1], of the beta law that
    weighs Harrell and Davis' quantile P[r] of n - 1 values: shapes n p and n (1 - p). VALID: r's own words."""
    var n = p(q, 0)
    var r = t // n
    var i = t - r * n
    var kept = ldi(f, p(q, 1) + 2 * r)
    var pr = _get_d(f, p(q, 2) + 2 * r)
    var v = D64_NAN
    if kept >= 2 and i < kept and dgt(pr, D64_ZERO) and dlt(pr, D64_ONE):
        var nn = dfrom_int(kept)
        var parts = dfrom_int(kept - 1)
        v = d_betainc(dmul(nn, pr), dmul(nn, dsub(D64_ONE, pr)), ddiv(dfrom_int(i), parts), ddiv(dfrom_int(kept - 1 - i), parts))
    _put_d(f, p(q, 3) + 2 * t, v)


def ma_leave_terms_unit(t: Int, f: FP, q: IP):
    """q = [CDF, SORTED, n, m, VALID, ONE, TWO]; t = r n + i, r = c m + k: the i-th weight times line c's value i (ONE) and times its value i
    + 1 (TWO): what it adds to the quantile when the value left out stands after, or before, it. 0 past the last weight."""
    var n = p(q, 2)
    var r = t // n
    var i = t - r * n
    var one = D64_ZERO
    var two = D64_ZERO
    if i + 1 < ldi(f, p(q, 4) + 2 * r):
        var w = dsub(_get_d(f, p(q, 0) + 2 * (t + 1)), _get_d(f, p(q, 0) + 2 * t))
        var line = p(q, 1) + 2 * (r // p(q, 3)) * n
        one = dmul(w, _get_d(f, line + 2 * i))
        two = dmul(w, _get_d(f, line + 2 * (i + 1)))
    _put_d(f, p(q, 5) + 2 * t, one)
    _put_d(f, p(q, 6) + 2 * t, two)


def ma_leave_mix_unit(t: Int, f: FP, q: IP):
    """q = [CUM_ONE, CUM_TWO, n, VALID, DST]; t = r n + j: the quantile without value j: the first j terms of ONE and the terms of TWO
    from the j-th on. 0 past the line's values."""
    var n = p(q, 2)
    var r = t // n
    var j = t - r * n
    var v = D64_ZERO
    if j < ldi(f, p(q, 3) + 2 * r):
        v = _get_d(f, p(q, 1) + 2 * (r * n + n - 1))
        if j > 0:
            v = dadd(_get_d(f, p(q, 0) + 2 * (t - 1)), dsub(v, _get_d(f, p(q, 1) + 2 * (t - 1))))
    _put_d(f, p(q, 4) + 2 * t, v)


def ma_leave_fin_unit(t: Int, f: FP, q: IP):
    """q = [SQUARES, VALID, DST]; t = quantile: the jackknife's standard error, the root of (n - 1) / n times the squares about the mean."""
    var kept = ldi(f, p(q, 1) + 2 * t)
    var r = D64_NAN
    if kept >= 2:
        r = dsqrt(dmul(ddiv(_get_d(f, p(q, 0) + 2 * t), dfrom_int(kept)), dfrom_int(kept - 1)))
    _put_d(f, p(q, 2) + 2 * t, r)


def ma_jarrett_fin_unit(t: Int, f: FP, q: IP):
    """q = [ONE, TWO, nb, DST]; t = quantile: the root of the second moment less the square of the first, each the sum of its blocks
    (x_prep/stats_nulls.mojo `sn_jarrett_unit`'s, over the sorted values and over their squares)."""
    var nb = p(q, 2)
    var one = D64_ZERO
    var two = D64_ZERO
    for b in range(nb):  # the blocks
        one = dadd(one, _get_d(f, p(q, 0) + 2 * (t * nb + b)))
        two = dadd(two, _get_d(f, p(q, 1) + 2 * (t * nb + b)))
    var rest = dsub(two, dmul(one, one))
    _put_d(f, p(q, 3) + 2 * t, dsqrt(D64_ZERO if dlt(rest, D64_ZERO) else rest))


# ---------------------------------------------------------------- seasons


def ma_slope_unit(t: Int, f: FP, q: IP):
    """q = [X, M, n, width, DST, DSTM]; t = c width + e: the slope of the e-th pair i < j of line c's n values, one apart a step, pairs in
    the order of i; masked where either value is."""
    var n = p(q, 2)
    var width = p(q, 3)
    var c = t // width
    var e = t - c * width
    var lo = 0  # the largest i whose pairs begin at or before e: i (2 n - i - 1) / 2 of them stand before
    var hi = n - 1
    while hi - lo > 1:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        if mid * (2 * n - mid - 1) // 2 <= e:
            lo = mid
        else:
            hi = mid
    var i = lo
    var j = i + 1 + e - i * (2 * n - i - 1) // 2
    var off = _masked(f, p(q, 1), c * n + i) or _masked(f, p(q, 1), c * n + j)
    var apart = dsub(_get_d(f, p(q, 0) + 2 * (c * n + j)), _get_d(f, p(q, 0) + 2 * (c * n + i)))
    _put_d(f, p(q, 4) + 2 * t, ddiv(apart, dfrom_int(j - i)))
    st(f, p(q, 5) + t, Float32(1) if off else Float32(0))


@always_inline
def _way(a: D64, b: D64) -> Int:
    """The sign of b - a, 0 beside a NaN."""
    return 1 if dlt(a, b) else (-1 if dlt(b, a) else 0)


def ma_season_unit(t: Int, f: FP, q: IP):
    """q = [X, M, n, DST]; t = c n + i: how many later values of season c are above value i, less how many are below it."""
    var n = p(q, 2)
    var c = t // n
    var s = 0
    if not _masked(f, p(q, 1), t):
        var x = _get_d(f, p(q, 0) + 2 * t)
        for k in range(t + 1, (c + 1) * n):  # the later values
            if not _masked(f, p(q, 1), k):
                s += _way(x, _get_d(f, p(q, 0) + 2 * k))
    _put_d(f, p(q, 3) + 2 * t, dfrom_int(s))


def ma_season_pair_unit(t: Int, f: FP, q: IP):
    """q = [X, M, RANKS, n, m, DST, PRODUCTS]; t = (g m + h) n + i: over the later years, the sign of the product of the changes of
    seasons g and h since year i, summed; and 4 times the product of both seasons' ranks of year i."""
    var n = p(q, 3)
    var m = p(q, 4)
    var cell = t // n
    var i = t - cell * n
    var g = (cell // m) * n
    var h = (cell % m) * n
    var s = 0
    if not _masked(f, p(q, 1), g + i) and not _masked(f, p(q, 1), h + i):
        var x = _get_d(f, p(q, 0) + 2 * (g + i))
        var y = _get_d(f, p(q, 0) + 2 * (h + i))
        for k in range(i + 1, n):  # the later years
            if not _masked(f, p(q, 1), g + k) and not _masked(f, p(q, 1), h + k):
                s += _way(x, _get_d(f, p(q, 0) + 2 * (g + k))) * _way(y, _get_d(f, p(q, 0) + 2 * (h + k)))
    _put_d(f, p(q, 5) + 2 * t, dfrom_int(s))
    _put_d(f, p(q, 6) + 2 * t, dmul(dfrom_int(4), dmul(_get_d(f, p(q, 2) + 2 * (g + i)), _get_d(f, p(q, 2) + 2 * (h + i)))))


def ma_season_cov_unit(t: Int, f: FP, q: IP):
    """q = [K, PRODUCTS, KEPT, n, m, DST]; t = g m + h: the covariance of seasons g and h's statistics (Hirsch and Slack 1984)."""
    var m = p(q, 4)
    var both = dmul(dfrom_int(ldi(f, p(q, 2) + t // m) + 1), dfrom_int(ldi(f, p(q, 2) + t % m) + 1))
    var s = dadd(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 1) + 2 * t))
    _put_d(f, p(q, 5) + 2 * t, ddiv(dsub(s, dmul(dfrom_int(p(q, 3)), both)), dfrom_int(3)))


@always_inline
def _score_of(s: D64, variance: D64) -> D64:
    """The standard score of a sum of signs, one nearer to 0."""
    var z = ddiv(dsub(dabs(s), D64_ONE), dsqrt(variance))
    return z if dgt(s, D64_ZERO) else (dneg(z) if dlt(s, D64_ZERO) else D64_ZERO)


def ma_season_fin_unit(t: Int, f: FP, q: IP):
    """q = [S, TIES, KEPT, COV, m, TAU, PV, PAIRS, Z, VAR]; t = season: its tau, its p-value, the pairs its tau divides by, its score
    and its statistic's variance."""
    var many = ldi(f, p(q, 2) + t)
    var pairs = dmul(dfrom_int(many), dfrom_int(many - 1))
    var under = dmul(D64_HALF, dsqrt(dmul(pairs, dsub(pairs, _get_d(f, p(q, 1) + 2 * t)))))
    var s = _get_d(f, p(q, 0) + 2 * t)
    var variance = _get_d(f, p(q, 3) + 2 * (t * p(q, 4) + t))
    var z = _score_of(s, variance)
    _put_d(f, p(q, 9) + 2 * t, variance)
    _put_d(f, p(q, 5) + 2 * t, ddiv(s, under))
    _put_d(f, p(q, 6) + 2 * t, D64_NAN if disnan(z) else d_normal_p(z, 0))
    _put_d(f, p(q, 7) + 2 * t, under)
    _put_d(f, p(q, 8) + 2 * t, z)


def ma_season_all_unit(t: Int, f: FP, q: IP):
    """q = [S, PAIRS, Z, SQUARES, TIES, KEPT, COV, VARIANCES, m, DST]; t = which of the six numbers over every season: 0 tau, 1 tau over the
    seasons' own pairs, 2 the p-value of independent seasons, 3 of dependent ones, 4 the total chi square, 5 the trend's. S, PAIRS, Z,
    SQUARES, TIES, COV, VARIANCES: the sums over the seasons; KEPT: how many values count."""
    var s = _get_d(f, p(q, 0))
    var r: D64
    if t == 0:
        var many = ldi(f, p(q, 5))
        var pairs = dmul(dfrom_int(many), dfrom_int(many - 1))
        r = ddiv(s, dmul(D64_HALF, dsqrt(dmul(pairs, dsub(pairs, _get_d(f, p(q, 4)))))))
    elif t == 1:
        r = ddiv(s, _get_d(f, p(q, 1)))
    elif t <= 3:
        var z = _score_of(s, _get_d(f, p(q, 7) if t == 2 else p(q, 6)))
        r = D64_NAN if disnan(z) else d_normal_p(z, 0)
    elif t == 4:
        r = _get_d(f, p(q, 3))
    else:
        var z = _get_d(f, p(q, 2))
        r = ddiv(dmul(z, z), dfrom_int(p(q, 8)))
    _put_d(f, p(q, 9) + 2 * t, r)


# ---------------------------------------------------------------- argstoarray, obrientransform


def ma_row_unit(t: Int, f: FP, q: IP):
    """q = [X, M, n, DST, DSTM, first, step, FINITE]; t = place of a row (or, by `step`, a column) of DST: value t of a sample of n
    values, masked past them, where its own mask is 1, and (FINITE) where it is no finite number. A place without a value holds 0."""
    var at = p(q, 5) + t * p(q, 6)
    var x = D64_ZERO
    var off = True
    if t < p(q, 2):
        x = _get_d(f, p(q, 0) + 2 * t)
        off = _masked(f, p(q, 1), t) or (p(q, 7) != 0 and disnan(dsub(x, x)))
    _put_d(f, p(q, 3) + 2 * at, x)
    st(f, p(q, 4) + at, Float32(1) if off else Float32(0))


# ---------------------------------------------------------------- kendalltau, trimmed_mean_ci


def ma_kendall_unit(t: Int, f: FP, q: IP):
    """x_prep/stats_measures.mojo `kt_finish` over the pairs that are not masked."""
    kt_finish[True](t, f, q)


def ma_middle_unit(t: Int, f: FP, q: IP):
    """q = [RX, RY, n, KEPT, DST]; t = s n + i: 1 where the i-th pair's ranks lie on one side of the mean rank (s = 0), or on two (s = 1),
    else 0; 0 for a masked pair, whose rank is 0."""
    var n = p(q, 2)
    var i = t % n
    var rank = _get_d(f, p(q, 0) + 2 * i)
    var here = 0
    if dgt(rank, D64_ZERO):
        var middle = dmul(D64_HALF, dfrom_int(ldi(f, p(q, 3)) + 1))
        here = _way(middle, rank) * _way(middle, _get_d(f, p(q, 1) + 2 * i))
    _put_d(f, p(q, 4) + 2 * t, D64_ONE if here == (1 if t < n else -1) else D64_ZERO)


def ma_trim_ends_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, COUNT, ERROR, LEVEL, DST, total]; t = line: the trimmed mean less, at DST[t], and plus, at DST[total + t], its error times
    Student's quantile at LEVEL on one degree of freedom fewer than the COUNT of the values the trim leaves."""
    var middle = _get_d(f, p(q, 0) + 2 * t)
    var free = dsub(_get_d(f, p(q, 1) + 2 * t), D64_ONE)
    var width = dmul(d_stdtrit(free, _get_d(f, p(q, 3))), _get_d(f, p(q, 2) + 2 * t))
    _put_d(f, p(q, 4) + 2 * t, dsub(middle, width))
    _put_d(f, p(q, 4) + 2 * (p(q, 5) + t), dadd(middle, width))


# ---------------------------------------------------------------- the masks of the answers


def ma_none_unit(t: Int, f: FP, q: IP):
    """q = [COUNT, DDOF, DST]; t = line: 1 (a float32 word), the answer's mask, where no value counts, or no more than DDOF do."""
    var many = _get_d(f, p(q, 0) + 2 * t)
    var none = not dgt(many, D64_ZERO) or not dgt(many, _get_d(f, p(q, 1)))
    st(f, p(q, 2) + t, Float32(1) if none else Float32(0))


def ma_no_number_unit(t: Int, f: FP, q: IP):
    """q = [X, DST]; t = answer: 1 (a float32 word), its mask, where it is NaN."""
    st(f, p(q, 1) + t, Float32(1) if disnan(_get_d(f, p(q, 0) + 2 * t)) else Float32(0))


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_ma_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == MA_FILL:
        ma_fill_unit(t, f, q)
    elif OP == MA_FILL_WIDE:
        ma_fill_wide_unit(t, f, q)
    elif OP == MA_TALLY:
        ma_tally_unit(t, f, q)
    elif OP == MA_WORDS:
        ma_words_unit(t, f, q)
    elif OP == MA_BLANK:
        ma_blank_unit(t, f, q)
    elif OP == MA_HOLE:
        ma_hole_unit(t, f, q)
    elif OP == MA_KEY:
        ma_key_unit(t, f, q)
    elif OP == MA_COUNT:
        ma_count_unit(t, f, q)
    elif OP == MA_UNKEY:
        ma_unkey_unit(t, f, q)
    elif OP == MA_BOUND:
        ma_bound_unit(t, f, q)
    elif OP == MA_CUT:
        ma_cut_unit(t, f, q)
    elif OP == MA_HELD:
        ma_held_unit(t, f, q)
    elif OP == MA_WEIGHT:
        ma_weight_unit(t, f, q)
    elif OP == MA_SPREAD:
        ma_spread_unit(t, f, q)
    elif OP == MA_ENDS:
        ma_ends_unit(t, f, q)
    elif OP == MA_RANK:
        ma_rank_unit(t, f, q)
    elif OP == MA_TIES:
        ma_ties_unit(t, f, q)
    elif OP == MA_RUNS:
        ma_runs_unit(t, f, q)
    elif OP == MA_RUN_TAKE:
        ma_run_take_unit(t, f, q)
    elif OP == MA_POSITION:
        ma_position_unit(t, f, q)
    elif OP == MA_SIGN:
        ma_sign_unit(t, f, q)
    elif OP == MA_FOURTHS:
        ma_fourths_unit(t, f, q)
    elif OP == MA_MEDIAN_CI:
        ma_median_ci_unit(t, f, q)
    elif OP == MA_MEDIAN_ERROR:
        ma_median_error_unit(t, f, q)
    elif OP == MA_APART:
        ma_apart_unit(t, f, q)
    elif OP == MA_MEDIANS:
        ma_medians_unit(t, f, q)
    elif OP == MA_HISTOGRAM:
        ma_histogram_unit(t, f, q)
    elif OP == MA_JARRETT_FIN:
        ma_jarrett_fin_unit(t, f, q)
    elif OP == MA_TILE:
        ma_tile_unit(t, f, q)
    elif OP == MA_DAVIS_VAR:
        ma_davis_var_unit(t, f, q)
    elif OP == MA_LEAVE:
        ma_leave_unit(t, f, q)
    elif OP == MA_LEAVE_TERMS:
        ma_leave_terms_unit(t, f, q)
    elif OP == MA_LEAVE_MIX:
        ma_leave_mix_unit(t, f, q)
    elif OP == MA_LEAVE_FIN:
        ma_leave_fin_unit(t, f, q)
    elif OP == MA_SLOPE:
        ma_slope_unit(t, f, q)
    elif OP == MA_SEASON:
        ma_season_unit(t, f, q)
    elif OP == MA_SEASON_PAIR:
        ma_season_pair_unit(t, f, q)
    elif OP == MA_SEASON_COV:
        ma_season_cov_unit(t, f, q)
    elif OP == MA_SEASON_FIN:
        ma_season_fin_unit(t, f, q)
    elif OP == MA_SEASON_ALL:
        ma_season_all_unit(t, f, q)
    elif OP == MA_ROW:
        ma_row_unit(t, f, q)
    elif OP == MA_GROUPS:
        ma_groups_unit(t, f, q)
    elif OP == MA_KENDALL:
        ma_kendall_unit(t, f, q)
    elif OP == MA_MIDDLE:
        ma_middle_unit(t, f, q)
    elif OP == MA_TRIM_ENDS:
        ma_trim_ends_unit(t, f, q)
    elif OP == MA_NONE:
        ma_none_unit(t, f, q)
    elif OP == MA_NO_NUMBER:
        ma_no_number_unit(t, f, q)
