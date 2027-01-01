# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE LOCATION, SCALE AND SLOPE TESTS (lane w765, 2026-12-23): scipy.stats
`ttest_ind_from_stats`, `quantile_test`, `median_test`, `brunnermunzel`, `mood`, `ansari`, `linregress`,
`pointbiserialr`, `theilslopes`, `siegelslopes`, `contingency.expected_freq` and `contingency.association`, in the prep
lane's program model (x_prep/common.mojo). x_prep/stats_pairs_entry.mojo stages them. Their op words are further rows of
the summary statistics' kind of the stage table (x_prep/stats_summary.mojo, x_prep/stage_split.mojo): no kind is added.

ONE BODY EACH (AGENTS.md "One body per operation"; what these units call, or the entry stages, and never copies):
  the counts within a limit         x_prep/stats_summary.mojo `_fold` (quantile_test's two)
  the sort and the exact ranks      THE RANK of x_prep/sc_prep.mojo and its `_rank_before`
  the median                        x_prep/order_quantile.mojo SP_ORDER_QUANTILE
  the contingency table             x_prep/stats_measures.mojo SM_CT_* (chi2_contingency's), staged by its own function
  the tails                         core/tails_d64.mojo; the binomial's core/discrete_d64.mojo; r's `_pearson_p`
What is new: the sums over pairs, the rank sums of Brunner and Munzel, Mood, and Ansari and Bradley, the exact null of
the last, the slopes of all pairs and the finishing formulas.

EXACT INTEGERS. With LESS and UPTO the pooled values below a value and up to it, its average rank is
(LESS + UPTO + 1) / 2, so its distance from the middle rank (N + 1) / 2 is (LESS + UPTO - N) / 2: every rank term below is
an integer over 2, 4 or 12, summed exactly (two words where a sum can pass 2^63), and a statistic is formed from the sum's
distance from its expectation.

A PLACEMENT. Brunner and Munzel's statistic needs, of each value of one sample, its pooled rank less its rank in its own
sample: the values of the other sample below it plus half the equal ones, (LESS + UPTO) / 2 in the other sample alone.

THE PAIRS OF A LINE. The n (n - 1) / 2 pairs of n values are walked as i with i + k (mod n) for k = 1 .. n / 2 (half a
turn for an even n): pair t is i = t mod n, k = t div n + 1, no square root.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import F32_MAX, FP, IP, p, ld, raw, ldi, is_nan, canonical_nan
from x_prep.sc_prep import _rank_before, _rank_order
from x_prep.stats_measures import _carry, _get_d, _mul2_add, _pearson_p, _put_d, _two_word, st_get64, st_put64
from x_prep.stats_summary import SU_BLOCK, SU_REC
from core.prep_stage_words import SV_BASE
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, dadd, dsub, dmul, ddiv, dsqrt, disnan, dlt, dgt, deq, dneg,
    dfrom_int, dfrom_f32, dto_f32, dto_int, dfloor, dmin, dmax,
)
from std.sys.info import is_apple_gpu
from core.discrete_d64 import DISC_BINOM, disc_tail_side
from core.tails_d64 import d_normal_p, d_student_p, D_TAIL_LESS, D_TAIL_GREATER
from checks.numerics import ftz

comptime SV_COUNT_MISSING = SV_BASE + 0
comptime SV_T_STATS = SV_BASE + 1
comptime SV_QUANTILE = SV_BASE + 2
comptime SV_SIDES = SV_BASE + 3
comptime SV_TABLE = SV_BASE + 4
comptime SV_PLACEMENTS = SV_BASE + 5
comptime SV_BRUNNER = SV_BASE + 6
comptime SV_MOOD_SUM = SV_BASE + 7
comptime SV_ANSARI_SUM = SV_BASE + 8
comptime SV_MOOD = SV_BASE + 9
comptime SV_ANSARI = SV_BASE + 10
comptime SV_AB_START = SV_BASE + 11
comptime SV_AB_STEP = SV_BASE + 12
comptime SV_PAIR_SUM = SV_BASE + 13
comptime SV_PAIR_MEAN = SV_BASE + 14
comptime SV_PAIR_CROSS = SV_BASE + 15
comptime SV_LINREGRESS = SV_BASE + 16
comptime SV_POINTBISERIAL = SV_BASE + 17
comptime SV_PAIR_MASK = SV_BASE + 18
comptime SV_SLOPE_PAIRS = SV_BASE + 19
comptime SV_SLOPE_ROWS = SV_BASE + 20
comptime SV_RESIDUAL = SV_BASE + 21
comptime SV_TIE_SUM = SV_BASE + 22
comptime SV_THEIL = SV_BASE + 23
comptime SV_SIEGEL = SV_BASE + 24
comptime SV_ANSARI_EXACT = SV_BASE + 25
comptime SV_N = 26

#: ansari's 'auto': the exact null for samples of fewer values than this (SciPy's rule)
comptime SV_AB_AUTO = 55

#: 64-bit words of one rank-sum record: values of the first sample, of the second, two exact sums (hi, lo each), a
#: binary64 tie sum, the values that tie with another
comptime SV_RANK_REC = 8
#: 64-bit words of one placement record: the values, the sum of twice the placements less the other sample's size, the
#: sum of its square (hi, lo), its smallest and largest
comptime SV_PLACE_REC = 6
#: 64-bit words of one pair record: the pairs, the pairs with a NaN, three binary64 sums
comptime SV_PAIR_REC = 5
#: SciPy's TINY of linregress: no zero division at r = 1 or -1
comptime _TINY20 = UInt64(0x3BC79CA10C924223)  # 1e-20


# ---------------------------------------------------------------- t tests


def sv_t_stats_unit(t: Int, f: FP, q: IP):
    """q = [ARGS, count, EQUAL, ALT, STAT, PV]; t = test. ttest_ind_from_stats: ARGS holds the six arguments one after the
    other, `count` binary64 words each: mean1, std1, nobs1, mean2, std2, nobs2. Student's test with the pooled variance
    (a sample of one observation adds nothing to it), or Welch's."""
    var at = p(q, 0) + 2 * t
    var step = 2 * p(q, 1)
    var s1 = _get_d(f, at + step)
    var n1 = _get_d(f, at + 2 * step)
    var s2 = _get_d(f, at + 4 * step)
    var n2 = _get_d(f, at + 5 * step)
    var v1 = dmul(s1, s1)
    var v2 = dmul(s2, s2)
    var df: D64
    var denom: D64
    var m1 = dsub(n1, D64_ONE)
    var m2 = dsub(n2, D64_ONE)
    if p(q, 2) != 0:
        df = dadd(m1, m2)
        var pooled = dadd(D64_ZERO if deq(n1, D64_ONE) else dmul(m1, v1), D64_ZERO if deq(n2, D64_ONE) else dmul(m2, v2))
        denom = dsqrt(dmul(ddiv(pooled, df), dadd(ddiv(D64_ONE, n1), ddiv(D64_ONE, n2))))
    else:
        var a = ddiv(v1, n1)
        var b = ddiv(v2, n2)
        var both = dadd(a, b)
        df = ddiv(dmul(both, both), dadd(ddiv(dmul(a, a), m1), ddiv(dmul(b, b), m2)))
        if disnan(df):
            df = D64_ONE  # no variance: any number does (SciPy's rule)
        denom = dsqrt(both)
    var stat = ddiv(dsub(_get_d(f, at), _get_d(f, at + 3 * step)), denom)
    _put_d(f, p(q, 4) + 2 * t, stat)
    _put_d(f, p(q, 5) + 2 * t, d_student_p(stat, df, p(q, 3)))


# ---------------------------------------------------------------- quantile_test, median_test


@always_inline
def _sign_tail(leg: Int, low_at: D64, high_at: D64, nn: D64, prob: D64) -> D64:
    """The binomial law's lower tail at `low_at` (leg 0) or its upper tail at `high_at` (leg 1), nn trials of probability `prob`:
    ONE BODY of the sign test's read (lane w961)."""
    return disc_tail_side[DISC_BINOM](high_at if leg == 1 else low_at, nn, prob, D64_ZERO, leg == 1)


@always_inline
def sign_tails[ONE_SITE: Bool](low_at: D64, high_at: D64, nn: D64, prob: D64, alt: Int) -> SIMD[DType.uint64, 2]:
    """(the lower tail at `low_at`, the upper tail at `high_at`) of the binomial law for `sv_quantile_unit`, 0 for the one a
    one-sided alternative does not read (it is not formed: audit w953d). The reads are `_sign_tail`'s: in an Apple kernel
    (ONE_SITE) two turns at one site with the side a word and the bounds read at run time (each is the incomplete beta, some
    530,000 instructions a site there: lane w953 round 5); on every other column two calls with the leg written out, the
    same calls on the same operands. checks/native_tests/one_site_forms.mojo runs both on the host."""
    var low = D64_ZERO
    var high = D64_ZERO
    comptime if ONE_SITE:
        var from_leg = 1 if alt == D_TAIL_LESS else 0
        var past_leg = 1 if alt == D_TAIL_GREATER else 2
        for leg in range(from_leg, past_leg):  # small-loop(the lower tail at `upto`, then the upper one at `below` - 1)
            var tail = _sign_tail(leg, low_at, high_at, nn, prob)
            if leg == 1:
                high = tail
            else:
                low = tail
    else:
        if alt != D_TAIL_LESS:
            low = _sign_tail(0, low_at, high_at, nn, prob)
        if alt != D_TAIL_GREATER:
            high = _sign_tail(1, low_at, high_at, nn, prob)
    return SIMD[DType.uint64, 2](low, high)


def sv_quantile_unit(t: Int, f: FP, q: IP):
    """q = [UPTO, BELOW, nb, n, PROB, ALT, STAT, TYPE, PV]; t = line. quantile_test from two counts of `_fold` (the values
    up to q, the values below q): T1 and T2, and the binomial tails of n trials of probability PROB (Conover 3.2). NaN
    for a line holding a NaN, or a PROB outside (0, 1)."""
    var nb = p(q, 2)
    var upto = 0
    var below = 0
    var nans = 0
    for b in range(nb):  # the line's blocks
        var at = 2 * SU_REC * (t * nb + b)
        upto += st_get64(f, p(q, 0) + at)
        nans += st_get64(f, p(q, 0) + at + 2)
        below += st_get64(f, p(q, 1) + at)
    var prob = _get_d(f, p(q, 4))
    var stat = D64_NAN
    var which = D64_NAN
    var pv = D64_NAN
    if nans == 0 and dgt(prob, D64_ZERO) and dlt(prob, D64_ONE):
        var nn = dfrom_int(p(q, 3))
        var alt = p(q, 5)
        var low_at = dfrom_int(upto)
        var high_at = dfrom_int(below - 1)
        var tails: SIMD[DType.uint64, 2]
        comptime if is_apple_gpu():
            tails = sign_tails[True](low_at, high_at, nn, prob, alt)
        else:
            tails = sign_tails[False](low_at, high_at, nn, prob, alt)
        var low = tails[0]
        var high = tails[1]
        var second = alt == D_TAIL_LESS or (alt != D_TAIL_GREATER and dgt(low, high))
        stat = dfrom_int(below if second else upto)
        which = D64_TWO if second else D64_ONE
        pv = high if second else low
        if alt != D_TAIL_LESS and alt != D_TAIL_GREATER:
            pv = dmin(dmul(D64_TWO, pv), D64_ONE)
    _put_d(f, p(q, 6) + 2 * t, stat)
    _put_d(f, p(q, 7) + 2 * t, which)
    _put_d(f, p(q, 8) + 2 * t, pv)


def sv_sides_unit(t: Int, f: FP, q: IP):
    """q = [POOL, SEG, MEDIAN, REC]; t = segment of the pool (its sample, first and one past the last position). The values
    above the grand median, below it, equal to it and the NaNs: four integers."""
    var seg = p(q, 1) + 3 * t
    var centre = ld(f, p(q, 2))
    var above = 0
    var below = 0
    var same = 0
    var nans = 0
    for i in range(ldi(f, seg + 1), ldi(f, seg + 2)):  # one segment's values
        var v = raw(f, p(q, 0) + i)
        if is_nan(v):
            nans += 1
        elif ftz(v) > centre:
            above += 1
        elif ftz(v) < centre:
            below += 1
        else:
            same += 1
    var rec = p(q, 3) + 8 * t
    st_put64(f, rec, above)
    st_put64(f, rec + 2, below)
    st_put64(f, rec + 4, same)
    st_put64(f, rec + 6, nans)


def sv_table_unit(t: Int, f: FP, q: IP):
    """q = [REC, SEG, nseg, k, TIES, OUT, CELLS]; t = w k + j. Sample j's count over its segments, an integer: w = 0 above
    the median, 1 below it, 2 the NaNs. The values equal to it are counted above (TIES 1), below (TIES 0) or nowhere (TIES
    2). The first two rows are the contingency table, written to CELLS too, in float32."""
    var k = p(q, 3)
    var w = t // k
    var j = t - w * k
    var word = 3 if w == 2 else w
    var ties = p(q, 4)
    var equal = (w == 0 and ties == 1) or (w == 1 and ties == 0)
    var total = 0
    for u in range(p(q, 2)):  # the segments
        if ldi(f, p(q, 1) + 3 * u) == j:
            total += st_get64(f, p(q, 0) + 8 * u + 2 * word)
            if equal:
                total += st_get64(f, p(q, 0) + 8 * u + 4)
    st_put64(f, p(q, 5) + 2 * t, total)
    if w < 2:
        f.unsafe_store(p(q, 6) + t, Float32(total))


# ---------------------------------------------------------------- brunnermunzel


def sv_placements_unit(t: Int, f: FP, q: IP):
    """q = [A, na, nb, B, nB, PAIRS, START, REC]; t = c nb + b. Over block b of line c of sample A, twice each value's
    placement among line c of the m values of sample B (PAIRS its sorted chunks, START its count), less m: the record of
    the module constants, exact integers."""
    var na = p(q, 1)
    var nb = p(q, 2)
    var wide = p(q, 4)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + c * na
    var kb = p(q, 3) + c * wide
    var pairs = p(q, 5) + 2 * c * wide
    var m = ldi(f, p(q, 6) + 2 * c + 1)
    var cnt = 0
    var total = 0
    var hi_ = 0
    var lo_ = 0
    var least = m
    var most = -m
    for i in range(b * SU_BLOCK, min(na, (b + 1) * SU_BLOCK)):  # one block's values
        var v = ld(f, at + i)
        if is_nan(v):
            continue
        var w = UInt64(_rank_order(v, False)) << 32
        var e = (_rank_before(f, kb, -1, 0, pairs, wide, UInt64(0), w)
                 + _rank_before(f, kb, -1, 0, pairs, wide, UInt64(0), w | UInt64(0xFFFFFFFF)) - m)
        cnt += 1
        total += e
        _mul2_add(abs(e), abs(e), hi_, lo_)
        least = min(least, e)
        most = max(most, e)
    _carry(hi_, lo_)
    var rec = p(q, 7) + 2 * SV_PLACE_REC * t
    st_put64(f, rec, cnt)
    st_put64(f, rec + 2, total)
    st_put64(f, rec + 4, hi_)
    st_put64(f, rec + 6, lo_)
    st_put64(f, rec + 8, least)
    st_put64(f, rec + 10, most)


@always_inline
def _placement_moments(f: FP, rec: Int, nb: Int, mut cnt: Int) -> SIMD[DType.uint64, 2]:
    """(the mean of e, the variance of e with divisor n - 1) of a line's placement records, e twice the placement less the
    other sample's size; the variance exactly 0 where every e is the same."""
    var total = 0
    var hi_ = 0
    var lo_ = 0
    var least = st_get64(f, rec + 8)
    var most = st_get64(f, rec + 10)
    cnt = 0
    for b in range(nb):  # the line's blocks
        var at = rec + 2 * SV_PLACE_REC * b
        var n = st_get64(f, at)
        if n == 0:
            continue
        if cnt == 0:
            least = st_get64(f, at + 8)
            most = st_get64(f, at + 10)
        cnt += n
        total += st_get64(f, at + 2)
        hi_ += st_get64(f, at + 4)
        lo_ += st_get64(f, at + 6)
        least = min(least, st_get64(f, at + 8))
        most = max(most, st_get64(f, at + 10))
    _carry(hi_, lo_)
    var nn = dfrom_int(cnt)
    var mean = ddiv(dfrom_int(total), nn)
    var spread = D64_ZERO
    if least != most:
        spread = dsub(_two_word(hi_, lo_), dmul(mean, dfrom_int(total)))
    return SIMD[DType.uint64, 2](mean, ddiv(spread, dfrom_int(cnt - 1)))


def sv_brunner_unit(t: Int, f: FP, q: IP):
    """q = [RECX, nbx, RECY, nby, nx, ny, OMIT, NORMAL, ALT, STAT, PV, FLAG]; t = test (FLAG[t] = 1, a float32 word, where
    Student's degrees of freedom are 0 / 0: SciPy warns). Brunner and Munzel's statistic
    nx ny (R_y - R_x) / ((nx + ny) sqrt(nx Sx + ny Sy)) from the placements' means and variances (R_x the mean pooled rank:
    the mean placement plus (nx + 1) / 2), and its p-value under Student's t with Welch's degrees of freedom or (NORMAL) the
    normal distribution: the alternative speaks of -W."""
    var nx = 0
    var ny = 0
    var mx = _placement_moments(f, p(q, 0) + 2 * SV_PLACE_REC * t * p(q, 1), p(q, 1), nx)
    var my = _placement_moments(f, p(q, 2) + 2 * SV_PLACE_REC * t * p(q, 3), p(q, 3), ny)
    var stat = D64_NAN
    var pv = D64_NAN
    var undefined = False
    if nx > 0 and ny > 0 and (p(q, 6) != 0 or (nx == p(q, 4) and ny == p(q, 5))):
        # a placement is (e + m) / 2, m the other sample's size: the difference of the mean pooled ranks is
        # (e_y + nx) / 2 + (ny + 1) / 2 - (e_x + ny) / 2 - (nx + 1) / 2 = (e_y - e_x) / 2
        var gap = dmul(D64_HALF, dsub(my[0], mx[0]))
        var quarter = dmul(D64_HALF, D64_HALF)
        var fx = dfrom_int(nx)
        var fy = dfrom_int(ny)
        var ax = dmul(fx, dmul(quarter, mx[1]))
        var ay = dmul(fy, dmul(quarter, my[1]))
        var both = dadd(ax, ay)
        stat = ddiv(dmul(dmul(fx, fy), gap), dmul(dadd(fx, fy), dsqrt(both)))
        if p(q, 7) != 0:
            pv = d_normal_p(dneg(stat), p(q, 8))
        else:
            var df = ddiv(dmul(both, both), dadd(ddiv(dmul(ax, ax), dsub(fx, D64_ONE)), ddiv(dmul(ay, ay), dsub(fy, D64_ONE))))
            undefined = deq(both, D64_ZERO)
            if not undefined:
                pv = d_student_p(dneg(stat), df, p(q, 8))
    f.unsafe_store(p(q, 11) + t, Float32(1.0) if undefined else Float32(0.0))
    _put_d(f, p(q, 9) + 2 * t, stat)
    _put_d(f, p(q, 10) + 2 * t, pv)


# ---------------------------------------------------------------- mood, ansari


@always_inline
def _add_signed(v: Int, mut hi: Int, mut lo: Int):
    """An integer of any sign into the two-word sum hi 2^32 + lo (the caller carries)."""
    hi += v >> 32
    lo += v & 0xFFFFFFFF


@always_inline
def _rank_sum[MOOD: Bool](t: Int, f: FP, q: IP):
    """q = [POOL, N, PAIRS, START, nx, nb, REC]; t = c nb + b. Over block b of the N pooled positions of test c (the first
    nx the first sample's), m of them values: with e = LESS + UPTO - m and g the size of the value's tie group,
      MOOD    the first sample's sum of 12 (average over the group of (rank - (m + 1) / 2)^2) - (m^2 - 1), that is
              3 e^2 + g^2 - m^2, and over all values the tie term (g^2 - 1)(g^2 - 4 + 15 e^2);
      ANSARI  with s twice the smaller of the rank and m + 1 - rank: the first sample's sum of s, all values' sum of s^2;
    and the values that tie."""
    var width = p(q, 1)
    var nb = p(q, 5)
    var c = t // nb
    var b = t - c * nb
    var kb = p(q, 0) + c * width
    var pairs = p(q, 2) + 2 * c * width
    var m = ldi(f, p(q, 3) + 2 * c + 1)
    var first = p(q, 4)
    var cx = 0
    var cy = 0
    var h1 = 0
    var l1 = 0
    var h2 = 0
    var l2 = 0
    var tie = D64_ZERO
    var tied = 0
    for i in range(b * SU_BLOCK, min(width, (b + 1) * SU_BLOCK)):  # one block's values
        var v = ld(f, kb + i)
        if is_nan(v):
            continue
        var w = UInt64(_rank_order(v, False)) << 32
        var less = _rank_before(f, kb, -1, 0, pairs, width, UInt64(0), w)
        var upto = _rank_before(f, kb, -1, 0, pairs, width, UInt64(0), w | UInt64(0xFFFFFFFF))
        var g = upto - less
        var mine = i < first
        if mine:
            cx += 1
        else:
            cy += 1
        if g > 1:
            tied += 1
        comptime if MOOD:
            var e = less + upto - m
            if mine:
                _add_signed(3 * e * e + g * g - m * m, h1, l1)
            if g > 1:
                var gg = g * g
                tie = dadd(tie, dmul(dfrom_int(gg - 1), dadd(dfrom_int(gg - 4), dmul(dfrom_int(15), dfrom_int(e * e)))))
        else:
            var s = min(less + upto + 1, 2 * m + 1 - less - upto)
            if mine:
                l1 += s
            _mul2_add(s, s, h2, l2)
    _carry(h1, l1)
    _carry(h2, l2)
    var rec = p(q, 6) + 2 * SV_RANK_REC * t
    st_put64(f, rec, cx)
    st_put64(f, rec + 2, cy)
    st_put64(f, rec + 4, h1)
    st_put64(f, rec + 6, l1)
    st_put64(f, rec + 8, h2)
    st_put64(f, rec + 10, l2)
    _put_d(f, rec + 12, tie)
    st_put64(f, rec + 14, tied)


@fieldwise_init
struct _Ranked(Copyable, Movable):
    """A test's rank-sum records, folded."""
    var cx: Int
    var cy: Int
    var h1: Int
    var l1: Int
    var h2: Int
    var l2: Int
    var tie: D64
    var tied: Int


@always_inline
def _ranked(f: FP, rec: Int, nb: Int) -> _Ranked:
    var r = _Ranked(0, 0, 0, 0, 0, 0, D64_ZERO, 0)
    for b in range(nb):  # the test's blocks
        var at = rec + 2 * SV_RANK_REC * b
        r.cx += st_get64(f, at)
        r.cy += st_get64(f, at + 2)
        r.h1 += st_get64(f, at + 4)
        r.l1 += st_get64(f, at + 6)
        r.h2 += st_get64(f, at + 8)
        r.l2 += st_get64(f, at + 10)
        r.tie = dadd(r.tie, _get_d(f, at + 12))
        r.tied += st_get64(f, at + 14)
    _carry(r.h1, r.l1)
    _carry(r.h2, r.l2)
    return r^


def sv_mood_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, N, OMIT, ALT, STAT, PV]; t = test. Mood's z: T, the first sample's sum of the squared distances of the
    ranks from the middle one (averaged over a tie group: Mielke 1967), less its expectation m (N^2 - 1) / 12, over the
    root of its variance corrected for ties. NaN below three values in all, or for a sample without one."""
    var r = _ranked(f, p(q, 0) + 2 * SV_RANK_REC * t * p(q, 1), p(q, 1))
    var z = D64_NAN
    var n = r.cx + r.cy
    if r.cx > 0 and r.cy > 0 and n > 2 and (p(q, 3) != 0 or n == p(q, 2)):
        var nn = dfrom_int(n)
        var mn = dmul(dfrom_int(r.cx), dfrom_int(r.cy))
        var square = dmul(nn, nn)
        var by = dfrom_int(180)
        var a = ddiv(dmul(dmul(mn, dfrom_int(n + 1)), dsub(square, dfrom_int(4))), by)
        var b = dmul(ddiv(mn, dmul(by, dmul(nn, dfrom_int(n - 1)))), r.tie)
        z = ddiv(ddiv(_two_word(r.h1, r.l1), dfrom_int(12)), dsqrt(dsub(a, b)))
    _put_d(f, p(q, 5) + 2 * t, z)
    _put_d(f, p(q, 6) + 2 * t, d_normal_p(z, p(q, 4)))


def sv_ab_start_unit(t: Int, f: FP, q: IP):
    """q = [TABLE]; t = cell. The table of the exact null before any score: one way to choose nothing."""
    _put_d(f, p(q, 0) + 2 * t, D64_ONE if t == 0 else D64_ZERO)


def sv_ab_step_unit(t: Int, f: FP, q: IP):
    """q = [OLD, NEW, S, SCORE]; t = k S + s. The ways to choose k of the scores seen so far with sum s, one score more:
    those without it plus those of k - 1 with sum s - SCORE (a count, held in binary64 as SciPy's)."""
    var wide = p(q, 2)
    var k = t // wide
    var s = t - k * wide
    var ways = _get_d(f, p(q, 0) + 2 * t)
    var score = p(q, 3)
    if k > 0 and s >= score:
        ways = dadd(ways, _get_d(f, p(q, 0) + 2 * ((k - 1) * wide + s - score)))
    _put_d(f, p(q, 1) + 2 * t, ways)


def sv_ansari_exact_unit(t: Int, f: FP, q: IP):
    """q = [NULL, N, TABLE, S, ALT, STAT, PV]; t = test. The exact p-value of a test of N values (NULL, its pooled values
    and its first sample's, two integers; another count: nothing is written) from the counts of the ways to choose that
    many scores (TABLE, S sums a row). A sum between two whole ones is rounded away from the tail."""
    var which = p(q, 0) + 4 * t
    if st_get64(f, which) != p(q, 1):
        return
    var wide = p(q, 3)
    var row = p(q, 2) + 2 * wide * st_get64(f, which + 2)
    var ab = _get_d(f, p(q, 5) + 2 * t)
    var floor_ = dfloor(ab)
    var low = dto_int(floor_)
    var up = low if deq(floor_, ab) else low + 1
    var total = D64_ZERO
    var below = D64_ZERO
    var above = D64_ZERO
    for s in range(wide):  # the sums of the null
        var ways = _get_d(f, row + 2 * s)
        total = dadd(total, ways)
        if s <= up:
            below = dadd(below, ways)
        if s >= low:
            above = dadd(above, ways)
    var alt = p(q, 4)
    var pv = dmul(D64_TWO, ddiv(dmin(below, above), total))
    if alt == D_TAIL_GREATER:
        pv = ddiv(below, total)
    elif alt == D_TAIL_LESS:
        pv = ddiv(above, total)
    _put_d(f, p(q, 6) + 2 * t, dmin(pv, D64_ONE))


def sv_ansari_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, N, OMIT, ALT, EXACT, STAT, PV, NULL]; t = test. AB, the first sample's sum of the smaller of each rank
    from below and from above, and its normal p-value with the tie-corrected variance. A small AB speaks for a wider first
    sample: 'greater'. NULL[t], two integers: the pooled values and the first sample's of a test whose p-value is the exact
    one (`sv_ansari_exact_unit` writes it), 0 for no such test: EXACT 0 none, 1 those without a tie and with fewer than
    SV_AB_AUTO values in either sample, 2 all."""
    var nb = p(q, 1)
    var r = _ranked(f, p(q, 0) + 2 * SV_RANK_REC * t * nb, nb)
    var ab = D64_NAN
    var pv = D64_NAN
    var n = r.cx + r.cy
    var alt = p(q, 4)
    var null = 0
    if r.cx > 0 and r.cy > 0 and (p(q, 3) != 0 or n == p(q, 2)):
        ab = dmul(D64_HALF, _two_word(r.h1, r.l1))
        if p(q, 5) == 2 or (p(q, 5) == 1 and r.tied == 0 and r.cx < SV_AB_AUTO and r.cy < SV_AB_AUTO):
            null = n
        else:
            var nn = dfrom_int(n)
            var fx = dfrom_int(r.cx)
            var mn = dmul(fx, dfrom_int(r.cy))
            var n1 = dfrom_int(n - 1)
            var squares = _two_word(r.h2, r.l2)  # four times the sum of the squared scores
            var mean: D64
            var spread: D64
            if (n & 1) != 0:
                var e = dfrom_int(n + 1)
                var e2 = dmul(e, e)
                mean = ddiv(dmul(fx, e2), dmul(dfrom_int(4), nn))
                spread = ddiv(dmul(mn, dsub(dmul(dmul(dfrom_int(4), nn), squares), dmul(e2, e2))),
                              dmul(dmul(dfrom_int(16), dmul(nn, nn)), n1))
            else:
                var e = dfrom_int(n + 2)
                mean = ddiv(dmul(fx, e), dfrom_int(4))
                spread = ddiv(dmul(mn, dsub(dmul(dfrom_int(4), squares), dmul(nn, dmul(e, e)))),
                              dmul(dmul(dfrom_int(16), nn), n1))
            pv = d_normal_p(ddiv(dsub(mean, ab), dsqrt(spread)), alt)
    _put_d(f, p(q, 6) + 2 * t, ab)
    _put_d(f, p(q, 7) + 2 * t, pv)
    st_put64(f, p(q, 8) + 4 * t, null)
    st_put64(f, p(q, 8) + 4 * t + 2, r.cx)


# ---------------------------------------------------------------- sums over pairs: linregress, pointbiserialr


@always_inline
def _pair_sum[CROSS: Bool](t: Int, f: FP, q: IP):
    """q = [X, Y, n, nb, REC, MEANS]; t = c nb + b. Over block b of line c, the pairs without a NaN: their count, the
    others', and the sums of x and y, or (CROSS) of (x - xm)^2, (x - xm)(y - ym) and (y - ym)^2 about MEANS (two words a
    line)."""
    var n = p(q, 2)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var ax = p(q, 0) + c * n
    var ay = p(q, 1) + c * n
    var xm = D64_ZERO
    var ym = D64_ZERO
    comptime if CROSS:
        xm = _get_d(f, p(q, 5) + 4 * c)
        ym = _get_d(f, p(q, 5) + 4 * c + 2)
    var cnt = 0
    var nans = 0
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    for i in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's pairs
        var u = raw(f, ax + i)
        var v = raw(f, ay + i)
        if is_nan(u) or is_nan(v):
            nans += 1
            continue
        cnt += 1
        var x = dfrom_f32(u)
        var y = dfrom_f32(v)
        comptime if CROSS:
            x = dsub(x, xm)
            y = dsub(y, ym)
            s1 = dadd(s1, dmul(x, x))
            s2 = dadd(s2, dmul(x, y))
            s3 = dadd(s3, dmul(y, y))
        else:
            s1 = dadd(s1, x)
            s2 = dadd(s2, y)
    var rec = p(q, 4) + 2 * SV_PAIR_REC * t
    st_put64(f, rec, cnt)
    st_put64(f, rec + 2, nans)
    _put_d(f, rec + 4, s1)
    _put_d(f, rec + 6, s2)
    _put_d(f, rec + 8, s3)


@always_inline
def _pair_line(f: FP, rec: Int, nb: Int, mut cnt: Int, mut nans: Int) -> SIMD[DType.uint64, 4]:
    """A line's pair records folded: the three sums; the counts come back."""
    cnt = 0
    nans = 0
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    for b in range(nb):  # the line's blocks
        var at = rec + 2 * SV_PAIR_REC * b
        cnt += st_get64(f, at)
        nans += st_get64(f, at + 2)
        s1 = dadd(s1, _get_d(f, at + 4))
        s2 = dadd(s2, _get_d(f, at + 6))
        s3 = dadd(s3, _get_d(f, at + 8))
    return SIMD[DType.uint64, 4](s1, s2, s3, D64_ZERO)


def sv_pair_mean_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, MEANS]; t = line. The means of x and y over the line's pairs."""
    var cnt = 0
    var nans = 0
    var s = _pair_line(f, p(q, 0) + 2 * SV_PAIR_REC * t * p(q, 1), p(q, 1), cnt, nans)
    var nn = dfrom_int(cnt)
    _put_d(f, p(q, 2) + 4 * t, ddiv(s[0], nn))
    _put_d(f, p(q, 2) + 4 * t + 2, ddiv(s[1], nn))


@always_inline
def _correlation(sxx: D64, sxy: D64, syy: D64) -> D64:
    """The correlation of the three sums about the means, held to [-1, 1] (each spread rooted apart, so their product
    cannot overflow)."""
    var r = ddiv(ddiv(sxy, dsqrt(sxx)), dsqrt(syy))
    return dmax(dmin(r, D64_ONE), dneg(D64_ONE))


def sv_linregress_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, MEANS, OMIT, ALT, SLOPE, INTERCEPT, R, PV, STDERR, INTERCEPT_STDERR]; t = line. The least-squares line
    of y on x, r, its p-value under Student's t with n - 2 degrees of freedom and the two standard errors, as SciPy forms
    them. NaN for a line with a NaN pair unless OMIT, or fewer than two pairs."""
    var cnt = 0
    var nans = 0
    var s = _pair_line(f, p(q, 0) + 2 * SV_PAIR_REC * t * p(q, 1), p(q, 1), cnt, nans)
    var slope = D64_NAN
    var intercept = D64_NAN
    var r = D64_NAN
    var pv = D64_NAN
    var se = D64_NAN
    var se0 = D64_NAN
    if cnt > 1 and (nans == 0 or p(q, 3) != 0):
        var xm = _get_d(f, p(q, 2) + 4 * t)
        var ym = _get_d(f, p(q, 2) + 4 * t + 2)
        var nn = dfrom_int(cnt)
        slope = ddiv(s[1], s[0])
        intercept = dsub(ym, dmul(slope, xm))
        if dgt(s[0], D64_ZERO) and dgt(s[2], D64_ZERO):
            r = _correlation(s[0], s[1], s[2])
        var df = dfrom_int(cnt - 2)
        var room = dmul(dadd(dsub(D64_ONE, r), _TINY20), dadd(dadd(D64_ONE, r), _TINY20))
        pv = d_student_p(dmul(r, dsqrt(ddiv(df, room))), df, p(q, 4))
        se = dsqrt(ddiv(dmul(dsub(D64_ONE, dmul(r, r)), ddiv(s[2], s[0])), df))
        se0 = dmul(se, dsqrt(dadd(ddiv(s[0], nn), dmul(xm, xm))))
    _put_d(f, p(q, 5) + 2 * t, slope)
    _put_d(f, p(q, 6) + 2 * t, intercept)
    _put_d(f, p(q, 7) + 2 * t, r)
    _put_d(f, p(q, 8) + 2 * t, pv)
    _put_d(f, p(q, 9) + 2 * t, se)
    _put_d(f, p(q, 10) + 2 * t, se0)


def sv_pointbiserial_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, OMIT, STAT, PV]; t = line. Pearson's r of the line's pairs and its two-sided p-value under r's exact
    beta distribution (pearsonr's `_pearson_p`)."""
    var cnt = 0
    var nans = 0
    var s = _pair_line(f, p(q, 0) + 2 * SV_PAIR_REC * t * p(q, 1), p(q, 1), cnt, nans)
    var r = D64_NAN
    if cnt > 1 and (nans == 0 or p(q, 2) != 0) and dgt(s[0], D64_ZERO) and dgt(s[2], D64_ZERO):
        r = _correlation(s[0], s[1], s[2])
        if cnt == 2:
            r = D64_ONE if dgt(r, D64_ZERO) else dneg(D64_ONE)
    _put_d(f, p(q, 3) + 2 * t, r)
    _put_d(f, p(q, 4) + 2 * t, _pearson_p(r, cnt, 0))


# ---------------------------------------------------------------- theilslopes, siegelslopes


def sv_pair_mask_unit(t: Int, f: FP, q: IP):
    """q = [X, Y, n, XO, YO, GRID]; t = c n + i. x and y of the pair, both NaN where either is; GRID 1: x is the position i
    (SciPy's default x)."""
    var i = t % p(q, 2)
    var u = Float32(i) if p(q, 5) != 0 else raw(f, p(q, 0) + t)
    var v = raw(f, p(q, 1) + t)
    if is_nan(u) or is_nan(v):
        u = canonical_nan()
        v = canonical_nan()
    f.unsafe_store(p(q, 3) + t, u)
    f.unsafe_store(p(q, 4) + t, v)


@always_inline
def _slope(f: FP, ax: Int, ay: Int, i: Int, j: Int) -> Float32:
    """(y_j - y_i) / (x_j - x_i) in binary64, rounded once; NaN for equal x (no slope) or a NaN."""
    var u = raw(f, ax + i)
    var w = raw(f, ax + j)
    if is_nan(u) or is_nan(w) or u == w:
        return canonical_nan()
    var dy = dsub(dfrom_f32(raw(f, ay + j)), dfrom_f32(raw(f, ay + i)))
    return dto_f32(ddiv(dy, dsub(dfrom_f32(w), dfrom_f32(u))))


@always_inline
def _has_slope(u: Float32, w: Float32, yu: Float32, yw: Float32) -> Bool:
    """Whether `_slope` of the points (u, yu) and (w, yw) is a number, without its division: in binary64 the difference of two
    float32 values is infinite or a NaN only from infinite ones, and that of two unequal x is not 0, so the quotient is a NaN for
    equal x, a NaN, the same infinite y twice, or an infinite y over an infinite x."""
    if is_nan(u) or is_nan(w) or u == w or is_nan(yu) or is_nan(yw):
        return False
    if not (abs(yu) > F32_MAX or abs(yw) > F32_MAX):
        return True
    return yu != yw and not (abs(u) > F32_MAX or abs(w) > F32_MAX)


def sv_slope_pairs_unit(t: Int, f: FP, q: IP):
    """q = [X, Y, n, pairs, OUT]; t = c pairs + k. The slope of pair k of line c (module note THE PAIRS OF A LINE)."""
    var n = p(q, 2)
    var c = t // p(q, 3)
    var k = t - c * p(q, 3)
    var i = k % n
    var j = (i + k // n + 1) % n
    var s = _slope(f, p(q, 0) + c * n, p(q, 1) + c * n, i, j)
    f.unsafe_store(p(q, 4) + t, canonical_nan() if is_nan(s) else ftz(s))


def sv_slope_rows_unit(t: Int, f: FP, q: IP):
    """q = [X, Y, n, OUT, INTERCEPTS]; t = (c n + j) n + i. The slope through points j and i of line c (NaN for equal x:
    j's own point), or (INTERCEPTS) the intercept (y_j x_i - y_i x_j) / (x_i - x_j) of the line through them."""
    var n = p(q, 2)
    var row = t // n
    var i = t - row * n
    var c = row // n
    var j = row - c * n
    var ax = p(q, 0) + c * n
    var ay = p(q, 1) + c * n
    var s = canonical_nan()
    if p(q, 4) == 0:
        s = _slope(f, ax, ay, j, i)
    else:
        var u = raw(f, ax + i)
        var w = raw(f, ax + j)
        var yi = raw(f, ay + i)
        var yj = raw(f, ay + j)
        if _has_slope(w, u, yj, yi):
            var xi = dfrom_f32(u)
            var xj = dfrom_f32(w)
            var top = dsub(dmul(dfrom_f32(yj), xi), dmul(dfrom_f32(yi), xj))
            s = dto_f32(ddiv(top, dsub(xi, xj)))
    f.unsafe_store(p(q, 3) + t, canonical_nan() if is_nan(s) else ftz(s))


def sv_residual_unit(t: Int, f: FP, q: IP):
    """q = [X, Y, n, SLOPE, OUT]; t = c n + i. y - slope x of line c, in binary64 rounded once."""
    var c = t // p(q, 2)
    var v = raw(f, p(q, 1) + t)
    var r = canonical_nan()
    if not is_nan(v):
        r = dto_f32(dsub(dfrom_f32(v), dmul(dfrom_f32(ld(f, p(q, 3) + c)), dfrom_f32(raw(f, p(q, 0) + t)))))
    f.unsafe_store(p(q, 4) + t, canonical_nan() if is_nan(r) else ftz(r))


def sv_tie_sum_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, REC]; t = c nb + b. Over block b of line c's m sorted values, the sum over the values of
    (g - 1)(2 g + 5), g the size of the value's tie group: over a line the sum of g (g - 1)(2 g + 5) over its groups. The
    group's ends by two binary searches, where a neighbour is equal."""
    var n = p(q, 1)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + c * n
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var acc = D64_ZERO
    var i = b * SU_BLOCK
    var stop = min(m, (b + 1) * SU_BLOCK)
    while i < stop:  # one block's runs
        var v = ld(f, at + i)
        var lo = i
        if i > 0 and ld(f, at + i - 1) == v:
            var a = -1
            var z = i
            while z - a > 1:  # small-loop(a binary search for the first equal value)
                var mid = (a + z) // 2
                if ld(f, at + mid) == v:
                    z = mid
                else:
                    a = mid
            lo = z
        var hi = i + 1
        if hi < m and ld(f, at + hi) == v:
            var a = i
            var z = m
            while z - a > 1:  # small-loop(a binary search past the last equal value)
                var mid = (a + z) // 2
                if ld(f, at + mid) == v:
                    a = mid
                else:
                    z = mid
            hi = z
        var g = hi - lo
        var here = min(hi, stop) - i
        if g > 1:
            acc = dadd(acc, dmul(dfrom_int(here), dmul(dfrom_int(g - 1), dfrom_int(2 * g + 5))))
        i += here
    _put_d(f, p(q, 4) + 2 * t, acc)


@always_inline
def _round_even_int(x: D64) -> Int:
    """Python's round of a binary64 number to an integer: halves to the even one."""
    var below = dfloor(x)
    var k = dto_int(below)
    var rest = dsub(x, below)
    if dgt(rest, D64_HALF) or (deq(rest, D64_HALF) and (k & 1) != 0):
        k += 1
    return k


def sv_theil_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, d, START, n, XSTART, TIESX, TIESY, nb, Z, ONLY, MEDY, MEDX, OUT, OMIT]; t = line. theilslopes' four
    answers from its n (n - 1) / 2 sorted slopes (OUT: slope, intercept, low, high, d binary64 words each): the median
    slope (ONLY: a float32 word a line)
    and the intercept median(y) - slope median(x) (MEDX >= 0) or the residuals' median (MEDX < 0: MEDY holds it); the
    slopes at the ranks (nt -+ sigma z) / 2 of the nt sorted slopes, sigma^2 = (n (n - 1)(2 n + 5) - ties) / 18, Z the
    normal quantile of half the error. NaN for a line of too few points or without a slope."""
    var d = p(q, 1)
    var pairs = p(q, 3) * (p(q, 3) - 1) // 2
    var m = ldi(f, p(q, 4) + 2 * t + 1)
    var nt = ldi(f, p(q, 2) + 2 * t + 1)
    var out = p(q, 12)
    var nb = p(q, 7)
    var slope = D64_NAN
    var intercept = D64_NAN
    var low = D64_NAN
    var high = D64_NAN
    if m > 1 and nt > 0 and (p(q, 13) != 0 or m == p(q, 3)):
        slope = dfrom_f32(ld(f, p(q, 9) + t))
        intercept = dfrom_f32(ld(f, p(q, 10) + t))
        if p(q, 11) >= 0:
            intercept = dsub(intercept, dmul(slope, dfrom_f32(ld(f, p(q, 11) + t))))
        var ties = D64_ZERO
        for b in range(nb):  # the line's blocks
            ties = dadd(ties, dadd(_get_d(f, p(q, 5) + 2 * (t * nb + b)), _get_d(f, p(q, 6) + 2 * (t * nb + b))))
        var nn = dfrom_int(m)
        var top = dsub(dmul(dmul(nn, dfrom_int(m - 1)), dfrom_int(2 * m + 5)), ties)
        if not dlt(top, D64_ZERO):  # (more ties than orders: no interval, SciPy's rule)
            var reach = dmul(dsqrt(ddiv(top, dfrom_int(18))), _get_d(f, p(q, 8)))  # at most 0
            var count = dfrom_int(nt)
            var up = min(_round_even_int(dmul(D64_HALF, dsub(count, reach))), nt - 1)
            var down = min(max(_round_even_int(dmul(D64_HALF, dadd(count, reach))) - 1, 0), nt - 1)
            var at = p(q, 0) + t * pairs
            low = dfrom_f32(ld(f, at + down))
            high = dfrom_f32(ld(f, at + up))
    _put_d(f, out + 2 * t, slope)
    _put_d(f, out + 2 * (d + t), intercept)
    _put_d(f, out + 2 * (2 * d + t), low)
    _put_d(f, out + 2 * (3 * d + t), high)


def sv_siegel_unit(t: Int, f: FP, q: IP):
    """q = [SLOPE, INTERCEPT, XSTART, n, OMIT, OUTS, OUTI]; t = line. The two medians, widened: NaN for a line with a NaN
    pair unless OMIT, or fewer than two points."""
    var m = ldi(f, p(q, 2) + 2 * t + 1)
    var good = m > 1 and (p(q, 4) != 0 or m == p(q, 3))
    _put_d(f, p(q, 5) + 2 * t, dfrom_f32(raw(f, p(q, 0) + t)) if good else D64_NAN)
    _put_d(f, p(q, 6) + 2 * t, dfrom_f32(raw(f, p(q, 1) + t)) if good else D64_NAN)


def sv_count_missing_unit(t: Int, f: FP, q: IP):
    """q = [REC, STRIDE, WORD, OUT]; t = record. 1 where the integer WORD of a record of STRIDE 64-bit words is above 0,
    in a float32 word (a flag the entry sums)."""
    f.unsafe_store(p(q, 3) + t, Float32(1.0) if st_get64(f, p(q, 0) + 2 * p(q, 1) * t + 2 * p(q, 2)) > 0 else Float32(0.0))


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sv_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SV_T_STATS:
        sv_t_stats_unit(t, f, q)
    elif OP == SV_QUANTILE:
        sv_quantile_unit(t, f, q)
    elif OP == SV_SIDES:
        sv_sides_unit(t, f, q)
    elif OP == SV_TABLE:
        sv_table_unit(t, f, q)
    elif OP == SV_PLACEMENTS:
        sv_placements_unit(t, f, q)
    elif OP == SV_BRUNNER:
        sv_brunner_unit(t, f, q)
    elif OP == SV_MOOD_SUM:
        _rank_sum[True](t, f, q)
    elif OP == SV_ANSARI_SUM:
        _rank_sum[False](t, f, q)
    elif OP == SV_MOOD:
        sv_mood_unit(t, f, q)
    elif OP == SV_ANSARI:
        sv_ansari_unit(t, f, q)
    elif OP == SV_AB_START:
        sv_ab_start_unit(t, f, q)
    elif OP == SV_AB_STEP:
        sv_ab_step_unit(t, f, q)
    elif OP == SV_PAIR_SUM:
        _pair_sum[False](t, f, q)
    elif OP == SV_PAIR_MEAN:
        sv_pair_mean_unit(t, f, q)
    elif OP == SV_PAIR_CROSS:
        _pair_sum[True](t, f, q)
    elif OP == SV_LINREGRESS:
        sv_linregress_unit(t, f, q)
    elif OP == SV_POINTBISERIAL:
        sv_pointbiserial_unit(t, f, q)
    elif OP == SV_PAIR_MASK:
        sv_pair_mask_unit(t, f, q)
    elif OP == SV_SLOPE_PAIRS:
        sv_slope_pairs_unit(t, f, q)
    elif OP == SV_SLOPE_ROWS:
        sv_slope_rows_unit(t, f, q)
    elif OP == SV_RESIDUAL:
        sv_residual_unit(t, f, q)
    elif OP == SV_TIE_SUM:
        sv_tie_sum_unit(t, f, q)
    elif OP == SV_THEIL:
        sv_theil_unit(t, f, q)
    elif OP == SV_SIEGEL:
        sv_siegel_unit(t, f, q)
    elif OP == SV_COUNT_MISSING:
        sv_count_missing_unit(t, f, q)
    elif OP == SV_ANSARI_EXACT:
        sv_ansari_exact_unit(t, f, q)
