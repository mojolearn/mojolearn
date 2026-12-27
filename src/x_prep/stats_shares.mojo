# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE FREQUENCY, P-VALUE, ENTROPY AND DISTANCE FUNCTIONS (lane w765, 2026-12-23): scipy.stats `chisquare`,
`power_divergence`, `combine_pvalues`, `entropy`, `differential_entropy`, `wasserstein_distance`, `energy_distance`,
`percentileofscore` and `tiecorrect`, in the prep lane's program model (x_prep/common.mojo).
x_prep/stats_shares_entry.mojo stages them. Their op words are further rows of the summary statistics' kind of the stage
table (x_prep/stats_summary.mojo, x_prep/stage_split.mojo): no kind is added.

ONE SUM, A TABLE OF TERMS AND A TABLE OF FORMS, as x_prep/stats_summary.mojo's, over binary64 values (frequencies,
probabilities and p-values are given in float64 and kept): `_share[TERM]` sums what TERM makes of a pair (x, y) and the
line's totals over one block, `_close[FORM]` folds a line's blocks and forms the statistic and its p-value. The four
estimators of the differential entropy are four rows of `_spacing`. All chosen at compile time.

ONE BODY EACH (what these units call, or the entry stages, and never copies): the sort and the exact ranks (THE RANK of
x_prep/sc_prep.mojo), the tie term (x_prep/stats_ktests.mojo SK_RANKS, kruskal's), entr and rel_entr
(core/special_d64.mojo, special.entr's), the tails (core/tails_d64.mojo).

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, ld, raw, ldi, is_nan
from x_prep.sc_prep import _rank_before, _rank_order
from x_prep.stats_ktests import SK_REC
from x_prep.stats_measures import _carry, _get_d, _put_d, _two_word, st_get64, st_put64
from x_prep.stats_pairs import SV_BASE, SV_N
from x_prep.stats_summary import SU_BLOCK
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dlog, dpow,
    disnan, dlt, dgt, deq, dneg, dabs, dfrom_int, dfrom_f32, dfloor, dto_int, dmin,
)
from core.special_d64 import sd_entr, sd_expm1, sd_log1p, sd_ndtri, sd_rel_entr
from core.tails_d64 import d_chdtr, d_chdtrc, d_normal_p, d_student_p, D_TAIL_GREATER

comptime SW_BASE = SV_BASE + SV_N
comptime SW_SUM = SW_BASE + 0
comptime SW_TOTAL = SW_BASE + 1
# ---- the terms of `_share`: op word SW_TERM + SWT_*
comptime SW_TERM = SW_BASE + 2
#: power divergence of the observed x from the expected y: (x - y)^2 / y, 2 xlogy(x, x / y), 2 xlogy(y, y / x), general
comptime SWT_CHI2 = 0
comptime SWT_LOG = 1
comptime SWT_MODLOG = 2
comptime SWT_POWER = 3
#: -p log p of p = x over its total; p log(p / q) with q = y over its total
comptime SWT_ENTROPY = 4
comptime SWT_RELATIVE = 5
#: the combinations of p-values: log p; log(1 - p); both; the smallest; the weighted normal quantiles
comptime SWT_FISHER = 6
comptime SWT_PEARSON = 7
comptime SWT_GEORGE = 8
comptime SWT_TIPPETT = 9
comptime SWT_STOUFFER = 10
comptime SWT_N = 11
# ---- the forms of `_close`: op word SW_FORM + SWF_*
comptime SW_FORM = SW_TERM + SWT_N
comptime SWF_CHI2 = 0
comptime SWF_ENTROPY = 1
comptime SWF_FISHER = 2
comptime SWF_PEARSON = 3
comptime SWF_GEORGE = 4
comptime SWF_TIPPETT = 5
comptime SWF_STOUFFER = 6
comptime SWF_N = 7
# ---- the four estimators of the differential entropy: their sums, then their finish
comptime SW_SPACING = SW_FORM + SWF_N
comptime SWE_VASICEK = 0
comptime SWE_VAN_ES = 1
comptime SWE_CORREA = 2
comptime SWE_EBRAHIMI = 3
comptime SWE_N = 4
comptime SW_SPACING_FIN = SW_SPACING + SWE_N
# ---- the other units
comptime SW_CUM_SUM = SW_SPACING_FIN + SWE_N
comptime SW_CUM = SW_CUM_SUM + 1
comptime SW_GAPS = SW_CUM_SUM + 2
comptime SW_GAPS_SQUARED = SW_CUM_SUM + 3
comptime SW_DISTANCE = SW_CUM_SUM + 4
comptime SW_PERCENTILE = SW_CUM_SUM + 5
comptime SW_TIECORRECT = SW_CUM_SUM + 6
comptime SW_N = 2 + SWT_N + SWF_N + 2 * SWE_N + 7

#: 64-bit words of a sum record: the pairs taken, those with a NaN (integers), two binary64 sums
comptime SW_REC = 4

#: sqrt(float64's epsilon): how far apart the sums of observed and expected frequencies may be (SciPy's rtol)
comptime _RTOL = UInt64(0x3E50000000000000)
comptime _PI = UInt64(0x400921FB54442D18)


@always_inline
def _ln(x: D64) -> D64:
    """log x: -inf at 0, NaN below."""
    if dgt(x, D64_ZERO):
        return dlog(x)
    return D64_NEG_INF if deq(x, D64_ZERO) else D64_NAN


# ---------------------------------------------------------------- the sums


def sw_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, n, nb, Y, REC]; t = c nb + b. The sums of x and of y (Y < 0: none) over the pairs of block b of line c without
    a NaN, binary64 words."""
    var n = p(q, 1)
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var ax = p(q, 0) + 2 * c * n
    var both = p(q, 3) >= 0
    var ay = p(q, 3) + 2 * c * n
    var cnt = 0
    var nans = 0
    var sx = D64_ZERO
    var sy = D64_ZERO
    for i in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's pairs
        var x = _get_d(f, ax + 2 * i)
        var y = _get_d(f, ay + 2 * i) if both else D64_ZERO
        if disnan(x) or disnan(y):
            nans += 1
            continue
        cnt += 1
        sx = dadd(sx, x)
        if both:
            sy = dadd(sy, y)
    _put_rec(f, p(q, 4) + 2 * SW_REC * t, cnt, nans, sx, sy)


@always_inline
def _put_rec(f: FP, rec: Int, cnt: Int, nans: Int, s1: D64, s2: D64):
    st_put64(f, rec, cnt)
    st_put64(f, rec + 2, nans)
    _put_d(f, rec + 4, s1)
    _put_d(f, rec + 6, s2)


def sw_total_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, OUT, APART, MISSING]; t = line. The line's records folded into one record; two float32 flags: the two
    sums differ by more than _RTOL of the smaller, and some pair has a NaN."""
    var nb = p(q, 1)
    var rec = p(q, 0) + 2 * SW_REC * t * nb
    var cnt = 0
    var nans = 0
    var sx = D64_ZERO
    var sy = D64_ZERO
    for b in range(nb):  # the line's blocks
        var at = rec + 2 * SW_REC * b
        cnt += st_get64(f, at)
        nans += st_get64(f, at + 2)
        sx = dadd(sx, _get_d(f, at + 4))
        sy = dadd(sy, _get_d(f, at + 6))
    _put_rec(f, p(q, 2) + 2 * SW_REC * t, cnt, nans, sx, sy)
    var apart = dgt(ddiv(dabs(dsub(sx, sy)), dmin(sx, sy)), _RTOL)
    f.unsafe_store(p(q, 3) + t, Float32(1.0) if apart else Float32(0.0))
    f.unsafe_store(p(q, 4) + t, Float32(1.0) if nans > 0 else Float32(0.0))


@always_inline
def _share[TERM: Int](t: Int, f: FP, q: IP):
    """q = [X, n, nb, Y, TOT, REC, LAM]; t = c nb + b. The sums of TERM (module constants) over the pairs of block b of line
    c without a NaN; TOT the line's folded record: without Y the expected frequency is x's mean and every weight 1; LAM the
    general power divergence's power."""
    var n = p(q, 1)
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var ax = p(q, 0) + 2 * c * n
    var both = p(q, 3) >= 0
    var ay = p(q, 3) + 2 * c * n
    var tot = p(q, 4) + 2 * SW_REC * c
    var total_x = _get_d(f, tot + 4)
    var total_y = _get_d(f, tot + 6)
    var other = D64_ONE
    comptime if TERM <= SWT_POWER:
        other = ddiv(total_x, dfrom_int(st_get64(f, tot)))
    var lam = D64_ONE
    var scale = D64_ONE
    comptime if TERM == SWT_POWER:
        lam = _get_d(f, p(q, 6))
        scale = dmul(D64_HALF, dmul(lam, dadd(lam, D64_ONE)))
    var cnt = 0
    var nans = 0
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    comptime if TERM == SWT_TIPPETT:
        s1 = D64_INF
    for i in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's pairs
        var x = _get_d(f, ax + 2 * i)
        var y = _get_d(f, ay + 2 * i) if both else other
        if disnan(x) or (both and disnan(y)):
            nans += 1
            continue
        cnt += 1
        comptime if TERM == SWT_CHI2:
            var e = dsub(x, y)
            s1 = dadd(s1, ddiv(dmul(e, e), y))
        elif TERM == SWT_LOG:
            var ratio = ddiv(x, y)  # (0 log 0 is 0; 0 observed of 0 expected has no ratio: NaN)
            if not deq(x, D64_ZERO) or disnan(ratio):
                s1 = dadd(s1, dmul(D64_TWO, dmul(x, _ln(ratio))))
        elif TERM == SWT_MODLOG:
            var ratio = ddiv(y, x)
            if not deq(y, D64_ZERO) or disnan(ratio):
                s1 = dadd(s1, dmul(D64_TWO, dmul(y, _ln(ratio))))
        elif TERM == SWT_POWER:
            var ratio = dpow(ddiv(x, y), lam)
            s1 = dadd(s1, ddiv(dmul(x, dsub(ratio, D64_ONE)), scale))
        elif TERM == SWT_ENTROPY:
            s1 = dadd(s1, sd_entr(ddiv(x, total_x)))
        elif TERM == SWT_RELATIVE:
            s1 = dadd(s1, sd_rel_entr(ddiv(x, total_x), ddiv(y, total_y)))
        elif TERM == SWT_FISHER:
            s1 = dadd(s1, _ln(x))
        elif TERM == SWT_PEARSON:
            s1 = dadd(s1, sd_log1p(dneg(x)))
        elif TERM == SWT_GEORGE:
            s1 = dadd(s1, dsub(sd_log1p(dneg(x)), _ln(x)))
        elif TERM == SWT_TIPPETT:
            s1 = dmin(s1, x)
        else:
            s1 = dsub(s1, dmul(y, sd_ndtri(x)))  # the upper quantile of p is -ndtri(p)
            s2 = dadd(s2, dmul(y, y))
    _put_rec(f, p(q, 5) + 2 * SW_REC * t, cnt, nans, s1, s2)


@always_inline
def _close[FORM: Int](t: Int, f: FP, q: IP):
    """q = [REC, nb, OMIT, PAR, STAT, PV]; t = line. The line's records folded, then its statistic and p-value: PAR ddof
    (SWF_CHI2) or the logarithm of the base (SWF_ENTROPY: no p-value). NaN for a line with a NaN pair unless OMIT, or
    without a pair."""
    var nb = p(q, 1)
    var rec = p(q, 0) + 2 * SW_REC * t * nb
    var cnt = 0
    var nans = 0
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    comptime if FORM == SWF_TIPPETT:
        s1 = D64_INF
    for b in range(nb):  # the line's blocks
        var at = rec + 2 * SW_REC * b
        cnt += st_get64(f, at)
        nans += st_get64(f, at + 2)
        comptime if FORM == SWF_TIPPETT:
            s1 = dmin(s1, _get_d(f, at + 4))
        else:
            s1 = dadd(s1, _get_d(f, at + 4))
            s2 = dadd(s2, _get_d(f, at + 6))
    var stat = D64_NAN
    var pv = D64_NAN
    if cnt > 0 and (nans == 0 or p(q, 2) != 0):
        var nn = dfrom_int(cnt)
        comptime if FORM == SWF_CHI2:
            stat = s1
            pv = d_chdtrc(dsub(dfrom_int(cnt - 1), _get_d(f, p(q, 3))), stat)
        elif FORM == SWF_ENTROPY:
            stat = ddiv(s1, _get_d(f, p(q, 3)))
        elif FORM == SWF_FISHER:
            stat = dmul(dneg(D64_TWO), s1)
            pv = d_chdtrc(dfrom_int(2 * cnt), stat)
        elif FORM == SWF_PEARSON:
            stat = dmul(D64_TWO, s1)
            pv = d_chdtr(dfrom_int(2 * cnt), dneg(stat))
        elif FORM == SWF_GEORGE:
            stat = s1
            var nu = dfrom_int(5 * cnt + 4)
            var by = ddiv(dsqrt(dmul(ddiv(dfrom_int(3), nn), ddiv(nu, dfrom_int(5 * cnt + 2)))), _PI)
            pv = d_student_p(dmul(stat, by), nu, D_TAIL_GREATER)
        elif FORM == SWF_TIPPETT:
            stat = s1
            pv = dneg(sd_expm1(dmul(nn, sd_log1p(dneg(stat)))))
        else:
            stat = ddiv(s1, dsqrt(s2))
            pv = d_normal_p(stat, D_TAIL_GREATER)
    _put_d(f, p(q, 4) + 2 * t, stat)
    comptime if FORM != SWF_ENTROPY:
        _put_d(f, p(q, 5) + 2 * t, pv)


# ---------------------------------------------------------------- differential_entropy


@always_inline
def _window(m: Int, given: Int) -> Int:
    """The window of a sample of m values: the one given, else floor(sqrt(m) + 1/2); 0 where it is not in [1, m / 2)."""
    var w = given if given > 0 else dto_int(dfloor(dadd(dsqrt(dfrom_int(m)), D64_HALF)))
    return w if 2 * w < m else 0


@always_inline
def _spacing[ESTIMATOR: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, REC, WINDOW, LEAST, MOST]; t = c nb + b. The sums of one estimator over block b of line
    c's m sorted values, for lines of LEAST .. MOST values (others are another estimator's: nothing is written). Vasicek
    and Ebrahimi: the logarithms of the spacings 2 w apart, held to the ends; van Es: of those w apart, and the harmonic
    terms 1 / k, k = w .. m; Correa: of the local slopes over the 2 w + 1 values about each."""
    var n = p(q, 1)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + c * n
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    if m < p(q, 6) or m > p(q, 7):
        return
    var w = _window(m, p(q, 5))
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    if w > 0:
        var mm = dfrom_int(m)
        var ww = dfrom_int(w)
        for i in range(b * SU_BLOCK, min(m, (b + 1) * SU_BLOCK)):  # one block's values
            comptime if ESTIMATOR == SWE_VAN_ES:
                if i + w < m:
                    var gap = dsub(dfrom_f32(ld(f, at + i + w)), dfrom_f32(ld(f, at + i)))
                    s1 = dadd(s1, _ln(dmul(ddiv(dfrom_int(m + 1), ww), gap)))
                if i + 1 >= w:
                    s2 = dadd(s2, ddiv(D64_ONE, dfrom_int(i + 1)))
            elif ESTIMATOR == SWE_CORREA:
                var total = D64_ZERO
                for k in range(-w, w + 1):  # the window
                    total = dadd(total, dfrom_f32(ld(f, at + min(max(i + k, 0), m - 1))))
                var mean = ddiv(total, dfrom_int(2 * w + 1))
                var top = D64_ZERO
                var under = D64_ZERO
                for k in range(-w, w + 1):  # the window
                    var e = dsub(dfrom_f32(ld(f, at + min(max(i + k, 0), m - 1))), mean)
                    top = dadd(top, dmul(e, dfrom_int(k)))
                    under = dadd(under, dmul(e, e))
                s1 = dadd(s1, _ln(ddiv(top, dmul(mm, under))))
            else:
                var gap = dsub(dfrom_f32(ld(f, at + min(i + w, m - 1))), dfrom_f32(ld(f, at + max(i - w, 0))))
                var by = dmul(D64_TWO, ww)
                comptime if ESTIMATOR == SWE_EBRAHIMI:
                    # c_i w: w + (i - 1) near the lower end, w + (m - i) near the upper, i counted from 1
                    if i >= m - w:
                        by = dfrom_int(w + m - 1 - i)
                    elif i < w:
                        by = dfrom_int(w + i)
                s1 = dadd(s1, _ln(ddiv(dmul(mm, gap), by)))
    var rec = p(q, 4) + 4 * t
    _put_d(f, rec, s1)
    _put_d(f, rec + 2, s2)


@always_inline
def _spacing_fin[ESTIMATOR: Int](t: Int, f: FP, q: IP):
    """q = [REC, nb, START, n, OMIT, WINDOW, LEAST, MOST, LOGBASE, OUT]; t = line. One estimator's answer for a line of
    LEAST .. MOST values, over the logarithm of the base: NaN for a line holding a NaN unless OMIT, or whose window is not
    positive and below half its values."""
    var m = ldi(f, p(q, 2) + 2 * t + 1)
    if m < p(q, 6) or m > p(q, 7):
        return
    var w = _window(m, p(q, 5))
    var r = D64_NAN
    if w > 0 and (m == p(q, 3) or p(q, 4) != 0):
        var nb = p(q, 1)
        var s1 = D64_ZERO
        var s2 = D64_ZERO
        for b in range(nb):  # the line's blocks
            s1 = dadd(s1, _get_d(f, p(q, 0) + 4 * (t * nb + b)))
            s2 = dadd(s2, _get_d(f, p(q, 0) + 4 * (t * nb + b) + 2))
        comptime if ESTIMATOR == SWE_VAN_ES:
            r = dadd(ddiv(s1, dfrom_int(m - w)), dadd(s2, dsub(dlog(dfrom_int(w)), dlog(dfrom_int(m + 1)))))
        elif ESTIMATOR == SWE_CORREA:
            r = dneg(ddiv(s1, dfrom_int(m)))
        else:
            r = ddiv(s1, dfrom_int(m))
        r = ddiv(r, _get_d(f, p(q, 8)))
    _put_d(f, p(q, 9) + 2 * t, r)


# ---------------------------------------------------------------- wasserstein_distance, energy_distance


def sw_cum_sum_unit(t: Int, f: FP, q: IP):
    """q = [W, n, SUMS, NEGATIVE]; t = block. The weights of block t of the n sorted by value summed (binary64), and a
    float32 flag: one is below 0 or NaN."""
    var s = D64_ZERO
    var bad = False
    for i in range(t * SU_BLOCK, min(p(q, 1), (t + 1) * SU_BLOCK)):  # one block's weights
        var w = raw(f, p(q, 0) + i)
        if not (w >= Float32(0)):
            bad = True
        s = dadd(s, dfrom_f32(w))
    _put_d(f, p(q, 2) + 2 * t, s)
    f.unsafe_store(p(q, 3) + t, Float32(1.0) if bad else Float32(0.0))


def sw_cum_unit(t: Int, f: FP, q: IP):
    """q = [W, n, SUMS, CUM]; t = block. CUM[i + 1], the weight of the first i + 1 values, for the positions of block t: the
    blocks before it, then its own, ascending; block 0 writes CUM[0] = 0 (n + 1 binary64 words)."""
    var s = D64_ZERO
    if t == 0:
        _put_d(f, p(q, 3), s)
    for b in range(t):  # the blocks before
        s = dadd(s, _get_d(f, p(q, 2) + 2 * b))
    for i in range(t * SU_BLOCK, min(p(q, 1), (t + 1) * SU_BLOCK)):  # one block's weights
        s = dadd(s, dfrom_f32(raw(f, p(q, 0) + i)))
        _put_d(f, p(q, 3) + 2 * (i + 1), s)


@always_inline
def _below_share(f: FP, line: Int, n: Int, pairs: Int, cum: Int, w: UInt64) -> D64:
    """The distribution function of one sample at a value (its order word w): the share of its values, or (CUM >= 0) of its
    weight, up to it."""
    var upto = _rank_before(f, line, -1, 0, pairs, n, UInt64(0), w | UInt64(0xFFFFFFFF))
    if cum < 0:
        return ddiv(dfrom_int(upto), dfrom_int(n))
    return ddiv(_get_d(f, cum + 2 * upto), _get_d(f, cum + 2 * n))


@always_inline
def _gaps[SQUARED: Bool](t: Int, f: FP, q: IP):
    """q = [SORTED, N, U, nu, PAIRSU, CUMU, V, nv, PAIRSV, CUMV, REC]; t = block. Over the pooled sorted values of block t,
    the distance of the two distribution functions (SQUARED: its square) times the gap to the next value, summed."""
    var at = p(q, 0)
    var s = D64_ZERO
    for i in range(t * SU_BLOCK, min(p(q, 1) - 1, (t + 1) * SU_BLOCK)):  # one block's gaps
        var v = ld(f, at + i)
        var above = ld(f, at + i + 1)
        if v == above:
            continue
        var w = UInt64(_rank_order(v, False)) << 32
        var e = dsub(_below_share(f, p(q, 2), p(q, 3), p(q, 4), p(q, 5), w),
                     _below_share(f, p(q, 6), p(q, 7), p(q, 8), p(q, 9), w))
        comptime if SQUARED:
            e = dmul(e, e)
        else:
            e = dabs(e)
        s = dadd(s, dmul(e, dsub(dfrom_f32(above), dfrom_f32(v))))
    _put_d(f, p(q, 10) + 2 * t, s)


def sw_distance_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, START, N, ENERGY, OUT]; t = 0. The blocks' sums: Wasserstein's distance, or (ENERGY) the root of twice
    them. NaN where a value is NaN."""
    var r = D64_NAN
    if ldi(f, p(q, 2) + 1) == p(q, 3):
        r = D64_ZERO
        for b in range(p(q, 1)):  # the blocks
            r = dadd(r, _get_d(f, p(q, 0) + 2 * b))
        if p(q, 4) != 0:
            r = dsqrt(dmul(D64_TWO, r))
    _put_d(f, p(q, 5), r)


# ---------------------------------------------------------------- percentileofscore, tiecorrect


def sw_percentile_unit(t: Int, f: FP, q: IP):
    """q = [A, n, PAIRS, START, SCORES, KIND, OMIT, OUT]; t = score. The percentage of a's values below the score, exact
    counts doubled: KIND 0 'rank' (below + up to, one more where the score occurs), 1 'strict' (below), 2 'weak' (up to),
    3 'mean' (both), times 50 / n."""
    var v = raw(f, p(q, 4) + t)
    var m = ldi(f, p(q, 3) + 1)
    var n = p(q, 1)
    var r = D64_NAN
    if not is_nan(v) and m > 0 and (m == n or p(q, 6) != 0):
        var w = UInt64(_rank_order(ld(f, p(q, 4) + t), False)) << 32
        var less = _rank_before(f, p(q, 0), -1, 0, p(q, 2), n, UInt64(0), w)
        var upto = _rank_before(f, p(q, 0), -1, 0, p(q, 2), n, UInt64(0), w | UInt64(0xFFFFFFFF))
        var kind = p(q, 5)
        var twice = less + upto
        if kind == 0 and less < upto:
            twice += 1
        elif kind == 1:
            twice = 2 * less
        elif kind == 2:
            twice = 2 * upto
        r = ddiv(dmul(dfrom_int(twice), dfrom_int(50)), dfrom_int(m))
    _put_d(f, p(q, 7) + 2 * t, r)


def sw_tiecorrect_unit(t: Int, f: FP, q: IP):
    """q = [REC, nseg, n, OUT]; t = 0. 1 - sum (g^3 - g) / (n^3 - n) from kruskal's rank records (their tie term, two exact
    words); 1 below two values."""
    var hi_ = 0
    var lo_ = 0
    for u in range(p(q, 1)):  # the segments
        hi_ += st_get64(f, p(q, 0) + 2 * SK_REC * u + 2)
        lo_ += st_get64(f, p(q, 0) + 2 * SK_REC * u + 4)
    _carry(hi_, lo_)
    var r = D64_ONE
    var n = p(q, 2)
    if n > 1:
        var cube = dmul(dmul(dfrom_int(n), dfrom_int(n - 1)), dfrom_int(n + 1))
        r = dsub(D64_ONE, ddiv(_two_word(hi_, lo_), cube))
    _put_d(f, p(q, 3), r)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sw_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SW_SUM:
        sw_sum_unit(t, f, q)
    elif OP == SW_TOTAL:
        sw_total_unit(t, f, q)
    elif OP < SW_FORM:
        _share[OP - SW_TERM](t, f, q)
    elif OP < SW_SPACING:
        _close[OP - SW_FORM](t, f, q)
    elif OP < SW_SPACING_FIN:
        _spacing[OP - SW_SPACING](t, f, q)
    elif OP < SW_CUM_SUM:
        _spacing_fin[OP - SW_SPACING_FIN](t, f, q)
    elif OP == SW_CUM_SUM:
        sw_cum_sum_unit(t, f, q)
    elif OP == SW_CUM:
        sw_cum_unit(t, f, q)
    elif OP == SW_GAPS:
        _gaps[False](t, f, q)
    elif OP == SW_GAPS_SQUARED:
        _gaps[True](t, f, q)
    elif OP == SW_DISTANCE:
        sw_distance_unit(t, f, q)
    elif OP == SW_PERCENTILE:
        sw_percentile_unit(t, f, q)
    elif OP == SW_TIECORRECT:
        sw_tiecorrect_unit(t, f, q)
