# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE POWER TRANSFORMS, THE PROBABILITY PLOTS AND THE ESTIMATES FROM ORDER STATISTICS (lane w803, 2026-12-23):
scipy.stats `boxcox`, `boxcox_llf`, `boxcox_normmax`, `boxcox_normplot`, their Yeo-Johnson twins, `probplot`, `ppcc_max`,
`ppcc_plot`, `lmoment`, `expectile`, `obrientransform`, `sigmaclip`, `poisson_means_test` and `logrank`, in the prep lane's program model
(x_prep/common.mojo). x_prep/stats_transforms_entry.mojo stages them. Their op words are further rows of the summary
statistics' kind of the stage table (x_prep/stage_split.mojo): no kind is added.

THE NUMBERS are binary64 words, a sample as d lines of n values. ONE BODY EACH: the elementwise Box-Cox transform is
core/special_dist_d64.mojo `sx_boxcox`; a distribution's quantiles are the row of the per-distribution kind
(x_prep/stats_ktests.mojo SK_DIST_PPF and SK_DIST_PPCC). (The PowerTransformer's own search is a float32 estimator's, over
many columns; scipy.stats' functions answer in float64.)

THE LOG LIKELIHOOD of lambda is (lambda - 1) sum log x - n / 2 log var(x^lambda / lambda). With l = log x and c the largest l
(the smallest for lambda < 0) the variance is e^(2 lambda c) times that of w = expm1(lambda (l - c)) / lambda, whose exponent is
never above 0: no power overflows and none cancels as lambda nears 0. Yeo-Johnson's is the same over log(1 + |x|) where the
values have one sign (lambda or 2 - lambda), and where they have both, w = e^-P times the transform, P its largest exponent.

THE SEARCH for the best lambda or shape: a grid of SY_POINTS at once, then the grid between the neighbours of its best point:
each round narrows it sixteenfold, and a best point at an end moves the grid past it. One sort, one set of logarithms, all
rounds in one program. The interval of `alpha` narrows on its two crossings in the same way.

THE SORT of 64-bit words: the values as words whose unsigned order is theirs (NaN last), merged run by run: one stage a level,
each value placed by a binary search in the sibling run, so it is stable and has one answer.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ldi, sti, st
from x_prep.stats_measures import _get_d, _put_d, st_get64, st_put64
from x_prep.stats_summary import SU_BLOCK
from core.prep_stage_words import SY_BASE
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    dlt, dle, dgt, dge, deq, dneg, dabs, dfrom_int, dmin, dmax, disnan,
)
from core.discrete_d64 import DISC_POISSON, disc_pmf
from core.noncentral_hyper_d64 import fisher_solve
from core.special_d64 import sd_expm1, sd_log1p, sd_ndtri
from core.special_dist_d64 import sx_boxcox
from core.tails_d64 import d_normal_p

comptime SY_KEY = SY_BASE + 0
comptime SY_MERGE = SY_BASE + 1
comptime SY_UNKEY = SY_BASE + 2
comptime SY_MEDIANS = SY_BASE + 3
#: the range of a line, one row a kind of what is summed (SYK_)
comptime SY_RANGE_SUM = SY_BASE + 4
comptime SY_RANGE = SY_BASE + 7
comptime SY_LOGS = SY_BASE + 8
comptime SY_POWER = SY_BASE + 9
comptime SY_POWER_SUM = SY_BASE + 10
comptime SY_POWER_FIN = SY_BASE + 11
comptime SY_CANDS = SY_BASE + 12
comptime SY_STEP = SY_BASE + 13
comptime SY_BOUNDS = SY_BASE + 14
comptime SY_ROOT_START = SY_BASE + 15
comptime SY_ROOT_STEP = SY_BASE + 16
comptime SY_CORRELATION = SY_BASE + 17
comptime SY_MEAN = SY_BASE + 18
comptime SY_LMOMENT_SUM = SY_BASE + 19
comptime SY_LMOMENT = SY_BASE + 20
comptime SY_OBRIEN = SY_BASE + 21
comptime SY_SPREAD_SUM = SY_BASE + 22
comptime SY_SPREAD = SY_BASE + 23
comptime SY_CLIP_SUM = SY_BASE + 24
comptime SY_CLIP_STEP = SY_BASE + 25
comptime SY_CLIP_FLAG = SY_BASE + 26
comptime SY_CLIP_TAKE = SY_BASE + 27
comptime SY_EXPECTILE_SUM = SY_BASE + 28
comptime SY_EXPECTILE_STEP = SY_BASE + 29
comptime SY_START = SY_BASE + 30
comptime SY_ODDS = SY_BASE + 31
comptime SY_POISSON = SY_BASE + 32
comptime SY_ETEST = SY_BASE + 33
comptime SY_LOGRANK_SUM = SY_BASE + 34
comptime SY_LOGRANK = SY_BASE + 35
comptime SY_HELD = SY_BASE + 36
comptime SY_N = 37

#: what a kind is over: log x, sign(x) log(1 + |x|), or x itself (the range's sums alone)
comptime SYK_BOXCOX = 0
comptime SYK_YEOJOHNSON = 1
comptime SYK_PLAIN = 2

#: 64-bit words of a range: the least and largest value, the kind's sum, the values, the NaNs, the values the kind refuses
#: (not above 0; infinite)
comptime SY_REC = 6
#: of a power's sums: w, w^2, m w, m^2
comptime SY_POWER_REC = 4
#: of a search's state: the grid's two ends, its best point, done; of a crossing's: the two ends, bracketed, the target
comptime SY_STATE = 4
#: of a clipping's state: the kept interval, the last limits, the values before, the centre, done
comptime SY_CLIP = 7
#: points of one round's grid (a size rule: each narrows it by (points - 1) / 2)
comptime SY_POINTS = 33

comptime _LN2 = bitcast[DType.uint64](Float64(0.6931471805599453))
comptime _SEVEN_HUNDRED = bitcast[DType.uint64](Float64(700.0))
comptime _FILLIBEN_A = bitcast[DType.uint64](Float64(0.3175))
comptime _FILLIBEN_B = bitcast[DType.uint64](Float64(0.365))
comptime _E_9 = bitcast[DType.uint64](Float64(1.0e-9))
comptime _E_15 = bitcast[DType.uint64](Float64(1.0e-15))
comptime _EPS = bitcast[DType.uint64](Float64(2.220446049250313e-16))
comptime _TWENTY = bitcast[DType.uint64](Float64(20.0))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
#: SciPy's bounds of the Yeo-Johnson exponent: half of (log tiny - log eps) and of (log max + log eps)
comptime _YJ_LOW = bitcast[DType.uint64](Float64(-336.17638257157347))
comptime _YJ_HIGH = bitcast[DType.uint64](Float64(336.8695297521334))
comptime _SIGN = UInt64(0x8000000000000000)
comptime _LAST = UInt64(0xFFFFFFFFFFFFFFFF)


# ---------------------------------------------------------------- the sort


@always_inline
def _put_raw(f: FP, i: Int, u: UInt64):
    """A 64-bit word as it is (a key may look like a NaN)."""
    var w = f.unsafe_bitcast[UInt32]()
    w.unsafe_store(i, (u & UInt64(0xFFFFFFFF)).cast[DType.uint32]())
    w.unsafe_store(i + 1, (u >> UInt64(32)).cast[DType.uint32]())


def sy_key_unit(t: Int, f: FP, q: IP):
    """q = [X, KEYS]; t = value. Its key: the word whose unsigned order is the value's, NaN last."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var u = _LAST
    if not disnan(x):
        u = ~x if (x & _SIGN) != 0 else (x | _SIGN)
    _put_raw(f, p(q, 1) + 2 * t, u)


def sy_unkey_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, X]; t = value."""
    var u = _get_d(f, p(q, 0) + 2 * t)
    var x = D64_NAN
    if u != _LAST:
        x = (u & ~_SIGN) if (u & _SIGN) != 0 else ~u
    _put_d(f, p(q, 1) + 2 * t, x)


def sy_merge_unit(t: Int, f: FP, q: IP):
    """q = [SRC, n, width, DST]; t = c n + i. Key i of line c, in a sorted run of `width`, to its place in the run merged with
    its sibling: its offset and the sibling's keys before it (the left run's first among equals)."""
    var n = p(q, 1)
    var width = p(q, 2)
    var c = t // n
    var i = t - c * n
    var line = p(q, 0) + 2 * c * n
    var u = _get_d(f, line + 2 * i)
    var run = i // width
    var left = (run & 1) == 0
    var base = (run - (run & 1)) * width
    var lo = min(base + width, n) if left else base
    var hi = min(lo + width, n)
    var first = lo
    while lo < hi:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        var v = _get_d(f, line + 2 * mid)
        if (v < u) if left else (v <= u):
            lo = mid + 1
        else:
            hi = mid
    var place = base + (i - run * width) + (lo - first)
    _put_raw(f, p(q, 3) + 2 * (c * n + place), u)


# ---------------------------------------------------------------- the range, the logarithms, the medians


@always_inline
def _signed_log(x: D64) -> D64:
    """sign(x) log(1 + |x|)."""
    var l = sd_log1p(dabs(x))
    return dneg(l) if dlt(x, D64_ZERO) else l


def sy_range_sum[KIND: Int](t: Int, f: FP, q: IP):
    """q = [X, n, nb, REC]; t = c nb + b. SY_REC words of block b of line c."""
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + 2 * c * p(q, 1)
    var least = D64_INF
    var most = D64_NEG_INF
    var total = D64_ZERO
    var count = 0
    var nans = 0
    var refused = 0
    for i in range(b * SU_BLOCK, min(p(q, 1), (b + 1) * SU_BLOCK)):  # one block's values
        var x = _get_d(f, at + 2 * i)
        if disnan(x):
            nans += 1
            continue
        count += 1
        least = dmin(least, x)
        most = dmax(most, x)
        comptime if KIND == SYK_BOXCOX:
            if not dgt(x, D64_ZERO) or deq(x, D64_INF):
                refused += 1
            total = dadd(total, dlog(x) if dgt(x, D64_ZERO) else D64_NAN)
        elif KIND == SYK_YEOJOHNSON:
            if deq(dabs(x), D64_INF):
                refused += 1
            total = dadd(total, _signed_log(x))
        else:
            if deq(dabs(x), D64_INF):
                refused += 1
            total = dadd(total, x)
    var rec = p(q, 3) + 2 * SY_REC * t
    _put_d(f, rec, least)
    _put_d(f, rec + 2, most)
    _put_d(f, rec + 4, total)
    st_put64(f, rec + 6, count)
    st_put64(f, rec + 8, nans)
    st_put64(f, rec + 10, refused)


def sy_range_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, RANGE, NANS, REFUSED]; t = line: its blocks' records as one; NANS and REFUSED (or -1): 1.0 where it has any."""
    var nb = p(q, 1)
    var least = D64_INF
    var most = D64_NEG_INF
    var total = D64_ZERO
    var count = 0
    var nans = 0
    var refused = 0
    for b in range(nb):  # the line's blocks
        var rec = p(q, 0) + 2 * SY_REC * (t * nb + b)
        least = dmin(least, _get_d(f, rec))
        most = dmax(most, _get_d(f, rec + 2))
        total = dadd(total, _get_d(f, rec + 4))
        count += st_get64(f, rec + 6)
        nans += st_get64(f, rec + 8)
        refused += st_get64(f, rec + 10)
    var dst = p(q, 2) + 2 * SY_REC * t
    _put_d(f, dst, least)
    _put_d(f, dst + 2, most)
    _put_d(f, dst + 4, total)
    st_put64(f, dst + 6, count)
    st_put64(f, dst + 8, nans)
    st_put64(f, dst + 10, refused)
    if p(q, 3) >= 0:
        st(f, p(q, 3) + t, Float32(1.0) if nans > 0 else Float32(0.0))
    if p(q, 4) >= 0:
        st(f, p(q, 4) + t, Float32(1.0) if refused > 0 else Float32(0.0))


def sy_mean_unit(t: Int, f: FP, q: IP):
    """q = [RANGE, MEAN]; t = line: its sum over its count."""
    var rec = p(q, 0) + 2 * SY_REC * t
    _put_d(f, p(q, 1) + 2 * t, ddiv(_get_d(f, rec + 4), dfrom_int(st_get64(f, rec + 6))))


def sy_logs_unit(t: Int, f: FP, q: IP):
    """q = [X, KIND, LOGS]; t = value."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var l = D64_NAN
    if not disnan(x):
        if p(q, 1) == SYK_BOXCOX:
            l = dlog(x) if dgt(x, D64_ZERO) else D64_NAN
        else:
            l = _signed_log(x)
    _put_d(f, p(q, 2) + 2 * t, l)


def sy_medians_unit(t: Int, f: FP, q: IP):
    """q = [RANGE, DST, NORMAL, ALL]; t = i. Filliben's median of the i-th of N uniform order statistics, N the range's count, or ALL
    where it is above 0: 1 - 2^(-1/N) and 2^(-1/N) at the ends, (i + 1 - 0.3175) / (N + 0.365) between; NORMAL: its standard
    normal quantile. NaN past N."""
    var n = p(q, 3) if p(q, 3) > 0 else st_get64(f, p(q, 0) + 6)
    var v = D64_NAN
    if t < n:
        var low = dneg(sd_expm1(dneg(ddiv(_LN2, dfrom_int(n)))))
        if t == n - 1:
            v = dsub(D64_ONE, low)
        elif t == 0:
            v = low
        else:
            v = ddiv(dsub(dfrom_int(t + 1), _FILLIBEN_A), dadd(dfrom_int(n), _FILLIBEN_B))
        if p(q, 2) != 0:
            v = dneg(sd_ndtri(low)) if t == n - 1 and n > 1 else sd_ndtri(v)
    _put_d(f, p(q, 1) + 2 * t, v)


# ---------------------------------------------------------------- the transforms and their likelihood


@always_inline
def yeojohnson_value(x: D64, lam: D64) -> D64:
    """The Yeo-Johnson transform of one value; its logarithms where the exponent is below the machine epsilon, as SciPy's."""
    if disnan(x):
        return D64_NAN
    if not dlt(x, D64_ZERO):
        var l = sd_log1p(x)
        return l if dlt(dabs(lam), _EPS) else ddiv(sd_expm1(dmul(lam, l)), lam)
    var other = dsub(D64_TWO, lam)
    var l = sd_log1p(dneg(x))
    return dneg(l) if not dgt(dabs(other), _EPS) else dneg(ddiv(sd_expm1(dmul(other, l)), other))


def sy_power_unit(t: Int, f: FP, q: IP):
    """q = [X, KIND, LAMBDA, DST]; t = value: its transform."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var lam = _get_d(f, p(q, 2))
    var y = sx_boxcox(x, lam, D64_ZERO) if p(q, 1) == SYK_BOXCOX else yeojohnson_value(x, lam)
    _put_d(f, p(q, 3) + 2 * t, y)


@always_inline
def _power_frame(kind: Int, least: D64, most: D64, lam: D64, mut turned: Bool, mut both: Bool, mut rate: D64,
                 mut anchor: D64) -> D64:
    """How w is formed (the module note): `turned` the values all below 0 (Yeo-Johnson: l is -l and the rate 2 - lambda), `both`
    values on both sides of 0, `rate` the exponent's, `anchor` c, or P where `both`. The answer: log of what w's square is
    short of the transform's."""
    turned = False
    both = False
    rate = lam
    var low: D64
    var high: D64
    if kind == SYK_BOXCOX:
        low = dlog(least)
        high = dlog(most)
    elif not dlt(least, D64_ZERO):
        low = sd_log1p(least)
        high = sd_log1p(most)
    elif dlt(most, D64_ZERO):
        turned = True
        rate = dsub(D64_TWO, lam)
        low = sd_log1p(dneg(most))
        high = sd_log1p(dneg(least))
    else:
        both = True
        anchor = dmax(D64_ZERO, dmax(dmul(lam, sd_log1p(most)), dmul(dsub(D64_TWO, lam), sd_log1p(dneg(least)))))
        return dmul(D64_TWO, anchor)
    anchor = low if dlt(rate, D64_ZERO) else high
    return dmul(D64_TWO, dmul(rate, anchor))


@always_inline
def _scaled_power(l: D64, rate: D64, scale: D64, anchor: D64) -> D64:
    """e^-P expm1(rate l) / rate, l >= 0, `scale` = e^-P."""
    if dlt(dabs(rate), _EPS):
        return dmul(scale, l)
    var e = dmul(rate, l)
    if dgt(e, _SEVEN_HUNDRED):
        return ddiv(dsub(dexp(dsub(e, anchor)), scale), rate)
    return ddiv(dmul(scale, sd_expm1(e)), rate)


def sy_power_sum_unit(t: Int, f: FP, q: IP):
    """q = [LOGS, n, nb, CAND, K, RANGE, WEIGHTS, KIND, REC]; t = (c K + k) nb + b. Over block b of line c's logarithms the sums of
    w at candidate k: w, w^2, and with WEIGHTS (or -1), a word a place, m w and m^2. A NaN logarithm is left out."""
    var nb = p(q, 2)
    var head = t // nb
    var b = t - head * nb
    var c = head // p(q, 4)
    var lam = _get_d(f, p(q, 3) + 2 * (head - c * p(q, 4)))
    var rec = p(q, 5) + 2 * SY_REC * c
    var turned = False
    var both = False
    var rate = D64_ZERO
    var anchor = D64_ZERO
    _ = _power_frame(p(q, 7), _get_d(f, rec), _get_d(f, rec + 2), lam, turned, both, rate, anchor)
    var scale = dexp(dneg(anchor)) if both else D64_ONE
    var other = dsub(D64_TWO, lam)
    var at = p(q, 0) + 2 * c * p(q, 1)
    var weights = p(q, 6)
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var sm = D64_ZERO
    var mm = D64_ZERO
    for i in range(b * SU_BLOCK, min(p(q, 1), (b + 1) * SU_BLOCK)):  # one block's logarithms
        var l = _get_d(f, at + 2 * i)
        if disnan(l):
            continue
        var w: D64
        if both:
            if dlt(l, D64_ZERO):
                w = dneg(_scaled_power(dneg(l), other, scale, anchor))
            else:
                w = _scaled_power(l, rate, scale, anchor)
        else:
            var off = dsub(dneg(l) if turned else l, anchor)
            w = off if deq(rate, D64_ZERO) else ddiv(sd_expm1(dmul(rate, off)), rate)
            if turned:
                w = dneg(w)
        s1 = dadd(s1, w)
        s2 = dadd(s2, dmul(w, w))
        if weights >= 0:
            var m = _get_d(f, weights + 2 * i)
            sm = dadd(sm, dmul(m, w))
            mm = dadd(mm, dmul(m, m))
    var dst = p(q, 8) + 2 * SY_POWER_REC * t
    _put_d(f, dst, s1)
    _put_d(f, dst + 2, s2)
    _put_d(f, dst + 4, sm)
    _put_d(f, dst + 6, mm)


def sy_power_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, CAND, K, RANGE, KIND, CORR, OMIT, VAL]; t = c K + k. The log likelihood of candidate k on line c, or (CORR) the
    correlation of w with the weights, whose mean is 0. NaN for an empty line and, but under 'omit', for one with a NaN."""
    var nb = p(q, 1)
    var c = t // p(q, 3)
    var range_ = p(q, 4) + 2 * SY_REC * c
    var count = st_get64(f, range_ + 6)
    var val = D64_NAN
    if count > 0 and (p(q, 7) != 0 or st_get64(f, range_ + 8) == 0):
        var s1 = D64_ZERO
        var s2 = D64_ZERO
        var sm = D64_ZERO
        var mm = D64_ZERO
        for b in range(nb):  # the candidate's blocks
            var rec = p(q, 0) + 2 * SY_POWER_REC * (t * nb + b)
            s1 = dadd(s1, _get_d(f, rec))
            s2 = dadd(s2, _get_d(f, rec + 2))
            sm = dadd(sm, _get_d(f, rec + 4))
            mm = dadd(mm, _get_d(f, rec + 6))
        var n = dfrom_int(count)
        var square = dmax(D64_ZERO, dsub(s2, ddiv(dmul(s1, s1), n)))
        if p(q, 6) != 0:
            # (a constant sample's is 0, linregress')
            val = (D64_ZERO if deq(square, D64_ZERO) and dgt(mm, D64_ZERO)
                   else dmax(dneg(D64_ONE), dmin(D64_ONE, ddiv(sm, dsqrt(dmul(mm, square))))))
        else:
            var lam = _get_d(f, p(q, 2) + 2 * (t - c * p(q, 3)))
            var turned = False
            var both = False
            var rate = D64_ZERO
            var anchor = D64_ZERO
            var short = _power_frame(p(q, 5), _get_d(f, range_), _get_d(f, range_ + 2), lam, turned, both, rate, anchor)
            var log_var = dadd(dlog(ddiv(square, n)), short)
            val = dsub(dmul(dsub(lam, D64_ONE), _get_d(f, range_ + 4)), dmul(dmul(D64_HALF, n), log_var))
    _put_d(f, p(q, 8) + 2 * t, val)


# ---------------------------------------------------------------- the search


def sy_cands_unit(t: Int, f: FP, q: IP):
    """q = [STATE, K, CAND]; t = point: the t-th of K points from the state's first end to its second."""
    var lo = _get_d(f, p(q, 0))
    var hi = _get_d(f, p(q, 0) + 2)
    var v = lo
    if t == p(q, 1) - 1 and t > 0:
        v = hi
    elif t > 0:
        v = dadd(lo, ddiv(dmul(dsub(hi, lo), dfrom_int(t)), dfrom_int(p(q, 1) - 1)))
    _put_d(f, p(q, 2) + 2 * t, v)


def sy_step_unit(t: Int, f: FP, q: IP):
    """q = [VAL, CAND, K, STATE, BOUNDED]; t = 0. The next grid of a maximum: between the neighbours of the largest value (the first
    among equals; a NaN is none), or past the end it stands at, by four widths, unless BOUNDED."""
    var state = p(q, 3)
    if st_get64(f, state + 6) != 0:
        return
    var k = p(q, 2)
    var at = 0
    var top = D64_NEG_INF
    for i in range(k):  # small-loop(the points of one round)
        var v = _get_d(f, p(q, 0) + 2 * i)
        if dgt(v, top) and not deq(v, D64_INF):  # (an infinite likelihood is a variance that underflowed)
            top = v
            at = i
    var lo = _get_d(f, state)
    var hi = _get_d(f, state + 2)
    var best = _get_d(f, p(q, 1) + 2 * at)
    var span = dmul(dfrom_int(4), dsub(hi, lo))
    var bounded = p(q, 4) != 0
    var under = _get_d(f, p(q, 1) + 2 * max(at - 1, 0))
    var over = _get_d(f, p(q, 1) + 2 * min(at + 1, k - 1))
    if not bounded and at == 0:
        under = dsub(lo, span)
    elif not bounded and at == k - 1:
        over = dadd(hi, span)
    _put_d(f, state, under)
    _put_d(f, state + 2, over)
    _put_d(f, state + 4, best)
    if not dgt(dsub(over, under), dmul(_E_9, dmax(D64_ONE, dabs(best)))):
        st_put64(f, state + 6, 1)


def sy_bounds_unit(t: Int, f: FP, q: IP):
    """q = [RANGE, STATE]; t = 0. SciPy's bounds of the Yeo-Johnson lambda, in which the transform of values twenty times the
    largest stays inside the float64 range."""
    var least = _get_d(f, p(q, 0))
    var most = _get_d(f, p(q, 0) + 2)
    var wide = sd_log1p(dmul(_TWENTY, dmax(dabs(least), dabs(most))))
    var lo = ddiv(_YJ_LOW, wide)
    var hi = ddiv(_YJ_HIGH, wide)
    var lo2 = dsub(D64_TWO, hi)
    var hi2 = dsub(D64_TWO, lo)
    if dlt(most, D64_ZERO):
        lo = lo2
        hi = hi2
    elif dlt(least, D64_ZERO):
        lo = dmax(lo2, lo)
        hi = dmin(hi2, hi)
    _put_d(f, p(q, 1), lo)
    _put_d(f, p(q, 1) + 2, hi)
    _put_d(f, p(q, 1) + 4, D64_ONE)
    st_put64(f, p(q, 1) + 6, 0)


def sy_root_start_unit(t: Int, f: FP, q: IP):
    """q = [STATE, VAL, DROP, ROOTS]; t = 0, 1. The two crossings' states: from the best point outwards by a half (up, then down), the
    target the likelihood there less DROP."""
    var best = _get_d(f, p(q, 0) + 4)
    var root = p(q, 3) + 2 * SY_STATE * t
    _put_d(f, root, best)
    _put_d(f, root + 2, dadd(best, D64_HALF) if t == 0 else dsub(best, D64_HALF))
    st_put64(f, root + 4, 0)
    _put_d(f, root + 6, dsub(_get_d(f, p(q, 1)), _get_d(f, p(q, 2))))


def sy_root_step_unit(t: Int, f: FP, q: IP):
    """q = [VAL, CAND, K, ROOT]; t = 0. Between the last point that reaches the target and the first that does not; before any
    fails, the next stretch outwards, twice as long."""
    var root = p(q, 3)
    var k = p(q, 2)
    var target = _get_d(f, root + 6)
    var at = k
    for i in range(1, k):  # small-loop(the points of one round)
        if not dge(_get_d(f, p(q, 0) + 2 * i), target):
            at = i
            break
    if at < k:
        _put_d(f, root, _get_d(f, p(q, 1) + 2 * (at - 1)))
        _put_d(f, root + 2, _get_d(f, p(q, 1) + 2 * at))
        st_put64(f, root + 4, 1)
    elif st_get64(f, root + 4) != 0:
        _put_d(f, root, _get_d(f, p(q, 1) + 2 * (k - 2)))
    else:
        var from_ = _get_d(f, root)
        var to = _get_d(f, root + 2)
        _put_d(f, root, to)
        _put_d(f, root + 2, dadd(to, dmul(D64_TWO, dsub(to, from_))))


def sy_correlation_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, K, n, VAL, FIT, MEAN]; t = candidate. From SK_DIST_PPCC's sums (the quantiles m and the values y, each about its
    centre: m, m^2, m y, y, y^2, and m's centre) the correlation; FIT (or -1): the least-squares slope and intercept of y on m, and
    the correlation."""
    var nb = p(q, 1)
    var s = SIMD[DType.uint64, 8](0)
    for b in range(nb):  # the candidate's blocks
        var rec = p(q, 0) + 12 * (t * nb + b)
        comptime for k in range(5):  # (the record's sums: each lane a compile-time one, lane w952)
            s[k] = dadd(s[k], _get_d(f, rec + 2 * k))
    var centre = _get_d(f, p(q, 0) + 12 * t * nb + 10)
    var n = dfrom_int(p(q, 3))
    var middle = ddiv(s[0], n)
    var mm = dsub(s[1], dmul(s[0], middle))
    var my = dsub(s[2], dmul(middle, s[3]))
    var yy = dsub(s[4], ddiv(dmul(s[3], s[3]), n))
    var r = D64_NAN
    if dgt(mm, D64_ZERO) and dgt(yy, D64_ZERO):
        r = dmax(dneg(D64_ONE), dmin(D64_ONE, ddiv(my, dsqrt(dmul(mm, yy)))))
    elif dgt(mm, D64_ZERO) and deq(yy, D64_ZERO):
        r = D64_ZERO  # a constant sample's, as linregress answers it (ppcc_plot's; ppcc_max then has no best shape)
    _put_d(f, p(q, 4) + 2 * t, r)
    if p(q, 5) >= 0:
        var slope = ddiv(my, mm)
        var level = dadd(_get_d(f, p(q, 6)), ddiv(s[3], n))
        _put_d(f, p(q, 5), slope)
        _put_d(f, p(q, 5) + 2, dsub(level, dmul(slope, dadd(centre, middle))))
        _put_d(f, p(q, 5) + 4, D64_ZERO if deq(mm, D64_ZERO) or deq(yy, D64_ZERO) else r)  # (linregress' r of a constant)


# ---------------------------------------------------------------- L-moments


def sy_lmoment_sum_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, R, RANGE, REC]; t = c nb + b. Over block b of line c's N sorted values the sums of x_(i) C(i, r) / C(N - 1,
    r), r < R."""
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var orders = p(q, 3)
    var count = st_get64(f, p(q, 4) + 2 * SY_REC * c + 6)
    var at = p(q, 0) + 2 * c * p(q, 1)
    var rec = p(q, 5) + 2 * orders * t
    for r in range(orders):  # small-loop(the orders)
        _put_d(f, rec + 2 * r, D64_ZERO)
    for i in range(b * SU_BLOCK, min(count, (b + 1) * SU_BLOCK)):  # one block's values
        var term = _get_d(f, at + 2 * i)
        for r in range(min(orders, count)):  # small-loop(the orders)
            if r > 0:
                if i < r:
                    break
                term = ddiv(dmul(term, dfrom_int(i - r + 1)), dfrom_int(count - r))
            _put_d(f, rec + 2 * r, dadd(_get_d(f, rec + 2 * r), term))


@always_inline
def _probability_weighted(f: FP, rec: Int, nb: Int, orders: Int, c: Int, count: Int, k: Int) -> D64:
    """The (k + 1)-th sample L-moment: sum_j (-1)^(k - j) C(k, j) C(k + j, j) b_j."""
    var coefficient = D64_ONE if k % 2 == 0 else dneg(D64_ONE)
    var total = D64_ZERO
    for j in range(k + 1):  # small-loop(the moment's terms)
        if j > 0:
            # C(k, j) C(k + j, j) over its value at j - 1: (k - j + 1) (k + j) / j^2, the sign turned
            coefficient = dneg(ddiv(dmul(coefficient, dmul(dfrom_int(k - j + 1), dfrom_int(k + j))),
                                    dmul(dfrom_int(j), dfrom_int(j))))
        var weighted = D64_ZERO
        for b in range(nb):  # the line's blocks
            weighted = dadd(weighted, _get_d(f, rec + 2 * (orders * (c * nb + b) + j)))
        total = dadd(total, dmul(coefficient, ddiv(weighted, dfrom_int(count))))
    return total


def sy_lmoment_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, R, RANGE, ORDERS, count, STANDARD, OMIT, DST, d]; t = o d + c. The sample L-moment of the o-th order on line c, over
    the second from the third on where STANDARD; NaN past the line's count."""
    var d = p(q, 9)
    var o = t // d
    var c = t - o * d
    var range_ = p(q, 3) + 2 * SY_REC * c
    var count = st_get64(f, range_ + 6)
    var order = ldi(f, p(q, 4) + o)
    var val = D64_NAN
    if order <= count and (p(q, 7) != 0 or st_get64(f, range_ + 8) == 0):
        val = _probability_weighted(f, p(q, 0), p(q, 1), p(q, 2), c, count, order - 1)
        if order > 2 and p(q, 6) != 0:
            val = ddiv(val, _probability_weighted(f, p(q, 0), p(q, 1), p(q, 2), c, count, 1))
    _put_d(f, p(q, 8) + 2 * t, val)


# ---------------------------------------------------------------- O'Brien's transform


def sy_spread_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, n, MEAN, REC]; t = block. The sum of (x - mean)^2, the NaNs left out."""
    var mean = _get_d(f, p(q, 2))
    var s = D64_ZERO
    for i in range(t * SU_BLOCK, min(p(q, 1), (t + 1) * SU_BLOCK)):  # one block's values
        var x = _get_d(f, p(q, 0) + 2 * i)
        if disnan(x):
            continue
        var e = dsub(x, mean)
        s = dadd(s, dmul(e, e))
    _put_d(f, p(q, 3) + 2 * t, s)


def sy_spread_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, DST]; t = 0: the blocks' sums."""
    var s = D64_ZERO
    for b in range(p(q, 1)):  # the sample's blocks
        s = dadd(s, _get_d(f, p(q, 0) + 2 * b))
    _put_d(f, p(q, 2), s)


def sy_obrien_unit(t: Int, f: FP, q: IP):
    """q = [X, RANGE, MEAN, SPREAD, DST]; t = value. ((n - 1.5) n (x - mean)^2 - s / 2) / ((n - 1) (n - 2)), s the sum of the
    squares."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var y = D64_NAN
    if not disnan(x):
        var n = dfrom_int(st_get64(f, p(q, 1) + 6))
        var e = dsub(x, _get_d(f, p(q, 2)))
        var top = dsub(dmul(dmul(dsub(n, _THREE_HALVES), n), dmul(e, e)), dmul(D64_HALF, _get_d(f, p(q, 3))))
        y = ddiv(top, dmul(dsub(n, D64_ONE), dsub(n, D64_TWO)))
    _put_d(f, p(q, 4) + 2 * t, y)


# ---------------------------------------------------------------- sigmaclip


def sy_clip_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, n, STATE, REC]; t = block. Of the values inside the state's interval: how many, and the sums of x - c and its
    square, c the state's centre."""
    var state = p(q, 2)
    var lo = _get_d(f, state)
    var hi = _get_d(f, state + 2)
    var centre = _get_d(f, state + 10)
    var count = 0
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    if st_get64(f, state + 12) == 0:
        for i in range(t * SU_BLOCK, min(p(q, 1), (t + 1) * SU_BLOCK)):  # one block's values
            var x = _get_d(f, p(q, 0) + 2 * i)
            if not (dge(x, lo) and dle(x, hi)):
                continue
            count += 1
            var e = dsub(x, centre)
            s1 = dadd(s1, e)
            s2 = dadd(s2, dmul(e, e))
    var rec = p(q, 3) + 6 * t
    st_put64(f, rec, count)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)


def sy_clip_step_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, PAR, STATE]; t = 0. One pass of the clipping: the limits mean - low sd and mean + high sd (PAR) of the values
    kept so far; done when the last limits took none away."""
    var state = p(q, 3)
    if st_get64(f, state + 12) != 0:
        return
    var count = 0
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for b in range(p(q, 1)):  # the sample's blocks
        var rec = p(q, 0) + 6 * b
        count += st_get64(f, rec)
        s1 = dadd(s1, _get_d(f, rec + 2))
        s2 = dadd(s2, _get_d(f, rec + 4))
    if count == st_get64(f, state + 8):
        st_put64(f, state + 12, 1)
        return
    var n = dfrom_int(count)
    var off = ddiv(s1, n)
    var mean = dadd(_get_d(f, state + 10), off)
    var sd = dsqrt(dmax(D64_ZERO, dsub(ddiv(s2, n), dmul(off, off))))
    var low = dsub(mean, dmul(sd, _get_d(f, p(q, 2))))
    var high = dadd(mean, dmul(sd, _get_d(f, p(q, 2) + 2)))
    _put_d(f, state, dmax(_get_d(f, state), low))
    _put_d(f, state + 2, dmin(_get_d(f, state + 2), high))
    _put_d(f, state + 4, low)
    _put_d(f, state + 6, high)
    st_put64(f, state + 8, count)
    _put_d(f, state + 10, mean)


@always_inline
def _plain_mean_start(f: FP, range_: Int) -> D64:
    """A line's mean, where an iteration over it starts."""
    return ddiv(_get_d(f, range_ + 4), dfrom_int(st_get64(f, range_ + 6)))


def sy_start_unit(t: Int, f: FP, q: IP):
    """q = [RANGE, STATE, CLIP]; t = line. An iteration's first state: expectile's (the mean, not done), or the clipping's (every
    value kept, the mean the centre)."""
    var mean = _plain_mean_start(f, p(q, 0) + 2 * SY_REC * t)
    var state = p(q, 1)
    if p(q, 2) == 0:
        _put_d(f, state + 4 * t, mean)
        st_put64(f, state + 4 * t + 2, 0)
        return
    _put_d(f, state, D64_NEG_INF)
    _put_d(f, state + 2, D64_INF)
    _put_d(f, state + 4, D64_NAN)
    _put_d(f, state + 6, D64_NAN)
    st_put64(f, state + 8, -1)
    _put_d(f, state + 10, mean)
    st_put64(f, state + 12, 0)


def sy_clip_flag_unit(t: Int, f: FP, q: IP):
    """q = [X, STATE, FLAGS]; t = value: 1 where it is kept."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    sti(f, p(q, 2) + t, 1 if dge(x, _get_d(f, p(q, 1))) and dle(x, _get_d(f, p(q, 1) + 2)) else 0)


def sy_clip_take_unit(t: Int, f: FP, q: IP):
    """q = [X, FLAGS, PLACES, DST]; t = value: a kept one to its place."""
    if ldi(f, p(q, 1) + t) != 0:
        _put_d(f, p(q, 3) + 2 * ldi(f, p(q, 2) + t), _get_d(f, p(q, 0) + 2 * t))


# ---------------------------------------------------------------- expectile


def sy_expectile_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, WEIGHTS, n, STATE, REC, nb, OMIT]; t = c nb + b. The weights (or -1: 1 each) and weighted distances x - c of the values
    of block b of line c at or below the line's point c, and of those above it."""
    var nb = p(q, 5)
    var line = t // nb
    var b = t - line * nb
    var state = p(q, 3) + 4 * line
    var at = _get_d(f, state)
    var values = p(q, 0) + 2 * line * p(q, 2)
    var weights = p(q, 1)
    if weights >= 0:
        weights += 2 * line * p(q, 2)
    var s = Array[UInt64, 4](fill=D64_ZERO)  # (an array: the word is chosen by the value's side, at run time; lane w952)
    if st_get64(f, state + 2) == 0:
        for i in range(b * SU_BLOCK, min(p(q, 2), (b + 1) * SU_BLOCK)):  # one block's values
            var x = _get_d(f, values + 2 * i)
            if p(q, 6) != 0 and disnan(x):
                continue
            var e = dsub(x, at)
            var w = _get_d(f, weights + 2 * i) if weights >= 0 else D64_ONE
            var side = 2 if dgt(e, D64_ZERO) else 0
            s[side] = dadd(s[side], w)
            s[side + 1] = dadd(s[side + 1], dmul(w, e))
    for k in range(4):  # small-loop(the record)
        _put_d(f, p(q, 4) + 8 * t + 2 * k, s[k])


def sy_expectile_step_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, ALPHA, STATE, OPEN]; t = line. The mean of all values with weight alpha above the point and 1 - alpha up to it: the
    next point; the last when it moves by no more than rounding (Newton's method on a convex function's slope, which is linear
    between two values). OPEN: 1.0 while the line is not done."""
    var state = p(q, 3) + 4 * t
    st(f, p(q, 4) + t, Float32(0))
    if st_get64(f, state + 2) != 0:
        return
    var s = SIMD[DType.uint64, 4](0)
    for b in range(p(q, 1)):  # the line's blocks
        comptime for k in range(4):  # (the record: each lane a compile-time one, lane w952)
            s[k] = dadd(s[k], _get_d(f, p(q, 0) + 8 * (t * p(q, 1) + b) + 2 * k))
    var alpha = _get_d(f, p(q, 2))
    var under = dsub(D64_ONE, alpha)
    var move = ddiv(dadd(dmul(alpha, s[3]), dmul(under, s[1])), dadd(dmul(alpha, s[2]), dmul(under, s[0])))
    var at = _get_d(f, state)
    var next_ = dadd(at, move)
    _put_d(f, state, next_)
    if not dgt(dabs(move), dmul(_E_15, dabs(next_))) or disnan(next_):
        st_put64(f, state + 2, 1)
    else:
        st(f, p(q, 4) + t, Float32(1))


# ---------------------------------------------------------------- the odds of a table


def sy_odds_unit(t: Int, f: FP, q: IP):
    """q = [PAR, DST]; t = solution: six words of PAR (what is solved for: 0 the mean, 1 the upper tail, 2 the lower; its value; the
    count it is a tail of; the table's total, first row and first column). The odds of Fisher's noncentral law there."""
    var par = p(q, 0) + 12 * t
    var which = 0
    if deq(_get_d(f, par), D64_ONE):
        which = 1
    elif deq(_get_d(f, par), D64_TWO):
        which = 2
    _put_d(f, p(q, 1) + 2 * t, fisher_solve(_get_d(f, par + 2), _get_d(f, par + 4), _get_d(f, par + 6), _get_d(f, par + 8),
                                            _get_d(f, par + 10), which))


# ---------------------------------------------------------------- poisson_means_test, logrank


def sy_poisson_unit(t: Int, f: FP, q: IP):
    """q = [PAR, LOW, DST]; t = place: the mass of the Poisson law of mean PAR at LOW + t (LOW a word)."""
    _put_d(f, p(q, 2) + 2 * t, disc_pmf[DISC_POISSON](dadd(_get_d(f, p(q, 1)), dfrom_int(t)), _get_d(f, p(q, 0)), D64_ZERO,
                                                     D64_ZERO))


def sy_etest_unit(t: Int, f: FP, q: IP):
    """q = [PAR, ONE, TWO, count, ALT, DST]; t = place of the second count. Over the first counts the masses (ONE) of those whose
    statistic is at least as extreme as the sample's, times the second's (TWO). PAR: n1, n2, diff, the sample's statistic, the two
    first places. The statistic is formed in SciPy's order of operations, so a tie with the sample's is one here too."""
    var par = p(q, 0)
    var n1 = _get_d(f, par)
    var n2 = _get_d(f, par + 2)
    var diff = _get_d(f, par + 4)
    var seen = _get_d(f, par + 6)
    var first = _get_d(f, par + 8)
    var alt = p(q, 4)
    var two = ddiv(dadd(_get_d(f, par + 10), dfrom_int(t)), n2)
    var part = ddiv(two, n2)
    var total = D64_ZERO
    for i in range(p(q, 3)):  # the first counts
        var one = ddiv(dadd(first, dfrom_int(i)), n1)
        var z = ddiv(dsub(dsub(one, two), diff), dsqrt(dadd(ddiv(one, n1), part)))
        var beyond = dge(dabs(z), dabs(seen)) if alt == 0 else (dle(z, seen) if alt == 1 else dge(z, seen))
        if beyond:
            total = dadd(total, _get_d(f, p(q, 1) + 2 * i))
    _put_d(f, p(q, 5) + 2 * t, dmul(total, _get_d(f, p(q, 2) + 2 * t)))


@always_inline
def _place_of(f: FP, at: Int, n: Int, x: D64, past: Bool) -> Int:
    """How many of the n sorted values at `at` are below x, or (`past`) at most x."""
    var lo = 0
    var hi = n
    while lo < hi:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        var v = _get_d(f, at + 2 * mid)
        if (not dgt(v, x)) if past else dlt(v, x):
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def logrank_term(x: Int, y: Int, deaths: Int) -> SIMD[DType.uint64, 2]:
    """One death's share of its time's term, with x and y subjects of the two samples at risk and `deaths` dying: the deaths expected in
    X, and their variance (0 with one subject at risk)."""
    var risk = x + y
    var share = ddiv(dfrom_int(x), dfrom_int(risk))
    var spread = D64_ZERO
    if risk > 1:
        spread = dmul(dmul(share, ddiv(dfrom_int(y), dfrom_int(risk))), ddiv(dfrom_int(risk - deaths), dfrom_int(risk - 1)))
    return SIMD[DType.uint64, 2](share, spread)


def sy_logrank_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, nx, Y, ny, REC]; t = block over both sorted samples, X's places first. Each value's share, one over how many are equal
    to it, of its time's term: the deaths expected in X, and their variance."""
    var nx = p(q, 1)
    var ny = p(q, 3)
    var expected = D64_ZERO
    var variance = D64_ZERO
    for i in range(t * SU_BLOCK, min(nx + ny, (t + 1) * SU_BLOCK)):  # one block's values
        var x = _get_d(f, p(q, 0) + 2 * i) if i < nx else _get_d(f, p(q, 2) + 2 * (i - nx))
        var x0 = _place_of(f, p(q, 0), nx, x, False)
        var y0 = _place_of(f, p(q, 2), ny, x, False)
        var deaths = _place_of(f, p(q, 0), nx, x, True) - x0 + _place_of(f, p(q, 2), ny, x, True) - y0
        var term = logrank_term(nx - x0, ny - y0, deaths)
        expected = dadd(expected, term[0])
        variance = dadd(variance, term[1])
    _put_d(f, p(q, 4) + 4 * t, expected)
    _put_d(f, p(q, 4) + 4 * t + 2, variance)


def sy_logrank_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, nx, ALT, STAT, PV]; t = 0. (X's deaths less those expected) / the root of the variance, and its normal p-value."""
    var expected = D64_ZERO
    var variance = D64_ZERO
    for b in range(p(q, 1)):  # the blocks
        expected = dadd(expected, _get_d(f, p(q, 0) + 4 * b))
        variance = dadd(variance, _get_d(f, p(q, 0) + 4 * b + 2))
    var z = ddiv(dsub(dfrom_int(p(q, 2)), expected), dsqrt(variance))
    _put_d(f, p(q, 4), z)
    _put_d(f, p(q, 5), d_normal_p(z, p(q, 3)))


# ---------------------------------------------------------------- the lambda that is answered


#: the halvings of `sy_held_unit`'s interval, and the most transforms it forms (a bracket that doubles to _FAR, and those)
comptime _HALVINGS = 200
comptime _MOST_SIZES = 1300
comptime _FAR = bitcast[DType.uint64](Float64(1.0e300))


def sy_held_unit(t: Int, f: FP, q: IP):
    """q = [FOUND, RANGE, KIND, YMAX, DST]; t = 0. The lambda a transform is answered at, from the search's FOUND. Yeo-Johnson: 1 for a
    sample of zeros alone (they stay zeros). Box-Cox, SciPy's `ymax`: FOUND where the transform of the sample's extreme value, the
    largest or least one, whichever is larger in size, stays within ymax; else the lambda at which it is ymax in size. The
    transform of one value rises with lambda, so a bisection finds it. A NaN, or a ymax that is not finite, holds nothing.
    One loop with one transform in it: the sizes at FOUND, then a bracket from 0 outwards, then the halvings."""
    var found = _get_d(f, p(q, 0))
    var least = _get_d(f, p(q, 1))
    var most = _get_d(f, p(q, 1) + 2)
    var held = found
    if p(q, 2) != SYK_BOXCOX:
        if deq(least, D64_ZERO) and deq(most, D64_ZERO):
            held = D64_ONE
        _put_d(f, p(q, 4), held)
        return
    var ymax = _get_d(f, p(q, 3))
    if disnan(found) or not dlt(ymax, D64_INF):
        _put_d(f, p(q, 4), held)
        return
    var both = dgt(most, D64_ONE) and dlt(least, D64_ONE)
    var x = most if dgt(most, D64_ONE) else least
    var first = D64_ZERO
    var at = found
    var far = found
    var near = D64_ZERO
    var step = D64_ONE
    var rises = False
    var halvings = 0
    var stage = 0 if both else 1
    for _ in range(_MOST_SIZES):  # small-loop(one scalar's bracket and bisection)
        var size = dabs(sx_boxcox(x, at, D64_ZERO))
        var past = dgt(size, ymax)
        if stage == 0:  # (the largest value's; the least one's is next)
            first = size
            x = least
            stage = 1
            continue
        if stage == 1:
            if both and dgt(first, size):
                x = most
                past = dgt(first, ymax)
            if not past:
                break
            rises = dgt(x, D64_ONE)
            at = D64_ZERO
            stage = 2
            continue
        if stage == 2:
            if past and dlt(step, _FAR):
                near = dneg(step) if rises else step
                step = dmul(D64_TWO, step)
                at = near
                continue
            stage = 3
        else:
            if past:
                far = at
            else:
                near = at
            halvings += 1
            if halvings == _HALVINGS:
                held = near
                break
        at = dmul(D64_HALF, dadd(far, near))
    _put_d(f, p(q, 4), held)


@always_inline
def run_sy_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SY_KEY:
        sy_key_unit(t, f, q)
    elif OP == SY_MERGE:
        sy_merge_unit(t, f, q)
    elif OP == SY_UNKEY:
        sy_unkey_unit(t, f, q)
    elif OP == SY_MEDIANS:
        sy_medians_unit(t, f, q)
    elif OP >= SY_RANGE_SUM and OP < SY_RANGE_SUM + 3:
        sy_range_sum[OP - SY_RANGE_SUM](t, f, q)
    elif OP == SY_RANGE:
        sy_range_unit(t, f, q)
    elif OP == SY_LOGS:
        sy_logs_unit(t, f, q)
    elif OP == SY_POWER:
        sy_power_unit(t, f, q)
    elif OP == SY_POWER_SUM:
        sy_power_sum_unit(t, f, q)
    elif OP == SY_POWER_FIN:
        sy_power_fin_unit(t, f, q)
    elif OP == SY_CANDS:
        sy_cands_unit(t, f, q)
    elif OP == SY_STEP:
        sy_step_unit(t, f, q)
    elif OP == SY_BOUNDS:
        sy_bounds_unit(t, f, q)
    elif OP == SY_ROOT_START:
        sy_root_start_unit(t, f, q)
    elif OP == SY_ROOT_STEP:
        sy_root_step_unit(t, f, q)
    elif OP == SY_CORRELATION:
        sy_correlation_unit(t, f, q)
    elif OP == SY_MEAN:
        sy_mean_unit(t, f, q)
    elif OP == SY_LMOMENT_SUM:
        sy_lmoment_sum_unit(t, f, q)
    elif OP == SY_LMOMENT:
        sy_lmoment_unit(t, f, q)
    elif OP == SY_OBRIEN:
        sy_obrien_unit(t, f, q)
    elif OP == SY_SPREAD_SUM:
        sy_spread_sum_unit(t, f, q)
    elif OP == SY_SPREAD:
        sy_spread_unit(t, f, q)
    elif OP == SY_CLIP_SUM:
        sy_clip_sum_unit(t, f, q)
    elif OP == SY_CLIP_STEP:
        sy_clip_step_unit(t, f, q)
    elif OP == SY_CLIP_FLAG:
        sy_clip_flag_unit(t, f, q)
    elif OP == SY_CLIP_TAKE:
        sy_clip_take_unit(t, f, q)
    elif OP == SY_EXPECTILE_SUM:
        sy_expectile_sum_unit(t, f, q)
    elif OP == SY_EXPECTILE_STEP:
        sy_expectile_step_unit(t, f, q)
    elif OP == SY_START:
        sy_start_unit(t, f, q)
    elif OP == SY_ODDS:
        sy_odds_unit(t, f, q)
    elif OP == SY_POISSON:
        sy_poisson_unit(t, f, q)
    elif OP == SY_ETEST:
        sy_etest_unit(t, f, q)
    elif OP == SY_LOGRANK_SUM:
        sy_logrank_sum_unit(t, f, q)
    elif OP == SY_LOGRANK:
        sy_logrank_unit(t, f, q)
    elif OP == SY_HELD:
        sy_held_unit(t, f, q)
