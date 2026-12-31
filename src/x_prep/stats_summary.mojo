# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE SUMMARY STATISTICS (lane w765, 2026-12-23): scipy.stats `gmean`, `hmean`, `pmean`, `tmean`, `tvar`,
`tstd`, `tsem`, `tmin`, `tmax`, `moment`, `skew`, `kurtosis`, `variation`, `gstd`, `kstat`, `kstatvar`, `circmean`,
`circvar`, `circstd`, `gzscore`, `zmap`, `mode`, `trim_mean`, `trimboth`, `trim1`, `median_abs_deviation` and
`directional_stats`, in the prep lane's program model (x_prep/common.mojo: one function per work item, run by the host
over its cores and by one device thread per item, every loop inside a unit ascending, so the host column and every GPU
vendor hold the same words by construction). x_prep/stats_summary_entry.mojo stages them.

ONE REDUCTION, A TABLE OF TERMS AND A TABLE OF FORMS. The data are d lines of n float32 values. `_fold[TERM]` sums what
TERM makes of each value over one block of SU_BLOCK positions of one line (a record of SU_REC 64-bit words: the values
taken, the NaNs, the values outside the domain, three binary64 sums); `_finish[FORM]` folds a line's records in
ascending order and forms one statistic. Each function is a TERM and a FORM (x_prep/stats_summary_entry.mojo names
them), a second pass about a centre where the statistic is about one. TERM and FORM are compile-time words of the stage:
no formula is chosen inside a kernel.

ONE BODY EACH (AGENTS.md "One body per operation"; what these units call, or the entry stages, and never copies):
  the sort            THE RANK of x_prep/sc_prep.mojo, the values scattered to their ranks (iqr's stages): mode, the trims
  the trimmed mean    x_prep/stats_ktests.mojo SK_TRIM / SK_TRIM_FIN (levene's and fligner's trimmed centre)
  the median          x_prep/order_quantile.mojo SP_ORDER_QUANTILE (numpy's); the distances from it SK_ABSDEV (levene's)
  sine and cosine     core/special_elem_d64.mojo `sx_sincos`
  log, exp, power     core/d64_words.mojo
What is new: the table above, a run length over sorted values, the arctangent of a direction, the unit vectors' mean.

PRECISION. The values are float32 (cast once by the core, as every statistic of this family); every sum and every
formula is binary64 over core/d64_words.mojo words (the native double on the host, NVIDIA and AMD, soft binary64 on
Apple: the same words), as SciPy computes on float64 data that float32 holds. trim_mean and median_abs_deviation are the
float32 bodies named above, widened.

A KIND OF MANY WORDS. All of these are ONE kind of the stage table (x_prep/stage_split.mojo): op word SU_BASE + k is a
compile-time row, chosen once per launch by this kind's leaf; no other stage pays for it.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from std.memory import bitcast
from x_prep.common import FP, IP, p, ld, raw, ldi, is_nan, canonical_nan
from core.prep_stage_words import SU_BASE
from x_prep.stats_measures import _get_d, _put_d, st_get64, st_put64
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    dpow, dfma, disnan, dlt, dle, dgt, deq, dneg, dabs, dfrom_int, dfrom_f32, dfloor, dmin, dmax,
)
from core.special_elem_d64 import sx_sincos

#: The op words of this kind: from SU_BASE (core/prep_stage_words.mojo), behind FunctionTransformer's functions

# ---- the terms of `_fold`: op word SU_BASE + SUT_*
#: w x and w
comptime SUT_SUM = 0
#: w log x and w (x = 0 gives -inf, x < 0 NaN, counted)
comptime SUT_LOG = 1
#: w / x and w (x < 0 NaN, counted)
comptime SUT_INV = 2
#: w x^p and w (x < 0 NaN, counted)
comptime SUT_POW = 3
#: (x - c)^2, (x - c)^3, (x - c)^4
comptime SUT_CENTRAL = 4
#: w (log x - c)^2 and w; the values at or below 0 are counted
comptime SUT_LOGDEV = 5
#: (x - c)^k, k an integer
comptime SUT_MOMENT = 6
#: sin(a x) and cos(a x)
comptime SUT_CIRC = 7
#: the smallest and the largest value
comptime SUT_EXTREME = 8
comptime SUT_N = 9

# ---- the forms of `_finish`: op word SU_FORM + SUF_*
comptime SU_FORM = SU_BASE + SUT_N
#: s1 / s2, its exponential, its reciprocal, its power 1/p
comptime SUF_MEAN = 0
comptime SUF_EXPMEAN = 1
comptime SUF_INVMEAN = 2
comptime SUF_POWMEAN = 3
#: pmean for |p| <= 2e-6: exp(c) (1 + p / 2 var(log x)), SciPy's linearization
comptime SUF_LINPOW = 4
comptime SUF_VAR = 5
comptime SUF_STD = 6
comptime SUF_SEM = 7
comptime SUF_VARIATION = 8
comptime SUF_GSTD = 9
comptime SUF_SKEW = 10
comptime SUF_KURT = 11
comptime SUF_MOMENT = 12
comptime SUF_KSTAT2 = 13
comptime SUF_KSTAT3 = 14
comptime SUF_KSTAT4 = 15
comptime SUF_KSTATVAR1 = 16
comptime SUF_KSTATVAR2 = 17
comptime SUF_CIRCMEAN = 18
comptime SUF_CIRCVAR = 19
comptime SUF_CIRCSTD = 20
comptime SUF_MIN = 21
comptime SUF_MAX = 22
comptime SUF_N = 23

# ---- the other units
comptime SU_SCORE = SU_FORM + SUF_N
comptime SU_LOGSCORE = SU_SCORE + 1
comptime SU_RUNS = SU_SCORE + 2
comptime SU_MODE = SU_SCORE + 3
comptime SU_TRIM_TAKE = SU_SCORE + 4
comptime SU_WIDEN_LINE = SU_SCORE + 5
comptime SU_DIR_NORM = SU_SCORE + 6
comptime SU_DIR_SUM = SU_SCORE + 7
comptime SU_DIR_FIN = SU_SCORE + 8
comptime SU_COUNT = SU_SCORE + 9
comptime SU_N = SUT_N + SUF_N + 10

#: positions of a line one unit folds (a size rule: long enough that a record is a small part of the work)
comptime SU_BLOCK = 1024
#: 64-bit words of one record: the values taken, the NaNs, the values outside the domain (integers), three sums (binary64)
comptime SU_REC = 6

#: `_fold`'s FLAGS: a lower / an upper limit, each open (the limit itself is left out) or closed
comptime SU_LOW = 1
comptime SU_LOW_OPEN = 2
comptime SU_HIGH = 4
comptime SU_HIGH_OPEN = 8

#: PAR, binary64 words a call: the two limits, the power (or the angle's factor, period's reciprocal times 2 pi), its
#: reciprocal, ddof, the period and the lower end of the angles
comptime SU_PAR_LOW = 0
comptime SU_PAR_HIGH = 1
comptime SU_PAR_POWER = 2
comptime SU_PAR_ROOT = 3
comptime SU_PAR_DDOF = 4
comptime SU_PAR_PERIOD = 5
comptime SU_PAR_FROM = 6
comptime SU_PARS = 7

#: `_finish`'s FLAGS: nan_policy='omit'; the skewness and kurtosis as they are (bias=True); kurtosis less 3 (fisher=True);
#: circstd's normalize=True; the first moment about the mean, which is 0
comptime SU_ZERO = 16
comptime SU_OMIT = 1
comptime SU_BIASED = 2
comptime SU_FISHER = 4
comptime SU_NORMALIZED = 8
#: skew's and kurtosis': the standardized moment of values that are all equal is 0 (scipy.stats.mstats), not NaN (scipy.stats)
comptime SU_LEVEL = 32

#: float64's machine epsilon (SciPy's finfo(m2.dtype).eps of the zero tests)
comptime _EPS = UInt64(0x3CB0000000000000)
comptime _PI = UInt64(0x400921FB54442D18)
comptime _HALF_PI = UInt64(0x3FF921FB54442D18)
comptime _QUARTER_PI = UInt64(0x3FE921FB54442D18)
#: 0.273, the correction of the arctangent's first guess (below 0.004 off everywhere)
comptime _ATAN_BEND = bitcast[DType.uint64](Float64(0.273))


# ---------------------------------------------------------------- the reduction


@always_inline
def _ipow(x: D64, k: Int) -> D64:
    """x^k for an integer k >= 0 by repeated squaring (numpy's a**k of an integral k to the last bits)."""
    var r = D64_ONE
    var b = x
    var e = k
    while e > 0:  # small-loop(the bits of the order)
        if (e & 1) != 0:
            r = dmul(r, b)
        e = e >> 1
        if e > 0:
            b = dmul(b, b)
    return r


@always_inline
def _take(weighted: Bool, w: D64, y: D64, mut s1: D64, mut s2: D64):
    """y into the sum, times its weight and the weight into the second sum where there are weights."""
    if weighted:
        s1 = dadd(s1, dmul(w, y))
        s2 = dadd(s2, w)
    else:
        s1 = dadd(s1, y)


@always_inline
def _fold[TERM: Int](t: Int, f: FP, q: IP):
    """q = [X, n, nb, W, REC, FLAGS, PAR, CENTRE, K, EACH]; t = c nb + b. The record of line c's block b: over positions
    [b SU_BLOCK, min(n, (b + 1) SU_BLOCK)), the values that are not NaN (nor paired with a NaN weight; W < 0: no weights)
    and lie within the limits of FLAGS and PAR, each as TERM names it (module constants); CENTRE a binary64 word a
    line (EACH 1), or one for every line (EACH 0)."""
    var n = p(q, 1)
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + c * n
    var weights = p(q, 3)
    var weighted = weights >= 0
    var wt = weights + c * n
    var flags = p(q, 5)
    var par = p(q, 6)
    var low = _get_d(f, par + 2 * SU_PAR_LOW)
    var high = _get_d(f, par + 2 * SU_PAR_HIGH)
    var factor = D64_ZERO
    var centre = D64_ZERO
    var order = 0
    comptime if TERM == SUT_POW or TERM == SUT_CIRC:
        factor = _get_d(f, par + 2 * SU_PAR_POWER)
    comptime if TERM == SUT_CENTRAL or TERM == SUT_LOGDEV or TERM == SUT_MOMENT:
        centre = _get_d(f, p(q, 7) + 2 * c * p(q, 9))
    comptime if TERM == SUT_MOMENT:
        order = p(q, 8)
    var cnt = 0
    var nans = 0
    var outside = 0
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    comptime if TERM == SUT_EXTREME:
        s1 = D64_INF
        s2 = D64_NEG_INF
    for i in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's values
        var v = raw(f, at + i)
        var w = D64_ONE
        if weighted:
            var wv = raw(f, wt + i)
            if is_nan(wv):
                nans += 1
                continue
            w = dfrom_f32(wv)
        if is_nan(v):
            nans += 1
            continue
        var x = dfrom_f32(v)
        if flags != 0:
            if (flags & SU_LOW) != 0 and (dlt(x, low) or ((flags & SU_LOW_OPEN) != 0 and deq(x, low))):
                continue
            if (flags & SU_HIGH) != 0 and (dgt(x, high) or ((flags & SU_HIGH_OPEN) != 0 and deq(x, high))):
                continue
        cnt += 1
        comptime if TERM == SUT_SUM:
            _take(weighted, w, x, s1, s2)
        elif TERM == SUT_LOG or TERM == SUT_LOGDEV:
            var l: D64
            if dgt(x, D64_ZERO):
                l = dlog(x)
            else:
                var zero = deq(x, D64_ZERO)
                l = D64_NEG_INF if zero else D64_NAN
                if TERM == SUT_LOGDEV or not zero:
                    outside += 1
            comptime if TERM == SUT_LOGDEV:
                l = dsub(l, centre)
                l = dmul(l, l)
            _take(weighted, w, l, s1, s2)
        elif TERM == SUT_INV or TERM == SUT_POW:
            var y = D64_NAN
            if dlt(x, D64_ZERO):
                outside += 1
            else:
                comptime if TERM == SUT_INV:
                    y = ddiv(D64_ONE, dabs(x))
                else:
                    y = dpow(dabs(x), factor)
            _take(weighted, w, y, s1, s2)
        elif TERM == SUT_CENTRAL:
            var e = dsub(x, centre)
            var e2 = dmul(e, e)
            s1 = dadd(s1, e2)
            s2 = dadd(s2, dmul(e2, e))
            s3 = dadd(s3, dmul(e2, e2))
        elif TERM == SUT_MOMENT:
            var e = dsub(x, centre)
            var y = _ipow(e, abs(order))
            s1 = dadd(s1, y if order >= 0 else ddiv(D64_ONE, y))
        elif TERM == SUT_CIRC:
            var wave = sx_sincos(dmul(x, factor))
            s1 = dadd(s1, wave[0])
            s2 = dadd(s2, wave[1])
        else:
            s1 = dmin(s1, x)
            s2 = dmax(s2, x)
    comptime if TERM == SUT_SUM or TERM == SUT_LOG or TERM == SUT_INV or TERM == SUT_POW or TERM == SUT_LOGDEV:
        if not weighted:
            s2 = dfrom_int(cnt)
    var rec = p(q, 4) + 2 * SU_REC * t
    st_put64(f, rec, cnt)
    st_put64(f, rec + 2, nans)
    st_put64(f, rec + 4, outside)
    _put_d(f, rec + 6, s1)
    _put_d(f, rec + 8, s2)
    _put_d(f, rec + 10, s3)


@fieldwise_init
struct _Line(Copyable, Movable):
    """A line's records, folded."""
    var cnt: Int
    var nans: Int
    var s1: D64
    var s2: D64
    var s3: D64


@always_inline
def _line[EXTREME: Bool](f: FP, rec: Int, nb: Int) -> _Line:
    """The nb records at `rec`, ascending: sums, or (EXTREME) the smaller of the first words and the larger of the
    second."""
    var cnt = st_get64(f, rec)
    var nans = st_get64(f, rec + 2)
    var s1 = _get_d(f, rec + 6)
    var s2 = _get_d(f, rec + 8)
    var s3 = _get_d(f, rec + 10)
    for b in range(1, nb):  # the line's blocks
        var at = rec + 2 * SU_REC * b
        cnt += st_get64(f, at)
        nans += st_get64(f, at + 2)
        comptime if EXTREME:
            s1 = dmin(s1, _get_d(f, at + 6))
            s2 = dmax(s2, _get_d(f, at + 8))
        else:
            s1 = dadd(s1, _get_d(f, at + 6))
            s2 = dadd(s2, _get_d(f, at + 8))
            s3 = dadd(s3, _get_d(f, at + 10))
    return _Line(cnt, nans, s1, s2, s3)


@always_inline
def su_angle(s: D64, c: D64) -> D64:
    """The angle of the direction (c, s), in (-pi, pi]: numpy's arctan2(s, c), 0 for the zero vector, NaN for NaN. A first
    guess from the ratio of the smaller to the larger component (below 0.004 off), then twice the angle still between
    the guess and the direction, whose sine is s cos(a) - c sin(a) over the length: its cube is what each step leaves, so
    the second leaves rounding only, relative to a small angle too."""
    if disnan(s) or disnan(c):
        return D64_NAN
    var y = dabs(s)
    var x = dabs(c)
    var top = dmax(x, y)
    if deq(top, D64_ZERO):
        return D64_ZERO
    y = ddiv(y, top)
    x = ddiv(x, top)
    var r = dsqrt(dadd(dmul(x, x), dmul(y, y)))
    y = ddiv(y, r)
    x = ddiv(x, r)
    var ratio = ddiv(dmin(x, y), dmax(x, y))
    var a = dmul(ratio, dadd(_QUARTER_PI, dmul(_ATAN_BEND, dsub(D64_ONE, ratio))))
    if dgt(y, x):
        a = dsub(_HALF_PI, a)
    for _ in range(2):  # small-loop(two corrections)
        var wave = sx_sincos(a)
        a = dadd(a, dsub(dmul(y, wave[1]), dmul(x, wave[0])))
    if dlt(c, D64_ZERO):
        a = dsub(_PI, a)
    return dneg(a) if dlt(s, D64_ZERO) else a


@always_inline
def _factor(cnt: Int, ddof: D64) -> D64:
    """n / (n - ddof), NaN where n - ddof <= 0 (SciPy's `_xp_var`)."""
    var nn = dfrom_int(cnt)
    var nc = dsub(nn, ddof)
    return ddiv(nn, nc) if dgt(nc, D64_ZERO) else D64_NAN


@always_inline
def _kstat2(s: _Line) -> D64:
    return ddiv(s.s1, dfrom_int(s.cnt - 1))


@always_inline
def _kstat4(s: _Line) -> D64:
    """k4 = (n (n + 1) S4 - 3 (n - 1) S2^2) / ((n - 1)(n - 2)(n - 3)), S2 and S4 the sums about the mean."""
    var n = s.cnt
    var a = dmul(dmul(dfrom_int(n), dfrom_int(n + 1)), s.s3)
    var b = dmul(dfrom_int(3 * (n - 1)), dmul(s.s1, s.s1))
    return ddiv(dsub(a, b), dmul(dmul(dfrom_int(n - 1), dfrom_int(n - 2)), dfrom_int(n - 3)))


@always_inline
def _finish[FORM: Int](t: Int, f: FP, q: IP):
    """q = [REC, nb, FLAGS, PAR, CENTRE, OUT]; t = line c. The statistic FORM of the line's folded records (module
    constants), a binary64 word: NaN for a line holding a NaN unless FLAGS says 'omit', or with no value left."""
    var nb = p(q, 1)
    var flags = p(q, 2)
    var par = p(q, 3)
    comptime EXTREME = FORM == SUF_MIN or FORM == SUF_MAX
    var s = _line[EXTREME](f, p(q, 0) + 2 * SU_REC * t * nb, nb)
    var r = D64_NAN
    if s.cnt > 0 and (s.nans == 0 or (flags & SU_OMIT) != 0):
        var nn = dfrom_int(s.cnt)
        comptime if FORM == SUF_MEAN:
            r = ddiv(s.s1, s.s2)
        elif FORM == SUF_EXPMEAN:
            r = dexp(ddiv(s.s1, s.s2))
        elif FORM == SUF_INVMEAN:
            r = ddiv(D64_ONE, ddiv(s.s1, s.s2))
        elif FORM == SUF_POWMEAN:
            r = dpow(ddiv(s.s1, s.s2), _get_d(f, par + 2 * SU_PAR_ROOT))
        elif FORM == SUF_LINPOW:
            var half = dmul(D64_HALF, _get_d(f, par + 2 * SU_PAR_POWER))
            r = dmul(dexp(_get_d(f, p(q, 4) + 2 * t)), dadd(D64_ONE, dmul(half, ddiv(s.s1, s.s2))))
        elif FORM == SUF_VAR or FORM == SUF_STD or FORM == SUF_SEM or FORM == SUF_GSTD:
            r = dmul(ddiv(s.s1, nn), _factor(s.cnt, _get_d(f, par + 2 * SU_PAR_DDOF)))
            comptime if FORM != SUF_VAR:
                r = dsqrt(r)
            comptime if FORM == SUF_SEM:
                r = ddiv(r, dsqrt(nn))
            comptime if FORM == SUF_GSTD:
                r = dexp(r)
        elif FORM == SUF_VARIATION:
            var ddof = _get_d(f, par + 2 * SU_PAR_DDOF)
            var mean = _get_d(f, p(q, 4) + 2 * t)
            var plain = dsqrt(ddiv(s.s1, nn))
            if deq(ddof, nn):
                # no degree of freedom left: SciPy's signed infinity, NaN without any spread
                if dgt(plain, D64_ZERO):
                    r = D64_NEG_INF if (mean >> 63) != 0 else D64_INF
            else:
                r = ddiv(dmul(plain, dsqrt(_factor(s.cnt, ddof))), mean)
        elif FORM == SUF_SKEW or FORM == SUF_KURT:
            var m2 = ddiv(s.s1, nn)
            var near = dmul(_EPS, _get_d(f, p(q, 4) + 2 * t))
            if dgt(m2, dmul(near, near)):
                comptime if FORM == SUF_SKEW:
                    r = ddiv(ddiv(s.s2, nn), dmul(m2, dsqrt(m2)))
                    if (flags & SU_BIASED) == 0 and s.cnt > 2:
                        r = dmul(ddiv(dsqrt(dmul(nn, dfrom_int(s.cnt - 1))), dfrom_int(s.cnt - 2)), r)
                else:
                    r = ddiv(ddiv(s.s3, nn), dmul(m2, m2))
                    if (flags & SU_BIASED) == 0 and s.cnt > 3:
                        var n1 = dfrom_int(s.cnt - 1)
                        var a = dsub(dmul(dmul(n1, dfrom_int(s.cnt + 1)), r), dmul(dfrom_int(3), dmul(n1, n1)))
                        r = dadd(ddiv(a, dmul(dfrom_int(s.cnt - 2), dfrom_int(s.cnt - 3))), dfrom_int(3))
                    if (flags & SU_FISHER) != 0:
                        r = dsub(r, dfrom_int(3))
            elif (flags & SU_LEVEL) != 0:  # (values that are all equal, in scipy.stats.mstats; read for such a line alone)
                r = D64_ZERO
                comptime if FORM == SUF_KURT:
                    if (flags & SU_FISHER) != 0:
                        r = dneg(dfrom_int(3))
        elif FORM == SUF_MOMENT:
            r = D64_ZERO if (flags & SU_ZERO) != 0 else ddiv(s.s1, nn)
        elif FORM == SUF_KSTAT2:
            r = _kstat2(s)
        elif FORM == SUF_KSTAT3:
            r = ddiv(dmul(nn, s.s2), dmul(dfrom_int(s.cnt - 1), dfrom_int(s.cnt - 2)))
        elif FORM == SUF_KSTAT4:
            r = _kstat4(s)
        elif FORM == SUF_KSTATVAR1:
            r = ddiv(_kstat2(s), nn)
        elif FORM == SUF_KSTATVAR2:
            var k2 = _kstat2(s)
            var a = dmul(dmul(D64_TWO, nn), dmul(k2, k2))
            r = ddiv(dadd(a, dmul(dfrom_int(s.cnt - 1), _kstat4(s))), dmul(nn, dfrom_int(s.cnt + 1)))
        elif FORM == SUF_CIRCMEAN:
            var period = _get_d(f, par + 2 * SU_PAR_PERIOD)
            var start = _get_d(f, par + 2 * SU_PAR_FROM)
            var turned = dsub(dmul(su_angle(s.s1, s.s2), ddiv(period, dmul(D64_TWO, _PI))), start)
            r = dadd(dfma(dneg(dfloor(ddiv(turned, period))), period, turned), start)
        elif FORM == SUF_CIRCVAR or FORM == SUF_CIRCSTD:
            var sm = ddiv(s.s1, nn)
            var cm = ddiv(s.s2, nn)
            var length = dmin(dsqrt(dadd(dmul(sm, sm), dmul(cm, cm))), D64_ONE)
            comptime if FORM == SUF_CIRCVAR:
                r = dsub(D64_ONE, length)
            else:
                r = D64_INF
                if disnan(length):
                    r = D64_NAN
                elif dgt(length, D64_ZERO):
                    r = dsqrt(dabs(dmul(D64_TWO, dlog(length))))
                if (flags & SU_NORMALIZED) == 0:
                    r = dmul(r, ddiv(_get_d(f, par + 2 * SU_PAR_PERIOD), dmul(D64_TWO, _PI)))
        elif FORM == SUF_MIN:
            r = s.s1
        else:
            r = s.s2
    _put_d(f, p(q, 5) + 2 * t, r)


def su_count_unit(t: Int, f: FP, q: IP):
    """q = [REC, OUT, WORD]; t = record. The count in word WORD of one record (0 the values taken, 1 the NaNs, 2 the values
    outside the domain) as 0 or 1 in a float32 word: a flag the entry sums (x_prep/stats_measures_entry.mojo
    `_fsum_tree`)."""
    f.unsafe_store(p(q, 1) + t, Float32(1.0) if st_get64(f, p(q, 0) + 2 * SU_REC * t + 2 * p(q, 2)) > 0 else Float32(0.0))


# ---------------------------------------------------------------- scores


@always_inline
def _score[LOGARITHM: Bool](t: Int, f: FP, q: IP):
    """q = [X, n, CENTRE, STD, OUT, SELF]; t = c n + i. (x - centre) / std of line c (LOGARITHM: of log x), a binary64
    word: NaN stays NaN. SELF: the centre and deviation are the scored values' own, and a deviation at most |eps mean| is
    none (SciPy's zero test): NaN."""
    var c = t // p(q, 1)
    var v = raw(f, p(q, 0) + t)
    var r = D64_NAN
    if not is_nan(v):
        var x = dfrom_f32(v)
        comptime if LOGARITHM:
            x = dlog(x) if dgt(x, D64_ZERO) else (D64_NEG_INF if deq(x, D64_ZERO) else D64_NAN)
        var centre = _get_d(f, p(q, 2) + 2 * c)
        var std = _get_d(f, p(q, 3) + 2 * c)
        if p(q, 5) == 0 or not dle(std, dabs(dmul(_EPS, centre))):
            r = ddiv(dsub(x, centre), std)
    _put_d(f, p(q, 4) + 2 * t, r)


# ---------------------------------------------------------------- mode


def su_runs_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, REC]; t = c nb + b. The longest run of equal values that begins in block b of line c's m
    sorted values (START), the first of the longest: its length and its first position, two integers. A run is measured
    only where it could beat the best so far (the value `best` places on is the same), its end by a binary search."""
    var n = p(q, 1)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var at = p(q, 0) + c * n
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var best = 0
    var where_ = 0
    for i in range(b * SU_BLOCK, min(m, (b + 1) * SU_BLOCK)):  # one block's values
        var v = ld(f, at + i)
        if i > 0 and ld(f, at + i - 1) == v:
            continue
        if i + best >= m or ld(f, at + i + best) != v:
            continue
        var lo = i + best  # holds v
        var hi = m  # past the last v
        while hi - lo > 1:  # small-loop(a binary search)
            var mid = (lo + hi) // 2
            if ld(f, at + mid) == v:
                lo = mid
            else:
                hi = mid
        best = hi - i
        where_ = i
    st_put64(f, p(q, 4) + 4 * t, best)
    st_put64(f, p(q, 4) + 4 * t + 2, where_)


def su_mode_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, SORTED, n, START, OMIT, MODE, COUNT]; t = line c. The smallest of the most frequent values and how
    often it stands. Unless OMIT the line's NaNs are one value, greater than every other (SciPy's rule): the mode where
    they outnumber every other value. A line without a value: NaN, 0."""
    var nb = p(q, 1)
    var n = p(q, 3)
    var best = 0
    var pos = 0
    for b in range(nb):  # the line's blocks
        var at = p(q, 0) + 4 * (t * nb + b)
        var len_ = st_get64(f, at)
        if len_ > best:
            best = len_
            pos = st_get64(f, at + 2)
    var r = D64_NAN
    if best > 0:
        r = dfrom_f32(ld(f, p(q, 2) + t * n + pos))
    if p(q, 5) == 0:
        var nans = n - ldi(f, p(q, 4) + 2 * t + 1)
        if nans > best:
            best = nans
            r = D64_NAN
    _put_d(f, p(q, 6) + 2 * t, r)
    st_put64(f, p(q, 7) + 2 * t, best)


# ---------------------------------------------------------------- the trims


def su_trim_take_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, DESC, CUT, OUT]; t = value of the answer. DESC (int words, SP_ORDER_GATHER's form): the
    answer's rank, its extents, the stride of each axis among the d lines of n sorted values. The value CUT places past
    its coordinate in its line, NaN past the line's last value (numpy sorts NaNs last)."""
    var n = p(q, 1)
    var d = p(q, 3)
    var r = ldi(f, d)
    var rest = t
    var off = 0
    for kk in range(r):  # small-loop(the array's axes: at most 8)
        var k = r - 1 - kk
        var e = ldi(f, d + 1 + k)
        off += (rest % e) * ldi(f, d + 1 + r + k)
        rest = rest // e
    var c = off // n
    var pos = off - c * n + p(q, 4)
    var v = canonical_nan()
    if pos < ldi(f, p(q, 2) + 2 * c + 1):
        v = raw(f, p(q, 0) + c * n + pos)
    f.unsafe_store(p(q, 5) + t, v)


def su_widen_line_unit(t: Int, f: FP, q: IP):
    """q = [SRC, START, n, OMIT, SCALE, OUT]; t = line. One float32 answer a line over a binary64 divisor, widened: NaN for
    a line holding a NaN (START's count below n) unless OMIT."""
    var v = raw(f, p(q, 0) + t)
    var r = D64_NAN
    if not is_nan(v) and (p(q, 3) != 0 or ldi(f, p(q, 1) + 2 * t + 1) == p(q, 2)):
        r = ddiv(dfrom_f32(v), _get_d(f, p(q, 4)))
    _put_d(f, p(q, 5) + 2 * t, r)


# ---------------------------------------------------------------- directional_stats


def su_dir_norm_unit(t: Int, f: FP, q: IP):
    """q = [X, P, NORM]; t = vector. The Euclidean length of one vector of P components, a binary64 word."""
    var w = p(q, 1)
    var at = p(q, 0) + t * w
    var s = D64_ZERO
    for j in range(w):  # the vector's components
        var x = dfrom_f32(raw(f, at + j))
        s = dadd(s, dmul(x, x))
    _put_d(f, p(q, 2) + 2 * t, dsqrt(s))


def su_dir_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, n, P, nb, NORM, REC]; t = (g P + j) nb + b. Component j of group g's n vectors, each over its length (NORM
    < 0: as given), summed over block b."""
    var n = p(q, 1)
    var w = p(q, 2)
    var nb = p(q, 3)
    var s_ = t // nb
    var b = t - s_ * nb
    var g = s_ // w
    var j = s_ - g * w
    var at = p(q, 0) + g * n * w + j
    var norms = p(q, 4)
    var s = D64_ZERO
    for i in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's vectors
        var x = dfrom_f32(raw(f, at + i * w))
        if norms >= 0:
            x = ddiv(x, _get_d(f, norms + 2 * (g * n + i)))
        s = dadd(s, x)
    _put_d(f, p(q, 5) + 2 * t, s)


def su_dir_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, n, P, nb, DIRECTION, LENGTH]; t = group g. The mean vector, its length and it over that length."""
    var w = p(q, 2)
    var nb = p(q, 3)
    var dst = p(q, 4) + 2 * t * w
    var nn = dfrom_int(p(q, 1))
    var ss = D64_ZERO
    for j in range(w):  # the vector's components
        var s = D64_ZERO
        for b in range(nb):  # the group's blocks
            s = dadd(s, _get_d(f, p(q, 0) + 2 * ((t * w + j) * nb + b)))
        s = ddiv(s, nn)
        ss = dadd(ss, dmul(s, s))
        _put_d(f, dst + 2 * j, s)
    var length = dsqrt(ss)
    for j in range(w):  # the vector's components
        _put_d(f, dst + 2 * j, ddiv(_get_d(f, dst + 2 * j), length))
    _put_d(f, p(q, 5) + 2 * t, length)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_su_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP < SU_FORM:
        _fold[OP - SU_BASE](t, f, q)
    elif OP < SU_FORM + SUF_N:
        _finish[OP - SU_FORM](t, f, q)
    elif OP == SU_SCORE:
        _score[False](t, f, q)
    elif OP == SU_LOGSCORE:
        _score[True](t, f, q)
    elif OP == SU_RUNS:
        su_runs_unit(t, f, q)
    elif OP == SU_MODE:
        su_mode_unit(t, f, q)
    elif OP == SU_TRIM_TAKE:
        su_trim_take_unit(t, f, q)
    elif OP == SU_WIDEN_LINE:
        su_widen_line_unit(t, f, q)
    elif OP == SU_DIR_NORM:
        su_dir_norm_unit(t, f, q)
    elif OP == SU_DIR_SUM:
        su_dir_sum_unit(t, f, q)
    elif OP == SU_DIR_FIN:
        su_dir_fin_unit(t, f, q)
    elif OP == SU_COUNT:
        su_count_unit(t, f, q)
