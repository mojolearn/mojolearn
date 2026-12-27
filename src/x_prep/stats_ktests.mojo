# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE K-SAMPLE, GOODNESS-OF-FIT AND NORMALITY TESTS (lane w731, 2026-12-23): scipy.stats `kruskal`,
`friedmanchisquare`, `alexandergovern`, `levene`, `bartlett`, `fligner`, `ks_1samp`, `kstest`, `shapiro`, `normaltest`,
`jarque_bera` and `anderson`, in the prep lane's program model (x_prep/common.mojo: one function per work item, run by
the host over its cores and by one device thread per item, every loop inside a unit ascending, so the host column and
every GPU vendor hold the same words by construction). x_prep/stats_ktests_entry.mojo stages them. The exact tests'
units are x_prep/stats_exact.mojo's; both files' kinds are here (SK_*).

ONE BODY EACH (AGENTS.md "One body per operation"; what these units call, or the entry stages, and never copies):
  the sort                 THE RANK of x_prep/sc_prep.mojo (sorted chunks, `_rank_before`'s exact counts), the values
                           scattered to their ranks where a test needs the sorted sample (iqr's stages)
  the column statistics    x_prep/blocked.mojo colb_* (alexandergovern, bartlett, normaltest, jarque_bera, levene)
  the one-way ANOVA        x_prep/stats_measures.mojo SM_ANOVA and SM_FIN_F (f_oneway's): levene is that F over the
                           distances from each sample's centre
  the third and fourth moments   SM_M34 / SM_M34_FIN (describe's)
  the median               x_prep/order_quantile.mojo SP_ORDER_QUANTILE (numpy's)
  the reference CDFs       core/special_tails_eval.mojo `_dist_eval` (stats.norm.cdf ..)
  the exact Kolmogorov-Smirnov tails   x_prep/scorecard.mojo `sc_kstwo_sf` / `_ks_smirnov` (ks_2samp's), the limit law
                           core/special_dist_d64.mojo `sx_kolmogorov` (special.kolmogorov's)
  the chi-square, F and normal tails   core/tails_d64.mojo, core/special_d64.mojo
What is new here: the rank sums over k samples, the trimmed mean, the normal scores of fligner, the finishing formulas,
Shapiro and Wilk's weighted sums, the distance between an empirical and a given CDF, the fits and the sum of
Anderson and Darling's statistic.

THE LAYOUT. The k samples of a test, each planned as lines (d tests of n_j values), are placed side by side in one pool:
test c's line holds N = n_1 + .. + n_k values, sample j's at its offset. SEG (int words, 3 a segment: the sample, the
first position, one past the last) cuts the line into runs of at most SK_BLOCK positions inside one sample: one unit
folds one segment of one test, and a finishing unit per test folds the segments ascending. The friedman test ranks
across samples: its lines are the n d rows of k values, and SEG cuts the rows of each sample.

EXACT INTEGERS. A rank enters as LESS + UPTO + 1, twice the 1-based average rank, and every rank sum and tie term is an
exact integer; the statistics are formed from the sums' distances from their expectation (R_j - n_j (N + 1) / 2, an
exact half integer), so H and Friedman's statistic lose nothing to the cancellation of SciPy's form
12 / (N (N + 1)) sum R_j^2 / n_j - 3 (N + 1).

PRECISION. The data are float32 (cast once by the core). The sums of ranks are integers; the sums over the normal
scores, the sorted sample (shapiro, anderson) and the CDF distances are binary64 folds over core/d64_words.mojo words;
the column statistics are the float32 folds f_oneway and describe already take. SciPy computes in float64 throughout.

Every product is pinned (`dmul`, `mul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from x_prep.common import FP, IP, p, ld, raw, st, ldi, is_nan, canonical_nan
from x_prep.prims import add, acc_add, sub, div
from x_prep.stats_search_step import SEARCH_BLOCK, SEARCH_REC
from x_prep.sc_prep import _rank_before, _rank_order
from x_prep.scorecard import _ks_smirnov, sc_kstwo_sf
from x_prep.stats_measures import (
    SM_BASE, SM_N, SM_CS_MEAN, SM_CS_VAR, SM_CS_MIN, SM_CS_MAX, SM_CS_ROWS, _get_d, _put_d, _put, _two_word, _mul2_add,
    _carry, _tanh, st_get64, st_put64,
)
from x_prep.stats_exact import (
    sx_binomtest_unit, sx_binom_ci_unit, sx_fisher_unit, sx_rxc_unit, sx_rxc_count_unit, sx_barnard_row_unit,
    sx_boschloo_row_unit, sx_nuisance_max_unit, sx_fold_unit, _LN2,
)
from checks.numerics import ftz
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dfrom_int, dfrom_f32, dfloor, dto_int, dmin, dmax,
)
from core.special_d64 import sd_log1mexp, sd_log1p, sd_log_expit, sd_ndtr, sd_ndtri
from core.special_dist_d64 import sx_kolmogorov
from core.contin_laws import law_log_shape, law_logpdf_at, law_tail_side
from core.special_tails_eval import (
    _dist_eval, _dist_lower, _dist_ok, _dist_upper, _std_cdf, _std_logpdf, disc_row, dist_discrete, dist_fourth, dist_loc, law_row,
    ST_CDF, ST_DISC_LAST, ST_DIST_COUNT, ST_MORE, ST_PPF, _std_tail_ask,
)
from core.discrete_d64 import DISC_CDF, DISC_LOGPMF, disc_eval, disc_eval_inlined, disc_lower, disc_ok, disc_upper
from core.tails_d64 import _q, d_chdtrc, d_log_ndtr, D_TAIL_LESS, D_TAIL_GREATER, D_BETA_VALUE

#: The op range of these units: right after the statistics measures' (x_prep/stats_measures.mojo SM_BASE + SM_N = 568),
#: the last kinds of the stage table (its bound: x_prep/stage_split.mojo).
comptime SK_BASE = SM_BASE + SM_N
comptime SK_PLACE = SK_BASE + 0
comptime SK_ABSDEV = SK_BASE + 1
comptime SK_RANKS = SK_BASE + 2
comptime SK_RANKS_ROW = SK_BASE + 3
comptime SK_KRUSKAL = SK_BASE + 4
comptime SK_FRIEDMAN = SK_BASE + 5
comptime SK_TRIM = SK_BASE + 6
comptime SK_TRIM_FIN = SK_BASE + 7
comptime SK_SCORES = SK_BASE + 8
comptime SK_FLIGNER = SK_BASE + 9
comptime SK_BARTLETT = SK_BASE + 10
comptime SK_ALEXGOV = SK_BASE + 11
comptime SK_SHAPIRO = SK_BASE + 12
comptime SK_SHAPIRO_FIN = SK_BASE + 13
comptime SK_NORMALTEST = SK_BASE + 14
comptime SK_JARQUE = SK_BASE + 15
#: the three-parameter Weibull fit of anderson (lane w731a)
comptime SK_WB_SUMS = SK_BASE + 16
comptime SK_WB_STEP = SK_BASE + 17
comptime SK_WB_NARROW = SK_BASE + 18
comptime SK_WB_AD_SUM = SK_BASE + 19
comptime SK_BINOMTEST = SK_BASE + 20
comptime SK_BINOM_CI = SK_BASE + 21
comptime SK_KS_FIN = SK_BASE + 22
comptime SK_AD_MOMENTS = SK_BASE + 23
comptime SK_AD_START = SK_BASE + 24
comptime SK_AD_GUMBEL = SK_BASE + 25
comptime SK_AD_GUMBEL_STEP = SK_BASE + 26
comptime SK_AD_LOGISTIC = SK_BASE + 27
comptime SK_AD_LOGISTIC_STEP = SK_BASE + 28
#: Anderson and Darling's sum, one kind per family (AD_NORM .. AD_GUMBEL)
comptime SK_AD_SUM = SK_BASE + 29
comptime SK_AD_FIN = SK_BASE + 33
comptime SK_FISHER = SK_BASE + 34
comptime SK_RXC = SK_BASE + 35
comptime SK_RXC_COUNT = SK_BASE + 36
comptime SK_BARNARD = SK_BASE + 37
comptime SK_BOSCHLOO = SK_BASE + 38
comptime SK_NUISANCE = SK_BASE + 39
comptime SK_FOLD = SK_BASE + 40
#: ONE KIND OF THE STAGE TABLE, ONE WORD A DISTRIBUTION (audit w745a): op word SK_DIST + d is a block over a sample under
#: distribution d of core/special_tails_eval.mojo (ST_NORM .., the discrete ones have none), a compile-time choice of formula:
#: the CDF distances of ks_1samp (word 6 SK_DIST_KS) or the log densities' sum of nnlf and of a fit's search (SK_DIST_NLL). The dispatch's leaf of
#: this kind chooses the distribution (x_prep/stage_split.mojo STAGE_ROWS), so no other stage pays for it.
comptime SK_DIST = SK_BASE + 41
comptime SK_N = 41 + ST_DIST_COUNT
comptime SK_DIST_KS = 0
comptime SK_DIST_NLL = 1
#: (lane w765b) the squared distances of the middle ranks from the CDF, cramervonmises'
comptime SK_DIST_CVM = 2
#: (lane w803) the probability plots': the quantiles at given probabilities, and at the candidates of a shape the sums their
#: correlation with a sorted sample is made of
comptime SK_DIST_PPF = 3
comptime SK_DIST_PPCC = 4
#: (lane w810) the sums of the logarithms of the spacings, stats.fit's method 'mse'
comptime SK_DIST_SPACING = 5
#: the formulas of a continuous law's block: the six words above, 0 .. 5 (`sk_dist_form_unit`; x_prep/device.mojo `_launch_form`)
comptime SK_DIST_FORMS = 6

#: positions a segment holds (a size rule: long enough that a segment's record is a small part of its work); the number is
#: stated once, beside the search step that reads the fits' blocks (x_prep/stats_search_step.mojo, a leaf: lane w815)
comptime SK_BLOCK = SEARCH_BLOCK
#: int64 words of one rank record: the doubled rank sum, the tie term (hi, lo), the values counted
comptime SK_REC = 4
#: float64 words of one Shapiro record: sum m_i^2, sum y, sum m_i y, sum y^2
comptime SK_SW_REC = 4
#: float64 words of one CDF-distance record: D+, its value, D-, its value
comptime SK_KS_REC = 4
#: float64 words of one Anderson fit record (the search step's record: x_prep/stats_search_step.mojo)
comptime SK_AD_REC = SEARCH_REC
#: the Anderson fit's state, float64 words: the location, the scale; the logistic's theta and phi, or the Gumbel's
#: bracket of the scale; the centre and the unit of the data. The Weibull's: the location, log(S0 / n), the shape, the
#: distance of the smallest value from the location, that value, the log of the largest value's distance
comptime SK_AD_STATE = 6
#: the families of SK_AD_SUM
comptime AD_NORM = 0
comptime AD_EXPON = 1
comptime AD_LOGISTIC = 2
comptime AD_GUMBEL = 3
#: (its sum is SK_WB_AD_SUM)
comptime AD_WEIBULL = 5
#: the locations one round of the Weibull fit tries; float64 words of one of them (the smallest value's distance from it,
#: the reciprocal shape and its bracket, the likelihood's slope there, S0) and of one of its sums' records; the critical
#: values of its table's row
comptime SK_WB_GRID = 64
comptime SK_WB_PT = 6
comptime SK_WB_REC = 6
comptime SK_WB_LEVELS = 8
#: SK_KS_FIN's methods
comptime KS_EXACT = 0
comptime KS_APPROX = 1
comptime KS_ASYMP = 2

comptime _PI = UInt64(0x400921FB54442D18)
comptime _EPS = UInt64(0x3C9CD2B297D889BC)  # 1e-16: a term below it (relative) ends a series
comptime _FIVE_EIGHTHS = bitcast[DType.uint64](Float64(0.625))
#: float32's machine epsilon as a binary64 word (describe's zero test of the spread)
comptime _EPS32_D = UInt64(0x3E80000000000000)


# ---------------------------------------------------------------- shared pieces


@always_inline
def _chi2_put(f: FP, stat_at: Int, pv_at: Int, stat: D64, dof: Int):
    """A statistic and its chi-square tail with `dof` degrees of freedom (NaN for NaN)."""
    _put_d(f, stat_at, stat)
    _put_d(f, pv_at, D64_NAN if disnan(stat) else d_chdtrc(dfrom_int(dof), stat))


@always_inline
def _sorted_x(f: FP, at: Int) -> D64:
    """A sorted sample's float32 word widened exactly."""
    return dfrom_f32(ld(f, at))


@always_inline
def _place[CENTRED: Bool](t: Int, f: FP, q: IP):
    """q = [SRC, n, DST, si, sc, off, NEG, C]; t = c n + i. Value i of line c to DST + off + i si + c sc: as it is
    (its sign changed when NEG), or its distance |x - C[c]| from the line's centre (CENTRED). NaN stays the one quiet
    NaN."""
    var n = p(q, 1)
    var c = t // n
    var i = t - c * n
    var dst = p(q, 2) + p(q, 5) + i * p(q, 3) + c * p(q, 4)
    var v = raw(f, p(q, 0) + t)
    if is_nan(v):
        f.unsafe_store(dst, canonical_nan())
        return
    comptime if CENTRED:
        _put(f, dst, abs(sub(ftz(v), ld(f, p(q, 7) + c))))
    else:
        st(f, dst, -v if p(q, 6) != 0 else v)


# ---------------------------------------------------------------- kruskal, friedmanchisquare


@always_inline
def _ranks[ROWS: Bool](t: Int, f: FP, q: IP):
    """q = [KEY, W, PAIRS, SEG, nseg, REC, n, START]; t = c nseg + u. The record of segment u (sample g, positions
    [lo, hi)) of test c: the sum of twice the 1-based average ranks (LESS + UPTO + 1, THE RANKDATA's counts by
    `_rank_before`), the tie term sum (g^2 - 1) over the values, g the size of a value's tie group (which adds
    g^3 - g per group), as two exact words, and the values counted. ROWS False (kruskal): position i of test c's line
    of W values. ROWS True (friedman): value g of row c n + i, a row of W = k values; a row holding a NaN (START, its
    count, below W) is left out."""
    var width = p(q, 1)
    var nseg = p(q, 4)
    var c = t // nseg
    var u = t - c * nseg
    var seg = p(q, 3) + 3 * u
    var grp = ldi(f, seg)
    var twice = 0
    var hi_ = 0
    var lo_ = 0
    var cnt = 0
    for i in range(ldi(f, seg + 1), ldi(f, seg + 2)):  # one segment's values
        var line = c
        var pos = i
        comptime if ROWS:
            line = c * p(q, 6) + i
            pos = grp
            if ldi(f, p(q, 7) + 2 * line + 1) < width:
                continue
        var kb = p(q, 0) + line * width
        var v = ld(f, kb + pos)
        if is_nan(v):
            continue
        var pairs = p(q, 2) + 2 * line * width
        var w = UInt64(_rank_order(v, False)) << 32
        var less = _rank_before(f, kb, -1, 0, pairs, width, UInt64(0), w)
        var upto = _rank_before(f, kb, -1, 0, pairs, width, UInt64(0), w | UInt64(0xFFFFFFFF))
        twice += less + upto + 1
        var g = upto - less
        if g > 1:
            _mul2_add(g + 1, g - 1, hi_, lo_)
        cnt += 1
    _carry(hi_, lo_)
    var rec = p(q, 5) + 2 * SK_REC * t
    st_put64(f, rec, twice)
    st_put64(f, rec + 2, hi_)
    st_put64(f, rec + 4, lo_)
    st_put64(f, rec + 6, cnt)


@always_inline
def _spread(f: FP, rec: Int, seg: Int, nseg: Int, k: Int, m1: Int, mut empty: Bool, mut hi_: Int, mut lo_: Int,
            mut counted: Int) -> D64:
    """sum_j (R2_j - n_j m1)^2 / n_j over the k samples, R2_j twice sample j's rank sum: four times the sum of
    squares of the rank sums about their expectation n_j m1 / 2, over n_j. The tie terms' two words and the count of the
    first sample come back; `empty`: some sample has no value."""
    var acc = D64_ZERO
    var u = 0
    for j in range(k):  # small-loop(the samples)
        var r2 = 0
        var n = 0
        while u < nseg and ldi(f, seg + 3 * u) == j:  # small-loop(the sample's segments)
            var at = rec + 2 * SK_REC * u
            r2 += st_get64(f, at)
            hi_ += st_get64(f, at + 2)
            lo_ += st_get64(f, at + 4)
            n += st_get64(f, at + 6)
            u += 1
        if j == 0:
            counted = n
        if n == 0:
            empty = True
            continue
        var e = r2 - n * m1  # up to 2^57 (the entry's limit of 2^28 values): two exact words, one rounding
        var dev = _two_word(e >> 32, e & 0xFFFFFFFF)
        acc = dadd(acc, ddiv(dmul(dev, dev), dfrom_int(n)))
    _carry(hi_, lo_)
    return acc


def sk_kruskal_unit(t: Int, f: FP, q: IP):
    """q = [REC, SEG, nseg, START, N, k, OMIT, STAT, PV]; t = test c. H = 3 sum_j (R2_j - n_j (m + 1))^2 / n_j /
    (m (m + 1)) over the tie correction 1 - sum (g^3 - g) / (m^3 - m), m the values ranked (START: N without NaNs), and
    its chi-square tail with k - 1 degrees of freedom. NaN for a test holding a NaN ('propagate'), a sample without a
    value, or all values equal."""
    var nseg = p(q, 2)
    var k = p(q, 5)
    var m = ldi(f, p(q, 3) + 2 * t + 1)
    var h = D64_NAN
    if m == p(q, 4) or p(q, 6) != 0:
        var empty = False
        var hi_ = 0
        var lo_ = 0
        var first = 0
        var acc = _spread(f, p(q, 0) + 2 * SK_REC * t * nseg, p(q, 1), nseg, k, m + 1, empty, hi_, lo_, first)
        if not empty:
            var mm = dfrom_int(m)
            var m1 = dadd(mm, D64_ONE)
            var cube = dmul(dmul(mm, dsub(mm, D64_ONE)), m1)  # m^3 - m
            var ties = ddiv(dsub(cube, _two_word(hi_, lo_)), cube)
            h = ddiv(ddiv(dmul(dfrom_int(3), acc), dmul(mm, m1)), ties)
    _chi2_put(f, p(q, 7) + 2 * t, p(q, 8) + 2 * t, h, k - 1)


def sk_friedman_unit(t: Int, f: FP, q: IP):
    """q = [REC, SEG, nseg, n, k, OMIT, STAT, PV]; t = test c. Friedman's statistic 3 sum_j (R2_j - m (k + 1))^2 /
    (k m (k + 1)) over 1 - sum (g^3 - g) / (k (k^2 - 1) m), m the rows without a NaN, and its chi-square tail with
    k - 1 degrees of freedom. (`_spread` divides by m already.)"""
    var nseg = p(q, 2)
    var k = p(q, 4)
    var empty = False
    var hi_ = 0
    var lo_ = 0
    var m = 0
    var acc = _spread(f, p(q, 0) + 2 * SK_REC * t * nseg, p(q, 1), nseg, k, k + 1, empty, hi_, lo_, m)
    var s = D64_NAN
    if not empty and (m == p(q, 3) or p(q, 5) != 0):
        var kk = dfrom_int(k)
        var k1 = dfrom_int(k + 1)
        var cube = dmul(dfrom_int(k * (k * k - 1)), dfrom_int(m))
        var ties = ddiv(dsub(cube, _two_word(hi_, lo_)), cube)
        s = ddiv(ddiv(dmul(dfrom_int(3), acc), dmul(kk, k1)), ties)
    _chi2_put(f, p(q, 6) + 2 * t, p(q, 7) + 2 * t, s, k - 1)


# ---------------------------------------------------------------- the trimmed centre (levene, fligner)


@always_inline
def _cut(prop: D64, m: Int) -> Int:
    """scipy.stats.trim_mean's cut at each end: int(proportiontocut * m)."""
    return dto_int(dfloor(dmul(prop, dfrom_int(m))))


def sk_trim_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, PROP, PART, nb]; t = c nb + b. The sum of the sorted values of line c at positions
    [b SK_BLOCK, (b + 1) SK_BLOCK) that the trimming keeps: [cut, m - cut), m the line's values, PROP a float64
    word."""
    var n = p(q, 1)
    var nb = p(q, 5)
    var c = t // nb
    var b = t - c * nb
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var cut = _cut(_get_d(f, p(q, 3)), m)
    var s = Float32(0)
    var at = p(q, 0) + c * n
    for i in range(max(cut, b * SK_BLOCK), min(m - cut, (b + 1) * SK_BLOCK)):  # one block's values
        s = acc_add(s, ld(f, at + i))
    st(f, p(q, 4) + t, s)


def sk_trim_fin_unit(t: Int, f: FP, q: IP):
    """q = [PART, nb, START, PROP, OUT]; t = line c. The trimmed mean: the blocks' sums ascending over the values kept
    (NaN when none is)."""
    var nb = p(q, 1)
    var m = ldi(f, p(q, 2) + 2 * t + 1)
    var kept = m - 2 * _cut(_get_d(f, p(q, 3)), m)
    if kept <= 0:
        f.unsafe_store(p(q, 4) + t, canonical_nan())
        return
    var s = Float32(0)
    for b in range(nb):
        s = add(s, ld(f, p(q, 0) + t * nb + b))
    _put(f, p(q, 4) + t, div(s, Float32(kept)))


# ---------------------------------------------------------------- fligner


def sk_scores_unit(t: Int, f: FP, q: IP):
    """q = [KEY, N, PAIRS, SEG, nseg, REC, START]; t = c nseg + u. Fligner and Killeen's normal scores of segment u of
    test c's pooled distances: a = ndtri(1/2 + r / (2 (m + 1))), r the average rank among the m values. The record
    (3 words of 64 bits): sum a, sum a^2 (float64), the values counted."""
    var n = p(q, 1)
    var nseg = p(q, 4)
    var c = t // nseg
    var seg = p(q, 3) + 3 * (t - c * nseg)
    var kb = p(q, 0) + c * n
    var pairs = p(q, 2) + 2 * c * n
    var den = dmul(dfrom_int(4), dfrom_int(ldi(f, p(q, 6) + 2 * c + 1) + 1))
    var s = D64_ZERO
    var ss = D64_ZERO
    var cnt = 0
    for i in range(ldi(f, seg + 1), ldi(f, seg + 2)):  # one segment's values
        var v = ld(f, kb + i)
        if is_nan(v):
            continue
        var w = UInt64(_rank_order(v, False)) << 32
        var twice = (_rank_before(f, kb, -1, 0, pairs, n, UInt64(0), w)
                     + _rank_before(f, kb, -1, 0, pairs, n, UInt64(0), w | UInt64(0xFFFFFFFF)) + 1)
        var a = sd_ndtri(dadd(D64_HALF, ddiv(dfrom_int(twice), den)))
        s = dadd(s, a)
        ss = dadd(ss, dmul(a, a))
        cnt += 1
    var rec = p(q, 5) + 6 * t
    _put_d(f, rec, s)
    _put_d(f, rec + 2, ss)
    st_put64(f, rec + 4, cnt)


def sk_fligner_unit(t: Int, f: FP, q: IP):
    """q = [REC, SEG, nseg, START, N, k, OMIT, STAT, PV]; t = test c. sum_j n_j (A_j - A)^2 / V^2, A_j sample j's mean
    score, A and V^2 the pooled mean and variance (ddof 1), and its chi-square tail with k - 1 degrees of freedom. NaN
    for a test holding a NaN ('propagate'), a sample without a value, or scores that are all equal."""
    var nseg = p(q, 2)
    var k = p(q, 5)
    var rec = p(q, 0) + 6 * t * nseg
    var seg = p(q, 1)
    var m = ldi(f, p(q, 3) + 2 * t + 1)
    var stat = D64_NAN
    if m == p(q, 4) or p(q, 6) != 0:
        var total = D64_ZERO
        var squares = D64_ZERO
        for u in range(nseg):  # the test's segments
            total = dadd(total, _get_d(f, rec + 6 * u))
            squares = dadd(squares, _get_d(f, rec + 6 * u + 2))
        var mm = dfrom_int(m)
        var mean = ddiv(total, mm)
        var spread = dsub(squares, dmul(total, mean))
        var acc = D64_ZERO
        var empty = m < 2
        var u = 0
        for j in range(k):  # small-loop(the samples)
            var s = D64_ZERO
            var n = 0
            while u < nseg and ldi(f, seg + 3 * u) == j:  # small-loop(the sample's segments)
                s = dadd(s, _get_d(f, rec + 6 * u))
                n += st_get64(f, rec + 6 * u + 4)
                u += 1
            if n == 0:
                empty = True
                continue
            var nn = dfrom_int(n)
            var e = dsub(ddiv(s, nn), mean)
            acc = dadd(acc, dmul(nn, dmul(e, e)))
        # equal scores: the spread is the rounding of its two terms
        if not empty and dgt(spread, dmul(squares, _q(1, 1000000000000))):
            stat = ddiv(acc, ddiv(spread, dsub(mm, D64_ONE)))
    _chi2_put(f, p(q, 7) + 2 * t, p(q, 8) + 2 * t, stat, k - 1)


# ---------------------------------------------------------------- bartlett, alexandergovern


@always_inline
def _within(f: FP, tab: Int, j: Int, d: Int, t: Int) -> D64:
    """Sample j's sum of squared deviations in test t: its float32 blocks (f_oneway's table: offset, blocks, rows)
    summed ascending in float64."""
    var part = ldi(f, tab + 3 * j)
    var s = D64_ZERO
    for b in range(ldi(f, tab + 3 * j + 1)):  # small-loop(the sample's row blocks)
        s = dadd(s, dfrom_f32(ld(f, part + b * d + t)))
    return s


@always_inline
def _samples_usable(f: FP, cs: Int, tab: Int, k: Int, stride: Int, t: Int, omit: Bool) -> Bool:
    """Every sample of test t has at least two values and, unless `omit`, no NaN."""
    for j in range(k):  # small-loop(the samples)
        var cnt = Int(ld(f, cs + j * stride + t))
        if cnt < 2 or (not omit and cnt < ldi(f, tab + 3 * j + 2)):
            return False
    return True


def sk_bartlett_unit(t: Int, f: FP, q: IP):
    """q = [CS, k, d, TAB, OMIT, STAT, PV]; t = test c. Bartlett's statistic over the k samples' column statistics and
    sums of squares (f_oneway's layout): ((N - k) log s_p^2 - sum (n_j - 1) log s_j^2) / (1 + (sum 1 / (n_j - 1) -
    1 / (N - k)) / (3 (k - 1))), at least 0, and its chi-square tail with k - 1 degrees of freedom. NaN for a sample of
    fewer than two values or holding a NaN ('propagate')."""
    var k = p(q, 1)
    var d = p(q, 2)
    var cs = p(q, 0)
    var tab = p(q, 3)
    var stride = SM_CS_ROWS * d
    var stat = D64_NAN
    if _samples_usable(f, cs, tab, k, stride, t, p(q, 4) != 0):
        var total = 0
        var pooled = D64_ZERO
        var logs = D64_ZERO
        var inverses = D64_ZERO
        for j in range(k):  # small-loop(the samples)
            var cnt = Int(ld(f, cs + j * stride + t))
            var n1 = dfrom_int(cnt - 1)
            var ss = _within(f, tab, j, d, t)
            total += cnt
            pooled = dadd(pooled, ss)
            logs = dadd(logs, dmul(n1, dlog(ddiv(ss, n1))))
            inverses = dadd(inverses, ddiv(D64_ONE, n1))
        var dof = dfrom_int(total - k)
        var top = dsub(dmul(dof, dlog(ddiv(pooled, dof))), logs)
        var low = dadd(D64_ONE, ddiv(dsub(inverses, ddiv(D64_ONE, dof)), dfrom_int(3 * (k - 1))))
        stat = ddiv(top, low)
        if dlt(stat, D64_ZERO):
            stat = D64_ZERO
    _chi2_put(f, p(q, 5) + 2 * t, p(q, 6) + 2 * t, stat, k - 1)


def sk_alexgov_unit(t: Int, f: FP, q: IP):
    """q = [CS, k, d, TAB, OMIT, STAT, PV]; t = test c. Alexander and Govern's test: each sample's one-sample t against
    the variance-weighted common mean, normalized (SciPy's equation (8)), the sum of the squares and its chi-square tail
    with k - 1 degrees of freedom. NaN for a sample of fewer than two values, holding a NaN ('propagate') or
    constant."""
    var k = p(q, 1)
    var d = p(q, 2)
    var cs = p(q, 0)
    var tab = p(q, 3)
    var stride = SM_CS_ROWS * d
    var usable = _samples_usable(f, cs, tab, k, stride, t, p(q, 4) != 0)
    var weights = D64_ZERO
    var weighted = D64_ZERO
    for j in range(k):  # small-loop(the samples)
        if not usable:
            break
        var base = cs + j * stride
        if ld(f, base + SM_CS_MIN * d + t) == ld(f, base + SM_CS_MAX * d + t):
            usable = False
            break
        var n = dfrom_int(Int(ld(f, base + t)))
        var w = ddiv(dmul(n, dsub(n, D64_ONE)), _within(f, tab, j, d, t))  # 1 / the mean's squared standard error
        weights = dadd(weights, w)
        weighted = dadd(weighted, dmul(w, dfrom_f32(ld(f, base + SM_CS_MEAN * d + t))))
    var stat = D64_NAN
    if usable:
        var common = ddiv(weighted, weights)
        stat = D64_ZERO
        for j in range(k):  # small-loop(the samples)
            var base = cs + j * stride
            var n = dfrom_int(Int(ld(f, base + t)))
            var v = dsub(n, D64_ONE)
            var w = ddiv(dmul(n, v), _within(f, tab, j, d, t))
            var e = dsub(dfrom_f32(ld(f, base + SM_CS_MEAN * d + t)), common)
            var a = dsub(v, D64_HALF)
            var b = dmul(dfrom_int(48), dmul(a, a))
            var c2 = dmul(a, sd_log1p(ddiv(dmul(dmul(e, e), w), v)))
            var c = dsqrt(c2)
            var c4 = dmul(c2, c2)
            # c (1 + (c^2 + 3) / b - (4 c^6 + 33 c^4 + 240 c^2 + 855) / (10 b^2 + 8 b c^4 + 1000 b))
            var near = ddiv(dadd(c2, dfrom_int(3)), b)
            var num = dadd(dmul(dadd(dmul(dadd(dmul(dfrom_int(4), c2), dfrom_int(33)), c2), dfrom_int(240)), c2),
                           dfrom_int(855))
            var den = dmul(b, dadd(dadd(dmul(dfrom_int(10), b), dmul(dfrom_int(8), c4)), dfrom_int(1000)))
            var z = dmul(c, dsub(dadd(D64_ONE, near), ddiv(num, den)))
            stat = dadd(stat, dmul(z, z))
    _chi2_put(f, p(q, 5) + 2 * t, p(q, 6) + 2 * t, stat, k - 1)


# ---------------------------------------------------------------- normaltest, jarque_bera


@always_inline
def _shape_moments(f: FP, q: IP, t: Int, mut n: Int, mut g1: D64, mut b2: D64) -> Bool:
    """The skewness m3 / m2^1.5 and the kurtosis m4 / m2^2 (3 for a normal) of test t from the column statistics
    (q 0), the moment sums (q 1), d (q 2) and the line's length (q 3): False (NaN) for a NaN under 'propagate' (q 4 is
    the omit word) or a spread at most |eps mean| (describe's zero test)."""
    var d = p(q, 2)
    var cs = p(q, 0)
    n = Int(ld(f, cs + t))
    if n == 0 or (p(q, 4) == 0 and n < p(q, 3)):
        return False
    var m2 = dfrom_f32(ld(f, cs + SM_CS_VAR * d + t))
    var em = dmul(_EPS32_D, dfrom_f32(ld(f, cs + SM_CS_MEAN * d + t)))
    if dle(m2, dmul(em, em)):
        return False
    var nn = dfrom_int(n)
    g1 = ddiv(ddiv(dfrom_f32(ld(f, p(q, 1) + t)), nn), dmul(m2, dsqrt(m2)))
    b2 = ddiv(ddiv(dfrom_f32(ld(f, p(q, 1) + d + t)), nn), dmul(m2, m2))
    return True


def sk_normaltest_unit(t: Int, f: FP, q: IP):
    """q = [CS, MOM, d, n, OMIT, STAT, PV, WHICH, TAIL]; t = test c. WHICH 0: D'Agostino and Pearson's omnibus statistic,
    SciPy's skewtest z (D'Agostino's transformation) and kurtosistest z (Anscombe and Glynn's) squared and summed, and its
    chi-square tail with two degrees of freedom. 1 (skewtest) and 2 (kurtosistest): that z alone, with its sign, and its
    normal tail, TAIL 0 two-sided, 1 less, 2 greater. NaN for fewer than 8 values, for kurtosistest fewer than 5. (SciPy's
    skewtest reads a skewness transform of exactly 0 as 1; so does this.)"""
    var which = p(q, 7)
    var count = 0
    var g1 = D64_ZERO
    var b2 = D64_ZERO
    var stat = D64_NAN
    if _shape_moments(f, q, t, count, g1, b2) and count >= (5 if which == 2 else 8):
        var n = dfrom_int(count)
        var np1 = dadd(n, D64_ONE)
        var np3 = dadd(n, dfrom_int(3))
        var nm2 = dsub(n, D64_TWO)
        # the skewness (below 8 values, kurtosistest alone, its transformation has no meaning and is not read)
        var y = dmul(g1, dsqrt(ddiv(dmul(np1, np3), dmul(dfrom_int(6), nm2))))
        var beta2 = dmul(dmul(dfrom_int(3), dsub(dmul(n, dadd(n, dfrom_int(27))), dfrom_int(70))), dmul(np1, np3))
        beta2 = ddiv(beta2, dmul(dmul(nm2, dadd(n, dfrom_int(5))), dmul(dadd(n, dfrom_int(7)), dadd(n, dfrom_int(9)))))
        var w2 = dsub(dsqrt(dmul(D64_TWO, dsub(beta2, D64_ONE))), D64_ONE)
        var delta = ddiv(D64_ONE, dsqrt(dmul(D64_HALF, dlog(w2))))
        var alpha = dsqrt(ddiv(D64_TWO, dsub(w2, D64_ONE)))
        if deq(y, D64_ZERO):
            y = D64_ONE
        var r = ddiv(dabs(y), alpha)  # the sign is given back to skewtest's z below; its square does not hold it
        var zs = dmul(delta, dlog(dadd(r, dsqrt(dadd(dmul(r, r), D64_ONE)))))
        # the kurtosis
        var nm3 = dsub(n, dfrom_int(3))
        var np5 = dadd(n, dfrom_int(5))
        var mean = ddiv(dmul(dfrom_int(3), dsub(n, D64_ONE)), np1)
        var var_b2 = ddiv(dmul(dmul(dfrom_int(24), n), dmul(nm2, nm3)), dmul(dmul(np1, np1), dmul(np3, np5)))
        var x = ddiv(dsub(b2, mean), dsqrt(var_b2))
        var root = dsqrt(ddiv(dmul(dfrom_int(6), dmul(np3, np5)), dmul(n, dmul(nm2, nm3))))
        var lead = ddiv(dmul(dfrom_int(6), dadd(dsub(dmul(n, n), dmul(dfrom_int(5), n)), D64_TWO)),
                        dmul(dadd(n, dfrom_int(7)), dadd(n, dfrom_int(9))))
        var sb = dmul(lead, root)
        var inv = ddiv(D64_TWO, sb)
        var a = dadd(dfrom_int(6), dmul(ddiv(dfrom_int(8), sb), dadd(inv, dsqrt(dadd(D64_ONE, dmul(inv, inv))))))
        var nine = ddiv(D64_TWO, dmul(dfrom_int(9), a))
        var denom = dadd(D64_ONE, dmul(x, dsqrt(ddiv(D64_TWO, dsub(a, dfrom_int(4))))))
        var zk = D64_NAN
        if not deq(denom, D64_ZERO):
            var cube = dexp(ddiv(dlog(ddiv(dsub(D64_ONE, ddiv(D64_TWO, a)), dabs(denom))), dfrom_int(3)))
            if dlt(denom, D64_ZERO):
                cube = dneg(cube)
            zk = ddiv(dsub(dsub(D64_ONE, nine), cube), dsqrt(nine))
        stat = dadd(dmul(zs, zs), dmul(zk, zk))
        if which != 0:
            stat = zk if which == 2 else (dneg(zs) if dlt(y, D64_ZERO) else zs)
    if which == 0:
        _chi2_put(f, p(q, 5) + 2 * t, p(q, 6) + 2 * t, stat, 2)
        return
    var pv = D64_NAN
    if not disnan(stat):
        if p(q, 8) == 0:
            pv = dmul(D64_TWO, sd_ndtr(dneg(dabs(stat))))
        else:
            pv = sd_ndtr(stat if p(q, 8) == 1 else dneg(stat))
    _put_d(f, p(q, 5) + 2 * t, stat)
    _put_d(f, p(q, 6) + 2 * t, pv)


def sk_jarque_unit(t: Int, f: FP, q: IP):
    """q = [CS, MOM, d, n, OMIT, STAT, PV]; t = test c. Jarque and Bera's n / 6 (skewness^2 + (kurtosis - 3)^2 / 4) and
    its chi-square tail with two degrees of freedom."""
    var count = 0
    var g1 = D64_ZERO
    var b2 = D64_ZERO
    var stat = D64_NAN
    if _shape_moments(f, q, t, count, g1, b2):
        var g2 = dsub(b2, dfrom_int(3))
        var s = dadd(dmul(g1, g1), dmul(dmul(g2, g2), _q(1, 4)))
        stat = dmul(ddiv(dfrom_int(count), dfrom_int(6)), s)
    _chi2_put(f, p(q, 5) + 2 * t, p(q, 6) + 2 * t, stat, 2)


# ---------------------------------------------------------------- shapiro


@always_inline
def _blom(i: Int, over: D64) -> D64:
    """The approximate expected normal order statistic i (0-based) of m values, `over` = m + 1/4 (the caller's, once a
    sample): ndtri((i + 1 - 3/8) / (m + 1/4))."""
    return sd_ndtri(ddiv(dadd(dfrom_int(i), _FIVE_EIGHTHS), over))


def sk_shapiro_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, REC]; t = c nb + b. Over positions [b SK_BLOCK, (b + 1) SK_BLOCK) of line c's m sorted
    values: sum m_i^2, sum y, sum m_i y, sum y^2, m_i the expected normal order statistics (`_blom`), y the value less
    the middle one (exact in float64, SciPy's own shift): float64 words."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var at = p(q, 0) + c * p(q, 1)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    if m > 0:
        var middle = _sorted_x(f, at + m // 2)
        var over = dadd(dfrom_int(m), _q(1, 4))
        for i in range(b * SK_BLOCK, min(m, (b + 1) * SK_BLOCK)):  # one block's values
            var e = _blom(i, over)
            var y = dsub(_sorted_x(f, at + i), middle)
            s0 = dadd(s0, dmul(e, e))
            s1 = dadd(s1, y)
            s2 = dadd(s2, dmul(e, y))
            s3 = dadd(s3, dmul(y, y))
    var rec = p(q, 4) + 2 * SK_SW_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)
    _put_d(f, rec + 6, s3)


@always_inline
def _royston(c: D64, u: D64, a1: Int, a2: Int, a3: Int, a4: Int, a5: Int) -> D64:
    """c + a1 u + a2 u^2 + .. + a5 u^5, the coefficients in millionths (Royston 1995)."""
    var r = _q(a5, 1000000)
    r = dadd(dmul(r, u), _q(a4, 1000000))
    r = dadd(dmul(r, u), _q(a3, 1000000))
    r = dadd(dmul(r, u), _q(a2, 1000000))
    r = dadd(dmul(r, u), _q(a1, 1000000))
    return dadd(dmul(r, u), c)


@always_inline
def _asin_half(s: D64) -> D64:
    """asin(s) for 0 <= s <= 1/2 by its series (each term below s^2 <= 1/4 of the last)."""
    var s2 = dmul(s, s)
    var term = s
    var acc = s
    for i in range(1, 40):  # small-loop(series terms of one scalar)
        var odd = dfrom_int(2 * i - 1)
        term = dmul(term, ddiv(dmul(s2, odd), dfrom_int(2 * i)))
        var next_ = ddiv(term, dfrom_int(2 * i + 1))
        acc = dadd(acc, next_)
        if not dgt(next_, dmul(acc, _EPS)):
            break
    return acc


def sk_shapiro_fin_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, REC, OMIT, STAT, PV]; t = line c. Shapiro and Wilk's W with Royston's weights
    (Algorithm AS R94, SciPy's `_swilk`) from SK_SHAPIRO's sums: the inner weights are m_i / sqrt(phi), the one or two
    at each end their own, so (sum a_i y_i)^2 needs the end values only besides sum m_i y; and the p-value of Royston's
    normal approximation (three values: Shapiro and Wilk's exact law, 1 - 6 / pi acos(sqrt W)). NaN for fewer than three
    values, a NaN ('propagate') or a constant sample."""
    var n = p(q, 1)
    var nb = p(q, 3)
    var m = ldi(f, p(q, 2) + 2 * t + 1)
    var w = D64_NAN
    var pv = D64_NAN
    if m >= 3 and (m == n or p(q, 5) != 0):
        var at = p(q, 0) + t * n
        var s0 = D64_ZERO
        var s1 = D64_ZERO
        var s2 = D64_ZERO
        var s3 = D64_ZERO
        for b in range(nb):  # the line's blocks
            var rec = p(q, 4) + 2 * SK_SW_REC * (t * nb + b)
            s0 = dadd(s0, _get_d(f, rec))
            s1 = dadd(s1, _get_d(f, rec + 2))
            s2 = dadd(s2, _get_d(f, rec + 4))
            s3 = dadd(s3, _get_d(f, rec + 6))
        var mm = dfrom_int(m)
        var den = dsub(s3, dmul(s1, ddiv(s1, mm)))
        var lo1 = _sorted_x(f, at)
        var hi1 = _sorted_x(f, at + m - 1)
        var width = dsub(hi1, lo1)
        if dgt(width, D64_ZERO):
            if m == 3:
                # a = (-1, 0, 1) / sqrt 2
                w = ddiv(dmul(D64_HALF, dmul(width, width)), den)
                w = dmin(D64_ONE, dmax(_q(3, 4), w))
                var angle = _asin_half(dsqrt(dsub(D64_ONE, w)))  # acos(sqrt W) = asin(sqrt(1 - W))
                pv = dmin(D64_ONE, dmax(D64_ZERO, dsub(D64_ONE, ddiv(dmul(dfrom_int(6), angle), _PI))))
            else:
                var u = ddiv(D64_ONE, dsqrt(mm))
                var norm = ddiv(D64_ONE, dsqrt(s0))
                var over = dadd(mm, _q(1, 4))
                var e1 = _blom(m - 1, over)
                var a1 = _royston(dmul(norm, e1), u, 221157, -147981, -2071190, 4434685, -2706056)
                var e1sq = dmul(D64_TWO, dmul(e1, e1))
                var a1sq = dmul(D64_TWO, dmul(a1, a1))
                var top = dsub(s0, e1sq)
                var low = dsub(D64_ONE, a1sq)
                var inner = dsub(s2, dmul(e1, width))
                var ends = dmul(a1, width)
                if m > 5:
                    var width2 = dsub(_sorted_x(f, at + m - 2), _sorted_x(f, at + 1))
                    var e2 = _blom(m - 2, over)
                    var a2 = _royston(dmul(norm, e2), u, 42981, -293762, -1752461, 5682633, -3582633)
                    top = dsub(top, dmul(D64_TWO, dmul(e2, e2)))
                    low = dsub(low, dmul(D64_TWO, dmul(a2, a2)))
                    inner = dsub(inner, dmul(e2, width2))
                    ends = dadd(ends, dmul(a2, width2))
                var num = dadd(dmul(inner, dsqrt(ddiv(low, top))), ends)
                w = ddiv(dmul(num, num), den)
                var gap = dmax(D64_ZERO, dsub(D64_ONE, w))
                var mu: D64
                var sigma: D64
                var g: D64
                if m <= 11:
                    var gamma = dadd(_q(-2273, 1000), dmul(_q(459, 1000), mm))
                    mu = dadd(dmul(dadd(dmul(dadd(dmul(_q(-6714, 10000000), mm), _q(25054, 1000000)), mm),
                                        _q(-39978, 100000)), mm), _q(544, 1000))
                    var ls = dadd(dmul(dadd(dmul(dadd(dmul(_q(-20322, 10000000), mm), _q(62767, 1000000)), mm),
                                            _q(-77857, 100000)), mm), _q(13822, 10000))
                    sigma = dexp(ls)
                    g = dneg(dlog(dsub(gamma, dlog(gap))))
                else:
                    var l = dlog(mm)
                    mu = dadd(dmul(dadd(dmul(dadd(dmul(_q(38915, 10000000), l), _q(-83751, 1000000)), l),
                                        _q(-31082, 100000)), l), _q(-15861, 10000))
                    var ls = dadd(dmul(dadd(dmul(_q(30302, 10000000), l), _q(-82676, 1000000)), l), _q(-4803, 10000))
                    sigma = dexp(ls)
                    g = dlog(gap)
                pv = sd_ndtr(dneg(ddiv(dsub(g, mu), sigma)))
    _put_d(f, p(q, 6) + 2 * t, w)
    _put_d(f, p(q, 7) + 2 * t, pv)


# ---------------------------------------------------------------- ks_1samp, kstest


@always_inline
def _fourth[DIST: Int](f: FP, par: Int) -> D64:
    """The sixth parameter word at `par`: the fourth shape of the laws that have one (compile time), else 0, no word read."""
    comptime if dist_fourth(DIST):
        return _get_d(f, par + 10)
    else:
        return D64_ZERO


@always_inline
def _ks_distances[DIST: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, PAR, REC, SK_DIST_KS]; t = c nb + b. Over positions [b SK_BLOCK, (b + 1) SK_BLOCK) of
    line c's m sorted values x: the largest (i + 1) / m - F(x) (D+) and F(x) - i / m (D-), each with the first x that reaches it,
    F scipy.stats.<DIST>.cdf with the parameters PAR (float64 words: two shapes, loc, scale, ncf's third shape). Four
    float64 words; a block without values writes NaN values at distance -1 (below every real one)."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var at = p(q, 0) + c * p(q, 1)
    var s1 = _get_d(f, p(q, 4))
    var s2 = _get_d(f, p(q, 4) + 2)
    var loc = _get_d(f, p(q, 4) + 4)
    var scale = _get_d(f, p(q, 4) + 6)
    var s3 = _get_d(f, p(q, 4) + 8)
    var s4 = _fourth[DIST](f, p(q, 4))
    var mm = dfrom_int(m)
    var up = dneg(D64_ONE)
    var up_x = D64_NAN
    var down = dneg(D64_ONE)
    var down_x = D64_NAN
    var before = ddiv(dfrom_int(b * SK_BLOCK), mm)  # i / m, the step below value i: the last value's step above
    for i in range(b * SK_BLOCK, min(m, (b + 1) * SK_BLOCK)):  # one block's values
        var x = _sorted_x(f, at + i)
        var cdf = _dist_eval[DIST, ST_CDF](x, s1, s2, loc, scale, s3, s4)
        if disnan(cdf):
            up = D64_NAN  # a parameter outside its domain: every value answers NaN
            down = D64_NAN
            break
        var after = ddiv(dfrom_int(i + 1), mm)
        var above = dsub(after, cdf)
        var below = dsub(cdf, before)
        before = after
        if dgt(above, up):
            up = above
            up_x = x
        if dgt(below, down):
            down = below
            down_x = x
    var rec = p(q, 5) + 2 * SK_KS_REC * t
    _put_d(f, rec, up)
    _put_d(f, rec + 2, up_x)
    _put_d(f, rec + 4, down)
    _put_d(f, rec + 6, down_x)


@always_inline
def _cvm_block[DIST: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, PAR, REC, SK_DIST_CVM]; t = c nb + b. The sum of ((2 i + 1) / (2 m) - F(x))^2 over positions
    i of block b of line c's m sorted values, a float64 word (NaN for parameters outside F's domain)."""
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var m = ldi(f, p(q, 2) + 2 * c + 1)
    var at = p(q, 0) + c * p(q, 1)
    var s1 = _get_d(f, p(q, 4))
    var s2 = _get_d(f, p(q, 4) + 2)
    var loc = _get_d(f, p(q, 4) + 4)
    var scale = _get_d(f, p(q, 4) + 6)
    var s3 = _get_d(f, p(q, 4) + 8)
    var s4 = _fourth[DIST](f, p(q, 4))
    var twice = dfrom_int(2 * m)
    var s = D64_ZERO
    for i in range(b * SK_BLOCK, min(m, (b + 1) * SK_BLOCK)):  # one block's values
        var cdf = _dist_eval[DIST, ST_CDF](_sorted_x(f, at + i), s1, s2, loc, scale, s3, s4)
        var e = dsub(ddiv(dfrom_int(2 * i + 1), twice), cdf)
        s = dadd(s, dmul(e, e))
    _put_d(f, p(q, 5) + 2 * t, s)


@always_inline
def _ppf_value[DIST: Int](t: Int, f: FP, q: IP):
    """q = [V, PAR, DST, -, -, -, SK_DIST_PPF]; t = value: the quantile at the t-th probability of V under the parameter words
    at PAR (shape 1, shape 2, loc, scale, shape 3, and shape 4 for the laws that have one)."""
    var par = p(q, 1)
    _put_d(f, p(q, 2) + 2 * t, _dist_eval[DIST, ST_PPF](_get_d(f, p(q, 0) + 2 * t), _get_d(f, par), _get_d(f, par + 2),
                                                        _get_d(f, par + 4), _get_d(f, par + 6), _get_d(f, par + 8),
                                                        _fourth[DIST](f, par)))


@always_inline
def _ppcc_add(mut sums: SIMD[DType.uint64, 8], m: D64, y: D64):
    """One value's part of `_ppcc_block`'s five sums."""
    sums[0] = dadd(sums[0], m)
    sums[1] = dadd(sums[1], dmul(m, m))
    sums[2] = dadd(sums[2], dmul(m, y))
    sums[3] = dadd(sums[3], y)
    sums[4] = dadd(sums[4], dmul(y, y))


@always_inline
def _ppcc_block[DIST: Int](t: Int, f: FP, q: IP):
    """q = [Y, n, nb, CAND, V, MEAN, SK_DIST_PPCC, REC, PAR]; t = k nb + b. Over block b of the n sorted values the sums of m, m^2, m y,
    y and y^2: m the quantile at the i-th probability of V less the median, y the value less the word at MEAN; then the
    median. PAR (or -1): the five parameter words; else the law at the k-th word of CAND as its first shape."""
    var nb = p(q, 2)
    var k = t // nb
    var b = t - k * nb
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var loc = D64_ZERO
    var scale = D64_ONE
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    if p(q, 8) >= 0:
        var par = p(q, 8)
        s1 = _get_d(f, par)
        s2 = _get_d(f, par + 2)
        loc = _get_d(f, par + 4)
        scale = _get_d(f, par + 6)
        s3 = _get_d(f, par + 8)
        s4 = _fourth[DIST](f, par)
    else:
        s1 = _get_d(f, p(q, 3) + 2 * k)
    var mean = _get_d(f, p(q, 5))
    var sums = SIMD[DType.uint64, 8](0)
    var first = b * SK_BLOCK
    var end = min(p(q, 1), (b + 1) * SK_BLOCK)
    var centre = D64_NAN
    comptime if is_apple_gpu():
        # (the Mojo compiler's Metal path inlines every call: the median is the turn before the block's first value, so the law's
        # whole quantile stands in the kernel once, lane w953a; the same quantiles in the same order)
        for i in range(first - 1, max(first, end)):  # the median, then one block's values
            var level = D64_HALF
            if i >= first:
                level = _get_d(f, p(q, 4) + 2 * i)
            var x = _dist_eval[DIST, ST_PPF](level, s1, s2, loc, scale, s3, s4)
            if i >= first:
                _ppcc_add(sums, dsub(x, centre), dsub(_get_d(f, p(q, 0) + 2 * i), mean))
            else:
                centre = x
                if disnan(centre):  # (parameters outside the domain)
                    break
    else:
        centre = _dist_eval[DIST, ST_PPF](D64_HALF, s1, s2, loc, scale, s3, s4)
        if not disnan(centre):  # (parameters inside the domain)
            for i in range(first, end):  # one block's values
                var m = dsub(_dist_eval[DIST, ST_PPF](_get_d(f, p(q, 4) + 2 * i), s1, s2, loc, scale, s3, s4), centre)
                _ppcc_add(sums, m, dsub(_get_d(f, p(q, 0) + 2 * i), mean))
    var rec = p(q, 7) + 12 * t
    comptime for j in range(5):  # (the record's sums: each lane a compile-time one, lane w952)
        _put_d(f, rec + 2 * j, sums[j])
    _put_d(f, rec + 10, centre)


@always_inline
def _nll_block[DIST: Int](t: Int, f: FP, q: IP):
    """q = [X, n, -, nb, PAR, REC, SK_DIST_NLL]; t = c nb + b: block b of the n float64 values at X under the c-th five parameter
    words at PAR (nnlf has one such row, a fit's search a row a trial point). The record's words: the sum of the finite
    standardized log densities log f((x - loc) / scale); how many values have none (outside the support, NaN, or a density
    of 0); how many have an infinite density; 1 where a parameter is outside its domain (nothing is summed then); 0."""
    var at = p(q, 0)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    comptime WORDS = SK_AD_REC + 1 if dist_fourth(DIST) else SK_AD_REC  # (a law with a fourth shape has six words a row)
    var par = p(q, 4) + 2 * WORDS * c
    var s1 = _get_d(f, par)
    var s2 = _get_d(f, par + 2)
    var loc = _get_d(f, par + 4)
    var scale = _get_d(f, par + 6)
    var s3 = _get_d(f, par + 8)
    var s4 = _fourth[DIST](f, par)
    var acc = D64_ZERO
    var lost = 0
    var above = 0
    var outside = D64_ZERO
    comptime COUNTS = dist_discrete(DIST) and DIST < ST_DISC_LAST  # (lane w810: a law on whole numbers, for stats.fit)
    if dgt(scale, D64_ZERO) and _in_domain[DIST](s1, s2, s3, s4):
        var shape = D64_ZERO  # what the shape parameters alone put into each log density, once a block
        comptime if DIST >= ST_MORE and not COUNTS:
            shape = law_log_shape[law_row(DIST)](s1, s2, s3, s4)
            loc = dist_loc[DIST](loc, scale, s1, s2, s3)
        for i in range(b * SK_BLOCK, min(p(q, 1), (b + 1) * SK_BLOCK)):  # one block's values
            var z = ddiv(dsub(_get_d(f, at + 2 * i), loc), scale)
            var lp: D64
            comptime if COUNTS:
                lp = disc_eval[disc_row(DIST), DISC_LOGPMF](z, s1, s2, s3, D64_ZERO)
            elif DIST >= ST_MORE:
                lp = law_logpdf_at[law_row(DIST)](z, s1, s2, s3, shape, s4)
            else:
                lp = _std_logpdf[DIST](z, s1, s2, s3)
            if disnan(lp) or deq(lp, D64_NEG_INF):
                lost += 1
            elif deq(lp, D64_INF):
                above += 1
            else:
                acc = dadd(acc, lp)
    else:
        outside = D64_ONE
    var rec = p(q, 5) + 2 * SK_AD_REC * t
    _put_d(f, rec, acc)
    _put_d(f, rec + 2, dfrom_int(lost))
    _put_d(f, rec + 4, dfrom_int(above))
    _put_d(f, rec + 6, outside)
    _put_d(f, rec + 8, D64_ZERO)


@always_inline
def _in_domain[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> Bool:
    """The shape parameters are in their domain, a law's on whole numbers too (lane w810)."""
    comptime if dist_discrete(DIST) and DIST < ST_DISC_LAST:
        return disc_ok[disc_row(DIST)](s1, s2, s3)
    else:
        return _dist_ok[DIST](s1, s2, s3, s4)


@always_inline
def _spacing_block[DIST: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, -, nb, PAR, REC, SK_DIST_SPACING]; t = c nb + b (lane w810): scipy.stats.fit's method 'mse', the maximum product
    of spacings: block b's part, under the c-th parameter words, of the sum over the distinct values x inside the support of m
    log((F(x) - F(the one before)) / m), m the times x stands there, F 0 before the first; the last value adds log(1 - F(x)) where
    that is above 0. The record's words are `_nll_block`'s: the sum, how many values or spacings have none, 0, 1 for a parameter outside
    its domain."""
    var at = p(q, 0)
    var n = p(q, 1)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    comptime WORDS = SK_AD_REC + 1 if dist_fourth(DIST) else SK_AD_REC
    comptime COUNTS = dist_discrete(DIST) and DIST < ST_DISC_LAST
    var par = p(q, 4) + 2 * WORDS * c
    var s1 = _get_d(f, par)
    var s2 = _get_d(f, par + 2)
    var loc = _get_d(f, par + 4)
    var scale = _get_d(f, par + 6)
    var s3 = _get_d(f, par + 8)
    var s4 = _fourth[DIST](f, par)
    var acc = D64_ZERO
    var lost = 0
    var outside = D64_ZERO
    if dgt(scale, D64_ZERO) and _in_domain[DIST](s1, s2, s3, s4):
        var lower: D64
        var upper: D64
        comptime if COUNTS:
            lower = disc_lower[disc_row(DIST)](s1, s2, s3)
            upper = disc_upper[disc_row(DIST)](s1, s2, s3)
        else:
            lower = _dist_lower[DIST](s1, s2, s3)
            upper = _dist_upper[DIST](s1, s2, s3)
            loc = dist_loc[DIST](loc, scale, s1, s2, s3)
        for i in range(b * SK_BLOCK, min(n, (b + 1) * SK_BLOCK)):  # one block's values
            var x = _get_d(f, at + 2 * i)
            var z = ddiv(dsub(x, loc), scale)
            if dlt(z, lower) or dgt(z, upper):
                lost += 1
                continue
            if i > 0 and deq(_get_d(f, at + 2 * (i - 1)), x):
                continue  # (its first one has it)
            var after = i + 1
            while after < n and deq(_get_d(f, at + 2 * after), x):  # small-loop(the values equal to it)
                after += 1
            var before = D64_ZERO
            var here = D64_ZERO
            comptime if is_apple_gpu():
                # (lane w953 round 3: the distribution function at the value before and at this one are two turns at ONE site,
                # the same two calls on the same operands in the same order: the Mojo compiler's Metal path inlines every call,
                # and a law's whole tail stood twice in this kernel. The site is the laws' inlined arm, `_below_arm`: a loop
                # over a bare call would be written out again.)
                var w = z
                var two = False
                if i > 0:
                    w = ddiv(dsub(_get_d(f, at + 2 * (i - 1)), loc), scale)
                    two = not dlt(w, lower)
                for leg in range(2):  # small-loop(the value before, then this one)
                    if leg == 0 and not two:
                        continue
                    var tail = _below_arm[DIST](w if leg == 0 else z, s1, s2, s3, s4)
                    if leg == 0:
                        before = tail
                    else:
                        here = tail
            else:
                if i > 0:
                    var w = ddiv(dsub(_get_d(f, at + 2 * (i - 1)), loc), scale)
                    if not dlt(w, lower):
                        before = _below[DIST](w, s1, s2, s3, s4)
                here = _below[DIST](z, s1, s2, s3, s4)
            var times = dfrom_int(after - i)
            var part = dmul(times, dlog(ddiv(dsub(here, before), times)))
            if deq(dsub(part, part), D64_ZERO):
                acc = dadd(acc, part)
            else:
                lost += 1
            if after == n or dgt(ddiv(dsub(_get_d(f, at + 2 * after), loc), scale), upper):
                var rest = dsub(D64_ONE, here)
                if dgt(rest, D64_ZERO):
                    acc = dadd(acc, dlog(rest))
    else:
        outside = D64_ONE
    var rec = p(q, 5) + 2 * SK_AD_REC * t
    _put_d(f, rec, acc)
    _put_d(f, rec + 2, dfrom_int(lost))
    _put_d(f, rec + 4, D64_ZERO)
    _put_d(f, rec + 6, outside)
    _put_d(f, rec + 8, D64_ZERO)


@always_inline
def _below[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """The standardized distribution function."""
    comptime if dist_discrete(DIST) and DIST < ST_DISC_LAST:
        return disc_eval[disc_row(DIST), DISC_CDF](z, s1, s2, s3, D64_ZERO)
    else:
        return _std_cdf[DIST](z, s1, s2, s3, s4)


@always_inline
def _below_arm[DIST: Int](z: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """`_below` through the laws' inlined arms (core/special_tails_eval.mojo `_std_tail_ask`, core/contin_laws.mojo
    `law_tail_side`, each the call `_std_cdf` makes): for an Apple kernel's loop over it, which keeps one site only where its
    body is the inlined function (AGENTS.md part 6)."""
    comptime if dist_discrete(DIST) and DIST < ST_DISC_LAST:
        return disc_eval_inlined[disc_row(DIST), DISC_CDF](z, s1, s2, s3, D64_ZERO)
    elif DIST >= ST_MORE:
        return law_tail_side[law_row(DIST)](z, s1, s2, s3, s4, False)
    else:
        return _std_tail_ask[DIST](z, s1, s2, False, D_BETA_VALUE)


def sk_ks_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, START, n, OMIT, ALT, METHOD, STAT, PV, LOC, SIGN]; t = line c. The one-sample Kolmogorov-Smirnov
    statistic: D+ ('greater', sign +1), D- ('less', -1) or the larger of the two (two-sided: D- on a tie), where it is
    reached, and its p-value: one-sided always Smirnov's exact tail; two-sided the exact law (KS_EXACT), twice the
    one-sided tail (KS_APPROX) or the limit law at D sqrt(m) (KS_ASYMP). NaN, sign 0, for a NaN ('propagate'), no value,
    or parameters outside the distribution's domain."""
    var nb = p(q, 1)
    var m = ldi(f, p(q, 2) + 2 * t + 1)
    var alt = p(q, 5)
    var up = dneg(D64_ONE)
    var up_x = D64_NAN
    var down = dneg(D64_ONE)
    var down_x = D64_NAN
    var bad = m == 0 or (p(q, 4) == 0 and m < p(q, 3))
    for b in range(nb):  # the line's blocks
        var rec = p(q, 0) + 2 * SK_KS_REC * (t * nb + b)
        var a = _get_d(f, rec)
        var e = _get_d(f, rec + 4)
        if disnan(a) or disnan(e):
            bad = True
            break
        if dgt(a, up):
            up = a
            up_x = _get_d(f, rec + 2)
        if dgt(e, down):
            down = e
            down_x = _get_d(f, rec + 6)
    var stat = D64_NAN
    var pv = D64_NAN
    var where = D64_NAN
    var sign = 0
    if not bad:
        var plus = alt == D_TAIL_GREATER or (alt != D_TAIL_LESS and dgt(up, down))
        stat = up if plus else down
        where = up_x if plus else down_x
        sign = 1 if plus else -1
        if alt == D_TAIL_LESS or alt == D_TAIL_GREATER:
            pv = _ks_smirnov(m, stat)
        elif p(q, 6) == KS_APPROX:
            pv = dmul(D64_TWO, _ks_smirnov(m, stat))
        elif p(q, 6) == KS_ASYMP:
            pv = sx_kolmogorov(dmul(stat, dsqrt(dfrom_int(m))))
        else:
            pv = sc_kstwo_sf(m, stat)
        pv = dmin(D64_ONE, dmax(D64_ZERO, pv))
    _put_d(f, p(q, 7) + 2 * t, stat)
    _put_d(f, p(q, 8) + 2 * t, pv)
    _put_d(f, p(q, 9) + 2 * t, where)
    st_put64(f, p(q, 10) + 2 * t, sign)


# ---------------------------------------------------------------- anderson
# One sample of n values, sorted (SORTED). The fits are the maximum-likelihood (norm: the sample mean and the standard
# deviation with ddof 1) estimates SciPy tests against. The Gumbel and logistic ones are solved by a fixed number of
# rounds, each one stage of sums over the blocks and one of a step, so every column takes the same steps.


def sk_ad_moments_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC]; t = block. sum y and sum y^2 of the block's values, y the value less the middle one."""
    var n = p(q, 1)
    var at = p(q, 0)
    var middle = _sorted_x(f, at + n // 2)
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dsub(_sorted_x(f, at + i), middle)
        s1 = dadd(s1, y)
        s2 = dadd(s2, dmul(y, y))
    _put_d(f, p(q, 3) + 2 * SK_AD_REC * t, s1)
    _put_d(f, p(q, 3) + 2 * SK_AD_REC * t + 2, s2)


def sk_ad_start_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, FAMILY, STATE]; t = 0. The state (SK_AD_STATE float64 words) from the moments: norm: the
    mean and the standard deviation (ddof 1); expon: 0 and the mean; logistic: theta = pi / sqrt 3 and phi = 0 over
    y = (x - mean) / sd (the moment estimates), gumbel: the scale sd sqrt 6 / pi, its bracket (0, mean - smallest)."""
    var n = p(q, 1)
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for b in range(p(q, 2)):  # the sample's blocks
        s1 = dadd(s1, _get_d(f, p(q, 3) + 2 * SK_AD_REC * b))
        s2 = dadd(s2, _get_d(f, p(q, 3) + 2 * SK_AD_REC * b + 2))
    var nn = dfrom_int(n)
    var shift = ddiv(s1, nn)
    var mean = dadd(_sorted_x(f, p(q, 0) + n // 2), shift)
    var sd = dsqrt(ddiv(dsub(s2, dmul(s1, shift)), dsub(nn, D64_ONE)))
    var family = p(q, 4)
    var state = p(q, 5)
    var loc = mean
    var scale = sd
    var a = D64_ZERO
    var b = D64_ZERO
    var centre = mean
    if family == AD_EXPON:
        loc = D64_ZERO
        scale = mean
    elif family == AD_LOGISTIC:
        a = ddiv(_PI, dsqrt(dfrom_int(3)))
    elif family == AD_GUMBEL:
        centre = _sorted_x(f, p(q, 0))
        b = dsub(mean, centre)
        scale = ddiv(dmul(sd, dsqrt(dfrom_int(6))), _PI)
        if not dlt(scale, b):
            scale = dmul(D64_HALF, b)
    _put_d(f, state, loc)
    _put_d(f, state + 2, scale)
    _put_d(f, state + 4, a)
    _put_d(f, state + 6, b)
    _put_d(f, state + 8, centre)
    _put_d(f, state + 10, b if family == AD_GUMBEL else sd)


@always_inline
def sk_value[WIDE: Bool](f: FP, at: Int, i: Int) -> D64:
    """Value i of the float32 sample at `at`, or (WIDE) of the float64 values there (x_prep/stats_fit.mojo's mapped ones)."""
    comptime if WIDE:
        return _get_d(f, at + 2 * i)
    else:
        return _sorted_x(f, at + i)


@always_inline
def sk_gumbel_sums[WIDE: Bool](t: Int, f: FP, q: IP):
    """q = [VALUES, n, nb, REC, STATE]; t = block. With y = x - smallest and s the state's scale: the sums of
    e = exp(-y / s), y e and y^2 e. WIDE: over v = sign x, the sign the state's word 7."""
    var n = p(q, 1)
    var at = p(q, 0)
    var rate = dneg(ddiv(D64_ONE, _get_d(f, p(q, 4) + 2)))  # -1 / s, once a block (audit w760: a division per value)
    var centre = _get_d(f, p(q, 4) + 8)
    var sign = D64_ONE
    comptime if WIDE:
        sign = _get_d(f, p(q, 4) + 14)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var x = sk_value[WIDE](f, at, i)
        comptime if WIDE:
            x = dmul(sign, x)
        var y = dsub(x, centre)
        var e = dexp(dmul(y, rate))
        var ye = dmul(y, e)
        s0 = dadd(s0, e)
        s1 = dadd(s1, ye)
        s2 = dadd(s2, dmul(y, ye))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)


@always_inline
def _scale_step(mean: D64, s0: D64, s1: D64, s2: D64, mut s: D64, mut lo: D64, mut hi: D64):
    """One step to the maximum-likelihood scale s of a Gumbel law over values y >= 0 (the smallest 0), from the sums
    s0, s1, s2 of e = exp(-y / s), y e and y^2 e: the likelihood equation g(s) = s - mean(y) + sum y e / sum e = 0 rises
    in s (g' = 1 + the weighted variance of y / s^2) and changes sign between 0 and mean(y): one Newton step kept inside
    the bracket [lo, hi], which the sign of g narrows (else its middle). (A Weibull's reciprocal shape at a known
    location is that scale of the logs.)"""
    var m1 = ddiv(s1, s0)
    var g = dadd(dsub(s, mean), m1)
    if dgt(g, D64_ZERO):
        hi = s
    else:
        lo = s
    var slope = dadd(D64_ONE, ddiv(dsub(ddiv(s2, s0), dmul(m1, m1)), dmul(s, s)))
    var next_ = dsub(s, ddiv(g, slope))
    if dlt(next_, lo) or dgt(next_, hi):  # (at the root the step is 0 and s is an end of the bracket: kept)
        next_ = dmul(D64_HALF, dadd(lo, hi))
    s = next_


def sk_ad_gumbel_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE, LAST]; t = 0. One `_scale_step` over y = x - smallest. LAST: no step; the location
    smallest - s log(sum e / n)."""
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    for b in range(p(q, 1)):  # the sample's blocks
        var rec = p(q, 2) + 2 * SK_AD_REC * b
        s0 = dadd(s0, _get_d(f, rec))
        s1 = dadd(s1, _get_d(f, rec + 2))
        s2 = dadd(s2, _get_d(f, rec + 4))
    var state = p(q, 3)
    var s = _get_d(f, state + 2)
    if p(q, 4) != 0:
        _put_d(f, state, dsub(_get_d(f, state + 8), dmul(s, dlog(ddiv(s0, dfrom_int(p(q, 0)))))))
        return
    var lo = _get_d(f, state + 4)
    var hi = _get_d(f, state + 6)
    _scale_step(_get_d(f, state + 10), s0, s1, s2, s, lo, hi)
    _put_d(f, state + 2, s)
    _put_d(f, state + 4, lo)
    _put_d(f, state + 6, hi)


@always_inline
def sk_logistic_sums[WIDE: Bool](t: Int, f: FP, q: IP):
    """q = [VALUES, n, nb, REC, STATE]; t = block. With y = (x - centre) / unit, u = tanh((theta y - phi) / 2) and
    w = (1 - u^2) / 2: the sums of u, y u, w, y w and y^2 w."""
    var n = p(q, 1)
    var at = p(q, 0)
    var theta = _get_d(f, p(q, 4) + 4)
    var phi = _get_d(f, p(q, 4) + 6)
    var centre = _get_d(f, p(q, 4) + 8)
    var over = ddiv(D64_ONE, _get_d(f, p(q, 4) + 10))  # 1 / unit, once a block (audit w760)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var y = dmul(dsub(sk_value[WIDE](f, at, i), centre), over)
        var u = _tanh(dmul(D64_HALF, dsub(dmul(theta, y), phi)))
        var w = dmul(D64_HALF, dsub(D64_ONE, dmul(u, u)))
        var yw = dmul(y, w)
        s0 = dadd(s0, u)
        s1 = dadd(s1, dmul(y, u))
        s2 = dadd(s2, w)
        s3 = dadd(s3, yw)
        s4 = dadd(s4, dmul(y, yw))
    var rec = p(q, 3) + 2 * SK_AD_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)
    _put_d(f, rec + 6, s3)
    _put_d(f, rec + 8, s4)


def sk_ad_logistic_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE]; t = 0. One Newton step of the logistic log-likelihood, concave in theta = unit / scale
    and phi = (loc - centre) / scale: gradient (n / theta - sum y u, sum u), negative Hessian ((n / theta^2 + sum y^2 w,
    -sum y w), (-sum y w, sum w)); a step that would more than halve theta is shortened to halve it. The state's loc and
    scale are written from the new pair."""
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    for b in range(p(q, 1)):  # the sample's blocks
        var rec = p(q, 2) + 2 * SK_AD_REC * b
        s0 = dadd(s0, _get_d(f, rec))
        s1 = dadd(s1, _get_d(f, rec + 2))
        s2 = dadd(s2, _get_d(f, rec + 4))
        s3 = dadd(s3, _get_d(f, rec + 6))
        s4 = dadd(s4, _get_d(f, rec + 8))
    var state = p(q, 3)
    var theta = _get_d(f, state + 4)
    var phi = _get_d(f, state + 6)
    var over = ddiv(dfrom_int(p(q, 0)), theta)
    var g1 = dsub(over, s1)
    var h11 = dadd(ddiv(over, theta), s4)
    var det = dsub(dmul(h11, s2), dmul(s3, s3))
    var d1 = ddiv(dadd(dmul(s2, g1), dmul(s3, s0)), det)
    var d2 = ddiv(dadd(dmul(s3, g1), dmul(h11, s0)), det)
    var half = dmul(D64_HALF, theta)
    if dlt(d1, dneg(half)):
        var short = ddiv(dneg(half), d1)
        d1 = dneg(half)
        d2 = dmul(d2, short)
    theta = dadd(theta, d1)
    phi = dadd(phi, d2)
    var scale = ddiv(_get_d(f, state + 10), theta)
    _put_d(f, state, dadd(_get_d(f, state + 8), dmul(phi, scale)))
    _put_d(f, state + 2, scale)
    _put_d(f, state + 4, theta)
    _put_d(f, state + 6, phi)


@always_inline
def _ad_log_tail[FAMILY: Int, LOWER: Bool](w: D64) -> D64:
    """log F(w) (LOWER) or log (1 - F(w)) of the standard family, each formed on its own side."""
    comptime if FAMILY == AD_NORM:
        return d_log_ndtr(w if LOWER else dneg(w))
    elif FAMILY == AD_LOGISTIC:
        return sd_log_expit(w if LOWER else dneg(w))
    elif FAMILY == AD_EXPON:
        if not dgt(w, D64_ZERO):
            return D64_NEG_INF if LOWER else D64_ZERO
        comptime if LOWER:
            return sd_log1mexp(w)
        else:
            return dneg(w)
    else:
        # the Gumbel of the largest value, F = exp(-exp(-w))
        var e = dexp(dneg(w))
        comptime if LOWER:
            return dneg(e)
        else:
            return sd_log1mexp(e)


@always_inline
def _ad_sum[FAMILY: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, STATE]; t = block. Anderson and Darling's sum (2 i + 1) (log F(w_i) + log (1 - F(w_(n-1-i))))
    with each value's two tails taken together: (2 i + 1) log F(w_i) + (2 (n - 1 - i) + 1) log (1 - F(w_i)) over the
    block's positions i, w = (x - loc) / scale with the state's fit."""
    var n = p(q, 1)
    var at = p(q, 0)
    var loc = _get_d(f, p(q, 4))
    var scale = _get_d(f, p(q, 4) + 2)
    var acc = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var w = ddiv(dsub(_sorted_x(f, at + i), loc), scale)
        var lower = dmul(dfrom_int(2 * i + 1), _ad_log_tail[FAMILY, True](w))
        var upper = dmul(dfrom_int(2 * (n - i) - 1), _ad_log_tail[FAMILY, False](w))
        acc = dadd(acc, dadd(lower, upper))
    _put_d(f, p(q, 3) + 2 * SK_AD_REC * t, acc)


# THE THREE-PARAMETER WEIBULL (lane w731a; scipy.stats.anderson(dist='weibull_min'): Lockhart and Stephens 1994). The
# likelihood of (shape m, location u, scale) is unbounded as u reaches the smallest value (m < 1), so the estimate is its
# LOCAL maximum below that value, the solution of SciPy's two first-order conditions (`_weibull_fit_check`):
#   shape     at a given u the logs of x - u are a Gumbel sample of the smallest value, whose scale is 1 / m: the one
#             root of `_scale_step`'s equation over y = log(largest - u) - log(x - u)
#   location  D(u) = (1 - 1/m) sum 1/z - n sum (e / z) / sum e = 0, z = x - u, e = (z / largest z)^m at that m: D is
#             the slope in u of the negative log-likelihood over m, so a maximum of the likelihood is where D falls
#             from above 0 to below it as the gap d = smallest - u grows
# SciPy starts Nelder and Mead at the moments and refines the root; here SK_WB_GRID gaps are tried at once, each at its
# own m: first from 2^-14 to 2^14 times mean - smallest (a location nearer the smallest value than that is one SciPy
# refuses too; one farther is a Gumbel law to within the sums' rounding), then, a round after another, between the two
# gaps the outermost sign change lies between. Every column takes the same rounds.


def sk_round_even(v: D64) -> Int:
    """numpy.around of a finite |v| < 2^52 to an integer: to the nearest, a tie to the even."""
    var r = dto_int(dfloor(dadd(v, D64_HALF)))
    if r % 2 != 0 and deq(dsub(dfrom_int(r), v), D64_HALF):
        r -= 1
    return r


def sk_wb_sums_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, PT, REC]; t = g nb + b. At gap g, z = x - smallest + gap, y = log(largest z) - log z and
    e = exp(-y / s), over the block's values: the sums of e, y e, y^2 e, 1 / z, e / z and y."""
    var n = p(q, 1)
    var nb = p(q, 2)
    var g = t // nb
    var b = t - g * nb
    var at = p(q, 0)
    var pt = p(q, 3) + 2 * SK_WB_PT * g
    var first = _sorted_x(f, at)
    var gap = _get_d(f, pt)
    var rate = dneg(ddiv(D64_ONE, _get_d(f, pt + 2)))  # -1 / s, once a block (audit w760)
    var top = dlog(dadd(dsub(_sorted_x(f, at + n - 1), first), gap))
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    var s5 = D64_ZERO
    for i in range(b * SK_BLOCK, min(n, (b + 1) * SK_BLOCK)):  # one block's values
        var z = dadd(dsub(_sorted_x(f, at + i), first), gap)
        var y = dsub(top, dlog(z))
        var e = dexp(dmul(y, rate))
        var ye = dmul(y, e)
        s0 = dadd(s0, e)
        s1 = dadd(s1, ye)
        s2 = dadd(s2, dmul(y, ye))
        var r = ddiv(D64_ONE, z)
        s3 = dadd(s3, r)
        s4 = dadd(s4, dmul(e, r))
        s5 = dadd(s5, y)
    var rec = p(q, 4) + 2 * SK_WB_REC * t
    _put_d(f, rec, s0)
    _put_d(f, rec + 2, s1)
    _put_d(f, rec + 4, s2)
    _put_d(f, rec + 6, s3)
    _put_d(f, rec + 8, s4)
    _put_d(f, rec + 10, s5)


def sk_wb_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, PT, REC, LAST]; t = gap g. One `_scale_step` of the reciprocal shape s. LAST: no step; the point's
    slope D and its sum of e."""
    var nb = p(q, 1)
    var s0 = D64_ZERO
    var s1 = D64_ZERO
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    var s4 = D64_ZERO
    var s5 = D64_ZERO
    for b in range(nb):  # the sample's blocks
        var rec = p(q, 3) + 2 * SK_WB_REC * (t * nb + b)
        s0 = dadd(s0, _get_d(f, rec))
        s1 = dadd(s1, _get_d(f, rec + 2))
        s2 = dadd(s2, _get_d(f, rec + 4))
        s3 = dadd(s3, _get_d(f, rec + 6))
        s4 = dadd(s4, _get_d(f, rec + 8))
        s5 = dadd(s5, _get_d(f, rec + 10))
    var nn = dfrom_int(p(q, 0))
    var pt = p(q, 2) + 2 * SK_WB_PT * t
    var s = _get_d(f, pt + 2)
    if p(q, 4) != 0:
        _put_d(f, pt + 8, dsub(dmul(dsub(D64_ONE, s), s3), ddiv(dmul(nn, s4), s0)))
        _put_d(f, pt + 10, s0)
        return
    var mean = ddiv(s5, nn)
    var lo = _get_d(f, pt + 4)
    var hi = dmin(_get_d(f, pt + 6), mean)
    _scale_step(mean, s0, s1, s2, s, lo, hi)
    _put_d(f, pt + 2, s)
    _put_d(f, pt + 4, lo)
    _put_d(f, pt + 6, hi)


@always_inline
def _wb_point(f: FP, pt: Int, gap: D64, s: D64):
    """A gap to try, its reciprocal shape's first guess and the open bracket of it."""
    _put_d(f, pt, gap)
    _put_d(f, pt + 2, s)
    _put_d(f, pt + 4, D64_ZERO)
    _put_d(f, pt + 6, D64_INF)


def sk_wb_narrow_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, PT, STATE, MODE, OK, TAB, CRIT]; t = 0. MODE 0: the first gaps, from the state's mean and standard
    deviation (SK_AD_START's); the guess of the reciprocal shape is the moment estimate of a Gumbel scale over values of
    relative spread sd / (mean - u). MODE 1: the gaps between the two about the outermost fall of D through 0; the gaps
    stay when rounding hides it. MODE 2: the fit, into the state (SK_AD_STATE), OK (int64) = 1 when a fall was found, the
    shape is at least 1 and the location is not the smallest value to within numpy.allclose (else SciPy refuses), and
    CRIT, the SK_WB_LEVELS critical values: TAB's rows (int words, thousandths, reciprocal shape 0, 0.05 .. 0.5) read
    linearly, the last row past 0.5, rounded as SciPy (to the even of the value plus a half thousandth)."""
    var at = p(q, 0)
    var pts = p(q, 2)
    var state = p(q, 3)
    var mode = p(q, 4)
    var first = _sorted_x(f, at)
    var cells = dfrom_int(SK_WB_GRID - 1)
    if mode == 0:
        var unit = dsub(_get_d(f, state), first)
        var spread = dmul(_q(78, 100), _get_d(f, state + 2))  # sqrt 6 / pi = 0.78
        for g in range(SK_WB_GRID):  # small-loop(the gaps)
            var gap = dmul(unit, dexp(dmul(_LN2, dsub(ddiv(dfrom_int(28 * g), cells), dfrom_int(14)))))
            _wb_point(f, pts + 2 * SK_WB_PT * g, gap, ddiv(spread, dadd(unit, gap)))
        _put_d(f, state + 4, D64_ZERO)  # no fall found yet
        return
    var best = -1
    var above = False
    for g in range(SK_WB_GRID):  # small-loop(the gaps)
        var slope = _get_d(f, pts + 2 * SK_WB_PT * g + 8)
        if above and dle(slope, D64_ZERO):
            best = g - 1
        above = dgt(slope, D64_ZERO)
    if best >= 0:
        _put_d(f, state + 4, D64_ONE)
    if mode == 1:
        if best < 0:
            return
        var pa = pts + 2 * SK_WB_PT * best
        var ga = _get_d(f, pa)
        var sa = _get_d(f, pa + 2)
        var gb = _get_d(f, pa + 2 * SK_WB_PT)
        var sb = _get_d(f, pa + 2 * SK_WB_PT + 2)
        for g in range(SK_WB_GRID):  # small-loop(the gaps)
            var r = ddiv(dfrom_int(g), cells)
            var gap = gb if g == SK_WB_GRID - 1 else dadd(ga, dmul(dsub(gb, ga), r))
            _wb_point(f, pts + 2 * SK_WB_PT * g, gap, dadd(sa, dmul(dsub(sb, sa), r)))
        return
    var pt = pts + 2 * SK_WB_PT * max(best, 0)
    var gap = _get_d(f, pt)
    var s = _get_d(f, pt + 2)
    var n = p(q, 1)
    var near = dadd(_q(1, 100000000), dmul(_q(1, 100000), dabs(first)))
    var ok = (deq(_get_d(f, state + 4), D64_ONE) and dgt(s, D64_ZERO) and dle(s, D64_ONE) and dgt(gap, near))
    st_put64(f, p(q, 5), 1 if ok else 0)
    _put_d(f, state, dsub(first, gap))
    _put_d(f, state + 2, dlog(ddiv(_get_d(f, pt + 10), dfrom_int(n))))
    _put_d(f, state + 4, ddiv(D64_ONE, s))
    _put_d(f, state + 6, gap)
    _put_d(f, state + 8, first)
    _put_d(f, state + 10, dlog(dadd(dsub(_sorted_x(f, at + n - 1), first), gap)))
    var row = 10
    var part = D64_ZERO
    if ok and dlt(s, D64_HALF):
        var pos = dmul(dfrom_int(20), s)
        row = dto_int(dfloor(pos))
        part = dsub(pos, dfrom_int(row))
    for k in range(SK_WB_LEVELS):  # small-loop(the table's columns)
        var v = dfrom_int(ldi(f, p(q, 6) + row * SK_WB_LEVELS + k))
        if row < 10:
            v = dadd(v, dmul(dsub(dfrom_int(ldi(f, p(q, 6) + (row + 1) * SK_WB_LEVELS + k)), v), part))
        _put_d(f, p(q, 7) + 2 * k, ddiv(dfrom_int(sk_round_even(dadd(v, D64_HALF))), dfrom_int(1000)))


def sk_wb_ad_sum_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, nb, REC, STATE]; t = block. `_ad_sum` for the fitted Weibull: with a = m log((x - u) / scale),
    F = 1 - exp(-exp(a)): the Gumbel tails at -a, their sides exchanged."""
    var n = p(q, 1)
    var at = p(q, 0)
    var state = p(q, 4)
    var base = _get_d(f, state + 2)
    var shape = _get_d(f, state + 4)
    var gap = _get_d(f, state + 6)
    var first = _get_d(f, state + 8)
    var top = _get_d(f, state + 10)
    var acc = D64_ZERO
    for i in range(t * SK_BLOCK, min(n, (t + 1) * SK_BLOCK)):  # one block's values
        var z = dadd(dsub(_sorted_x(f, at + i), first), gap)
        var w = dneg(dsub(dmul(shape, dsub(dlog(z), top)), base))
        var lower = dmul(dfrom_int(2 * i + 1), _ad_log_tail[AD_GUMBEL, False](w))
        var upper = dmul(dfrom_int(2 * (n - i) - 1), _ad_log_tail[AD_GUMBEL, True](w))
        acc = dadd(acc, dadd(lower, upper))
    _put_d(f, p(q, 3) + 2 * SK_AD_REC * t, acc)


def sk_ad_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, n, START, CRIT, SIG, m, STAT, PV]; t = 0. A^2 = -n - (the blocks' sums) / n, and the significance
    interpolated between the m critical values CRIT (ascending) and their levels SIG (float64 words, descending), held to
    the table's ends (numpy.interp). NaN for a sample holding a NaN (START's count below n)."""
    var n = p(q, 2)
    var m = p(q, 6)
    var stat = D64_NAN
    var pv = D64_NAN
    if ldi(f, p(q, 3) + 1) == n:
        var acc = D64_ZERO
        for b in range(p(q, 1)):  # the sample's blocks
            acc = dadd(acc, _get_d(f, p(q, 0) + 2 * SK_AD_REC * b))
        var nn = dfrom_int(n)
        stat = dsub(dneg(nn), ddiv(acc, nn))
    if not disnan(stat):
        var crit = p(q, 4)
        var sig = p(q, 5)
        if dle(stat, _get_d(f, crit)):
            pv = _get_d(f, sig)
        elif dge(stat, _get_d(f, crit + 2 * (m - 1))):
            pv = _get_d(f, sig + 2 * (m - 1))
        else:
            var k = 0
            while dge(stat, _get_d(f, crit + 2 * (k + 1))):  # small-loop(the table's five or six values)
                k += 1
            var c0 = _get_d(f, crit + 2 * k)
            var s0 = _get_d(f, sig + 2 * k)
            var slope = ddiv(dsub(_get_d(f, sig + 2 * k + 2), s0), dsub(_get_d(f, crit + 2 * k + 2), c0))
            pv = dadd(s0, dmul(slope, dsub(stat, c0)))
    _put_d(f, p(q, 7), stat)
    _put_d(f, p(q, 8), pv)


# ---------------------------------------------------------------- the dispatch


@always_inline
def sk_dist_form_unit[DIST: Int, FORM: Int](t: Int, f: FP, q: IP):
    """ONE FORMULA of a continuous law's block, FORM a compile-time word: what `run_sk_unit[SK_DIST + DIST]` runs where the stage's
    word q[6] is FORM (a word that is no other formula's is SK_DIST_KS, as its chain reads it). The device launches the kernel of
    the law AND of the formula, chosen once a stage from that word (x_prep/device.mojo `_launch_form`, lane w952, 2026-12-26):
    AGENTS.md part 6, a kernel does not choose among many float formulas by a run-time code. Before, one kernel a law held all
    six, each with its own copies of the law's tail and quantile; Apple's Metal linker passed 4 GiB on each of the six such
    kernels tried alone, and on five censored ones (x_prep/stats_censored.mojo) that hold one formula. The bodies
    are the chain's own: one body each, both columns."""
    comptime if FORM == SK_DIST_NLL:
        _nll_block[DIST](t, f, q)
    elif FORM == SK_DIST_CVM:
        _cvm_block[DIST](t, f, q)
    elif FORM == SK_DIST_PPF:
        _ppf_value[DIST](t, f, q)
    elif FORM == SK_DIST_PPCC:
        _ppcc_block[DIST](t, f, q)
    elif FORM == SK_DIST_SPACING:
        _spacing_block[DIST](t, f, q)
    else:
        _ks_distances[DIST](t, f, q)


@always_inline
def run_sk_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SK_PLACE:
        _place[False](t, f, q)
    elif OP == SK_ABSDEV:
        _place[True](t, f, q)
    elif OP == SK_RANKS:
        _ranks[False](t, f, q)
    elif OP == SK_RANKS_ROW:
        _ranks[True](t, f, q)
    elif OP == SK_KRUSKAL:
        sk_kruskal_unit(t, f, q)
    elif OP == SK_FRIEDMAN:
        sk_friedman_unit(t, f, q)
    elif OP == SK_TRIM:
        sk_trim_unit(t, f, q)
    elif OP == SK_TRIM_FIN:
        sk_trim_fin_unit(t, f, q)
    elif OP == SK_SCORES:
        sk_scores_unit(t, f, q)
    elif OP == SK_FLIGNER:
        sk_fligner_unit(t, f, q)
    elif OP == SK_BARTLETT:
        sk_bartlett_unit(t, f, q)
    elif OP == SK_ALEXGOV:
        sk_alexgov_unit(t, f, q)
    elif OP == SK_SHAPIRO:
        sk_shapiro_unit(t, f, q)
    elif OP == SK_SHAPIRO_FIN:
        sk_shapiro_fin_unit(t, f, q)
    elif OP == SK_NORMALTEST:
        sk_normaltest_unit(t, f, q)
    elif OP == SK_JARQUE:
        sk_jarque_unit(t, f, q)
    elif OP >= SK_DIST and OP < SK_DIST + ST_DIST_COUNT:
        comptime if dist_discrete(OP - SK_DIST):
            # (lane w815) a law on whole numbers has the likelihood and the spacings alone (stats.fit, lane w810): the other
            # forms read a continuous law's rows, which it has none of; the runners stage the codes below ST_DISC_LAST
            if p(q, 6) == SK_DIST_SPACING:
                _spacing_block[OP - SK_DIST](t, f, q)
            else:
                _nll_block[OP - SK_DIST](t, f, q)
        else:
            # (the host column's stage, and the device's `st_kernel` of a word where one is asked for by name: the formula by the
            # stage's word, once a unit. The device's own launch takes `sk_dist_form_unit` with the word fixed, lane w952)
            if p(q, 6) == SK_DIST_NLL:
                sk_dist_form_unit[OP - SK_DIST, SK_DIST_NLL](t, f, q)
            elif p(q, 6) == SK_DIST_CVM:
                sk_dist_form_unit[OP - SK_DIST, SK_DIST_CVM](t, f, q)
            elif p(q, 6) == SK_DIST_PPF:
                sk_dist_form_unit[OP - SK_DIST, SK_DIST_PPF](t, f, q)
            elif p(q, 6) == SK_DIST_PPCC:
                sk_dist_form_unit[OP - SK_DIST, SK_DIST_PPCC](t, f, q)
            elif p(q, 6) == SK_DIST_SPACING:
                sk_dist_form_unit[OP - SK_DIST, SK_DIST_SPACING](t, f, q)
            else:
                sk_dist_form_unit[OP - SK_DIST, SK_DIST_KS](t, f, q)
    elif OP == SK_KS_FIN:
        sk_ks_fin_unit(t, f, q)
    elif OP == SK_AD_MOMENTS:
        sk_ad_moments_unit(t, f, q)
    elif OP == SK_AD_START:
        sk_ad_start_unit(t, f, q)
    elif OP == SK_AD_GUMBEL:
        sk_gumbel_sums[False](t, f, q)
    elif OP == SK_AD_GUMBEL_STEP:
        sk_ad_gumbel_step_unit(t, f, q)
    elif OP == SK_AD_LOGISTIC:
        sk_logistic_sums[False](t, f, q)
    elif OP == SK_AD_LOGISTIC_STEP:
        sk_ad_logistic_step_unit(t, f, q)
    elif OP >= SK_AD_SUM and OP <= SK_AD_SUM + AD_GUMBEL:
        _ad_sum[OP - SK_AD_SUM](t, f, q)
    elif OP == SK_AD_FIN:
        sk_ad_fin_unit(t, f, q)
    elif OP == SK_FISHER:
        sx_fisher_unit(t, f, q)
    elif OP == SK_RXC:
        sx_rxc_unit(t, f, q)
    elif OP == SK_RXC_COUNT:
        sx_rxc_count_unit(t, f, q)
    elif OP == SK_BARNARD:
        sx_barnard_row_unit(t, f, q)
    elif OP == SK_BOSCHLOO:
        sx_boschloo_row_unit(t, f, q)
    elif OP == SK_NUISANCE:
        sx_nuisance_max_unit(t, f, q)
    elif OP == SK_FOLD:
        sx_fold_unit(t, f, q)
    elif OP == SK_BINOMTEST:
        sx_binomtest_unit(t, f, q)
    elif OP == SK_BINOM_CI:
        sx_binom_ci_unit(t, f, q)
    elif OP == SK_WB_SUMS:
        sk_wb_sums_unit(t, f, q)
    elif OP == SK_WB_STEP:
        sk_wb_step_unit(t, f, q)
    elif OP == SK_WB_NARROW:
        sk_wb_narrow_unit(t, f, q)
    elif OP == SK_WB_AD_SUM:
        sk_wb_ad_sum_unit(t, f, q)
