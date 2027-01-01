# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE SIMULATED NULLS AND THE SAMPLE QUANTILES (lane w810, 2026-12-23): scipy.stats `quantile`, `estimated_cdf`,
`spearmanrho`, `bws_test`, `monte_carlo_test`, `power`, and the resampled p-values of `pearsonr`, `chatterjeexi`, `ansari`,
`anderson_ksamp` and `chi2_contingency` (`method=PermutationMethod(...)` or `MonteCarloMethod(...)`), in the prep lane's program
model (x_prep/common.mojo). x_prep/stats_nulls_entry.mojo stages them. Their op words are further rows of the summary statistics'
kind of the stage table (x_prep/stage_split.mojo): no kind is added.

A PERMUTATION TEST is three stages, whatever its statistic. SN_ARRANGE writes one replicate's arrangement of the n pooled places a
unit: a whole permutation, or a split whose first n1 places are one group and whose others the second, both ascending
(x_prep/arrangements.mojo `_Pick`). Where there are no more arrangements than replicates asked for, replicate r is the r-th one
in lexicographic order; else it is drawn from the resample family's position map (core/resample_index_map.mojo), a pure function of
the seed, r and the place. SN_NULL + a code forms the statistic of one line under one arrangement a unit, one body for the null and,
over the identity's row, for the observed value. SN_COUNT and SN_PVALUE make scipy.stats.permutation_test's p-value: a value within
100 eps of the observed one counts as equal to it, and drawn arrangements count the observed one too.

A MONTE CARLO TEST draws its samples at the quantiles of a named law (SN_UNIFORM, then x_prep/stats_ktests.mojo SK_DIST_PPF), forms
a named statistic of each drawn line (SN_ROW + a code) and ends in the same two stages; `power` forms a named test's p-value of
each drawn line instead (SN_TEST + a code), and `anderson` with a MonteCarloMethod its own statistic about the line's own fit
(SN_AD + a family: a statistic whose law does not depend on the location or scale drawn from).

THE NUMBERS are binary64 words. Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no
allocation, no launch.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from x_prep.arrangements import _Pick, st_binom
from x_prep.common import FP, IP, ldi, p, st, sti
from x_prep.stats_finish import FI_N, run_fi_unit
from x_prep.stats_fit_bounds import FB_N, run_fb_unit
from x_prep.stats_goodness import AK_CONTINUOUS, AK_MIDRANK, ak_term
from x_prep.stats_graphcorr import GC_N, run_gc_unit
from x_prep.stats_kde import KD_N, run_kd_unit
from x_prep.stats_logrank import LR_N, run_lr_unit
from x_prep.stats_masked import MA_N, run_ma_unit
from x_prep.stats_measures import _get_d, _pearson_p, _put_d
from x_prep.stats_sensitivity import SI_N, run_si_unit
from x_prep.stats_summary import SU_BLOCK
from x_prep.stats_transforms import _place_of, _put_raw
from core.prep_stage_words import FI_BASE, SN_BASE
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, dabs, dadd, ddiv, deq, dexp, dfloor, dfrom_int, dge, dgt, disnan, dle,
    dlog, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub, dto_int,
)
from core.discrete_d64 import DISC_HYPERGEOM, disc_quantile
from core.resample_index_map import draw_row_index
from core.special_d64 import sd_expit, sd_gammaln, sd_log1mexp, sd_ndtri, sd_softplus
from core.tails_d64 import d_betainc, d_gammaincinv, d_log_ndtr, d_stdtr
from x_prep.stats_vectors import sh_uniform
from x_prep.stats_vectors_many import VM_N, run_vm_unit

comptime SN_MERGE = SN_BASE + 0
comptime SN_SPLIT = SN_BASE + 1
comptime SN_RANK = SN_BASE + 2
comptime SN_ARRANGE = SN_BASE + 3
comptime SN_SUM = SN_BASE + 4
comptime SN_FOLD = SN_BASE + 5
comptime SN_CENTRE = SN_BASE + 6
comptime SN_CORR_P = SN_BASE + 7
comptime SN_COUNT = SN_BASE + 8
comptime SN_PVALUE = SN_BASE + 9
comptime SN_UNIFORM = SN_BASE + 10
comptime SN_VALID = SN_BASE + 11
comptime SN_WEIGHTS = SN_BASE + 12
comptime SN_CUM = SN_BASE + 13
comptime SN_QUANTILE = SN_BASE + 14
comptime SN_DAVIS = SN_BASE + 15
comptime SN_DAVIS_FIN = SN_BASE + 16
comptime SN_ECDF = SN_BASE + 17
comptime SN_CELLS = SN_BASE + 18
comptime SN_BELOW = SN_BASE + 19
comptime SN_NEAR_END = SN_BASE + 20
comptime SN_PLACE = SN_BASE + 21
comptime SN_MASK = SN_BASE + 22
comptime SN_TAKE = SN_BASE + 23
#: a statistic of one line under one arrangement, one row a statistic
comptime SN_NULL = SN_BASE + 24
comptime SNN_PEARSON = 0
comptime SNN_BWS = 1
comptime SNN_BWS_SIGNED = 2
comptime SNN_CHI2 = 3
comptime SNN_XI = 4
comptime SNN_XI_CONTINUOUS = 5
comptime SNN_SUM = 6
comptime SNN_AK = 7  # + the variant (three)
comptime SNN_N = 10
#: a statistic of one drawn line, one row a name
comptime SN_ROW = SN_NULL + SNN_N
comptime SNR_MEAN = 0
comptime SNR_VAR = 1
comptime SNR_STD = 2
comptime SNR_SKEW = 3
comptime SNR_KURTOSIS = 4
comptime SNR_MIN = 5
comptime SNR_MAX = 6
comptime SNR_DIFF_MEANS = 7
comptime SNR_PEARSON = 8
comptime SNR_N = 9
#: a test's p-value of one drawn line, one row a name
comptime SN_TEST = SN_ROW + SNR_N
comptime SNT_ONE = 0
comptime SNT_IND = 1
comptime SNT_WELCH = 2
comptime SNT_REL = 3
comptime SNT_PEARSON = 4
comptime SNT_N = 5
#: Anderson and Darling's statistic of one drawn line about its own fit, one row a family
comptime SN_AD = SN_TEST + SNT_N
comptime SNA_NORM = 0
comptime SNA_EXPON = 1
comptime SNA_LOGISTIC = 2
comptime SNA_GUMBEL_R = 3
comptime SNA_GUMBEL_L = 4
comptime SNA_N = 5
#: normal_inverse_gamma and random_table (x_prep/stats_joint_entry.mojo)
comptime SN_NIG = SN_AD + SNA_N
comptime SN_TABLE_CONST = SN_NIG + 1
comptime SN_TABLE_MASS = SN_NIG + 2
comptime SN_TABLE_MEAN = SN_NIG + 3
comptime SN_MARGIN = SN_NIG + 4
comptime SN_TABLE_DRAW = SN_NIG + 5
#: multiscale_graphcorr's (x_prep/stats_graphcorr.mojo GC_*)
comptime SN_MGC = SN_NIG + 6
#: gaussian_kde's and sobol_indices' (x_prep/stats_kde.mojo KD_*)
comptime SN_KDE = SN_MGC + GC_N
#: `fit`'s inside bounds (x_prep/stats_fit_bounds.mojo FB_*)
comptime SN_BOUNDED = SN_KDE + KD_N
#: sobol_indices' of a function, and its result's bootstrap (x_prep/stats_sensitivity.mojo SI_*; lane w816)
comptime SN_SENSITIVITY = SN_BOUNDED + FB_N
#: logrank's of right-censored times (x_prep/stats_logrank.mojo LR_*; lane w816)
comptime SN_LOGRANK = SN_SENSITIVITY + SI_N
#: the discrete distributions of vectors under arrays of parameters (x_prep/stats_vectors_many.mojo VM_*; lane w816)
comptime SN_VECTORS = SN_LOGRANK + LR_N
#: the statistics of masked arrays (x_prep/stats_masked.mojo MA_*; lane w1241), then Maritz and Jarrett's sums, and the quantiles
#: given by two plotting positions
comptime SN_MASKED = SN_VECTORS + VM_N
comptime SN_JARRETT = SN_MASKED + MA_N
comptime SN_GIVEN = SN_JARRETT + 1
#: the finishes of the tests whose tails were the host's (x_prep/stats_finish.mojo FI_*; lane w1280), the last: FI_BASE of
#: core/prep_stage_words.mojo
comptime SN_FINISH = SN_GIVEN + 1
comptime SN_N = 32 + SNN_N + SNR_N + SNT_N + SNA_N + GC_N + KD_N + FB_N + SI_N + LR_N + VM_N + MA_N + FI_N

#: the methods of `quantile` and `estimated_cdf` (Hyndman and Fan's nine in their own order), then `quantile`'s others
comptime SNQ_INVERTED = 0
comptime SNQ_AVERAGED = 1
comptime SNQ_CLOSEST = 2
comptime SNQ_INTERPOLATED = 3
comptime SNQ_HAZEN = 4
comptime SNQ_WEIBULL = 5
comptime SNQ_LINEAR = 6
comptime SNQ_MEDIAN = 7
comptime SNQ_NORMAL = 8
comptime SNQ_DAVIS = 9
comptime SNQ_OUTWARD = 10
comptime SNQ_INWARD = 11
comptime SNQ_NEAREST = 12

#: null values a counting unit reads (a launch-cost size)
comptime SN_CHUNK = 1024
#: 100 eps of binary64: SciPy's relative tolerance for equal values of a statistic
comptime _GAMMA = bitcast[DType.uint64](Float64(2.220446049250313e-14))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _SETTLED = bitcast[DType.uint64](Float64(1.0e-13))
comptime _PI_ROOT3 = bitcast[DType.uint64](Float64(1.8137993642342178))  # pi / sqrt 3: the logistic law's deviation
comptime _THIRD =bitcast[DType.uint64](Float64(0.3333333333333333))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _THREE_EIGHTHS = bitcast[DType.uint64](Float64(0.375))


# ---------------------------------------------------------------- sorting with an index, ranks


def sn_merge_unit(t: Int, f: FP, q: IP):
    """q = [KEYS, PLACES, n, width, KEYS2, PLACES2]; t = c n + i. SY_MERGE's level (x_prep/stats_transforms.mojo THE SORT: stable, one
    answer), each key's int word carried along: at the first level (PLACES = -1) its own place i."""
    var n = p(q, 2)
    var width = p(q, 3)
    var c = t // n
    var i = t - c * n
    var run = i // width
    var left = (run & 1) == 0
    var first = (run + 1) * width if left else (run - 1) * width  # the sibling run's first place
    var base = run * width if left else first
    var line = p(q, 0) + 2 * c * n
    var u = _get_d(f, line + 2 * i)
    var lo = min(first, n)
    var hi = min(first + width, n)
    var start = lo
    while lo < hi:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        var v = _get_d(f, line + 2 * mid)
        # of equal keys the left run's come first
        if (v < u) if left else (v <= u):
            lo = mid + 1
        else:
            hi = mid
    var place = c * n + base + (i - run * width) + (lo - start)
    _put_raw(f, p(q, 4) + 2 * place, u)
    sti(f, p(q, 5) + place, i if p(q, 1) == -1 else ldi(f, p(q, 1) + t))


@always_inline
def _counted(f: FP, valid: Int, c: Int, n: Int) -> Int:
    """How many of line c's n values count, the first ones: SN_VALID's word (all, where the line's answer is NaN), or all (-1)."""
    if valid == -1:
        return n
    var kept = ldi(f, valid + 2 * c)
    return n if kept < 0 else kept


def sn_rank_unit(t: Int, f: FP, q: IP):
    """q = [X, SORTED, n, VALID, DST]; t = c n + i. The average rank of a value among its line's sorted ones that count; NaN for a NaN and on
    a line whose answer is NaN."""
    var n = p(q, 2)
    var c = t // n
    var x = _get_d(f, p(q, 0) + 2 * t)
    var r = D64_NAN
    var kept = ldi(f, p(q, 3) + 2 * c)
    if kept > 0 and not disnan(x):
        var line = p(q, 1) + 2 * c * n
        r = dmul(D64_HALF, dfrom_int(_place_of(f, line, kept, x, False) + _place_of(f, line, kept, x, True) + 1))
    _put_d(f, p(q, 4) + 2 * t, r)


def sn_mask_unit(t: Int, f: FP, q: IP):
    """q = [X, Y, DX, DY]; t = pair: a pair with a NaN is NaN twice."""
    var x = _get_d(f, p(q, 0) + 2 * t)
    var y = _get_d(f, p(q, 1) + 2 * t)
    var bad = disnan(x) or disnan(y)
    _put_d(f, p(q, 2) + 2 * t, D64_NAN if bad else x)
    _put_d(f, p(q, 3) + 2 * t, D64_NAN if bad else y)


def sn_place_unit(t: Int, f: FP, q: IP):
    """q = [SRC, m, DST, n, at]; t = c m + i: value i of SRC's line c to place at + i of DST's line of n."""
    var c = t // p(q, 1)
    _put_raw(f, p(q, 2) + 2 * (c * p(q, 3) + p(q, 4) + t - c * p(q, 1)), _get_d(f, p(q, 0) + 2 * t))


def sn_split_unit(t: Int, f: FP, q: IP):
    """q = [POOL, n, LINES, TAB, IDX]; t = c n + j. The observed split of line c's sorted pool. LINES holds the samples one after the other,
    each sorted, TAB each one's place there and its size: the pooled place of LINES' value j (among equal values the earlier
    samples' first), so each group's places ascend."""
    var n = p(q, 1)
    var c = t // n
    var j = t - c * n
    var line = p(q, 2) + 2 * c * n
    var v = _get_d(f, line + 2 * j)
    var place = _place_of(f, p(q, 0) + 2 * c * n, n, v, False)
    var i = 0
    while j >= ldi(f, p(q, 3) + 2 * i) + ldi(f, p(q, 3) + 2 * i + 1):  # small-loop(the samples before this one)
        var before = line + 2 * ldi(f, p(q, 3) + 2 * i)
        var size = ldi(f, p(q, 3) + 2 * i + 1)
        place += _place_of(f, before, size, v, True) - _place_of(f, before, size, v, False)
        i += 1
    var mine = ldi(f, p(q, 3) + 2 * i)
    place += j - mine - _place_of(f, line + 2 * mine, ldi(f, p(q, 3) + 2 * i + 1), v, False)
    sti(f, p(q, 4) + t, place)


# ---------------------------------------------------------------- the arrangements


def sn_arrange_unit(t: Int, f: FP, q: IP):
    """q = [KEY, n, n1, first, EXACT, IDX, k, TAB]; t = row: replicate first + t (the module note). n1 > 0: a split, the first group's n1
    places then the others'; n1 = 0: a whole permutation, the r-th in lexicographic order (EXACT) or Fisher and Yates' shuffle;
    n1 = -1: the k samples of TAB (each one's place and size), the r-th way to share the places out among them (EXACT: r's digits
    are each sample's subset of the places left), or the shuffle."""
    var n = p(q, 1)
    var n1 = p(q, 2)
    var r = p(q, 3) + t
    var row = p(q, 5) + t * n
    var key = _get_d(f, p(q, 0))
    if n1 > 0:
        var pick = _Pick(1 if p(q, 4) != 0 else 0, key, r, 0, n, n1)
        var one = 0
        var two = n1
        for j in range(n):  # the pooled places
            if pick.take():
                sti(f, row + one, j)
                one += 1
            else:
                sti(f, row + two, j)
                two += 1
        return
    for j in range(n):  # the places
        sti(f, row + j, j)
    if p(q, 4) == 0:
        for j in range(n - 1, 0, -1):  # the shuffle
            var k = Int(draw_row_index(key, r, j, Int32(j + 1)))
            var held = ldi(f, row + j)
            sti(f, row + j, ldi(f, row + k))
            sti(f, row + k, held)
        return
    if r == 0:
        return  # the first one leaves every place where it is (the observed value's row, at any n)
    if n1 < 0:
        var digits = r
        for s in range(p(q, 6) - 1):  # small-loop(the samples but the last, which takes the rest)
            var at = ldi(f, p(q, 7) + 2 * s)
            var size = ldi(f, p(q, 7) + 2 * s + 1)
            var ways = st_binom(n - at - size, size)
            var pick = _Pick(1, key, digits % ways, 0, n - at, size)
            digits = digits // ways
            var got = at
            for j in range(at, n):  # the places left, in order: the sample's move before the others
                if pick.take():
                    var held = ldi(f, row + j)
                    for m in range(j, got, -1):  # the places passed over
                        sti(f, row + m, ldi(f, row + m - 1))
                    sti(f, row + got, held)
                    got += 1
        return
    var share = 1
    for j in range(2, n):  # small-loop((n - 1)!, n at most twelve: n! <= n_resamples)
        share *= j
    var rest = r
    for j in range(n - 1):  # small-loop(the places in order)
        var k = j + rest // share
        rest = rest % share
        var held = ldi(f, row + k)
        for m in range(k, j, -1):  # small-loop(the places passed over move up by one)
            sti(f, row + m, ldi(f, row + m - 1))
        sti(f, row + j, held)
        if n - 1 - j > 0:
            share = share // (n - 1 - j)


# ---------------------------------------------------------------- sums


def sn_sum_unit(t: Int, f: FP, q: IP):
    """q = [X, n, nb, REC, Y, MX, MY, VALID]; t = c nb + b. Over block b of line c's values that count the sum of x (Y = -1), or of
    (x - MX[c]) (y - MY[c]); MX = -1: of x y."""
    var n = p(q, 1)
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var x = p(q, 0) + 2 * c * n
    var last = min(_counted(f, p(q, 7), c, n), (b + 1) * SU_BLOCK)
    var s = D64_ZERO
    if p(q, 4) == -1:
        for i in range(b * SU_BLOCK, last):  # one block's values
            s = dadd(s, _get_d(f, x + 2 * i))
    else:
        var y = p(q, 4) + 2 * c * n
        var mx = D64_ZERO if p(q, 5) == -1 else _get_d(f, p(q, 5) + 2 * c)
        var my = D64_ZERO if p(q, 5) == -1 else _get_d(f, p(q, 6) + 2 * c)
        for i in range(b * SU_BLOCK, last):  # one block's values
            s = dadd(s, dmul(dsub(_get_d(f, x + 2 * i), mx), dsub(_get_d(f, y + 2 * i), my)))
    _put_d(f, p(q, 3) + 2 * t, s)


def sn_fold_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, DST, n, VALID]; t = line. Its blocks' sums, over how many of its n values count (n = 0: the sum; n = -1: the
    sum's root)."""
    var s = D64_ZERO
    for b in range(p(q, 1)):  # the line's blocks
        s = dadd(s, _get_d(f, p(q, 0) + 2 * (t * p(q, 1) + b)))
    if p(q, 3) > 0:
        s = ddiv(s, dfrom_int(_counted(f, p(q, 4), t, p(q, 3))))
    elif p(q, 3) < 0:
        s = dsqrt(s)
    _put_d(f, p(q, 2) + 2 * t, s)


def sn_centre_unit(t: Int, f: FP, q: IP):
    """q = [X, n, MEAN, LENGTH, DST]; t = c n + i. (x - mean) / the root of the sum of their squares: NaN on a constant line."""
    var c = t // p(q, 1)
    var length = _get_d(f, p(q, 3) + 2 * c)
    var u = D64_NAN
    if dgt(length, D64_ZERO):
        u = ddiv(dsub(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 2) + 2 * c)), length)
    _put_d(f, p(q, 4) + 2 * t, u)


@always_inline
def _held(r: D64) -> D64:
    """A correlation held to [-1, 1]; a NaN stays."""
    if dgt(r, D64_ONE):
        return D64_ONE
    return dneg(D64_ONE) if dlt(r, dneg(D64_ONE)) else r


def sn_corr_p_unit(t: Int, f: FP, q: IP):
    """q = [R, n, ALT, STAT, PV, VALID]; t = line. The correlation held to [-1, 1] and its p-value under the normal null
    (x_prep/stats_measures.mojo `_pearson_p`)."""
    var r = _held(_get_d(f, p(q, 0) + 2 * t))
    _put_d(f, p(q, 3) + 2 * t, r)
    _put_d(f, p(q, 4) + 2 * t, _pearson_p(r, _counted(f, p(q, 5), t, p(q, 1)), p(q, 2)))


# ---------------------------------------------------------------- the statistics under an arrangement


@always_inline
def _bws_places(f: FP, table: Int, n: Int, m: Int):
    """What Baumgartner, Weiss and Schindler's sum reads of a group's place i, whatever the arrangement: two binary64 words at `table`
    + 4 i, the rank expected there and the variance its square is over; n the group's size, m the other group's
    size."""
    var nn = dfrom_int(n)
    var step = ddiv(dfrom_int(m + n), nn)
    var past = dfrom_int(n + 1)
    var wide = ddiv(dmul(dfrom_int(m), dfrom_int(m + n)), nn)
    for i in range(n):  # the group's places
        var place = dfrom_int(i + 1)
        var share = ddiv(place, past)
        _put_d(f, table + 4 * i, dmul(step, place))
        _put_d(f, table + 4 * i + 2, dmul(dmul(share, dsub(D64_ONE, share)), wide))


@always_inline
def _bws_half(f: FP, w: Int, row: Int, n: Int, table: Int, signed: Bool) -> D64:
    """Baumgartner, Weiss and Schindler's sum over one group: its n places at `row`, ascending; the ranks at W; TABLE `_bws_places`'."""
    var s = D64_ZERO
    for i in range(n):  # the group's values
        var e = dsub(_get_d(f, w + 2 * ldi(f, row + i)), _get_d(f, table + 4 * i))
        var square = dmul(e, dabs(e)) if signed else dmul(e, e)
        s = dadd(s, ddiv(square, _get_d(f, table + 4 * i + 2)))
    return ddiv(s, dfrom_int(n))


def _null_stat[CODE: Int](t: Int, f: FP, q: IP):
    """q = [A, B, n, n1, IDX, R, DST, WORK, k, TAB, PAR, OWN]; t = c R + r: the statistic of line c under arrangement r (IDX's row r; with
    OWN each line has one arrangement of its own, row c).
      SNN_PEARSON      the sum of A times B rearranged, both centred and of length one (SN_CENTRE); PAR: SN_VALID's words, or -1
      SNN_BWS, _SIGNED the ranks A of the sorted pool, n1 the first group's size; the halves' mean, or half their difference; B:
                       `_bws_places`' words of both groups, 4 n of them, which a stage of one unit with OWN 2 writes before the
                       statistics are formed
      SNN_CHI2         the observations' rows A and columns B (int words), k rows and TAB columns, the expected counts at PAR; WORK:
                       k TAB int words a unit
      SNN_XI, ..       A the pairs in the order of x, two int words each: how many y are at most its own, and how many at least
                       (x_prep/stats_ranks.mojo SR_XI_PLACE); PAR + 2 c + 1: how many pairs count (the first ones). The arithmetic
                       is that file's sr_xi_fin_unit's
      SNN_SUM          the sum of A over the first group
      SNN_AK + variant A the sorted pool, k samples with their places and sizes in TAB; WORK: n + k int words a unit"""
    var n = p(q, 2)
    comptime if CODE == SNN_BWS or CODE == SNN_BWS_SIGNED:
        if p(q, 11) == 2:
            _bws_places(f, p(q, 1), p(q, 3), n - p(q, 3))
            _bws_places(f, p(q, 1) + 4 * p(q, 3), n - p(q, 3), p(q, 3))
            return
    var reps = p(q, 5)
    var c = t // reps
    var r = t - c * reps
    var row = p(q, 4) + (c if p(q, 11) != 0 else r) * n
    var value: D64
    comptime if CODE == SNN_PEARSON:
        var a = p(q, 0) + 2 * c * n
        var b = p(q, 1) + 2 * c * n
        var m = _counted(f, p(q, 10), c, n)
        var s = D64_ZERO
        var k = 0
        for i in range(n):  # the pairs; a uniform order of n places leaves the first m of them in a uniform order
            var at = ldi(f, row + i)
            if at < m:
                s = dadd(s, dmul(_get_d(f, a + 2 * k), _get_d(f, b + 2 * at)))
                k += 1
        value = _held(s)
    elif CODE == SNN_BWS or CODE == SNN_BWS_SIGNED:
        var w = p(q, 0) + 2 * c * n
        var n1 = p(q, 3)
        var one = _bws_half(f, w, row, n1, p(q, 1), CODE == SNN_BWS_SIGNED)
        var two = _bws_half(f, w, row + n1, n - n1, p(q, 1) + 4 * n1, CODE == SNN_BWS_SIGNED)
        value = dmul(D64_HALF, dadd(one, two) if CODE == SNN_BWS else dsub(one, two))
    elif CODE == SNN_CHI2:
        var cols = p(q, 9)
        var cells = p(q, 8) * cols
        var table = p(q, 7) + t * cells
        for i in range(cells):  # small-loop(the table's cells)
            sti(f, table + i, 0)
        for i in range(n):  # the observations
            var at = table + ldi(f, p(q, 0) + i) * cols + ldi(f, p(q, 1) + ldi(f, row + i))
            sti(f, at, ldi(f, at) + 1)
        value = D64_ZERO
        for i in range(cells):  # small-loop(the table's cells)
            var expected = _get_d(f, p(q, 10) + 2 * i)
            var e = dsub(dfrom_int(ldi(f, table + i)), expected)
            value = dadd(value, ddiv(dmul(e, e), expected))
    elif CODE == SNN_XI or CODE == SNN_XI_CONTINUOUS:
        var a = p(q, 0) + 2 * c * n
        var m = ldi(f, p(q, 10) + 2 * c + 1)
        var before = -1
        var steps = 0
        var within = 0
        for i in range(n):  # the pairs in x's order; a uniform order of n places leaves the first m of them in a uniform order
            var at = ldi(f, row + i)
            if at >= m:
                continue
            var here = ldi(f, a + 2 * at)
            var l = ldi(f, a + 2 * at + 1)
            within += l * (m - l)
            if before >= 0:
                steps += abs(here - before)
            before = here
        var mm = dfrom_int(m)
        comptime if CODE == SNN_XI_CONTINUOUS:
            value = dsub(D64_ONE, ddiv(dfrom_int(3 * steps), dsub(dmul(mm, mm), D64_ONE)))
        else:
            value = dsub(D64_ONE, ddiv(dmul(mm, dfrom_int(steps)), dmul(D64_TWO, dfrom_int(within))))
    elif CODE == SNN_SUM:
        var a = p(q, 0) + 2 * c * n
        value = D64_ZERO
        for i in range(p(q, 3)):  # the first group
            value = dadd(value, _get_d(f, a + 2 * ldi(f, row + i)))
    else:
        comptime VARIANT = CODE - SNN_AK
        var k = p(q, 8)
        var owner = p(q, 7) + t * (n + k)
        var seen = owner + n
        for i in range(k):  # small-loop(the samples)
            sti(f, seen + i, 0)
            var at = ldi(f, p(q, 9) + 2 * i)
            for j in range(at, at + ldi(f, p(q, 9) + 2 * i + 1)):  # the sample's places
                sti(f, owner + ldi(f, row + j), i)
        var nn = dfrom_int(n)
        value = D64_ZERO
        var j = 0
        while j < n:  # the pool's groups of equal values
            var end = j + 1
            comptime if VARIANT != AK_CONTINUOUS:
                var v = _get_d(f, p(q, 0) + 2 * j)
                while end < n and deq(_get_d(f, p(q, 0) + 2 * end), v):
                    end += 1
            for i in range(j, end):  # the group's values: first how many of each sample
                var mine = seen + ldi(f, owner + i)
                sti(f, mine, ldi(f, mine) + 1)
            for i in range(k):  # small-loop(the samples)
                var upto = ldi(f, seen + i)
                var here = 0
                comptime if VARIANT == AK_MIDRANK:
                    for m in range(j, end):  # the group again: this sample's
                        here += 1 if ldi(f, owner + m) == i else 0
                var size = dfrom_int(ldi(f, p(q, 9) + 2 * i + 1))
                value = dadd(value, ddiv(ak_term[VARIANT](nn, size, j, end, upto, upto - here), size))
            j = end
        comptime if VARIANT == AK_CONTINUOUS:
            value = ddiv(value, nn)
        elif VARIANT == AK_MIDRANK:
            value = ddiv(dmul(value, dsub(nn, D64_ONE)), nn)
    _put_d(f, p(q, 6) + 2 * t, value)


def sn_cells_unit(t: Int, f: FP, q: IP):
    """q = [UPTO, cells, cols, ROWS, COLS]; t = observation of a table of counts, cell by cell: its row and column (UPTO: the counts up to and
    with each cell, int words)."""
    var lo = 0
    var hi = p(q, 1) - 1
    while lo < hi:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        if ldi(f, p(q, 0) + mid) > t:
            hi = mid
        else:
            lo = mid + 1
    var row = lo // p(q, 2)
    sti(f, p(q, 3) + t, row)
    sti(f, p(q, 4) + t, lo - row * p(q, 2))


# ---------------------------------------------------------------- the p-value


def sn_count_unit(t: Int, f: FP, q: IP):
    """q = [NULL, R, OBS, nb, REC, BY]; t = c nb + b. Of SN_CHUNK null values of line c how many are at most, and at least, the observed one,
    each within SciPy's tolerance. The null is NULL's R values a line, or (BY = 1) one null shared by every line."""
    var reps = p(q, 1)
    var nb = p(q, 3)
    var c = t // nb
    var b = t - c * nb
    var obs = _get_d(f, p(q, 2) + 2 * c)
    var gamma = dabs(dmul(_GAMMA, obs))
    var high = dadd(obs, gamma)
    var low = dsub(obs, gamma)
    var line = p(q, 0) + (0 if p(q, 5) != 0 else 2 * c * reps)
    var less = 0
    var more = 0
    for i in range(b * SN_CHUNK, min(reps, (b + 1) * SN_CHUNK)):  # the unit's null values
        var v = _get_d(f, line + 2 * i)
        if dle(v, high):
            less += 1
        if dge(v, low):
            more += 1
    sti(f, p(q, 4) + 2 * t, less)
    sti(f, p(q, 4) + 2 * t + 1, more)


def sn_pvalue_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, R, adj, ALT, OBS, PV]; t = line. (count + adj) / (R + adj) of the side ALT asks for (0 two-sided: twice the smaller, at
    most 1; 1 less; 2 greater); NaN where the statistic is."""
    var less = 0
    var more = 0
    for b in range(p(q, 1)):  # the line's counting units
        less += ldi(f, p(q, 0) + 2 * (t * p(q, 1) + b))
        more += ldi(f, p(q, 0) + 2 * (t * p(q, 1) + b) + 1)
    var alt = p(q, 4)
    var count = min(less, more) if alt == 0 else (less if alt == 1 else more)
    var pv = ddiv(dfrom_int(count + p(q, 3)), dfrom_int(p(q, 2) + p(q, 3)))
    if alt == 0:
        pv = dmin(D64_ONE, dmul(D64_TWO, pv))
    _put_d(f, p(q, 6) + 2 * t, D64_NAN if disnan(_get_d(f, p(q, 5) + 2 * t)) else pv)


# ---------------------------------------------------------------- the drawn samples


def sn_uniform_unit(t: Int, f: FP, q: IP):
    """q = [SEED, stream, DST, first, n]; t = draw, the (first n + t)-th of the seed's `stream` (x_prep/stats_vectors.mojo `sh_uniform`)."""
    _put_d(f, p(q, 2) + 2 * t, sh_uniform(_get_d(f, p(q, 0)), p(q, 1), p(q, 3) * p(q, 4) + t))


# ---------------------------------------------------------------- normal_inverse_gamma, random_table


def sn_nig_unit(t: Int, f: FP, q: IP):
    """q = [WHICH, MU, LMBDA, A, B, X, S2, DST, DST2]; t = element of the broadcast parameters. The normal inverse gamma law: 0 its density at
    (X, S2), 1 that's logarithm, 2 its mean, 3 its variance (of x at DST, of s2 at DST2), 4 a draw, X and S2 its two uniforms."""
    var which = p(q, 0)
    var mu = _get_d(f, p(q, 1) + 2 * t)
    var l = _get_d(f, p(q, 2) + 2 * t)
    var a = _get_d(f, p(q, 3) + 2 * t)
    var b = _get_d(f, p(q, 4) + 2 * t)
    var sound = dgt(l, D64_ZERO) and dgt(a, D64_ZERO) and dgt(b, D64_ZERO)
    var one = D64_NAN
    var two = D64_NAN
    if which <= 1:
        var x = _get_d(f, p(q, 5) + 2 * t)
        var s2 = _get_d(f, p(q, 6) + 2 * t)
        if sound and not disnan(x) and not disnan(s2) and not disnan(mu):
            one = dneg(D64_INF)
            if dgt(s2, D64_ZERO):
                var away = dsub(x, mu)
                var top = dadd(dmul(D64_TWO, b), dmul(l, dmul(away, away)))
                one = dsub(dmul(D64_HALF, dlog(ddiv(l, dmul(_TWO_PI, s2)))), sd_gammaln(a))
                one = dadd(one, dsub(dmul(a, dlog(b)), dmul(dadd(a, D64_ONE), dlog(s2))))
                one = dsub(one, ddiv(top, dmul(D64_TWO, s2)))
            if which == 0:
                one = dexp(one)
        _put_d(f, p(q, 7) + 2 * t, one)
        return
    var past = dsub(a, D64_ONE)
    if which == 2:
        if sound and dgt(past, D64_ZERO):
            one = mu
            two = ddiv(b, past)
    elif which == 3:
        if sound and dgt(past, D64_ZERO):
            one = ddiv(b, dmul(past, l))
            if dgt(a, D64_TWO):
                var mean = ddiv(b, past)
                two = ddiv(dmul(mean, mean), dsub(a, D64_TWO))
    elif sound:
        two = ddiv(b, d_gammaincinv(a, _get_d(f, p(q, 6) + 2 * t)))
        one = dadd(mu, dmul(dsqrt(ddiv(two, l)), sd_ndtri(_get_d(f, p(q, 5) + 2 * t))))
    _put_d(f, p(q, 7) + 2 * t, one)
    _put_d(f, p(q, 8) + 2 * t, two)


def sn_table_const_unit(t: Int, f: FP, q: IP):
    """q = [ROW, r, COL, c, DST]; t = 0: the sum of log m! over the margins less log n!, n their total."""
    var s = D64_ZERO
    var total = D64_ZERO
    for i in range(p(q, 1)):  # small-loop(the rows)
        var m = _get_d(f, p(q, 0) + 2 * i)
        total = dadd(total, m)
        s = dadd(s, sd_gammaln(dadd(m, D64_ONE)))
    for j in range(p(q, 3)):  # small-loop(the columns)
        s = dadd(s, sd_gammaln(dadd(_get_d(f, p(q, 2) + 2 * j), D64_ONE)))
    _put_d(f, p(q, 4), dsub(s, sd_gammaln(dadd(total, D64_ONE))))


def sn_table_mass_unit(t: Int, f: FP, q: IP):
    """q = [X, ROW, COL, r, c, CONST, LOG, DST, FLAG]; t = table: the probability (or its logarithm) of a table under fixed margins; 0 for one
    of other margins. FLAG (a float32 word a table): 1 where a cell is no whole number, 2 where one is negative."""
    var r = p(q, 3)
    var c = p(q, 4)
    var at = p(q, 0) + 2 * t * r * c
    var s = _get_d(f, p(q, 5))
    var same = True
    var flag = Float32(0)
    for i in range(r):  # small-loop(the rows)
        var sum_ = D64_ZERO
        for j in range(c):  # small-loop(the columns)
            var v = _get_d(f, at + 2 * (i * c + j))
            if not deq(dfloor(v), v):
                flag = Float32(1)
            elif dlt(v, D64_ZERO) and flag == Float32(0):
                flag = Float32(2)
            sum_ = dadd(sum_, v)
            s = dsub(s, sd_gammaln(dadd(v, D64_ONE)))
        same = same and deq(sum_, _get_d(f, p(q, 1) + 2 * i))
    for j in range(c):  # small-loop(the columns)
        var sum_ = D64_ZERO
        for i in range(r):  # small-loop(the rows)
            sum_ = dadd(sum_, _get_d(f, at + 2 * (i * c + j)))
        same = same and deq(sum_, _get_d(f, p(q, 2) + 2 * j))
    if not same:
        s = dneg(D64_INF)
    st(f, p(q, 8) + t, flag)
    _put_d(f, p(q, 7) + 2 * t, s if p(q, 6) != 0 else dexp(s))


def sn_table_mean_unit(t: Int, f: FP, q: IP):
    """q = [ROW, COL, c, TOTAL, DST]; t = cell: its row's count times its column's over the total."""
    var i = t // p(q, 2)
    _put_d(f, p(q, 4) + 2 * t, ddiv(dmul(_get_d(f, p(q, 0) + 2 * i), _get_d(f, p(q, 1) + 2 * (t - i * p(q, 2)))), _get_d(f, p(q, 3))))


def sn_margin_unit(t: Int, f: FP, q: IP):
    """q = [UPTO, k, DST]; t = observation: the group it is of, UPTO the k groups' running counts (int words)."""
    var lo = 0
    var hi = p(q, 1) - 1
    while lo < hi:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        if ldi(f, p(q, 0) + mid) > t:
            hi = mid
        else:
            lo = mid + 1
    sti(f, p(q, 2) + t, lo)


@always_inline
def _table_by_cells(t: Int, f: FP, q: IP):
    """q = [-1, ROW, COL, FIRST, r, c, SEED, DST]; t = table FIRST + t of the seed's: cell after cell, each the quantile at one uniform of its
    law given those before it, hypergeometric of the row's and the columns' counts left (Patefield 1981, AS 159). The last row holds the
    columns' counts left, and what is left in the end is it."""
    var r = p(q, 4)
    var c = p(q, 5)
    var table = p(q, 7) + 2 * t * r * c
    var last = table + 2 * (r - 1) * c
    var pool = D64_ZERO
    for j in range(c):  # small-loop(the columns)
        var v = _get_d(f, p(q, 2) + 2 * j)
        _put_d(f, last + 2 * j, v)
        pool = dadd(pool, v)
    var seed = _get_d(f, p(q, 6))
    for i in range(r - 1):  # small-loop(the rows)
        var left = _get_d(f, p(q, 1) + 2 * i)
        var over = pool  # the observations of the rows from i on, in the columns from j on
        pool = dsub(pool, left)
        for j in range(c):  # small-loop(the columns)
            var a = _get_d(f, last + 2 * j)
            var x = left
            if deq(left, D64_ZERO) or deq(a, D64_ZERO):
                x = D64_ZERO
            elif deq(left, over):
                x = a
            elif not deq(a, over):
                x = disc_quantile[DISC_HYPERGEOM](sh_uniform(seed, p(q, 3) + t, i * c + j), over, a, left)
            _put_d(f, table + 2 * (i * c + j), x)
            _put_d(f, last + 2 * j, dsub(a, x))
            left = dsub(left, x)
            over = dsub(over, a)


def sn_table_draw_unit(t: Int, f: FP, q: IP):
    """q = [IDX, ROWS, COLS, n, r, c, WORK, DST]; t = table: the counts of the n observations' rows and rearranged columns (IDX's row t), the
    shuffle of Boyett (1979). WORK: r c int words a table. IDX -1: `_table_by_cells`."""
    if p(q, 0) == -1:
        _table_by_cells(t, f, q)
        return
    var n = p(q, 3)
    var c = p(q, 5)
    var cells = p(q, 4) * c
    var table = p(q, 6) + t * cells
    for i in range(cells):  # small-loop(the table's cells)
        sti(f, table + i, 0)
    for i in range(n):  # the observations
        var at = table + ldi(f, p(q, 1) + i) * c + ldi(f, p(q, 2) + ldi(f, p(q, 0) + t * n + i))
        sti(f, at, ldi(f, at) + 1)
    for i in range(cells):  # small-loop(the table's cells)
        _put_d(f, p(q, 7) + 2 * (t * cells + i), dfrom_int(ldi(f, table + i)))


@always_inline
def _row_mean(f: FP, at: Int, n: Int) -> D64:
    var s = D64_ZERO
    for i in range(n):  # the line's values
        s = dadd(s, _get_d(f, at + 2 * i))
    return ddiv(s, dfrom_int(n))


@always_inline
def _row_spread(f: FP, at: Int, n: Int, mean: D64) -> D64:
    """The sum of the squares about the mean."""
    var s = D64_ZERO
    for i in range(n):  # the line's values
        var e = dsub(_get_d(f, at + 2 * i), mean)
        s = dadd(s, dmul(e, e))
    return s


@always_inline
def _row_pearson(f: FP, x: Int, y: Int, n: Int) -> D64:
    var mx = _row_mean(f, x, n)
    var my = _row_mean(f, y, n)
    var s = D64_ZERO
    for i in range(n):  # the pairs
        s = dadd(s, dmul(dsub(_get_d(f, x + 2 * i), mx), dsub(_get_d(f, y + 2 * i), my)))
    return _held(ddiv(s, dmul(dsqrt(_row_spread(f, x, n, mx)), dsqrt(_row_spread(f, y, n, my)))))


def _row_stat[CODE: Int](t: Int, f: FP, q: IP):
    """q = [X, n, Y, m, DST]; t = line: a named statistic of its n values, or of them and the m values of Y's line. var, std, skew and
    kurtosis are scipy.stats' with the divisor n (the kurtosis Fisher's)."""
    var x = p(q, 0) + 2 * t * p(q, 1)
    var n = p(q, 1)
    var value: D64
    comptime if CODE == SNR_MIN or CODE == SNR_MAX:
        value = _get_d(f, x)
        for i in range(1, n):  # the line's values
            var v = _get_d(f, x + 2 * i)
            if disnan(v):
                value = v
                break
            value = dmin(value, v) if CODE == SNR_MIN else dmax(value, v)
    elif CODE == SNR_PEARSON:
        value = _row_pearson(f, x, p(q, 2) + 2 * t * n, n)
    else:
        var mean = _row_mean(f, x, n)
        comptime if CODE == SNR_MEAN:
            value = mean
        elif CODE == SNR_DIFF_MEANS:
            value = dsub(mean, _row_mean(f, p(q, 2) + 2 * t * p(q, 3), p(q, 3)))
        else:
            var nn = dfrom_int(n)
            var m2 = ddiv(_row_spread(f, x, n, mean), nn)
            comptime if CODE == SNR_VAR:
                value = m2
            elif CODE == SNR_STD:
                value = dsqrt(m2)
            else:
                var s = D64_ZERO
                for i in range(n):  # the line's values
                    var e = dsub(_get_d(f, x + 2 * i), mean)
                    var square = dmul(e, e)
                    s = dadd(s, dmul(square, e if CODE == SNR_SKEW else square))
                var top = ddiv(s, nn)
                comptime if CODE == SNR_SKEW:
                    value = ddiv(top, dmul(m2, dsqrt(m2)))
                else:
                    value = dsub(ddiv(top, dmul(m2, m2)), dfrom_int(3))
    _put_d(f, p(q, 4) + 2 * t, value)


@always_inline
def _t_pvalue(stat: D64, df: D64, alt: Int) -> D64:
    """Student's p-value of `stat` (0 two-sided, 1 less, 2 greater)."""
    if disnan(stat):
        return D64_NAN
    # (the operand chosen first, Student's law named once: one site in an Apple kernel, lane w953 round 5; one body for every column)
    var at = dneg(dabs(stat)) if alt == 0 else (stat if alt == 1 else dneg(stat))
    var tail = d_stdtr(df, at)
    return dmul(D64_TWO, tail) if alt == 0 else tail


@always_inline
def _kept_mean(f: FP, at: Int, n: Int, cut: Int) -> D64:
    """The mean of a sorted line without `cut` values at each end; NaN where that leaves one value, which has no variance."""
    if cut > 0 and n - 2 * cut < 2:
        return D64_NAN
    return _row_mean(f, at + 2 * cut, n - 2 * cut)


@always_inline
def _kept_spread(f: FP, at: Int, n: Int, cut: Int, mean: D64) -> D64:
    """The sum of the squares about their mean of a sorted line's values, each of the `cut` at an end set to the nearest one kept
    (`mean` is `_kept_mean`'s)."""
    if cut == 0:
        return _row_spread(f, at, n, mean)
    var kept = n - 2 * cut
    var lo = _get_d(f, at + 2 * cut)
    var hi = _get_d(f, at + 2 * (n - cut - 1))
    var centre = ddiv(dadd(dmul(mean, dfrom_int(kept)), dmul(dfrom_int(cut), dadd(lo, hi))), dfrom_int(n))
    var a = dsub(lo, centre)
    var b = dsub(hi, centre)
    return dadd(_row_spread(f, at + 2 * cut, kept, centre), dmul(dfrom_int(cut), dadd(dmul(a, a), dmul(b, b))))


def _row_test[CODE: Int](t: Int, f: FP, q: IP):
    """q = [X, n, Y, m, DST, ALT, POPMEAN, CUT_X, CUT_Y]; t = line: the p-value of a named test of it: ttest_1samp about POPMEAN,
    ttest_ind with one variance or (Welch's) two, of sorted lines without CUT values at each end, ttest_rel, pearsonr."""
    var n = p(q, 1)
    var m = p(q, 3)
    var x = p(q, 0) + 2 * t * n
    var y = p(q, 2) + 2 * t * m
    var pv: D64
    comptime if CODE == SNT_PEARSON:
        pv = _pearson_p(_row_pearson(f, x, y, n), n, p(q, 5))
    elif CODE == SNT_REL:
        var s = D64_ZERO
        for i in range(n):  # the pairs
            s = dadd(s, dsub(_get_d(f, x + 2 * i), _get_d(f, y + 2 * i)))
        var mean = ddiv(s, dfrom_int(n))
        var spread = D64_ZERO
        for i in range(n):  # the pairs
            var e = dsub(dsub(_get_d(f, x + 2 * i), _get_d(f, y + 2 * i)), mean)
            spread = dadd(spread, dmul(e, e))
        var df = dfrom_int(n - 1)
        pv = _t_pvalue(ddiv(mean, dsqrt(ddiv(ddiv(spread, df), dfrom_int(n)))), df, p(q, 5))
    else:
        comptime if CODE == SNT_ONE:
            var mean = _row_mean(f, x, n)
            var one = ddiv(ddiv(_row_spread(f, x, n, mean), dfrom_int(n - 1)), dfrom_int(n))
            pv = _t_pvalue(ddiv(dsub(mean, _get_d(f, p(q, 6))), dsqrt(one)), dfrom_int(n - 1), p(q, 5))
        else:
            # Yuen's test where values are cut (the lines are then sorted): the means and the counts are of the values kept
            var cut = p(q, 7)
            var cut_y = p(q, 8)
            var mean = _kept_mean(f, x, n, cut)
            var near = _kept_spread(f, x, n, cut, mean)
            var other = _kept_mean(f, y, m, cut_y)
            var away = _kept_spread(f, y, m, cut_y, other)
            var gap = dsub(mean, other)
            n -= 2 * cut
            m -= 2 * cut_y
            comptime if CODE == SNT_IND:
                var df = dfrom_int(n + m - 2)
                var pooled = ddiv(dadd(near, away), df)
                var se = dsqrt(dmul(pooled, dadd(ddiv(D64_ONE, dfrom_int(n)), ddiv(D64_ONE, dfrom_int(m)))))
                pv = _t_pvalue(ddiv(gap, se), df, p(q, 5))
            else:
                var one = ddiv(ddiv(near, dfrom_int(n - 1)), dfrom_int(n))
                var two = ddiv(ddiv(away, dfrom_int(m - 1)), dfrom_int(m))
                var both = dadd(one, two)
                var under = dadd(ddiv(dmul(one, one), dfrom_int(n - 1)), ddiv(dmul(two, two), dfrom_int(m - 1)))
                pv = _t_pvalue(ddiv(gap, dsqrt(both)), ddiv(dmul(both, both), under), p(q, 5))
    _put_d(f, p(q, 4) + 2 * t, pv)


@always_inline
def _logistic_line(f: FP, at: Int, n: Int) -> SIMD[DType.uint64, 2]:
    """The logistic law of the largest likelihood for n values: 1 / scale and location / scale, in which the logarithm of the likelihood is
    concave, by Newton's steps from the moments, halved while 1 / scale would leave the positive numbers."""
    var mean = _row_mean(f, at, n)
    var nn = dfrom_int(n)
    var u = ddiv(_PI_ROOT3, dsqrt(ddiv(_row_spread(f, at, n, mean), nn)))
    var v = dmul(u, mean)
    for _ in range(60):  # small-loop(Newton's steps on two numbers)
        var gu = ddiv(nn, u)
        var gv = D64_ZERO
        var huu = ddiv(nn, dmul(u, u))
        var huv = D64_ZERO
        var hvv = D64_ZERO
        for i in range(n):  # the line's values
            var x = _get_d(f, at + 2 * i)
            var share = sd_expit(dsub(dmul(u, x), v))
            var slope = dsub(D64_ONE, dmul(D64_TWO, share))
            var bend = dmul(D64_TWO, dmul(share, dsub(D64_ONE, share)))
            gu = dadd(gu, dmul(x, slope))
            gv = dsub(gv, slope)
            huu = dadd(huu, dmul(bend, dmul(x, x)))
            huv = dsub(huv, dmul(bend, x))
            hvv = dadd(hvv, bend)
        var det = dsub(dmul(huu, hvv), dmul(huv, huv))
        var du = ddiv(dsub(dmul(hvv, gu), dmul(huv, gv)), det)
        var dv_ = ddiv(dsub(dmul(huu, gv), dmul(huv, gu)), det)
        if disnan(du) or disnan(dv_):
            return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
        for _ in range(60):  # small-loop(the halvings of one step)
            if dgt(dadd(u, du), D64_ZERO):
                break
            du = dmul(D64_HALF, du)
            dv_ = dmul(D64_HALF, dv_)
        u = dadd(u, du)
        v = dadd(v, dv_)
        if dle(dabs(du), dmul(_SETTLED, u)) and dle(dabs(dv_), dmul(_SETTLED, dadd(D64_ONE, dabs(v)))):
            break
    return SIMD[DType.uint64, 2](u, v)


@always_inline
def _gumbel_line(f: FP, at: Int, n: Int, side: D64) -> SIMD[DType.uint64, 2]:
    """The scale and location of the largest likelihood of a Gumbel law of maxima for the n values side x (side -1: of minima for x): the
    scale b solves b = mean - sum x e^(-x / b) / sum e^(-x / b), whose two sides cross once."""
    var mean = dmul(side, _row_mean(f, at, n))
    var width = dsqrt(ddiv(_row_spread(f, at, n, dmul(side, mean)), dfrom_int(n)))
    var least = dmul(side, _get_d(f, at + (0 if dgt(side, D64_ZERO) else 2 * (n - 1))))
    var lo = D64_ZERO
    var hi = dsub(mean, least)  # (every weighted mean is at least the least value)
    if not dgt(width, D64_ZERO):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var total = D64_ZERO
    for _ in range(54):  # small-loop(the bisection of one number)
        var b = dmul(D64_HALF, dadd(lo, hi))
        total = D64_ZERO
        var first = D64_ZERO
        for i in range(n):  # the line's values, from the least one: no term above 1
            var away = dsub(dmul(side, _get_d(f, at + 2 * i)), least)
            var w = dexp(dneg(ddiv(away, b)))
            total = dadd(total, w)
            first = dadd(first, dmul(w, away))
        if dgt(dadd(b, ddiv(first, total)), dsub(mean, least)):
            hi = b
        else:
            lo = b
    var b = dmul(D64_HALF, dadd(lo, hi))
    return SIMD[DType.uint64, 2](b, dsub(least, dmul(b, dlog(ddiv(total, dfrom_int(n))))))


def _row_ad[FAMILY: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, DST]; t = line: Anderson and Darling's statistic of the line's n sorted values from the law of a family (SNA_) fitted to
    them: its mean and deviation (divisor n - 1), its mean alone (the exponential law from 0), or the largest likelihood."""
    var n = p(q, 1)
    var at = p(q, 0) + 2 * t * n
    var slope: D64
    var shift: D64
    comptime if FAMILY == SNA_NORM:
        shift = _row_mean(f, at, n)
        slope = ddiv(D64_ONE, dsqrt(ddiv(_row_spread(f, at, n, shift), dfrom_int(n - 1))))
        shift = dmul(shift, slope)
    elif FAMILY == SNA_EXPON:
        shift = D64_ZERO
        slope = ddiv(D64_ONE, _row_mean(f, at, n))
    elif FAMILY == SNA_LOGISTIC:
        var fit = _logistic_line(f, at, n)
        slope = fit[0]
        shift = fit[1]
    else:
        var fit = _gumbel_line(f, at, n, D64_ONE if FAMILY == SNA_GUMBEL_R else dneg(D64_ONE))
        slope = ddiv(D64_ONE, fit[0])
        shift = ddiv(fit[1], fit[0])
    var s = D64_ZERO
    for i in range(n):  # the line's values: value i's lower tail and value n - 1 - i's upper one
        var j = n - 1 - i  # (the Gumbel law of minima is that of maxima for -x, whose sorted values run backwards)
        var low: D64
        var high: D64
        comptime if FAMILY == SNA_GUMBEL_L or FAMILY == SNA_GUMBEL_R:
            var a = dsub(dmul(slope, _get_d(f, at + 2 * i) if FAMILY == SNA_GUMBEL_R else dneg(_get_d(f, at + 2 * j))), shift)
            var b = dsub(dmul(slope, _get_d(f, at + 2 * j) if FAMILY == SNA_GUMBEL_R else dneg(_get_d(f, at + 2 * i))), shift)
            low = dneg(dexp(dneg(a)))
            high = sd_log1mexp(dexp(dneg(b)))
        else:
            var a = dsub(dmul(slope, _get_d(f, at + 2 * i)), shift)
            var b = dsub(dmul(slope, _get_d(f, at + 2 * j)), shift)
            comptime if FAMILY == SNA_NORM:
                low = d_log_ndtr(a)
                high = d_log_ndtr(dneg(b))
            elif FAMILY == SNA_EXPON:
                low = sd_log1mexp(a)
                high = dneg(b)
            else:
                low = dneg(sd_softplus(dneg(a)))
                high = dneg(sd_softplus(b))
        s = dadd(s, dmul(dfrom_int(2 * i + 1), dadd(low, high)))
    _put_d(f, p(q, 2) + 2 * t, dsub(dneg(dfrom_int(n)), ddiv(s, dfrom_int(n))))


def sn_below_unit(t: Int, f: FP, q: IP):
    """q = [PV, R, LEVELS, DST, lines]; t = s lines + c. The share of line c's R p-values that are below significance level s."""
    var reps = p(q, 1)
    var s = t // p(q, 4)
    var line = p(q, 0) + 2 * (t - s * p(q, 4)) * reps
    var level = _get_d(f, p(q, 2) + 2 * s)
    var count = 0
    for i in range(reps):  # the line's p-values
        if dlt(_get_d(f, line + 2 * i), level):
            count += 1
    _put_d(f, p(q, 3) + 2 * t, ddiv(dfrom_int(count), dfrom_int(reps)))


def sn_near_end_unit(t: Int, f: FP, q: IP):
    """q = [RANKS, n, DST]; t = value: Ansari and Bradley's score of its rank, the rank from the nearer end."""
    var r = _get_d(f, p(q, 0) + 2 * t)
    _put_d(f, p(q, 2) + 2 * t, r if disnan(r) else dmin(r, dsub(dfrom_int(p(q, 1) + 1), r)))


# ---------------------------------------------------------------- quantile, estimated_cdf


def sn_valid_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, OMIT, DST, ZEROS]; t = line. Two int words: how many of its values count (all of them; without its NaNs, which are
    last, with OMIT; without the values of weight 0, ZEROS of them in a 64-bit word, or -1), or -1 where the answer is NaN (a NaN
    without OMIT); and 1, or 0 where it holds a NaN."""
    var n = p(q, 1)
    var line = p(q, 0) + 2 * t * n
    var lo = 0
    var hi = n
    while lo < hi:  # small-loop(a binary search for the first NaN)
        var mid = (lo + hi) // 2
        if disnan(_get_d(f, line + 2 * mid)):
            hi = mid
        else:
            lo = mid + 1
    var kept = lo
    if lo < n and p(q, 2) == 0:
        kept = -1
    elif p(q, 4) != -1:
        kept -= dto_int(_get_d(f, p(q, 4) + 2 * t))
    sti(f, p(q, 3) + 2 * t, kept)
    sti(f, p(q, 3) + 2 * t + 1, 0 if lo < n else 1)


def sn_weights_unit(t: Int, f: FP, q: IP):
    """q = [X, W, DX, NONE]; t = value: a value of weight 0 as inf, so that it sorts after every other; NONE: 1 there, else 0."""
    var none = deq(_get_d(f, p(q, 1) + 2 * t), D64_ZERO)
    _put_d(f, p(q, 2) + 2 * t, D64_INF if none else _get_d(f, p(q, 0) + 2 * t))
    _put_d(f, p(q, 3) + 2 * t, D64_ONE if none else D64_ZERO)


def sn_take_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, W, n, PLACES, DST]; t = c n + i: W's value at the place the sorted value came from (SN_MERGE), 0 beside a NaN."""
    var from_ = (t // p(q, 2)) * p(q, 2) + ldi(f, p(q, 3) + t)
    _put_d(f, p(q, 4) + 2 * t, D64_ZERO if disnan(_get_d(f, p(q, 0) + 2 * t)) else _get_d(f, p(q, 1) + 2 * from_))


def sn_cum_unit(t: Int, f: FP, q: IP):
    """q = [W, n, nb, REC, CUM]; t = c nb + b. The running sums of block b of line c, from the sums REC of the blocks before."""
    var n = p(q, 1)
    var nb = p(q, 2)
    var c = t // nb
    var b = t - c * nb
    var s = D64_ZERO
    for k in range(b):  # the blocks before
        s = dadd(s, _get_d(f, p(q, 3) + 2 * (c * nb + k)))
    for i in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's values
        s = dadd(s, _get_d(f, p(q, 0) + 2 * (c * n + i)))
        _put_d(f, p(q, 4) + 2 * (c * n + i), s)


@always_inline
def _fraction(x: D64) -> D64:
    return dsub(x, dfloor(x))


@always_inline
def _ceil(x: D64) -> D64:
    return dneg(dfloor(dneg(x)))


@always_inline
def _rounded(x: D64) -> D64:
    """To the nearest integer, a half to the even one."""
    var low = dfloor(x)
    var part = dsub(x, low)
    if deq(part, D64_HALF):
        var half = dmul(D64_HALF, low)
        return low if deq(dfloor(half), half) else dadd(low, D64_ONE)
    return dadd(low, D64_ONE) if dgt(part, D64_HALF) else low


@always_inline
def _inside(v: D64, n: Int) -> Int:
    """An index held to 0 .. n - 1."""
    if not dgt(v, D64_ZERO):
        return 0
    return n - 1 if not dlt(v, dfrom_int(n - 1)) else dto_int(v)


@always_inline
def _p_is_bad(x: D64) -> Bool:
    return disnan(x) or dlt(x, D64_ZERO) or dgt(x, D64_ONE)


def sn_quantile_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, P, m, METHOD, CUM, DST]; t = c m + k: line c's quantile at its k-th probability by Hyndman and Fan's nine
    definitions (scipy.stats.quantile), with CUM (or -1) the running sums of the weights, or by an index rounded outwards,
    inwards or to the nearest. NaN for a probability outside [0, 1] and an empty line."""
    var m = p(q, 4)
    var c = t // m
    var kept = ldi(f, p(q, 2) + 2 * c)
    var pr = _get_d(f, p(q, 3) + 2 * t)
    var value = D64_NAN
    if kept > 0 and not _p_is_bad(pr):
        var line = p(q, 0) + 2 * c * p(q, 1)
        var method = p(q, 5)
        var nn = dfrom_int(kept)
        if method >= SNQ_OUTWARD:
            var at = dmul(pr, nn)
            var low = dlt(pr, D64_HALF)
            if not low:
                at = dsub(at, D64_ONE)
            var j = _rounded(at)
            if method != SNQ_NEAREST:
                j = dfloor(at) if low == (method == SNQ_OUTWARD) else _ceil(at)
            value = _get_d(f, line + 2 * _inside(j, kept))
        else:
            var shift = D64_ZERO
            if method == SNQ_CLOSEST:
                shift = dneg(D64_HALF)
            elif method == SNQ_HAZEN:
                shift = D64_HALF
            elif method == SNQ_WEIBULL:
                shift = pr
            elif method == SNQ_LINEAR:
                shift = dsub(D64_ONE, pr)
            elif method == SNQ_MEDIAN:
                shift = dadd(ddiv(pr, dfrom_int(3)), _THIRD)
            elif method == SNQ_NORMAL:
                shift = dadd(dmul(pr, _QUARTER), _THREE_EIGHTHS)
            var at: D64
            var up: D64
            var j: D64
            if p(q, 6) == -1:
                at = dadd(dmul(pr, nn), shift)
                up = dfloor(at)
                j = dsub(up, D64_ONE)
            else:
                var cum = p(q, 6) + 2 * c * p(q, 1)
                at = dadd(dmul(pr, _get_d(f, cum + 2 * (kept - 1))), shift)
                up = dfrom_int(_place_of(f, cum, p(q, 1), at, True))
                j = dfrom_int(_place_of(f, cum, p(q, 1), dsub(at, D64_ONE), True))
            var g = _fraction(at)
            if method <= SNQ_CLOSEST:
                if method == SNQ_INVERTED:
                    g = D64_ONE if dgt(g, D64_ZERO) else D64_ZERO
                elif method == SNQ_AVERAGED:
                    g = D64_ONE if dgt(g, D64_ZERO) else D64_HALF
                else:
                    var half = dmul(D64_HALF, dsub(j, D64_ONE))
                    g = D64_ZERO if deq(g, D64_ZERO) and deq(dfloor(half), half) else D64_ONE
                if dlt(at, D64_ZERO):
                    g = D64_ZERO
            value = _between(f, line, kept, j, up, g)
    _put_d(f, p(q, 7) + 2 * t, value)


@always_inline
def _between(f: FP, line: Int, kept: Int, j: D64, up: D64, share: D64) -> D64:
    """The share between the sorted values at the places j and up, each held to the line's; none where j lies before it."""
    var g = D64_ZERO if dlt(j, D64_ZERO) else share
    var low = _get_d(f, line + 2 * _inside(j, kept))
    var high = _get_d(f, line + 2 * _inside(up, kept))
    return dadd(dmul(dsub(D64_ONE, g), low), dmul(g, high))


def sn_given_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, P, m, POSITIONS, DST]; t = c m + k: line c's quantile at its k-th probability by the plotting positions alphap
    and betap at POSITIONS (scipy.stats.mstats.mquantiles), at p n + alphap + p (1 - alphap - betap). A unit of its own (audit
    w1241a), so that no quantile of `sn_quantile_unit` asks whether it is one of these. NaN as there."""
    var m = p(q, 4)
    var c = t // m
    var kept = ldi(f, p(q, 2) + 2 * c)
    var pr = _get_d(f, p(q, 3) + 2 * t)
    var value = D64_NAN
    if kept > 0 and not _p_is_bad(pr):
        var alphap = _get_d(f, p(q, 5))
        var shift = dadd(alphap, dmul(pr, dsub(dsub(D64_ONE, alphap), _get_d(f, p(q, 5) + 2))))
        var at = dadd(dmul(pr, dfrom_int(kept)), shift)
        var up = dfloor(at)
        value = _between(f, p(q, 0) + 2 * c * p(q, 1), kept, dsub(up, D64_ONE), up, dsub(at, up))
    _put_d(f, p(q, 6) + 2 * t, value)


@always_inline
def _davis_mass(one: D64, two: D64, nn: D64, count: Int, kept: Int) -> D64:
    """The beta law's mass below `count` of the `kept` n-ths of [0, 1] (nn is `kept`): the one statement of `sn_davis_unit`'s loops."""
    return d_betainc(one, two, ddiv(dfrom_int(count), nn), ddiv(dfrom_int(kept - count), nn))


@always_inline
def davis_block[ONE_SITE: Bool](f: FP, line: Int, one: D64, two: D64, nn: D64, kept: Int, first: Int, last: Int) -> D64:
    """The sum over the sorted values first .. last - 1 of the line at `line` (float64 words) of each value times the mass the beta
    law (one, two) gives its n-th of [0, 1]: `sn_davis_unit`'s loop, ONE TEXT (lane w961; lane w953 round 5 wrote it twice).
    The mass up to the block's first value is read before the loop on every column but in an Apple kernel (ONE_SITE), where it
    is the loop's first turn, at i = first - 1: the incomplete beta, some 530,000 instructions a site there, then stands once.
    Off Apple that turn's test would be a compare a value, so the start is a compile-time choice: the same calls on the same
    operands in the same order. checks/native_tests/one_site_forms.mojo runs both on the host."""
    var s = D64_ZERO
    var before = D64_ZERO
    comptime if not ONE_SITE:
        before = _davis_mass(one, two, nn, first, kept)
    for i in range(first - 1 if ONE_SITE else first, last):  # (the mass before the block,) then one block's values
        var upto = _davis_mass(one, two, nn, i + 1, kept)
        var counted = True
        comptime if ONE_SITE:
            counted = i >= first
        if counted:
            s = dadd(s, dmul(dsub(upto, before), _get_d(f, line + 2 * i)))
        before = upto
    return s


def sn_davis_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, P, m, nb, REC]; t = (c m + k) nb + b. Harrell and Davis' quantile over block b: each value times the mass the beta
    law of p (n + 1) and (1 - p) (n + 1) gives its n-th of [0, 1]."""
    var m = p(q, 4)
    var nb = p(q, 5)
    var which = t // nb
    var b = t - which * nb
    var c = which // m
    var kept = ldi(f, p(q, 2) + 2 * c)
    var pr = _get_d(f, p(q, 3) + 2 * which)
    var s = D64_ZERO
    if kept > 0 and not _p_is_bad(pr):
        var line = p(q, 0) + 2 * c * p(q, 1)
        var nn = dfrom_int(kept)
        var last = min(kept, (b + 1) * SU_BLOCK)
        if deq(pr, D64_ZERO) or deq(pr, D64_ONE):  # the whole mass at an end
            var at = 0 if deq(pr, D64_ZERO) else kept - 1
            if at >= b * SU_BLOCK and at < last:
                s = _get_d(f, line + 2 * at)
        else:
            var one = dmul(pr, dfrom_int(kept + 1))
            var two = dmul(dsub(D64_ONE, pr), dfrom_int(kept + 1))
            var first = b * SU_BLOCK
            comptime if is_apple_gpu():
                s = davis_block[True](f, line, one, two, nn, kept, first, last)
            else:
                s = davis_block[False](f, line, one, two, nn, kept, first, last)
    _put_d(f, p(q, 6) + 2 * t, s)


def sn_jarrett_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, P, m, nb, REC]; t = (c m + k) nb + b: `sn_davis_unit` under the beta law (j - 1, n - j), j = int(p n + 1/2):
    the sums of Maritz and Jarrett's standard error of a quantile (scipy.stats.mstats.mjci). NaN where the law has a shape of 0."""
    var nb = p(q, 5)
    var which = t // nb
    var c = which // p(q, 4)
    var kept = ldi(f, p(q, 2) + 2 * c)
    var pr = _get_d(f, p(q, 3) + 2 * which)
    var s = D64_NAN
    if kept > 0 and not _p_is_bad(pr):
        var nn = dfrom_int(kept)
        var j = dto_int(dfloor(dadd(dmul(pr, nn), D64_HALF)))
        if j > 1 and j < kept:
            var line = p(q, 0) + 2 * c * p(q, 1)
            var first = (t - which * nb) * SU_BLOCK
            var last = min(kept, first + SU_BLOCK)
            s = D64_ZERO
            if first < last:
                comptime if is_apple_gpu():
                    s = davis_block[True](f, line, dfrom_int(j - 1), dfrom_int(kept - j), nn, kept, first, last)
                else:
                    s = davis_block[False](f, line, dfrom_int(j - 1), dfrom_int(kept - j), nn, kept, first, last)
    _put_d(f, p(q, 6) + 2 * t, s)


def sn_davis_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, VALID, P, m, DST]; t = c m + k: the blocks' sum, NaN as `sn_quantile_unit`'s."""
    var s = D64_NAN
    if ldi(f, p(q, 2) + 2 * (t // p(q, 4))) > 0 and not _p_is_bad(_get_d(f, p(q, 3) + 2 * t)):
        s = D64_ZERO
        for b in range(p(q, 1)):  # the blocks
            s = dadd(s, _get_d(f, p(q, 0) + 2 * (t * p(q, 1) + b)))
    _put_d(f, p(q, 5) + 2 * t, s)


def sn_ecdf_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, VALID, Y, m, METHOD, DST]; t = c m + k: the estimated distribution function of line c at its k-th point
    (scipy.stats.estimated_cdf), the inverse of `sn_quantile_unit`'s definitions."""
    var m = p(q, 4)
    var c = t // m
    var kept = ldi(f, p(q, 2) + 2 * c)
    var y = _get_d(f, p(q, 3) + 2 * t)
    var value = D64_NAN
    if kept > 0 and not disnan(y):
        var line = p(q, 0) + 2 * c * p(q, 1)
        var method = p(q, 5)
        var nn = dfrom_int(kept)
        if dlt(y, _get_d(f, line)):
            value = D64_ZERO
        elif dgt(y, _get_d(f, line + 2 * (kept - 1))):
            value = D64_ONE
        else:
            var up = _place_of(f, line, kept, y, True)
            if method <= SNQ_CLOSEST:
                var share = D64_HALF if method == SNQ_CLOSEST else D64_ZERO
                value = ddiv(dadd(dfrom_int(up), share), nn)
            else:
                up = min(max(up, min(kept - 1, 1)), kept - 1)
                var low = _get_d(f, line + 2 * max(up - 1, 0))
                var high = _get_d(f, line + 2 * up)
                var part = D64_ONE
                if dgt(high, low) and dgt(low, dneg(D64_INF)):
                    part = ddiv(dsub(y, low), dsub(high, low))
                var a = D64_ZERO
                var b = D64_ZERO
                if method == SNQ_INTERPOLATED:
                    b = D64_ONE
                elif method == SNQ_HAZEN:
                    a = D64_HALF
                elif method == SNQ_LINEAR:
                    a = D64_ONE
                elif method == SNQ_MEDIAN:
                    a = _THIRD
                elif method == SNQ_NORMAL:
                    a = _THREE_EIGHTHS
                if method != SNQ_INTERPOLATED:
                    b = a
                value = ddiv(dsub(dadd(dfrom_int(up), part), a), dsub(dsub(dadd(nn, D64_ONE), a), b))
            value = dmin(D64_ONE, dmax(D64_ZERO, value))
    _put_d(f, p(q, 6) + 2 * t, value)


@always_inline
def run_sn_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SN_MERGE:
        sn_merge_unit(t, f, q)
    elif OP == SN_SPLIT:
        sn_split_unit(t, f, q)
    elif OP == SN_RANK:
        sn_rank_unit(t, f, q)
    elif OP == SN_ARRANGE:
        sn_arrange_unit(t, f, q)
    elif OP == SN_SUM:
        sn_sum_unit(t, f, q)
    elif OP == SN_FOLD:
        sn_fold_unit(t, f, q)
    elif OP == SN_CENTRE:
        sn_centre_unit(t, f, q)
    elif OP == SN_CORR_P:
        sn_corr_p_unit(t, f, q)
    elif OP == SN_COUNT:
        sn_count_unit(t, f, q)
    elif OP == SN_PVALUE:
        sn_pvalue_unit(t, f, q)
    elif OP == SN_UNIFORM:
        sn_uniform_unit(t, f, q)
    elif OP == SN_VALID:
        sn_valid_unit(t, f, q)
    elif OP == SN_WEIGHTS:
        sn_weights_unit(t, f, q)
    elif OP == SN_CUM:
        sn_cum_unit(t, f, q)
    elif OP == SN_QUANTILE:
        sn_quantile_unit(t, f, q)
    elif OP == SN_DAVIS:
        sn_davis_unit(t, f, q)
    elif OP == SN_DAVIS_FIN:
        sn_davis_fin_unit(t, f, q)
    elif OP == SN_ECDF:
        sn_ecdf_unit(t, f, q)
    elif OP == SN_CELLS:
        sn_cells_unit(t, f, q)
    elif OP == SN_BELOW:
        sn_below_unit(t, f, q)
    elif OP == SN_NEAR_END:
        sn_near_end_unit(t, f, q)
    elif OP == SN_PLACE:
        sn_place_unit(t, f, q)
    elif OP == SN_MASK:
        sn_mask_unit(t, f, q)
    elif OP == SN_TAKE:
        sn_take_unit(t, f, q)
    elif OP >= SN_NULL and OP < SN_NULL + SNN_N:
        _null_stat[OP - SN_NULL](t, f, q)
    elif OP >= SN_ROW and OP < SN_ROW + SNR_N:
        _row_stat[OP - SN_ROW](t, f, q)
    elif OP >= SN_TEST and OP < SN_TEST + SNT_N:
        _row_test[OP - SN_TEST](t, f, q)
    elif OP >= SN_AD and OP < SN_AD + SNA_N:
        _row_ad[OP - SN_AD](t, f, q)
    elif OP == SN_NIG:
        sn_nig_unit(t, f, q)
    elif OP == SN_TABLE_CONST:
        sn_table_const_unit(t, f, q)
    elif OP == SN_TABLE_MASS:
        sn_table_mass_unit(t, f, q)
    elif OP == SN_TABLE_MEAN:
        sn_table_mean_unit(t, f, q)
    elif OP == SN_MARGIN:
        sn_margin_unit(t, f, q)
    elif OP == SN_TABLE_DRAW:
        sn_table_draw_unit(t, f, q)
    elif OP >= SN_MGC and OP < SN_MGC + GC_N:
        run_gc_unit[OP - SN_MGC](t, f, q)
    elif OP >= SN_KDE and OP < SN_KDE + KD_N:
        run_kd_unit[OP - SN_KDE](t, f, q)
    elif OP >= SN_BOUNDED and OP < SN_BOUNDED + FB_N:
        run_fb_unit[OP - SN_BOUNDED](t, f, q)
    elif OP >= SN_SENSITIVITY and OP < SN_SENSITIVITY + SI_N:
        run_si_unit[OP - SN_SENSITIVITY](t, f, q)
    elif OP >= SN_LOGRANK and OP < SN_LOGRANK + LR_N:
        run_lr_unit[OP - SN_LOGRANK](t, f, q)
    elif OP >= SN_VECTORS and OP < SN_VECTORS + VM_N:
        run_vm_unit[OP - SN_VECTORS](t, f, q)
    elif OP >= SN_MASKED and OP < SN_MASKED + MA_N:
        run_ma_unit[OP - SN_MASKED](t, f, q)
    elif OP == SN_JARRETT:
        sn_jarrett_unit(t, f, q)
    elif OP == SN_GIVEN:
        sn_given_unit(t, f, q)
    elif OP >= SN_FINISH and OP < SN_FINISH + FI_N:
        comptime assert SN_FINISH == FI_BASE, "x_prep: the finishes are the last of SN_WORDS (core/prep_stage_words.mojo FI_BASE)"
        run_fi_unit[OP - SN_FINISH](t, f, q)
