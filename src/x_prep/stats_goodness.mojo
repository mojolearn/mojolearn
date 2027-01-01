# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE GOODNESS-OF-FIT TESTS (lane w765b, 2026-12-23): scipy.stats `cramervonmises`, `cramervonmises_2samp`,
`anderson_ksamp`, `epps_singleton_2samp` and `goodness_of_fit`, in the prep lane's program model (x_prep/common.mojo).
x_prep/stats_goodness_entry.mojo stages them. Their op words are further rows of the summary statistics' kind of the stage
table (x_prep/stats_summary.mojo, x_prep/stage_split.mojo): no kind is added.

ONE BODY EACH (what these units call, or the entry stages, and never copies): the sort and the exact ranks (THE RANK of
x_prep/sc_prep.mojo), the distance of a sample from a named distribution function (x_prep/stats_ktests.mojo SK_DIST, a
word beside ks_1samp's), K_v (core/special_bessel_d64.mojo), the tails (core/tails_d64.mojo), sine and cosine
(core/special_elem_d64.mojo), the counter stream (core/philox.mojo).

THE LIMIT LAW OF CRAMER AND VON MISES' STATISTIC, and its first correction for a sample of n, are the two series in K_v of
Csorgo and Faraway (1996), equations 1.2 and 1.8, as SciPy sums them; here to the last bits (terms below 1e-18, at most 40),
where SciPy stops at 1e-7. Above 8 the law is 1 in float64.

THE EXACT NULL OF THE TWO-SAMPLE STATISTIC (Xiao, Gordon and Yakovlev 2006). Every order of the two samples is a path of m
steps right and n up; with L their least common multiple the statistic is a whole number zeta = sum (v L / m - u L / n)^2
over the path's points. The paths by zeta: a table over (v, zeta), one stage an anti-diagonal u + v.

THE MONTE CARLO NULL OF goodness_of_fit. Line 0 is the sample; line r a sample of the fitted distribution, its values the
quantiles of (k + 1/2) / 2^24 with k 24 bits of the counter stream (seed, r, i). The k, whole float32 values, are sorted
exactly; the quantile is monotone, so the line's sorted values are the quantiles of the sorted k. One unit a line fits it as
the sample was fitted and forms its statistic; a law without a closed fit has THE LAWS' LINES below.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, ld, raw, ldi, is_nan
from x_prep.sc_prep import _rank_before, _rank_order
from x_prep.stats_measures import _carry, _dk, _get_d, _mul2_add, _put_d, _two_word, st_get64, st_put64
from x_prep.stats_search_step import SF_SEARCH_HEAD, sf_search_points, sf_search_rows_at, sf_search_step_at
from x_prep.stats_summary import SU_BLOCK
from core.prep_stage_words import SG_BASE
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, dpow, disnan,
    dlt, dle, dgt, deq, dneg, dabs, dfrom_int, dfrom_f32, dmin, dmax, dw,
)
from std.sys.info import is_apple_gpu
from core.philox import PhiloxState
from core.special_bessel_d64 import sx_kv, sx_kv_inlined
from core.special_d64 import sd_expm1, sd_log1p, sd_ndtr, sd_ndtri
from core.special_elem_d64 import sx_sincos
from core.sym_jacobi64 import dsym_rotation  # lane w886: the one rotation
from core.tails_d64 import d_betaincinv, d_chdtrc, d_log_ndtr

comptime SG_CVM_FIN = SG_BASE + 0
comptime SG_CVM2_SUM = SG_BASE + 1
comptime SG_CVM2_FIN = SG_BASE + 2
comptime SG_PATH_START = SG_BASE + 3
comptime SG_PATH_STEP = SG_BASE + 4
comptime SG_PATH_TAIL = SG_BASE + 5
#: three rows: the variants 'midrank', 'right', 'continuous'
comptime SG_AK_SUM = SG_BASE + 6
comptime SG_AK_HARM = SG_BASE + 9
comptime SG_AK_G = SG_BASE + 10
comptime SG_AK_FIN = SG_BASE + 11
comptime SG_ES_SCALE = SG_BASE + 12
comptime SG_ES_MEAN = SG_BASE + 13
comptime SG_ES_CROSS = SG_BASE + 14
comptime SG_ES_FIN = SG_BASE + 15
comptime SG_DRAW = SG_BASE + 16
#: goodness_of_fit: a row a distribution and statistic, SG_FIT + SGS_N distribution + statistic
comptime SG_FIT = SG_BASE + 17
comptime SGD_NORM = 0
comptime SGD_EXPON = 1
comptime SGD_UNIFORM = 2
comptime SGD_LAPLACE = 3
comptime SGD_N = 4
comptime SGS_N = 4
comptime SG_FIT_FIN = SG_FIT + SGD_N * SGS_N
comptime SG_MEDIAN = SG_FIT_FIN + 1
comptime SG_ES_FOLD = SG_FIT_FIN + 2
#: (lane w961a) goodness_of_fit of any other law, its simulated samples lines of float64 values, each with its own search
#: (THE LAWS' LINES below): the draws' probabilities, the searches' states, one step of each, the row each ends at, and the
#: statistic of each line from the logarithms of both tails, a row for each of SGS_AD, SGS_KS and SGS_CVM
comptime SG_LINE_PROB = SG_FIT_FIN + 3
comptime SG_LINE_START = SG_FIT_FIN + 4
comptime SG_LINE_STEP = SG_FIT_FIN + 5
comptime SG_LINE_ROW = SG_FIT_FIN + 6
comptime SG_LINE_STAT = SG_FIT_FIN + 7
comptime SG_N = 27 + SGD_N * SGS_N

comptime AK_MIDRANK = 0
comptime AK_RIGHT = 1
comptime AK_CONTINUOUS = 2

#: goodness_of_fit's statistics
comptime SGS_AD = 0
comptime SGS_KS = 1
comptime SGS_CVM = 2
comptime SGS_FILLIBEN = 3

#: cramervonmises_2samp's 'auto': the exact null up to this many values in either sample (SciPy's rule)
comptime SG_CVM_AUTO = 20

comptime _PI = UInt64(0x400921FB54442D18)
comptime _SMALL = dw(1e-18)
comptime _QUARTER = dw(0.25)
comptime _THREE_QUARTERS = dw(0.75)
comptime _FIVE_QUARTERS = dw(1.25)
comptime _TERMS = 40


# ---------------------------------------------------------------- cramervonmises


@always_inline
def _kv_scaled(v: D64, z: D64) -> D64:
    """exp(-z) K_v(z)."""
    return dmul(dexp(dmul(dneg(D64_TWO), z)), sx_kv(v, z, D64_ONE))


def cvm_limit_cdf(x: D64) -> D64:
    """The limit law of the statistic at x (module note)."""
    if not dgt(x, D64_ZERO):
        return D64_NAN if disnan(x) else D64_ZERO
    if dgt(x, dfrom_int(8)):
        return D64_ONE
    var by = dmul(dmul(_PI, dsqrt(_PI)), dsqrt(x))
    var ratio = dsqrt(_PI)  # Gamma(k + 1/2) / k!
    var s = D64_ZERO
    for k in range(_TERMS):  # small-loop(the series: its terms fall as exp(-2 k^2 / x))
        var y = dfrom_int(4 * k + 1)
        var z = ddiv(dmul(y, y), dmul(dfrom_int(16), x))
        var term = dmul(dmul(ddiv(ratio, by), dsqrt(y)), _kv_scaled(_QUARTER, z))
        s = dadd(s, term)
        if dlt(term, _SMALL):
            break
        ratio = dmul(ratio, ddiv(dfrom_int(2 * k + 1), dfrom_int(2 * k + 2)))
    return s


@always_inline
def _ed2(h: D64, k1: D64, k3: D64) -> D64:
    """The series' E_2 at y = 2 h from exp(-z) K_1/4(z) and exp(-z) K_3/4(z), z = h^2."""
    var b = dadd(k1, k3)
    return ddiv(dmul(dmul(h, dsqrt(h)), b), dsqrt(_PI))


@always_inline
def _ed3(h: D64, k1: D64, k3: D64, k5: D64) -> D64:
    """The series' E_3 at y = 2 h from exp(-z) K_v(z) at v = 1/4, 3/4 and 5/4, z = h^2."""
    var b = dsub(dadd(dmul(D64_TWO, k1), dmul(dfrom_int(3), k3)), k5)
    return ddiv(dmul(dmul(dmul(h, h), dsqrt(h)), b), dsqrt(_PI))


def _cvm_correction(x: D64) -> D64:
    """psi_1(x) - V(x) / 12 of Csorgo and Faraway's equation 1.10.
    EACH K_v ONCE (lane w953 round 5, 2026-12-27). A term reads E_2 and E_3 at three arguments, and E_2 and E_3 at one argument
    read the same K_1/4 and K_3/4: the eight values of K_v a term is made of are formed once each (they were formed twelve times;
    the same calls on the same operands, so the same bits on every column, and four evaluations fewer a term). In an Apple
    kernel, where the Mojo compiler's Metal path inlines every call and K_v is some 266,000 instructions a site, the eight are
    turns at ONE site."""
    comptime if is_apple_gpu():
        return _cvm_correction_form[True](x)
    else:
        return _cvm_correction_form[False](x)


@always_inline
def _cvm_kv[ONE_SITE: Bool](turn: Int, z1: D64, z3: D64, z5: D64) -> D64:
    """Value `turn` of the eight exp(-z) K_v(z) a term of `_cvm_correction` reads: v = 1/4, 3/4, 5/4 at z1 (turns 0 .. 2); 1/4,
    3/4 at z3 (3, 4); 1/4, 3/4, 5/4 at z5 (5 .. 7). ONE BODY of the read (lane w961). ONE_SITE: K_v by its inlined function,
    for a loop's turns in an Apple kernel; elsewhere `turn` is a compile-time word and the call is `_kv_scaled`'s."""
    var z = z1 if turn < 3 else (z3 if turn < 5 else z5)
    var which = turn if turn < 3 else (turn - 3 if turn < 5 else turn - 5)
    var v = _QUARTER if which == 0 else (_THREE_QUARTERS if which == 1 else _FIVE_QUARTERS)
    comptime if ONE_SITE:
        return dmul(dexp(dmul(dneg(D64_TWO), z)), sx_kv_inlined[True](v, z, D64_ONE))  # (`_kv_scaled`)
    else:
        return _kv_scaled(v, z)


@always_inline
def _cvm_correction_form[ONE_SITE: Bool](x: D64) -> D64:
    """`_cvm_correction`'s body, ONE TEXT (lane w961; the eight values were written out a second time for the other columns): the
    eight reads are `_cvm_kv`'s, as an Apple kernel takes them (ONE_SITE: turns of a run-time loop at one site, whose body is
    K_v's inlined function: a loop of eight bare calls is short enough to be written out again, AGENTS.md part 6) or as every
    other column does (a compile-time loop: eight calls with the turn written out). The two are the same words
    (checks/native_tests/one_site_forms.mojo)."""
    var root = dsqrt(x)
    var sx = dmul(D64_TWO, root)
    var fourth = dsqrt(root)
    var y1 = dmul(root, fourth)  # x^(3/4)
    var y2 = dmul(x, fourth)  # x^(5/4)
    var ratio = dsqrt(_PI)  # Gamma(k + 1/2) / k!
    var s = D64_ZERO
    for k in range(_TERMS):  # small-loop(the series)
        var m = dfrom_int(2 * k + 1)
        var at1 = ddiv(dfrom_int(4 * k + 1), sx)
        var at3 = ddiv(dfrom_int(4 * k + 3), sx)
        var at5 = ddiv(dfrom_int(4 * k + 5), sx)
        var h1 = dmul(D64_HALF, at1)
        var h3 = dmul(D64_HALF, at3)
        var h5 = dmul(D64_HALF, at5)
        var z1 = dmul(h1, h1)
        var z3 = dmul(h3, h3)
        var z5 = dmul(h5, h5)
        # exp(-z) K_v(z): v = 1/4, 3/4, 5/4 at z1; 1/4, 3/4 at z3; 1/4, 3/4, 5/4 at z5 (`_cvm_kv`)
        var kv = Array[UInt64, 8](fill=D64_ZERO)
        comptime if ONE_SITE:
            for turn in range(8):  # small-loop(the term's eight values of K_v, at one site)
                kv[turn] = _cvm_kv[True](turn, z1, z3, z5)
        else:
            comptime for turn in range(8):
                kv[turn] = _cvm_kv[False](turn, z1, z3, z5)
        var a1 = kv[0]
        var b1 = kv[1]
        var c1 = kv[2]
        var a3 = kv[3]
        var b3 = kv[4]
        var a5 = kv[5]
        var b5 = kv[6]
        var c5 = kv[7]
        var e1 = ddiv(dmul(m, _ed2(h3, a3, b3)), dmul(dfrom_int(9), y1))
        var e2 = ddiv(_ed3(h1, a1, b1, c1), dmul(dfrom_int(72), y2))
        # 2 (m + 2) Gamma(k + 3/2) / 12, Gamma(k + 3/2) = (k + 1/2) Gamma(k + 1/2)
        var e3 = ddiv(dmul(dmul(dfrom_int(2 * k + 3), m), _ed3(h5, a5, b5, c5)), dmul(dfrom_int(12), y2))
        var e4 = ddiv(dmul(dmul(dfrom_int(7), m), dadd(_ed2(h1, a1, b1), _ed2(h5, a5, b5))), dmul(dfrom_int(144), y1))
        var term = ddiv(dmul(ratio, dadd(dadd(e1, e2), dadd(e3, e4))), _PI)
        s = dsub(s, term)
        if dlt(dabs(term), _SMALL):
            break
        ratio = dmul(ratio, ddiv(m, dfrom_int(2 * k + 2)))
    return s


def sg_cvm_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, START, n, OMIT, STAT, PV]; t = line. Cramer and von Mises' W = 1 / (12 m) + the sum, and 1 less the
    distribution function of a sample of m (Csorgo and Faraway's equation 1.8). NaN for a line holding a NaN unless OMIT,
    or fewer than two values."""
    var m = ldi(f, p(q, 2) + 2 * t + 1)
    var w = D64_NAN
    var pv = D64_NAN
    if m > 1 and (m == p(q, 3) or p(q, 4) != 0):
        var mm = dfrom_int(m)
        var least = ddiv(D64_ONE, dmul(dfrom_int(12), mm))
        w = D64_ZERO
        for b in range(p(q, 1)):  # the line's blocks
            w = dadd(w, _get_d(f, p(q, 0) + 2 * (t * p(q, 1) + b)))
        w = dadd(least, w)
        if not disnan(w):
            var cdf = D64_ZERO
            if not dlt(w, ddiv(mm, dfrom_int(3))):
                cdf = D64_ONE
            elif dgt(w, least):
                cdf = dadd(dmul(cvm_limit_cdf(w), dadd(D64_ONE, least)), ddiv(_cvm_correction(w), mm))
            pv = dmin(dmax(dsub(D64_ONE, cdf), D64_ZERO), D64_ONE)
    _put_d(f, p(q, 5) + 2 * t, w)
    _put_d(f, p(q, 6) + 2 * t, pv)


# ---------------------------------------------------------------- cramervonmises_2samp


def sg_cvm2_sum_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, n, START, nb, POOL, N, PAIRS, REC]; t = c nb + b. Over block b of line c's sorted sample, the sum of the
    squares of twice (the i-th value's average rank in the pool less i), two exact words."""
    var n = p(q, 1)
    var nb = p(q, 3)
    var wide = p(q, 5)
    var c = t // nb
    var b = t - c * nb
    var pool = p(q, 4) + c * wide
    var pairs = p(q, 6) + 2 * c * wide
    var hi_ = 0
    var lo_ = 0
    for i in range(b * SU_BLOCK, min(ldi(f, p(q, 2) + 2 * c + 1), (b + 1) * SU_BLOCK)):  # one block's values
        var w = UInt64(_rank_order(ld(f, p(q, 0) + c * n + i), False)) << 32
        var e = (_rank_before(f, pool, -1, 0, pairs, wide, UInt64(0), w)
                 + _rank_before(f, pool, -1, 0, pairs, wide, UInt64(0), w | UInt64(0xFFFFFFFF)) + 1 - 2 * (i + 1))
        _mul2_add(abs(e), abs(e), hi_, lo_)
    _carry(hi_, lo_)
    st_put64(f, p(q, 7) + 4 * t, hi_)
    st_put64(f, p(q, 7) + 4 * t + 2, lo_)


def sg_cvm2_fin_unit(t: Int, f: FP, q: IP):
    """q = [RECX, nbx, RECY, nby, STARTX, STARTY, nx, ny, OMIT, METHOD, STAT, PV, NULL]; t = test. The two-sample T
    (Anderson 1962, equations 9 and 10), its p-value by the limit law of the normalized statistic, and, for a test whose
    p-value is the exact one (METHOD 2, or 0 up to SG_CVM_AUTO values), NULL: the sizes of the samples and zeta (module note),
    three integers (else 0s)."""
    var m = ldi(f, p(q, 4) + 2 * t + 1)
    var n = ldi(f, p(q, 5) + 2 * t + 1)
    var stat = D64_NAN
    var pv = D64_NAN
    var held = 0
    var zeta = 0
    if m > 1 and n > 1 and (p(q, 8) != 0 or (m == p(q, 6) and n == p(q, 7))):
        var hx = 0
        var lx = 0
        for b in range(p(q, 1)):  # the first sample's blocks
            hx += st_get64(f, p(q, 0) + 4 * (t * p(q, 1) + b))
            lx += st_get64(f, p(q, 0) + 4 * (t * p(q, 1) + b) + 2)
        var hy = 0
        var ly = 0
        for b in range(p(q, 3)):  # the second sample's blocks
            hy += st_get64(f, p(q, 2) + 4 * (t * p(q, 3) + b))
            ly += st_get64(f, p(q, 2) + 4 * (t * p(q, 3) + b) + 2)
        _carry(hx, lx)
        _carry(hy, ly)
        var fm = dfrom_int(m)
        var fn_ = dfrom_int(n)
        var k = dmul(fm, fn_)
        var both = dfrom_int(m + n)
        var four = dfrom_int(4)
        var u = ddiv(dadd(dmul(fm, _two_word(hx, lx)), dmul(fn_, _two_word(hy, ly))), four)
        stat = dsub(ddiv(u, dmul(k, both)), ddiv(dsub(dmul(four, k), D64_ONE), dmul(dfrom_int(6), both)))
        if p(q, 9) == 2 or (p(q, 9) == 0 and max(m, n) <= SG_CVM_AUTO):
            held = m
            # (small samples: the high words are 0) floor(L^2 (m + n) (6 (4 u) - 4 m n (4 m n - 1)) / (24 (m n)^2))
            var a = m
            var b = n
            while b != 0:  # small-loop(Euclid's algorithm)
                var r = a % b
                a = b
                b = r
            var mn = m * n
            var lcm = mn // a
            zeta = lcm * lcm * (m + n) * (6 * (m * lx + n * ly) - 4 * mn * (4 * mn - 1)) // (24 * mn * mn)
        else:
            var one = D64_ONE
            var et = ddiv(dadd(one, ddiv(one, both)), dfrom_int(6))
            var squares = dadd(dmul(fm, fm), dmul(fn_, fn_))
            var vt = dmul(dadd(both, one), dsub(dsub(dmul(dmul(four, k), both), dmul(dfrom_int(3), squares)),
                                                dmul(D64_TWO, k)))
            vt = ddiv(vt, dmul(dmul(dfrom_int(180), k), dmul(both, both)))
            var tn = dadd(ddiv(one, dfrom_int(6)), ddiv(dsub(stat, et), dsqrt(dmul(dfrom_int(45), vt))))
            pv = one
            if not dlt(tn, _dk[0.003]()):
                pv = dmin(dmax(dsub(one, cvm_limit_cdf(tn)), D64_ZERO), one)
    _put_d(f, p(q, 10) + 2 * t, stat)
    _put_d(f, p(q, 11) + 2 * t, pv)
    var null = p(q, 12) + 6 * t
    st_put64(f, null, held)
    st_put64(f, null + 2, n if held > 0 else 0)
    st_put64(f, null + 4, zeta)


def sg_path_start_unit(t: Int, f: FP, q: IP):
    """q = [TABLE]; t = cell. One path to the origin, of zeta 0."""
    _put_d(f, p(q, 0) + 2 * t, D64_ONE if t == 0 else D64_ZERO)


def sg_path_step_unit(t: Int, f: FP, q: IP):
    """q = [OLD, NEW, W, s, n, a, b]; t = v W + zeta. The paths to the point (v, s - v) with sum zeta, from those to its two
    neighbours of the anti-diagonal before."""
    var wide = p(q, 2)
    var v = t // wide
    var u = p(q, 3) - v
    var ways = D64_ZERO
    if u >= 0 and u <= p(q, 4):
        var step = p(q, 5) * v - p(q, 6) * u
        var less = t - v * wide - step * step
        if less >= 0:
            if u > 0:
                ways = _get_d(f, p(q, 0) + 2 * (v * wide + less))
            if v > 0:
                ways = dadd(ways, _get_d(f, p(q, 0) + 2 * ((v - 1) * wide + less)))
    _put_d(f, p(q, 1) + 2 * t, ways)


def sg_path_tail_unit(t: Int, f: FP, q: IP):
    """q = [ROW, W, m, n, NULL, PV]; t = test. For the tests of samples of m and n values (NULL): the share of the paths
    whose zeta is at least the test's."""
    var null = p(q, 4) + 6 * t
    if st_get64(f, null) != p(q, 2) or st_get64(f, null + 2) != p(q, 3):
        return
    var least = st_get64(f, null + 4)
    var total = D64_ZERO
    var tail = D64_ZERO
    for z in range(p(q, 1)):  # the values of zeta
        var ways = _get_d(f, p(q, 0) + 2 * z)
        total = dadd(total, ways)
        if z >= least:
            tail = dadd(tail, ways)
    _put_d(f, p(q, 5) + 2 * t, ddiv(tail, total))


# ---------------------------------------------------------------- anderson_ksamp


@always_inline
def _bound(f: FP, at: Int, m: Int, v: Float32, after: Bool) -> Int:
    """How many of the m sorted values at `at` are below v, or (`after`) up to it."""
    var lo = -1
    var hi = m
    while hi - lo > 1:  # small-loop(a binary search)
        var mid = (lo + hi) // 2
        var w = ld(f, at + mid)
        if w < v or (after and w == v):
            lo = mid
        else:
            hi = mid
    return hi


@always_inline
def ak_term[VARIANT: Int](nn: D64, fi: D64, first: Int, end: Int, upto_mine: Int, below_mine: Int) -> D64:
    """The term of Scholz and Stephens' sum that the group of equal values at the pooled places first .. end - 1 gives a sample of `fi` of
    the `nn` values: `upto_mine` of its own are at most that value, `below_mine` below it (read by 'midrank' alone). 0 for the
    pool's last place, which 'right' and 'continuous' leave out. (`_ak_sum`, and x_prep/stats_nulls.mojo's permuted samples.)"""
    var equal = dfrom_int(end - first)
    var right = dfrom_int(upto_mine)
    comptime if VARIANT == AK_CONTINUOUS or VARIANT == AK_RIGHT:
        var upto = dfrom_int(end)
        var rest = dsub(nn, upto)
        if not dgt(rest, D64_ZERO):
            return D64_ZERO
        var e = dsub(dmul(nn, right), dmul(upto, fi))
        var term = ddiv(dmul(e, e), dmul(upto, rest))
        return term if VARIANT == AK_CONTINUOUS else dmul(ddiv(equal, nn), term)
    else:
        var upto = dadd(dfrom_int(first), dmul(D64_HALF, equal))
        var mine = dmul(D64_HALF, dadd(right, dfrom_int(below_mine)))
        var e = dsub(dmul(nn, mine), dmul(upto, fi))
        var by = dsub(dmul(upto, dsub(nn, upto)), ddiv(dmul(nn, equal), dfrom_int(4)))
        return dmul(ddiv(equal, nn), ddiv(dmul(e, e), by))


@always_inline
def _ak_sum[VARIANT: Int](t: Int, f: FP, q: IP):
    """q = [POOL, N, nb, SORTED, TAB, REC]; t = i nb + b. Scholz and Stephens' sum for sample i (TAB: its place in SORTED and
    its size) over the pooled sorted places of block b, over its size: a value's group of equal ones at its first place
    ('midrank', equation 7; 'right', equation 6, without the largest value), or every place but the last ('continuous',
    equation 3)."""
    var total = p(q, 1)
    var nb = p(q, 2)
    var i = t // nb
    var b = t - i * nb
    var at = p(q, 3) + ldi(f, p(q, 4) + 2 * i)
    var size = ldi(f, p(q, 4) + 2 * i + 1)
    var nn = dfrom_int(total)
    var fi = dfrom_int(size)
    var s = D64_ZERO
    for j in range(b * SU_BLOCK, min(total, (b + 1) * SU_BLOCK)):  # one block's places
        var v = ld(f, p(q, 0) + j)
        comptime if VARIANT == AK_CONTINUOUS:
            if j + 1 == total:
                continue
            s = dadd(s, ak_term[VARIANT](nn, fi, j, j + 1, _bound(f, at, size, v, True), 0))
        else:
            if j > 0 and ld(f, p(q, 0) + j - 1) == v:
                continue
            var end = _bound(f, p(q, 0), total, v, True)
            comptime if VARIANT == AK_RIGHT:
                if end == total:
                    continue
                s = dadd(s, ak_term[VARIANT](nn, fi, j, end, _bound(f, at, size, v, True), 0))
            else:
                s = dadd(s, ak_term[VARIANT](nn, fi, j, end, _bound(f, at, size, v, True), _bound(f, at, size, v, False)))
    _put_d(f, p(q, 5) + 2 * t, ddiv(s, fi))


def sg_ak_harm_unit(t: Int, f: FP, q: IP):
    """q = [N, SUMS]; t = block. The sum of 1 / (N - r) over the block's r = 1 .. N - 1."""
    var s = D64_ZERO
    for i in range(t * SU_BLOCK, min(p(q, 0) - 1, (t + 1) * SU_BLOCK)):  # one block's terms
        s = dadd(s, ddiv(D64_ONE, dfrom_int(p(q, 0) - 1 - i)))
    _put_d(f, p(q, 1) + 2 * t, s)


def sg_ak_g_unit(t: Int, f: FP, q: IP):
    """q = [N, SUMS, OUT]; t = block. The sum over the block's j = r + 1 of (1 / j) sum_(i < j) 1 / (N - i), j below N."""
    var s = D64_ZERO
    for b in range(t):  # the blocks before
        s = dadd(s, _get_d(f, p(q, 1) + 2 * b))
    var g = D64_ZERO
    for i in range(t * SU_BLOCK, min(p(q, 0) - 2, (t + 1) * SU_BLOCK)):  # one block's terms
        s = dadd(s, ddiv(D64_ONE, dfrom_int(p(q, 0) - 1 - i)))
        g = dadd(g, ddiv(s, dfrom_int(i + 2)))
    _put_d(f, p(q, 2) + 2 * t, g)


@always_inline
def _critical[I: Int](m: D64) -> D64:
    """Critical value I (compile time: lane w952) of the k-sample statistic for m = k - 1 (Scholz and Stephens 1987, table 2)."""
    comptime w0 = SIMD[DType.uint64, 8](dw(0.675), dw(1.281), dw(1.645), dw(1.96), dw(2.326), dw(2.573), dw(3.085), 0)
    comptime w1 = SIMD[DType.uint64, 8](dw(-0.245), dw(0.25), dw(0.678), dw(1.149), dw(1.822), dw(2.364), dw(3.615), 0)
    comptime w2 = SIMD[DType.uint64, 8](dw(-0.105), dw(-0.305), dw(-0.362), dw(-0.391), dw(-0.396), dw(-0.345), dw(-0.154), 0)
    var b0 = w0
    var b1 = w1
    var b2 = w2
    return dadd(b0[I], dadd(ddiv(b1[I], dsqrt(m)), ddiv(b2[I], m)))


@always_inline
def _critical_level[I: Int]() -> D64:
    comptime words = SIMD[DType.uint64, 8](dw(0.25), dw(0.1), dw(0.05), dw(0.025), dw(0.01), dw(0.005), dw(0.001), 0)
    var level = words
    return level[I]


@always_inline
def _level_of(x: D64, m: D64) -> D64:
    """The level at x of the parabola through the logarithms of the seven levels, by least squares over the critical values
    (SciPy's polyfit), in the polynomials orthogonal over them (Forsythe)."""
    var seven = dfrom_int(7)
    var mean = D64_ZERO
    var c0 = D64_ZERO
    comptime for i in range(7):  # (the seven critical values, each lane a compile-time one)
        mean = dadd(mean, _critical[i](m))
        c0 = dadd(c0, dlog(_critical_level[i]()))
    mean = ddiv(mean, seven)
    c0 = ddiv(c0, seven)
    var s2 = D64_ZERO
    var s3 = D64_ZERO
    var c1 = D64_ZERO
    comptime for i in range(7):  # (the seven critical values, each lane a compile-time one)
        var e = dsub(_critical[i](m), mean)
        s2 = dadd(s2, dmul(e, e))
        s3 = dadd(s3, dmul(e, dmul(e, e)))
        c1 = dadd(c1, dmul(e, dlog(_critical_level[i]())))
    var turn = ddiv(s3, s2)
    var flat = ddiv(s2, seven)
    var top = D64_ZERO
    var under = D64_ZERO
    comptime for i in range(7):  # (the seven critical values, each lane a compile-time one)
        var e = dsub(_critical[i](m), mean)
        var second = dsub(dmul(dsub(e, turn), e), flat)
        under = dadd(under, dmul(second, second))
        top = dadd(top, dmul(second, dlog(_critical_level[i]())))
    var away = dsub(x, mean)
    var line = dadd(c0, dmul(ddiv(c1, s2), away))
    return dexp(dadd(line, dmul(ddiv(top, under), dsub(dmul(dsub(away, turn), away), flat))))


def sg_ak_fin_unit(t: Int, f: FP, q: IP):
    """q = [REC, k, nb, TAB, N, HARM, G, VARIANT, START, STAT, PV, CAP]; t = 0. The k-sample Anderson-Darling statistic
    standardized (Scholz and Stephens 1987, equations 4 and 8), its level by `_level_of`, held to [0.001, 0.25], the range of
    the table; CAP, a float32 word: -1 held at 0.25, 1 at 0.001. NaN where a value is NaN."""
    var k = p(q, 1)
    var nb = p(q, 2)
    var total = p(q, 4)
    var stat = D64_NAN
    var pv = D64_NAN
    var cap = Float32(0)
    if ldi(f, p(q, 8) + 1) == total:
        var nn = dfrom_int(total)
        var a2 = D64_ZERO
        var hh = D64_ZERO
        for i in range(k):  # the samples
            var s = D64_ZERO
            for b in range(nb):  # the blocks
                s = dadd(s, _get_d(f, p(q, 0) + 2 * (i * nb + b)))
            a2 = dadd(a2, s)
            hh = dadd(hh, ddiv(D64_ONE, dfrom_int(ldi(f, p(q, 3) + 2 * i + 1))))
        if p(q, 7) == AK_CONTINUOUS:
            a2 = ddiv(a2, nn)
        elif p(q, 7) == AK_MIDRANK:
            a2 = ddiv(dmul(a2, dsub(nn, D64_ONE)), nn)
        var h = D64_ZERO
        var g = D64_ZERO
        for b in range(nb):  # the blocks
            h = dadd(h, _get_d(f, p(q, 5) + 2 * b))
            g = dadd(g, _get_d(f, p(q, 6) + 2 * b))
        var kk = dfrom_int(k)
        var m = dfrom_int(k - 1)
        var k2 = dmul(kk, kk)
        var i2 = D64_TWO
        var i4 = dfrom_int(4)
        var i6 = dfrom_int(6)
        var g2 = dmul(i2, g)
        var g4 = dmul(i4, g)
        var h2 = dmul(i2, h)
        var h4 = dmul(i4, h)
        var h8 = dmul(dfrom_int(8), h)
        var ca = dadd(dmul(dsub(g4, i6), m), dmul(dsub(dfrom_int(10), dmul(i6, g)), hh))
        var cb = dadd(dadd(dmul(dsub(g2, i4), k2), dmul(h8, kk)),
                      dadd(dmul(dsub(dsub(g2, dmul(dfrom_int(14), h)), i4), hh), dsub(dsub(g4, h8), i6)))
        var cc = dadd(dadd(dmul(dsub(dadd(dmul(i6, h), g2), i2), k2), dmul(dadd(dsub(h4, g4), i6), kk)),
                      dadd(dmul(dsub(h2, i6), hh), h4))
        var cd = dsub(dmul(dadd(h2, i6), k2), dmul(h4, kk))
        var top = dadd(dmul(dadd(dmul(dadd(dmul(ca, nn), cb), nn), cc), nn), cd)
        var under = dmul(dmul(dfrom_int(total - 1), dfrom_int(total - 2)), dfrom_int(total - 3))
        stat = ddiv(dsub(a2, m), dsqrt(ddiv(top, under)))
        if dlt(stat, _critical[0](m)):
            pv = _critical_level[0]()
            cap = Float32(-1)
        elif dgt(stat, _critical[6](m)):
            pv = _critical_level[6]()
            cap = Float32(1)
        elif not disnan(stat):
            pv = _level_of(stat, m)
    _put_d(f, p(q, 9), stat)
    _put_d(f, p(q, 10), pv)
    f.unsafe_store(p(q, 11), cap)


# ---------------------------------------------------------------- epps_singleton_2samp


def sg_es_scale_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, N, START, SCALE]; t = test. Half the interquartile range of the pooled values (numpy's linear
    quantiles, in binary64), infinite values included."""
    var at = p(q, 0) + t * p(q, 1)
    var m = ldi(f, p(q, 2) + 2 * t + 1)
    var r = D64_NAN
    if m > 0:
        # (two scalars, not a two-word vector with a lane chosen by `side`: src/sequence/README.md, the fourth Apple constraint)
        var lower = D64_ZERO
        var upper = D64_ZERO
        for side in range(2):  # small-loop(the two quartiles)
            lower = upper
            var twelfth = (m - 1) * (3 if side == 1 else 1)  # four times the place
            var k = twelfth // 4
            var low = dfrom_f32(ld(f, at + k))
            var part = ddiv(dfrom_int(twelfth - 4 * k), dfrom_int(4))
            upper = low if k + 1 >= m else dadd(low, dmul(part, dsub(dfrom_f32(ld(f, at + k + 1)), low)))
        r = dmul(D64_HALF, dsub(upper, lower))
    _put_d(f, p(q, 3) + 2 * t, r)


@always_inline
def _es_rate(f: FP, points: Int, scale: D64, j: Int, count: Int) -> D64:
    """The rate of component j of the empirical characteristic function's summand, the cosines at the `count` points, then the sines:
    its point over the scale, once a unit."""
    return ddiv(_get_d(f, points + 2 * (j if j < count else j - count)), scale)


def sg_es_mean_unit(t: Int, f: FP, q: IP):
    """q = [X, n, POINTS, count, SCALE, nb, REC]; t = (c 2 count + j) nb + b. The sum of component j over block b of line c's
    values, and how many there are; an infinite value makes it NaN."""
    var n = p(q, 1)
    var count = p(q, 3)
    var nb = p(q, 5)
    var row = t // nb
    var b = t - row * nb
    var c = row // (2 * count)
    var j = row - 2 * c * count
    var rate = _es_rate(f, p(q, 2), _get_d(f, p(q, 4) + 2 * c), j, count)
    var s = D64_ZERO
    var m = 0
    for i in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's values
        var v = raw(f, p(q, 0) + c * n + i)
        if is_nan(v):
            continue
        m += 1
        var wave = sx_sincos(dmul(rate, dfrom_f32(v)))
        s = dadd(s, wave[1] if j < count else wave[0])
    _put_d(f, p(q, 6) + 4 * t, s)
    st_put64(f, p(q, 6) + 4 * t + 2, m)


def sg_es_cross_unit(t: Int, f: FP, q: IP):
    """q = [X, n, POINTS, count, SCALE, nb, REC, MEANS]; t = ((c w + i) w + j) nb + b, w = 2 count. The sum over block b of
    line c's values of the products of the components i and j about their MEANS, and how many there are."""
    var n = p(q, 1)
    var count = p(q, 3)
    var nb = p(q, 5)
    var w = 2 * count
    var cell = t // nb
    var b = t - cell * nb
    var j = cell % w
    var row = cell // w
    var i = row % w
    var c = row // w
    var scale = _get_d(f, p(q, 4) + 2 * c)
    var rate_i = _es_rate(f, p(q, 2), scale, i, count)
    var rate_j = _es_rate(f, p(q, 2), scale, j, count)
    var alike = i % count == j % count  # (one point: its sine and its cosine come of one evaluation)
    var mi = _get_d(f, p(q, 7) + 4 * (c * w + i))
    var mj = _get_d(f, p(q, 7) + 4 * (c * w + j))
    var s = D64_ZERO
    var m = 0
    for u in range(b * SU_BLOCK, min(n, (b + 1) * SU_BLOCK)):  # one block's values
        var v = raw(f, p(q, 0) + c * n + u)
        if is_nan(v):
            continue
        m += 1
        var x = dfrom_f32(v)
        var one = sx_sincos(dmul(rate_i, x))
        var two = one
        if not alike:
            two = sx_sincos(dmul(rate_j, x))
        s = dadd(s, dmul(dsub(one[1] if i < count else one[0], mi), dsub(two[1] if j < count else two[0], mj)))
    _put_d(f, p(q, 6) + 4 * t, s)
    st_put64(f, p(q, 6) + 4 * t + 2, m)


def sg_es_fold_unit(t: Int, f: FP, q: IP):
    """q = [REC, nb, OUT]; t = record. The mean over a line of what its blocks summed (their sums over their counts), and
    the count."""
    var nb = p(q, 1)
    var s = D64_ZERO
    var m = 0
    for b in range(nb):  # the line's blocks
        s = dadd(s, _get_d(f, p(q, 0) + 4 * (t * nb + b)))
        m += st_get64(f, p(q, 0) + 4 * (t * nb + b) + 2)
    _put_d(f, p(q, 2) + 4 * t, ddiv(s, dfrom_int(m)))
    st_put64(f, p(q, 2) + 4 * t + 2, m)


def sg_es_fin_unit(t: Int, f: FP, q: IP):
    """q = [MEANX, MEANY, COVX, COVY, count, nx, ny, OMIT, WORK, STAT, PV, SHORT]; t = test. Epps and Singleton's W = n g' C+ g,
    g the difference of the means, C the covariances (divisor n) over their samples' shares, C+ its pseudo-inverse (Jacobi rotations in
    WORK, two w x w matrices a test; eigenvalues up to 1e-15 of the largest are 0), its small-sample correction, and the
    chi-square tail with C's rank; SHORT, a float32 word: 1 where the rank is short. NaN below five values in either sample."""
    var count = p(q, 4)
    var w = 2 * count
    var m = st_get64(f, p(q, 0) + 4 * t * w + 2)
    var n = st_get64(f, p(q, 1) + 4 * t * w + 2)
    var stat = D64_NAN
    var pv = D64_NAN
    var short = Float32(0)
    if m >= 5 and n >= 5 and (p(q, 7) != 0 or (m == p(q, 5) and n == p(q, 6))):
        var both = dfrom_int(m + n)
        var a = p(q, 8) + 4 * t * w * w
        var v = a + 2 * w * w
        var finite = True
        for i in range(w):  # small-loop(the components)
            for j in range(w):  # small-loop(the components)
                var at = 4 * ((t * w + i) * w + j)
                var x = dadd(dmul(ddiv(both, dfrom_int(m)), _get_d(f, p(q, 2) + at)),
                             dmul(ddiv(both, dfrom_int(n)), _get_d(f, p(q, 3) + at)))
                if disnan(x):
                    finite = False
                _put_d(f, a + 2 * (i * w + j), x)
                _put_d(f, v + 2 * (i * w + j), D64_ONE if i == j else D64_ZERO)
        if finite:
            for _ in range(30):  # small-loop(the sweeps: a handful bring the rest to rounding)
                var off = D64_ZERO
                var on = D64_ZERO
                for i in range(w):  # small-loop(the components)
                    for j in range(w):  # small-loop(the components)
                        var x = dabs(_get_d(f, a + 2 * (i * w + j)))
                        if i == j:
                            on = dmax(on, x)
                        else:
                            off = dmax(off, x)
                if dle(off, dmul(_dk[1e-17](), on)):
                    break
                for i in range(w - 1):  # small-loop(the rotations of one sweep)
                    for j in range(i + 1, w):  # small-loop(the rotations of one sweep)
                        _rotate(f, a, v, w, i, j)
            var most = D64_ZERO
            for i in range(w):  # small-loop(the components)
                most = dmax(most, dabs(_get_d(f, a + 2 * (i * w + i))))
            var rank = 0
            stat = D64_ZERO
            for k in range(w):  # small-loop(the eigenvalues)
                var value = _get_d(f, a + 2 * (k * w + k))
                if not dgt(dabs(value), dmul(_dk[1e-15](), most)):
                    continue
                rank += 1
                var s = D64_ZERO
                for i in range(w):  # small-loop(the components)
                    var gap = dsub(_get_d(f, p(q, 0) + 4 * (t * w + i)), _get_d(f, p(q, 1) + 4 * (t * w + i)))
                    s = dadd(s, dmul(gap, _get_d(f, v + 2 * (i * w + k))))
                stat = dadd(stat, ddiv(dmul(s, s), value))
            stat = dmul(both, stat)
            if max(m, n) < 25:
                var by = dadd(dpow(dfrom_int(m), _dk[-1.7]()), dpow(dfrom_int(n), _dk[-1.7]()))
                stat = ddiv(stat, dadd(dadd(D64_ONE, dpow(both, _dk[-0.45]())), dmul(_dk[10.1](), by)))
            pv = d_chdtrc(dfrom_int(rank), stat)
            if rank < w:
                short = Float32(1)
    _put_d(f, p(q, 9) + 2 * t, stat)
    _put_d(f, p(q, 10) + 2 * t, pv)
    f.unsafe_store(p(q, 11) + t, short)


@always_inline
def _rotate(f: FP, a: Int, v: Int, w: Int, i: Int, j: Int):
    """One Jacobi rotation of the symmetric w x w matrix at `a`, its element (i, j) brought to 0, and of the vectors at
    `v`."""
    var x = _get_d(f, a + 2 * (i * w + j))
    if deq(x, D64_ZERO):
        return
    var turn = dsym_rotation(_get_d(f, a + 2 * (i * w + i)), _get_d(f, a + 2 * (j * w + j)), x)
    var c = turn[0]
    var s = turn[1]
    for k in range(w):  # small-loop(the components)
        var x1 = _get_d(f, a + 2 * (k * w + i))
        var x2 = _get_d(f, a + 2 * (k * w + j))
        _put_d(f, a + 2 * (k * w + i), dsub(dmul(c, x1), dmul(s, x2)))
        _put_d(f, a + 2 * (k * w + j), dadd(dmul(s, x1), dmul(c, x2)))
    for k in range(w):  # small-loop(the components)
        var x1 = _get_d(f, a + 2 * (i * w + k))
        var x2 = _get_d(f, a + 2 * (j * w + k))
        _put_d(f, a + 2 * (i * w + k), dsub(dmul(c, x1), dmul(s, x2)))
        _put_d(f, a + 2 * (j * w + k), dadd(dmul(s, x1), dmul(c, x2)))
        var v1 = _get_d(f, v + 2 * (k * w + i))
        var v2 = _get_d(f, v + 2 * (k * w + j))
        _put_d(f, v + 2 * (k * w + i), dsub(dmul(c, v1), dmul(s, v2)))
        _put_d(f, v + 2 * (k * w + j), dadd(dmul(s, v1), dmul(c, v2)))
    _put_d(f, a + 2 * (i * w + j), D64_ZERO)
    _put_d(f, a + 2 * (j * w + i), D64_ZERO)


# ---------------------------------------------------------------- goodness_of_fit


def sg_draw_unit(t: Int, f: FP, q: IP):
    """q = [n, SEED, OUT]; t = r n + i. Draw i of line r: 24 bits of the counter stream of the seed (a 64-bit word), a whole
    float32."""
    var n = p(q, 0)
    var gen = PhiloxState.init(_get_d(f, p(q, 1)), UInt64(t // n), UInt64(t % n))
    f.unsafe_store(p(q, 2) + t, Float32(Int(gen.next_u32() >> 8)))


@always_inline
def _unit_quantile[DIST: Int](u: D64) -> D64:
    """The standard distribution's quantile at u."""
    comptime if DIST == SGD_NORM:
        return sd_ndtri(u)
    elif DIST == SGD_EXPON:
        return dneg(sd_log1p(dneg(u)))
    elif DIST == SGD_UNIFORM:
        return u
    else:
        if dlt(u, D64_HALF):
            return dlog(dmul(D64_TWO, u))
        return dneg(dlog(dmul(D64_TWO, dsub(D64_ONE, u))))


@always_inline
def _unit_cdf[DIST: Int](z: D64) -> D64:
    comptime if DIST == SGD_NORM:
        return sd_ndtr(z)  # (plain: z is a value standardized, a rounded quotient)
    elif DIST == SGD_EXPON:
        return dneg(sd_expm1(dneg(z))) if dgt(z, D64_ZERO) else D64_ZERO
    elif DIST == SGD_UNIFORM:
        return dmin(dmax(z, D64_ZERO), D64_ONE)
    else:
        if dlt(z, D64_ZERO):
            return dmul(D64_HALF, dexp(z))
        return dsub(D64_ONE, dmul(D64_HALF, dexp(dneg(z))))


@always_inline
def _unit_log_cdf[DIST: Int](z: D64) -> D64:
    """The logarithm of the standard distribution's CDF; every one's upper tail but the exponential's is this at -z (the
    uniform's at 1 - z)."""
    comptime if DIST == SGD_NORM:
        return d_log_ndtr(z)
    elif DIST == SGD_LAPLACE:
        if dlt(z, D64_ZERO):
            return dadd(z, dlog(D64_HALF))
        return sd_log1p(dneg(dmul(D64_HALF, dexp(dneg(z)))))
    else:
        var c = _unit_cdf[DIST](z)
        return dlog(c) if dgt(c, D64_ZERO) else dneg(D64_INF)


@always_inline
def _unit_log_sf[DIST: Int](z: D64) -> D64:
    comptime if DIST == SGD_EXPON:
        return dneg(dmax(z, D64_ZERO))
    elif DIST == SGD_UNIFORM:
        return _unit_log_cdf[DIST](dsub(D64_ONE, z))
    else:
        return _unit_log_cdf[DIST](dneg(z))


@always_inline
def _line_value[DIST: Int](f: FP, at: Int, i: Int, simulated: Bool, loc: D64, scale: D64) -> D64:
    """The i-th smallest value of a line: the sample's own, or the fitted distribution's quantile of its draw."""
    var v = dfrom_f32(ld(f, at + i))
    if not simulated:
        return v
    var u = ddiv(dadd(v, D64_HALF), dfrom_int(16777216))
    return dadd(loc, dmul(scale, _unit_quantile[DIST](u)))


@always_inline
def _fit_line[DIST: Int, WHICH: Int](t: Int, f: FP, q: IP):
    """q = [SORTED, n, KNOWN, PAR, FITTED, OUT, FIRST, MEDIANS]; line t + FIRST of the sorted lines of n at SORTED, line 0 the
    sample (MEDIANS: `sg_median_unit`'s, read for Filliben's statistic; behind them n + 1 words that line 0 writes for every line:
    the medians' quantiles about their mean, and the sum of their squares).
    The fitted location and scale of the line (KNOWN bit 0 / 1: PAR holds the location / the scale): maximum likelihood's, but
    the normal scale's divisor is n - 1 when both are fitted; and the statistic of the line against them. Line 0 writes FITTED, the two values the others are drawn from: it runs in a stage
    of its own (FIRST 0), the others after it (FIRST 1)."""
    var n = p(q, 1)
    var line = t + p(q, 6)
    var simulated = line > 0
    var at = p(q, 0) + line * n
    var known = p(q, 2)
    var loc0 = D64_ZERO
    var scale0 = D64_ONE
    if simulated:
        loc0 = _get_d(f, p(q, 4))
        scale0 = _get_d(f, p(q, 4) + 2)
    var nn = dfrom_int(n)
    var least = _line_value[DIST](f, at, 0, simulated, loc0, scale0)
    var most = _line_value[DIST](f, at, n - 1, simulated, loc0, scale0)
    var mean = D64_ZERO
    for i in range(n):  # the line's values
        mean = dadd(mean, _line_value[DIST](f, at, i, simulated, loc0, scale0))
    mean = ddiv(mean, nn)
    var loc = _get_d(f, p(q, 3))
    var scale = _get_d(f, p(q, 3) + 2)
    var middle = mean
    comptime if DIST == SGD_LAPLACE:
        middle = dmul(D64_HALF, dadd(_line_value[DIST](f, at, (n - 1) // 2, simulated, loc0, scale0),
                                     _line_value[DIST](f, at, n // 2, simulated, loc0, scale0)))
    if (known & 1) == 0:
        comptime if DIST == SGD_EXPON:
            loc = least
        elif DIST == SGD_UNIFORM:
            # with a known scale the interval stands about the sample's middle (SciPy's uniform.fit)
            loc = least
            if (known & 2) != 0:
                loc = dsub(least, dmul(D64_HALF, dsub(scale, dsub(most, least))))
        else:
            loc = middle
    if (known & 2) == 0:
        comptime if DIST == SGD_EXPON:
            scale = dsub(mean, loc)
        elif DIST == SGD_UNIFORM:
            scale = dsub(most, loc)
        else:
            var s = D64_ZERO
            for i in range(n):  # the line's values
                var e = dsub(_line_value[DIST](f, at, i, simulated, loc0, scale0), loc)
                s = dadd(s, dmul(e, e) if DIST == SGD_NORM else dabs(e))
            comptime if DIST == SGD_NORM:
                # (SciPy's `_fit_norm`: about a fitted mean the divisor is n - 1, about a known one n)
                scale = dsqrt(ddiv(s, dfrom_int(n - 1) if (known & 1) == 0 else nn))
            else:
                scale = ddiv(s, nn)
    if not simulated:
        _put_d(f, p(q, 4), loc)
        _put_d(f, p(q, 4) + 2, scale)
    var r = D64_ZERO
    var sxy = D64_ZERO
    var syy = D64_ZERO
    var sxx = D64_ZERO
    var places = p(q, 7) + 2 * n
    comptime if WHICH == SGS_FILLIBEN:
        if not simulated:  # (they are of no line's values: line 0's stage forms them and every line reads them)
            var sy = D64_ZERO
            for i in range(n):  # the places (the medians' quantiles, and their mean)
                var g = _unit_quantile[DIST](_get_d(f, p(q, 7) + 2 * i))
                _put_d(f, places + 2 * i, g)
                sy = dadd(sy, g)
            sy = ddiv(sy, nn)
            for i in range(n):  # the places (each quantile about the mean, and the sum of their squares)
                var g = dsub(_get_d(f, places + 2 * i), sy)
                _put_d(f, places + 2 * i, g)
                syy = dadd(syy, dmul(g, g))
            _put_d(f, places + 2 * n, syy)
        syy = _get_d(f, places + 2 * n)
    for i in range(n):  # the line's values
        var x = _line_value[DIST](f, at, i, simulated, loc0, scale0)
        var z = ddiv(dsub(x, loc), scale)
        comptime if WHICH == SGS_AD:
            var other = ddiv(dsub(_line_value[DIST](f, at, n - 1 - i, simulated, loc0, scale0), loc), scale)
            r = dadd(r, dmul(ddiv(dfrom_int(2 * i + 1), nn), dadd(_unit_log_cdf[DIST](z), _unit_log_sf[DIST](other))))
        elif WHICH == SGS_KS:
            var c = _unit_cdf[DIST](z)
            r = dmax(r, dmax(dsub(ddiv(dfrom_int(i + 1), nn), c), dsub(c, ddiv(dfrom_int(i), nn))))
        elif WHICH == SGS_CVM:
            var e = dsub(ddiv(dfrom_int(2 * i + 1), dfrom_int(2 * n)), _unit_cdf[DIST](z))
            r = dadd(r, dmul(e, e))
        else:
            var e = dsub(x, mean)
            sxx = dadd(sxx, dmul(e, e))
            sxy = dadd(sxy, dmul(e, _get_d(f, places + 2 * i)))
    comptime if WHICH == SGS_AD:
        r = dsub(dneg(nn), r)
    elif WHICH == SGS_CVM:
        r = dadd(ddiv(D64_ONE, dfrom_int(12 * n)), r)
    elif WHICH == SGS_FILLIBEN:
        r = ddiv(ddiv(sxy, dsqrt(sxx)), dsqrt(syy))
    _put_d(f, p(q, 5) + 2 * line, r)


def sg_median_unit(t: Int, f: FP, q: IP):
    """q = [n, OUT]; t = place. The median of the t-th smallest of n uniform values: that of a beta distribution."""
    _put_d(f, p(q, 1) + 2 * t, d_betaincinv(dfrom_int(t + 1), dfrom_int(p(q, 0) - t), D64_HALF))


def sg_fit_fin_unit(t: Int, f: FP, q: IP):
    """q = [STATS, lines, LOW, PV]; t = 0. The Monte Carlo p-value of statistic 0 among the simulated ones: the share, the
    sample counted, of those at least as large (LOW: as small), within 2.2e-14 of it relative (SciPy's rule)."""
    var seen = _get_d(f, p(q, 0))
    var pv = D64_NAN
    if not disnan(seen):
        var slack = dabs(dmul(_dk[2.220446049250313e-14](), seen))
        var count = 1
        for r in range(1, p(q, 1)):  # the simulated lines
            var v = _get_d(f, p(q, 0) + 2 * r)
            if p(q, 2) != 0:
                if dle(v, dadd(seen, slack)):
                    count += 1
            elif dle(dsub(seen, slack), v):
                count += 1
        pv = ddiv(dfrom_int(count), dfrom_int(p(q, 1)))
    _put_d(f, p(q, 3), pv)


# ---------------------------------------------------------------- THE LAWS' LINES (lane w961a)
# goodness_of_fit of a law whose fit is no closed form of the line (every continuous law but the four above): the line's quantiles,
# likelihoods and tails are the law's own stages (x_prep/stats_ktests.mojo SK_DIST + the law, x_prep/stats_censored.mojo SX_LOGS +
# the law), over all lines at once; the units here read no law. Every line's fit is the search of `stats.<law>.fit`
# (x_prep/stats_search_step.mojo, one state a line), a round of all lines a round of the program.


def sg_line_prob_unit(t: Int, f: FP, q: IP):
    """q = [SORTED, V]; t = value: the probability (k + 1/2) / 2^24 of a draw k of 24 bits (`sg_draw_unit`), a float64 word."""
    _put_d(f, p(q, 1) + 2 * t, ddiv(dadd(dfrom_f32(ld(f, p(q, 0) + t)), D64_HALF), dfrom_int(16777216)))


def sg_line_start_unit(t: Int, f: FP, q: IP):
    """q = [SRC, WORDS, DST]; t = line WORDS + word: the WORDS float64 words at SRC into every line's place."""
    _put_d(f, p(q, 2) + 2 * t, _get_d(f, p(q, 0) + 2 * (t % p(q, 1))))


def sg_line_step_unit(t: Int, f: FP, q: IP):
    """q = [n, nb, REC, STATE, FREE, PLACES, LIMIT, ROW, STATES, RECORDS]; t = line: one step of the line's search
    (`sf_search_step_unit`'s words), its state STATES and its blocks' records RECORDS float32 words behind the line's before it."""
    sf_search_step_at(f, q, p(q, 3) + t * p(q, 8), p(q, 2) + t * p(q, 9))


def sg_line_row_unit(t: Int, f: FP, q: IP):
    """q = [STATE, FREE, PLACES, ROW, STATES, DST]; t = line: the parameter row its search ended at, the best vertex' words in the
    row of what is held; NaN for the scale where no point had a finite value (the line's statistic is then none)."""
    var state = p(q, 0) + t * p(q, 4)
    var free = p(q, 1)
    var wide = p(q, 3)
    var dst = p(q, 5) + 2 * wide * t
    var held = state + 2 * (sf_search_rows_at(free) + wide * sf_search_points(free))
    for j in range(wide):  # small-loop(a row's words)
        _put_d(f, dst + 2 * j, _get_d(f, held + 2 * j))
    var best = state + 2 * SF_SEARCH_HEAD
    for j in range(free):  # small-loop(over the free parameters: at most 6)
        _put_d(f, dst + 2 * ((p(q, 2) >> (3 * j)) & 7), _get_d(f, best + 2 * (1 + j)))
    if not dlt(_get_d(f, best), D64_INF):
        _put_d(f, dst + 6, D64_NAN)


@always_inline
def _line_stat[WHICH: Int](t: Int, f: FP, q: IP):
    """q = [LOGS, n, STATS]; t = line: the statistic of its n sorted values from the logarithms of the lower and the upper tail at each
    (two float64 words a value). Anderson and Darling's reads them themselves; the other two the distribution function
    e^(log F). NaN where a logarithm is."""
    var n = p(q, 1)
    var at = p(q, 0) + 4 * n * t
    var nn = dfrom_int(n)
    var r = D64_ZERO
    for i in range(n):  # the line's values
        var low = _get_d(f, at + 4 * i)
        if disnan(low):
            r = D64_NAN
            break
        comptime if WHICH == SGS_AD:
            r = dadd(r, dmul(ddiv(dfrom_int(2 * i + 1), nn), dadd(low, _get_d(f, at + 4 * (n - 1 - i) + 2))))
        elif WHICH == SGS_KS:
            var c = dexp(low)
            r = dmax(r, dmax(dsub(ddiv(dfrom_int(i + 1), nn), c), dsub(c, ddiv(dfrom_int(i), nn))))
        else:
            var e = dsub(ddiv(dfrom_int(2 * i + 1), dfrom_int(2 * n)), dexp(low))
            r = dadd(r, dmul(e, e))
    comptime if WHICH == SGS_AD:
        r = dsub(dneg(nn), r)
    elif WHICH == SGS_CVM:
        r = dadd(ddiv(D64_ONE, dfrom_int(12 * n)), r)
    _put_d(f, p(q, 2) + 2 * t, r)


# ---------------------------------------------------------------- the dispatch


@always_inline
def run_sg_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SG_CVM_FIN:
        sg_cvm_fin_unit(t, f, q)
    elif OP == SG_CVM2_SUM:
        sg_cvm2_sum_unit(t, f, q)
    elif OP == SG_CVM2_FIN:
        sg_cvm2_fin_unit(t, f, q)
    elif OP == SG_PATH_START:
        sg_path_start_unit(t, f, q)
    elif OP == SG_PATH_STEP:
        sg_path_step_unit(t, f, q)
    elif OP == SG_PATH_TAIL:
        sg_path_tail_unit(t, f, q)
    elif OP < SG_AK_HARM:
        _ak_sum[OP - SG_AK_SUM](t, f, q)
    elif OP == SG_AK_HARM:
        sg_ak_harm_unit(t, f, q)
    elif OP == SG_AK_G:
        sg_ak_g_unit(t, f, q)
    elif OP == SG_AK_FIN:
        sg_ak_fin_unit(t, f, q)
    elif OP == SG_ES_SCALE:
        sg_es_scale_unit(t, f, q)
    elif OP == SG_ES_MEAN:
        sg_es_mean_unit(t, f, q)
    elif OP == SG_ES_CROSS:
        sg_es_cross_unit(t, f, q)
    elif OP == SG_ES_FIN:
        sg_es_fin_unit(t, f, q)
    elif OP == SG_DRAW:
        sg_draw_unit(t, f, q)
    elif OP == SG_FIT_FIN:
        sg_fit_fin_unit(t, f, q)
    elif OP == SG_MEDIAN:
        sg_median_unit(t, f, q)
    elif OP == SG_ES_FOLD:
        sg_es_fold_unit(t, f, q)
    elif OP == SG_LINE_PROB:
        sg_line_prob_unit(t, f, q)
    elif OP == SG_LINE_START:
        sg_line_start_unit(t, f, q)
    elif OP == SG_LINE_STEP:
        sg_line_step_unit(t, f, q)
    elif OP == SG_LINE_ROW:
        sg_line_row_unit(t, f, q)
    elif OP >= SG_LINE_STAT:
        _line_stat[OP - SG_LINE_STAT](t, f, q)
    else:
        _fit_line[(OP - SG_FIT) // SGS_N, (OP - SG_FIT) % SGS_N](t, f, q)
