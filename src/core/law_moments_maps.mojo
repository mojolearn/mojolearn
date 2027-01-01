# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MOMENTS AND ENTROPIES OF THE 56 MAPS BY THEIR ROW NUMBERS, `MapMoments` (lane w803, 2026-12-23; core/contin_laws_moments.mojo
until lane w1434, 2027-01-01, which held every group's): `stat` (mean, variance, skewness, excess kurtosis), `raw` (E (loc + scale
z)^n) and `entropy` of core/law_moments.mojo's table. A row of core/contin_d64.mojo is core/law_moments_further.mojo's, a row from
LAW_INTEGRAL_FIRST on core/law_moments_last.mojo's. What follows holds for all of them.

CLOSED FORMS where the law has one that keeps its digits (SciPy's `_stats` and `_entropy`, and the gamma law's entropy
carried through a power). ELSEWHERE one rule: the mean of g(x) is the integral of g(x(p)) over the probability p, x(p) the law's
own quantile, each half measured from its own tail by the tanh-sinh rule p = p0 + (p1 - p0) s, s = 1 / (1 + e^(-pi sinh t)), at
the 150 nodes t = j / 16, -97 <= j <= 52 (`quantile_node`, the summaries' expect takes the same nodes). In t the integrand is
analytic for |Im t| < 1.1, so the rule errs by e^(-2 pi 1.1 16) of its size; left out is p below 1e-293 of the range, where a
tail p^(-1 / b) holds 1e-293^(1 - k / b) of the k-th moment: below 1e-14 while k is not within a twentieth of b, and within a
tenth of it the closed raw moments are taken (`near_end`). A central moment is the mean of (x - mean)^k, never a difference of raw ones. The piece is cut where a law's quantile has a corner
(`law_corner`: crystalball, laplace_asymmetric, trapezoid).

WHERE A MOMENT DOES NOT EXIST (`_reach`: the order each tail's moments end at): core/contin_moments.mojo's rule: +inf where
the positive side alone diverges, or either side at an even order, -inf where the negative side alone does at an odd one, NaN
where both do; a skewness or kurtosis whose own moment is not finite is NaN.

No state, no allocation, no launch.
"""
from std.memory import bitcast
from std.sys import is_defined
from core.contin_d64 import CONT_INVGAUSS, CONT_LOGNORM, CONT_VONMISES
from core.law_codes import (
    LAW_ALPHA, LAW_ANGLIT, LAW_ARCSINE, LAW_BETAPRIME, LAW_BRADFORD, LAW_BURR, LAW_BURR12, LAW_COSINE, LAW_CRYSTALBALL,
    LAW_DGAMMA, LAW_DWEIBULL, LAW_ERLANG, LAW_EXPONNORM, LAW_FATIGUELIFE, LAW_FOLDCAUCHY, LAW_FOLDNORM, LAW_GENGAMMA,
    LAW_GENHALFLOGISTIC, LAW_GENLOGISTIC, LAW_GENNORM, LAW_GIBRAT, LAW_HALFGENNORM, LAW_HALFLOGISTIC, LAW_HYPSECANT,
    LAW_INVWEIBULL, LAW_JF_SKEW_T, LAW_KAPPA3, LAW_KAPPA4, LAW_LAPLACE_ASYMMETRIC, LAW_LEVY, LAW_LEVY_L, LAW_LOGUNIFORM,
    LAW_LOMAX, LAW_MIELKE, LAW_MOYAL, LAW_NAKAGAMI, LAW_PEARSON3, LAW_RDIST, LAW_RECIPINVGAUSS, LAW_REL_BREITWIGNER,
    LAW_SEMICIRCULAR, LAW_SKEWCAUCHY, LAW_TRAPEZOID, LAW_TRUNCEXPON, LAW_TRUNCPARETO, LAW_TUKEYLAMBDA, LAW_VONMISES_LINE,
    LAW_WALD, LAW_WRAPCAUCHY, ST_MAPS_MORE,
)
from core.law_kinds import is_power_law, law_code
from core.law_maps import MapsOf, law_log_quantile
from core.law_maps_first import FirstMaps, _crystal_tail_mass, _crystal_whole, _exponnorm_part
from core.law_maps_more import MoreMaps, _trapezoid_height, breit_entropy, breit_mean, breit_var
from core.law_table import LawTable
from core.law_moments import (
    E_18, FOUR as _FOUR, LawMoments, SIX as _SIX, SIXTEENTH as _SIXTEENTH, THREE as _THREE, divergent, gamma_quotient, law_has_corner,
    near_end, quantile_place, raw_of_powers, stat_of_powers,
)
from core.law_words import _PEARSON_NORMAL, _burr_shapes
from core.quantile_nodes import QUANTILE_HIGH, QUANTILE_LOW, quantile_node
from core.contin_moments import (
    CONT_MEAN, CONT_SKEW, CONT_VAR, _excess, _ipow, _over_three_halves, cont_entropy, cont_raw_moment, cont_stat,
    d_entropy_g, log_moments_part, stat_of_logs,
)
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dsqrt, dneg, dabs, deq, dge, dgt, dlt, disnan, dfrom_int, dto_int,
)
from core.special_d64 import (
    sd_digamma, sd_erf, sd_expm1, sd_gammaln, sd_gammaln_pub, sd_log1mexp, sd_log1p, sd_ndtr,
)
from core.tails_d64 import _q, d_log_beta, d_log_gamma_ratio, d_log_ndtr, d_norm_logpdf

comptime _PI = UInt64(0x400921FB54442D18)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _LOG_4PI = bitcast[DType.uint64](Float64(2.5310242469692907))
comptime _LOG_2PI = bitcast[DType.uint64](Float64(1.8378770664093453))
comptime _SQRT_2PI = bitcast[DType.uint64](Float64(2.5066282746310002))
comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime _EULER = bitcast[DType.uint64](Float64(0.5772156649015329))
#: 28 sqrt(2) zeta(3) / pi^3, the skewness of the Moyal law
comptime _MOYAL_SKEW = bitcast[DType.uint64](Float64(1.535141590722906))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _E_18 = E_18
#: what the rule takes the mean of: (c0 + c1 x)^n, minus the log density, or (c0 + c1 (x - 1))^n of an `is_power_law` law, whose
#: large power makes it narrow about 1 (lane w831)
comptime _POWER = 0
comptime _ENTROPY = 1
comptime _FROM_ONE = 2


# ================================================================ the group's own reads by a row


@always_inline
def law_log_shape[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    comptime if law_code(DIST) < ST_MAPS_MORE:
        return MapsOf[FirstMaps].log_shape[law_code(DIST)](s1, s2, s3, D64_ZERO)
    else:
        return MapsOf[MoreMaps].log_shape[law_code(DIST)](s1, s2, s3, D64_ZERO)


@always_inline
def law_logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
    comptime if law_code(DIST) < ST_MAPS_MORE:
        return MapsOf[FirstMaps].logpdf_at[law_code(DIST)](x, s1, s2, s3, shape, D64_ZERO)
    else:
        return MapsOf[MoreMaps].logpdf_at[law_code(DIST)](x, s1, s2, s3, shape, D64_ZERO)


@always_inline
def _quantile_in[T: LawTable, DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    comptime if UPPER:
        return T.isf[law_code(DIST)](q, s1, s2, s3, D64_ZERO)
    else:
        return T.ppf[law_code(DIST)](q, s1, s2, s3, D64_ZERO)


@always_inline
def law_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """x whose lower tail (or, for UPPER, whose upper tail) is q, 0 < q < 1."""
    comptime if law_code(DIST) < ST_MAPS_MORE:
        return _quantile_in[MapsOf[FirstMaps], DIST, UPPER](q, s1, s2, s3)
    else:
        return _quantile_in[MapsOf[MoreMaps], DIST, UPPER](q, s1, s2, s3)


# ================================================================ the rule


@always_inline
def law_corner[DIST: Int, UPPER: Bool](k: Int, s1: D64, s2: D64) -> D64:
    """The lower (or UPPER) tail at corner k (0, 1) of the law's quantile, the smaller first; 0 for none."""
    comptime if DIST == LAW_CRYSTALBALL:
        if k == 1:
            return D64_ZERO
        var part = dmul(_SQRT_2PI, sd_ndtr(s1)) if UPPER else _crystal_tail_mass(s1, s2)
        return ddiv(part, _crystal_whole(s1, s2))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        if k == 1:
            return D64_ZERO
        var square = dmul(s1, s1)
        return ddiv(D64_ONE if UPPER else square, dadd(D64_ONE, square))
    elif DIST == LAW_TRAPEZOID:
        var half = dmul(D64_HALF, _trapezoid_height(s1, s2))
        var left = dmul(half, s1)
        var right = dmul(half, dsub(D64_ONE, s2))
        comptime if UPPER:
            return right if k == 0 else dsub(D64_ONE, left)
        else:
            return left if k == 0 else dsub(D64_ONE, right)
    else:
        return D64_ZERO


def _piece[DIST: Int, WHAT: Int, PAIR: Bool, UPPER: Bool](p0: D64, p1: D64, n: Int, c0: D64, c1: D64, s1: D64, s2: D64,
                                                         s3: D64, shape: D64) -> SIMD[DType.uint64, 2]:
    """The integral of (c0 + c1 x(p))^n, or of minus the log density at x(p), over [p0, p1] of the lower (or UPPER) tail, and
    for PAIR of the square beside it (n >= 2), at the rule's nodes."""
    var width = dsub(p1, p0)
    var total = D64_ZERO
    var square = D64_ZERO
    var mass = D64_ZERO
    for j in range(-QUANTILE_LOW, QUANTILE_HIGH + 1):  # small-loop(the rule's fixed nodes)
        var node = quantile_node(j)
        var weight = node[1]
        var x: D64
        comptime if WHAT == _FROM_ONE:
            x = sd_expm1(law_log_quantile[DIST, UPPER](quantile_place(p0, width, node[0]), s1, s2))
        else:
            x = law_quantile[DIST, UPPER](quantile_place(p0, width, node[0]), s1, s2, s3)
        mass = dadd(mass, weight)
        comptime if WHAT == _ENTROPY:
            var value = law_logpdf_at[DIST](x, s1, s2, s3, shape)
            if not deq(dabs(value), D64_INF):  # (a node rounded onto an end of the support adds nothing)
                total = dsub(total, dmul(weight, value))
        else:
            var f = dadd(c0, dmul(c1, x))
            comptime if PAIR:
                var f2 = dmul(f, f)
                square = dadd(square, dmul(weight, f2))
                total = dadd(total, dmul(weight, dmul(f2, _ipow(f, n - 2))))
            else:
                total = dadd(total, dmul(weight, _ipow(f, n)))
    var share = ddiv(width, mass)
    return SIMD[DType.uint64, 2](dmul(share, total), dmul(share, square))


@always_inline
def _half[DIST: Int, WHAT: Int, PAIR: Bool, UPPER: Bool](n: Int, c0: D64, c1: D64, s1: D64, s2: D64, s3: D64,
                                                        shape: D64) -> SIMD[DType.uint64, 2]:
    """`_piece` over a tail's [0, 1/2], cut at the law's corners."""
    comptime if law_has_corner(DIST):
        var at = D64_ZERO
        var total = D64_ZERO
        var square = D64_ZERO
        for k in range(3):  # small-loop(the pieces: at most three)
            var end = D64_HALF if k == 2 else law_corner[DIST, UPPER](k, s1, s2)
            if not (dgt(end, at) and not dgt(end, D64_HALF)):
                continue
            var part = _piece[DIST, WHAT, PAIR, UPPER](at, end, n, c0, c1, s1, s2, s3, shape)
            total = dadd(total, part[0])
            square = dadd(square, part[1])
            at = end
        return SIMD[DType.uint64, 2](total, square)
    else:
        return _piece[DIST, WHAT, PAIR, UPPER](D64_ZERO, D64_HALF, n, c0, c1, s1, s2, s3, shape)


@always_inline
def _rule[DIST: Int, WHAT: Int, PAIR: Bool](n: Int, c0: D64, c1: D64, s1: D64, s2: D64, s3: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 x)^n (and of the square), or the entropy: both halves of the probability."""
    var shape = law_log_shape[DIST](s1, s2, s3) if WHAT == _ENTROPY else D64_ZERO
    var low = _half[DIST, WHAT, PAIR, False](n, c0, c1, s1, s2, s3, shape)
    var high = _half[DIST, WHAT, PAIR, True](n, c0, c1, s1, s2, s3, shape)
    return SIMD[DType.uint64, 2](dadd(low[0], high[0]), dadd(low[1], high[1]))


# ================================================================ which moments exist


@always_inline
def _reach[DIST: Int, UPPER: Bool](s1: D64, s2: D64) -> D64:
    """The order from which the moments of the upper (or lower) tail diverge: b where the tail falls as |x|^-b, else +inf."""
    comptime if UPPER:
        comptime if DIST == LAW_ALPHA or DIST == LAW_FOLDCAUCHY or DIST == LAW_SKEWCAUCHY:
            return D64_ONE
        elif DIST == LAW_LEVY:
            return D64_HALF
        elif DIST == LAW_BETAPRIME or DIST == LAW_MIELKE:
            return s2
        elif DIST == LAW_BURR or DIST == LAW_LOMAX or DIST == LAW_INVWEIBULL or DIST == LAW_KAPPA3:
            return s1
        elif DIST == LAW_BURR12:
            return dmul(s1, s2)
        elif DIST == LAW_GENGAMMA:
            return dneg(dmul(s1, s2)) if dlt(s2, D64_ZERO) else D64_INF
        elif DIST == LAW_JF_SKEW_T:
            return dmul(D64_TWO, s2)
        elif DIST == LAW_KAPPA4:
            return dneg(ddiv(D64_ONE, s2)) if dlt(s2, D64_ZERO) else D64_INF
        elif DIST == LAW_REL_BREITWIGNER:
            return _THREE
        elif DIST == LAW_TUKEYLAMBDA:
            return dneg(ddiv(D64_ONE, s1)) if dlt(s1, D64_ZERO) else D64_INF
        else:
            return D64_INF
    else:
        comptime if DIST == LAW_SKEWCAUCHY:
            return D64_ONE
        elif DIST == LAW_LEVY_L:
            return D64_HALF
        elif DIST == LAW_CRYSTALBALL:
            return dsub(s2, D64_ONE)
        elif DIST == LAW_JF_SKEW_T:
            return dmul(D64_TWO, s1)
        elif DIST == LAW_KAPPA4:
            # h < 0 < k: the lower tail falls as |x|^(1 / (h k))
            return dneg(ddiv(D64_ONE, dmul(s1, s2))) if dlt(s1, D64_ZERO) and dgt(s2, D64_ZERO) else D64_INF
        elif DIST == LAW_TUKEYLAMBDA:
            return dneg(ddiv(D64_ONE, s1)) if dlt(s1, D64_ZERO) else D64_INF
        else:
            return D64_INF


def _raw_moment[DIST: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64) -> D64:
    """E (loc + scale z)^n."""
    comptime if DIST == LAW_GIBRAT:
        return cont_raw_moment[CONT_LOGNORM](order, D64_ONE, s2, s3, loc, scale)
    elif DIST == LAW_WALD:
        return cont_raw_moment[CONT_INVGAUSS](order, D64_ONE, s2, s3, loc, scale)
    elif DIST == LAW_VONMISES_LINE:
        return cont_raw_moment[CONT_VONMISES](order, s1, s2, s3, loc, scale)
    else:
        var n = dto_int(order)
        if n == 0:
            return D64_ONE
        var none = divergent[MapMoments, DIST](n, s1, s2, s3)
        if not deq(none, D64_ZERO):
            return none
        comptime if DIST == LAW_REL_BREITWIGNER:
            # (lane w866) closed: the mean, and E x^2 = rho sqrt(1 + rho^2); from the third on they do not exist (above)
            var m1 = breit_mean(s1)
            if n == 1:
                return dadd(loc, dmul(scale, m1))
            var m2 = dmul(s1, dsqrt(dadd(D64_ONE, dmul(s1, s1))))
            var cross = dmul(dmul(D64_TWO, dmul(loc, scale)), m1)
            return dadd(dadd(dmul(loc, loc), cross), dmul(dmul(scale, scale), m2))
        comptime if _has_powers(DIST):
            if near_end[MapMoments, DIST](n, s1, s2, s3):
                return raw_of_powers[MapMoments, DIST](n, loc, scale, s1, s2, s3, s4)
        return _rule[DIST, _POWER, False](n, loc, scale, s1, s2, s3)[0]


# ================================================================ mean, variance, skewness, kurtosis


def _is_even(dist: Int) -> Bool:
    """(compile time) The law is symmetric about 0 at every shape and has all its moments (`_even_stat`)."""
    return (dist == LAW_ANGLIT or dist == LAW_COSINE or dist == LAW_DGAMMA or dist == LAW_DWEIBULL or dist == LAW_GENNORM
            or dist == LAW_HYPSECANT or dist == LAW_RDIST or dist == LAW_SEMICIRCULAR)


def _by_rule[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The variance, skewness or excess kurtosis from the central moments, about the mean (of a power law the mean of x - 1)."""
    comptime WHAT = _FROM_ONE if is_power_law(DIST) else _POWER
    var mean: D64
    comptime if is_power_law(DIST):
        mean = _rule[DIST, _FROM_ONE, False](1, D64_ZERO, D64_ONE, s1, s2, s3)[0]
    else:
        mean = _law_mean[DIST](s1, s2, s3)
    comptime if WHICH == CONT_VAR:
        return _rule[DIST, WHAT, False](2, dneg(mean), D64_ONE, s1, s2, s3)[0]
    elif WHICH == CONT_SKEW:
        var both = _rule[DIST, WHAT, True](3, dneg(mean), D64_ONE, s1, s2, s3)
        return _over_three_halves(both[0], both[1])
    else:
        var both = _rule[DIST, WHAT, True](4, dneg(mean), D64_ONE, s1, s2, s3)
        return _excess(both[0], both[1])


# ---------------------------------------------------------------- the closed raw moments (core/law_moments.mojo `near_end`)


def _has_powers(dist: Int) -> Bool:
    """(compile time) `_power_moment` has the law's raw moments in closed form."""
    return (dist == LAW_LOMAX or dist == LAW_BETAPRIME or dist == LAW_BURR or dist == LAW_MIELKE or dist == LAW_BURR12
            or dist == LAW_INVWEIBULL or dist == LAW_KAPPA3 or dist == LAW_KAPPA4 or dist == LAW_GENGAMMA
            or dist == LAW_JF_SKEW_T or dist == LAW_TUKEYLAMBDA or dist == LAW_CRYSTALBALL)


def _crystal_power(k: Int, beta: D64, m: D64) -> D64:
    """crystalball's E x^k, k < m - 1: over the power tail, x = B - y with B = m / beta - beta and y from Y = m / beta on, it is
    e^(-beta^2 / 2) Y sum_i C(k, i) B^(k - i) (-Y)^i / (m - 1 - i); over the normal part the recurrence N_k = (k - 1) N_(k - 2) +
    (-beta)^(k - 1) e^(-beta^2 / 2)."""
    var edge = dexp(dneg(dmul(D64_HALF, dmul(beta, beta))))
    var y = ddiv(m, beta)
    var base = dsub(y, beta)
    var tail = D64_ZERO
    var weight = D64_ONE  # C(k, i) (-Y)^i
    for i in range(k + 1):  # small-loop(the binomial's terms)
        tail = dadd(tail, ddiv(dmul(weight, _ipow(base, k - i)), dsub(dsub(m, D64_ONE), dfrom_int(i))))
        weight = ddiv(dmul(dmul(weight, dneg(y)), dfrom_int(k - i)), dfrom_int(i + 1))
    tail = dmul(dmul(edge, y), tail)
    var last = D64_ZERO
    var core = dmul(_SQRT_2PI, sd_ndtr(beta))
    var power = D64_ONE  # (-beta)^(j - 1)
    for j in range(1, k + 1):  # small-loop(the recurrence)
        var next_ = dadd(dmul(dfrom_int(j - 1), last), dmul(power, edge))
        last = core
        core = next_
        power = dmul(power, dneg(beta))
    return ddiv(dadd(tail, core), _crystal_whole(beta, m))


#: -D MOJOLEARN_CORE_FAST_TUKEY_LOG_BETA (default off, no A/B yet: docs/plans/OPEN_WORK_0.9.2.md section G): the Tukey lambda law's
#: moments by core/tails_d64.mojo `d_log_beta`, which costs a max, a min and up to ten steps of a recurrence more for each
#: term. Its arguments are between 0 and 1 here (`near_end`), where three log-gammas keep their digits.
comptime TUKEY_ONE_LOG_BETA = is_defined["MOJOLEARN_CORE_FAST_TUKEY_LOG_BETA"]()


@always_inline
def _tukey_log_beta(a: D64, b: D64) -> D64:
    comptime if TUKEY_ONE_LOG_BETA:
        return d_log_beta(a, b)
    else:
        return dsub(dadd(sd_gammaln(a), sd_gammaln(b)), sd_gammaln(dadd(a, b)))


def _kappa4_factor(s: D64, h: D64) -> D64:
    """kappa4's E t^s, its lower tail (1 - h t)^(1 / h): h^(-s - 1) B(1 + s, 1 / h), Gamma(1 + s) at h = 0, and for h < 0
    |h|^(-s - 1) B(1 + s, 1 / |h| - s)."""
    var up = dadd(D64_ONE, s)
    if deq(h, D64_ZERO):
        return dexp(sd_gammaln(up))
    var size = dabs(h)
    var other = ddiv(D64_ONE, size) if dgt(h, D64_ZERO) else dsub(ddiv(D64_ONE, size), s)
    return dexp(dsub(d_log_beta(up, other), dmul(up, dlog(size))))


def _power_moment[DIST: Int](k: Int, s1: D64, s2: D64) -> D64:
    """E x^k in closed form, k >= 1 below the order where it ends."""
    var kk = dfrom_int(k)
    comptime if DIST == LAW_LOMAX or DIST == LAW_BETAPRIME:
        # k! / ((c - 1) .. (c - k)), and a .. (a + k - 1) / ((b - 1) .. (b - k))
        var r = D64_ONE
        for i in range(k):  # small-loop(the order's factors)
            var top = dfrom_int(i + 1) if DIST == LAW_LOMAX else dadd(s1, dfrom_int(i))
            r = dmul(r, ddiv(top, dsub(s1 if DIST == LAW_LOMAX else s2, dfrom_int(i + 1))))
        return r
    elif DIST == LAW_BURR or DIST == LAW_MIELKE or DIST == LAW_KAPPA3:
        # Gamma(d + k / c) Gamma(1 - k / c) / Gamma(d); kappa3 is a^(1 / a) times burr's at (a, 1 / a)
        var c = s1 if DIST != LAW_MIELKE else s2
        var d = ddiv(D64_ONE, s1) if DIST == LAW_KAPPA3 else (ddiv(s1, s2) if DIST == LAW_MIELKE else s2)
        var t = ddiv(kk, c)
        var level = dsub(dadd(sd_gammaln(dadd(d, t)), sd_gammaln(dsub(D64_ONE, t))), sd_gammaln(d))
        comptime if DIST == LAW_KAPPA3:
            level = dadd(level, dmul(t, dlog(s1)))
        return dexp(level)
    elif DIST == LAW_BURR12:
        var t = ddiv(kk, s1)
        return dexp(dsub(dadd(sd_gammaln(dadd(D64_ONE, t)), sd_gammaln(dsub(s2, t))), sd_gammaln(s2)))
    elif DIST == LAW_INVWEIBULL:
        return dexp(sd_gammaln(dsub(D64_ONE, ddiv(kk, s1))))
    elif DIST == LAW_GENGAMMA:
        return gamma_quotient(dadd(s1, ddiv(kk, s2)), s1)
    elif DIST == LAW_KAPPA4:
        # x = (1 - t^k) / k
        var total = D64_ZERO
        var weight = D64_ONE  # C(k, j) (-1)^j
        for j in range(k + 1):  # small-loop(the binomial's terms)
            total = dadd(total, dmul(weight, _kappa4_factor(dmul(dfrom_int(j), s2), s1)))
            weight = dneg(ddiv(dmul(weight, dfrom_int(k - j)), dfrom_int(j + 1)))
        return ddiv(total, _ipow(s2, k))
    elif DIST == LAW_JF_SKEW_T:
        # x = sqrt(a + b) (r^(1/2) - r^(-1/2)) / 2, r betaprime: E r^h = Gamma(a + h) Gamma(b - h) / (Gamma(a) Gamma(b))
        var base = dadd(sd_gammaln(s1), sd_gammaln(s2))
        var total = D64_ZERO
        var weight = D64_ONE  # C(k, j) (-1)^j
        for j in range(k + 1):  # small-loop(the binomial's terms)
            var h = dmul(D64_HALF, dfrom_int(k - 2 * j))
            var level = dsub(dadd(sd_gammaln(dadd(s1, h)), sd_gammaln(dsub(s2, h))), base)
            total = dadd(total, dmul(weight, dexp(level)))
            weight = dneg(ddiv(dmul(weight, dfrom_int(k - j)), dfrom_int(j + 1)))
        return dmul(total, _ipow(dmul(D64_HALF, dsqrt(dadd(s1, s2))), k))
    elif DIST == LAW_TUKEYLAMBDA:
        # (p^l - (1 - p)^l)^k / l^k: 0 at an odd k, else sum_j C(k, j) (-1)^j B(1 + (k - j) l, 1 + j l)
        if k % 2 == 1:
            return D64_ZERO
        var total = D64_ZERO
        var weight = D64_ONE
        for j in range(k + 1):  # small-loop(the binomial's terms)
            var one = dadd(D64_ONE, dmul(dfrom_int(k - j), s1))
            total = dadd(total, dmul(weight, dexp(_tukey_log_beta(one, dadd(D64_ONE, dmul(dfrom_int(j), s1))))))
            weight = dneg(ddiv(dmul(weight, dfrom_int(k - j)), dfrom_int(j + 1)))
        return ddiv(total, _ipow(s1, k))
    else:
        comptime assert DIST == LAW_CRYSTALBALL, "a law without closed raw moments"
        return _crystal_power(k, s1, s2)


def _half_power_mean(t: D64) -> D64:
    """E e^(-t W) of the half logistic W, the integral of 2 v^t / (1 + v)^2 over v in (0, 1): with (1 + v)^-2 = sum_m (m + 1) q^m / 4,
    q = (1 - v) / 2, it is half the sum of (m + 1) m! 2^-m / ((t + 1) .. (t + m + 1)), positive terms that at least halve."""
    var term = ddiv(D64_ONE, dadd(t, D64_ONE))
    var total = term
    for m in range(2, 66):  # small-loop(the series' terms of one scalar: at most sixty)
        term = ddiv(dmul(term, dfrom_int(m)), dmul(D64_TWO, dadd(t, dfrom_int(m))))
        total = dadd(total, term)
        if not dgt(term, dmul(_E_18, total)):
            break
    return dmul(D64_HALF, total)


def _steep_half_logistic[WHICH: Int](c: D64) -> D64:
    """genhalflogistic's mean, variance, skewness and excess kurtosis at c >= 1 (lane w867): x = (1 - Y) / c, Y = e^(-c W), whose raw
    moments are closed (`_half_power_mean`) and of the order 1 / c, so their differences lose nothing. The rule over the
    probability has a quantile that turns within 1 / c of the end there, and left 3e-11 of the variance at c = 1000."""
    var m1 = _half_power_mean(c)
    comptime if WHICH == CONT_MEAN:
        return ddiv(dsub(D64_ONE, m1), c)
    else:
        var sq = dmul(m1, m1)
        var m2 = _half_power_mean(dmul(D64_TWO, c))
        var square = dsub(m2, sq)
        comptime if WHICH == CONT_VAR:
            return ddiv(ddiv(square, c), c)
        else:
            var m3 = _half_power_mean(dmul(_THREE, c))
            comptime if WHICH == CONT_SKEW:
                var third = dadd(dsub(m3, dmul(dmul(_THREE, m1), m2)), dmul(D64_TWO, dmul(m1, sq)))
                return dneg(_over_three_halves(third, square))
            else:
                var fourth = dsub(_half_power_mean(dmul(_FOUR, c)), dmul(dmul(_FOUR, m1), m3))
                fourth = dadd(fourth, dsub(dmul(dmul(_SIX, sq), m2), dmul(_THREE, dmul(sq, sq))))
                return _excess(fourth, square)


def _stat[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """The standardized law's mean, variance, skewness or excess kurtosis (WHICH), parameters in their domain."""
    comptime MEAN = WHICH == CONT_MEAN
    comptime VAR = WHICH == CONT_VAR
    comptime SKEW = WHICH == CONT_SKEW
    comptime if DIST == LAW_GIBRAT:
        return cont_stat[CONT_LOGNORM, WHICH](D64_ONE, s2, s3)
    elif DIST == LAW_WALD:
        return cont_stat[CONT_INVGAUSS, WHICH](D64_ONE, s2, s3)
    elif DIST == LAW_VONMISES_LINE:
        return cont_stat[CONT_VONMISES, WHICH](s1, s2, s3)
    elif DIST == LAW_ERLANG:
        comptime if MEAN or VAR:
            return s1
        else:
            return ddiv(D64_TWO, dsqrt(s1)) if SKEW else ddiv(_SIX, s1)
    elif DIST == LAW_PEARSON3:
        comptime if MEAN:
            return D64_ZERO
        elif VAR:
            return D64_ONE
        else:
            return s1 if SKEW else dmul(_THREE_HALVES, dmul(s1, s1))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        var back = ddiv(D64_ONE, s1)
        var k2 = dmul(s1, s1)
        var k4 = dmul(k2, k2)
        comptime if MEAN:
            return dsub(back, s1)
        elif VAR:
            return dadd(dmul(back, back), k2)
        elif SKEW:
            return dmul(D64_TWO, _over_three_halves(dsub(D64_ONE, dmul(k4, k2)), dadd(D64_ONE, k4)))
        else:
            var square = dadd(D64_ONE, k4)
            return dmul(_SIX, ddiv(dadd(D64_ONE, dmul(k4, k4)), dmul(square, square)))
    elif DIST == LAW_EXPONNORM:
        var k2 = dmul(s1, s1)
        var square = dadd(D64_ONE, k2)
        comptime if MEAN:
            return s1
        elif VAR:
            return square
        elif SKEW:
            return _over_three_halves(dmul(D64_TWO, dmul(s1, k2)), square)
        else:
            var share = ddiv(k2, square)
            return dmul(_SIX, dmul(share, share))
    elif DIST == LAW_FATIGUELIFE:
        var c2 = dmul(s1, s1)
        var den = dadd(dmul(dfrom_int(5), c2), _FOUR)
        comptime if MEAN:
            return dadd(D64_ONE, dmul(D64_HALF, c2))
        elif VAR:
            return ddiv(dmul(c2, den), _FOUR)
        elif SKEW:
            return _over_three_halves(dmul(dmul(_FOUR, s1), dadd(dmul(dfrom_int(11), c2), _SIX)), den)
        else:
            var top = dmul(dmul(_SIX, c2), dadd(dmul(dfrom_int(93), c2), dfrom_int(40)))
            return ddiv(top, dmul(den, den))
    elif DIST == LAW_MOYAL:
        comptime if MEAN:
            return dadd(_EULER, _LN2)
        elif VAR:
            return dmul(D64_HALF, dmul(_PI, _PI))
        else:
            return _MOYAL_SKEW if SKEW else _FOUR
    elif DIST == LAW_ARCSINE:
        comptime if MEAN:
            return D64_HALF
        elif VAR:
            return _q(1, 8)
        else:
            return D64_ZERO if SKEW else dneg(_THREE_HALVES)
    elif _is_even(DIST):
        comptime if MEAN or SKEW:
            return D64_ZERO
        else:
            return _even_stat[DIST, WHICH](s1)
    else:
        var none = divergent[MapMoments, DIST](WHICH, s1, s2, s3)
        comptime if MEAN:
            if not deq(none, D64_ZERO):
                return none
        elif VAR:
            if not deq(none, D64_ZERO):
                return D64_NAN if disnan(divergent[MapMoments, DIST](1, s1, s2, s3)) else D64_INF
        else:
            if not deq(none, D64_ZERO):
                return D64_NAN
        comptime if DIST == LAW_TUKEYLAMBDA and (MEAN or SKEW):
            return D64_ZERO
        elif DIST == LAW_WRAPCAUCHY and (MEAN or SKEW):
            return _PI if MEAN else D64_ZERO
        elif DIST == LAW_REL_BREITWIGNER and VAR:
            return breit_var(s1)  # (its skewness and kurtosis do not exist: answered above)
        else:
            comptime if DIST == LAW_GENHALFLOGISTIC:
                if dge(s1, D64_ONE):
                    return _steep_half_logistic[WHICH](s1)
            comptime if _has_powers(DIST):
                if near_end[MapMoments, DIST](WHICH, s1, s2, s3):
                    return stat_of_powers[MapMoments, DIST, WHICH](s1, s2, s3, s4)
            comptime if not MEAN and (DIST == LAW_HALFGENNORM or DIST == LAW_GENGAMMA):
                # x = g^t of the gamma law a, E x^k = Gamma(a + k t) / Gamma(a), where the power leaves the float64 range (lane w834)
                var t = ddiv(D64_ONE, s1 if DIST == LAW_HALFGENNORM else s2)
                var a = t if DIST == LAW_HALFGENNORM else s1
                if dge(t, _TEN):
                    var base = sd_gammaln(a)
                    var levels = SIMD[DType.uint64, 4](
                        dsub(sd_gammaln(dadd(a, t)), base), dsub(sd_gammaln(dadd(a, dmul(D64_TWO, t))), base),
                        dsub(sd_gammaln(dadd(a, dmul(_THREE, t))), base), dsub(sd_gammaln(dadd(a, dmul(_FOUR, t))), base))
                    if log_moments_part(levels):
                        return stat_of_logs[WHICH](levels)
            comptime if MEAN:
                return _law_mean[DIST](s1, s2, s3)
            else:
                return _by_rule[DIST, WHICH](s1, s2, s3)


@always_inline
def _law_mean[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The mean of a law that has one: closed for foldnorm, halflogistic, betaprime, mielke, recipinvgauss, tukeylambda and
    wrapcauchy, else the rule's."""
    comptime if DIST == LAW_FOLDNORM:
        return dadd(dmul(D64_TWO, dexp(d_norm_logpdf(s1))), dmul(s1, sd_erf(ddiv(s1, _SQRT2))))
    elif DIST == LAW_HALFLOGISTIC:
        return dmul(D64_TWO, _LN2)
    elif DIST == LAW_BETAPRIME:
        return ddiv(s1, dsub(s2, D64_ONE))
    elif DIST == LAW_RECIPINVGAUSS:
        return dadd(D64_ONE, ddiv(D64_ONE, s1))
    elif DIST == LAW_TUKEYLAMBDA:
        return D64_ZERO
    elif DIST == LAW_WRAPCAUCHY:
        return _PI
    elif DIST == LAW_REL_BREITWIGNER:
        return breit_mean(s1)
    elif DIST == LAW_MIELKE:
        # Gamma(d + 1 / s) Gamma(1 - 1 / s) / Gamma(d), d = k / s: `_power_moment`'s, the quotient of the two by its own form at a large d
        # (lane w868: the rule leaves p below 1e-293 out, 3e-12 of the mean at s = 2.01)
        var t = ddiv(D64_ONE, s2)
        return dexp(dadd(d_log_gamma_ratio(ddiv(s1, s2), t), sd_gammaln_pub(dsub(D64_ONE, t))))
    else:
        return _rule[DIST, _POWER, False](1, D64_ZERO, D64_ONE, s1, s2, s3)[0]


def _even_stat[DIST: Int, WHICH: Int](s1: D64) -> D64:
    """The variance or excess kurtosis of a law symmetric about 0, in closed form."""
    comptime VAR = WHICH == CONT_VAR
    var p2 = dmul(_PI, _PI)
    comptime if DIST == LAW_ANGLIT:
        comptime if VAR:
            return dsub(ddiv(p2, dfrom_int(16)), D64_HALF)
        else:
            var low = dsub(p2, dfrom_int(8))
            return ddiv(dmul(dneg(D64_TWO), dsub(dmul(p2, p2), dfrom_int(96))), dmul(low, low))
    elif DIST == LAW_COSINE:
        comptime if VAR:
            return dsub(ddiv(p2, _THREE), D64_TWO)
        else:
            var low = dsub(p2, _SIX)
            var top = dmul(dneg(_SIX), dsub(dmul(p2, p2), dfrom_int(90)))
            return ddiv(top, dmul(dfrom_int(5), dmul(low, low)))
    elif DIST == LAW_HYPSECANT:
        return ddiv(p2, _FOUR) if VAR else D64_TWO
    elif DIST == LAW_SEMICIRCULAR:
        return _q(1, 4) if VAR else dneg(D64_ONE)
    elif DIST == LAW_RDIST:
        return ddiv(D64_ONE, dadd(s1, D64_ONE)) if VAR else dneg(ddiv(_SIX, dadd(s1, _THREE)))
    elif DIST == LAW_DGAMMA:
        var square = dmul(s1, dadd(s1, D64_ONE))
        comptime if VAR:
            return square
        else:
            return dsub(ddiv(dmul(dadd(s1, D64_TWO), dadd(s1, _THREE)), square), _THREE)
    elif DIST == LAW_DWEIBULL:
        var square = sd_gammaln(dadd(D64_ONE, ddiv(D64_TWO, s1)))
        comptime if VAR:
            return dexp(square)
        else:
            # (the quotient over its logarithm: at a small c both moments pass the float64 range, their quotient does not: lane w831)
            var fourth = sd_gammaln(dadd(D64_ONE, ddiv(_FOUR, s1)))
            return dsub(dexp(dsub(fourth, dmul(D64_TWO, square))), _THREE)
    else:
        # gennorm: E |x|^k = Gamma((k + 1) / beta) / Gamma(1 / beta)
        var one = ddiv(D64_ONE, s1)
        comptime if VAR:
            return gamma_quotient(ddiv(_THREE, s1), one)
        else:
            var square = sd_gammaln(ddiv(_THREE, s1))
            var fourth = dadd(sd_gammaln(ddiv(dfrom_int(5), s1)), sd_gammaln(one))
            return dsub(dexp(dsub(fourth, dmul(D64_TWO, square))), _THREE)


# ================================================================ the entropy


def _exponnorm_entropy(scale: D64) -> D64:
    """exponnorm's at K = `scale` (lane w867: the rule over the probability left 5e-10 of it at K = 1000, whose density rises within a
    thousandth of its length). With h = 1 / K and Q = h e^(h^2 / 2 - h x) Phi(x - h) the density, -log Q is log K - h^2 / 2 + h x -
    log Phi(x - h), of which h x has the mean 1 and the last one is lost past x = h + 9: only that is integrated, for an h up to
    4; past it, where h^2 / 2 would cancel, -log Q itself, for Q has then fallen by e^-48 at x = 16. Both integrands are analytic to
    2.8 from the line (Phi's first zero) and fall as the normal density: the trapezoid rule of step 1/8 over [-12, 16]."""
    var h = ddiv(D64_ONE, scale)
    var log_scale = dlog(scale)
    var wide = not dgt(h, _FOUR)
    var total = D64_ZERO
    for j in range(-96, 129):  # small-loop(the rule's fixed nodes)
        var x = dmul(_EIGHTH, dfrom_int(j))
        var part = _exponnorm_part(x, h)
        var level = d_log_ndtr(dsub(x, h)) if wide else dsub(part, log_scale)
        total = dsub(total, dmul(dexp(dsub(part, log_scale)), level))
    total = dmul(_EIGHTH, total)
    if wide:
        return dadd(total, dadd(D64_ONE, dsub(log_scale, dmul(D64_HALF, dmul(h, h)))))
    return total


def _entropy[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The standardized differential entropy (nats), parameters in their domain."""
    comptime if DIST == LAW_GIBRAT:
        return cont_entropy[CONT_LOGNORM](D64_ONE, s2, s3)
    elif DIST == LAW_WALD:
        return cont_entropy[CONT_INVGAUSS](D64_ONE, s2, s3)
    elif DIST == LAW_VONMISES_LINE:
        return cont_entropy[CONT_VONMISES](s1, s2, s3)
    elif DIST == LAW_ANGLIT:
        return dsub(D64_ONE, _LN2)
    elif DIST == LAW_ARCSINE:
        return dsub(_LOG_PI, dmul(D64_TWO, _LN2))
    elif DIST == LAW_JF_SKEW_T:
        # u = r / (1 + r) is beta(a, b) and the density u^(a + 1/2) (1 - u)^(b + 1/2) 4 / (sqrt(a + b) B(a, b)): the beta law's entropy
        # with half an order more on either side, g as `d_entropy_g` (lane w868: at small shapes the odds leave the float64 range)
        var both = dadd(s1, s2)
        var g = dsub(dadd(d_entropy_g(s1), d_entropy_g(s2)), d_entropy_g(both))
        var psi = dsub(dmul(D64_TWO, sd_digamma(both)), dmul(_THREE_HALVES, dadd(sd_digamma(s1), sd_digamma(s2))))
        return dadd(dadd(g, psi), dsub(dmul(D64_HALF, dlog(both)), dmul(D64_TWO, _LN2)))
    elif DIST == LAW_BETAPRIME:
        # log B(a, b) - (a - 1) psi(a) - (b + 1) psi(b) + (a + b) psi(a + b), from g (lane w867: the rule's nodes at a small a have
        # quantiles below the float64 range: -156 for -994 at a = 0.001)
        var both = dadd(s1, s2)
        var head = dsub(dadd(d_entropy_g(s1), d_entropy_g(s2)), d_entropy_g(both))
        return dadd(head, dsub(sd_digamma(both), dmul(D64_TWO, sd_digamma(s2))))
    elif DIST == LAW_BRADFORD:
        var k = sd_log1p(s1)
        return dsub(dmul(D64_HALF, k), dlog(ddiv(s1, k)))
    elif DIST == LAW_BURR or DIST == LAW_MIELKE:
        # x^c is betaprime at (d, 1): E log(1 + x^-c) = 1 / d and E log x = (psi(d) + gamma) / c, so with psi(d) + 1 / d = psi(d + 1)
        # it is 1 + gamma + psi(d + 1) + (psi(d) + gamma) / c - log(c d) (lane w867, as betaprime's; mielke at c = s, d = k / s, lane w868)
        var cd = _burr_shapes[DIST](s1, s2)
        var head = dadd(dadd(D64_ONE, _EULER), sd_digamma(dadd(cd[1], D64_ONE)))
        head = dadd(head, ddiv(dadd(sd_digamma(cd[1]), _EULER), cd[0]))
        return dsub(head, dadd(dlog(cd[0]), dlog(cd[1])))
    elif DIST == LAW_COSINE:
        return dsub(_LOG_4PI, D64_ONE)
    elif DIST == LAW_CRYSTALBALL:
        # log of the normalizer W and the mean of what the density's exponent is: x^2 / 2 over the normal part, whose integral is
        # (sqrt(2 pi) Phi(beta) - beta e^(-beta^2 / 2)) / 2, and beta^2 / 2 + m log(1 + u) over the power's, log(1 + u) exponential
        # there at the rate m - 1 (lane w867: the rule left out nearly all of a tail that ends at m = 1)
        var tail = _crystal_tail_mass(s1, s2)
        var whole = _crystal_whole(s1, s2)
        var square = dmul(D64_HALF, dmul(s1, s1))
        var core = dmul(D64_HALF, dsub(dmul(_SQRT_2PI, sd_ndtr(s1)), dmul(s1, dexp(dneg(square)))))
        var far = dadd(square, ddiv(s2, dsub(s2, D64_ONE)))
        return dadd(dlog(whole), dadd(ddiv(core, whole), dmul(ddiv(tail, whole), far)))
    elif DIST == LAW_EXPONNORM:
        return _exponnorm_entropy(s1)
    elif DIST == LAW_DGAMMA:
        return dadd(d_entropy_g(s1), _LN2)
    elif DIST == LAW_DWEIBULL:
        return dadd(dadd(dsub(dmul(_EULER, dsub(D64_ONE, ddiv(D64_ONE, s1))), dlog(s1)), D64_ONE), _LN2)
    elif DIST == LAW_ERLANG:
        return d_entropy_g(s1)
    elif DIST == LAW_FOLDCAUCHY:
        # log(4 pi) + log(r / (1 + r)), r = sqrt(1 + c^2): under a Cauchy law about c the mean of log((x - b)^2 + a^2) is
        # log((c - b)^2 + (1 + a)^2), and the density is 2 (x^2 + r^2) / (pi (1 + (x - c)^2) (1 + (x + c)^2))
        var r = dsqrt(dadd(D64_ONE, dmul(s1, s1)))
        return dadd(_LOG_4PI, dlog(ddiv(r, dadd(D64_ONE, r))))
    elif DIST == LAW_GENGAMMA:
        # the gamma law's through y = x^c: + (1 / c - 1) psi(a) - log |c|
        return dsub(dadd(d_entropy_g(s1), dmul(dsub(ddiv(D64_ONE, s2), D64_ONE), sd_digamma(s1))), dlog(dabs(s2)))
    elif DIST == LAW_NAKAGAMI:
        # gengamma's at c = 2, over sqrt(nu)
        var head = dsub(d_entropy_g(s1), dmul(D64_HALF, sd_digamma(s1)))
        return dsub(dsub(head, _LN2), dmul(D64_HALF, dlog(s1)))
    elif DIST == LAW_GENNORM or DIST == LAW_HALFGENNORM:
        var one = ddiv(D64_ONE, s1)
        var r = dsub(dadd(one, sd_gammaln(one)), dlog(s1))
        return dadd(r, _LN2) if DIST == LAW_GENNORM else r
    elif DIST == LAW_HALFLOGISTIC:
        return dsub(D64_TWO, _LN2)
    elif DIST == LAW_GENHALFLOGISTIC:
        return dsub(D64_TWO, dmul(dadd(dmul(D64_TWO, s1), D64_ONE), _LN2))
    elif DIST == LAW_GENLOGISTIC:
        return dadd(dsub(dadd(sd_digamma(dadd(s1, D64_ONE)), _EULER), dlog(s1)), D64_ONE)
    elif DIST == LAW_HYPSECANT:
        return _LOG_2PI
    elif DIST == LAW_INVWEIBULL:
        return dsub(dadd(dadd(D64_ONE, _EULER), ddiv(_EULER, s1)), dlog(s1))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        return dadd(D64_ONE, dlog(dadd(s1, ddiv(D64_ONE, s1))))
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        # (1 + 3 gamma + log(16 pi)) / 2
        var top = dadd(dadd(D64_ONE, dmul(_THREE, _EULER)), dadd(_LOG_4PI, dmul(D64_TWO, _LN2)))
        return dmul(D64_HALF, top)
    elif DIST == LAW_LOGUNIFORM:
        # the mean of log x, and minus the density's constant
        return dsub(dmul(D64_HALF, dadd(dlog(s1), dlog(s2))), law_log_shape[DIST](s1, s2, s3))
    elif DIST == LAW_LOMAX:
        return dsub(dadd(D64_ONE, ddiv(D64_ONE, s1)), dlog(s1))
    elif DIST == LAW_MOYAL:
        return dadd(dmul(D64_HALF, dadd(dadd(_EULER, _LN2), D64_ONE)), _LOG_SQRT_2PI)
    elif DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return dadd(_LOG_SQRT_2PI, D64_HALF)
        return dsub(d_entropy_g(ddiv(_FOUR, dmul(s1, s1))), dsub(_LN2, dlog(dabs(s1))))
    elif DIST == LAW_RDIST:
        # the beta law's of c / 2 and c / 2, over twice the interval
        var a = dmul(D64_HALF, s1)
        var both = dsub(dmul(D64_TWO, d_entropy_g(a)), d_entropy_g(s1))
        return dadd(dsub(both, sd_digamma(s1)), _LN2)
    elif DIST == LAW_SEMICIRCULAR:
        return dsub(_LOG_PI, D64_HALF)
    elif DIST == LAW_SKEWCAUCHY:
        return _LOG_4PI
    elif DIST == LAW_TRAPEZOID:
        var gap = dsub(s2, s1)
        var wide = dadd(D64_ONE, gap)
        return dadd(ddiv(dmul(D64_HALF, dsub(D64_ONE, gap)), wide), dlog(dmul(D64_HALF, wide)))
    elif DIST == LAW_TRUNCEXPON:
        # the mean 1 - b / (e^b - 1), and log(1 - e^-b)
        return dadd(dsub(D64_ONE, ddiv(s1, sd_expm1(s1))), sd_log1mexp(s1))
    elif DIST == LAW_TRUNCPARETO:
        # (b + 1) times the mean of log x, (1 - T / (e^T - 1)) / b, T = b log c
        var whole = dmul(s1, dlog(s2))
        # below 1/16 by its series T / 2 - T^2 / 12 + T^4 / 720 - T^6 / 30240 + T^8 / 1209600 (lane w831)
        var part = dsub(D64_ONE, ddiv(whole, sd_expm1(whole)))
        if dlt(dabs(whole), _SIXTEENTH):
            var t2 = dmul(whole, whole)
            var s = dsub(_q(1, 30240), dmul(t2, _q(1, 1209600)))
            s = dsub(_q(1, 12), dmul(t2, dsub(_q(1, 720), dmul(t2, s))))
            part = dmul(whole, dsub(D64_HALF, dmul(whole, s)))
        var mean = ddiv(part, s1)
        return dsub(dmul(dadd(s1, D64_ONE), mean), law_log_shape[DIST](s1, s2, s3))
    elif DIST == LAW_WRAPCAUCHY:
        return dadd(_LOG_2PI, dadd(sd_log1p(dneg(s1)), sd_log1p(s1)))
    elif DIST == LAW_REL_BREITWIGNER:
        return breit_entropy(s1)
    else:
        return _rule[DIST, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2, s3)[0]


# ================================================================ the table


struct MapMoments(LawMoments):
    """Rows LAW_ALPHA .. LAW_WRAPCAUCHY. None has a fourth shape parameter."""

    @staticmethod
    @always_inline
    def reach[ROW: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        return _reach[ROW, UPPER](s1, s2)

    @staticmethod
    @always_inline
    def power[ROW: Int](k: Int, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return _power_moment[ROW](k, s1, s2)

    @staticmethod
    @always_inline
    def corner[ROW: Int, UPPER: Bool](k: Int, s1: D64, s2: D64) -> D64:
        return law_corner[ROW, UPPER](k, s1, s2)

    @staticmethod
    @always_inline
    def stat[ROW: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return _stat[ROW, WHICH](s1, s2, s3, s4)

    @staticmethod
    @always_inline
    def raw[ROW: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64) -> D64:
        return _raw_moment[ROW](order, s1, s2, s3, loc, scale, s4)

    @staticmethod
    @always_inline
    def entropy[ROW: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        return _entropy[ROW](s1, s2, s3)
