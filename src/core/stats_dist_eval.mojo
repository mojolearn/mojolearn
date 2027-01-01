# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTRIBUTIONS' SUMMARIES, ONE ELEMENT (lane w705b, 2026-12-23): scipy.stats' mean, var, std, median, support,
interval, stats, moment, entropy, expect and rvs of norm, t, chi2, f, beta and gamma (core/stats_dist_entry.mojo, the
table `mojolearn.stats.distributions.v1`). The distributions, their codes, their domains, CDFs, tails, quantiles and
densities are core/special_tails_eval.mojo's (the one body of stats.<dist>.cdf / ppf / ...); here are the formulas of a
distribution as a whole and the one element step (`dist_element[OP]`) that the host loop (core/stats_dist_host.mojo) and
the device kernel (core/stats_dist_device.mojo) both call, so the columns run the same operations on the same words.

THE DISCRETE DISTRIBUTIONS (lane w731: binom .. randint, d ST_CONTINUOUS .. ST_MORE - 1) have the kinds mean, var, std,
skewness and kurtosis only, in closed form (core/discrete_d64.mojo). THE FURTHER CONTINUOUS ONES (lane w745: expon ..
johnsonsb, d >= ST_MORE) have every kind, by core/contin_moments.mojo's rows; operand 5 is ncf's third shape parameter
(`_more_summary`).

THE COMPUTE CODES: DK_STRIDE d + k (d the distribution, special_tails_eval ST_NORM ..): k one of DK_*. An answer of several
arrays (stats, support, interval) is one run per array; the median, the support and the interval are the one quantile code at
q = c0 + c1 v, two words of the plan.

THE KERNELS (audit w745a). A distribution has two here: its summary (mean, var, std, skewness, kurtosis, moment, entropy) and,
if continuous, its expect (of x, x^2 and log x). The kind is a word of the call, compared once per thread or host task
outside the element loop; each kind's formula is a compile-time choice (`dist_element[DIST, KIND]`). Its quantiles and draws
are no kernels of this table: they run the tail table's quantile kernel (special_tails_eval TF_QUANTILE). The summaries run
in the kernel at any size, a single element too: nothing is computed on the host for a GPU call.

THE OPERANDS: 0 the method's own array (order, confidence, lb), 1 and 2 the shape parameters, 3 loc, 4 scale, 5 ncf's third
shape parameter, 6 ub.

THE PLAN: core/special_tails_eval.mojo's layout (its words and `_operand`) and its last four words.

THE FORMULAS (x = loc + scale z). NaN where loc is NaN, scale is not positive or a shape is outside its domain, as
SciPy's `badvalue`.
  moments     E z^k by the recurrence of each distribution (`_std_moment_step`), E x^n by Horner in loc; +inf or NaN
              where SciPy's `_stats` answers them (t: an even moment is +inf for k / 2 < df <= k and NaN below;
              F: +inf for k >= dfd / 2). One answer is not SciPy's: Student's mean at df <= 1 does not exist, both
              tails' integrals diverge, and is NaN as the Cauchy law's is (SciPy answers +inf there; lane w866). The
              variance is +inf for 1 < df <= 2 and NaN below, the skewness NaN for df <= 3, the excess kurtosis
              +inf for 2 < df <= 4 (a fourth moment that diverges over a variance that exists) and NaN below.
  entropy     with g(x) = log Gamma(x) - (x - 1) psi(x) + x, which stays of the size of log x (`d_entropy_g`: its
              Stirling form from 10 up, so no large terms cancel): gamma g(a); chi2 g(df / 2) + log 2;
              beta g(a) + g(b) - g(a + b) - psi(a + b); F g(p) + g(q) - g(p + q) - 2 psi(q) + psi(p + q) +
              log(dfd / dfn), p = dfn / 2, q = dfd / 2; t g(h) - g(h + 1/2) + 1/2 - 3/2 psi(h) + psi(h + 1/2) +
              log(pi df) / 2, h = df / 2; the normal's (log(2 pi) + 1) / 2; plus log(scale)
  expect      E[x 1(lb < x <= ub)] = loc P + scale M: P the range's probability, M = the integral of z f(z): the
              density's difference (normal), a shifted distribution's range probability (gamma a + 1, chi2 df + 2,
              beta a + 1, F through I(p + 1, q - 1) for dfd > 2), t's closed form through expm1 (every df, 1
              included), F with dfd <= 2 by a tanh-sinh rule of fixed nodes (`_f_partial_low`). x of the 36 further
              distributions, x^2 and log x of all 42: the raw moment over the whole support, else the integral of
              g(ppf(u)) over the range's probabilities (`_expect_by_quantile`)
  rvs         element i: 52 bits of Philox block i of the stream (seed, 0), the midpoint u = (2 k + 1) / 2^53 of its
              cell (never 0 or 1), then the quantile loc + scale ppf(u): exact inversion, one draw a block
              (special_tails_eval `_uniform_midpoint`, `dist_method_element`)

THE TABLES (lane w1434, 2027-01-01). Every step takes the law's own group: T, its reads (core/law_table.mojo), and M, its moments
(core/law_moments.mojo). The range's unit names them (metricsfn/function_rows_stats_dist.mojo and its two siblings), so this
file compiles no law, and an edit of a law rebuilds the one of the three units that holds its range.

No state, no allocation, no launch: a body that inlines into the host loop and every kernel.
"""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dsqrt, dneg, dabs, deq, dgt, dlt, dmax, dmin, disnan, dfrom_int, dto_int,
)
from core.special_d64 import sd_digamma, sd_expm1, sd_gammaln, sd_log1mexp, sd_log1p
from core.tails_d64 import _q, d_betainc, d_log_gamma_ratio, d_norm_logpdf, d_t_logpdf
from core.law_codes import (
    LAW_GAUSSHYPER, ST_BETA, ST_CHI2, ST_DISC_LAST, ST_GAMMA, ST_LATER, ST_MORE, ST_NCH_WALLENIUS, ST_NORM, ST_POISSON_BINOM, ST_T,
)
from core.law_kinds import disc_row, dist_discrete, dist_fourth, dist_third, is_further_law, law_row
from core.law_table import LawTable, dist_loc
from core.special_tails_eval import plan_fourth, plan_list
from core.stats_dist_words import (
    DK_ENTROPY, DK_EXPECT, DK_EXPECT_LOG, DK_EXPECT_SQUARE, DK_KURT, DK_MEAN, DK_MOMENT, DK_QUANTILE, DK_RVS, DK_SKEW, DK_STD, DK_VAR,
)
from core.words_up import TailsP
from core.tails_plan import _operand, put_word, TAILS_PLAN_WORDS, TP_FLAG
from core.discrete_further_d64 import nch_ok, nch_stat, pbinom_stat  # lane w808
from core.discrete_d64 import disc_ok, disc_mean, disc_var, disc_skew, disc_kurt  # lane w731
from core.contin_d64 import CONT_CAUCHY, CONT_COUNT, CONT_TRIANG, CONT_VONMISES  # lane w745
from core.contin_moments import d_entropy_g, CONT_MEAN, CONT_VAR, CONT_SKEW, CONT_KURT
from core.law_moments import (  # lane w803: every further law's by its row number, of the group the caller names
    P_LEAST, REST_APART, REST_ENDLESS, REST_LEAST, LawMoments, law_end_diverges, law_has_corner, power_rest, quantile_place,
    rest_slope,
)
from core.quantile_nodes import QUANTILE_HIGH, QUANTILE_LOW, quantile_node

#: this table's kernel families (the module note)
comptime DF_SUMMARY = 0
comptime DF_EXPECT = 1
comptime DF_COUNT = 2


def kind_family(kind: Int) -> Int:
    """The family of a kind that is no quantile and no draw (once per call)."""
    return DF_EXPECT if kind == DK_EXPECT or kind >= DK_EXPECT_SQUARE else DF_SUMMARY


def family_kind(dist: Int, family: Int, kind: Int) -> Bool:
    """(compile time) Compute kind `kind` is one of `family` that distribution `dist` has: a discrete one the moments, a
    continuous one all."""
    if kind == DK_QUANTILE or kind == DK_RVS or kind_family(kind) != family:
        return False
    return kind <= DK_KURT or not dist_discrete(dist)


comptime _PI = UInt64(0x400921FB54442D18)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
#: `_f_partial_low`: nodes t = j / 16 for |j| <= 64 (at |t| = 4 the weight is below 1e-34)
comptime _TS_HALF_NODES = 64
comptime _SIXTEENTH = bitcast[DType.uint64](Float64(0.0625))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))


@always_inline
def _exp_word(x: D64) -> D64:
    """exp(x), 0 at -inf and +inf at +inf."""
    if deq(x, D64_NEG_INF):
        return D64_ZERO
    if deq(x, D64_INF):
        return D64_INF
    return dexp(x)


# ================================================================ the moments


@always_inline
def _std_moment_step[DIST: Int](k: Int, m1: D64, m2: D64, s1: D64, s2: D64) -> D64:
    """E z^k of the standardized distribution from m1 = E z^(k-1) and m2 = E z^(k-2), k >= 1 (the module note)."""
    var j = dfrom_int(k - 1)
    comptime if DIST == ST_NORM:
        return D64_ZERO if k % 2 == 1 else dmul(j, m2)
    elif DIST == ST_T:
        var order = dfrom_int(k)
        if not dgt(s1, order):
            # (the mean at df <= 1 has no value: NaN with the other odd moments, not SciPy's +inf: the module note)
            return D64_INF if k % 2 == 0 and dgt(dadd(s1, s1), order) else D64_NAN
        if k % 2 == 1:
            return D64_ZERO
        if deq(s1, D64_INF):
            return dmul(j, m2)
        return dmul(m2, ddiv(dmul(s1, j), dsub(s1, order)))
    elif DIST == ST_CHI2:
        return dmul(m1, dadd(s1, dmul(D64_TWO, j)))
    elif DIST == ST_GAMMA:
        return dmul(m1, dadd(s1, j))
    elif DIST == ST_BETA:
        return dmul(m1, ddiv(dadd(s1, j), dadd(dadd(s1, s2), j)))
    else:
        # F: E z^k = E z^(k-1) (dfd (dfn + 2 (k - 1))) / (dfn (dfd - 2 k)), +inf from dfd = 2 k down
        var left = dsub(s2, dfrom_int(2 * k))
        if not dgt(left, D64_ZERO):
            return D64_INF
        return dmul(m1, dmul(ddiv(s2, s1), ddiv(dadd(s1, dmul(D64_TWO, j)), left)))


def _std_var[DIST: Int](s1: D64, s2: D64) -> D64:
    """The standardized variance (SciPy's mu2)."""
    comptime if DIST == ST_NORM:
        return D64_ONE
    elif DIST == ST_T:
        if deq(s1, D64_INF):
            return D64_ONE
        if dgt(s1, D64_TWO):
            return ddiv(s1, dsub(s1, D64_TWO))
        return D64_INF if dgt(s1, D64_ONE) else D64_NAN
    elif DIST == ST_CHI2:
        return dadd(s1, s1)
    elif DIST == ST_GAMMA:
        return s1
    elif DIST == ST_BETA:
        var s = dadd(s1, s2)
        return ddiv(dmul(ddiv(s1, s), ddiv(s2, s)), dadd(s, D64_ONE))
    else:
        var d4 = dsub(s2, dfrom_int(4))
        if not dgt(d4, D64_ZERO):
            return D64_INF
        var mean = ddiv(s2, dsub(s2, D64_TWO))
        var top = dmul(D64_TWO, dadd(s1, dsub(s2, D64_TWO)))
        return dmul(dmul(mean, mean), ddiv(ddiv(top, s1), d4))


def _std_skew[DIST: Int](s1: D64, s2: D64) -> D64:
    """The skewness (SciPy's g1); NaN where the third moment is not finite."""
    comptime if DIST == ST_NORM:
        return D64_ZERO
    elif DIST == ST_T:
        return D64_ZERO if dgt(s1, dfrom_int(3)) else D64_NAN
    elif DIST == ST_CHI2:
        return dmul(D64_TWO, dsqrt(ddiv(D64_TWO, s1)))
    elif DIST == ST_GAMMA:
        return ddiv(D64_TWO, dsqrt(s1))
    elif DIST == ST_BETA:
        var s = dadd(s1, s2)
        var top = dmul(dmul(D64_TWO, dsub(s2, s1)), dsqrt(dadd(s, D64_ONE)))
        return ddiv(top, dmul(dadd(s, D64_TWO), dmul(dsqrt(s1), dsqrt(s2))))
    else:
        var d6 = dsub(s2, dfrom_int(6))
        if not dgt(d6, D64_ZERO):
            return D64_NAN
        var d2 = dsub(s2, D64_TWO)
        var root = dsqrt(ddiv(dmul(dfrom_int(8), dsub(s2, dfrom_int(4))), dmul(s1, dadd(s1, d2))))
        return dmul(ddiv(dadd(dadd(s1, s1), d2), d6), root)


def _std_kurt[DIST: Int](s1: D64, s2: D64) -> D64:
    """The excess kurtosis (SciPy's g2)."""
    comptime if DIST == ST_NORM:
        return D64_ZERO
    elif DIST == ST_T:
        var four = dfrom_int(4)
        if deq(s1, D64_INF):
            return D64_ZERO
        if dgt(s1, four):
            return ddiv(dfrom_int(6), dsub(s1, four))
        return D64_INF if dgt(s1, D64_TWO) else D64_NAN
    elif DIST == ST_CHI2:
        return ddiv(dfrom_int(12), s1)
    elif DIST == ST_GAMMA:
        return ddiv(dfrom_int(6), s1)
    elif DIST == ST_BETA:
        var s = dadd(s1, s2)
        var ab = dmul(s1, s2)
        var d = dsub(s1, s2)
        var s_2 = dadd(s, D64_TWO)
        var top = dsub(dmul(dmul(d, d), dadd(s, D64_ONE)), dmul(ab, s_2))
        return dmul(dfrom_int(6), ddiv(top, dmul(ab, dmul(s_2, dadd(s, dfrom_int(3))))))
    else:
        var d8 = dsub(s2, dfrom_int(8))
        if not dgt(d8, D64_ZERO):
            return D64_NAN
        var g1 = _std_skew[DIST](s1, s2)
        var top = dadd(dfrom_int(8), dmul(dmul(g1, g1), dsub(s2, dfrom_int(6))))
        return dmul(_q(3, 2), ddiv(top, d8))


def _raw_moment[DIST: Int](order: D64, s1: D64, s2: D64, loc: D64, scale: D64) -> D64:
    """E x^n = sum_k C(n, k) loc^(n-k) scale^k E z^k by Horner in loc; scale^n E z^n at loc = 0 (so an infinite lower
    moment never meets a zero)."""
    var n = dto_int(order)
    var centered = deq(loc, D64_ZERO)
    var total = D64_ONE
    var weight = D64_ONE  # C(n, k) scale^k (scale^k at loc = 0)
    var m1 = D64_ONE
    var m2 = D64_ZERO
    for k in range(1, n + 1):  # small-loop(the moment's order, admitted at most DIST_ORDER_MAX)
        var m = _std_moment_step[DIST](k, m1, m2, s1, s2)
        m2 = m1
        m1 = m
        weight = dmul(weight, scale)
        if centered:
            continue
        weight = ddiv(dmul(weight, dfrom_int(n - k + 1)), dfrom_int(k))
        total = dadd(dmul(total, loc), dmul(weight, m))
    return dmul(weight, m1) if centered else total


# ================================================================ the entropy


def _std_entropy[DIST: Int](s1: D64, s2: D64) -> D64:
    """The standardized differential entropy (the module note)."""
    comptime if DIST == ST_NORM:
        return dadd(_LOG_SQRT_2PI, D64_HALF)
    elif DIST == ST_T:
        if deq(s1, D64_INF):
            return dadd(_LOG_SQRT_2PI, D64_HALF)
        var h = dmul(D64_HALF, s1)
        var h1 = dadd(h, D64_HALF)
        var e = dadd(dsub(d_entropy_g(h), d_entropy_g(h1)), D64_HALF)
        e = dadd(e, dsub(sd_digamma(h1), dmul(_q(3, 2), sd_digamma(h))))
        return dadd(e, dmul(D64_HALF, dlog(dmul(_PI, s1))))
    elif DIST == ST_CHI2:
        return dadd(d_entropy_g(dmul(D64_HALF, s1)), _LN2)
    elif DIST == ST_GAMMA:
        return d_entropy_g(s1)
    elif DIST == ST_BETA:
        var s = dadd(s1, s2)
        return dsub(dadd(d_entropy_g(s1), dsub(d_entropy_g(s2), d_entropy_g(s))), sd_digamma(s))
    else:
        var p = dmul(D64_HALF, s1)
        var q = dmul(D64_HALF, s2)
        var s = dadd(p, q)
        var e = dadd(d_entropy_g(p), dsub(d_entropy_g(q), d_entropy_g(s)))
        e = dadd(e, dsub(sd_digamma(s), dmul(D64_TWO, sd_digamma(q))))
        return dadd(e, dlog(ddiv(s2, s1)))


# ================================================================ the partial expectation


def _range_probability[T: LawTable, DIST: Int](za: D64, zb: D64, s1: D64, s2: D64) -> D64:
    """P(za < z <= zb), on the side of the distribution where the digits are (antisymmetric in its ends)."""
    var lo = T.cdf[DIST](za, s1, s2, D64_ZERO, D64_ZERO)
    if dgt(lo, D64_HALF):
        return dsub(T.sf[DIST](za, s1, s2, D64_ZERO, D64_ZERO), T.sf[DIST](zb, s1, s2, D64_ZERO, D64_ZERO))
    return dsub(T.cdf[DIST](zb, s1, s2, D64_ZERO, D64_ZERO), lo)


def _f_shifted_tail(z: D64, dfn: D64, dfd: D64, upper: Bool) -> D64:
    """I_u(dfn / 2 + 1, dfd / 2 - 1) (or its complement), u = dfn z / (dfn z + dfd): the F's partial mean is
    dfd / (dfd - 2) times it (dfd > 2)."""
    var w = dmul(dfn, z)
    if not dgt(w, D64_ZERO):
        return D64_ONE if upper else D64_ZERO
    if deq(w, D64_INF):
        return D64_ZERO if upper else D64_ONE
    var den = dadd(w, dfd)
    var p = dadd(dmul(D64_HALF, dfn), D64_ONE)
    var q = dsub(dmul(D64_HALF, dfd), D64_ONE)
    if upper:
        return d_betainc(q, p, ddiv(dfd, den), ddiv(w, den))
    return d_betainc(p, q, ddiv(w, den), ddiv(dfd, den))


def _f_partial_low(za: D64, zb: D64, dfn: D64, dfd: D64) -> D64:
    """The integral of z f(z) over finite [za, zb] >= 0 for dfd <= 2, where it has no closed form: with
    w = log(1 + dfn z / dfd), p = dfn / 2, q = dfd / 2, (dfd / dfn) / B(p, q) times the integral of
    (1 - e^-w)^p e^(-(q - 1) w), by the tanh-sinh rule w = Wa + (Wb - Wa) s, s = 1 / (1 + e^(-pi sinh t)), at 129
    fixed nodes (the endpoint's power is met at double-exponential speed)."""
    var ratio = ddiv(dfn, dfd)
    var wa = sd_log1p(dmul(ratio, za))
    var width = dsub(sd_log1p(dmul(ratio, zb)), wa)
    var p = dmul(D64_HALF, dfn)
    var q = dmul(D64_HALF, dfd)
    var log_beta = dsub(sd_gammaln(q), d_log_gamma_ratio(p, q))
    var slope = dsub(q, D64_ONE)
    var total = D64_ZERO
    for j in range(_TS_HALF_NODES + 1):  # small-loop(the rule's fixed nodes t >= 0; t and -t share their exponentials)
        var e = dexp(dmul(_SIXTEENTH, dfrom_int(j)))
        var back = ddiv(D64_ONE, e)
        var tail = dexp(dneg(dmul(_HALF_PI, dsub(e, back))))
        var near = ddiv(D64_ONE, dadd(D64_ONE, tail))    # the larger of s and 1 - s
        var far = dmul(tail, near)                       # the smaller, to its own digits
        var share = dmul(dmul(D64_HALF, dadd(e, back)), dmul(near, far))
        for side in range(1 if j == 0 else 2):  # small-loop(t, then -t)
            var w = dadd(wa, dmul(width, near if side == 0 else far))
            if not dgt(w, D64_ZERO):
                continue  # an empty range at 0: the integrand is 0 there
            var log_f = dsub(dmul(p, sd_log1mexp(w)), dadd(dmul(slope, w), log_beta))
            total = dadd(total, dmul(_exp_word(log_f), share))
    return dmul(dmul(dmul(total, _q(1, 16)), dmul(_PI, width)), ddiv(dfd, dfn))


def _t_partial(za: D64, zb: D64, df: D64) -> D64:
    """The integral of z f(z) for Student's t: C df (e^(-c La) - e^(-c Lb)) / (df - 1), c = (df - 1) / 2,
    L = log(1 + z^2 / df), the difference through expm1, whose limit at df = 1 is C (Lb - La) / 2."""
    var c_df = dmul(_exp_word(d_t_logpdf(df, D64_ZERO)), df)
    var la = sd_log1p(ddiv(dmul(za, za), df))
    var lb = sd_log1p(ddiv(dmul(zb, zb), df))
    var over = dsub(df, D64_ONE)
    var c = dmul(D64_HALF, over)
    var a_inf = deq(la, D64_INF)
    var b_inf = deq(lb, D64_INF)
    if a_inf or b_inf:
        if not dgt(over, D64_ZERO):
            if a_inf and b_inf:
                return D64_NAN
            return D64_NEG_INF if a_inf else D64_INF
        var ea = D64_ZERO if a_inf else dexp(dneg(dmul(c, la)))
        var eb = D64_ZERO if b_inf else dexp(dneg(dmul(c, lb)))
        return dmul(ddiv(c_df, over), dsub(ea, eb))
    var width = dsub(lb, la)
    if deq(over, D64_ZERO):
        return dmul(c_df, dmul(D64_HALF, width))
    var rise = dneg(sd_expm1(dneg(dmul(c, width))))
    return dmul(dmul(ddiv(c_df, over), dexp(dneg(dmul(c, la)))), rise)


def _std_partial[T: LawTable, DIST: Int](za: D64, zb: D64, s1: D64, s2: D64) -> D64:
    """The integral of z f(z) over [za, zb] (the module note)."""
    comptime if DIST == ST_NORM:
        return dsub(_exp_word(d_norm_logpdf(za)), _exp_word(d_norm_logpdf(zb)))
    elif DIST == ST_T:
        if deq(s1, D64_INF):
            return dsub(_exp_word(d_norm_logpdf(za)), _exp_word(d_norm_logpdf(zb)))
        return _t_partial(za, zb, s1)
    elif DIST == ST_CHI2:
        return dmul(s1, _range_probability[T, DIST](za, zb, dadd(s1, D64_TWO), s2))
    elif DIST == ST_GAMMA:
        return dmul(s1, _range_probability[T, DIST](za, zb, dadd(s1, D64_ONE), s2))
    elif DIST == ST_BETA:
        return dmul(ddiv(s1, dadd(s1, s2)), _range_probability[T, DIST](za, zb, dadd(s1, D64_ONE), s2))
    else:
        if deq(za, zb):
            return D64_ZERO
        if dgt(s2, D64_TWO):
            var lo = _f_shifted_tail(za, s1, s2, False)
            var part: D64
            if dgt(lo, D64_HALF):
                part = dsub(_f_shifted_tail(za, s1, s2, True), _f_shifted_tail(zb, s1, s2, True))
            else:
                part = dsub(_f_shifted_tail(zb, s1, s2, False), lo)
            return dmul(ddiv(s2, dsub(s2, D64_TWO)), part)
        if deq(zb, D64_INF):
            return D64_INF
        if deq(za, D64_INF):
            return D64_NEG_INF
        return _f_partial_low(za, zb, s1, s2)


@always_inline
def _to_support[DIST: Int](z: D64) -> D64:
    """z moved to the nearest end of the standardized support."""
    comptime if DIST == ST_NORM or DIST == ST_T:
        return z
    else:
        if dlt(z, D64_ZERO):
            return D64_ZERO
        comptime if DIST == ST_BETA:
            if dgt(z, D64_ONE):
                return D64_ONE
        return z


def _expect[T: LawTable, DIST: Int](lb: D64, ub: D64, s1: D64, s2: D64, loc: D64, scale: D64, conditional: Bool) -> D64:
    """scipy.stats.<DIST>.expect with the default function (x itself) over [lb, ub]."""
    if disnan(lb) or disnan(ub):
        return D64_NAN
    var za = _to_support[DIST](ddiv(dsub(lb, loc), scale))
    var zb = _to_support[DIST](ddiv(dsub(ub, loc), scale))
    var p = _range_probability[T, DIST](za, zb, s1, s2)
    var value = dadd(dmul(loc, p), dmul(scale, _std_partial[T, DIST](za, zb, s1, s2)))
    return ddiv(value, p) if conditional else value


# ================================================================ expect of the further distributions, of x^2 and of log x


@always_inline
def _integrand[KIND: Int](x: D64) -> D64:
    """g(x) of an expect kind; a node rounded onto the zero of x adds nothing (log x is integrable there)."""
    comptime if KIND == DK_EXPECT:
        return x
    elif KIND == DK_EXPECT_SQUARE:
        return dmul(x, x)
    else:
        return dlog(x) if dgt(x, D64_ZERO) else D64_ZERO


@always_inline
def _at_tail[T: LawTable, DIST: Int, KIND: Int, UPPER: Bool](p: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64,
                                                            s4: D64) -> D64:
    """g(loc + scale z) at the z whose lower (or UPPER) tail is p."""
    var z = T.isf[DIST](p, s1, s2, s3, s4) if UPPER else T.ppf[DIST](p, s1, s2, s3, s4)
    return _integrand[KIND](dadd(loc, dmul(scale, z)))


def _expect_piece[T: LawTable, DIST: Int, KIND: Int, UPPER: Bool](p0: D64, p1: D64, s1: D64, s2: D64, s3: D64, loc: D64,
                                                                   scale: D64, s4: D64 = D64_ZERO) -> D64:
    """The integral of g(loc + scale z(p)) dp over [p0, p1], 0 <= p0 <= p1 <= 1/2, z(p) the quantile whose lower (or UPPER)
    tail is p: the tanh-sinh rule p = p0 + (p1 - p0) s, s = 1 / (1 + e^(-pi sinh t)), at the 150 nodes t = j / 16, -97 <= j <=
    52, over the sum of its weights (core/quantile_nodes.mojo `quantile_node`: from -97, where s is 1e-293 and a tail's power
    is followed to the end of the float64 range, to 52, 2.6e-18 from the end where the integrand is smooth).
    THE BOUND. z(p) is analytic but at p = 0 and p = 1, so in t the integrand is analytic for |Im t| < 1.1 and the rule errs by
    e^(-2 pi 1.1 16) < 1e-47 of its size there; the nodes end at p = 1e-293 of the range, past which a tail z ~ p^(-1 / b)
    (g ~ p^(-k / b)) holds 1e-293^(1 - k / b) of the integral: 1e-14 for 1 - k / b = 0.05, half of it for 0.001. At p0 = 0 the nodes
    past there are added by that power, read from the outermost node and one a unit of t further in (`power_rest`, lane w834); a range
    that itself lies below 1e-7 starts at its first node of a probability above 1e-300. The error is then the quantile's own times
    the slope of g."""
    var width = dsub(p1, p0)
    if not dgt(width, D64_ZERO):
        return D64_ZERO
    var to_end = deq(p0, D64_ZERO)
    var first = -QUANTILE_LOW
    var outer = quantile_node(first)
    if to_end:
        while first < 0 and dlt(dmul(width, outer[0]), P_LEAST):  # small-loop(none for a range above 1e-7)
            first += 1
            outer = quantile_node(first)
    var lead = _at_tail[T, DIST, KIND, UPPER](quantile_place(p0, width, outer[0]), s1, s2, s3, loc, scale, s4)
    var mass = outer[1]
    var total = dmul(mass, lead)
    for j in range(first + 1, QUANTILE_HIGH + 1):  # small-loop(the rule's fixed nodes)
        var node = quantile_node(j)
        var p = quantile_place(p0, width, node[0])
        var weight = node[1]
        mass = dadd(mass, weight)
        total = dadd(total, dmul(weight, _at_tail[T, DIST, KIND, UPPER](p, s1, s2, s3, loc, scale, s4)))
    if to_end and (first > -QUANTILE_LOW or dgt(dabs(dmul(outer[1], lead)), dmul(REST_LEAST, dabs(total)))):
        var inner = quantile_node(first + REST_APART)
        var value = _at_tail[T, DIST, KIND, UPPER](quantile_place(p0, width, inner[0]), s1, s2, s3, loc, scale, s4)
        var at = dlog(outer[0])
        var slope = rest_slope(lead, value, dsub(dlog(inner[0]), at))
        if dlt(slope, REST_ENDLESS):
            total = dadd(total, dmul(lead, power_rest(slope, at, first)))
            mass = dadd(mass, power_rest(D64_ZERO, at, first))
    return dmul(width, ddiv(total, mass))


@always_inline
def _expect_side[T: LawTable, M: LawMoments, DIST: Int, KIND: Int, UPPER: Bool](
    p0: D64, p1: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64 = D64_ZERO,
) -> D64:
    """`_expect_piece`, cut where the quantile has a corner of its own: triang's mode, whose lower tail is c, and
    `LawMoments.corner`'s."""
    comptime if DIST >= ST_MORE and law_has_corner(law_row(DIST)):
        var at = p0
        var total = D64_ZERO
        for k in range(2):  # small-loop(the law's corners)
            var corner = M.corner[law_row(DIST), UPPER](k, s1, s2)
            if dlt(at, corner) and dlt(corner, p1):
                total = dadd(total, _expect_piece[T, DIST, KIND, UPPER](at, corner, s1, s2, s3, loc, scale))
                at = corner
        return dadd(total, _expect_piece[T, DIST, KIND, UPPER](at, p1, s1, s2, s3, loc, scale))
    comptime if DIST == ST_MORE + CONT_TRIANG:
        var corner = dsub(D64_ONE, s1) if UPPER else s1
        if dlt(p0, corner) and dlt(corner, p1):
            return dadd(_expect_piece[T, DIST, KIND, UPPER](p0, corner, s1, s2, s3, loc, scale),
                        _expect_piece[T, DIST, KIND, UPPER](corner, p1, s1, s2, s3, loc, scale))
    return _expect_piece[T, DIST, KIND, UPPER](p0, p1, s1, s2, s3, loc, scale, s4)


@always_inline
def _moment_of[M: LawMoments, DIST: Int](k: Int, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64) -> D64:
    """E (loc + scale z)^k, this table's `moment`."""
    comptime if DIST >= ST_MORE:
        return M.raw[law_row(DIST)](dfrom_int(k), s1, s2, s3, loc, scale, s4)
    else:
        return _raw_moment[DIST](dfrom_int(k), s1, s2, loc, scale)


def _hyper_share[T: LawTable, DIST: Int](za: D64, zb: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """The probability of [za, zb], each end measured from its nearer tail."""
    var low = T.cdf[DIST](za, s1, s2, s3, s4)
    if not dlt(low, D64_HALF):
        return dsub(T.sf[DIST](za, s1, s2, s3, s4), T.sf[DIST](zb, s1, s2, s3, s4))
    var high = T.sf[DIST](zb, s1, s2, s3, s4)
    if not dlt(high, D64_HALF):
        return dsub(T.cdf[DIST](zb, s1, s2, s3, s4), low)
    return dsub(D64_ONE, dadd(low, high))


def _hyper_expect[T: LawTable, M: LawMoments, DIST: Int, KIND: Int](za: D64, zb: D64, s1: D64, s2: D64, s3: D64, s4: D64, loc: D64,
                                                                    scale: D64, mut mass: D64) -> D64:
    """gausshyper's integral of loc + scale x (KIND DK_EXPECT), or of its square, over [za, zb], and the range's
    probability into `mass` (lane w944; it was the rule of `_expect_piece`, whose every node solves the law's quantile, an
    iteration over integrals).
    CLOSED. The density is x^(a-1) (1-x)^(b-1) (1+z x)^(-c) over its integral, so x^k times it is the density at a + k times
    E x^k: the integral of x^k over a range is E x^k times the range's probability at (a + k, b, c, z). Two or three
    probabilities a power and the moment, no quantile.
    THE BOUND. The moment and each probability hold their own rules' 1e-14, the products and the sum below three more
    roundings a term. Where loc is not below 0 no term has another sign, so the answer holds that; below 0 it holds it of
    the terms' size, as the rule at the quantiles did (its integrand rounds loc + scale x there). A range's probability is
    a difference of its ends' as before (`mass` of `_expect_by_quantile`)."""
    mass = _hyper_share[T, DIST](za, zb, s1, s2, s3, s4)
    var first = dmul(M.raw[law_row(DIST)](D64_ONE, s1, s2, s3, D64_ZERO, D64_ONE, s4),
                     _hyper_share[T, DIST](za, zb, dadd(s1, D64_ONE), s2, s3, s4))
    comptime if KIND == DK_EXPECT:
        return dadd(dmul(loc, mass), dmul(scale, first))
    else:
        var two = dfrom_int(2)
        var second = dmul(M.raw[law_row(DIST)](two, s1, s2, s3, D64_ZERO, D64_ONE, s4),
                          _hyper_share[T, DIST](za, zb, dadd(s1, two), s2, s3, s4))
        var cross = dmul(dmul(two, dmul(loc, scale)), first)
        return dadd(dadd(dmul(dmul(loc, loc), mass), cross), dmul(dmul(scale, scale), second))


def _expect_by_quantile[T: LawTable, M: LawMoments, DIST: Int, KIND: Int](
    lb: D64, ub: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, conditional: Bool, s4: D64 = D64_ZERO,
) -> D64:
    """scipy.stats.<DIST>.expect of g (x, x^2 or log x) over [lb, ub]. Over the whole support the moment itself; else the
    integral of g(z(p)) over the probabilities, split at the median so each half is measured from its own tail. An end at
    infinity whose moment diverges makes it infinite. log x where x can be below 0 is NaN, as the logarithm is. vonmises is an
    angle: its bounds are held to the one turn about loc, SciPy's default range."""
    var za = ddiv(dsub(lb, loc), scale)
    var zb = ddiv(dsub(ub, loc), scale)
    if disnan(za) or disnan(zb):
        return D64_NAN
    var low = T.lower[DIST](s1, s2, s3)
    var high = T.upper[DIST](s1, s2, s3)
    comptime if DIST == ST_MORE + CONT_VONMISES:
        low = dneg(_PI)
        high = _PI
    za = dmin(high, dmax(low, za))
    zb = dmin(high, dmax(low, zb))
    var turned = dlt(zb, za)
    if turned:
        var kept = za
        za = zb
        zb = kept
    var value = D64_ZERO
    var mass = D64_ONE
    comptime if KIND == DK_EXPECT_LOG:
        var zero = dneg(ddiv(loc, scale))
        if dlt(za, zero) and dgt(T.cdf[DIST](dmin(zero, zb), s1, s2, s3, s4), T.cdf[DIST](za, s1, s2, s3, s4)):
            return D64_NAN
    else:
        comptime K = 1 if KIND == DK_EXPECT else 2
        if deq(za, low) and deq(zb, high):
            value = _moment_of[M, DIST](K, s1, s2, s3, loc, scale, s4)
            comptime if KIND == DK_EXPECT_SQUARE and DIST == ST_MORE + CONT_CAUCHY:
                value = D64_INF  # (its moments are NaN by name; the integral of a square diverges)
            return dneg(value) if turned and not conditional else value
        var up = deq(zb, D64_INF)
        var down = deq(za, D64_NEG_INF)
        comptime if DIST >= ST_MORE + CONT_COUNT:
            # (lane w803) the one end that is infinite here decides, whatever the other tail does
            if up and law_end_diverges[M, law_row(DIST), True](K, s1, s2, s3):
                return D64_NEG_INF if turned and not conditional else D64_INF
            if down and law_end_diverges[M, law_row(DIST), False](K, s1, s2, s3):
                return D64_NEG_INF if (KIND == DK_EXPECT) != (turned and not conditional) else D64_INF
        else:
            if up or down:
                var whole = _moment_of[M, DIST](K, s1, s2, s3, D64_ZERO, D64_ONE, s4)
                if disnan(whole) or deq(dabs(whole), D64_INF):
                    var end = D64_NEG_INF if down and KIND == DK_EXPECT else D64_INF
                    return dneg(end) if turned and not conditional else end
    comptime if is_further_law(DIST) and law_row(DIST) == LAW_GAUSSHYPER and KIND != DK_EXPECT_LOG:
        value = _hyper_expect[T, M, DIST, KIND](za, zb, s1, s2, s3, s4, loc, scale, mass)
        if conditional:
            return ddiv(value, mass)
        return dneg(value) if turned else value
    var fa = T.cdf[DIST](za, s1, s2, s3, s4)
    var sb = T.sf[DIST](zb, s1, s2, s3, s4)
    mass = D64_ZERO
    if dlt(fa, D64_HALF):
        var top = dmin(D64_HALF, T.cdf[DIST](zb, s1, s2, s3, s4))
        value = _expect_side[T, M, DIST, KIND, False](fa, top, s1, s2, s3, loc, scale, s4)
        mass = dsub(top, fa)
    if dlt(sb, D64_HALF):
        var top = dmin(D64_HALF, T.sf[DIST](za, s1, s2, s3, s4))
        value = dadd(value, _expect_side[T, M, DIST, KIND, True](sb, top, s1, s2, s3, loc, scale, s4))
        mass = dadd(mass, dsub(top, sb))
    if conditional:
        return ddiv(value, mass)
    return dneg(value) if turned else value


# ================================================================ the discrete distributions (lane w731)


@always_inline
def _disc_summary[DIST: Int, KIND: Int](s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
    """The mean, variance, standard deviation, skewness or excess kurtosis (KIND) of a discrete distribution, by
    core/discrete_d64.mojo's rows; NaN where a parameter is outside its domain."""
    if disnan(loc) or not disc_ok[DIST](s1, s2, s3):
        return D64_NAN
    comptime if KIND == DK_MEAN:
        return dadd(loc, disc_mean[DIST](s1, s2, s3))
    elif KIND == DK_VAR:
        return disc_var[DIST](s1, s2, s3)
    elif KIND == DK_STD:
        return dsqrt(disc_var[DIST](s1, s2, s3))
    elif KIND == DK_SKEW:
        return disc_skew[DIST](s1, s2, s3)
    else:
        return disc_kurt[DIST](s1, s2, s3)


# ================================================================ one operation, one element


@always_inline
def _more_summary[T: LawTable, M: LawMoments, DIST: Int, KIND: Int](plan: TailsP, i: Int, o0: TailsP, o6: TailsP, s1: D64, s2: D64,
                                                                    s3: D64, s4: D64, loc_in: D64, scale: D64) -> D64:
    """Compute kind KIND of a further continuous distribution (core/law_moments.mojo, core/law_table.mojo)."""
    comptime ROW = law_row(DIST)
    if disnan(loc_in) or not dgt(scale, D64_ZERO) or not T.ok[DIST](s1, s2, s3, s4):
        return D64_NAN
    var loc = dist_loc[DIST](loc_in, scale, s1, s2, s3)
    comptime if KIND == DK_MEAN:
        return dadd(loc, dmul(scale, M.stat[ROW, CONT_MEAN](s1, s2, s3, s4)))
    elif KIND == DK_VAR:
        return dmul(dmul(scale, scale), M.stat[ROW, CONT_VAR](s1, s2, s3, s4))
    elif KIND == DK_STD:
        return dmul(scale, dsqrt(M.stat[ROW, CONT_VAR](s1, s2, s3, s4)))
    elif KIND == DK_SKEW:
        return M.stat[ROW, CONT_SKEW](s1, s2, s3, s4)
    elif KIND == DK_KURT:
        return M.stat[ROW, CONT_KURT](s1, s2, s3, s4)
    elif KIND == DK_MOMENT:
        return M.raw[ROW](_operand(plan, 0, i, o0), s1, s2, s3, loc, scale, s4)
    elif KIND == DK_ENTROPY:
        return dadd(M.entropy[ROW](s1, s2, s3, s4), dlog(scale))
    else:
        return _expect_by_quantile[T, M, DIST, KIND](_operand(plan, 0, i, o0), _operand(plan, 6, i, o6), s1, s2, s3, loc, scale,
                                               plan[unsafe_offset=TP_FLAG] != 0, s4)


@always_inline
def _later_disc_summary[DIST: Int, KIND: Int](plan: TailsP, i: Int, s1: D64, s2: D64, s3: D64, loc: D64) -> D64:
    """`_disc_summary` of poisson_binom and the noncentral hypergeometric laws (core/discrete_further_d64.mojo)."""
    comptime WHICH = (1 if KIND == DK_MEAN else (2 if KIND == DK_VAR or KIND == DK_STD else (3 if KIND == DK_SKEW else 4)))
    var r: D64
    if disnan(loc):
        return D64_NAN
    comptime if DIST == ST_POISSON_BINOM:
        var list_ = plan_list(plan, i)
        r = pbinom_stat(WHICH, plan.unsafe_offset(TAILS_PLAN_WORDS).unsafe_offset(Int(list_[0])), Int(list_[1]))
    else:
        var w = plan_fourth(plan, i)
        if not nch_ok(s1, s2, s3, w):
            return D64_NAN
        r = nch_stat[DIST == ST_NCH_WALLENIUS](WHICH, s1, s2, s3, w)
    comptime if KIND == DK_MEAN:
        return dadd(loc, r)
    elif KIND == DK_STD:
        return dsqrt(r)
    else:
        return r


@always_inline
def dist_element[T: LawTable, M: LawMoments, DIST: Int, KIND: Int](
    plan: TailsP, i: Int, o0: TailsP, o1: TailsP, o2: TailsP, o3: TailsP, o4: TailsP, o5: TailsP, o6: TailsP, dst: TailsP,
):
    """Element i of compute kind KIND of distribution DIST, a law of the tables T and M: read the operands, evaluate, write. Slot 5
    is read for a third shape (`dist_third`) and slot 6 by expect alone (compile-time choices)."""
    var s1 = _operand(plan, 1, i, o1)
    var s2 = _operand(plan, 2, i, o2)
    var loc = _operand(plan, 3, i, o3)
    var scale = _operand(plan, 4, i, o4)
    var r = D64_NAN
    comptime if DIST >= ST_DISC_LAST and DIST < ST_LATER:
        r = _later_disc_summary[DIST, KIND](plan, i, s1, s2, scale, loc)  # slot 4: a third shape here too
    elif dist_discrete(DIST):
        r = _disc_summary[disc_row(DIST), KIND](s1, s2, scale, loc)  # slot 4: a third shape (hypergeom's N)
    elif DIST >= ST_MORE:
        var s3 = D64_ZERO
        comptime if dist_third(DIST):
            s3 = _operand(plan, 5, i, o5)
        var s4 = D64_ZERO
        comptime if dist_fourth(DIST):
            s4 = plan_fourth(plan, i)
        r = _more_summary[T, M, DIST, KIND](plan, i, o0, o6, s1, s2, s3, s4, loc, scale)
    else:
        if not disnan(loc) and dgt(scale, D64_ZERO) and T.ok[DIST](s1, s2, D64_ZERO, D64_ZERO):
            comptime if KIND == DK_MEAN:
                r = dadd(loc, dmul(scale, _std_moment_step[DIST](1, D64_ONE, D64_ZERO, s1, s2)))
            elif KIND == DK_VAR:
                r = dmul(dmul(scale, scale), _std_var[DIST](s1, s2))
            elif KIND == DK_STD:
                r = dsqrt(dmul(dmul(scale, scale), _std_var[DIST](s1, s2)))
            elif KIND == DK_SKEW:
                r = _std_skew[DIST](s1, s2)
            elif KIND == DK_KURT:
                r = _std_kurt[DIST](s1, s2)
            elif KIND == DK_MOMENT:
                r = _raw_moment[DIST](_operand(plan, 0, i, o0), s1, s2, loc, scale)
            elif KIND == DK_ENTROPY:
                r = dadd(_std_entropy[DIST](s1, s2), dlog(scale))
            elif KIND == DK_EXPECT:
                r = _expect[T, DIST](_operand(plan, 0, i, o0), _operand(plan, 6, i, o6), s1, s2, loc, scale,
                                  plan[unsafe_offset=TP_FLAG] != 0)
            else:
                r = _expect_by_quantile[T, M, DIST, KIND](_operand(plan, 0, i, o0), _operand(plan, 6, i, o6), s1, s2, D64_ZERO,
                                                    loc, scale, plan[unsafe_offset=TP_FLAG] != 0)
    put_word(plan, i, r, dst)
