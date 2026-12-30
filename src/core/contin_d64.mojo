# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ONE BODY OF THE FURTHER CONTINUOUS DISTRIBUTIONS (lane w745, 2026-12-23): scipy.stats' expon, lognorm, uniform,
weibull_min, weibull_max, cauchy, logistic, laplace, gumbel_r, gumbel_l, genextreme, pareto, genpareto, rayleigh,
invgamma, invgauss, halfnorm, halfcauchy, truncnorm, triang, powerlaw, loggamma, fisk, maxwell, chi, exponweib, exponpow,
gompertz, loglaplace, vonmises, nct, ncx2, ncf, skewnorm, johnsonsu and johnsonsb over binary64 WORDS
(core/d64_words.mojo), so the same function is the host loop's and every GPU kernel's. One body with a row per
distribution in each small table below (its domain, its support, its density, its tails, its quantile); their moments and
entropies are core/contin_moments.mojo's rows.

WHO CALLS IT. `stats.<d>.cdf` .. `logsf` (core/special_tails_eval.mojo: the distributions ST_MORE + CONT_* of the one tail
table, whose `_dist_eval` applies loc and scale), the summaries (core/stats_dist_eval.mojo) and the reference
distributions of ks_1samp and kstest (x_prep/stats_ktests.mojo).

THE MATHEMATICS is core/tails_d64.mojo's and core/special_d64.mojo's: no incomplete gamma or beta, normal tail or log Gamma
of its own. A distribution is a monotone map of a base law, so its two tails, their logarithms and its quantiles come from
two table rows, the map and its inverse:
  E, exponential   the cumulative hazard E(x), upper tail e^-E (`_hazard_side` 1): expon x, weibull_min x^c, gumbel_l e^x,
                   rayleigh x^2 / 2, pareto b log x, genpareto log1p(c x) / c, gompertz c expm1(x), exponpow expm1(x^b);
                   or lower tail e^-E (-1): weibull_max (-x)^c, gumbel_r e^-x, genextreme (1 - c x)^(1/c), powerlaw
                   -a log x, exponweib -a log(1 - e^(-x^c)). The other tail is -expm1(-E): both keep their digits
  Z, normal        lognorm log(x) / s, johnsonsu a + b asinh(x), johnsonsb a + b logit(x)
  L, logistic      logistic x, fisk c log(x);  laplace x, loglaplace c log(x) of the Laplace law
  t with 1 dof     cauchy, halfcauchy
  G, gamma         chi, maxwell, halfnorm at x^2 / 2, loggamma at e^x, invgamma at 1 / x (its tails exchanged)
and the laws with tails of their own:
  truncnorm   the logarithm of the normal mass of an interval, taken on the side of the interval where it has digits
  invgauss    Phi((x / mu - 1) / sqrt x) + e^(2 / mu) Phi(-(x / mu + 1) / sqrt x) in logarithms (Giner and Smyth 2016)
  vonmises    integral_x^pi e^(kappa cos t) dt with v = sin^2(t / 2) - sin^2(x / 2), a trapezoid rule in the logit of v
              (`_vm_upper`), over the integral from 0, pi I_0(kappa) by core/special_bessel_d64.mojo; cdf(x + 2 pi) =
              cdf(x) + 1
  skewnorm    for z < 0 and a > 0 the wedge (1 / pi) integral_a^inf e^(-z^2 (1 + t^2) / 2) / (1 + t^2) dt (Owen's T from the
              far side, no cancellation), a trapezoid rule in log(t^2 - a^2); the other signs by reflection
  ncx2, ncf   the Poisson mixture of central tails (Benton and Krishnamoorthy 2003), summed both ways from its largest
              term by the exact recurrences of the incomplete gamma and beta; the density the same sum of densities
  nct         the upper tail at t >= 0 as the integral of Phi(nc - t s) over the density of s = sqrt(V / df), and a small
              lower one as that of Phi(t s - nc), each a trapezoid rule about its one maximum; the density as Student's
              times e^(-nc^2 / 2) times a ratio of two integrals of the same form
A trapezoid rule's step follows from the strip its integrand is analytic in (each function's note), so its error is below
1e-15; it stops when a term falls below 1e-18 of the sum. The laws without a closed quantile (invgauss, vonmises, nct,
ncx2, ncf, skewnorm) solve their own tail by a bracketed Newton iteration on its logarithm, on the tail that holds at
most one half.

THE METHODS follow scipy.stats.rv_continuous 1.18. Two values differ from its formulas and are the density's limits: the
density at a finite end of the support where it is infinite is +inf for powerlaw (a < 1) and genextreme (c > 1), as
SciPy's own weibull_min and weibull_max answer.

No state, no allocation, no launch: a body that inlines into the host loop and every kernel.

ONE SITE A LARGE PART IN AN APPLE KERNEL (lane w953a, 2026-12-27; core/tails_d64.mojo's note at its imports has the reason: the
Mojo compiler's Metal path inlines every call, and a censored ncx2 kernel was 14 million instructions). The functions here
whose side is a compile-time UPPER are, for the skew normal and the noncentral laws, one body with the side as a Bool:
called with a compile-time word everywhere else, which folds to the statements that side had, and in an Apple kernel with
a run-time one (`.._side`), so that a law's tail, its logarithm, the other tail and both halves of a quantile reach the
one copy. Where two evaluations follow one another (a tail and then the other one, the first and the last term of a
mixture, a bracket's step and Newton's) they are there two turns of one loop, on the same operands in the same order. The
walks, the steps and the edges are shared by both forms; only which statement comes to the one site is written for the
Apple form apart: the same words on every column. nct and ncf (audit w953b): what a kernel reads of them, a tail, its far
logarithm, ncf's density, is an ask of one function (`cont_beta_ask`), so ncf's incomplete beta, some 450,000 instructions,
and nct's rule (lane w1002: it reads no incomplete beta) stand once in it.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dfma, dsqrt, dneg, dabs, deq, dgt, dge, dlt, dle, disnan, dfrom_int, dfloor, dmax, dmin, dto_int,
)
from core.d64_math import dcospi, dsinpi
from core.d64_pairs import pair_log_core, pair_log_split, pair_product, pair_sum
from core.atan_d64 import datan_pos
from core.special_bessel_d64 import _hypotenuse, sx_i0_scaled
from core.special_d64 import (
    sd_erf, sd_expit, sd_expm1, sd_gammaln, sd_gammaln_pub, sd_lgamma1p, sd_log1mexp, sd_log1p, sd_log_expit, sd_logaddexp, sd_logit,
    sd_ndtr, sd_ndtr_held, sd_ndtri, sd_xlog1py, sd_xlogy,
)
from core.special_dist_d64 import gl16_at
from core.special_erf_d64 import sx_erfcx
from core.tails_d64 import (
    D_BETA_FAR, D_BETA_FRONT, D_BETA_POWER, D_BETA_VALUE, _FAR_LEVEL, _d_gamma_log_front, _d_odds_share, _d_part_far,
    _d_log1pmx, _d_stirling_tail, d_beta_ask,
    d_beta_lead_log, d_beta_log_front, d_beta_power, d_beta_side, d_chdtr, d_chdtrc, d_chi2_logpdf,
    d_gamma_lead_log, d_gamma_log_fronts, d_gamma_low_log, d_gamma_power, d_gamma_powers, d_gamma_side, d_gammainc,
    d_gamma_logpdf_end, d_gammaincc, d_log_gamma_side,
    d_gammaincinv, d_gammainccinv, d_log_beta_lower, d_log_gamma_tail, d_log_ndtr, d_mills, d_norm_logpdf, d_normal_beyond,
    d_normal_sf2,
    d_t_logpdf, d_f_far_shift,
)

#: the distributions, one row each in every table below (scipy.stats' name, its shape parameters in SciPy's order)
comptime CONT_EXPON = 0
comptime CONT_LOGNORM = 1       # s
comptime CONT_UNIFORM = 2
comptime CONT_WEIBULL_MIN = 3   # c
comptime CONT_WEIBULL_MAX = 4   # c
comptime CONT_CAUCHY = 5
comptime CONT_LOGISTIC = 6
comptime CONT_LAPLACE = 7
comptime CONT_GUMBEL_R = 8
comptime CONT_GUMBEL_L = 9
comptime CONT_GENEXTREME = 10   # c
comptime CONT_PARETO = 11       # b
comptime CONT_GENPARETO = 12    # c
comptime CONT_RAYLEIGH = 13
comptime CONT_INVGAMMA = 14     # a
comptime CONT_INVGAUSS = 15     # mu
comptime CONT_HALFNORM = 16
comptime CONT_HALFCAUCHY = 17
comptime CONT_TRUNCNORM = 18    # a, b
comptime CONT_TRIANG = 19       # c
comptime CONT_POWERLAW = 20     # a
comptime CONT_LOGGAMMA = 21     # c
comptime CONT_FISK = 22         # c
comptime CONT_MAXWELL = 23
comptime CONT_CHI = 24          # df
comptime CONT_EXPONWEIB = 25    # a, c
comptime CONT_EXPONPOW = 26     # b
comptime CONT_GOMPERTZ = 27     # c
comptime CONT_LOGLAPLACE = 28   # c
comptime CONT_VONMISES = 29     # kappa
comptime CONT_NCT = 30          # df, nc
comptime CONT_NCX2 = 31         # df, nc
comptime CONT_NCF = 32          # dfn, dfd, nc
comptime CONT_SKEWNORM = 33     # a
comptime CONT_JOHNSONSU = 34    # a, b
comptime CONT_JOHNSONSB = 35    # a, b
comptime CONT_COUNT = 36

comptime _PI = UInt64(0x400921FB54442D18)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _NINE_TENTHS = bitcast[DType.uint64](Float64(0.9))
comptime _TENTH = bitcast[DType.uint64](Float64(0.1))
comptime _FIFTH = bitcast[DType.uint64](Float64(0.2))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _THIRTY = bitcast[DType.uint64](Float64(30.0))
comptime _SQRT_HALF_PI = bitcast[DType.uint64](Float64(1.2533141373155003))
comptime _FORTY = bitcast[DType.uint64](Float64(40.0))
comptime _EIGHTY = bitcast[DType.uint64](Float64(80.0))
comptime _SEVEN_HUNDRED = bitcast[DType.uint64](Float64(700.0))
comptime _E8 = bitcast[DType.uint64](Float64(1.0e8))
comptime _E_8 = bitcast[DType.uint64](Float64(1.0e-8))
comptime _E_9 = bitcast[DType.uint64](Float64(1.0e-9))
comptime _E_15 = bitcast[DType.uint64](Float64(1.0e-15))
comptime _E_17 = bitcast[DType.uint64](Float64(1.0e-17))
#: a term of a sum below this fraction of it, and falling, ends it
comptime CONT_STOP = bitcast[DType.uint64](Float64(1.0e-18))
comptime _E_300 = bitcast[DType.uint64](Float64(1.0e-300))
#: below it e^l is a subnormal number (2^-1022 is e^-708.396; `dexp` rounds into them once, lanes w867 and w868): `_low_quantile`
#: forms ncf's x from log x there
comptime _EXP_LEAST = bitcast[DType.uint64](Float64(-708.0))
#: `quantile_solve`: a bracket in log x that ends below this is offered to the law's leading power (`SolvedLaw.low_quantile`)
comptime _LOW_FROM = bitcast[DType.uint64](Float64(-40.0))
comptime _LOG_E300 = bitcast[DType.uint64](Float64(690.0))
#: skewnorm's shape is taken as at most this (its cube stays a float64; the law is the half normal's long before)
comptime _E100 = bitcast[DType.uint64](Float64(1.0e100))
#: THE CAPS of the loops, each of which stops by its own rule (audit w760: what is answered where one would be reached):
#: the mixture's terms, about 9 sqrt(j0) either way from the largest one's number j0 (ncx2, ncf): past j0 = _WIDE_FROM, where they are
#: millions, ncx2 has a closed form and ncf's terms are taken a stride apart (HUGE NONCENTRALITIES, below; it was NaN from nc = 2e14
#: on); a trapezoid rule's nodes, a few hundred (nct's at a tiny df, whose terms fall as e^(df v) only, and at an nc
#: far above df, whose Phi is a jump: `_nct_rule`'s note, A SLOW END and THE BENT RULE; both were NaN); the bracket's doublings
#: (every finite float64 is passed in fewer) and the
#: Newton steps (a bisection halves the bracket of float64 words, so 200 steps end any): the value reached
comptime _MIX_TERMS = 200000000
comptime _WIDE_FROM_TERM = bitcast[DType.uint64](Float64(1.0e12))
comptime CONT_NODES = 4000000
comptime _DOUBLINGS = 1100
comptime _STEPS = 200
#: words the elements of a law share, written out so that none of them forms one: pi - _PI, log(pi), log(2 / pi), phi(0),
#: e^(-1/4), and the narrow interval's bound and coefficients (`_log_normal_mass`)
comptime _PI_LOW = UInt64(0x3CA1A62633145C07)
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _LOG_2_OVER_PI = bitcast[DType.uint64](Float64(-0.45158270528945486))
comptime _PHI0 = bitcast[DType.uint64](Float64(0.39894228040143268))
comptime _E_QUARTER = bitcast[DType.uint64](Float64(0.77880078307140487))
comptime _NARROW = bitcast[DType.uint64](Float64(0.03125))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _FIFTEEN = bitcast[DType.uint64](Float64(15.0))
comptime _FORTY_FIVE = bitcast[DType.uint64](Float64(45.0))
comptime _I6 = bitcast[DType.uint64](Float64(0.16666666666666666))
comptime _I120 = bitcast[DType.uint64](Float64(0.0083333333333333333))
comptime _I5040 = bitcast[DType.uint64](Float64(0.00019841269841269841))


# ================================================================ small shared pieces


@always_inline
def _sinh(x: D64) -> D64:
    """sinh through expm1, so a small x keeps its digits; +-inf where e^|x| overflows."""
    var e = sd_expm1(dabs(x))
    var v = e if deq(e, D64_INF) else dmul(D64_HALF, dadd(e, ddiv(e, dadd(e, D64_ONE))))
    return dneg(v) if dlt(x, D64_ZERO) else v


@always_inline
def _asinh(x: D64) -> D64:
    """asinh through log1p, so a small x keeps its digits; log(2 |x|) past 1e8."""
    var ax = dabs(x)
    var v: D64
    if dgt(ax, _E8):
        v = dadd(dlog(ax), _LN2)
    else:
        var x2 = dmul(ax, ax)
        v = sd_log1p(dadd(ax, ddiv(x2, dadd(D64_ONE, dsqrt(dadd(D64_ONE, x2))))))
    return dneg(v) if dlt(x, D64_ZERO) else v


@always_inline
def _log1p_square(x: D64) -> D64:
    """log(1 + x^2) without overflow."""
    var ax = dabs(x)
    if dle(ax, D64_ONE):
        return sd_log1p(dmul(ax, ax))
    var r = ddiv(D64_ONE, ax)
    return dadd(dmul(D64_TWO, dlog(ax)), sd_log1p(dmul(r, r)))


@always_inline
def _sin_half_square(x: D64) -> D64:
    """sin^2(x / 2)."""
    var s = dsinpi(ddiv(x, dmul(D64_TWO, _PI)))
    return dmul(s, s)


@always_inline
def _positive(x: D64) -> Bool:
    """x > 0 and finite (False for NaN)."""
    return dgt(x, D64_ZERO) and not deq(x, D64_INF)


@always_inline
def _finite(x: D64) -> Bool:
    return not disnan(x) and not deq(dabs(x), D64_INF)


@always_inline
def _normal_low(z: D64) -> D64:
    """Phi(z): past -4 by `d_normal_beyond`, down to the least subnormal (lane w868). It rises from each float64 to the next (lane
    w870): e to the logarithm's value stood up to 2e-13 of the tail from `sd_ndtr` where the two changed over at -30, and one step
    of z moves it by 1.1e-13. At -4 `sd_ndtr` is 1.4e-15 of itself above the other form (c = 4 / sqrt 2 is rounded down by
    2.5e-16), and one step below moves it by 3.8e-15."""
    return d_normal_beyond(dneg(z)) if dlt(z, dneg(_FOUR)) else sd_ndtr(z)


@always_inline
def normal_outside_log(z: D64) -> D64:
    """log P(|N(0, 1)| > z), z >= 0: log 2 + log Phi(-z), and below 1/2, where those two cancel, log1p of the mass inside (lane
    w868: levy's logcdf at 1e24 was right to four digits)."""
    if dlt(z, D64_HALF):
        return sd_log1p(dneg(sd_erf(ddiv(z, _SQRT2))))
    return dadd(_LN2, d_log_ndtr(dneg(z)))


def chi_log_norm(a: D64) -> D64:
    """log of the integral of exp(2 a (v - expm1(2 v) / 2)) over the line, a > 0: g = a e^(2 v) turns it into
    e^a a^-a Gamma(a) / 2, for a >= 10 sqrt(2 pi / a) e^delta(a) / 2 (Stirling's form, no large terms). Between 1/2 and 5/2 log Gamma is
    `sd_gammaln_pub`'s, near 0 to its own digits: Stirling's sum is rounded in steps of 2^-48, 16 last places of every tail of nct(2, nc)
    where log Gamma(1) is 0 (lane w1154)."""
    if dge(a, _TEN):
        return dadd(dsub(dsub(_LOG_SQRT_2PI, _LN2), dmul(D64_HALF, dlog(a))), _d_stirling_tail(a))
    return dsub(dadd(dsub(a, dmul(a, dlog(a))), sd_gammaln_pub(a)), _LN2)


@always_inline
def chi_exponent(a: D64, v: D64) -> D64:
    """2 a (v - expm1(2 v) / 2): the log density of v = log(g / a) / 2, g of the gamma law a, less `chi_log_norm`. For |v| up to
    1/16 its series -a (w^2 / 2) (1 + w / 3 (1 + w / 4 (.. (1 + w / 12)))), w = 2 v (the next term is below 1e-17 of it):
    the two terms agree to the order v there, which a large a makes the whole answer (lane w831)."""
    var w = dmul(D64_TWO, v)
    if dgt(dabs(w), _EIGHTH):
        return dmul(dmul(D64_TWO, a), dsub(v, dmul(D64_HALF, sd_expm1(w))))
    var s = D64_ONE
    for k in range(12, 2, -1):  # small-loop(the series' ten terms of one scalar)
        s = dadd(D64_ONE, dmul(ddiv(w, dfrom_int(k)), s))
    return dneg(dmul(dmul(a, dmul(D64_HALF, dmul(w, w))), s))


# ================================================================ the domain and the support


@always_inline
def cont_ok[DIST: Int](s1: D64, s2: D64, s3: D64) -> Bool:
    """The shape parameters are in their domain (SciPy's `_argcheck`, an infinite one refused except nct's df; False for
    NaN)."""
    comptime if (DIST == CONT_EXPON or DIST == CONT_UNIFORM or DIST == CONT_CAUCHY or DIST == CONT_LOGISTIC
                 or DIST == CONT_LAPLACE or DIST == CONT_GUMBEL_R or DIST == CONT_GUMBEL_L or DIST == CONT_RAYLEIGH
                 or DIST == CONT_HALFNORM or DIST == CONT_HALFCAUCHY or DIST == CONT_MAXWELL):
        return True
    elif DIST == CONT_GENEXTREME or DIST == CONT_GENPARETO or DIST == CONT_SKEWNORM:
        return _finite(s1)
    elif DIST == CONT_TRUNCNORM:
        return dlt(s1, s2)
    elif DIST == CONT_TRIANG:
        return dge(s1, D64_ZERO) and dle(s1, D64_ONE)
    elif DIST == CONT_VONMISES:
        return dge(s1, D64_ZERO) and not deq(s1, D64_INF)
    elif DIST == CONT_NCT:
        return dgt(s1, D64_ZERO) and _finite(s2)
    elif DIST == CONT_NCX2:
        return _positive(s1) and dge(s2, D64_ZERO) and not deq(s2, D64_INF)
    elif DIST == CONT_NCF:
        return _positive(s1) and _positive(s2) and dge(s3, D64_ZERO) and not deq(s3, D64_INF)
    elif DIST == CONT_JOHNSONSU or DIST == CONT_JOHNSONSB:
        return _finite(s1) and _positive(s2)
    elif DIST == CONT_EXPONWEIB:
        return _positive(s1) and _positive(s2)
    else:
        return _positive(s1)


@always_inline
def cont_lower[DIST: Int](s1: D64, s2: D64) -> D64:
    """The lower end of the standardized support."""
    comptime if (DIST == CONT_WEIBULL_MAX or DIST == CONT_CAUCHY or DIST == CONT_LOGISTIC or DIST == CONT_LAPLACE
                 or DIST == CONT_GUMBEL_R or DIST == CONT_GUMBEL_L or DIST == CONT_LOGGAMMA or DIST == CONT_VONMISES
                 or DIST == CONT_NCT or DIST == CONT_SKEWNORM or DIST == CONT_JOHNSONSU):
        return D64_NEG_INF
    elif DIST == CONT_GENEXTREME:
        return ddiv(D64_ONE, s1) if dlt(s1, D64_ZERO) else D64_NEG_INF
    elif DIST == CONT_TRUNCNORM:
        return s1
    elif DIST == CONT_PARETO:
        return D64_ONE
    else:
        return D64_ZERO


@always_inline
def cont_upper[DIST: Int](s1: D64, s2: D64) -> D64:
    """The upper end of the standardized support."""
    comptime if DIST == CONT_UNIFORM or DIST == CONT_TRIANG or DIST == CONT_POWERLAW or DIST == CONT_JOHNSONSB:
        return D64_ONE
    elif DIST == CONT_WEIBULL_MAX:
        return D64_ZERO
    elif DIST == CONT_GENEXTREME:
        return ddiv(D64_ONE, s1) if dgt(s1, D64_ZERO) else D64_INF
    elif DIST == CONT_GENPARETO:
        return ddiv(dneg(D64_ONE), s1) if dlt(s1, D64_ZERO) else D64_INF
    elif DIST == CONT_TRUNCNORM:
        return s2
    else:
        return D64_INF


# ================================================================ the exponential family of maps


def _hazard_side(dist: Int) -> Int:
    """(compile time) 1: the upper tail is e^-E; -1: the lower tail is; 0: no law of this family."""
    if (dist == CONT_EXPON or dist == CONT_WEIBULL_MIN or dist == CONT_GUMBEL_L or dist == CONT_RAYLEIGH
            or dist == CONT_PARETO or dist == CONT_GENPARETO or dist == CONT_GOMPERTZ or dist == CONT_EXPONPOW):
        return 1
    if (dist == CONT_WEIBULL_MAX or dist == CONT_GUMBEL_R or dist == CONT_GENEXTREME or dist == CONT_POWERLAW
            or dist == CONT_EXPONWEIB):
        return -1
    return 0


@always_inline
def _log1p_product(c: D64, x: D64) -> D64:
    """log(1 + c x), c and x finite: log |c| + log |x| where the product is above the float64 range (lane w834)."""
    var p = dmul(c, x)
    if deq(p, D64_INF):
        return dadd(dlog(dabs(c)), dlog(dabs(x)))
    return sd_log1p(p)


@always_inline
def _expm1_over(t: D64, c: D64) -> D64:
    """expm1(t) / c, t a multiple of c != 0: e^(t - log |c|) with c's sign where e^t nears the end of the float64 range, which a
    large c brings back into it (lane w834)."""
    if dgt(t, _SEVEN_HUNDRED):
        var far = dexp(dsub(t, dlog(dabs(c))))
        return dneg(far) if dlt(c, D64_ZERO) else far
    return ddiv(sd_expm1(t), c)


@always_inline
def _gev_log(x: D64, c: D64) -> D64:
    """genextreme's log E = log1p(-c x) / c, -x at c = 0."""
    return dneg(x) if deq(c, D64_ZERO) else ddiv(_log1p_product(dneg(c), x), c)


@always_inline
def _hazard_of[DIST: Int](x: D64, s1: D64, s2: D64) -> D64:
    """E(x) inside the support (the module note)."""
    comptime if DIST == CONT_EXPON:
        return x
    elif DIST == CONT_WEIBULL_MIN:
        return dexp(dmul(s1, dlog(x)))
    elif DIST == CONT_WEIBULL_MAX:
        return dexp(dmul(s1, dlog(dneg(x))))
    elif DIST == CONT_GUMBEL_R:
        return dexp(dneg(x))
    elif DIST == CONT_GUMBEL_L:
        return dexp(x)
    elif DIST == CONT_GENEXTREME:
        return dexp(_gev_log(x, s1))
    elif DIST == CONT_PARETO:
        return dmul(s1, dlog(x))
    elif DIST == CONT_GENPARETO:
        return x if deq(s1, D64_ZERO) else ddiv(_log1p_product(s1, x), s1)
    elif DIST == CONT_RAYLEIGH:
        return dmul(D64_HALF, dmul(x, x))
    elif DIST == CONT_POWERLAW:
        return dneg(dmul(s1, dlog(x)))
    elif DIST == CONT_EXPONWEIB:
        # log(1 - e^-y) is log y where y = x^c has left the float64 range: a small a still has mass there (lane w831)
        var ly = dmul(s2, dlog(x))
        var y = dexp(ly)
        return dneg(dmul(s1, sd_log1mexp(y) if dgt(y, _E_300) else ly))
    elif DIST == CONT_EXPONPOW:
        return sd_expm1(dexp(dmul(s1, dlog(x))))
    else:
        return dmul(s1, sd_expm1(x))


@always_inline
def _hazard_log_of[DIST: Int](x: D64, e: D64, s1: D64, s2: D64) -> D64:
    """log E(x) where E = e is below 1e-300 (lane w831): the map's own logarithm, so the logarithm of the tail 1 - e^-E goes on
    below the float64 range."""
    comptime if DIST == CONT_WEIBULL_MIN or DIST == CONT_EXPONPOW:
        return dmul(s1, dlog(x))
    elif DIST == CONT_WEIBULL_MAX:
        return dmul(s1, dlog(dneg(x)))
    elif DIST == CONT_GUMBEL_R:
        return dneg(x)
    elif DIST == CONT_GUMBEL_L:
        return x
    elif DIST == CONT_GENEXTREME:
        return _gev_log(x, s1)
    elif DIST == CONT_RAYLEIGH:
        return dsub(dmul(D64_TWO, dlog(x)), _LN2)
    elif DIST == CONT_EXPONWEIB:
        return dsub(dlog(s1), dexp(dmul(s2, dlog(x))))
    else:
        return dlog(e)


@always_inline
def exponweib_log_y(e: D64, a: D64) -> D64:
    """exponweib: log y, y = x^c = -log(1 - e^(-E / a))."""
    var t = ddiv(e, a)
    if dgt(t, _FORTY):
        return dneg(t)  # y = e^-t (1 + e^-t / 2 + ..)
    return dlog(dneg(sd_log1mexp(t)))


@always_inline
def hazard_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64) -> D64:
    """x with E(x) = e, w = log e given beside it."""
    comptime if DIST == CONT_EXPON:
        return e
    elif DIST == CONT_WEIBULL_MIN:
        return dexp(ddiv(w, s1))
    elif DIST == CONT_WEIBULL_MAX:
        return dneg(dexp(ddiv(w, s1)))
    elif DIST == CONT_GUMBEL_R:
        return dneg(w)
    elif DIST == CONT_GUMBEL_L:
        return w
    elif DIST == CONT_GENEXTREME:
        return dneg(w) if deq(s1, D64_ZERO) else dneg(_expm1_over(dmul(s1, w), s1))
    elif DIST == CONT_PARETO:
        return dexp(ddiv(e, s1))
    elif DIST == CONT_GENPARETO:
        return e if deq(s1, D64_ZERO) else _expm1_over(dmul(s1, e), s1)
    elif DIST == CONT_RAYLEIGH:
        return dsqrt(dmul(D64_TWO, e))
    elif DIST == CONT_POWERLAW:
        return dexp(dneg(ddiv(e, s1)))
    elif DIST == CONT_EXPONWEIB:
        return dexp(ddiv(exponweib_log_y(e, s1), s2))
    elif DIST == CONT_EXPONPOW:
        return dexp(ddiv(dlog(sd_log1p(e)), s1))
    else:
        return sd_log1p(ddiv(e, s1))


@always_inline
def hazard_log_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64) -> D64:
    """log |x| of `hazard_inverse` for the laws that are a power of a base law (weibull_min, weibull_max, exponweib, exponpow): at a
    large power x stands next to 1, and x - 1 has its digits from here (lane w831)."""
    comptime if DIST == CONT_WEIBULL_MIN or DIST == CONT_WEIBULL_MAX:
        return ddiv(w, s1)
    elif DIST == CONT_EXPONWEIB:
        return ddiv(exponweib_log_y(e, s1), s2)
    else:
        comptime assert DIST == CONT_EXPONPOW, "a law that is no power"
        return ddiv(dlog(sd_log1p(e)), s1)


# ================================================================ the other families of maps


def _normal_map(dist: Int) -> Bool:
    return dist == CONT_LOGNORM or dist == CONT_JOHNSONSU or dist == CONT_JOHNSONSB


def _logistic_map(dist: Int) -> Bool:
    return dist == CONT_LOGISTIC or dist == CONT_FISK


def _laplace_map(dist: Int) -> Bool:
    return dist == CONT_LAPLACE or dist == CONT_LOGLAPLACE


def _gamma_map(dist: Int) -> Bool:
    return (dist == CONT_CHI or dist == CONT_MAXWELL or dist == CONT_HALFNORM or dist == CONT_LOGGAMMA
            or dist == CONT_INVGAMMA)


@always_inline
def _base_of[DIST: Int](x: D64, s1: D64, s2: D64) -> D64:
    """The base law's value of x inside the support (the normal, logistic and Laplace maps)."""
    comptime if DIST == CONT_LOGNORM:
        return ddiv(dlog(x), s1)
    elif DIST == CONT_JOHNSONSU:
        return dadd(s1, dmul(s2, _asinh(x)))
    elif DIST == CONT_JOHNSONSB:
        return dadd(s1, dmul(s2, sd_logit(x)))
    elif DIST == CONT_FISK or DIST == CONT_LOGLAPLACE:
        return dmul(s1, dlog(x))
    else:
        return x


@always_inline
def base_inverse[DIST: Int](z: D64, s1: D64, s2: D64) -> D64:
    """x whose base value is z."""
    comptime if DIST == CONT_LOGNORM:
        return dexp(dmul(s1, z))
    elif DIST == CONT_JOHNSONSU:
        return _sinh(ddiv(dsub(z, s1), s2))
    elif DIST == CONT_JOHNSONSB:
        return _d_odds_share(ddiv(dsub(z, s1), s2))  # (e^l itself far below 0: 1 / (1 + e^709) is 0, lane w868)
    elif DIST == CONT_FISK or DIST == CONT_LOGLAPLACE:
        return dexp(ddiv(z, s1))
    else:
        return z


@always_inline
def _gamma_shape[DIST: Int](s1: D64) -> D64:
    """The gamma law's shape: chi df / 2, maxwell 3 / 2, halfnorm 1 / 2, loggamma c, invgamma a."""
    comptime if DIST == CONT_CHI:
        return dmul(D64_HALF, s1)
    elif DIST == CONT_MAXWELL:
        return _THREE_HALVES
    elif DIST == CONT_HALFNORM:
        return D64_HALF
    else:
        return s1


@always_inline
def _chi_log_y(x: D64) -> D64:
    """log(x^2 / 2), also where x^2 leaves the float64 range."""
    return dsub(dmul(D64_TWO, dlog(x)), _LN2)


@always_inline
def gamma_low_tail[UPPER: Bool](a: D64, log_y: D64) -> D64:
    """The gamma law's lower or UPPER tail at a y below 1e-300, from log y (`d_gamma_low_log`): the lower one is y^a / Gamma(a + 1),
    no small number at a small a (lane w831: it was answered as 0)."""
    var level = d_gamma_low_log(a, log_y)
    return dneg(sd_expm1(level)) if UPPER else dexp(level)


@always_inline
def gamma_low_log_tail[UPPER: Bool](a: D64, log_y: D64) -> D64:
    """`gamma_low_tail`'s logarithm."""
    var level = d_gamma_low_log(a, log_y)
    return sd_log1mexp(dneg(level)) if UPPER else level


@always_inline
def gamma_low_quantile[UPPER: Bool](a: D64, q: D64) -> D64:
    """log y of the gamma law's lower (or UPPER) quantile at q where y is below 1e-300."""
    return d_gamma_lead_log(a, sd_log1p(dneg(q)) if UPPER else dlog(q))


@always_inline
def _gamma_map_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64) -> D64:
    """`cont_log_tail` of the maps of the gamma law: that law's own logarithms, below the float64 range too."""
    var a = _gamma_shape[DIST](s1)
    comptime if DIST == CONT_LOGGAMMA:
        if dlt(x, dneg(_SEVEN_HUNDRED)):
            return gamma_low_log_tail[UPPER](a, x)
        return d_log_gamma_tail[UPPER](a, dexp(x))
    elif DIST == CONT_INVGAMMA:
        return d_log_gamma_tail[not UPPER](a, ddiv(D64_ONE, x))
    else:
        var y = dmul(D64_HALF, dmul(x, x))
        if dlt(y, _E_300):
            return gamma_low_log_tail[UPPER](a, _chi_log_y(x))
        return d_log_gamma_tail[UPPER](a, y)


def _is_gamma_site(dist: Int) -> Bool:
    """(compile time) The maps of the gamma law that `_gamma_map_side` answers."""
    return _gamma_map(dist) and dist != CONT_HALFNORM


@always_inline
def _gamma_map_side[DIST: Int](x: D64, s1: D64, upper: Bool, log: Bool) -> D64:
    """A tail of chi, maxwell, loggamma or invgamma inside the support (`_own_tail`'s rows), or for `log` its logarithm
    (`_gamma_map_log_tail`), in an Apple kernel with the side a run-time word (the module note, ONE SITE; audit w953b): the
    same calls, P and Q once and not once a side."""
    var a = _gamma_shape[DIST](s1)
    var y: D64
    comptime if DIST == CONT_INVGAMMA:
        y = ddiv(D64_ONE, x)
    else:
        var low: Bool
        comptime if DIST == CONT_LOGGAMMA:
            low = dlt(x, dneg(_SEVEN_HUNDRED))
            y = dexp(x)
        else:
            y = dmul(D64_HALF, dmul(x, x))
            low = dlt(y, _E_300)
        if low:
            var level = d_gamma_low_log(a, x if DIST == CONT_LOGGAMMA else _chi_log_y(x))
            if upper:
                return sd_log1mexp(dneg(level)) if log else dneg(sd_expm1(level))
            return level if log else dexp(level)
    var side = upper != (DIST == CONT_INVGAMMA)  # (1 / x falls: the tails change places)
    return d_log_gamma_side(a, y, side) if log else d_gamma_side(a, y, side)


@always_inline
def _cauchy_low(t: D64) -> D64:
    """P(T <= t) of Student's t with one degree of freedom: 1 / (pi |t|) below -1e8, where 1 / (3 t^2) is lost beside 1
    (and t^2 may overflow)."""
    if dlt(t, dneg(_E8)):
        return ddiv(D64_ONE, dmul(_PI, dneg(t)))
    # BITS CHANGE (lane w953, 2026-12-27, every column and the host together): the Cauchy CDF 1/2 + atan(t) / pi from the arc
    # tangent itself, atan(1 / |t|) / pi below 0 and 1 less it from 0 on (no difference from 1/2 is formed, so the small tail
    # keeps its digits). ERROR, by its roundings: 1 / |t| 1.1e-16, passed on whole at the most (|x atan'(x) / atan(x)| <= 1),
    # `datan_pos` 2e-16, the division by the rounded pi 1.5e-16: below 5e-16 of the tail, at any t; at -1e8 the first line and
    # this one are 3.4e-17 apart. Until now it was `d_stdtr(1, t)`, the regularized incomplete beta at shapes (1/2, 1/2): a
    # continued fraction and its prefix of logarithms, whose own rounding was some 1e-15 of the tail, so the two differ by
    # about 2e-15 at the most. In an Apple kernel, where the Mojo compiler's Metal path inlines every call, that was the whole
    # incomplete beta once for every site of this function. cauchy, halfcauchy, foldcauchy, skewcauchy, skewnorm (its wedge near
    # 0) and levy_stable at alpha 1, beta 0 move in their last places on every column alike.
    if dlt(t, D64_ZERO):
        return ddiv(datan_pos(ddiv(D64_ONE, dneg(t))), _PI)
    return dsub(D64_ONE, ddiv(datan_pos(ddiv(D64_ONE, dabs(t))), _PI))


# ================================================================ truncnorm


@always_inline
def _is_narrow(m: D64, h: D64) -> Bool:
    """Whether (m - h, m + h) is narrow for the normal density: h max(1, |m|) at most 1/32 (False at an infinite end)."""
    return dle(dmul(h, dmax(D64_ONE, dabs(m))), _NARROW)


@always_inline
def _narrow_excess(m: D64, h: D64) -> D64:
    """(Phi(m + h) - Phi(m - h)) / (2 h phi(m)) less 1 where that is narrow (`_is_narrow`): He2(m) h^2 / 6 + He4(m) h^4 / 120 +
    He6(m) h^6 / 5040, He the Hermite polynomials: the next term is below 1e-15 (audit w760). The one series of the narrow
    interval: `_narrow_over_density` takes its logarithm, alpha's upper tail (core/law_maps_first.mojo) the value itself."""
    var h2 = dmul(h, h)
    var m2 = dmul(m, m)
    var c6 = dmul(dsub(dmul(dadd(dmul(dsub(m2, _FIFTEEN), m2), _FORTY_FIVE), m2), _FIFTEEN), _I5040)
    var c4 = dmul(dadd(dmul(dsub(m2, _SIX), m2), _THREE), _I120)
    return dmul(dadd(dmul(dadd(dmul(c6, h2), c4), h2), dmul(dsub(m2, D64_ONE), _I6)), h2)


@always_inline
def _narrow_over_density(m: D64, h: D64) -> D64:
    """log((Phi(m + h) - Phi(m - h)) / phi(m)) where that is narrow (`_is_narrow`): `_log_narrow_mass` adds the density at m,
    `_mass_over_density` moves it to the point nearest 0."""
    return dadd(dlog(dmul(D64_TWO, h)), sd_log1p(_narrow_excess(m, h)))


@always_inline
def _log_narrow_mass(m: D64, h: D64) -> D64:
    """log(Phi(m + h) - Phi(m - h)) where that is narrow (`_is_narrow`), from the middle and half the width as given (a
    caller that holds them exactly does not round them into ends: foldnorm near 0, lane w836)."""
    return dadd(d_norm_logpdf(m), _narrow_over_density(m, h))


@always_inline
def _mills(t: D64) -> D64:
    """Mills' ratio Q(t) / phi(t) = sqrt(pi / 2) erfcx(t / sqrt 2), t above -37."""
    return dmul(_SQRT_HALF_PI, sx_erfcx(ddiv(t, _SQRT2)))


@always_inline
def _nearest_zero(a: D64, b: D64) -> D64:
    """The point of [a, b] where the normal density is largest."""
    return dmin(b, dmax(a, D64_ZERO))


def _mass_over_density(a: D64, b: D64) -> D64:
    """log((Phi(b) - Phi(a)) / phi(p)), a < b, p = `_nearest_zero`(a, b) (lane w831): the density at p taken out, no term is of the
    size p^2 / 2, whose last place is the whole answer far out (truncnorm(1e6, inf).sf erred by 1e-4 of itself). On one side
    of 0 it is M(lo) - e^(-(hi - lo) (hi + lo) / 2) M(hi), M Mills' ratio, across it log1p(-(Phi(a) + Phi(-b))). Where the
    interval is narrow (`_is_narrow`) both would cancel, and it is `_narrow_over_density` moved from the middle m to p."""
    return _mass_over_density_inlined(a, b)


@always_inline
def _mass_over_density_inlined(a: D64, b: D64) -> D64:
    """`_mass_over_density`'s body, for a loop's turns in an Apple kernel (`truncnorm_log_side`; the module note, ONE SITE)."""
    var h = dmul(D64_HALF, dsub(b, a))
    var m = dadd(a, h)
    if _is_narrow(m, h):
        # (m^2 - p^2) / 2 from m - p, which is h or -h exactly on one side of 0
        var p = _nearest_zero(a, b)
        var off = h if dgt(a, D64_ZERO) else (dneg(h) if dlt(b, D64_ZERO) else m)
        var fall = dmul(D64_HALF, dmul(off, dadd(dmul(D64_TWO, p), off)))
        return dsub(_narrow_over_density(m, h), fall)
    var lo = dneg(b) if dlt(b, D64_ZERO) else a
    var hi = dneg(a) if dlt(b, D64_ZERO) else b
    if dlt(lo, D64_ZERO):
        # (plain tails: 1 is taken less their sum)
        return dadd(sd_log1p(dneg(dadd(sd_ndtr(lo), sd_ndtr(dneg(hi))))), _LOG_SQRT_2PI)
    var near = _mills(lo)
    if deq(hi, D64_INF):
        return dlog(near)
    var far = dmul(dexp(dneg(dmul(D64_HALF, dmul(dsub(hi, lo), dadd(hi, lo))))), _mills(hi))
    return dlog(dsub(near, far))


def _log_normal_mass(a: D64, b: D64) -> D64:
    """log(Phi(b) - Phi(a)), a < b (`_mass_over_density`)."""
    return dadd(_mass_over_density(a, b), d_norm_logpdf(_nearest_zero(a, b)))


@always_inline
def _mass_ratio_log_of(mass: D64, a: D64, b: D64, whole: D64, p: D64) -> D64:
    """The logarithm of the mass of [a, b] over that of the interval whose `_mass_over_density` is `whole`, p its nearest point,
    from `mass`, the `_mass_over_density` of [a, b]."""
    var near = _nearest_zero(a, b)
    return dsub(dsub(mass, whole), dmul(D64_HALF, dmul(dsub(near, p), dadd(near, p))))


@always_inline
def _truncnorm_part[ONE_SITE: Bool](z: D64, a: D64, b: D64, whole: D64, p: D64, below: Bool) -> D64:
    """The logarithm of the mass of [a, z] (`below`) or of [z, b] over that of [a, b], `whole` the `_mass_over_density` of [a, b]
    and p its nearest point: ONE BODY of a read of truncnorm's tail (lane w961; the two sides and the Apple kernel's turn
    were three texts of it). ONE_SITE: the mass by its inlined body, for a loop's turns in an Apple kernel."""
    var lo = a if below else z
    var hi = z if below else b
    var mass: D64
    comptime if ONE_SITE:
        mass = _mass_over_density_inlined(lo, hi)
    else:
        mass = _mass_over_density(lo, hi)
    return _mass_ratio_log_of(mass, lo, hi, whole, p)


@always_inline
def truncnorm_log_side(z: D64, a: D64, b: D64, whole: D64, upper: Bool) -> D64:
    """`_truncnorm_log_tail` IN AN APPLE KERNEL (the module note, ONE SITE; lane w953 round 5), `whole` the `_mass_over_density` of
    [a, b] given (truncnorm's `cont_log_shape` is that word: a caller that holds it does not form it again): the mass of the
    tail asked for, and above -0.1 the other tail's, are two turns at one site of `_mass_over_density` (some 180,000
    instructions a site; the censored fit's kernel held it thirteen times). The reads are `_truncnorm_part`'s, the ones
    `_truncnorm_log_tail` makes on the same operands in the same order.
    WHY THE TURNS ARE WRITTEN HERE AND THE TWO READS THERE (lane w961): the second read happens only where the first is above
    -0.1. One site of the mass in an Apple kernel needs a loop whose count the compiler cannot see (it would write a
    two-turn loop out again), so the count is raised at run time; the other columns would pay that loop's compares and
    selects on every value for nothing, so they keep the read written twice with the side a compile-time word.
    checks/native_tests/one_site_forms.mojo compares the two, and each has a fault arm of its own."""
    var p = _nearest_zero(a, b)
    var r = D64_ZERO
    var turns = 1  # (a run-time count, raised by the first turn where the tail is near 1: the loop stays one site)
    var turn = 0
    while turn < turns:  # small-loop(the tail asked for, and the other one where that is near 1)
        var below = upper == (turn == 1)  # the mass of [a, z] is read, else that of [z, b]
        r = _truncnorm_part[True](z, a, b, whole, p, below)
        if turn == 0 and dgt(r, dneg(_TENTH)):
            turns = 2
        turn += 1
    return sd_log1p(dneg(dexp(r))) if turns == 2 else r


def _truncnorm_log_tail[UPPER: Bool](z: D64, a: D64, b: D64) -> D64:
    """log of the lower or UPPER tail; above -0.1 from the other tail (SciPy's rule: the logarithm of a value near 1)."""
    var whole = _mass_over_density(a, b)
    comptime if is_apple_gpu():
        return truncnorm_log_side(z, a, b, whole, UPPER)
    else:
        # (the upper tail is the mass of [z, b], the lower one that of [a, z]: `_truncnorm_part`'s side, a compile-time word)
        var p = _nearest_zero(a, b)
        var r = _truncnorm_part[False](z, a, b, whole, p, not UPPER)
        if dgt(r, dneg(_TENTH)):
            return sd_log1p(dneg(dexp(_truncnorm_part[False](z, a, b, whole, p, UPPER))))
        return r


def _ndtri_log(lp: D64) -> D64:
    """x with log Phi(x) = lp, lp <= 0: the normal quantile of e^lp (of its complement above one half); below e^-690 the
    head of Phi's expansion, then Newton steps on log Phi."""
    if not dlt(lp, D64_ZERO):
        return D64_INF
    if dgt(lp, dneg(_LN2)):
        return dneg(sd_ndtri(dneg(sd_expm1(lp))))
    if dgt(lp, dneg(_LOG_E300)):
        return sd_ndtri(dexp(lp))
    if deq(lp, D64_NEG_INF):
        return D64_NEG_INF
    var r = dmul(dneg(D64_TWO), lp)
    var x = dneg(dsqrt(dsub(dsub(r, dmul(D64_TWO, _LOG_SQRT_2PI)), dlog(r))))
    for _ in range(4):  # small-loop(Newton steps of one scalar: the start is within 1e-3, each step squares it)
        var f = d_log_ndtr(x)
        x = dsub(x, dmul(dsub(f, lp), dexp(dsub(f, d_norm_logpdf(x)))))
    return x


def _truncnorm_ppf(log_q: D64, log_rest: D64, a: D64, b: D64) -> D64:
    """x with lower tail q, given log q and log(1 - q): Phi(x) = Phi(a) + q mass for a < 0, else its mirror, held to
    [a, b]."""
    var mass = _log_normal_mass(a, b)
    var x: D64
    if dlt(a, D64_ZERO):
        x = _ndtri_log(sd_logaddexp(d_log_ndtr(a), dadd(log_q, mass)))
    else:
        x = dneg(_ndtri_log(sd_logaddexp(d_log_ndtr(dneg(b)), dadd(log_rest, mass))))
    return dmin(b, dmax(a, x))


# ================================================================ invgauss


@always_inline
def _mills_slope_far(t: D64) -> D64:
    """1 - t M(t), minus the slope of Mills' ratio M, past 30: its series r (1 - 3 r + 15 r^2 - ..), r = 1 / t^2."""
    var r = ddiv(D64_ONE, dmul(t, t))
    var s = D64_ONE
    for k in range(17, 1, -2):  # small-loop(the series' eight terms of one scalar)
        s = dsub(D64_ONE, dmul(dmul(dfrom_int(k), r), s))
    return dmul(r, s)


def _invgauss_log_tail[UPPER: Bool](x: D64, mu: D64) -> D64:
    """log of the lower or UPPER tail at x > 0. With u = (x - mu) / (mu sqrt x) and w = u + 2 / sqrt x the squares of u and w
    differ by 4 / mu, so e^(2 / mu) phi(w) = phi(u) and the tails are phi(u) (M(u) - M(w)) and phi(u) (M(-u) + M(w)), M
    Mills' ratio (lane w831: 2 / mu and the logarithm of Phi(-w) cancelled at a small mu, and the two terms of the upper tail
    at a large x: 1e-10 of it at mu = 1e6, x = 1e12)."""
    comptime if is_apple_gpu():
        return _invgauss_log_form[True](x, mu, UPPER)
    else:
        return _invgauss_log_form[False](x, mu, UPPER)


@always_inline
def _invgauss_log_form[ONE_SITE: Bool](x: D64, mu: D64, upper: Bool) -> D64:
    """`_invgauss_log_tail`'s body, `_invgauss_log_arm`, called as an Apple kernel calls it (ONE_SITE: once, with the case's words
    read at run time) or as every other column does (once a case with the words written out: the gap by the rule, the gap by
    its two ends, the sum). The two are the same words: checks/native_tests/one_site_forms.mojo compares them on the host."""
    var root = dsqrt(x)
    var u = ddiv(ddiv(dsub(x, mu), mu), root)
    var d = ddiv(D64_TWO, root)
    var head = d_norm_logpdf(u)
    var gap = dgt(u, dneg(_FOUR)) if upper else dgt(u, D64_ZERO)  # M(u) - M(u + d) is read, else M(-u) + M(u + d)
    # (the gap by the integral of the slope, for d up to 1/4 or u / 4, where its two ends agree; else by the ends)
    var narrow = gap and not dgt(d, dmul(_QUARTER, dmax(D64_ONE, u)))
    comptime if ONE_SITE:
        return _invgauss_log_arm(u, d, head, upper, gap, narrow)
    else:
        if narrow:
            return _invgauss_log_arm(u, d, head, upper, True, True)
        if gap:
            return _invgauss_log_arm(u, d, head, upper, True, False)
        return _invgauss_log_arm(u, d, head, upper, False, False)


@always_inline
def _invgauss_log_arm(u: D64, d: D64, head: D64, upper: Bool, gap: Bool, narrow: Bool) -> D64:
    """invgauss' log tail from u, d = 2 / sqrt x and head = log phi(u), ONE BODY (lane w961; lane w953 had written it beside the
    other columns' `_invgauss_log_plain`, `_mills_gap` and `_mills_slope`, which are deleted). Mills' ratio stands at ONE
    site (those statements named it six times a tail, some 60,000 instructions each in an Apple kernel; the three invgauss
    kernels of the censored fit held it 24 times), and the site's turns are the points read, in their order:
      narrow          M(u) - M(u + d), d > 0, u above -5, as the integral of the slope 1 - t M(t) over [u, u + d] by 16
                      Gauss-Legendre nodes (a node past 30 by the slope's series);
      gap, not narrow its two ends;
      neither         M(-u) + M(u + d).
    `upper`, `gap` and `narrow` are compile-time words everywhere but in an Apple kernel (`_invgauss_log_form`): each call
    there folds to its case, the count of the turns with it."""
    var half = dmul(D64_HALF, d)
    var middle = dadd(u, half)
    var total = D64_ZERO
    var first = D64_ZERO
    var second = D64_ZERO
    var turns = 16 if narrow else 2
    for turn in range(turns):  # small-loop(the rule's nodes, or the two ends)
        var t: D64
        var gw = D64_ZERO
        if narrow:
            var gx = D64_ZERO
            gl16_at(turn >> 1, gx, gw)
            var off = dmul(half, gx)
            t = dadd(middle, off) if (turn & 1) == 0 else dsub(middle, off)
        elif turn == 0:
            t = u if gap else dneg(u)
        else:
            t = dadd(u, d)
        var near = not narrow or not dgt(t, _THIRTY)
        var m = D64_ZERO
        if near:
            m = _mills(t)
        if not narrow:
            if turn == 0:
                first = m
            else:
                second = m
        else:
            var slope = dsub(D64_ONE, dmul(t, m)) if near else _mills_slope_far(t)  # (the slope 1 - t M(t))
            if (turn & 1) == 0:
                first = slope
            else:
                total = dadd(total, dmul(gw, dadd(first, slope)))
    var mass = (dmul(half, total) if narrow else dsub(first, second)) if gap else dadd(first, second)
    if gap == upper:
        return dadd(head, dlog(mass))
    return sd_log1p(dneg(dmul(dexp(head), mass)))


# ================================================================ vonmises


def vm_integral[WEIGHTED: Bool](kappa: D64, s0: D64, top: D64) -> D64:
    """S = integral_0^V e^(-2 kappa v) / sqrt((s0 + v) (V - v)) dv, s0 = sin^2(x / 2) and V = `top` = cos^2(x / 2), each given
    to its own digits: e^(-2 kappa s0) S is the integral of e^(kappa (cos t - 1)) over [x, pi]. WEIGHTED: v times the
    integrand (at s0 = 0). With p = v / V = 1 / (1 + e^-w) and c = 1 - p, dv = V p c dw and the integrand is
    p sqrt(V c / (s0 + v)) e^(-2 kappa v): one maximum in w, analytic for |Im w| < pi / 2, so the trapezoid rule at step 1/4
    errs by e^(-2 pi (pi / 2) 4) = 7e-18."""
    if not dgt(top, D64_ZERO):
        return D64_ZERO
    var k2 = dmul(D64_TWO, kappa)
    var start = dmul(D64_HALF, top)
    if dgt(dmul(k2, start), D64_ONE):
        start = ddiv(D64_ONE, k2)
    var w0 = dlog(ddiv(start, dsub(top, start)))
    var total = D64_ZERO
    for side in range(2):  # small-loop(up from the start, then down)
        var prev = D64_ZERO
        for j in range(side, CONT_NODES):  # small-loop(the rule's nodes)
            var w = dmul(_QUARTER, dfrom_int(j if side == 0 else -j))
            w = dadd(w0, w)
            var far = dexp(dneg(dabs(w)))
            var near = ddiv(D64_ONE, dadd(D64_ONE, far))
            far = dmul(far, near)
            var p = near if dgt(w, D64_ZERO) else far  # v / V, and its complement to its own digits
            var c = far if dgt(w, D64_ZERO) else near
            var v = dmul(top, p)
            var term = dmul(dmul(p, dsqrt(ddiv(dmul(top, c), dadd(s0, v)))), dexp(dneg(dmul(k2, v))))
            term = dmul(term, v) if WEIGHTED else term
            total = dadd(total, term)
            if dle(term, prev) and dle(term, dmul(CONT_STOP, total)):
                break
            prev = term
    return dmul(total, _QUARTER)


@always_inline
def vm_whole(kappa: D64) -> D64:
    """The integral of e^(kappa (cos t - 1)) over [0, pi]: pi I_0(kappa) e^-kappa (scipy.special.i0e's body)."""
    return dmul(_PI, sx_i0_scaled(kappa))


@always_inline
def _vm_part(x: D64, kappa: D64, whole: D64, far: Bool) -> D64:
    """P(X > x) for x in [0, pi], `whole` the integral over [0, pi]; or for `far` its logarithm, x in (0, pi], where the tail
    itself is below the float64 range (lane w868: it was -inf). ONE BODY of von Mises' integral (lane w961: `_vm_upper`,
    `vm_far_log` and `vm_ask` each held these statements). `far` is a compile-time word everywhere but at an Apple kernel's
    one site (`vm_ask`), where the tail and its far logarithm read the integral once."""
    var s0 = _sin_half_square(x)
    if not far and deq(s0, D64_ZERO):
        return D64_HALF  # the centre, exactly
    # cos^2(x / 2) from pi - x: 1 - s0 has no digit left within 1e-8 of pi, where the tail is 1e-9 and less
    var top = _sin_half_square(dadd(dsub(_PI, x), _PI_LOW))
    var integral = vm_integral[False](kappa, s0, top)
    if far:
        return dsub(dsub(dlog(integral), dmul(dmul(D64_TWO, kappa), s0)), dlog(dmul(D64_TWO, whole)))
    return dmul(D64_HALF, ddiv(dmul(dexp(dneg(dmul(dmul(D64_TWO, kappa), s0))), integral), whole))


def _vm_upper(x: D64, kappa: D64, whole: D64) -> D64:
    """P(X > x) for x in [0, pi], `whole` the integral over [0, pi] (`_vm_part`)."""
    return _vm_part(x, kappa, whole, False)


def vm_far_log(x: D64, kappa: D64) -> D64:
    """log P(X > x), x in (0, pi], where the tail itself is below the float64 range (`_vm_part`)."""
    return _vm_part(x, kappa, vm_whole(kappa), True)


def _vonmises_tail[UPPER: Bool](z: D64, kappa: D64) -> D64:
    """The lower or UPPER tail at any z: k whole turns and the tail of the rest in [-pi, pi] (`vm_ask`, the side a compile-time
    word)."""
    return vm_ask(z, kappa, vm_whole(kappa), UPPER, False)


@always_inline
def vm_ask(z: D64, kappa: D64, whole: D64, upper: Bool, far: Bool) -> D64:
    """von Mises, ONE BODY (lane w961; lane w953 round 5 wrote it for an Apple kernel beside `_vonmises_tail`'s and
    `vm_far_log`'s statements, which read it now), `whole` = `vm_whole`(kappa) given: the lower or `upper` tail at any z, k
    whole turns and the tail of the rest in [-pi, pi]; or for `far` the logarithm of P(X > |z|), |z| <= pi.
    I_0, some 438,000 instructions a site in an Apple kernel, is not in it: a caller there forms `whole` once for all it
    reads of the law (it is the word of the log density's constant, `cont_log_shape`; the censored fit's kernel held I_0
    nine times), and the tail and its far logarithm read the integral at one site, `upper` and `far` run-time words. On
    every other column they are compile-time words and each call folds to its statements."""
    var turn = dmul(D64_TWO, _PI)
    var k = dfloor(dadd(ddiv(z, turn), D64_HALF))
    var r = dsub(z, dmul(turn, k))
    var small = _vm_part(dabs(z) if far else dmin(dabs(r), _PI), kappa, whole, far)  # (the one site of the integral)
    if far:
        return small
    if upper:
        return dsub(dsub(D64_ONE, small) if dlt(r, D64_ZERO) else small, k)
    return dadd(small if dlt(r, D64_ZERO) else dsub(D64_ONE, small), k)


@always_inline
def vm_log_side(x: D64, kappa: D64, whole: D64, upper: Bool, line: Bool) -> D64:
    """The logarithm of von Mises' lower or `upper` tail, ONE BODY on every column (audit w961a: lane w953 wrote it for an Apple
    kernel beside `cont_log_tail`'s and `law_log_tail`'s rows), `whole` = `vm_whole`(kappa), formed once: the tail asked for,
    above one half the other one, and a tail that has left the float64 range from its own logarithm, are turns at one site of
    `vm_ask`. `line` False: `cont_log_tail`'s rule for the wrapped law (the far logarithm inside one turn, of a tail not below
    0); True: `law_log_tail`'s for the law on [-pi, pi] (core/contin_laws.mojo, vonmises_line)."""
    var side = upper
    var other = False
    var far = False
    var v = D64_ZERO
    var reading = True  # (no count the compiler could write the turns out by: the loop stays one site)
    while reading:  # small-loop(the tail, then the other tail or the far logarithm: at most two turns)
        v = vm_ask(x, kappa, whole, side, far)
        reading = False
        if not far and not other:
            if dgt(v, D64_HALF):
                other = True
                side = not upper
                reading = True
            elif not dgt(v, _E_300) if line else (dlt(v, _E_300) and dge(v, D64_ZERO) and dle(dabs(x), _PI)):
                far = True
                reading = True
    if far:
        return v
    return sd_log1p(dneg(v)) if other else dlog(v)


# ================================================================ skewnorm


def _skew_wedge_log(h: D64, a: D64) -> D64:
    """log W, W = (1 / pi) integral_a^inf e^(-h^2 (1 + t^2) / 2) / (1 + t^2) dt, a >= 0, h > 0: skewnorm's cdf at -h for the
    shape a. With t^2 = a^2 + v, W = e^(-h^2 (1 + a^2) / 2) / pi times the integral of e^(-h^2 v / 2) /
    (2 (1 + a^2 + v) sqrt(a^2 + v)) dv; in log v the integrand has one maximum and is analytic for |Im| < pi / 2: the
    trapezoid rule at step 1/4, down from h^2 v / 2 = 40. For h max(1, a) < 1e-8 the line through 0:
    W(0) - h phi(0), W(0) = atan(1 / a) / pi, the Cauchy tail at a."""
    if dlt(dmul(h, dmax(D64_ONE, a)), _E_8):
        return dlog(dsub(_cauchy_low(dneg(a)), dmul(h, _PHI0)))
    var a2 = dmul(a, a)
    var c = dmul(D64_HALF, dmul(h, h))
    var v = ddiv(_FORTY, c)
    var total = D64_ZERO
    var prev = D64_ZERO
    for _ in range(CONT_NODES):  # small-loop(the rule's nodes)
        var s = dadd(a2, v)
        var term = ddiv(dmul(v, dexp(dneg(dmul(c, v)))), dmul(dadd(D64_ONE, s), dsqrt(s)))
        total = dadd(total, term)
        if dle(term, prev) and dle(term, dmul(CONT_STOP, total)):
            break
        prev = term
        v = dmul(v, _E_QUARTER)
    var sum_ = dmul(total, _EIGHTH)  # the step 1/4 and the 1/2
    return dsub(dlog(ddiv(sum_, _PI)), dmul(c, dadd(D64_ONE, a2)))


def _skew_log[REST: Bool](h: D64, a: D64) -> D64:
    """log cdf(-h) of skewnorm with shape a, h >= 0, or for REST log(1 - cdf(-h)). The cdf is the wedge for a > 0, Phi(-h) at a = 0,
    2 Phi(-h) less the wedge of |a| for a < 0 (at least half of it: no cancellation). There 1 - cdf is erf(h / sqrt 2) plus the
    wedge: where that sum is small it is the one with digits, of both logarithms (lane w868: at a = -1e6, h = 1e-7 the cdf is
    1 - 3.6e-7, and its own logarithm had nine digits)."""
    return _skew_log_side(h, a, REST)


@always_inline
def _skew_log_side(h: D64, a: D64, rest: Bool) -> D64:
    """`_skew_log` (the module note, ONE SITE): the normal law at a = 0 and the 2 Phi(-h) of a < 0 read `d_log_ndtr` at one site in
    an Apple kernel."""
    var normal = deq(a, D64_ZERO)
    comptime if not is_apple_gpu():
        if normal:
            return d_log_ndtr(h if rest else dneg(h))
    var wedge = D64_ZERO
    if not normal:
        var steep = dmin(dabs(a), _E100)
        wedge = _skew_wedge_log(h, steep)
        if dgt(a, D64_ZERO):
            return sd_log1p(dneg(dexp(wedge))) if rest else wedge
        if dlt(h, D64_ONE):  # (past 0.67 the erf alone is above one half)
            var beyond = dadd(sd_erf(ddiv(h, _SQRT2)), dexp(wedge))
            if dlt(beyond, D64_HALF):
                return dlog(beyond) if rest else sd_log1p(dneg(beyond))
    var level = d_log_ndtr(h if normal and rest else dneg(h))
    if normal:
        return level
    var both = dadd(_LN2, level)
    var low = dadd(both, sd_log1p(dneg(dexp(dsub(wedge, both)))))
    return sd_log1p(dneg(dexp(low))) if rest else low


def _skewnorm_log_tail[UPPER: Bool](z: D64, a: D64) -> D64:
    """log of the lower or UPPER tail, from the side of 0 that z is on."""
    comptime if is_apple_gpu():
        return _skewnorm_log_side(z, a, UPPER)
    else:
        comptime if UPPER:
            return _skew_log[False](z, dneg(a)) if dge(z, D64_ZERO) else _skew_log[True](dneg(z), a)
        else:
            return _skew_log[False](dneg(z), a) if dle(z, D64_ZERO) else _skew_log[True](z, dneg(a))


@always_inline
def _skewnorm_log_side(z: D64, a: D64, upper: Bool) -> D64:
    """`_skewnorm_log_tail` of an Apple kernel (the module note, ONE SITE): its four statements as one, `far` where z is on the
    side of 0 the tail is on."""
    var far = dge(z, D64_ZERO) if upper else dle(z, D64_ZERO)
    var kept = far == upper  # (z and -a, or -z and a)
    return _skew_log_side(z if kept else dneg(z), dneg(a) if kept else a, not far)


@always_inline
def _skew_centre_node(u: D64, a: D64, gx: D64) -> D64:
    """`_skew_centre_step`'s integrand (1 - e^(-u (1 + t^2))) / (1 + t^2) at the node gx of [-1, 1], t = a (1 + gx) / 2."""
    var t = dmul(a, dmul(D64_HALF, dadd(D64_ONE, gx)))
    var wide = dadd(D64_ONE, dmul(t, t))
    return ddiv(dneg(sd_expm1(dneg(dmul(u, wide)))), wide)


def _skew_centre_step(x: D64, target: D64, a: D64) -> D64:
    """One Newton step of x on skewnorm's distribution function less its value at 0 (lane w871). With Owen's T,
    F(x) = Phi(x) - 2 T(x, a) and F(0) = 1/2 - atan(a) / pi, so
      F(x) - F(0) = erf(x / sqrt 2) / 2 + J,  J = (1 / pi) integral_0^a (1 - e^(-x^2 (1 + t^2) / 2)) / (1 + t^2) dt,
    two terms that keep their own digits at a small x, where F itself holds 1e-16 of 1/2 and the quantile, of the size x, held
    1e-16 / (0.4 x) of itself (box round r41: the median at a = 0.001, 8e-4, was 1.5e-12 off). `target` is
    F - 1/2 + atan(a) / pi of the asked tail. J's integrand is the series u - u^2 (1 + t^2) / 2 + .. in u = x^2 / 2, which the 16
    nodes hold to rounding for u (1 + a^2) up to 1 / 64 (the caller's bound: |a| <= 1, |x| < 1/8; the rule is exact to t^31 and
    the term in t^32 is below (1 / 64)^16 / 17! of the first). The slope is the density 2 phi(x) Phi(a x)
    (the plain normal tail: |a x| < 1/8)."""
    var u = dmul(D64_HALF, dmul(x, x))
    var total = D64_ZERO
    for k in range(8):  # small-loop(the rule's pairs of nodes)
        var gx = D64_ZERO
        var gw = D64_ZERO
        gl16_at(k, gx, gw)
        comptime if is_apple_gpu():
            for side in range(2):  # small-loop(the node above and below the middle: one site of the exponential)
                total = dadd(total, dmul(gw, _skew_centre_node(u, a, gx if side == 0 else dneg(gx))))
        else:
            total = dadd(total, dmul(gw, _skew_centre_node(u, a, gx)))
            total = dadd(total, dmul(gw, _skew_centre_node(u, a, dneg(gx))))
    # the integral over [0, a] is a times the rule's mean (the weights add up to 2); its sign is a's
    var arc = ddiv(dmul(a, dmul(D64_HALF, total)), _PI)
    var rise = dadd(dmul(D64_HALF, sd_erf(ddiv(x, _SQRT2))), arc)
    var density = dmul(dmul(D64_TWO, dexp(d_norm_logpdf(x))), sd_ndtr(dmul(a, x)))
    return dsub(x, ddiv(dsub(rise, target), density))


# ================================================================ the noncentral laws


@always_inline
def _poisson_log(r: D64, lam: D64) -> D64:
    """log(e^-lam lam^r / Gamma(r + 1)), r >= 0, lam > 0."""
    return dsub(_d_gamma_log_front(dadd(r, D64_ONE), lam), dlog(lam))


@always_inline
def _mixture_start[BETA: Bool](a0: D64, b: D64, y: D64, v: D64, first: D64, lam: D64, mut g0: D64, mut w0: D64):
    """The step g(a0) and the weight at `first` that a mixture's walk starts from (`_mixture_gamma`, `_mixture_beta`), each a prefix:
    a far one from its logarithm in two words (audit w982a: the tail beside them was, and one word of theirs held the sum to
    2^-52 of the level's logarithm)."""
    comptime if BETA:
        g0 = ddiv(d_beta_power(a0, b, y, v), a0)
        w0 = d_gamma_power(dadd(first, D64_ONE), lam, lam)
    else:
        # (`_poisson_log`'s prefix beside the step's: one site for the two in an Apple kernel)
        d_gamma_powers(a0, y, dadd(first, D64_ONE), lam, g0, w0)
        g0 = ddiv(g0, a0)


# HUGE NONCENTRALITIES (audit w1002a, 2026-12-28). The mixtures' walks take some 9 sqrt(j0) steps either way from the largest term j0; past
# j0 = 1e12 that is ten million and more, each with its rounding, and past nc = 2e14 they answered NaN.
# NCX2 IN CLOSED FORM (`_ncx2_wide`), the saddlepoint formula of Lugannani and Rice (1980). With K(s) = nc s / (1 - 2 s) - (df / 2) log(1 - 2 s),
#   K'(s) = x, s = q / 2, E = s x - K(s), r = sign(s) sqrt(2 E), w = s sqrt(K''(s)):  P(X > x) = Q(r) + phi(r) (1 / w - 1 / r) (1 + ..).
#   THE ERROR. Put D = (x - df - nc) / S, S^2 = K''(0) = 4 nc + 2 df, eta = 1 / S. Every quantity is a power series in eta D, and what the
#   formula leaves out is phi(r) times a series in eta whose term eta^k is a multiple of D^(k - 3), with no pole at D = 0: it begins with
#   eta^3. j0 > 1e12 is nc (nc + df) > 4e24 near the mean, so eta < 3.6e-7 and that is below 1e-18 of the tail out to D = 40.
#   THE SERIES, |D| <= 40 (T = |D|, g = +-eta T, signed as D; A = 4 nc / S^2, B = 2 df / S^2, c3 = A + 2 B / 3, c4 = 2 A + B, c5 = 4 A + 8 B / 5, from
#   K(s) - s K'(0) = w^2 / 2 + c3 eta w^3 + c4 eta^2 w^4 + c5 eta^3 w^5 + .., w = S s; Legendre's transform and square roots term by term):
#     E = T^2 / 2 + T^2 g (-c3 + g ((9 c3^2 / 2 - c4) + g (12 c3 c4 - 27 c3^3 - c5)))
#     |r| = T (1 + g (-c3 + g (4 c3^2 - c4))),   1 / w - 1 / r = +-eta (-c3 + g (15 c3^2 / 2 - 3 c4))
#   the next term of E is 21 g^4 T^2 at most (nc alone: E = (sqrt x - sqrt nc)^2 / 2): 1.2e-15 at D = 40 and j0 = 1e12, less from there on.
#   T^2 / 2 = d^2 / (2 S^2) is formed in two words, d = x - df - nc whole, so a far tail holds its last places. Past |D| = 40 a tail is 0 or 1,
#   and its logarithm and the density take q itself, 2 d / (2 x - df + sqrt(df^2 + 4 nc x)): an E that is stationary in q.
# NCF BY EVERY STRIDE-TH TERM (`_mixture_beta_ask`'s `stride`). The terms W(j) T(j), W Poisson's and T the beta's tail, are values of one
#   smooth function: log W bends by -1 / j, and log T's scale is that of its own count, sqrt((a + j) / v) >= sqrt j and more. A
#   trapezoid rule of step h over a peak of width s errs by 2 e^(-2 pi^2 (s / h)^2) of it: s >= sqrt(j0 / 2) and h <= sqrt(j0) / 2.4 leave e^-56. h is a
#   power of two and j0 a multiple of it, so every j is a whole float64 up to 2^98. Past that W is narrower than 2^-49 of its place, and
#   the law is F's tail at j = nc / 2 itself, to E^2 2 / nc of a tail e^-E and to what 16 last places of x move it.
#   (A tail of ncf at a large dfd moves by sqrt(nc) times a last place of x: its arguments' roundings weigh as much, as the F law's.)
comptime _STRIDE_SHARE = bitcast[DType.uint64](Float64(2.4))
comptime _EIGHT = bitcast[DType.uint64](Float64(8.0))
comptime _TWO_THIRDS = bitcast[DType.uint64](Float64(0.66666666666666667))
comptime _EIGHT_FIFTHS = bitcast[DType.uint64](Float64(1.6))
comptime _NINE_HALVES = bitcast[DType.uint64](Float64(4.5))
comptime _FIFTEEN_HALVES = bitcast[DType.uint64](Float64(7.5))
comptime _TWELVE = bitcast[DType.uint64](Float64(12.0))
comptime _TWENTY_SEVEN = bitcast[DType.uint64](Float64(27.0))
comptime _WHOLE_MOST = bitcast[DType.uint64](Float64(3.1691265005705735e29))  # 2^98
#: the exponent's bits of a float64: a positive number less its fraction, the power of two at or below it
comptime _EXPONENT_BITS = UInt64(0x7FF0000000000000)
#: the strided terms of ncf: some 80 a sum and those from j0 to the weights' own peak
comptime _STRIDE_TERMS = 2000


def _ncx2_wide(lam: D64, h: D64, y: D64, upper: Bool, ask: Int) -> D64:
    """ncx2 at a huge noncentrality (the note above) from lam = nc / 2, h = df / 2 and y = x / 2: its lower or `upper` tail (D_BETA_VALUE),
    the tail's logarithm (D_BETA_FAR) or the log density at x (D_BETA_FRONT, `upper` not read)."""
    # d / 2 = y - h - lam in two words, S^2 = 8 lam + 4 h in two
    var one = D64_ZERO
    var two = D64_ZERO
    var first = pair_sum(y, dneg(h), one)
    first = pair_sum(first, dneg(lam), two)
    var gap_low = D64_ZERO
    var gap = pair_sum(first, dadd(one, two), gap_low)
    var over = dgt(gap, D64_ZERO)
    var wide_low = D64_ZERO
    var wide = pair_sum(dmul(_EIGHT, lam), dmul(_FOUR, h), wide_low)
    var eta = ddiv(D64_ONE, dsqrt(wide))
    var far_out = not dle(dmul(dmul(D64_TWO, dabs(gap)), eta), _FORTY)
    if far_out and ask == D_BETA_VALUE:
        return D64_ONE if upper != over else D64_ZERO
    if not over:
        eta = dneg(eta)
    var share = ddiv(dmul(_EIGHT, lam), wide)  # A, and B beside it
    var rest = ddiv(dmul(_FOUR, h), wide)
    var c3 = dadd(share, dmul(_TWO_THIRDS, rest))
    var c4 = dadd(dadd(share, share), rest)
    var third = dmul(c3, c3)
    # the exact root, read where the series is not and by the density: q = 2 s and theta = 1 - q
    var q = D64_ZERO
    var theta = D64_ONE
    var bend = D64_ONE  # K''(s) theta^2
    if far_out or ask == D_BETA_FRONT:
        var root = _hypotenuse(h, dmul(D64_TWO, dmul(dsqrt(y), dsqrt(lam))))
        var twice = dadd(y, y)
        theta = ddiv(dadd(h, root), twice)
        var base = dsub(twice, h)
        q = ddiv(dmul(D64_TWO, gap), dadd(base, root)) if dgt(base, D64_ZERO) else dsub(D64_ONE, theta)
        bend = dadd(ddiv(dmul(_EIGHT, lam), theta), dmul(_FOUR, h))
    var level: D64
    var lacks = D64_ZERO
    var inner: D64
    if far_out:
        var energy: D64
        if dle(dabs(q), D64_HALF):
            energy = dadd(dsub(dmul(q, gap), ddiv(dmul(dmul(lam, q), q), theta)), dmul(h, _d_log1pmx(dneg(q))))
        else:
            energy = dadd(dsub(dmul(q, y), ddiv(dmul(lam, q), theta)), dmul(h, dlog(theta)))
        level = dneg(energy)
        var r = dsqrt(dadd(energy, energy))
        var w = ddiv(dmul(dabs(q), dsqrt(bend)), dmul(D64_TWO, theta))
        inner = dadd(dmul(D64_HALF, sx_erfcx(ddiv(r, _SQRT2))), dmul(_PHI0, dsub(ddiv(D64_ONE, w), ddiv(D64_ONE, r))))
    else:
        # T^2 / 2 = 2 gap^2 / S^2, the quotient and what it lacks
        var square_low = D64_ZERO
        var square = pair_product(gap, gap, square_low)
        square_low = dadd(square_low, dmul(dmul(D64_TWO, gap), gap_low))
        square = dadd(square, square)
        var half = ddiv(square, wide)
        var half_low = ddiv(dsub(dadd(dfma(dneg(half), wide, square), dadd(square_low, square_low)), dmul(half, wide_low)), wide)
        var t = dsqrt(dadd(half, half))
        var g = dmul(eta, t)
        var c5 = dadd(dmul(_FOUR, share), dmul(_EIGHT_FIFTHS, rest))
        var last = dsub(dsub(dmul(_TWELVE, dmul(c3, c4)), dmul(_TWENTY_SEVEN, dmul(third, c3))), c5)
        var turn = dmul(g, dsub(dmul(g, dadd(dsub(dmul(_NINE_HALVES, third), c4), dmul(g, last))), c3))
        level = pair_sum(dneg(half), dneg(dadd(half_low, dmul(dmul(D64_TWO, half), turn))), lacks)
        var r = dmul(t, dadd(D64_ONE, dmul(g, dsub(dmul(g, dsub(dmul(_FOUR, third), c4)), c3))))
        var skew = dmul(eta, dsub(dmul(g, dsub(dmul(_FIFTEEN_HALVES, third), dmul(_THREE, c4))), c3))
        inner = dadd(dmul(D64_HALF, sx_erfcx(ddiv(r, _SQRT2))), dmul(_PHI0, skew))
    if ask == D_BETA_FRONT:
        # e^-E / sqrt(2 pi K''(s)) (1 + eta^2 (3 c4 - 15 c3^2 / 2) + O(eta^4))
        var small = dmul(dmul(eta, eta), dsub(dmul(_THREE, c4), dmul(_FIFTEEN_HALVES, third)))
        return dadd(dsub(level, dadd(_LOG_SQRT_2PI, dsub(dmul(D64_HALF, dlog(bend)), dlog(theta)))), dadd(lacks, small))
    var log = ask == D_BETA_FAR
    return _nct_read(_d_part_far(inner, level, lacks, True, log), upper != over, log)


@always_inline
def _wide_stride(mut j0: D64) -> D64:
    """The stride of ncf's terms at a huge j0 (the note above), a power of two, j0 then a multiple of it."""
    var step = ddiv(dsqrt(j0), _STRIDE_SHARE) & _EXPONENT_BITS
    j0 = dmul(dfloor(ddiv(j0, step)), step)
    return step


@always_inline
def _stride_ends(term: D64, stride: D64, first: D64, mut total: D64, mut prev: D64, mut begun: D64, mut steps: Int, mut down: Bool,
                 mut off: D64) -> Bool:
    """One term of ncf's strided sum joined to `total`: whether the sum ends, else into `off` the next term's distance from `first`: up by
    strides until a term falls below 1e-17 of the sum, then down from `first`. `steps` and `down` say where the term stood."""
    total = dadd(total, term)
    if steps == 0:
        begun = term
        prev = term
    elif dle(term, prev) and dle(term, dmul(_E_17, total)):
        if down:
            return True
        down = True
        steps = 0
        prev = begun
    else:
        prev = term
    steps += 1
    off = dmul(stride, dfrom_int(steps))
    if down:
        if not dgt(first, off):
            return True
        off = dneg(off)
    return False


def _mixture_beta_wide(lam: D64, a: D64, b: D64, y: D64, v: D64, first: D64, upper: Bool, ask: Int) -> D64:
    """`_mixture_beta_ask` a stride apart from the largest term `first` past _WIDE_FROM_TERM: every column's but an Apple kernel's, where
    `_ncf_ask` hands its one site the same words."""
    var j0 = first
    var stride = _mixture_beta_stride(lam, j0)
    return _mixture_beta_ask(lam, dadd(a, j0), b, y, v, j0, upper, False, ask, stride)


@always_inline
def _mixture_beta_stride(lam: D64, mut j0: D64) -> D64:
    """`_wide_stride` of ncf, or -1 for the one term j = lam (which j0 becomes) where the weights are narrower than float64's words."""
    if not dle(lam, _WHOLE_MOST):
        j0 = lam
        return dneg(D64_ONE)
    return _wide_stride(j0)


def _mixture_gamma[UPPER: Bool](lam: D64, h: D64, y: D64) -> D64:
    """sum_j Poisson(j; lam) P(h + j, y) (or Q for UPPER), lam, y > 0: from the term j0 where lam y = j (h + j), the
    largest of the density's sum (and the centre of both weights near the mean), up and down by
    P(a + 1) = P(a) - g(a), g(a) = y^a e^-y / Gamma(a + 1), g(a + 1) = g(a) y / (a + 1); every term is positive."""
    var j0 = _mixture_gamma_top(lam, h, y)
    if not dle(j0, _WIDE_FROM_TERM):  # (a NaN too: products above the float64 range)
        return _ncx2_wide(lam, h, y, UPPER, D_BETA_VALUE)
    var a0 = dadd(h, j0)
    var t0 = d_gammaincc(a0, y) if UPPER else d_gammainc(a0, y)
    var g0 = D64_ZERO
    var w0 = D64_ZERO
    _mixture_start[False](a0, D64_ZERO, y, D64_ZERO, j0, lam, g0, w0)
    return _mixture_sum[UPPER, False](t0, g0, w0, j0, a0, D64_ZERO, lam, y, D64_ZERO)


@always_inline
def _mixture_gamma_top(lam: D64, h: D64, y: D64) -> D64:
    """j0 of `_mixture_gamma`."""
    var ly = dmul(lam, y)
    return dfloor(ddiv(dmul(D64_TWO, ly), dadd(h, dsqrt(dadd(dmul(h, h), dmul(_FOUR, ly))))))


def _mixture_beta[UPPER: Bool](lam: D64, a: D64, b: D64, u: D64, v: D64) -> D64:
    """sum_j W(j) I_u(a + j, b) (or its complement for UPPER), W(r) = e^-lam lam^r / Gamma(r + 1), u + v = 1:
    `_mixture_gamma`'s walk with g(a) = u^a v^b / (a B(a, b)), g(a + 1) = g(a) u (a + b) / (a + 1), from the j with
    j (a + j) = lam u (a + b + j). (Lane w1002: ncf's alone. nct's small lower tail was half of two of these, one of them with
    its weights a half apart; it is `_nct_rule`'s integral now, and the shift and the one-word prefixes that were
    nct's are deleted.)"""
    var j0 = _mixture_beta_top(lam, a, b, u)
    if dgt(j0, _WIDE_FROM_TERM):
        return _mixture_beta_wide(lam, a, b, u, v, j0, UPPER, D_BETA_VALUE)
    var a0 = dadd(a, j0)
    var t0 = d_beta_side(a0, b, u, v, UPPER)
    var g0 = D64_ZERO
    var w0 = D64_ZERO
    _mixture_start[True](a0, b, u, v, j0, lam, g0, w0)
    return _mixture_sum[UPPER, True](t0, g0, w0, j0, a0, b, lam, u, v)


@always_inline
def _mixture_beta_top(lam: D64, a: D64, b: D64, u: D64) -> D64:
    """j0 of `_mixture_beta`."""
    var ly = dmul(lam, u)
    var p = dsub(a, ly)
    var q = dmul(ly, dadd(a, b))
    var root = dsqrt(dadd(dmul(p, p), dmul(_FOUR, q)))
    if not dlt(root, D64_INF):  # (squares above the float64 range)
        root = _hypotenuse(dabs(p), dmul(D64_TWO, dmul(dsqrt(ly), dsqrt(dadd(a, b)))))
        if dgt(p, D64_ZERO):
            return dfloor(dmul(dmul(D64_TWO, ly), ddiv(dadd(a, b), dadd(p, root))))
    var r = ddiv(dmul(D64_TWO, q), dadd(p, root)) if dgt(p, D64_ZERO) else dmul(D64_HALF, dsub(root, p))
    return dmax(D64_ZERO, dfloor(r))


@always_inline
def _mixture_sum[UPPER: Bool, BETA: Bool](t0: D64, g0: D64, w0: D64, first: D64, a0: D64, b: D64, lam: D64, y: D64, v: D64) -> D64:
    """`_mixture_walk` from the term (tail t0, step g0, weight w0) at `first`, a0, and for UPPER the tail at its last a times the
    weights above it."""
    var rest = D64_ZERO
    var at = a0
    var total = _mixture_walk[BETA](t0, g0, w0, first, a0, b, lam, y, UPPER, rest, at)
    comptime if UPPER:
        if dgt(rest, D64_ZERO):
            total = dadd(total, dmul(rest, d_beta_side(at, b, y, v, True) if BETA else d_gammaincc(at, y)))
    return total


@always_inline
def _mixture_side(lam: D64, a0: D64, y: D64, first: D64, upper: Bool, central: Bool) -> D64:
    """`_mixture_gamma` of an Apple kernel from its a0 on (the module note, ONE SITE): the tail the walk starts from and the one it
    ends on are two turns at one site. `central`: the central law's tail alone, a0 its shape."""
    var at = a0
    var rest = D64_ZERO
    var total = D64_ZERO
    for leg in range(2):  # small-loop(the first tail and the last)
        var tail = d_gamma_side(at, y, upper)
        if central:
            return tail
        if leg == 1:
            total = dadd(total, dmul(rest, tail))
            break
        var g0 = D64_ZERO
        var w0 = D64_ZERO
        _mixture_start[False](a0, D64_ZERO, y, D64_ZERO, first, lam, g0, w0)
        total = _mixture_walk[False](tail, g0, w0, first, a0, D64_ZERO, lam, y, upper, rest, at)
        if not dgt(rest, D64_ZERO):
            break
    return total


@always_inline
def _mixture_beta_ask(lam: D64, a0: D64, b: D64, y: D64, v: D64, first: D64, upper: Bool, central: Bool, ask: Int,
                      stride: D64 = D64_ZERO) -> D64:
    """THE BETA MIXTURE OF AN APPLE KERNEL (the module note, ONE SITE; audit w953b), from its a0 and the weight's argument `first` on:
      D_BETA_VALUE  `_mixture_beta`'s sum;
      D_BETA_FAR    `_mixture_far_log`'s logarithm of it;
      D_BETA_FRONT  the head of the density's mixture, the weight's logarithm plus the prefix at a0;
    or for `central` the central law's own tail (the upper one as `d_fdtrc` has it, the lower one of the shapes exchanged), its
    far logarithm or its prefix, a0 its shape. The tail the walk starts from, the prefix beside it and the tail it ends on, each
    tail with its complement and its far logarithm where a logarithm is asked for (`d_log_beta_lower`), are turns at one site of
    `d_beta_ask`; the weights' logarithm stands once too. The same calls on the same operands as those functions'.
    A `stride` (NCF BY EVERY STRIDE-TH TERM, above; every column): the sum itself, no walk, each term a turn: W(j) times the tail, or
    in logarithms times the far tail or the prefix (then the whole log density's sum, not its head), from `first` up and then down by strides.
    Below 0: the one term `first`, whose weight is 1."""
    var far = ask == D_BETA_FAR
    var strided = not deq(stride, D64_ZERO)
    var steps = 0
    var down = False
    var prev = D64_ZERO
    var begun = D64_ZERO
    # what a turn reads: 0 the tail at `at`; 1 its complement; 2 its far logarithm; 3 the prefix at a0 (at = a0 then)
    var turn = 3 if ask == D_BETA_FRONT else (2 if strided and far else 0)
    var last = False
    var at = a0
    var r = first
    var rest = D64_ZERO  # what the last tail is multiplied by (`_mixture_walk`'s rest, `_mixture_far_walk`'s part)
    var total = D64_ZERO
    var level = D64_ZERO
    var log_g = D64_ZERO
    var log_w = D64_ZERO
    for _ in range(_STRIDE_TERMS if strided else 6):  # small-loop(at most five reads, or the strided terms)
        var front_turn = turn == 3
        var swap = upper and not front_turn and (far or central)
        var read_ask = D_BETA_VALUE
        if front_turn:
            read_ask = D_BETA_POWER if ask == D_BETA_VALUE else D_BETA_FRONT  # (the walk's step, or its logarithm)
        elif turn == 2:
            read_ask = D_BETA_FAR
        # (lambda from x and y)
        var word = d_beta_ask(b if swap else at, at if swap else b, v if swap else y, y if swap else v,
                              turn == 1 or (upper and not far and not swap and not front_turn), read_ask)
        if strided:
            if dlt(stride, D64_ZERO):
                return word
        elif not front_turn:
            level = word
            if far:
                if turn == 0:
                    if dgt(word, D64_HALF):
                        turn = 1
                        continue
                    if dle(word, _E_300):
                        turn = 2
                        continue
                    level = dlog(word)
                elif turn == 1:
                    level = sd_log1p(dneg(word))
            if central:
                return level
            if not last:
                turn = 3
                continue
            if not far:
                return dadd(total, dmul(rest, level))
        elif central:
            return word
        # the weight beside the prefix (for the sum itself, else its logarithm), or in logarithms beside the last tail
        var weight = d_gamma_power(dadd(r, D64_ONE), lam, lam, ask != D_BETA_VALUE)
        if strided:
            var term: D64
            if ask == D_BETA_VALUE:
                term = dmul(weight, word)
            else:
                term = dadd(weight, word)
                if steps == 0 and not down:
                    log_w = term  # (the first term's, over which the others are summed)
                term = dexp(dsub(term, log_w))
            var off = D64_ZERO
            if _stride_ends(term, stride, first, total, prev, begun, steps, down, off):
                break
            at = dadd(a0, off)
            r = dadd(first, off)
            continue
        if last:
            total = dadd(total, dmul(rest, dexp(dadd(dsub(weight, log_w), dsub(level, log_g)))))
            break
        if ask == D_BETA_FRONT:
            return dadd(weight, word)
        if far:
            log_g = dsub(word, dlog(a0))
            log_w = weight
            total = _mixture_far_walk[True](dexp(dsub(level, log_g)), a0, b, lam, y, first, upper, rest, at, r)
            if not upper or not dgt(rest, D64_ZERO):
                break
        else:
            total = _mixture_walk[True](level, ddiv(word, a0), weight, first, a0, b, lam, y, upper, rest, at)
            if not dgt(rest, D64_ZERO):
                return total
        last = True
        turn = 0
    if strided:
        total = dmul(stride, total)
        return total if ask == D_BETA_VALUE else dadd(log_w, dlog(total))
    return dadd(dadd(log_w, log_g), dlog(total))


@always_inline
def _mixture_walk[BETA: Bool](t0: D64, g0: D64, w0: D64, first: D64, a0: D64, b: D64, lam: D64, y: D64, upper: Bool,
                              mut rest: D64, mut at: D64) -> D64:
    """The two walks of `_mixture_gamma` and `_mixture_beta` from the term (tail t0, step g0, weight w0) at a0, `first` the
    weight's argument there; y the gamma's argument or the beta's u. A tail is walked only where it grows, t + g. Where it
    falls, t - g
    would keep t0's last place for ever while the weights rise back to 1 (lane w831: at ncx2(1, 100).cdf(2) that place has
    1e-4 of the sum's weight), so the sum is turned: with P(j) = sum_{k >= j} g_k the lower tails above j0 are sum_k g_k (w_(j0+1) + .. + w_k),
    and with Q(j) = Q(s) + sum_{s <= k < j} g_k the upper ones below j0, down to s, are sum_k g_k (w_(k+1) + .. +
    w_(j0-1)) and Q(s) times all their weights: every term is positive. For `upper` those weights are `rest` and s's shape
    `at`: the caller adds that last product."""
    var total = dmul(w0, t0)
    var t = t0 if upper else D64_ZERO  # (the turned sum: the weights so far)
    var g = g0
    var w = w0
    var a = a0
    var r = first  # the weight's argument, j
    var prev = total
    for _ in range(_MIX_TERMS):  # small-loop(the terms above j0)
        if upper:
            t = dmin(D64_ONE, dadd(t, g))
        g = dmul(g, y)
        comptime if BETA:
            g = dmul(g, dadd(a, b))
        a = dadd(a, D64_ONE)
        g = ddiv(g, a)
        r = dadd(r, D64_ONE)
        w = ddiv(dmul(w, lam), r)
        if not upper:
            t = dadd(t, w)
        var term = dmul(w if upper else g, t)
        total = dadd(total, term)
        if dle(term, prev) and dle(term, dmul(_E_17, total)):
            break
        prev = term
    t = D64_ZERO if upper else t0
    g = g0
    w = w0
    a = a0
    r = first
    prev = total
    for _ in range(_MIX_TERMS):  # small-loop(the terms below j0)
        if not dgt(r, D64_ZERO):
            break
        g = dmul(g, a)
        a = dsub(a, D64_ONE)
        comptime if BETA:
            g = ddiv(g, dmul(y, dadd(a, b)))
        else:
            g = ddiv(g, y)
        w = ddiv(dmul(w, r), lam)
        r = dsub(r, D64_ONE)
        if not upper:
            t = dmin(D64_ONE, dadd(t, g))
        var term = dmul(g if upper else w, t)
        total = dadd(total, term)
        if upper:
            var begun = dgt(t, D64_ZERO)  # (the first step has no weight above it yet)
            t = dadd(t, w)
            if not begun:
                continue
        if dle(term, prev) and dle(term, dmul(_E_17, total)):
            break
        prev = term
    if upper:
        rest = t
        at = a
    return total


def _ncx2_tail[UPPER: Bool](x: D64, df: D64, nc: D64) -> D64:
    """ncx2's tails at x > 0: the central ones at nc = 0, else the mixture on the side of the mean that x is on. The other
    side is its complement, unless that is below a tenth (where the subtraction would drop digits): then its own sum."""
    comptime if is_apple_gpu():
        return _ncx2_side(x, df, nc, UPPER)
    else:
        if deq(nc, D64_ZERO):
            return d_chdtrc(df, x) if UPPER else d_chdtr(df, x)
        var lam = dmul(D64_HALF, nc)
        var h = dmul(D64_HALF, df)
        var y = dmul(D64_HALF, x)
        var above = dgt(x, dadd(df, nc))
        if above != UPPER:
            var other = _mixture_gamma[not UPPER](lam, h, y)
            if dlt(other, _NINE_TENTHS):
                return dsub(D64_ONE, other)
        return dmin(D64_ONE, _mixture_gamma[UPPER](lam, h, y))


@always_inline
def _ncx2_side(x: D64, df: D64, nc: D64, upper: Bool) -> D64:
    """`_ncx2_tail` of an Apple kernel (the module note, ONE SITE): the central tail, the other side's sum and the own one are
    turns at one mixture."""
    var central = deq(nc, D64_ZERO)
    var lam = dmul(D64_HALF, nc)
    var h = dmul(D64_HALF, df)
    var y = dmul(D64_HALF, x)
    var j0 = _mixture_gamma_top(lam, h, y)
    if not central and not dle(j0, _WIDE_FROM_TERM):
        return _ncx2_wide(lam, h, y, upper, D_BETA_VALUE)
    var a0 = h if central else dadd(h, j0)
    var turned = not central and dgt(x, dadd(df, nc)) != upper
    var v = D64_ZERO
    for _ in range(2):  # small-loop(the other side's sum, then the own one)
        v = _mixture_side(lam, a0, y, j0, upper != turned, central)
        if not turned:
            break
        if dlt(v, _NINE_TENTHS):
            return dsub(D64_ONE, v)
        turned = False
    return v if central else dmin(D64_ONE, v)


def _ncf_tail[UPPER: Bool](x: D64, dfn: D64, dfd: D64, nc: D64) -> D64:
    """ncf's tails at x > 0."""
    comptime if is_apple_gpu():
        return _ncf_ask(x, dfn, dfd, nc, UPPER, D_BETA_VALUE)
    else:
        var w = dmul(dfn, x)
        var den = dadd(w, dfd)
        if deq(nc, D64_ZERO):
            # THE CENTRAL LAW AS THE APPLE KERNEL'S ONE SITE HAS IT (lane w982: `_ncf_ask`, `_mixture_beta_ask`'s `central`): I at
            # (dfn / 2, dfd / 2, w / den, dfd / den) with lambda from those two words, the upper tail of the shapes exchanged. It
            # was `d_fdtr` / `d_fdtrc` here, which since lane w961 read the F law's own lambda (core/tails_d64.mojo `d_f_lam`):
            # other words than the Apple column's.
            if deq(w, D64_INF):
                return D64_ZERO if UPPER else D64_ONE
            var u0 = ddiv(w, den)
            var v0 = ddiv(dfd, den)
            var a0 = dmul(D64_HALF, dfn)
            var b0 = dmul(D64_HALF, dfd)
            return d_beta_side(b0, a0, v0, u0, False) if UPPER else d_beta_side(a0, b0, u0, v0, False)
        if deq(den, D64_INF):
            return D64_ZERO if UPPER else D64_ONE
        var u = ddiv(w, den)
        var v = ddiv(dfd, den)
        if not dgt(u, D64_ZERO):
            return D64_ONE if UPPER else D64_ZERO
        var lam = dmul(D64_HALF, nc)
        var a = dmul(D64_HALF, dfn)
        var b = dmul(D64_HALF, dfd)
        var above = dgt(w, dadd(dfn, nc))
        if above != UPPER:
            var other = _mixture_beta[not UPPER](lam, a, b, u, v)
            if dlt(other, _NINE_TENTHS):
                return dsub(D64_ONE, other)
        return dmin(D64_ONE, _mixture_beta[UPPER](lam, a, b, u, v))


@always_inline
def _ncf_ask(x_in: D64, dfn: D64, dfd: D64, nc: D64, upper: Bool, ask: Int) -> D64:
    """THE NCF LAW OF AN APPLE KERNEL (the module note, ONE SITE; audit w953b), one call of `_mixture_beta_ask` for
      D_BETA_VALUE  `_ncf_tail`: the lower or `upper` tail at x > 0, as `_ncx2_side`;
      D_BETA_FAR    `_f_far_log_side`: its logarithm where it is below 1e-300;
      D_BETA_FRONT  `_ncf_logpdf`: the log density at a finite x >= 0 (`upper` is not read).
    (nc = 0: the central F law at (dfn / 2, dfd / 2, w / den, dfd / den) with lambda from those two words; `_ncf_tail` and
    `_ncf_logpdf` have the same statements off Apple, lane w982.)"""
    var central = deq(nc, D64_ZERO)
    var lam = dmul(D64_HALF, nc)
    var density = ask == D_BETA_FRONT
    if density and deq(x_in, D64_ZERO):
        if deq(dfn, D64_TWO):
            return D64_ZERO if central else dneg(lam)
        return D64_INF if dlt(dfn, D64_TWO) else D64_NEG_INF
    var out_of = D64_ZERO
    var x = x_in
    if ask == D_BETA_FAR:
        x = d_f_far_shift(x_in, dfn, dfd, upper, out_of)
    var w = dmul(dfn, x)
    var den = dadd(w, dfd)
    if ask == D_BETA_VALUE and deq(w if central else den, D64_INF):
        return D64_ZERO if upper else D64_ONE
    var u = ddiv(w, den)
    var v = ddiv(dfd, den)
    if not central:
        if ask == D_BETA_VALUE and not dgt(u, D64_ZERO):
            return D64_ONE if upper else D64_ZERO
        if density and (deq(den, D64_INF) or not dgt(u, D64_ZERO) or not dgt(v, D64_ZERO)):
            return D64_NEG_INF if dgt(x, D64_ONE) or dgt(dfn, D64_TWO) else D64_INF
    var a = dmul(D64_HALF, dfn)
    var b = dmul(D64_HALF, dfd)
    var j0 = _mixture_beta_top(lam, a, b, u)  # (the density's and the far logarithm's too: `_mixture_top`)
    var stride = D64_ZERO
    if dgt(j0, _WIDE_FROM_TERM):
        stride = _mixture_beta_stride(lam, j0)
    var a0 = a if central else dadd(a, j0)
    var turned = ask == D_BETA_VALUE and not central and dgt(w, dadd(dfn, nc)) != upper
    var s = D64_ZERO
    for _ in range(2):  # small-loop(the other side's sum, then the own one)
        s = _mixture_beta_ask(lam, a0, b, u, v, j0, upper != turned, central, ask, stride)
        if not turned:
            break
        if dlt(s, _NINE_TENTHS):
            return dsub(D64_ONE, s)
        turned = False
    if density:
        if not central and deq(stride, D64_ZERO):  # (the strided sum is whole)
            s = dadd(s, _mixture_density_log[True](lam, a, b, u, j0))
        return dsub(s, dlog(x))
    if ask == D_BETA_FAR:
        return dadd(out_of, s)
    return s if central else dmin(D64_ONE, s)


def _mixture_density_log[BETA: Bool](lam: D64, h: D64, b: D64, y: D64, j0: D64) -> D64:
    """log sum_j rho_j / rho_j0 of the density's mixture, j0 = `_mixture_top`'s: rho_(j+1) / rho_j = lam y / ((j + 1) (h + j)),
    for the beta (y its u) times (h + b + j); plus log rho_j0's weight and the caller's prefix at (h + j0) is the log
    density. (Up to j0 = _WIDE_FROM_TERM: the callers.)"""
    var ly = dmul(lam, y)
    var hb = dadd(h, b) if BETA else h
    var total = D64_ONE
    var term = D64_ONE
    var j = j0
    for _ in range(_MIX_TERMS):  # small-loop(the terms above j0)
        var up = dadd(j, D64_ONE)
        term = dmul(term, ddiv(ly, dmul(up, dadd(h, j))))
        comptime if BETA:
            term = dmul(term, dadd(hb, j))
        total = dadd(total, term)
        if dlt(term, D64_ONE) and dle(term, dmul(_E_17, total)):
            break
        j = up
    term = D64_ONE
    j = j0
    for _ in range(_MIX_TERMS):  # small-loop(the terms below j0)
        if not dgt(j, D64_ZERO):
            break
        var at = j
        j = dsub(j, D64_ONE)
        var r = dmul(at, dadd(h, j))
        comptime if BETA:
            term = dmul(term, ddiv(r, dmul(ly, dadd(hb, j))))
        else:
            term = dmul(term, ddiv(r, ly))
        total = dadd(total, term)
        if dlt(term, D64_ONE) and dle(term, dmul(_E_17, total)):
            break
    return dlog(total)


@always_inline
def _mixture_top[BETA: Bool](lam: D64, h: D64, b: D64, y: D64) -> D64:
    """The largest term, from which the density's sum and the far tails' start too (one body for the three: audit w1002a)."""
    comptime if BETA:
        return _mixture_beta_top(lam, h, b, y)
    else:
        return _mixture_gamma_top(lam, h, y)


def _ncx2_logpdf(x: D64, df: D64, nc: D64) -> D64:
    """log density of ncx2 at x >= 0 finite."""
    var central = deq(nc, D64_ZERO)
    comptime if not is_apple_gpu():
        if central:
            return d_chi2_logpdf(df, x)
    var lam = dmul(D64_HALF, nc)
    if not central and deq(x, D64_ZERO):
        if deq(df, D64_TWO):
            return dsub(dneg(lam), _LN2)
        return D64_INF if dlt(df, D64_TWO) else D64_NEG_INF
    var h = dmul(D64_HALF, df)
    var y = dmul(D64_HALF, x)
    comptime if is_apple_gpu():
        if central:  # (`d_chi2_logpdf` at an end; inside, its prefix is the second one below: the module note, ONE SITE)
            var end = D64_ZERO
            if d_gamma_logpdf_end(h, y, end):
                return dsub(end, _LN2)
    var j0 = _mixture_top[False](lam, h, D64_ZERO, y)
    if not central and not dle(j0, _WIDE_FROM_TERM):
        return _ncx2_wide(lam, h, y, False, D_BETA_FRONT)
    var shape = dadd(h, j0)
    comptime if is_apple_gpu():
        shape = h if central else shape
    # (`_poisson_log(j0, lam)` and the density's own prefix: one site for the two in an Apple kernel)
    var weight = D64_ZERO
    var front = D64_ZERO
    d_gamma_log_fronts(dadd(j0, D64_ONE), lam, shape, y, weight, front)
    comptime if is_apple_gpu():
        if central:
            return dsub(dsub(front, dlog(y)), _LN2)
    var head = dadd(dsub(weight, dlog(lam)), front)
    return dsub(dadd(head, _mixture_density_log[False](lam, h, D64_ZERO, y, j0)), dlog(x))


def _ncf_logpdf(x: D64, dfn: D64, dfd: D64, nc: D64) -> D64:
    """log density of ncf at x >= 0 finite."""
    var central = deq(nc, D64_ZERO)
    var lam = dmul(D64_HALF, nc)
    if deq(x, D64_ZERO):
        if deq(dfn, D64_TWO):
            if central:
                return D64_ZERO
            return dneg(lam)
        return D64_INF if dlt(dfn, D64_TWO) else D64_NEG_INF
    var w = dmul(dfn, x)
    var den = dadd(w, dfd)
    var u = ddiv(w, den)
    var v = ddiv(dfd, den)
    var h = dmul(D64_HALF, dfn)
    var b = dmul(D64_HALF, dfd)
    comptime if not is_apple_gpu():
        if central:
            # (lane w982: the Apple kernel's statements at nc = 0, below. It was `d_f_logpdf` here, whose prefix since lane w961
            # reads the F law's own lambda where both shapes are 10 or more: other words than the Apple column's.)
            return dsub(d_beta_log_front(h, b, u, v), dlog(x))
    # (from here one body: an Apple kernel's prefix of the central law, of the mixture's largest term and of the strided terms are turns at one
    # site; the others return the central one above)
    if not central and (deq(den, D64_INF) or not dgt(u, D64_ZERO) or not dgt(v, D64_ZERO)):
        return D64_NEG_INF if dgt(x, D64_ONE) or dgt(dfn, D64_TWO) else D64_INF
    var j0 = _mixture_top[True](lam, h, b, u)
    var stride = D64_ZERO
    if dgt(j0, _WIDE_FROM_TERM):  # (NCF BY EVERY STRIDE-TH TERM; at nc = 0 j0 is 0)
        stride = _mixture_beta_stride(lam, j0)
    var a0 = h if central else dadd(h, j0)
    var off = D64_ZERO
    var total = D64_ZERO
    var head = D64_ZERO
    var prev = D64_ZERO
    var begun = D64_ZERO
    var steps = 0
    var down = False
    for _ in range(_STRIDE_TERMS):  # small-loop(one term and its walk, or the strided terms)
        var front = d_beta_log_front(dadd(a0, off), b, u, v)
        if central or dlt(stride, D64_ZERO):
            return dsub(front, dlog(x))
        var level = dadd(_poisson_log(dadd(j0, off), lam), front)
        if deq(stride, D64_ZERO):
            return dsub(dadd(level, _mixture_density_log[True](lam, h, b, u, j0)), dlog(x))
        if steps == 0 and not down:
            head = level
        if _stride_ends(dexp(dsub(level, head)), stride, j0, total, prev, begun, steps, down, off):
            break
    return dsub(dadd(head, dlog(dmul(stride, total))), dlog(x))


# NCT'S TWO TAILS ARE ONE INTEGRAL EACH (lane w1002, 2026-12-28). At t > 0, with s = sqrt(V / df) and D(s) its density,
#   P(T > t)  = integral of Phi(nc - t s) D(s) ds,        P(T <= t) = integral of Phi(t s - nc) D(s) ds,
# every term positive in both. In v = log s the integrand is e^(L(v)) / N, L = `chi_exponent`(a, v) + log Phi(z), a = df / 2,
# z = nc - t e^v above and t e^v - nc below, N = e^(`chi_log_norm`(a)).
#   ONE MAXIMUM. L' = 0 is 2 a (s^2 - 1) = -+ t s m(z), m = phi / Phi. Below, 2 a (s - 1 / s) / t rises with s from -inf to inf and
#   m(t s - nc) falls: they meet once, at s >= 1. Above, L is concave (Phi(nc - t e^v) falls and is log-concave): once, at s <= 1.
#   THE STEP is a fifth of the peak's width 1 / sqrt(-L''), at most 1/8 (the density is analytic for |Im v| < pi / 4). Below too -L''
#   is above 0 at the peak: with the equation above it is 2 a (s^2 + 1) + (t s)^2 m (z + m).
#   THE STEP OF Phi (nc > 0): Phi goes from 0 to 1 about t e^v = nc over a length 1 / nc of v, which the peak's own width does not see
#   where the peak stands far inside Phi = 1. The rule then takes a step for a jump and errs by D there times h / pi e^(-2 pi^2 / (h nc)^2):
#   3e-4 of P(T > 40) at 10 degrees of freedom and nc = 50. So h nc is held to 5/8, where that is e^-50, or from nc = 40 on the rule is
#   the bent one below, unless D there is below e^-36 of its largest, 1e-17 of the tail (`_nct_jump_is_seen`). Where the peak has z <= 0 the
#   mass is on the falling side of Phi and the peak's width knows Phi's scale there: nothing is asked.
#   THE BENT RULE (audit w1002a, 2026-12-28; the held step alone took 5 nc / sqrt(df) nodes and more, and answered NaN above nc = 5 10^4 df,
#   where they passed the cap). The jump's place v* = log(nc / t) is made the middle of the rule and the variable opens it:
#   v = v* + sinh(w) / nc, trapezoid in w. Beside v* the argument of Phi is -+sinh w, a step of length 1 whatever nc is, and away from
#   it v runs as e^|w|: an end that falls as e^(2 a v) falls doubly exponentially, so a wide range costs its logarithm. Both tails' D
#   has its largest value at v* or falls from there on, but for the two cases that are read as 1 less the other tail (`_nct_turns`).
#   The integrand is bounded for |Im w| < pi / 4 (Re sinh^2 (x + i y) = sinh^2 x cos^2 y - cosh^2 x sin^2 y), so at h = 1/12 the rule errs by
#   e^(-2 pi 0.7 12) = e^-52 of the tail. The lower tail at a < 1 has one feature more, the fall of e^(-a s^2) at v = -log(a) / 2, `reach`
#   past v*: a step of 1/8 in v there, h = 1 / (8 (1 + reach)), errs as the plain rule's 1/8 does, by e^-39. Some 130 nodes at nc = 1000.
#   A SLOW END (a h < 1/100; the same audit). Left of the peak the terms fall as q = e^(-2 a h) once a s^2 < e^-42 and Phi has its value at
#   s = 0 to e^-41: from there on their sum is the last one times q / (1 - q), exactly. (The stop at 1e-18 of the sum left up to
#   1e-18 / (2 a h) of it out, 9e-14, and below a h = 5.5 10^-6 the cap cut it: NaN.) At a < 1/2 the density's norm is there 2 a times
#   e^-(a - a log a + log Gamma(1 + a)): log Gamma(a) itself, 690 at a = 1e-300, would cost 7e-14 (`_nct_small_norm`).
#   THE ERROR OF THE RULE is thus below 1e-16 of the tail at every df from 1e-323 on, every finite nc and every t, the sum of the
#   strip's (e^-39 and less) and the stop's (1e-18 / (2 a h) <= 5e-17); what is left is rounding. Below df = 2e-290 at nc >= 40 the
#   jump is not opened: the tail that is not 1 is below 1e-286 there and holds one digit.
# The lower tail was the normal word under it and half of two Poisson mixtures of incomplete betas (AS 243), taken where the
# upper tail was above nine tenths; that made nct's Apple kernels the largest of all, 934,889 instructions of the million, and no
# room for a far tail's two words. BITS CHANGE on every column together: every lower tail below a half at 0 < t <= nc is its own
# integral now (one rule where there were a rule and, below a tenth, two mixtures), and the upper ones whose step falls to 5 / (8 nc).
# THE FAR TAILS (below e^-32) are `_nct_far_sum`'s, and so is the bent rule at every level.
comptime _JUMP_STEP = bitcast[DType.uint64](Float64(0.625))
comptime _JUMP_LOST = bitcast[DType.uint64](Float64(36.0))
comptime _BENT_STEP = bitcast[DType.uint64](Float64(0.083333333333333333))
#: the shape past which the peak's bracket is of the density's own length
comptime _WIDE_FROM = bitcast[DType.uint64](Float64(4096.0))
comptime _SIXTY_FOUR = bitcast[DType.uint64](Float64(64.0))
#: a h below which an end is slow, and what the two flat conditions of its closing are: e^-42 = a s^2, e^-41.5 = t s (1 + |nc|)
comptime _SLOW_END = bitcast[DType.uint64](Float64(0.01))
comptime _FLAT_S = bitcast[DType.uint64](Float64(21.0))
comptime _FLAT_T = bitcast[DType.uint64](Float64(41.5))
#: the bent rule's: the shape a from which it is taken, that below which the upper tail is 1 less the lower one, the place past which
#: a s^2 is above 1e10 there (its square stays a float64), and the nc past which its scale stays 1e-300
comptime _BENT_LEAST = bitcast[DType.uint64](Float64(1.0e-290))
comptime _TURN_BELOW = bitcast[DType.uint64](Float64(1.0e-4))
comptime _PLACE_MOST = bitcast[DType.uint64](Float64(1.0e150))
comptime _SCALE_MOST = bitcast[DType.uint64](Float64(1.0e300))


def _nct_upper[LOG: Bool = False](t: D64, df: D64, nc: D64) -> D64:
    """P(T > t) for t >= 0, df finite, or for LOG its logarithm, below the float64 range too (lane w834)."""
    if deq(t, D64_ZERO):
        return d_log_ndtr(nc) if LOG else sd_ndtr_held(nc)
    return _nct_rule(t, df, nc, False, LOG, False, D64_ZERO)


def _nct_under[LOG: Bool = False](t: D64, df: D64, nc: D64) -> D64:
    """P(T <= t) for t >= 0, df finite, from its own integral, or for LOG its logarithm."""
    if deq(t, D64_ZERO):
        return d_log_ndtr(dneg(nc)) if LOG else sd_ndtr_held(dneg(nc))
    return _nct_rule(t, df, nc, True, LOG, False, D64_ZERO)


@always_inline
def _nct_jump_is_seen(place: D64, high: D64, a: D64, lower: Bool) -> Bool:
    """Whether the place s = nc / t, nc > 0, `high` its logarithm, where Phi jumps, has a part in the integral (the note above): always
    where the density's peak s = 1 is on the side of Phi = 0, else where the density, e^(-a (s^2 - 1 - 2 log s)) of its largest
    value, has not fallen below e^-36 there."""
    if dgt(place, D64_ONE) == lower:
        return True
    var fallen = dmul(a, dsub(dmul(dsub(place, D64_ONE), dadd(place, D64_ONE)), dmul(D64_TWO, high)))
    return not dgt(fallen, _JUMP_LOST)


@always_inline
def _nct_turns(place: D64, a: D64, lower: Bool) -> Bool:
    """Whether the bent rule reads a tail as 1 less the other one: where the density's peak is on the side of Phi = 1 (the upper tail
    past s = 1; the lower one before it at a >= 1), so that what is read is the mass past the jump alone, at most 0.64; and the upper
    tail at a < 1e-4, whose own integral is as wide as 1 / a and which is 1 less at most 2 a (v_a - v*) < 0.2 there."""
    if lower:
        return dlt(place, D64_ONE) and dge(a, D64_ONE)
    return dgt(place, D64_ONE) or dlt(a, _TURN_BELOW)


@always_inline
def _nct_bent_step(a: D64, high: D64, lower: Bool) -> D64:
    """The bent rule's step (the note above) for the tail it integrates."""
    if lower and dlt(a, D64_ONE):
        var reach = dneg(dadd(dmul(D64_HALF, dlog(a)), high))
        if dgt(reach, D64_ZERO):
            return dmin(_BENT_STEP, ddiv(_EIGHTH, dadd(D64_ONE, reach)))
    return _BENT_STEP


@always_inline
def _nct_small_norm(a: D64) -> D64:
    """`chi_log_norm`(a) + log(2 a) for 0 < a < 1/2, near 0 for a small a: a - a log a + log Gamma(1 + a)."""
    return dadd(dsub(a, dmul(a, dlog(a))), sd_lgamma1p(a))


@always_inline
def _nct_flat_nodes(t: D64, a: D64, nc: D64, v0: D64, step: D64) -> Int:
    """The end of the rule's range of nodes below the peak where that end is slow: one past the first node from which on its terms fall as
    e^(-2 a step) (A SLOW END, above)."""
    var flat = dmax(dadd(_FLAT_S, dmul(D64_HALF, dlog(a))), dadd(_FLAT_T, dadd(dlog(t), dlog(dadd(D64_ONE, dabs(nc))))))
    var steps = dmax(D64_ZERO, ddiv(dadd(v0, flat), step))
    return 2 + dto_int(dmin(steps, dfrom_int(CONT_NODES - 2)))


@always_inline
def _nct_read(v: D64, turned: Bool, log: Bool) -> D64:
    """The tail asked for, or its logarithm, from the one that was summed, v (for `log` its logarithm): that one, or for `turned` 1 less it."""
    if turned:
        return sd_log1p(dneg(dexp(v))) if log else dsub(D64_ONE, v)
    return v if log else dmin(D64_ONE, v)


@always_inline
def _nct_rule[GIVEN: Bool = False](t: D64, df: D64, nc: D64, lower: Bool, log: Bool, plain: Bool, word_at: D64,
                                   norm: D64 = D64_ZERO) -> D64:
    """P(T > t), or for `lower` P(T <= t), at t > 0 and a finite df, or its logarithm (`log`), by the rule of the note above. Everywhere
    but in an Apple kernel `lower` and `log` are compile-time words and `plain` is False. In an Apple kernel (the module note, ONE
    SITE) they are run-time ones; the bracket's doublings, the bisection and the peak's Mills ratio are turns at one site of the
    slope, the peak's exponent is the rule's node 0, formed where the others are, and for `plain` the function is
    log Phi(word_at) and nothing else, read at the nodes' own site of `d_log_ndtr`, some 44,000 instructions there (lane w953
    round 5). GIVEN: `norm` is `chi_log_norm`(df / 2), formed by the caller once for all its values (`nct_norms`; audit w953d)."""
    var a = dmul(D64_HALF, df)
    # the bracket of the peak: [-1, 0] and down by doublings, or for `lower` [0, 1] and up. Past a = 4096 it starts at 64 / sqrt a, 128 of the
    # density's widths (audit w1002a): forty halvings of 1 end 9e-13 from the peak, at df = 1e26 ten widths of it, and past it the
    # rule started where the density is 0 (one compare a call)
    var root = D64_ONE
    var span = D64_ONE
    if dgt(a, _WIDE_FROM):
        root = dsqrt(a)
        span = ddiv(_SIXTY_FOUR, root)
    var hi = span if lower else D64_ZERO
    var lo = D64_ZERO if lower else dneg(span)
    # (`peak_ts` and `peak_mills` are written and read in an Apple kernel only)
    var peak_ts = D64_ZERO
    var peak_mills = D64_ZERO
    comptime if is_apple_gpu():
        var widening = _DOUBLINGS
        var halving = 40
        var searching = not plain
        while searching:  # small-loop(the bracket's doublings, the bisection, then the peak's Mills ratio)
            var last = halving == 0
            var spot = dmul(D64_HALF, dadd(lo, hi))
            if last:
                spot = hi if lower else lo
            elif widening > 0:
                spot = hi if lower else lo
            var ts = dmul(t, dexp(spot))
            var mills = d_mills(dneg(_nct_z(ts, nc, lower)))
            if last:
                peak_ts = ts
                peak_mills = mills
                searching = False
            else:
                var rises = dgt(_nct_slope_of(spot, ts, mills, a, lower), D64_ZERO)
                if widening > 0:
                    widening -= 1
                    if rises != lower:
                        widening = 0
                    else:
                        _nct_widen(lo, hi, lower)
                else:
                    halving -= 1
                    if rises:
                        lo = spot
                    else:
                        hi = spot
    else:
        for _ in range(_DOUBLINGS):  # small-loop(the bracket's doublings)
            if dgt(_nct_slope(hi if lower else lo, t, a, nc, lower), D64_ZERO) != lower:
                break
            _nct_widen(lo, hi, lower)
        for _ in range(40):  # small-loop(the bisection)
            var mid = dmul(D64_HALF, dadd(lo, hi))
            if dgt(_nct_slope(mid, t, a, nc, lower), D64_ZERO):
                lo = mid
            else:
                hi = mid
    # (the end of the bracket on the side of Phi = 1: where 1 / nc is below the bracket's last length the other one is past the jump)
    var v0 = hi if lower else lo
    var ts = peak_ts
    comptime if not is_apple_gpu():
        ts = dmul(t, dexp(v0))
    var z = _nct_z(ts, nc, lower)
    var m = peak_mills
    comptime if not is_apple_gpu():
        m = d_mills(dneg(z))
    # -L'' at the peak: 4 a e^(2 v) +- t s m + (t s)^2 m (z + m), below 0 for the lower tail
    var bend = dadd(dmul(dmul(_FOUR, a), dexp(dmul(D64_TWO, v0))),
                    dmul(dmul(ts, m), dadd(dneg(D64_ONE) if lower else D64_ONE, dmul(ts, dadd(z, m)))))
    var step = dmin(_EIGHTH, ddiv(_FIFTH, dsqrt(bend)))
    # the jump of Phi (the note above): one product and one compare a call, and more only where the step is too long for it
    var bent = False
    var turned = False
    var below = lower  # the tail that is summed is the lower one
    var place = D64_ONE
    var widen = D64_ONE
    if not plain and dgt(dmul(step, nc), _JUMP_STEP):
        if dgt(z, D64_ZERO):
            place = ddiv(nc, t)
            var high = dlog(place)
            if _nct_jump_is_seen(place, high, a, lower):
                if dlt(nc, _FORTY):
                    step = ddiv(_JUMP_STEP, nc)
                elif dge(a, _BENT_LEAST):
                    # (from nc = 40 on Phi(-nc) is 0 to 1e-349, so the lower tail has no floor under its narrow end)
                    bent = True
                    turned = _nct_turns(place, a, lower)
                    below = lower != turned
                    if below and dgt(place, _PLACE_MOST):  # (a s^2 is all of the level there, and above 1e10)
                        return _nct_read(dneg(dmul(dmul(a, place), place)) if log else D64_ZERO, turned, log)
                    step = _nct_bent_step(a, high, below)
                    widen = ddiv(D64_ONE, dmin(nc, _SCALE_MOST))
    var slow = not plain and not bent and dlt(dmul(a, step), _SLOW_END)
    var whole_norm = norm
    var scale = root  # (times the sum: 2 a, or sqrt a, where the norm is formed without the logarithm that grows with a)
    if (slow or bent) and dlt(a, D64_HALF):
        whole_norm = _nct_small_norm(a)
        scale = dadd(a, a)
    elif dgt(root, D64_ONE):  # (`chi_log_norm`(a) + log(a) / 2, whose log a is 2 of the last places at df = 1e12 and 180 at 1e300)
        whole_norm = dadd(dsub(_LOG_SQRT_2PI, _LN2), _d_stirling_tail(a))
    else:
        comptime if not GIVEN:
            if not plain:
                whole_norm = chi_log_norm(a)
    var ends = CONT_NODES
    var stop = CONT_STOP
    var share = D64_ZERO  # (of the last term: the slow end's terms past it, `scale` in it)
    var lost = False
    if slow:
        lost = not dgt(step, D64_ZERO)  # (a bend above the float64 range: the tail is e^`top`, 0 or 1 to every digit)
        if not lost:
            var fall = dmul(dadd(a, a), step)
            stop = dmul(CONT_STOP, fall)
            share = ddiv(scale, sd_expm1(fall)) if dgt(fall, _E_300) else ddiv(D64_ONE, step)
            ends = _nct_flat_nodes(t, a, nc, v0, step)
    var top = D64_ZERO
    var nearest = 0  # (an Apple kernel's first node: the peak itself, v0 + 0 step, whose exponent is `top`)
    comptime if not is_apple_gpu():
        if bent:
            return _nct_read(_nct_far_rule[True](t, a, nc, place, step, whole_norm, scale, widen, share, stop, ends, below, log),
                             turned, log)
        top = dadd(chi_exponent(a, v0), d_log_ndtr(z))
        if lost:
            return top if log else dexp(top)
        if not plain and dlt(dsub(top, whole_norm), _FAR_LEVEL):
            return _nct_far_rule[False](t, a, nc, dexp(v0), step, whole_norm, scale, widen, share, stop, ends, lower, log)
        nearest = 1
    var far = bent  # (an Apple kernel: bent, or found at its first node)
    var total = D64_ONE
    var term = D64_ZERO
    for side in range(2):  # small-loop(up from the peak, then down)
        if far:
            break
        var past = ends
        if side == 0:
            past = CONT_NODES
        for k in range(nearest if side == 0 else 1, past):  # small-loop(the rule's nodes)
            var v = dadd(v0, dmul(step, dfrom_int(k if side == 0 else -k)))
            var level = d_log_ndtr(word_at if plain else _nct_z(dmul(t, dexp(v)), nc, lower))
            if plain:
                return level
            var e = dadd(chi_exponent(a, v), level)
            comptime if is_apple_gpu():
                if k == 0:
                    top = e
                    if lost:
                        return top if log else dexp(top)
                    if dlt(dsub(top, whole_norm), _FAR_LEVEL):
                        far = True
                        break
                    continue
            term = dexp(dsub(e, top))
            total = dadd(total, term)
            if dle(term, dmul(stop, total)):
                break
    comptime if is_apple_gpu():
        if far:
            return _nct_read(_nct_far_sum(t, a, nc, place if bent else dexp(v0), step, whole_norm, scale, widen, share, stop, ends,
                                          below, log, bent), turned, log)
    var whole = dsub(top, whole_norm)
    var part = dmul(dmul(step, root), total)
    if slow:
        part = dmul(step, dadd(dmul(scale, total), dmul(term, share)))
    if log:
        return dadd(whole, dlog(part))
    return dmin(D64_ONE, dmul(dexp(whole), part))


@always_inline
def _nct_z(ts: D64, nc: D64, lower: Bool) -> D64:
    """The argument of Phi at t s = `ts`: nc - ts, or for the lower tail ts - nc."""
    return dsub(ts, nc) if lower else dsub(nc, ts)


@always_inline
def _nct_widen(mut lo: D64, mut hi: D64, lower: Bool):
    """One doubling of the peak's bracket, down, or for the lower tail up."""
    if lower:
        lo = hi
        hi = dmul(D64_TWO, hi)
    else:
        hi = lo
        lo = dmul(D64_TWO, lo)


@always_inline
def _nct_slope(v: D64, t: D64, a: D64, nc: D64, lower: Bool) -> D64:
    """L'(v) of `_nct_rule`: -2 a expm1(2 v) - t e^v phi / Phi(nc - t e^v), or for the lower tail + t e^v phi / Phi(t e^v - nc)."""
    var ts = dmul(t, dexp(v))
    return _nct_slope_of(v, ts, d_mills(dneg(_nct_z(ts, nc, lower))), a, lower)


@always_inline
def _nct_slope_of(v: D64, ts: D64, mills: D64, a: D64, lower: Bool) -> D64:
    """`_nct_slope` from ts = t e^v and phi / Phi there."""
    var fall = dmul(ts, mills)
    return dsub(dneg(dmul(dmul(D64_TWO, a), sd_expm1(dmul(D64_TWO, v)))), dneg(fall) if lower else fall)


@always_inline
def _normal_share(z: D64) -> D64:
    """Phi(z) e^(z^2 / 2) for z < 0, by erfcx(-z / sqrt 2) / 2, which no rounded square enters; Phi(z) itself from 0 on."""
    var half = dmul(D64_HALF, sx_erfcx(ddiv(dabs(z), _SQRT2)))
    if dlt(z, D64_ZERO):
        return half
    return dsub(D64_ONE, dmul(half, dexp(dneg(dmul(D64_HALF, dmul(z, z))))))


def _nct_far_rule[BENT: Bool](t: D64, a: D64, nc: D64, s0: D64, step: D64, norm: D64, scale: D64, widen: D64, share: D64, stop: D64,
                              ends: Int, lower: Bool, log: Bool) -> D64:
    """`_nct_far_sum` with its kind of node a compile-time word: every column's but an Apple kernel's, which holds the sum once."""
    return _nct_far_sum(t, a, nc, s0, step, norm, scale, widen, share, stop, ends, lower, log, BENT)


@always_inline
def _nct_far_sum(t: D64, a: D64, nc: D64, s0: D64, step: D64, norm: D64, scale: D64, widen: D64, share: D64, stop: D64, ends: Int,
                 lower: Bool, log: Bool, bent: Bool) -> D64:
    """`_nct_rule`'s sum about s0 for a tail below e^-32, or for `bent` the bent rule's at any level (the notes above `_nct_upper`), or its
    logarithm (`log`), with the level's last places (lane w1002; core/tails_d64.mojo's
    note at its imports has the reason: one word of a logarithm of -690 is 1.1e-13 from the next, and every node here is e to
    such a logarithm).
    `scale`, `share`, `stop` and `ends` are `_nct_rule`'s: the sum times `scale`, and the last term of the lower end times `share`. For
    `bent` s0 = nc / t to its last place, the nodes are d = widen sinh(w) and each has the weight widen cosh(w).
    THE LEVEL IN TWO WORDS (core/d64_pairs.mojo). The rule stands about s0 = e^v0, a float64, its peak to 2^-40. With e = s0 - 1 (exact
    for s0 in [1/2, 2]) and z0 = nc - t s0 (t s0 - nc below), whose product and sum are exact in two words,
        L(s0) = 2 a (log s0 - (s0^2 - 1) / 2) - z0^2 / 2 + log(Phi(z0) e^(z0^2 / 2)),
    the first bracket beside s0 = 1 as (log(1 + e) - e) - e^2 / 2, two terms of one sign to their own digits (`pair_log_core`'s `less`).
    The last logarithm is not taken: `_normal_share` is the sum's factor. (For z0 >= 0, a tail that is far by its density alone,
    the square is left out and the factor is Phi(z0).)
    EVERY NODE FROM THE PEAK, not from 0: at s0 e^d, with E = e^d - 1, z = z0 -+ t s0 E, and L less L(s0) is
        k d + s0^2 X(a, d) -+ t s0 z0 (d - E) - (t s0 E)^2 / 2,    X(a, d) = `chi_exponent` = 2 a d - a (e^(2 d) - 1),  d - E = X(1, d / 2),
        k = 2 a (1 - s0^2) +- t s0 z0,
    whose terms are of the size of the drop itself: the two halves of the slope k, some |z0| each over a width of the peak,
    cancel in one word formed once, and what that word's rounding adds is odd in d. (Upper signs: the upper tail.) Past |d| = 1/2,
    which only a wide peak reaches, 2 a d - a s0^2 E (2 + E) - (z - z0) (z0 + (z - z0) / 2), of the same size there. Where z0 or z is
    above 0 its square is left out as in the level.
    THE ERROR: the level's words 2^-104 of it and `norm`'s own rounding (one word: 2^-53 of log Gamma(a) at a shape below 10, of
    log(a) / 2 above), the exponential's and the sum's last places: within 5e-15 of the tail, by these roundings. No state."""
    var turn_low = D64_ZERO
    var turn = pair_product(t, s0, turn_low)  # t s0, and below its sign in z
    if not lower:
        turn = dneg(turn)
        turn_low = dneg(turn_low)
    var z_low = D64_ZERO
    var z0 = pair_sum(turn, dneg(nc) if lower else nc, z_low)
    z_low = dadd(z_low, turn_low)
    # the density's part of the level over 2 a: log s0 + (1 - s0^2) / 2, or beside 1 (log s0 - e) - e^2 / 2
    var e = dsub(s0, D64_ONE)
    var beside = dlt(dabs(e), _QUARTER)
    var off = e
    var k0 = 0
    if not beside:
        var frac = D64_ONE
        k0 = pair_log_split(s0, frac)
        off = dsub(frac, D64_ONE)
    var log_low = D64_ZERO
    var log_top = pair_log_core(k0, off, D64_ZERO, beside, log_low)
    var root = e if beside else s0
    var sq_low = D64_ZERO
    var sq = dmul(D64_HALF, pair_product(root, root, sq_low))
    sq_low = dmul(D64_HALF, sq_low)
    var one_low = D64_ZERO
    var rest = pair_sum(D64_ZERO if beside else D64_HALF, dneg(sq), one_low)
    var in_low = D64_ZERO
    var inner = pair_sum(log_top, rest, in_low)
    in_low = dadd(in_low, dadd(log_low, dsub(one_low, sq_low)))
    var two_a = dadd(a, a)
    var chi_low = D64_ZERO
    var chi = pair_product(two_a, inner, chi_low)
    chi_low = dadd(chi_low, dmul(two_a, in_low))
    # the normal's part, and the two joined, less the density's norm
    var squared = dlt(z0, D64_ZERO)
    var bow = D64_ZERO
    var bow_low = D64_ZERO
    if squared:
        bow = dmul(D64_HALF, pair_product(z0, z0, bow_low))
        bow_low = dadd(dmul(D64_HALF, bow_low), dmul(z0, z_low))
    var sum_low = D64_ZERO
    var both = pair_sum(chi, dneg(bow), sum_low)
    var level_low = D64_ZERO
    var level = pair_sum(both, dneg(norm), level_low)
    var lacks = dadd(dadd(level_low, sum_low), dsub(chi_low, bow_low))
    # the nodes
    var s2 = dmul(s0, s0)
    var lean = dneg(dmul(two_a, dmul(e, dadd(D64_TWO, e))))  # 2 a (1 - s0^2)
    var cross = dmul(turn, z0)
    var slope = dsub(lean, cross)
    var total = D64_ZERO
    var last = D64_ZERO
    for side in range(2):  # small-loop(from the peak up, then down)
        var past = ends
        if side == 0:
            past = CONT_NODES
        for k in range(0 if side == 0 else 1, past):  # small-loop(the rule's nodes)
            var d = dmul(step, dfrom_int(k if side == 0 else -k))
            var weight = D64_ONE
            if bent:  # (d is w here: sinh beside 0 loses last places of a length 1 / nc, a place no float64 of v has)
                var up = dexp(d)
                var down = ddiv(D64_ONE, up)
                d = dmul(widen, dmul(D64_HALF, dsub(up, down)))
                weight = dmul(D64_HALF, dadd(up, down))
            var grown = sd_expm1(d)
            var moved = dmul(turn, grown)
            var z = dadd(z0, moved)
            var under = dlt(z, D64_ZERO)
            var whole = squared and under
            var drop: D64
            if dle(dabs(d), D64_HALF):
                drop = dmul(s2, chi_exponent(a, d))
                if whole:
                    drop = dadd(dsub(drop, dmul(D64_HALF, dmul(moved, moved))),
                                dadd(dmul(slope, d), dmul(cross, chi_exponent(D64_ONE, dmul(D64_HALF, d)))))
                else:
                    drop = dadd(drop, dmul(lean, d))
            else:
                drop = dsub(dmul(two_a, d), dmul(dmul(a, s2), dmul(grown, dadd(D64_TWO, grown))))
                if whole:
                    drop = dsub(drop, dmul(moved, dadd(z0, dmul(D64_HALF, moved))))
            if not whole:
                if squared:
                    drop = dadd(drop, bow)
                if under:
                    drop = dsub(drop, dmul(D64_HALF, dmul(z, z)))
            last = dmul(dexp(drop), _normal_share(z))
            if bent:
                last = dmul(last, weight)
            total = dadd(total, last)
            if dle(last, dmul(stop, total)):
                break
    if not dlt(total, D64_INF):  # (shapes past 1e22 or so in a tail of e^-1e13 and less: the start is no peak to the last places of v0, and
        total = D64_ONE          # the level alone is the answer to every digit it has)
    if bent:
        total = dmul(widen, total)
    return _d_part_far(dmul(step, dadd(dmul(scale, total), dmul(last, share))), level, lacks, True, log)


def _nct_lower(t: D64, df: D64, nc: D64) -> D64:
    """P(T <= t) for t >= 0, df finite: its own integral (`_nct_under`) at t <= nc, where it is at most a half and a little (s is
    above 1 less often than not) and at t past nc where the upper tail is above nine tenths; else the complement of
    `_nct_upper`. One rule a value, but for that last case's two."""
    if deq(t, D64_ZERO):
        return sd_ndtr_held(dneg(nc))
    var small = dgt(nc, D64_ZERO)
    if small and dle(t, nc):
        return _nct_under(t, df, nc)
    var up = _nct_upper(t, df, nc)
    if dlt(up, _NINE_TENTHS) or not small:
        return dsub(D64_ONE, up)
    return _nct_under(t, df, nc)


def _nct_tail[UPPER: Bool](t: D64, df: D64, nc: D64) -> D64:
    """nct's tails: P(T <= t; nc) = P(T >= -t; -nc) brings t to t >= 0; the normal law about nc at an infinite df."""
    comptime if is_apple_gpu():
        return _nct_ask(t, df, nc, UPPER, D_BETA_VALUE)
    else:
        if deq(df, D64_INF):
            return sd_ndtr_held(dsub(nc, t)) if UPPER else sd_ndtr_held(dsub(t, nc))
        if dlt(t, D64_ZERO):
            return _nct_lower(dneg(t), df, dneg(nc)) if UPPER else _nct_upper(dneg(t), df, dneg(nc))
        return _nct_upper(t, df, nc) if UPPER else _nct_lower(t, df, nc)


@always_inline
def nct_norms(df: D64, nc: D64) -> SIMD[DType.uint64, 2]:
    """The two words of nct's shapes a caller in an Apple kernel forms once for all it reads of the law (audit w953d): the density's
    (`cont_log_shape`'s row: `chi_log_norm`((df + 1) / 2), 0 where that row is 0) and the tail rule's (`chi_log_norm`(df / 2)),
    two turns at one site. No tail reads the rule at an infinite df, where both are 0."""
    var density = D64_ZERO
    var rule = D64_ZERO
    var first = 1 if deq(nc, D64_ZERO) else 0
    var past = 0 if deq(df, D64_INF) else 2  # (run-time bounds: the loop stays one site)
    for turn in range(first, past):  # small-loop(the density's word, then the rule's)
        var norm = chi_log_norm(dmul(D64_HALF, df if turn == 1 else dadd(df, D64_ONE)))
        if turn == 1:
            rule = norm
        else:
            density = norm
    return SIMD[DType.uint64, 2](density, rule)


@always_inline
def _nct_ask[GIVEN: Bool = False](t: D64, df: D64, nc: D64, upper: Bool, ask: Int, norm: D64 = D64_ZERO) -> D64:
    """THE NCT LAW'S TAILS IN AN APPLE KERNEL (the module note, ONE SITE; audit w953b): `_nct_tail` (ask D_BETA_VALUE) or
    `_nct_far_log`, its logarithm where it is below 1e-300 (D_BETA_FAR). The rule of both tails (`_nct_rule`) and the normal law's
    own word (at an infinite df and at t = 0) stand once each: the same words as those functions'."""
    var far = ask == D_BETA_FAR
    var normal = deq(df, D64_INF)
    var below = dlt(t, D64_ZERO)
    var at = dneg(t) if below else t
    var centre = dneg(nc) if below else nc
    var own = upper != below  # `_nct_upper` itself is asked for, not the lower tail beside it
    var plain = normal or deq(at, D64_ZERO)
    var z = centre if own else dneg(centre)
    if normal:
        z = dsub(nc, t) if upper else dsub(t, nc)
    if plain and not far:
        return sd_ndtr_held(z)
    var small = dgt(centre, D64_ZERO)
    var lower = not own and (far or (small and dle(at, centre)))
    for _ in range(2):  # small-loop(the one tail read; the lower one behind an upper one above nine tenths)
        # (lane w953 round 5: the far word log Phi(z) is read at the rule's own site of `d_log_ndtr`)
        var word = _nct_rule[GIVEN](at, df, centre, lower, far, plain, z, norm)
        if plain or own or lower:
            return word
        if dlt(word, _NINE_TENTHS) or not small:
            return dsub(D64_ONE, word)
        lower = True
    return D64_NAN  # (every path has answered)


# ---------------------------------------------------------------- their logarithms below the float64 range (lane w834)


def _mixture_far_log[UPPER: Bool, BETA: Bool](lam: D64, a: D64, b: D64, y: D64, v: D64) -> D64:
    """The logarithm of `_mixture_gamma`'s sum (a its h) or `_mixture_beta`'s, where the sum itself is below the float64 range. It
    is `_mixture_walk`'s walk over the same positive terms, kept apart from it because no factor of a term is in range here:
    in the unit w0 g0 a term is the product of the steps so far (`scale`) times a share (`part`: the tail over g, or the
    turned sum's weights over w), and both stay near 1 where w, g and the tail do not. Called only for such a tail, and not in an
    Apple kernel (`_mixture_far_side`, `_mixture_beta_ask`)."""
    var first = _mixture_top[BETA](lam, a, b, y)
    comptime if BETA:
        if dgt(first, _WIDE_FROM_TERM):
            return _mixture_beta_wide(lam, a, b, y, v, first, UPPER, D_BETA_FAR)
    else:
        if not dle(first, _WIDE_FROM_TERM):
            return _ncx2_wide(lam, a, y, UPPER, D_BETA_FAR)
    var a0 = dadd(a, first)
    var log_g = dsub(d_beta_log_front(a0, b, y, v) if BETA else _d_gamma_log_front(a0, y), dlog(a0))
    var log_w = _poisson_log(first, lam)
    var own = dexp(dsub(_central_log_side[BETA](a0, b, y, v, UPPER), log_g))  # the tail at j0 over g0
    var part = D64_ZERO
    var at = a0
    var r = first
    var total = _mixture_far_walk[BETA](own, a0, b, lam, y, first, UPPER, part, at, r)
    comptime if UPPER:
        if dgt(part, D64_ZERO):  # the weights times the tail at the last a
            var rest = dadd(dsub(_poisson_log(r, lam), log_w), dsub(_central_log_side[BETA](at, b, y, v, True), log_g))
            total = dadd(total, dmul(part, dexp(rest)))
    return dadd(dadd(log_w, log_g), dlog(total))


@always_inline
def _mixture_far_side(lam: D64, a: D64, y: D64, upper: Bool, central: Bool) -> D64:
    """`_mixture_far_log` of the gamma's mixture in an Apple kernel (the module note, ONE SITE): the logarithm of the tail the walk
    starts from and of the one it ends on, each beside its weight's, are two turns at one site. `central`: the central law's own
    logarithm alone."""
    var first = _mixture_top[False](lam, a, D64_ZERO, y)
    if not central and not dle(first, _WIDE_FROM_TERM):
        return _ncx2_wide(lam, a, y, upper, D_BETA_FAR)
    var a0 = a if central else dadd(a, first)
    var part = D64_ZERO
    var at = a0
    var r = first
    var log_g = D64_ZERO
    var log_w = D64_ZERO
    var total = D64_ZERO
    for leg in range(2):  # small-loop(the first tail and the last)
        var level = d_log_gamma_side(at, y, upper)
        if central:
            return level
        # (the weight, and beside it the first term's step, whose prefix is one site with the weight's)
        var front = D64_ZERO
        var poisson = D64_ZERO
        d_gamma_log_fronts(dadd(r, D64_ONE), lam, a0, y, poisson, front)
        var weight = dsub(poisson, dlog(lam))
        if leg == 1:
            var rest = dadd(dsub(weight, log_w), dsub(level, log_g))
            total = dadd(total, dmul(part, dexp(rest)))
            break
        log_g = dsub(front, dlog(a0))
        log_w = weight
        total = _mixture_far_walk[False](dexp(dsub(level, log_g)), a0, D64_ZERO, lam, y, first, upper, part, at, r)
        if not upper or not dgt(part, D64_ZERO):
            break
    return dadd(dadd(log_w, log_g), dlog(total))


@always_inline
def _mixture_far_any[BETA: Bool](nc: D64, a: D64, b: D64, y: D64, v: D64, upper: Bool) -> D64:
    """The logarithm of the far tail of a noncentral law at nc / 2, or at nc = 0 of the central one. (The beta's in an Apple kernel is
    `_mixture_beta_ask`'s.)"""
    comptime if is_apple_gpu() and not BETA:
        return _mixture_far_side(dmul(D64_HALF, nc), a, y, upper, deq(nc, D64_ZERO))
    else:
        if deq(nc, D64_ZERO):
            return _central_log_side[BETA](a, b, y, v, upper)
        var lam = dmul(D64_HALF, nc)
        return _mixture_far_log[True, BETA](lam, a, b, y, v) if upper else _mixture_far_log[False, BETA](lam, a, b, y, v)


@always_inline
def _mixture_far_walk[BETA: Bool](own: D64, a0: D64, b: D64, lam: D64, y: D64, first: D64, upper: Bool, mut part: D64,
                                  mut at: D64, mut r: D64) -> D64:
    """The two walks of `_mixture_far_log` from the tail over g0, `own`, at a0 and the weight's argument `first`. For `upper` the
    weights still to be multiplied by the last tail are `part`, that tail's shape `at` and its weight's argument `r`."""
    var total = own
    part = own if upper else D64_ZERO
    var scale = D64_ONE
    at = a0
    r = first
    var prev = total
    for _ in range(_MIX_TERMS):  # small-loop(the terms above j0)
        var step_g = dmul(y, dadd(at, b)) if BETA else y
        at = dadd(at, D64_ONE)
        step_g = ddiv(step_g, at)
        r = dadd(r, D64_ONE)
        var step_w = ddiv(lam, r)
        scale = dmul(scale, dmul(step_g, step_w))
        if upper:
            part = ddiv(dadd(part, D64_ONE), step_g)
        else:
            part = dadd(ddiv(part, step_w), D64_ONE)
        var term = dmul(scale, part)
        total = dadd(total, term)
        if dle(term, prev) and dle(term, dmul(_E_17, total)):
            break
        prev = term
    part = D64_ZERO if upper else own
    scale = D64_ONE
    at = a0
    r = first
    prev = total
    for _ in range(_MIX_TERMS):  # small-loop(the terms below j0)
        if not dgt(r, D64_ZERO):
            break
        var step_g = ddiv(at, y)
        at = dsub(at, D64_ONE)
        comptime if BETA:
            step_g = ddiv(step_g, dadd(at, b))
        var step_w = ddiv(r, lam)
        r = dsub(r, D64_ONE)
        scale = dmul(scale, dmul(step_g, step_w))
        if upper:
            part = ddiv(part, step_w)
        else:
            part = dadd(ddiv(part, step_g), D64_ONE)
        var term = dmul(scale, part)
        total = dadd(total, term)
        if upper:
            var begun = dgt(part, D64_ZERO)  # (the first step has no weight above it yet)
            part = dadd(part, D64_ONE)
            if not begun:
                continue
        if dle(term, prev) and dle(term, dmul(_E_17, total)):
            break
        prev = term
    return total


@always_inline
def _central_log_side[BETA: Bool](a: D64, b: D64, y: D64, v: D64, upper: Bool) -> D64:
    """log P(a, y) or log I_y(a, b), v = 1 - y, or of the complement for `upper`."""
    comptime if BETA:
        return d_log_beta_lower(b if upper else a, a if upper else b, v if upper else y, y if upper else v)
    else:
        return d_log_gamma_tail[True](a, y) if upper else d_log_gamma_tail[False](a, y)


@always_inline
def _f_far_log_side(x_in: D64, dfn: D64, dfd: D64, nc: D64, upper: Bool) -> D64:
    """The logarithm of ncf's (nc = 0: F's) lower or `upper` tail at x > 0 where the tail is below 1e-300 (in an Apple kernel
    `_ncf_ask`'s). Where x itself is beside an end of the float64 range the tail is its leading power there, x^(dfn / 2) or
    x^(-dfd / 2): 200 octaves are taken out."""
    var out_of = D64_ZERO
    var x = d_f_far_shift(x_in, dfn, dfd, upper, out_of)  # (lane w953: the octaves' statements, one body with the F law's)
    var w = dmul(dfn, x)
    var den = dadd(w, dfd)
    var u = ddiv(w, den)
    var v = ddiv(dfd, den)
    return dadd(out_of, _mixture_far_any[True](nc, dmul(D64_HALF, dfn), dmul(D64_HALF, dfd), u, v, upper))


@always_inline
def _nct_far_log(t: D64, df: D64, nc: D64, upper: Bool) -> D64:
    """`_nct_tail`'s logarithm where that is below 1e-300 (in an Apple kernel `_nct_ask`'s)."""
    if deq(df, D64_INF):
        return d_log_ndtr(dsub(nc, t) if upper else dsub(t, nc))
    if dlt(t, D64_ZERO) != upper:  # the far side directly: t >= 0 for upper, t < 0 else
        return _nct_upper[True](dabs(t), df, nc if upper else dneg(nc))
    # the lower tail in `_nct_lower`'s sense, at |t| of the law about nc or, for t < 0, -nc
    return _nct_under[True](dabs(t), df, dneg(nc) if upper else nc)


@always_inline
def _noncentral_far_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """The logarithm of a tail of nct, ncx2 or ncf that `_own_tail` answers below 1e-300."""
    comptime if DIST == CONT_NCT:
        return _nct_far_log(x, s1, s2, upper)
    elif DIST == CONT_NCX2:
        return _mixture_far_any[False](s2, dmul(D64_HALF, s1), D64_ZERO, dmul(D64_HALF, x), D64_ZERO, upper)
    else:
        return _f_far_log_side(x, s1, s2, s3, upper)


def _nct_logpdf(t: D64, df: D64, nc: D64, norm: D64) -> D64:
    """log density of nct: Student's plus -nc^2 / 2 + log R, R = integral y^df e^(-y^2 / 2 + m y) dy over the same at m = 0
    (`norm`, `chi_log_norm`((df + 1) / 2)), m = nc t / sqrt(df + t^2). With y = sqrt(df + 1) e^v the integrand is e^(L),
    L = `chi_exponent`((df + 1) / 2, v) + m y, one maximum at y0 = (m + sqrt(m^2 + 4 (df + 1))) / 2 where
    L'' = -(y0^2 + df + 1); the trapezoid rule as `_nct_upper`'s."""
    if deq(df, D64_INF):
        return d_norm_logpdf(dsub(t, nc))
    var central = d_t_logpdf(df, t)
    if deq(nc, D64_ZERO):
        return central
    # t / sqrt(df + t^2) and its square's rest df / (df + t^2), without overflow
    var at = dabs(t)
    var unit: D64
    var rest: D64
    if dgt(at, D64_ONE):
        var r = ddiv(dsqrt(df), at)
        var r2 = dmul(r, r)
        unit = ddiv(D64_ONE, dsqrt(dadd(D64_ONE, r2)))
        rest = ddiv(r2, dadd(D64_ONE, r2))
    else:
        var whole = dadd(df, dmul(at, at))
        unit = ddiv(at, dsqrt(whole))
        rest = ddiv(df, whole)
    var m = dmul(nc, dneg(unit) if dlt(t, D64_ZERO) else unit)
    var n1 = dadd(df, D64_ONE)
    var y1 = dsqrt(n1)
    var v0 = _asinh(ddiv(m, dmul(D64_TWO, y1)))
    var y0 = dmul(y1, dexp(v0))
    var step = dmin(_EIGHTH, ddiv(_FIFTH, dsqrt(dadd(dmul(y0, y0), n1))))
    # L at the peak less nc^2 / 2, and L beside the peak less L there: at y0 (y0 - m) = df + 1 the squares of nc, m and y0
    # cancel by hand (lane w831: their last places were 1e-4 of the density at nc = 1e6)
    var top = dsub(dmul(n1, dsub(v0, dmul(D64_HALF, sd_expm1(dmul(dneg(D64_TWO), v0))))),
                   dmul(D64_HALF, dmul(dmul(nc, nc), rest)))
    var bend = dmul(D64_HALF, dmul(y0, y0))
    var my = dmul(m, y0)
    var total = D64_ONE
    for side in range(2):  # small-loop(up from the peak, then down)
        for k in range(1, CONT_NODES):  # small-loop(the rule's nodes)
            var off = dmul(step, dfrom_int(k if side == 0 else -k))
            var term = dexp(dsub(chi_exponent(bend, off), dmul(my, chi_exponent(D64_ONE, dmul(D64_HALF, off)))))
            total = dadd(total, term)
            if dle(term, dmul(CONT_STOP, total)):
                break
    return dadd(central, dadd(dsub(top, norm), dlog(dmul(step, total))))


# ================================================================ the tails


def _own_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The lower or UPPER tail inside the support, of a law that is no exponential, normal, logistic or Laplace map."""
    comptime if DIST == CONT_UNIFORM:
        return dsub(D64_ONE, x) if UPPER else x
    elif DIST == CONT_CAUCHY:
        return _cauchy_low(dneg(x) if UPPER else x)
    elif DIST == CONT_HALFCAUCHY:
        comptime if UPPER:
            return dmul(D64_TWO, _cauchy_low(dneg(x)))
        else:
            if dgt(x, D64_ONE):
                return dsub(D64_ONE, dmul(D64_TWO, _cauchy_low(dneg(x))))
            if dlt(x, _E_8):
                return ddiv(dmul(D64_TWO, x), _PI)
            # BITS CHANGE (lane w953 round 3, every column and the host together): 2 atan(x) / pi itself, good to 4e-16 of the
            # true value, as foldcauchy's lower tail is formed. Until now `d_fdtr(1, 1, x^2)` (the square of the Cauchy is
            # F(1, 1)): the whole incomplete beta for one arc tangent, some 700,000 instructions inlined in an Apple kernel.
            return ddiv(dmul(D64_TWO, datan_pos(x)), _PI)
    elif DIST == CONT_TRIANG:
        var c = s1
        var rest = dsub(D64_ONE, c)
        # the tail on x's side of c by its square, the other one the mass up to c and from c to x, both positive: 1 less the square
        # had 1e-5 of x left at c = 0, x = 1e-12 (lane w868)
        if dlt(x, c):
            comptime if UPPER:
                return dadd(rest, ddiv(dmul(dsub(c, x), dadd(c, x)), c))
            else:
                return ddiv(dmul(x, x), c)
        var y = dsub(D64_ONE, x)
        comptime if UPPER:
            return ddiv(dmul(y, y), rest)
        else:
            return dadd(c, ddiv(dmul(dsub(x, c), dadd(y, rest)), rest))
    elif DIST == CONT_HALFNORM:
        return d_normal_sf2(x) if UPPER else sd_erf(ddiv(x, _SQRT2))
    elif DIST == CONT_CHI or DIST == CONT_MAXWELL:
        var y = dmul(D64_HALF, dmul(x, x))
        if dlt(y, _E_300):
            return gamma_low_tail[UPPER](_gamma_shape[DIST](s1), _chi_log_y(x))
        return d_gammaincc(_gamma_shape[DIST](s1), y) if UPPER else d_gammainc(_gamma_shape[DIST](s1), y)
    elif DIST == CONT_LOGGAMMA:
        if dlt(x, dneg(_SEVEN_HUNDRED)):
            return gamma_low_tail[UPPER](s1, x)
        return d_gammaincc(s1, dexp(x)) if UPPER else d_gammainc(s1, dexp(x))
    elif DIST == CONT_INVGAMMA:
        var y = ddiv(D64_ONE, x)
        return d_gammainc(s1, y) if UPPER else d_gammaincc(s1, y)
    elif DIST == CONT_TRUNCNORM:
        return dexp(_truncnorm_log_tail[UPPER](x, s1, s2))
    elif DIST == CONT_INVGAUSS:
        return dexp(_invgauss_log_tail[UPPER](x, s1))
    elif DIST == CONT_VONMISES:
        return _vonmises_tail[UPPER](x, s1)
    elif DIST == CONT_SKEWNORM:
        return dexp(_skewnorm_log_tail[UPPER](x, s1))
    elif DIST == CONT_NCT:
        return _nct_tail[UPPER](x, s1, s2)
    elif DIST == CONT_NCX2:
        return _ncx2_tail[UPPER](x, s1, s2)
    else:
        return _ncf_tail[UPPER](x, s1, s2, s3)


def _one_site(dist: Int) -> Bool:
    """(compile time) The laws whose `.._side` forms hold one site a large part (the module note, ONE SITE)."""
    return dist == CONT_SKEWNORM or _noncentral(dist)


def _noncentral(dist: Int) -> Bool:
    return dist == CONT_NCT or dist == CONT_NCX2 or dist == CONT_NCF


@always_inline
def _own_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`_own_tail` of a law of `_one_site` in an Apple kernel."""
    comptime if DIST == CONT_SKEWNORM:
        return dexp(_skewnorm_log_side(x, s1, upper))
    elif DIST == CONT_NCX2:
        return _ncx2_side(x, s1, s2, upper)
    else:
        return cont_beta_ask[DIST](x, s1, s2, s3, upper, D_BETA_VALUE)


def cont_has_asks(dist: Int) -> Bool:
    """(compile time) The laws whose tails, far logarithms (and ncf's density) are the asks of one site in an Apple kernel
    (`cont_beta_ask`): ncf holds the incomplete beta there, nct its one integral."""
    return dist == CONT_NCT or dist == CONT_NCF


@always_inline
def cont_beta_ask[DIST: Int, GIVEN: Bool = False](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, ask: Int,
                                                  norm: D64 = D64_ZERO) -> D64:
    """A law of `cont_has_asks` in an Apple kernel, ONE SITE for what a caller reads of it at x (audit w953b): its lower or `upper`
    tail inside the support (D_BETA_VALUE), that tail's logarithm where it is below 1e-300 (D_BETA_FAR), and ncf's log density at
    any x (D_BETA_FRONT). GIVEN: `norm` is nct's second word of `nct_norms` (ncf has none)."""
    comptime if DIST == CONT_NCT:
        return _nct_ask[GIVEN](x, s1, s2, upper, ask, norm)
    else:
        comptime assert DIST == CONT_NCF, "a law without the incomplete beta"
        if ask == D_BETA_FRONT and _no_density[DIST](x, s1, s2):
            return D64_NAN if disnan(x) else D64_NEG_INF
        return _ncf_ask(x, s1, s2, s3, upper, ask)


@always_inline
def cont_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`cont_tail` with the side a word: everywhere but in an Apple kernel, and there for the laws without a one-site form, the
    call of that side (a compile-time side folds to it); else the one site."""
    comptime if is_apple_gpu() and (_one_site(DIST) or _is_gamma_site(DIST)):
        if not dgt(x, cont_lower[DIST](s1, s2)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, cont_upper[DIST](s1, s2)):
            return D64_ZERO if upper else D64_ONE
        comptime if _is_gamma_site(DIST):
            return _gamma_map_side[DIST](x, s1, upper, False)
        else:
            return _own_tail_side[DIST](x, s1, s2, s3, upper)
    else:
        return cont_tail[DIST, True](x, s1, s2, s3) if upper else cont_tail[DIST, False](x, s1, s2, s3)


def cont_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """P(X <= x), or P(X > x) for UPPER, at any x, each formed on its own side."""
    if not dgt(x, cont_lower[DIST](s1, s2)):
        return D64_ONE if UPPER else D64_ZERO
    if not dlt(x, cont_upper[DIST](s1, s2)):
        return D64_ZERO if UPPER else D64_ONE
    comptime SIDE = _hazard_side(DIST)
    comptime if SIDE != 0:
        var e = _hazard_of[DIST](x, s1, s2)
        comptime if UPPER == (SIDE == 1):
            return dexp(dneg(e))
        else:
            return dneg(sd_expm1(dneg(e)))
    elif _normal_map(DIST):
        var z = _base_of[DIST](x, s1, s2)
        return _normal_low(dneg(z) if UPPER else z)
    elif _logistic_map(DIST):
        var z = _base_of[DIST](x, s1, s2)
        return sd_expit(dneg(z) if UPPER else z)
    elif _laplace_map(DIST):
        var z = _base_of[DIST](x, s1, s2)
        var t = dneg(z) if UPPER else z
        if dlt(t, D64_ZERO):
            return dmul(D64_HALF, dexp(t))
        return dsub(D64_ONE, dmul(D64_HALF, dexp(dneg(t))))
    else:
        return _own_tail[DIST, UPPER](x, s1, s2, s3)


def cont_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """log P(X <= x) or log P(X > x): from the map's own logarithm where it has one (so a tail far below the float64 range
    keeps its digits), else the logarithm of the tail up to one half and log1p of the other tail above."""
    if not dgt(x, cont_lower[DIST](s1, s2)):
        return D64_ZERO if UPPER else D64_NEG_INF
    if not dlt(x, cont_upper[DIST](s1, s2)):
        return D64_NEG_INF if UPPER else D64_ZERO
    var r: D64
    comptime SIDE = _hazard_side(DIST)
    comptime if SIDE != 0:
        var e = _hazard_of[DIST](x, s1, s2)
        comptime if UPPER == (SIDE == 1):
            r = dneg(e)
        else:
            r = sd_log1mexp(e) if dgt(e, _E_300) else _hazard_log_of[DIST](x, e, s1, s2)
    elif _gamma_map(DIST) and DIST != CONT_HALFNORM:
        r = _gamma_map_log_tail[DIST, UPPER](x, s1)
    elif _normal_map(DIST):
        var z = _base_of[DIST](x, s1, s2)
        r = d_log_ndtr(dneg(z) if UPPER else z)
    elif _logistic_map(DIST):
        var z = _base_of[DIST](x, s1, s2)
        r = sd_log_expit(dneg(z) if UPPER else z)
    elif _laplace_map(DIST):
        var z = _base_of[DIST](x, s1, s2)
        var t = dneg(z) if UPPER else z
        r = dsub(t, _LN2) if dlt(t, D64_ZERO) else sd_log1p(dneg(dmul(D64_HALF, dexp(dneg(t)))))
    elif DIST == CONT_TRUNCNORM:
        r = _truncnorm_log_tail[UPPER](x, s1, s2)
    elif DIST == CONT_INVGAUSS:
        r = _invgauss_log_tail[UPPER](x, s1)
    elif DIST == CONT_SKEWNORM:
        r = _skewnorm_log_tail[UPPER](x, s1)
    elif DIST == CONT_HALFNORM and UPPER:
        r = normal_outside_log(x)
    elif is_apple_gpu() and _noncentral(DIST):
        r = _noncentral_log_side[DIST](x, s1, s2, s3, UPPER)
    elif DIST == CONT_VONMISES:
        # (audit w961a: every column's, which formed I_0 again for the other tail and for the far logarithm: the same words)
        r = vm_log_side(x, s1, vm_whole(s1), UPPER, False)
    else:
        var own = _own_tail[DIST, UPPER](x, s1, s2, s3)
        if dgt(own, D64_HALF):
            var other = _own_tail[DIST, not UPPER](x, s1, s2, s3)
            comptime if DIST == CONT_NCT or DIST == CONT_NCX2 or DIST == CONT_NCF:
                # the other tail below 1e-300, where its sum has left the float64 range: from its own logarithm, into the
                # denormals (lane w866: 0 for -6.9e-310)
                if dlt(other, _E_300):
                    other = dexp(_noncentral_far_log[DIST](x, s1, s2, s3, not UPPER))
            r = sd_log1p(dneg(other))
        else:
            r = dlog(own)
            comptime if DIST == CONT_NCT or DIST == CONT_NCX2 or DIST == CONT_NCF:
                if dlt(own, _E_300):
                    r = _noncentral_far_log[DIST](x, s1, s2, s3, UPPER)
    return dadd(r, D64_ZERO)  # (-0 as +0)


@always_inline
def _noncentral_log_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`cont_log_tail` inside the support of nct, ncx2 or ncf in an Apple kernel (the module note, ONE SITE): the tail asked for, and
    where it is above 1/2 the other one, are two turns at one site, and the logarithm below 1e-300 is of the one read last (for
    nct and ncf a third turn at that site: `cont_beta_ask`)."""
    var side = upper
    var other = False
    var v = D64_ZERO
    comptime if cont_has_asks(DIST):
        var ask = D_BETA_VALUE
        for _ in range(3):  # small-loop(two tails of one value, and the last one's far logarithm)
            v = cont_beta_ask[DIST](x, s1, s2, s3, side, ask)
            if ask == D_BETA_FAR:
                break
            if not other and dgt(v, D64_HALF):
                other = True
                side = not upper
                continue
            if not dlt(v, _E_300):
                break
            ask = D_BETA_FAR
        if ask == D_BETA_FAR:
            return sd_log1p(dneg(dexp(v))) if other else v
        return sd_log1p(dneg(v)) if other else dlog(v)
    else:
        for _ in range(2):  # small-loop(two tails of one value)
            v = _own_tail_side[DIST](x, s1, s2, s3, side)
            if other or not dgt(v, D64_HALF):
                break
            other = True
            side = not upper
        return _log_of_tail[DIST](v, other, x, s1, s2, s3, side)


@always_inline
def _log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
    """The logarithm asked for from the tail v of `side` that was read last: that tail's own, or for `other` log1p of less it, a
    tail below 1e-300 from its own logarithm (`cont_log_tail`'s last branch)."""
    var rest = v
    if dlt(v, _E_300):
        var far = _noncentral_far_log[DIST](x, s1, s2, s3, side)
        if not other:
            return far
        rest = dexp(far)
    return sd_log1p(dneg(rest)) if other else dlog(rest)


@always_inline
def cont_log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`cont_log_tail` with the side a word, as `cont_tail_side`."""
    comptime if is_apple_gpu() and (_one_site(DIST) or _is_gamma_site(DIST)):
        if not dgt(x, cont_lower[DIST](s1, s2)):
            return D64_ZERO if upper else D64_NEG_INF
        if not dlt(x, cont_upper[DIST](s1, s2)):
            return D64_NEG_INF if upper else D64_ZERO
        var r: D64
        comptime if _is_gamma_site(DIST):
            r = _gamma_map_side[DIST](x, s1, upper, True)
        elif DIST == CONT_SKEWNORM:
            r = _skewnorm_log_side(x, s1, upper)
        else:
            r = _noncentral_log_side[DIST](x, s1, s2, s3, upper)
        return dadd(r, D64_ZERO)  # (-0 as +0)
    else:
        return cont_log_tail[DIST, True](x, s1, s2, s3) if upper else cont_log_tail[DIST, False](x, s1, s2, s3)


# ================================================================ the density


@always_inline
def _power_end(p: D64, at_one: D64) -> D64:
    """The log density at a finite end where it goes as distance^p: +inf for p < 0, `at_one` at 0, -inf above."""
    if deq(p, D64_ZERO):
        return at_one
    return D64_INF if dlt(p, D64_ZERO) else D64_NEG_INF


@always_inline
def cont_log_shape[DIST: Int](s1: D64, s2: D64) -> D64:
    """What the shape parameters alone put into the log density (a logarithm of one, vonmises' normalizer with its Bessel
    function, truncnorm's mass, nct's integral), 0 for a law that has no such word: a caller with many x of one law forms
    it once (`cont_logpdf_at`; audit w760)."""
    comptime if (DIST == CONT_WEIBULL_MIN or DIST == CONT_WEIBULL_MAX or DIST == CONT_PARETO or DIST == CONT_POWERLAW
                 or DIST == CONT_EXPONPOW or DIST == CONT_GOMPERTZ or DIST == CONT_LOGNORM or DIST == CONT_FISK):
        return dlog(s1)
    elif DIST == CONT_EXPONWEIB:
        return dadd(dlog(s1), dlog(s2))
    elif DIST == CONT_JOHNSONSU or DIST == CONT_JOHNSONSB:
        return dlog(s2)
    elif DIST == CONT_LOGLAPLACE:
        return dsub(dlog(s1), _LN2)
    elif DIST == CONT_TRUNCNORM:
        return _mass_over_density(s1, s2)
    elif DIST == CONT_VONMISES:
        return dlog(dmul(D64_TWO, vm_whole(s1)))
    elif DIST == CONT_NCT:
        # (the normal law about nc and Student's, which `_nct_logpdf` answers without it)
        return D64_ZERO if deq(s1, D64_INF) or deq(s2, D64_ZERO) else chi_log_norm(dmul(D64_HALF, dadd(s1, D64_ONE)))
    else:
        return D64_ZERO


@always_inline
def _no_density[DIST: Int](x: D64, s1: D64, s2: D64) -> Bool:
    """x is outside the support, infinite or NaN."""
    return (dlt(x, cont_lower[DIST](s1, s2)) or dgt(x, cont_upper[DIST](s1, s2)) or disnan(x)
            or deq(dabs(x), D64_INF))


@always_inline
def cont_logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
    """`cont_logpdf` with `cont_log_shape` of the parameters given."""
    if _no_density[DIST](x, s1, s2):
        return D64_NAN if disnan(x) else D64_NEG_INF
    return _logpdf_inside[DIST](x, s1, s2, s3, shape)


@always_inline
def cont_logpdf[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The log density of the standardized law; -inf outside the support and at an infinite x."""
    if _no_density[DIST](x, s1, s2):
        return D64_NAN if disnan(x) else D64_NEG_INF
    return _logpdf_inside[DIST](x, s1, s2, s3, cont_log_shape[DIST](s1, s2))


def _logpdf_inside[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
    """The log density at a finite x of the closed support, `shape` its `cont_log_shape`."""
    comptime if DIST == CONT_EXPON:
        return dneg(x)
    elif DIST == CONT_UNIFORM:
        return D64_ZERO
    elif DIST == CONT_WEIBULL_MIN or DIST == CONT_WEIBULL_MAX:
        var ax = x if DIST == CONT_WEIBULL_MIN else dneg(x)
        if not dgt(ax, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), D64_ZERO)
        var lx = dlog(ax)
        return dsub(dadd(shape, dmul(dsub(s1, D64_ONE), lx)), dexp(dmul(s1, lx)))
    elif DIST == CONT_CAUCHY:
        return dneg(dadd(_LOG_PI, _log1p_square(x)))
    elif DIST == CONT_HALFCAUCHY:
        return dsub(_LOG_2_OVER_PI, _log1p_square(x))
    elif DIST == CONT_GUMBEL_R:
        return dneg(dadd(x, dexp(dneg(x))))
    elif DIST == CONT_GUMBEL_L:
        return dsub(x, dexp(x))
    elif DIST == CONT_GENEXTREME:
        if not deq(s1, D64_ZERO) and not dlt(dmul(s1, x), D64_ONE):
            # the finite end: the density goes as E^(1 - c), E = 0 there for c > 0 and +inf for c < 0
            return D64_NEG_INF if dlt(s1, D64_ZERO) else _power_end(dsub(D64_ONE, s1), D64_ZERO)
        var w = _gev_log(x, s1)
        return dsub(dmul(w, dsub(D64_ONE, s1)), dexp(w))
    elif DIST == CONT_PARETO:
        return dsub(shape, dmul(dadd(s1, D64_ONE), dlog(x)))
    elif DIST == CONT_GENPARETO:
        if deq(s1, D64_ZERO):
            return dneg(x)
        var p = dmul(s1, x)
        if deq(p, D64_INF):  # (`_log1p_product`'s range)
            return dneg(ddiv(dmul(dadd(s1, D64_ONE), dadd(dlog(s1), dlog(x))), s1))
        # (at the finite end of c < 0 the rounded product may pass -1 by one place)
        return dneg(ddiv(sd_xlog1py(dadd(s1, D64_ONE), dmax(dneg(D64_ONE), p)), s1))
    elif DIST == CONT_RAYLEIGH:
        return dsub(dlog(x), dmul(D64_HALF, dmul(x, x)))
    elif DIST == CONT_POWERLAW:
        return dadd(shape, sd_xlogy(dsub(s1, D64_ONE), x))
    elif DIST == CONT_EXPONWEIB:
        if deq(x, D64_ZERO):
            return _power_end(dsub(dmul(s1, s2), D64_ONE), D64_ZERO)
        var lx = dlog(x)
        var y = dexp(dmul(s2, lx))
        var head = dadd(shape, dmul(dsub(s2, D64_ONE), lx))
        if deq(s1, D64_ONE):
            return dsub(head, y)
        # log(1 - e^-y) is log y where y itself has left the float64 range
        var lower = sd_log1mexp(y) if dgt(y, _E_300) else dmul(s2, lx)
        return dsub(dadd(head, dmul(dsub(s1, D64_ONE), lower)), y)
    elif DIST == CONT_EXPONPOW:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), D64_ZERO)
        var lx = dlog(x)
        var y = dexp(dmul(s1, lx))
        var e = sd_expm1(y)
        if deq(e, D64_INF):
            return D64_NEG_INF
        return dadd(dadd(shape, dmul(dsub(s1, D64_ONE), lx)), dsub(y, e))
    elif DIST == CONT_GOMPERTZ:
        return dsub(dadd(shape, x), dmul(s1, sd_expm1(x)))
    elif DIST == CONT_LOGNORM:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var lx = dlog(x)
        return dsub(dsub(d_norm_logpdf(ddiv(lx, s1)), shape), lx)
    elif DIST == CONT_JOHNSONSU:
        var z = _base_of[DIST](x, s1, s2)
        return dsub(dadd(shape, d_norm_logpdf(z)), dmul(D64_HALF, _log1p_square(x)))
    elif DIST == CONT_JOHNSONSB:
        if deq(x, D64_ZERO) or deq(x, D64_ONE):
            return D64_NEG_INF
        var z = _base_of[DIST](x, s1, s2)
        return dsub(dsub(dadd(shape, d_norm_logpdf(z)), dlog(x)), sd_log1p(dneg(x)))
    elif DIST == CONT_LOGISTIC or DIST == CONT_FISK:
        if DIST == CONT_FISK and deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), D64_ZERO)
        var y = dneg(dabs(_base_of[DIST](x, s1, s2)))
        var r = dsub(y, dmul(D64_TWO, sd_log1p(dexp(y))))
        return dadd(r, dsub(shape, dlog(x))) if DIST == CONT_FISK else r
    elif DIST == CONT_LAPLACE:
        return dneg(dadd(dabs(x), _LN2))
    elif DIST == CONT_LOGLAPLACE:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        var lx = dlog(x)
        return dsub(dsub(shape, lx), dmul(s1, dabs(lx)))
    elif DIST == CONT_TRIANG:
        if dlt(x, s1):
            return dlog(ddiv(dmul(D64_TWO, x), s1))
        if deq(x, s1):
            return _LN2
        return dlog(ddiv(dmul(D64_TWO, dsub(D64_ONE, x)), dsub(D64_ONE, s1)))
    elif DIST == CONT_HALFNORM:
        return dadd(_LN2, d_norm_logpdf(x))
    elif DIST == CONT_CHI or DIST == CONT_MAXWELL:
        # y = x^2 / 2 of the gamma law: density front(a, y) 2 / x
        var a = _gamma_shape[DIST](s1)
        if deq(x, D64_ZERO):
            return _power_end(dsub(a, D64_HALF), dsub(_LN2, _LOG_SQRT_2PI))
        var y = dmul(D64_HALF, dmul(x, x))
        if deq(y, D64_INF):
            return D64_NEG_INF
        if deq(y, D64_ZERO):  # x^2 leaves the float64 range: the power alone
            var lead = dmul(dsub(dmul(D64_TWO, a), D64_ONE), dlog(x))
            return dadd(dsub(lead, sd_gammaln(a)), dmul(dsub(D64_ONE, a), _LN2))
        return dsub(dadd(_LN2, _d_gamma_log_front(a, y)), dlog(x))
    elif DIST == CONT_LOGGAMMA:
        # the density of log y is front(c, y)
        if dgt(x, _SEVEN_HUNDRED):  # past 709.78 e^x is +inf and the logarithm -inf, as SciPy's
            return dsub(dsub(dmul(s1, x), dexp(x)), sd_gammaln(s1))
        if dlt(x, dneg(_SEVEN_HUNDRED)):
            return dsub(dmul(s1, x), sd_gammaln(s1))
        return _d_gamma_log_front(s1, dexp(x))
    elif DIST == CONT_INVGAMMA:
        # y = 1 / x: density front(a, y) / x
        var y = ddiv(D64_ONE, x)
        if deq(y, D64_INF):
            return D64_NEG_INF
        return dsub(_d_gamma_log_front(s1, y), dlog(x))
    elif DIST == CONT_TRUNCNORM:
        var p = _nearest_zero(s1, s2)
        return dneg(dadd(dmul(D64_HALF, dmul(dsub(x, p), dadd(x, p))), shape))
    elif DIST == CONT_INVGAUSS:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var r = ddiv(dsub(x, s1), s1)
        var quad = ddiv(dmul(r, r), dmul(D64_TWO, x))
        return dsub(dneg(dadd(_LOG_SQRT_2PI, dmul(_THREE_HALVES, dlog(x)))), quad)
    elif DIST == CONT_VONMISES:
        var fall = dmul(dmul(D64_TWO, s1), _sin_half_square(x))
        return dsub(dneg(fall), shape)
    elif DIST == CONT_SKEWNORM:
        return dadd(dadd(_LN2, d_norm_logpdf(x)), d_log_ndtr(dmul(s1, x)))
    elif DIST == CONT_NCT:
        return _nct_logpdf(x, s1, s2, shape)
    elif DIST == CONT_NCX2:
        return _ncx2_logpdf(x, s1, s2)
    else:
        return _ncf_logpdf(x, s1, s2, s3)


# ================================================================ the quantiles


def _solved(dist: Int) -> Bool:
    """(compile time) The laws whose quantile solves their own tail."""
    return (dist == CONT_INVGAUSS or dist == CONT_NCT or dist == CONT_NCX2 or dist == CONT_NCF
            or dist == CONT_SKEWNORM)


trait SolvedLaw:
    """A law whose quantile is solved from its own tail (`quantile_solve`), its parameters given at each call and the side as a
    word, a compile-time one but in an Apple kernel (the module note, ONE SITE)."""
    #: (lane w1002) an Apple kernel reads the density at the tail's own site, as a second turn there (`ask`): a law whose density holds
    #: the parts its tail is made of. The other columns call `tail` and `logpdf_at`, the same words
    comptime ASKS: Bool

    @staticmethod
    def ask(x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, density: Bool) -> D64: ...

    @staticmethod
    def tail(x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64: ...

    @staticmethod
    def log_shape(s1: D64, s2: D64, s3: D64) -> D64: ...

    @staticmethod
    def logpdf_at(x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64: ...

    @staticmethod
    def low_quantile(p: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64: ...


@always_inline
def _low_quantile[DIST: Int](p: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`SolvedLaw.low_quantile` of this file's rows (lane w866): x whose lower (or `upper`) tail is p where x is so small that
    the lower tail is its first term's leading power, e^-lam y^h / Gamma(h + 1) for ncx2 (y = x / 2, h = df / 2) and
    e^-lam u^a / (a B(a, b)) for ncf (u = dfn x / (dfn x + dfd)), to 1e-17 of log x; NaN elsewhere and for the other laws. A
    small shape piles the law at 0: x goes as p^(1 / h), its logarithm is the tail's over h, and the tail's sum held 3e-15
    (7e-12 of ncf(0.001, 1000, 1)'s median); below 2.2e-308 the solver read `dexp`'s 0 and answered that boundary."""
    comptime if DIST == CONT_NCX2 or DIST == CONT_NCF:
        var goal = sd_log1p(dneg(p)) if upper else dlog(p)  # the lower tail's logarithm
        comptime if DIST == CONT_NCX2:
            var h = dmul(D64_HALF, s1)
            var lam = dmul(D64_HALF, s2)
            var lead = d_gamma_lead_log(h, dadd(goal, lam))
            var y = dexp(lead)
            # the next terms are below y (lam + h + 1) of the tail, and that over h of log y
            if dgt(dmul(y, dadd(dadd(lam, h), D64_ONE)), dmul(_E_17, h)):
                return D64_NAN
            return dmul(D64_TWO, y)
        else:
            var a = dmul(D64_HALF, s1)
            var b = dmul(D64_HALF, s2)
            var lam = dmul(D64_HALF, s3)
            var lead = d_beta_lead_log(a, b, dadd(goal, lam))
            var u = dexp(lead)
            # the next terms, u (lam (a + b) - a (b - 1)) / (a + 1) of the tail, are below u (lam (a + b) + a b + 1); and x is
            # (dfd / dfn) u (1 + u)
            var after = dadd(dadd(dmul(lam, dadd(a, b)), dmul(a, b)), D64_ONE)
            if dgt(dmul(u, after), dmul(_E_17, dmin(a, D64_ONE))):
                return D64_NAN
            var ratio = ddiv(s2, s1)
            if dlt(lead, _EXP_LEAST):  # (u has left the float64 range where x may not have)
                return dexp(dadd(lead, dlog(ratio)))
            return dmul(ratio, u)
    else:
        return D64_NAN


struct _ContRow[DIST: Int](SolvedLaw):
    """Row DIST of this file as `quantile_solve` reads it."""
    comptime ASKS: Bool = Self.DIST == CONT_NCF

    @staticmethod
    @always_inline
    def ask(x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, density: Bool) -> D64:
        comptime if Self.ASKS:
            if not density:  # (`cont_tail_side`'s ends)
                if not dgt(x, cont_lower[Self.DIST](s1, s2)):
                    return D64_ONE if upper else D64_ZERO
                if not dlt(x, cont_upper[Self.DIST](s1, s2)):
                    return D64_ZERO if upper else D64_ONE
            return cont_beta_ask[Self.DIST](x, s1, s2, s3, upper, D_BETA_FRONT if density else D_BETA_VALUE)
        else:
            return D64_NAN

    @staticmethod
    @always_inline
    def tail(x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return cont_tail_side[Self.DIST](x, s1, s2, s3, upper)

    @staticmethod
    @always_inline
    def log_shape(s1: D64, s2: D64, s3: D64) -> D64:
        return cont_log_shape[Self.DIST](s1, s2)

    @staticmethod
    @always_inline
    def logpdf_at(x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
        return cont_logpdf_at[Self.DIST](x, s1, s2, s3, shape)

    @staticmethod
    @always_inline
    def low_quantile(p: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return _low_quantile[Self.DIST](p, s1, s2, s3, upper)


def _solve[DIST: Int, UPPER: Bool](p: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """x whose lower (or UPPER) tail is p, 0 < p <= 1/2: `quantile_solve` from the law's centre."""
    return _solve_side[DIST](p, s1, s2, s3, UPPER)


@always_inline
def _solve_side[DIST: Int](p: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`_solve` with the side a word."""
    comptime LOG = DIST == CONT_INVGAUSS or DIST == CONT_NCX2 or DIST == CONT_NCF
    var w: D64
    var step = D64_ONE
    comptime if DIST == CONT_INVGAUSS:
        w = dlog(s1)
    elif DIST == CONT_NCX2:
        w = dlog(dadd(s1, s2))
    elif DIST == CONT_NCF:
        w = dlog(ddiv(dadd(s1, s3), s1))
    elif DIST == CONT_NCT:
        w = s2
        step = dadd(D64_ONE, dabs(s2))
    else:
        w = D64_ZERO
    return quantile_solve[_ContRow[DIST], LOG](p, w, step, s1, s2, s3, upper)


@always_inline
def quantile_solve[Law: SolvedLaw, LOG: Bool](p: D64, centre: D64, first: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """x whose lower (or `upper`) tail is p, 0 < p <= 1/2, the one iteration of every solved quantile: over w = log x for the
    laws on x > 0 (LOG), w = x for the others. The bracket grows from `centre` by doubling steps, the first `first`; then
    Newton steps on log(tail), which are bisections where they leave the bracket; the step from where the tail is within 1e-9
    of p is the last (the next one would be its square) and is taken on x itself. (Lane w831: the end was a step below 1e-9 of
    w itself, which is a hundredth of a narrow law's width: rel_breitwigner(1e6)'s quantiles stood a millionth of the peak's
    width off.) The steps are `_bracket_step`, `_bracket_low` and `_newton_step`: two loops everywhere but in an Apple kernel,
    where they are turns of one loop over the law's one tail (the module note, ONE SITE): the same tails in the same order."""
    var w = centre
    var step = first
    var lo = D64_NEG_INF
    var hi = D64_INF
    var answer = D64_NAN
    comptime if is_apple_gpu():
        var goal = dlog(p)
        var shape = D64_ZERO
        var bracketing = True
        var left = _DOUBLINGS
        while left > 0:  # small-loop(the bracket's doublings, then the Newton steps of one scalar)
            left -= 1
            var x = dexp(w) if LOG else w
            var r = D64_NAN
            var lp = D64_NAN
            comptime if Law.ASKS:
                for leg in range(2):  # small-loop(the tail, and for a Newton step the density at its site)
                    var v = Law.ask(x, s1, s2, s3, upper, leg == 1)
                    if leg == 1:
                        lp = v
                    else:
                        r = v
                        if bracketing or not dgt(r, D64_ZERO) or deq(r, p):  # (`_newton_step` reads no density there)
                            break
            else:
                r = Law.tail(x, s1, s2, s3, upper)
            if bracketing:
                if disnan(r):
                    return D64_NAN
                if not _bracket_step(r, p, upper, w, step, lo, hi) and left > 0:
                    continue
                if _bracket_low[Law, LOG](p, lo, hi, s1, s2, s3, upper, answer):
                    return answer
                shape = Law.log_shape(s1, s2, s3)
                w = dmul(D64_HALF, dadd(lo, hi))
                bracketing = False
                left = _STEPS
                continue
            var state = _newton_step[Law, LOG](x, r, p, goal, shape, s1, s2, s3, upper, lp, w, lo, hi, answer)
            if state == _SOLVE_ANSWER:
                return answer
            if state == _SOLVE_END:
                break
    else:
        for _ in range(_DOUBLINGS):  # small-loop(the bracket's doublings)
            var r = Law.tail(dexp(w) if LOG else w, s1, s2, s3, upper)
            if disnan(r):
                return D64_NAN
            if _bracket_step(r, p, upper, w, step, lo, hi):
                break
        if _bracket_low[Law, LOG](p, lo, hi, s1, s2, s3, upper, answer):
            return answer
        var goal = dlog(p)
        var shape = Law.log_shape(s1, s2, s3)
        w = dmul(D64_HALF, dadd(lo, hi))
        for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
            var x = dexp(w) if LOG else w
            var r = Law.tail(x, s1, s2, s3, upper)
            var state = _newton_step[Law, LOG](x, r, p, goal, shape, s1, s2, s3, upper, D64_NAN, w, lo, hi, answer)
            if state == _SOLVE_ANSWER:
                return answer
            if state == _SOLVE_END:
                break
    return dexp(w) if LOG else w


#: what `_newton_step` leaves its caller: another step, the answer, or a bracket with no word left inside it
comptime _SOLVE_ON = 0
comptime _SOLVE_ANSWER = 1
comptime _SOLVE_END = 2


@always_inline
def _bracket_step(r: D64, p: D64, upper: Bool, mut w: D64, mut step: D64, mut lo: D64, mut hi: D64) -> Bool:
    """One doubling of `quantile_solve`'s bracket from the tail r at w: True where both ends are held, else w moved on."""
    if (dgt(r, p) if upper else dlt(r, p)):
        lo = w
        if not deq(hi, D64_INF):
            return True
        w = dadd(w, step)
    else:
        hi = w
        if not deq(lo, D64_NEG_INF):
            return True
        w = dsub(w, step)
    step = dmul(D64_TWO, step)
    return False


@always_inline
def _bracket_low[Law: SolvedLaw, LOG: Bool](p: D64, lo: D64, hi: D64, s1: D64, s2: D64, s3: D64, upper: Bool,
                                             mut answer: D64) -> Bool:
    """Whether the bracket already holds the answer, and then that word."""
    comptime if LOG:
        if dlt(lo, _LOW_FROM):
            # x may be below e^-40: a law piled at 0 has its leading power there (lane w866, `_low_quantile`, which answers
            # NaN where x is not that small: one compare per call)
            var closed = Law.low_quantile(p, s1, s2, s3, upper)
            if not disnan(closed):
                answer = closed
                return True
            if deq(dexp(hi), D64_ZERO):
                answer = D64_ZERO  # below the float64 range
                return True
    return False


@always_inline
def _newton_step[Law: SolvedLaw, LOG: Bool](x: D64, r: D64, p: D64, goal: D64, shape: D64, s1: D64, s2: D64, s3: D64,
                                             upper: Bool, read_lp: D64, mut w: D64, mut lo: D64, mut hi: D64,
                                             mut answer: D64) -> Int:
    """One Newton step of `quantile_solve` from the tail r at x (its w): _SOLVE_ON with w moved, _SOLVE_ANSWER with `answer`, or
    _SOLVE_END, w then the last word of the bracket. `read_lp`: the log density at x where an Apple kernel has read it at the tail's
    site (`SolvedLaw.ASKS`); not read otherwise."""
    if deq(r, p):
        answer = x
        return _SOLVE_ANSWER
    if (dgt(r, p) if upper else dlt(r, p)):
        lo = w
    else:
        hi = w
    var next_ = D64_NAN
    if dgt(r, D64_ZERO):
        # the tail over its slope in w, from their logarithms: a density that has left the float64 range where its tail has
        # not (a tail x^-3 past 1e77) is no slope of 0 (lanes w866 and w868, one repair: the last step divided by it and the
        # quantile was +-inf, rel_breitwigner's at 1e-300 and invgauss(1e6)'s, and with it every mean over the quantiles)
        var level = dlog(r)
        var lp = read_lp
        comptime if not (is_apple_gpu() and Law.ASKS):
            lp = Law.logpdf_at(x, s1, s2, s3, shape)
        var gain = dexp(dsub(level, dadd(lp, w) if LOG else lp))
        var off = dsub(level, goal)
        if not dgt(dabs(off), _E_9):
            # the last step, from the tails' own difference (their logarithms hold 1e-16 of 690, which is 1e-13 of the
            # tail) and for LOG on x itself (w holds x to 1e-16 of |w|): lane w866, a quantile at 1e-300 stood 3e-13 off
            var last = dmul(ddiv(dsub(r, p), p), gain)
            comptime if LOG:
                last = dmul(x, last)
            if not _finite(last):
                answer = x
                return _SOLVE_ANSWER
            answer = dadd(x, last) if upper else dsub(x, last)
            return _SOLVE_ANSWER
        var move = dmul(off, gain)
        next_ = dadd(w, move) if upper else dsub(w, move)
    if not (dgt(next_, lo) and dlt(next_, hi)):
        w = dmul(D64_HALF, dadd(lo, hi))
        return _SOLVE_ON if dgt(w, lo) and dlt(w, hi) else _SOLVE_END
    w = next_
    return _SOLVE_ON


def _vonmises_solve(p: D64, kappa: D64) -> D64:
    """x in [0, pi] with P(X > x) = p, 0 < p <= 1/2: `_solve`'s iteration in the bracket [0, pi], the whole integral formed
    once."""
    var whole = vm_whole(kappa)
    var goal = dlog(p)
    var lo = D64_ZERO
    var hi = _PI
    var x = dmin(dmul(D64_HALF, _PI), ddiv(D64_ONE, dsqrt(dadd(kappa, _E_300))))  # the law's width
    var width = x
    for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var r = _vm_upper(x, kappa, whole)
        if deq(r, p):
            return x
        if dgt(r, p):
            lo = x
        else:
            hi = x
        var next_ = D64_NAN
        if dgt(r, D64_ZERO):
            var slope = ddiv(dexp(dneg(dmul(dmul(D64_TWO, kappa), _sin_half_square(x)))), dmul(D64_TWO, whole))
            next_ = dadd(x, ddiv(dmul(dsub(dlog(r), goal), r), slope))
        if not (dgt(next_, lo) and dlt(next_, hi)):
            x = dmul(D64_HALF, dadd(lo, hi))
            if not (dgt(x, lo) and dlt(x, hi)):
                break
            continue
        var d = dabs(dsub(next_, x))
        x = next_
        # a step below 1e-9 of the law's width and of the distance to pi (beside pi the tail is that distance times the
        # density: a step near its size is not the last), or of x's own last places
        if dle(d, dmax(dmul(_E_15, x), dmul(_E_9, dmin(width, dsub(_PI, x))))):
            break
    return x


def cont_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """x whose lower tail (or, for UPPER, whose upper tail) is q, 0 < q < 1: the complement 1 - q is formed only where it is
    exact (q >= 1/2) or through log1p."""
    comptime SIDE = _hazard_side(DIST)
    comptime if SIDE != 0:
        var e = dneg(dlog(q)) if UPPER == (SIDE == 1) else dneg(sd_log1p(dneg(q)))
        return hazard_inverse[DIST](dlog(e), e, s1, s2)
    elif _normal_map(DIST):
        var z = sd_ndtri(q)
        return base_inverse[DIST](dneg(z) if UPPER else z, s1, s2)
    elif _logistic_map(DIST):
        var z = sd_logit(q)
        return base_inverse[DIST](dneg(z) if UPPER else z, s1, s2)
    elif _laplace_map(DIST):
        var z = (dlog(dmul(D64_TWO, q)) if dlt(q, D64_HALF)
                 else dneg(dlog(dmul(D64_TWO, dsub(D64_ONE, q)))))
        return base_inverse[DIST](dneg(z) if UPPER else z, s1, s2)
    elif DIST == CONT_UNIFORM:
        return dsub(D64_ONE, q) if UPPER else q
    elif DIST == CONT_CAUCHY:
        # BITS CHANGE (lane w953 round 3, every column and the host together), here and for halfcauchy below: the quantile
        # from the tangent itself, tan(pi (q - 1/2)) = -cos(pi q) / sin(pi q) below 1/2 and its mirror from there on (1 - q is
        # exact there; at 1/2 it is +0, not the negative of cos(pi / 2) = 0). ERROR, by its roundings: sin and cos each below
        # 3.5e-16 (`dsinpi` / `dcospi`: exact reduction, so cos keeps its digits beside q = 1/2; Taylor polynomials to x^17 and
        # x^18), the quotient 1.1e-16: below 8e-16 of the true value everywhere. Until now `d_stdtrit(1, q)` and
        # `d_fdtri(1, 1, q)`: a solved inverse of the incomplete beta, tens of incomplete betas a value and in an Apple kernel
        # more than a million instructions inlined.
        if dlt(q, _E_8):
            var far = dneg(ddiv(D64_ONE, dmul(_PI, q)))
            return dneg(far) if UPPER else far
        var low = dlt(q, D64_HALF)
        var at = q if low else dsub(D64_ONE, q)
        var t = ddiv(dcospi(at), dsinpi(at))
        if low:
            t = dneg(t)
        return dneg(t) if UPPER else t
    elif DIST == CONT_HALFCAUCHY:
        # (2 / pi) atan(x) = q: x = tan(pi q / 2); for the upper tail x = cot(pi q / 2)
        comptime if UPPER:
            if dlt(q, _E_8):
                return ddiv(D64_TWO, dmul(_PI, q))
            return ddiv(dcospi(dmul(D64_HALF, q)), dsinpi(dmul(D64_HALF, q)))
        else:
            if dlt(q, _E_8):
                return dmul(D64_HALF, dmul(_PI, q))
            return ddiv(dsinpi(dmul(D64_HALF, q)), dcospi(dmul(D64_HALF, q)))
    elif DIST == CONT_TRIANG:
        var c1 = dsub(D64_ONE, s1)
        var other = dsub(D64_ONE, q)
        var below = other if UPPER else q  # the lower tail, and the upper
        var above = q if UPPER else other
        if (dgt(above, c1) if UPPER else dlt(below, s1)):
            return dsqrt(dmul(s1, below))
        # 1 - sqrt(1 - t), t = 1 - (1 - c) above = c + (1 - c) below, without the difference (lane w868)
        var t = dadd(s1, dmul(c1, below))
        return ddiv(t, dadd(D64_ONE, dsqrt(dmul(c1, above))))
    elif DIST == CONT_HALFNORM:
        # on the smaller of the two tails, 1 - q exact above 1/2 (lane w867: the lower tail at 1 - 1e-9 kept nine digits)
        var other = dgt(q, D64_HALF)
        var p = dsub(D64_ONE, q) if other else q
        if other != UPPER:  # p is the upper tail
            return dneg(sd_ndtri(dmul(D64_HALF, p)))
        if dlt(p, _E_9):  # sqrt(2 / pi) x (1 - x^2 / 6) = p
            return dmul(p, _SQRT_HALF_PI)
        return dsqrt(dmul(D64_TWO, d_gammaincinv(D64_HALF, p)))
    elif DIST == CONT_CHI or DIST == CONT_MAXWELL:
        var a = _gamma_shape[DIST](s1)
        var g = d_gammainccinv(a, q) if UPPER else d_gammaincinv(a, q)
        if dlt(g, _E_300):  # sqrt(2 g) is back in the float64 range
            return dexp(dmul(D64_HALF, dadd(gamma_low_quantile[UPPER](a, q), _LN2)))
        return dsqrt(dmul(D64_TWO, g))
    elif DIST == CONT_LOGGAMMA:
        var g = d_gammainccinv(s1, q) if UPPER else d_gammaincinv(s1, q)
        if dlt(g, _E_300):
            return gamma_low_quantile[UPPER](s1, q)
        return dlog(g)
    elif DIST == CONT_INVGAMMA:
        return ddiv(D64_ONE, d_gammaincinv(s1, q) if UPPER else d_gammainccinv(s1, q))
    elif DIST == CONT_TRUNCNORM:
        var lq = dlog(q)
        var rest = sd_log1p(dneg(q))
        if UPPER:
            return dneg(_truncnorm_ppf(lq, rest, dneg(s2), dneg(s1)))
        return _truncnorm_ppf(lq, rest, s1, s2)
    elif DIST == CONT_VONMISES:
        if deq(q, D64_HALF):
            return D64_ZERO
        var low = dle(q, D64_HALF)
        var x = _vonmises_solve(q if low else dsub(D64_ONE, q), s1)
        return x if low == UPPER else dneg(x)
    else:
        var x: D64
        comptime if is_apple_gpu():
            # (the two halves at one site: the module note, ONE SITE)
            var asked = dle(q, D64_HALF)
            x = _solve_side[DIST](q if asked else dsub(D64_ONE, q), s1, s2, s3, asked == UPPER)
        else:
            if dle(q, D64_HALF):
                x = _solve[DIST, UPPER](q, s1, s2, s3)
            else:
                x = _solve[DIST, not UPPER](dsub(D64_ONE, q), s1, s2, s3)
        comptime if DIST == CONT_SKEWNORM:
            # BESIDE 0 the quantile of a law beside the normal one is taken once more from the distribution function less its
            # value at 0 (`_skew_centre_step`, lane w871): two compares a value, the step only there. |a| <= 1 keeps F(0) between
            # 1/4 and 3/4 and q between 0.20 and 0.80, where q - 1/2 is exact (or, below 1/4, within 3e-17) and nothing of a
            # small tail is given up; past it the tail's own logarithm is the better form. 1/8: the rule's bound. THE TWO FORMS AT
            # |x| = 1/8, for every a in [-1, 1]: the tail holds 5e-16, the density 2 phi(1/8) Phi(a x) is least where a x = -1/8,
            # 0.3565, so the solve is within 1.4e-15 of x; the step within 3e-16 (its two terms' and atan's roundings over that
            # density). Together 2e-15, 1.4e-14 of x, a seventieth of the 1e-12 the accuracy rows hold a quantile to on either
            # side (identity.w871.skewnorm-step-eighth, a = 1, 0 and -1); in a the forms change at |a| = 1 with the same bound.
            if dle(dabs(s1), D64_ONE) and dlt(dabs(x), _EIGHTH):
                var lift = ddiv(datan_pos(dabs(s1)), _PI)
                var centre = dsub(D64_HALF, q) if UPPER else dsub(q, D64_HALF)
                x = _skew_centre_step(x, dadd(centre, dneg(lift) if dlt(s1, D64_ZERO) else lift), s1)
        return x
