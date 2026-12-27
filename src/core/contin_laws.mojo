# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""EVERY FURTHER CONTINUOUS LAW BY ONE ROW NUMBER (lane w803, 2026-12-23): rows 0 .. CONT_COUNT - 1 are core/contin_d64.mojo's,
rows LAW_ALPHA .. LAW_WRAPCAUCHY the 56 laws of scipy.stats written here over the same binary64 words. The `law_*` functions
(domain, support, tails, density, quantile) are what the tail table, the summaries, the tests and the fits call; for a row of
core/contin_d64.mojo each is that file's function, chosen at compile time.

THE LAWS ARE MAPS of a law whose tails the library has, one row in the map and one in its inverse:
  the hazard E   upper tail e^-E (`_side` 1): burr12 d log(1 + x^c), lomax c log(1 + x), halflogistic log((1 + e^x) / 2),
                 genhalflogistic the same at -log(1 - c x) / c, powernorm -c log Phi(-x), powerlognorm the same at log(x) / s,
                 genexpon (a + b) x + b expm1(-c x) / c;
                 lower tail e^-E (-1): burr d log(1 + x^-c), mielke burr's at c = s, d = k / s, genlogistic c log(1 + e^-x),
                 invweibull x^-c, kappa3 log(1 + a x^-a) / a, kappa4 -log(1 - h t) / h, t = (1 - k x)^(1 / k)
  a hazard cut   truncexpon, truncpareto, truncweibull_min: e runs over [0, T] and the tails are expm1(-e) / expm1(-T) and
  to [0, T]      e^-e expm1(-(T - e)) / expm1(-T), T - e formed from the upper end
  uniform        loguniform log(x / a) / log(b / a), bradford log(1 + c x) / log(1 + c)
  normal         fatiguelife 2 sinh(log(x) / 2) / c, levy and levy_l 1 / sqrt x, moyal e^(-x / 2) (both tails of |Z|)
  gamma          erlang x, gengamma x^c, nakagami nu x^2, halfgennorm x^beta, pearson3 4 / skew^2 + 2 x / skew, argus
                 chi^2 (1 - x^2) / 2 of the gamma law cut at chi^2 / 2; dgamma, gennorm (|x|^beta) and dweibull two-sided
  beta           arcsine (closed by the sine), semicircular and rdist 1 - x^2 (half the tail at c / 2, 1 / 2), betaprime
                 x / (1 + x), jf_skew_t betaprime's at e^(2 asinh(x / sqrt(a + b)))
  one of the     gibrat (lognorm at s = 1), wald (invgauss at mu = 1), vonmises_line (vonmises on [-pi, pi]), recipinvgauss
  first 36       (invgauss at 1 / x), rice (ncx2 at x^2, two degrees of freedom)
  their own      alpha (a normal law cut at a, of a - 1 / x), anglit, cosine, crystalball, exponnorm, foldcauchy, foldnorm,
                 hypsecant, kstwobign, laplace_asymmetric, rel_breitwigner, skewcauchy, trapezoid, tukeylambda, wrapcauchy
Each tail is formed on its own side, so a small one keeps its digits (exponnorm's lower tail, a difference in every closed
form, as an integral of a positive function where the difference would lose digits). A quantile is the map's inverse; exponnorm, foldnorm, kstwobign and rel_breitwigner solve their own
tail (`_law_solve`), cosine, genexpon and tukeylambda one equation by a monotone Newton iteration.

THE METHODS follow scipy.stats.rv_continuous 1.18. Where SciPy's formula and the mathematics part, the mathematics is
answered (each at its row): an infinite density at an end of the support is +inf.

No state, no allocation, no launch: bodies that inline into the host loop and every kernel.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.atan_d64 import datan_pos
from core.contin_d64 import (
    CONT_COUNT, CONT_INVGAUSS, CONT_LOGNORM, CONT_NCF, CONT_NCX2, CONT_VONMISES, _asinh, _cauchy_low, _finite, _gev_log, _log_of_tail,
    cont_beta_ask, cont_has_beta,
    _is_narrow, _log1p_square, _log_narrow_mass, _log_normal_mass, _ndtri_log, _positive, _power_end,
    _sin_half_square, _sinh,
    cont_log_shape, cont_log_tail, cont_log_tail_side, cont_logpdf_at, cont_lower, cont_ok, cont_quantile, cont_tail, cont_tail_side,
    cont_upper,
    gamma_low_log_tail, gamma_low_quantile, gamma_low_tail, normal_outside_log, quantile_solve, SolvedLaw, vm_far_log,
)
from core.contin_d64 import CONT_TRUNCNORM, _mass_over_density, truncnorm_log_side, vm_ask, vm_log_side, vm_whole  # lane w953 round 5
from core.contin_laws_integral import (
    LT_STUDENT_CDF, LT_STUDENT_PDF, LT_STUDENT_SF, LineTeam, LoneWorker, gauss_log_lower, gauss_log_two_one, gauss_mirror, gig_log_shape, gig_log_upper,
    gig_logpdf, irwin_low, irwin_pdf, ksone_pdf, ksone_tail, kstwo_far_log, kstwo_logpdf, kstwo_tail, landau_logpdf, landau_tail,
    mix_log_norm, mix_log_shape, mix_log_upper, mix_logpdf, pareto_lognorm_log_density, pareto_lognorm_log_tail,
    pareto_lognorm_logpdf, range_log, stable_logpdf, stable_tail, stable_zeta,
)
from core.contin_laws_integral import kstwo_ask, stable_far_log_tail  # lane w866
from core.d64_math import dcospi, dsinpi, dtanpi
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dfloor, dlog,
    dsqrt, dneg, dabs, deq, dgt, dge, dlt, dle, disnan, dfrom_int, dmax, dmin, dfma,
)
from core.special_bessel_d64 import sx_i0_scaled
from core.special_d64 import sd_erf, sd_expit, sd_expm1, sd_gammaln, sd_gammaln_pub, sd_log1mexp, sd_log1p, sd_logaddexp, sd_logit, sd_ndtr, sd_ndtri, sd_softplus
from core.special_dist_d64 import gl16_at, sx_kolmogorov
from core.tails_d64 import (
    D_BETA_FAR, D_BETA_VALUE, d_beta_ask, d_beta_half_ask,
    _d_gamma_log_front, _d_log1pmx, _d_stirling_tail, d_beta_log_front, d_beta_low_log, d_beta_odds_inv, d_betainc, d_betaincc,
    d_betaincinv, d_gamma_inv_of, d_gamma_side, d_gamma_side_or_log, d_gamma_temme_arm, d_gamma_temme_at, d_gammainc, d_gammaincc, d_gammaincinv, d_gammainccinv, d_log_beta_lower,
    d_log_gamma_ratio, d_log_gamma_tail, d_log_gamma_tail_of, d_log_gamma_temme_at, d_log_ndtr, d_mills_series, d_norm_logpdf, d_normal_past_30, d_normal_sf2,
)

#: the rows after core/contin_d64.mojo's (scipy.stats' name, its shape parameters in SciPy's order)
comptime LAW_ALPHA = CONT_COUNT          # a
comptime LAW_ANGLIT = CONT_COUNT + 1
comptime LAW_ARCSINE = CONT_COUNT + 2
comptime LAW_ARGUS = CONT_COUNT + 3      # chi
comptime LAW_BETAPRIME = CONT_COUNT + 4  # a, b
comptime LAW_BRADFORD = CONT_COUNT + 5   # c
comptime LAW_BURR = CONT_COUNT + 6       # c, d
comptime LAW_BURR12 = CONT_COUNT + 7     # c, d
comptime LAW_COSINE = CONT_COUNT + 8
comptime LAW_CRYSTALBALL = CONT_COUNT + 9        # beta, m
comptime LAW_DGAMMA = CONT_COUNT + 10    # a
comptime LAW_DWEIBULL = CONT_COUNT + 11  # c
comptime LAW_ERLANG = CONT_COUNT + 12    # a
comptime LAW_EXPONNORM = CONT_COUNT + 13         # K
comptime LAW_FATIGUELIFE = CONT_COUNT + 14       # c
comptime LAW_FOLDCAUCHY = CONT_COUNT + 15        # c
comptime LAW_FOLDNORM = CONT_COUNT + 16  # c
comptime LAW_GENEXPON = CONT_COUNT + 17  # a, b, c
comptime LAW_GENGAMMA = CONT_COUNT + 18  # a, c
comptime LAW_GENHALFLOGISTIC = CONT_COUNT + 19   # c
comptime LAW_GENLOGISTIC = CONT_COUNT + 20       # c
comptime LAW_GENNORM = CONT_COUNT + 21   # beta
comptime LAW_GIBRAT = CONT_COUNT + 22
comptime LAW_HALFGENNORM = CONT_COUNT + 23       # beta
comptime LAW_HALFLOGISTIC = CONT_COUNT + 24
comptime LAW_HYPSECANT = CONT_COUNT + 25
comptime LAW_INVWEIBULL = CONT_COUNT + 26        # c
comptime LAW_JF_SKEW_T = CONT_COUNT + 27         # a, b
comptime LAW_KAPPA3 = CONT_COUNT + 28    # a
comptime LAW_KAPPA4 = CONT_COUNT + 29    # h, k
comptime LAW_KSTWOBIGN = CONT_COUNT + 30
comptime LAW_LAPLACE_ASYMMETRIC = CONT_COUNT + 31        # kappa
comptime LAW_LEVY = CONT_COUNT + 32
comptime LAW_LEVY_L = CONT_COUNT + 33
comptime LAW_LOGUNIFORM = CONT_COUNT + 34        # a, b
comptime LAW_LOMAX = CONT_COUNT + 35     # c
comptime LAW_MIELKE = CONT_COUNT + 36    # k, s
comptime LAW_MOYAL = CONT_COUNT + 37
comptime LAW_NAKAGAMI = CONT_COUNT + 38  # nu
comptime LAW_PEARSON3 = CONT_COUNT + 39  # skew
comptime LAW_POWERLOGNORM = CONT_COUNT + 40      # c, s
comptime LAW_POWERNORM = CONT_COUNT + 41         # c
comptime LAW_RDIST = CONT_COUNT + 42     # c
comptime LAW_RECIPINVGAUSS = CONT_COUNT + 43     # mu
comptime LAW_REL_BREITWIGNER = CONT_COUNT + 44   # rho
comptime LAW_RICE = CONT_COUNT + 45      # b
comptime LAW_SEMICIRCULAR = CONT_COUNT + 46
comptime LAW_SKEWCAUCHY = CONT_COUNT + 47        # a
comptime LAW_TRAPEZOID = CONT_COUNT + 48         # c, d
comptime LAW_TRUNCEXPON = CONT_COUNT + 49        # b
comptime LAW_TRUNCPARETO = CONT_COUNT + 50       # b, c
comptime LAW_TRUNCWEIBULL_MIN = CONT_COUNT + 51  # c, a, b
comptime LAW_TUKEYLAMBDA = CONT_COUNT + 52       # lam
comptime LAW_VONMISES_LINE = CONT_COUNT + 53     # kappa
comptime LAW_WALD = CONT_COUNT + 54
comptime LAW_WRAPCAUCHY = CONT_COUNT + 55        # c
#: (lane w808) the rows whose tails are an integral or a finite sum, their bodies core/contin_laws_integral.mojo's. They stand
#: after the discrete laws in the tables' codes (core/special_tails_eval.mojo `law_row`), so no earlier law's code moved.
comptime LAW_INTEGRAL_FIRST = CONT_COUNT + 56
comptime LAW_IRWINHALL = LAW_INTEGRAL_FIRST          # n
comptime LAW_KSONE = LAW_INTEGRAL_FIRST + 1          # n
comptime LAW_KSTWO = LAW_INTEGRAL_FIRST + 2          # n
comptime LAW_LANDAU = LAW_INTEGRAL_FIRST + 3
comptime LAW_NORMINVGAUSS = LAW_INTEGRAL_FIRST + 4   # a, b
comptime LAW_GENINVGAUSS = LAW_INTEGRAL_FIRST + 5    # p, b
comptime LAW_GENHYPERBOLIC = LAW_INTEGRAL_FIRST + 6  # p, a, b
comptime LAW_GAUSSHYPER = LAW_INTEGRAL_FIRST + 7     # a, b, c, z
comptime LAW_DPARETO_LOGNORM = LAW_INTEGRAL_FIRST + 8        # u, s, a, b
comptime LAW_STUDENTIZED_RANGE = LAW_INTEGRAL_FIRST + 9      # k, df
comptime LAW_LEVY_STABLE = LAW_INTEGRAL_FIRST + 10   # alpha, beta; its third word: 0 Nolan's S1 parameterization, 1 S0
comptime LAW_COUNT = LAW_INTEGRAL_FIRST + 11

comptime _PI = UInt64(0x400921FB54442D18)
comptime _PI_LOW = UInt64(0x3CA1A62633145C07)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _SQRT_2PI = bitcast[DType.uint64](Float64(2.5066282746310002))
comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _QUARTER_PI = bitcast[DType.uint64](Float64(0.7853981633974483))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
comptime _TENTH =bitcast[DType.uint64](Float64(0.1))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _THIRTY = bitcast[DType.uint64](Float64(30.0))
comptime _SIX_HUNDRED = bitcast[DType.uint64](Float64(600.0))
comptime _E_8 = bitcast[DType.uint64](Float64(1.0e-8))
comptime _E_9 = bitcast[DType.uint64](Float64(1.0e-9))
comptime _E_15 = bitcast[DType.uint64](Float64(1.0e-15))
comptime _E_3 = bitcast[DType.uint64](Float64(1.0e-3))
#: gausshyper's upper tail at x below this times a is one less the lower one (2^-10)
comptime _GAUSS_NEAR = bitcast[DType.uint64](Float64(0.0009765625))
#: pi^2 / 8, the exponent of the Kolmogorov law's theta series
comptime _THETA = bitcast[DType.uint64](Float64(1.2337005501361697))
comptime _E_300 = bitcast[DType.uint64](Float64(1.0e-300))
comptime _HALF_E_300 = bitcast[DType.uint64](Float64(5.0e-301))
comptime _E_150 = bitcast[DType.uint64](Float64(1.0e-150))
#: pearson3's skew below which it is the normal law to rounding and 4 / skew^2 nears the end of the float64 range. (SciPy takes the
#: normal law below 0.000016, where a tail z deviations out is still skew z^3 / 6 of itself away from it: lane w831)
comptime _PEARSON_NORMAL = bitcast[DType.uint64](Float64(1.0e-100))
#: the skew s and the s |z| below which its quantile is the series in s about the normal one z (`_pearson_near`): (y - a) / beta of
#: the gamma law's has lost the digits of a / sqrt a there, its error 2e-16 / s beside a median of s / 6. At the bounds the series
#: lacks its next term, s^6 z (289717 + 289517 z^2 - 4353 z^4 - 3753 z^6) / 9405849600: 8e-14 at s = 0.03, z = 1.33, 6e-14 of x, of z's
#: sign (so x still rises with q where the forms change over), and past them that difference has kept 1e-12 (lane w868: a root of the tail keeps 1e-16 / phi of x
#: itself, a tenth of a billionth of the median at s = 1e-5)
comptime _PEARSON_SERIES = bitcast[DType.uint64](Float64(0.03))
comptime _PEARSON_REACH = bitcast[DType.uint64](Float64(0.04))
comptime _TWENTY = bitcast[DType.uint64](Float64(20.0))
comptime _THREE_TENTHS = bitcast[DType.uint64](Float64(0.3))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
#: caps of loops that end by their own rule: the bracket's doublings, the Newton steps
comptime _DOUBLINGS = 1100
comptime _STEPS = 200


# ================================================================ small shared pieces


@always_inline
def _log_expm1(t: D64) -> D64:
    """log(e^t - 1) for t > 0, without overflow."""
    return dadd(t, sd_log1mexp(t))


@always_inline
def _log_ratio(x: D64, a: D64) -> D64:
    """log(x / a), x and a above 0, through log1p where they are near."""
    var r = ddiv(dsub(x, a), a)
    return sd_log1p(r) if dlt(dabs(r), D64_HALF) else dsub(dlog(x), dlog(a))


@always_inline
def _less_line(y: D64) -> D64:
    """y - (1 - e^-y), y >= 0: its series y^2 / 2 - y^3 / 6 + .. up to a tenth (the term y^12 / 12! is below 1e-18 of it)."""
    if dgt(y, _TENTH):
        return dadd(y, sd_expm1(dneg(y)))
    var term = dmul(D64_HALF, dmul(y, y))
    var total = term
    for k in range(3, 12):  # small-loop(the series' terms of one scalar)
        term = dneg(ddiv(dmul(term, y), dfrom_int(k)))
        total = dadd(total, term)
    return total


@always_inline
def _less_sine(y: D64) -> D64:
    """y - sin y, 0 <= y <= pi: its series y^3 / 6 - y^5 / 120 + .. up to 1 (the term y^21 / 21! is below 1e-18 of it)."""
    if dgt(y, D64_ONE):
        return dsub(y, dsinpi(ddiv(y, _PI)))
    var square = dmul(y, y)
    var term = ddiv(dmul(square, y), _SIX)
    var total = term
    for k in range(2, 11):  # small-loop(the series' terms of one scalar)
        term = dneg(ddiv(dmul(term, square), dfrom_int((2 * k) * (2 * k + 1))))
        total = dadd(total, term)
    return total


@always_inline
def _arc(up: D64, down: D64) -> D64:
    """The angle in [0, pi / 2] whose tangent is up / down, both at least 0 and not both 0."""
    return _HALF_PI if deq(down, D64_ZERO) else datan_pos(ddiv(up, down))


@always_inline
def _rate(c: D64, x: D64) -> D64:
    """x^c, x > 0."""
    return dexp(dmul(c, dlog(x)))


# ================================================================ the domain and the support


@always_inline
def _is_plain_law(dist: Int) -> Bool:
    """(compile time, or once per call) A row of this file with no shape parameter."""
    return (dist == LAW_ANGLIT or dist == LAW_ARCSINE or dist == LAW_COSINE or dist == LAW_GIBRAT
            or dist == LAW_HALFLOGISTIC or dist == LAW_HYPSECANT or dist == LAW_KSTWOBIGN or dist == LAW_LEVY
            or dist == LAW_LEVY_L or dist == LAW_MOYAL or dist == LAW_SEMICIRCULAR or dist == LAW_WALD
            or dist == LAW_LANDAU)


def law_shape_count(dist: Int) -> Int:
    """The shape parameters of row `dist` of this file (once per call)."""
    if _is_plain_law(dist):
        return 0
    if law_fourth(dist):
        return 4
    if dist == LAW_GENEXPON or dist == LAW_TRUNCWEIBULL_MIN or dist == LAW_GENHYPERBOLIC:
        return 3
    if (dist == LAW_NORMINVGAUSS or dist == LAW_GENINVGAUSS or dist == LAW_STUDENTIZED_RANGE
            or dist == LAW_LEVY_STABLE):
        return 2
    if (dist == LAW_BETAPRIME or dist == LAW_BURR or dist == LAW_BURR12 or dist == LAW_CRYSTALBALL or dist == LAW_GENGAMMA
            or dist == LAW_JF_SKEW_T or dist == LAW_KAPPA4 or dist == LAW_LOGUNIFORM or dist == LAW_MIELKE
            or dist == LAW_POWERLOGNORM or dist == LAW_TRAPEZOID or dist == LAW_TRUNCPARETO):
        return 2
    return 1


@always_inline
def law_third(dist: Int) -> Bool:
    """(compile time, or once per call) The row reads a third word: ncf's nc, genexpon's c, truncweibull_min's b, genhyperbolic's b, the
    third of a law with four, levy_stable's parameterization."""
    return (dist == CONT_NCF or dist == LAW_GENEXPON or dist == LAW_TRUNCWEIBULL_MIN or dist == LAW_GENHYPERBOLIC
            or dist == LAW_LEVY_STABLE or law_fourth(dist))


@always_inline
def law_fourth(dist: Int) -> Bool:
    """(compile time, or once per call) The row has a fourth shape parameter: gausshyper's z, dpareto_lognorm's b."""
    return dist == LAW_GAUSSHYPER or dist == LAW_DPARETO_LOGNORM


@always_inline
def _is_count(n: D64) -> Bool:
    """A whole number from 1 on, finite."""
    return dge(n, D64_ONE) and not deq(n, D64_INF) and deq(dfloor(n), n)


@always_inline
def law_ok[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> Bool:
    """The shape parameters are in their domain (SciPy's `_argcheck`, an infinite one refused; False for NaN)."""
    comptime if DIST < CONT_COUNT:
        return cont_ok[DIST](s1, s2, s3)
    elif _is_plain_law(DIST):
        return True
    elif DIST == LAW_IRWINHALL or DIST == LAW_KSONE or DIST == LAW_KSTWO:
        return _is_count(s1)
    elif DIST == LAW_NORMINVGAUSS:
        return _positive(s1) and dlt(dabs(s2), s1)
    elif DIST == LAW_GENINVGAUSS:
        return _finite(s1) and _positive(s2)
    elif DIST == LAW_GENHYPERBOLIC:
        return _finite(s1) and _positive(s2) and (dlt(dabs(s3), s2) or (deq(dabs(s3), s2) and dlt(s1, D64_ZERO)))
    elif DIST == LAW_GAUSSHYPER:
        return _positive(s1) and _positive(s2) and _finite(s3) and dgt(s4, dneg(D64_ONE)) and not deq(s4, D64_INF)
    elif DIST == LAW_DPARETO_LOGNORM:
        return _finite(s1) and _positive(s2) and _positive(s3) and _positive(s4)
    elif DIST == LAW_STUDENTIZED_RANGE:
        return dgt(s1, D64_ONE) and not deq(s1, D64_INF) and dgt(s2, D64_ZERO)
    elif DIST == LAW_LEVY_STABLE:
        return dgt(s1, D64_ZERO) and dle(s1, D64_TWO) and dle(dabs(s2), D64_ONE)
    elif DIST == LAW_FOLDCAUCHY or DIST == LAW_FOLDNORM or DIST == LAW_RICE or DIST == LAW_VONMISES_LINE:
        return dge(s1, D64_ZERO) and not deq(s1, D64_INF)
    elif DIST == LAW_PEARSON3 or DIST == LAW_TUKEYLAMBDA:
        return _finite(s1)
    elif DIST == LAW_KAPPA4:
        return _finite(s1) and _finite(s2)
    elif DIST == LAW_GENGAMMA:
        return _positive(s1) and _finite(s2) and not deq(s2, D64_ZERO)
    elif DIST == LAW_CRYSTALBALL:
        return _positive(s1) and dgt(s2, D64_ONE) and not deq(s2, D64_INF)
    elif DIST == LAW_LOGUNIFORM:
        return _positive(s1) and dgt(s2, s1) and not deq(s2, D64_INF)
    elif DIST == LAW_SKEWCAUCHY:
        return dlt(dabs(s1), D64_ONE)
    elif DIST == LAW_WRAPCAUCHY:
        return dgt(s1, D64_ZERO) and dlt(s1, D64_ONE)
    elif DIST == LAW_TRAPEZOID:
        return dge(s1, D64_ZERO) and dge(s2, s1) and dle(s2, D64_ONE)
    elif DIST == LAW_TRUNCPARETO:
        return _finite(s1) and not deq(s1, D64_ZERO) and dgt(s2, D64_ONE) and not deq(s2, D64_INF)
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return _positive(s1) and dge(s2, D64_ZERO) and dgt(s3, s2) and not deq(s3, D64_INF)
    elif DIST == LAW_GENEXPON:
        return _positive(s1) and _positive(s2) and _positive(s3)
    elif (DIST == LAW_BETAPRIME or DIST == LAW_BURR or DIST == LAW_BURR12 or DIST == LAW_JF_SKEW_T or DIST == LAW_MIELKE
          or DIST == LAW_POWERLOGNORM):
        return _positive(s1) and _positive(s2)
    else:
        return _positive(s1)


@always_inline
def law_lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The lower end of the standardized support."""
    comptime if DIST < CONT_COUNT:
        return cont_lower[DIST](s1, s2)
    elif (DIST == LAW_CRYSTALBALL or DIST == LAW_DGAMMA or DIST == LAW_DWEIBULL or DIST == LAW_EXPONNORM
          or DIST == LAW_GENLOGISTIC or DIST == LAW_GENNORM or DIST == LAW_HYPSECANT or DIST == LAW_JF_SKEW_T
          or DIST == LAW_LAPLACE_ASYMMETRIC or DIST == LAW_LEVY_L or DIST == LAW_MOYAL or DIST == LAW_PEARSON3
          or DIST == LAW_POWERNORM or DIST == LAW_SKEWCAUCHY or DIST == LAW_LANDAU or DIST == LAW_NORMINVGAUSS
          or DIST == LAW_GENHYPERBOLIC):
        return D64_NEG_INF
    elif DIST == LAW_KSTWO:
        return ddiv(D64_HALF, s1)
    elif DIST == LAW_LEVY_STABLE:
        if dlt(s1, D64_ONE) and deq(s2, D64_ONE):
            return D64_ZERO if deq(s3, D64_ZERO) else stable_zeta(s1, s2)
        return D64_NEG_INF
    elif DIST == LAW_ANGLIT:
        return dneg(_QUARTER_PI)
    elif DIST == LAW_COSINE or DIST == LAW_VONMISES_LINE:
        return dneg(_PI)
    elif DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR:
        return dneg(D64_ONE)
    elif DIST == LAW_LOGUNIFORM:
        return s1
    elif DIST == LAW_TRUNCPARETO:
        return D64_ONE
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return s2
    elif DIST == LAW_TUKEYLAMBDA:
        return dneg(ddiv(D64_ONE, s1)) if dgt(s1, D64_ZERO) else D64_NEG_INF
    elif DIST == LAW_KAPPA4:
        if dgt(s1, D64_ZERO):
            # where h t = 1: (1 - h^-k) / k, log h at k = 0
            var l = dlog(s1)
            return l if deq(s2, D64_ZERO) else dneg(ddiv(sd_expm1(dneg(dmul(s2, l))), s2))
        return ddiv(D64_ONE, s2) if dlt(s2, D64_ZERO) else D64_NEG_INF
    else:
        return D64_ZERO


@always_inline
def law_upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The upper end of the standardized support."""
    comptime if DIST < CONT_COUNT:
        return cont_upper[DIST](s1, s2)
    elif (DIST == LAW_ARCSINE or DIST == LAW_ARGUS or DIST == LAW_BRADFORD or DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR
          or DIST == LAW_TRAPEZOID or DIST == LAW_KSONE or DIST == LAW_KSTWO or DIST == LAW_GAUSSHYPER):
        return D64_ONE
    elif DIST == LAW_IRWINHALL:
        return s1
    elif DIST == LAW_LEVY_STABLE:
        if dlt(s1, D64_ONE) and deq(s2, dneg(D64_ONE)):
            return D64_ZERO if deq(s3, D64_ZERO) else stable_zeta(s1, s2)
        return D64_INF
    elif DIST == LAW_ANGLIT:
        return _QUARTER_PI
    elif DIST == LAW_COSINE or DIST == LAW_VONMISES_LINE:
        return _PI
    elif DIST == LAW_LEVY_L:
        return D64_ZERO
    elif DIST == LAW_GENHALFLOGISTIC:
        return ddiv(D64_ONE, s1)
    elif DIST == LAW_LOGUNIFORM or DIST == LAW_TRUNCPARETO:
        return s2
    elif DIST == LAW_TRUNCEXPON:
        return s1
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return s3
    elif DIST == LAW_WRAPCAUCHY:
        return _TWO_PI
    elif DIST == LAW_TUKEYLAMBDA:
        return ddiv(D64_ONE, s1) if dgt(s1, D64_ZERO) else D64_INF
    elif DIST == LAW_KAPPA4:
        return ddiv(D64_ONE, s2) if dgt(s2, D64_ZERO) else D64_INF
    else:
        return D64_INF


# ================================================================ the hazards


def _side(dist: Int) -> Int:
    """(compile time) 1: the upper tail is e^-E; -1: the lower tail is; 0: no law of this family."""
    if (dist == LAW_BURR12 or dist == LAW_LOMAX or dist == LAW_HALFLOGISTIC or dist == LAW_GENHALFLOGISTIC
            or dist == LAW_POWERNORM or dist == LAW_POWERLOGNORM or dist == LAW_GENEXPON):
        return 1
    if (dist == LAW_BURR or dist == LAW_MIELKE or dist == LAW_GENLOGISTIC or dist == LAW_INVWEIBULL or dist == LAW_KAPPA3
            or dist == LAW_KAPPA4):
        return -1
    return 0


@always_inline
def _half_logistic_hazard(x: D64) -> D64:
    """log((1 + e^x) / 2), x >= 0."""
    if dgt(x, D64_ONE):
        return dadd(dsub(x, _LN2), sd_log1p(dexp(dneg(x))))
    return sd_log1p(dmul(D64_HALF, sd_expm1(x)))


@always_inline
def _half_logistic_inverse(e: D64) -> D64:
    """x with log((1 + e^x) / 2) = e: log(2 e^e - 1) = e + log(2 - e^-e)."""
    return dadd(e, sd_log1p(dneg(sd_expm1(dneg(e)))))


@always_inline
def _bent_log(x: D64, c: D64) -> D64:
    """-log(1 - c x) / c."""
    return dneg(ddiv(sd_log1p(dneg(dmul(c, x))), c))


@always_inline
def _burr_shapes[DIST: Int](s1: D64, s2: D64) -> SIMD[DType.uint64, 2]:
    """burr's c and d: mielke is burr at c = s, d = k / s."""
    comptime if DIST == LAW_MIELKE:
        return SIMD[DType.uint64, 2](s2, ddiv(s1, s2))
    else:
        return SIMD[DType.uint64, 2](s1, s2)


@always_inline
def _normal_power_hazard(z: D64, c: D64) -> D64:
    """-c log(1 - Phi(z)). Below z = -30 it is c Phi(z) to rounding, c taken into the product: Phi alone has few digits, or none, where
    a large c brings it back into the float64 range (lane w868: powernorm(1e6).cdf(-38) = 2.9e-310). The two forms are 2e-15 apart
    there and one step of z is 1.1e-13 (lane w870: from the logarithms' sum it was 2e-13 off)."""
    if dlt(z, dneg(_THIRTY)):
        return d_normal_past_30(dneg(z), c)
    return dneg(dmul(c, d_log_ndtr(dneg(z))))


@always_inline
def _law_hazard[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """E(x) inside the support (the module note)."""
    comptime if DIST == LAW_BURR12:
        return dmul(s2, sd_softplus(dmul(s1, dlog(x))))
    elif DIST == LAW_LOMAX:
        return dmul(s1, sd_log1p(x))
    elif DIST == LAW_HALFLOGISTIC:
        return _half_logistic_hazard(x)
    elif DIST == LAW_GENHALFLOGISTIC:
        return _half_logistic_hazard(_bent_log(x, s1))
    elif DIST == LAW_POWERNORM:
        return _normal_power_hazard(x, s1)
    elif DIST == LAW_POWERLOGNORM:
        return _normal_power_hazard(ddiv(dlog(x), s2), s1)
    elif DIST == LAW_GENEXPON:
        return dadd(dmul(s1, x), dmul(ddiv(s2, s3), _less_line(dmul(s3, x))))
    elif DIST == LAW_BURR or DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        return dmul(cd[1], sd_softplus(dneg(dmul(cd[0], dlog(x)))))
    elif DIST == LAW_GENLOGISTIC:
        return dmul(s1, sd_softplus(dneg(x)))
    elif DIST == LAW_INVWEIBULL:
        return _rate(dneg(s1), x)
    elif DIST == LAW_KAPPA3:
        return ddiv(sd_softplus(dsub(dlog(s1), dmul(s1, dlog(x)))), s1)
    else:
        var w = _gev_log(x, s2)
        if dlt(s1, D64_ZERO):  # log(1 + |h| t) / |h| from log t, which stays where t has left the float64 range (lane w831)
            return ddiv(sd_softplus(dadd(dlog(dneg(s1)), w)), dneg(s1))
        var t = dexp(w)
        return t if deq(s1, D64_ZERO) else dneg(ddiv(sd_log1p(dneg(dmul(s1, t))), s1))


@always_inline
def _law_hazard_log_of[DIST: Int](x: D64, e: D64, s1: D64, s2: D64) -> D64:
    """log E(x) where E = e is below 1e-300 (core/contin_d64.mojo `_hazard_log_of`, lane w831): each hazard's leading term."""
    comptime if DIST == LAW_BURR12:
        return dadd(dlog(s2), dmul(s1, dlog(x)))
    elif DIST == LAW_POWERNORM:
        return dadd(dlog(s1), d_log_ndtr(x))
    elif DIST == LAW_POWERLOGNORM:
        return dadd(dlog(s1), d_log_ndtr(ddiv(dlog(x), s2)))
    elif DIST == LAW_BURR or DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        return dsub(dlog(cd[1]), dmul(cd[0], dlog(x)))
    elif DIST == LAW_GENLOGISTIC:
        return dsub(dlog(s1), x)
    elif DIST == LAW_INVWEIBULL or DIST == LAW_KAPPA3:
        return dneg(dmul(s1, dlog(x)))
    elif DIST == LAW_KAPPA4:
        return _gev_log(x, s2)
    else:
        return dlog(e)


@always_inline
def _genexpon_inverse(e: D64, a: D64, b: D64, c: D64) -> D64:
    """x with a x + (b / c) (c x - 1 + e^(-c x)) = e: the left side is convex and rises, so Newton's steps from e / a, which
    is past the root, fall to it."""
    var x = ddiv(e, a)
    for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var over = dsub(_law_hazard[LAW_GENEXPON](x, a, b, c), e)
        var step = ddiv(over, dsub(a, dmul(b, sd_expm1(dneg(dmul(c, x))))))
        x = dsub(x, step)
        if dle(step, dmul(_E_15, x)):
            break
    return x


@always_inline
def _law_hazard_inverse[DIST: Int](w: D64, e: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """x with E(x) = e, w = log e given beside it."""
    comptime if DIST == LAW_BURR12:
        return dexp(ddiv(_log_expm1(ddiv(e, s2)), s1))
    elif DIST == LAW_LOMAX:
        return sd_expm1(ddiv(e, s1))
    elif DIST == LAW_HALFLOGISTIC:
        return _half_logistic_inverse(e)
    elif DIST == LAW_GENHALFLOGISTIC:
        return dneg(ddiv(sd_expm1(dneg(dmul(s1, _half_logistic_inverse(e)))), s1))
    elif DIST == LAW_POWERNORM:
        return dneg(_ndtri_log(dneg(ddiv(e, s1))))
    elif DIST == LAW_POWERLOGNORM:
        return dexp(dneg(dmul(s2, _ndtri_log(dneg(ddiv(e, s1))))))
    elif DIST == LAW_GENEXPON:
        return _genexpon_inverse(e, s1, s2, s3)
    elif DIST == LAW_BURR or DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        return dexp(dneg(ddiv(_log_expm1(ddiv(e, cd[1])), cd[0])))
    elif DIST == LAW_GENLOGISTIC:
        return dneg(_log_expm1(ddiv(e, s1)))
    elif DIST == LAW_INVWEIBULL:
        return dexp(dneg(ddiv(w, s1)))
    elif DIST == LAW_KAPPA3:
        return dexp(ddiv(dsub(dlog(s1), _log_expm1(dmul(s1, e))), s1))
    else:
        var lt = w
        if dgt(s1, D64_ZERO):
            lt = dsub(sd_log1mexp(dmul(s1, e)), dlog(s1))
        elif dlt(s1, D64_ZERO):
            var g = dneg(s1)
            lt = dsub(_log_expm1(dmul(g, e)), dlog(g))
        return dneg(lt) if deq(s2, D64_ZERO) else dneg(ddiv(sd_expm1(dmul(s2, lt)), s2))


# ================================================================ the hazards cut to an interval


def _is_cut(dist: Int) -> Bool:
    return dist == LAW_TRUNCEXPON or dist == LAW_TRUNCPARETO or dist == LAW_TRUNCWEIBULL_MIN


@always_inline
def _power_gap(c: D64, low: D64, high: D64) -> D64:
    """high^c - low^c, 0 <= low <= high, high > 0, over the larger power (lane w831: over the smaller one it was 0 times +inf where
    low^c is below the float64 range and high^c / low^c above it)."""
    if deq(low, D64_ZERO):
        return _rate(c, high)
    return dneg(dmul(_rate(c, high), sd_expm1(dneg(dmul(c, _log_ratio(high, low))))))


@always_inline
def _power_gap_log(c: D64, low: D64, high: D64) -> D64:
    """log(high^c - low^c)."""
    var top = dmul(c, dlog(high))
    return top if deq(low, D64_ZERO) else dadd(top, sd_log1mexp(dmul(c, _log_ratio(high, low))))


@always_inline
def _gap_log_mass(gap: D64, c: D64, low: D64, high: D64) -> D64:
    """log(1 - e^-gap), gap = `_power_gap`(c, low, high), also where the gap has left the float64 range (lane w831: a
    truncweibull_min whose whole hazard is below it answered NaN)."""
    return sd_log1mexp(gap) if dgt(gap, _E_300) else _power_gap_log(c, low, high)


@always_inline
def _cut_parts[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> SIMD[DType.uint64, 4]:
    """e(x) and T - e(x), each from its own end, and T (truncpareto at b > 0)."""
    comptime if DIST == LAW_TRUNCEXPON:
        return SIMD[DType.uint64, 4](x, dsub(s1, x), s1, D64_ZERO)
    elif DIST == LAW_TRUNCPARETO:
        return SIMD[DType.uint64, 4](dmul(s1, dlog(x)), dmul(s1, _log_ratio(s2, x)), dmul(s1, dlog(s2)), D64_ZERO)
    else:
        return SIMD[DType.uint64, 4](_power_gap(s1, s2, x), _power_gap(s1, x, s3), _power_gap(s1, s2, s3), D64_ZERO)


@always_inline
def _cut_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The logarithm of a tail of a cut hazard: log expm1(-e) - log expm1(-T), or -e + log expm1(-(T - e)) - log expm1(-T).
    truncpareto at b < 0 is its mirror c / x at -b."""
    return _cut_log_side[DIST](x, s1, s2, s3, UPPER)


@always_inline
def _cut_turned[DIST: Int](s1: D64) -> Bool:
    """truncpareto at b < 0, the mirror: its tails change places."""
    comptime if DIST == LAW_TRUNCPARETO:
        return dlt(s1, D64_ZERO)
    else:
        return False


@always_inline
def _cut_parts_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64) -> SIMD[DType.uint64, 4]:
    """`_cut_parts` at x, truncpareto's mirror taken."""
    comptime if DIST == LAW_TRUNCPARETO:
        return _cut_parts[DIST](ddiv(s2, x) if dlt(s1, D64_ZERO) else x, dabs(s1), s2, s3)
    else:
        return _cut_parts[DIST](x, s1, s2, s3)


@always_inline
def _cut_whole[DIST: Int](v: SIMD[DType.uint64, 4], s1: D64, s2: D64, s3: D64) -> D64:
    """log(1 - e^-T), T = v[2] of `_cut_parts`."""
    comptime if DIST == LAW_TRUNCWEIBULL_MIN:
        return _gap_log_mass(v[2], s1, s2, s3)
    else:
        return sd_log1mexp(v[2])


@always_inline
def _cut_log_of[DIST: Int](v: SIMD[DType.uint64, 4], whole: D64, x: D64, s1: D64, s2: D64, s3: D64, high: Bool) -> D64:
    """The logarithm of the hazard's tail above e (`high`) or below it, from `_cut_parts`' v and `_cut_whole`. The one logarithm
    of a mass is at one site with its operands chosen by `high` (the note at `_cut_log_side`); a compile-time `high` folds to the
    statement of that side."""
    comptime if DIST == LAW_TRUNCPARETO and not is_apple_gpu():
        # (its side is a run-time word on every column, the mirror's: the one branch it always took)
        if high:
            return dsub(dsub(sd_log1mexp(v[1]), v[0]), whole)
        return dsub(sd_log1mexp(v[0]), whole)
    else:
        var gap = v[1] if high else v[0]
        var mass: D64
        comptime if DIST == LAW_TRUNCWEIBULL_MIN:
            mass = _gap_log_mass(gap, s1, x if high else s2, s3 if high else x)
        else:
            mass = sd_log1mexp(gap)
        return dsub(dsub(mass, v[0]), whole) if high else dsub(mass, whole)


@always_inline
def _cut_log_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`_cut_log_tail` with the side a word (core/contin_d64.mojo's module note, ONE SITE; lane w953 round 5): a compile-time one
    everywhere but in an Apple kernel, where a run-time side holds the hazard's parts once for both tails (truncweibull_min's
    are three differences of powers: its censored kernel held them six times)."""
    var v = _cut_parts_at[DIST](x, s1, s2, s3)
    var whole = _cut_whole[DIST](v, s1, s2, s3)
    return _cut_log_of[DIST](v, whole, x, s1, s2, s3, _cut_turned[DIST](s1) != upper)


@always_inline
def _cut_log_both[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
    """`law_log_tail`'s row of a cut hazard: the tail's own logarithm, or near 1 (above log 1/2, where the two logarithms agree
    and the other tail has the digits: lane w868) log1p of less the other tail. Both from the hazard's parts formed ONCE: the
    same statements on the same operands as two calls of `_cut_log_tail`, which formed the parts again."""
    var v = _cut_parts_at[DIST](x, s1, s2, s3)
    var whole = _cut_whole[DIST](v, s1, s2, s3)
    var high = _cut_turned[DIST](s1) != upper
    var r = _cut_log_of[DIST](v, whole, x, s1, s2, s3, high)
    if dgt(r, dneg(_LN2)):
        r = sd_log1p(dneg(dexp(_cut_log_of[DIST](v, whole, x, s1, s2, s3, not high))))
    return r


@always_inline
def _cut_hazard(q: D64, whole: D64, upper: Bool) -> D64:
    """e with lower (or `upper`) tail q of a hazard cut to [0, whole]."""
    var span = sd_expm1(dneg(whole))  # -(1 - e^-T)
    if not upper:
        return dneg(sd_log1p(dmul(q, span)))
    if dgt(q, D64_HALF):
        return dneg(sd_log1p(dmul(dsub(D64_ONE, q), span)))
    if dlt(whole, D64_ONE):
        # e^(T - e) = 1 + q (e^T - 1): the sum below is next to 1 for a small T, and its logarithm keeps 1e-16 / T of e (lane w868)
        return dsub(whole, sd_log1p(dmul(q, sd_expm1(whole))))
    return dneg(dlog(dsub(dexp(dneg(whole)), dmul(q, span))))


@always_inline
def _cut_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The quantile of a cut hazard, held to its support."""
    comptime if DIST == LAW_TRUNCEXPON:
        return dmin(s1, dmax(D64_ZERO, _cut_hazard(q, s1, UPPER)))
    elif DIST == LAW_TRUNCPARETO:
        var turned = dlt(s1, D64_ZERO)
        var b = dabs(s1)
        var x = dexp(ddiv(_cut_hazard(q, dmul(b, dlog(s2)), turned != UPPER), b))
        x = dmin(s2, dmax(D64_ONE, x))
        return ddiv(s2, x) if turned else x
    else:
        var whole = _power_gap(s1, s2, s3)
        if not dgt(whole, _E_300):
            # the hazard is lost beside 1: the tail is linear in x^c, x^c = b^c (q + (1 - q) (a / b)^c)
            var low = dsub(D64_ONE, q) if UPPER else q
            var share = D64_ZERO if deq(s2, D64_ZERO) else dexp(dneg(dmul(s1, _log_ratio(s3, s2))))
            var level = dlog(dadd(low, dmul(q if UPPER else dsub(D64_ONE, q), share)))
            return dmin(s3, dmax(s2, dmul(s3, dexp(ddiv(level, s1)))))
        var e = _cut_hazard(q, whole, UPPER)
        var from_ = D64_ZERO if deq(s2, D64_ZERO) else _rate(s1, s2)
        return dmin(s3, dmax(s2, _rate(ddiv(D64_ONE, s1), dadd(from_, e))))


# ================================================================ the maps of the gamma law


def _is_gamma_map(dist: Int) -> Bool:
    return (dist == LAW_ERLANG or dist == LAW_GENGAMMA or dist == LAW_NAKAGAMI or dist == LAW_HALFGENNORM
            or dist == LAW_PEARSON3)


@always_inline
def _law_gamma_shape[DIST: Int](s1: D64) -> D64:
    comptime if DIST == LAW_HALFGENNORM or DIST == LAW_GENNORM:
        return ddiv(D64_ONE, s1)
    elif DIST == LAW_PEARSON3:
        return ddiv(_FOUR, dmul(s1, s1))
    else:
        return s1


@always_inline
def _gamma_value[DIST: Int](x: D64, s1: D64, s2: D64) -> D64:
    """The gamma law's value of x (not below 0)."""
    comptime if DIST == LAW_GENGAMMA:
        return _rate(s2, x)
    elif DIST == LAW_NAKAGAMI:
        return dmul(s1, dmul(x, x))
    elif DIST == LAW_HALFGENNORM:
        return _rate(s1, x)
    elif DIST == LAW_PEARSON3:
        # alpha + beta x = (2 / skew) (x + 2 / skew)
        var beta = ddiv(D64_TWO, s1)
        return dmax(D64_ZERO, dmul(beta, dadd(x, beta)))
    else:
        return x


@always_inline
def _gamma_falls[DIST: Int](s1: D64, s2: D64) -> Bool:
    """The gamma law's value falls as x rises: the tails change places."""
    comptime if DIST == LAW_GENGAMMA:
        return dlt(s2, D64_ZERO)
    elif DIST == LAW_PEARSON3:
        return dlt(s1, D64_ZERO)
    else:
        return False


def _is_gamma_power(dist: Int) -> Bool:
    """(compile time) The gamma law's value is a power of |x|: with the small shape 1 / beta or a, much of the law's mass lies where
    that power has left the float64 range while x has not (lane w831: halfgennorm(1000).cdf(0.4) was 0 for 0.4)."""
    return dist == LAW_GENGAMMA or dist == LAW_NAKAGAMI or dist == LAW_HALFGENNORM or dist == LAW_GENNORM


@always_inline
def _gamma_log_value[DIST: Int](x: D64, s1: D64, s2: D64) -> D64:
    """log `_gamma_value` of a `_is_gamma_power` law at x > 0."""
    comptime if DIST == LAW_GENGAMMA:
        return dmul(s2, dlog(x))
    elif DIST == LAW_NAKAGAMI:
        return dadd(dlog(s1), dmul(D64_TWO, dlog(x)))
    else:
        return dmul(s1, dlog(x))


@always_inline
def _gamma_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64) -> D64:
    return _gamma_tail_side[DIST](x, s1, s2, UPPER)


@always_inline
def _gamma_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, upper: Bool) -> D64:
    """`_gamma_tail`, the side a run-time word in an Apple kernel (core/contin_d64.mojo's module note, ONE SITE)."""
    var high = _gamma_falls[DIST](s1, s2) != upper  # the gamma law's upper tail is the one asked for
    comptime if DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return sd_ndtr(dneg(x) if upper else x)
    var a = _law_gamma_shape[DIST](s1)
    comptime if DIST == LAW_PEARSON3:
        var off = dmul(D64_HALF, dmul(s1, x))  # y = a (1 + off)
        if dgt(a, _TWENTY) and dlt(dabs(off), _THREE_TENTHS):
            return d_gamma_temme_at(a, off, high)
    var y = _gamma_value[DIST](x, s1, s2)
    comptime if _is_gamma_power(DIST):
        if dlt(y, _E_300):
            var ly = _gamma_log_value[DIST](x, s1, s2)
            return gamma_low_tail[True](a, ly) if high else gamma_low_tail[False](a, ly)
    return d_gamma_side(a, y, high)


@always_inline
def _gamma_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64) -> D64:
    """`_gamma_tail`'s logarithm, below the float64 range too."""
    comptime if DIST == LAW_PEARSON3:
        var own = _gamma_tail[DIST, UPPER](x, s1, s2)
        if dgt(own, D64_HALF):
            return sd_log1p(dneg(_gamma_tail[DIST, not UPPER](x, s1, s2)))
        if dgt(own, _E_300):
            return dlog(own)
    return _gamma_own_log[DIST](x, s1, s2, UPPER)


@always_inline
def _gamma_own_log[DIST: Int](x: D64, s1: D64, s2: D64, upper: Bool) -> D64:
    """The gamma law's own logarithm of `_gamma_tail_side`'s tail (for pearson3 asked below 1e-300 only)."""
    var high = _gamma_falls[DIST](s1, s2) != upper
    comptime if DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return d_log_ndtr(dneg(x) if upper else x)
    var a = _law_gamma_shape[DIST](s1)
    comptime if DIST == LAW_PEARSON3:
        var off = dmul(D64_HALF, dmul(s1, x))
        if dgt(a, _TWENTY) and dlt(dabs(off), _THREE_TENTHS):  # `_gamma_tail`'s own expansion, in logarithms (lane w834)
            return d_log_gamma_temme_at(a, off, high)
    var y = _gamma_value[DIST](x, s1, s2)
    comptime if _is_gamma_power(DIST):
        if dlt(y, _E_300):
            var ly = _gamma_log_value[DIST](x, s1, s2)
            return gamma_low_log_tail[True](a, ly) if high else gamma_low_log_tail[False](a, ly)
    return d_log_gamma_tail_of(a, y, high)


@always_inline
def _gamma_tail_far[DIST: Int](x: D64, s1: D64, s2: D64, upper: Bool, far: Bool) -> D64:
    """pearson3 IN AN APPLE KERNEL (lane w961; core/contin_d64.mojo's module note, ONE SITE): `_gamma_tail_side` (far False), or
    for `far` `_gamma_own_log`, the logarithm of that tail where it has left the float64 range, at ONE site of the gamma law
    and one of its expansion at a small skew (`d_gamma_side_or_log`, `d_gamma_temme_arm`). A censored fit reads both of a
    row; its kernel held the incomplete gamma function twice and Temme's expansion four times (725,000 instructions). The
    statements of the two functions, `far` choosing the word of each."""
    comptime assert DIST == LAW_PEARSON3, "a law whose far logarithm is read with its tail"
    var high = _gamma_falls[DIST](s1, s2) != upper
    if dlt(dabs(s1), _PEARSON_NORMAL):
        var z = dneg(x) if upper else x
        return d_log_ndtr(z) if far else sd_ndtr(z)
    var a = _law_gamma_shape[DIST](s1)
    var off = dmul(D64_HALF, dmul(s1, x))  # y = a (1 + off)
    if dgt(a, _TWENTY) and dlt(dabs(off), _THREE_TENTHS):
        return d_gamma_temme_arm(a, off, high, far)
    return d_gamma_side_or_log(a, _gamma_value[DIST](x, s1, s2), high, far)


@always_inline
def _pearson_near(z: D64, s: D64) -> D64:
    """pearson3's quantile at a small skew s from the normal one z: the Cornish-Fisher series of the gamma law through s^5 (Goldberg
    and Levine's of the chi-squared law, 1946, nu = 8 / s^2),
    z + s (z^2 - 1) / 6 + s^2 z (z^2 - 7) / 144 - s^3 (3 z^4 + 7 z^2 - 16) / 6480 + s^4 z (9 z^4 + 256 z^2 - 433) / 622080
    + s^5 (12 z^6 - 243 z^4 - 923 z^2 + 1472) / 6531840; at z = 0 it is the median's own -s / 6 + s^3 / 405 + .. (a - 1/3 + 8 / (405 a)
    + 184 / (25515 a^2) of the gamma law a = 4 / s^2)."""
    var y = dmul(z, z)
    var c5 = dadd(dmul(dsub(dmul(dsub(dmul(dfrom_int(12), y), dfrom_int(243)), y), dfrom_int(923)), y), dfrom_int(1472))
    var c4 = dmul(z, dsub(dmul(dadd(dmul(dfrom_int(9), y), dfrom_int(256)), y), dfrom_int(433)))
    var c3 = dsub(dmul(dadd(dmul(_THREE, y), dfrom_int(7)), y), dfrom_int(16))
    var total = dmul(s, ddiv(c5, dfrom_int(6531840)))
    total = dmul(s, dadd(ddiv(c4, dfrom_int(622080)), total))
    total = dmul(s, dsub(total, ddiv(c3, dfrom_int(6480))))
    total = dmul(s, dadd(ddiv(dmul(z, dsub(y, dfrom_int(7))), dfrom_int(144)), total))
    total = dmul(s, dadd(ddiv(dsub(y, D64_ONE), _SIX), total))
    return dadd(z, total)


@always_inline
def _gamma_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64) -> D64:
    comptime if DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_SERIES):
            var z = dneg(sd_ndtri(q)) if UPPER else sd_ndtri(q)
            if dlt(dabs(dmul(s1, z)), _PEARSON_REACH):
                return _pearson_near(z, s1)
    var a = _law_gamma_shape[DIST](s1)
    var high = _gamma_falls[DIST](s1, s2) != UPPER
    var y = d_gamma_inv_of(a, q, high)
    comptime if _is_gamma_power(DIST):
        if dlt(y, _E_300):
            var ly = gamma_low_quantile[True](a, q) if high else gamma_low_quantile[False](a, q)
            comptime if DIST == LAW_GENGAMMA:
                return dexp(ddiv(ly, s2))
            elif DIST == LAW_NAKAGAMI:
                return dexp(dmul(D64_HALF, dsub(ly, dlog(s1))))
            else:
                return dexp(dmul(a, ly))
    comptime if DIST == LAW_GENGAMMA:
        return _rate(ddiv(D64_ONE, s2), y)
    elif DIST == LAW_NAKAGAMI:
        return dsqrt(ddiv(y, s1))
    elif DIST == LAW_HALFGENNORM:
        return _rate(a, y)
    elif DIST == LAW_PEARSON3:
        # (y - alpha) / beta
        return dmul(D64_HALF, dmul(s1, dsub(y, a)))
    else:
        return y


@always_inline
def _argus_rule(top: D64, width: D64) -> D64:
    """argus' mass over a short interval [T - width, T] (`_argus_tail_arm`): the gamma law's density by 16 Gauss-Legendre nodes."""
    var half = dmul(D64_HALF, width)
    var middle = dsub(top, half)
    var total = D64_ZERO
    for k in range(8):  # small-loop(the rule's pairs of nodes)
        var gx = D64_ZERO
        var gw = D64_ZERO
        gl16_at(k, gx, gw)
        var off = dmul(half, gx)
        var one = dadd(middle, off)
        var two = dsub(middle, off)
        var pair = dadd(dmul(dsqrt(one), dexp(dneg(one))), dmul(dsqrt(two), dexp(dneg(two))))
        total = dadd(total, dmul(gw, pair))
    return ddiv(dmul(dmul(D64_TWO, half), total), dsqrt(_PI))  # 1 / Gamma(3/2) = 2 / sqrt(pi)


@always_inline
def _argus_shape_of(whole: D64, chi: D64) -> D64:
    """argus' `law_log_shape` from `whole` = P(3/2, chi^2 / 2): 3 log chi - log(2 pi) / 2 - log Psi, Psi = whole / 2."""
    var psi = dmul(D64_HALF, whole)
    return dsub(dsub(dmul(_THREE, dlog(chi)), _LOG_SQRT_2PI), dlog(psi))


@always_inline
def _argus_side(x: D64, chi: D64, upper: Bool) -> D64:
    """argus' lower or `upper` tail inside the support, as an Apple kernel calls it (`_argus_tail_form`: the side and the case
    run-time words)."""
    return _argus_tail_form[True](x, chi, upper)


@always_inline
def _argus_tail_form[ONE_SITE: Bool](x: D64, chi: D64, upper: Bool) -> D64:
    """argus' tail inside the support, `_argus_tail_arm`, called as an Apple kernel calls it (ONE_SITE: once, the case's words read
    at run time) or as every other column does (once a case with the words written out). With T = chi^2 / 2 and
    Y = T (1 - x^2) the lower tail is P(Y < Y' < T) of the gamma law 3/2 over P(3/2, T): where the interval is over 1 long
    the difference of the upper tails (`far`); else from x^2 = 0.6 on the difference of the lower ones (`mid`); else the
    density by 16 Gauss-Legendre nodes (its one singular point, 0, is at least two thirds of the interval's length below it
    there). The same words both ways: checks/native_tests/one_site_forms.mojo."""
    var top = dmul(D64_HALF, dmul(chi, chi))
    var share = dmul(x, x)
    var width = dmul(top, share)
    var far = not upper and dgt(width, D64_ONE)  # Q(T - width) - Q(T)
    var mid = not upper and not far and dgt(dmul(dfrom_int(5), share), _THREE)  # P(T) - P(T (1 - x) (1 + x))
    comptime if ONE_SITE:
        return _argus_tail_arm(x, top, width, upper, far, mid)
    else:
        if upper:
            return _argus_tail_arm(x, top, width, True, False, False)
        if far:
            return _argus_tail_arm(x, top, width, False, True, False)
        if mid:
            return _argus_tail_arm(x, top, width, False, False, True)
        return _argus_tail_arm(x, top, width, False, False, False)


@always_inline
def _argus_tail_arm(x: D64, top: D64, width: D64, upper: Bool, far: Bool, mid: Bool) -> D64:
    """argus' tail, ONE BODY (lane w961; `_own`'s row and `_argus_mass` were the other columns' statements beside this one for an
    Apple kernel, and are deleted). The incomplete gamma function at 3/2 stands at one site (those statements named it up to
    six times; its censored kernel held it eight times, some 144,000 to 184,000 instructions each), and its turns are the
    reads: P(3/2, T), the law's whole mass, first; then the tail's own one or two. FEWER READS ON EVERY COLUMN, the same
    bits: the `mid` case read P(3/2, T) a second time, which is the first turn's word. `upper`, `far` and `mid` are
    compile-time words everywhere but in an Apple kernel: each call folds to its case, the turns' count with it."""
    var whole = D64_ZERO
    var one = D64_ZERO
    var two = D64_ZERO
    var turns = 3 if far else (2 if upper or mid else 1)
    for turn in range(turns):  # small-loop(the whole mass, then the tail's own reads)
        var at = top
        var high = False
        if turn == 1:
            at = dsub(top, width) if far else dmul(top, dmul(dsub(D64_ONE, x), dadd(D64_ONE, x)))
            high = far
        elif turn == 2:
            high = True
        var g = d_gamma_side(_THREE_HALVES, at, high)
        if turn == 0:
            whole = g
        elif turn == 1:
            one = g
        else:
            two = g
    if upper:
        return ddiv(one, whole)
    if far:
        return ddiv(dsub(one, two), whole)
    if mid:
        return ddiv(dsub(whole, one), whole)
    return ddiv(_argus_rule(top, width), whole)


# ================================================================ the maps of the beta law's odds


@always_inline
def _odds_of[DIST: Int](x: D64, s1: D64, s2: D64, mut u: D64, mut v: D64, mut level: D64, mut below: Bool) -> Bool:
    """The beta law's u and v = 1 - u of betaprime (odds x) and jf_skew_t (odds e^(2 asinh(x / sqrt(a + b)))): u = r / (1 + r). Or
    True where the odds near an end of the float64 range and the leading power of the tail there is the whole of it (lane w831:
    a small shape still has mass there): `level` is that power's logarithm, of the lower tail for `below`, else of the upper."""
    var r = x
    comptime if DIST == LAW_JF_SKEW_T:
        var l = dmul(D64_TWO, _asinh(ddiv(x, dsqrt(dadd(s1, s2)))))
        if dgt(dabs(l), _SIX_HUNDRED):
            below = dlt(l, D64_ZERO)
            level = d_beta_low_log(s1 if below else s2, s2 if below else s1, l if below else dneg(l))
            return True
        r = dexp(l)
    v = ddiv(D64_ONE, dadd(D64_ONE, r))
    u = ddiv(r, dadd(D64_ONE, r))
    return False


@always_inline
def _odds_end(level: D64, own: Bool, log: Bool) -> D64:
    """A tail, or for `log` its logarithm, from the leading power's logarithm `level` of itself (`own`) or of the other tail."""
    if own:
        return level if log else dexp(level)
    return sd_log1mexp(dneg(level)) if log else dneg(sd_expm1(level))


@always_inline
def _odds_tail[DIST: Int, UPPER: Bool, LOG: Bool](x: D64, s1: D64, s2: D64) -> D64:
    """A tail, or for LOG its logarithm, of betaprime and jf_skew_t: I_u(a, b) at `_odds_of`'s u."""
    var u = D64_ZERO
    var v = D64_ZERO
    var level = D64_ZERO
    var below = False
    if _odds_of[DIST](x, s1, s2, u, v, level, below):
        return _odds_end(level, below != UPPER, LOG)
    comptime if LOG:
        return d_log_beta_lower(s2, s1, v, u) if UPPER else d_log_beta_lower(s1, s2, u, v)
    else:
        return d_betaincc(s1, s2, u, v) if UPPER else d_betainc(s1, s2, u, v)


# ================================================================ the powers of 1 - x^2


def _is_round(dist: Int) -> Bool:
    """(compile time) The laws with a density (1 - x^2)^(a - 1) on [-1, 1]: rdist, a = c / 2, and semicircular, a = 3/2."""
    return dist == LAW_RDIST or dist == LAW_SEMICIRCULAR


@always_inline
def _round_ask[DIST: Int](x: D64, s1: D64, ask: Int) -> D64:
    """P(|X| > |x|) of a law of `_is_round` (D_BETA_VALUE), or its logarithm where it is below 1e-300 (D_BETA_FAR). Beyond |x| on one
    side I_u(a, a), u = (1 - |x|) / 2, is half of I_(1 - x^2)(a, 1/2). (Lane w868: u's own rounding was c / 2 last places of a far
    tail: 6e-11 of it at c = 1e6)"""
    var a = dmul(D64_HALF, s1) if DIST == LAW_RDIST else _THREE_HALVES
    return d_beta_half_ask(a, dmul(dsub(D64_ONE, x), dadd(D64_ONE, x)), dmul(x, x), ask)


@always_inline
def _round_log_tail[DIST: Int](x: D64, s1: D64, upper: Bool) -> D64:
    """The logarithm of the lower or `upper` tail of a law of `_is_round` inside its support, from the one tail beyond |x|: its own
    logarithm where that is the tail asked for (below 5e-301 half of `_round_ask`'s far one), else log1p of less it.
    BITS CHANGE (audit w953b, every column and the host together) in the last place: rdist's own tail was the logarithm of the
    two-sided one less log 2, with a second incomplete beta where that one is above 1/2, and semicircular's other tail was formed
    first as 1 less this one. One incomplete beta a value now, and one rounding less."""
    var own = dgt(x, D64_ZERO) == upper
    comptime if is_apple_gpu():
        var ask = D_BETA_VALUE
        for _ in range(2):  # small-loop(the tail, and its far logarithm at the same site)
            var word = _round_ask[DIST](x, s1, ask)
            if ask == D_BETA_FAR:
                return dsub(word, _LN2)
            var side = dmul(D64_HALF, word)
            if not own:
                return sd_log1p(dneg(side))
            if not dlt(side, _HALF_E_300):
                return dlog(side)
            ask = D_BETA_FAR
        return D64_NEG_INF  # (every path has answered)
    else:
        var side = dmul(D64_HALF, _round_ask[DIST](x, s1, D_BETA_VALUE))
        if not own:
            return sd_log1p(dneg(side))
        if not dlt(side, _HALF_E_300):
            return dlog(side)
        return dsub(_round_ask[DIST](x, s1, D_BETA_FAR), _LN2)


# ================================================================ the two-sided laws


def _is_two_sided(dist: Int) -> Bool:
    return dist == LAW_DGAMMA or dist == LAW_DWEIBULL or dist == LAW_GENNORM


@always_inline
def _two_sided_side[DIST: Int](x: D64, s1: D64, upper: Bool) -> D64:
    """The lower or `upper` tail of a two-sided law: half of P(|X| > |x|) beyond x, else half of 1 + P(|X| <= |x|)
    (`_two_sided_arm`)."""
    comptime if is_apple_gpu():
        return _two_sided_form[DIST, True](x, s1, upper)
    else:
        return _two_sided_form[DIST, False](x, s1, upper)


@always_inline
def _two_sided_form[DIST: Int, ONE_SITE: Bool](x: D64, s1: D64, upper: Bool) -> D64:
    """`_two_sided_side`'s body, `_two_sided_arm`, called as an Apple kernel calls it (ONE_SITE: once, the half a run-time word) or
    as every other column does (once a half with the word written out); the same words
    (checks/native_tests/one_site_forms.mojo)."""
    var r = dabs(x)
    var beyond = dgt(x, D64_ZERO) == upper or deq(x, D64_ZERO)
    comptime if ONE_SITE:
        return _two_sided_arm[DIST](r, s1, beyond)
    else:
        if beyond:
            return _two_sided_arm[DIST](r, s1, True)
        return _two_sided_arm[DIST](r, s1, False)


@always_inline
def _two_sided_arm[DIST: Int](r: D64, s1: D64, beyond: Bool) -> D64:
    """Half of P(|X| > r), r >= 0 (`beyond`), or half of 1 + P(|X| <= r), r > 0: ONE BODY (lane w961; `_side_tail` and
    `_side_rest` were the other columns' statements beside this one for an Apple kernel, and are deleted). The gamma law's P
    and Q, or the power, stand at one site with the half a word (core/contin_d64.mojo's module note, ONE SITE): a
    compile-time one everywhere but in an Apple kernel."""
    if beyond and deq(r, D64_ZERO):
        return dmul(D64_HALF, D64_ONE)  # (P(|X| > 0) is 1)
    var g: D64
    comptime if DIST == LAW_DGAMMA:
        g = d_gamma_side(s1, r, beyond)
    elif DIST == LAW_DWEIBULL:
        var e = dneg(_rate(s1, r))
        g = dexp(e) if beyond else dneg(sd_expm1(e))
    else:
        g = _gamma_tail_side[LAW_HALFGENNORM](r, s1, D64_ZERO, beyond)
    return dmul(D64_HALF, g) if beyond else dmul(D64_HALF, dadd(D64_ONE, g))


@always_inline
def _side_quantile[DIST: Int](p: D64, s1: D64) -> D64:
    """r with P(|X| > r) = 2 p, 0 < p <= 1/2."""
    var both = dmul(D64_TWO, p)
    comptime if DIST == LAW_DGAMMA:
        return d_gammainccinv(s1, both)
    elif DIST == LAW_DWEIBULL:
        var e = dneg(dlog(both))
        return _rate(ddiv(D64_ONE, s1), e) if dgt(e, D64_ZERO) else D64_ZERO
    else:
        return D64_ZERO if dge(both, D64_ONE) else _gamma_quantile[LAW_HALFGENNORM, True](both, s1, D64_ZERO)


# ================================================================ laws with tails of their own


@always_inline
def _alpha_upper(y: D64, a: D64) -> D64:
    """alpha's P(X > 1 / y): the normal mass of [a - y, a] over Phi(a); y phi(a - y / 2) / Phi(a) below 1e-8, where the rest is
    of the order y^2 beside it."""
    if dlt(y, _E_8):
        return dmul(y, dexp(dsub(d_norm_logpdf(dsub(a, dmul(D64_HALF, y))), d_log_ndtr(a))))
    return dexp(dsub(_log_normal_mass(dsub(a, y), a), d_log_ndtr(a)))


@always_inline
def _alpha_isf(p: D64, a: D64) -> D64:
    """x with P(X > x) = p <= 1/2: y = 1 / x from the normal quantile, or from the density at a where that is below 1e-8, then
    three Newton steps on the mass, whose relative error each squares."""
    var log_phi = d_log_ndtr(a)
    var y = dsub(a, _ndtri_log(dadd(sd_log1p(dneg(p)), log_phi)))
    if dlt(y, _E_8):
        y = dmul(p, dexp(dsub(log_phi, d_norm_logpdf(a))))
    for _ in range(3):  # small-loop(Newton steps of one scalar)
        y = dsub(y, dmul(dsub(_alpha_upper(y, a), p), dexp(dsub(log_phi, d_norm_logpdf(dsub(a, y))))))
    return ddiv(D64_ONE, y)


@always_inline
def _crystal_tail_mass(beta: D64, m: D64) -> D64:
    """The integral of crystalball's unnormalized density below -beta: (m / beta) e^(-beta^2 / 2) / (m - 1)."""
    return ddiv(dmul(ddiv(m, beta), dexp(dneg(dmul(D64_HALF, dmul(beta, beta))))), dsub(m, D64_ONE))


@always_inline
def _crystal_whole(beta: D64, m: D64) -> D64:
    """crystalball's normalizer: the tail's integral and sqrt(2 pi) Phi(beta)."""
    return dadd(_crystal_tail_mass(beta, m), dmul(_SQRT_2PI, sd_ndtr(beta)))


@always_inline
def _crystal_tail[UPPER: Bool](x: D64, beta: D64, m: D64) -> D64:
    var whole = _crystal_whole(beta, m)
    if dle(x, dneg(beta)):
        var u = ddiv(dmul(beta, dsub(dneg(beta), x)), m)
        var fall = dneg(dmul(dsub(m, D64_ONE), sd_log1p(u)))
        var tail = _crystal_tail_mass(beta, m)
        comptime if UPPER:
            # the normal part, and what of the power's lies above x: 1 less the lower tail had lost the digits of a law that is
            # nearly all below (lane w867)
            return ddiv(dadd(dmul(_SQRT_2PI, sd_ndtr(beta)), dmul(tail, dneg(sd_expm1(fall)))), whole)
        else:
            return dmul(ddiv(tail, whole), dexp(fall))
    comptime if UPPER:
        return ddiv(dmul(_SQRT_2PI, sd_ndtr(dneg(x))), whole)
    else:
        if dgt(x, D64_ZERO):
            return dsub(D64_ONE, ddiv(dmul(_SQRT_2PI, sd_ndtr(dneg(x))), whole))
        var mass = dexp(_log_normal_mass(dneg(beta), x))
        return ddiv(dadd(_crystal_tail_mass(beta, m), dmul(_SQRT_2PI, mass)), whole)


@always_inline
def _crystal_ppf(q: D64, beta: D64, m: D64) -> D64:
    """x with lower tail q <= 1/2."""
    var whole = _crystal_whole(beta, m)
    var tail = _crystal_tail_mass(beta, m)
    var target = dmul(q, whole)
    if dle(target, tail):
        var u = sd_expm1(ddiv(dlog(ddiv(tail, target)), dsub(m, D64_ONE)))
        return dneg(dadd(beta, ddiv(dmul(m, u), beta)))
    return sd_ndtri(dadd(sd_ndtr(dneg(beta)), ddiv(dsub(target, tail), _SQRT_2PI)))


@always_inline
def _crystal_isf(p: D64, beta: D64, m: D64) -> D64:
    """x with upper tail p <= 1/2: in the normal part, or, where the power's part holds more than 1 - p, from the share of that part
    above x (lane w867: from 1 - p it lost p's digits)."""
    var whole = _crystal_whole(beta, m)
    var z = ddiv(dmul(p, whole), _SQRT_2PI)
    var core = sd_ndtr(beta)
    if dlt(z, core):
        return dneg(sd_ndtri(z))
    var above = ddiv(dsub(dmul(p, whole), dmul(_SQRT_2PI, core)), _crystal_tail_mass(beta, m))
    var u = sd_expm1(dneg(ddiv(sd_log1p(dneg(above)), dsub(m, D64_ONE))))
    return dneg(dadd(beta, ddiv(dmul(m, u), beta)))


@always_inline
def _exponnorm_part(x: D64, h: D64) -> D64:
    """log(e^(h^2 / 2 - h x) Phi(x - h)), h = 1 / K: far below h by Mills' series, whose squares cancel by hand."""
    var t = dsub(x, h)
    if dlt(t, dneg(_THIRTY)):
        var w = dneg(t)
        return dadd(d_norm_logpdf(x), dsub(dlog(d_mills_series(w)), dlog(w)))
    return dadd(dmul(h, dsub(dmul(D64_HALF, h), x)), d_log_ndtr(t))


def _exponnorm_log_lower(x: D64, h: D64) -> D64:
    """log P(X <= x) of exponnorm, h = 1 / K. Phi(x) - e^(h^2 / 2 - h x) Phi(x - h) loses a factor K (1 + |x|) where that
    is large (above 4 here), so there it is formed of positive parts. Past x = h / 2, where the exponent is below 0:
    (Phi(x) - Phi(x - h)) + (1 - e^(..)) Phi(x - h). Up to it: P(X <= x) = int_0^inf phi(x - s) (1 - e^(-h s)) ds (by parts
    from the convolution) = phi(x) int e^(x s - s^2 / 2) (1 - e^(-h s)) s du at s = e^u: with |Im u| < pi / 4 the integrand
    is analytic and bounded, so the trapezoid rule of step 1 / 8 errs by e^(-2 pi 8 pi / 4) < 1e-17 of it; it falls as s^2
    to the left (e^-38 at 19 below the integrand's place 1 / (1 + |x|)) and doubly exponentially to the right."""
    return _exponnorm_log_lower_inlined(x, h)


@always_inline
def _exponnorm_log_lower_inlined(x: D64, h: D64) -> D64:
    """`_exponnorm_log_lower`'s body, for a loop's turns in an Apple kernel (`law_site_ask`; core/contin_d64.mojo's module note, ONE
    SITE)."""
    var span = dadd(D64_ONE, dabs(x))
    if dle(span, dmul(_FOUR, h)):
        var part = _exponnorm_part(x, h)
        if dlt(x, D64_ZERO):
            var head = d_log_ndtr(x)
            return dadd(head, sd_log1mexp(dsub(head, part)))
        return dlog(dmax(D64_ZERO, dsub(sd_ndtr(x), dexp(part))))
    if dgt(x, dmul(D64_HALF, h)):
        var below = dsub(x, h)
        var rest = dneg(sd_expm1(dmul(h, dsub(dmul(D64_HALF, h), x))))
        return dlog(dadd(dexp(_log_normal_mass(below, x)), dmul(rest, sd_ndtr(below))))
    var total = D64_ZERO
    for j in range(-152, 33):  # small-loop(the rule's fixed nodes)
        var s = ddiv(dexp(dmul(_EIGHTH, dfrom_int(j))), span)
        var fall = dexp(dmul(s, dsub(x, dmul(D64_HALF, s))))
        total = dadd(total, dmul(dmul(fall, dneg(sd_expm1(dneg(dmul(h, s))))), s))
    return dadd(d_norm_logpdf(x), dlog(dmul(_EIGHTH, total)))


@always_inline
def _wrap_ratio(c: D64) -> D64:
    """(1 + c) / (1 - c)."""
    return ddiv(dadd(D64_ONE, c), dsub(D64_ONE, c))


@always_inline
def _wrapcauchy_low(x: D64, c: D64) -> D64:
    """wrapcauchy's P(X <= x) for 0 <= x <= pi."""
    var t = ddiv(x, _TWO_PI)
    var s = dsinpi(t)
    return ddiv(_arc(dmul(_wrap_ratio(c), s), dmax(D64_ZERO, dcospi(t))), _PI)


@always_inline
def _breit_g(rho: D64) -> D64:
    """rho sqrt(rho^2 + 1), the square root of the product of the density's four poles."""
    return dmul(rho, dsqrt(dadd(D64_ONE, dmul(rho, rho))))


@always_inline
def _breit_s(rho: D64) -> D64:
    """sqrt(2 (g - rho^2)), g - rho^2 = rho / (sqrt(rho^2 + 1) + rho)."""
    return dsqrt(ddiv(dmul(D64_TWO, rho), dadd(dsqrt(dadd(D64_ONE, dmul(rho, rho))), rho)))


def breit_mean(rho: D64) -> D64:
    """rel_breitwigner's mean, closed (lane w866): over x^2 the density is a Cauchy law's about rho^2, so
    E x = k rho (pi / 2 + atan rho) / 2 with the density's constant k = 2 g s / (pi rho^2): sqrt(1 + rho^2) s (1 - atan(1 / rho) / pi)."""
    var h = dsqrt(dadd(D64_ONE, dmul(rho, rho)))
    var share = ddiv(datan_pos(ddiv(D64_ONE, rho)), _PI)
    return dmul(dmul(h, _breit_s(rho)), dsub(D64_ONE, share))


def breit_var(rho: D64) -> D64:
    """rel_breitwigner's variance, closed (lane w866): E x^2 = g = rho h, h = sqrt(1 + rho^2), by the residues of x^2 over the
    quartic at its two roots above the line; less the mean's square, with e = atan(1 / rho) / pi and s^2 = 2 rho / (h + rho),
    it is h rho (2 h e (2 - e) - 1 / (h + rho)) / (h + rho), whose two terms are 3/2 and 1 at a small rho and 4 / pi and
    1 / (2 rho) at a large one: no difference of two numbers near rho^2."""
    var h = dsqrt(dadd(D64_ONE, dmul(rho, rho)))
    var e = ddiv(datan_pos(ddiv(D64_ONE, rho)), _PI)
    var wide = dadd(h, rho)
    var inner = dsub(dmul(dmul(D64_TWO, dmul(h, e)), dsub(D64_TWO, e)), ddiv(D64_ONE, wide))
    return ddiv(dmul(dmul(h, rho), inner), wide)


def breit_entropy(rho: D64) -> D64:
    """rel_breitwigner's entropy, closed (lane w866): log(2 pi s) - 2 (s / p) atan(p / s), p = sqrt(2 (rho^2 + g)). The density is
    k rho^2 over the quartic Q, whose roots are +-a and their conjugates, a = (p + i s) / 2; the mean of log |x - conj a| under
    the law carried to the whole line is the sum of the residues at a and -conj a of log(x - conj a) / Q, which is analytic
    above the line: log(2 s sqrt g) / 2 - (s / (2 p)) atan(p / s), and log Q's mean is four times it. (The rule over the
    quantiles read the density at x(p) rounded to float64: 1e-10 of a peak one wide at rho = 1e6, 4e-11 of the entropy.)"""
    var s = _breit_s(rho)
    var p = dsqrt(dmul(D64_TWO, dadd(dmul(rho, rho), _breit_g(rho))))
    var turn = dmul(ddiv(s, p), datan_pos(ddiv(p, s)))
    return dsub(dlog(dmul(_TWO_PI, s)), dmul(D64_TWO, turn))


@always_inline
def _breit_rule[UPPER: Bool](x: D64, rho: D64) -> D64:
    """The mean of 1 / ((t^2 - rho^2)^2 + rho^2) over [0, x] (the integral is x times it), or for UPPER x^3 times the integral
    over [x, inf] (t = x / u), by 16 Gauss-Legendre nodes: the poles are at least twice the interval's half length from its
    middle where this is taken. (Lane w866: the upper one was divided by x^3 here, which is +inf from x = 5.6e102 on, and that
    tail 0 there. Lane w871: the lower one was multiplied by x here, before the law's constant: at rho = 1e6 the mean is 1e-24,
    the product a subnormal number from x = 2e-284 down, and the tail at 1e-300 held 1e-12 of itself; box round r41, its
    quantile there 8e-14 off.)"""
    var total = D64_ZERO
    for k in range(8):  # small-loop(the rule's pairs of nodes)
        var gx = D64_ZERO
        var gw = D64_ZERO
        gl16_at(k, gx, gw)
        for side in range(2):  # small-loop(the node above and below the middle)
            var u = dmul(D64_HALF, dadd(D64_ONE, gx if side == 0 else dneg(gx)))
            comptime if UPPER:
                var s = ddiv(dmul(rho, u), x)
                var one = dsub(D64_ONE, dmul(s, s))
                var two = ddiv(dmul(s, u), x)
                total = dadd(total, dmul(gw, ddiv(dmul(u, u), dadd(dmul(one, one), dmul(two, two)))))
            else:
                var t = dmul(x, u)
                var a = dmul(dsub(t, rho), dadd(t, rho))
                total = dadd(total, ddiv(gw, dadd(dmul(a, a), dmul(rho, rho))))
    var half = dmul(D64_HALF, total)
    return half


@always_inline
def _breit_tail[UPPER: Bool](x: D64, rho: D64) -> D64:
    """rel_breitwigner's tails at x > 0. With p = sqrt(2 (rho^2 + g)), g and s as `_breit_g` and `_breit_s`, the quartic is
    (x^2 + p x + g) (x^2 - p x + g) and
      F = (atan((2 x + p) / s) + atan((2 x - p) / s)) / pi + s log((x^2 + p x + g) / (x^2 - p x + g)) / (2 pi p),
    of which the tail on x's side of p / 2 is formed from the angles' complements. The poles stand at the distance sqrt(g) from 0:
    below half of it and from twice it up, where these terms cancel, that tail by `_breit_rule` (lane w831: the bounds were
    rho / 2 and 2 max(rho, 1), so at a small rho the upper tail between sqrt(rho) and 2 was one less a number next to 1)."""
    var g = _breit_g(rho)
    var s = _breit_s(rho)
    var whole = ddiv(dmul(D64_TWO, dmul(g, s)), _PI)  # one over the integral over [0, inf]
    var pole = dsqrt(g)
    if dge(x, dmul(D64_TWO, pole)):
        # whole times the rule over x^3, a factor 1 / x at a time: no partial product leaves the float64 range before the tail
        var back = ddiv(D64_ONE, x)
        var up = dmul(dmul(dmul(whole, back), dmul(_breit_rule[True](x, rho), back)), back)
        return up if UPPER else dsub(D64_ONE, up)
    if dle(x, dmul(D64_HALF, pole)):
        # the law's constant times the mean of the rule first, the density's size, then x: no partial product below the tail
        var low = dmul(x, dmul(whole, _breit_rule[False](x, rho)))
        return dsub(D64_ONE, low) if UPPER else low
    var p = dsqrt(dmul(D64_TWO, dadd(dmul(rho, rho), g)))
    var plus = dadd(dmul(D64_TWO, x), p)
    # 2 x - p from x - rho, p - 2 rho = s^2 / (p + 2 rho): beside a narrow peak their difference is the whole answer
    var square = dmul(s, s)
    var gap = dsub(dmul(D64_TWO, dsub(x, rho)), ddiv(square, dadd(p, dmul(D64_TWO, rho))))
    var far = _arc(s, plus)
    var near = _arc(s, dabs(gap))
    # x^2 + p x + g and x^2 - p x + g are ((2 x + p)^2 + s^2) / 4 and ((2 x - p)^2 + s^2) / 4
    var ratio = ddiv(dadd(dmul(plus, plus), square), dadd(dmul(gap, gap), square))
    var level = ddiv(dmul(s, dlog(ratio)), dmul(D64_TWO, p))
    if dlt(gap, D64_ZERO):
        var low = ddiv(dadd(dsub(near, far), level), _PI)
        return dsub(D64_ONE, low) if UPPER else low
    var up = ddiv(dsub(dadd(near, far), level), _PI)
    return up if UPPER else dsub(D64_ONE, up)


def _kolmogorov_low(x: D64) -> D64:
    """The limit law's P(X <= x) by its theta series sqrt(2 pi) / x sum e^(-(2 k - 1)^2 pi^2 / (8 x^2)) below 1, else the
    complement."""
    if dge(x, D64_ONE):
        return dsub(D64_ONE, sx_kolmogorov(x))
    var e = dneg(ddiv(ddiv(_THETA, x), x))
    var total = D64_ZERO
    for k in range(1, 6):  # small-loop(the series: its fifth term is below e^-90)
        var odd = 2 * k - 1
        total = dadd(total, dexp(dmul(dfrom_int(odd * odd), e)))
    return ddiv(dmul(_SQRT_2PI, total), x)


def _kolmogorov_log_density(x: D64) -> D64:
    """The derivative of `_kolmogorov_low`, its logarithm: from 1 up 8 x sum (-1)^(k-1) k^2 e^(-2 k^2 x^2); below, with
    c_k = (2 k - 1)^2 pi^2 / 8, sqrt(2 pi) / x^2 sum (2 c_k / x^2 - 1) e^(-c_k / x^2), its first exponential taken out."""
    var square = dmul(x, x)
    var total = D64_ZERO
    if dge(x, D64_ONE):
        for k in range(1, 7):  # small-loop(the series: its sixth term is below e^-70 of the first)
            var term = dmul(dfrom_int(k * k), dexp(dmul(dfrom_int(2 - 2 * k * k), square)))
            total = dadd(total, term) if (k & 1) != 0 else dsub(total, term)
        return dadd(dlog(dmul(dmul(dfrom_int(8), x), total)), dneg(dmul(D64_TWO, square)))
    var e = ddiv(ddiv(_THETA, x), x)
    if deq(e, D64_INF):
        return D64_NEG_INF
    for k in range(1, 6):  # small-loop(the series: its fifth term is below e^-98 of the first)
        var odd = 2 * k - 1
        var weight = dsub(dmul(D64_TWO, dmul(dfrom_int(odd * odd), e)), D64_ONE)
        total = dadd(total, dmul(weight, dexp(dmul(dfrom_int(1 - odd * odd), e))))
    return dsub(dadd(dlog(dmul(_SQRT_2PI, total)), dneg(e)), dmul(D64_TWO, dlog(x)))


@always_inline
def _tukey_ppf(p: D64, lam: D64) -> D64:
    """The quantile (p^lam - (1 - p)^lam) / lam, log(p / (1 - p)) at 0, p <= 1/2: (1 - p)^lam expm1(lam logit p) / lam."""
    var l = sd_logit(p)
    if deq(lam, D64_ZERO):
        return l
    var head = ddiv(sd_expm1(dmul(lam, l)), lam)
    return dmul(dexp(dmul(lam, sd_log1p(dneg(p)))), head)


@always_inline
def _tukey_log_sparsity(l: D64, lam: D64) -> D64:
    """log(p^(lam - 1) + (1 - p)^(lam - 1)) at p = e^l <= 1/2, the logarithm of the quantile's slope: from l, so a p below
    the float64 range keeps it."""
    var r = dsub(lam, D64_ONE)
    return sd_logaddexp(dmul(r, l), dmul(r, sd_log1p(dneg(dexp(l)))))


@always_inline
def _tukey_gap[END: Bool](l: D64, lam: D64) -> D64:
    """The quantile at p = e^l <= 1/2, lam not 0: (1 - p)^lam expm1(lam logit p) / lam; for END what it stands above the lower
    end -1 / lam of a positive lam, (p^lam - expm1(lam log(1 - p))) / lam, two terms above 0. Both from l: e^l may be 0."""
    var rest = sd_log1p(dneg(dexp(l)))
    comptime if END:
        return ddiv(dsub(dexp(dmul(lam, l)), sd_expm1(dmul(lam, rest))), lam)
    else:
        return dmul(dexp(dmul(lam, rest)), ddiv(sd_expm1(dmul(lam, dsub(l, rest))), lam))


def _tukey_solve[END: Bool](goal: D64, lam: D64) -> D64:
    """l = log p with `_tukey_gap`[END](l) = goal (x < 0 itself, or for END x less the lower end, above 0): Newton's steps over
    l on log(1 + lam Q), Q the quantile, which is next to a line in l in a far tail (p^lam leads it) and next to lam Q at a
    small lam, held in a bracket that grows downwards from log(1/2) with no floor: the tail below e^-690 has its logarithm
    (lane w866: it was answered 0, and the steps on Q itself moved 1 / |lam| each from below a far root, 200 of them not
    reaching it at lam = -10). For END 1 + lam Q is lam times the gap."""
    var hi = dneg(_LN2)
    var step = D64_ONE
    var lo = dsub(hi, step)
    var level = D64_ZERO
    comptime if not END:
        level = sd_log1p(dmul(lam, goal))
    for _ in range(_DOUBLINGS):  # small-loop(the bracket's doublings: ten to the end of the float64 range of p)
        if dlt(_tukey_gap[END](lo, lam), goal):
            break
        hi = lo
        step = dmul(D64_TWO, step)
        lo = dsub(lo, step)
    var l = dmul(D64_HALF, dadd(lo, hi))
    for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var value = _tukey_gap[END](l, lam)
        if dgt(value, goal):
            hi = l
        else:
            lo = l
        # one over the quantile's slope in l, p (p^(lam - 1) + (1 - p)^(lam - 1))
        var flat = dexp(dneg(dadd(l, _tukey_log_sparsity(l, lam))))
        var next_: D64
        comptime if END:
            next_ = dsub(l, dmul(dmul(value, flat), dlog(ddiv(value, goal))))
        else:
            var turned = dmul(lam, value)
            next_ = dsub(l, dmul(dsub(sd_log1p(turned), level), ddiv(dmul(dadd(D64_ONE, turned), flat), lam)))
        if not (dgt(next_, lo) and dlt(next_, hi)):
            next_ = dmul(D64_HALF, dadd(lo, hi))
            if not (dgt(next_, lo) and dlt(next_, hi)):
                break
            l = next_
            continue
        var d = dabs(dsub(next_, l))
        l = next_
        if dle(d, _E_9):
            break
    return l


def _tukey_log_low(ax: D64, lam: D64) -> D64:
    """log P(X <= -ax) of tukeylambda, lam not 0, ax >= 0: log(1/2) at 0, -inf at the support's end and past it. In the
    half of a positive lam's support beside its end the tail hangs on the gap 1 / lam - ax, which is formed there without
    rounding (lane w866: from x itself the uniform law's tail a millionth from its end held 1e-10 of itself). One compare
    per call chooses; a lam below 0 has no end and never takes it."""
    if dge(dmul(lam, ax), D64_HALF):
        var gap = dsub(ddiv(D64_ONE, lam), ax)
        if not dgt(gap, D64_ZERO):
            return D64_NEG_INF
        return _tukey_solve[True](gap, lam)
    if deq(ax, D64_ZERO):
        return dneg(_LN2)
    return _tukey_solve[False](dneg(ax), lam)


@always_inline
def _trapezoid_height(c: D64, d: D64) -> D64:
    """2 / (1 + d - c)."""
    return ddiv(D64_TWO, dadd(dsub(d, c), D64_ONE))


def _trapezoid_low(x: D64, c: D64, d: D64) -> D64:
    """The lower tail inside [0, 1]; the upper one is the lower one of 1 - x at 1 - d, 1 - c."""
    var h = _trapezoid_height(c, d)
    if dlt(x, c):
        return ddiv(dmul(dmul(D64_HALF, h), dmul(x, x)), c)
    if dle(x, d):
        return dmul(h, dsub(x, dmul(D64_HALF, c)))
    var y = dsub(D64_ONE, x)
    return dsub(D64_ONE, ddiv(dmul(dmul(D64_HALF, h), dmul(y, y)), dsub(D64_ONE, d)))


def _trapezoid_quantile[UPPER: Bool](q: D64, c: D64, d: D64) -> D64:
    """x with the lower (or UPPER) tail q, from the end x is beside: over the upper tail's own mirror, 1 less a quantile near 1, the
    corner at 0 had lost its digits (lane w868)."""
    var h = _trapezoid_height(c, d)
    var other = dsub(D64_ONE, q)
    var below = other if UPPER else q
    var above = q if UPPER else other
    if dlt(below, dmul(dmul(D64_HALF, h), c)):
        return dsqrt(ddiv(dmul(D64_TWO, dmul(below, c)), h))
    var e = dsub(D64_ONE, d)
    if dlt(above, dmul(dmul(D64_HALF, h), e)):
        return dsub(D64_ONE, dsqrt(ddiv(dmul(D64_TWO, dmul(above, e)), h)))
    return dadd(ddiv(below, h), dmul(D64_HALF, c))


# ================================================================ the tails


def _own[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64) -> D64:
    """The lower or UPPER tail inside the support of a row of this file that has no hazard and is no delegate."""
    comptime if _is_cut(DIST):
        return dexp(_cut_log_tail[DIST, UPPER](x, s1, s2, s3))
    elif _is_gamma_map(DIST):
        return _gamma_tail[DIST, UPPER](x, s1, s2)
    elif _is_two_sided(DIST):
        return _two_sided_side[DIST](x, s1, UPPER)
    elif DIST == LAW_ALPHA:
        var y = ddiv(D64_ONE, x)
        if deq(y, D64_INF):
            return D64_ONE if UPPER else D64_ZERO
        comptime if UPPER:
            return _alpha_upper(y, s1)
        else:
            # a - 1 / x with the rounding of the quotient given back, whose last place a steep tail multiplies by a - 1 / x and by 1 / x
            # (lane w867: 3e-12 of it at a = 1000)
            var at = dsub(dsub(s1, y), ddiv(dfma(dneg(y), x, D64_ONE), x))
            return dexp(dsub(d_log_ndtr(at), d_log_ndtr(s1)))
    elif DIST == LAW_ANGLIT:
        var t = ddiv(x, _PI)
        var s = dsinpi(dsub(_QUARTER, t) if UPPER else dadd(_QUARTER, t))
        return dmul(s, s)
    elif DIST == LAW_ARCSINE:
        var y = dsub(D64_ONE, x)
        return ddiv(dmul(D64_TWO, _arc(dsqrt(y if UPPER else x), dsqrt(x if UPPER else y))), _PI)
    elif DIST == LAW_ARGUS and is_apple_gpu():
        return _argus_tail_form[True](x, s1, UPPER)
    elif DIST == LAW_ARGUS:
        return _argus_tail_form[False](x, s1, UPPER)  # (the one body, `_argus_tail_arm`, its case a compile-time word)
    elif DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
        return _odds_tail[DIST, UPPER, False](x, s1, s2)
    elif DIST == LAW_BRADFORD:
        var whole = sd_log1p(s1)
        comptime if UPPER:
            return ddiv(sd_log1p(ddiv(dmul(s1, dsub(D64_ONE, x)), dadd(D64_ONE, dmul(s1, x)))), whole)
        else:
            return ddiv(sd_log1p(dmul(s1, x)), whole)
    elif DIST == LAW_COSINE:
        var t = dneg(x) if UPPER else x
        if dgt(t, D64_ZERO):
            return dsub(D64_ONE, ddiv(_less_sine(dadd(dsub(_PI, t), _PI_LOW)), _TWO_PI))
        return ddiv(_less_sine(dadd(dadd(_PI, t), _PI_LOW)), _TWO_PI)
    elif DIST == LAW_CRYSTALBALL:
        return _crystal_tail[UPPER](x, s1, s2)
    elif DIST == LAW_EXPONNORM:
        comptime if UPPER:
            return dadd(sd_ndtr(dneg(x)), dexp(_exponnorm_part(x, ddiv(D64_ONE, s1))))
        else:
            return dexp(_exponnorm_log_lower(x, ddiv(D64_ONE, s1)))
    elif DIST == LAW_FATIGUELIFE:
        var z = ddiv(dmul(D64_TWO, _sinh(dmul(D64_HALF, dlog(x)))), s1)
        return sd_ndtr(dneg(z) if UPPER else z)
    elif DIST == LAW_FOLDCAUCHY:
        # the angles of x - c and x + c add to the angle of 2 x beside 1 + c^2 - x^2
        var down = dadd(D64_ONE, dmul(dsub(s1, x), dadd(s1, x)))
        var up = dadd(_cauchy_low(dsub(s1, x)), _cauchy_low(dneg(dadd(x, s1))))
        comptime if UPPER:
            return up
        else:
            if dgt(down, D64_ZERO):
                return ddiv(datan_pos(ddiv(dmul(D64_TWO, x), down)), _PI)
            return dsub(D64_ONE, up)
    elif DIST == LAW_FOLDNORM:
        comptime if UPPER:
            return dadd(sd_ndtr(dsub(s1, x)), sd_ndtr(dneg(dadd(x, s1))))
        else:
            # near 0 by the middle and half the width themselves: x + c and x - c round x away (an x of 1e-10 to 6e-7)
            if _is_narrow(s1, x):
                return dexp(_log_narrow_mass(s1, x))
            return dexp(_log_normal_mass(dneg(dadd(x, s1)), dsub(x, s1)))
    elif DIST == LAW_HYPSECANT:
        var a = datan_pos(dexp(dneg(dabs(x))))
        var far = ddiv(dmul(D64_TWO, a), _PI)
        return far if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, far)
    elif DIST == LAW_KSTWOBIGN:
        return sx_kolmogorov(x) if UPPER else _kolmogorov_low(x)
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        var square = dmul(s1, s1)
        var below = ddiv(square, dadd(D64_ONE, square))
        var above = ddiv(D64_ONE, dadd(D64_ONE, square))
        # the side of 0 that x is on, and the mass between 0 and x: each tail a sum of positive terms (lane w868: at kappa = 1e-3
        # the lower tail at 0 is 1e-6, and 1 less the upper one had ten digits)
        if dlt(x, D64_ZERO):
            var t = ddiv(x, s1)
            return dadd(above, dmul(below, dneg(sd_expm1(t)))) if UPPER else dmul(below, dexp(t))
        var t = dneg(dmul(s1, x))
        return dmul(above, dexp(t)) if UPPER else dadd(below, dmul(above, dneg(sd_expm1(t))))
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        var y = dneg(x) if DIST == LAW_LEVY_L else x
        comptime if UPPER == (DIST == LAW_LEVY):
            return sd_erf(ddiv(D64_ONE, dsqrt(dmul(D64_TWO, y))))
        else:
            return d_normal_sf2(ddiv(D64_ONE, dsqrt(y)))
    elif DIST == LAW_LOGUNIFORM:
        return ddiv(_log_ratio(s2, x) if UPPER else _log_ratio(x, s1), _log_ratio(s2, s1))
    elif DIST == LAW_MOYAL:
        if dlt(x, dneg(_SIX_HUNDRED)):
            return D64_ONE if UPPER else D64_ZERO
        var z = dexp(dneg(dmul(D64_HALF, x)))
        return sd_erf(ddiv(z, _SQRT2)) if UPPER else d_normal_sf2(z)
    elif _is_round(DIST):
        var side = dmul(D64_HALF, _round_ask[DIST](x, s1, D_BETA_VALUE))
        return side if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, side)
    elif DIST == LAW_REL_BREITWIGNER:
        return _breit_tail[UPPER](x, s1)
    elif DIST == LAW_SKEWCAUCHY:
        var wide = dadd(D64_ONE, s1) if dgt(x, D64_ZERO) else dsub(D64_ONE, s1)
        var far = dmul(wide, _cauchy_low(dneg(ddiv(dabs(x), wide))))
        return far if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, far)
    elif DIST == LAW_TRAPEZOID:
        comptime if UPPER:
            return _trapezoid_low(dsub(D64_ONE, x), dsub(D64_ONE, s2), dsub(D64_ONE, s1))
        else:
            return _trapezoid_low(x, s1, s2)
    elif DIST == LAW_TUKEYLAMBDA:
        if deq(s1, D64_ZERO):  # the logistic law
            return sd_expit(dneg(x) if UPPER else x)
        var far = dexp(_tukey_log_low(dabs(x), s1))
        return far if dgt(x, D64_ZERO) == UPPER else dsub(D64_ONE, far)
    else:
        comptime assert DIST == LAW_WRAPCAUCHY, "a law without a tail"
        var y = dadd(dsub(_TWO_PI, x), dmul(D64_TWO, _PI_LOW))
        var high = dgt(x, y)
        var side = _wrapcauchy_low(y if high else x, s1)
        return side if high == UPPER else dsub(D64_ONE, side)


@always_inline
def _rice_low_log(x: D64, b: D64) -> D64:
    """log of rice's lower tail at an x below 1e-150, where it is x^2 / 2 e^(-b^2 / 2) to rounding: ncx2's at x^2, from x itself."""
    return dsub(dsub(dmul(D64_TWO, dlog(x)), _LN2), dmul(D64_HALF, dmul(b, b)))


def _tail_is_a_logarithm(dist: Int) -> Bool:
    """(compile time) The integral's own form is the logarithm of the tail (`_integral_log_tail`)."""
    return (dist == LAW_NORMINVGAUSS or dist == LAW_GENINVGAUSS or dist == LAW_GENHYPERBOLIC or dist == LAW_GAUSSHYPER
            or dist == LAW_DPARETO_LOGNORM or dist == LAW_STUDENTIZED_RANGE)


@always_inline
def _gauss_beside_zero(x: D64, a: D64) -> Bool:
    """gausshyper's upper tail is one less the lower one. (Lane w866) beside 0 the mirror's 1 - x has rounded x away: below a / 1024
    that costs 1e-13 of the lower tail and from 1e-16 down all of it (a small a piles the law there: the upper tail at 1e-300 was
    1 for 0.57); one less the lower tail holds 1e-16 of it. One compare per value."""
    return dlt(x, dmul(a, _GAUSS_NEAR))


def _integral_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """The logarithm of a tail inside the support (core/contin_laws_integral.mojo): each lower tail that is a mirror's upper one is
    taken there."""
    return _integral_log_side[DIST](x, s1, s2, s3, s4, UPPER)


@always_inline
def _integral_log_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`_integral_log_tail` with the side a word (core/contin_d64.mojo's module note, ONE SITE): a compile-time one but in an Apple
    kernel."""
    comptime if DIST == LAW_NORMINVGAUSS:
        # genhyperbolic at p = -1/2
        return mix_log_upper(x if upper else dneg(x), dneg(D64_HALF), s1, s2 if upper else dneg(s2))
    elif DIST == LAW_GENHYPERBOLIC:
        return mix_log_upper(x if upper else dneg(x), s1, s2, s3 if upper else dneg(s3))
    elif DIST == LAW_GENINVGAUSS:
        return gig_log_upper(x if upper else ddiv(D64_ONE, x), s1 if upper else dneg(s1), s2)
    elif DIST == LAW_GAUSSHYPER:
        comptime if is_apple_gpu():
            # (audit w953c: the integral up to the point and the whole one, of the law or of its mirror, are turns at one site)
            var near = upper and _gauss_beside_zero(x, s1)
            var turned = upper and not near
            var two = gauss_log_two_one(dsub(D64_ONE, x) if turned else x, s2 if turned else s1, s1 if turned else s2, s3,
                                        gauss_mirror(s4) if turned else s4)
            return sd_log1mexp(dsub(two[1], two[0])) if near else dsub(two[0], two[1])
        else:
            if upper:
                if _gauss_beside_zero(x, s1):
                    var whole = gauss_log_lower(D64_ONE, s1, s2, s3, s4)
                    return sd_log1mexp(dsub(whole, gauss_log_lower(x, s1, s2, s3, s4)))
                var z = gauss_mirror(s4)
                return dsub(gauss_log_lower(dsub(D64_ONE, x), s2, s1, s3, z), gauss_log_lower(D64_ONE, s2, s1, s3, z))
            else:
                return dsub(gauss_log_lower(x, s1, s2, s3, s4), gauss_log_lower(D64_ONE, s1, s2, s3, s4))
    elif DIST == LAW_DPARETO_LOGNORM:
        return pareto_lognorm_log_tail(dlog(x), s1, s2, s3, s4, upper)
    else:
        comptime assert DIST == LAW_STUDENTIZED_RANGE, "a law without a tail"
        var alone = LoneWorker()
        if upper:
            return range_log[LT_STUDENT_SF](x, s1, s2, alone)
        return range_log[LT_STUDENT_CDF](x, s1, s2, alone)


def _integral_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """A tail inside the support of a row from LAW_INTEGRAL_FIRST on."""
    return _integral_side[DIST](x, s1, s2, s3, s4, UPPER)


@always_inline
def _integral_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`_integral_tail` with the side a word, as `_integral_log_side`."""
    comptime if _tail_is_a_logarithm(DIST):
        return dmin(D64_ONE, dexp(_integral_log_side[DIST](x, s1, s2, s3, s4, upper)))
    elif DIST == LAW_IRWINHALL:
        return irwin_low(dsub(s1, x) if upper else x, s1)
    elif DIST == LAW_KSONE:
        return ksone_tail(x, s1, upper)
    elif DIST == LAW_KSTWO:
        return kstwo_tail(x, s1, upper)
    elif DIST == LAW_LANDAU:
        return landau_tail(x, upper)
    else:
        return stable_tail(x, s1, s2, s3, upper)


def _one_site(dist: Int) -> Bool:
    """(compile time) The laws whose tail an Apple kernel holds once with the side a run-time word (core/contin_d64.mojo's module
    note, ONE SITE): the integrals; rice, whose tail is ncx2's; and (lane w953 round 5) the two-sided laws (dgamma, dweibull,
    gennorm: `_two_sided_side`) and argus (`_argus_side`)."""
    return dist >= LAW_INTEGRAL_FIRST or dist == LAW_RICE or _is_two_sided(dist) or dist == LAW_ARGUS


@always_inline
def law_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`law_tail` with the side a word: a law without a one-site form, and every law but in an Apple kernel, is the call of that
    side (a compile-time side folds to it)."""
    comptime if DIST < CONT_COUNT:
        return cont_tail_side[DIST](x, s1, s2, s3, upper)
    elif is_apple_gpu() and _one_site(DIST):
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
        return _inside_side[DIST](x, s1, s2, s3, s4, upper)
    elif is_apple_gpu() and _is_gamma_map(DIST):
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
        return _gamma_tail_side[DIST](x, s1, s2, upper)
    elif is_apple_gpu() and _is_cut(DIST):
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
        return dexp(_cut_log_side[DIST](x, s1, s2, s3, upper))  # (`_own`'s row, the side a word: lane w953 round 5)
    else:
        return law_tail[DIST, True](x, s1, s2, s3, s4) if upper else law_tail[DIST, False](x, s1, s2, s3, s4)


@always_inline
def _inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`law_tail` of a law of `_one_site` inside its support."""
    comptime if DIST >= LAW_INTEGRAL_FIRST:
        return _integral_side[DIST](x, s1, s2, s3, s4, upper)
    elif _is_two_sided(DIST):
        return _two_sided_side[DIST](x, s1, upper)
    elif DIST == LAW_ARGUS:
        return _argus_side(x, s1, upper)
    else:
        comptime assert DIST == LAW_RICE, "a law without a one-site tail"
        if not upper and dlt(x, _E_150):  # (`law_tail`'s first case)
            return dexp(_rice_low_log(x, s1))
        return cont_tail_side[CONT_NCX2](dmul(x, x), D64_TWO, dmul(s1, s1), s3, upper)


def law_tail_is_log(dist: Int) -> Bool:
    """(compile time) The laws whose tail is formed as its logarithm: a caller in an Apple kernel that reads tails and their
    logarithms holds the integral once (`law_tail_or_log`; x_prep/stats_censored.mojo, audit w953c)."""
    return _tail_is_a_logarithm(dist)


@always_inline
def law_tail_or_log[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool, log: Bool) -> D64:
    """Of a law of `law_tail_is_log`, in an Apple kernel, at one site: `law_tail_side` at any x, or for `log` the logarithm of that
    tail inside the support as its integral gives it (`law_log_is_high` says when the other tail has the digits)."""
    if not log:
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
    var v = _integral_log_side[DIST](x, s1, s2, s3, s4, upper)
    return v if log else dmin(D64_ONE, dexp(v))


def law_far_is_tail(dist: Int) -> Bool:
    """(compile time) The laws of `law_log_is_of_tail` whose far logarithm reads the parts its tail is made of: a caller in an Apple
    kernel that reads both holds them once (`law_tail_far`). pearson3 too (lane w961: the gamma law and its expansion,
    `_gamma_tail_far`)."""
    return dist == LAW_KSTWO or dist == LAW_PEARSON3


@always_inline
def law_tail_far[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, upper: Bool, far: Bool) -> D64:
    """Of a law of `law_far_is_tail`, in an Apple kernel, at one site: `law_tail_side` at any x, or for `far` the logarithm of that tail
    where `law_tail_is_lost` says that it has left the float64 range (`_far_log_tail`; pearson3's `_gamma_own_log`)."""
    comptime assert DIST == LAW_KSTWO or DIST == LAW_PEARSON3, "a law whose far logarithm is its own"
    if not far:
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if upper else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_ONE
    comptime if DIST == LAW_KSTWO:
        return kstwo_ask(x, s1, upper, far)
    else:
        return _gamma_tail_far[DIST](x, s1, s2, upper, far)


@always_inline
def law_tail_is_lost(v: D64) -> Bool:
    """`law_log_of_tail`'s rule: the logarithm of the tail v is the far one."""
    return not dgt(v, _E_300)


@always_inline
def law_log_is_high(v: D64) -> Bool:
    """The logarithm of a tail above one half: it is read from the other one's (`law_log_beside`)."""
    return dgt(v, dneg(_LN2))


@always_inline
def law_log_beside(v: D64) -> D64:
    """The logarithm of a tail from the other one's logarithm v."""
    return sd_log1p(dneg(dmin(D64_ONE, dexp(v))))


@always_inline
def _log_inside_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`law_log_tail` of a law of `_one_site` inside its support, in an Apple kernel: the tail asked for, and where it is above 1/2
    the other one, are two turns at one site."""
    var side = upper
    var other = False
    var v = D64_ZERO
    comptime if _tail_is_a_logarithm(DIST):
        for _ in range(2):  # small-loop(two tails of one value)
            v = _integral_log_side[DIST](x, s1, s2, s3, s4, side)
            if other or not law_log_is_high(v):
                break
            other = True
            side = not upper
        return law_log_beside(v) if other else v
    else:
        for _ in range(2):  # small-loop(two tails of one value)
            v = _inside_side[DIST](x, s1, s2, s3, s4, side)
            if other or not dgt(v, D64_HALF):
                break
            other = True
            side = not upper
        return law_log_of_tail[DIST](v, other, x, s1, s2, s3, side)


def law_log_is_of_tail(dist: Int) -> Bool:
    """(compile time) The laws whose logarithm is read from the tail's value (`law_log_of_tail`): a caller in an Apple kernel that
    reads both holds the tail once (x_prep/stats_censored.mojo; the laws of the incomplete beta are `law_has_beta`'s)."""
    return (dist == CONT_NCX2 or dist == LAW_PEARSON3 or (_one_site(dist) and not _tail_is_a_logarithm(dist))
            or _log_is_of_own(dist))


def _log_is_of_own(dist: Int) -> Bool:
    """(compile time) The rows that `law_log_tail`'s last branch answers, dweibull's apart: the tail's own logarithm up to one half,
    log1p of the other tail above, `_far_log_tail` below 1e-300 (audit w953b)."""
    if dist < CONT_COUNT or dist >= LAW_INTEGRAL_FIRST or _side(dist) != 0 or _is_gamma_map(dist) or _is_cut(dist):
        return False
    if law_has_beta(dist) or dist == LAW_RICE or dist == LAW_DWEIBULL:
        return False
    if dist == LAW_GIBRAT or dist == LAW_WALD or dist == LAW_RECIPINVGAUSS or dist == LAW_FATIGUELIFE:
        return False
    return not (dist == LAW_EXPONNORM or dist == LAW_LEVY or dist == LAW_LEVY_L or dist == LAW_MOYAL)


@always_inline
def law_log_of_tail[DIST: Int](v: D64, other: Bool, x: D64, s1: D64, s2: D64, s3: D64, side: Bool) -> D64:
    """The logarithm asked for, of a law of `law_log_is_of_tail` inside its support, from the tail v of `side` that was read last:
    that tail's own, or for `other` log1p of less it."""
    comptime if DIST < CONT_COUNT:
        return _log_of_tail[DIST](v, other, x, s1, s2, s3, side)
    else:
        if other:
            return sd_log1p(dneg(v))
        comptime if DIST == LAW_DWEIBULL:
            # (`law_log_tail`'s own statement for a tail up to one half: the hazard itself, at any depth)
            return dneg(dadd(_LN2, _rate(s1, dabs(x)))) if not deq(x, D64_ZERO) else dneg(_LN2)
        else:
            if dgt(v, _E_300):
                return dlog(v)
            comptime if DIST == LAW_RICE:
                if not side and dlt(x, _E_150):  # (`_far_log_tail`'s row)
                    return _rice_low_log(x, s1)
                # (ncx2's logarithm at x^2 from the tail it is of, which is v: `cont_log_tail` would form it again)
                var square = dmul(x, x)
                if deq(square, D64_INF):
                    return D64_NEG_INF
                return _log_of_tail[CONT_NCX2](v, False, square, D64_TWO, dmul(s1, s1), D64_ZERO, side)
            elif DIST == LAW_PEARSON3:
                return _gamma_own_log[DIST](x, s1, s2, side)
            elif _far_is_even(DIST):
                return _far_log_tail[DIST, True](x, v, s1, s2, s3)
            else:
                return _far_log_tail[DIST, True](x, v, s1, s2, s3) if side else _far_log_tail[DIST, False](x, v, s1, s2, s3)


def _far_is_even(dist: Int) -> Bool:
    """(compile time) The laws whose `_far_log_tail` is one statement for both sides (the tail beyond |x|): a caller with the side a
    run-time word names it once (lane w953 round 5: dgamma's and gennorm's censored kernels held the gamma law's logarithm twice)."""
    return (dist == LAW_HYPSECANT or dist == LAW_VONMISES_LINE or dist == LAW_DGAMMA or dist == LAW_GENNORM
            or dist == LAW_TUKEYLAMBDA)


def law_has_beta(dist: Int) -> Bool:
    """(compile time) The further laws whose tails hold the incomplete beta, and whose reads in an Apple kernel are the asks of
    `law_beta_ask`: nct, ncf, betaprime, jf_skew_t, rdist and semicircular (audit w953b)."""
    return ((dist < CONT_COUNT and cont_has_beta(dist)) or dist == LAW_BETAPRIME or dist == LAW_JF_SKEW_T or _is_round(dist))


@always_inline
def law_beta_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, norm: D64, side: Bool, asked: Bool, log: Bool, ask: Int,
                            mut done: Bool) -> D64:
    """A law of `law_has_beta` in an Apple kernel, ONE SITE for what a caller reads of it at x (core/contin_d64.mojo's module note;
    `norm` nct's second word of `nct_norms`, which the other laws do not read):
      D_BETA_VALUE  its lower or upper (`side`) tail, at any x (`law_tail`); for `log` the tail of `side` that the logarithm of the
                    tail `asked` is read from, inside the support (`law_log_tail`);
      D_BETA_FAR    the logarithm of the tail of `side` where it is below 1e-300;
      D_BETA_FRONT  ncf's log density (`cont_logpdf`).
    `done` where the word is the logarithm asked for already (jf_skew_t's leading power). The betaprime and jf_skew_t logarithm
    is `d_log_beta_lower`'s of the tail asked for, so both its reads are of the shapes in that tail's order."""
    if ask == D_BETA_VALUE and not log:
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if side else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if side else D64_ONE
    comptime if DIST < CONT_COUNT:
        return cont_beta_ask[DIST, True](x, s1, s2, s3, side, ask, norm)
    elif _is_round(DIST):
        var word = _round_ask[DIST](x, s1, ask)
        if ask == D_BETA_FAR:
            return dsub(word, _LN2)
        var beyond = dmul(D64_HALF, word)
        return beyond if dgt(x, D64_ZERO) == side else dsub(D64_ONE, beyond)
    else:
        var u = D64_ZERO
        var v = D64_ZERO
        var level = D64_ZERO
        var below = False
        if _odds_of[DIST](x, s1, s2, u, v, level, below):
            done = log
            return _odds_end(level, below != (asked if log else side), log)
        var turned = log and asked
        return d_beta_ask(s2 if turned else s1, s1 if turned else s2, v if turned else u, u if turned else v,
                          side != turned, ask)


@always_inline
def law_beta_other[DIST: Int](x: D64, asked: Bool) -> Bool:
    """Whether the logarithm of the tail `asked` of a law of `law_has_beta` is read from the other one from the start: rdist and
    semicircular, whose one incomplete beta is the tail beyond |x| (`_round_log_tail`)."""
    comptime if _is_round(DIST):
        return dgt(x, D64_ZERO) != asked
    else:
        return False


@always_inline
def law_beta_is_far[DIST: Int](v: D64, other: Bool) -> Bool:
    """Whether the tail v that a logarithm of a law of `law_has_beta` was read from is followed by its far logarithm: the rules of
    `cont_log_tail`, `d_log_beta_lower` and `_round_log_tail`."""
    comptime if DIST < CONT_COUNT:
        return dlt(v, _E_300)
    elif _is_round(DIST):
        return not other and dlt(v, _HALF_E_300)
    else:
        return not other and dle(v, _E_300)


def law_has_site(dist: Int) -> Bool:
    """(compile time) The laws whose reads in an Apple kernel are the asks of `law_site_ask` (lane w953 round 5): von Mises (the
    wrapped law and the one on [-pi, pi]), truncnorm and exponnorm. Each read of such a law named a large routine again (I_0, some
    438,000 instructions a site; the normal mass, 182,000; exponnorm's lower tail, 362,000)."""
    return dist == CONT_VONMISES or dist == LAW_VONMISES_LINE or dist == CONT_TRUNCNORM or dist == LAW_EXPONNORM


def law_has_word(dist: Int) -> Bool:
    """(compile time) Those of them whose tails read a word of the shapes alone that the log density's constant is made of too
    (`law_word`): a caller forms it once for both."""
    return dist == CONT_VONMISES or dist == LAW_VONMISES_LINE or dist == CONT_TRUNCNORM


@always_inline
def law_word[DIST: Int](s1: D64, s2: D64) -> D64:
    """The word of a law of `law_has_word`: von Mises' integral over half a turn (pi I_0(kappa) e^-kappa), truncnorm's mass over the
    density at the point nearest 0. `law_log_shape`'s own first statement."""
    comptime if DIST == CONT_TRUNCNORM:
        return _mass_over_density(s1, s2)
    else:
        return vm_whole(s1)


@always_inline
def law_shape_of_word[DIST: Int](word: D64) -> D64:
    """`law_log_shape` of a law of `law_has_word` from its `law_word`: the rest of `cont_log_shape`'s statement."""
    comptime if DIST == CONT_TRUNCNORM:
        return word
    else:
        return dlog(dmul(D64_TWO, word))


@always_inline
def law_site_ask[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, word: D64, side: Bool, asked: Bool, log: Bool, far: Bool,
                            mut done: Bool) -> D64:
    """A law of `law_has_site` in an Apple kernel, ONE SITE for what a caller reads of it at x (core/contin_d64.mojo's module note;
    `word` its `law_word`, 0 for exponnorm):
      not `log`  its lower or upper (`side`) tail at any x (`law_tail`);
      `log`      inside the support, the word that the logarithm of the tail `asked` is read from (`law_log_tail`): the tail of
                 `side` (the caller turns to the other side above one half, and asks `far` where `law_site_is_far` says), or,
                 with `done`, that logarithm itself (truncnorm's; exponnorm's lower one up to log 1/2: above it the word is 1, so
                 the caller turns to the upper tail, as `law_log_tail` does);
      `far`      the logarithm of the tail of `side` that has left the float64 range (`_far_log_tail`, `vm_far_log`).
    The calls of the other columns on the same operands."""
    if not log:
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if side else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if side else D64_ONE
    comptime if DIST == CONT_TRUNCNORM:
        var r = truncnorm_log_side(x, s1, s2, word, side)
        done = log
        return dadd(r, D64_ZERO) if log else dexp(r)
    elif DIST == LAW_EXPONNORM:
        var h = ddiv(D64_ONE, s1)
        if side:
            var part = _exponnorm_part(x, h)
            if far:
                return sd_logaddexp(d_log_ndtr(dneg(x)), part)
            return dadd(sd_ndtr(dneg(x)), dexp(part))
        var r = _exponnorm_log_lower_inlined(x, h)
        if log and not asked:
            if dgt(r, dneg(_LN2)):
                return D64_ONE
            done = True
            return dadd(r, D64_ZERO)
        return dexp(r)
    else:
        return vm_ask(x, s1, word, side, far)


@always_inline
def law_site_is_far[DIST: Int](v: D64, other: Bool, x: D64) -> Bool:
    """Whether the tail v at x that a logarithm of a law of `law_has_site` was read from is followed by its far logarithm: the rules
    of `cont_log_tail` (von Mises: inside one turn, a tail not below 0) and `law_log_tail`."""
    comptime if DIST == CONT_TRUNCNORM:
        return False
    elif DIST == CONT_VONMISES:
        return not other and dlt(v, _E_300) and dge(v, D64_ZERO) and dle(dabs(x), _PI)
    else:
        return not other and not dgt(v, _E_300)


@always_inline
def law_log_tail_side[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, upper: Bool) -> D64:
    """`law_log_tail` with the side a word, as `law_tail_side`."""
    comptime if DIST < CONT_COUNT:
        return cont_log_tail_side[DIST](x, s1, s2, s3, upper)
    elif is_apple_gpu() and _one_site(DIST):
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_NEG_INF
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_NEG_INF if upper else D64_ZERO
        return dadd(_log_inside_side[DIST](x, s1, s2, s3, s4, upper), D64_ZERO)  # (-0 as +0)
    elif is_apple_gpu() and _is_gamma_map(DIST) and DIST != LAW_PEARSON3:
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_NEG_INF
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_NEG_INF if upper else D64_ZERO
        return dadd(_gamma_own_log[DIST](x, s1, s2, upper), D64_ZERO)  # (-0 as +0)
    elif is_apple_gpu() and (_is_cut(DIST) or DIST == LAW_VONMISES_LINE):
        # (lane w953 round 5: `law_log_tail`'s rows of these laws are of one form for both sides)
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ZERO if upper else D64_NEG_INF
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_NEG_INF if upper else D64_ZERO
        comptime if DIST == LAW_VONMISES_LINE:
            return dadd(vm_log_side(x, s1, vm_whole(s1), upper, True), D64_ZERO)  # (-0 as +0)
        else:
            return dadd(_cut_log_both[DIST](x, s1, s2, s3, upper), D64_ZERO)  # (-0 as +0)
    else:
        return law_log_tail[DIST, True](x, s1, s2, s3, s4) if upper else law_log_tail[DIST, False](x, s1, s2, s3, s4)


def law_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """P(X <= x), or P(X > x) for UPPER, at any x, each formed on its own side."""
    comptime if DIST < CONT_COUNT:
        return cont_tail[DIST, UPPER](x, s1, s2, s3)
    else:
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ONE if UPPER else D64_ZERO
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_ZERO if UPPER else D64_ONE
        comptime SIDE = _side(DIST)
        comptime if DIST >= LAW_INTEGRAL_FIRST:
            return _integral_tail[DIST, UPPER](x, s1, s2, s3, s4)
        elif SIDE != 0:
            var e = _law_hazard[DIST](x, s1, s2, s3)
            comptime if UPPER == (SIDE == 1):
                return dexp(dneg(e))
            else:
                return dneg(sd_expm1(dneg(e)))
        elif DIST == LAW_GIBRAT:
            return cont_tail[CONT_LOGNORM, UPPER](x, D64_ONE, s2, s3)
        elif DIST == LAW_WALD:
            return cont_tail[CONT_INVGAUSS, UPPER](x, D64_ONE, s2, s3)
        elif DIST == LAW_RECIPINVGAUSS:
            return cont_tail[CONT_INVGAUSS, not UPPER](ddiv(D64_ONE, x), s1, s2, s3)
        elif DIST == LAW_VONMISES_LINE:
            return cont_tail[CONT_VONMISES, UPPER](x, s1, s2, s3)
        elif DIST == LAW_RICE:
            comptime if not UPPER:
                if dlt(x, _E_150):  # (x^2 is at the end of the float64 range or below it: lane w868)
                    return dexp(_rice_low_log(x, s1))
            return cont_tail[CONT_NCX2, UPPER](dmul(x, x), D64_TWO, dmul(s1, s1), s3)
        else:
            return _own[DIST, UPPER](x, s1, s2, s3)


def law_log_tail[DIST: Int, UPPER: Bool](x: D64, s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """log P(X <= x) or log P(X > x): the map's own logarithm where it has one, else the logarithm of the tail up to one half
    and log1p of the other tail above."""
    comptime if DIST < CONT_COUNT:
        return cont_log_tail[DIST, UPPER](x, s1, s2, s3)
    else:
        if not dgt(x, law_lower[DIST](s1, s2, s3)):
            return D64_ZERO if UPPER else D64_NEG_INF
        if not dlt(x, law_upper[DIST](s1, s2, s3)):
            return D64_NEG_INF if UPPER else D64_ZERO
        var r: D64
        comptime SIDE = _side(DIST)
        comptime if SIDE != 0:
            var e = _law_hazard[DIST](x, s1, s2, s3)
            comptime if UPPER == (SIDE == 1):
                r = dneg(e)
            else:
                r = sd_log1mexp(e) if dgt(e, _E_300) else _law_hazard_log_of[DIST](x, e, s1, s2)
        elif is_apple_gpu() and _one_site(DIST):
            r = _log_inside_side[DIST](x, s1, s2, s3, s4, UPPER)
        elif _is_gamma_map(DIST):
            r = _gamma_log_tail[DIST, UPPER](x, s1, s2)
        elif DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
            r = _odds_tail[DIST, UPPER, True](x, s1, s2)
        elif _is_round(DIST):
            r = _round_log_tail[DIST](x, s1, UPPER)
        elif DIST == LAW_GIBRAT:
            r = cont_log_tail[CONT_LOGNORM, UPPER](x, D64_ONE, s2, s3)
        elif DIST == LAW_WALD:
            r = cont_log_tail[CONT_INVGAUSS, UPPER](x, D64_ONE, s2, s3)
        elif DIST == LAW_RECIPINVGAUSS:
            r = cont_log_tail[CONT_INVGAUSS, not UPPER](ddiv(D64_ONE, x), s1, s2, s3)
        elif _is_cut(DIST):
            r = _cut_log_both[DIST](x, s1, s2, s3, UPPER)
        elif DIST == LAW_FATIGUELIFE:
            var z = ddiv(dmul(D64_TWO, _sinh(dmul(D64_HALF, dlog(x)))), s1)
            r = d_log_ndtr(dneg(z) if UPPER else z)
        elif DIST == LAW_EXPONNORM and not UPPER:
            r = _exponnorm_log_lower(x, ddiv(D64_ONE, s1))
            if dgt(r, dneg(_LN2)):
                r = sd_log1p(dneg(law_tail[DIST, True](x, s1, s2, s3)))
        elif DIST == LAW_LEVY and not UPPER:
            r = normal_outside_log(ddiv(D64_ONE, dsqrt(x)))
        elif DIST == LAW_LEVY_L and UPPER:
            r = normal_outside_log(ddiv(D64_ONE, dsqrt(dneg(x))))
        elif DIST == LAW_MOYAL and not UPPER:
            if dlt(x, dneg(_SIX_HUNDRED)):
                # Phi(-z)'s head at z = e^(-x / 2): 1 / z^2 is below 1e-260
                r = dadd(dsub(dmul(D64_HALF, dsub(x, dexp(dneg(x)))), _LOG_SQRT_2PI), _LN2)
            else:
                r = normal_outside_log(dexp(dneg(dmul(D64_HALF, x))))
        elif _tail_is_a_logarithm(DIST):
            r = _integral_log_tail[DIST, UPPER](x, s1, s2, s3, s4)
            if dgt(r, dneg(_LN2)):
                r = sd_log1p(dneg(law_tail[DIST, not UPPER](x, s1, s2, s3, s4)))
        elif is_apple_gpu() and DIST == LAW_VONMISES_LINE:
            r = vm_log_side(x, s1, vm_whole(s1), UPPER, True)  # (ONE SITE: the statements of the branch below, I_0 formed once)
        else:
            var own = law_tail[DIST, UPPER](x, s1, s2, s3)
            if dgt(own, D64_HALF):
                r = sd_log1p(dneg(law_tail[DIST, not UPPER](x, s1, s2, s3)))
            else:
                comptime if DIST == LAW_DWEIBULL:
                    r = dneg(dadd(_LN2, _rate(s1, dabs(x)))) if not deq(x, D64_ZERO) else dneg(_LN2)
                else:
                    r = dlog(own) if dgt(own, _E_300) else _far_log_tail[DIST, UPPER](x, own, s1, s2, s3)
        return dadd(r, D64_ZERO)  # (-0 as +0)


def _far_log_tail[DIST: Int, UPPER: Bool](x: D64, own: D64, s1: D64, s2: D64, s3: D64 = D64_ZERO) -> D64:
    """The logarithm of a tail `own` that has left the float64 range (below 1e-300: lane w831), from the law's own logarithm there."""
    comptime if DIST == LAW_FOLDNORM and UPPER:
        return sd_logaddexp(d_log_ndtr(dsub(s1, x)), d_log_ndtr(dneg(dadd(x, s1))))
    elif DIST == LAW_EXPONNORM and UPPER:
        return sd_logaddexp(d_log_ndtr(dneg(x)), _exponnorm_part(x, ddiv(D64_ONE, s1)))
    elif DIST == LAW_HYPSECANT:
        return dsub(dsub(_LN2, _LOG_PI), dabs(x))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        var level = dneg(sd_log1p(dmul(s1, s1)))
        return dsub(level, dmul(s1, x)) if UPPER else dadd(dadd(level, dmul(D64_TWO, dlog(s1))), ddiv(x, s1))
    elif DIST == LAW_MOYAL and UPPER:
        return dneg(dmul(D64_HALF, dadd(x, dlog(_HALF_PI))))
    elif DIST == LAW_KSTWOBIGN:
        return (dsub(_LN2, dmul(D64_TWO, dmul(x, x))) if UPPER
                else dsub(dlog(ddiv(_SQRT_2PI, x)), ddiv(ddiv(_THETA, x), x)))
    elif DIST == LAW_CRYSTALBALL:
        var whole = dlog(_crystal_whole(s1, s2))
        comptime if UPPER:
            return dsub(dadd(d_log_ndtr(dneg(x)), _LOG_SQRT_2PI), whole)
        else:
            var u = ddiv(dmul(s1, dsub(dneg(s1), x)), s2)
            var m1 = dsub(s2, D64_ONE)
            var mass = dsub(dlog(ddiv(ddiv(s2, s1), m1)), dmul(D64_HALF, dmul(s1, s1)))
            return dsub(dsub(mass, whole), dmul(m1, sd_log1p(u)))
    elif DIST == LAW_RICE:
        if not UPPER and dlt(x, _E_150):
            return _rice_low_log(x, s1)
        return cont_log_tail[CONT_NCX2, UPPER](dmul(x, x), D64_TWO, dmul(s1, s1), D64_ZERO)
    elif DIST == LAW_VONMISES_LINE:
        return vm_far_log(dabs(x), s1)
    elif DIST == LAW_DGAMMA:
        return dsub(d_log_gamma_tail[True](s1, dabs(x)), _LN2)
    elif DIST == LAW_GENNORM:
        return dsub(d_log_gamma_tail[True](ddiv(D64_ONE, s1), _rate(s1, dabs(x))), _LN2)
    elif DIST == LAW_TUKEYLAMBDA:
        # (the logistic law's tail below 1e-300 is e^-|x| to rounding)
        return dneg(dabs(x)) if deq(s1, D64_ZERO) else _tukey_log_low(dabs(x), s1)
    elif DIST == LAW_KSTWO:
        return kstwo_far_log(x, s1, UPPER)
    elif DIST == LAW_LEVY_STABLE:
        return stable_far_log_tail(x, own, s1, s2, s3, UPPER)
    elif DIST == LAW_LANDAU:
        return stable_far_log_tail(x, own, D64_ONE, D64_ONE, D64_ZERO, UPPER)
    else:
        return dlog(own)


# ================================================================ the density


@always_inline
def law_log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """What the shape parameters alone put into the log density (`cont_log_shape`), 0 for a law that has no such word."""
    comptime if DIST < CONT_COUNT:
        return cont_log_shape[DIST](s1, s2)
    elif DIST == LAW_NORMINVGAUSS:
        return mix_log_norm(dneg(D64_HALF), s1, s2)
    elif DIST == LAW_GENHYPERBOLIC:
        return mix_log_shape(s1, s2, s3)
    elif DIST == LAW_GENINVGAUSS:
        return gig_log_shape(s1, s2)
    elif DIST == LAW_GAUSSHYPER:
        return dneg(gauss_log_lower(D64_ONE, s1, s2, s3, s4))
    elif DIST == LAW_ALPHA:
        return dneg(d_log_ndtr(s1))
    elif DIST == LAW_ARGUS:
        # 3 log chi - log(2 pi) / 2 - log Psi, Psi = P(3/2, chi^2 / 2) / 2
        return _argus_shape_of(d_gammainc(_THREE_HALVES, dmul(D64_HALF, dmul(s1, s1))), s1)
    elif DIST == LAW_BRADFORD:
        return dsub(dlog(s1), dlog(sd_log1p(s1)))
    elif DIST == LAW_BURR or DIST == LAW_BURR12:
        return dadd(dlog(s1), dlog(s2))
    elif DIST == LAW_CRYSTALBALL:
        return dneg(dlog(_crystal_whole(s1, s2)))
    elif DIST == LAW_DWEIBULL:
        return dsub(dlog(s1), _LN2)
    elif DIST == LAW_EXPONNORM:
        return dneg(dlog(s1))
    elif DIST == LAW_FATIGUELIFE:
        return dneg(dadd(dlog(s1), _LN2))
    elif DIST == LAW_GENGAMMA:
        return dlog(dabs(s2))
    elif DIST == LAW_GENNORM:
        # (`sd_gammaln_pub`: 0 at 1 and 2 as SciPy's, so the Laplace law's density at 0 is 1/2 to rounding)
        return dsub(dsub(dlog(s1), _LN2), sd_gammaln_pub(ddiv(D64_ONE, s1)))
    elif DIST == LAW_HALFGENNORM:
        return dsub(dlog(s1), sd_gammaln_pub(ddiv(D64_ONE, s1)))
    elif (DIST == LAW_GENLOGISTIC or DIST == LAW_INVWEIBULL or DIST == LAW_LOMAX or DIST == LAW_MIELKE
          or DIST == LAW_POWERNORM or DIST == LAW_KAPPA3):
        return dlog(s1)
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        return dneg(dlog(dadd(s1, ddiv(D64_ONE, s1))))
    elif DIST == LAW_LOGUNIFORM:
        return dneg(dlog(_log_ratio(s2, s1)))
    elif DIST == LAW_POWERLOGNORM:
        return dsub(dlog(s1), dlog(s2))
    elif DIST == LAW_RDIST:
        # -log B(1/2, c / 2)
        return dsub(d_log_gamma_ratio(dmul(D64_HALF, s1), D64_HALF), dmul(D64_HALF, _LOG_PI))
    elif DIST == LAW_RECIPINVGAUSS:
        return dneg(_LOG_SQRT_2PI)
    elif DIST == LAW_REL_BREITWIGNER:
        # 2 g s / (pi rho^2)
        return dlog(ddiv(ddiv(dmul(D64_TWO, dmul(_breit_g(s1), _breit_s(s1))), dmul(_PI, s1)), s1))
    elif DIST == LAW_TRAPEZOID:
        return dlog(_trapezoid_height(s1, s2))
    elif DIST == LAW_TRUNCEXPON:
        return dneg(sd_log1mexp(s1))
    elif DIST == LAW_TRUNCPARETO:
        var b = dabs(s1)
        var whole = dmul(b, dlog(s2))
        var r = dsub(dlog(b), sd_log1mexp(whole))
        return dsub(r, whole) if dlt(s1, D64_ZERO) else r
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        return dsub(dlog(s1), _gap_log_mass(_power_gap(s1, s2, s3), s1, s2, s3))
    elif DIST == LAW_VONMISES_LINE:
        return cont_log_shape[CONT_VONMISES](s1, s2)
    elif DIST == LAW_WRAPCAUCHY:
        # (1 - c^2) / (2 pi)
        return dlog(ddiv(dmul(dsub(D64_ONE, s1), dadd(D64_ONE, s1)), _TWO_PI))
    else:
        return D64_ZERO


@always_inline
def law_logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64 = D64_ZERO) -> D64:
    """`law_logpdf` with `law_log_shape` of the parameters given."""
    comptime if DIST < CONT_COUNT:
        return cont_logpdf_at[DIST](x, s1, s2, s3, shape)
    else:
        if disnan(x):
            return D64_NAN
        if (dlt(x, law_lower[DIST](s1, s2, s3)) or dgt(x, law_upper[DIST](s1, s2, s3)) or deq(dabs(x), D64_INF)):
            return D64_NEG_INF
        comptime if DIST >= LAW_INTEGRAL_FIRST:
            return _integral_density[DIST](x, s1, s2, s3, s4, shape)
        else:
            return _law_density[DIST](x, s1, s2, s3, shape)


@always_inline
def law_logpdf[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """The log density of the standardized law; -inf outside the support and at an infinite x."""
    return law_logpdf_at[DIST](x, s1, s2, s3, law_log_shape[DIST](s1, s2, s3, s4), s4)


def _integral_density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, shape: D64) -> D64:
    """The log density at a finite x of the closed support of a row from LAW_INTEGRAL_FIRST on."""
    comptime if DIST == LAW_IRWINHALL:
        return dlog(irwin_pdf(x, s1))
    elif DIST == LAW_KSONE:
        return dlog(ksone_pdf(x, s1))
    elif DIST == LAW_KSTWO:
        return kstwo_logpdf(x, s1)
    elif DIST == LAW_LANDAU:
        return landau_logpdf(x)
    elif DIST == LAW_NORMINVGAUSS:
        return mix_logpdf(x, dneg(D64_HALF), s1, s2, shape)
    elif DIST == LAW_GENHYPERBOLIC:
        return mix_logpdf(x, s1, s2, s3, shape)
    elif DIST == LAW_GENINVGAUSS:
        if not dgt(x, D64_ZERO):
            return D64_NEG_INF
        return gig_logpdf(x, s1, s2, shape)
    elif DIST == LAW_GAUSSHYPER:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        var rest = dsub(D64_ONE, x)
        var turned = dneg(dmul(s3, dlog(dadd(rest, dmul(dadd(D64_ONE, s4), x)))))
        if deq(rest, D64_ZERO):
            return _power_end(dsub(s2, D64_ONE), dadd(shape, turned))
        var r = dadd(shape, dmul(dsub(s1, D64_ONE), dlog(x)))
        return dadd(dadd(r, dmul(dsub(s2, D64_ONE), sd_log1p(dneg(x)))), turned)
    elif DIST == LAW_DPARETO_LOGNORM:
        return pareto_lognorm_logpdf(x, s1, s2, s3, s4)
    elif DIST == LAW_STUDENTIZED_RANGE:
        var alone = LoneWorker()
        return range_logpdf(x, s1, s2, alone)
    else:
        return stable_logpdf(x, s1, s2, s3)


# ---------------------------------------------------------------- studentized_range by a team (lane w810)
# Its tail is an integral whose every node is an integral. `team` (core/contin_laws_integral.mojo LineTeam) forms the outer nodes:
# the one worker of the host and of a full device, or a device block's threads together (core/special_tails_device.mojo). The
# words are the same whoever does.


def range_logpdf[Team: LineTeam](x: D64, k: D64, df: D64, mut team: Team) -> D64:
    """The log density at a finite x >= 0."""
    comptime if is_apple_gpu():
        # (audit w953c: the two integrals below at one site, core/contin_laws_integral.mojo's note above `line_log_integral`)
        var at_zero = deq(x, D64_ZERO)
        var word = D64_ZERO
        if not at_zero or deq(k, D64_TWO):
            word = range_log[LT_STUDENT_PDF](_E_8 if at_zero else x, k, df, team)
        return _power_end(dsub(k, D64_TWO), word) if at_zero else word
    else:
        if deq(x, D64_ZERO):  # as x^(k - 2)
            var least = range_log[LT_STUDENT_PDF](_E_8, k, df, team) if deq(k, D64_TWO) else D64_ZERO
            return _power_end(dsub(k, D64_TWO), least)
        return range_log[LT_STUDENT_PDF](x, k, df, team)


def range_tail[UPPER: Bool, Team: LineTeam](x: D64, k: D64, df: D64, mut team: Team) -> D64:
    """`law_tail` of studentized_range at any x."""
    if not dgt(x, D64_ZERO):
        return D64_ONE if UPPER else D64_ZERO
    if deq(x, D64_INF):
        return D64_ZERO if UPPER else D64_ONE
    return dmin(D64_ONE, dexp(range_log[LT_STUDENT_SF if UPPER else LT_STUDENT_CDF](x, k, df, team)))


def range_log_tail[UPPER: Bool, Team: LineTeam](x: D64, k: D64, df: D64, mut team: Team) -> D64:
    """`law_log_tail` of studentized_range at any x."""
    if not dgt(x, D64_ZERO):
        return D64_ZERO if UPPER else D64_NEG_INF
    if deq(x, D64_INF):
        return D64_NEG_INF if UPPER else D64_ZERO
    var r = range_log[LT_STUDENT_SF if UPPER else LT_STUDENT_CDF](x, k, df, team)
    if dgt(r, dneg(_LN2)):
        r = sd_log1p(dneg(range_tail[not UPPER](x, k, df, team)))
    return dadd(r, D64_ZERO)


def range_quantile[UPPER: Bool, Team: LineTeam](q: D64, k: D64, df: D64, mut team: Team) -> D64:
    """`law_quantile` of studentized_range, 0 < q < 1."""
    return _integral_quantile_of[LAW_STUDENTIZED_RANGE, UPPER](q, k, df, D64_ZERO, D64_ZERO, team)


@always_inline
def _integral_quantile_of[DIST: Int, UPPER: Bool, Team: LineTeam](q: D64, s1: D64, s2: D64, s3: D64, s4: D64,
                                                                  mut team: Team) -> D64:
    """`_integral_quantile` on the smaller of q and 1 - q: a call a half, at one site in an Apple kernel (core/contin_d64.mojo's
    module note, ONE SITE)."""
    comptime if is_apple_gpu():
        var asked = dle(q, D64_HALF)
        return _integral_quantile_side[DIST](q if asked else dsub(D64_ONE, q), s1, s2, s3, s4, asked == UPPER, team)
    else:
        if dle(q, D64_HALF):
            return _integral_quantile[DIST, UPPER](q, s1, s2, s3, s4, team)
        return _integral_quantile[DIST, not UPPER](dsub(D64_ONE, q), s1, s2, s3, s4, team)


def _by_log(dist: Int) -> Bool:
    """(compile time) `_tail_by` and `_logpdf_by` read log x for x, and the density of log X (lane w867): at a small b most of
    dpareto_lognorm lies where x has left the float64 range, and its lower quantiles there were the least float64 above 0."""
    return dist == LAW_DPARETO_LOGNORM


@always_inline
def _tail_by[DIST: Int, Team: LineTeam](x: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool, mut team: Team) -> D64:
    """The lower tail, or for `above` the upper one, as `_integral_quantile` reads it."""
    comptime if DIST == LAW_STUDENTIZED_RANGE:
        if above:
            return range_tail[True](x, s1, s2, team)
        return range_tail[False](x, s1, s2, team)
    elif _by_log(DIST):
        return dexp(pareto_lognorm_log_tail(x, s1, s2, s3, s4, above))
    else:
        return law_tail_side[DIST](x, s1, s2, s3, s4, above)


@always_inline
def _logpdf_by[DIST: Int, Team: LineTeam](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64, mut team: Team) -> D64:
    comptime if DIST == LAW_STUDENTIZED_RANGE:
        return D64_NEG_INF if deq(x, D64_INF) else range_logpdf(x, s1, s2, team)
    elif _by_log(DIST):
        return pareto_lognorm_log_density(x, s1, s2, s3, s4)
    else:
        return law_logpdf_at[DIST](x, s1, s2, s3, shape, s4)


def _law_density[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
    """The log density at a finite x of the closed support."""
    comptime if DIST == LAW_ALPHA:
        var y = ddiv(D64_ONE, x)
        if deq(y, D64_INF) or not dgt(x, D64_ZERO):
            return D64_NEG_INF
        return dadd(dsub(d_norm_logpdf(dsub(s1, y)), dmul(D64_TWO, dlog(x))), shape)
    elif DIST == LAW_ANGLIT:
        # cos 2 x = 2 sin(pi / 4 + x) sin(pi / 4 - x)
        var t = ddiv(x, _PI)
        return dlog(dmul(D64_TWO, dmul(dsinpi(dadd(_QUARTER, t)), dsinpi(dsub(_QUARTER, t)))))
    elif DIST == LAW_ARCSINE:
        if deq(x, D64_ZERO) or deq(x, D64_ONE):
            return D64_INF
        return dneg(dadd(_LOG_PI, dmul(D64_HALF, dadd(dlog(x), sd_log1p(dneg(x))))))
    elif DIST == LAW_ARGUS:
        if deq(x, D64_ZERO) or deq(x, D64_ONE):
            return D64_NEG_INF
        var rest = dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))
        var quad = dmul(D64_HALF, dmul(dmul(s1, s1), rest))
        return dsub(dadd(dadd(shape, dlog(x)), dmul(D64_HALF, dlog(rest))), quad)
    elif DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
        # u^a v^b / B(a, b) with u / v = r, times the slope of log r
        var r = x
        var back = x
        comptime if DIST == LAW_JF_SKEW_T:
            var n = dsqrt(dadd(s1, s2))
            var t = _asinh(ddiv(x, n))
            r = dexp(dmul(D64_TWO, t))
            # d log r / dx = 2 / sqrt(a + b + x^2) = 4 / (n (e^t + e^-t))
            var e = dexp(dabs(t))
            back = dmul(dmul(_QUARTER, n), dadd(e, ddiv(D64_ONE, e)))
            var l = dmul(D64_TWO, t)
            if dgt(dabs(l), _SIX_HUNDRED):  # u^a / B(a, b), or v^b / B(a, b)
                var below = dlt(l, D64_ZERO)
                var own = s1 if below else s2
                var end = dadd(d_beta_low_log(own, s2 if below else s1, l if below else dneg(l)), dlog(own))
                return dsub(end, dlog(back))
        else:
            if deq(x, D64_ZERO):
                return _power_end(dsub(s1, D64_ONE), dlog(s2))
        var v = ddiv(D64_ONE, dadd(D64_ONE, r))
        var u = dmul(r, v)
        if not dgt(u, D64_ZERO) or not dgt(v, D64_ZERO):
            return D64_NEG_INF
        return dsub(d_beta_log_front(s1, s2, u, v), dlog(back))
    elif DIST == LAW_BRADFORD:
        return dsub(shape, sd_log1p(dmul(s1, x)))
    elif DIST == LAW_BURR or DIST == LAW_MIELKE:
        var cd = _burr_shapes[DIST](s1, s2)
        if deq(x, D64_ZERO):
            return _power_end(dsub(dmul(cd[0], cd[1]), D64_ONE), shape)
        var lx = dlog(x)
        var w = dneg(dmul(cd[0], lx))
        return dsub(dsub(dadd(shape, w), lx), dmul(dadd(cd[1], D64_ONE), sd_softplus(w)))
    elif DIST == LAW_BURR12:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        var lx = dlog(x)
        return dsub(dadd(shape, dmul(dsub(s1, D64_ONE), lx)), dmul(dadd(s2, D64_ONE), sd_softplus(dmul(s1, lx))))
    elif DIST == LAW_COSINE:
        # (1 + cos x) / (2 pi) = sin^2((pi - |x|) / 2) / pi, the distance to the end to its own digits
        return dsub(dlog(_sin_half_square(dadd(dsub(_PI, dabs(x)), _PI_LOW))), _LOG_PI)
    elif DIST == LAW_CRYSTALBALL:
        if dgt(x, dneg(s1)):
            return dsub(shape, dmul(D64_HALF, dmul(x, x)))
        var u = ddiv(dmul(s1, dsub(dneg(s1), x)), s2)
        return dsub(dsub(shape, dmul(D64_HALF, dmul(s1, s1))), dmul(s2, sd_log1p(u)))
    elif DIST == LAW_DGAMMA:
        var r = dabs(x)
        if deq(r, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), dneg(_LN2))
        return dsub(dsub(_d_gamma_log_front(s1, r), dlog(r)), _LN2)
    elif DIST == LAW_DWEIBULL:
        var r = dabs(x)
        if deq(r, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        var lx = dlog(r)
        return dsub(dadd(shape, dmul(dsub(s1, D64_ONE), lx)), dexp(dmul(s1, lx)))
    elif DIST == LAW_GENNORM:
        var r = dabs(x)
        return shape if deq(r, D64_ZERO) else dsub(shape, _rate(s1, r))
    elif DIST == LAW_HALFGENNORM:
        return shape if deq(x, D64_ZERO) else dsub(shape, _rate(s1, x))
    elif DIST == LAW_ERLANG or DIST == LAW_GENGAMMA or DIST == LAW_NAKAGAMI:
        # front(a, y) times the slope of log y: 1, |c| or 2, over x
        var y = D64_ZERO if deq(x, D64_ZERO) else _gamma_value[DIST](x, s1, s2)
        comptime if DIST == LAW_ERLANG:
            if deq(x, D64_ZERO):
                return _power_end(dsub(s1, D64_ONE), D64_ZERO)
            return dsub(_d_gamma_log_front(s1, y), dlog(x))
        elif DIST == LAW_NAKAGAMI:
            if deq(x, D64_ZERO):
                return _power_end(dsub(dmul(D64_TWO, s1), D64_ONE), dsub(_LN2, _LOG_SQRT_2PI))
            if deq(y, D64_INF):
                return D64_NEG_INF
            if deq(y, D64_ZERO):  # x^2 leaves the float64 range: the power alone
                var lead = dadd(dadd(_LN2, dmul(s1, dlog(s1))), dmul(dsub(dmul(D64_TWO, s1), D64_ONE), dlog(x)))
                return dsub(lead, sd_gammaln(s1))
            return dsub(dadd(_LN2, _d_gamma_log_front(s1, y)), dlog(x))
        else:
            if deq(x, D64_ZERO):
                if dlt(s2, D64_ZERO):
                    return D64_NEG_INF
                return _power_end(dsub(dmul(s1, s2), D64_ONE), dsub(shape, sd_gammaln(s1)))
            if deq(y, D64_INF):
                return D64_NEG_INF
            # a c log x - y - log Gamma(a), the front's own form where y is 0 or a is large
            if deq(y, D64_ZERO):
                return dsub(dadd(shape, dmul(dsub(dmul(s1, s2), D64_ONE), dlog(x))), sd_gammaln(s1))
            return dsub(dadd(shape, _d_gamma_log_front(s1, y)), dlog(x))
    elif DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return d_norm_logpdf(x)
        var a = _law_gamma_shape[DIST](s1)
        var off = dmul(D64_HALF, dmul(s1, x))
        if dgt(a, _TEN) and dgt(off, dneg(D64_ONE)):
            # y = a (1 + off): the gamma law's front from off itself, whose digits x + 2 / skew loses at a small skew (lane w831)
            var main = dsub(dsub(dmul(a, _d_log1pmx(off)), sd_log1p(off)), _d_stirling_tail(a))
            return dsub(main, _LOG_SQRT_2PI)
        var y = _gamma_value[DIST](x, s1, s2)
        var slope = dsub(_LN2, dlog(dabs(s1)))
        if not dgt(y, D64_ZERO):
            # the end of the support is a density's end: the gamma law's at 0; past it, where skew x + 2 < 0, nothing. That sign in
            # one rounding: -2 / skew is no float64 as a rule, and the one beside it is inside or outside (lane w868)
            var past = dlt(dfma(s1, x, D64_TWO), D64_ZERO)
            return D64_NEG_INF if past else _power_end(dsub(a, D64_ONE), slope)
        return dsub(dadd(slope, _d_gamma_log_front(a, y)), dlog(y))
    elif DIST == LAW_EXPONNORM:
        return dadd(shape, _exponnorm_part(x, ddiv(D64_ONE, s1)))
    elif DIST == LAW_FATIGUELIFE:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var lx = dlog(x)
        var z = ddiv(dmul(D64_TWO, _sinh(dmul(D64_HALF, lx))), s1)
        return dsub(dadd(dadd(shape, d_norm_logpdf(z)), sd_log1p(x)), dmul(_THREE_HALVES, lx))
    elif DIST == LAW_FOLDCAUCHY:
        return dsub(sd_logaddexp(dneg(_log1p_square(dsub(x, s1))), dneg(_log1p_square(dadd(x, s1)))), _LOG_PI)
    elif DIST == LAW_FOLDNORM:
        return dadd(d_norm_logpdf(dsub(x, s1)), sd_log1p(dexp(dneg(dmul(D64_TWO, dmul(s1, x))))))
    elif DIST == LAW_GENEXPON:
        var slope = dsub(s1, dmul(s2, sd_expm1(dneg(dmul(s3, x)))))
        return dsub(dlog(slope), _law_hazard[DIST](x, s1, s2, s3))
    elif DIST == LAW_HALFLOGISTIC:
        return dsub(dsub(_LN2, x), dmul(D64_TWO, sd_log1p(dexp(dneg(x)))))
    elif DIST == LAW_GENHALFLOGISTIC:
        if not dlt(dmul(s1, x), D64_ONE):
            return _power_end(dsub(ddiv(D64_ONE, s1), D64_ONE), _LN2)
        var w = _bent_log(x, s1)
        return dsub(dsub(_LN2, dmul(w, dsub(D64_ONE, s1))), dmul(D64_TWO, sd_log1p(dexp(dneg(w)))))
    elif DIST == LAW_GENLOGISTIC:
        var head = dmul(s1, x) if dlt(x, D64_ZERO) else dneg(x)
        return dsub(dadd(shape, head), dmul(dadd(s1, D64_ONE), sd_softplus(dneg(dabs(x)))))
    elif DIST == LAW_GIBRAT:
        return cont_logpdf_at[CONT_LOGNORM](x, D64_ONE, s2, s3, D64_ZERO)
    elif DIST == LAW_WALD:
        return cont_logpdf_at[CONT_INVGAUSS](x, D64_ONE, s2, s3, D64_ZERO)
    elif DIST == LAW_VONMISES_LINE:
        return cont_logpdf_at[CONT_VONMISES](x, s1, s2, s3, shape)
    elif DIST == LAW_HYPSECANT:
        var ax = dabs(x)
        return dsub(dsub(dsub(_LN2, _LOG_PI), ax), sd_log1p(dexp(dneg(dmul(D64_TWO, ax)))))
    elif DIST == LAW_INVWEIBULL:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var lx = dlog(x)
        return dsub(dsub(shape, dmul(dadd(s1, D64_ONE), lx)), dexp(dneg(dmul(s1, lx))))
    elif DIST == LAW_KAPPA3:
        # a (a + x^a)^(-(a + 1) / a)
        var up = ddiv(dadd(s1, D64_ONE), s1)
        var base = shape
        if dgt(x, D64_ZERO):
            base = dadd(base, sd_softplus(dsub(dmul(s1, dlog(x)), shape)))
        return dsub(shape, dmul(up, base))
    elif DIST == LAW_KAPPA4:
        if not deq(s2, D64_ZERO) and not dlt(dmul(s2, x), D64_ONE):
            # where t is 0 (k > 0, the density goes as t^(1 - k)) or infinite (k < 0: as distance^(1 / (h k) - 1) for h < 0)
            if dgt(s2, D64_ZERO):
                return _power_end(dsub(D64_ONE, s2), D64_ZERO)
            if not dlt(s1, D64_ZERO):
                return D64_NEG_INF
            return _power_end(dsub(ddiv(D64_ONE, dmul(s1, s2)), D64_ONE),
                              dmul(dsub(ddiv(D64_ONE, s1), D64_ONE), dlog(dneg(s1))))
        var w = _gev_log(x, s2)
        var head = dmul(w, dsub(D64_ONE, s2))
        if dlt(s1, D64_ZERO):
            var back = ddiv(D64_ONE, s1)
            var up = dsub(D64_ONE, back)
            var log_h = dlog(dneg(s1))
            var l = dadd(log_h, w)
            if dgt(l, D64_ZERO):
                # w (1 - k) - (1 - 1 / h) (l + log(1 + e^-l)) with the two w taken together: far out each is the size of x, and their
                # difference is w / |h| (lane w868: 1e-10 of the density at h = -1000, x = -690000)
                return dsub(dmul(w, dsub(back, s2)), dmul(up, dadd(log_h, sd_softplus(dneg(l)))))
            return dsub(head, dmul(up, sd_softplus(l)))
        var t = dexp(w)
        if deq(s1, D64_ZERO):
            return dsub(head, t)
        var rest = dsub(D64_ONE, dmul(s1, t))
        if not dgt(rest, D64_ZERO):  # the lower end of h > 0: the density goes as (1 - h t)^(1 / h - 1)
            return _power_end(dsub(ddiv(D64_ONE, s1), D64_ONE), head)
        return dadd(head, dmul(dsub(ddiv(D64_ONE, s1), D64_ONE), sd_log1p(dneg(dmul(s1, t)))))
    elif DIST == LAW_KSTWOBIGN:
        return _kolmogorov_log_density(x) if dgt(x, D64_ZERO) else D64_NEG_INF
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        return dadd(shape, ddiv(x, s1) if dlt(x, D64_ZERO) else dneg(dmul(s1, x)))
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        var y = dneg(x) if DIST == LAW_LEVY_L else x
        if not dgt(y, D64_ZERO):
            return D64_NEG_INF
        return dsub(dneg(dadd(_LOG_SQRT_2PI, dmul(_THREE_HALVES, dlog(y)))), ddiv(D64_HALF, y))
    elif DIST == LAW_LOGUNIFORM:
        return dsub(shape, dlog(x))
    elif DIST == LAW_LOMAX:
        return dsub(shape, dmul(dadd(s1, D64_ONE), sd_log1p(x)))
    elif DIST == LAW_MOYAL:
        return dsub(dmul(dneg(D64_HALF), dadd(x, dexp(dneg(x)))), _LOG_SQRT_2PI)
    elif DIST == LAW_POWERNORM:
        return dadd(dadd(shape, d_norm_logpdf(x)), dmul(dsub(s1, D64_ONE), d_log_ndtr(dneg(x))))
    elif DIST == LAW_POWERLOGNORM:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var lx = dlog(x)
        var z = ddiv(lx, s2)
        return dsub(dadd(dadd(shape, d_norm_logpdf(z)), dmul(dsub(s1, D64_ONE), d_log_ndtr(dneg(z)))), lx)
    elif DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR:
        var power = dsub(dmul(D64_HALF, s1), D64_ONE) if DIST == LAW_RDIST else D64_HALF
        var head = shape if DIST == LAW_RDIST else dsub(_LN2, _LOG_PI)
        if deq(dabs(x), D64_ONE):
            return _power_end(power, head)
        return dadd(head, dmul(power, dadd(sd_log1p(x), sd_log1p(dneg(x)))))
    elif DIST == LAW_RECIPINVGAUSS:
        # e^(-(1 - mu x)^2 / (2 mu^2 x)) / sqrt(2 pi x)
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var r = dsub(ddiv(D64_ONE, s1), x)
        return dsub(dsub(shape, dmul(D64_HALF, dlog(x))), ddiv(dmul(r, r), dmul(D64_TWO, x)))
    elif DIST == LAW_REL_BREITWIGNER:
        var down = dsub(x, s1)
        var up = dadd(x, s1)
        var odd = ddiv(dmul(down, up), s1)
        if deq(odd, D64_INF):
            # (lane w866) the product past the float64 range (x past 1.3e154): its square's logarithm by parts
            return dsub(shape, dmul(D64_TWO, dsub(dadd(dlog(down), dlog(up)), dlog(s1))))
        return dsub(shape, _log1p_square(odd))
    elif DIST == LAW_RICE:
        if deq(x, D64_ZERO):
            return D64_NEG_INF
        var off = dsub(x, s1)
        return dadd(dsub(dlog(x), dmul(D64_HALF, dmul(off, off))), dlog(sx_i0_scaled(dmul(x, s1))))
    elif DIST == LAW_SKEWCAUCHY:
        var wide = dadd(D64_ONE, s1) if dgt(x, D64_ZERO) else dsub(D64_ONE, s1)
        return dneg(dadd(_LOG_PI, _log1p_square(ddiv(x, wide))))
    elif DIST == LAW_TRAPEZOID:
        if dlt(x, s1):
            return dadd(shape, dlog(ddiv(x, s1)))
        if dle(x, s2):
            return shape
        return dadd(shape, dlog(ddiv(dsub(D64_ONE, x), dsub(D64_ONE, s2))))
    elif DIST == LAW_TRUNCEXPON:
        return dsub(shape, x)
    elif DIST == LAW_TRUNCPARETO:
        return dsub(shape, dmul(dadd(s1, D64_ONE), dlog(x)))
    elif DIST == LAW_TRUNCWEIBULL_MIN:
        if deq(x, D64_ZERO):
            return _power_end(dsub(s1, D64_ONE), shape)
        return dsub(dadd(shape, dmul(dsub(s1, D64_ONE), dlog(x))), _power_gap(s1, s2, x))
    elif DIST == LAW_TUKEYLAMBDA:
        var ax = dabs(x)
        if deq(s1, D64_ZERO):
            return dneg(dadd(ax, dmul(D64_TWO, sd_log1p(dexp(dneg(ax))))))
        var l = _tukey_log_low(ax, s1)
        if deq(l, D64_NEG_INF):
            # AN END OF A POSITIVE lam's SUPPORT, p = 0 (lane w871; the callers have x inside the closed support, so the tail
            # is 0 only there): the density is its limit from inside, one over the quantile's slope p^(lam - 1) + 1: 0 below
            # lam = 1, 1/2 at 1 (the uniform law on [-1, 1], which is 1/2 on its closed support) and 1 above (lam = 2 is the
            # uniform law on [-1/2, 1/2]). Every other law of this file with a closed end answers its limit there, and so
            # does SciPy's own uniform law; SciPy's tukeylambda alone masks its ends to 0 (`abs(x) < 1 / lam`), which is
            # not copied. Lane w866 had taken that mask (box round r41: 0 for 1/2 at x = -1 of lam = 1).
            return _power_end(dsub(D64_ONE, s1), dneg(_LN2)) if dle(s1, D64_ONE) else D64_ZERO
        return dneg(_tukey_log_sparsity(l, s1))
    else:
        comptime assert DIST == LAW_WRAPCAUCHY, "a law without a density"
        # 1 + c^2 - 2 c cos x = (1 - c)^2 + 4 c sin^2(x / 2)
        var gap = dsub(D64_ONE, s1)
        return dsub(shape, dlog(dadd(dmul(gap, gap), dmul(dmul(_FOUR, s1), _sin_half_square(x)))))


# ================================================================ the quantiles


struct _LawRow[DIST: Int](SolvedLaw):
    """Row DIST of this file as core/contin_d64.mojo `quantile_solve` reads it."""

    @staticmethod
    @always_inline
    def tail(x: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return law_tail[Self.DIST, True](x, s1, s2, s3) if upper else law_tail[Self.DIST, False](x, s1, s2, s3)

    @staticmethod
    @always_inline
    def log_shape(s1: D64, s2: D64, s3: D64) -> D64:
        return law_log_shape[Self.DIST](s1, s2, s3)

    @staticmethod
    @always_inline
    def logpdf_at(x: D64, s1: D64, s2: D64, s3: D64, shape: D64) -> D64:
        return law_logpdf_at[Self.DIST](x, s1, s2, s3, shape)

    @staticmethod
    @always_inline
    def low_quantile(p: D64, s1: D64, s2: D64, s3: D64, upper: Bool) -> D64:
        return D64_NAN  # (none of these laws is piled at 0: core/contin_d64.mojo `quantile_solve` goes on)


def _law_solve[DIST: Int, UPPER: Bool](p: D64, s1: D64) -> D64:
    """x whose lower (or UPPER) tail is p, 0 < p <= 1/2, of exponnorm (over x) and of foldnorm, kstwobign and rel_breitwigner
    (over log x): core/contin_d64.mojo `quantile_solve` from the law's centre."""
    return _law_solve_side[DIST](p, s1, UPPER)


@always_inline
def _law_solve_side[DIST: Int](p: D64, s1: D64, upper: Bool) -> D64:
    """`_law_solve` with the side a word (core/contin_d64.mojo's module note, ONE SITE)."""
    comptime LOG = DIST != LAW_EXPONNORM
    var w = D64_ZERO
    var step = D64_ONE
    comptime if DIST == LAW_EXPONNORM:
        w = s1
        step = dadd(D64_ONE, s1)
    elif DIST == LAW_FOLDNORM or DIST == LAW_REL_BREITWIGNER:
        w = dlog(dmax(D64_ONE, s1))
    return quantile_solve[_LawRow[DIST], LOG](p, w, step, s1, D64_ZERO, D64_ZERO, upper)


def _cosine_ppf(p: D64) -> D64:
    """x with lower tail p <= 1/2: y = pi + x with y - sin y = 2 pi p, whose left side is convex on [0, pi] and below y^3 / 6:
    the first Newton step from (12 pi p)^(1/3) passes the root, the later ones fall to it."""
    if deq(p, D64_HALF):
        return D64_ZERO
    var goal = dmul(_TWO_PI, p)
    var y = dexp(ddiv(dlog(dmul(_SIX, goal)), _THREE))
    for k in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var half = dsinpi(ddiv(dmin(y, _PI), _TWO_PI))
        var step = ddiv(dsub(_less_sine(dmin(y, _PI)), goal), dmul(D64_TWO, dmul(half, half)))
        y = dmin(_PI, dsub(y, step))
        if k > 0 and dle(step, dmul(_E_15, y)):
            break
    return dsub(dsub(y, _PI), _PI_LOW)


@always_inline
def _arc_of(q: D64) -> D64:
    """asin(sqrt q), 0 < q < 1."""
    return _arc(dsqrt(q), dsqrt(dsub(D64_ONE, q)))


@always_inline
def _log_near_one(ratio: D64, less_one: D64) -> D64:
    """log(ratio), 0 < ratio <= 1, from ratio - 1 where that has the digits."""
    return sd_log1p(less_one) if dgt(less_one, dneg(D64_HALF)) else dlog(ratio)


@always_inline
def _by_lower[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """The quantile at a lower tail q <= 1/2 of a law of its own."""
    comptime if DIST == LAW_ALPHA:
        return ddiv(D64_ONE, dsub(s1, _ndtri_log(dadd(dlog(q), d_log_ndtr(s1)))))
    elif DIST == LAW_CRYSTALBALL:
        return _crystal_ppf(q, s1, s2)
    elif DIST == LAW_COSINE:
        return _cosine_ppf(q)
    elif DIST == LAW_HYPSECANT:
        # log tan(pi q / 2) = -asinh(cot(pi q)), from the distance to the centre (exact here) where that is the smaller (lane w867:
        # the median was 1.1e-16, tan(pi / 4) rounded)
        if dgt(q, _QUARTER):
            return dsub(D64_ZERO, _asinh(dtanpi(dsub(D64_HALF, q))))
        return dlog(dtanpi(dmul(D64_HALF, q)))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        # below = kappa^2 / (1 + kappa^2) is the tail at 0; over it, less 1, q is d / kappa^2 and 1 - q is -d over its own there
        var square = dmul(s1, s1)
        var d = dfma(square, q, dsub(q, square))
        if dle(d, D64_ZERO):
            return dmul(s1, _log_near_one(ddiv(q, ddiv(square, dadd(D64_ONE, square))), ddiv(d, square)))
        return dneg(ddiv(sd_log1p(dneg(d)), s1))
    elif DIST == LAW_SKEWCAUCHY:
        var wide = dsub(D64_ONE, s1)
        var share = ddiv(q, wide)
        if dle(share, D64_HALF):
            return dneg(ddiv(wide, dtanpi(share))) if dlt(share, D64_HALF) else D64_ZERO
        wide = dadd(D64_ONE, s1)
        return ddiv(wide, dtanpi(ddiv(dsub(D64_ONE, q), wide)))
    elif DIST == LAW_TUKEYLAMBDA:
        return _tukey_ppf(q, s1)
    else:
        comptime assert DIST == LAW_WRAPCAUCHY, "a law without a quantile"
        if deq(q, D64_HALF):
            return _PI
        return dmul(D64_TWO, datan_pos(ddiv(dtanpi(q), _wrap_ratio(s1))))


@always_inline
def _by_upper[DIST: Int](q: D64, s1: D64, s2: D64) -> D64:
    """The quantile at an upper tail q <= 1/2 of a law of its own."""
    comptime if DIST == LAW_ALPHA:
        return _alpha_isf(q, s1)
    elif DIST == LAW_CRYSTALBALL:
        return _crystal_isf(q, s1, s2)
    elif DIST == LAW_COSINE or DIST == LAW_HYPSECANT or DIST == LAW_TUKEYLAMBDA:
        return dneg(_by_lower[DIST](q, s1, s2))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        # its mirror is the law at 1 / kappa, taken from kappa itself: beside x = 0 the last place of 1 / kappa^2 is the answer
        var square = dmul(s1, s1)
        var d = dadd(dfma(q, square, dneg(D64_ONE)), q)  # q (1 + kappa^2) - 1
        if dle(d, D64_ZERO):
            return dneg(ddiv(_log_near_one(dmul(q, dadd(D64_ONE, square)), d), s1))
        return dmul(s1, sd_log1p(dneg(ddiv(d, square))))
    elif DIST == LAW_SKEWCAUCHY:
        return dneg(_by_lower[DIST](q, dneg(s1), s2))  # its mirror is the law at -a
    else:
        return dsub(_TWO_PI, _by_lower[DIST](q, s1, s2))


def _is_by_sides(dist: Int) -> Bool:
    """(compile time) The laws of `_by_lower` and `_by_upper`."""
    return (dist == LAW_ALPHA or dist == LAW_CRYSTALBALL or dist == LAW_COSINE or dist == LAW_HYPSECANT
            or dist == LAW_LAPLACE_ASYMMETRIC or dist == LAW_SKEWCAUCHY or dist == LAW_TUKEYLAMBDA
            or dist == LAW_WRAPCAUCHY)


#: the variable w of `integral_place`, by the support
comptime _PLACE_SINH = 0  # the real line: sinh w
comptime _PLACE_EXP = 1   # above 0: e^w
comptime _PLACE_ODDS = 2  # between two ends: lower + (upper - lower) / (1 + e^-w)


def _place_of(dist: Int) -> Int:
    """(compile time) The variable of a row from LAW_INTEGRAL_FIRST on."""
    if dist == LAW_IRWINHALL or dist == LAW_KSONE or dist == LAW_KSTWO or dist == LAW_GAUSSHYPER:
        return _PLACE_ODDS
    if dist == LAW_GENINVGAUSS or dist == LAW_DPARETO_LOGNORM or dist == LAW_STUDENTIZED_RANGE:
        return _PLACE_EXP
    return _PLACE_SINH


@always_inline
def integral_place[DIST: Int](w: D64, lower: D64, upper: D64) -> SIMD[DType.uint64, 2]:
    """x at the variable w, and the logarithm of dx / dw: the one variable in which the quantiles are solved and the moments'
    rule (core/contin_laws_moments.mojo) steps, so a tail that falls as a power of x falls as e^(-c |w|)."""
    comptime PLACE = _place_of(DIST)
    comptime if PLACE == _PLACE_SINH:
        var a = dabs(w)
        return SIMD[DType.uint64, 2](_sinh(w), dadd(dsub(a, _LN2), sd_log1p(dexp(dmul(dneg(D64_TWO), a)))))
    elif PLACE == _PLACE_EXP:
        return SIMD[DType.uint64, 2](dexp(w), w)
    else:
        var width = dsub(upper, lower)
        var x = dadd(lower, dmul(width, sd_expit(w)))
        var a = dabs(w)
        return SIMD[DType.uint64, 2](x, dsub(dsub(dlog(width), a), dmul(D64_TWO, sd_log1p(dexp(dneg(a))))))


@always_inline
def _solve_place[DIST: Int](w: D64, lower: D64, upper: D64) -> SIMD[DType.uint64, 2]:
    """What `_tail_by` and `_logpdf_by` read at w, and the logarithm the density over w has beside the latter: `integral_place`'s, but
    log x = w itself for dpareto_lognorm (`_by_log`)."""
    comptime if _by_log(DIST):
        return SIMD[DType.uint64, 2](w, D64_ZERO)
    else:
        return integral_place[DIST](w, lower, upper)


def _integral_quantile[DIST: Int, UPPER: Bool, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, mut team: Team) -> D64:
    """x whose lower (or UPPER) tail is p, 0 < p <= 1/2, of a row from LAW_INTEGRAL_FIRST on: core/contin_d64.mojo `quantile_solve`'s
    iteration over `integral_place`'s variable (a bracket grown by doubling steps, Newton steps on the tail's logarithm held
    in it, the last one from within 1e-9 of it), with the law's fourth shape. `team` forms studentized_range's integrals; the other laws read
    none of it."""
    return _integral_quantile_side[DIST](p, s1, s2, s3, s4, UPPER, team)


@always_inline
def _integral_quantile_side[DIST: Int, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool,
                                                       mut team: Team) -> D64:
    """`_integral_quantile` with the side a word: the upper tail's for `above`."""
    comptime if is_apple_gpu():
        return _integral_quantile_one[DIST](p, s1, s2, s3, s4, above, team)
    else:
        return _integral_quantile_sites[DIST](p, s1, s2, s3, s4, above, team)


@always_inline
def _solve_slope(lp: D64, slant: D64, level: D64) -> D64:
    """The slope of the tail's logarithm `level` over the solver's variable, the sign apart: from the log density `lp` at x and the
    logarithm of dx / dw, `slant`."""
    return dsub(dadd(lp, slant), level)


@always_inline
def _integral_quantile_one[DIST: Int, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool,
                                                      mut team: Team) -> D64:
    """`_integral_quantile_side` in an Apple kernel (audit w953c; core/contin_laws_integral.mojo's note above `line_log_integral`): the
    bracket's doublings and the Newton steps are turns that read the tail at one site, at the same places in the same order."""
    var lower = law_lower[DIST](s1, s2, s3)
    var upper = law_upper[DIST](s1, s2, s3)
    var w = D64_ZERO
    comptime if DIST == LAW_DPARETO_LOGNORM:
        w = s1
    var step = D64_ONE
    var lo = D64_NEG_INF
    var hi = D64_INF
    var goal = D64_ZERO
    var shape = D64_ZERO
    var closing = True  # the bracket is not closed yet
    var tries = 0
    var steps = 0
    while closing or steps < _STEPS:  # small-loop(the readings of one scalar's quantile)
        var place = _solve_place[DIST](w, lower, upper)
        var r = _tail_by[DIST](place[0], s1, s2, s3, s4, above, team)
        if closing:
            if disnan(r):
                return D64_NAN
            var closed: Bool
            if (dgt(r, p) if above else dlt(r, p)):
                lo = w
                closed = not deq(hi, D64_INF)
                w = dadd(w, step)
            else:
                hi = w
                closed = not deq(lo, D64_NEG_INF)
                w = dsub(w, step)
            step = dmul(D64_TWO, step)
            tries += 1
            if not closed and tries < (64 if _by_log(DIST) else 12):
                continue
            if deq(hi, D64_INF):
                return integral_place[DIST](lo, lower, upper)[0]
            if deq(lo, D64_NEG_INF):
                return integral_place[DIST](hi, lower, upper)[0]
            goal = dlog(p)
            shape = law_log_shape[DIST](s1, s2, s3, s4)
            w = dmul(D64_HALF, dadd(lo, hi))
            closing = False
            continue
        steps += 1
        if deq(r, p):
            break
        if (dgt(r, p) if above else dlt(r, p)):
            lo = w
        else:
            hi = w
        var next_ = D64_NAN
        if dgt(r, D64_ZERO):
            var level = dlog(r)
            var slope = _solve_slope(_logpdf_by[DIST](place[0], s1, s2, s3, shape, s4, team), place[1], level)
            var move = dmul(dsub(level, goal), dexp(dneg(slope)))
            next_ = dadd(w, move) if above else dsub(w, move)
            if not dgt(dabs(dsub(level, goal)), _E_9) and _finite(next_):  # (the one stop: `_integral_quantile_sites`)
                w = next_
                break
        if not (dgt(next_, lo) and dlt(next_, hi)):
            w = dmul(D64_HALF, dadd(lo, hi))
            if not (dgt(w, lo) and dlt(w, hi)):
                break
            continue
        w = next_
    return integral_place[DIST](w, lower, upper)[0]


@always_inline
def _integral_quantile_sites[DIST: Int, Team: LineTeam](p: D64, s1: D64, s2: D64, s3: D64, s4: D64, above: Bool,
                                                        mut team: Team) -> D64:
    """`_integral_quantile_side` in every column but an Apple kernel."""
    var lower = law_lower[DIST](s1, s2, s3)
    var upper = law_upper[DIST](s1, s2, s3)
    var w = D64_ZERO
    comptime if DIST == LAW_DPARETO_LOGNORM:
        w = s1
    var step = D64_ONE
    var lo = D64_NEG_INF
    var hi = D64_INF
    for _ in range(64 if _by_log(DIST) else 12):  # small-loop(the bracket's doublings: past +-4095 no double is left, but log x goes on)
        var r = _tail_by[DIST](_solve_place[DIST](w, lower, upper)[0], s1, s2, s3, s4, above, team)
        if disnan(r):
            return D64_NAN
        if (dgt(r, p) if above else dlt(r, p)):
            lo = w
            if not deq(hi, D64_INF):
                break
            w = dadd(w, step)
        else:
            hi = w
            if not deq(lo, D64_NEG_INF):
                break
            w = dsub(w, step)
        step = dmul(D64_TWO, step)
    if deq(hi, D64_INF):
        return integral_place[DIST](lo, lower, upper)[0]
    if deq(lo, D64_NEG_INF):
        return integral_place[DIST](hi, lower, upper)[0]
    var goal = dlog(p)
    var shape = law_log_shape[DIST](s1, s2, s3, s4)
    w = dmul(D64_HALF, dadd(lo, hi))
    for _ in range(_STEPS):  # small-loop(the Newton steps of one scalar)
        var place = _solve_place[DIST](w, lower, upper)
        var r = _tail_by[DIST](place[0], s1, s2, s3, s4, above, team)
        if deq(r, p):
            break
        if (dgt(r, p) if above else dlt(r, p)):
            lo = w
        else:
            hi = w
        var next_ = D64_NAN
        if dgt(r, D64_ZERO):
            var level = dlog(r)
            var slope = _solve_slope(_logpdf_by[DIST](place[0], s1, s2, s3, shape, s4, team), place[1], level)
            var move = dmul(dsub(level, goal), dexp(dneg(slope)))
            next_ = dadd(w, move) if above else dsub(w, move)
            # (the one stop is the tail's: within 1e-9 of the goal, and the step taken from there squares it. A step in w below
            # 1e-9 ends nothing: a law far narrower than 1 moves that little while its tail is still off, lanes w831 and w836.
            # Where the density has left the float64 range before the tail the step is infinite, and the bracket is halved to its
            # end: landau.isf(1e-300) was inf, lane w868)
            if not dgt(dabs(dsub(level, goal)), _E_9) and _finite(next_):
                w = next_
                break
        if not (dgt(next_, lo) and dlt(next_, hi)):
            w = dmul(D64_HALF, dadd(lo, hi))
            if not (dgt(w, lo) and dlt(w, hi)):
                break
            continue
        w = next_
    return integral_place[DIST](w, lower, upper)[0]


def is_power_law(dist: Int) -> Bool:
    """(compile time) The law is a power of a base law (`law_log_quantile`): at a large power x stands next to 1."""
    return (dist == LAW_BURR or dist == LAW_MIELKE or dist == LAW_BURR12 or dist == LAW_INVWEIBULL or dist == LAW_KAPPA3
            or dist == LAW_GENGAMMA or dist == LAW_NAKAGAMI)


def law_log_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64) -> D64:
    """log x of `law_quantile` of an `is_power_law` law, so x - 1 keeps its digits (lane w831)."""
    comptime SIDE = _side(DIST)
    comptime if DIST == LAW_GENGAMMA or DIST == LAW_NAKAGAMI:
        var high = _gamma_falls[DIST](s1, s2) != UPPER
        var y = d_gamma_inv_of(s1, q, high)
        if dlt(y, _E_300):
            var ly = gamma_low_quantile[True](s1, q) if high else gamma_low_quantile[False](s1, q)
            return ddiv(ly, s2) if DIST == LAW_GENGAMMA else dmul(D64_HALF, dsub(ly, dlog(s1)))
        return ddiv(dlog(y), s2) if DIST == LAW_GENGAMMA else dmul(D64_HALF, _log_ratio(y, s1))
    else:
        var e = dneg(dlog(q)) if UPPER == (SIDE == 1) else dneg(sd_log1p(dneg(q)))
        comptime if DIST == LAW_BURR12:
            return ddiv(_log_expm1(ddiv(e, s2)), s1)
        elif DIST == LAW_INVWEIBULL:
            return dneg(ddiv(dlog(e), s1))
        elif DIST == LAW_KAPPA3:
            return ddiv(dsub(dlog(s1), _log_expm1(dmul(s1, e))), s1)
        else:
            comptime assert DIST == LAW_BURR or DIST == LAW_MIELKE, "a law that is no power"
            var cd = _burr_shapes[DIST](s1, s2)
            return dneg(ddiv(_log_expm1(ddiv(e, cd[1])), cd[0]))


@always_inline
def _argus_quantile_turns(q: D64, s1: D64, s2: D64, s3: D64, asked_upper: Bool) -> D64:
    """argus' quantile as an Apple kernel calls it (`_argus_quantile_form`: the case a run-time word)."""
    return _argus_quantile_form[True](q, s1, s2, s3, asked_upper)


@always_inline
def _argus_quantile_form[ONE_SITE: Bool](q: D64, s1: D64, s2: D64, s3: D64, asked_upper: Bool) -> D64:
    """argus' quantile, `_argus_quantile_arm`, called as an Apple kernel calls it (ONE_SITE: once, `small` a run-time word) or as
    every other column does (once a case with the word written out). On the smaller of the two tails, p, 1 - q exact above
    1/2 (lane w867: x at the upper tail 1 - 1e-9 is 1 less a number next to 1 under a square root, and kept five digits).
    The same words both ways: checks/native_tests/one_site_forms.mojo."""
    var other = dgt(q, D64_HALF)
    var p = dsub(D64_ONE, q) if other else q
    var upper = other != asked_upper
    var top = dmul(D64_HALF, dmul(s1, s1))
    var small = not upper and dlt(p, _TENTH)
    comptime if ONE_SITE:
        return _argus_quantile_arm(p, s1, s2, s3, top, upper, small)
    else:
        if small:
            return _argus_quantile_arm(p, s1, s2, s3, top, False, True)  # (a small LOWER tail)
        return _argus_quantile_arm(p, s1, s2, s3, top, upper, False)


@always_inline
def _argus_quantile_arm(p: D64, s1: D64, s2: D64, s3: D64, top: D64, upper: Bool, small: Bool) -> D64:
    """x whose lower (or `upper`) tail is p <= 1/2, ONE BODY (lane w961; `law_quantile`'s argus row was the other columns'
    statements beside this one for an Apple kernel, and is deleted). The incomplete gamma function at 3/2 stands at one site
    and its inverse at one site (the row named the first seven times and the second twice: its two kernels were 2.37 million
    instructions). The site's turns: P(3/2, T), the law's whole mass; Q(3/2, T) where a small lower tail reads it; then,
    for a small lower tail (`small`), the read of each of Newton's three steps on the mass itself.
    FEWER READS ON EVERY COLUMN, the same bits: each Newton step read P(3/2, T) or Q(3/2, T) again, and the law's
    `law_log_shape` read P(3/2, T) once more; they are the first two turns' words. Q(3/2, T) is read only where it is used
    (T > 1: the sum `summed`, and every step over an interval above 1 long). `small` is a compile-time word everywhere but
    in an Apple kernel."""
    var summed = small and dgt(top, D64_ONE)  # the gamma law's own upper tail at y, a sum of two positive parts (lane w817)
    var whole = D64_ZERO
    var beyond = D64_ZERO
    var x = D64_ZERO
    var shape = D64_ZERO
    var turns = 5 if small else 2
    for turn in range(turns):  # small-loop(the whole mass, the tail beyond T, Newton's three steps)
        var at = top
        var high = False
        var reads = True
        var width = D64_ZERO
        if turn == 1:
            high = True
            reads = summed
        elif turn >= 2:  # (the mass over [T (1 - x^2), T] at x: `_argus_tail_arm`'s three cases)
            var share = dmul(x, x)
            width = dmul(top, share)
            if dgt(width, D64_ONE):
                at = dsub(top, width)
                high = True
            elif dgt(dmul(dfrom_int(5), share), _THREE):
                at = dmul(top, dmul(dsub(D64_ONE, x), dadd(D64_ONE, x)))
            else:
                reads = False
        var g = D64_ZERO
        if reads:
            g = d_gamma_side(_THREE_HALVES, at, high)
        if turn == 0:
            whole = g
        elif turn == 1:
            beyond = g
            var y = d_gamma_inv_of(
                _THREE_HALVES, dadd(dmul(p, whole), beyond) if summed else dmul(p if upper else dsub(D64_ONE, p), whole), summed,
            )
            x = dsqrt(dmax(D64_ZERO, dsub(D64_ONE, ddiv(y, top))))
            if small:
                # a small lower tail: x from its head p P = 2 top^(3/2) e^-top x^2 / sqrt(pi) where the square lost its digits,
                # then Newton steps on the mass itself
                if dlt(x, _E_3):
                    var head = ddiv(dmul(dmul(p, whole), dsqrt(_PI)), dmul(D64_TWO, dmul(top, dsqrt(top))))
                    x = dsqrt(dmul(head, dexp(top)))
                shape = _argus_shape_of(whole, s1)
        else:
            var mass = (dsub(g, beyond) if high else dsub(whole, g)) if reads else _argus_rule(top, width)
            var over = dsub(ddiv(mass, whole), p)
            x = dsub(x, dmul(over, dexp(dneg(_law_density[LAW_ARGUS](x, s1, s2, s3, shape)))))
    return x


def law_quantile[DIST: Int, UPPER: Bool](q: D64, s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """x whose lower tail (or, for UPPER, whose upper tail) is q, 0 < q < 1: the complement 1 - q is formed only where it is
    exact (q >= 1/2) or through log1p."""
    comptime SIDE = _side(DIST)
    comptime if DIST < CONT_COUNT:
        return cont_quantile[DIST, UPPER](q, s1, s2, s3)
    elif DIST >= LAW_INTEGRAL_FIRST:
        var alone = LoneWorker()
        return _integral_quantile_of[DIST, UPPER](q, s1, s2, s3, s4, alone)
    elif SIDE != 0:
        var e = dneg(dlog(q)) if UPPER == (SIDE == 1) else dneg(sd_log1p(dneg(q)))
        return _law_hazard_inverse[DIST](dlog(e), e, s1, s2, s3)
    elif _is_cut(DIST):
        return _cut_quantile[DIST, UPPER](q, s1, s2, s3)
    elif _is_gamma_map(DIST):
        return _gamma_quantile[DIST, UPPER](q, s1, s2)
    elif _is_two_sided(DIST):
        var low = dle(q, D64_HALF)
        var r = _side_quantile[DIST](q if low else dsub(D64_ONE, q), s1)
        return r if low == UPPER else dneg(r)
    elif _is_by_sides(DIST):
        var low = dle(q, D64_HALF)
        var p = q if low else dsub(D64_ONE, q)
        return _by_upper[DIST](p, s1, s2) if low == UPPER else _by_lower[DIST](p, s1, s2)
    elif DIST == LAW_GIBRAT:
        return cont_quantile[CONT_LOGNORM, UPPER](q, D64_ONE, s2, s3)
    elif DIST == LAW_WALD:
        return cont_quantile[CONT_INVGAUSS, UPPER](q, D64_ONE, s2, s3)
    elif DIST == LAW_RECIPINVGAUSS:
        return ddiv(D64_ONE, cont_quantile[CONT_INVGAUSS, not UPPER](q, s1, s2, s3))
    elif DIST == LAW_VONMISES_LINE:
        return cont_quantile[CONT_VONMISES, UPPER](q, s1, s2, s3)
    elif DIST == LAW_RICE:
        return dsqrt(cont_quantile[CONT_NCX2, UPPER](q, D64_TWO, dmul(s1, s1), s3))
    elif DIST == LAW_ANGLIT:
        var x = dsub(_arc_of(q), _QUARTER_PI)
        return dneg(x) if UPPER else x
    elif DIST == LAW_ARCSINE:
        var t = dmul(D64_HALF, q)
        var s = dcospi(t) if UPPER else dsinpi(t)
        return dmul(s, s)
    elif DIST == LAW_ARGUS and is_apple_gpu():
        return _argus_quantile_form[True](q, s1, s2, s3, UPPER)
    elif DIST == LAW_ARGUS:
        return _argus_quantile_form[False](q, s1, s2, s3, UPPER)  # (the one body, `_argus_quantile_arm`)
    elif DIST == LAW_BETAPRIME or DIST == LAW_JF_SKEW_T:
        # the log odds of the beta law: log x, or 2 asinh(x / sqrt(a + b)), whose e^l may leave the float64 range at a small shape
        var rest = dsub(D64_ONE, q)
        var l = d_beta_odds_inv(s1, s2, rest if UPPER else q, q if UPPER else rest)
        comptime if DIST == LAW_JF_SKEW_T:
            return dmul(dsqrt(dadd(s1, s2)), _sinh(dmul(D64_HALF, l)))
        else:
            return dexp(l)
    elif DIST == LAW_BRADFORD:
        var whole = sd_log1p(s1)
        comptime if UPPER:
            # from the end it is near: 1 less the distance to the upper one cancelled where that is most of 1 (lane w867)
            if dgt(q, D64_HALF) or dgt(dmul(q, whole), D64_ONE):
                return ddiv(sd_expm1(dmul(dsub(D64_ONE, q), whole)), s1)
            return dadd(D64_ONE, ddiv(dmul(dadd(D64_ONE, s1), sd_expm1(dneg(dmul(q, whole)))), s1))
        else:
            return ddiv(sd_expm1(dmul(q, whole)), s1)
    elif DIST == LAW_FATIGUELIFE:
        var z = sd_ndtri(q)
        return dexp(dmul(D64_TWO, _asinh(dmul(dmul(D64_HALF, s1), dneg(z) if UPPER else z))))
    elif DIST == LAW_FOLDCAUCHY:
        # tan(pi F) = 2 x / (1 + c^2 - x^2)
        var square = dadd(D64_ONE, dmul(s1, s1))
        if deq(q, D64_HALF):
            return dsqrt(square)
        var small = dlt(q, D64_HALF)
        var t = dtanpi(q if small else dsub(D64_ONE, q))
        var root = dadd(D64_ONE, dsqrt(dadd(D64_ONE, dmul(dmul(t, t), square))))
        return ddiv(root, t) if small == UPPER else ddiv(dmul(t, square), root)
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        var x: D64
        comptime if UPPER == (DIST == LAW_LEVY):
            x = ddiv(D64_HALF, d_gammaincinv(D64_HALF, q))
        else:
            var z = sd_ndtri(dmul(D64_HALF, q))
            x = ddiv(D64_ONE, dmul(z, z))
        return dneg(x) if DIST == LAW_LEVY_L else x
    elif DIST == LAW_LOGUNIFORM:
        # from the end the smaller tail is at, by the root of the ratio twice: the ratio of a wide law's ends, e^921 at 1e-200 .. 1e200,
        # is above the float64 range (lane w868: its quantiles from 0.77 on were its upper end)
        var low = dle(q, D64_HALF)
        var part = dmul(D64_HALF, dmul(q if low else dsub(D64_ONE, q), _log_ratio(s2, s1)))
        var from_top = low == UPPER
        var root = dexp(dneg(part) if from_top else part)
        return dmin(s2, dmax(s1, dmul(dmul(s2 if from_top else s1, root), root)))
    elif DIST == LAW_MOYAL:
        comptime if UPPER:
            if dlt(q, _E_8):
                # sqrt(2 / pi) z (1 - z^2 / 6) = q, z = e^(-x / 2)
                var z = dmul(q, dsqrt(_HALF_PI))
                return dneg(dmul(D64_TWO, dlog(z)))
            return dneg(dlog(dmul(D64_TWO, d_gammaincinv(D64_HALF, q))))
        else:
            return dneg(dmul(D64_TWO, dlog(dneg(sd_ndtri(dmul(D64_HALF, q))))))
    elif DIST == LAW_RDIST or DIST == LAW_SEMICIRCULAR:
        var a = dmul(D64_HALF, s1) if DIST == LAW_RDIST else _THREE_HALVES
        if deq(q, D64_HALF):
            return D64_ZERO
        var low = dle(q, D64_HALF)
        var u = d_betaincinv(a, a, q if low else dsub(D64_ONE, q))
        var x = dsub(D64_ONE, dmul(D64_TWO, u))
        return x if low == UPPER else dneg(x)
    elif DIST == LAW_TRAPEZOID:
        return _trapezoid_quantile[UPPER](q, s1, s2)
    else:
        comptime assert (DIST == LAW_EXPONNORM or DIST == LAW_FOLDNORM or DIST == LAW_KSTWOBIGN
                         or DIST == LAW_REL_BREITWIGNER), "a law without a quantile"
        comptime if is_apple_gpu():
            var asked = dle(q, D64_HALF)
            return _law_solve_side[DIST](q if asked else dsub(D64_ONE, q), s1, asked == UPPER)
        else:
            if dle(q, D64_HALF):
                return _law_solve[DIST, UPPER](q, s1)
            return _law_solve[DIST, not UPPER](dsub(D64_ONE, q), s1)
