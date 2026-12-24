# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ELEMENTWISE SPECIAL FUNCTIONS OF A COMPLEX ARGUMENT over pairs of binary64 words (lane w792, 2026-12-23), one body each
for the host loop and every kernel. SciPy's compiled sources are not installed: these are the published definitions (DLMF) and
standard methods. A complex number on a branch cut counts as on its upper side when its imaginary part is +0 or above.

  z_loggamma    the branch continuous off the negative axis: Stirling's series from |z| = 7 on; below it the upward shift, the
                turns of the product counted; the series about 1 and 2, where the value is 0; the reflection for Re z < 0.1
  z_gamma, z_rgamma   exp(+-loggamma): their relative error is |loggamma| units in the last place
  z_digamma     the shift to Re z >= 10 and the asymptotic series; the reflection for Re z < 0
  z_erf, z_erfc, z_ndtr, z_log_ndtr   made of w (core/special_erf_d64.mojo)
  z_fresnel     the power series for |z| < 1.5, else two values of erf (DLMF 7.5.8)
  z_exp1        the ascending series near 0 and along the negative axis, the asymptotic series far along it, Lentz's fraction
                elsewhere; z_expi, z_shichi and z_sici are made of it past |z| = 4 and their own series before
  z_spence      Li_2(1 - z) by the series in log(1 - w), |w| <= 1 and Re w <= 1/2 after at most two transformations
  z_zeta        Euler and Maclaurin's sum from |s| + 12 terms on; the functional equation for Re s < 0
  z_wrightomega Lambert's W on the branch the unwinding number names; Newton's steps where exp(z) leaves the range
  z_rf, z_rd, z_rc, z_rg   Carlson's duplication in complex words

THE ACCURACY is that of the value as a whole: some units in the last place of |value| times the size of the logarithm that is
exponentiated; a part far smaller than the other carries the other's rounding. THE CAPS: the fractions 2000 steps, the series
300 terms, zeta 10^6 terms (NaN past |Im s| of about that). No state, no allocation, no launch."""
from std.memory import bitcast
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI, dcosh, dcospi, dsinh, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dceil_int, ddiv, deq, dexp, dfloor,
    dfrom_int, dge, dgt, disnan, dle, dlog, dlt, dmax, dmul, dneg, dsqrt, dsub,
)
from core.dd_words import dd_add, dd_mul, dd_of
from core.special_d64 import (
    sd_digamma_pub, sd_erf, sd_erfc, sd_expm1, sd_gammaln_pub, sd_log1p_core, sd_ndtr, sd_zeta_riemann, _sd_is_inf,
    _sd_is_integer,
)
from core.special_dist_d64 import sx_lambertw, sx_wrightomega, sx_zetac
from core.special_elem_d64 import sx_cosm1, sx_expi, sx_shichi, sx_sici, sx_sincos, sx_spence
from core.special_erf_d64 import sx_erfi_complex, sx_fresnel, sx_wofz, _exp_neg_z_square
from core.special_gamma_d64 import sx_gamma, sx_rgamma
from core.tails_d64 import d_log_ndtr
from core.z64_words import (
    Z64, z_add, z_div, z_exp, z_log, z_mul, z_neg, z_of, z_size, z_spread, z_sqrt, z_sub, z_times,
)

comptime ZFour = SIMD[DType.uint64, 4]

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _0_1 = bitcast[DType.uint64](Float64(0.1))
comptime _0_2 = bitcast[DType.uint64](Float64(0.2))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _FIVE = bitcast[DType.uint64](Float64(5.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _SEVEN = bitcast[DType.uint64](Float64(7.0))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _TWELVE = bitcast[DType.uint64](Float64(12.0))
comptime _20 = bitcast[DType.uint64](Float64(20.0))
comptime _FORTY = bitcast[DType.uint64](Float64(40.0))
comptime _FIFTY = bitcast[DType.uint64](Float64(50.0))
comptime _MILLION = bitcast[DType.uint64](Float64(1.0e6))
comptime _1EM8 = bitcast[DType.uint64](Float64(1.0e-8))
comptime _THIRD = bitcast[DType.uint64](Float64(1.0 / 3.0))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
comptime _PI2_6 = bitcast[DType.uint64](Float64(1.6449340668482264))
comptime _INV_TWO_PI = bitcast[DType.uint64](Float64(0.15915494309189535))
comptime _INV_SQRT2 = bitcast[DType.uint64](Float64(0.7071067811865476))
comptime _LOG_2 = bitcast[DType.uint64](Float64(0.6931471805599453))
#: log(pi), log(2 pi) and half of it
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _LOG_TWO_PI = bitcast[DType.uint64](Float64(1.8378770664093453))
comptime _HALF_LOG_TWO_PI = bitcast[DType.uint64](Float64(0.9189385332046728))
comptime _EULER = bitcast[DType.uint64](Float64(0.5772156649015329))
#: 1 less Euler's constant
comptime _ONE_LESS_EULER = bitcast[DType.uint64](Float64(0.42278433509846713))
comptime _HALF_SQRT_PI = bitcast[DType.uint64](Float64(0.8862269254527579))
comptime _SQRT_PI = bitcast[DType.uint64](Float64(1.7724538509055159))
comptime _TERM_STOP = UInt64(0x3C80000000000000)
comptime _FACTOR_STOP = UInt64(0x3CB0000000000000)
#: how far below the mean the spread must be, times it (core/special_ellip_d64.mojo)
comptime _RF_SPREAD = bitcast[DType.uint64](Float64(400.0))
comptime _RD_SPREAD = bitcast[DType.uint64](Float64(600.0))
comptime _RC_SPREAD = bitcast[DType.uint64](Float64(100.0))


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def z_nan() -> Z64:
    return Z64(D64_NAN, D64_NAN)


@always_inline
def z_isnan(z: Z64) -> Bool:
    return disnan(z[0]) or disnan(z[1])


@always_inline
def z_isinf(z: Z64) -> Bool:
    return _sd_is_inf(z[0]) or _sd_is_inf(z[1])


@always_inline
def z_conj(z: Z64) -> Z64:
    return Z64(z[0], dneg(z[1]))


@always_inline
def z_times_i(z: Z64) -> Z64:
    return Z64(dneg(z[1]), z[0])


@always_inline
def z_is_real(z: Z64) -> Bool:
    return deq(z[1], D64_ZERO)


@always_inline
def z_turn(turns: D64) -> Z64:
    """exp(i pi turns), exact at the half turns."""
    return Z64(dcospi(turns), dsinpi(turns))


@always_inline
def z_grown(z: Z64, e: D64) -> Z64:
    """z exp(e), the exponential in two halves; a part that is 0 stays 0."""
    if deq(e, D64_ZERO):
        return z
    var half = dexp(dmul(D64_HALF, e))
    return Z64(z[0] if deq(z[0], D64_ZERO) else dmul(dmul(z[0], half), half),
               z[1] if deq(z[1], D64_ZERO) else dmul(dmul(z[1], half), half))


# ---------------------------------------------------------------- exponentials and logarithms


def z_expm1(z: Z64) -> Z64:
    """exp(z) - 1."""
    if z_isnan(z):
        return z_nan()
    if z_is_real(z):
        return Z64(sd_expm1(z[0]), z[1])
    var wave = sx_sincos(z[1])
    var rise = sd_expm1(z[0])
    var im = dmul(dadd(rise, D64_ONE), wave[0])
    return Z64(dadd(dmul(rise, wave[1]), sx_cosm1(z[1])), im)


def z_log1p(z: Z64) -> Z64:
    """log(1 + z): for |z| < 1 its real part from 2 x + x^2 + y^2 in double words, which cancels beside the circle |1 + z| = 1."""
    if z_isnan(z):
        return z_nan()
    if deq(z[0], dneg(D64_ONE)) and z_is_real(z):
        return Z64(D64_NEG_INF, z[1])
    var beside = Z64(dadd(D64_ONE, z[0]), z[1])
    if not dlt(z_size(z), D64_ONE):
        return z_log(beside)
    var x = dd_of(z[0])
    var y = dd_of(z[1])
    var sum = dd_add(dd_add(dd_mul(x, x), dd_mul(y, y)), dd_of(dmul(D64_TWO, z[0])))
    if dlt(sum[0], dneg(D64_HALF)):
        return z_log(beside)
    return Z64(dmul(D64_HALF, sd_log1p_core(sum[0])), datan2_words(z[1], beside[0]))


def z_xlogy(x: Z64, y: Z64, one_more: Bool) -> Z64:
    """x log(y), or x log(1 + y) (`one_more`); 0 at x = 0 for every y that is a number."""
    if deq(x[0], D64_ZERO) and deq(x[1], D64_ZERO) and not z_isnan(y):
        return z_of(D64_ZERO)
    return z_mul(x, z_log1p(y) if one_more else z_log(y))


# ---------------------------------------------------------------- the gamma family


@always_inline
def _stirling_term(k: Int) -> D64:
    """B_2k / (2 k (2 k - 1)), k = 1 .. 8."""
    if k <= 4:
        if k <= 2:
            return ddiv(D64_ONE, dfrom_int(12)) if k == 1 else ddiv(D64_ONE, dfrom_int(-360))
        return ddiv(D64_ONE, dfrom_int(1260)) if k == 3 else ddiv(D64_ONE, dfrom_int(-1680))
    if k <= 6:
        return ddiv(D64_ONE, dfrom_int(1188)) if k == 5 else ddiv(dfrom_int(-691), dfrom_int(360360))
    return ddiv(D64_ONE, dfrom_int(156)) if k == 7 else ddiv(dfrom_int(-3617), dfrom_int(122400))


def _stirling(z: Z64) -> Z64:
    """log Gamma(z) for |z| >= 7 off the negative axis: the term left out is below 1e-15."""
    var inverse = z_div(z_of(D64_ONE), z)
    var square = z_mul(inverse, inverse)
    var tail = z_of(_stirling_term(8))
    for k in range(7, 0, -1):  # small-loop(the series' seven terms)
        tail = z_add(z_mul(tail, square), z_of(_stirling_term(k)))
    var lead = z_sub(z_mul(Z64(dsub(z[0], D64_HALF), z[1]), z_log(z)), z)
    return z_add(Z64(dadd(lead[0], _HALF_LOG_TWO_PI), lead[1]), z_mul(tail, inverse))


def _loggamma_near_one(w: Z64) -> Z64:
    """log Gamma(1 + w), |w| <= 1/5: -log(1 + w) + (1 - gamma) w + sum_k>=2 (zeta(k) - 1) (-w)^k / k (DLMF 5.7.3)."""
    var minus = z_neg(w)
    var power = minus
    var total = z_sub(z_times(w, _ONE_LESS_EULER), z_log1p(w))
    for k in range(2, 24):  # small-loop(the series' terms of one scalar: under eighteen)
        power = z_mul(power, minus)
        var term = z_times(power, ddiv(sx_zetac(dfrom_int(k)), dfrom_int(k)))
        total = z_add(total, term)
        if dle(z_spread(term), dmul(z_spread(total), _TERM_STOP)):
            break
    return total


@always_inline
def _is_pole(z: Z64) -> Bool:
    """z = 0, -1, -2, .."""
    return z_is_real(z) and dle(z[0], D64_ZERO) and _sd_is_integer(z[0])


def _loggamma_right(z_in: Z64) -> Z64:
    """log Gamma(z) for Re z >= 0.1, Im z >= 0."""
    if dge(z_in[0], _SEVEN) or dge(z_in[1], _SEVEN):
        return _stirling(z_in)
    var one = Z64(dsub(z_in[0], D64_ONE), z_in[1])
    if dle(z_size(one), _0_2):
        return _loggamma_near_one(one)
    var two = Z64(dsub(z_in[0], D64_TWO), z_in[1])
    if dle(z_size(two), _0_2):  # Gamma(z) = (z - 1) Gamma(z - 1)
        return z_add(z_log1p(two), _loggamma_near_one(two))
    var z = z_in
    var product = z_of(D64_ONE)
    var turns = 0
    var below = False
    for _ in range(8):  # small-loop(the factors z, z + 1, .. of one scalar: at most seven)
        if dge(z[0], _SEVEN):
            break
        product = z_mul(product, z)
        var now = dlt(product[1], D64_ZERO)
        if now and not below:
            turns += 1
        below = now
        z = Z64(dadd(z[0], D64_ONE), z[1])
    var value = z_sub(_stirling(z), z_log(product))
    return Z64(value[0], dsub(value[1], dmul(_TWO_PI, dfrom_int(turns))))


def z_loggamma(z: Z64) -> Z64:
    """log Gamma(z), analytic off the negative axis and real on the positive one. NaN at a pole and for NaN."""
    if z_isnan(z) or _is_pole(z):
        return z_nan()
    if z_isinf(z):
        return Z64(D64_INF, D64_ZERO) if z[0] == D64_INF and z_is_real(z) else z_nan()
    if z_is_real(z):
        if dgt(z[0], D64_ZERO):
            return Z64(sd_gammaln_pub(z[0]), z[1])
        # the upper side: arg Gamma falls by pi at each pole on the way left
        return Z64(sd_gammaln_pub(z[0]), dmul(D64_PI, dfloor(z[0])))
    var below = dlt(z[1], D64_ZERO)
    var at = Z64(z[0], dabs(z[1]))
    var value: Z64
    if dge(at[0], _0_1) or dge(at[1], _SEVEN):
        value = _loggamma_right(at) if dge(at[0], _0_1) else _stirling(at)
    else:
        # log pi - log sin(pi z) - log Gamma(1 - z), on the sheet the turns of the sine ask for
        var angle = dmul(D64_PI, at[1])
        var sine = Z64(dmul(dsinpi(at[0]), dcosh(angle)), dmul(dcospi(at[0]), dsinh(angle)))
        var sheet = dmul(_TWO_PI, dfloor(dadd(dmul(D64_HALF, at[0]), _QUARTER)))
        var other = z_conj(_loggamma_right(Z64(dsub(D64_ONE, at[0]), at[1])))
        value = z_sub(z_sub(Z64(_LOG_PI, sheet), z_log(sine)), other)
    return z_conj(value) if below else value


def z_gamma(z: Z64) -> Z64:
    """Gamma(z): NaN at a pole and for NaN."""
    if z_isnan(z) or _is_pole(z):
        return z_nan()
    if z_is_real(z):
        return Z64(sx_gamma(z[0]), z[1])
    return z_exp(z_loggamma(z))


def z_rgamma(z: Z64) -> Z64:
    """1 / Gamma(z), entire: 0 at the poles of Gamma."""
    if z_isnan(z):
        return z_nan()
    if z_is_real(z):
        return Z64(sx_rgamma(z[0]), z[1])
    return z_exp(z_neg(z_loggamma(z)))


def z_factorialk(n: Z64, k: Z64) -> Z64:
    """k^((n - 1) / k) Gamma(n / k + 1) / Gamma(1 / k + 1), the continuation of the multifactorial of step k with the value 1 at 1
    (SciPy's extend='complex'), k^w of the principal logarithm; Gamma(n + 1) for k = 1. NaN at its poles and for NaN."""
    if z_isnan(n) or z_isnan(k):
        return z_nan()
    var one = z_of(D64_ONE)
    if z_is_real(k) and deq(k[0], D64_ONE):
        return z_gamma(z_add(n, one))
    var power = z_exp(z_mul(z_div(z_sub(n, one), k), z_log(k)))
    var tail = z_mul(z_gamma(z_add(z_div(n, k), one)), z_rgamma(z_add(z_div(one, k), one)))
    return z_mul(power, tail)


@always_inline
def _cotangent(z: Z64) -> Z64:
    """cot(pi z), z no whole number: (sin cos - i sinh cosh) / (sin^2 + sinh^2)."""
    if dgt(dabs(z[1]), _TWELVE):
        return Z64(D64_ZERO, _signed(D64_ONE, dgt(z[1], D64_ZERO)))
    var s = dsinpi(z[0])
    var c = dcospi(z[0])
    var angle = dmul(D64_PI, z[1])
    var sh = dsinh(angle)
    var under = dadd(dmul(s, s), dmul(sh, sh))
    return Z64(ddiv(dmul(s, c), under), dneg(ddiv(dmul(sh, dcosh(angle)), under)))


@always_inline
def _digamma_term(k: Int) -> D64:
    """B_2k / (2 k), k = 1 .. 8: Stirling's term times 2 k - 1."""
    return dmul(_stirling_term(k), dfrom_int(2 * k - 1))


def z_digamma(z_in: Z64) -> Z64:
    """psi(z) = Gamma'(z) / Gamma(z): NaN at a pole and for NaN."""
    if z_isnan(z_in) or _is_pole(z_in) or z_isinf(z_in):
        return z_nan()
    if z_is_real(z_in):
        return Z64(sd_digamma_pub(z_in[0]), z_in[1])
    var turned = dlt(z_in[0], D64_ZERO)
    var z = Z64(dsub(D64_ONE, z_in[0]), dneg(z_in[1])) if turned else z_in
    var total = z_of(D64_ZERO)
    if dlt(dabs(z[1]), _TEN):
        for _ in range(10):  # small-loop(the shifts of one scalar: at most ten)
            if dge(z[0], _TEN):
                break
            total = z_sub(total, z_div(z_of(D64_ONE), z))
            z = Z64(dadd(z[0], D64_ONE), z[1])
    var inverse = z_div(z_of(D64_ONE), z)
    var square = z_mul(inverse, inverse)
    var tail = z_of(_digamma_term(8))
    for k in range(7, 0, -1):  # small-loop(the series' seven terms)
        tail = z_add(z_mul(tail, square), z_of(_digamma_term(k)))
    total = z_add(total, z_sub(z_sub(z_log(z), z_times(inverse, D64_HALF)), z_mul(tail, square)))
    if turned:  # psi(1 - z) - pi cot(pi z)
        total = z_sub(total, z_times(_cotangent(z_in), D64_PI))
    return total


# ---------------------------------------------------------------- the error functions


def z_erf(z: Z64) -> Z64:
    """erf(z) = i erfi(-i z)."""
    if z_is_real(z):
        return Z64(sd_erf(z[0]), z[1])
    var w = sx_erfi_complex(z[1], dneg(z[0]))
    return Z64(dneg(w[1]), w[0])


def z_erfc(z: Z64) -> Z64:
    """erfc(z) = exp(-z^2) w(i z) for Re z >= 0, 2 - erfc(-z) to the left."""
    if z_isnan(z):
        return z_nan()
    if z_is_real(z):
        return Z64(sd_erfc(z[0]), dneg(z[1]))
    var left = dlt(z[0], D64_ZERO)
    var at = z_neg(z) if left else z
    var value = z_mul(_exp_neg_z_square(at[0], at[1]), sx_wofz(dneg(at[1]), at[0]))
    return Z64(dsub(D64_TWO, value[0]), dneg(value[1])) if left else value


def z_ndtr(z: Z64) -> Z64:
    """The normal distribution function: erfc(-z / sqrt 2) / 2."""
    if z_is_real(z):
        return Z64(sd_ndtr(z[0]), z[1])
    return z_times(z_erfc(z_times(z, dneg(_INV_SQRT2))), D64_HALF)


def z_log_ndtr(z: Z64) -> Z64:
    """The principal logarithm of `z_ndtr`: log(1 - erfc(z / sqrt 2) / 2) for Re z > 0, else -z^2 / 2 + log(w(-i z / sqrt 2) / 2),
    its imaginary part brought back to (-pi, pi]."""
    if z_isnan(z):
        return z_nan()
    if z_is_real(z):
        return Z64(d_log_ndtr(z[0]), z[1])
    if dgt(z[0], D64_ZERO):
        return z_log1p(z_times(z_erfc(z_times(z, _INV_SQRT2)), dneg(D64_HALF)))
    # w at i t, t = -z / sqrt 2
    var w = sx_wofz(dmul(z[1], _INV_SQRT2), dneg(dmul(z[0], _INV_SQRT2)))
    var wave = sx_sincos(dneg(dmul(z[0], z[1])))
    var turned = z_mul(w, Z64(wave[1], wave[0]))
    var level = dmul(D64_HALF, dmul(dsub(z[1], z[0]), dadd(z[1], z[0])))
    return Z64(dsub(dadd(level, dlog(z_size(w))), _LOG_2), datan2_words(turned[1], turned[0]))


def z_fresnel(z: Z64) -> ZFour:
    """(S(z), C(z)) as four words."""
    if z_isnan(z):
        return ZFour(D64_NAN)
    if z_is_real(z):
        var plain = sx_fresnel(z[0])
        return ZFour(plain[0], z[1], plain[1], z[1])
    if dlt(z_size(z), _1_5):
        # z t^j / (j! (2 j + 1)), t = pi z^2 / 2, to C for an even j and S for an odd one, the signs of each alternating
        var t = z_times(z_mul(z, z), _HALF_PI)
        var power = z
        var s = z_of(D64_ZERO)
        var c = z
        for j in range(1, 40):  # small-loop(the series' terms of one scalar: |t| is at most 3.54)
            power = z_times(z_mul(power, t), ddiv(D64_ONE, dfrom_int(j)))
            var term = z_times(power, ddiv(_signed(D64_ONE, (j & 2) != 0), dfrom_int(2 * j + 1)))
            if (j & 1) != 0:
                s = z_add(s, term)
            else:
                c = z_add(c, term)
            if dle(z_spread(term), dmul(z_spread(s), _TERM_STOP)):
                break
        return ZFour(s[0], s[1], c[0], c[1])
    # C +- i S = (1 +- i) / 2 erf((1 -+ i) sqrt(pi) z / 2)
    var half = z_times(z, _HALF_SQRT_PI)
    var a = z_erf(Z64(dadd(half[0], half[1]), dsub(half[1], half[0])))
    var b = z_erf(Z64(dsub(half[0], half[1]), dadd(half[1], half[0])))
    a = z_times(Z64(dsub(a[0], a[1]), dadd(a[0], a[1])), D64_HALF)
    b = z_times(Z64(dadd(b[0], b[1]), dsub(b[1], b[0])), D64_HALF)
    var c = z_times(z_add(a, b), D64_HALF)
    var d = z_times(z_sub(a, b), D64_HALF)
    return ZFour(d[1], dneg(d[0]), c[0], c[1])


def z_modfresnel(x: D64, minus: Bool) -> ZFour:
    """(F, K) of a real x, F+- = int_x^inf exp(+-i t^2) dt and K+- = exp(-+i (x^2 + pi / 4)) F+- / sqrt(pi) (`minus`: the lower
    signs, the conjugates): K+ = w(exp(i pi / 4) x) / 2."""
    if disnan(x):
        return ZFour(D64_NAN)
    if _sd_is_inf(x):
        if dgt(x, D64_ZERO):
            return ZFour(D64_ZERO)
        var all = dmul(_SQRT_PI, _INV_SQRT2)
        return ZFour(all, _signed(all, minus), D64_NAN, D64_NAN)
    var a = dmul(x, _INV_SQRT2)
    var w = sx_wofz(a, a)
    var k = Z64(dmul(D64_HALF, w[0]), dmul(D64_HALF, w[1]))
    # exp(i x^2), x^2 = 2 a^2 reduced with the product's own rounding kept (`_exp_neg_z_square` of a - i a)
    var turn = _exp_neg_z_square(a, dneg(a))
    var lead = Z64(dmul(_INV_SQRT2, dsub(turn[0], turn[1])), dmul(_INV_SQRT2, dadd(turn[0], turn[1])))
    var f = z_times(z_mul(k, lead), _SQRT_PI)
    return ZFour(f[0], _signed(f[1], minus), k[0], _signed(k[1], minus))


# ---------------------------------------------------------------- the zeros of erf and of the Fresnel integrals


def z_erf_zero(i: Int) -> Z64:
    """Zero number i (from 0) of erf in the first quadrant, by size: Newton from the expansion of DLMF 7.13.2."""
    var root = dsqrt(dmul(D64_PI, dsub(dfrom_int(4 * i + 4), D64_HALF)))
    var level = dlog(dmul(D64_PI, dsqrt(dsub(dfrom_int(2 * i + 2), _QUARTER))))
    var bend = ddiv(level, root)
    var z = Z64(dmul(D64_HALF, dsub(root, bend)), dmul(D64_HALF, dadd(root, bend)))
    for _ in range(30):  # small-loop(Newton's steps of one scalar: some four)
        # erf / erf' = sqrt(pi) / 2 (exp(z^2) - w(i z))
        var step = z_times(z_sub(_exp_neg_z_square(dneg(z[1]), z[0]), sx_wofz(dneg(z[1]), z[0])), _HALF_SQRT_PI)
        z = z_sub(z, step)
        if dle(z_spread(step), dmul(z_spread(z), _FACTOR_STOP)):
            break
    return z


def z_fresnel_zero(i: Int, sine: Bool) -> Z64:
    """Zero number i (from 0) of C, or of S (`sine`), off the axes in the first quadrant, by size: Newton from the expansion of
    DLMF 7.13.7."""
    var root = dmul(D64_TWO, dsqrt(dfrom_int(i + 1))) if sine else dsqrt(dfrom_int(4 * i + 3))
    var turn = dmul(D64_PI, root)
    var level = dlog(turn)
    var z = Z64(dsub(root, ddiv(level, dmul(dmul(turn, turn), root))), ddiv(level, turn))
    for _ in range(30):  # small-loop(Newton's steps of one scalar: some four)
        var both = z_fresnel(z)
        var value = Z64(both[0], both[1]) if sine else Z64(both[2], both[3])
        # sin and cos of pi z^2 / 2
        var angle = z_times(z_mul(z, z), _HALF_PI)
        var wave = sx_sincos(angle[0])
        var c = dcosh(angle[1])
        var s = dsinh(angle[1])
        var slope = Z64(dmul(wave[0], c), dmul(wave[1], s)) if sine else Z64(dmul(wave[1], c), dneg(dmul(wave[0], s)))
        var step = z_div(value, slope)
        z = z_sub(z, step)
        if dle(z_spread(step), dmul(z_spread(z), _FACTOR_STOP)):
            break
    return z


# ---------------------------------------------------------------- the exponential integrals


def _integral_series(z: Z64) -> ZFour:
    """The sums over the odd and over the even k >= 1 of z^k / (k k!)."""
    var power = z
    var odd = z
    var even = z_of(D64_ZERO)
    var size = z_size(z)
    for k in range(2, 300):  # small-loop(the series' terms of one scalar: some 130 at |z| = 40)
        power = z_times(z_mul(power, z), ddiv(D64_ONE, dfrom_int(k)))
        var term = z_times(power, ddiv(D64_ONE, dfrom_int(k)))
        if (k & 1) != 0:
            odd = z_add(odd, term)
        else:
            even = z_add(even, term)
        if dgt(dfrom_int(k), size) and dle(z_spread(term), dmul(z_spread(odd), _TERM_STOP)):
            break
    return ZFour(odd[0], odd[1], even[0], even[1])


def z_exp1(z: Z64) -> Z64:
    """E_1(z), its cut the negative axis: +inf at 0, 0 at +inf, NaN for NaN."""
    if z_isnan(z):
        return z_nan()
    if deq(z[0], D64_ZERO) and z_is_real(z):
        return Z64(D64_INF, dneg(z[1]))
    if z_isinf(z):
        return z_of(D64_ZERO) if dge(z[0], D64_ZERO) else z_nan()
    if z_is_real(z) and dlt(z[0], D64_ZERO):  # the upper side
        return Z64(dneg(sx_expi(dneg(z[0]))), dneg(D64_PI))
    var size = z_size(z)
    var left = dlt(z[0], D64_ZERO)
    var along = left and dlt(z[0], dmul(dneg(D64_TWO), dabs(z[1])))
    if dle(size, D64_TWO) or (left and dlt(size, _FIVE)) or (along and dlt(size, _FORTY)):
        # -gamma - log z - sum (-z)^k / (k k!)
        var sums = _integral_series(z)
        var level = z_log(z)
        return Z64(dsub(dsub(dsub(sums[0], sums[2]), _EULER), level[0]), dsub(dsub(sums[1], sums[3]), level[1]))
    var h: Z64
    if along:
        # 1 / z sum k! / (-z)^k, to the smallest term
        var inverse = z_div(z_of(dneg(D64_ONE)), z)
        var term = z_of(D64_ONE)
        h = term
        for k in range(1, 80):  # small-loop(the series' terms of one scalar: under forty)
            var next = z_times(z_mul(term, inverse), dfrom_int(k))
            if dge(z_spread(next), z_spread(term)):
                break
            term = next
            h = z_add(h, term)
            if dle(z_spread(term), _TERM_STOP):
                break
        h = z_neg(z_mul(h, inverse))
    else:
        var b = Z64(dadd(z[0], D64_ONE), z[1])
        var d = z_div(z_of(D64_ONE), b)
        var c = b
        h = d
        for i in range(1, 2000):  # small-loop(the fraction's steps of one scalar: some two hundred at |z| = 2)
            var a = dfrom_int(-i * i)
            b = Z64(dadd(b[0], D64_TWO), b[1])
            d = z_div(z_of(D64_ONE), z_add(z_times(d, a), b))
            # (the first c is infinite: a / c is 0)
            c = b if i == 1 else z_add(b, z_div(z_of(a), c))
            var factor = z_mul(c, d)
            h = z_mul(h, factor)
            if dle(z_spread(Z64(dsub(factor[0], D64_ONE), factor[1])), dmul(D64_TWO, _FACTOR_STOP)):
                break
    var wave = sx_sincos(z[1])
    return z_grown(z_mul(h, Z64(wave[1], dneg(wave[0]))), dneg(z[0]))


def z_expi(z: Z64) -> Z64:
    """Ei(z) = -E_1(-z) +- i pi, the sign that of Im z; real on the real axis."""
    if z_is_real(z):
        return Z64(sx_expi(z[0]), z[1])
    var value = z_neg(z_exp1(z_neg(z)))
    return Z64(value[0], dadd(value[1], _signed(D64_PI, dlt(z[1], D64_ZERO))))


def z_shichi(z: Z64) -> ZFour:
    """(Shi(z), Chi(z)) as four words; Chi has the cut of its logarithm."""
    if z_isnan(z):
        return ZFour(D64_NAN)
    if z_is_real(z):
        var plain = sx_shichi(z[0])
        return ZFour(plain[0], z[1], plain[1], D64_PI if dlt(z[0], D64_ZERO) else z[1])
    if dle(z_size(z), _FOUR):
        var sums = _integral_series(z)
        var level = z_log(z)
        return ZFour(sums[0], sums[1], dadd(dadd(sums[2], level[0]), _EULER), dadd(sums[3], level[1]))
    var plus = z_exp1(z)
    var minus = z_exp1(z_neg(z))
    var turn = _signed(_HALF_PI, dlt(z[1], D64_ZERO))
    var one = z_times(z_sub(plus, minus), D64_HALF)
    var two = z_times(z_add(plus, minus), dneg(D64_HALF))
    return ZFour(one[0], dadd(one[1], turn), two[0], dadd(two[1], turn))


def z_sici(z: Z64) -> ZFour:
    """(Si(z), Ci(z)) as four words: Si(z) = -i Shi(i z), Ci(z) = Chi(i z) + log z - log(i z)."""
    if z_isnan(z):
        return ZFour(D64_NAN)
    if z_is_real(z):
        var plain = sx_sici(z[0])
        return ZFour(plain[0], z[1], plain[1], D64_PI if dlt(z[0], D64_ZERO) else z[1])
    var both: ZFour
    if deq(z[0], D64_ZERO):  # i z is real; at or below 0 the logarithm of its negative side is on the upper one
        both = z_shichi(Z64(dneg(z[1]), D64_ZERO))
    else:
        both = z_shichi(z_times_i(z))
    # log(i z) - log z is i pi / 2, or -3 i pi / 2 in the second quadrant
    var second = dlt(z[0], D64_ZERO) and dgt(z[1], D64_ZERO)
    var back = dmul(_1_5, D64_PI) if second else dneg(_HALF_PI)
    return ZFour(both[1], dneg(both[0]), both[2], dadd(both[3], back))


def _dilogarithm(w: Z64, beside: Z64) -> Z64:
    """Li_2(w), |w| <= 1 and Re w <= 1/2, `beside` = 1 - w: sum_k B_k u^(k + 1) / (k + 1)!, u = -log(1 - w), |u| < 1.3."""
    var u = z_neg(z_log1p(z_neg(w)) if dlt(z_size(w), D64_HALF) else z_log(beside))
    var square = z_mul(u, u)
    var total = z_sub(u, z_times(square, _QUARTER))
    # u (u / (2 pi))^(2 k) 2 (-1)^(k + 1) zeta(2 k) / (2 k + 1)
    var step = z_times(square, dneg(dmul(_INV_TWO_PI, _INV_TWO_PI)))
    var power = z_times(u, dneg(D64_TWO))
    for k in range(1, 30):  # small-loop(the series' terms of one scalar: under twelve)
        power = z_mul(power, step)
        var term = z_times(power, ddiv(sd_zeta_riemann(dfrom_int(2 * k)), dfrom_int(2 * k + 1)))
        total = z_add(total, term)
        if dle(z_spread(term), dmul(z_spread(total), _TERM_STOP)):
            break
    return total


def z_spence(z: Z64) -> Z64:
    """Li_2(1 - z), its cut the negative axis."""
    if z_isnan(z):
        return z_nan()
    if z_is_real(z) and dge(z[0], D64_ZERO):
        return Z64(sx_spence(z[0]), dneg(z[1]))
    if z_isinf(z):
        return z_nan()
    var w = Z64(dsub(D64_ONE, z[0]), dneg(z[1]))
    var beside = z
    var added = z_of(D64_ZERO)
    var negative = False
    if dgt(z_size(w), D64_ONE):
        # Li_2(w) = -Li_2(1 / w) - pi^2 / 6 - log(-w)^2 / 2, -w = z - 1
        var level = z_log(Z64(dsub(z[0], D64_ONE), z[1]))
        added = z_times(z_mul(level, level), dneg(D64_HALF))
        added = Z64(dsub(added[0], _PI2_6), added[1])
        negative = True
        var inverse = z_div(z_of(D64_ONE), w)
        beside = z_neg(z_mul(z, inverse))  # 1 - 1 / w = -z / w
        w = inverse
    var value: Z64
    if dgt(w[0], D64_HALF):
        # Li_2(w) = pi^2 / 6 - log(w) log(1 - w) - Li_2(1 - w)
        var near = z_log1p(z_neg(beside)) if dlt(z_size(beside), D64_HALF) else z_log(w)
        value = z_neg(z_add(z_mul(near, z_log(beside)), _dilogarithm(beside, w)))
        value = Z64(dadd(value[0], _PI2_6), value[1])
    else:
        value = _dilogarithm(w, beside)
    return z_add(added, z_neg(value) if negative else value)


# ---------------------------------------------------------------- zeta


def _zeta_right(s: Z64) -> Z64:
    """zeta(s), Re s >= 0, s not 1: the first n terms, and Euler and Maclaurin's formula for the rest (DLMF 25.2.9)."""
    var n = 12 + dceil_int(z_size(s))
    var total = z_of(D64_ONE)
    for k in range(2, n):  # small-loop(the terms of one scalar: |s| and twelve, at most 10^6)
        var level = dlog(dfrom_int(k))
        var wave = sx_sincos(dmul(s[1], level))
        total = z_add(total, z_times(Z64(wave[1], dneg(wave[0])), dexp(dneg(dmul(s[0], level)))))
    var level = dlog(dfrom_int(n))
    var wave = sx_sincos(dmul(s[1], level))
    var power = z_times(Z64(wave[1], dneg(wave[0])), dexp(dneg(dmul(s[0], level))))  # n^-s
    var over = Z64(dsub(s[0], D64_ONE), s[1])
    total = z_add(total, z_add(z_div(z_times(power, dfrom_int(n)), over), z_times(power, D64_HALF)))
    # B_2k / (2 k)! (s)_(2 k - 1) n^(1 - 2 k - s): B_2k / (2 k)! = 2 (-1)^(k + 1) zeta(2 k) / (2 pi)^(2 k)
    var unit = ddiv(_INV_TWO_PI, dfrom_int(n))
    var square = dneg(dmul(unit, unit))
    var part = z_times(z_mul(power, s), dmul(dneg(D64_TWO), dfrom_int(n)))
    for k in range(1, 16):  # small-loop(the correction's terms)
        part = z_times(part, square)
        var term = z_times(part, sd_zeta_riemann(dfrom_int(2 * k)))
        total = z_add(total, term)
        if dle(z_spread(term), dmul(z_spread(total), _TERM_STOP)):
            break
        part = z_mul(part, z_mul(Z64(dadd(s[0], dfrom_int(2 * k - 1)), s[1]), Z64(dadd(s[0], dfrom_int(2 * k)), s[1])))
    return total


def z_zeta(s: Z64) -> Z64:
    """Riemann's zeta(s). The absolute error of n^-s grows as |Im s| log n units in the last place."""
    if z_isnan(s) or z_isinf(s):
        return Z64(sd_zeta_riemann(s[0]), s[1]) if z_is_real(s) else z_nan()
    if z_is_real(s):
        return Z64(sd_zeta_riemann(s[0]), s[1])
    if dgt(z_size(s), _MILLION):
        return z_nan()
    if dge(s[0], D64_ZERO):
        return _zeta_right(s)
    # 2 (2 pi)^(s - 1) sin(pi s / 2) Gamma(1 - s) zeta(1 - s)
    var other = Z64(dsub(D64_ONE, s[0]), dneg(s[1]))
    var level = z_sub(z_loggamma(other), z_times(other, _LOG_TWO_PI))
    var half = dmul(D64_HALF, s[0])
    var angle = dmul(_HALF_PI, s[1])
    var lead: Z64
    if dgt(dabs(s[1]), _20):  # the sine is i / 2 exp(-i pi s / 2) above the axis, the other exponential far below it
        var above = dgt(s[1], D64_ZERO)
        var turn = z_turn(_signed(dsub(D64_HALF, half), not above))
        lead = z_mul(turn, z_exp(Z64(dadd(level[0], dabs(angle)), level[1])))
    else:
        var sine = Z64(dmul(dsinpi(half), dcosh(angle)), dmul(dcospi(half), dsinh(angle)))
        lead = z_times(z_mul(sine, z_exp(level)), D64_TWO)
    return z_mul(lead, _zeta_right(other))


# ---------------------------------------------------------------- Wright's omega


def z_wrightomega(z: Z64) -> Z64:
    """The w with w + log(w) = z, the logarithm principal: W_K(exp z), K = ceil((Im z - pi) / (2 pi))."""
    if z_isnan(z):
        return z_nan()
    if z_is_real(z):
        return Z64(sx_wrightomega(z[0]), z[1])
    if z_isinf(z):
        if z[0] == D64_NEG_INF and dle(dabs(z[1]), D64_PI):
            return z_of(D64_ZERO)
        return z
    if dlt(z[0], dneg(_FIFTY)) and dle(dabs(z[1]), D64_PI):
        return z_exp(z)
    if dgt(z_size(z), _FIFTY):
        var w = z_sub(z, z_log(z))
        for _ in range(20):  # small-loop(Newton's steps of one scalar: some four)
            # f = w + log w - z, f' = (w + 1) / w
            var f = z_sub(z_add(w, z_log(w)), z)
            var step = z_div(z_mul(f, w), Z64(dadd(w[0], D64_ONE), w[1]))
            w = z_sub(w, step)
            if dle(z_spread(step), dmul(z_spread(w), _FACTOR_STOP)):
                break
        return w
    var branch = dceil_int(dmul(dsub(z[1], D64_PI), _INV_TWO_PI))
    var e = z_exp(z)
    return sx_lambertw(e[0], e[1], dfrom_int(branch), _1EM8)


# ---------------------------------------------------------------- Carlson's integrals


@always_inline
def _on_cut(z: Z64) -> Bool:
    """A negative real number."""
    return z_is_real(z) and dlt(z[0], D64_ZERO)


@always_inline
def _is_zero(z: Z64) -> Bool:
    return deq(z[0], D64_ZERO) and deq(z[1], D64_ZERO)


@always_inline
def _quartered(a: Z64, b: Z64) -> Z64:
    return z_times(z_add(a, b), _QUARTER)


def z_rf(x_in: Z64, y_in: Z64, z_in: Z64) -> Z64:
    """R_F(x, y, z), at most one argument 0 (+inf otherwise); NaN for a negative real one and for NaN."""
    if z_isnan(x_in) or z_isnan(y_in) or z_isnan(z_in) or _on_cut(x_in) or _on_cut(y_in) or _on_cut(z_in):
        return z_nan()
    if z_isinf(x_in) or z_isinf(y_in) or z_isinf(z_in):
        return z_of(D64_ZERO)
    if Int(_is_zero(x_in)) + Int(_is_zero(y_in)) + Int(_is_zero(z_in)) > 1:
        return Z64(D64_INF, D64_ZERO)
    var x = x_in
    var y = y_in
    var z = z_in
    var a = z_times(z_add(z_add(x, y), z), _THIRD)
    var dx = z_sub(a, x)
    var dy = z_sub(a, y)
    var spread = dmul(_RF_SPREAD, dmax(dmax(z_size(dx), z_size(dy)), z_size(z_sub(a, z))))
    var scale = D64_ONE
    for _ in range(100):  # small-loop(the duplications of one scalar)
        if dlt(dmul(scale, spread), z_size(a)):
            break
        var rx = z_sqrt(x)
        var ry = z_sqrt(y)
        var rz = z_sqrt(z)
        var step = z_add(z_mul(rx, z_add(ry, rz)), z_mul(ry, rz))
        x = _quartered(x, step)
        y = _quartered(y, step)
        z = _quartered(z, step)
        a = _quartered(a, step)
        scale = dmul(_QUARTER, scale)
    var unit = z_div(z_of(scale), a)
    var u = z_mul(dx, unit)
    var v = z_mul(dy, unit)
    var w = z_neg(z_add(u, v))
    var uv = z_mul(u, v)
    var e2 = z_sub(uv, z_mul(w, w))
    var e3 = z_mul(uv, w)
    # 1 - E2 / 10 + E3 / 14 + E2^2 / 24 - 3 E2 E3 / 44
    var inner = z_sub(z_times(e2, ddiv(D64_ONE, dfrom_int(24))), z_times(e3, ddiv(_THREE, dfrom_int(44))))
    var tail = z_mul(e2, Z64(dsub(inner[0], _0_1), inner[1]))
    tail = z_add(tail, z_times(e3, ddiv(D64_ONE, dfrom_int(14))))
    return z_div(Z64(dadd(D64_ONE, tail[0]), tail[1]), z_sqrt(a))


def _rd(x_in: Z64, y_in: Z64, z_in: Z64) -> Z64:
    """R_D of finite arguments off the negative axis, x and y not both 0, z not 0."""
    var x = x_in
    var y = y_in
    var z = z_in
    var a = z_times(z_add(z_add(x, y), z_times(z, _THREE)), ddiv(D64_ONE, _FIVE))
    var dx = z_sub(a, x)
    var dy = z_sub(a, y)
    var spread = dmul(_RD_SPREAD, dmax(dmax(z_size(dx), z_size(dy)), z_size(z_sub(a, z))))
    var scale = D64_ONE
    var total = z_of(D64_ZERO)
    for _ in range(100):  # small-loop(the duplications of one scalar)
        if dlt(dmul(scale, spread), z_size(a)):
            break
        var rx = z_sqrt(x)
        var ry = z_sqrt(y)
        var rz = z_sqrt(z)
        var step = z_add(z_mul(rx, z_add(ry, rz)), z_mul(ry, rz))
        total = z_add(total, z_div(z_of(scale), z_mul(rz, z_add(z, step))))
        x = _quartered(x, step)
        y = _quartered(y, step)
        z = _quartered(z, step)
        a = _quartered(a, step)
        scale = dmul(_QUARTER, scale)
    var unit = z_div(z_of(scale), a)
    var u = z_mul(dx, unit)
    var v = z_mul(dy, unit)
    var w = z_times(z_add(u, v), dneg(_THIRD))
    var uv = z_mul(u, v)
    var ww = z_mul(w, w)
    var e2 = z_sub(uv, z_times(ww, _SIX))
    var e3 = z_mul(z_sub(z_times(uv, _THREE), z_times(ww, dfrom_int(8))), w)
    var e4 = z_mul(z_times(z_sub(uv, ww), _THREE), ww)
    var e5 = z_mul(z_mul(uv, ww), w)
    # 1 - 3 E2 / 14 + E3 / 6 + 9 E2^2 / 88 - 3 E4 / 22 - 9 E2 E3 / 52 + 3 E5 / 26
    var inner = z_sub(z_times(e2, ddiv(dfrom_int(9), dfrom_int(88))), z_times(e3, ddiv(dfrom_int(9), dfrom_int(52))))
    var tail = z_mul(e2, Z64(dsub(inner[0], ddiv(_THREE, dfrom_int(14))), inner[1]))
    tail = z_add(tail, z_times(e3, ddiv(D64_ONE, _SIX)))
    tail = z_sub(tail, z_times(e4, ddiv(_THREE, dfrom_int(22))))
    tail = z_add(tail, z_times(e5, ddiv(_THREE, dfrom_int(26))))
    var lead = z_div(z_of(scale), z_mul(a, z_sqrt(a)))
    return z_add(z_mul(lead, Z64(dadd(D64_ONE, tail[0]), tail[1])), z_times(total, _THREE))


def z_rd(x: Z64, y: Z64, z: Z64) -> Z64:
    """R_D(x, y, z): +inf at z = 0 and where x and y are both 0; NaN for a negative real argument and for NaN."""
    if z_isnan(x) or z_isnan(y) or z_isnan(z) or _on_cut(x) or _on_cut(y) or _on_cut(z):
        return z_nan()
    if _is_zero(z) or (_is_zero(x) and _is_zero(y)):
        return Z64(D64_INF, D64_ZERO)
    if z_isinf(x) or z_isinf(y) or z_isinf(z):
        return z_of(D64_ZERO)
    return _rd(x, y, z)


def z_rc(x_in: Z64, y_in: Z64) -> Z64:
    """R_C(x, y) = R_F(x, y, y); its Cauchy principal value for a negative real y; +inf at y = 0; NaN for a negative real x."""
    if z_isnan(x_in) or z_isnan(y_in) or _on_cut(x_in):
        return z_nan()
    if _is_zero(y_in):
        return Z64(D64_INF, D64_ZERO)
    if z_isinf(x_in) or z_isinf(y_in):
        return z_of(D64_ZERO)
    var x = x_in
    var y = y_in
    var lead = z_of(D64_ONE)
    if _on_cut(y):  # sqrt(x / (x - y)) R_C(x - y, -y)
        var above = z_sub(x, y)
        lead = z_div(z_sqrt(x), z_sqrt(above))
        x = above
        y = Z64(dneg(y[0]), D64_ZERO)
    var a = z_times(z_add(x, z_times(y, D64_TWO)), _THIRD)
    var dy = z_sub(y, a)
    var spread = dmul(_RC_SPREAD, z_size(z_sub(a, x)))
    var scale = D64_ONE
    for _ in range(100):  # small-loop(the duplications of one scalar)
        if dlt(dmul(scale, spread), z_size(a)):
            break
        var step = z_add(z_times(z_mul(z_sqrt(x), z_sqrt(y)), D64_TWO), y)
        x = _quartered(x, step)
        y = _quartered(y, step)
        a = _quartered(a, step)
        scale = dmul(_QUARTER, scale)
    var s = z_div(z_times(dy, scale), a)
    # 1 + 3 s^2 / 10 + s^3 / 7 + 3 s^4 / 8 + 9 s^5 / 22 + 159 s^6 / 208 + 9 s^7 / 8
    var t = z_times(s, ddiv(dfrom_int(9), dfrom_int(8)))
    t = z_mul(Z64(dadd(t[0], ddiv(dfrom_int(159), dfrom_int(208))), t[1]), s)
    t = z_mul(Z64(dadd(t[0], ddiv(dfrom_int(9), dfrom_int(22))), t[1]), s)
    t = z_mul(Z64(dadd(t[0], ddiv(_THREE, dfrom_int(8))), t[1]), s)
    t = z_mul(Z64(dadd(t[0], ddiv(D64_ONE, _SEVEN)), t[1]), s)
    t = z_mul(z_mul(Z64(dadd(t[0], ddiv(_THREE, _TEN)), t[1]), s), s)
    return z_mul(lead, z_div(Z64(dadd(D64_ONE, t[0]), t[1]), z_sqrt(a)))


def z_rg(x_in: Z64, y_in: Z64, z_in: Z64) -> Z64:
    """R_G(x, y, z) by DLMF 19.21.10, z the argument of the middle size."""
    if z_isnan(x_in) or z_isnan(y_in) or z_isnan(z_in) or _on_cut(x_in) or _on_cut(y_in) or _on_cut(z_in):
        return z_nan()
    if z_isinf(x_in) or z_isinf(y_in) or z_isinf(z_in):
        return z_nan()
    var x = x_in
    var y = y_in
    var z = z_in
    if dgt(z_size(x), z_size(y)):
        x = y_in
        y = x_in
    if dgt(z_size(x), z_size(z)):
        var held = x
        x = z
        z = held
    if dgt(z_size(z), z_size(y)):
        var held = y
        y = z
        z = held
    if _is_zero(z):  # sqrt(y) / 2
        return z_times(z_sqrt(y), D64_HALF)
    var cross = z_mul(z_times(z_mul(z_sub(z, x), z_sub(y, z)), _THIRD), _rd(x, y, z))
    var root = z_div(z_mul(z_sqrt(x), z_sqrt(y)), z_sqrt(z))
    return z_times(z_add(z_add(z_mul(z, z_rf(x, y, z)), cross), root), D64_HALF)
