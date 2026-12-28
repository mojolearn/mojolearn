# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ELEMENTARY FUNCTIONS, ROBUST LOSSES AND THE EXPONENTIAL AND TRIGONOMETRIC INTEGRALS over binary64 words (lane w744,
2026-12-23), one body each for the host loop and every kernel.

  kl_div, huber, pseudo_huber      written so that no two nearly equal terms are subtracted
  cbrt, exp2, exp10                the exponent split off exactly, so a perfect cube and a whole power are exact
  cosm1, powm1, sinc, exprel, agm, radian, round
  sindg, cosdg, tandg, cotdg       the angle reduced exactly in degrees (`_deg_reduce`), then the half-turn series
  sx_sincos                        sine and cosine of radians: x - n pi / 2 with two fused steps below 2^52, Payne and
                                   Hanek's reduction beyond
  expi, expn, shichi, sici, spence the ascending series where its terms do not cancel, Lentz's continued fraction or the
                                   asymptotic series beyond

Edges follow SciPy 1.18 (the docstrings of the installed package; its C++ sources are not installed, so an edge no
docstring states is the limit of the published definition).

THE CAPS. Every loop is over the terms of one scalar and bounded: the ascending series of Ei, Shi, Chi, Si and Ci at 300
terms (some 130 at 40, their largest argument), E_n's fraction and Si's and Ci's at 1000 steps (some sixty just above 1, a
hundred at 4), E_n's series at 60, Ei's asymptotic one at 80, Li_2 at 70, the arithmetic-geometric mean at 60, the reduction
in degrees at 24. Each stops by its own test before its cap; at a cap the value reached would be answered. psi(n) is
evaluated by expn's series alone, for one term. No state, no allocation, no launch.
"""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, D64_SIGN, dadd, dsub, dmul, ddiv, dsqrt,
    dexp, dlog, dpow, dfma, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dfloor, dfrom_int, dto_int,
)
from core.d64_math import D64_PI, D64_LN10, dsinpi, dsin_small, dcos_small, _sin_poly, _cos_poly
from core.special_d64 import sd_digamma, sd_expm1, sd_log1p_core, _sd_is_integer, _sd_is_inf, _zd_ipow
from core.soft_f64 import sf64_from_u64, _clz64, _mul64to128
from core.special_gamma_d64 import sx_is_odd
from core.tails_d64 import _d_log1pmx

comptime _EULER = bitcast[DType.uint64](Float64(0.5772156649015329))
comptime _LN2 = bitcast[DType.uint64](Float64(0.6931471805599453))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _FORTY = bitcast[DType.uint64](Float64(40.0))
comptime _30 = bitcast[DType.uint64](Float64(30.0))
comptime _45 = bitcast[DType.uint64](Float64(45.0))
comptime _SQRT_HALF = bitcast[DType.uint64](Float64(0.7071067811865476))
comptime _60 = bitcast[DType.uint64](Float64(60.0))
comptime _90 = bitcast[DType.uint64](Float64(90.0))
comptime _180 = bitcast[DType.uint64](Float64(180.0))
comptime _360 = bitcast[DType.uint64](Float64(360.0))
comptime _700 = bitcast[DType.uint64](Float64(700.0))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _1E150 = bitcast[DType.uint64](Float64(1.0e150))
comptime _1E300 = bitcast[DType.uint64](Float64(1.0e300))
comptime _1EM300 = bitcast[DType.uint64](Float64(1.0e-300))
comptime _1EM16 = bitcast[DType.uint64](Float64(1.0e-16))
#: one second of arc in radians, pi / 648000
comptime _ARCSEC = bitcast[DType.uint64](Float64(4.84813681109535993589914102357947976e-06))
comptime _PI2_6 = bitcast[DType.uint64](Float64(1.6449340668482264))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
#: pi / 2 less the word above
comptime _HALF_PI_LOW = bitcast[DType.uint64](Float64(6.123233995736766e-17))
comptime _TWO_OVER_PI = bitcast[DType.uint64](Float64(0.6366197723675814))
#: 2^52: from here float64's spacing is 1 radian or more, and the quotient by pi / 2 is no longer a float64
comptime SX_PHASE_MAX = UInt64(0x4330000000000000)
comptime _EXP2_MAX = bitcast[DType.uint64](Float64(1024.0))
comptime _EXP2_MIN = bitcast[DType.uint64](Float64(-1076.0))
comptime _EXP10_MAX = bitcast[DType.uint64](Float64(308.25471555991674))
comptime _EXP10_MIN = bitcast[DType.uint64](Float64(-324.5))
#: 2^-55: a term this far below the sum adds nothing to it; 2^-52: the last factor of a continued fraction
comptime _TERM_STOP = UInt64(0x3C80000000000000)
comptime _FACTOR_STOP = UInt64(0x3CB0000000000000)
comptime _FRAC = UInt64(0x000FFFFFFFFFFFFF)
comptime _MIN_NORMAL = UInt64(0x0010000000000000)
comptime _TWO_54 = UInt64(0x4350000000000000)


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _power_of_two(n: Int) -> D64:
    """2^n for -1022 <= n <= 1023."""
    return UInt64(n + 1023) << 52


@always_inline
def _times_power_of_two(x: D64, n: Int) -> D64:
    """x 2^n for |n| <= 2000, in two steps (each scale a normal number)."""
    var first = n // 2
    return dmul(dmul(x, _power_of_two(first)), _power_of_two(n - first))


# ---------------------------------------------------------------- information and robust losses


def sx_kl_div(x: D64, y: D64) -> D64:
    """x log(x / y) - x + y for x > 0 and y > 0; y for x = 0 and y >= 0; +inf otherwise; NaN for NaN. Near x = y it is
    -x (log(1 + t) - t) with t = (y - x) / x, whose terms do not cancel."""
    if disnan(x) or disnan(y):
        return D64_NAN
    if dgt(x, D64_ZERO) and dgt(y, D64_ZERO):
        var t = ddiv(dsub(y, x), x)
        if dlt(dabs(t), _QUARTER):
            return dneg(dmul(x, _d_log1pmx(t)))
        return dadd(dsub(dmul(x, dlog(ddiv(x, y))), x), y)
    if deq(x, D64_ZERO) and dge(y, D64_ZERO):
        return y
    return D64_INF


def sx_huber(delta: D64, r: D64) -> D64:
    """Huber's loss: r^2 / 2 for |r| <= delta, delta (|r| - delta / 2) beyond; +inf for delta < 0; NaN for NaN."""
    if disnan(delta) or disnan(r):
        return D64_NAN
    if dlt(delta, D64_ZERO):
        return D64_INF
    var a = dabs(r)
    if dle(a, delta):
        return dmul(dmul(D64_HALF, r), r)
    return dmul(delta, dsub(a, dmul(D64_HALF, delta)))


def sx_pseudo_huber(delta: D64, r: D64) -> D64:
    """delta^2 (sqrt(1 + (r / delta)^2) - 1), taken as r^2 / (sqrt(1 + (r / delta)^2) + 1) so that a small residual keeps
    its digits; +inf for delta < 0, 0 where delta or r is 0; NaN for NaN."""
    if disnan(delta) or disnan(r):
        return D64_NAN
    if dlt(delta, D64_ZERO):
        return D64_INF
    if deq(delta, D64_ZERO) or deq(r, D64_ZERO):
        return D64_ZERO
    var a = dabs(r)
    var v = ddiv(a, delta)
    if dgt(v, _1E150):
        return dmul(delta, dsub(a, delta))
    return dmul(a, ddiv(a, dadd(dsqrt(dadd(D64_ONE, dmul(v, v))), D64_ONE)))


# ---------------------------------------------------------------- powers, roots and the like


def sx_cbrt(x: D64) -> D64:
    """The real cube root: the mantissa in [1, 8) with the exponent a multiple of 3, exp(log(m) / 3), and one Newton step
    whose residual y^3 - m is formed with the rounding of y^2 (so a perfect cube is exact)."""
    if disnan(x) or _sd_is_inf(x) or deq(x, D64_ZERO):
        return x
    var a = dabs(x)
    var e = -1023
    if a < _MIN_NORMAL:
        a = dmul(a, _TWO_54)
        e -= 54
    e += Int(a >> 52)
    var q = e // 3
    var m = (a & _FRAC) | (UInt64(1023 + e - 3 * q) << 52)
    var y = dexp(ddiv(dlog(m), _THREE))
    var square = dmul(y, y)
    var lost = dfma(y, y, dneg(square))
    var residual = dadd(dfma(y, square, dneg(m)), dmul(y, lost))
    y = dsub(y, ddiv(residual, dmul(_THREE, square)))
    return _signed(dmul(y, _power_of_two(q)), (x & D64_SIGN) != 0)


def sx_exp2(x: D64) -> D64:
    """2^x: 2^n exp((x - n) log 2), n the nearest whole number; exact at a whole x. +inf from 1024 on."""
    if disnan(x):
        return D64_NAN
    if dge(x, _EXP2_MAX):
        return D64_INF
    if dlt(x, _EXP2_MIN):
        return D64_ZERO
    var n = dfloor(dadd(x, D64_HALF))
    return _times_power_of_two(dexp(dmul(dsub(x, n), _LN2)), dto_int(n))


def sx_exp10(x: D64) -> D64:
    """10^x: 10^n exp((x - n) log 10), n the nearest whole number, 10^|n| by its binary powers (exact to 10^22). +inf above
    308.2547."""
    if disnan(x):
        return D64_NAN
    if dgt(x, _EXP10_MAX):
        return D64_INF
    if dlt(x, _EXP10_MIN):
        return D64_ZERO
    var whole = dfloor(dadd(x, D64_HALF))
    var r = dexp(dmul(dsub(x, whole), D64_LN10))
    var n = dto_int(whole)
    if n > 0:
        return dmul(r, _zd_ipow(_TEN, n))
    if n < -300:
        r = ddiv(r, _1E300)
        n += 300
    return ddiv(r, _zd_ipow(_TEN, -n)) if n < 0 else r


def sx_powm1(x: D64, y: D64) -> D64:
    """x^y - 1 without the subtraction where x^y is near 1: expm1(y log x), log x through log1p near x = 1. A negative x
    needs a whole y (NaN otherwise); 0^y is 0 for y > 0 and +inf for y < 0; x^0 and 1^y are 1. NaN for another NaN."""
    if deq(y, D64_ZERO) or deq(x, D64_ONE):
        return D64_ZERO
    if disnan(x) or disnan(y):
        return D64_NAN
    var a = dabs(x)
    if dlt(x, D64_ZERO):
        if not _sd_is_integer(y):
            return D64_NAN
        if sx_is_odd(y):
            return dsub(dneg(dpow(a, y)), D64_ONE)
    if deq(a, D64_ZERO):
        return dneg(D64_ONE) if dgt(y, D64_ZERO) else D64_INF
    if deq(a, D64_ONE):
        return D64_ZERO
    var near = dgt(a, D64_HALF) and dlt(a, D64_TWO)
    var l = dmul(y, sd_log1p_core(dsub(a, D64_ONE)) if near else dlog(a))
    if dlt(dabs(l), D64_ONE):
        return sd_expm1(l)
    return dsub(dpow(a, y), D64_ONE)


def sx_sinc(x: D64) -> D64:
    """sin(pi x) / (pi x), 1 at 0 and exactly 0 at every other whole number; NaN at +-inf and for NaN."""
    if disnan(x) or _sd_is_inf(x):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_ONE
    return ddiv(dsinpi(x), dmul(D64_PI, x))


def sx_round(x: D64) -> D64:
    """x to the nearest whole number, a half to the even one; NaN and the infinities stay."""
    var low = dfloor(x)
    var part = dsub(x, low)
    if dgt(part, D64_HALF) or (deq(part, D64_HALF) and sx_is_odd(low)):
        return dadd(low, D64_ONE)
    return low


def sx_exprel(x: D64) -> D64:
    """(exp(x) - 1) / x, 1 at 0, 0 at -inf, +inf where it overflows (above 716.3)."""
    if disnan(x):
        return D64_NAN
    if dlt(dabs(x), _1EM16):
        return D64_ONE
    if x == D64_INF:
        return D64_INF
    if dgt(x, _700):
        var half = dexp(dmul(D64_HALF, x))
        return dmul(ddiv(half, x), half)
    return ddiv(sd_expm1(x), x)


def sx_agm(a_in: D64, b_in: D64) -> D64:
    """The arithmetic-geometric mean: NaN for arguments of opposite signs, for 0 with an infinity and for NaN; 0 when one
    is 0; minus the mean of the magnitudes for two negative arguments."""
    if disnan(a_in) or disnan(b_in):
        return D64_NAN
    var zero = deq(a_in, D64_ZERO) or deq(b_in, D64_ZERO)
    if zero:
        return D64_NAN if _sd_is_inf(a_in) or _sd_is_inf(b_in) else D64_ZERO
    var negative = dlt(a_in, D64_ZERO)
    if negative != dlt(b_in, D64_ZERO):
        return D64_NAN
    var a = dabs(a_in)
    var b = dabs(b_in)
    if a == D64_INF or b == D64_INF:
        return _signed(D64_INF, negative)
    for _ in range(60):  # small-loop(the mean's steps: they double the digits, after some ten for 10^600 : 1)
        if dle(dabs(dsub(a, b)), dmul(a, _FACTOR_STOP)):
            break
        var mean = dadd(dmul(D64_HALF, a), dmul(D64_HALF, b))
        var product = dmul(a, b)
        if dgt(product, _1E300) or dlt(product, _1EM300):
            b = dmul(dsqrt(a), dsqrt(b))
        else:
            b = dsqrt(product)
        a = mean
    return _signed(a, negative)


def sx_radian(d: D64, m: D64, s: D64) -> D64:
    """d degrees, m minutes and s seconds of arc in radians."""
    return dmul(dadd(dmul(dadd(dmul(d, _60), m), _60), s), _ARCSEC)


# ---------------------------------------------------------------- angles in degrees


def _deg_reduce(x: D64) -> D64:
    """x less a whole number of turns, exact, in (-360, 360), of a finite x: each step subtracts q 360 for the rounded
    quotient q in one fused operation, whose result is a float64."""
    var r = x
    for _ in range(24):  # small-loop(52 bits of the quotient a step: at most 21 for the largest float64)
        if dlt(dabs(r), _360):
            break
        r = dfma(dneg(dfloor(ddiv(r, _360))), _360, r)
    return r


@always_inline
def _deg_is_bad(x: D64) -> Bool:
    return disnan(x) or _sd_is_inf(x)


@always_inline
def _sin_deg(a: D64) -> D64:
    """sin of a degrees, 0 <= a <= 90: 1/2 at 30 and the word of sqrt(1/2) at 45, where the series may miss them by one
    unit in the last place."""
    if deq(a, _45):
        return _SQRT_HALF
    if deq(a, _30):
        return D64_HALF
    if dlt(a, _45):
        return _sin_poly(ddiv(a, _180))
    return _cos_poly(ddiv(dsub(_90, a), _180))


@always_inline
def _cos_deg(a: D64) -> D64:
    """cos of a degrees, 0 <= a <= 90; below 45 from a itself, so that a small a keeps its digits."""
    if dlt(a, _45):
        return _cos_poly(ddiv(a, _180))
    return _sin_deg(dsub(_90, a))


def sx_sindg(x: D64) -> D64:
    """The sine of x degrees: exactly 0 and +-1 at the multiples of 90; NaN at +-inf and for NaN."""
    if _deg_is_bad(x):
        return D64_NAN
    var r = _deg_reduce(x)
    var negative = dlt(r, D64_ZERO)
    var a = dabs(r)
    if dge(a, _180):
        a = dsub(a, _180)
        negative = not negative
    if dgt(a, _90):
        a = dsub(_180, a)
    var v = _sin_deg(a)
    return v if deq(v, D64_ZERO) else _signed(v, negative)


def sx_cosdg(x: D64) -> D64:
    """The cosine of x degrees: exactly 0 and +-1 at the multiples of 90; NaN at +-inf and for NaN."""
    if _deg_is_bad(x):
        return D64_NAN
    var a = dabs(_deg_reduce(x))
    if dgt(a, _180):
        a = dsub(_360, a)
    var negative = dgt(a, _90)
    if negative:
        a = dsub(_180, a)
    return _signed(_cos_deg(a), negative)


def sx_tandg(x: D64, cotangent: Bool) -> D64:
    """The tangent, or the cotangent, of x degrees: exactly 0 and +-1 where they are, +inf at the poles (SciPy's value,
    from either side); NaN at +-inf and for NaN."""
    if _deg_is_bad(x):
        return D64_NAN
    var r = _deg_reduce(x)
    var negative = dlt(r, D64_ZERO)
    var a = dabs(r)
    if dge(a, _180):
        a = dsub(a, _180)
    if dgt(a, _90):
        a = dsub(_180, a)
        negative = not negative
    if deq(a, D64_ZERO):
        return D64_INF if cotangent else D64_ZERO
    if deq(a, _90):
        return D64_ZERO if cotangent else D64_INF
    if deq(a, _45):
        return _signed(D64_ONE, negative)
    var s = _sin_deg(a)
    var c = _cos_deg(a)
    return _signed(ddiv(c, s) if cotangent else ddiv(s, c), negative)


# ---------------------------------------------------------------- sine and cosine of radians


def _four_over_pi(i: Int) -> UInt64:
    """The binary digits of 4 / pi, 64 a word: word 0 is its whole part, word i its bits 64 (i - 1) + 1 .. 64 i after the
    point (the published 1216 digits of Payne and Hanek's reduction, enough for the largest float64)."""
    if i < 10:
        if i < 5:
            if i == 0:
                return UInt64(0x0000000000000001)
            if i == 1:
                return UInt64(0x45F306DC9C882A53)
            if i == 2:
                return UInt64(0xF84EAFA3EA69BB81)
            if i == 3:
                return UInt64(0xB6C52B3278872083)
            return UInt64(0xFCA2C757BD778AC3)
        if i == 5:
            return UInt64(0x6E48DC74849BA5C0)
        if i == 6:
            return UInt64(0x0C925DD413A32439)
        if i == 7:
            return UInt64(0xFC3BD63962534E7D)
        if i == 8:
            return UInt64(0xD1046BEA5D768909)
        return UInt64(0xD338E04D68BEFC82)
    if i < 15:
        if i == 10:
            return UInt64(0x7323AC7306A673E9)
        if i == 11:
            return UInt64(0x3908BF177BF25076)
        if i == 12:
            return UInt64(0x3FF12FFFBC0B301F)
        if i == 13:
            return UInt64(0xDE5E2316B414DA3E)
        return UInt64(0xDA6CFD9E4F96136E)
    if i == 15:
        return UInt64(0x9E8C7ECD3CBFD45A)
    if i == 16:
        return UInt64(0xEA4F758FD7CBE2F6)
    if i == 17:
        return UInt64(0x7A0E73EF14A525D4)
    if i == 18:
        return UInt64(0xD7F6BF623F1ABA10)
    return UInt64(0xAC06608DF8F6D757)


def _reduce_large(x: D64) -> SIMD[DType.uint64, 2]:
    """(the angle in [-pi / 4, pi / 4] as a word, the quarter turns mod 4) of a finite x >= 2^52: Payne and Hanek's
    reduction (K. C. Ng, Argument reduction for huge arguments: good to the last bit, 1992), in whole numbers. With
    x = m 2^e, m of 53 bits, the product of m and the 192 digits of 4 / pi that start 61 places before the units of the
    quotient mod 8 is x 4 / pi mod 8, its top 128 bits kept: no float64 comes closer to a multiple of pi / 2 than
    2^-62 of it, so sixty bits of the angle are left at the least."""
    var e = Int(x >> 52) - 1075
    var m = (x & _FRAC) | _MIN_NORMAL
    var first = (e + 61) >> 6
    var shift = UInt64((e + 61) & 63)
    var back = UInt64(63) - shift
    var w0 = _four_over_pi(first)
    var w1 = _four_over_pi(first + 1)
    var w2 = _four_over_pi(first + 2)
    var w3 = _four_over_pi(first + 3)
    # each digit word joined with the next one's leading bits ((w >> 1) >> (63 - s) is w >> (64 - s), and 0 at s = 0)
    var d0 = (w0 << shift) | ((w1 >> UInt64(1)) >> back)
    var d1 = (w1 << shift) | ((w2 >> UInt64(1)) >> back)
    var d2 = (w2 << shift) | ((w3 >> UInt64(1)) >> back)
    var p2 = _mul64to128(d2, m)
    var p1 = _mul64to128(d1, m)
    var low = p1[1] + p2[0]
    var high = d0 * m + p1[0] + (UInt64(1) if low < p1[1] else UInt64(0))
    # high : low is x 4 / pi mod 8 with 3 bits before the point, so x 2 / pi mod 4 with 2; the rest a fraction of a turn
    var turn = high >> UInt64(62)
    high = (high << UInt64(2)) | (low >> UInt64(62))
    low = low << UInt64(2)
    var negative = (high >> UInt64(63)) != 0
    if negative:  # past half a quarter turn: count one more and take the angle from the other side
        turn = (turn + UInt64(1)) & UInt64(3)
        high = ~high
        low = ~low
    # the leading 64 bits of the fraction, whose first bit has the place 2^-(zeros + 1)
    var zeros = min(_clz64(high), 63)
    high = (high << UInt64(zeros)) | ((low >> UInt64(1)) >> UInt64(63 - zeros))
    var angle = dmul(dmul(sf64_from_u64(high), _power_of_two(-64 - zeros)), _HALF_PI)
    return SIMD[DType.uint64, 2](_signed(angle, negative), turn)


def sx_sincos(x: D64) -> SIMD[DType.uint64, 2]:
    """(sin x, cos x) of a finite x; NaN at +-inf and for NaN. Below 2^52: n = the whole number nearest 2 x / pi; x - n P
    is exact in one fused operation (P the float64 pi / 2: the difference has no bit below 2^-52 and is below 2), and the
    low word of pi / 2 is taken off in a second, so the reduced angle is right to its last place. From 2^52 on
    `_reduce_large`."""
    var r: D64
    var turn: Int
    if dlt(dabs(x), SX_PHASE_MAX):
        var n = dfloor(dadd(dmul(x, _TWO_OVER_PI), D64_HALF))
        r = dfma(dneg(n), _HALF_PI, x)
        r = dfma(dneg(n), _HALF_PI_LOW, r)
        turn = dto_int(dsub(n, dmul(_FOUR, dfloor(dmul(n, _QUARTER)))))
    else:
        if disnan(x) or _sd_is_inf(x):
            return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
        var reduced = _reduce_large(dabs(x))
        r = reduced[0]
        turn = Int(reduced[1])
        if dlt(x, D64_ZERO):  # the angle and its quarter turns both change sign
            r = dneg(r)
            turn = (4 - turn) & 3
    var s = dsin_small(r)
    var c = dcos_small(r)
    if turn == 1:
        return SIMD[DType.uint64, 2](c, dneg(s))
    if turn == 2:
        return SIMD[DType.uint64, 2](dneg(s), dneg(c))
    if turn == 3:
        return SIMD[DType.uint64, 2](dneg(c), s)
    return SIMD[DType.uint64, 2](s, c)


def sx_cosm1(x: D64) -> D64:
    """cos(x) - 1 = -2 sin^2(x / 2); NaN at +-inf and for NaN."""
    var s = sx_sincos(dmul(D64_HALF, x))[0]
    return dsub(D64_ZERO, dmul(dmul(D64_TWO, s), s))


# ---------------------------------------------------------------- the exponential integrals


def _exp_integral_sums(x: D64, alternating: Bool) -> SIMD[DType.uint64, 2]:
    """The sums over the odd and over the even k >= 1 of x^k / (k k!), x > 0, in ascending k; `alternating`: each with
    its terms' signs + - + - ... (the odd) and - + - + ... (the even). They are Shi and Chi - log x - gamma, or Si and
    Ci - log x - gamma, and Ei - log x - gamma is the first two together."""
    var power = x
    var odd = x
    var even = D64_ZERO
    for k in range(2, 300):  # small-loop(the series' terms of one scalar: some 130 at x = 40)
        power = ddiv(dmul(power, x), dfrom_int(k))
        var term = ddiv(power, dfrom_int(k))
        # k mod 4 = 2, 3: the terms an alternating sum subtracts
        var signed = dneg(term) if alternating and (k & 2) != 0 else term
        if (k & 1) != 0:
            odd = dadd(odd, signed)
        else:
            even = dadd(even, signed)
        if dle(term, dmul(dabs(odd), _TERM_STOP)) and dgt(dfrom_int(k), x):
            break
    return SIMD[DType.uint64, 2](odd, even)


def _expi_far(x: D64, scale: D64) -> D64:
    """scale Ei(x) for x >= 40: scale exp(x) / x (1 + 1 / x + 2! / x^2 + ...) to the smallest term."""
    if x == D64_INF:
        return D64_INF
    var term = D64_ONE
    var total = D64_ONE
    for k in range(1, 80):  # small-loop(the series' terms of one scalar)
        var next = ddiv(dmul(term, dfrom_int(k)), x)
        if dge(next, term) or dle(next, _TERM_STOP):
            break
        total = dadd(total, next)
        term = next
    var half = dexp(dmul(D64_HALF, x))
    return dmul(dmul(ddiv(dmul(scale, total), x), half), half)


def sx_expn(n: D64, x: D64) -> D64:
    """The generalized exponential integral E_n(x) = int_1^inf exp(-x t) / t^n dt, n = 0, 1, 2, ..., x >= 0 (E_1 is
    `exp1`): Lentz's continued fraction above x = 1, the ascending series with its logarithmic term at k = n - 1 up to it.
    At x = 0 +inf for n < 2, else 1 / (n - 1); 0 at +inf; NaN for x < 0, for an n that is no such number and for NaN."""
    if disnan(n) or disnan(x) or dlt(x, D64_ZERO) or dlt(n, D64_ZERO) or _sd_is_inf(n) or not _sd_is_integer(n):
        return D64_NAN
    if x == D64_INF:
        return D64_ZERO
    var before = dsub(n, D64_ONE)
    if deq(x, D64_ZERO):
        return D64_INF if dlt(n, D64_TWO) else ddiv(D64_ONE, before)
    if deq(n, D64_ZERO):
        return ddiv(dexp(dneg(x)), x)
    if dgt(x, D64_ONE):
        var b = dadd(x, n)
        var c = D64_INF
        var d = ddiv(D64_ONE, b)
        var h = d
        for i in range(1, 1000):  # small-loop(the continued fraction's steps: some sixty just above x = 1)
            var at = dfrom_int(i)
            var a = dneg(dmul(at, dadd(before, at)))
            b = dadd(b, D64_TWO)
            d = ddiv(D64_ONE, dadd(dmul(a, d), b))
            c = b if i == 1 else dadd(b, ddiv(a, c))
            var factor = dmul(c, d)
            h = dmul(h, factor)
            if dle(dabs(dsub(factor, D64_ONE)), _FACTOR_STOP):
                break
        return dmul(h, dexp(dneg(x)))
    var level = dlog(x)
    var total = dsub(dneg(level), _EULER) if deq(before, D64_ZERO) else ddiv(D64_ONE, before)
    var power = D64_ONE
    for i in range(1, 60):  # small-loop(the series' terms of one scalar: some twenty at x = 1)
        var at = dfrom_int(i)
        power = dmul(power, ddiv(dneg(x), at))
        var term: D64
        if deq(at, before):
            term = dmul(power, dsub(sd_digamma(n), level))
        else:
            term = dneg(ddiv(power, dsub(at, before)))
        total = dadd(total, term)
        if dle(dabs(term), dmul(dabs(total), _TERM_STOP)):
            break
    return total


def sx_expi(x: D64) -> D64:
    """Ei(x), the principal value of the integral of exp(t) / t from -inf to x: -E_1(-x) below 0, -inf at 0, the
    ascending series (all its terms positive) below 40, the asymptotic one beyond; +inf at +inf, 0 at -inf."""
    if disnan(x):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_NEG_INF
    if dlt(x, D64_ZERO):
        return dneg(sx_expn(D64_ONE, dneg(x)))
    if dge(x, _FORTY):
        return _expi_far(x, D64_ONE)
    var sums = _exp_integral_sums(x, False)
    return dadd(dadd(sums[0], sums[1]), dadd(_EULER, dlog(x)))


def sx_shichi(x: D64) -> SIMD[DType.uint64, 2]:
    """(Shi, Chi), the hyperbolic sine and cosine integrals: Shi is odd; Chi is that of |x|, the real part (SciPy's real
    answer), -inf at 0. From 40 on both are Ei / 2 to the last place."""
    if disnan(x):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var a = dabs(x)
    var negative = dlt(x, D64_ZERO)
    if deq(a, D64_ZERO):
        return SIMD[DType.uint64, 2](x, D64_NEG_INF)
    if dge(a, _FORTY):
        var half = _expi_far(a, D64_HALF)
        return SIMD[DType.uint64, 2](_signed(half, negative), half)
    var sums = _exp_integral_sums(a, False)
    return SIMD[DType.uint64, 2](_signed(sums[0], negative), dadd(sums[1], dadd(_EULER, dlog(a))))


def _sici_fraction(t: D64) -> SIMD[DType.uint64, 2]:
    """(Si - pi / 2, Ci) for 4 < t < 2^52, from E_1(i t) = i (Si - pi / 2) - Ci: Lentz's continued fraction of E_1 in
    complex arithmetic, times exp(-i t)."""
    # b = 1 + i t, d = h = 1 / b
    var br = D64_ONE
    var size = dadd(D64_ONE, dmul(t, t))
    var dr = ddiv(D64_ONE, size)
    var di = dneg(ddiv(t, size))
    var hr = dr
    var hi = di
    var cr = D64_ZERO
    var ci = D64_ZERO
    for i in range(1, 1000):  # small-loop(the continued fraction's steps: under a hundred at t = 4)
        var a = dneg(dfrom_int(i * i))
        br = dadd(br, D64_TWO)
        var er = dadd(dmul(a, dr), br)
        var ei = dadd(dmul(a, di), t)
        size = dadd(dmul(er, er), dmul(ei, ei))
        dr = ddiv(er, size)
        di = dneg(ddiv(ei, size))
        if i == 1:
            cr = br
            ci = t
        else:
            size = dadd(dmul(cr, cr), dmul(ci, ci))
            var ar = ddiv(dmul(a, cr), size)
            var ai = dneg(ddiv(dmul(a, ci), size))
            cr = dadd(br, ar)
            ci = dadd(t, ai)
        var fr = dsub(dmul(cr, dr), dmul(ci, di))
        var fi = dadd(dmul(cr, di), dmul(ci, dr))
        var next = dsub(dmul(hr, fr), dmul(hi, fi))
        hi = dadd(dmul(hr, fi), dmul(hi, fr))
        hr = next
        if dle(dadd(dabs(dsub(fr, D64_ONE)), dabs(fi)), dmul(D64_TWO, _FACTOR_STOP)):
            break
    var wave = sx_sincos(t)
    # (cos t - i sin t)(hr + i hi)
    var er = dadd(dmul(wave[1], hr), dmul(wave[0], hi))
    var ei = dsub(dmul(wave[1], hi), dmul(wave[0], hr))
    return SIMD[DType.uint64, 2](ei, dneg(er))


def sx_sici(x: D64) -> SIMD[DType.uint64, 2]:
    """(Si, Ci), the sine and cosine integrals: Si is odd, +-pi / 2 at +-inf; Ci is that of |x|, the real part (SciPy's
    real answer), -inf at 0 and 0 at +-inf. The ascending series up to 4, the continued fraction beyond."""
    if disnan(x):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var a = dabs(x)
    var negative = dlt(x, D64_ZERO)
    if deq(a, D64_ZERO):
        return SIMD[DType.uint64, 2](x, D64_NEG_INF)
    if a == D64_INF:
        return SIMD[DType.uint64, 2](_signed(_HALF_PI, negative), D64_ZERO)
    if dge(a, SX_PHASE_MAX):  # (pi / 2 - cos x / x, sin x / x): the next terms are 1 / x of these
        var wave = sx_sincos(a)
        return SIMD[DType.uint64, 2](_signed(dsub(_HALF_PI, ddiv(wave[1], a)), negative), ddiv(wave[0], a))
    if dle(a, _FOUR):
        var sums = _exp_integral_sums(a, True)
        return SIMD[DType.uint64, 2](_signed(sums[0], negative), dadd(sums[1], dadd(_EULER, dlog(a))))
    var far = _sici_fraction(a)
    return SIMD[DType.uint64, 2](_signed(dadd(_HALF_PI, far[0]), negative), far[1])


def _dilog_series(u: D64) -> D64:
    """Li_2(u) = sum_k u^k / k^2, |u| <= 1/2."""
    var power = u
    var total = u
    for k in range(2, 70):  # small-loop(the series' terms of one scalar: some fifty at 1/2)
        power = dmul(power, u)
        var term = ddiv(power, dfrom_int(k * k))
        total = dadd(total, term)
        if dle(dabs(term), dmul(dabs(total), _TERM_STOP)):
            break
    return total


def sx_spence(z: D64) -> D64:
    """Spence's function int_1^z log(t) / (1 - t) dt = Li_2(1 - z) for a real z >= 0 (NaN below 0 and for NaN): pi^2 / 6 at
    0, 0 at 1, -inf at +inf. The series takes an argument of magnitude at most 1/2, reached by Euler's reflection below
    1/2, by Landen's transformation between 3/2 and 2, and by both above."""
    if disnan(z) or dlt(z, D64_ZERO):
        return D64_NAN
    if deq(z, D64_ZERO):
        return _PI2_6
    if z == D64_INF:
        return D64_NEG_INF
    if dlt(z, D64_HALF):
        return dsub(dsub(_PI2_6, dmul(dlog(z), sd_log1p_core(dneg(z)))), _dilog_series(z))
    if dle(z, _1_5):
        return _dilog_series(dsub(D64_ONE, z))
    var level = dlog(z)
    var square = dmul(dmul(D64_HALF, level), level)
    if dle(z, D64_TWO):
        return dsub(dneg(_dilog_series(ddiv(dsub(z, D64_ONE), z))), square)
    var inverse = ddiv(D64_ONE, z)
    var cross = dmul(level, sd_log1p_core(dneg(inverse)))
    return dsub(dsub(dsub(_dilog_series(inverse), cross), _PI2_6), square)
