# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT IS BUILT ON THE BESSEL FUNCTIONS OF A REAL ORDER, over binary64 words (lane w766, 2026-12-23), one body each for the
host loop and every kernel. J, Y, I and K are core/special_bessel_d64.mojo's; nothing here is a second one.

  sx_diff              the n-th derivative in the argument by the sum of 2^-n C(n, k) f_(v - n + 2 k) (DLMF 10.6.7, 10.29.5)
  sx_hankel, sx_hankel_diff   H1 = J + i Y and H2 = J - i Y; a negative order and a negative argument by 10.4.6 and 10.11.5
  sx_spherical_*       sqrt(pi / (2 x)) times the function of order n + 1/2 (10.47), derivatives by 10.51.2
  sx_airy              Ai, Ai', Bi, Bi' through the orders 1/3 and 2/3 (9.6), by their Maclaurin series for |x| < 1
  sx_struve            H and L: the series 11.2.1 in double words while its largest term is below exp(36) of its first; past
                       that H by 11.6.1 beside Y for v < 1.2 x, whose terms are of one sign there, else by the integral
                       11.5.1. (For v < 0 at a large argument the far series ends at a term of about exp(-x / 4).)
  sx_bessel_zero, sx_airy_zero   zero number k by itself: it is started where the phase of the first term of the uniform
                       expansion is the zero's (off by at most a quarter of a radian of the pi between two zeros, at every
                       order) and refined by Newton's steps on the function

THE CAPS: Newton's steps 30, the starts' 60, the Struve series 20000 terms (NaN past them), its far series 200. No state,
no allocation, no launch."""
from std.memory import bitcast
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI, dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfma, dfrom_int, dge,
    dgt, disnan, dle, dlog, dlt, dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from core.dd_words import DD, dd_add, dd_div, dd_mul_d, dd_of, dd_scale, dd_two_sum
from core.special_bessel_d64 import _ik, _jy, sx_iv, sx_jv, sx_kv, sx_yv
from core.special_d64 import sd_expm1, sd_gammaln_pub, sd_log1p_core, _sd_is_inf, _sd_is_integer
from core.special_dist_d64 import gl16_at
from core.special_elem_d64 import sx_cbrt, sx_sincos
from core.special_gamma_d64 import sx_gammasgn, sx_is_odd, sx_rgamma

comptime Pair = SIMD[DType.uint64, 2]
comptime Four = SIMD[DType.uint64, 4]

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _THREE_QUARTERS = bitcast[DType.uint64](Float64(0.75))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _THIRD = bitcast[DType.uint64](Float64(1.0 / 3.0))
comptime _TWO_THIRDS = bitcast[DType.uint64](Float64(2.0 / 3.0))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _30 = bitcast[DType.uint64](Float64(30.0))
comptime _36 = bitcast[DType.uint64](Float64(36.0))
comptime _40 = bitcast[DType.uint64](Float64(40.0))
comptime _1_2 = bitcast[DType.uint64](Float64(1.2))
comptime _PANELS_MAX = bitcast[DType.uint64](Float64(20000.0))
comptime _100 = bitcast[DType.uint64](Float64(100.0))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _TWO_OVER_PI = bitcast[DType.uint64](Float64(0.6366197723675814))
comptime _INV_SQRT_PI = bitcast[DType.uint64](Float64(0.5641895835477563))
comptime _SQRT3 = bitcast[DType.uint64](Float64(1.7320508075688772))
comptime _INV_SQRT3 = bitcast[DType.uint64](Float64(0.5773502691896258))
#: sqrt(3) / pi
comptime _SQRT3_OVER_PI = bitcast[DType.uint64](Float64(0.5513288954217921))
#: Ai(0) = 3^(-2/3) / Gamma(2/3) and -Ai'(0) = 3^(-1/3) / Gamma(1/3)
comptime _AI0 = bitcast[DType.uint64](Float64(0.3550280538878172))
comptime _AIP0 = bitcast[DType.uint64](Float64(0.2588194037928068))
comptime _5_48 = bitcast[DType.uint64](Float64(5.0 / 48.0))
comptime _7_48 = bitcast[DType.uint64](Float64(7.0 / 48.0))
comptime _LOG_SCALE = bitcast[DType.uint64](Float64(354.89135644669199842))
comptime _PAST = UInt64(0x6570000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)
comptime _DD_STOP = UInt64(0x3C10000000000000)
comptime _TERM_STOP = UInt64(0x3C80000000000000)
comptime _LAST_STEP = UInt64(0x3CB0000000000000)
#: the start of a zero needs no more than this of its phase's root
comptime _LOOSE = bitcast[DType.uint64](Float64(1.0e-4))

#: the function of `sx_diff`
comptime BD_J = 0
comptime BD_Y = 1
comptime BD_I = 2
comptime BD_K = 3
#: the zeros of `sx_bessel_zero`
comptime BZ_J = 0
comptime BZ_JP = 1
comptime BZ_Y = 2
comptime BZ_YP = 3


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _times_exp(value: D64, e: D64) -> D64:
    """value exp(e), the exponential in two halves so that only the product can leave float64's range."""
    if deq(value, D64_ZERO) or deq(e, D64_ZERO):
        return value
    var half = dexp(dmul(D64_HALF, e))
    return dmul(dmul(value, half), half)


# ---------------------------------------------------------------- derivatives in the argument


@always_inline
def _of_kind[KIND: Int](v: D64, z: D64) -> D64:
    comptime if KIND == BD_J:
        return sx_jv(v, z)
    elif KIND == BD_Y:
        return sx_yv(v, z)
    elif KIND == BD_I:
        return sx_iv(v, z, D64_ZERO)
    else:
        return sx_kv(v, z, D64_ZERO)


def sx_diff[KIND: Int](v: D64, z: D64, order: D64) -> D64:
    """The derivative of whole order `order` in [0, 100] (the entry's check) of J, Y, I or K of order v at z."""
    var n = dto_int(order)
    var weight = D64_ONE
    var scale = D64_ONE
    var total = _of_kind[KIND](dsub(v, order), z)
    for k in range(1, n + 1):  # small-loop(the derivative's order: at most 100)
        weight = ddiv(dmul(weight, dfrom_int(n - k + 1)), dfrom_int(k))
        comptime if KIND == BD_J or KIND == BD_Y:
            weight = dneg(weight)
        total = dadd(total, dmul(weight, _of_kind[KIND](dadd(dsub(v, order), dfrom_int(2 * k)), z)))
        scale = dmul(scale, D64_HALF)
    comptime if KIND == BD_K:
        return _signed(dmul(total, scale), (n & 1) != 0)
    else:
        return dmul(total, scale)


# ---------------------------------------------------------------- the Hankel functions


@always_inline
def _turned(z: Pair, turns: D64) -> Pair:
    """z exp(i pi turns)."""
    var c = dcospi(turns)
    var s = dsinpi(turns)
    if deq(s, D64_ZERO):  # (whole and half turns by themselves: 0 times an infinite Y is no number)
        return Pair(dmul(z[0], c), dmul(z[1], c))
    if deq(c, D64_ZERO):
        return Pair(dneg(dmul(z[1], s)), dmul(z[0], s))
    return Pair(dsub(dmul(z[0], c), dmul(z[1], s)), dadd(dmul(z[0], s), dmul(z[1], c)))


def sx_hankel(v: D64, x: D64, second: Bool, scaled: Bool) -> Pair:
    """H1_v(x), or H2_v(x), of a real x as (real, imaginary); `scaled` times exp(-i x), or exp(i x). x < 0 is the upper side of
    the cut, as SciPy takes a negative real number. At 0 the imaginary part is infinite (NaN for v < 0); 0 at +-inf; NaN for
    an infinite order and for NaN."""
    if disnan(v) or _sd_is_inf(v) or disnan(x):
        return Pair(D64_NAN, D64_NAN)
    if _sd_is_inf(x):
        return Pair(D64_ZERO, D64_ZERO)
    if deq(x, D64_ZERO):
        if dlt(v, D64_ZERO):
            return Pair(D64_NAN, D64_NAN)
        return Pair(D64_ONE if deq(v, D64_ZERO) else D64_ZERO, D64_INF if second else D64_NEG_INF)
    var order = dabs(v)
    var parts = _jy(order, dabs(x), True, True)
    var one = Pair(parts[0], parts[1])
    var two = Pair(parts[0], dneg(parts[1]))
    if dlt(v, D64_ZERO):
        one = _turned(one, order)
        two = _turned(two, dneg(order))
    var value = two if second else one
    if dlt(x, D64_ZERO):
        if second:
            var c = dmul(D64_TWO, dcospi(v))
            var rest = _turned(one, v)
            value = Pair(dadd(rest[0], dmul(c, two[0])), dadd(rest[1], dmul(c, two[1])))
        else:
            var rest = _turned(two, dneg(v))
            value = Pair(dneg(rest[0]), dneg(rest[1]))
    if scaled:
        var wave = sx_sincos(x)
        var s = wave[0] if second else dneg(wave[0])
        value = Pair(dsub(dmul(value[0], wave[1]), dmul(value[1], s)), dadd(dmul(value[0], s), dmul(value[1], wave[1])))
    return value


def sx_hankel_diff(v: D64, x: D64, order: D64, second: Bool) -> Pair:
    """The derivative of whole order `order` in [0, 100] of H1_v, or H2_v, at a real x."""
    var n = dto_int(order)
    var weight = D64_ONE
    var scale = D64_ONE
    var total = sx_hankel(dsub(v, order), x, second, False)
    for k in range(1, n + 1):  # small-loop(the derivative's order: at most 100)
        weight = dneg(ddiv(dmul(weight, dfrom_int(n - k + 1)), dfrom_int(k)))
        var next = sx_hankel(dadd(dsub(v, order), dfrom_int(2 * k)), x, second, False)
        total = Pair(dadd(total[0], dmul(weight, next[0])), dadd(total[1], dmul(weight, next[1])))
        scale = dmul(scale, D64_HALF)
    return Pair(dmul(total[0], scale), dmul(total[1], scale))


# ---------------------------------------------------------------- spherical Bessel functions


@always_inline
def _is_order(n: D64) -> Bool:
    return _sd_is_integer(n) and dge(n, D64_ZERO)


def _spherical[KIND: Int](n: D64, x: D64) -> D64:
    """j_n, y_n, i_n or k_n of a whole n >= 0 at a finite x."""
    if deq(x, D64_ZERO):
        comptime if KIND == BD_J or KIND == BD_I:
            return D64_ONE if deq(n, D64_ZERO) else D64_ZERO
        elif KIND == BD_Y:
            return D64_NEG_INF
        else:
            return D64_INF
    var a = dabs(x)
    var size = dsqrt(ddiv(_HALF_PI, a))
    var value = dmul(size, _of_kind[KIND](dadd(n, D64_HALF), a))
    if not dlt(x, D64_ZERO):
        return value
    comptime if KIND == BD_J or KIND == BD_I:
        return _signed(value, sx_is_odd(n))
    elif KIND == BD_Y:
        return _signed(value, not sx_is_odd(n))
    else:
        # k_n(-a) = (-1)^(n + 1) k_n(a) - pi i_n(a), the real part SciPy answers
        var other = dmul(dmul(D64_PI, size), sx_iv(dadd(n, D64_HALF), a, D64_ZERO))
        return dsub(_signed(value, not sx_is_odd(n)), other)


def sx_spherical[KIND: Int](n: D64, x: D64, derivative: D64) -> D64:
    """The spherical Bessel function j_n, y_n, i_n or k_n at a real x, or its derivative (`derivative` not 0). NaN for an n
    that is no whole number >= 0 and for NaN."""
    if not _is_order(n) or disnan(x):
        return D64_NAN
    if _sd_is_inf(x):
        comptime if KIND == BD_J or KIND == BD_Y:
            return D64_ZERO
        elif KIND == BD_I:
            return _signed(D64_INF, dlt(x, D64_ZERO) and sx_is_odd(n) == deq(derivative, D64_ZERO))
        else:
            if dgt(x, D64_ZERO):
                return D64_ZERO
            return D64_NEG_INF if deq(derivative, D64_ZERO) else D64_INF
    if deq(derivative, D64_ZERO):
        return _spherical[KIND](n, x)
    if deq(x, D64_ZERO):
        comptime if KIND == BD_J or KIND == BD_I:
            return _THIRD if deq(n, D64_ONE) else D64_ZERO
        elif KIND == BD_Y:
            return D64_INF
        else:
            return D64_NEG_INF
    if deq(n, D64_ZERO):
        var next = _spherical[KIND](D64_ONE, x)
        comptime if KIND == BD_I:
            return next
        else:
            return dneg(next)
    var below = _spherical[KIND](dsub(n, D64_ONE), x)
    comptime if KIND == BD_K:
        below = dneg(below)
    return dsub(below, dmul(ddiv(dadd(n, D64_ONE), x), _spherical[KIND](n, x)))


# ---------------------------------------------------------------- the Airy functions


def sx_airy(x: D64, scaled: D64) -> Four:
    """(Ai, Ai', Bi, Bi') of a real x. `scaled` (not 0): Ai and Ai' times exp(2/3 x^(3/2)), Bi and Bi' times exp(-2/3 x^(3/2))
    for x >= 0; for x < 0 NaN twice and then Bi, Bi' themselves, SciPy's real answers. NaN for NaN; the limits at +-inf (NaN
    for the derivatives at -inf, which oscillate without bound)."""
    if disnan(x):
        return Four(D64_NAN, D64_NAN, D64_NAN, D64_NAN)
    var want = not deq(scaled, D64_ZERO)
    if _sd_is_inf(x):
        if dlt(x, D64_ZERO):
            return Four(D64_NAN if want else D64_ZERO, D64_NAN, D64_ZERO, D64_NAN)
        if want:
            return Four(D64_ZERO, D64_NEG_INF, D64_ZERO, D64_INF)
        return Four(D64_ZERO, D64_ZERO, D64_INF, D64_INF)
    var a = dabs(x)
    var root = dsqrt(a)
    var level = dmul(dmul(_TWO_THIRDS, a), root)
    var below = dlt(x, D64_ZERO)
    var ai: D64
    var aip: D64
    var bi: D64
    var bip: D64
    if dlt(a, D64_ONE):
        # f = 1 + x^3 / 3! + 1 4 x^6 / 6! + .., g = x + 2 x^4 / 4! + 2 5 x^7 / 7! + ..
        var cube = dmul(dmul(x, x), x)
        var f = D64_ONE
        var g = x
        var fp = D64_ZERO
        var gp = D64_ONE
        var tf = D64_ONE
        var tg = x
        for k in range(1, 15):  # small-loop(the series' terms of one scalar: under ten)
            var top = 3 * k
            # the derivative's terms before the division by the last factor: x^(3k-1) / ..
            var df = ddiv(dmul(tf, dmul(x, x)), dfrom_int(top - 1))
            var dg = ddiv(dmul(tg, dmul(x, x)), dfrom_int(top))
            tf = ddiv(dmul(tf, cube), dfrom_int((top - 1) * top))
            tg = ddiv(dmul(tg, cube), dfrom_int(top * (top + 1)))
            f = dadd(f, tf)
            g = dadd(g, tg)
            fp = dadd(fp, df)
            gp = dadd(gp, dg)
            if dle(dabs(dg), _TERM_STOP):
                break
        ai = dsub(dmul(_AI0, f), dmul(_AIP0, g))
        aip = dsub(dmul(_AI0, fp), dmul(_AIP0, gp))
        bi = dmul(_SQRT3, dadd(dmul(_AI0, f), dmul(_AIP0, g)))
        bip = dmul(_SQRT3, dadd(dmul(_AI0, fp), dmul(_AIP0, gp)))
        if want and not below:
            var grow = dexp(level)
            ai = dmul(ai, grow)
            aip = dmul(aip, grow)
            bi = ddiv(bi, grow)
            bip = ddiv(bip, grow)
    elif below:
        var one = _jy(_THIRD, level, True, True)
        var two = _jy(_TWO_THIRDS, level, True, True)
        var half = dmul(D64_HALF, root)
        ai = dmul(half, dsub(one[0], dmul(one[1], _INV_SQRT3)))
        bi = dneg(dmul(half, dadd(dmul(one[0], _INV_SQRT3), one[1])))
        half = dmul(D64_HALF, a)
        aip = dmul(half, dadd(two[0], dmul(two[1], _INV_SQRT3)))
        bip = dmul(half, dsub(dmul(two[0], _INV_SQRT3), two[1]))
        if dgt(level, _30):
            # The angle is the level, whose rounding is 1e-16 of it: at -10^4 that was 4e-11 of Ai (lane w869). What the float64
            # level lacks, d, is in reach in double words, and the pair is turned by it: a move of d / sqrt(a) in the argument.
            var rest = ddiv(dfma(dneg(root), root, a), dmul(D64_TWO, root))
            var whole = dd_div(dd_mul_d(dd_mul_d(DD(root, rest), a), D64_TWO), dd_of(_THREE))
            var lacks = dadd(dsub(whole[0], level), whole[1])
            var turn = sx_sincos(lacks)
            var across = ddiv(turn[0], root)
            var along = dmul(turn[0], root)
            var a0 = ai
            var b0 = bi
            ai = dsub(dmul(a0, turn[1]), dmul(aip, across))
            aip = dadd(dmul(aip, turn[1]), dmul(a0, along))
            bi = dsub(dmul(b0, turn[1]), dmul(bip, across))
            bip = dadd(dmul(bip, turn[1]), dmul(b0, along))
    else:
        # (i, d, k, e): I exp(-level) = i exp(d), K exp(level) = k exp(e), e and d 0 but at a large level, where they are tiny
        var one = _ik[True](_THIRD, level, True)
        var two = _ik[True](_TWO_THIRDS, level, True)
        var size = dmul(root, _INV_SQRT3)
        var k1 = _times_exp(one[2], one[3])
        var k2 = _times_exp(two[2], two[3])
        var fall = dexp(dneg(dmul(D64_TWO, level)))
        ai = ddiv(dmul(size, k1), D64_PI)
        aip = dneg(ddiv(dmul(dmul(a, _INV_SQRT3), k2), D64_PI))
        bi = dmul(size, dadd(dmul(D64_TWO, _times_exp(one[0], one[1])), dmul(dmul(_SQRT3_OVER_PI, k1), fall)))
        bip = dmul(dmul(a, _INV_SQRT3), dadd(dmul(D64_TWO, _times_exp(two[0], two[1])), dmul(dmul(_SQRT3_OVER_PI, k2), fall)))
        if not want:
            ai = _times_exp(ai, dneg(level))
            aip = _times_exp(aip, dneg(level))
            bi = _times_exp(bi, level)
            bip = _times_exp(bip, level)
    if want and below:
        return Four(D64_NAN, D64_NAN, bi, bip)
    return Four(ai, aip, bi, bip)


# ---------------------------------------------------------------- the Struve functions


def _struve_series(v: D64, x: D64, modified: Bool) -> D64:
    """(x / 2)^(v + 1) sum_k (-+x^2 / 4)^k / (Gamma(k + 3/2) Gamma(k + v + 3/2)), x > 0, v + 3/2 no pole of Gamma."""
    var half = dmul(D64_HALF, x)
    var lead = dadd(v, _1_5)
    var term = dd_of(D64_ONE)
    var total = dd_of(D64_ONE)
    var taken = 0
    var done = False
    for k in range(20000):  # small-loop(the terms of one scalar: about x of them)
        var at = dfrom_int(k)
        var top = dd_mul_d(dd_mul_d(term, half), half)
        if not modified:
            top = DD(dneg(top[0]), dneg(top[1]))
        var before = dabs(term[0])
        term = dd_div(top, dd_mul_d(dd_add(dd_two_sum(v, _1_5), dd_of(at)), dadd(at, _1_5)))
        total = dd_add(total, term)
        var size = dabs(term[0])
        if dle(size, dmul(dabs(total[0]), _DD_STOP)) and dlt(size, before) and dgt(dadd(at, lead), D64_ZERO):
            done = True
            break
        if dgt(size, _PAST):
            term = dd_scale(term, _DOWN)
            total = dd_scale(total, _DOWN)
            taken += 1
    if not done:
        return D64_NAN
    # 1 / Gamma(3/2) = 2 / sqrt(pi)
    var value = dmul(total[0], dmul(D64_TWO, _INV_SQRT_PI))
    var e = dmul(dfrom_int(taken), _LOG_SCALE)
    if dle(dabs(v), _100):
        return _times_exp(dmul(dmul(value, sx_rgamma(lead)), dpow(half, dadd(v, D64_ONE))), e)
    e = dadd(e, dsub(dmul(dadd(v, D64_ONE), dlog(half)), sd_gammaln_pub(lead)))
    return _times_exp(dmul(value, sx_gammasgn(lead)), e)


def _struve_far(v: D64, x: D64) -> D64:
    """H_v(x) - Y_v(x) by DLMF 11.6.1, to its smallest term."""
    var half = dmul(D64_HALF, x)
    var term = dmul(dmul(dpow(half, dsub(v, D64_ONE)), _INV_SQRT_PI), sx_rgamma(dadd(v, D64_HALF)))
    var total = term
    for k in range(200):  # small-loop(the terms of one scalar: under forty at x = 30)
        var at = dadd(dfrom_int(k), D64_HALF)
        var next = ddiv(ddiv(dmul(dmul(term, at), dsub(v, at)), half), half)
        if dgt(dabs(next), dabs(term)) and dgt(at, v):
            break
        term = next
        total = dadd(total, term)
        if dle(dabs(term), dmul(dabs(total), _TERM_STOP)):
            break
    return total


def _struve_integral(v: D64, x: D64) -> D64:
    """H_v(x) for v >= 1.2 x by DLMF 11.5.1, 2 (x / 2)^v / (sqrt(pi) Gamma(v + 1/2)) int_0^1 (1 - t^2)^(v - 1/2) sin(x t) dt:
    Gauss-Legendre panels of 16 nodes, none longer than 3 / x, to where the power is below exp(-40). NaN past 20000 panels
    (x above some 10^8)."""
    var power = dsub(v, D64_HALF)
    var end = dsqrt(dneg(sd_expm1(ddiv(dneg(_40), power))))
    var wanted = ddiv(dmul(x, end), _THREE)
    if dgt(wanted, _PANELS_MAX):
        return D64_NAN
    var panels = max(4, dto_int(wanted) + 1)
    var half = ddiv(dmul(D64_HALF, end), dfrom_int(panels))
    var total = D64_ZERO
    for i in range(panels):  # small-loop(the panels of one scalar: at most 20000)
        var middle = dmul(half, dfrom_int(2 * i + 1))
        for k in range(16):  # small-loop(the rule's nodes)
            var gx = D64_ZERO
            var gw = D64_ZERO
            gl16_at(k >> 1, gx, gw)
            var t = dadd(middle, _signed(dmul(half, gx), (k & 1) != 0))
            var fall = dexp(dmul(power, sd_log1p_core(dneg(dmul(t, t)))))
            total = dadd(total, dmul(dmul(gw, fall), sx_sincos(dmul(x, t))[0]))
    var level = dsub(dmul(v, dlog(dmul(D64_HALF, x))), sd_gammaln_pub(dadd(v, D64_HALF)))
    return _times_exp(dmul(dmul(dmul(D64_TWO, _INV_SQRT_PI), half), total), level)


def sx_struve(v: D64, x: D64, modified: D64) -> D64:
    """Struve's H_v(x), or the modified L_v(x) (`modified` not 0), of real arguments; for x < 0 (-1)^(v + 1) times the value at
    |x| for a whole v, NaN for another. At v = -(n + 1/2), n >= 0, (-1)^n J_(n + 1/2) or I_(n + 1/2)."""
    if disnan(v) or disnan(x) or _sd_is_inf(v):
        return D64_NAN
    var grows = not deq(modified, D64_ZERO)
    var whole = _sd_is_integer(v)
    if dlt(x, D64_ZERO) and not whole:
        return D64_NAN
    if deq(x, D64_ZERO):
        if dgt(v, dneg(D64_ONE)):
            return D64_ZERO
        if deq(v, dneg(D64_ONE)):
            return _TWO_OVER_PI
        var r = sx_rgamma(dadd(v, _1_5))
        return D64_ZERO if deq(r, D64_ZERO) else _signed(D64_INF, dlt(r, D64_ZERO))
    var negative = dlt(x, D64_ZERO) and not sx_is_odd(v)
    var a = dabs(x)
    if _sd_is_inf(x):
        if grows:
            return _signed(D64_INF, negative)
        if dgt(v, D64_ONE):
            return _signed(D64_INF, negative)
        return _signed(_TWO_OVER_PI, negative) if deq(v, D64_ONE) else D64_ZERO
    var pole = dadd(v, _1_5)
    if dle(pole, D64_ZERO) and _sd_is_integer(pole):
        var order = dneg(v)
        if grows:
            return sx_iv(order, a, D64_ZERO)
        return _signed(sx_jv(order, a), sx_is_odd(dsub(order, D64_HALF)))
    # the series' largest term is exp(loss) times its first: twice the term's number less v log(1 + number / v)
    var loss = dsub(dsqrt(dadd(dmul(v, v), dmul(a, a))), dabs(v))
    if dgt(v, D64_ZERO):
        loss = dsub(loss, dmul(v, sd_log1p_core(ddiv(dmul(D64_HALF, loss), v))))
    var value: D64
    if grows or dle(a, _30) or dle(loss, _36):
        value = _struve_series(v, a, grows)
    elif dge(v, dmul(_1_2, a)):  # Y_v is no longer small beside the far sum, and would cancel it
        value = _struve_integral(v, a)
    else:
        value = dadd(sx_yv(v, a), _struve_far(v, a))
    return _signed(value, negative)


# ---------------------------------------------------------------- the zeros


def _phase_start(v: D64, phase: D64) -> D64:
    """The x > v with sqrt(x^2 - v^2) - v acos(v / x) = phase > 0: Newton's steps on a convex function from the right."""
    var x = dadd(phase, dmul(_HALF_PI, v))
    if deq(v, D64_ZERO):
        return x
    for _ in range(60):  # small-loop(Newton's steps of one scalar: under ten)
        var root = dmul(dsqrt(dsub(x, v)), dsqrt(dadd(x, v)))
        var over = dsub(dsub(root, dmul(v, datan2_words(root, v))), phase)
        var step = ddiv(dmul(over, x), root)
        x = dsub(x, step)
        if not dgt(step, dmul(x, _LOOSE)):
            break
    return x


def sx_zero_start(n: Int, kind: Int, i: Int) -> D64:
    """Where `sx_bessel_zero` starts zero number i of J_n (`kind` 0) or J_n' (1): within 1 of it."""
    var order = n
    var quarters = 3
    if kind == 1:
        if n == 0:
            order = 1  # J_0' = -J_1
        else:
            quarters = 1
    return _phase_start(dfrom_int(order), dmul(dadd(dfrom_int(i), ddiv(dfrom_int(quarters), _FOUR)), D64_PI))


@always_inline
def _slope(v: D64, x: D64, here: D64, above: D64) -> D64:
    """C_v' = (v / x) C_v - C_v+1."""
    return dsub(dmul(ddiv(v, x), here), above)


def sx_bessel_zero[KIND: Int](n: D64, i: Int) -> D64:
    """Zero number i (from 0) above 0 of J_n, J_n', Y_n or Y_n', n a whole number >= 0; that of J_0' at 0 is not counted."""
    var order = n
    comptime if KIND == BZ_JP:
        if deq(n, D64_ZERO):
            return sx_bessel_zero_of_j(D64_ONE, i)  # J_0' = -J_1
    comptime QUARTERS = 3 if KIND == BZ_J or KIND == BZ_YP else 1
    var x = _phase_start(order, dmul(dadd(dfrom_int(i), ddiv(dfrom_int(QUARTERS), _FOUR)), D64_PI))
    comptime if KIND == BZ_J:
        return _refine_j(order, x)
    else:
        for _ in range(30):  # small-loop(Newton's steps of one scalar: some five)
            var here: D64
            var above: D64
            comptime if KIND == BZ_JP:
                here = sx_jv(order, x)
                above = sx_jv(dadd(order, D64_ONE), x)
            else:
                here = sx_yv(order, x)
                above = sx_yv(dadd(order, D64_ONE), x)
            var slope = _slope(order, x, here, above)
            var step: D64
            comptime if KIND == BZ_Y:
                step = ddiv(here, slope)
            else:
                var r = ddiv(order, x)
                var bend = dneg(dadd(ddiv(slope, x), dmul(dsub(D64_ONE, dmul(r, r)), here)))
                step = ddiv(slope, bend)
            # a step past a third of the distance between two zeros would leave this one's side
            if dgt(dabs(step), D64_ONE):
                step = _signed(D64_ONE, dlt(step, D64_ZERO))
            x = dsub(x, step)
            if dle(dabs(step), dmul(x, _LAST_STEP)):
                break
        return x


def _refine_j(order: D64, start: D64) -> D64:
    """The zero of J_order beside `start`."""
    var x = start
    for _ in range(30):  # small-loop(Newton's steps of one scalar: some five)
        var here = sx_jv(order, x)
        var step = ddiv(here, _slope(order, x, here, sx_jv(dadd(order, D64_ONE), x)))
        if dgt(dabs(step), D64_ONE):
            step = _signed(D64_ONE, dlt(step, D64_ZERO))
        x = dsub(x, step)
        if dle(dabs(step), dmul(x, _LAST_STEP)):
            break
    return x


def sx_bessel_zero_of_j(order: D64, i: Int) -> D64:
    """Zero number i of J_order: `sx_bessel_zero[BZ_J]`'s value."""
    return _refine_j(order, _phase_start(order, dmul(dadd(dfrom_int(i), _THREE_QUARTERS), D64_PI)))


def sx_y_zero_pair(which: Int, i: Int) -> Pair:
    """(zero, value there): which 0, a zero of Y_0 and Y_0' there; 1, of Y_1 and Y_1' there; 2, of Y_1' and Y_1 there."""
    if which == 0:
        var x = sx_bessel_zero[BZ_Y](D64_ZERO, i)
        return Pair(x, dneg(sx_yv(D64_ONE, x)))
    if which == 1:
        var x = sx_bessel_zero[BZ_Y](D64_ONE, i)
        return Pair(x, sx_yv(D64_ZERO, x))  # Y_1' = Y_0 - Y_1 / x
    var x = sx_bessel_zero[BZ_YP](D64_ONE, i)
    return Pair(x, sx_yv(D64_ONE, x))


def _airy_root(phase: D64, of_slope: Bool, second: Bool) -> D64:
    """The zero of Ai or Ai', or of Bi or Bi' (`second`), whose expansion (DLMF 9.9.6 to 9.9.12) has the argument `phase`."""
    var inverse = ddiv(D64_ONE, dmul(phase, phase))
    var size = sx_cbrt(dmul(phase, phase))
    var bend = dneg(dmul(_7_48, inverse)) if of_slope else dmul(_5_48, inverse)
    var x = dneg(dmul(size, dadd(D64_ONE, bend)))
    for _ in range(30):  # small-loop(Newton's steps of one scalar: under five)
        var w = sx_airy(x, D64_ZERO)
        var value = w[2] if second else w[0]
        var slope = w[3] if second else w[1]
        var step = ddiv(slope, dmul(x, value)) if of_slope else ddiv(value, slope)
        x = dsub(x, step)
        if dle(dabs(step), dmul(dabs(x), _LAST_STEP)):
            break
    return x


def sx_airy_zero(i: Int, second: D64) -> Four:
    """(a, a', f(a'), f'(a)) with a and a' zero number i of f and of f', f = Ai, or Bi (`second` not 0)."""
    var of_bi = not deq(second, D64_ZERO)
    var step = dmul(dfrom_int(3), ddiv(D64_PI, dfrom_int(8)))
    var late = dmul(step, dfrom_int(4 * i + 3))
    var early = dmul(step, dfrom_int(4 * i + 1))
    var a = _airy_root(early if of_bi else late, False, of_bi)
    var ap = _airy_root(late if of_bi else early, True, of_bi)
    var at = sx_airy(a, D64_ZERO)
    var atp = sx_airy(ap, D64_ZERO)
    return Four(a, ap, atp[2] if of_bi else atp[0], at[3] if of_bi else at[1])
