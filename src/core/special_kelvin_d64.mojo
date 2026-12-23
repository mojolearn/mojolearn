# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE KELVIN FUNCTIONS AND THE INTEGRALS OF THE BESSEL AND STRUVE FUNCTIONS OF ORDER 0 over binary64 words (lane w766a,
2026-12-23), one body each for the host loop and every kernel.

  sx_kelvin_parts     ber + i bei = I_0(z) and ker + i kei = K_0(z) at z = x exp(i pi / 4) (DLMF 10.61), their derivatives
                      through I_1 and K_1. I: the power series in double words below x = 20 (its terms cancel like exp(0.3 x)),
                      above it 10.40.1 with K beside it (10.34.2: ber is not right without the term that falls). K: below 2 the
                      series with the logarithm, from 2 on Temme's continued fraction (core/special_bessel_d64.mojo's
                      `_k_fraction`, whose steps hold for a complex argument with a positive real part), in complex words
  sx_bessel_integrals the integrals of J_0 and Y_0, I_0 and K_0 from 0, and of (1 - J_0) / t, Y_0 / t, (I_0 - 1) / t, K_0 / t:
                      the integrated power series, in double words where it alternates (it cancels like exp(x)), to x = 36;
                      past it the integrated asymptotic series of the Hankel function, whose smallest term is exp(-x). The
                      integrals of K from x to infinity, from x = 2 on, by the trapezoidal rule on int exp(-x cosh u) / cosh u
                      and int E_1(x cosh u), which it converges to geometrically
  sx_struve_integrals the integrals of H_0, H_0 / t and L_0, the same way (DLMF 11.7)
  sx_besselpoly       int_0^1 x^l J_v(2 a x) dx: the series to a = 15; past it that, and Gauss-Legendre panels from 30 to 2 a

THE CAPS: the series 2000 terms, the fraction 5000 steps, the asymptotic series 60 terms, the trapezoidal rule 60 nodes, the
panels 2000 (NaN past them). No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_math import D64_PI, dcosh
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dceil_int, ddiv, deq, dexp,
    dfrom_int, dgt, disnan, dle, dlog, dlt, dmin, dmul, dneg, dpow, dsqrt, dsub,
)
from core.dd_words import DD, dd_add, dd_div, dd_mul, dd_mul_d, dd_neg, dd_of, dd_two_sum
from core.special_bessel_d64 import sx_jv
from core.special_d64 import _sd_is_inf, _sd_is_integer
from core.special_dist_d64 import gl16_node
from core.special_elem_d64 import sx_expn, sx_sincos
from core.special_gamma_d64 import sx_is_odd, sx_rgamma
from core.special_poly_d64 import px_grown
from core.z64_words import Z64, z_add, z_div, z_mul, z_neg, z_of, z_spread, z_sqrt, z_sub, z_times

comptime Pair = SIMD[DType.uint64, 2]
comptime Eight = SIMD[DType.uint64, 8]

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _0_7 = bitcast[DType.uint64](Float64(0.7))
comptime _15 = bitcast[DType.uint64](Float64(15.0))
comptime _20 = bitcast[DType.uint64](Float64(20.0))
comptime _30 = bitcast[DType.uint64](Float64(30.0))
comptime _36 = bitcast[DType.uint64](Float64(36.0))
comptime _45 = bitcast[DType.uint64](Float64(45.0))
comptime _600 = bitcast[DType.uint64](Float64(600.0))
comptime _1000 = bitcast[DType.uint64](Float64(1000.0))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _PANELS_MAX = bitcast[DType.uint64](Float64(2000.0))
comptime _ROOT_HALF = bitcast[DType.uint64](Float64(0.7071067811865476))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _QUARTER_PI = bitcast[DType.uint64](Float64(0.7853981633974483))
comptime _INV_PI = bitcast[DType.uint64](Float64(0.3183098861837907))
comptime _TWO_OVER_PI = bitcast[DType.uint64](Float64(0.6366197723675814))
comptime _GAMMA = bitcast[DType.uint64](Float64(0.5772156649015329))
#: pi / 6 and pi^2 / 24
comptime _PI_6 = bitcast[DType.uint64](Float64(0.5235987755982989))
comptime _PI2_24 = bitcast[DType.uint64](Float64(0.41123351671205655))
#: 2^-512; 2^-62 and 2^-55, a term that adds nothing to a double-word sum's float64 and to a float64 one
comptime _DOWN = UInt64(0x1FF0000000000000)
comptime _DD_STOP = UInt64(0x3C10000000000000)
comptime _TERM_STOP = UInt64(0x3C80000000000000)
comptime _SERIES_MAX = 2000


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _dd_signed(x: DD, negative: Bool) -> DD:
    return dd_neg(x) if negative else x


@always_inline
def _grown(z: Z64, e: D64) -> Z64:
    """z exp(e), the exponential in two halves; a part that is 0 stays 0."""
    var half = dexp(dmul(D64_HALF, e))
    return Z64(z[0] if deq(z[0], D64_ZERO) else dmul(dmul(z[0], half), half),
               z[1] if deq(z[1], D64_ZERO) else dmul(dmul(z[1], half), half))


# ---------------------------------------------------------------- the Kelvin functions


def _kelvin_series(x: D64, with_k: Bool) -> Eight:
    """(I_0, dI_0 / dx, S, dS / dx), each (real, imaginary), at z = x exp(i pi / 4), 0 < x < 20: I_0 = sum_k (i x^2 / 4)^k /
    k!^2 and, `with_k` (x < 2), S the same sum with the harmonic numbers H_k."""
    var half = dmul(D64_HALF, x)
    var size = dd_of(D64_ONE)
    var re = dd_of(D64_ONE)
    var im = dd_of(D64_ZERO)
    var re1 = dd_of(D64_ZERO)
    var im1 = dd_of(D64_ZERO)
    var harmonic = D64_ZERO
    var s = z_of(D64_ZERO)
    var s1 = z_of(D64_ZERO)
    for k in range(1, 200):  # small-loop(the terms of one scalar: under sixty)
        var at = dfrom_int(k)
        size = dd_div(dd_mul_d(dd_mul_d(size, half), half), dd_of(dfrom_int(k * k)))
        var term = _dd_signed(size, (k & 2) != 0)
        var steep = dd_mul_d(term, dfrom_int(2 * k))
        if (k & 1) == 0:
            re = dd_add(re, term)
            re1 = dd_add(re1, steep)
        else:
            im = dd_add(im, term)
            im1 = dd_add(im1, steep)
        if with_k:
            harmonic = dadd(harmonic, ddiv(D64_ONE, at))
            if (k & 1) == 0:
                s = Z64(dadd(s[0], dmul(harmonic, term[0])), s[1])
                s1 = Z64(dadd(s1[0], dmul(harmonic, steep[0])), s1[1])
            else:
                s = Z64(s[0], dadd(s[1], dmul(harmonic, term[0])))
                s1 = Z64(s1[0], dadd(s1[1], dmul(harmonic, steep[0])))
        if dgt(at, half) and dle(dmul(size[0], at), dmul(dadd(dabs(re[0]), dabs(im[0])), _DD_STOP)):
            break
    return Eight(re[0], im[0], ddiv(re1[0], x), ddiv(im1[0], x), s[0], s[1], ddiv(s1[0], x), ddiv(s1[1], x))


def _k_pair(z: Z64) -> SIMD[DType.uint64, 4]:
    """(K_0(z), K_1(z)) exp(z) of a complex z with a real part above 1: Temme's fraction."""
    var b = Z64(dmul(D64_TWO, dadd(D64_ONE, z[0])), dmul(D64_TWO, z[1]))
    var one = z_of(D64_ONE)
    var d = z_div(one, b)
    var h = d
    var step = d
    var q1 = z_of(D64_ZERO)
    var q2 = one
    var c = _QUARTER
    var q = z_of(_QUARTER)
    var a = dneg(_QUARTER)
    var s = z_add(one, z_times(step, _QUARTER))
    for i in range(2, 5000):  # small-loop(the fraction's steps of one scalar: a hundred at x = 2, fewer above)
        a = dsub(a, dfrom_int(2 * (i - 1)))
        c = ddiv(dneg(dmul(a, c)), dfrom_int(i))
        var next = z_times(z_sub(q1, z_mul(b, q2)), ddiv(D64_ONE, a))
        q1 = q2
        q2 = next
        q = z_add(q, z_times(next, c))
        b = Z64(dadd(b[0], D64_TWO), b[1])
        d = z_div(one, z_add(b, z_times(d, a)))
        step = z_mul(z_sub(z_mul(b, d), one), step)
        h = z_add(h, step)
        var more = z_mul(q, step)
        s = z_add(s, more)
        if dle(z_spread(more), dmul(z_spread(s), _TERM_STOP)):
            break
    var k0 = z_div(z_sqrt(z_div(z_of(_HALF_PI), z)), s)
    var lift = z_sub(Z64(dadd(z[0], D64_HALF), z[1]), z_times(h, _QUARTER))
    var k1 = z_mul(k0, z_div(lift, z))
    return SIMD[DType.uint64, 4](k0[0], k0[1], k1[0], k1[1])


def _i_far(z: Z64, four_squares: Int) -> Z64:
    """sum_k (-1)^k a_k(n) / z^k / sqrt(2 pi z), 4 n^2 = `four_squares`: I_n(z) exp(-z) without the term that falls."""
    var inverse = z_div(z_of(D64_ONE), z)
    var term = z_of(D64_ONE)
    var total = term
    for k in range(1, 60):  # small-loop(the terms of one scalar: under forty at x = 20)
        var odd = 2 * k - 1
        var next = z_times(z_mul(term, inverse), ddiv(dfrom_int(odd * odd - four_squares), dfrom_int(8 * k)))
        if k > 2 and dgt(z_spread(next), z_spread(term)):
            break
        term = next
        total = z_add(total, term)
        if dle(z_spread(term), _TERM_STOP):
            break
    return z_mul(total, z_sqrt(z_times(inverse, dmul(D64_HALF, _INV_PI))))


@always_inline
def _eighth(z: Z64) -> Z64:
    """z exp(i pi / 4)."""
    return Z64(dmul(_ROOT_HALF, dsub(z[0], z[1])), dmul(_ROOT_HALF, dadd(z[0], z[1])))


def sx_kelvin_parts(x: D64, want_i: Bool, want_k: Bool) -> Eight:
    """(ber, bei, ker, kei, ber', bei', ker', kei') of a real x (those asked for; the others are 0). ber and bei are even;
    ker, kei and their derivatives NaN for x < 0, and at 0 the infinities, -pi / 4 and 0. At +inf ker and kei are 0, ber and
    bei NaN (they oscillate without bound)."""
    if disnan(x):
        return Eight(D64_NAN)
    var a = dabs(x)
    var below = dlt(x, D64_ZERO)
    if deq(a, D64_ZERO):
        return Eight(D64_ONE, D64_ZERO, D64_INF, dneg(_QUARTER_PI), D64_ZERO, D64_ZERO, D64_NEG_INF, D64_ZERO)
    if _sd_is_inf(a):
        var none = D64_NAN if below else D64_ZERO
        return Eight(D64_NAN, D64_NAN, none, none, D64_NAN, D64_NAN, none, none)
    var z = Z64(dmul(_ROOT_HALF, a), dmul(_ROOT_HALF, a))
    var near = dlt(a, D64_TWO)
    var far = not dlt(a, _20)
    var grows = z_of(D64_ZERO)
    var grows1 = grows
    var falls = grows
    var falls1 = grows
    if (want_i and not far) or (want_k and near):
        var sums = _kelvin_series(a, near and want_k)
        grows = Z64(sums[0], sums[1])
        grows1 = Z64(sums[2], sums[3])
        if near and want_k:
            # K_0 = S - (log(z / 2) + gamma) I_0
            var level = Z64(dadd(dlog(dmul(D64_HALF, a)), _GAMMA), _QUARTER_PI)
            falls = z_sub(Z64(sums[4], sums[5]), z_mul(level, grows))
            falls1 = z_sub(z_sub(Z64(sums[6], sums[7]), z_mul(level, grows1)), z_times(grows, ddiv(D64_ONE, a)))
    if not near and (want_k or far):
        var pair = _k_pair(z)
        var turn = sx_sincos(z[1])
        var back = Z64(turn[1], dneg(turn[0]))
        falls = _grown(z_mul(Z64(pair[0], pair[1]), back), dneg(z[0]))
        falls1 = z_neg(_eighth(_grown(z_mul(Z64(pair[2], pair[3]), back), dneg(z[0]))))
        if want_i and far:
            var forth = Z64(turn[1], turn[0])
            # I_0 = .. + i K_0 / pi; d/dx is exp(i pi / 4) I_1 = .. - i exp(i pi / 4) K_1 / pi = .. + i (dK_0 / dx) / pi
            grows = _grown(z_mul(_i_far(z, 0), forth), z[0])
            grows = z_add(grows, z_times(Z64(dneg(falls[1]), falls[0]), _INV_PI))
            grows1 = _eighth(_grown(z_mul(_i_far(z, 4), forth), z[0]))
            grows1 = z_add(grows1, z_times(Z64(dneg(falls1[1]), falls1[0]), _INV_PI))
    if below:
        falls = Z64(D64_NAN, D64_NAN)
        falls1 = falls
        grows1 = z_neg(grows1)
    return Eight(grows[0], grows[1], falls[0], falls[1], grows1[0], grows1[1], falls1[0], falls1[1])


# ---------------------------------------------------------------- the integrals of the Bessel functions


def _integral_sums(x: D64, alternating: Bool, over: Int, first: D64) -> Pair:
    """(A, B) with A = sum_k s_k c_k / m and B = sum_k s_k c_k (1 / m + H_k) / m, c_k = `first` (x / 2)^(2 k) / k!^2, m = 2 k +
    1 - `over` (the term m = 0 left out), s_k = (-1)^k where `alternating`."""
    var half = dmul(D64_HALF, x)
    var size = dd_of(first)
    var harmonic = dd_of(D64_ZERO)
    var plain = dd_of(D64_ZERO)
    var weighted = dd_of(D64_ZERO)
    for k in range(_SERIES_MAX):  # small-loop(the terms of one scalar: some 1.4 x)
        if k > 0:
            size = dd_div(dd_mul_d(dd_mul_d(size, half), half), dd_of(dfrom_int(k * k)))
            harmonic = dd_add(harmonic, dd_div(dd_of(D64_ONE), dd_of(dfrom_int(k))))
        var m = 2 * k + 1 - over
        if m == 0:
            continue
        var under = dd_of(dfrom_int(m))
        var term = dd_div(size, under)
        var other = dd_mul(term, dd_add(harmonic, dd_div(dd_of(D64_ONE), under)))
        var negative = alternating and (k & 1) != 0
        plain = dd_add(plain, _dd_signed(term, negative))
        weighted = dd_add(weighted, _dd_signed(other, negative))
        if dgt(dfrom_int(k), half) and dle(other[0], dmul(dabs(weighted[0]), _DD_STOP)):
            break
    return Pair(plain[0], weighted[0])


def _hankel_tail(x: D64, over: Int) -> Z64:
    """int_x^inf H_0(t) / t^over dt, H_0 = J_0 + i Y_0, x > 36: the asymptotic series 10.17.5 integrated by parts, to its
    smallest term, about exp(-x) of the first."""
    var a = D64_ONE
    var g = D64_ONE
    var power = D64_ONE
    var re = D64_ZERO
    var im = D64_ONE
    var last = D64_ONE
    for k in range(1, 60):  # small-loop(the terms of one scalar: under thirty)
        var odd = 2 * k - 1
        a = dneg(ddiv(dmul(a, dfrom_int(odd * odd)), dfrom_int(8 * k)))
        g = dsub(a, dmul(dsub(dfrom_int(k + over), D64_HALF), g))
        power = ddiv(power, x)
        var term = dmul(g, power)
        if dgt(dabs(term), dabs(last)):
            break
        last = term
        # times i^(k + 1)
        var turned = _signed(term, ((k + 1) & 2) != 0)
        if (k & 1) != 0:
            re = dadd(re, turned)
        else:
            im = dadd(im, turned)
        if dle(dabs(term), _TERM_STOP):
            break
    var wave = sx_sincos(x)
    var turn = Z64(dmul(_ROOT_HALF, dadd(wave[1], wave[0])), dmul(_ROOT_HALF, dsub(wave[0], wave[1])))
    var lead = dsqrt(ddiv(_TWO_OVER_PI, x))
    return z_times(z_mul(Z64(re, im), turn), ddiv(lead, x) if over == 1 else lead)


def _k_tail(x: D64, over: Int) -> D64:
    """int_x^inf K_0(t) / t^over dt, x >= 2 (module note)."""
    var h = dmin(_QUARTER, ddiv(_0_7, dsqrt(x)))
    var total = D64_ZERO
    for i in range(60):  # small-loop(the nodes of one scalar: some fifteen)
        var c = dcosh(dmul(h, dfrom_int(i)))
        var w = dmul(x, c)
        if dgt(dsub(w, x), _45):
            break
        var part = ddiv(dexp(dneg(w)), c) if over == 0 else sx_expn(D64_ONE, w)
        total = dadd(total, dmul(D64_HALF, part) if i == 0 else part)
    return dmul(h, total)


def sx_bessel_integrals(x: D64, which: Int) -> Pair:
    """`which` 0: (int_0^x J_0, int_0^x Y_0); 1: (int_0^x (1 - J_0) / t, int_x^inf Y_0 / t); 2: (int_0^x I_0, int_0^x K_0); 3:
    (int_0^x (I_0 - 1) / t, int_x^inf K_0 / t). For x < 0 the first by its parity, the second NaN."""
    if disnan(x):
        return Pair(D64_NAN, D64_NAN)
    var a = dabs(x)
    var over = which & 1
    var modified = which >= 2
    var first: D64
    var second: D64
    if deq(a, D64_ZERO):
        first = D64_ZERO
        second = D64_ZERO if over == 0 else (D64_INF if modified else D64_NEG_INF)
    elif _sd_is_inf(a):
        first = D64_ONE if which == 0 else D64_INF
        second = _HALF_PI if which == 2 else D64_ZERO
    else:
        var level = dadd(dlog(dmul(D64_HALF, a)), _GAMMA)
        if not modified and dgt(a, _36):
            var tail = _hankel_tail(a, over)
            first = dadd(level, tail[0]) if over == 1 else dsub(D64_ONE, tail[0])
            second = tail[1] if over == 1 else dneg(tail[1])
        else:
            var scaled = dgt(a, _600)
            var sums = _integral_sums(a, not modified, over, _DOWN if scaled else D64_ONE)
            var mixed = dsub(dmul(level, sums[0]), sums[1])
            if over == 0:
                first = dmul(a, sums[0])
                second = dmul(a, mixed)
                second = dneg(second) if modified else dmul(_TWO_OVER_PI, second)
            else:
                first = sums[0] if modified else dneg(sums[0])
                var square = dadd(dmul(D64_HALF, dmul(level, level)), mixed)
                second = dadd(_PI2_24, square) if modified else dsub(_PI_6, dmul(_TWO_OVER_PI, square))
            if modified:
                if dgt(a, _1000):
                    first = D64_INF
                elif scaled:
                    first = px_grown(first, 1)
                if not dlt(a, D64_TWO):
                    var tail = _k_tail(a, over)
                    second = tail if over == 1 else dsub(_HALF_PI, tail)
    if dlt(x, D64_ZERO):
        return Pair(_signed(first, over == 0), D64_NAN)
    return Pair(first, second)


def _struve_sum(x: D64, alternating: Bool, over: Int, first: D64) -> D64:
    """sum_k s_k d_k / (2 k + 2 - over), d_k = `first` x^(2 k) / ((2 k + 1)!!)^2."""
    var size = dd_of(first)
    var total = dd_of(D64_ZERO)
    for k in range(_SERIES_MAX):  # small-loop(the terms of one scalar: some 1.4 x)
        if k > 0:
            size = dd_div(dd_mul_d(dd_mul_d(size, x), x), dd_of(dfrom_int((2 * k + 1) * (2 * k + 1))))
        var term = dd_div(size, dd_of(dfrom_int(2 * k + 2 - over)))
        total = dd_add(total, _dd_signed(term, alternating and (k & 1) != 0))
        if dgt(dfrom_int(2 * k), x) and dle(term[0], dmul(dabs(total[0]), _DD_STOP)):
            break
    return total[0]


def sx_struve_integrals(x: D64, which: Int) -> D64:
    """`which` 0: int_0^x H_0; 1: int_x^inf H_0 / t; 2: int_0^x L_0."""
    if disnan(x):
        return D64_NAN
    var a = dabs(x)
    var below = dlt(x, D64_ZERO)
    var value: D64
    if deq(a, D64_ZERO):
        return _HALF_PI if which == 1 else D64_ZERO
    if _sd_is_inf(a):
        value = D64_ZERO if which == 1 else D64_INF
    elif which == 2:
        if dgt(a, _1000):
            return D64_INF
        var scaled = dgt(a, _600)
        value = dmul(dmul(_TWO_OVER_PI, a), dmul(a, _struve_sum(a, False, 0, _DOWN if scaled else D64_ONE)))
        return px_grown(value, 1) if scaled else value
    elif not dgt(a, _36):
        if which == 0:
            value = dmul(dmul(_TWO_OVER_PI, a), dmul(a, _struve_sum(a, True, 0, D64_ONE)))
        else:
            value = dsub(_HALF_PI, dmul(dmul(_TWO_OVER_PI, a), _struve_sum(a, True, 1, D64_ONE)))
    else:
        # H_0 = Y_0 + (2 / pi) (1 / t - 1 / t^3 + 9 / t^5 - ..), integrated
        var tail = _hankel_tail(a, which)
        var square = dmul(a, a)
        var term = ddiv(D64_HALF, square) if which == 0 else ddiv(D64_ONE, a)
        var total = term
        for k in range(1, 60):  # small-loop(the terms of one scalar: under twenty)
            var odd = dfrom_int((2 * k + 1) * (2 * k + 1)) if which == 0 else dfrom_int((2 * k - 1) * (2 * k - 1))
            var top = dmul(odd, dfrom_int(k if which == 0 else 2 * k - 1))
            var next = dneg(dmul(term, ddiv(ddiv(top, dfrom_int(k + 1 if which == 0 else 2 * k + 1)), square)))
            if dgt(dabs(next), dabs(term)):
                break
            term = next
            total = dadd(total, term)
            if dle(dabs(term), dmul(dabs(total), _TERM_STOP)):
                break
        if which == 0:
            value = dsub(dmul(_TWO_OVER_PI, dadd(dadd(dlog(dmul(D64_TWO, a)), _GAMMA), total)), tail[1])
        else:
            value = dadd(tail[1], dmul(_TWO_OVER_PI, total))
    return dsub(D64_PI, value) if which == 1 and below else value


# ---------------------------------------------------------------- besselpoly


def _power_moment(a: D64, power: D64, v: D64) -> D64:
    """sum_k (-1)^k a^(v + 2 k) / (k! Gamma(v + k + 1) (power + v + 2 k + 1)), 0 < a <= 15."""
    var size = dd_of(D64_ONE)
    var total = dd_of(D64_ZERO)
    var base = dd_add(dd_two_sum(power, v), dd_of(D64_ONE))
    for k in range(200):  # small-loop(the terms of one scalar: under seventy)
        if k > 0:
            size = dd_neg(dd_div(dd_mul_d(dd_mul_d(size, a), a), dd_mul_d(dd_two_sum(v, dfrom_int(k)), dfrom_int(k))))
        var under = dd_add(base, dd_of(dfrom_int(2 * k)))
        if deq(under[0], D64_ZERO):
            return D64_INF
        var term = dd_div(size, under)
        total = dd_add(total, term)
        if dgt(dfrom_int(k), a) and dgt(dadd(v, dfrom_int(k)), D64_ONE) and dle(
                dabs(term[0]), dmul(dabs(total[0]), _DD_STOP)):
            break
    return dmul(dmul(total[0], dpow(a, v)), sx_rgamma(dadd(v, D64_ONE)))


def sx_besselpoly(a_in: D64, power: D64, v_in: D64) -> D64:
    """int_0^1 x^power J_v(2 a x) dx (by its series where the integral at 0 does not exist); at a = 0 1 / (power + 1) for v = 0,
    else 0. For a < 0 (-1)^v times the value at |a| for a whole v, NaN for another."""
    if disnan(a_in) or disnan(power) or disnan(v_in) or _sd_is_inf(a_in) or _sd_is_inf(power) or _sd_is_inf(v_in):
        return D64_NAN
    if deq(a_in, D64_ZERO):
        return ddiv(D64_ONE, dadd(power, D64_ONE)) if deq(v_in, D64_ZERO) else D64_ZERO
    var whole = _sd_is_integer(v_in)
    if dlt(a_in, D64_ZERO) and not whole:
        return D64_NAN
    var v = dabs(v_in) if whole else v_in
    # J_-n = (-1)^n J_n and J_n(-x) = (-1)^n J_n(x)
    var negative = sx_is_odd(v) and (dlt(v_in, D64_ZERO) != dlt(a_in, D64_ZERO))
    var a = dabs(a_in)
    if dle(a, _15):
        return _signed(_power_moment(a, power, v), negative)
    var end = dmul(D64_TWO, a)
    var wanted = ddiv(dsub(end, _30), _THREE)
    if dgt(wanted, _PANELS_MAX):
        return D64_NAN
    var panels = max(1, dceil_int(wanted))
    var half = ddiv(dmul(D64_HALF, dsub(end, _30)), dfrom_int(panels))
    var total = D64_ZERO
    for i in range(panels):  # small-loop(the panels of one scalar: at most 2000)
        var middle = dadd(_30, dmul(half, dfrom_int(2 * i + 1)))
        for k in range(16):  # small-loop(the rule's nodes)
            var node = gl16_node(k >> 1)
            var t = dadd(middle, _signed(dmul(half, node[0]), (k & 1) != 0))
            total = dadd(total, dmul(node[1], dmul(dpow(ddiv(t, end), power), sx_jv(v, t))))
    var inner = dmul(_power_moment(_15, power, v), dpow(ddiv(_15, a), dadd(power, D64_ONE)))
    return _signed(dadd(inner, ddiv(dmul(half, total), end)), negative)
