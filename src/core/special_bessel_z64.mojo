# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BESSEL FUNCTIONS OF A REAL ORDER AND A COMPLEX ARGUMENT over pairs of binary64 words (lane w792, 2026-12-23), one body
each for the host loop and every kernel: J, Y, I, K, the Hankel functions, their scaled forms, derivatives and spherical
forms, and the Airy functions. A positive real argument is core/special_bessel_d64.mojo's.

EVERYTHING IS I AND K IN THE RIGHT HALF PLANE (`_ik_right`), order nu >= 0, each a complex word times exp(a real one):
  |z| >= max(25, nu^2 / 2)   Hankel's asymptotic series (DLMF 10.40.2, 10.40.5, both exponentials of I)
  nu >= 100, S^3 >= 1700 nu^2, S = sqrt(nu^2 + z^2): off the turning points z = +-i nu   Debye's expansions to U_5 (10.41.3,
         10.41.4), of I with both exponentials past a turning point
  else   K at mu = nu less the nearest whole number: Temme's series for |z| < 2, his continued fraction from 2 on, whose terms
         fall as exp(-c sqrt(k |z|)) up to the imaginary axis; from nu = 8000 on (beside a turning point) at mu = nu - 200 nu^(1/3)
         by Debye's expansions; the recurrence upward. I by its power series for |z|^2 <= 4 (nu + 1) or |z| < 2, else from K, the
         fraction of I_nu+1 / I_nu and the Wronskian 1 / z
The other half planes by I_nu(z exp(i pi)) = exp(i pi nu) I_nu(z) and 10.34.2; J_nu(z) = exp(i pi nu / 2) I_nu(-i z) and H1 =
2 / (pi i) exp(-i pi nu / 2) K_nu(-i z) for Im z >= 0, H2 = 2 J - H1, Y = -i (H1 - J); below the axis the conjugates.
THE AIRY FUNCTIONS: Ai and Ai' from K of order 1/3 and 2/3 for |arg z| <= 2 pi / 3 (9.6.2, 9.6.3), the third left of the plane
and Bi by the connection formulas 9.2.11 and 9.2.12; the Maclaurin series for |z| < 1.

THE ACCURACY: about 1e-14 of |value| (of the larger of the two solutions near a zero), growing with the size of the exponent and
of the order. THE CAPS: the fraction of K 5000 steps, that of I 2 10^6; beside a turning point orders to 10^12, NaN past them (SciPy
answers NaN for an order or an argument above some 10^9). A result past float64's range is an infinity in each of its parts that is
not 0. No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_math import D64_PI, drgamma1p, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dge, dgt,
    disnan, dle, dlog, dlt, dmax, dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from core.special_bessel_d64 import (
    sx_iv, sx_jv, sx_kv, sx_yv, _U1A, _U1B, _U1D, _U2A, _U2B, _U2C, _U2D, _U3A, _U3B, _U3C, _U3D, _U3E, _U4A, _U4B, _U4C,
    _U4D, _U4E, _U4F, _U5A, _U5B, _U5C, _U5D, _U5E, _U5F, _U5G,
)
from core.special_bessel_more_d64 import sx_airy, sx_hankel, sx_spherical, BD_I, BD_J, BD_K, BD_Y
from core.special_d64 import sd_gammaln_pub, _sd_is_inf, _sd_is_integer
from core.special_elem_d64 import sx_sincos
from core.special_elem_z64 import ZFour, z_conj, z_grown, z_is_real, z_isinf, z_isnan, z_nan, z_times_i, z_turn
from core.special_gamma_d64 import sx_rgamma
from core.z64_words import (
    Z64, z_add, z_div, z_exp, z_log, z_mul, z_neg, z_of, z_size, z_spread, z_sqrt, z_sub, z_times,
)

comptime Eight = SIMD[DType.uint64, 8]

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _25 = bitcast[DType.uint64](Float64(25.0))
comptime _100 = bitcast[DType.uint64](Float64(100.0))
comptime _300 = bitcast[DType.uint64](Float64(300.0))
comptime _1700 = bitcast[DType.uint64](Float64(1700.0))
#: the start beside a turning point: `_200` nu^(1/3) orders below nu, |S|^2 there is at least 285 nu^(4/3) - 143 nu^(4/3) =
#: (1700 nu^2)^(2/3), from nu = 8000 on, where those orders are half of nu
comptime _200 = bitcast[DType.uint64](Float64(200.0))
comptime _8000 = bitcast[DType.uint64](Float64(8000.0))
comptime _ORDERS_MAX = bitcast[DType.uint64](Float64(1.0e12))
comptime _THIRD = bitcast[DType.uint64](Float64(1.0 / 3.0))
comptime _TWO_THIRDS = bitcast[DType.uint64](Float64(2.0 / 3.0))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _TWO_OVER_PI = bitcast[DType.uint64](Float64(0.6366197723675814))
comptime _INV_PI = bitcast[DType.uint64](Float64(0.3183098861837907))
comptime _SQRT3 = bitcast[DType.uint64](Float64(1.7320508075688772))
comptime _INV_SQRT3 = bitcast[DType.uint64](Float64(0.5773502691896258))
comptime _HALF_SQRT3 = bitcast[DType.uint64](Float64(0.8660254037844386))
#: log(3) / 2, and the starts of `z_y_zero`
comptime _HALF_LOG_3 = bitcast[DType.uint64](Float64(0.5493061443340549))
comptime _0_7 = bitcast[DType.uint64](Float64(0.7))
comptime _0_8 = bitcast[DType.uint64](Float64(0.8))
comptime _0_9 = bitcast[DType.uint64](Float64(0.9))
#: Ai(0) = 3^(-2/3) / Gamma(2/3) and -Ai'(0) = 3^(-1/3) / Gamma(1/3)
comptime _AI0 = bitcast[DType.uint64](Float64(0.3550280538878172))
comptime _AIP0 = bitcast[DType.uint64](Float64(0.2588194037928068))
#: exp(300) and exp(-300), taken out of the recurrence
comptime _LARGE = bitcast[DType.uint64](Float64(1.9424263952412558e130))
comptime _SHRINK = bitcast[DType.uint64](Float64(5.148200222412013e-131))
comptime _SMALL = bitcast[DType.uint64](Float64(1.0e-30))
comptime _TINY = bitcast[DType.uint64](Float64(1.0e-300))
comptime _TERM_STOP = UInt64(0x3C80000000000000)
comptime _FACTOR_STOP = UInt64(0x3CB0000000000000)

#: the functions of `z_bessel`; plus ZB_SCALED the exponentially scaled ones. The first four are core/special_bessel_more_d64.mojo's
#: BD_J .. BD_K
comptime ZB_J = 0
comptime ZB_Y = 1
comptime ZB_I = 2
comptime ZB_K = 3
comptime ZB_H1 = 4
comptime ZB_H2 = 5
comptime ZB_SCALED = 8


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _wave(t: D64) -> Z64:
    """exp(i t)."""
    var w = sx_sincos(t)
    return Z64(w[1], w[0])


# ---------------------------------------------------------------- I and K in the right half plane


def _k_series(mu: D64, z: Z64) -> ZFour:
    """(K_mu(z), K_mu+1(z)), |mu| <= 1/2, 0 < |z| < 2: Temme's series, core/special_bessel_d64.mojo `_temme`'s statements in
    complex words."""
    var parts = drgamma1p(mu)
    var slope = dmul(mu, parts[1])
    var half = z_times(z, D64_HALF)
    var level = z_neg(z_log(half))
    var e = z_times(level, mu)
    var fact = D64_ONE if deq(mu, D64_ZERO) else ddiv(dmul(D64_PI, mu), dsinpi(mu))
    var grow = z_exp(e)
    var fall = z_exp(z_neg(e))
    var even = z_times(z_add(grow, fall), D64_HALF)
    # sinh(e) / e, by its series where the exponentials cancel
    var odd: Z64
    if dlt(z_spread(e), D64_HALF):
        var square = z_mul(e, e)
        var term = z_of(D64_ONE)
        odd = term
        for k in range(1, 9):  # small-loop(the series' eight terms)
            term = z_times(z_mul(term, square), ddiv(D64_ONE, dfrom_int((2 * k) * (2 * k + 1))))
            odd = z_add(odd, term)
    else:
        odd = z_div(z_times(z_sub(grow, fall), D64_HALF), e)
    var f = z_times(z_sub(z_times(z_mul(odd, level), parts[0]), z_times(even, parts[1])), fact)
    var p = z_times(grow, ddiv(D64_HALF, dadd(parts[0], slope)))
    var q = z_times(fall, ddiv(D64_HALF, dsub(parts[0], slope)))
    var square = z_mul(half, half)
    var mu2 = dmul(mu, mu)
    var c = z_of(D64_ONE)
    var low = f
    var high = p
    for i in range(1, 100):  # small-loop(the series' terms of one scalar: under twenty)
        var at = dfrom_int(i)
        f = z_times(z_add(z_add(z_times(f, at), p), q), ddiv(D64_ONE, dsub(dfrom_int(i * i), mu2)))
        c = z_times(z_mul(c, square), ddiv(D64_ONE, at))
        p = z_times(p, ddiv(D64_ONE, dsub(at, mu)))
        q = z_times(q, ddiv(D64_ONE, dadd(at, mu)))
        var term = z_mul(c, f)
        low = z_add(low, term)
        high = z_add(high, z_mul(c, z_sub(p, z_times(f, at))))
        if dle(z_spread(term), dmul(z_spread(low), _TERM_STOP)):
            break
    high = z_div(high, half)
    return ZFour(low[0], low[1], high[0], high[1])


def z_k_fraction(mu: D64, z: Z64) -> ZFour:
    """(K_mu(z), K_mu+1(z)) exp(z), |mu| <= 1/2, |z| >= 2, Re z >= 0: Temme's second continued fraction, the statements of
    core/special_bessel_d64.mojo `_k_fraction` in complex words."""
    var first = dsub(_QUARTER, dmul(mu, mu))
    var b = Z64(dadd(D64_TWO, dmul(D64_TWO, z[0])), dmul(D64_TWO, z[1]))
    var one = z_of(D64_ONE)
    var d = z_div(one, b)
    var h = d
    var step = d
    var before = z_of(D64_ZERO)
    var last = z_of(first)
    var q = last
    var a = dneg(first)
    var sum = z_add(one, z_mul(q, step))
    for i in range(2, 5000):  # small-loop(the fraction's steps of one scalar: two hundred at z = 2 i, fewer elsewhere)
        var at = dfrom_int(i - 1)
        var fresh = z_add(z_times(z_mul(b, last), at), z_times(before, a))
        fresh = z_times(fresh, ddiv(D64_ONE, dfrom_int(i * (i - 1))))
        before = last
        last = fresh
        a = dsub(a, dmul(D64_TWO, at))
        q = z_add(q, fresh)
        b = Z64(dadd(b[0], D64_TWO), b[1])
        d = z_div(one, z_add(z_times(d, a), b))
        step = z_mul(z_sub(z_mul(b, d), one), step)
        h = z_add(h, step)
        var term = z_mul(q, step)
        sum = z_add(sum, term)
        if dle(z_spread(term), dmul(z_spread(sum), _TERM_STOP)):
            break
    var low = z_div(z_sqrt(z_div(z_of(_HALF_PI), z)), sum)
    var rise = z_sub(Z64(dadd(dadd(mu, D64_HALF), z[0]), z[1]), z_times(h, first))
    var high = z_div(z_mul(low, rise), z)
    return ZFour(low[0], low[1], high[0], high[1])


def _i_series(nu: D64, z: Z64) -> SIMD[DType.uint64, 4]:
    """(real, imaginary, e, 0): I_nu(z) = that word times exp(e), by the power series (module note)."""
    var half = z_times(z, D64_HALF)
    var square = z_mul(half, half)
    var term = z_of(D64_ONE)
    var total = term
    for k in range(1, 500):  # small-loop(the series' terms of one scalar: under forty)
        term = z_times(z_mul(term, square), ddiv(D64_ONE, dmul(dfrom_int(k), dadd(nu, dfrom_int(k)))))
        total = z_add(total, term)
        if dle(z_spread(term), dmul(z_spread(total), _TERM_STOP)):
            break
    var level = z_log(half)
    var value = z_mul(total, _wave(dmul(nu, level[1])))
    if dle(nu, _100):
        value = z_times(value, dmul(dpow(z_size(half), nu), sx_rgamma(dadd(nu, D64_ONE))))
        return SIMD[DType.uint64, 4](value[0], value[1], D64_ZERO, D64_ZERO)
    return SIMD[DType.uint64, 4](
        value[0], value[1], dsub(dmul(nu, level[0]), sd_gammaln_pub(dadd(nu, D64_ONE))), D64_ZERO)


def _i_ratio(nu: D64, z: Z64) -> Z64:
    """I_nu+1(z) / I_nu(z) by the modified Lentz scheme; NaN where it has not converged in 2 10^6 steps (it takes some |z| - nu and,
    beside a turning point, some 30 nu^(1/3))."""
    var turn_up = z_div(z_of(D64_TWO), z)
    var h = z_of(_TINY)
    var c = h
    var d = z_of(D64_ZERO)
    for i in range(1, 2000000):  # small-loop(the fraction's steps of one scalar: some |Im z| past the order)
        var b = z_times(turn_up, dadd(nu, dfrom_int(i)))
        d = z_add(b, d)
        if dlt(z_spread(d), _TINY):
            d = z_of(_TINY)
        c = z_add(b, z_div(z_of(D64_ONE), c))
        if dlt(z_spread(c), _TINY):
            c = z_of(_TINY)
        d = z_div(z_of(D64_ONE), d)
        var factor = z_mul(c, d)
        h = z_mul(h, factor)
        if dle(z_spread(Z64(dsub(factor[0], D64_ONE), factor[1])), dmul(D64_TWO, _FACTOR_STOP)):
            return h
    return z_nan()


@always_inline
def _climb(p: Z64, z: Z64, c: D64) -> Z64:
    """p z + c."""
    var r = z_mul(p, z)
    return Z64(dadd(r[0], c), r[1])


def _debye_sums(q: Z64, z: Z64) -> ZFour:
    """(U_2 + U_4, U_1 + U_3 + U_5) of Debye's expansions, q = 1 / S and z = (nu / S)^2 (core/special_bessel_d64.mojo
    `_debye_terms` in complex words)."""
    var q2 = z_mul(q, q)
    var v1 = z_times(_climb(z_of(_U1B), z, _U1A), ddiv(D64_ONE, _U1D))
    var v2 = z_times(_climb(_climb(z_of(_U2C), z, _U2B), z, _U2A), ddiv(D64_ONE, _U2D))
    var v3 = _climb(_climb(z_of(_U3E), z, _U3C), z, _U3B)
    v3 = z_times(_climb(v3, z, _U3A), ddiv(D64_ONE, _U3D))
    var v4 = _climb(_climb(z_of(_U4F), z, _U4E), z, _U4C)
    v4 = z_times(_climb(_climb(v4, z, _U4B), z, _U4A), ddiv(D64_ONE, _U4D))
    var v5 = _climb(_climb(_climb(z_of(_U5G), z, _U5F), z, _U5E), z, _U5C)
    v5 = z_times(_climb(_climb(v5, z, _U5B), z, _U5A), ddiv(D64_ONE, _U5D))
    var even = z_mul(q2, z_add(v2, z_mul(q2, v4)))
    var odd = z_mul(q, z_add(v1, z_mul(q2, z_add(v3, z_mul(q2, v5)))))
    return ZFour(even[0], even[1], odd[0], odd[1])


@always_inline
def _separation(nu: D64, z: Z64) -> Z64:
    """S = sqrt(nu^2 + z^2) of real part >= 0, by the two factors nu +- i z, which lose nothing beside the turning points."""
    return z_mul(z_sqrt(Z64(dsub(nu, z[1]), z[0])), z_sqrt(Z64(dadd(nu, z[1]), dneg(z[0]))))


def _debye(nu: D64, z: Z64, s: Z64) -> Eight:
    """`_ik_right` by Debye's expansions, s = `_separation`, |s|^3 >= 1700 nu^2. Past the turning point along the imaginary axis (J
    of an argument above its order) I holds both exponentials: I_nu(z) = Debye's + exp(+-i pi (nu + 1/2)) K_nu(z) / pi, from K at z
    exp(-+i pi) (10.34.2), where S is -S. The second comes in across the curve |Im P| = pi nu / 2 of the exponent P, on which it is
    below exp(-1100) of the first; before the curve and beside the axis P is far to the left, where I is the small one."""
    var q = z_div(z_of(D64_ONE), s)
    var w = z_times(q, nu)
    var sums = _debye_sums(q, z_mul(w, w))
    # P = S + nu log(z / (nu + S))
    var power = z_add(s, z_times(z_log(z_div(z, Z64(dadd(nu, s[0]), s[1]))), nu))
    var root = z_sqrt(z_times(q, _HALF_PI))
    var even = Z64(dadd(D64_ONE, sums[0]), sums[1])
    var odd = Z64(sums[2], sums[3])
    var forth = _wave(power[1])
    var i_word = z_mul(z_mul(root, z_add(even, odd)), forth)
    var k_word = z_mul(z_mul(root, z_sub(even, odd)), z_conj(forth))
    if dgt(dabs(power[1]), dmul(_HALF_PI, nu)) and dgt(power[0], dneg(D64_ONE)):
        var turn = z_turn(_signed(dadd(nu, D64_HALF), dlt(power[1], D64_ZERO)))
        i_word = z_add(i_word, z_times(z_mul(k_word, turn), dexp(dneg(dmul(D64_TWO, power[0])))))
    i_word = z_times(i_word, _INV_PI)
    return Eight(i_word[0], i_word[1], power[0], k_word[0], k_word[1], dneg(power[0]), D64_ZERO, D64_ZERO)


def _ik_right(nu: D64, z: Z64, want_i: Bool, want_k: Bool) -> Eight:
    """(I's word, its exponent, K's word, its exponent, 0, 0) at a finite z, not 0, of Re z >= 0 (module note); a word that is not
    wanted is 0."""
    var size = z_size(z)
    if dge(size, _25) and dge(dmul(D64_TWO, size), dmul(nu, nu)):
        var four = dmul(_FOUR, dmul(nu, nu))
        var inverse = z_div(z_of(D64_ONE), z)
        var term = z_of(D64_ONE)
        var all = term
        var turning = term
        for k in range(1, 100):  # small-loop(the series' terms of one scalar: under sixty at |z| = 25)
            var j = 2 * k - 1
            var factor = ddiv(dsub(four, dfrom_int(j * j)), dfrom_int(8 * k))
            if dge(dabs(factor), size):  # the smallest term is behind (none of the first ones: nu^2 <= 2 |z|)
                break
            term = z_times(z_mul(term, inverse), factor)
            if dle(z_spread(term), _TERM_STOP):
                break
            all = z_add(all, term)
            turning = z_sub(turning, term) if (k & 1) != 0 else z_add(turning, term)
        var root = z_sqrt(z_times(inverse, _HALF_PI))
        var forth = _wave(z[1])
        var k_word = z_mul(z_mul(all, root), z_conj(forth))
        # exp(z) sum (-1)^k a_k + exp(-z +- i pi (nu + 1/2)) sum a_k, over sqrt(2 pi z)
        var i_word = z_mul(z_mul(turning, root), forth)
        if not z_is_real(z):
            var fall = dexp(dneg(dmul(D64_TWO, z[0])))
            var turn = z_turn(_signed(dadd(nu, D64_HALF), dlt(z[1], D64_ZERO)))
            i_word = z_add(i_word, z_times(z_mul(k_word, turn), fall))
        i_word = z_times(i_word, _INV_PI)
        return Eight(i_word[0], i_word[1], z[0], k_word[0], k_word[1], dneg(z[0]), D64_ZERO, D64_ZERO)
    if dge(nu, _100):
        var s = _separation(nu, z)
        var share = ddiv(z_size(s), nu)
        if dge(dmul(dmul(share, share), z_size(s)), _1700):
            return _debye(nu, z, s)
    var by_series = dlt(size, D64_TWO) or dle(dmul(size, size), dmul(_FOUR, dadd(nu, D64_ONE)))
    var i_part = SIMD[DType.uint64, 4](D64_ZERO)
    if want_i and by_series:
        i_part = _i_series(nu, z)
    if not want_k and (by_series or not want_i):
        return Eight(i_part[0], i_part[1], i_part[2], D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)
    if dlt(size, _SMALL) and dge(nu, D64_HALF):  # Gamma(nu) (2 / z)^nu / 2
        var level = z_log(z_times(z, D64_HALF))
        var word = z_times(_wave(dneg(dmul(nu, level[1]))), D64_HALF)
        return Eight(i_part[0], i_part[1], i_part[2], word[0], word[1],
                     dsub(sd_gammaln_pub(nu), dmul(nu, level[0])), D64_ZERO, D64_ZERO)
    if dgt(nu, _ORDERS_MAX):
        return Eight(D64_NAN)
    var beside = dge(nu, _8000)  # beside a turning point: from the orders below where Debye's expansions hold
    var steps = dto_int(dmul(_200, dpow(nu, _THIRD))) if beside else dto_int(dadd(nu, D64_HALF))
    var mu = dsub(nu, dfrom_int(steps))
    var low: Z64
    var high: Z64
    var taken = D64_ZERO
    if beside:
        var next_order = dadd(mu, D64_ONE)
        var one = _debye(mu, z, _separation(mu, z))
        var two = _debye(next_order, z, _separation(next_order, z))
        low = Z64(one[3], one[4])
        high = z_times(Z64(two[3], two[4]), dexp(dsub(two[5], one[5])))
        taken = one[5]
    else:
        var pair: ZFour
        if dlt(size, D64_TWO):
            pair = _k_series(mu, z)
        else:
            pair = z_k_fraction(mu, z)
            taken = dneg(z[0])
        low = Z64(pair[0], pair[1])
        high = Z64(pair[2], pair[3])
    var turn_up = z_div(z_of(D64_TWO), z)
    for i in range(1, steps + 1):  # small-loop(the orders between the starting one and nu)
        var next = z_add(z_mul(z_times(turn_up, dadd(mu, dfrom_int(i))), high), low)
        low = high
        high = next
        if dgt(z_spread(high), _LARGE):
            low = z_times(low, _SHRINK)
            high = z_times(high, _SHRINK)
            taken = dadd(taken, _300)
    var back = z_of(D64_ONE) if beside or dlt(size, D64_TWO) else _wave(dneg(z[1]))
    if want_i and not by_series:
        # I_nu (K_nu+1 + (I_nu+1 / I_nu) K_nu) = 1 / z, the words of K without their exp(-i Im z)
        var under = z_mul(z_mul(z, z_add(high, z_mul(_i_ratio(nu, z), low))), back)
        var word = z_div(z_of(D64_ONE), under)
        i_part = SIMD[DType.uint64, 4](word[0], word[1], dneg(taken), D64_ZERO)
    low = z_mul(low, back)
    return Eight(i_part[0], i_part[1], i_part[2], low[0], low[1], taken, D64_ZERO, D64_ZERO)


# ---------------------------------------------------------------- the functions


@always_inline
def _part(z: Z64, e: D64, scale: Z64) -> Z64:
    """z exp(e) exp(`scale`)."""
    var word = z if deq(scale[1], D64_ZERO) else z_mul(z, _wave(scale[1]))
    return z_grown(word, dadd(e, scale[0]))


@always_inline
def _joined(both: Eight, of_i: Z64, of_k: Z64, with_i: Bool, with_k: Bool, scale: Z64) -> Z64:
    """`of_i` I + `of_k` K, times exp(`scale`): each word turned before its exponential is put on, so that past float64's range each
    part is an infinity and no difference of two."""
    var total = z_of(D64_ZERO)
    if with_i:
        total = _part(z_mul(Z64(both[0], both[1]), of_i), both[2], scale)
    if with_k:
        total = z_add(total, _part(z_mul(Z64(both[3], both[4]), of_k), both[5], scale))
    return total


def _ik_upper(nu: D64, z: Z64, negative: Bool, second: Bool, scale: Z64) -> Z64:
    """I_nu(z), I_-nu(z) (`negative`) or K_nu(z) (`second`) at Im z >= 0, times exp(`scale`)."""
    var left = (z[0] >> UInt64(63)) != UInt64(0)  # (-0 too: -z then has the real part +0)
    var at = z_neg(z) if left else z
    var sine = dsinpi(nu) if negative and not second else D64_ZERO
    var with_i = not second or left
    var with_k = second or not deq(sine, D64_ZERO)
    var both = _ik_right(nu, at, with_i, with_k)
    var turn = z_turn(dneg(nu)) if left else z_of(D64_ONE)
    if second:  # z = at exp(i pi): K = exp(-i pi nu) K - i pi I
        return _joined(both, Z64(D64_ZERO, dneg(D64_PI)), turn, with_i, True, scale)
    # I_nu(z) = exp(i pi nu) I, and I_-nu(z) = exp(-i pi nu) (I + 2 / pi sin(pi nu) K)
    var of_i = turn if negative else z_conj(turn)
    return _joined(both, of_i, z_times(turn, dmul(_TWO_OVER_PI, sine)), True, with_k, scale)


def _jyh_upper(kind: Int, nu: D64, z: Z64, negative: Bool, scaled: Bool) -> Z64:
    """J, Y, H1 or H2 of the order nu, or -nu (`negative`), at Im z >= 0."""
    var at = Z64(z[1], dneg(z[0]))  # -i z
    var scale = z_of(D64_ZERO)
    if scaled:
        scale = z_of(dneg(z[1]))
        if kind == ZB_H1:
            scale = at
        elif kind == ZB_H2:
            scale = z_neg(at)
    var sine = dsinpi(nu) if negative else D64_ZERO
    var with_i = kind != ZB_H1
    var with_k = kind != ZB_J or not deq(sine, D64_ZERO)
    var both = _ik_right(nu, at, with_i, with_k)
    var half = z_turn(dmul(D64_HALF, nu))
    # J_nu = `of_i` I, H1_nu = `of_k` K, `of_k` = 2 / (pi i) exp(-i pi nu / 2)
    var of_i = half
    var of_k = Z64(dneg(dmul(_TWO_OVER_PI, half[1])), dneg(dmul(_TWO_OVER_PI, half[0])))
    if kind == ZB_H1:
        if negative:  # H1_-nu = exp(i pi nu) H1_nu
            of_k = z_mul(of_k, z_turn(nu))
        return _joined(both, of_i, of_k, False, True, scale)
    # of the order -nu each of the others takes J_nu times exp(-i pi nu): J_-nu = that + i sin(pi nu) H1_nu, H2_-nu = exp(-i pi nu) H2_nu
    # and Y_-nu = i times that - i cos(pi nu) H1_nu
    var turn = z_turn(dneg(nu)) if negative else z_of(D64_ONE)
    of_i = z_mul(of_i, turn)
    if kind == ZB_H2:  # 2 J - H1
        return _joined(both, z_times(of_i, D64_TWO), z_neg(z_mul(of_k, turn)), True, True, scale)
    of_k = z_times_i(of_k)
    if kind == ZB_J:
        return _joined(both, of_i, z_times(of_k, sine), True, with_k, scale)
    return _joined(both, z_times_i(of_i), z_times(of_k, dneg(turn[0])), True, True, scale)


def z_bessel(which: Int, v: D64, z: Z64) -> Z64:
    """Function `which` (ZB_*, plus ZB_SCALED: J, Y times exp(-|Im z|), I times exp(-|Re z|), K times exp(z), H1 times exp(-i z), H2
    times exp(i z)) of the real order v at z. The negative axis is the upper side of the cut whatever the zero's sign, as in SciPy's
    AMOS, which asks whether Im z < 0. NaN for an infinite order, an infinite z off the real axis and NaN."""
    if disnan(v) or _sd_is_inf(v) or z_isnan(z):
        return z_nan()
    var scaled = which >= ZB_SCALED
    var kind = which - ZB_SCALED if scaled else which
    var flag = D64_ONE if scaled else D64_ZERO
    if z_is_real(z) and not dlt(z[0], D64_ZERO):
        if kind == ZB_J:
            return Z64(sx_jv(v, z[0]), D64_ZERO)
        if kind == ZB_Y:
            return Z64(sx_yv(v, z[0]), D64_ZERO)
        if kind == ZB_I:
            return Z64(sx_iv(v, z[0], flag), D64_ZERO)
        if kind == ZB_K:
            return Z64(sx_kv(v, z[0], flag), D64_ZERO)
        return sx_hankel(v, z[0], kind == ZB_H2, scaled)
    if z_isinf(z):
        return z_nan()
    var below = dlt(z[1], D64_ZERO)
    var at = Z64(z[0], dabs(z[1]))
    var negative = dlt(v, D64_ZERO)
    var nu = dabs(v)
    var value: Z64
    if kind == ZB_I or kind == ZB_K:
        var scale = z_of(D64_ZERO)
        if scaled:
            scale = z_of(dneg(dabs(at[0]))) if kind == ZB_I else at
        value = _ik_upper(nu, at, negative, kind == ZB_K, scale)
    else:
        var own = kind
        if below and kind >= ZB_H1:  # H1(conj z) = conj H2(z)
            own = ZB_H1 + ZB_H2 - kind
        value = _jyh_upper(own, nu, at, negative, scaled)
    return z_conj(value) if below else value


def z_bessel_diff(kind: Int, v: D64, z: Z64, order: D64) -> Z64:
    """The derivative of whole order `order` in [0, 100] of J, Y, I, K, H1 or H2 of order v (core/special_bessel_more_d64.mojo
    `sx_diff`'s sum)."""
    var n = dto_int(order)
    var modified = kind == ZB_I or kind == ZB_K
    var weight = D64_ONE
    var scale = D64_ONE
    var total = z_bessel(kind, dsub(v, order), z)
    for k in range(1, n + 1):  # small-loop(the derivative's order: at most 100)
        weight = ddiv(dmul(weight, dfrom_int(n - k + 1)), dfrom_int(k))
        if not modified:
            weight = dneg(weight)
        total = z_add(total, z_times(z_bessel(kind, dadd(dsub(v, order), dfrom_int(2 * k)), z), weight))
        scale = dmul(scale, D64_HALF)
    return z_times(total, _signed(scale, kind == ZB_K and (n & 1) != 0))


def z_y_zero(which: Int, i: Int) -> ZFour:
    """(zero number i from 0, value there) off the real axis, above it, by the distance from 0: `which` 0, a zero of Y_0 and Y_0'
    there; 1, of Y_1 and Y_1' there; 2, of Y_1' and Y_1 there. Beside the negative axis's upper side Y_n is 2 i J_n + Y_n up to
    a sign, whose zeros are about log(3) / 2 above those of J_n (of J_1'): Newton from there, and from beside them for the
    first ones."""
    var turn = dfrom_int(4 * i + 3)
    if which == 1:
        turn = dfrom_int(4 * i + 1)
    elif which == 2:
        turn = dfrom_int(4 * i - 1)
    var z = Z64(dneg(dmul(dmul(turn, _QUARTER), D64_PI)), _HALF_LOG_3)
    if which == 1 and i == 0:
        z = Z64(dneg(D64_HALF), _0_8)
    elif which == 2 and i <= 1:
        z = Z64(D64_HALF, _0_9) if i == 0 else Z64(dneg(D64_TWO), _0_7)
    var value = z_of(D64_ZERO)
    for _ in range(40):  # small-loop(Newton's steps of one scalar: some five)
        var y0 = z_bessel(ZB_Y, D64_ZERO, z)
        var y1 = z_bessel(ZB_Y, D64_ONE, z)
        var here = y0
        var slope = z_neg(y1)
        value = slope
        if which >= 1:
            here = y1
            slope = z_sub(y0, z_div(y1, z))
            value = slope
        if which == 2:  # Y_1'' = -Y_1' / z - (1 - 1 / z^2) Y_1
            here = slope
            value = y1
            var rest = z_sub(z_of(D64_ONE), z_div(z_of(D64_ONE), z_mul(z, z)))
            slope = z_neg(z_add(z_div(here, z), z_mul(rest, y1)))
        var step = z_div(here, slope)
        if dle(z_spread(step), dmul(z_spread(z), _FACTOR_STOP)):
            break
        z = z_sub(z, step)
    return ZFour(z[0], z[1], value[0], value[1])


# ---------------------------------------------------------------- spherical Bessel functions


@always_inline
def _spherical(kind: Int, n: D64, z: Z64) -> Z64:
    return z_div(z_times(z_bessel(kind, dadd(n, D64_HALF), z), dsqrt(_HALF_PI)), z_sqrt(z))


def z_spherical(kind: Int, n: D64, z_in: Z64, derivative: D64) -> Z64:
    """j_n, y_n, i_n or k_n (`kind` ZB_J .. ZB_K) of a whole n >= 0 (NaN for another), or its derivative (DLMF 10.51.2)."""
    if not _sd_is_integer(n) or dlt(n, D64_ZERO) or z_isnan(z_in):
        return z_nan()
    var z = Z64(z_in[0], D64_ZERO) if z_is_real(z_in) else z_in  # (one side for the root and for `z_bessel`: none has a cut)
    if z_is_real(z) and not dlt(z[0], D64_ZERO):
        var x = z[0]
        if kind == ZB_J:
            return Z64(sx_spherical[BD_J](n, x, derivative), D64_ZERO)
        if kind == ZB_Y:
            return Z64(sx_spherical[BD_Y](n, x, derivative), D64_ZERO)
        if kind == ZB_I:
            return Z64(sx_spherical[BD_I](n, x, derivative), D64_ZERO)
        return Z64(sx_spherical[BD_K](n, x, derivative), D64_ZERO)
    if deq(derivative, D64_ZERO):
        return _spherical(kind, n, z)
    if deq(n, D64_ZERO):
        var next = _spherical(kind, D64_ONE, z)
        return next if kind == ZB_I else z_neg(next)
    var below = _spherical(kind, dsub(n, D64_ONE), z)
    if kind == ZB_K:
        below = z_neg(below)
    return z_sub(below, z_mul(z_div(z_of(dadd(n, D64_ONE)), z), _spherical(kind, n, z)))


# ---------------------------------------------------------------- the Airy functions


@always_inline
def _zeta(z: Z64) -> Z64:
    """2/3 z^(3/2)."""
    return z_times(z_mul(z, z_sqrt(z)), _TWO_THIRDS)


def _airy_base(z: Z64) -> Eight:
    """(Ai, Ai', e, ..) for |arg z| <= 2 pi / 3, z not 0: each word times exp(e)."""
    var zeta = _zeta(z)
    # the side is z's: at |arg z| = 2 pi / 3 zeta is on the negative axis, and the rounding of its imaginary part names neither
    var below = dlt(z[1], D64_ZERO)
    var at = Z64(zeta[0], dmax(D64_ZERO, _signed(zeta[1], below)))
    var scale = z_of(zeta[0])
    var one = _ik_upper(_THIRD, at, False, True, scale)
    var two = _ik_upper(_TWO_THIRDS, at, False, True, scale)
    if below:
        one = z_conj(one)
        two = z_conj(two)
    var ai = z_times(z_mul(z_sqrt(z), one), dmul(_INV_PI, _INV_SQRT3))
    var aip = z_times(z_mul(z, two), dneg(dmul(_INV_PI, _INV_SQRT3)))
    return Eight(ai[0], ai[1], aip[0], aip[1], dneg(zeta[0]), D64_ZERO, D64_ZERO, D64_ZERO)


def _airy_series(z: Z64) -> Eight:
    """(Ai, Ai', Bi, Bi') for |z| < 1 (core/special_bessel_more_d64.mojo `sx_airy`'s series)."""
    var square = z_mul(z, z)
    var cube = z_mul(square, z)
    var f = z_of(D64_ONE)
    var g = z
    var fp = z_of(D64_ZERO)
    var gp = z_of(D64_ONE)
    var tf = f
    var tg = z
    for k in range(1, 15):  # small-loop(the series' terms of one scalar: under ten)
        var top = 3 * k
        fp = z_add(fp, z_times(z_mul(tf, square), ddiv(D64_ONE, dfrom_int(top - 1))))
        var dg = z_times(z_mul(tg, square), ddiv(D64_ONE, dfrom_int(top)))
        gp = z_add(gp, dg)
        tf = z_times(z_mul(tf, cube), ddiv(D64_ONE, dfrom_int((top - 1) * top)))
        tg = z_times(z_mul(tg, cube), ddiv(D64_ONE, dfrom_int(top * (top + 1))))
        f = z_add(f, tf)
        g = z_add(g, tg)
        if dle(z_spread(dg), _TERM_STOP):
            break
    f = z_times(f, _AI0)
    g = z_times(g, _AIP0)
    fp = z_times(fp, _AI0)
    gp = z_times(gp, _AIP0)
    var ai = z_sub(f, g)
    var aip = z_sub(fp, gp)
    var bi = z_times(z_add(f, g), _SQRT3)
    var bip = z_times(z_add(fp, gp), _SQRT3)
    return Eight(ai[0], ai[1], aip[0], aip[1], bi[0], bi[1], bip[0], bip[1])


def z_airy(z_in: Z64, scaled: Bool) -> Eight:
    """(Ai, Ai', Bi, Bi') as eight words; `scaled`: Ai and Ai' times exp(zeta), Bi and Bi' times exp(-|Re zeta|), zeta = 2/3
    z^(3/2)."""
    if z_isnan(z_in) or (z_isinf(z_in) and not z_is_real(z_in)):
        return Eight(D64_NAN)
    if z_is_real(z_in) and (not scaled or not dlt(z_in[0], D64_ZERO)):
        var r = sx_airy(z_in[0], D64_ONE if scaled else D64_ZERO)
        return Eight(r[0], D64_ZERO, r[1], D64_ZERO, r[2], D64_ZERO, r[3], D64_ZERO)
    if z_isinf(z_in):
        return Eight(D64_NAN)
    var below = dlt(z_in[1], D64_ZERO)
    var z = Z64(z_in[0], dabs(z_in[1]))
    var ai_scale = z_of(D64_ZERO)
    var bi_scale = z_of(D64_ZERO)
    if scaled:
        ai_scale = _zeta(z)
        bi_scale = z_of(dneg(dabs(ai_scale[0])))
    var ai: Z64
    var aip: Z64
    var bi: Z64
    var bip: Z64
    if dlt(z_size(z), D64_ONE):
        var s = _airy_series(z)
        ai = _part(Z64(s[0], s[1]), D64_ZERO, ai_scale)
        aip = _part(Z64(s[2], s[3]), D64_ZERO, ai_scale)
        bi = _part(Z64(s[4], s[5]), D64_ZERO, bi_scale)
        bip = _part(Z64(s[6], s[7]), D64_ZERO, bi_scale)
    else:
        # exp(i pi / 3) Ai(z exp(-2 i pi / 3)) and exp(-i pi / 3) Ai'(..): what Ai +- i Bi is twice of
        var up = Z64(D64_HALF, _HALF_SQRT3)
        var down = z_conj(up)
        var minus = _airy_base(z_neg(z_mul(z, up)))
        var one = z_mul(Z64(minus[0], minus[1]), up)
        var onep = z_mul(Z64(minus[2], minus[3]), down)
        var far = dlt(z[0], D64_ZERO) and dlt(z[1], dneg(dmul(_SQRT3, z[0])))  # arg z > 2 pi / 3
        if far:
            var plus = _airy_base(z_neg(z_mul(z, down)))
            var two = z_mul(Z64(plus[0], plus[1]), down)
            var twop = z_mul(Z64(plus[2], plus[3]), up)
            ai = z_add(_part(one, minus[4], ai_scale), _part(two, plus[4], ai_scale))
            aip = z_add(_part(onep, minus[4], ai_scale), _part(twop, plus[4], ai_scale))
            bi = z_times_i(z_sub(_part(two, plus[4], bi_scale), _part(one, minus[4], bi_scale)))
            bip = z_times_i(z_sub(_part(twop, plus[4], bi_scale), _part(onep, minus[4], bi_scale)))
        else:
            var own = _airy_base(z)
            var a = Z64(own[0], own[1])
            var ap = Z64(own[2], own[3])
            ai = _part(a, own[4], ai_scale)
            aip = _part(ap, own[4], ai_scale)
            bi = z_times_i(z_sub(_part(a, own[4], bi_scale), z_times(_part(one, minus[4], bi_scale), D64_TWO)))
            bip = z_times_i(z_sub(_part(ap, own[4], bi_scale), z_times(_part(onep, minus[4], bi_scale), D64_TWO)))
    if below:
        ai = z_conj(ai)
        aip = z_conj(aip)
        bi = z_conj(bi)
        bip = z_conj(bip)
    return Eight(ai[0], ai[1], aip[0], aip[1], bi[0], bi[1], bip[0], bip[1])
