# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BESSEL FUNCTIONS OF A REAL ORDER, J, Y, I AND K, over binary64 words (lane w744, 2026-12-23), one body each for the
host loop and every kernel. The integer orders (j0, y1, i1e, kn ...) are these functions with the order given.

core/special_bessel.mojo is K in FLOAT32: the general Matern covariance runs in float32 on every device, where a binary64
operation is software on the Apple GPU. This file is what float64 calls need, and I and J, Y with them (I of a negative
order needs K). The two K are the same method with the precision's constants (as the two zeta bodies of
core/special_d64.mojo and core/special_scalar.mojo are).

THE METHOD (N. M. Temme, J. Comput. Phys. 19 (1975) 324 and 21 (1976) 343; J. Steed's fraction, A. R. Barnett et al.,
Comput. Phys. Commun. 8 (1974) 377), order nu >= 0 and x > 0, mu = nu less the nearest whole number (|mu| <= 1/2 for
x < 2):
  the logarithmic derivative at nu by Lentz's continued fraction (J'/J or I'/I); the recurrence carries it down to mu,
    the stable direction for J and I, with an exact power taken out before it overflows;
  at mu, below x = 2 Temme's series of Y and K, from 2 on Steed's fraction p + i q of J, Y and Temme's of K;
  the Wronskian then fixes the size of J or I; Y and K go up to nu, the stable direction for them.
  From x >= max(25, nu^2 / 2) on Hankel's asymptotic series, whose terms fall from the first and reach exp(-2 x).
I and K are carried scaled, I exp(-x) and K exp(x), so neither leaves float64's range; the callers put the factor back.

WHERE THERE IS NO ANSWER. An order above 100000 in magnitude, and one above 632 with an argument between 200000 and
nu^2 / 2 (the fraction would need more steps than _FRACTION_STEPS), give NaN; J and Y from 2^52 on give NaN too, where
float64 no longer resolves the angle (SciPy's AMOS answers NaN there as well).

Loops are over the terms or the orders of one scalar and bounded. No state, no allocation, no launch.
"""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    dpow, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dmax, dfrom_int, dto_int,
)
from core.d64_math import D64_PI, drgamma1p, dsinpi, dcospi, dsinh, dcosh
from core.special_d64 import _sd_is_integer, _sd_is_inf
from core.special_elem_d64 import sx_sincos
from core.special_gamma_d64 import sx_gamma, sx_rgamma, sx_is_odd

comptime _EULER = bitcast[DType.uint64](Float64(0.5772156649015329))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _25 = bitcast[DType.uint64](Float64(25.0))
comptime _TWO_OVER_PI = bitcast[DType.uint64](Float64(0.6366197723675814))
comptime _TINY = bitcast[DType.uint64](Float64(1.0e-300))
#: below it the leading term of each series is the function to the last place
comptime _SMALL_X = bitcast[DType.uint64](Float64(1.0e-100))
comptime _LARGE = bitcast[DType.uint64](Float64(1.0e150))
comptime _SHRINK = bitcast[DType.uint64](Float64(1.0e-150))
comptime _PIVOT = bitcast[DType.uint64](Float64(1.0e-30))
comptime _ORDER_MAX = bitcast[DType.uint64](Float64(100000.0))
comptime _FRACTION_STEPS = 200000
#: 2^-52, the last factor of a continued fraction; 2^-55, a term that adds nothing
comptime _FACTOR_STOP = UInt64(0x3CB0000000000000)
comptime _TERM_STOP = UInt64(0x3C80000000000000)
#: the coefficients 1 / 3!, 1 / 5!, ... of sinh(e) / e
comptime _SH1 = bitcast[DType.uint64](Float64(1.6666666666666666e-01))
comptime _SH2 = bitcast[DType.uint64](Float64(8.3333333333333332e-03))
comptime _SH3 = bitcast[DType.uint64](Float64(1.9841269841269841e-04))
comptime _SH4 = bitcast[DType.uint64](Float64(2.7557319223985893e-06))
comptime _SH5 = bitcast[DType.uint64](Float64(2.5052108385441720e-08))
comptime _SH6 = bitcast[DType.uint64](Float64(1.6059043836821613e-10))


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _add_product(total: D64, a: D64, b: D64) -> D64:
    """total + a b, and total where a is 0 (a sine of a whole number of half turns before an infinite Y or K)."""
    return total if deq(a, D64_ZERO) else dadd(total, dmul(a, b))


@always_inline
def _away_from_zero(x: D64) -> D64:
    return _TINY if dlt(dabs(x), _TINY) else x


def _sinhc(e: D64) -> D64:
    """sinh(e) / e, by its series where the two exponentials of sinh would cancel."""
    if dlt(dabs(e), D64_HALF):
        var z = dmul(e, e)
        var r = dadd(dmul(_SH6, z), _SH5)
        r = dadd(dmul(r, z), _SH4)
        r = dadd(dmul(r, z), _SH3)
        r = dadd(dmul(r, z), _SH2)
        r = dadd(dmul(r, z), _SH1)
        return dadd(dmul(r, z), D64_ONE)
    return ddiv(dsinh(e), e)


def _hankel(nu: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """The sums over a_k = prod_j (4 nu^2 - (2 j - 1)^2) / (k! (8 x)^k): (a_0 - a_2 + a_4 - .., a_1 - a_3 + a_5 - ..,
    the sum of all, the sum with alternating signs), to the smallest term. A half-integer order ends by itself."""
    var four = dmul(_FOUR, dmul(nu, nu))
    var eight = dmul(dfrom_int(8), x)
    var term = D64_ONE
    var p = D64_ONE
    var q = D64_ZERO
    var plus = D64_ONE
    var alternating = D64_ONE
    for k in range(1, 100):  # small-loop(the series' terms of one scalar: under sixty at x = 25)
        var j = 2 * k - 1
        var next = ddiv(dmul(term, dsub(four, dfrom_int(j * j))), dmul(eight, dfrom_int(k)))
        if dle(dabs(next), _TERM_STOP) or dgt(dabs(next), dabs(term)):
            break
        term = next
        plus = dadd(plus, term)
        alternating = dsub(alternating, term) if (k & 1) != 0 else dadd(alternating, term)
        var turn = k & 3
        if turn == 1:
            q = dadd(q, term)
        elif turn == 2:
            p = dsub(p, term)
        elif turn == 3:
            q = dsub(q, term)
        else:
            p = dadd(p, term)
    return SIMD[DType.uint64, 4](p, q, plus, alternating)


@always_inline
def _is_far(nu: D64, x: D64) -> Bool:
    """Hankel's series applies: x >= max(25, nu^2 / 2)."""
    return dge(x, _25) and dge(dmul(D64_TWO, x), dmul(nu, nu))


def _log_derivative[OSCILLATING: Bool](nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(h, sign) with h = J'/J (OSCILLATING) or I'/I at nu, by the modified Lentz scheme; the sign of J's fraction's
    denominator (1 or -1). NaN where it has not converged in _FRACTION_STEPS steps."""
    var step = ddiv(D64_TWO, x)
    var b = dmul(step, nu)
    var h = dmax(ddiv(nu, x), _TINY)
    var c = h
    var d = D64_ZERO
    var sign = D64_ONE
    for _ in range(_FRACTION_STEPS):  # small-loop(the fraction's steps of one scalar: about x of them past the order)
        b = dadd(b, step)
        comptime if OSCILLATING:
            d = _away_from_zero(dsub(b, d))
            c = _away_from_zero(dsub(b, ddiv(D64_ONE, c)))
        else:
            d = dadd(b, d)
            c = dadd(b, ddiv(D64_ONE, c))
        d = ddiv(D64_ONE, d)
        var factor = dmul(c, d)
        h = dmul(h, factor)
        if dlt(d, D64_ZERO):
            sign = dneg(sign)
        if dle(dabs(dsub(factor, D64_ONE)), _FACTOR_STOP):
            return SIMD[DType.uint64, 2](h, sign)
    return SIMD[DType.uint64, 2](D64_NAN, sign)


def _down[OSCILLATING: Bool](nu: D64, x: D64, steps: Int, h: D64, first: D64) -> SIMD[DType.uint64, 4]:
    """J or I, up to a factor, carried from nu down to nu - steps: (the value there, its derivative there, the value at
    nu, 0), from the value `first` and the derivative h first at nu."""
    var inverse = ddiv(D64_ONE, x)
    var value = first
    var slope = dmul(h, first)
    var top = first
    var fact = dmul(nu, inverse)
    for _ in range(steps):  # small-loop(the orders between nu and the starting one)
        var below = dadd(dmul(fact, value), slope)
        fact = dsub(fact, inverse)
        comptime if OSCILLATING:
            slope = dsub(dmul(fact, below), value)
        else:
            slope = dadd(dmul(fact, below), value)
        value = below
        if dgt(dabs(value), _LARGE):
            value = dmul(value, _SHRINK)
            slope = dmul(slope, _SHRINK)
            top = dmul(top, _SHRINK)
    return SIMD[DType.uint64, 4](value, slope, top, D64_ZERO)


def _temme[OSCILLATING: Bool](mu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """Temme's series at |mu| <= 1/2, 0 < x < 2: (Y_mu, Y_{mu+1}) or (K_mu, K_{mu+1})."""
    var parts = drgamma1p(mu)
    var slope = dmul(mu, parts[1])
    var plus = dadd(parts[0], slope)  # 1 / Gamma(1 + mu)
    var minus = dsub(parts[0], slope)  # 1 / Gamma(1 - mu)
    var half = dmul(D64_HALF, x)
    var level = dneg(dlog(half))
    var e = dmul(mu, level)
    var fact = D64_ONE if deq(mu, D64_ZERO) else ddiv(dmul(D64_PI, mu), dsinpi(mu))
    # Gamma(1+mu) Gamma(1-mu) (cosh(e) G1 + sinh(e)/e log(2/x) G2), G1 = -odd, G2 = even
    var f = dmul(fact, dsub(dmul(dmul(parts[0], _sinhc(e)), level), dmul(parts[1], dcosh(e))))
    var grow = dexp(e)
    var p = ddiv(grow, plus)
    var q = ddiv(D64_ONE, dmul(grow, minus))
    var pull = D64_ZERO
    var square = dmul(half, half)
    comptime if OSCILLATING:
        f = dmul(_TWO_OVER_PI, f)
        p = ddiv(p, D64_PI)
        q = ddiv(q, D64_PI)
        square = dneg(square)
        if not deq(mu, D64_ZERO):
            var s = dsinpi(dmul(D64_HALF, mu))
            pull = ddiv(dmul(dmul(D64_TWO, s), s), mu)
    else:
        p = dmul(D64_HALF, p)
        q = dmul(D64_HALF, q)
    var mu2 = dmul(mu, mu)
    var c = D64_ONE
    var low = f
    comptime if OSCILLATING:
        low = dadd(f, dmul(pull, q))
    var high = p
    for i in range(1, 100):  # small-loop(the series' terms of one scalar: under twenty)
        var at = dfrom_int(i)
        f = ddiv(dadd(dadd(dmul(at, f), p), q), dsub(dfrom_int(i * i), mu2))
        c = dmul(c, ddiv(square, at))
        p = ddiv(p, dsub(at, mu))
        q = ddiv(q, dadd(at, mu))
        var share = f
        comptime if OSCILLATING:
            share = dadd(f, dmul(pull, q))
        var term = dmul(c, share)
        low = dadd(low, term)
        high = dadd(high, dmul(c, dsub(p, dmul(at, share))))
        if dle(dabs(term), dmul(dadd(D64_ONE, dabs(low)), _TERM_STOP)):
            break
    high = dmul(high, ddiv(D64_TWO, x))
    comptime if OSCILLATING:
        return SIMD[DType.uint64, 2](dneg(low), dneg(high))
    else:
        return SIMD[DType.uint64, 2](low, high)


def _steed(mu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """Steed's fraction p + i q = (J' + i Y') / (J + i Y) at mu, x >= 2."""
    var a = dsub(_QUARTER, dmul(mu, mu))
    var inverse = ddiv(D64_ONE, x)
    var p = dneg(dmul(D64_HALF, inverse))
    var q = D64_ONE
    var br = dmul(D64_TWO, x)
    var bi = D64_TWO
    var fact = ddiv(dmul(a, inverse), dadd(dmul(p, p), dmul(q, q)))
    var cr = dadd(br, dmul(q, fact))
    var ci = dadd(bi, dmul(p, fact))
    var size = dadd(dmul(br, br), dmul(bi, bi))
    var dr = ddiv(br, size)
    var di = dneg(ddiv(bi, size))
    var lr = dsub(dmul(cr, dr), dmul(ci, di))
    var li = dadd(dmul(cr, di), dmul(ci, dr))
    var next = dsub(dmul(p, lr), dmul(q, li))
    q = dadd(dmul(p, li), dmul(q, lr))
    p = next
    for i in range(2, 10000):  # small-loop(the fraction's steps of one scalar: some hundred at x = 2)
        a = dadd(a, dfrom_int(2 * (i - 1)))
        bi = dadd(bi, D64_TWO)
        dr = dadd(dmul(a, dr), br)
        di = dadd(dmul(a, di), bi)
        fact = ddiv(a, dadd(dmul(cr, cr), dmul(ci, ci)))
        cr = dadd(br, dmul(cr, fact))
        ci = dsub(bi, dmul(ci, fact))
        size = dadd(dmul(dr, dr), dmul(di, di))
        dr = ddiv(dr, size)
        di = dneg(ddiv(di, size))
        lr = dsub(dmul(cr, dr), dmul(ci, di))
        li = dadd(dmul(cr, di), dmul(ci, dr))
        next = dsub(dmul(p, lr), dmul(q, li))
        q = dadd(dmul(p, li), dmul(q, lr))
        p = next
        if dle(dadd(dabs(dsub(lr, D64_ONE)), dabs(li)), dmul(D64_TWO, _FACTOR_STOP)):
            break
    return SIMD[DType.uint64, 2](p, q)


def _k_fraction(mu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(K_mu, K_{mu+1}) exp(x) at x >= 2, |mu| <= 1/2: Temme's evaluation of the second continued fraction, the statements
    of core/special_bessel.mojo `_fraction` (whose sum has positive terms only) in binary64."""
    var first = dsub(_QUARTER, dmul(mu, mu))
    var b = dadd(D64_TWO, dmul(D64_TWO, x))
    var d = ddiv(D64_ONE, b)
    var h = d
    var step = d
    var before = D64_ZERO
    var last = first
    var q = first
    var a = dneg(first)
    var rest = dmul(q, step)
    for i in range(2, 5000):  # small-loop(the fraction's steps of one scalar: some eighty at x = 2)
        var at = dfrom_int(i - 1)
        var fresh = dadd(dmul(dmul(at, b), last), dmul(a, before))
        fresh = ddiv(fresh, dfrom_int(i * (i - 1)))
        before = last
        last = fresh
        a = dsub(a, dmul(D64_TWO, at))
        q = dadd(q, fresh)
        b = dadd(b, D64_TWO)
        d = ddiv(D64_ONE, dadd(dmul(a, d), b))
        step = dmul(dsub(dmul(b, d), D64_ONE), step)
        h = dadd(h, step)
        var term = dmul(q, step)
        rest = dadd(rest, term)
        if dle(term, _TERM_STOP):
            break
    var low = ddiv(dsqrt(ddiv(D64_PI, dmul(D64_TWO, x))), dadd(D64_ONE, rest))
    var rise = dsub(dadd(dadd(mu, D64_HALF), x), dmul(first, h))
    return SIMD[DType.uint64, 2](low, ddiv(dmul(low, rise), x))


def _power_term(nu: D64, x: D64) -> D64:
    """(x / 2)^nu / Gamma(nu + 1): the leading term of J and I."""
    return dmul(dpow(dmul(D64_HALF, x), nu), sx_rgamma(dadd(nu, D64_ONE)))


def _jy(nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(J_nu, Y_nu)(x) for 0 <= nu <= _ORDER_MAX and a finite x > 0 (module note)."""
    if _is_far(nu, x):
        var sums = _hankel(nu, x)
        var wave = sx_sincos(x)
        # the angle x - (nu / 2 + 1 / 4) pi
        var turn = dadd(dmul(D64_HALF, nu), _QUARTER)
        var st = dsinpi(turn)
        var ct = dcospi(turn)
        var c = dadd(dmul(wave[1], ct), dmul(wave[0], st))
        var s = dsub(dmul(wave[0], ct), dmul(wave[1], st))
        var size = dsqrt(ddiv(_TWO_OVER_PI, x))
        return SIMD[DType.uint64, 2](
            dmul(size, dsub(dmul(sums[0], c), dmul(sums[1], s))), dmul(size, dadd(dmul(sums[0], s), dmul(sums[1], c))),
        )
    var near = dlt(x, D64_TWO)
    if dlt(x, _SMALL_X):
        if dge(nu, D64_HALF):
            var y = dmul(ddiv(sx_gamma(nu), D64_PI), dpow(ddiv(D64_TWO, x), nu))
            return SIMD[DType.uint64, 2](_power_term(nu, x), dneg(y))
        return SIMD[DType.uint64, 2](_power_term(nu, x), _temme[True](nu, x)[0])
    var steps: Int
    if near:
        steps = dto_int(dadd(nu, D64_HALF))
    else:
        steps = max(0, dto_int(dadd(dsub(nu, x), _1_5)))
    var mu = dsub(nu, dfrom_int(steps))
    var fraction = _log_derivative[True](nu, x)
    if disnan(fraction[0]):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var j = _down[True](nu, x, steps, fraction[0], fraction[1])
    # J may be exactly 0 at the starting order: a word far below its derivative stands for it, as in the published code
    var pivot = dmul(dabs(j[1]), _PIVOT) if deq(j[0], D64_ZERO) else j[0]
    var f = ddiv(j[1], pivot)
    var w = ddiv(_TWO_OVER_PI, x)
    var y_low: D64
    var y_high: D64
    var j_low: D64
    if near:
        var y = _temme[True](mu, x)
        y_low = y[0]
        y_high = y[1]
        # J from the Wronskian J Y' - J' Y = w, Y' = (mu / x) Y - Y_{mu+1}
        var slope = dsub(dmul(ddiv(mu, x), y_low), y_high)
        j_low = ddiv(w, dsub(slope, dmul(f, y_low)))
    else:
        var pq = _steed(mu, x)
        var away = dsub(pq[0], f)
        var ratio = ddiv(away, pq[1])  # Y / J
        j_low = _signed(dsqrt(ddiv(w, dadd(dmul(away, ratio), pq[1]))), dlt(j[0], D64_ZERO))
        y_low = dmul(j_low, ratio)
        var slope = dmul(j_low, dadd(dmul(ratio, pq[0]), pq[1]))
        y_high = dsub(dmul(ddiv(mu, x), y_low), slope)
    var value = dmul(j[2], ddiv(j_low, pivot))
    var turn_up = ddiv(D64_TWO, x)
    for i in range(1, steps + 1):  # small-loop(the orders between the starting one and nu)
        if _sd_is_inf(y_high):
            return SIMD[DType.uint64, 2](value, y_high)
        var next = dsub(dmul(dmul(dadd(mu, dfrom_int(i)), turn_up), y_high), y_low)
        y_low = y_high
        y_high = next
    return SIMD[DType.uint64, 2](value, y_low)


def _ik(nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(I_nu(x) exp(-x), K_nu(x) exp(x)) for 0 <= nu <= _ORDER_MAX and a finite x > 0 (module note)."""
    if _is_far(nu, x):
        var sums = _hankel(nu, x)
        var root = dsqrt(ddiv(D64_PI, dmul(D64_TWO, x)))
        return SIMD[DType.uint64, 2](dmul(ddiv(sums[3], D64_PI), root), dmul(sums[2], root))
    if dlt(x, _SMALL_X):
        if dge(nu, D64_HALF):
            var k = dmul(dmul(D64_HALF, sx_gamma(nu)), dpow(ddiv(D64_TWO, x), nu))
            return SIMD[DType.uint64, 2](_power_term(nu, x), k)
        return SIMD[DType.uint64, 2](_power_term(nu, x), _temme[False](nu, x)[0])
    var steps = dto_int(dadd(nu, D64_HALF))
    var mu = dsub(nu, dfrom_int(steps))
    var fraction = _log_derivative[False](nu, x)
    if disnan(fraction[0]):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var i_down = _down[False](nu, x, steps, fraction[0], D64_ONE)
    var f = ddiv(i_down[1], i_down[0])
    var pair: SIMD[DType.uint64, 2]
    if dlt(x, D64_TWO):
        var plain = _temme[False](mu, x)
        var grow = dexp(x)
        pair = SIMD[DType.uint64, 2](dmul(plain[0], grow), dmul(plain[1], grow))
    else:
        pair = _k_fraction(mu, x)
    # I from the Wronskian I' K - I K' = 1 / x, K' = (mu / x) K - K_{mu+1}
    var slope = dsub(dmul(ddiv(mu, x), pair[0]), pair[1])
    var low = ddiv(ddiv(D64_ONE, x), dsub(dmul(f, pair[0]), slope))
    var value = dmul(i_down[2], ddiv(low, i_down[0]))
    var k_low = pair[0]
    var k_high = pair[1]
    var turn_up = ddiv(D64_TWO, x)
    for i in range(1, steps + 1):  # small-loop(the orders between the starting one and nu)
        var next = dadd(dmul(dmul(dadd(mu, dfrom_int(i)), turn_up), k_high), k_low)
        k_low = k_high
        k_high = next
    return SIMD[DType.uint64, 2](value, k_low)


# ---------------------------------------------------------------- the four functions


@always_inline
def _order_is_bad(v: D64) -> Bool:
    return disnan(v) or dgt(dabs(v), _ORDER_MAX)


def _at_zero(v: D64) -> D64:
    """J_v(0) = I_v(0): 1 at v = 0, 0 for v > 0 and for a negative whole v, else the infinity of (x / 2)^v / Gamma(v + 1)."""
    if deq(v, D64_ZERO):
        return D64_ONE
    if dgt(v, D64_ZERO) or _sd_is_integer(v):
        return D64_ZERO
    return _signed(D64_INF, dlt(sx_rgamma(dadd(v, D64_ONE)), D64_ZERO))


def sx_jv(v: D64, x: D64) -> D64:
    """J_v(x): for x < 0 (-1)^v J_v(|x|) at a whole v, NaN at another; J_{-n} = cos(n pi) J_n - sin(n pi) Y_n; 0 at +-inf;
    NaN for NaN and where the module note says."""
    if _order_is_bad(v) or disnan(x):
        return D64_NAN
    var whole = _sd_is_integer(v)
    if dlt(x, D64_ZERO) and not whole:
        return D64_NAN
    if deq(x, D64_ZERO):
        return _at_zero(v)
    if _sd_is_inf(x):
        return D64_ZERO
    var negative = dlt(x, D64_ZERO) and sx_is_odd(v)
    var n = dabs(v)
    var pair = _jy(n, dabs(x))
    if not dlt(v, D64_ZERO):
        return _signed(pair[0], negative)
    var value = _add_product(dmul(dcospi(n), pair[0]), dneg(dsinpi(n)), pair[1])
    return _signed(value, negative)


def sx_yv(v: D64, x: D64) -> D64:
    """Y_v(x) for x >= 0 (NaN below); Y_{-n} = sin(n pi) J_n + cos(n pi) Y_n; at 0 -inf for v >= 0 and the limit's sign
    for v < 0; 0 at +inf; NaN for NaN and where the module note says."""
    if _order_is_bad(v) or disnan(x) or dlt(x, D64_ZERO):
        return D64_NAN
    if x == D64_INF:
        return D64_ZERO
    var n = dabs(v)
    var c = dcospi(n)
    if deq(x, D64_ZERO):
        if not dlt(v, D64_ZERO):
            return D64_NEG_INF
        return D64_ZERO if deq(c, D64_ZERO) else _signed(D64_NEG_INF, dlt(c, D64_ZERO))
    var pair = _jy(n, x)
    if not dlt(v, D64_ZERO):
        return pair[1]
    return _add_product(dmul(dsinpi(n), pair[0]), c, pair[1])


def _times_exp(value: D64, x: D64) -> D64:
    """value exp(x), the exponential in two halves so that only the product can leave float64's range."""
    if deq(value, D64_ZERO):
        return value
    var half = dexp(dmul(D64_HALF, x))
    return dmul(dmul(value, half), half)


def sx_iv(v: D64, x: D64, scaled: D64) -> D64:
    """I_v(x), or I_v(x) exp(-|x|) (`scaled` 1): for x < 0 (-1)^v I_v(|x|) at a whole v, NaN at another; I_{-n} = I_n +
    (2 / pi) sin(n pi) K_n; at +-inf an infinity, or 0 scaled; NaN for NaN and where the module note says."""
    if _order_is_bad(v) or disnan(x):
        return D64_NAN
    if dlt(x, D64_ZERO) and not _sd_is_integer(v):
        return D64_NAN
    if deq(x, D64_ZERO):
        return _at_zero(v)
    var negative = dlt(x, D64_ZERO) and sx_is_odd(v)
    var want_scaled = not deq(scaled, D64_ZERO)
    if _sd_is_inf(x):
        return D64_ZERO if want_scaled else _signed(D64_INF, negative)
    var a = dabs(x)
    var n = dabs(v)
    var pair = _ik(n, a)
    var value = pair[0]
    if dlt(v, D64_ZERO):
        var s = dsinpi(n)
        if not deq(s, D64_ZERO):
            value = dadd(value, _times_exp(dmul(dmul(_TWO_OVER_PI, s), pair[1]), dmul(dneg(D64_TWO), a)))
    return _signed(value if want_scaled else _times_exp(value, a), negative)


def sx_kv(v: D64, x: D64, scaled: D64) -> D64:
    """K_v(x), or K_v(x) exp(x) (`scaled` 1), even in v: +inf at 0, 0 at +inf, NaN for x < 0, for NaN and where the module
    note says."""
    if _order_is_bad(v) or disnan(x) or dlt(x, D64_ZERO):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_INF
    if x == D64_INF:
        return D64_ZERO
    var value = _ik(dabs(v), x)[1]
    return value if not deq(scaled, D64_ZERO) else _times_exp(value, dneg(x))
