# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ELLIPSOIDAL HARMONICS (Lame's functions) of real arguments over binary64 words (lane w792, 2026-12-23; the sums at any
degree: lane w799), one body for the host loop and every kernel.

E(s) of degree n solves (s^2 - h^2)(s^2 - k^2) E'' + s (2 s^2 - h^2 - k^2) E' + (lambda - n (n + 1) s^2) E = 0, 0 < h < k. Its
2 n + 1 solutions, numbered p from 1, are s^a |s^2 - h^2|^(b / 2) |s^2 - k^2|^(c / 2) P(s^2) with a, b, c 0 or 1 and P of
degree N = (n - a - b - c) / 2, in the classes K (b = c = 0), L (b = 1), M (c = 1) and N (b = c = 1), in each by ascending
lambda; E is monic, as SciPy's. Below k = 1: q = h^2 / k^2, d = 1 - q, and lambda is over k^2.

THE VALUE (`_value`). In y = s^2 - q, P = sum p_j y^j has the three-term rows L_j p_j-1 + D_j p_j + U_j p_j+1 = value p_j,
    U_j = 2 q d (j + 1)(2 j + 2 b + 1),   L_j = 2 (N - j + 1)(2 N + 2 j + 2 (a + b + c) - 1),
    D_j = q (2 N (2 N + 2 (a + b + c) + 1) - 4 j (j + b + c)) + 4 d j (j + a + b),   value = lambda - (a + b)^2 - (a + c)^2 q:
U_j L_j+1 > 0, so its N + 1 eigenvalues are real and apart. It is found by Sturm's count and halving in float64, then by
Newton's steps in double words.

THE SUMS, each from its two ends to the row where its terms are largest, the direction in which each is stable; no table is kept.
  `_outside`   |s| >= k. P's zeros are all below k^2, so in x = s^2 - 1 its coefficients are positive: the rows about k have U_j =
               -2 d (j + 1)(2 j + 2 c + 1) and D_j = 2 N (2 N + 2 (a + b + c) + 1) - 4 j (j + b + c + d (j + a + c)), every step
               adds positive numbers, and no digit is lost at any degree
  `_between`   |s| <= h. With s = h cos(t), E = (1 - q cos^2 t)^(c / 2) sum_r A_r exp(i r t), |r| <= n - c in steps of 2, A_-r = A_r, or
               -A_r where b = 1: W_r A_r = alpha_r A_r-2 + beta_r A_r+2, W_r = lambda - n (n + 1) q / 2 - (1 - q / 2) r^2, alpha_r = q / 4
               (n (n + 1) - (r - 2 + c)(r - 1 + c)), beta_r = q / 4 (n (n + 1) - (r + 2 - c)(r + 1 - c)) (A. Erdelyi, Higher Transcendental
               Functions 3, 15.5.1). Between h and k the same of s' = sqrt(1 - s^2): it exchanges a with c, q with d and lambda
               with n (n + 1) - lambda. The error is relative to the largest |E| of the interval

  sx_ellip_harm     E(s) of any real s
  sx_ellip_harm_2   F(s) = (2 n + 1) E(s) int_s^inf dt / (E(t)^2 sqrt((t^2 - k^2)(t^2 - h^2))), |s| >= k: with t = k cosh(v) the
                    root goes, and the trapezoid over the logarithm of the distance from s has an error below exp(-49)
  sx_ellip_normal   8 int_0^h dx int_h^k dy (y^2 - x^2) (E(y) E(x))^2 / sqrt((k^2 - y^2)(y^2 - h^2)(h^2 - x^2)(k^2 - x^2)): with
                    x = h sn(u) and y = k dn(v) the roots go, and the trapezoid of a function that is periodic and analytic
                    has as many points as its strip asks for; four single integrals of positive terms

THE CAP: degrees to 1000; NaN beyond, for a p that is no number from 1 to 2 n + 1, unless 0 < h2 < k2 are finite, and for NaN. No
state, no allocation, no launch."""
from std.memory import bitcast
from core.atan_d64 import datan2_words
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dge, dgt, disnan, dlog, dlt,
    dmax, dmul, dneg, dsqrt, dsub, dto_int,
)
from core.dd_words import DD, dd_add, dd_div, dd_mul, dd_mul_d, dd_neg, dd_of, dd_scale, dd_two_sum
from core.special_d64 import sd_expm1, _sd_is_inf, _sd_is_integer
from core.special_elem_d64 import sx_sincos
from core.special_ellip_d64 import sx_ellipkm1, sx_jacobi
from core.special_legendre_d64 import second_spread
from core.special_poly_d64 import px_grown

#: a word and, as a word too, how many times 2^512 it is to be multiplied by
comptime Grown = SIMD[DType.uint64, 2]

comptime _DEGREE_MAX = bitcast[DType.uint64](Float64(1000.0))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _EIGHT = bitcast[DType.uint64](Float64(8.0))
comptime _NINE = bitcast[DType.uint64](Float64(9.0))
comptime _FORTY = bitcast[DType.uint64](Float64(40.0))
comptime _FORTY_FIVE = bitcast[DType.uint64](Float64(45.0))
comptime _TWO_PI = bitcast[DType.uint64](Float64(6.283185307179586))
#: the trapezoid's step in the logarithm of the distance
comptime _STEP = bitcast[DType.uint64](Float64(0.2))
#: 2^-60 and 2^-66
comptime _TINY = UInt64(0x3C30000000000000)
comptime _FORGOTTEN = UInt64(0x3BD0000000000000)
#: 2^600, 2^-600, 2^512 and 2^-512
comptime _PAST = UInt64(0x6570000000000000)
comptime _UNDER = UInt64(0x1A70000000000000)
comptime _UP = UInt64(0x5FF0000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)


@always_inline
def _grown(word: D64, taken: Int) -> Grown:
    return Grown(word, dfrom_int(taken))


def _raised(value: Grown, by: D64, times: Int) -> Grown:
    """value times by^times, no step of it leaving float64's range."""
    var r = value[0]
    var taken = dto_int(value[1])
    for _ in range(times):  # small-loop(the degree of one scalar: at most 1000)
        r = dmul(r, by)
        if dgt(dabs(r), _PAST):
            r = dmul(r, _DOWN)
            taken += 1
        elif dlt(dabs(r), _UNDER):
            r = dmul(r, _UP)
            taken -= 1
    return _grown(r, taken)


# ---------------------------------------------------------------- the characteristic value


@fieldwise_init
struct _Lame(ImplicitlyCopyable, Movable):
    """One harmonic: the exponents, P's degree (-1: no such harmonic), its place in its class, q and d."""
    var a: Int
    var b: Int
    var c: Int
    var top: Int
    var place: Int
    var q: DD
    var d: DD


@always_inline
def _lame(h2: D64, k2: D64, n_word: D64, p_word: D64) -> _Lame:
    var none = _Lame(0, 0, 0, -1, 0, dd_of(D64_ZERO), dd_of(D64_ZERO))
    if disnan(h2) or disnan(k2) or not dgt(h2, D64_ZERO) or not dlt(h2, k2) or _sd_is_inf(k2):
        return none
    if (not _sd_is_integer(n_word) or not _sd_is_integer(p_word) or dlt(n_word, D64_ZERO) or dgt(n_word, _DEGREE_MAX)
            or dlt(p_word, D64_ONE) or dgt(p_word, dadd(dmul(D64_TWO, n_word), D64_ONE))):
        return none
    var n = dto_int(n_word)
    var place = dto_int(p_word) - 1
    var r = n // 2
    var odd = n & 1
    var a = odd
    var b = 0
    var c = 0
    if place > r:  # past the r + 1 of class K
        place -= r + 1
        a = 1 - odd
        if place < n - r:
            b = 1
        elif place < 2 * (n - r):
            place -= n - r
            c = 1
        else:
            place -= 2 * (n - r)
            a = odd
            b = 1
            c = 1
    var over = dd_of(k2)
    return _Lame(a, b, c, (n - a - b - c) // 2, place, dd_div(dd_of(h2), over), dd_div(dd_two_sum(k2, dneg(h2)), over))


@always_inline
def _diagonal(a: Int, b: Int, c: Int, top: Int, q: DD, d: DD, j: Int) -> DD:
    """D_j."""
    var of_q = 2 * top * (2 * top + 2 * (a + b + c) + 1) - 4 * j * (j + b + c)
    return dd_add(dd_mul_d(q, dfrom_int(of_q)), dd_mul_d(d, dfrom_int(4 * j * (j + a + b))))


@always_inline
def _upper(b: Int, product: DD, j: Int) -> DD:
    """U_j, `product` q d."""
    return dd_mul_d(product, dfrom_int(2 * (j + 1) * (2 * j + 2 * b + 1)))


@always_inline
def _lower(a: Int, b: Int, c: Int, top: Int, j: Int) -> D64:
    """L_j, j >= 1."""
    return dfrom_int(2 * (top - j + 1) * (2 * top + 2 * j + 2 * (a + b + c) - 1))


def _value(a: Int, b: Int, c: Int, top: Int, place: Int, q: DD, d: DD) -> DD:
    """The eigenvalue of the harmonic's place, in double words. (Plain words, no struct: AGENTS.md part 6, a called function of an
    NVIDIA kernel reads no field through a reference.)"""
    if top == 0:
        return dd_of(D64_ZERO)
    var product = dd_mul(q, d)
    var n = 2 * top + a + b + c
    # lambda is between 0 and n (n + 1)
    var lo = dneg(_NINE)
    var hi = dfrom_int(n * (n + 1) + 1)
    for _ in range(80):  # small-loop(the halvings of one scalar: to float64's resolution)
        var mid = dmul(D64_HALF, dadd(lo, hi))
        if not dgt(mid, lo) or not dlt(mid, hi):
            break
        var below = 0
        var pivot = D64_ONE
        for j in range(top + 1):  # small-loop(the rows of one scalar: at most 501)
            var own = dsub(_diagonal(a, b, c, top, q, d, j)[0], mid)
            if j > 0:
                own = dsub(own, ddiv(dmul(_upper(b, product, j - 1)[0], _lower(a, b, c, top, j)), pivot))
            if deq(own, D64_ZERO):
                own = dneg(_TINY)
            if dlt(own, D64_ZERO):
                below += 1
            pivot = own
        if below > place:
            hi = mid
        else:
            lo = mid
    var value = dd_of(dmul(D64_HALF, dadd(lo, hi)))
    for _ in range(3):  # small-loop(Newton's steps of one scalar)
        # the rows from the top down leave the first row's error, and its slope
        var above = dd_of(D64_ZERO)
        var here = dd_of(D64_ONE)
        var steep_above = D64_ZERO
        var steep = D64_ZERO
        for j in range(top, -1, -1):  # small-loop(the rows of one scalar: at most 501)
            var off = dd_add(value, dd_neg(_diagonal(a, b, c, top, q, d, j)))
            var up = _upper(b, product, j)
            var next = dd_add(dd_mul(off, here), dd_neg(dd_mul(up, above)))
            var rise = dsub(dadd(here[0], dmul(off[0], steep)), dmul(up[0], steep_above))
            if j > 0:
                var low = _lower(a, b, c, top, j)
                next = dd_div(next, dd_of(low))
                rise = ddiv(rise, low)
            above = here
            here = next
            steep_above = steep
            steep = rise
            var size = dmax(dmax(dabs(here[0]), dabs(above[0])), dabs(steep))
            if dgt(size, _PAST) or dlt(size, _UNDER):  # (the quotient below is of one scale)
                var by = _DOWN if dgt(size, _PAST) else _UP
                above = dd_scale(above, by)
                here = dd_scale(here, by)
                steep_above = dmul(steep_above, by)
                steep = dmul(steep, by)
        value = dd_add(value, dd_of(dneg(ddiv(here[0], steep))))
    return value


# ---------------------------------------------------------------- the sums


def _outside(a: Int, b: Int, c: Int, top: Int, d: DD, value: DD, x: D64) -> Grown:
    """P at s^2 = 1 + x, x >= 0 (the module note, THE SUMS)."""
    var whole = 2 * top * (2 * top + 2 * (a + b + c) + 1)
    # value - D_j rises with j: from the first row where it is not below 0 the coefficients are walked down to, below it up
    var join = 0
    while join < top:  # small-loop(the rows of one scalar: at most 501)
        var row = dd_add(dd_of(dfrom_int(whole - 4 * join * (join + b + c))), dd_mul_d(d, dfrom_int(-4 * join * (join + a + c))))
        if dge(dd_add(value, dd_neg(row))[0], D64_ZERO):
            break
        join += 1
    var above = D64_ZERO
    var here = D64_ONE
    var high = D64_ONE  # the sum of p_j x^(j - join) from the top
    var taken = 0
    for j in range(top, join, -1):  # small-loop(the coefficients of one scalar: at most 500)
        var row = dd_add(dd_of(dfrom_int(whole - 4 * j * (j + b + c))), dd_mul_d(d, dfrom_int(-4 * j * (j + a + c))))
        var off = dd_add(value, dd_neg(row))[0]
        var fall = dmul(d[0], dfrom_int(2 * (j + 1) * (2 * j + 2 * c + 1)))
        var next = ddiv(dadd(dmul(off, here), dmul(fall, above)), _lower(a, b, c, top, j))
        above = here
        here = next
        high = dadd(dmul(high, x), here)
        if dgt(high, _PAST) or dlt(high, _UNDER):
            var by = _DOWN if dgt(high, _PAST) else _UP
            taken += 1 if dgt(high, _PAST) else -1
            above = dmul(above, by)
            here = dmul(here, by)
            high = dmul(high, by)
    if join == 0:
        return _grown(high, taken)
    # upward from p_0 = 1: the coefficient q, the term t = q x^j with the sum of the terms, and x^j
    var q_before = D64_ZERO
    var q = D64_ONE
    var q_taken = 0
    var t_before = D64_ZERO
    var t = D64_ONE
    var low = D64_ZERO
    var t_taken = 0
    var power = D64_ONE
    var power_taken = 0
    for j in range(join):  # small-loop(the coefficients of one scalar: at most 500)
        low = dadd(low, t)
        var row = dd_add(dd_of(dfrom_int(whole - 4 * j * (j + b + c))), dd_mul_d(d, dfrom_int(-4 * j * (j + a + c))))
        var off = dd_add(row, dd_neg(value))[0]
        var fall = dmul(d[0], dfrom_int(2 * (j + 1) * (2 * j + 2 * c + 1)))
        var rise = _lower(a, b, c, top, j) if j > 0 else D64_ZERO
        var q_next = ddiv(dadd(dmul(off, q), dmul(rise, q_before)), fall)
        var t_next = ddiv(dmul(x, dadd(dmul(off, t), dmul(x, dmul(rise, t_before)))), fall)
        q_before = q
        q = q_next
        t_before = t
        t = t_next
        power = dmul(power, x)
        if dgt(q, _PAST):
            q = dmul(q, _DOWN)
            q_before = dmul(q_before, _DOWN)
            q_taken += 1
        if dgt(dmax(low, t), _PAST):
            low = dmul(low, _DOWN)
            t = dmul(t, _DOWN)
            t_before = dmul(t_before, _DOWN)
            t_taken += 1
        if dgt(power, _PAST):
            power = dmul(power, _DOWN)
            power_taken += 1
        elif dlt(power, _UNDER):
            power = dmul(power, _UP)
            power_taken -= 1
    # P = x^join high + low p_join / q_join
    var one = dmul(high, power)
    var one_taken = taken + power_taken
    var two = dmul(low, ddiv(here, q))
    var two_taken = taken + t_taken - q_taken
    var most = max(one_taken, two_taken)
    return _grown(dadd(px_grown(one, one_taken - most), px_grown(two, two_taken - most)), most)


def _between(b: Int, c: Int, n: Int, q: DD, lam: DD, cosine: D64, sine: D64) -> Grown:
    """sum_r A_r exp(i r t) of the module note with A_(n - c) = 1, over i where b = 1, t the angle of (`cosine`, `sine`)."""
    var big = n * (n + 1)
    var top = n - c
    var base = dd_add(lam, dd_mul_d(q, dmul(dfrom_int(-big), D64_HALF)))
    var bend = dd_add(dd_of(D64_ONE), dd_mul_d(q, dneg(D64_HALF)))
    var fourth = dmul(_QUARTER, q[0])
    var angle = datan2_words(sine, cosine)
    var r = top & 1
    if r == 0 and b == 1:  # (a sine of 0 is no term)
        r = 2
    # from the lowest order up, while W stays above 0
    var before = D64_ZERO
    var here = D64_ONE
    var ahead = D64_ZERO
    var low = D64_ZERO
    var level = dd_add(base, dd_mul_d(bend, dfrom_int(-r * r)))[0]
    while True:  # small-loop(the orders of one scalar: at most 501)
        var wave = sx_sincos(dmul(dfrom_int(r), angle))
        var part = dmul(here, wave[0] if b == 1 else wave[1])
        low = dadd(low, part if r == 0 else dmul(D64_TWO, part))
        if r == top:
            return _grown(ddiv(low, here), 0)
        var beta = dmul(fourth, dfrom_int(big - (r + 2 - c) * (r + 1 - c)))
        if r == 0:  # A_-2 = A_2
            ahead = ddiv(dmul(level, here), dmul(D64_TWO, beta))
        else:
            var alpha = dmul(fourth, dfrom_int(big - (r - 2 + c) * (r - 1 + c)))
            if r == 1:  # A_-1 = A_1, or -A_1
                before = dneg(here) if b == 1 else here
            ahead = ddiv(dsub(dmul(level, here), dmul(alpha, before)), beta)
        level = dd_add(base, dd_mul_d(bend, dfrom_int(-(r + 2) * (r + 2))))[0]
        if dlt(level, D64_ZERO):
            break
        before = here
        here = ahead
        r += 2
        if dgt(dmax(dabs(here), dabs(low)), _PAST):
            here = dmul(here, _DOWN)
            before = dmul(before, _DOWN)
            low = dmul(low, _DOWN)
    # from the highest order down
    var above = D64_ZERO
    var own = D64_ONE
    var high = D64_ZERO
    var taken = 0
    for t in range(top, r, -2):  # small-loop(the orders of one scalar: at most 500)
        var wave = sx_sincos(dmul(dfrom_int(t), angle))
        high = dadd(high, dmul(D64_TWO, dmul(own, wave[0] if b == 1 else wave[1])))
        var row = dd_add(base, dd_mul_d(bend, dfrom_int(-t * t)))[0]
        var alpha = dmul(fourth, dfrom_int(big - (t - 2 + c) * (t - 1 + c)))
        var beta = dmul(fourth, dfrom_int(big - (t + 2 - c) * (t + 1 - c)))
        var next = ddiv(dsub(dmul(row, own), dmul(beta, above)), alpha)
        above = own
        own = next
        if dgt(dabs(own), _PAST):  # (of the coefficients alone, so that the count is the same at every angle)
            own = dmul(own, _DOWN)
            above = dmul(above, _DOWN)
            high = dmul(high, _DOWN)
            taken += 1
    # the two agree in the orders r and r + 2: by the larger one
    var fit = ddiv(own, here) if dge(dabs(here), dabs(ahead)) else ddiv(above, ahead)
    return _grown(dadd(high, dmul(low, fit)), taken)


# ---------------------------------------------------------------- the functions


def sx_ellip_harm(h2: D64, k2: D64, n_word: D64, p: D64, s: D64, signs: Int) -> D64:
    """E(s), its root of |s^2 - h^2| negative where `signs` has the bit 1 and that of |s^2 - k^2| where it has the bit 2."""
    var w = _lame(h2, k2, n_word, p)
    if w.top < 0 or disnan(s) or _sd_is_inf(s):
        return D64_NAN
    var n = dto_int(n_word)
    var over = dd_of(k2)
    var k = dsqrt(k2)
    var x = dd_div(dd_mul(dd_of(s), dd_of(s)), over)
    var y = dd_add(x, dd_neg(w.q))[0]
    var z = dd_add(x, dd_of(dneg(D64_ONE)))[0]
    var value = _value(w.a, w.b, w.c, w.top, w.place, w.q, w.d)
    var r: D64
    if dge(z, D64_ZERO):
        var sum = _raised(_outside(w.a, w.b, w.c, w.top, w.d, value, z), k2, w.top)
        r = px_grown(sum[0], dto_int(sum[1]))
        if w.a > 0:
            r = dmul(r, s)
        if w.b > 0:
            r = dmul(r, dsqrt(dmul(y, k2)))
        if w.c > 0:
            r = dmul(r, dsqrt(dmul(z, k2)))
    else:
        var lam = dd_add(dd_add(value, dd_of(dfrom_int((w.a + w.b) * (w.a + w.b)))), dd_mul_d(w.q, dfrom_int((w.a + w.c) * (w.a + w.c))))
        # E over the parameter's root to the power of its orders, 2^-orders, and the third root
        var sum: Grown
        if dlt(y, D64_ZERO):
            sum = _between(w.b, w.c, n, w.q, lam, dsqrt(ddiv(x[0], w.q[0])), dsqrt(ddiv(dneg(y), w.q[0])))
            sum = _raised(sum, dmul(D64_HALF, dsqrt(h2)), n - w.c)
            r = px_grown(sum[0], dto_int(sum[1]))
            if w.c > 0:
                r = dmul(r, dmul(dsqrt(dneg(z)), k))
        else:
            var other = dd_add(dd_of(dfrom_int(n * (n + 1))), dd_neg(lam))
            sum = _between(w.b, w.a, n, w.d, other, dsqrt(ddiv(dneg(z), w.d[0])), dsqrt(ddiv(y, w.d[0])))
            sum = _raised(sum, dmul(D64_HALF, dsqrt(dsub(k2, h2))), n - w.a)
            r = px_grown(sum[0], dto_int(sum[1]))
            if w.a > 0:
                r = dmul(r, dabs(s))
            if (w.top & 1) != 0:  # P is monic in s^2, and in 1 - s^2 but for this sign
                r = dneg(r)
        if w.a > 0 and dlt(s, D64_ZERO):
            r = dneg(r)
    if (w.b > 0 and (signs & 1) != 0) != (w.c > 0 and (signs & 2) != 0):
        r = dneg(r)
    return r


@always_inline
def _beyond(a: Int, b: Int, c: Int, top: Int, d: DD, value: DD, angle: D64) -> SIMD[DType.uint64, 4]:
    """(E as `Grown`, sqrt(cosh^2 - q), 0) at s = cosh(angle), angle > 0, for k = 1."""
    var rise = sd_expm1(angle)
    var sinh = dmul(D64_HALF, dadd(rise, ddiv(rise, dadd(rise, D64_ONE))))
    var square = dmul(sinh, sinh)
    var root = dsqrt(dadd(square, d[0]))
    var sum = _outside(a, b, c, top, d, value, square)
    var r = sum[0]
    if a > 0:
        r = dmul(r, dsqrt(dadd(D64_ONE, square)))
    if b > 0:
        r = dmul(r, root)
    if c > 0:
        r = dmul(r, sinh)
    return SIMD[DType.uint64, 4](r, sum[1], root, D64_ZERO)


def sx_ellip_harm_2(h2: D64, k2: D64, n_word: D64, p: D64, s: D64) -> D64:
    """F(s) for |s| >= k, NaN between."""
    var w = _lame(h2, k2, n_word, p)
    if w.top < 0 or disnan(s):
        return D64_NAN
    if _sd_is_inf(s):
        return D64_ZERO
    var k = dsqrt(k2)
    var at = ddiv(dabs(s), k)
    if dlt(at, D64_ONE):
        return D64_NAN
    var n = dto_int(n_word)
    var from_ = second_spread(at) if dgt(at, D64_ONE) else D64_ZERO
    var floor = D64_ONE
    if w.c > 0:  # E vanishes at k: the integrand has a double pole at the distance `from_` behind the end
        if dlt(from_, _TINY):
            from_ = _TINY
        if dlt(from_, D64_ONE):
            floor = from_
    elif deq(from_, D64_ZERO):
        from_ = _FORGOTTEN
    var value = _value(w.a, w.b, w.c, w.top, w.place, w.q, w.d)
    var first = _beyond(w.a, w.b, w.c, w.top, w.d, value, from_)
    var taken = dto_int(first[1])
    var least = dmul(floor, _FORGOTTEN)
    var start = dlog(ddiv(_FORTY_FIVE, dfrom_int(2 * n + 1)))
    var sum = D64_ZERO
    for i in range(1000):  # small-loop(the trapezoid's points of one scalar: at most some 480)
        var far = dexp(dsub(start, dmul(_STEP, dfrom_int(i))))
        if dlt(far, least):
            break
        var there = _beyond(w.a, w.b, w.c, w.top, w.d, value, dadd(from_, far))
        var ratio = px_grown(ddiv(first[0], there[0]), taken - dto_int(there[1]))
        sum = dadd(sum, ddiv(dmul(far, dmul(ratio, ratio)), there[2]))
    var lead = ddiv(dmul(dmul(dfrom_int(2 * n + 1), _STEP), sum), first[0])
    var r = _raised(_grown(lead, -taken), ddiv(D64_ONE, k), n + 1)
    var answer = px_grown(r[0], dto_int(r[1]))
    # the integrand is even, E of the parity of a
    return dneg(answer) if dlt(s, D64_ZERO) and w.a == 0 else answer


def _points(n: Int, period: D64, strip: D64) -> Int:
    """The trapezoid's intervals over a quarter period K: the terms cos(pi l u / K) of a pole of order 2 n + 2 at the height
    K' fall like z^(2 n + 1) exp(-z) / (2 n + 1)!, z = pi l K' / K, and M intervals mistake those from l = 2 M on."""
    var order = dfrom_int(2 * n + 1)
    var reach = dadd(dadd(order, dmul(_NINE, dsqrt(order))), _FORTY)
    return dto_int(ddiv(dmul(period, reach), dmul(_TWO_PI, strip))) + n // 2 + 3


def _quarter(b: Int, c: Int, n: Int, q: DD, complement: D64, lam: DD) -> SIMD[DType.uint64, 4]:
    """(int S^2, int |s^2 - q| S^2, the count of `Grown` of S, 0) over s = sqrt(q) sn(u, q), a quarter period, for k = 1, S^2 =
    `_between`^2 (1 - q sn^2)^c; `complement` is 1 - q. (Between h and k: of s', whose q is d, whose c is a.)"""
    var period = sx_ellipkm1(complement)
    var count = _points(n, period, sx_ellipkm1(q[0]))
    var whole = D64_ZERO
    var part = D64_ZERO
    var taken = D64_ZERO
    for i in range(count + 1):  # small-loop(the trapezoid's points of one scalar: some ten to some thousand)
        var r = sx_jacobi(ddiv(dmul(period, dfrom_int(i)), dfrom_int(count)), complement)
        var sum = _between(b, c, n, q, lam, r[0], r[1])
        taken = sum[1]
        var term = dmul(sum[0], sum[0])
        if c > 0:
            term = dmul(term, dmul(r[2], r[2]))
        if i == 0 or i == count:
            term = dmul(D64_HALF, term)
        whole = dadd(whole, term)
        part = dadd(part, dmul(dmul(q[0], dmul(r[1], r[1])), term))
    var step = ddiv(period, dfrom_int(count))
    return SIMD[DType.uint64, 4](dmul(whole, step), dmul(part, step), taken, D64_ZERO)


def sx_ellip_normal(h2: D64, k2: D64, n_word: D64, p: D64) -> D64:
    """The normalization constant of E."""
    var w = _lame(h2, k2, n_word, p)
    if w.top < 0:
        return D64_NAN
    var n = dto_int(n_word)
    var value = _value(w.a, w.b, w.c, w.top, w.place, w.q, w.d)
    var lam = dd_add(dd_add(value, dd_of(dfrom_int((w.a + w.b) * (w.a + w.b)))), dd_mul_d(w.q, dfrom_int((w.a + w.c) * (w.a + w.c))))
    var x = _quarter(w.b, w.c, n, w.q, w.d[0], lam)
    var y = _quarter(w.b, w.a, n, w.d, w.q[0], dd_add(dd_of(dfrom_int(n * (n + 1))), dd_neg(lam)))
    # y^2 - x^2 = (y^2 - h^2) + (h^2 - x^2); E is `_between` times (h / 2)^(n - c) k^c, and (sqrt(k^2 - h^2) / 2)^(n - a) k^a
    var lead = dmul(_EIGHT, dadd(dmul(x[0], y[1]), dmul(x[1], y[0])))
    var r = _grown(lead, 2 * (dto_int(x[2]) + dto_int(y[2])))
    r = _raised(r, dmul(_QUARTER, h2), n - w.c)
    r = _raised(r, dmul(_QUARTER, dsub(k2, h2)), n - w.a)
    r = _raised(r, k2, w.a + w.c)
    return px_grown(r[0], dto_int(r[1]))
