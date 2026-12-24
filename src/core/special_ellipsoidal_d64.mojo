# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ELLIPSOIDAL HARMONICS (Lame's functions) of real arguments over binary64 words (lane w792, 2026-12-23), one body for
the host loop and every kernel.

E(s) of degree n solves (s^2 - h^2)(s^2 - k^2) E'' + s (2 s^2 - h^2 - k^2) E' + (lambda - n (n + 1) s^2) E = 0, 0 < h < k. Its
2 n + 1 solutions, numbered p from 1, are s^a |s^2 - h^2|^(b / 2) |s^2 - k^2|^(c / 2) P(s^2) with a, b, c 0 or 1 and P of
degree N = (n - a - b - c) / 2, in the classes K (b = c = 0), L (b = 1), M (c = 1) and N (b = c = 1), in each by ascending
lambda; E is monic, as SciPy's.

In y = s^2 / k^2 - q, q = h^2 / k^2, d = 1 - q, P = sum p_j y^j has the three-term rows
    L_j p_j-1 + D_j p_j + U_j p_j+1 = value p_j,   U_j = 2 q d (j + 1)(2 j + 2 b + 1),
    L_j = 2 (N - j + 1)(2 N + 2 j + 2 (a + b + c) - 1),
    D_j = q (2 N (2 N + 2 (a + b + c) + 1) - 4 j (j + b + c)) + 4 d j (j + a + b),
value = lambda / k^2 - (a + b)^2 - (a + c)^2 q: U_j L_j+1 > 0, so its N + 1 eigenvalues are real and apart. The value is found
by Sturm's count and halving in float64, then by Newton's steps in double words; the coefficients follow from p_N = 1
downwards in double words, and P is summed on the way (`_polynomial`): no table is kept.

  sx_ellip_harm     E(s) of any real s
  sx_ellip_harm_2   F(s) = (2 n + 1) E(s) int_s^inf dt / (E(t)^2 sqrt((t^2 - k^2)(t^2 - h^2))), |s| >= k: with t = k cosh(v) the
                    root goes, and the trapezoid over the logarithm of the distance from s has an error below exp(-49)
  sx_ellip_normal   8 int_0^h dx int_h^k dy (y^2 - x^2) (E(y) E(x))^2 / sqrt((k^2 - y^2)(y^2 - h^2)(h^2 - x^2)(k^2 - x^2)): with
                    x = h sn(u) and y = k dn(v) the roots go, and the trapezoid of a function that is periodic and analytic
                    has as many points as its strip asks for; four single integrals of positive terms

THE CAP: degrees to 40, past which the sum loses more than the double words hold; NaN beyond, for a p that is no number from
1 to 2 n + 1, unless 0 < h2 < k2 are finite, and for NaN. No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dgt, disnan, dlog, dlt,
    dmul, dneg, dsqrt, dsub, dto_int,
)
from core.dd_words import DD, dd_add, dd_div, dd_mul, dd_mul_d, dd_neg, dd_of, dd_two_sum
from core.special_d64 import sd_expm1, _sd_is_inf, _sd_is_integer
from core.special_ellip_d64 import sx_ellipkm1, sx_jacobi
from core.special_legendre_d64 import second_spread

comptime _DEGREE_MAX = bitcast[DType.uint64](Float64(40.0))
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
def _diagonal(w: _Lame, j: Int) -> DD:
    """D_j."""
    var top = w.top
    var of_q = 2 * top * (2 * top + 2 * (w.a + w.b + w.c) + 1) - 4 * j * (j + w.b + w.c)
    return dd_add(dd_mul_d(w.q, dfrom_int(of_q)), dd_mul_d(w.d, dfrom_int(4 * j * (j + w.a + w.b))))


@always_inline
def _upper(w: _Lame, product: DD, j: Int) -> DD:
    """U_j, `product` q d."""
    return dd_mul_d(product, dfrom_int(2 * (j + 1) * (2 * j + 2 * w.b + 1)))


@always_inline
def _lower(w: _Lame, j: Int) -> D64:
    """L_j, j >= 1."""
    return dfrom_int(2 * (w.top - j + 1) * (2 * w.top + 2 * j + 2 * (w.a + w.b + w.c) - 1))


def _value(w: _Lame) -> DD:
    """The eigenvalue of the harmonic's place, in double words."""
    var product = dd_mul(w.q, w.d)
    var n = 2 * w.top + w.a + w.b + w.c
    # lambda / k^2 is between 0 and n (n + 1)
    var lo = dneg(_NINE)
    var hi = dfrom_int(n * (n + 1) + 1)
    for _ in range(80):  # small-loop(the halvings of one scalar: to float64's resolution)
        var mid = dmul(D64_HALF, dadd(lo, hi))
        if not dgt(mid, lo) or not dlt(mid, hi):
            break
        var below = 0
        var pivot = D64_ONE
        for j in range(w.top + 1):  # small-loop(the rows of one scalar: at most 21)
            var own = dsub(_diagonal(w, j)[0], mid)
            if j > 0:
                own = dsub(own, ddiv(dmul(_upper(w, product, j - 1)[0], _lower(w, j)), pivot))
            if deq(own, D64_ZERO):
                own = dneg(_TINY)
            if dlt(own, D64_ZERO):
                below += 1
            pivot = own
        if below > w.place:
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
        for j in range(w.top, -1, -1):  # small-loop(the rows of one scalar: at most 21)
            var off = dd_add(value, dd_neg(_diagonal(w, j)))
            var up = _upper(w, product, j)
            var next = dd_add(dd_mul(off, here), dd_neg(dd_mul(up, above)))
            var rise = dsub(dadd(here[0], dmul(off[0], steep)), dmul(up[0], steep_above))
            if j > 0:
                var low = _lower(w, j)
                next = dd_div(next, dd_of(low))
                rise = ddiv(rise, low)
            above = here
            here = next
            steep_above = steep
            steep = rise
        value = dd_add(value, dd_of(dneg(ddiv(here[0], steep))))
    return value


def _polynomial(w: _Lame, value: DD, y: DD) -> D64:
    """P at y = s^2 / k^2 - q."""
    var product = dd_mul(w.q, w.d)
    var above = dd_of(D64_ZERO)
    var here = dd_of(D64_ONE)
    var sum = here
    for j in range(w.top, 0, -1):  # small-loop(the coefficients of one scalar: at most 20)
        var off = dd_add(value, dd_neg(_diagonal(w, j)))
        var next = dd_add(dd_mul(off, here), dd_neg(dd_mul(_upper(w, product, j), above)))
        above = here
        here = dd_div(next, dd_of(_lower(w, j)))
        sum = dd_add(dd_mul(sum, y), here)
    return sum[0]


def sx_ellip_harm(h2: D64, k2: D64, n: D64, p: D64, s: D64, signs: Int) -> D64:
    """E(s), its root of |s^2 - h^2| negative where `signs` has the bit 1 and that of |s^2 - k^2| where it has the bit 2."""
    var w = _lame(h2, k2, n, p)
    if w.top < 0 or disnan(s) or _sd_is_inf(s):
        return D64_NAN
    var over = dd_of(k2)
    var x = dd_div(dd_mul(dd_of(s), dd_of(s)), over)
    var y = dd_add(x, dd_neg(w.q))
    var r = D64_ONE
    if w.top > 0:
        r = _polynomial(w, _value(w), y)
        for _ in range(w.top):  # small-loop(the degree of one scalar: at most 20)
            r = dmul(r, k2)
    if w.a > 0:
        r = dmul(r, s)
    if w.b > 0:
        r = dmul(r, dsqrt(dmul(dabs(y[0]), k2)))
    if w.c > 0:
        r = dmul(r, dsqrt(dmul(dabs(dd_add(x, dd_neg(dd_of(D64_ONE)))[0]), k2)))
    if (w.b > 0 and (signs & 1) != 0) != (w.c > 0 and (signs & 2) != 0):
        r = dneg(r)
    return r


@always_inline
def _beyond(w: _Lame, value: DD, angle: D64) -> SIMD[DType.uint64, 2]:
    """(E, sqrt(cosh^2 - q)) at s = cosh(angle), angle > 0, for k = 1."""
    var rise = sd_expm1(angle)
    var sinh = dmul(D64_HALF, dadd(rise, ddiv(rise, dadd(rise, D64_ONE))))
    var square = dmul(sinh, sinh)
    var y = dadd(square, w.d[0])
    var root = dsqrt(y)
    var r = D64_ONE
    if w.top > 0:
        r = _polynomial(w, value, dd_two_sum(square, w.d[0]))
    if w.a > 0:
        r = dmul(r, dsqrt(dadd(D64_ONE, square)))
    if w.b > 0:
        r = dmul(r, root)
    if w.c > 0:
        r = dmul(r, sinh)
    return SIMD[DType.uint64, 2](r, root)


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
    var value = _value(w) if w.top > 0 else dd_of(D64_ZERO)
    var first = _beyond(w, value, from_)[0]
    var least = dmul(floor, _FORGOTTEN)
    var start = dlog(ddiv(_FORTY_FIVE, dfrom_int(2 * n + 1)))
    var sum = D64_ZERO
    for i in range(1000):  # small-loop(the trapezoid's points of one scalar: at most some 480)
        var far = dexp(dsub(start, dmul(_STEP, dfrom_int(i))))
        if dlt(far, least):
            break
        var there = _beyond(w, value, dadd(from_, far))
        var ratio = ddiv(first, there[0])
        sum = dadd(sum, ddiv(dmul(far, dmul(ratio, ratio)), there[1]))
    var r = ddiv(dmul(dmul(dfrom_int(2 * n + 1), _STEP), sum), first)
    for _ in range(n + 1):  # small-loop(the degree of one scalar: at most 41)
        r = ddiv(r, k)
    # the integrand is even, E of the parity of a
    return dneg(r) if dlt(s, D64_ZERO) and w.a == 0 else r


def _points(n: Int, period: D64, strip: D64) -> Int:
    """The trapezoid's intervals over a quarter period K: the terms cos(pi l u / K) of a pole of order 2 n + 2 at the height
    K' fall like z^(2 n + 1) exp(-z) / (2 n + 1)!, z = pi l K' / K, and M intervals mistake those from l = 2 M on."""
    var order = dfrom_int(2 * n + 1)
    var reach = dadd(dadd(order, dmul(_NINE, dsqrt(order))), _FORTY)
    return dto_int(ddiv(dmul(period, reach), dmul(_TWO_PI, strip))) + n // 2 + 3


def _quarter[OUTER: Bool](w: _Lame, value: DD, n: Int) -> SIMD[DType.uint64, 2]:
    """(int E^2, int |s^2 - q| E^2) over s = sqrt(q) sn(u, q), or s = dn(v, 1 - q) (`OUTER`), a quarter period, for k = 1."""
    var complement = w.q[0] if OUTER else w.d[0]
    var period = sx_ellipkm1(complement)
    var count = _points(n, period, sx_ellipkm1(w.d[0] if OUTER else w.q[0]))
    var whole = D64_ZERO
    var part = D64_ZERO
    for i in range(count + 1):  # small-loop(the trapezoid's points of one scalar: some ten to a thousand)
        var r = sx_jacobi(ddiv(dmul(period, dfrom_int(i)), dfrom_int(count)), complement)
        var sn2 = dmul(r[0], r[0])
        var cn2 = dmul(r[1], r[1])
        var dn2 = dmul(r[2], r[2])
        var x = dn2 if OUTER else dmul(w.q[0], sn2)
        var beside = dmul(w.d[0] if OUTER else w.q[0], cn2)
        var under = dmul(w.d[0], sn2) if OUTER else dn2
        var term = D64_ONE
        if w.top > 0:
            term = _polynomial(w, value, dd_of(beside if OUTER else dneg(beside)))
            term = dmul(term, term)
        if w.a > 0:
            term = dmul(term, x)
        if w.b > 0:
            term = dmul(term, beside)
        if w.c > 0:
            term = dmul(term, under)
        if i == 0 or i == count:
            term = dmul(D64_HALF, term)
        whole = dadd(whole, term)
        part = dadd(part, dmul(beside, term))
    var step = ddiv(period, dfrom_int(count))
    return SIMD[DType.uint64, 2](dmul(whole, step), dmul(part, step))


def sx_ellip_normal(h2: D64, k2: D64, n_word: D64, p: D64) -> D64:
    """The normalization constant of E."""
    var w = _lame(h2, k2, n_word, p)
    if w.top < 0:
        return D64_NAN
    var n = dto_int(n_word)
    var value = _value(w) if w.top > 0 else dd_of(D64_ZERO)
    var x = _quarter[False](w, value, n)
    var y = _quarter[True](w, value, n)
    # y^2 - x^2 = (y^2 - h^2) + (h^2 - x^2)
    var r = dmul(_EIGHT, dadd(dmul(x[0], y[1]), dmul(x[1], y[0])))
    for _ in range(2 * n):  # small-loop(the degree of one scalar: at most 80)
        r = dmul(r, k2)
    return r
