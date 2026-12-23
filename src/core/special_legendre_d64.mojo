# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ASSOCIATED LEGENDRE FUNCTIONS AND SPHERICAL HARMONICS over binary64 words (lane w766, 2026-12-23), one body each for the
host loop and every kernel. The Condon-Shortley phase (-1)^m is in all of them, as in SciPy.

  sx_sph_legendre    the functions orthonormal on the sphere, of whole n and m: from the closed form at n = m upward in the
                     degree, the stable direction, with the size kept apart (so a sin^m that has left float64's range comes
                     back into it); their derivatives in the angle by the ladder of orders m - 1 and m + 1, which is regular at
                     the poles
  sx_assoc_legendre  P_n^m(z) and its derivatives in z: (1 - z^2)^(m/2) or (z^2 - 1)^(m/2) times the m-th derivative of P_n,
                     (2 m - 1)!! C_(n - m)^(m + 1/2)(z), Gegenbauer's polynomial of core/special_poly_d64.mojo
  sx_lpmv            P_v^m(x), |x| <= 1, of a real degree: for a fractional one through 2F1 (DLMF 14.3.4)

THE CAPS: one step a degree and one an order, to 10^6 (NaN past them). No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, disnan, dlt,
    dmul, dneg, dsqrt, dsub, dto_int,
)
from core.special_d64 import _sd_is_inf, _sd_is_integer, _zd_ipow
from core.special_elem_d64 import sx_sincos
from core.special_gamma_d64 import sx_is_odd
from core.special_hyper_d64 import sx_hyp2f1_at
from core.special_poly_d64 import px_gegenbauer, px_grown, px_is_degree

#: 1 / sqrt(4 pi)
comptime _START = bitcast[DType.uint64](Float64(0.28209479177387814))
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
#: 2^600, 2^-600, 2^512 and 2^-512
comptime _PAST = UInt64(0x6570000000000000)
comptime _UNDER = UInt64(0x1A70000000000000)
comptime _UP = UInt64(0x5FF0000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


# ---------------------------------------------------------------- on the sphere


def _on_sphere(n: Int, m_in: Int, x: D64, s: D64) -> D64:
    """The orthonormal function of degree n >= 0 and order m at x = cos, s = sin of the angle; 0 for |m| > n."""
    var m = -m_in if m_in < 0 else m_in
    if m > n:
        return D64_ZERO
    var here = _START
    var taken = 0
    for k in range(1, m + 1):  # small-loop(the orders of one scalar: at most 10^6)
        here = dneg(dmul(dmul(here, dsqrt(ddiv(dfrom_int(2 * k + 1), dfrom_int(2 * k)))), s))
        if dlt(dabs(here), _UNDER):
            if deq(here, D64_ZERO):
                return here
            here = dmul(here, _UP)
            taken -= 1
    var before = D64_ZERO
    var inverse = D64_ZERO  # 1 / a of the degree before
    for k in range(m + 1, n + 1):  # small-loop(the degrees of one scalar: at most 10^6)
        var top = dmul(dfrom_int(2 * k - 1), dfrom_int(2 * k + 1))
        var a = dsqrt(ddiv(top, dmul(dfrom_int(k - m), dfrom_int(k + m))))
        var next = dmul(a, dsub(dmul(x, here), dmul(inverse, before)))
        before = here
        here = next
        inverse = ddiv(D64_ONE, a)
        if dgt(dabs(here), _PAST):
            here = dmul(here, _DOWN)
            before = dmul(before, _DOWN)
            taken += 1
    return _signed(px_grown(here, taken), m_in < 0 and (m & 1) != 0)


@always_inline
def _ladder(n: Int, m: Int) -> D64:
    """sqrt((n - m)(n + m + 1)), from order m to m + 1; 0 outside -n <= m <= n."""
    if m > n or m < -n - 1:
        return D64_ZERO
    return dsqrt(dmul(dfrom_int(n - m), dfrom_int(n + m + 1)))


def sx_sph_legendre(n_word: D64, m_word: D64, theta: D64, order: Int) -> D64:
    """The derivative of order `order` (0, 1 or 2) in theta of the orthonormal associated Legendre function of cos(theta),
    n >= 0 and m whole numbers (NaN for others)."""
    if disnan(theta) or not px_is_degree(n_word) or not px_is_degree(m_word) or dlt(n_word, D64_ZERO):
        return D64_NAN
    var n = dto_int(n_word)
    var m = dto_int(m_word)
    var wave = sx_sincos(theta)
    var x = wave[1]
    var s = wave[0]
    if order == 0:
        return _on_sphere(n, m, x, s)
    if m > n or m < -n:
        return D64_ZERO
    var up = _ladder(n, m)
    var down = _ladder(n, m - 1)
    if order == 1:
        return dmul(D64_HALF, dsub(dmul(up, _on_sphere(n, m + 1, x, s)), dmul(down, _on_sphere(n, m - 1, x, s))))
    var middle = dadd(dmul(up, up), dmul(down, down))
    var far = dadd(
        dmul(dmul(up, _ladder(n, m + 1)), _on_sphere(n, m + 2, x, s)),
        dmul(dmul(down, _ladder(n, m - 2)), _on_sphere(n, m - 2, x, s)),
    )
    return dmul(_QUARTER, dsub(far, dmul(middle, _on_sphere(n, m, x, s))))


def sx_sph_harm(n: D64, m: D64, theta: D64, phi: D64) -> SIMD[DType.uint64, 2]:
    """Y_n^m(theta, phi) = P(theta) exp(i m phi) as (real, imaginary); theta the polar angle."""
    var size = sx_sph_legendre(n, m, theta, 0)
    var wave = sx_sincos(dmul(m, phi))
    return SIMD[DType.uint64, 2](dmul(size, wave[1]), dmul(size, wave[0]))


# ---------------------------------------------------------------- in the argument


def _half_power(s: D64, q: Int) -> D64:
    """s^(q / 2): NaN for an odd q and s < 0."""
    if q == 0:
        return D64_ONE
    var size = -q if q < 0 else q
    var a = dabs(s)
    var whole = size // 2
    var r = _zd_ipow(a, whole) if whole > 0 else D64_ONE
    if (size & 1) != 0:
        if dlt(s, D64_ZERO):
            return D64_NAN
        r = dmul(r, dsqrt(a))
    r = _signed(r, dlt(s, D64_ZERO) and (whole & 1) != 0)
    return ddiv(D64_ONE, r) if q < 0 else r


def sx_assoc_legendre(n_word: D64, m_word: D64, z: D64, branch: D64, normalized: Bool, order: Int) -> D64:
    """The derivative of order `order` (0, 1 or 2) in z of P_n^m(z), n >= 0 and m whole numbers, on the cut |z| > 1 (`branch`
    2: the factor (-1)^m (1 - z^2)^(m/2)) or -1 < z < 1 (3: (z^2 - 1)^(m/2)); `normalized` times sqrt((2 n + 1)(n - m)! /
    (2 (n + m)!)). 0 for |m| > n; NaN where the power of a negative number is no real one, for another branch and for NaN."""
    if disnan(z) or not px_is_degree(n_word) or not px_is_degree(m_word) or dlt(n_word, D64_ZERO):
        return D64_NAN
    var outside = deq(branch, dfrom_int(3))
    if not outside and not deq(branch, D64_TWO):
        return D64_NAN
    var n = dto_int(n_word)
    var signed_m = dto_int(m_word)
    var m = -signed_m if signed_m < 0 else signed_m
    if m > n:
        return D64_ZERO
    # (2 m - 1)!! and what the order's sign and the norm ask of (n - m)! / (n + m)!, factor by factor
    var scale = dsqrt(dadd(n_word, D64_HALF)) if normalized else D64_ONE
    for j in range(1, m + 1):  # small-loop(the orders of one scalar: at most 10^6)
        scale = dmul(scale, dfrom_int(2 * j - 1))
        if normalized or signed_m < 0:
            var pair = dmul(dfrom_int(n - m + 2 * j - 1), dfrom_int(n - m + 2 * j))
            scale = ddiv(scale, dsqrt(pair) if normalized else pair)
    # order m has (-1)^m on the first branch; order -m has it only once more
    var odd = (m & 1) != 0
    var negative = odd and signed_m >= 0 and not outside
    var s = dmul(dsub(z, D64_ONE), dadd(z, D64_ONE))
    if not outside:
        s = dneg(s)
    var alpha = dadd(dfrom_int(m), D64_HALF)
    var value = px_gegenbauer(n - m, alpha, z)
    var power = _half_power(s, m)
    if order == 0:
        return dmul(_signed(scale, negative), dmul(power, value))
    var half_slope = z if outside else dneg(z)  # s' / 2
    var first = dmul(dfrom_int(2 * m + 1), px_gegenbauer(n - m - 1, dadd(alpha, D64_ONE), z))
    var mm = dfrom_int(m)
    if order == 1:
        var r = dmul(power, first)
        if m > 0:
            r = dadd(r, dmul(dmul(mm, half_slope), dmul(_half_power(s, m - 2), value)))
        return dmul(_signed(scale, negative), r)
    var second = dmul(
        dmul(dfrom_int(2 * m + 1), dfrom_int(2 * m + 3)), px_gegenbauer(n - m - 2, dadd(alpha, D64_TWO), z))
    var r = dmul(power, second)
    if m > 0:
        var below = _half_power(s, m - 2)
        r = dadd(r, dmul(dmul(dmul(D64_TWO, mm), half_slope), dmul(below, first)))
        r = dadd(r, dmul(_signed(mm, not outside), dmul(below, value)))
    if m > 0 and m != 2:
        r = dadd(r, dmul(dmul(dfrom_int(m * (m - 2)), dmul(z, z)), dmul(_half_power(s, m - 4), value)))
    return dmul(_signed(scale, negative), r)


def sx_lpmv(m_word: D64, v_in: D64, x: D64) -> D64:
    """P_v^m(x) on [-1, 1] of a whole order m (NaN for another) and a real degree v, P_-v-1 = P_v."""
    if disnan(v_in) or disnan(x) or _sd_is_inf(v_in) or not px_is_degree(m_word) or dgt(dabs(x), D64_ONE):
        return D64_NAN
    var v = dsub(dneg(v_in), D64_ONE) if dlt(v_in, dneg(D64_HALF)) else v_in
    if _sd_is_integer(v):
        return sx_assoc_legendre(v, m_word, x, D64_TWO, False, 0)
    var signed_m = dto_int(m_word)
    var m = -signed_m if signed_m < 0 else signed_m
    var scale = D64_ONE
    for j in range(1, m + 1):  # small-loop(the orders of one scalar: at most 10^6)
        var at = dfrom_int(j)
        if signed_m > 0:
            scale = dmul(scale, dmul(dadd(v, at), dadd(dsub(v, at), D64_ONE)))
        scale = ddiv(scale, dmul(D64_TWO, at))
    var above = dsub(D64_ONE, x)
    var below = dadd(D64_ONE, x)
    var mm = dfrom_int(m)
    var ratio = sx_hyp2f1_at(
        dsub(mm, v), dadd(dadd(mm, v), D64_ONE), dadd(mm, D64_ONE), dmul(D64_HALF, above), dmul(D64_HALF, below))
    return dmul(dmul(_signed(scale, signed_m > 0 and (m & 1) != 0), _half_power(dmul(above, below), m)), ratio)
