# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ASSOCIATED LEGENDRE FUNCTIONS AND SPHERICAL HARMONICS over binary64 words (lane w766, 2026-12-23), one body each for the
host loop and every kernel. The Condon-Shortley phase (-1)^m is in all of them, as in SciPy.

THE STEP FORM (lane w766a). An `_all` function answers every degree at one point, and a recurrence in the degree passes
through all of them: the bodies here are one step of it and the values made from its states, and the walk over the degrees is
core/special_elem_wide.mojo's, one pass for all the degrees and all the derivatives it answers.

  the sphere         the functions orthonormal on it, of whole n and m: from the closed form at n = m upward in the degree,
                     the stable direction, with the size kept apart (so a sin^m that has left float64's range comes back into
                     it); their derivatives in the angle by the ladder of orders m - 1 and m + 1, which is regular at the
                     poles
  in the argument    P_n^m(z) and its derivatives in z: (1 - z^2)^(m/2) or (z^2 - 1)^(m/2) times the m-th derivative of P_n,
                     (2 m - 1)!! C_(n - m)^(m + 1/2)(z), Gegenbauer's polynomial of core/special_poly_d64.mojo
  sx_lpmv            P_v^m(x), |x| <= 1, of a real degree: for a fractional one through 2F1 (DLMF 14.3.4)
  second_*           Q_n(z) of a real z, the second solution (DLMF 14.2(ii)): on the cut, and beside it while the degrees
                     are few, upward from Q_0 and Q_1; farther outside downward by the ratios Q_n / Q_n-1 (W. Gautschi's
                     continued fraction), the stable directions

THE CAPS: one step a degree and one an order, to 10^6 (NaN past them). No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, disnan, dlt,
    dmul, dneg, dsqrt, dsub, dto_int,
)
from core.special_d64 import sd_log1p_core, _sd_is_inf, _sd_is_integer, _zd_ipow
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


def sphere_start(m: Int, s: D64) -> SIMD[DType.uint64, 4]:
    """The state of degree n = m >= 0 of the orthonormal functions of order m at sin = s: (the value, that of the degree
    before, 1 / a of the degree before, the count of 2^512 taken out)."""
    var here = _START
    var taken = 0
    for k in range(1, m + 1):  # small-loop(the orders of one scalar: at most 10^6)
        here = dneg(dmul(dmul(here, dsqrt(ddiv(dfrom_int(2 * k + 1), dfrom_int(2 * k)))), s))
        if dlt(dabs(here), _UNDER):
            if deq(here, D64_ZERO):
                break
            here = dmul(here, _UP)
            taken -= 1
    return SIMD[DType.uint64, 4](here, D64_ZERO, D64_ZERO, dfrom_int(taken))


@always_inline
def sphere_step(state: SIMD[DType.uint64, 4], k: Int, m: Int, x: D64) -> SIMD[DType.uint64, 4]:
    """The state of degree k > m from that of k - 1, at cos = x."""
    var top = dmul(dfrom_int(2 * k - 1), dfrom_int(2 * k + 1))
    var a = dsqrt(ddiv(top, dmul(dfrom_int(k - m), dfrom_int(k + m))))
    var next = dmul(a, dsub(dmul(x, state[0]), dmul(state[2], state[1])))
    var inverse = ddiv(D64_ONE, a)
    if dgt(dabs(next), _PAST):
        return SIMD[DType.uint64, 4](dmul(next, _DOWN), dmul(state[0], _DOWN), inverse, dadd(state[3], D64_ONE))
    return SIMD[DType.uint64, 4](next, state[0], inverse, state[3])


@always_inline
def sphere_value(state: SIMD[DType.uint64, 4], m: Int) -> D64:
    """The function of order m, of either sign, from the state of order |m|."""
    return _signed(px_grown(state[0], dto_int(state[3])), m < 0 and (m & 1) != 0)


@always_inline
def _ladder(n: Int, m: Int) -> D64:
    """sqrt((n - m)(n + m + 1)), from order m to m + 1; 0 outside -n <= m <= n."""
    if m > n or m < -n - 1:
        return D64_ZERO
    return dsqrt(dmul(dfrom_int(n - m), dfrom_int(n + m + 1)))


@always_inline
def sphere_slope(n: Int, m: Int, before: D64, after: D64) -> D64:
    """The derivative in the angle of the function of degree n and order m, from those of the orders m - 1 and m + 1."""
    return dmul(D64_HALF, dsub(dmul(_ladder(n, m), after), dmul(_ladder(n, m - 1), before)))


@always_inline
def sphere_bend(n: Int, m: Int, before: D64, here: D64, after: D64) -> D64:
    """The second derivative, from the orders m - 2, m and m + 2."""
    var up = _ladder(n, m)
    var down = _ladder(n, m - 1)
    var middle = dadd(dmul(up, up), dmul(down, down))
    var far = dadd(dmul(dmul(up, _ladder(n, m + 1)), after), dmul(dmul(down, _ladder(n, m - 2)), before))
    return dmul(_QUARTER, dsub(far, dmul(middle, here)))


# ---------------------------------------------------------------- in the argument


def half_power(s: D64, q: Int) -> D64:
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


def assoc_scale(n: Int, m: Int, below: Bool, normalized: Bool) -> D64:
    """The factor of C_(n - m)^(m + 1/2) in P_n^m, 0 <= m <= n: (2 m - 1)!!, times (n - m)! / (n + m)! for the order -m
    (`below`), or `normalized` times sqrt((n + 1/2)(n - m)! / (n + m)!); factor by factor."""
    var scale = dsqrt(dadd(dfrom_int(n), D64_HALF)) if normalized else D64_ONE
    for j in range(1, m + 1):  # small-loop(the orders of one scalar: at most 10^6)
        scale = dmul(scale, dfrom_int(2 * j - 1))
        if normalized or below:
            var pair = dmul(dfrom_int(n - m + 2 * j - 1), dfrom_int(n - m + 2 * j))
            scale = ddiv(scale, dsqrt(pair) if normalized else pair)
    return scale


@always_inline
def assoc_scale_step(scale: D64, n: Int, m: Int, below: Bool, normalized: Bool) -> D64:
    """`assoc_scale` of degree n > m from that of n - 1."""
    if normalized:
        var rise = dmul(dfrom_int(n - m), dfrom_int(2 * n + 1))
        return dmul(scale, dsqrt(ddiv(rise, dmul(dfrom_int(n + m), dfrom_int(2 * n - 1)))))
    return ddiv(dmul(scale, dfrom_int(n - m)), dfrom_int(n + m)) if below else scale


@always_inline
def assoc_slope(m: Int, half_slope: D64, power: D64, power2: D64, value: D64, first: D64) -> D64:
    """The derivative in z of s^(m/2) C(z): `half_slope` s' / 2, `power` and `power2` s^(m/2) and s^(m/2 - 1), `value` and
    `first` C and C'."""
    var r = dmul(power, first)
    if m > 0:
        r = dadd(r, dmul(dmul(dfrom_int(m), half_slope), dmul(power2, value)))
    return r


@always_inline
def assoc_bend(m: Int, z: D64, half_slope: D64, power: D64, power2: D64, power4: D64, value: D64, first: D64,
               second: D64, outside: Bool) -> D64:
    """The second derivative, `power4` s^(m/2 - 2) and `second` C''; s = z^2 - 1 where `outside`, else 1 - z^2."""
    var mm = dfrom_int(m)
    var r = dmul(power, second)
    if m > 0:
        r = dadd(r, dmul(dmul(dmul(D64_TWO, mm), half_slope), dmul(power2, first)))
        r = dadd(r, dmul(_signed(mm, not outside), dmul(power2, value)))
    if m > 0 and m != 2:
        r = dadd(r, dmul(dmul(dfrom_int(m * (m - 2)), dmul(z, z)), dmul(power4, value)))
    return r


# ---------------------------------------------------------------- the second kind


def second_first(x: D64) -> D64:
    """Q_0(x) = log|(1 + x) / (1 - x)| / 2 of a finite x >= 0 that is not 1."""
    if dlt(x, D64_ONE):
        return dmul(D64_HALF, sd_log1p_core(ddiv(dmul(D64_TWO, x), dsub(D64_ONE, x))))
    return dmul(D64_HALF, sd_log1p_core(ddiv(D64_TWO, dsub(x, D64_ONE))))


@always_inline
def second_spread(x: D64) -> D64:
    """The t with x = cosh(t), x > 1: Q_n falls like exp(-n t)."""
    var rise = dsub(x, D64_ONE)
    return sd_log1p_core(dadd(rise, dmul(dsqrt(rise), dsqrt(dadd(x, D64_ONE)))))


@always_inline
def second_slope(n: Int, x: D64, here: D64, before: D64) -> D64:
    """Q_n'(x) from Q_n and Q_n-1 (n = 0: 1 / (1 - x^2))."""
    var square = dmul(dsub(x, D64_ONE), dadd(x, D64_ONE))
    if n == 0:
        return ddiv(dneg(D64_ONE), square)
    return ddiv(dmul(dfrom_int(n), dsub(dmul(x, here), before)), square)


@always_inline
def second_ratio(n: Int, x: D64, above: D64) -> D64:
    """Q_n / Q_n-1 from Q_n+1 / Q_n, n >= 1."""
    return ddiv(dfrom_int(n), dsub(dmul(dfrom_int(2 * n + 1), x), dmul(dfrom_int(n + 1), above)))


def sx_lpmv(m_word: D64, v_in: D64, x: D64) -> D64:
    """P_v^m(x) on [-1, 1] of a whole order m (NaN for another) and a real degree v, P_-v-1 = P_v."""
    if disnan(v_in) or disnan(x) or _sd_is_inf(v_in) or not px_is_degree(m_word) or dgt(dabs(x), D64_ONE):
        return D64_NAN
    var v = dsub(dneg(v_in), D64_ONE) if dlt(v_in, dneg(D64_HALF)) else v_in
    var signed_m = dto_int(m_word)
    var m = -signed_m if signed_m < 0 else signed_m
    var above = dsub(D64_ONE, x)
    var below = dadd(D64_ONE, x)
    var power = half_power(dmul(above, below), m)
    var negative = signed_m > 0 and (m & 1) != 0
    if _sd_is_integer(v):
        if not px_is_degree(v):
            return D64_NAN
        var n = dto_int(v)
        if m > n:
            return D64_ZERO
        var scale = _signed(assoc_scale(n, m, signed_m < 0, False), negative)
        return dmul(scale, dmul(power, px_gegenbauer(n - m, dadd(dfrom_int(m), D64_HALF), x)))
    var scale = D64_ONE
    for j in range(1, m + 1):  # small-loop(the orders of one scalar: at most 10^6)
        var at = dfrom_int(j)
        if signed_m > 0:
            scale = dmul(scale, dmul(dadd(v, at), dadd(dsub(v, at), D64_ONE)))
        scale = ddiv(scale, dmul(D64_TWO, at))
    var mm = dfrom_int(m)
    var ratio = sx_hyp2f1_at(
        dsub(mm, v), dadd(dadd(mm, v), D64_ONE), dadd(mm, D64_ONE), dmul(D64_HALF, above), dmul(D64_HALF, below))
    return dmul(dmul(_signed(scale, negative), power), ratio)
