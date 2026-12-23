# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MATHIEU'S FUNCTIONS AND THE SPHEROIDAL WAVE FUNCTIONS of real arguments over binary64 words (lane w766a, 2026-12-23), one
body for the host loop and every kernel.

A solution is an eigenvector of a symmetric tridiagonal matrix: ce_m and se_m in their Fourier series (DLMF 28.4), the
spheroidal functions of order m in the normalized associated Legendre functions (30.8). Its characteristic value is the
eigenvalue, found as a Gauss node is (core/special_orth_d64.mojo `_halve`: Sturm's count, halved to float64's resolution). Its
coefficients are one pass over the matrix from each end to the row where they are largest or begin to fall, the direction in
which each recurrence is stable, and the sums with the basis functions are made on the way (`_two_ways`): no table is kept.

  sx_mathieu_value   a_m(q), b_m(q), any real q
  sx_mathieu         ce_m(x, q), se_m(x, q) and the derivative in x (radians), x in degrees, normalized to int_0^(2 pi) y^2 = pi
                     and to ce_m(0) > 0, se_m'(0) > 0 (28.2(vi)); the sign is taken at x = 0 for q < 0 and, from the zeros
                     between, at pi / 2 for q > 0, where the function is large
  sx_spheroidal_value   the characteristic value lambda of (1 - x^2) y'' - 2 x y' + (lambda - c^2 x^2 - m^2 / (1 - x^2)) y = 0
                     (oblate: -c^2 for c^2)
  sx_spheroidal_angle   S_mn(c, x), |x| < 1, and its derivative, in C. Flammer's normalization: S(0) = P_n^m(0), or S'(0) =
                     P_n^m'(0) for an odd n - m, without the phase (-1)^m, as SciPy's
  sx_spheroidal_radial  R_mn^(1)(c, x) and its derivative by the sum over spherical Bessel functions (30.11.3)

THE CAPS: the matrix has the rows its solution needs, half the root of m^2 + 7 q (of n^2 + 2 c^2) and forty more, at most
10^6 for a Mathieu value and 2000 for a spheroidal function (n and c to 1000); NaN past them. No state, no allocation, no
launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dge, dgt, disnan,
    dle, dlt, dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from core.special_bessel_more_d64 import sx_spherical, BD_J
from core.special_d64 import sd_gammaln_pub, _sd_is_inf, _sd_is_integer
from core.special_elem_d64 import sx_cosdg, sx_sindg
from core.special_legendre_d64 import sphere_start, sphere_step, sphere_value
from core.special_orth_d64 import (
    wave_order, WAVE_CE_EVEN, WAVE_CE_ODD, WAVE_EVEN, WAVE_ODD, WAVE_SE_EVEN, WAVE_SE_ODD, _diagonal, _halve, _square,
)
from core.special_poly_d64 import px_is_degree

comptime Pair = SIMD[DType.uint64, 2]
comptime Four = SIMD[DType.uint64, 4]

comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _SEVEN = bitcast[DType.uint64](Float64(7.0))
comptime _THOUSAND = bitcast[DType.uint64](Float64(1000.0))
comptime _ROWS_MAX = bitcast[DType.uint64](Float64(1.0e6))
comptime _ROOT_HALF = bitcast[DType.uint64](Float64(0.7071067811865476))
#: below it q is 0 to every word of the answer
comptime _NOTHING = bitcast[DType.uint64](Float64(1.0e-100))
#: a coefficient past it is made 1 and the sums with it
comptime _LARGE = bitcast[DType.uint64](Float64(1.0e10))

#: what `_two_ways` sums the coefficients with
comptime _TASK_MATHIEU = 0
comptime _TASK_ANGLE = 1
comptime _TASK_RADIAL = 2


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


# ---------------------------------------------------------------- the coefficients and their sums


def _on_sphere(l: Int, m: Int, x: D64, s: D64) -> Pair:
    """The orthonormal functions of the degrees l and l - 1 and the order m >= 0 at cos = x, sin = s."""
    if l < m:
        return Pair(D64_ZERO, D64_ZERO)
    var state = sphere_start(m, s)
    var before = D64_ZERO
    for k in range(m + 1, l + 1):  # small-loop(the degrees of one scalar: at most some thousand)
        if k == l:
            before = sphere_value(state, m)
        state = sphere_step(state, k, m, x)
    return Pair(sphere_value(state, m), before)


@always_inline
def _sphere_slope(l: Int, m: Int, x: D64, own: D64, before: D64) -> D64:
    """The derivative in x: (1 - x^2) P_l' = -l x P_l + sqrt((2 l + 1)(l^2 - m^2) / (2 l - 1)) P_l-1 of the normalized ones."""
    var top = dmul(dfrom_int(2 * l + 1), dfrom_int(l * l - m * m))
    var lift = dmul(dsqrt(ddiv(top, dfrom_int(2 * l - 1))), before) if l > m else D64_ZERO
    var square = dmul(dsub(D64_ONE, x), dadd(D64_ONE, x))
    return ddiv(dsub(lift, dmul(dmul(dfrom_int(l), x), own)), square)


def _basis[TASK: Int, KIND: Int](k: Int, index: Int, a: D64, b: D64, x: D64, c: D64) -> Four:
    """(f, f', g, 0) of row k: its basis function at x and the derivative, and its part in the sum that fixes the size or the
    sign."""
    comptime if TASK == _TASK_MATHIEU:
        var r = wave_order[KIND](k, 0)
        var order = dfrom_int(r)
        var angle = dmul(order, x)
        var far = dgt(a, D64_ZERO)  # the sign is taken at pi / 2
        var alternates = far and (k & 1) != 0
        comptime if KIND == WAVE_CE_EVEN or KIND == WAVE_CE_ODD:
            var weight = order if KIND == WAVE_CE_ODD and far else D64_ONE
            var f = sx_cosdg(angle)
            var f1 = dneg(dmul(order, sx_sindg(angle)))
            if r == 0:  # the symmetric matrix holds sqrt(2) A_0
                f = _ROOT_HALF
                f1 = D64_ZERO
                weight = _ROOT_HALF
            return Four(f, f1, _signed(weight, alternates), D64_ZERO)
        else:
            var weight = D64_ONE if KIND == WAVE_SE_ODD and far else order
            return Four(sx_sindg(angle), dmul(order, sx_cosdg(angle)), _signed(weight, alternates), D64_ZERO)
    else:
        var m = dto_int(b)
        var l = wave_order[KIND](k, m)
        comptime if TASK == _TASK_ANGLE:
            var s = dsqrt(dmul(dsub(D64_ONE, x), dadd(D64_ONE, x)))
            var here = _on_sphere(l, m, x, s)
            var zero = _on_sphere(l, m, D64_ZERO, D64_ONE)
            var g = zero[0]
            comptime if KIND == WAVE_ODD:
                g = _sphere_slope(l, m, D64_ZERO, zero[0], zero[1])
            return Four(here[0], _sphere_slope(l, m, x, here[0], here[1]), g, D64_ZERO)
        else:
            # sqrt((2 l + 1) (l + m)! / (l - m)!), over its factorials at row `index` (they leave every ratio)
            var n = wave_order[KIND](index, m)
            var level = D64_ZERO
            if m > 0:
                level = dsub(sd_gammaln_pub(dfrom_int(l + m + 1)), sd_gammaln_pub(dfrom_int(l - m + 1)))
                level = dsub(level, dsub(sd_gammaln_pub(dfrom_int(n + m + 1)), sd_gammaln_pub(dfrom_int(n - m + 1))))
            var g = dmul(dsqrt(dfrom_int(2 * l + 1)), dexp(dmul(D64_HALF, level)))
            var turned = _signed(g, ((k - index) & 1) != 0)
            var order = dfrom_int(l)
            var at = dmul(c, x)
            if deq(x, D64_ZERO):
                # j_l(c x) / x^m at 0: c^m / (2 m + 1)!! for l = m, and for l = m + 1 that much of the derivative
                if l > m + 1:
                    return Four(D64_ZERO, D64_ZERO, g, D64_ZERO)
                var lead = D64_ONE
                for j in range(1, l + 1):  # small-loop(the order's factors: at most 1001)
                    lead = dmul(lead, ddiv(c, dfrom_int(2 * j + 1)))
                lead = dmul(turned, lead)
                if l == m:
                    return Four(lead, D64_ZERO, g, D64_ZERO)
                return Four(D64_ZERO, lead, g, D64_ZERO)
            return Four(dmul(turned, sx_spherical[BD_J](order, at, D64_ZERO)),
                        dmul(turned, dmul(c, sx_spherical[BD_J](order, at, D64_ONE))), g, D64_ZERO)


@always_inline
def _side[KIND: Int](k: Int, a: D64, b: D64) -> D64:
    """The entry between the rows k - 1 and k, k >= 1: of a's sign."""
    return _signed(dsqrt(_square[KIND](k, a, b)), dlt(a, D64_ZERO))


def _two_ways[TASK: Int, KIND: Int](rows: Int, index: Int, a: D64, b: D64, value: D64, x: D64, c: D64) -> Four:
    """(sum v_k f_k, sum v_k f_k', sum v_k g_k, sum v_k^2) of the eigenvector v of `value`, eigenvalue number `index`, up to one
    common factor."""
    # the last row the coefficients do not fall from
    var join = index
    var edge = dadd(value, dabs(a))
    while join + 1 < rows - 2 and dle(_diagonal[KIND](join + 1, a, b), edge):  # small-loop(the rows of one matrix)
        join += 1
    var low = Four(D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)
    var before = D64_ZERO
    var here = D64_ONE
    var side = D64_ZERO
    for k in range(join + 1):  # small-loop(the rows up to the join)
        if k > 0:
            var ahead = _side[KIND](k, a, b)
            var next = dsub(dmul(dsub(value, _diagonal[KIND](k - 1, a, b)), here), dmul(side, before))
            before = here
            here = ddiv(next, ahead)
            side = ahead
            if dgt(dabs(here), _LARGE):
                var shrink = ddiv(D64_ONE, dabs(here))
                here = dmul(here, shrink)
                before = dmul(before, shrink)
                low = Four(dmul(low[0], shrink), dmul(low[1], shrink), dmul(low[2], shrink),
                           dmul(dmul(low[3], shrink), shrink))
        var f = _basis[TASK, KIND](k, index, a, b, x, c)
        low = Four(dadd(low[0], dmul(here, f[0])), dadd(low[1], dmul(here, f[1])), dadd(low[2], dmul(here, f[2])),
                   dadd(low[3], dmul(here, here)))
    var high = Four(D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)
    var above = D64_ZERO
    var own = D64_ONE
    side = D64_ZERO
    for k in range(rows - 1, max(join, 1) - 1, -1):  # small-loop(the rows down to the join, and one step past it)
        # `own` is the entry of row k, `above` that of k + 1
        if k > join:
            var f = _basis[TASK, KIND](k, index, a, b, x, c)
            high = Four(dadd(high[0], dmul(own, f[0])), dadd(high[1], dmul(own, f[1])), dadd(high[2], dmul(own, f[2])),
                        dadd(high[3], dmul(own, own)))
        var ahead = _side[KIND](k, a, b)
        var next = dsub(dmul(dsub(value, _diagonal[KIND](k, a, b)), own), dmul(side, above))
        above = own
        own = ddiv(next, ahead)
        side = ahead
        if dgt(dabs(own), _LARGE):
            var shrink = ddiv(D64_ONE, dabs(own))
            own = dmul(own, shrink)
            above = dmul(above, shrink)
            high = Four(dmul(high[0], shrink), dmul(high[1], shrink), dmul(high[2], shrink),
                        dmul(dmul(high[3], shrink), shrink))
    # after the loop `above` is the entry of the join (row 1 where the join is row 0, whose entry is `own`), `own` the one before
    var fit: D64
    if join == 0:
        fit = ddiv(here, own)
    elif dge(dabs(here), dabs(before)):
        fit = ddiv(here, above)
    else:
        fit = ddiv(before, own)
    return Four(dadd(low[0], dmul(fit, high[0])), dadd(low[1], dmul(fit, high[1])), dadd(low[2], dmul(fit, high[2])),
                dadd(low[3], dmul(dmul(fit, fit), high[3])))


# ---------------------------------------------------------------- Mathieu


@always_inline
def _mathieu_rows(m: D64, q: D64) -> Int:
    """The matrix's rows for order m; 0 past the cap."""
    var need = dadd(dmul(D64_HALF, dsqrt(dadd(dmul(m, m), dmul(_SEVEN, dabs(q))))), dfrom_int(40))
    return dto_int(need) if dle(need, _ROWS_MAX) else 0


@always_inline
def _eigenvalue[KIND: Int](rows: Int, index: Int, m: D64, q: D64) -> D64:
    """The matrix is its diagonal and a part of norm below 2 sqrt(2) |q|: the bracket."""
    var square = dmul(m, m)
    var reach = dadd(dmul(_THREE, dabs(q)), D64_ONE)
    return _halve[KIND](rows, index, q, D64_ZERO, dsub(square, reach), dadd(square, reach))


@always_inline
def _mathieu_bad(m: D64, q: D64, second: Bool) -> Bool:
    """No order of ce (se: `second`), or a q the matrix cannot hold."""
    return (disnan(q) or _sd_is_inf(q) or not px_is_degree(m) or dlt(m, D64_ONE if second else D64_ZERO))


def _mathieu_eigen(m: D64, q: D64, second: Bool, rows: Int) -> D64:
    var order = dto_int(m)
    if deq(q, D64_ZERO):
        return dmul(m, m)
    if (order & 1) != 0:
        if second:
            return _eigenvalue[WAVE_SE_ODD](rows, order >> 1, m, q)
        return _eigenvalue[WAVE_CE_ODD](rows, order >> 1, m, q)
    if second:
        return _eigenvalue[WAVE_SE_EVEN](rows, (order >> 1) - 1, m, q)
    return _eigenvalue[WAVE_CE_EVEN](rows, order >> 1, m, q)


def sx_mathieu_value(m: D64, q: D64, second: D64) -> D64:
    """a_m(q), or b_m(q) (`second` not 0), of a whole order m >= 0 (b: >= 1); NaN for another."""
    var odd = not deq(second, D64_ZERO)
    if _mathieu_bad(m, q, odd):
        return D64_NAN
    var rows = _mathieu_rows(m, q)
    return _mathieu_eigen(m, q, odd, rows) if rows > 0 else D64_NAN


@always_inline
def _mathieu_sum[KIND: Int](rows: Int, index: Int, q: D64, value: D64, x: D64) -> Pair:
    var r = _two_ways[_TASK_MATHIEU, KIND](rows, index, q, D64_ZERO, value, x, D64_ZERO)
    var size = dsqrt(r[3])
    # at 0 the sum is positive; at pi / 2 it has changed its sign at each of the `index` zeros between
    var turned = dlt(r[2], D64_ZERO) != (dgt(q, D64_ZERO) and (index & 1) != 0)
    return Pair(_signed(ddiv(r[0], size), turned), _signed(ddiv(r[1], size), turned))


def sx_mathieu(m: D64, q: D64, x: D64, second: D64) -> Pair:
    """(y, y') of ce_m, or of se_m (`second` not 0), at x degrees (module note). NaN for an m that is no order, for an infinite
    x and for NaN."""
    var odd = not deq(second, D64_ZERO)
    if _mathieu_bad(m, q, odd) or disnan(x) or _sd_is_inf(x):
        return Pair(D64_NAN, D64_NAN)
    var order = dto_int(m)
    if dlt(dabs(q), _NOTHING):
        var angle = dmul(m, x)
        if odd:
            return Pair(sx_sindg(angle), dmul(m, sx_cosdg(angle)))
        if order == 0:
            return Pair(_ROOT_HALF, D64_ZERO)
        return Pair(sx_cosdg(angle), dneg(dmul(m, sx_sindg(angle))))
    var rows = _mathieu_rows(m, q)
    if rows == 0:
        return Pair(D64_NAN, D64_NAN)
    var value = _mathieu_eigen(m, q, odd, rows)
    if (order & 1) != 0:
        if odd:
            return _mathieu_sum[WAVE_SE_ODD](rows, order >> 1, q, value, x)
        return _mathieu_sum[WAVE_CE_ODD](rows, order >> 1, q, value, x)
    if odd:
        return _mathieu_sum[WAVE_SE_EVEN](rows, (order >> 1) - 1, q, value, x)
    return _mathieu_sum[WAVE_CE_EVEN](rows, order >> 1, q, value, x)


# ---------------------------------------------------------------- spheroidal


@always_inline
def _spheroidal_bad(m: D64, n: D64, c: D64) -> Bool:
    return (not _sd_is_integer(m) or not _sd_is_integer(n) or dlt(m, D64_ZERO) or dlt(n, m) or not dle(n, _THOUSAND)
            or not dle(dabs(c), _THOUSAND))


@always_inline
def _spheroidal_rows(n: D64, m: D64, square: D64) -> Int:
    var need = dadd(dmul(D64_HALF, dsqrt(dadd(dmul(n, n), dmul(D64_TWO, dabs(square))))), dfrom_int(40))
    return dto_int(need)


@always_inline
def _spheroidal_eigen[KIND: Int](rows: Int, index: Int, n: D64, m: D64, square: D64) -> D64:
    """x^2 is between 0 and 1: the eigenvalue between n (n + 1) and that plus c^2."""
    var own = dmul(n, dadd(n, D64_ONE))
    var other = dadd(own, square)
    var up = dge(square, D64_ZERO)
    var lo = dsub(own if up else other, D64_ONE)
    var hi = dadd(other if up else own, D64_ONE)
    return _halve[KIND](rows, index, square, m, lo, hi)


@always_inline
def _parameter(c: D64, oblate: Bool) -> D64:
    return _signed(dmul(c, c), oblate)


def sx_spheroidal_value(m: D64, n: D64, c: D64, oblate: Bool) -> D64:
    """The characteristic value of order m and degree n, whole numbers with 0 <= m <= n <= 1000 (NaN for others), |c| <=
    1000."""
    if _spheroidal_bad(m, n, c):
        return D64_NAN
    var square = _parameter(c, oblate)
    if deq(square, D64_ZERO):
        return dmul(n, dadd(n, D64_ONE))
    var rows = _spheroidal_rows(n, m, square)
    var gap = dto_int(dsub(n, m))
    if (gap & 1) == 0:
        return _spheroidal_eigen[WAVE_EVEN](rows, gap >> 1, n, m, square)
    return _spheroidal_eigen[WAVE_ODD](rows, gap >> 1, n, m, square)


def _at_middle(m: Int, index: Int, odd: Bool) -> D64:
    """P_n^m(0) of n = m + 2 `index`, or P_n^m'(0) of n = m + 2 `index` + 1 (`odd`), without the phase (-1)^m: (-1)^index
    (n + m - 1)!! / (n - m)!!, or (n + m)!! / (n - m - 1)!!."""
    var extra = 1 if odd else 0
    var r = D64_ONE
    for j in range(1, m + extra + 1):  # small-loop(the order's factors: at most 1001)
        r = dmul(r, dfrom_int(2 * j - 1))
    for j in range(1, index + 1):  # small-loop(the degree's: at most 500)
        r = dmul(r, ddiv(dfrom_int(2 * m + 2 * j - 1 + 2 * extra), dfrom_int(2 * j)))
    return _signed(r, (index & 1) != 0)


def sx_spheroidal_angle(m: D64, n: D64, c: D64, x: D64, oblate: Bool) -> Pair:
    """(S_mn(c, x), its derivative), |x| < 1 (NaN beyond)."""
    if _spheroidal_bad(m, n, c) or not dlt(dabs(x), D64_ONE):
        return Pair(D64_NAN, D64_NAN)
    var square = _parameter(c, oblate)
    if dlt(dabs(square), _NOTHING):
        square = _signed(_NOTHING, oblate)
    var rows = _spheroidal_rows(n, m, square)
    var gap = dto_int(dsub(n, m))
    var index = gap >> 1
    var odd = (gap & 1) != 0
    var r: Four
    if odd:
        var value = _spheroidal_eigen[WAVE_ODD](rows, index, n, m, square)
        r = _two_ways[_TASK_ANGLE, WAVE_ODD](rows, index, square, m, value, x, c)
    else:
        var value = _spheroidal_eigen[WAVE_EVEN](rows, index, n, m, square)
        r = _two_ways[_TASK_ANGLE, WAVE_EVEN](rows, index, square, m, value, x, c)
    var size = ddiv(_at_middle(dto_int(m), index, odd), r[2])
    return Pair(dmul(r[0], size), dmul(r[1], size))


def sx_spheroidal_radial(m: D64, n: D64, c: D64, x: D64, oblate: Bool) -> Pair:
    """(R_mn^(1)(c, x), its derivative): prolate for x > 1, oblate for x >= 0, NaN elsewhere."""
    if _spheroidal_bad(m, n, c) or disnan(x) or _sd_is_inf(x):
        return Pair(D64_NAN, D64_NAN)
    if dlt(x, D64_ZERO) or (not oblate and not dgt(x, D64_ONE)):
        return Pair(D64_NAN, D64_NAN)
    var square = _parameter(c, oblate)
    if dlt(dabs(square), _NOTHING):
        square = _signed(_NOTHING, oblate)
    var rows = _spheroidal_rows(n, m, square)
    var gap = dto_int(dsub(n, m))
    var index = gap >> 1
    var r: Four
    if (gap & 1) != 0:
        var value = _spheroidal_eigen[WAVE_ODD](rows, index, n, m, square)
        r = _two_ways[_TASK_RADIAL, WAVE_ODD](rows, index, square, m, value, x, c)
    else:
        var value = _spheroidal_eigen[WAVE_EVEN](rows, index, n, m, square)
        r = _two_ways[_TASK_RADIAL, WAVE_EVEN](rows, index, square, m, value, x, c)
    var y = ddiv(r[0], r[2])
    var slope = ddiv(r[1], r[2])
    if deq(m, D64_ZERO) or deq(x, D64_ZERO):  # (at 0 the basis has the factor x^-m in it, and (1 + x^2)^(m/2) is 1)
        return Pair(y, slope)
    # times ((x^2 -+ 1) / x^2)^(m/2), whose logarithm has the derivative +- m / (x (x^2 -+ 1))
    var inside = dadd(dmul(x, x), D64_ONE) if oblate else dmul(dsub(x, D64_ONE), dadd(x, D64_ONE))
    var lift = dpow(dsqrt(ddiv(ddiv(inside, x), x)), m)
    var steep = _signed(ddiv(ddiv(m, x), inside), oblate)
    return Pair(dmul(lift, y), dmul(lift, dadd(slope, dmul(steep, y))))
