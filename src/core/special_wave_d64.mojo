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

  sx_spheroidal_second  R_mn^(2)(c, x) and its derivative: that sum over the spherical Bessel functions of the second kind from x
                     = max(4, sqrt n) on, where it loses nothing; nearer, Taylor steps of the equation inward from there, the
                     direction in which the second solution grows
  sx_mathieu_coefficient  a Fourier coefficient A or B of ce_m or se_m
  sx_mathieu_modified   Mc_m^(1) or Mc_m^(2), Ms_m^(1) or Ms_m^(2) of a real x and q >= 0 and the derivative: the sums of products of
                     two Bessel functions at sqrt(q) exp(-+x) (28.24.2 to 28.24.5, the first with J, the second with Y) over a
                     row s whose coefficient is not small
The functions with a characteristic value given take it for the matrix's own.

THE CAPS: the matrix has the rows its solution needs, half the root of m^2 + 7 q (of n^2 + 2 c^2) and forty more, at most
10^6 for a Mathieu value and 2000 for a spheroidal function (n and c to 1000); NaN past them. No state, no allocation, no
launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dge, dgt, disnan,
    dle, dlt, dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from core.special_bessel_d64 import sx_jv, sx_yv
from core.special_bessel_more_d64 import sx_spherical, BD_J, BD_Y
from core.special_d64 import sd_gammaln_pub, _sd_is_inf, _sd_is_integer
from core.special_elem_d64 import sx_cosdg, sx_sincos, sx_sindg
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
comptime _FIFTIETH = bitcast[DType.uint64](Float64(0.02))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
#: below it q is 0 to every word of the answer
comptime _NOTHING = bitcast[DType.uint64](Float64(1.0e-100))
#: a coefficient past it is made 1 and the sums with it
comptime _LARGE = bitcast[DType.uint64](Float64(1.0e10))
#: the scale and the cut of `_neumann`
comptime _1E100 = bitcast[DType.uint64](Float64(1.0e100))
comptime _1E200 = bitcast[DType.uint64](Float64(1.0e200))
#: 2^-55: a term this far below the sum adds nothing to it
comptime _TERM_STOP = UInt64(0x3C80000000000000)

#: what `_two_ways` sums the coefficients with
comptime _TASK_MATHIEU = 0
comptime _TASK_ANGLE = 1
comptime _TASK_RADIAL = 2
comptime _TASK_RADIAL_SECOND = 3
#: one row's coefficient, the row in `c`
comptime _TASK_ROW = 4
#: the modified Mathieu functions of the first and of the second kind, their row s in `c`
comptime _TASK_MODIFIED = 5
comptime _TASK_MODIFIED_SECOND = 6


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


@always_inline
def _sign_share[KIND: Int](k: Int, r: Int, q: D64) -> D64:
    """Row k's part (the harmonic r) in the sum whose sign is known: ce_m or se_m' at 0, or, for q > 0, whichever of the function
    and its slope is not 0 at pi / 2."""
    var far = dgt(q, D64_ZERO)
    var order = dfrom_int(r)
    var weight: D64
    comptime if KIND == WAVE_CE_EVEN or KIND == WAVE_CE_ODD:
        weight = order if KIND == WAVE_CE_ODD and far else D64_ONE
        if r == 0:  # the symmetric matrix holds sqrt(2) A_0
            weight = _ROOT_HALF
    else:
        weight = D64_ONE if KIND == WAVE_SE_ODD and far else order
    return _signed(weight, far and (k & 1) != 0)


@always_inline
def _bessel_pair[SECOND: Bool](order: D64, u: D64) -> Pair:
    """J, or Y (`SECOND`), of a whole order at u > 0, and u times its derivative."""
    comptime if SECOND:
        var here = sx_yv(order, u)
        if _sd_is_inf(here):
            return Pair(here, dneg(here))
        return Pair(here, dsub(dmul(order, here), dmul(u, sx_yv(dadd(order, D64_ONE), u))))
    else:
        var here = sx_jv(order, u)
        return Pair(here, dsub(dmul(order, here), dmul(u, sx_jv(dadd(order, D64_ONE), u))))


@always_inline
def _crossed[SECOND: Bool](one: Int, two: Int, small: D64, large: D64, past: Bool) -> Pair:
    """J_one(small) Z_two(large), Z = J or Y, and its derivative in x, small = sqrt(q) exp(-x) and large = sqrt(q) exp(x). 0 where the
    first factor is 0, and in a row `past` the divisor's where Y has left float64's range: q is so small there that the row's
    share of the sum is nothing."""
    var p = _bessel_pair[False](dfrom_int(abs(one)), small)
    if deq(p[0], D64_ZERO) and deq(p[1], D64_ZERO):
        return Pair(D64_ZERO, D64_ZERO)
    var r = _bessel_pair[SECOND](dfrom_int(abs(two)), large)
    if past and _sd_is_inf(r[0]):
        return Pair(D64_ZERO, D64_ZERO)
    # C_-n = (-1)^n C_n of both kinds
    var turned = (one < 0 and (one & 1) != 0) != (two < 0 and (two & 1) != 0)
    var slope = dsub(dmul(p[0], r[1]), dmul(p[1], r[0]))
    return Pair(_signed(dmul(p[0], r[0]), turned), _signed(slope, turned))


@always_inline
def _neumann_scale(own: D64) -> D64:
    """What the sum of the second kind is taken over: |y_n| = `own` of the function's own degree where it is large, else 1."""
    return own if dgt(own, _1E100) else D64_ONE


def _neumann(l: Int, n: Int, t: D64) -> Pair:
    """(y_l(t), y_l'(t)) over `_neumann_scale` of y_n(t), t > 0: from the degree n up by the recurrence, the direction y grows in, so
    that no row leaves float64's range where the sum does not. 0 past 10^200: with x >= 4 each row is below 1/16 of the one
    before, and such a one is long past the last place."""
    var from_ = min(l, n)
    var own = dabs(sx_spherical[BD_Y](dfrom_int(n), t, D64_ZERO))
    var scale = _neumann_scale(own)
    var here = ddiv(sx_spherical[BD_Y](dfrom_int(from_), t, D64_ZERO), scale)
    var before: D64
    if from_ == 0:  # y_-1 = sin(t) / t
        before = ddiv(ddiv(sx_sincos(t)[0], t), scale)
    else:
        before = ddiv(sx_spherical[BD_Y](dfrom_int(from_ - 1), t, D64_ZERO), scale)
    for k in range(from_, l):  # small-loop(the degrees between: at most some hundred)
        var next = dsub(dmul(ddiv(dfrom_int(2 * k + 1), t), here), before)
        before = here
        here = next
        if dgt(dabs(here), _1E200):
            return Pair(D64_ZERO, D64_ZERO)
    return Pair(here, dsub(before, dmul(ddiv(dfrom_int(l + 1), t), here)))


def _basis[TASK: Int, KIND: Int](k: Int, index: Int, a: D64, b: D64, x: D64, c: D64) -> Four:
    """(f, f', g, 0) of row k: its basis function at x and the derivative, and its part in the sum that fixes the size or the
    sign."""
    comptime if TASK == _TASK_ROW:
        # the coefficient itself, and the sign's sum at x = 0 or pi / 2 as for the function
        var size = D64_ZERO
        if k == dto_int(c):
            size = _ROOT_HALF if KIND == WAVE_CE_EVEN and k == 0 else D64_ONE
        return Four(size, D64_ZERO, _sign_share[KIND](k, wave_order[KIND](k, 0), a), D64_ZERO)
    elif TASK == _TASK_MODIFIED or TASK == _TASK_MODIFIED_SECOND:
        comptime SECOND = TASK == _TASK_MODIFIED_SECOND
        var s = dto_int(c)
        # the second order is ahead by the order's rest: 0 of ce_2r, 1 of the odd ones, 2 of se_2r+2
        var ahead = 0
        comptime if KIND == WAVE_CE_ODD or KIND == WAVE_SE_ODD:
            ahead = 1
        elif KIND == WAVE_SE_EVEN:
            ahead = 2
        var root = dsqrt(a)
        var grow = dexp(x)
        var small = ddiv(root, grow)
        var large = dmul(root, grow)
        var one = _crossed[SECOND](k - s, k + s + ahead, small, large, k > s)
        var two = _crossed[SECOND](k + s + ahead, k - s, small, large, k > s)
        comptime if KIND == WAVE_SE_ODD or KIND == WAVE_SE_EVEN:
            two = Pair(dneg(two[0]), dneg(two[1]))
        var f = dadd(one[0], two[0])
        var f1 = dadd(one[1], two[1])
        var turned = ((k - index) & 1) != 0
        var g = D64_ONE if k == s else D64_ZERO
        comptime if KIND == WAVE_CE_EVEN:  # the symmetric matrix holds sqrt(2) A_0; the sum's divisor is 2 A_0 at s = 0
            if k == 0:
                f = dmul(f, _ROOT_HALF)
                f1 = dmul(f1, _ROOT_HALF)
                if s == 0:
                    g = dmul(D64_TWO, _ROOT_HALF)
        return Four(_signed(f, turned), _signed(f1, turned), g, D64_ZERO)
    elif TASK == _TASK_MATHIEU:
        var r = wave_order[KIND](k, 0)
        var order = dfrom_int(r)
        var angle = dmul(order, x)
        var share = _sign_share[KIND](k, r, a)
        comptime if KIND == WAVE_CE_EVEN or KIND == WAVE_CE_ODD:
            if r == 0:  # the symmetric matrix holds sqrt(2) A_0
                return Four(_ROOT_HALF, D64_ZERO, share, D64_ZERO)
            return Four(sx_cosdg(angle), dneg(dmul(order, sx_sindg(angle))), share, D64_ZERO)
        else:
            return Four(sx_sindg(angle), dmul(order, sx_cosdg(angle)), share, D64_ZERO)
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
            comptime if TASK == _TASK_RADIAL_SECOND:
                var own = _neumann(l, n, at)
                return Four(dmul(turned, own[0]), dmul(turned, dmul(c, own[1])), g, D64_ZERO)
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


@always_inline
def _coefficient_of[KIND: Int](rows: Int, index: Int, q: D64, value: D64, row: Int) -> D64:
    """The coefficient of row `row`, the function normalized and its sign fixed as `_mathieu_sum` does."""
    if row >= rows:
        return D64_ZERO
    var r = _two_ways[_TASK_ROW, KIND](rows, index, q, D64_ZERO, value, D64_ZERO, dfrom_int(row))
    var turned = dlt(r[2], D64_ZERO) != (dgt(q, D64_ZERO) and (index & 1) != 0)
    return _signed(ddiv(r[0], dsqrt(r[3])), turned)


def sx_mathieu_coefficient(m: D64, q: D64, second: D64, row: Int) -> D64:
    """The coefficient of cos(2 k x) or cos((2 k + 1) x) in ce_m, or of sin((2 k + 1) x) or sin((2 k + 2) x) in se_m (`second` not
    0), k = `row` (DLMF 28.4)."""
    var odd = not deq(second, D64_ZERO)
    if _mathieu_bad(m, q, odd):
        return D64_NAN
    var order = dto_int(m)
    var index = (order >> 1) - 1 if odd and (order & 1) == 0 else order >> 1
    if dlt(dabs(q), _NOTHING):
        if row != index:
            return D64_ZERO
        return _ROOT_HALF if order == 0 else D64_ONE
    var rows = _mathieu_rows(m, q)
    if rows == 0:
        return D64_NAN
    var value = _mathieu_eigen(m, q, odd, rows)
    if (order & 1) != 0:
        if odd:
            return _coefficient_of[WAVE_SE_ODD](rows, index, q, value, row)
        return _coefficient_of[WAVE_CE_ODD](rows, index, q, value, row)
    if odd:
        return _coefficient_of[WAVE_SE_EVEN](rows, index, q, value, row)
    return _coefficient_of[WAVE_CE_EVEN](rows, index, q, value, row)


def _modified_sum[TASK: Int, KIND: Int](rows: Int, index: Int, q: D64, value: D64, x: D64) -> Pair:
    """The quotient of `_two_ways`' sums at a row s whose coefficient's square is a fiftieth of the squares' sum or more, or the
    largest seen: from the function's own number down, then up."""
    var chosen = index
    var most = D64_ZERO
    for i in range(index + 12):  # small-loop(the rows tried: the first, nearly always)
        var s = index - i if i <= index else i
        if s >= rows:
            break
        var r = _two_ways[_TASK_ROW, KIND](rows, index, q, D64_ZERO, value, D64_ZERO, dfrom_int(s))
        var share = ddiv(dmul(r[0], r[0]), r[3])
        if dgt(share, most):
            most = share
            chosen = s
        if dgt(share, _FIFTIETH):
            break
    var r = _two_ways[TASK, KIND](rows, index, q, D64_ZERO, value, x, dfrom_int(chosen))
    return Pair(ddiv(r[0], r[2]), ddiv(r[1], r[2]))


@always_inline
def _modified_of[KIND: Int](rows: Int, index: Int, q: D64, value: D64, x: D64, third: Bool) -> Pair:
    if third:
        return _modified_sum[_TASK_MODIFIED_SECOND, KIND](rows, index, q, value, x)
    return _modified_sum[_TASK_MODIFIED, KIND](rows, index, q, value, x)


def sx_mathieu_modified(m: D64, q_in: D64, x: D64, second: Bool, of_y: Bool) -> Pair:
    """(value, derivative) of the modified Mathieu function Mc_m, or Ms_m (`second`), of the first or the second (`of_y`) kind at a real
    x and q >= 0; NaN for q < 0, for an m that is no order, for an infinite x and for NaN."""
    if _mathieu_bad(m, q_in, second) or dlt(q_in, D64_ZERO) or disnan(x) or _sd_is_inf(x):
        return Pair(D64_NAN, D64_NAN)
    var q = _NOTHING if dlt(q_in, _NOTHING) else q_in
    var rows = _mathieu_rows(m, q)
    if rows == 0:
        return Pair(D64_NAN, D64_NAN)
    var order = dto_int(m)
    var value = _mathieu_eigen(m, q, second, rows)
    if (order & 1) != 0:
        if second:
            return _modified_of[WAVE_SE_ODD](rows, order >> 1, q, value, x, of_y)
        return _modified_of[WAVE_CE_ODD](rows, order >> 1, q, value, x, of_y)
    if second:
        return _modified_of[WAVE_SE_EVEN](rows, (order >> 1) - 1, q, value, x, of_y)
    return _modified_of[WAVE_CE_EVEN](rows, order >> 1, q, value, x, of_y)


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


@always_inline
def _eigen_or[GIVEN: Bool, KIND: Int](cv: D64, rows: Int, index: Int, n: D64, m: D64, square: D64) -> D64:
    """The matrix's eigenvalue, or the characteristic value the caller has (`GIVEN`)."""
    comptime if GIVEN:
        return cv
    else:
        return _spheroidal_eigen[KIND](rows, index, n, m, square)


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


def sx_spheroidal_angle[GIVEN: Bool](m: D64, n: D64, c: D64, cv: D64, x: D64, oblate: Bool) -> Pair:
    """(S_mn(c, x), its derivative), |x| < 1 (NaN beyond); `GIVEN`: `cv` is its characteristic value."""
    if _spheroidal_bad(m, n, c) or not dlt(dabs(x), D64_ONE) or (GIVEN and not dlt(dabs(cv), D64_INF)):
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
        var value = _eigen_or[GIVEN, WAVE_ODD](cv, rows, index, n, m, square)
        r = _two_ways[_TASK_ANGLE, WAVE_ODD](rows, index, square, m, value, x, c)
    else:
        var value = _eigen_or[GIVEN, WAVE_EVEN](cv, rows, index, n, m, square)
        r = _two_ways[_TASK_ANGLE, WAVE_EVEN](rows, index, square, m, value, x, c)
    var size = ddiv(_at_middle(dto_int(m), index, odd), r[2])
    return Pair(dmul(r[0], size), dmul(r[1], size))


@always_inline
def _radial_bad[GIVEN: Bool](m: D64, n: D64, c: D64, cv: D64, x: D64, oblate: Bool) -> Bool:
    """No argument of a radial function: prolate x > 1, oblate x >= 0."""
    return (_spheroidal_bad(m, n, c) or disnan(x) or _sd_is_inf(x) or dlt(x, D64_ZERO)
            or (not oblate and not dgt(x, D64_ONE)) or (GIVEN and not dlt(dabs(cv), D64_INF)))


@always_inline
def _radial_parameter(c: D64, oblate: Bool) -> D64:
    var square = _parameter(c, oblate)
    return _signed(_NOTHING, oblate) if dlt(dabs(square), _NOTHING) else square


def sx_spheroidal_radial[GIVEN: Bool](m: D64, n: D64, c: D64, cv: D64, x: D64, oblate: Bool) -> Pair:
    """(R_mn^(1)(c, x), its derivative): prolate for x > 1, oblate for x >= 0, NaN elsewhere; `GIVEN`: `cv` is its characteristic
    value (0 otherwise)."""
    if _radial_bad[GIVEN](m, n, c, cv, x, oblate):
        return Pair(D64_NAN, D64_NAN)
    var square = _radial_parameter(c, oblate)
    var rows = _spheroidal_rows(n, m, square)
    var gap = dto_int(dsub(n, m))
    var index = gap >> 1
    if (gap & 1) != 0:
        var value = _eigen_or[GIVEN, WAVE_ODD](cv, rows, index, n, m, square)
        return _radial_sum[_TASK_RADIAL, WAVE_ODD](rows, index, m, c, square, value, x, oblate)
    var value = _eigen_or[GIVEN, WAVE_EVEN](cv, rows, index, n, m, square)
    return _radial_sum[_TASK_RADIAL, WAVE_EVEN](rows, index, m, c, square, value, x, oblate)


@always_inline
def _second_of[GIVEN: Bool, KIND: Int](rows: Int, index: Int, m: D64, n: D64, c: D64, cv: D64, square: D64, x: D64,
                                       oblate: Bool) -> Pair:
    """R^(2) of the parity KIND: the sum at x, or at the first point where it loses nothing and `_inward` from there."""
    var value = _eigen_or[GIVEN, KIND](cv, rows, index, n, m, square)
    # the row k of the sum is about (n / (4 x^2))^k / k! of the first
    var far = dsqrt(n)
    if dlt(far, _FOUR):
        far = _FOUR
    var nearer = dlt(x, far)
    var at = far if nearer else x
    var own = dabs(sx_spherical[BD_Y](n, dmul(c, at), D64_ZERO))
    if own == D64_INF:  # the function is about y_n(c x) there and larger nearer
        return Pair(dneg(D64_INF), D64_INF)
    var r = _radial_sum[_TASK_RADIAL_SECOND, KIND](rows, index, m, c, square, value, at, oblate)
    if nearer:
        r = _inward(m, c, value, far, r, x, oblate)
    var scale = _neumann_scale(own)
    return Pair(dmul(r[0], scale), dmul(r[1], scale))


def sx_spheroidal_second[GIVEN: Bool](m: D64, n: D64, c_in: D64, cv: D64, x: D64, oblate: Bool) -> Pair:
    """(R_mn^(2)(c, x), its derivative), where `sx_spheroidal_radial` answers; at c = 0 the infinities y_n(0) leaves."""
    if _radial_bad[GIVEN](m, n, c_in, cv, x, oblate):
        return Pair(D64_NAN, D64_NAN)
    if deq(c_in, D64_ZERO):
        return Pair(dneg(D64_INF), D64_INF)
    # y_l(-t) = -(-1)^l y_l(t)
    var c = dabs(c_in)
    var square = _radial_parameter(c, oblate)
    var rows = _spheroidal_rows(n, m, square)
    var gap = dto_int(dsub(n, m))
    var index = gap >> 1
    var r: Pair
    if (gap & 1) != 0:
        r = _second_of[GIVEN, WAVE_ODD](rows, index, m, n, c, cv, square, x, oblate)
    else:
        r = _second_of[GIVEN, WAVE_EVEN](rows, index, m, n, c, cv, square, x, oblate)
    var turned = dlt(c_in, D64_ZERO) and (dto_int(n) & 1) == 0
    return Pair(_signed(r[0], turned), _signed(r[1], turned))


def _inward(m: D64, c: D64, value: D64, far: D64, start: Pair, x: D64, oblate: Bool) -> Pair:
    """(y, y') at x from those at `far` > x: with t = x^2 - 1 (oblate: x^2 + 1) and y = t^(-m/2) w, t w'' + 2 (1 - m) x w' + (c^2
    x^2 + m (m - 1) - lambda) w = 0, whose Taylor series is taken in steps at most half way to the nearest singular point."""
    var side = D64_ONE if oblate else dneg(D64_ONE)
    var less = dsub(D64_ONE, m)
    var rest = dsub(dneg(dmul(m, less)), value)
    var square = dmul(c, c)
    var at = far
    var first = dadd(dmul(far, far), side)  # t at the start: y is taken over its power
    var w = start[0]
    var slope = dadd(start[1], dmul(ddiv(dmul(m, far), first), start[0]))
    var t = first
    for _ in range(100000):  # small-loop(the steps of one scalar: some c x / 2, or x - 1 by a factor each)
        # the singular points are at 1, or at +-i
        var room = dsqrt(t) if oblate else dsub(at, D64_ONE)
        var h = dmul(D64_HALF, room)
        var most = ddiv(D64_TWO, dadd(D64_ONE, dadd(c, dsqrt(ddiv(dabs(dadd(rest, dmul(square, dmul(at, at)))), t)))))
        if dgt(h, most):
            h = most
        var last = dge(h, dsub(at, x))
        if last:
            h = dsub(at, x)
        var step = dneg(h)
        # a_j step^j: t (j + 1)(j + 2) a_j+2 = -(2 at (j + 1)(j + 1 - m) a_j+1 + (j (j + 1 - 2 m) + rest + c^2 at^2) a_j + 2 c^2 at a_j-1
        # + c^2 a_j-2)
        var a0 = w
        var a1 = dmul(slope, step)
        var before = D64_ZERO
        var before2 = D64_ZERO
        var total = dadd(a0, a1)
        var steep = a1
        var level = dadd(rest, dmul(square, dmul(at, at)))
        var unit = ddiv(step, t)
        var pull = dmul(dmul(square, step), step)
        var settled = False
        for j in range(400):  # small-loop(the series' terms of one scalar: some sixty)
            var one = dfrom_int(j + 1)
            var push = dmul(dmul(dmul(D64_TWO, at), one), dmul(dadd(dfrom_int(j), less), a1))
            var own = dmul(dadd(dmul(dfrom_int(j), dadd(dfrom_int(j - 1), dmul(D64_TWO, less))), level), a0)
            var more = dadd(dmul(dmul(dmul(D64_TWO, at), dmul(square, step)), before), dmul(pull, before2))
            var next = dneg(ddiv(dmul(unit, dadd(push, dmul(step, dadd(own, more)))), dmul(one, dfrom_int(j + 2))))
            before2 = before
            before = a0
            a0 = a1
            a1 = next
            total = dadd(total, next)
            steep = dadd(steep, dmul(dfrom_int(j + 2), next))
            var least = dmul(dabs(total), _TERM_STOP)
            if j > 5 and dle(dmul(dfrom_int(j + 2), dabs(a1)), least) and dle(dmul(dfrom_int(j + 1), dabs(a0)), least):
                settled = True
                break
        if not settled:
            break
        w = total
        if dgt(h, D64_ZERO):
            slope = ddiv(steep, step)
        at = x if last else dsub(at, h)
        t = dadd(dmul(at, at), side) if oblate else dmul(dsub(at, D64_ONE), dadd(at, D64_ONE))
        if last:
            var lift = dpow(dsqrt(ddiv(first, t)), m)
            return Pair(dmul(lift, w), dmul(lift, dsub(slope, dmul(ddiv(dmul(m, at), t), w))))
    return Pair(D64_NAN, D64_NAN)


@always_inline
def _radial_sum[TASK: Int, KIND: Int](rows: Int, index: Int, m: D64, c: D64, square: D64, value: D64, x: D64,
                                      oblate: Bool) -> Pair:
    """The sum 30.11.3 over the spherical Bessel functions of the TASK's kind, and its derivative."""
    var r = _two_ways[TASK, KIND](rows, index, square, m, value, x, c)
    var y = ddiv(r[0], r[2])
    var slope = ddiv(r[1], r[2])
    if deq(m, D64_ZERO) or deq(x, D64_ZERO):  # (at 0 the basis has the factor x^-m in it, and (1 + x^2)^(m/2) is 1)
        return Pair(y, slope)
    # times ((x^2 -+ 1) / x^2)^(m/2), whose logarithm has the derivative +- m / (x (x^2 -+ 1))
    var inside = dadd(dmul(x, x), D64_ONE) if oblate else dmul(dsub(x, D64_ONE), dadd(x, D64_ONE))
    var lift = dpow(dsqrt(ddiv(ddiv(inside, x), x)), m)
    var steep = _signed(ddiv(ddiv(m, x), inside), oblate)
    return Pair(dmul(lift, y), dmul(lift, dadd(slope, dmul(steep, y))))
