# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PARABOLIC CYLINDER FUNCTIONS AND THE STIRLING NUMBERS OF THE SECOND KIND over binary64 words (lane w766a, 2026-12-23),
one body each for the host loop and every kernel.

  sx_pbdv    Whittaker's D_v(x) and its derivative: for x >= 0 through Tricomi's U (DLMF 12.7.14), for x < 0 by parity at a whole
             v >= 0, else the even and the odd solution (12.2.6, 12.7.12, 12.7.13); D_v' = v D_v-1 - x D_v / 2
  sx_pbvv    V_v(x) = V(-v - 1/2, x) of 12.2.20 and its derivative V_v-1 - x V_v / 2, from the same two solutions with the
             gammas joined by the duplication formula, so that no whole v is a special case
  sx_pbwa    W(a, x), the solution of y'' + (x^2 / 4 - a) y = 0 with the values 12.14.2 and 12.14.3 at 0, by its power series in
             double words: NaN where x^2 / 4 + sqrt(|a|) |x| is above 34 (SciPy answers |a|, |x| <= 5)
  sx_stirling2, sx_stirling2_exact   S(n, k): with d = n - k <= k the sum of positive terms sum_j B(d, j) C(n, d + j), B(d, j)
             the partitions of d + j things into j blocks of two or more, B(d, j) = j B(d - 1, j) + (d + j - 1) B(d - 1, j -
             1); with k < d the triangle's rows of k + 1 numbers. Every term is positive, so the float64 answer is right to some
             units of its last place at every n, and no asymptotic form is needed: S(n, k) >= k^(n - k) is past float64's range
             where both d and k are above 150

THE CAPS: the power series 400 terms (inside its region under two hundred); the triangle 1100 rows (S(n, 2) is past float64's
range there). No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_math import D64_PI, dcospi, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dge, dgt, disnan, dle, dlt,
    dmul, dneg, dpow, dsqrt, dsub, dto_int, D64_INF,
)
from core.dd_words import DD, dd_add, dd_div, dd_mul_d, dd_of
from core.special_d64 import _sd_is_inf, _sd_is_integer
from core.special_gamma_d64 import sx_is_odd, sx_rgamma, SX_NOT_WHOLE, SX_TOO_LARGE
from core.special_hyper_d64 import hy_times_exp, sx_hyperu, _kummer
from core.z64_words import Z64, z_div, z_log, z_mul, z_of, z_size, z_sub, z_times

comptime Pair = SIMD[DType.uint64, 2]

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _THREE_QUARTERS = bitcast[DType.uint64](Float64(0.75))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _34 = bitcast[DType.uint64](Float64(34.0))
comptime _ROOT_TWO = bitcast[DType.uint64](Float64(1.4142135623730951))
#: 2^(-3/4)
comptime _TWO_M34 = bitcast[DType.uint64](Float64(0.5946035575013605))
comptime _DD_STOP = UInt64(0x3C10000000000000)
comptime _2_53 = UInt64(0x4340000000000000)
comptime _I64_MAX = UInt64(0x7FFFFFFFFFFFFFFF)
#: the larger of the two sizes past which S(n, k) is infinite, and the room for a row
comptime _FINITE = 150
comptime _ROOM = _FINITE + 2
comptime _SHIFT = 24


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


# ---------------------------------------------------------------- D and V


def _even_odd(v: D64, x: D64) -> Pair:
    """(exp(-x^2 / 4) M(-v / 2; 1/2; x^2 / 2), x exp(-x^2 / 4) M((1 - v) / 2; 3/2; x^2 / 2)): the solutions of y'' = (x^2 / 4 - v
    - 1/2) y with the values 1, 0 and 0, 1 at 0."""
    if deq(x, D64_ZERO):
        return Pair(D64_ONE, D64_ZERO)
    var z = dmul(D64_HALF, dmul(x, x))
    var fall = dneg(dmul(D64_HALF, z))
    var one = _kummer(dneg(dmul(D64_HALF, v)), D64_HALF, z)
    var two = _kummer(dmul(D64_HALF, dsub(D64_ONE, v)), _1_5, z)
    return Pair(hy_times_exp(one[0], dadd(one[1], fall)), hy_times_exp(dmul(x, two[0]), dadd(two[1], fall)))


@always_inline
def _weighted(weight: D64, value: D64) -> D64:
    """weight value, 0 where the weight is (the value may be infinite)."""
    return D64_ZERO if deq(weight, D64_ZERO) else dmul(weight, value)


def _pbdv(v: D64, x: D64) -> D64:
    var scale = dpow(D64_TWO, dmul(D64_HALF, v))
    var whole = _sd_is_integer(v) and dge(v, D64_ZERO)
    if dge(x, D64_ZERO) or whole:
        var z = dmul(D64_HALF, dmul(x, x))
        var value = dmul(scale, sx_hyperu(dneg(dmul(D64_HALF, v)), D64_HALF, z))
        return _signed(hy_times_exp(value, dneg(dmul(D64_HALF, z))), dlt(x, D64_ZERO) and sx_is_odd(v))
    var y = _even_odd(v, x)
    var even = _weighted(sx_rgamma(dmul(D64_HALF, dsub(D64_ONE, v))), y[0])
    var odd = _weighted(dmul(_ROOT_TWO, sx_rgamma(dneg(dmul(D64_HALF, v)))), y[1])
    return dmul(dmul(scale, dsqrt(D64_PI)), dsub(even, odd))


def sx_pbdv(v: D64, x: D64) -> Pair:
    """(D_v(x), D_v'(x)) of real arguments: 0 at +inf, NaN at -inf, for an infinite v and for NaN."""
    if disnan(v) or disnan(x) or _sd_is_inf(v):
        return Pair(D64_NAN, D64_NAN)
    if _sd_is_inf(x):
        return Pair(D64_ZERO, D64_ZERO) if dgt(x, D64_ZERO) else Pair(D64_NAN, D64_NAN)
    var value = _pbdv(v, x)
    var slope = dneg(dmul(dmul(D64_HALF, x), value))
    if not deq(v, D64_ZERO):
        slope = dadd(slope, dmul(v, _pbdv(dsub(v, D64_ONE), x)))
    return Pair(value, slope)


def _pbvv(v: D64, x: D64) -> D64:
    """2^(-v/2) (-sin(pi v / 2) y_1 / Gamma(1 + v / 2) + sqrt(2) cos(pi v / 2) y_2 / Gamma((1 + v) / 2))."""
    var half = dmul(D64_HALF, v)
    var y = _even_odd(v, x)
    var even = _weighted(dmul(dsinpi(half), sx_rgamma(dadd(D64_ONE, half))), y[0])
    var odd = _weighted(dmul(dmul(_ROOT_TWO, dcospi(half)), sx_rgamma(dadd(D64_HALF, half))), y[1])
    return dmul(dpow(D64_TWO, dneg(half)), dsub(odd, even))


def sx_pbvv(v: D64, x: D64) -> Pair:
    """(V_v(x), V_v'(x)) of real arguments; NaN for an infinite one and for NaN."""
    if disnan(v) or disnan(x) or _sd_is_inf(v) or _sd_is_inf(x):
        return Pair(D64_NAN, D64_NAN)
    var value = _pbvv(v, x)
    return Pair(value, dsub(_pbvv(dsub(v, D64_ONE), x), dmul(dmul(D64_HALF, x), value)))


# ---------------------------------------------------------------- W


@always_inline
def _stirling(z: Z64) -> D64:
    """The real part of log Gamma(z) less log(2 pi) / 2, |z| >= `_SHIFT`: the next term is below 1e-15."""
    var inverse = z_div(z_of(D64_ONE), z)
    var square = z_mul(inverse, inverse)
    # 1 / (12 z) - 1 / (360 z^3) + 1 / (1260 z^5) - 1 / (1680 z^7)
    var tail = z_times(square, dneg(ddiv(D64_ONE, dfrom_int(1680))))
    tail = z_mul(Z64(dadd(tail[0], ddiv(D64_ONE, dfrom_int(1260))), tail[1]), square)
    tail = z_mul(Z64(dsub(tail[0], ddiv(D64_ONE, dfrom_int(360))), tail[1]), square)
    tail = z_mul(Z64(dadd(tail[0], ddiv(D64_ONE, dfrom_int(12))), tail[1]), inverse)
    var main = z_sub(z_mul(Z64(dsub(z[0], D64_HALF), z[1]), z_log(z)), z)
    return dadd(main[0], tail[0])


def _gamma_quotient(y: D64) -> D64:
    """|Gamma(1/4 + i y) / Gamma(3/4 + i y)|."""
    var base = dfrom_int(_SHIFT)
    var r = dexp(dsub(_stirling(Z64(dadd(base, _QUARTER), y)), _stirling(Z64(dadd(base, _THREE_QUARTERS), y))))
    for j in range(_SHIFT):  # small-loop(the shift to the asymptotic series)
        var at = dfrom_int(j)
        r = dmul(r, ddiv(z_size(Z64(dadd(at, _THREE_QUARTERS), y)), z_size(Z64(dadd(at, _QUARTER), y))))
    return r


def _w_series(a: D64, x: D64, odd: Bool) -> Pair:
    """The solution with the values (1, 0), or (0, 1) (`odd`), at 0, and its derivative; x not 0."""
    var square = dmul(x, x)
    var before = dd_of(D64_ZERO)
    var here = dd_of(x if odd else D64_ONE)
    var total = here
    var slope = dd_of(x if odd else D64_ZERO)
    var n = 1 if odd else 0
    for _ in range(400):  # small-loop(the terms of one scalar)
        var up = dd_mul_d(dd_mul_d(here, square), a)
        var drop = dd_mul_d(dd_mul_d(dd_mul_d(before, square), square), dneg(_QUARTER))
        var next = dd_div(dd_add(up, drop), dd_of(dfrom_int((n + 1) * (n + 2))))
        before = here
        here = next
        n += 2
        total = dd_add(total, here)
        slope = dd_add(slope, dd_mul_d(here, dfrom_int(n)))
        var least = dmul(dadd(dabs(total[0]), dabs(slope[0])), _DD_STOP)
        if dle(dmul(dabs(here[0]), dfrom_int(n)), least) and dle(dmul(dabs(before[0]), square), least):
            break
    return Pair(total[0], ddiv(slope[0], x))


def sx_pbwa(a: D64, x: D64) -> Pair:
    """(W(a, x), its derivative) (module note)."""
    if disnan(a) or disnan(x) or _sd_is_inf(a) or _sd_is_inf(x):
        return Pair(D64_NAN, D64_NAN)
    var size = dabs(x)
    if dgt(dmul(size, dadd(dmul(_QUARTER, size), dsqrt(dabs(a)))), _34):
        return Pair(D64_NAN, D64_NAN)
    var root = dsqrt(_gamma_quotient(dmul(D64_HALF, a)))
    var first = dmul(_TWO_M34, root)
    var second = dneg(dmul(_TWO_M34, ddiv(_ROOT_TWO, root)))
    if deq(x, D64_ZERO):
        return Pair(first, second)
    var even = _w_series(a, x, False)
    var odd = _w_series(a, x, True)
    return Pair(dadd(dmul(first, even[0]), dmul(second, odd[0])), dadd(dmul(first, even[1]), dmul(second, odd[1])))


# ---------------------------------------------------------------- the Stirling numbers


def sx_stirling2(n_word: D64, k_word: D64) -> D64:
    """S(n, k) of whole numbers: 0 for n < 0, k < 0 and k > n, 1 at n = k = 0; NaN for a fractional argument and for NaN."""
    if not _sd_is_integer(n_word) or not _sd_is_integer(k_word):
        return D64_NAN
    if dlt(n_word, D64_ZERO) or dlt(k_word, D64_ZERO) or dgt(k_word, n_word):
        return D64_ZERO
    if deq(n_word, k_word):
        return D64_ONE
    if deq(k_word, D64_ZERO):
        return D64_ZERO
    if deq(k_word, D64_ONE):
        return D64_ONE
    var gap = dsub(n_word, k_word)
    var row = Array[UInt64, _ROOM](fill=D64_ZERO)
    if dle(gap, k_word):
        if dgt(gap, dfrom_int(_FINITE)):
            return D64_INF
        var d = dto_int(gap)
        row[0] = D64_ONE
        for e in range(1, d + 1):  # small-loop(the triangle of the blocks: at most 150 rows)
            for j in range(e, 0, -1):  # small-loop(a row of it, the last first: each needs the one before of the old row)
                row[j] = dadd(dmul(dfrom_int(j), row[j]), dmul(dfrom_int(e + j - 1), row[j - 1]))
            row[0] = D64_ZERO
        var choose = D64_ONE
        for i in range(d):  # small-loop(C(n, d): at most 150 factors)
            choose = ddiv(dmul(choose, dsub(n_word, dfrom_int(i))), dfrom_int(i + 1))
        var total = D64_ZERO
        for j in range(1, d + 1):  # small-loop(the terms: at most 150)
            choose = ddiv(dmul(choose, dsub(n_word, dfrom_int(d + j - 1))), dfrom_int(d + j))
            total = dadd(total, dmul(row[j], choose))
        return total
    if dgt(k_word, dfrom_int(_FINITE)) or dgt(gap, dfrom_int(1100)):
        return D64_INF
    var k = dto_int(k_word)
    for j in range(1, k + 1):  # small-loop(S(j, j): at most 150)
        row[j] = D64_ONE
    for _ in range(dto_int(gap)):  # small-loop(the rows S(j + e, j) of e = 1, 2, ..: at most 1100)
        for j in range(1, k + 1):  # small-loop(a row: S(j + e, j) = S(j + e - 1, j - 1) + j S(j + e - 1, j))
            row[j] = dadd(row[j - 1], dmul(dfrom_int(j), row[j]))
        if _sd_is_inf(row[k]):
            break
    return row[k]


@always_inline
def _no_count(why: UInt64) -> Pair:
    return Pair(UInt64(0), why)


def sx_stirling2_exact(n_word: D64, k_word: D64) -> Pair:
    """(S(n, k) as an int64, 0), or (0, SX_NOT_WHOLE) for a fractional argument and (0, SX_TOO_LARGE) for a number above the
    largest int64 or an argument above 2^53."""
    if not _sd_is_integer(n_word) or not _sd_is_integer(k_word):
        return _no_count(SX_NOT_WHOLE)
    if dgt(dabs(n_word), _2_53) or dgt(dabs(k_word), _2_53):
        return _no_count(SX_TOO_LARGE)
    var n = dto_int(n_word)
    var k = dto_int(k_word)
    if n < 0 or k < 0 or k > n or (k == 0 and n > 0):
        return Pair(UInt64(0), UInt64(0))
    var d = n - k
    if d == 0 or k == 1:
        return Pair(UInt64(1), UInt64(0))
    # S(n, k) >= k^d, k >= 2; and >= k^4 / 8 for d >= 2
    if d > 62 or (d == 1 and k > 4294967295) or (d > 1 and k > 100000):
        return _no_count(SX_TOO_LARGE)
    if d == 1:
        var pairs = UInt64(k // 2) * UInt64(k + 1) if (k & 1) == 0 else UInt64(k) * UInt64((k + 1) // 2)
        return Pair(pairs, UInt64(0)) if pairs <= _I64_MAX else _no_count(SX_TOO_LARGE)
    # S(j + e, j) of e = 0 .. d, for j = 1, 2, .. k; each is below the last one wanted
    var row = Array[UInt64, 64](fill=UInt64(1))
    for j in range(2, k + 1):  # small-loop(the second argument: at most 10^5)
        var by = UInt64(j)
        for e in range(1, d + 1):  # small-loop(the differences: at most 62)
            if row[e - 1] > _I64_MAX // by:
                return _no_count(SX_TOO_LARGE)
            var next = row[e] + by * row[e - 1]
            if next > _I64_MAX:
                return _no_count(SX_TOO_LARGE)
            row[e] = next
    return Pair(row[d], UInt64(0))
