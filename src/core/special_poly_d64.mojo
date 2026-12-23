# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CLASSICAL ORTHOGONAL POLYNOMIALS OF A WHOLE DEGREE over binary64 words (lane w766, 2026-12-23): their three-term
recurrences, upward in the degree, the stable direction on and beside the interval of orthogonality.

Near an end of the interval the recurrence runs on the differences P_k+1 - P_k with the distance to the end as given (the
form of scipy.special's published orthogonal_eval), so a degree of thousands keeps its digits there; near the middle of a
symmetric interval on the values, so an odd polynomial keeps its digits beside 0. A half line's worth of the symmetric ones
is computed, the other half by parity.

THE CAP. One step a degree: SP_DEGREE_MAX = 10^6 steps, checked by the caller (`px_is_degree`), which answers NaN or
another form past it. No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dle, dlt, dmul, dneg, dsub,
)
from core.special_d64 import _sd_is_inf, _sd_is_integer
from core.special_gamma_d64 import _binom_product, sx_binom

comptime SP_DEGREE_MAX = bitcast[DType.uint64](Float64(1.0e6))
comptime _MINUS_ONE = bitcast[DType.uint64](Float64(-1.0))
comptime _MINUS_TWO = bitcast[DType.uint64](Float64(-2.0))
comptime _1E100 = bitcast[DType.uint64](Float64(1.0e100))
#: the terms of Jacobi's explicit sum, where a parameter leaves no recurrence
comptime _SUM_MAX = 1000
#: 2^600 and 2^-512: a value past the first is multiplied by the second, and counted
comptime _PAST = UInt64(0x6570000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)
comptime _UP = UInt64(0x5FF0000000000000)


@always_inline
def px_is_degree(n: D64) -> Bool:
    """A whole number of magnitude at most SP_DEGREE_MAX: the recurrences below serve it."""
    return _sd_is_integer(n) and dle(dabs(n), SP_DEGREE_MAX)


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


def px_jacobi_ratio(n: Int, alpha: D64, beta: D64, y: D64) -> D64:
    """P_n^(alpha, beta)(1 + y) / P_n^(alpha, beta)(1) = 2F1(-n, n + alpha + beta + 1; alpha + 1; -y / 2), for alpha > -1 and
    alpha + beta > -2."""
    if n == 0:
        return D64_ONE
    var s = dadd(alpha, beta)
    var d = ddiv(dmul(dadd(s, D64_TWO), y), dmul(D64_TWO, dadd(alpha, D64_ONE)))
    var p = dadd(D64_ONE, d)
    for i in range(1, n):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        var k = dfrom_int(i)
        var t = dadd(dmul(D64_TWO, k), s)
        var t2 = dadd(t, D64_TWO)
        var rise = dmul(dmul(dmul(dadd(t, D64_ONE), t2), y), p)
        var keep = dmul(ddiv(dmul(dmul(dmul(D64_TWO, k), dadd(k, beta)), t2), t), d)
        d = ddiv(dadd(rise, keep), dmul(dmul(D64_TWO, dadd(dadd(k, alpha), D64_ONE)), dadd(dadd(k, s), D64_ONE)))
        p = dadd(p, d)
        if _sd_is_inf(p):
            break
    return p


def _jacobi_sum(n: Int, alpha: D64, beta: D64, y: D64) -> D64:
    """sum_s C(n + alpha, n - s) C(n + beta, s) (y / 2)^s (1 + y / 2)^(n - s): any parameters, n <= _SUM_MAX (else NaN)."""
    if n > _SUM_MAX:
        return D64_NAN
    var degree = dfrom_int(n)
    var low = dmul(D64_HALF, y)
    var high = dadd(D64_ONE, low)
    # Horner in the smaller of the two factors' ratio would divide by one that may be 0: the powers are carried instead
    var total = D64_ZERO
    for s in range(n + 1):  # small-loop(the terms of one scalar: at most _SUM_MAX)
        # (the products of the factors: `sx_binom` answers NaN at a negative whole number, where these are the coefficients)
        var term = dmul(_binom_product(dadd(degree, alpha), n - s), _binom_product(dadd(degree, beta), s))
        for _ in range(s):  # small-loop(a power by its factors: at most _SUM_MAX)
            term = dmul(term, low)
        for _ in range(n - s):  # small-loop(as above)
            term = dmul(term, high)
        total = dadd(total, term)
    return total


def px_jacobi(n: Int, alpha_in: D64, beta_in: D64, gap: D64, below: Bool) -> D64:
    """P_n^(alpha, beta)(x) of x = 1 - gap, or of x = gap - 1 where `below` (by parity, with the parameters exchanged); 0 for
    n < 0."""
    if n < 0:
        return D64_ZERO
    if n == 0:
        return D64_ONE
    var alpha = beta_in if below else alpha_in
    var beta = alpha_in if below else beta_in
    var y = dneg(gap)
    var value: D64
    if dgt(alpha, _MINUS_ONE) and dgt(dadd(alpha, beta), _MINUS_TWO):
        value = dmul(sx_binom(dadd(dfrom_int(n), alpha), dfrom_int(n)), px_jacobi_ratio(n, alpha, beta, y))
    else:
        value = _jacobi_sum(n, alpha, beta, y)
    return _signed(value, below and (n & 1) != 0)


def px_legendre_middle(n: Int, x: D64) -> SIMD[DType.uint64, 2]:
    """(P_n(x), P_n-1(x)) by the recurrence on the values, n >= 1: for |x| < 1/2."""
    var low = D64_ONE
    var high = x
    for i in range(1, n):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        var next = dsub(dmul(dmul(dfrom_int(2 * i + 1), x), high), dmul(dfrom_int(i), low))
        low = high
        high = ddiv(next, dfrom_int(i + 1))
    return SIMD[DType.uint64, 2](high, low)


def px_legendre_end(n: Int, gap: D64) -> SIMD[DType.uint64, 2]:
    """(P_n(x), P_n(x) - P_n-1(x)) of x = 1 - gap by the recurrence on the differences, n >= 1."""
    var y = dneg(gap)
    var d = y
    var p = dadd(D64_ONE, y)
    for i in range(1, n):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        d = ddiv(dadd(dmul(dmul(dfrom_int(2 * i + 1), y), p), dmul(dfrom_int(i), d)), dfrom_int(i + 1))
        p = dadd(p, d)
        if _sd_is_inf(p):
            break
    return SIMD[DType.uint64, 2](p, d)


def px_legendre(n_in: Int, x: D64, gap: D64) -> D64:
    """P_n(x), gap = 1 - |x|; P_-n-1 = P_n."""
    var n = -n_in - 1 if n_in < 0 else n_in
    if n == 0:
        return D64_ONE
    if dlt(dabs(x), D64_HALF):
        return px_legendre_middle(n, x)[0]
    return _signed(px_legendre_end(n, gap)[0], dlt(x, D64_ZERO) and (n & 1) != 0)


@always_inline
def px_gegenbauer_is_middle(alpha: D64, x: D64) -> Bool:
    """The recurrence runs on the values; else on the differences of C_k(x) / C_k(1), with C_k(1) = (2 alpha)_k / k! beside
    them."""
    return dlt(dabs(x), D64_HALF) or not dgt(alpha, dneg(D64_HALF))


#: C_0 as `px_gegenbauer_step` carries it, in either form: (C_-1, C_0, ..), or (last difference, value over C_0(1), C_0(1), ..)
comptime PX_GEGENBAUER_START = SIMD[DType.uint64, 4](D64_ZERO, D64_ONE, D64_ONE, D64_ZERO)


@always_inline
def px_gegenbauer_step(state: SIMD[DType.uint64, 4], k: Int, alpha: D64, twice: D64, x: D64,
                       middle: Bool) -> SIMD[DType.uint64, 4]:
    """The state of degree k >= 1 from that of k - 1, `twice` = 2 alpha and `middle` `px_gegenbauer_is_middle`'s answer; one
    whose value is infinite stays."""
    if _sd_is_inf(state[1]):
        return state
    var before = dfrom_int(k - 1)
    if middle:
        if k == 1:
            return SIMD[DType.uint64, 4](D64_ONE, dmul(twice, x), D64_ONE, D64_ZERO)
        var up = dmul(dmul(dmul(D64_TWO, dadd(before, alpha)), x), state[1])
        var next = ddiv(dsub(up, dmul(dadd(dfrom_int(k - 2), twice), state[0])), dfrom_int(k))
        return SIMD[DType.uint64, 4](state[1], next, D64_ONE, D64_ZERO)
    var y = dsub(dabs(x), D64_ONE)
    if k == 1:
        return SIMD[DType.uint64, 4](y, dabs(x), twice, D64_ZERO)
    var under = dadd(before, twice)
    var d = ddiv(dadd(dmul(dmul(dmul(D64_TWO, dadd(before, alpha)), y), state[1]), dmul(before, state[0])), under)
    return SIMD[DType.uint64, 4](d, dadd(state[1], d), dmul(state[2], ddiv(under, dfrom_int(k))), D64_ZERO)


@always_inline
def px_gegenbauer_value(state: SIMD[DType.uint64, 4], n: Int, x: D64, middle: Bool) -> D64:
    """C_n^(alpha)(x) from the state of degree n >= 0."""
    if n == 0 or middle:
        return state[1]
    return _signed(dmul(state[2], state[1]), dlt(x, D64_ZERO) and (n & 1) != 0)


def px_gegenbauer(n: Int, alpha: D64, x: D64) -> D64:
    """C_n^(alpha)(x); 0 for n < 0, and for n > 0 at alpha = 0."""
    if n < 0:
        return D64_ZERO
    var state = PX_GEGENBAUER_START
    var middle = px_gegenbauer_is_middle(alpha, x)
    var twice = dmul(D64_TWO, alpha)
    for k in range(1, n + 1):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        state = px_gegenbauer_step(state, k, alpha, twice, x, middle)
    return px_gegenbauer_value(state, n, x, middle)


def px_laguerre_pair(n: Int, b: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """(r, d, t, 0) with r 2^(512 t) = 1F1(-n; b; x), which is L_n^(b - 1)(x) / L_n^(b - 1)(0), and d 2^(512 t) that ratio less
    the one of degree n - 1; n >= 1, b not one of 0, -1, .. 1 - n."""
    var d = dneg(ddiv(x, b))
    var p = dadd(D64_ONE, d)
    var taken = 0
    for i in range(1, n):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        var k = dfrom_int(i)
        d = ddiv(dsub(dmul(k, d), dmul(x, p)), dadd(k, b))
        p = dadd(p, d)
        if dgt(dabs(p), _PAST):
            p = dmul(p, _DOWN)
            d = dmul(d, _DOWN)
            taken += 1
    return SIMD[DType.uint64, 4](p, d, dfrom_int(taken), D64_ZERO)


def px_grown(value: D64, taken: Int) -> D64:
    """value 2^(512 taken): the infinity past float64's range, 0 below it."""
    var r = value
    for _ in range(min(taken, 5)):  # small-loop(five steps cross the whole range of float64)
        r = dmul(r, _UP)
    for _ in range(min(-taken, 5)):  # small-loop(the same downward)
        r = dmul(r, _DOWN)
    return r


def px_hermite(n: Int, x: D64, factor: D64) -> D64:
    """H_n(x) (`factor` 2) or He_n(x) (`factor` 1): P_k+1 = factor (x P_k - k P_k-1); 0 for n < 0."""
    if n < 0:
        return D64_ZERO
    var low = D64_ZERO
    var high = D64_ONE
    var taken = 0
    if dgt(dabs(x), _1E100):  # the leading power alone, whose steps may overflow
        var by = dmul(factor, x)
        for _ in range(n):  # small-loop(at most eleven factors before the product is infinite: the parity is kept)
            high = dmul(high, by)
            if _sd_is_inf(high):
                break
        return _signed(dabs(high), dlt(x, D64_ZERO) and (n & 1) != 0)
    for i in range(n):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        var next = dmul(factor, dsub(dmul(x, high), dmul(dfrom_int(i), low)))
        low = high
        high = next
        if dgt(dabs(high), _PAST):
            low = dmul(low, _DOWN)
            high = dmul(high, _DOWN)
            taken += 1
    return px_grown(high, taken)


def px_chebyshev(n: Int, first: D64, x: D64) -> D64:
    """The value of degree n >= 0 of the sequence 1, first, 2 x P - ..: T_n (first = x) or U_n (first = 2 x); few degrees."""
    var low = D64_ONE
    var high = first
    if n == 0:
        return low
    for _ in range(1, n):  # small-loop(the degrees of one scalar: the caller's few)
        var next = dsub(dmul(dmul(D64_TWO, x), high), low)
        low = high
        high = next
    return high
