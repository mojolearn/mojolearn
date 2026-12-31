# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVES OF THE ORTHOGONAL POLYNOMIALS IN THEIR CONTINUOUS PARAMETERS over binary64 words: Jacobi's in alpha and in
beta, the shifted Jacobi ones in p and in q, Gegenbauer's and the generalized Laguerre ones in alpha, at a whole degree. One
body for the host loop and the kernels of eval_jacobi, eval_sh_jacobi, eval_gegenbauer and eval_genlaguerre with
`derivative=`, which the gradients of those functions call.

THE METHOD. The three-term recurrence in the degree with the derivative of each of its steps beside it (the rule of a product
and of a quotient, term by term), so a value and its derivative are carried together and nothing is a difference of two
values. Jacobi's runs, as its value does (core/special_poly_d64.mojo `px_jacobi_ratio`), on the differences from the nearer
end of the interval, times C(n + alpha, n), whose own logarithmic derivative is the sum of 1 / (alpha + k), k = 1 .. n.
Gegenbauer's is finite at alpha = 0, where the polynomial itself is 0: 2 T_n(x) / n.

THE DOMAIN. alpha and beta above -1 (p - q above -1 and q above 0), where the polynomials are orthogonal; Gegenbauer's alpha
is any number. 0 at degree 0 and below it; NaN at a fractional degree, at one past 10^6 and outside the domain.

THE CAP. One step a degree, 10^6 steps. No state, no allocation, no launch."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, disnan, dlt, dmul, dneg, dsub, dto_int,
)
from core.special_gamma_d64 import sx_binom
from core.special_orth_d64 import _ends
from core.special_poly_d64 import px_grown, px_is_degree

#: what `sx_orth_slope` is asked for: a function's first parameter, then its second
comptime ORTH_SLOPE_JACOBI = 0
comptime ORTH_SLOPE_SH_JACOBI = 2
comptime ORTH_SLOPE_GEGENBAUER = 4
comptime ORTH_SLOPE_GENLAGUERRE = 5

comptime _MINUS_ONE = bitcast[DType.uint64](Float64(-1.0))
#: 2^600 and 2^-512: values past the first are multiplied by the second, and counted
comptime _PAST = UInt64(0x6570000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)


@always_inline
def _harmonic(base: D64, n: Int) -> D64:
    """The sum of 1 / (base + k), k = 1 .. n."""
    var total = D64_ZERO
    for k in range(1, n + 1):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        total = dadd(total, ddiv(D64_ONE, dadd(base, dfrom_int(k))))
    return total


def _jacobi_pair(n: Int, alpha_in: D64, beta_in: D64, first: D64, second: D64, at: SIMD[DType.uint64, 4]) -> SIMD[DType.uint64, 2]:
    """(P, its derivative as alpha moves by `first` and beta by `second`) of P_n^(alpha, beta), n >= 1, at the point
    `_ends` describes; below 0 by parity, with the parameters exchanged."""
    var below = dlt(at[0], D64_ZERO)
    var alpha = beta_in if below else alpha_in
    var beta = alpha_in if below else beta_in
    var da = second if below else first
    var db = first if below else second
    var y = dneg(at[2] if below else at[1])
    var s = dadd(alpha, beta)
    var ds = dadd(da, db)
    var a1 = dadd(alpha, D64_ONE)
    var s2 = dadd(s, D64_TWO)
    # the difference P_k - P_k-1 over C(k + alpha, k), and its derivative
    var under = dmul(D64_TWO, a1)
    var d = ddiv(dmul(s2, y), under)
    var dd = ddiv(dsub(dmul(ds, y), dmul(d, dmul(D64_TWO, da))), under)
    var p = dadd(D64_ONE, d)
    var dp = dd
    for i in range(1, n):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        var k = dfrom_int(i)
        var t = dadd(dmul(D64_TWO, k), s)
        var t1 = dadd(t, D64_ONE)
        var t2 = dadd(t, D64_TWO)
        var both = dmul(t1, t2)
        var kb = dadd(k, beta)
        var ka = dadd(dadd(k, alpha), D64_ONE)
        var ks = dadd(dadd(k, s), D64_ONE)
        var ratio = ddiv(t2, t)
        var twice = dmul(D64_TWO, k)
        var keep = dmul(twice, dmul(kb, ratio))
        var dkeep = dmul(twice, dsub(dmul(db, ratio), ddiv(dmul(dmul(D64_TWO, kb), ds), dmul(t, t))))
        var over = dmul(D64_TWO, dmul(ka, ks))
        var dover = dmul(D64_TWO, dadd(dmul(da, ks), dmul(ka, ds)))
        var next = ddiv(dadd(dmul(dmul(both, y), p), dmul(keep, d)), over)
        var rise = dmul(y, dadd(dmul(dmul(dadd(t1, t2), ds), p), dmul(both, dp)))
        var held = dadd(dmul(dkeep, d), dmul(keep, dd))
        dd = ddiv(dsub(dadd(rise, held), dmul(next, dover)), over)
        d = next
        p = dadd(p, d)
        dp = dadd(dp, dd)
    var degree = dfrom_int(n)
    var scale = sx_binom(dadd(degree, alpha), degree)
    if below and (n & 1) != 0:
        scale = dneg(scale)
    var lift = D64_ZERO
    if dgt(dabs(da), D64_ZERO):
        lift = dmul(da, _harmonic(alpha, n))
    return SIMD[DType.uint64, 2](dmul(scale, p), dmul(scale, dadd(dp, dmul(p, lift))))


def _recurrence_slope[LAGUERRE: Bool](n: Int, alpha: D64, x: D64) -> D64:
    """d / d alpha of C_n^(alpha)(x), or of L_n^(alpha)(x), n >= 1. k P_k = up P_k-1 - down P_k-2, with up = 2 (k - 1 + alpha) x
    and down = k - 2 + 2 alpha, or up = 2 k - 1 + alpha - x and down = k - 1 + alpha."""
    var low = D64_ZERO
    var high = D64_ONE
    var dlow = D64_ZERO
    var dhigh = D64_ZERO
    var taken = 0
    for i in range(1, n + 1):  # small-loop(the degrees of one scalar: at most SP_DEGREE_MAX)
        var up: D64
        var down: D64
        var dup: D64
        var ddown: D64
        comptime if LAGUERRE:
            up = dsub(dadd(dfrom_int(2 * i - 1), alpha), x)
            down = dadd(dfrom_int(i - 1), alpha)
            dup = D64_ONE
            ddown = D64_ONE
        else:
            dup = dmul(D64_TWO, x)
            up = dmul(dadd(dfrom_int(i - 1), alpha), dup)
            down = dadd(dfrom_int(i - 2), dmul(D64_TWO, alpha))
            ddown = D64_TWO
        var k = dfrom_int(i)
        var next = ddiv(dsub(dmul(up, high), dmul(down, low)), k)
        var held = dsub(dmul(dup, high), dmul(ddown, low))
        var dnext = ddiv(dadd(held, dsub(dmul(up, dhigh), dmul(down, dlow))), k)
        low = high
        high = next
        dlow = dhigh
        dhigh = dnext
        if dgt(dabs(high), _PAST) or dgt(dabs(dhigh), _PAST):
            low = dmul(low, _DOWN)
            high = dmul(high, _DOWN)
            dlow = dmul(dlow, _DOWN)
            dhigh = dmul(dhigh, _DOWN)
            taken += 1
    return px_grown(dhigh, taken)


def sx_orth_slope(n: D64, a: D64, b: D64, c: D64, which: Int) -> D64:
    """The derivative `which` names (ORTH_SLOPE_*, module note): of eval_jacobi at (n, a, b, c) in a or b, of eval_sh_jacobi
    likewise, of eval_gegenbauer or eval_genlaguerre at (n, a, b) in a."""
    if disnan(a) or disnan(b) or disnan(c) or not px_is_degree(n):
        return D64_NAN
    var degree = dto_int(n)
    if which >= ORTH_SLOPE_GEGENBAUER:
        if which == ORTH_SLOPE_GENLAGUERRE and not dgt(a, _MINUS_ONE):
            return D64_NAN
        if degree < 1:
            return D64_ZERO
        if which == ORTH_SLOPE_GEGENBAUER:
            return _recurrence_slope[False](degree, a, b)
        return _recurrence_slope[True](degree, a, b)
    var shifted = which >= ORTH_SLOPE_SH_JACOBI
    var alpha = dsub(a, b) if shifted else a
    var beta = dsub(b, D64_ONE) if shifted else b
    if not dgt(alpha, _MINUS_ONE) or not dgt(beta, _MINUS_ONE):
        return D64_NAN
    if degree < 1:
        return D64_ZERO
    var second = (which & 1) != 0
    var first_step = D64_ZERO if second else D64_ONE
    var second_step = D64_ONE if second else D64_ZERO
    if shifted and second:  # q moves alpha = p - q down and beta = q - 1 up
        first_step = _MINUS_ONE
    var pair = _jacobi_pair(degree, alpha, beta, first_step, second_step, _ends(c, D64_ONE if shifted else D64_ZERO))
    if not shifted:
        return pair[1]
    # over C(2 n + p - 1, n), whose logarithmic derivative in p is the sum of 1 / (n + p - 1 + k), k = 1 .. n
    var slope = pair[1]
    if not second:
        slope = dsub(slope, dmul(pair[0], _harmonic(dsub(dadd(n, a), D64_ONE), degree)))
    return ddiv(slope, sx_binom(dsub(dadd(dmul(D64_TWO, n), a), D64_ONE), n))
