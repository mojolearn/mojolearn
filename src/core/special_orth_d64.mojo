# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ORTHOGONAL POLYNOMIALS AT A POINT AND THE NODES OF THEIR GAUSS RULES over binary64 words (lane w766, 2026-12-23), one
body each for the host loop and every kernel: SciPy's eval_* and roots_* functions.

A DEGREE. A whole one up to 10^6 runs core/special_poly_d64.mojo's recurrences; Chebyshev's polynomials past degree 64, and
at any fractional one, are cos(n acos x) and its companions, with no loop. A fractional degree is the hypergeometric function
SciPy's docstrings define it by (core/special_hyper_d64.mojo). A whole degree past 10^6 answers NaN (not Chebyshev's).

A NODE is found by itself, so every node is an independent unit on every column: node i is the i-th eigenvalue of the
symmetric tridiagonal matrix of the family's recurrence (G. H. Golub and J. H. Welsch, 1969), bracketed by the count of
negative pivots of T - x (Sturm's sequence) and halved to float64's resolution, then refined by Newton's steps on the
polynomial. Its weight is mu_0 / sum_k p_k(x)^2 over the orthonormal polynomials, a sum of positive terms (Laguerre's from
the last difference, which keeps the digits of the nodes beside 0). A symmetric rule computes the upper half and mirrors it.
Chebyshev's rules are closed forms.

THE CAPS: at most 90 halvings, each one pass over the degree; three Newton steps. No state, no allocation, no launch."""
from std.memory import bitcast
from core.atan_d64 import datan2_words
from core.d64_math import D64_PI, dcosh, dcospi, dsinh, dsinpi
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dge, dgt, disnan, dle, dlt, dmul,
    dneg, dsqrt, dsub, dto_int,
)
from core.special_d64 import sd_log1p_core, _sd_is_inf, _sd_is_integer
from core.special_elem_d64 import sx_sincos
from core.special_gamma_d64 import sx_binom, sx_is_odd, sx_poch, sx_rgamma
from core.special_hyper_d64 import sx_hyp1f1, sx_hyp2f1_at
from core.special_poly_d64 import (
    px_chebyshev, px_gegenbauer, px_grown, px_hermite, px_is_degree, px_jacobi, px_laguerre_pair, px_legendre,
)

comptime _MINUS_ONE = bitcast[DType.uint64](Float64(-1.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _SIXTY_FOUR = bitcast[DType.uint64](Float64(64.0))
comptime _1EM300 = bitcast[DType.uint64](Float64(1.0e-300))
#: 2^256, 2^-256 and 2^-512
comptime _BIG = UInt64(0x4FF0000000000000)
comptime _SMALL = UInt64(0x2FF0000000000000)
comptime _SMALLER = UInt64(0x1FF0000000000000)

#: the families of the matrix (`_diagonal`, `_square`)
comptime NODES_JACOBI = 0
comptime NODES_LAGUERRE = 1
comptime NODES_HERMITE = 2


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


# ---------------------------------------------------------------- Legendre and Jacobi


@always_inline
def _ends(x: D64, shifted: D64) -> SIMD[DType.uint64, 4]:
    """(X, 1 - X, 1 + X, 1 - |X|) with X = x, or X = 2 x - 1 where `shifted` is not 0, each from x by one rounding."""
    if deq(shifted, D64_ZERO):
        return SIMD[DType.uint64, 4](x, dsub(D64_ONE, x), dadd(D64_ONE, x), dsub(D64_ONE, dabs(x)))
    var point = dsub(dmul(D64_TWO, x), D64_ONE)
    var above = dmul(D64_TWO, dsub(D64_ONE, x))
    var below = dmul(D64_TWO, x)
    return SIMD[DType.uint64, 4](point, above, below, below if dlt(point, D64_ZERO) else above)


def sx_eval_legendre(n: D64, x: D64, shifted: D64) -> D64:
    """P_n(x), or P_n(2 x - 1) (`shifted` 1), of a real n and x; P_-n-1 = P_n. For a fractional n NaN below the interval,
    where the function is complex."""
    if disnan(n) or disnan(x) or _sd_is_inf(n):
        return D64_NAN
    var at = _ends(x, shifted)
    if px_is_degree(n):
        return px_legendre(dto_int(n), at[0], at[3])
    if _sd_is_integer(n):
        return D64_NAN
    return sx_hyp2f1_at(dneg(n), dadd(n, D64_ONE), D64_ONE, dmul(D64_HALF, at[1]), dmul(D64_HALF, at[2]))


def _jacobi_at(n: D64, alpha: D64, beta: D64, at: SIMD[DType.uint64, 4]) -> D64:
    """P_n^(alpha, beta) at the point `_ends` describes."""
    if px_is_degree(n):
        var below = dlt(at[0], D64_ZERO) and dgt(beta, _MINUS_ONE)
        return px_jacobi(dto_int(n), alpha, beta, at[2] if below else at[1], below)
    if _sd_is_integer(n):
        return D64_NAN
    var top = dadd(dadd(dadd(n, alpha), beta), D64_ONE)
    var ratio = sx_hyp2f1_at(dneg(n), top, dadd(alpha, D64_ONE), dmul(D64_HALF, at[1]), dmul(D64_HALF, at[2]))
    return dmul(sx_binom(dadd(n, alpha), n), ratio)


def sx_eval_jacobi(n: D64, alpha: D64, beta: D64, x: D64) -> D64:
    """P_n^(alpha, beta)(x) of real arguments; 0 for a whole n < 0."""
    if disnan(n) or disnan(alpha) or disnan(beta) or disnan(x) or _sd_is_inf(n) or _sd_is_inf(alpha) or _sd_is_inf(beta):
        return D64_NAN
    return _jacobi_at(n, alpha, beta, _ends(x, D64_ZERO))


def sx_eval_sh_jacobi(n: D64, p: D64, q: D64, x: D64) -> D64:
    """G_n^(p, q)(x) = P_n^(p - q, q - 1)(2 x - 1) / C(2 n + p - 1, n)."""
    if disnan(n) or disnan(p) or disnan(q) or disnan(x) or _sd_is_inf(n) or _sd_is_inf(p) or _sd_is_inf(q):
        return D64_NAN
    var value = _jacobi_at(n, dsub(p, q), dsub(q, D64_ONE), _ends(x, D64_ONE))
    return ddiv(value, sx_binom(dsub(dadd(dmul(D64_TWO, n), p), D64_ONE), n))


def sx_eval_gegenbauer(n: D64, alpha: D64, x: D64) -> D64:
    """C_n^(alpha)(x) of real arguments; 0 for a whole n < 0."""
    if disnan(n) or disnan(alpha) or disnan(x) or _sd_is_inf(n) or _sd_is_inf(alpha):
        return D64_NAN
    if px_is_degree(n):
        return px_gegenbauer(dto_int(n), alpha, x)
    if _sd_is_integer(n):
        return D64_NAN
    var twice = dmul(D64_TWO, alpha)
    var at = _ends(x, D64_ZERO)
    var ratio = sx_hyp2f1_at(
        dneg(n), dadd(n, twice), dadd(alpha, D64_HALF), dmul(D64_HALF, at[1]), dmul(D64_HALF, at[2]))
    return dmul(dmul(sx_poch(twice, n), sx_rgamma(dadd(n, D64_ONE))), ratio)


# ---------------------------------------------------------------- Chebyshev


@always_inline
def _chebyshev_point(x: D64, form: D64) -> SIMD[DType.uint64, 4]:
    """`_ends` of x (form 0), x / 2 (form 1) or 2 x - 1 (form 2)."""
    if deq(form, D64_ONE):
        return _ends(dmul(D64_HALF, x), D64_ZERO)
    return _ends(x, form)


def sx_eval_chebyt(n: D64, x: D64, form: D64) -> D64:
    """T_n(x) (form 0), C_n(x) = 2 T_n(x / 2) (1) or T_n(2 x - 1) (2) of real arguments, T_-n = T_n. NaN below the interval at
    a fractional n."""
    if disnan(n) or disnan(x) or _sd_is_inf(n):
        return D64_NAN
    var at = _chebyshev_point(x, form)
    var degree = dabs(n)
    var value: D64
    if _sd_is_integer(n) and dle(degree, _SIXTY_FOUR):
        value = px_chebyshev(dto_int(degree), at[0], at[0])
    else:
        var whole = _sd_is_integer(n)
        var negative = dlt(at[0], D64_ZERO)
        var gap = at[3]
        if dlt(gap, D64_ZERO):
            if negative and not whole:
                return D64_NAN
            var rise = dneg(gap)
            value = dcosh(dmul(degree, sd_log1p_core(dadd(rise, dmul(dsqrt(rise), dsqrt(dadd(rise, D64_TWO)))))))
        else:
            var angle = datan2_words(dsqrt(dmul(gap, dsub(D64_TWO, gap))), dabs(at[0]))
            if negative and not whole:
                angle = dsub(D64_PI, angle)
            value = sx_sincos(dmul(degree, angle))[1]
        value = _signed(value, negative and sx_is_odd(n))
    return dmul(D64_TWO, value) if deq(form, D64_ONE) else value


def sx_eval_chebyu(n: D64, x: D64, form: D64) -> D64:
    """U_n(x) (form 0), S_n(x) = U_n(x / 2) (1) or U_n(2 x - 1) (2) of real arguments; U_-1 = 0 and U_-n = -U_n-2. NaN below
    the interval at a fractional n."""
    if disnan(n) or disnan(x) or _sd_is_inf(n):
        return D64_NAN
    var at = _chebyshev_point(x, form)
    var whole = _sd_is_integer(n)
    var next = dadd(n, D64_ONE)
    if whole and deq(next, D64_ZERO):
        return D64_ZERO
    var turned = whole and dlt(next, D64_ZERO)
    if turned:
        next = dneg(next)
    if whole and dle(next, _SIXTY_FOUR):
        return _signed(px_chebyshev(dto_int(next) - 1, dmul(D64_TWO, at[0]), at[0]), turned)
    var negative = dlt(at[0], D64_ZERO)
    var gap = at[3]
    var value: D64
    if whole and deq(gap, D64_ZERO):
        value = next
    elif dlt(gap, D64_ZERO):
        if negative and not whole:
            return D64_NAN
        var rise = dneg(gap)
        var root = dmul(dsqrt(rise), dsqrt(dadd(rise, D64_TWO)))
        value = ddiv(dsinh(dmul(next, sd_log1p_core(dadd(rise, root)))), root)
    elif deq(gap, D64_ZERO) and not negative:
        value = next
    else:
        var root = dsqrt(dmul(gap, dsub(D64_TWO, gap)))
        var angle = datan2_words(root, dabs(at[0]))
        if negative and not whole:
            angle = dsub(D64_PI, angle)
        value = ddiv(sx_sincos(dmul(next, angle))[0], root)
    # U_m(-x) = (-1)^m U_m(x), m = next - 1
    return _signed(value, turned != (whole and negative and not sx_is_odd(next)))


# ---------------------------------------------------------------- Laguerre and Hermite


def sx_eval_genlaguerre(n: D64, alpha: D64, x: D64) -> D64:
    """L_n^(alpha)(x) of real arguments; 0 for a whole n < 0; NaN for alpha <= -1, as SciPy."""
    if disnan(n) or disnan(alpha) or disnan(x) or _sd_is_inf(n) or _sd_is_inf(alpha) or not dgt(alpha, _MINUS_ONE):
        return D64_NAN
    if px_is_degree(n):
        if dlt(n, D64_ZERO):
            return D64_ZERO
        if deq(n, D64_ZERO):
            return D64_ONE
        var pair = px_laguerre_pair(dto_int(n), dadd(alpha, D64_ONE), x)
        return px_grown(dmul(sx_binom(dadd(n, alpha), n), pair[0]), dto_int(pair[2]))
    if _sd_is_integer(n):
        return D64_NAN
    return dmul(sx_binom(dadd(n, alpha), n), sx_hyp1f1(dneg(n), dadd(alpha, D64_ONE), x))


def sx_eval_hermite(n: D64, x: D64, factor: D64) -> D64:
    """H_n(x) (`factor` 2) or He_n(x) (`factor` 1) of a whole n (NaN for another), 0 for n < 0."""
    if disnan(x) or not px_is_degree(n):
        return D64_NAN
    return px_hermite(dto_int(n), x, factor)


# ---------------------------------------------------------------- the Gauss rules


@always_inline
def _diagonal[KIND: Int](k: Int, a: D64, b: D64) -> D64:
    """The diagonal entry k >= 0 of the family's symmetric tridiagonal matrix."""
    comptime if KIND == NODES_JACOBI:
        var s = dadd(a, b)
        if k == 0:
            return ddiv(dsub(b, a), dadd(s, D64_TWO))
        var t = dadd(dfrom_int(2 * k), s)
        return ddiv(dmul(dsub(b, a), s), dmul(t, dadd(t, D64_TWO)))
    elif KIND == NODES_LAGUERRE:
        return dadd(dfrom_int(2 * k + 1), a)
    else:
        return D64_ZERO


@always_inline
def _square[KIND: Int](k: Int, a: D64, b: D64) -> D64:
    """The square of the entry beside it, between k - 1 and k, k >= 1."""
    var at = dfrom_int(k)
    comptime if KIND == NODES_JACOBI:
        var s = dadd(a, b)
        var t = dadd(dfrom_int(2 * k), s)
        var top = dmul(_FOUR, dmul(dadd(at, a), dadd(at, b)))
        var under = dmul(dmul(t, t), dadd(t, D64_ONE))
        if k == 1:
            return ddiv(top, under)
        return dmul(ddiv(top, under), ddiv(dmul(at, dadd(at, s)), dsub(t, D64_ONE)))
    elif KIND == NODES_LAGUERRE:
        return dmul(at, dadd(at, a))
    else:
        return dmul(at, a)


def _below[KIND: Int](n: Int, a: D64, b: D64, x: D64) -> Int:
    """How many eigenvalues are below x: the negative pivots of T - x."""
    var count = 0
    var pivot = D64_ONE
    for k in range(n):  # small-loop(the matrix of one rule: its degree)
        var fresh = dsub(_diagonal[KIND](k, a, b), x)
        if k > 0:
            fresh = dsub(fresh, ddiv(_square[KIND](k, a, b), pivot))
        if dlt(dabs(fresh), _1EM300):
            fresh = dneg(_1EM300)
        if dlt(fresh, D64_ZERO):
            count += 1
        pivot = fresh
    return count


def _halve[KIND: Int](n: Int, i: Int, a: D64, b: D64, lo_in: D64, hi_in: D64) -> D64:
    """Eigenvalue i (from 0, ascending) between lo and hi."""
    var lo = lo_in
    var hi = hi_in
    for _ in range(90):  # small-loop(the halvings: some sixty to float64's resolution)
        var middle = dmul(D64_HALF, dadd(lo, hi))
        if dle(middle, lo) or dge(middle, hi):
            break
        if _below[KIND](n, a, b, middle) > i:
            hi = middle
        else:
            lo = middle
    return dmul(D64_HALF, dadd(lo, hi))


def _christoffel[KIND: Int](n: Int, a: D64, b: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """(the Newton step p_n / p_n' at x, sum_k p_k(x)^2 2^(-512 t), t, 0) of the orthonormal polynomials with p_0 = 1: by the
    Christoffel-Darboux formula p_n' = sum p_k^2 / (sqrt(B_n) p_n-1) at a root."""
    var before = D64_ZERO
    var here = D64_ONE
    var side = D64_ZERO
    var total = D64_ZERO
    var taken = 0
    var step = D64_ZERO
    for k in range(n):  # small-loop(the degrees of one rule)
        var next = dsub(dmul(dsub(x, _diagonal[KIND](k, a, b)), here), dmul(side, before))
        total = dadd(total, dmul(here, here))
        if k == n - 1:
            step = dmul(ddiv(here, total), next)
            break
        side = dsqrt(_square[KIND](k + 1, a, b))
        before = here
        here = ddiv(next, side)
        if dgt(dabs(here), _BIG):
            here = dmul(here, _SMALL)
            before = dmul(before, _SMALL)
            total = dmul(total, _SMALLER)
            taken += 1
    return SIMD[DType.uint64, 4](step, total, dfrom_int(taken), D64_ZERO)


def _refined[KIND: Int](n: Int, a: D64, b: D64, start: D64, mass: D64, still: Bool) -> SIMD[DType.uint64, 2]:
    """(node, weight) from the bracketed node; a node that is exact (`still`) stays."""
    var x = start
    if not still:
        x = dsub(x, _christoffel[KIND](n, a, b, x)[0])
    var last = _christoffel[KIND](n, a, b, x)
    return SIMD[DType.uint64, 2](x, px_grown(ddiv(mass, last[1]), -dto_int(last[2])))


def sx_nodes_jacobi(n: Int, i: Int, alpha: D64, beta: D64, mass: D64) -> SIMD[DType.uint64, 2]:
    """(node i, its weight) of the n-point rule for (1 - x)^alpha (1 + x)^beta on [-1, 1], `mass` its integral."""
    if deq(alpha, beta):
        var j = max(i, n - 1 - i)
        var still = 2 * j == n - 1
        var start = D64_ZERO if still else _halve[NODES_JACOBI](n, j, alpha, beta, D64_ZERO, D64_ONE)
        var half = _refined[NODES_JACOBI](n, alpha, beta, start, mass, still)
        return SIMD[DType.uint64, 2](_signed(half[0], j != i), half[1])
    var start = _halve[NODES_JACOBI](n, i, alpha, beta, _MINUS_ONE, D64_ONE)
    return _refined[NODES_JACOBI](n, alpha, beta, start, mass, False)


def sx_nodes_hermite(n: Int, i: Int, square: D64, mass: D64) -> SIMD[DType.uint64, 2]:
    """(node i, its weight) of the n-point rule for exp(-x^2) (`square` 1/2) or exp(-x^2 / 2) (1), `mass` its integral."""
    var j = max(i, n - 1 - i)
    var still = 2 * j == n - 1
    var start = D64_ZERO
    if not still:
        var top = dadd(dmul(D64_TWO, dsqrt(dmul(dfrom_int(n), square))), D64_ONE)
        start = _halve[NODES_HERMITE](n, j, square, D64_ZERO, D64_ZERO, top)
    var half = _refined[NODES_HERMITE](n, square, D64_ZERO, start, mass, still)
    return SIMD[DType.uint64, 2](_signed(half[0], j != i), half[1])


def sx_nodes_laguerre(n: Int, i: Int, alpha: D64, factor: D64) -> SIMD[DType.uint64, 2]:
    """(node i, its weight) of the n-point rule for x^alpha exp(-x), `factor` = Gamma(alpha + 1) / (C(n + alpha, n) n^2): with
    R = L_n / L_n(0) and d its last difference, x R' = n d, so Newton's step is x R / (n d) and the weight factor x / d^2."""
    var b = dadd(alpha, D64_ONE)
    var top = dadd(dadd(dfrom_int(4 * n), dmul(D64_TWO, dabs(alpha))), _SIX)
    var x = _halve[NODES_LAGUERRE](n, i, alpha, D64_ZERO, D64_ZERO, top)
    for _ in range(2):  # small-loop(Newton's steps)
        var pair = px_laguerre_pair(n, b, x)
        x = dsub(x, dmul(x, ddiv(pair[0], dmul(dfrom_int(n), pair[1]))))
    var last = px_laguerre_pair(n, b, x)
    var weight = ddiv(ddiv(dmul(factor, x), last[1]), last[1])
    return SIMD[DType.uint64, 2](x, px_grown(weight, -2 * dto_int(last[2])))


def sx_nodes_chebyshev(n: Int, i: Int, second: D64) -> SIMD[DType.uint64, 2]:
    """(node i, its weight) of Chebyshev's rule of the first kind, 1 / sqrt(1 - x^2), or of the `second`, sqrt(1 - x^2)."""
    if deq(second, D64_ZERO):
        return SIMD[DType.uint64, 2](
            dsinpi(ddiv(dfrom_int(2 * i + 1 - n), dfrom_int(2 * n))), ddiv(D64_PI, dfrom_int(n)))
    var under = dfrom_int(n + 1)
    var turn = ddiv(dfrom_int(n - i), under)
    var s = dsinpi(turn)
    return SIMD[DType.uint64, 2](dcospi(turn), ddiv(dmul(D64_PI, dmul(s, s)), under))
