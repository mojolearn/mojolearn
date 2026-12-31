# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT EACH FAMILY OF ORTHOGONAL POLYNOMIALS IS, in numbers, once a polynomial and on the host: the words its coefficients'
recurrence, its values and its weight function are computed from (orthopoly/cells.mojo), its leading coefficient and its norm.
The families are core/special_orth_rule.mojo's ORTH_*; the Gauss rule and the domain of the parameters are that module's
`orth_rule`.

THE COEFFICIENTS (`OrthEquation`). Each family solves a differential equation whose terms move a power of x by two, one or
none, so the coefficient of x^j follows from those of x^(j + 1) and x^(j + 2):
  c_j = -((j + 2) (j + 1) q0 c_j+2 + (j + 1) (q1 + j q2) c_j+1) / ((n - j) (q3 + (n + j) q4)), from c_n down.
  Jacobi's (1 - x^2) y'' + (beta - alpha - (alpha + beta + 2) x) y' + n (n + alpha + beta + 1) y = 0: q = (1, beta - alpha, 0,
  alpha + beta + 1, 1), and on [-2, 2] q0 = 4; on [0, 1], x (1 - x) y'' + (q - (p + 1) x) y' + n (n + p) y = 0: (0, q, 1, p,
  1); Laguerre's x y'' + (alpha + 1 - x) y' + n y = 0: (0, alpha + 1, 1, 1, 0); Hermite's y'' - 2 x y' + 2 n y = 0: (1, 0, 0,
  2, 0) and y'' - x y' + n y = 0: (1, 0, 0, 1, 0).
Where only one term stands (every family but Jacobi's with alpha other than beta) a coefficient is a product of ratios, right
to a few units in the last place at any degree: SciPy's are the products of the roots, whose errors grow.

THE NORM is the square root of the integral of p(x)^2 times the weight function: `mass` times a closed factor, or a product of
the ratios of two degrees' squared norms; each root is taken by itself, so no product of squares leaves float64's range.
AT DEGREE 0 it is SciPy's number, which is not that integral's root in every family: 1 of Jacobi's and of the five SciPy makes of
it (chebyu, gegenbauer, sh_jacobi, sh_chebyt, sh_chebyu), and twice the root, 2 sqrt(8 pi), of chebyc. SciPy's value is the
contract of `normcoef`; its documentation names no such exception, nor calls it a defect.

A NUMBER PAST float64'S RANGE (a leading coefficient of degree 1100) is carried as a word and a power of 2^512 (`OrthScaled`).
No state, no launch."""
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dlt, dmul, dneg, dsqrt, dsub, dv,
)
from core.special_gamma_d64 import sx_binom
from core.special_orth_d64 import NODES_JACOBI, _square
from core.special_orth_rule import (
    ORTH_CHEBYC, ORTH_CHEBYS, ORTH_CHEBYT, ORTH_CHEBYU, ORTH_GEGENBAUER, ORTH_GENLAGUERRE, ORTH_HERMITE, ORTH_HERMITENORM,
    ORTH_JACOBI, ORTH_LAGUERRE, ORTH_LEGENDRE, ORTH_SH_CHEBYT, ORTH_SH_CHEBYU, ORTH_SH_JACOBI, ORTH_SH_LEGENDRE,
)
from core.special_poly_d64 import px_grown

#: the bodies a value is computed by (orthopoly/cells.mojo `orth_value`), each with a kernel of its own
comptime ORTH_BODY_LEGENDRE = 0
comptime ORTH_BODY_CHEBYT = 1
comptime ORTH_BODY_CHEBYU = 2
comptime ORTH_BODY_JACOBI = 3
comptime ORTH_BODY_GEGENBAUER = 4
comptime ORTH_BODY_LAGUERRE = 5
comptime ORTH_BODY_HERMITE = 6
comptime ORTH_BODIES = 7

comptime _FOUR = UInt64(0x4010000000000000)
comptime _SIXTEEN = UInt64(0x4030000000000000)
comptime _QUARTER =UInt64(0x3FD0000000000000)
#: 2^300 and 2^-300, 2^512 and 2^-512
comptime ORTH_PAST = UInt64(0x52B0000000000000)
comptime ORTH_UNDER = UInt64(0x2D30000000000000)
comptime ORTH_UP = UInt64(0x5FF0000000000000)
comptime ORTH_DOWN = UInt64(0x1FF0000000000000)


@fieldwise_init
struct OrthScaled(ImplicitlyCopyable, Movable):
    """word 2^(512 taken), the word's size within 2^-300 .. 2^300 (or 0)."""
    var word: D64
    var taken: Int

    def times(self, x: D64) -> OrthScaled:
        """This times a number whose size is within 2^-200 .. 2^200 (or 0)."""
        var word = dmul(self.word, x)
        var size = dabs(word)
        if dgt(size, ORTH_PAST):
            return OrthScaled(dmul(word, ORTH_DOWN), self.taken + 1)
        if dlt(size, ORTH_UNDER) and dgt(size, D64_ZERO):
            return OrthScaled(dmul(word, ORTH_UP), self.taken - 1)
        return OrthScaled(word, self.taken)

    def value(self) -> D64:
        """The number itself: infinite past float64's range, 0 below it."""
        return px_grown(self.word, self.taken)


@fieldwise_init
struct OrthEquation(ImplicitlyCopyable, Movable):
    """q0 .. q4 of the module note."""
    var q0: D64
    var q1: D64
    var q2: D64
    var q3: D64
    var q4: D64


@fieldwise_init
struct OrthWeight(ImplicitlyCopyable, Movable):
    """The weight function (u0 + u1 x)^e1 (v0 + v1 x)^e2 exp(-(z1 x + z2 x^2)) and its interval."""
    var u0: D64
    var u1: D64
    var e1: D64
    var v0: D64
    var v1: D64
    var e2: D64
    var z1: D64
    var z2: D64
    var low: Float64
    var high: Float64


@fieldwise_init
struct OrthForm(ImplicitlyCopyable, Movable):
    """How a value is computed: the body, the two parameters it takes, its form word (`shifted`, Chebyshev's form, Hermite's
    factor) and what the polynomial is of the body's value."""
    var body: Int
    var a: D64
    var b: D64
    var form: D64
    var factor: D64


def orth_equation(family: Int, a: D64, b: D64) -> OrthEquation:
    """The family's equation; a and b as `orth_rule` takes them."""
    var zero = D64_ZERO
    var one = D64_ONE
    if family == ORTH_JACOBI:
        return OrthEquation(one, dsub(b, a), zero, dadd(dadd(a, b), one), one)
    if family == ORTH_LEGENDRE:
        return OrthEquation(one, zero, zero, one, one)
    if family == ORTH_CHEBYT:
        return OrthEquation(one, zero, zero, zero, one)
    if family == ORTH_CHEBYU:
        return OrthEquation(one, zero, zero, D64_TWO, one)
    if family == ORTH_CHEBYC:
        return OrthEquation(_FOUR, zero, zero, zero, one)
    if family == ORTH_CHEBYS:
        return OrthEquation(_FOUR, zero, zero, D64_TWO, one)
    if family == ORTH_GEGENBAUER:  # Jacobi's of alpha - 1/2 twice
        return OrthEquation(one, zero, zero, dmul(D64_TWO, a), one)
    if family == ORTH_LAGUERRE:
        return OrthEquation(zero, one, one, one, zero)
    if family == ORTH_GENLAGUERRE:
        return OrthEquation(zero, dadd(a, one), one, one, zero)
    if family == ORTH_HERMITE:
        return OrthEquation(one, zero, zero, D64_TWO, zero)
    if family == ORTH_HERMITENORM:
        return OrthEquation(one, zero, zero, one, zero)
    if family == ORTH_SH_LEGENDRE:  # p = q = 1
        return OrthEquation(zero, one, one, one, one)
    if family == ORTH_SH_CHEBYT:  # p = 0, q = 1/2
        return OrthEquation(zero, D64_HALF, one, zero, one)
    if family == ORTH_SH_CHEBYU:  # p = 2, q = 3/2
        return OrthEquation(zero, dadd(one, D64_HALF), one, D64_TWO, one)
    return OrthEquation(zero, b, one, a, one)


def orth_weight(family: Int, a: D64, b: D64) -> OrthWeight:
    """The family's weight function and interval."""
    var zero = D64_ZERO
    var one = D64_ONE
    var minus = dneg(one)
    var infinite = dv(D64_INF)
    if family == ORTH_LAGUERRE or family == ORTH_GENLAGUERRE:
        var order = a if family == ORTH_GENLAGUERRE else zero
        return OrthWeight(one, zero, zero, zero, one, order, one, zero, 0.0, infinite)
    if family == ORTH_HERMITE or family == ORTH_HERMITENORM:
        var square = one if family == ORTH_HERMITE else D64_HALF
        return OrthWeight(one, zero, zero, one, zero, zero, zero, square, -infinite, infinite)
    if family >= ORTH_SH_LEGENDRE:  # on [0, 1]
        var first = zero
        var second = zero
        if family == ORTH_SH_CHEBYT:
            first = dneg(D64_HALF)
            second = first
        elif family == ORTH_SH_CHEBYU:
            first = D64_HALF
            second = first
        elif family == ORTH_SH_JACOBI:
            first = dsub(a, b)
            second = dsub(b, one)
        return OrthWeight(one, minus, first, zero, one, second, zero, zero, 0.0, 1.0)
    if family == ORTH_CHEBYC or family == ORTH_CHEBYS:  # on [-2, 2]
        var each = D64_HALF if family == ORTH_CHEBYS else dneg(D64_HALF)
        return OrthWeight(one, dneg(D64_HALF), each, one, D64_HALF, each, zero, zero, -2.0, 2.0)
    var left = zero
    var right = zero
    if family == ORTH_CHEBYT or family == ORTH_CHEBYU:
        left = D64_HALF if family == ORTH_CHEBYU else dneg(D64_HALF)
        right = left
    elif family == ORTH_GEGENBAUER:
        left = dsub(a, D64_HALF)
        right = left
    elif family == ORTH_JACOBI:
        left = a
        right = b
    return OrthWeight(one, minus, left, one, one, right, zero, zero, -1.0, 1.0)


def orth_leading(family: Int, n: Int, a: D64, b: D64) -> OrthScaled:
    """The coefficient of x^n in the family's own normalization, by its n factors."""
    var lead = OrthScaled(D64_ONE, 0)
    if family == ORTH_CHEBYC and n == 0:
        return OrthScaled(D64_TWO, 0)
    if family == ORTH_CHEBYC or family == ORTH_CHEBYS or family == ORTH_HERMITENORM or family == ORTH_SH_JACOBI:
        return lead
    for k in range(1, n + 1):  # small-loop(the degree of one polynomial: at most 10^6, once a call)
        var at = dfrom_int(k)
        if family == ORTH_CHEBYT or family == ORTH_CHEBYU or family == ORTH_HERMITE:
            if family != ORTH_CHEBYT or k > 1:
                lead = lead.times(D64_TWO)
        elif family == ORTH_SH_CHEBYT or family == ORTH_SH_CHEBYU:
            lead = lead.times(D64_TWO if family == ORTH_SH_CHEBYT and k == 1 else _FOUR)
        elif family == ORTH_LAGUERRE or family == ORTH_GENLAGUERRE:
            lead = lead.times(ddiv(dneg(D64_ONE), at))
        else:  # a product, then a quotient: 1 3 5 .. / (1 2 3 ..) keeps its whole numbers as long as it can
            var top: D64
            var under = at
            if family == ORTH_LEGENDRE:
                top = dfrom_int(2 * k - 1)
            elif family == ORTH_SH_LEGENDRE:
                top = dfrom_int(4 * k - 2)
            elif family == ORTH_GEGENBAUER:
                top = dmul(D64_TWO, dadd(dfrom_int(k - 1), a))
            else:
                top = dadd(dfrom_int(n + k), dadd(a, b))
                under = dfrom_int(2 * k)
            lead = _over(lead.times(top), under)
    return lead


def _over(x: OrthScaled, under: D64) -> OrthScaled:
    """x / under, one rounding."""
    var word = ddiv(x.word, under)
    if dlt(dabs(word), ORTH_UNDER) and dgt(dabs(word), D64_ZERO):
        return OrthScaled(dmul(word, ORTH_UP), x.taken - 1)
    return OrthScaled(word, x.taken)


def orth_norm(family: Int, n: Int, a: D64, b: D64, mass: D64) -> OrthScaled:
    """The norm in the family's own normalization (module note); `mass` the weight function's integral."""
    if n == 0 and (family == ORTH_JACOBI or family == ORTH_CHEBYU or family == ORTH_GEGENBAUER or family >= ORTH_SH_CHEBYT):
        return OrthScaled(D64_ONE, 0)  # (AT DEGREE 0, module note)
    var share = D64_ONE
    if family == ORTH_LEGENDRE or family == ORTH_SH_LEGENDRE:
        share = ddiv(D64_ONE, dfrom_int(2 * n + 1))
    elif family == ORTH_CHEBYT or family == ORTH_SH_CHEBYT:
        share = D64_HALF if n > 0 else D64_ONE
    elif family == ORTH_CHEBYC:
        share = D64_TWO if n > 0 else _SIXTEEN  # (the integral's is 4 at degree 0: module note)
    var norm = OrthScaled(dsqrt(dmul(mass, share)), 0)
    if (family <= ORTH_CHEBYS or family == ORTH_LAGUERRE or family == ORTH_SH_LEGENDRE or family == ORTH_SH_CHEBYT
            or family == ORTH_SH_CHEBYU):
        return norm
    var s = dadd(a, b)
    for i in range(1, n + 1):  # small-loop(the degree of one polynomial: at most 10^6, once a call)
        var k = dfrom_int(i)
        var ratio: D64
        if family == ORTH_HERMITE:
            ratio = dfrom_int(2 * i)
        elif family == ORTH_HERMITENORM:
            ratio = k
        elif family == ORTH_GENLAGUERRE:
            ratio = ddiv(dadd(k, a), k)
        elif family == ORTH_GEGENBAUER:
            var before = dfrom_int(i - 1)
            ratio = ddiv(dmul(dadd(before, dmul(D64_TWO, a)), dadd(before, a)), dmul(k, dadd(k, a)))
        elif family == ORTH_SH_JACOBI:  # the squared norms of polynomials that lead with 1 differ by the recurrence's own entry
            ratio = dmul(_QUARTER, _square[NODES_JACOBI](i, dsub(a, b), dsub(b, D64_ONE)))
        elif i == 1:
            ratio = ddiv(dmul(dadd(D64_ONE, a), dadd(D64_ONE, b)), dadd(s, dfrom_int(3)))
        else:
            var t = dadd(dfrom_int(2 * i), s)
            var first = ddiv(dsub(t, D64_ONE), dadd(t, D64_ONE))
            ratio = dmul(first, ddiv(dmul(dadd(k, a), dadd(k, b)), dmul(k, dadd(k, s))))
        norm = norm.times(dsqrt(ratio))
    return norm


def orth_form(family: Int, n: Int, a: D64, b: D64) -> OrthForm:
    """The body of the family's values."""
    var zero = D64_ZERO
    var one = D64_ONE
    if family == ORTH_LEGENDRE or family == ORTH_SH_LEGENDRE:
        return OrthForm(ORTH_BODY_LEGENDRE, zero, zero, one if family == ORTH_SH_LEGENDRE else zero, one)
    if family == ORTH_CHEBYT or family == ORTH_CHEBYC or family == ORTH_SH_CHEBYT:
        var form = one if family == ORTH_CHEBYC else (D64_TWO if family == ORTH_SH_CHEBYT else zero)
        return OrthForm(ORTH_BODY_CHEBYT, zero, zero, form, one)
    if family == ORTH_CHEBYU or family == ORTH_CHEBYS or family == ORTH_SH_CHEBYU:
        var form = one if family == ORTH_CHEBYS else (D64_TWO if family == ORTH_SH_CHEBYU else zero)
        return OrthForm(ORTH_BODY_CHEBYU, zero, zero, form, one)
    if family == ORTH_JACOBI:
        return OrthForm(ORTH_BODY_JACOBI, a, b, zero, one)
    if family == ORTH_SH_JACOBI:
        var degree = dfrom_int(n)
        var under = sx_binom(dsub(dadd(dmul(D64_TWO, degree), a), one), degree)
        return OrthForm(ORTH_BODY_JACOBI, dsub(a, b), dsub(b, one), one, ddiv(one, under))
    if family == ORTH_GEGENBAUER:
        return OrthForm(ORTH_BODY_GEGENBAUER, a, zero, zero, one)
    if family == ORTH_HERMITE or family == ORTH_HERMITENORM:
        return OrthForm(ORTH_BODY_HERMITE, zero, zero, D64_TWO if family == ORTH_HERMITE else one, one)
    return OrthForm(ORTH_BODY_LAGUERRE, a if family == ORTH_GENLAGUERRE else zero, zero, zero, one)
