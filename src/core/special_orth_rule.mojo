# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE FIFTEEN ORTHOGONAL FAMILIES AND THE GAUSS RULE OF EACH: which nodes a family's rule has and the words its element step
reads, once a call on the host. scipy.special's roots_* functions (core/special_elem_entry.mojo `_admit_rule`) and the
polynomials legendre .. sh_jacobi (orthopoly/) take a rule's domain, its refusals in SciPy's words and the integral of its
weight function from here, and its nodes from `orth_rule_node`, which calls core/special_orth_d64.mojo's bodies.

The families' numbers are written into a polynomial's `evaluation` words, which a caller may keep: a number is never given to
another family.

COST. `orth_rule` once a call; a node as core/special_orth_d64.mojo says. No state, no allocation, no launch."""
from core.d64_math import D64_PI
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dexp, dmul, dpow, dsqrt, dsub, dv, dw,
)
from core.special_gamma_d64 import sx_beta, sx_binom, sx_gamma
from core.special_orth_d64 import sx_nodes_chebyshev, sx_nodes_hermite, sx_nodes_jacobi, sx_nodes_laguerre

comptime ORTH_LEGENDRE = 0
comptime ORTH_CHEBYT = 1
comptime ORTH_CHEBYU = 2
comptime ORTH_CHEBYC = 3
comptime ORTH_CHEBYS = 4
comptime ORTH_JACOBI = 5
comptime ORTH_LAGUERRE = 6
comptime ORTH_GENLAGUERRE = 7
comptime ORTH_HERMITE = 8
comptime ORTH_HERMITENORM = 9
comptime ORTH_GEGENBAUER = 10
comptime ORTH_SH_LEGENDRE = 11
comptime ORTH_SH_CHEBYT = 12
comptime ORTH_SH_CHEBYU = 13
comptime ORTH_SH_JACOBI = 14
comptime ORTH_FAMILIES = 15

#: the element steps of the rules (`orth_rule_node`): Jacobi's on [-1, 1], Laguerre's, Hermite's, Chebyshev's on [-1, 1],
#: Chebyshev's stretched to [-2, 2] or moved to [0, 1], Jacobi's moved to [0, 1]
comptime ORTH_NODE_JACOBI = 0
comptime ORTH_NODE_LAGUERRE = 1
comptime ORTH_NODE_HERMITE = 2
comptime ORTH_NODE_CHEBYSHEV = 3
comptime ORTH_NODE_CHEBYSHEV_ON = 4
comptime ORTH_NODE_JACOBI_ON = 5


@fieldwise_init
struct OrthRule(ImplicitlyCopyable, Movable):
    """A rule's element step, the three words it reads beside the number of points, and the integral of the weight function."""
    var node: Int
    var one: D64
    var two: D64
    var three: D64
    var mass: D64


def orth_rule(family: Int, n: Float64, a: D64, b: D64) raises -> OrthRule:
    """The rule of `n` points, a whole number from 1 on, of a family with the parameters a and b (alpha and beta; p and q of
    the shifted Jacobi polynomials; alpha alone of Gegenbauer's and the generalized Laguerre ones)."""
    var zero = D64_ZERO
    if family == ORTH_LEGENDRE:
        return OrthRule(ORTH_NODE_JACOBI, zero, zero, D64_TWO, D64_TWO)
    if family == ORTH_JACOBI:
        if not (dv(a) > -1.0) or not (dv(b) > -1.0) or not (dv(a) + dv(b) < 1.0e300):
            raise Error("ValueError: alpha and beta must be greater than -1.")
        var sum = dadd(dadd(a, b), D64_ONE)
        var by_logarithm = dv(sum) > 1001.0
        var shape = sx_beta(dadd(a, D64_ONE), dadd(b, D64_ONE), by_logarithm)
        var mass: D64
        if by_logarithm:
            mass = dexp(dadd(dmul(sum, dw(0.6931471805599453)), shape))
        else:
            mass = dmul(dpow(D64_TWO, sum), shape)
        return OrthRule(ORTH_NODE_JACOBI, a, b, mass, mass)
    if family == ORTH_GEGENBAUER:
        if not (dv(a) > -0.5) or not (dv(a) < 1.0e300):
            raise Error("ValueError: alpha must be greater than -0.5.")
        if dv(a) == 0.0:  # the limit SciPy takes: Chebyshev's rule of the first kind
            return OrthRule(ORTH_NODE_CHEBYSHEV, zero, zero, zero, D64_PI)
        var each = dsub(a, D64_HALF)
        var mass = sx_beta(dadd(a, D64_HALF), D64_HALF, False)
        return OrthRule(ORTH_NODE_JACOBI, each, each, mass, mass)
    if family == ORTH_GENLAGUERRE or family == ORTH_LAGUERRE:
        var order = zero
        if family == ORTH_GENLAGUERRE:
            order = a
            if not (dv(a) > -1.0) or not (dv(a) < 1.0e300):
                raise Error("ValueError: alpha must be greater than -1.")
        var mass = sx_gamma(dadd(order, D64_ONE))
        var degree = dw(n)
        var factor = ddiv(ddiv(ddiv(mass, sx_binom(dadd(degree, order), degree)), degree), degree)
        return OrthRule(ORTH_NODE_LAGUERRE, order, factor, zero, mass)
    if family == ORTH_HERMITE or family == ORTH_HERMITENORM:
        var square = D64_HALF if family == ORTH_HERMITE else D64_ONE
        var mass = dsqrt(D64_PI if family == ORTH_HERMITE else dmul(D64_TWO, D64_PI))
        return OrthRule(ORTH_NODE_HERMITE, square, mass, zero, mass)
    if family == ORTH_SH_LEGENDRE:
        return OrthRule(ORTH_NODE_JACOBI_ON, zero, zero, D64_ONE, D64_ONE)
    if family == ORTH_SH_JACOBI:
        # Jacobi's rule of alpha = p - q, beta = q - 1 moved to [0, 1]: (1 - x)^(p - q) x^(q - 1), whose integral is B(p - q + 1, q)
        var first = dsub(a, b)
        if not (dv(first) > -1.0) or not (dv(b) > 0.0) or not (dv(a) < 1.0e300):
            raise Error("ValueError: (p - q) must be greater than -1, and q must be greater than 0.")
        var mass = sx_beta(dadd(first, D64_ONE), b, False)
        return OrthRule(ORTH_NODE_JACOBI_ON, first, dsub(b, D64_ONE), mass, mass)
    if family == ORTH_CHEBYT:
        return OrthRule(ORTH_NODE_CHEBYSHEV, zero, zero, zero, D64_PI)
    if family == ORTH_CHEBYU:
        return OrthRule(ORTH_NODE_CHEBYSHEV, D64_ONE, zero, zero, dmul(D64_HALF, D64_PI))
    # Chebyshev's two rules on [-2, 2], or on [0, 1]
    var second = family == ORTH_CHEBYS or family == ORTH_SH_CHEBYU
    var moved = family == ORTH_SH_CHEBYT or family == ORTH_SH_CHEBYU
    var scale = D64_TWO
    if moved:  # dx = dt / 2, and sqrt(x - x^2) = sqrt(1 - t^2) / 2
        scale = dmul(D64_HALF, D64_HALF) if second else D64_ONE
    return OrthRule(ORTH_NODE_CHEBYSHEV_ON, D64_ONE if second else zero, D64_ONE if moved else zero, scale,
                    dmul(scale, dmul(D64_HALF, D64_PI) if second else D64_PI))


@always_inline
def orth_rule_node[NODE: Int](n: Int, i: Int, one: D64, two: D64, three: D64) -> SIMD[DType.uint64, 2]:
    """(node i from 0, its weight) of the rule of n points whose words `orth_rule` answered."""
    comptime if NODE == ORTH_NODE_JACOBI:
        return sx_nodes_jacobi(n, i, one, two, three)
    elif NODE == ORTH_NODE_LAGUERRE:
        return sx_nodes_laguerre(n, i, one, two)
    elif NODE == ORTH_NODE_HERMITE:
        return sx_nodes_hermite(n, i, one, two)
    elif NODE == ORTH_NODE_CHEBYSHEV:
        return sx_nodes_chebyshev(n, i, one)
    elif NODE == ORTH_NODE_CHEBYSHEV_ON:  # stretched to [-2, 2] (two 0), or moved to [0, 1], its weights times three
        var r = sx_nodes_chebyshev(n, i, one)
        var x = dmul(D64_TWO, r[0]) if deq(two, D64_ZERO) else dmul(D64_HALF, dadd(r[0], D64_ONE))
        return SIMD[DType.uint64, 2](x, dmul(r[1], three))
    else:
        comptime assert NODE == ORTH_NODE_JACOBI_ON, "core/special_orth_rule.mojo: unknown rule"
        var r = sx_nodes_jacobi(n, i, one, two, three)
        var x = dmul(D64_HALF, dadd(r[0], D64_ONE))
        return SIMD[DType.uint64, 2](x, r[1])
