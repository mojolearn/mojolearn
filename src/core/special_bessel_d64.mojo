# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BESSEL FUNCTIONS OF A REAL ORDER, J, Y, I AND K, over binary64 words (lane w744, 2026-12-23), one body each for the
host loop and every kernel. The integer orders (j0, y1, i1e, kn, k0 ...) are these functions with the order given.

core/special_bessel.mojo is K in FLOAT32, a covariance kernel's cell: the general Matern runs in float32 on every device,
where a binary64 operation is software on the Apple GPU, and it wants K times a power of the argument. The public kv, kve,
k0, k1, kn, k0e and k1e are all this file's K. The two K are the same method with the precision's constants (as the two
zeta bodies of core/special_d64.mojo and core/special_scalar.mojo are).

THE METHOD, order nu >= 0 and x > 0, the first of these that holds:
  1. x >= max(25, nu^2 / 2): Hankel's asymptotic series, whose terms fall from the first and reach exp(-2 x).
  2. LARGE: max(nu, x) >= 4000 for J and Y, nu^2 + x^2 >= 10^6 for I and K: Debye's uniform expansions (DLMF 10.19.3,
     10.19.6, 10.41.3, 10.41.4) to the fifth polynomial U_5 (`_debye_terms`). With S = sqrt|x^2 - nu^2| (J, Y) or
     sqrt(x^2 + nu^2) (I, K) every term is a power of 1 / S times a polynomial in nu^2 / S^2. I and K: the first term left
     out is below 0.6 / S^6, 6e-19. J and Y: they hold while S^3 >= 1700 nu^2 (`_debye_holds`; the first term left out is
     about 213 (nu^2 / S^3)^6, 9e-18); nearer the turning point x = nu, the recurrence in the order from orders where they
     do hold: Y, and J for nu <= x, upward from below; J for nu > x downward from above, the stable directions. That is
     about 70 nu^(1/3) orders on either side.
  3. else (N. M. Temme, J. Comput. Phys. 19 (1975) 324 and 21 (1976) 343; J. Steed's fraction, A. R. Barnett et al.,
     Comput. Phys. Commun. 8 (1974) 377), mu = nu less the nearest whole number (|mu| <= 1/2 for x < 2): the logarithmic
     derivative at nu by Lentz's continued fraction (J'/J or I'/I); the recurrence carries it down to mu, the stable
     direction for J and I; at mu, below x = 2 Temme's series of Y and K, from 2 on Steed's fraction p + i q of J, Y and
     Temme's of K; the Wronskian then fixes the size of J or I; Y and K go up to nu, the stable direction for them.
I and K are answered as a word times exp(e), of I exp(-x) and of K exp(x), so that neither the scaled nor the plain
function is lost to the other's range: I_2000(1500) is 2.5e129 while I exp(-x) is e^-1197.

THE ANGLE of J and Y is x - (nu / 2 + 1 / 4) pi, x reduced exactly (core/special_elem_d64.mojo `sx_sincos`), plus, in
region 2 from x = 2 nu on, the small excess `_angle_excess`; between nu and 2 nu it is nu (tan b - b) - pi / 4,
cos b = nu / x. Its rounding, about 1e-16 times its size less x's, is the absolute error of J and Y relative to their
amplitude.

WHERE THERE IS NO ANSWER: J and Y at an order above 2^31 within about 70 nu^(1/3) of the argument (the recurrence would
take more than some hundred thousand steps); SciPy's AMOS answers no order above 2^30 at all.

ONLY WHAT IS ASKED FOR IS COMPUTED (audit w760). A pair's members share a method, not every step of it: Y below x = 2 is
Temme's series alone, K never needs the fraction of I'/I, and neither Y nor K is carried up to nu for a caller of J or I
that has no use for it. A negative order that is not whole takes both.

THE CAPS. Every loop is over the terms or the orders of one scalar and bounded, and each stops by its own test well before
its cap inside its region: J'/J and I'/I at 20000 steps (some x steps past the order, x < 4000), and NaN is answered
there; Steed's fraction at 10000, Temme's K fraction at 5000 (a hundred steps at x = 2, fewer above), the series at 100,
where the value reached is taken; the recurrences run a number of orders known before they start.
No state, no allocation, no launch.

ONE SITE A LARGE PART IN AN APPLE KERNEL (lane w953 round 5, 2026-12-27; core/tails_d64.mojo's note at its imports has the
reason: the Mojo compiler's Metal path inlines every call, so a kernel holds a routine once for every site that names it).
Temme's series stands once in `_jy` and once in `_ik` (the tiny argument's K or Y alone is read at the site of the pair),
and Debye's waves and Debye's decay stand once each in the large region (the order itself is the site's first turn, the
two orders a recurrence starts from its two turns).
ONE BODY, TWO WAYS TO CALL IT (lane w961; lane w953 had written these routines a second time for the Apple kernel, and two
texts of one operation drift). The bodies are `_jy_rest`, `_jy_large_arm`, `_ik_rest` and `_tiny_powers`, each with the word
that chooses its case (Temme's series alone; whether Debye's expansions hold; the turns' count) as an argument. The
compile-time word ONE_SITE of `_jy_form`, `_jy_large`, `_ik_inlined` and `sx_kv_inlined` chooses only HOW they are called:
in an Apple kernel once, with the word read at run time; on every other column once a case with the word written out, so
that each call folds to the statements of its case: the same operations on the same operands, nothing added off Apple.
checks/native_tests/one_site_forms.mojo runs the two ways on the host and compares their words; its fault arms change one
way's call alone.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog,
    dfma, dpow_inlined, disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dmax, dmin, dfrom_int, dto_int,
)
from core.dd_words import DD, dd_add, dd_div, dd_mul, dd_mul_d, dd_of, dd_two_sum
from core.d64_math import D64_PI, d_horner, drgamma1p, dsinpi, dcospi, dsinh, dcosh
from core.special_d64 import sd_log1p_core, _sd_is_integer, _sd_is_inf
from core.special_elem_d64 import sx_cbrt, sx_sincos
from core.special_gamma_d64 import sx_gamma, sx_rgamma, sx_is_odd

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _25 = bitcast[DType.uint64](Float64(25.0))
comptime _TWO_OVER_PI = bitcast[DType.uint64](Float64(0.6366197723675814))
comptime _TINY = bitcast[DType.uint64](Float64(1.0e-300))
#: below it the leading term of each series is the function to the last place (and one step of the order multiplies by at
#: most 8000 / x = 1e34, so no step leaves float64's range from _LARGE)
comptime _SMALL_X = bitcast[DType.uint64](Float64(1.0e-30))
#: the recurrences take out exp(300) whenever a value passes it: _LARGE = exp(300), _SHRINK = exp(-300)
comptime _LARGE = bitcast[DType.uint64](Float64(1.9424263952412558e130))
comptime _SHRINK = bitcast[DType.uint64](Float64(5.148200222412013e-131))
comptime _300 = bitcast[DType.uint64](Float64(300.0))
comptime _PIVOT = bitcast[DType.uint64](Float64(1.0e-30))
#: the regions of the module note: J and Y from max(nu, x) = 4000 on, I and K from nu^2 + x^2 = 10^6 on
comptime _JY_LARGE = bitcast[DType.uint64](Float64(4000.0))
comptime _IK_LARGE = bitcast[DType.uint64](Float64(1.0e6))
comptime _1700 = bitcast[DType.uint64](Float64(1700.0))
#: 1.37 > 1.6^(2/3): the orders of the start above the turning point stay below 1.6 x (`_jy_large`)
comptime _ABOVE = bitcast[DType.uint64](Float64(1.37))
#: 2^31: the largest order of J and Y beside the turning point
comptime _TURNING_ORDER_MAX = bitcast[DType.uint64](Float64(2147483648.0))
#: u = S / nu up to which the decay's exponent is summed in double words, and the terms that are (`_decay_exponent`)
comptime _0_8 = bitcast[DType.uint64](Float64(0.8))
comptime _DECAY_PAIRS = 8
comptime _SQRT_HALF = bitcast[DType.uint64](Float64(0.7071067811865476))
comptime _LN2 = bitcast[DType.uint64](Float64(0.6931471805599453))
comptime _1E8 = bitcast[DType.uint64](Float64(1.0e8))
#: the steps of J'/J's fraction are about x less the order, x < 4000 there; I'/I's under two hundred
comptime _FRACTION_STEPS = 20000
#: U_k(p) = p^k (sum_j c_j p^2j) / d, k = 1 .. 5 (DLMF 10.41.9, 10.41.10; A&S 9.3.9, 9.3.10 and the recurrence there;
#: U_k(1) is Stirling's coefficient of Gamma, signed: -1/12, 1/288, 139/51840, -571/2488320, -163879/209018880)
comptime _U1D = bitcast[DType.uint64](Float64(24.0))
comptime _U1A = bitcast[DType.uint64](Float64(3.0))
comptime _U1B = bitcast[DType.uint64](Float64(-5.0))
comptime _U2D = bitcast[DType.uint64](Float64(1152.0))
comptime _U2A = bitcast[DType.uint64](Float64(81.0))
comptime _U2B = bitcast[DType.uint64](Float64(-462.0))
comptime _U2C = bitcast[DType.uint64](Float64(385.0))
comptime _U3D = bitcast[DType.uint64](Float64(414720.0))
comptime _U3A = bitcast[DType.uint64](Float64(30375.0))
comptime _U3B = bitcast[DType.uint64](Float64(-369603.0))
comptime _U3C = bitcast[DType.uint64](Float64(765765.0))
comptime _U3E = bitcast[DType.uint64](Float64(-425425.0))
comptime _U4D = bitcast[DType.uint64](Float64(39813120.0))
comptime _U4A = bitcast[DType.uint64](Float64(4465125.0))
comptime _U4B = bitcast[DType.uint64](Float64(-94121676.0))
comptime _U4C = bitcast[DType.uint64](Float64(349922430.0))
comptime _U4E = bitcast[DType.uint64](Float64(-446185740.0))
comptime _U4F = bitcast[DType.uint64](Float64(185910725.0))
comptime _U5D = bitcast[DType.uint64](Float64(6688604160.0))
comptime _U5A = bitcast[DType.uint64](Float64(1519035525.0))
comptime _U5B = bitcast[DType.uint64](Float64(-49286948607.0))
comptime _U5C = bitcast[DType.uint64](Float64(284499769554.0))
comptime _U5E = bitcast[DType.uint64](Float64(-614135872350.0))
comptime _U5F = bitcast[DType.uint64](Float64(566098157625.0))
comptime _U5G = bitcast[DType.uint64](Float64(-188699385875.0))
#: 2^-52, the last factor of a continued fraction; 2^-55, a term that adds nothing
comptime _FACTOR_STOP = UInt64(0x3CB0000000000000)
comptime _TERM_STOP = UInt64(0x3C80000000000000)
#: the coefficients 1 / 3!, 1 / 5!, ... of sinh(e) / e
comptime _SH1 = bitcast[DType.uint64](Float64(1.6666666666666666e-01))
comptime _SH2 = bitcast[DType.uint64](Float64(8.3333333333333332e-03))
comptime _SH3 = bitcast[DType.uint64](Float64(1.9841269841269841e-04))
comptime _SH4 = bitcast[DType.uint64](Float64(2.7557319223985893e-06))
comptime _SH5 = bitcast[DType.uint64](Float64(2.5052108385441720e-08))
comptime _SH6 = bitcast[DType.uint64](Float64(1.6059043836821613e-10))


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _add_product(total: D64, a: D64, b: D64) -> D64:
    """total + a b, and total where a is 0 (a sine of a whole number of half turns before an infinite Y or K)."""
    return total if deq(a, D64_ZERO) else dadd(total, dmul(a, b))


@always_inline
def _away_from_zero(x: D64) -> D64:
    return _TINY if dlt(dabs(x), _TINY) else x


def _sinhc(e: D64) -> D64:
    """sinh(e) / e, by its series where the two exponentials of sinh would cancel."""
    if dlt(dabs(e), D64_HALF):
        var z = dmul(e, e)
        return d_horner[7, False](z, _SH6, _SH5, _SH4, _SH3, _SH2, _SH1, D64_ONE)
    return ddiv(dsinh(e), e)


def _hankel[OSCILLATING: Bool](nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """The sums over a_k = prod_j (4 nu^2 - (2 j - 1)^2) / (k! (8 x)^k), to the smallest term: (a_0 - a_2 + a_4 - ..,
    a_1 - a_3 + a_5 - ..) of J and Y (OSCILLATING), or (the sum of all, the sum with alternating signs) of K and I. A
    half-integer order ends by itself."""
    var four = dmul(_FOUR, dmul(nu, nu))
    var eight = dmul(dfrom_int(8), x)
    var term = D64_ONE
    var first = D64_ONE
    var second = D64_ZERO if OSCILLATING else D64_ONE
    for k in range(1, 100):  # small-loop(the series' terms of one scalar: under sixty at x = 25)
        var j = 2 * k - 1
        var next = ddiv(dmul(term, dsub(four, dfrom_int(j * j))), dmul(eight, dfrom_int(k)))
        if dle(dabs(next), _TERM_STOP) or dgt(dabs(next), dabs(term)):
            break
        term = next
        comptime if OSCILLATING:
            var signed = dneg(term) if (k & 2) != 0 else term
            if (k & 1) != 0:
                second = dadd(second, signed)
            else:
                first = dadd(first, signed)
        else:
            first = dadd(first, term)
            second = dsub(second, term) if (k & 1) != 0 else dadd(second, term)
    return SIMD[DType.uint64, 2](first, second)


@always_inline
def _is_far(nu: D64, x: D64) -> Bool:
    """Hankel's series applies: x >= max(25, nu^2 / 2)."""
    return dge(x, _25) and dge(dmul(D64_TWO, x), dmul(nu, nu))


def _log_derivative[OSCILLATING: Bool](nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(h, sign) with h = J'/J (OSCILLATING) or I'/I at nu, by the modified Lentz scheme; the sign of J's fraction's
    denominator (1 or -1). NaN where it has not converged in _FRACTION_STEPS steps."""
    var step = ddiv(D64_TWO, x)
    var b = dmul(step, nu)
    var h = dmax(ddiv(nu, x), _TINY)
    var c = h
    var d = D64_ZERO
    var sign = D64_ONE
    for _ in range(_FRACTION_STEPS):  # small-loop(the fraction's steps of one scalar: about x of them past the order)
        b = dadd(b, step)
        comptime if OSCILLATING:
            d = _away_from_zero(dsub(b, d))
            c = _away_from_zero(dsub(b, ddiv(D64_ONE, c)))
        else:
            d = dadd(b, d)
            c = dadd(b, ddiv(D64_ONE, c))
        d = ddiv(D64_ONE, d)
        var factor = dmul(c, d)
        h = dmul(h, factor)
        if dlt(d, D64_ZERO):
            sign = dneg(sign)
        if dle(dabs(dsub(factor, D64_ONE)), _FACTOR_STOP):
            return SIMD[DType.uint64, 2](h, sign)
    return SIMD[DType.uint64, 2](D64_NAN, sign)


def _down[OSCILLATING: Bool](nu: D64, x: D64, steps: Int, h: D64, first: D64) -> SIMD[DType.uint64, 4]:
    """J or I, up to a factor, carried from nu down to nu - steps, from the value `first` and the derivative h first at
    nu: (the value there, its derivative there, e, 0), both to be multiplied by exp(e), so that the value at nu is
    first exp(-e) of what is answered."""
    var inverse = ddiv(D64_ONE, x)
    var value = first
    var slope = dmul(h, first)
    var taken = D64_ZERO
    var fact = dmul(nu, inverse)
    for _ in range(steps):  # small-loop(the orders between nu and the starting one)
        var below = dadd(dmul(fact, value), slope)
        fact = dsub(fact, inverse)
        comptime if OSCILLATING:
            slope = dsub(dmul(fact, below), value)
        else:
            slope = dadd(dmul(fact, below), value)
        value = below
        if dgt(dabs(value), _LARGE):
            value = dmul(value, _SHRINK)
            slope = dmul(slope, _SHRINK)
            taken = dadd(taken, _300)
    return SIMD[DType.uint64, 4](value, slope, taken, D64_ZERO)


def _temme[OSCILLATING: Bool](mu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """Temme's series at |mu| <= 1/2, 0 < x < 2: (Y_mu, Y_{mu+1}) or (K_mu, K_{mu+1})."""
    var parts = drgamma1p(mu)
    var slope = dmul(mu, parts[1])
    var plus = dadd(parts[0], slope)  # 1 / Gamma(1 + mu)
    var minus = dsub(parts[0], slope)  # 1 / Gamma(1 - mu)
    var half = dmul(D64_HALF, x)
    var level = dneg(dlog(half))
    var e = dmul(mu, level)
    var fact = D64_ONE if deq(mu, D64_ZERO) else ddiv(dmul(D64_PI, mu), dsinpi(mu))
    # Gamma(1+mu) Gamma(1-mu) (cosh(e) G1 + sinh(e)/e log(2/x) G2), G1 = -odd, G2 = even
    var f = dmul(fact, dsub(dmul(dmul(parts[0], _sinhc(e)), level), dmul(parts[1], dcosh(e))))
    var grow = dexp(e)
    var p = ddiv(grow, plus)
    var q = ddiv(D64_ONE, dmul(grow, minus))
    var pull = D64_ZERO
    var square = dmul(half, half)
    comptime if OSCILLATING:
        f = dmul(_TWO_OVER_PI, f)
        p = ddiv(p, D64_PI)
        q = ddiv(q, D64_PI)
        square = dneg(square)
        if not deq(mu, D64_ZERO):
            var s = dsinpi(dmul(D64_HALF, mu))
            pull = ddiv(dmul(dmul(D64_TWO, s), s), mu)
    else:
        p = dmul(D64_HALF, p)
        q = dmul(D64_HALF, q)
    var mu2 = dmul(mu, mu)
    var c = D64_ONE
    var low = f
    comptime if OSCILLATING:
        low = dadd(f, dmul(pull, q))
    var high = p
    for i in range(1, 100):  # small-loop(the series' terms of one scalar: under twenty)
        var at = dfrom_int(i)
        f = ddiv(dadd(dadd(dmul(at, f), p), q), dsub(dfrom_int(i * i), mu2))
        c = dmul(c, ddiv(square, at))
        p = ddiv(p, dsub(at, mu))
        q = ddiv(q, dadd(at, mu))
        var share = f
        comptime if OSCILLATING:
            share = dadd(f, dmul(pull, q))
        var term = dmul(c, share)
        low = dadd(low, term)
        high = dadd(high, dmul(c, dsub(p, dmul(at, share))))
        if dle(dabs(term), dmul(dadd(D64_ONE, dabs(low)), _TERM_STOP)):
            break
    high = dmul(high, ddiv(D64_TWO, x))
    comptime if OSCILLATING:
        return SIMD[DType.uint64, 2](dneg(low), dneg(high))
    else:
        return SIMD[DType.uint64, 2](low, high)


def _steed(mu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """Steed's fraction p + i q = (J' + i Y') / (J + i Y) at mu, x >= 2."""
    var a = dsub(_QUARTER, dmul(mu, mu))
    var inverse = ddiv(D64_ONE, x)
    var p = dneg(dmul(D64_HALF, inverse))
    var q = D64_ONE
    var br = dmul(D64_TWO, x)
    var bi = D64_TWO
    var fact = ddiv(dmul(a, inverse), dadd(dmul(p, p), dmul(q, q)))
    var cr = dadd(br, dmul(q, fact))
    var ci = dadd(bi, dmul(p, fact))
    var size = dadd(dmul(br, br), dmul(bi, bi))
    var dr = ddiv(br, size)
    var di = dneg(ddiv(bi, size))
    var lr = dsub(dmul(cr, dr), dmul(ci, di))
    var li = dadd(dmul(cr, di), dmul(ci, dr))
    var next = dsub(dmul(p, lr), dmul(q, li))
    q = dadd(dmul(p, li), dmul(q, lr))
    p = next
    for i in range(2, 10000):  # small-loop(the fraction's steps of one scalar: some hundred at x = 2)
        a = dadd(a, dfrom_int(2 * (i - 1)))
        bi = dadd(bi, D64_TWO)
        dr = dadd(dmul(a, dr), br)
        di = dadd(dmul(a, di), bi)
        fact = ddiv(a, dadd(dmul(cr, cr), dmul(ci, ci)))
        cr = dadd(br, dmul(cr, fact))
        ci = dsub(bi, dmul(ci, fact))
        size = dadd(dmul(dr, dr), dmul(di, di))
        dr = ddiv(dr, size)
        di = dneg(ddiv(di, size))
        lr = dsub(dmul(cr, dr), dmul(ci, di))
        li = dadd(dmul(cr, di), dmul(ci, dr))
        next = dsub(dmul(p, lr), dmul(q, li))
        q = dadd(dmul(p, li), dmul(q, lr))
        p = next
        if dle(dadd(dabs(dsub(lr, D64_ONE)), dabs(li)), dmul(D64_TWO, _FACTOR_STOP)):
            break
    return SIMD[DType.uint64, 2](p, q)


def _k_fraction(mu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(K_mu, K_{mu+1}) exp(x) at x >= 2, |mu| <= 1/2: Temme's evaluation of the second continued fraction, the statements
    of core/special_bessel.mojo `_fraction` (whose sum has positive terms only) in binary64."""
    var first = dsub(_QUARTER, dmul(mu, mu))
    var b = dadd(D64_TWO, dmul(D64_TWO, x))
    var d = ddiv(D64_ONE, b)
    var h = d
    var step = d
    var before = D64_ZERO
    var last = first
    var q = first
    var a = dneg(first)
    var rest = dmul(q, step)
    for i in range(2, 5000):  # small-loop(the fraction's steps of one scalar: some eighty at x = 2)
        var at = dfrom_int(i - 1)
        var fresh = dadd(dmul(dmul(at, b), last), dmul(a, before))
        fresh = ddiv(fresh, dfrom_int(i * (i - 1)))
        before = last
        last = fresh
        a = dsub(a, dmul(D64_TWO, at))
        q = dadd(q, fresh)
        b = dadd(b, D64_TWO)
        d = ddiv(D64_ONE, dadd(dmul(a, d), b))
        step = dmul(dsub(dmul(b, d), D64_ONE), step)
        h = dadd(h, step)
        var term = dmul(q, step)
        rest = dadd(rest, term)
        if dle(term, _TERM_STOP):
            break
    var low = ddiv(dsqrt(ddiv(D64_PI, dmul(D64_TWO, x))), dadd(D64_ONE, rest))
    var rise = dsub(dadd(dadd(mu, D64_HALF), x), dmul(first, h))
    return SIMD[DType.uint64, 2](low, ddiv(dmul(low, rise), x))


@always_inline
def _tiny_powers(nu: D64, x: D64, want_low: Bool, want_high: Bool) -> SIMD[DType.uint64, 2]:
    """((x / 2)^nu, (2 / x)^nu), each where it is wanted, else 0: the powers of the leading terms of J and I ((x / 2)^nu /
    Gamma(nu + 1)), and of Y and K, at a tiny x. ONE BODY on every column (lane w961: `_power_term` and a second call of
    the power stood beside it for the other columns; both are deleted). In an Apple kernel the power is some 130,000
    instructions a site, so the two are two turns at one site (the power's body inlined there, `dpow_inlined`, so the loop
    stays one; `dpow` itself elsewhere): a power that is wanted is one call, as it was."""
    var low = D64_ZERO
    var high = D64_ZERO
    var first = 0 if want_low else 1
    var past = 2 if want_high else 1  # (run-time bounds: the loop stays one site)
    for turn in range(first, past):  # small-loop(the leading term's power, then the other function's: those wanted)
        var power = dpow_inlined(ddiv(D64_TWO, x) if turn == 1 else dmul(D64_HALF, x), nu)
        if turn == 1:
            high = power
        else:
            low = power
    return SIMD[DType.uint64, 2](low, high)


def _times_exp(value: D64, x: D64) -> D64:
    """value exp(x), the exponential in two halves so that only the product can leave float64's range."""
    if deq(value, D64_ZERO):
        return value
    var half = dexp(dmul(D64_HALF, x))
    return dmul(dmul(value, half), half)


# ---------------------------------------------------------------- large orders and arguments (module note, region 2)


def _debye_terms(q: D64, z: D64) -> SIMD[DType.uint64, 4]:
    """With v_k = q^k (U_k's polynomial at p^2 = z): (v_2 + v_4, v_1 + v_3 + v_5, v_4 - v_2, v_1 - v_3 + v_5). The first
    two make sum_k (+-1)^k U_k, the last two the same sums at an imaginary p (z < 0)."""
    var q2 = dmul(q, q)
    var q3 = dmul(q2, q)
    var v1 = ddiv(dmul(q, dadd(dmul(_U1B, z), _U1A)), _U1D)
    var t = dadd(dmul(_U2C, z), _U2B)
    var v2 = ddiv(dmul(q2, dadd(dmul(t, z), _U2A)), _U2D)
    t = dadd(dmul(_U3E, z), _U3C)
    t = dadd(dmul(t, z), _U3B)
    var v3 = ddiv(dmul(q3, dadd(dmul(t, z), _U3A)), _U3D)
    t = dadd(dmul(_U4F, z), _U4E)
    t = dadd(dmul(t, z), _U4C)
    t = dadd(dmul(t, z), _U4B)
    var v4 = ddiv(dmul(dmul(q2, q2), dadd(dmul(t, z), _U4A)), _U4D)
    t = dadd(dmul(_U5G, z), _U5F)
    t = dadd(dmul(t, z), _U5E)
    t = dadd(dmul(t, z), _U5C)
    t = dadd(dmul(t, z), _U5B)
    var v5 = ddiv(dmul(dmul(q3, q2), dadd(dmul(t, z), _U5A)), _U5D)
    return SIMD[DType.uint64, 4](
        dadd(v2, v4), dadd(v1, dadd(v3, v5)), dsub(v4, v2), dadd(v1, dsub(v5, v3)),
    )


@always_inline
def _separation(nu: D64, x: D64) -> D64:
    """S = sqrt|x^2 - nu^2|, from the exact difference of the two; no square overflows."""
    return dmul(dsqrt(dabs(dsub(x, nu))), dsqrt(dadd(x, nu)))


@always_inline
def _debye_holds(nu: D64, s: D64) -> Bool:
    """S^3 >= 1700 nu^2 (module note, region 2), as S (S / nu)^2 >= 1700: no overflow, and true at nu = 0."""
    var u = ddiv(s, nu)
    return dge(dmul(dmul(u, u), s), _1700)


def _arc_series(u: D64, squared_step: D64) -> D64:
    """sum_{k >= 1} s^(k-1) u^(2k+1) / (2k + 1), 0 <= u <= 1/2, squared_step = s u^2: u - atan(u) at s = -1, atanh(u) - u
    at s = 1."""
    var power = dmul(dmul(u, u), u)
    var total = ddiv(power, dfrom_int(3))
    for k in range(2, 40):  # small-loop(the series' terms of one scalar: under thirty)
        power = dmul(power, squared_step)
        var term = ddiv(power, dfrom_int(2 * k + 1))
        total = dadd(total, term)
        if dle(dabs(term), dmul(total, _TERM_STOP)):
            break
    return total


def _asin_small(u: D64) -> D64:
    """asin(u), 0 <= u <= 1/2: sum_n (2n)! / (4^n n!^2) u^(2n+1) / (2n + 1)."""
    var square = dmul(u, u)
    var power = u
    var total = u
    for n in range(1, 60):  # small-loop(the series' terms of one scalar: under thirty)
        power = ddiv(dmul(dmul(power, square), dfrom_int(2 * n - 1)), dfrom_int(2 * n))
        var term = ddiv(power, dfrom_int(2 * n + 1))
        total = dadd(total, term)
        if dle(term, dmul(total, _TERM_STOP)):
            break
    return total


def _angle_excess(nu: D64, x: D64) -> D64:
    """sqrt(x^2 - nu^2) - nu acos(nu / x) - (x - nu pi / 2) for x >= 2 nu, the integral of asin from 0 to r = nu / x times
    x: nu r sum_n (2n)! / (4^n n!^2) r^(2n) / ((2n + 1)(2n + 2))."""
    var r = ddiv(nu, x)
    var square = dmul(r, r)
    var power = D64_ONE
    var total = D64_HALF
    for n in range(1, 60):  # small-loop(the series' terms of one scalar: under thirty)
        power = ddiv(dmul(dmul(power, square), dfrom_int(2 * n - 1)), dfrom_int(2 * n))
        var term = ddiv(power, dfrom_int((2 * n + 1) * (2 * n + 2)))
        total = dadd(total, term)
        if dle(term, dmul(total, _TERM_STOP)):
            break
    return dmul(dmul(nu, r), total)


@always_inline
def _shifted_wave(nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(sin, cos) of x - (nu / 2 + 1 / 4) pi, x and the half turns each reduced exactly."""
    var wave = sx_sincos(x)
    var turn = dadd(dmul(D64_HALF, nu), _QUARTER)
    var st = dsinpi(turn)
    var ct = dcospi(turn)
    return SIMD[DType.uint64, 2](
        dsub(dmul(wave[0], ct), dmul(wave[1], st)), dadd(dmul(wave[1], ct), dmul(wave[0], st)),
    )


def _debye_waves(nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(J_nu, Y_nu)(x), x > nu, where the expansions hold (DLMF 10.19.6)."""
    return _debye_waves_inlined(nu, x)


@always_inline
def _debye_waves_inlined(nu: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """`_debye_waves`' body, for a loop's turns in an Apple kernel (`_jy_large_arm`; the module note, ONE SITE)."""
    var s = _separation(nu, x)
    var q = ddiv(D64_ONE, s)
    var w = dmul(nu, q)
    var t = _debye_terms(q, dneg(dmul(w, w)))
    var even = dadd(D64_ONE, t[2])
    var sine: D64
    var cosine: D64
    if dge(x, dmul(D64_TWO, nu)):
        var wave = _shifted_wave(nu, x)
        var more = sx_sincos(_angle_excess(nu, x))
        sine = dadd(dmul(wave[0], more[1]), dmul(wave[1], more[0]))
        cosine = dsub(dmul(wave[1], more[1]), dmul(wave[0], more[0]))
    else:
        # nu (tan b - b) - pi / 4
        var u = ddiv(s, nu)
        var gap: D64
        if dle(u, D64_HALF):
            gap = _arc_series(u, dneg(dmul(u, u)))
        else:
            gap = dsub(u, dmul(D64_TWO, _asin_small(dsqrt(ddiv(dsub(x, nu), dmul(D64_TWO, x))))))
        var wave = sx_sincos(dmul(nu, gap))
        sine = dmul(_SQRT_HALF, dsub(wave[0], wave[1]))
        cosine = dmul(_SQRT_HALF, dadd(wave[1], wave[0]))
    var size = dsqrt(ddiv(_TWO_OVER_PI, s))
    return SIMD[DType.uint64, 2](
        dmul(size, dadd(dmul(cosine, even), dmul(sine, t[3]))), dmul(size, dsub(dmul(sine, even), dmul(cosine, t[3]))),
    )


def _decay_exponent(nu: D64, x: D64) -> DD:
    """nu atanh(u) - S, u = S / nu <= 0.8, nu <= 2^31, in double words: S sum_(k >= 1) u^(2k) / (2k + 1). It is some hundreds to
    1500, and its rounding is the relative error of J and Y (lane w869: 1.3e-12 of J_4001(3990) from a float64 one)."""
    var by = dd_of(nu)
    var square = dd_mul(dd_div(dd_two_sum(nu, dneg(x)), by), dd_div(dd_two_sum(nu, x), by))
    var u = dsqrt(square[0])
    var root = DD(u, ddiv(dadd(dfma(dneg(u), u, square[0]), square[1]), dmul(D64_TWO, u)))
    # the terms past the first eight are below a fiftieth of the sum: float64 serves them
    var rest = D64_ZERO
    var power = D64_ONE
    for k in range(_DECAY_PAIRS + 1, 120):  # small-loop(the series' terms of one scalar: under ninety)
        var term = ddiv(power, dfrom_int(2 * k + 1))
        rest = dadd(rest, term)
        if dle(term, dmul(rest, _TERM_STOP)):
            break
        power = dmul(power, square[0])
    var total = dd_of(rest)
    for k in range(_DECAY_PAIRS, 0, -1):  # small-loop(eight terms in double words)
        var odd = dfrom_int(2 * k + 1)
        var part = ddiv(D64_ONE, odd)
        total = dd_add(dd_mul(total, square), DD(part, ddiv(dfma(dneg(part), odd, D64_ONE), odd)))
    return dd_mul(dd_mul(total, square), dd_mul_d(root, nu))


def _debye_decay(nu: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """(a, b, e, 0) with J_nu(x) = a exp(-e), Y_nu(x) = b exp(e), nu > x, where the expansions hold (DLMF 10.19.3)."""
    return _debye_decay_inlined(nu, x)


@always_inline
def _debye_decay_inlined(nu: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """`_debye_decay`'s body, for a loop's turns in an Apple kernel (`_jy_large_arm`; the module note, ONE SITE)."""
    var s = _separation(nu, x)
    var q = ddiv(D64_ONE, s)
    var w = dmul(nu, q)
    var t = _debye_terms(q, dmul(w, w))
    var u = ddiv(s, nu)
    var size = dsqrt(ddiv(_TWO_OVER_PI, s))
    var a = dmul(dmul(D64_HALF, size), dadd(D64_ONE, dadd(t[0], t[1])))
    var b = dneg(dmul(size, dadd(D64_ONE, dsub(t[0], t[1]))))
    if dle(u, _0_8) and dle(nu, _TURNING_ORDER_MAX):
        var e = _decay_exponent(nu, x)
        return SIMD[DType.uint64, 4](dsub(a, dmul(a, e[1])), dadd(b, dmul(b, e[1])), e[0], D64_ZERO)
    var gap: D64
    if dle(u, D64_HALF):
        gap = _arc_series(u, dmul(u, u))
    else:  # (J is 0 and Y infinite here, nu 4000 or more)
        gap = dsub(dlog(ddiv(dadd(nu, s), x)), u)
    return SIMD[DType.uint64, 4](a, b, dmul(nu, gap), D64_ZERO)


def _orders_up(first: D64, second: D64, start: D64, turn_up: D64, steps: Int) -> D64:
    """J or Y at start + steps from its values at start and start + 1 (turn_up = 2 / x), the infinity it has reached
    where it leaves float64's range."""
    var low = first
    var high = second
    for i in range(1, steps):  # small-loop(the orders between the start and nu: about 70 nu^(1/3), nu <= 2^31)
        var next = dsub(dmul(dmul(dadd(start, dfrom_int(i)), turn_up), high), low)
        low = high
        high = next
        if _sd_is_inf(high):
            break
    return high


@always_inline
def _j_from_above(here_a: D64, here_e: D64, beyond_a: D64, beyond_e: D64, top: D64, steps: Int, wide: D64, turn_up: D64,
                  x: D64) -> D64:
    """J at the order top - steps from Debye's decaying parts at top and top + 1 (J = a exp(-e) each), by the recurrence
    downward, the stable direction above the turning point."""
    # The recurrence with the rounded 2 / x is the one of x (1 + r), 2 r what 2 / x lacks: it is started from that argument's
    # values, exp(S r) times x's (r alone moves the answer by its own condition, S r by S / x of the start's exponent)
    var moved = dadd(D64_ONE, dmul(dmul(wide, D64_HALF), dfma(dneg(turn_up), x, D64_TWO)))
    var value = dmul(here_a, moved)
    var above = dmul(_times_exp(beyond_a, dsub(here_e, beyond_e)), moved)
    var power = dneg(here_e)
    for i in range(steps):  # small-loop(the orders between the start and nu, as above)
        var next = dsub(dmul(dmul(dsub(top, dfrom_int(i)), turn_up), value), above)
        above = value
        value = next
        if dgt(value, _LARGE):
            above = dmul(above, _SHRINK)
            value = dmul(value, _SHRINK)
            power = dadd(power, _300)
    return _times_exp(value, power)


@always_inline
def _jy_large_arm[ONE_SITE: Bool](nu: D64, x: D64, want_j: Bool, want_y: Bool, holds: Bool, direct: Bool) -> SIMD[DType.uint64, 2]:
    """`_jy_large`'s ONE BODY (lane w961; it was written twice, `_jy_large_plain` for the other columns beside this one for an
    Apple kernel). `holds`: Debye's expansions hold at nu itself; `direct`: and x is above nu, so their waves are the answer.
    Debye's waves stand at one site and Debye's decay at one site: where the expansions hold at nu the site's one turn is
    the answer; beside the turning point its two turns are the two orders the recurrence starts from.
    The two words are compile-time ones everywhere but in an Apple kernel (`_jy_large` calls this once a case with them
    written out, and each call folds to that case's statements: a turn's count is 1 or 2 at compile time); in an Apple
    kernel they are run-time words and the function is called once (ONE_SITE: the turns' bodies are the inlined ones, so
    the loops stay one site, AGENTS.md part 6)."""
    if not holds and dgt(nu, _TURNING_ORDER_MAX):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var near = D64_ZERO
    var turn_up = D64_ZERO
    var above_x = False
    var up = False
    var start = nu
    var rise = 0
    if not holds:
        # beside the turning point nu = x (x > 2600 here). S = near satisfies the bound at every order up to x, so the
        # expansions hold at orders up to sqrt(x^2 - near^2): start one below, go up to nu
        near = sx_cbrt(dmul(_1700, dmul(x, x)))
        turn_up = ddiv(D64_TWO, x)
        above_x = dgt(nu, x)
        up = want_y or not above_x
        if up:
            var low = dmul(dsqrt(dsub(x, near)), dsqrt(dadd(x, near)))
            rise = dto_int(dsub(nu, low)) + 2
            start = dsub(nu, dfrom_int(rise))
    var j_value = D64_ZERO
    var y_value = D64_ZERO
    if direct or up:
        var first = SIMD[DType.uint64, 2](D64_ZERO, D64_ZERO)
        var second = SIMD[DType.uint64, 2](D64_ZERO, D64_ZERO)
        var wave_turns = 1 if direct else 2  # (in an Apple kernel a run-time count: the loop stays one site)
        for turn in range(wave_turns):  # small-loop(the order itself, or the two orders the recurrence starts from)
            var waves: SIMD[DType.uint64, 2]
            comptime if ONE_SITE:
                waves = _debye_waves_inlined(dadd(start, D64_ONE) if turn == 1 else start, x)
            else:
                waves = _debye_waves(dadd(start, D64_ONE) if turn == 1 else start, x)
            if turn == 1:
                second = waves
            else:
                first = waves
        if direct:
            return first
        if want_y:
            y_value = _orders_up(first[1], second[1], start, turn_up, rise)
        if want_j and not above_x:
            j_value = _orders_up(first[0], second[0], start, turn_up, rise)
    if not holds and (not above_x or not want_j):
        return SIMD[DType.uint64, 2](j_value, y_value)
    var top = nu
    var steps = 0
    var wide = D64_ZERO
    if not holds:
        # J above the turning point: from an order whose S is 1.37 near (orders below 1.6 x), down to nu
        wide = dmul(_ABOVE, near)
        var high = dsqrt(dadd(dmul(x, x), dmul(wide, wide)))
        steps = max(0, dto_int(dsub(high, nu))) + 1
        top = dadd(nu, dfrom_int(steps))
    var here = SIMD[DType.uint64, 4](D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)
    var beyond = SIMD[DType.uint64, 4](D64_ZERO, D64_ZERO, D64_ZERO, D64_ZERO)
    var decay_turns = 1 if holds else 2  # (in an Apple kernel a run-time count: the loop stays one site)
    for turn in range(decay_turns):  # small-loop(the order itself, or the two orders the recurrence starts from)
        var ends: SIMD[DType.uint64, 4]
        comptime if ONE_SITE:
            ends = _debye_decay_inlined(dadd(top, D64_ONE) if turn == 1 else top, x)
        else:
            ends = _debye_decay(dadd(top, D64_ONE) if turn == 1 else top, x)
        if turn == 1:
            beyond = ends
        else:
            here = ends
    if holds:
        return SIMD[DType.uint64, 2](
            _times_exp(here[0], dneg(here[2])) if want_j else D64_ZERO,
            _times_exp(here[1], here[2]) if want_y else D64_ZERO,
        )
    return SIMD[DType.uint64, 2](
        _j_from_above(here[0], here[2], beyond[0], beyond[2], top, steps, wide, turn_up, x), y_value,
    )


def _jy_large[ONE_SITE: Bool](nu: D64, x: D64, want_j: Bool, want_y: Bool) -> SIMD[DType.uint64, 2]:
    """(J_nu, Y_nu)(x) for max(nu, x) >= 4000 (module note, region 2); 0 for the one not wanted. ONE BODY, `_jy_large_arm`:
    ONE_SITE (an Apple kernel) calls it once with its two words read at run time; every other column once a case with the
    words written out, three cases that each fold to their own statements."""
    var holds = _debye_holds(nu, _separation(nu, x))
    comptime if ONE_SITE:
        return _jy_large_arm[True](nu, x, want_j, want_y, holds, holds and dgt(x, nu))
    else:
        if holds:
            if dgt(x, nu):
                return _jy_large_arm[False](nu, x, want_j, want_y, True, True)
            return _jy_large_arm[False](nu, x, want_j, want_y, True, False)
        return _jy_large_arm[False](nu, x, want_j, want_y, False, False)


def _ik_large(nu: D64, x: D64, s: D64) -> SIMD[DType.uint64, 4]:
    """`_ik`'s answer for S = sqrt(nu^2 + x^2) >= 1000 (DLMF 10.41.3, 10.41.4). The exponent of I exp(-x) is
    S - x - nu asinh(nu / x) = nu (nu / (S + x) - asinh(nu / x))."""
    var q = ddiv(D64_ONE, s)
    var w = dmul(nu, q)
    var t = _debye_terms(q, dmul(w, w))
    var r = ddiv(nu, x)
    var arc: D64
    if dgt(r, _1E8):
        arc = dadd(dlog(r), _LN2)
    else:
        var square = dmul(r, r)
        arc = sd_log1p_core(dadd(r, ddiv(square, dadd(D64_ONE, dsqrt(dadd(D64_ONE, square))))))
    var e = dmul(nu, dsub(ddiv(nu, dadd(s, x)), arc))
    var root = dsqrt(ddiv(D64_PI, dmul(D64_TWO, s)))
    return SIMD[DType.uint64, 4](
        dmul(ddiv(root, D64_PI), dadd(D64_ONE, dadd(t[0], t[1]))), e, dmul(root, dadd(D64_ONE, dsub(t[0], t[1]))),
        dneg(e),
    )


@always_inline
def _hypotenuse(a: D64, b: D64) -> D64:
    """sqrt(a^2 + b^2) of two finite numbers that are not both 0, without an overflow."""
    var big = dmax(a, b)
    var r = ddiv(dmin(a, b), big)
    return dmul(big, dsqrt(dadd(D64_ONE, dmul(r, r))))


# ---------------------------------------------------------------- the two pairs


def _y_up(y_low: D64, y_high: D64, mu: D64, x: D64, steps: Int) -> D64:
    """Y at mu + steps from Y at mu and mu + 1, the infinity it has reached where it leaves float64's range."""
    var turn_up = ddiv(D64_TWO, x)
    var low = y_low
    var high = y_high
    for i in range(1, steps + 1):  # small-loop(the orders between the starting one and nu)
        if _sd_is_inf(high):
            return high
        var next = dsub(dmul(dmul(dadd(mu, dfrom_int(i)), turn_up), high), low)
        low = high
        high = next
    return low


def _jy(nu: D64, x: D64, want_j: Bool, want_y: Bool) -> SIMD[DType.uint64, 2]:
    """(J_nu, Y_nu)(x) for a finite nu >= 0 and a finite x > 0 (module note); 0 for the one not wanted, whose own
    fractions and recurrences are not run."""
    comptime if is_apple_gpu():
        return _jy_form[True](nu, x, want_j, want_y)
    else:
        return _jy_form[False](nu, x, want_j, want_y)


@always_inline
def _jy_form[ONE_SITE: Bool](nu: D64, x: D64, want_j: Bool, want_y: Bool) -> SIMD[DType.uint64, 2]:
    """`_jy`'s body: with ONE_SITE as an Apple kernel holds it (the module note), else as every other column does. The two are the
    same words: checks/native_tests/one_site_forms.mojo runs both on the host and compares them."""
    if _is_far(nu, x):
        var sums = _hankel[True](nu, x)
        var wave = _shifted_wave(nu, x)
        var size = dsqrt(ddiv(_TWO_OVER_PI, x))
        return SIMD[DType.uint64, 2](
            dmul(size, dsub(dmul(sums[0], wave[1]), dmul(sums[1], wave[0]))),
            dmul(size, dadd(dmul(sums[0], wave[0]), dmul(sums[1], wave[1]))),
        )
    if dge(dmax(nu, x), _JY_LARGE):
        return _jy_large[ONE_SITE](nu, x, want_j, want_y)
    var tiny_j = D64_ZERO
    var lone = False  # (read in an Apple kernel alone: elsewhere the two calls below write the word out)
    if dlt(x, _SMALL_X):
        # the leading terms: (x / 2)^nu / Gamma(nu + 1) of J, and of Y from the order 1/2 on (2 / x)^nu Gamma(nu) / pi; below
        # that order Y is Temme's series at (nu, x) itself, read at its one site (`_jy_rest`'s `lone`)
        var big = want_y and dge(nu, D64_HALF)
        var powers = _tiny_powers(nu, x, want_j, big)
        tiny_j = dmul(powers[0], sx_rgamma(dadd(nu, D64_ONE))) if want_j else D64_ZERO
        if not want_y:
            return SIMD[DType.uint64, 2](tiny_j, D64_ZERO)
        if big:
            var y = dmul(ddiv(sx_gamma(nu), D64_PI), powers[1])
            return SIMD[DType.uint64, 2](tiny_j, dneg(y))
        comptime if ONE_SITE:
            lone = True
        else:
            return _jy_rest(nu, x, want_j, want_y, True, tiny_j)
    comptime if ONE_SITE:
        return _jy_rest(nu, x, want_j, want_y, lone, tiny_j)
    else:
        return _jy_rest(nu, x, want_j, want_y, False, tiny_j)


@always_inline
def _jy_rest(nu: D64, x: D64, want_j: Bool, want_y: Bool, lone: Bool, tiny_j: D64) -> SIMD[DType.uint64, 2]:
    """`_jy_form` below the far and the large regions, ONE BODY (lane w961; lane w953 wrote the Apple kernel's statements a second
    time beside the other columns'). Temme's series stands at ONE site for its three readers: the tiny argument's Y below the
    order 1/2 (`lone`: the series at (nu, x) itself, J's leading term `tiny_j` beside it), Y by itself below x = 2, and the
    pair below x = 2. `lone` is a compile-time word everywhere but in an Apple kernel (`_jy_form` calls this once with it
    written True and once False, and each call folds to its statements); there it is a run-time word and the function is
    called once. J'/J's fraction is formed first, so a fraction that does not converge answers NaN before the series is
    summed, as the other columns' statements had it."""
    var near = dlt(x, D64_TWO)
    var steps: Int
    if near:
        steps = dto_int(dadd(nu, D64_HALF))
    else:
        steps = max(0, dto_int(dadd(dsub(nu, x), _1_5)))
    var mu = dsub(nu, dfrom_int(steps))
    if lone:
        mu = nu  # (not by the steps: the last nu below 1/2 plus 1/2 rounds to 1, a step down to -1/2; audit w953d)
    var alone = near and not want_j  # Temme's series is Y by itself
    var fraction = SIMD[DType.uint64, 2](D64_ZERO, D64_ZERO)
    if not lone and not alone:
        fraction = _log_derivative[True](nu, x)
        if disnan(fraction[0]):
            return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var series = SIMD[DType.uint64, 2](D64_ZERO, D64_ZERO)
    if near:
        series = _temme[True](mu, x)
    if lone:
        return SIMD[DType.uint64, 2](tiny_j, series[0])
    if alone:
        return SIMD[DType.uint64, 2](D64_ZERO, _y_up(series[0], series[1], mu, x, steps))
    var j = _down[True](nu, x, steps, fraction[0], fraction[1])
    # J may be exactly 0 at the starting order: a word far below its derivative stands for it, as in the published code
    var pivot = dmul(dabs(j[1]), _PIVOT) if deq(j[0], D64_ZERO) else j[0]
    var f = ddiv(j[1], pivot)
    var w = ddiv(_TWO_OVER_PI, x)
    var y_low: D64
    var y_high: D64
    var j_low: D64
    if near:
        y_low = series[0]
        y_high = series[1]
        # J from the Wronskian J Y' - J' Y = w, Y' = (mu / x) Y - Y_{mu+1}
        var slope = dsub(dmul(ddiv(mu, x), y_low), y_high)
        j_low = ddiv(w, dsub(slope, dmul(f, y_low)))
    else:
        var pq = _steed(mu, x)
        var away = dsub(pq[0], f)
        var ratio = ddiv(away, pq[1])  # Y / J
        j_low = _signed(dsqrt(ddiv(w, dadd(dmul(away, ratio), pq[1]))), dlt(j[0], D64_ZERO))
        y_low = dmul(j_low, ratio)
        var slope = dmul(j_low, dadd(dmul(ratio, pq[0]), pq[1]))
        y_high = dsub(dmul(ddiv(mu, x), y_low), slope)
    return SIMD[DType.uint64, 2](
        _times_exp(dmul(fraction[1], ddiv(j_low, pivot)), dneg(j[2])) if want_j else D64_ZERO,
        _y_up(y_low, y_high, mu, x, steps) if want_y else D64_ZERO,
    )


def _ik[WITH_I: Bool](nu: D64, x: D64, want_k: Bool) -> SIMD[DType.uint64, 4]:
    """(a, d, b, e) with I_nu(x) exp(-x) = a exp(d) and K_nu(x) exp(x) = b exp(e), for a finite nu >= 0 and a finite x > 0
    (module note). K needs nothing of I: without WITH_I the fraction of I'/I and its descent are not in the kernel, and
    a is 0; without `want_k` K is not carried up to nu, and b is 0."""
    comptime if is_apple_gpu():
        return _ik_inlined[WITH_I, True](nu, x, want_k)
    else:
        return _ik_inlined[WITH_I, False](nu, x, want_k)


@always_inline
def _ik_inlined[WITH_I: Bool, ONE_SITE: Bool, ORDER_0: Bool = False](nu: D64, x: D64, want_k: Bool) -> SIMD[DType.uint64, 4]:
    """`_ik`'s body, inlined for a loop's turns in an Apple kernel (x_prep/stats_vectors.mojo `_ik_two`, `sx_kv_inlined`): with
    ONE_SITE as an Apple kernel holds it (the module note), else as every other column does; the same words (`_jy_form`'s note).
    ORDER_0: nu is 0 and I alone is wanted, both known at compile time (`sx_i0_scaled`), so the tiny argument's power is 1."""
    var lone = False  # (read in an Apple kernel alone: elsewhere the two calls of `_ik_rest` below write the word out)
    var tiny_i = D64_ZERO
    if _is_far(nu, x):
        var sums = _hankel[False](nu, x)
        var root = dsqrt(ddiv(D64_PI, dmul(D64_TWO, x)))
        return SIMD[DType.uint64, 4](
            dmul(ddiv(sums[1], D64_PI), root), D64_ZERO, dmul(sums[0], root), D64_ZERO,
        )
    if dge(dadd(dmul(nu, nu), dmul(x, x)), _IK_LARGE):
        return _ik_large(nu, x, _hypotenuse(nu, x))
    if dlt(x, _SMALL_X):
        comptime if ORDER_0:  # (x / 2)^0 / Gamma(1), the power exactly 1: the leading term's word without its power
            return SIMD[DType.uint64, 4](sx_rgamma(D64_ONE), D64_ZERO, D64_ZERO, D64_ZERO)
        # the leading terms: (x / 2)^nu / Gamma(nu + 1) of I, and of K from the order 1/2 on (2 / x)^nu Gamma(nu) / 2; below that
        # order K is Temme's series at (nu, x) itself, read at its one site (`_ik_rest`'s `lone`)
        var i = D64_ZERO
        var k = D64_ZERO
        var big = want_k and dge(nu, D64_HALF)
        var powers = _tiny_powers(nu, x, WITH_I, big)
        comptime if WITH_I:
            i = dmul(powers[0], sx_rgamma(dadd(nu, D64_ONE)))
        if big:
            k = dmul(dmul(D64_HALF, sx_gamma(nu)), powers[1])
        if big or not want_k:
            return SIMD[DType.uint64, 4](i, D64_ZERO, k, D64_ZERO)
        comptime if ONE_SITE:
            lone = True
            tiny_i = i
        else:
            return _ik_rest[WITH_I](nu, x, want_k, True, i)
    comptime if ONE_SITE:
        return _ik_rest[WITH_I](nu, x, want_k, lone, tiny_i)
    else:
        return _ik_rest[WITH_I](nu, x, want_k, False, tiny_i)


@always_inline
def _ik_rest[WITH_I: Bool](nu: D64, x: D64, want_k: Bool, lone: Bool, tiny_i: D64) -> SIMD[DType.uint64, 4]:
    """`_ik_inlined` below the far and the large regions, ONE BODY (lane w961, as `_jy_rest`): Temme's series stands at one site
    for the tiny argument's K below the order 1/2 (`lone`: the series at (nu, x) itself, I's leading term `tiny_i` beside
    it) and for the pair below x = 2. `lone` is a compile-time word everywhere but in an Apple kernel."""
    var steps = dto_int(dadd(nu, D64_HALF))
    var mu = dsub(nu, dfrom_int(steps))
    if lone:
        mu = nu  # (not by the steps, as in `_jy_rest`: audit w953d)
    var pair: SIMD[DType.uint64, 2]
    if dlt(x, D64_TWO):
        var plain = _temme[False](mu, x)
        if lone:
            return SIMD[DType.uint64, 4](tiny_i, D64_ZERO, plain[0], D64_ZERO)
        var grow = dexp(x)
        pair = SIMD[DType.uint64, 2](dmul(plain[0], grow), dmul(plain[1], grow))
    else:
        pair = _k_fraction(mu, x)
    var i_value = D64_ZERO
    var i_power = D64_ZERO
    comptime if WITH_I:
        # I from the Wronskian I' K - I K' = 1 / x, K' = (mu / x) K - K_{mu+1}
        var fraction = _log_derivative[False](nu, x)
        if disnan(fraction[0]):
            return SIMD[DType.uint64, 4](D64_NAN, D64_ZERO, D64_NAN, D64_ZERO)
        var i_down = _down[False](nu, x, steps, fraction[0], D64_ONE)
        var f = ddiv(i_down[1], i_down[0])
        var slope = dsub(dmul(ddiv(mu, x), pair[0]), pair[1])
        i_value = ddiv(ddiv(ddiv(D64_ONE, x), dsub(dmul(f, pair[0]), slope)), i_down[0])
        i_power = dneg(i_down[2])
        if not want_k:
            return SIMD[DType.uint64, 4](i_value, i_power, D64_ZERO, D64_ZERO)
    var k_low = pair[0]
    var k_high = pair[1]
    var taken = D64_ZERO
    var turn_up = ddiv(D64_TWO, x)
    for i in range(1, steps + 1):  # small-loop(the orders between the starting one and nu)
        var next = dadd(dmul(dmul(dadd(mu, dfrom_int(i)), turn_up), k_high), k_low)
        k_low = k_high
        k_high = next
        if dgt(k_high, _LARGE):
            k_low = dmul(k_low, _SHRINK)
            k_high = dmul(k_high, _SHRINK)
            taken = dadd(taken, _300)
    return SIMD[DType.uint64, 4](i_value, i_power, k_low, taken)


# ---------------------------------------------------------------- the four functions


@always_inline
def _order_is_bad(v: D64) -> Bool:
    return disnan(v) or _sd_is_inf(v)


def _at_zero(v: D64) -> D64:
    """J_v(0) = I_v(0): 1 at v = 0, 0 for v > 0 and for a negative whole v, else the infinity of (x / 2)^v / Gamma(v + 1)."""
    if deq(v, D64_ZERO):
        return D64_ONE
    if dgt(v, D64_ZERO) or _sd_is_integer(v):
        return D64_ZERO
    return _signed(D64_INF, dlt(sx_rgamma(dadd(v, D64_ONE)), D64_ZERO))


def sx_jv(v: D64, x: D64) -> D64:
    """J_v(x): for x < 0 (-1)^v J_v(|x|) at a whole v, NaN at another; J_{-n} = cos(n pi) J_n - sin(n pi) Y_n; 0 at +-inf;
    NaN for NaN and where the module note says."""
    if _order_is_bad(v) or disnan(x):
        return D64_NAN
    var whole = _sd_is_integer(v)
    if dlt(x, D64_ZERO) and not whole:
        return D64_NAN
    if deq(x, D64_ZERO):
        return _at_zero(v)
    if _sd_is_inf(x):
        return D64_ZERO
    var negative = dlt(x, D64_ZERO) and sx_is_odd(v)
    var n = dabs(v)
    var pair = _jy(n, dabs(x), True, dlt(v, D64_ZERO) and not whole)
    if not dlt(v, D64_ZERO):
        return _signed(pair[0], negative)
    var value = _add_product(dmul(dcospi(n), pair[0]), dneg(dsinpi(n)), pair[1])
    return _signed(value, negative)


def sx_yv(v: D64, x: D64) -> D64:
    """Y_v(x) for x >= 0 (NaN below); Y_{-n} = sin(n pi) J_n + cos(n pi) Y_n; at 0 -inf for v >= 0 and the limit's sign
    for v < 0; 0 at +inf; NaN for NaN and where the module note says."""
    if _order_is_bad(v) or disnan(x) or dlt(x, D64_ZERO):
        return D64_NAN
    if x == D64_INF:
        return D64_ZERO
    var n = dabs(v)
    var c = dcospi(n)
    if deq(x, D64_ZERO):
        if not dlt(v, D64_ZERO):
            return D64_NEG_INF
        return D64_ZERO if deq(c, D64_ZERO) else _signed(D64_NEG_INF, dlt(c, D64_ZERO))
    var below = dlt(v, D64_ZERO)
    var pair = _jy(n, x, below and not _sd_is_integer(v), not below or not deq(c, D64_ZERO))
    if not below:
        return pair[1]
    return _add_product(dmul(dsinpi(n), pair[0]), c, pair[1])


def sx_iv(v: D64, x: D64, scaled: D64) -> D64:
    """I_v(x), or I_v(x) exp(-|x|) (`scaled` 1): for x < 0 (-1)^v I_v(|x|) at a whole v, NaN at another; I_{-n} = I_n +
    (2 / pi) sin(n pi) K_n; at +-inf an infinity, or 0 scaled; NaN for NaN and where the module note says."""
    if _order_is_bad(v) or disnan(x):
        return D64_NAN
    if dlt(x, D64_ZERO) and not _sd_is_integer(v):
        return D64_NAN
    if deq(x, D64_ZERO):
        return _at_zero(v)
    var negative = dlt(x, D64_ZERO) and sx_is_odd(v)
    var want_scaled = not deq(scaled, D64_ZERO)
    if _sd_is_inf(x):
        return D64_ZERO if want_scaled else _signed(D64_INF, negative)
    var a = dabs(x)
    var n = dabs(v)
    var reflected = dlt(v, D64_ZERO) and not _sd_is_integer(v)  # else sin(n pi) = 0 and K is not wanted
    var pair = _ik[True](n, a, reflected)
    var back = D64_ZERO if want_scaled else a  # what the answer takes back of the exp(-a) its parts carry
    var value = _times_exp(pair[0], dadd(pair[1], back))
    if reflected:
        var rest = dadd(dsub(pair[3], dmul(D64_TWO, a)), back)
        value = dadd(value, _times_exp(dmul(dmul(_TWO_OVER_PI, dsinpi(n)), pair[2]), rest))
    return _signed(value, negative)


def sx_i0_scaled(x: D64) -> D64:
    """I_0(x) exp(-x) for x >= 0: `sx_iv`(0, x, 1), the same word, for a law whose constant it is (von Mises, rice). The order is
    known at compile time, so a kernel holds no power, no Gamma and none of K's way to another order (audit w953d: in an Apple
    kernel, where every call is inlined, the general routine is some 400,000 instructions a site)."""
    if disnan(x):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_ONE
    if _sd_is_inf(x):
        return D64_ZERO
    var pair: SIMD[DType.uint64, 4]
    comptime if is_apple_gpu():
        pair = _ik_inlined[True, True, True](D64_ZERO, x, False)
    else:
        pair = _ik_inlined[True, False, True](D64_ZERO, x, False)
    return _times_exp(pair[0], dadd(pair[1], D64_ZERO))


def sx_kv(v: D64, x: D64, scaled: D64) -> D64:
    """K_v(x), or K_v(x) exp(x) (`scaled` 1), even in v: +inf at 0, 0 at +inf, NaN for x < 0, for NaN and where the module
    note says."""
    comptime if is_apple_gpu():
        return sx_kv_inlined[True](v, x, scaled)
    else:
        return sx_kv_inlined[False](v, x, scaled)


@always_inline
def sx_kv_inlined[ONE_SITE: Bool](v: D64, x: D64, scaled: D64) -> D64:
    """`sx_kv`'s body, for a loop's turns in an Apple kernel (x_prep/stats_goodness.mojo `_cvm_correction`; `_ik_inlined`'s note)."""
    if _order_is_bad(v) or disnan(x) or dlt(x, D64_ZERO):
        return D64_NAN
    if deq(x, D64_ZERO):
        return D64_INF
    if x == D64_INF:
        return D64_ZERO
    var pair = _ik_inlined[False, ONE_SITE](dabs(v), x, True)
    return _times_exp(pair[2], pair[3] if not deq(scaled, D64_ZERO) else dsub(pair[3], x))
