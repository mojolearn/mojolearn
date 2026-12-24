# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HYPERGEOMETRIC FUNCTIONS 0F1, 1F1, 2F1 AND U OF REAL ARGUMENTS over binary64 words (lane w766, 2026-12-23), one body
each for the host loop and every kernel. SciPy's compiled sources are not installed: these are the published definitions
(DLMF 13, 15) and standard methods.

THE SERIES (`_series`) is summed in double words (core/dd_words.mojo), so a sum whose terms cancel by up to 15 digits
still answers a float64. It serves where the largest term is below exp(35) of the sum; elsewhere another route does:

  1F1(a; b; x)  x < 0: Kummer's exp(x) 1F1(b - a; b; -x), so the argument is positive. A whole a <= 0: the recurrence in the
                degree. x >= 50, s^2 <= 2 x and s log x <= x - 40, s = |a| + |b - a| + 1: the asymptotic series (DLMF 13.7.1),
                whose smallest term is below exp(-40) there. a < 0 with -a x > 300
                and x < 8 |a| (b > 0): the recurrence in a (13.3.1), downward from the first a the series serves, in double
                words. The same region with a < b < 0: from two orders above 1 the recurrence in b (13.3.2) downward, in double
                words. Else the series: for a negative b above a its largest terms are of one sign.
  0F1(; v; z)   the series while |z| <= 300 or |z| <= 30 |v|, and at every z > 0 with v > 0; else Gamma(v) |z|^((1 - v) / 2)
                times I or J of order v - 1 at 2 sqrt |z| (10.16.9).
  2F1(a, b; c; x)  x < 0: Pfaff's transformation with the smaller of a and b (15.8.1), into [0, 1). A whole a or b <= 0: a
                Jacobi polynomial by its recurrence in the degree where its parameters allow it, else the series. A whole
                c - a or c - b <= 0: Euler's transformation, a polynomial. Else the series to a first point no further than 1/2
                and from there Taylor steps of the differential equation (15.10.1), each at most half way to a singular point:
                nothing is special at a whole c - a - b, where the connection formulas are. At x = 1 Gauss's sum. For x > 1
                the function has two conjugate values and their real part is answered: the same steps, round 1 by a half
                circle of complex ones (`_gauss_beyond`). (SciPy's real loop answers +inf there.)
  U(a, b, x)    x > 0: the integral 13.4.4 with t = exp(y), a log-concave integrand, by the trapezoidal rule from its maximum
                outward (it converges geometrically there: 1/4 or 7/10 of the peak's width a step), for a >= 1; a smaller a
                by the recurrence 13.3.7 downward in a, the stable direction. NaN for x < 0, as SciPy.

THE CAPS: the series 200000 terms, the recurrences 10^6 steps, 2F1's Taylor steps 200000 of 4000 terms and those of its half
circle 10^6, the trapezoidal
rule 20000 nodes a side. At a cap of a series, a recurrence or the Taylor steps the answer is NaN; at the rule's cap the sum
reached is answered. No state, no allocation, no launch."""
from std.memory import bitcast
from core.dd_words import DD, dd_add, dd_div, dd_mul, dd_mul_d, dd_neg, dd_of, dd_scale, dd_two_sum
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dceil_int, ddiv, deq, dexp,
    dfloor, dfrom_int, dge, dgt, disnan, dle, dlog, dlt, dmax, dmin, dmul, dneg, dpow, dsqrt, dsub, dto_int,
)
from core.d64_math import dcospi, dsinpi
from core.special_bessel_d64 import sx_iv, sx_jv
from core.special_d64 import sd_expm1, sd_gammaln_pub, sd_log1p_core, _sd_is_inf, _sd_is_integer
from core.special_gamma_d64 import sx_gamma, sx_gammasgn, sx_poch, sx_rgamma
from core.special_poly_d64 import px_grown, px_is_degree, px_jacobi_ratio, px_laguerre_pair
from core.z64_words import Z64, z_add, z_div, z_mul, z_of, z_spread, z_sub, z_times

comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _0_7 = bitcast[DType.uint64](Float64(0.7))
comptime _1_5 = bitcast[DType.uint64](Float64(1.5))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _EIGHT = bitcast[DType.uint64](Float64(8.0))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
#: a term of an asymptotic series below it may be its smallest: the sum ends there
comptime _LOOSE = bitcast[DType.uint64](Float64(1.0e-10))
comptime _30 = bitcast[DType.uint64](Float64(30.0))
comptime _FORTY = bitcast[DType.uint64](Float64(40.0))
comptime _50 = bitcast[DType.uint64](Float64(50.0))
comptime _70 = bitcast[DType.uint64](Float64(70.0))
comptime _100 = bitcast[DType.uint64](Float64(100.0))
comptime _300 = bitcast[DType.uint64](Float64(300.0))
comptime _0_01 = bitcast[DType.uint64](Float64(0.01))
comptime _MILLION = bitcast[DType.uint64](Float64(1.0e6))
#: 512 log 2: what one count of a scale taken out stands for
comptime _LOG_SCALE = bitcast[DType.uint64](Float64(354.89135644669199842))
#: 2^600, 2^-512 and 2^512
comptime _PAST = UInt64(0x6570000000000000)
comptime _DOWN = UInt64(0x1FF0000000000000)
#: 2^-62: a term that adds nothing to a double-word sum's float64; 2^-55 to a float64 sum
comptime _DD_STOP = UInt64(0x3C10000000000000)
comptime _TERM_STOP = UInt64(0x3C80000000000000)
comptime _SERIES_MAX = 200000
comptime _TAYLOR_MAX = 4000
comptime _NODES_MAX = 20000


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _is_pole(x: D64) -> Bool:
    """x = 0, -1, -2, ..."""
    return dle(x, D64_ZERO) and _sd_is_integer(x)


@always_inline
def hy_times_exp(value: D64, e: D64) -> D64:
    """value exp(e), the exponential in two halves so that only the product can leave float64's range."""
    if deq(value, D64_ZERO) or deq(e, D64_ZERO):
        return value
    var half = dexp(dmul(D64_HALF, e))
    return dmul(dmul(value, half), half)


def _series[TOP: Int, SLOPE: Bool](a: D64, b: D64, c: D64, x: D64) -> SIMD[DType.uint64, 8]:
    """sum_k (a)_k (b)_k x^k / ((c)_k k!) with TOP of the two upper parameters (a; a and b; or none), in double words: (sum,
    its low word, sum k term_k, its low word, n, ..), each to be multiplied by 2^(512 n). It ends at a term that is 0 or, past
    the last change of sign, no longer adds anything. NaN at the cap."""
    var settled = dneg(c)
    comptime if TOP >= 1:
        settled = dmax(settled, dneg(a))
    comptime if TOP >= 2:
        settled = dmax(settled, dneg(b))
    var term = dd_of(D64_ONE)
    var total = dd_of(D64_ONE)
    var slope = dd_of(D64_ZERO)
    var taken = 0
    for k in range(_SERIES_MAX):  # small-loop(the terms of one scalar: the module note's cap)
        var at = dfrom_int(k)
        var next = dfrom_int(k + 1)
        var before = dabs(term[0])
        var top = dd_mul_d(term, x)
        comptime if TOP >= 1:
            top = dd_mul(top, dd_two_sum(a, at))
        comptime if TOP >= 2:
            top = dd_mul(top, dd_two_sum(b, at))
        if deq(top[0], D64_ZERO):
            return SIMD[DType.uint64, 8](
                total[0], total[1], slope[0], slope[1], dfrom_int(taken), D64_ZERO, D64_ZERO, D64_ZERO)
        term = dd_div(top, dd_mul_d(dd_two_sum(c, at), next))
        total = dd_add(total, term)
        comptime if SLOPE:
            slope = dd_add(slope, dd_mul_d(term, next))
        var size = dabs(term[0])
        if dle(size, dmul(dabs(total[0]), _DD_STOP)) and dlt(size, before) and dgt(at, settled):
            return SIMD[DType.uint64, 8](
                total[0], total[1], slope[0], slope[1], dfrom_int(taken), D64_ZERO, D64_ZERO, D64_ZERO)
        if dgt(dmax(size, dabs(total[0])), _PAST):
            term = dd_scale(term, _DOWN)
            total = dd_scale(total, _DOWN)
            slope = dd_scale(slope, _DOWN)
            taken += 1
    return SIMD[DType.uint64, 8](D64_NAN)


# ---------------------------------------------------------------- 1F1


def _kummer_far(a: D64, b: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(v, e) with 1F1(a; b; x) = v exp(e) by DLMF 13.7.1, x large and positive, a no pole."""
    var over = dsub(b, a)
    var under = dsub(D64_ONE, a)
    var term = D64_ONE
    var total = D64_ONE
    for k in range(200):  # small-loop(the series' terms of one scalar: under sixty at x = 50)
        var at = dfrom_int(k)
        var next = ddiv(dmul(dmul(term, dadd(over, at)), ddiv(dadd(under, at), x)), dfrom_int(k + 1))
        if k > 0 and dgt(dabs(next), dabs(term)) and dlt(dabs(term), _LOOSE):
            break
        term = next
        total = dadd(total, term)
        if dle(dabs(term), dmul(dabs(total), _TERM_STOP)):
            break
    var power = dneg(over)
    var level = dmul(power, dlog(x))
    var value = total
    var e = x
    if dle(dabs(level), _300):
        value = dmul(value, dpow(x, power))
    else:
        e = dadd(e, level)
    if dle(dmax(dabs(a), dabs(b)), _70):
        return SIMD[DType.uint64, 2](dmul(value, dmul(sx_gamma(b), sx_rgamma(a))), e)
    value = dmul(value, dmul(sx_gammasgn(b), sx_gammasgn(a)))
    return SIMD[DType.uint64, 2](value, dadd(e, dsub(sd_gammaln_pub(b), sd_gammaln_pub(a))))


@always_inline
def _is_alternating(a: D64, x: D64) -> Bool:
    """The series of 1F1(a; b; x), a < 0 < x, cancels past what double words hold."""
    return dgt(dmul(dneg(a), x), _300) and dlt(x, dmul(_EIGHT, dneg(a)))


def _kummer_down(a: D64, b: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """(v, its low word, n, 0) with 1F1(a; b; x) = v 2^(512 n) for a < 0 < b, x < 8 |a|: (b - s) M(s - 1) = s M(s + 1) - (2 s
    - b + x) M(s) from s = a + n, the first at most x / 8 below 0, down to a. NaN past 10^6 steps."""
    var steps = dfloor(dsub(dneg(a), ddiv(x, _EIGHT)))
    if dgt(steps, _MILLION):
        return SIMD[DType.uint64, 4](D64_NAN, D64_NAN, D64_ZERO, D64_ZERO)
    var n = max(dto_int(steps), 0)
    var s = dadd(a, dfrom_int(n))
    var here = _series[1, False](s, D64_ZERO, b, x)
    var value = DD(here[0], here[1])
    if n == 0:
        return SIMD[DType.uint64, 4](value[0], value[1], here[4], D64_ZERO)
    var next = _series[1, False](dadd(s, D64_ONE), D64_ZERO, b, x)
    var up = dto_int(dsub(next[4], here[4]))
    var above = DD(px_grown(next[0], up), px_grown(next[1], up))
    var taken = dto_int(here[4])
    for i in range(n):  # small-loop(the steps in a of one scalar: at most 10^6)
        var at = dsub(s, dfrom_int(i))
        var middle = dd_add(dd_two_sum(dmul(D64_TWO, at), x), dd_of(dneg(b)))
        var under = dd_add(dd_mul_d(above, at), dd_neg(dd_mul(middle, value)))
        above = value
        value = dd_div(under, dd_two_sum(b, dneg(at)))
        if dgt(dabs(value[0]), _PAST):
            above = dd_scale(above, _DOWN)
            value = dd_scale(value, _DOWN)
            taken += 1
    return SIMD[DType.uint64, 4](value[0], value[1], dfrom_int(taken), D64_ZERO)


def _kummer_low(a: D64, b: D64, x: D64) -> SIMD[DType.uint64, 4]:
    """`_kummer_down` for a < b < 0, b no whole number: from the orders b + n and b + n + 1 above 1 down in b by (s - 1) M(s - 1)
    = (s - 1 + x) M(s) - x (s - a) M(s + 1) / s (DLMF 13.3.2): M is the larger solution for an order below -x; what another one leaves
    on the way there is paid from the double words' second half. NaN past 10^6 steps."""
    if dlt(b, dneg(_MILLION)):
        return SIMD[DType.uint64, 4](D64_NAN, D64_NAN, D64_ZERO, D64_ZERO)
    var steps = dceil_int(dsub(D64_ONE, b))
    var top = dadd(b, dfrom_int(steps))
    var here = _kummer_down(a, top, x)
    var next = _kummer_down(a, dadd(top, D64_ONE), x)
    if disnan(here[0]) or disnan(next[0]):
        return SIMD[DType.uint64, 4](D64_NAN, D64_NAN, D64_ZERO, D64_ZERO)
    var up = dto_int(dsub(next[2], here[2]))
    var value = DD(here[0], here[1])
    var above = DD(px_grown(next[0], up), px_grown(next[1], up))
    var taken = dto_int(here[2])
    for i in range(steps):  # small-loop(the steps in b of one scalar: at most 10^6)
        var at = dd_two_sum(b, dfrom_int(steps - i))
        var under = dd_two_sum(b, dfrom_int(steps - i - 1))
        var rise = dd_mul(dd_add(under, dd_of(x)), value)
        var drop = dd_div(dd_mul_d(dd_mul(dd_add(at, dd_of(dneg(a))), above), x), at)
        above = value
        value = dd_div(dd_add(rise, dd_neg(drop)), under)
        if dgt(dabs(value[0]), _PAST):
            above = dd_scale(above, _DOWN)
            value = dd_scale(value, _DOWN)
            taken += 1
    return SIMD[DType.uint64, 4](value[0], value[1], dfrom_int(taken), D64_ZERO)


def _kummer(a: D64, b: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(v, e) with 1F1(a; b; x) = v exp(e), x > 0 or a a whole number <= 0 (any x then); b no pole the series meets."""
    if _is_pole(a):
        if not px_is_degree(a):
            return SIMD[DType.uint64, 2](D64_NAN, D64_ZERO)
        if deq(a, D64_ZERO):
            return SIMD[DType.uint64, 2](D64_ONE, D64_ZERO)
        var pair = px_laguerre_pair(dto_int(dneg(a)), b, x)
        return SIMD[DType.uint64, 2](pair[0], dmul(pair[2], _LOG_SCALE))
    var size = dadd(dadd(dabs(a), dabs(dsub(b, a))), D64_ONE)
    # (the smallest term is about exp(size log x - x): below the last place where the logarithm leaves 40 of x)
    if dge(x, _50) and dle(dmul(size, ddiv(size, x)), D64_TWO) and dge(dsub(x, _FORTY), dmul(size, dlog(x))):
        return _kummer_far(a, b, x)
    if dlt(a, D64_ZERO) and _is_alternating(a, x) and (dgt(b, D64_ZERO) or dlt(a, b)):
        var down = _kummer_down(a, b, x) if dgt(b, D64_ZERO) else _kummer_low(a, b, x)
        return SIMD[DType.uint64, 2](down[0], dmul(down[2], _LOG_SCALE))
    var sum = _series[1, False](a, D64_ZERO, b, x)
    return SIMD[DType.uint64, 2](sum[0], dmul(sum[4], _LOG_SCALE))


def sx_hyp1f1(a: D64, b: D64, x: D64) -> D64:
    """Kummer's 1F1(a; b; x). At a whole b <= 0: the polynomial of a whole a with b <= a <= 0, else +inf. The limits at +-inf.
    NaN for an infinite parameter and for NaN."""
    if disnan(a) or disnan(b) or disnan(x) or _sd_is_inf(a) or _sd_is_inf(b):
        return D64_NAN
    var polynomial = _is_pole(a)
    if _is_pole(b) and not (polynomial and dge(a, b)):
        return D64_INF
    if deq(a, D64_ZERO) or deq(x, D64_ZERO):
        return D64_ONE
    if _sd_is_inf(x):
        if polynomial:
            # the leading term (-x)^n / (b)_n
            var whole = dto_int(dneg(a)) if px_is_degree(a) else 0
            var flips = dgt(x, D64_ZERO) and (whole & 1) != 0
            return _signed(D64_INF, flips != dlt(sx_poch(b, dneg(a)), D64_ZERO))
        if dgt(x, D64_ZERO):
            return _signed(D64_INF, not deq(sx_gammasgn(a), sx_gammasgn(b)))
        if dgt(a, D64_ZERO) or _is_pole(dsub(b, a)):
            return D64_ZERO
        return _signed(D64_INF, not deq(sx_gammasgn(dsub(b, a)), sx_gammasgn(b)))
    if deq(a, b) and not polynomial:
        return dexp(x)
    if dgt(x, D64_ZERO) or polynomial:
        var plain = _kummer(a, b, x)
        return hy_times_exp(plain[0], plain[1])
    var turned = _kummer(dsub(b, a), b, dneg(x))
    return hy_times_exp(turned[0], dadd(turned[1], x))


# ---------------------------------------------------------------- 0F1


def sx_hyp0f1(v: D64, z: D64) -> D64:
    """The confluent limit function 0F1(; v; z): NaN at a whole v <= 0 (SciPy's value), at z = -inf and for NaN."""
    if disnan(v) or disnan(z) or _is_pole(v) or _sd_is_inf(v):
        return D64_NAN
    if deq(z, D64_ZERO):
        return D64_ONE
    if _sd_is_inf(z):
        return _signed(D64_INF, dlt(sx_gammasgn(v), D64_ZERO)) if dgt(z, D64_ZERO) else D64_NAN
    var size = dabs(z)
    var up = dgt(z, D64_ZERO)
    var root = dsqrt(size)
    if up and dgt(root, dmul(_300, _TEN)) and dlt(dabs(v), root):
        return _signed(D64_INF, dlt(sx_gammasgn(v), D64_ZERO))  # exp(2 sqrt z) is past float64's range many times over
    if dle(size, _300) or dle(size, dmul(_30, dabs(v))) or (up and dgt(v, D64_ZERO)):
        var sum = _series[0, False](D64_ZERO, D64_ZERO, v, z)
        return px_grown(sum[0], dto_int(sum[4])) if not disnan(sum[0]) else D64_NAN
    var order = dsub(v, D64_ONE)
    var at = dmul(D64_TWO, root)
    # Gamma(v) (sqrt |z|)^(1 - v), the logarithms added before the exponential
    var level = dsub(sd_gammaln_pub(v), dmul(order, dlog(root)))
    if up:
        level = dadd(level, at)
        return hy_times_exp(dmul(sx_gammasgn(v), sx_iv(order, at, D64_ONE)), level)
    return hy_times_exp(dmul(sx_gammasgn(v), sx_jv(order, at)), level)


# ---------------------------------------------------------------- 2F1


def _gauss_polynomial(n_word: D64, b: D64, c: D64, x: D64) -> D64:
    """2F1(-n, b; c; x), n = `n_word` a whole number >= 0, any real x: the ratio of a Jacobi polynomial of the parameters
    c - 1 and b - n - c to its value at 1, or the terminating series."""
    if not px_is_degree(n_word):
        return D64_NAN
    var n = dto_int(n_word)
    if n == 0:
        return D64_ONE
    if n > 12 and dgt(c, _0_01) and dgt(dsub(b, n_word), dneg(D64_ONE)):
        return px_jacobi_ratio(n, dsub(c, D64_ONE), dsub(dsub(b, n_word), c), dneg(dmul(D64_TWO, x)))
    var sum = _series[2, False](dneg(n_word), b, c, x)
    return px_grown(sum[0], dto_int(sum[4])) if not disnan(sum[0]) else D64_NAN


def _gauss_step(a: D64, b: D64, c: D64, x0: D64, d0: D64, h: D64, y: D64, slope: D64) -> SIMD[DType.uint64, 2]:
    """(F, F') at x0 + h from those at x0, d0 = 1 - x0: the Taylor series of the differential equation's solution."""
    var m = dsub(d0, x0)
    var s = dadd(dadd(a, b), D64_ONE)
    var g = dadd(dsub(c, s), dmul(s, d0)) if dlt(d0, D64_HALF) else dsub(c, dmul(s, x0))
    var hq = ddiv(ddiv(h, x0), d0)  # (by turns: x0 d0 leaves float64's range at a large x0)
    var hhq = dmul(h, hq)
    var low = y
    var high = dmul(slope, h)
    var total = dadd(low, high)
    var steep = high
    for n in range(_TAYLOR_MAX):  # small-loop(the series' terms of one scalar: some sixty, more for large parameters)
        var at = dfrom_int(n)
        var one = dfrom_int(n + 1)
        var two = dfrom_int(n + 2)
        var push = dmul(dmul(dmul(dadd(a, at), dadd(b, at)), hhq), low)
        var drag = dmul(dmul(dmul(one, dadd(dmul(m, at), g)), hq), high)
        var next = ddiv(dsub(push, drag), dmul(one, two))
        low = high
        high = next
        total = dadd(total, next)
        steep = dadd(steep, dmul(two, next))
        var least = dmul(dabs(total), _TERM_STOP)
        if n > 3 and dle(dmul(two, dabs(high)), least) and dle(dmul(two, dabs(low)), least):
            return SIMD[DType.uint64, 2](total, ddiv(steep, h))
    return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)


def _gauss_walk(a: D64, b: D64, c: D64, x_from: D64, d_from: D64, y_from: D64, slope_from: D64, x: D64,
                d: D64) -> SIMD[DType.uint64, 2]:
    """(F, F') at x from those at `x_from`, both on one side of 1, d = 1 - x and `d_from` beside them. NaN at the cap."""
    var ab = dadd(dabs(dmul(a, b)), D64_ONE)
    var s = dadd(dadd(a, b), D64_ONE)
    var x0 = x_from
    var d0 = d_from
    var y = y_from
    var slope = slope_from
    var back = dlt(x, x_from)
    for _ in range(_SERIES_MAX):  # small-loop(the steps of one scalar: 1 - x by a factor each, or less for large a b)
        var gap = dabs(d0)
        var near = dle(gap, D64_HALF)
        var rest = dabs(dsub(d0, d)) if near else dabs(dsub(x, x0))
        var q = dmul(x0, gap)
        var h = dmul(D64_HALF, dmin(x0, gap))
        h = dmin(h, dmul(_FOUR, dsqrt(ddiv(q, ab))))
        h = dmin(h, ddiv(dmul(_FOUR, q), dadd(dabs(dsub(c, dmul(s, x0))), D64_ONE)))
        var last = dge(h, rest)
        if last:
            h = rest
        var step = _signed(h, back)
        if dgt(h, D64_ZERO):
            var next = _gauss_step(a, b, c, x0, d0, step, y, slope)
            y = next[0]
            slope = next[1]
        if last or disnan(y) or _sd_is_inf(y):
            return SIMD[DType.uint64, 2](y, slope)
        if near:
            d0 = dsub(d0, step)
            x0 = dsub(D64_ONE, d0)
        else:
            x0 = dadd(x0, step)
            d0 = dsub(D64_ONE, x0)
    return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)


@always_inline
def _gauss_first(a: D64, b: D64, c: D64) -> D64:
    """The largest x, at most 1/2, at which the series itself is summed."""
    return dmin(D64_HALF, ddiv(dmul(_100, dadd(dabs(c), D64_ONE)), dadd(dabs(dmul(a, b)), D64_ONE)))


def _gauss_inside(a: D64, b: D64, c: D64, x: D64, d: D64) -> D64:
    """2F1(a, b; c; x) for 0 < x < 1, d = 1 - x, none of a, b, c, c - a, c - b a whole number <= 0 (module note)."""
    var first = _gauss_first(a, b, c)
    if dle(x, first):
        var whole = _series[2, False](a, b, c, x)
        return px_grown(whole[0], dto_int(whole[4])) if not disnan(whole[0]) else D64_NAN
    var start = _series[2, True](a, b, c, first)
    if disnan(start[0]):
        return D64_NAN
    var end = _gauss_walk(a, b, c, first, dsub(D64_ONE, first), start[0], ddiv(start[2], first), x, d)
    return px_grown(end[0], dto_int(start[4]))


def z_gauss_step(a: D64, b: D64, c: D64, s: D64, z: Z64, w: Z64, h: Z64, f: Z64, g: Z64) -> SIMD[DType.uint64, 4]:
    """(F, F') at z + h, two words each, from f and g, those at z; w = 1 - z and s = a + b + 1: `_gauss_step`'s series in complex
    words (`_gauss_turn`, core/special_hyper_z64.mojo). NaN at the series' cap."""
    var hq = z_div(h, z_mul(z, w))
    var hhq = z_mul(h, hq)
    var turning = z_mul(z_sub(w, z), hq)
    var drift = z_mul(z_sub(z_of(c), z_times(z, s)), hq)
    var low = f
    var high = z_mul(g, h)
    var total = z_add(low, high)
    var steep = high
    for n in range(_TAYLOR_MAX):  # small-loop(the series' terms: some sixty, more for large parameters)
        var at = dfrom_int(n)
        var one = dfrom_int(n + 1)
        var two = dfrom_int(n + 2)
        var push = z_mul(z_times(hhq, dmul(dadd(a, at), dadd(b, at))), low)
        var drag = z_mul(z_times(z_add(z_times(turning, at), drift), one), high)
        var next = z_times(z_sub(push, drag), ddiv(D64_ONE, dmul(one, two)))
        low = high
        high = next
        total = z_add(total, next)
        steep = z_add(steep, z_times(next, two))
        var least = dmul(z_spread(total), _TERM_STOP)
        if n > 3 and dle(dmul(two, z_spread(high)), least) and dle(dmul(two, z_spread(low)), least):
            var slope = z_div(steep, h)
            return SIMD[DType.uint64, 4](total[0], total[1], slope[0], slope[1])
    return SIMD[DType.uint64, 4](D64_NAN)


def _gauss_turn(a: D64, b: D64, c: D64, y: D64, slope: D64) -> SIMD[DType.uint64, 2]:
    """The real parts of (F, F') at 3/2 from their values at 1/2: `_gauss_step`'s series in complex steps along the half circle
    of radius 1/2 about 1 (above the cut; below it the imaginary parts turn their sign). NaN where a large a b asks for more
    than 10^6 steps and at the series' cap."""
    var s = dadd(dadd(a, b), D64_ONE)
    var most = dmin(_QUARTER, ddiv(D64_TWO, dsqrt(dadd(dabs(dmul(a, b)), D64_ONE))))
    most = dmin(most, ddiv(D64_ONE, dadd(dadd(dabs(c), dmul(_1_5, dabs(s))), D64_ONE)))
    var wanted = ddiv(_HALF_PI, most)
    if not dle(wanted, _MILLION):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var count = dceil_int(wanted)
    var w = z_of(D64_HALF)  # 1 - z
    var f = z_of(y)
    var g = z_of(slope)
    for k in range(count):  # small-loop(the steps of one scalar: a dozen, at most 10^6)
        var turn = ddiv(dfrom_int(k + 1), dfrom_int(count))
        var ahead = Z64(dmul(D64_HALF, dcospi(turn)), dneg(dmul(D64_HALF, dsinpi(turn))))
        var next = z_gauss_step(a, b, c, s, z_sub(z_of(D64_ONE), w), w, z_sub(w, ahead), f, g)
        if disnan(next[0]):
            return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
        f = Z64(next[0], next[1])
        g = Z64(next[2], next[3])
        w = ahead
    return SIMD[DType.uint64, 2](f[0], g[0])


def _gauss_beyond(a: D64, b: D64, c: D64, x: D64, d: D64) -> D64:
    """The real part of 2F1(a, b; c; x) for a finite x > 1, d = 1 - x, none of a, b, c, c - a, c - b a whole number <= 0: the
    equation's solution carried from the series to 1/2, round the singular point and along the axis, where the real part is
    a solution of its own. Nothing is special at a whole c - a - b or a - b, where the transformations to 1 / x and 1 - x
    (DLMF 15.8.2, 15.8.4) lose their digits."""
    var first = _gauss_first(a, b, c)
    var start = _series[2, True](a, b, c, first)
    if disnan(start[0]):
        return D64_NAN
    var half = _gauss_walk(a, b, c, first, dsub(D64_ONE, first), start[0], ddiv(start[2], first), D64_HALF, D64_HALF)
    var over = _gauss_turn(a, b, c, half[0], half[1])
    if disnan(over[0]):
        return D64_NAN
    var end = _gauss_walk(a, b, c, _1_5, dneg(D64_HALF), over[0], over[1], x, d)
    return px_grown(end[0], dto_int(start[4]))


def sx_hyp2f1_at(a_in: D64, b_in: D64, c: D64, x: D64, d: D64) -> D64:
    """2F1(a, b; c; x) of a real x with d = 1 - x given beside it (module note). +inf at a whole c <= 0 the series meets; at
    x = 1 Gauss's sum, or the signed infinity where c - a - b <= 0; for x > 1 the real part of its two values at the cut."""
    if disnan(a_in) or disnan(b_in) or disnan(c) or disnan(x):
        return D64_NAN
    if _sd_is_inf(a_in) or _sd_is_inf(b_in) or _sd_is_inf(c):
        return D64_NAN
    var a = dmin(a_in, b_in)
    var b = dmax(a_in, b_in)
    if _is_pole(a) or _is_pole(b):
        # the polynomial of the lower degree
        var top = b if _is_pole(b) else a
        if _is_pole(c) and dlt(top, c):
            return D64_INF
        if _sd_is_inf(x) and not deq(top, D64_ZERO):
            return D64_NAN
        return _gauss_polynomial(dneg(top), a if _is_pole(b) else b, c, x)
    if _is_pole(c):
        return D64_INF
    if deq(x, D64_ZERO):
        return D64_ONE
    var ca = dsub(c, a)
    var cb = dsub(c, b)
    var left = dsub(ca, b)
    if deq(d, D64_ZERO):
        if dgt(left, D64_ZERO):
            return ddiv(sx_poch(ca, a), sx_poch(left, a))
        var sign = dmul(dmul(sx_gammasgn(a), sx_gammasgn(b)), sx_gammasgn(c))
        return _signed(D64_INF, dlt(sign, D64_ZERO))
    if x == D64_NEG_INF:
        if dgt(a, D64_ZERO):
            return D64_ZERO
        return _signed(D64_INF, dlt(dmul(dmul(sx_gammasgn(c), sx_gammasgn(b)), sx_gammasgn(ca)), D64_ZERO))
    if x == D64_INF:
        # the real part of the leading term (-x)^-a; no limit at a half-odd a < 0, where that real part is 0
        if dgt(a, D64_ZERO):
            return D64_ZERO
        var size = dmul(dcospi(a), dmul(dmul(sx_gammasgn(c), sx_gammasgn(b)), sx_gammasgn(ca)))
        return D64_NAN if deq(size, D64_ZERO) else _signed(D64_INF, dlt(size, D64_ZERO))
    if _is_pole(cb) or _is_pole(ca):
        var top = ca if _is_pole(ca) else cb
        var power = dpow(dabs(d), left)
        if dlt(d, D64_ZERO):
            power = dmul(power, dcospi(left))
        return dmul(power, _gauss_polynomial(dneg(top), cb if _is_pole(ca) else ca, c, x))
    if dlt(d, D64_ZERO):
        return _gauss_beyond(a, b, c, x, d)
    if dlt(x, D64_ZERO):
        return dmul(dpow(d, dneg(a)), _gauss_inside(dmin(a, cb), dmax(a, cb), c, ddiv(dneg(x), d), ddiv(D64_ONE, d)))
    return _gauss_inside(a, b, c, x, d)


def sx_hyp2f1(a: D64, b: D64, c: D64, x: D64) -> D64:
    """Gauss's 2F1(a, b; c; x) of a real x (`sx_hyp2f1_at`)."""
    return sx_hyp2f1_at(a, b, c, x, dsub(D64_ONE, x))


# ---------------------------------------------------------------- U


def _tricomi_integral(a: D64, b: D64, x: D64) -> SIMD[DType.uint64, 2]:
    """(v, e) with U(a, b, x) = v exp(e), a >= 1, x > 0: 1 / Gamma(a) int exp(a y - x t + (b - a - 1) log(1 + t)) dy, t = exp(y).
    The exponent is taken as its difference from the maximum's, where x t^2 + (x + 1 - b) t = a."""
    var fall = dsub(dadd(x, D64_ONE), b)
    var root = dsqrt(dadd(dmul(fall, fall), dmul(dmul(_FOUR, a), x)))
    var t: D64
    if dge(fall, D64_ZERO):
        t = ddiv(dmul(D64_TWO, a), dadd(fall, root))
    else:
        t = ddiv(ddiv(dsub(root, fall), D64_TWO), x)
    var power = dsub(dsub(b, a), D64_ONE)
    var xt = dmul(x, t)
    var share = ddiv(t, dadd(D64_ONE, t))
    # minus the second derivative at the maximum is (x t^2 + a) / (1 + t)
    var bend = dadd(dmul(xt, share), ddiv(a, dadd(D64_ONE, t)))
    var h = dmin(_QUARTER, ddiv(_0_7, dsqrt(bend)))
    var total = D64_ONE
    for side in range(2):  # small-loop(the two sides of the maximum)
        for i in range(1, _NODES_MAX):  # small-loop(the nodes of one scalar: some hundreds)
            var step = dmul(h, dfrom_int(i))
            if side == 1:
                step = dneg(step)
            var rise = sd_expm1(step)
            var level = dsub(dmul(a, step), dmul(xt, rise))
            # log((1 + t exp(step)) / (1 + t)): far to the left as the logarithm of its two positive parts
            var ratio: D64
            if dlt(rise, dneg(D64_HALF)):
                ratio = dlog(dadd(ddiv(D64_ONE, dadd(D64_ONE, t)), dmul(share, dexp(step))))
            else:
                ratio = sd_log1p_core(dmul(share, rise))
            level = dadd(level, dmul(power, ratio))
            var part = dexp(level)
            total = dadd(total, part)
            if dle(part, dmul(total, _TERM_STOP)):
                break
    var peak = dadd(dsub(dmul(a, dlog(t)), xt), dmul(power, sd_log1p_core(t)))
    var value = dmul(h, total)
    if dle(a, _100):
        return SIMD[DType.uint64, 2](dmul(value, sx_rgamma(a)), peak)
    return SIMD[DType.uint64, 2](value, dsub(peak, sd_gammaln_pub(a)))


def sx_hyperu(a: D64, b: D64, x: D64) -> D64:
    """Tricomi's U(a, b, x) of x >= 0: at 0 Gamma(1 - b) / Gamma(a - b + 1) for b < 1, +inf for b > 1 (SciPy's value) and at
    b = 1 as the gammas give it; at +inf 0 for a > 0, else +inf. NaN for x < 0, an infinite parameter and NaN."""
    if disnan(a) or disnan(b) or disnan(x) or _sd_is_inf(a) or _sd_is_inf(b) or dlt(x, D64_ZERO):
        return D64_NAN
    if deq(a, D64_ZERO):
        return D64_ONE
    if deq(x, D64_ZERO):
        if dgt(b, D64_ONE) and not _is_pole(a):
            return D64_INF
        return sx_poch(dadd(dsub(D64_ONE, b), a), dneg(a))
    if x == D64_INF:
        return D64_ZERO if dgt(a, D64_ZERO) else D64_INF
    if dge(a, D64_ONE):
        var plain = _tricomi_integral(a, b, x)
        return hy_times_exp(plain[0], plain[1])
    # U(s - 1) = (x + 2 s - b) U(s) - s (s - b + 1) U(s + 1), from s in [1, 2), or from U(0) = 1 to a polynomial
    var polynomial = _is_pole(a)
    if dlt(a, dneg(_MILLION)):
        return D64_NAN
    var steps = dto_int(dneg(a)) if polynomial else dceil_int(dsub(D64_ONE, a))
    var s = dadd(a, dfrom_int(steps))
    var value = D64_ONE
    var above = D64_ZERO
    var e = D64_ZERO
    if not polynomial:
        var here = _tricomi_integral(s, b, x)
        var next = _tricomi_integral(dadd(s, D64_ONE), b, x)
        value = here[0]
        e = here[1]
        above = hy_times_exp(next[0], dsub(next[1], e))
    for i in range(steps):  # small-loop(the steps in a of one scalar: at most 10^6)
        var at = dsub(s, dfrom_int(i))
        var grown = dmul(dadd(x, dsub(dmul(D64_TWO, at), b)), value)
        var below = dsub(grown, dmul(dmul(at, dadd(dsub(at, b), D64_ONE)), above))
        above = value
        value = below
        if dgt(dabs(value), _PAST):
            above = dmul(above, _DOWN)
            value = dmul(value, _DOWN)
            e = dadd(e, _LOG_SCALE)
    return hy_times_exp(value, e)
