# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ERROR-FUNCTION FAMILY BEYOND erf AND erfc, over binary64 words (lane w744, 2026-12-23): the inverses, the scaled and
the imaginary error function, Dawson's integral, the Faddeeva function, Voigt's profile and the Fresnel integrals, one
body each for the host loop and every kernel.

  erfinv, erfcinv   AS 241's normal quantile (core/special_d64.mojo `sd_ndtri_central`, `sd_ndtri_tail`), entered with
                    q = p - 1/2 and the tail made from the argument itself, so neither a small y nor a tail near 1 loses
                    a digit
  erfcx             exp(x^2) erfc(x) below 1.25; from there exp(-0.5625 + R / S) / x, fdlibm's erfc tail without its
                    exponential (`sd_erf_tail_ratio`)
  erfi, dawsn       S(x) = sum_k x^(2k+1) / (k! (2k+1)), every term positive: erfi = 2 S / sqrt(pi),
                    D(x) = exp(-x^2) S(x) below 6.25; from there D's asymptotic series, whose smallest term is e^-39
  wofz              THE TRAPEZOIDAL RULE. For y > 0, w(z) = (2 i z / pi) int_0^inf exp(-t^2) / (z^2 - t^2) dt, the integral
                    taken as h times the sum over equally spaced nodes; the pole at t = z, inside the strip where the sum
                    converges when y < pi / h, adds 2 exp(-z^2) / (1 -+ exp(-2 pi i z / h)) (- for the nodes k h, + for the
                    nodes (k + 1/2) h; M. Al Azah and S. N. Chandler-Wilde, SIAM J. Numer. Anal. 59 (2021) 2346). The set
                    of nodes farther from x is used, so no term comes near its pole. h = 15/32: the error of the rule is
                    exp(-(pi / h)^2) = e^-45 and fourteen nodes reach exp(-t^2) = e^-40.
                    The real and the imaginary part are summed as x and y times sums, so a small one keeps its digits.
  voigt_profile     Re w at (x + i gamma) / (sigma sqrt 2)
  fresnel           the power series below 1.5, else C + i S = (1 + i) / 2 (1 - exp(i pi x^2 / 2) w((1 + i) sqrt(pi) x / 2))

exp(+-x^2) is taken as exp(z^2) exp((x - z)(x + z)), z = x with its low word cleared (z^2 is exact), as fdlibm's erfc does.
THE CAPS. Every loop is over the terms of one scalar and bounded: S(x) at 200 terms (some 115 at 6.25, its largest x), D's
asymptotic series at 60, the odd series at 24, the Fresnel series at 40, the rule at its fourteen nodes. Each stops by its
own test before its cap; at a cap the sum reached would be answered. No state, no allocation, no launch.
"""
from std.memory import bitcast
from std.sys.info import is_apple_gpu
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dfma,
    disnan, dlt, dle, dgt, dge, deq, dneg, dabs, dmax, dfloor, dfrom_int,
)
from core.d64_math import D64_PI, dsinpi, dcospi
from core.special_d64 import sd_erfc, sd_erf_tail_ratio, sd_ndtri_central, sd_ndtri_tail, sd_ndtri_is_central

comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime _SQRT_PI = bitcast[DType.uint64](Float64(1.7724538509055159))
comptime _SQRT_2PI = bitcast[DType.uint64](Float64(2.5066282746310002))
comptime _HALF_SQRT_PI = bitcast[DType.uint64](Float64(0.8862269254527579))
comptime _TWO_OVER_SQRT_PI = bitcast[DType.uint64](Float64(1.1283791670955126))
comptime _ONE_OVER_PI = bitcast[DType.uint64](Float64(0.3183098861837907))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _C0P5625 = bitcast[DType.uint64](Float64(0.5625))
#: exp(x^2) is above the largest float64 from 26.65 on; 2 exp(x^2) from 26.63 on
comptime _EXP_SQUARE_MAX = bitcast[DType.uint64](Float64(26.7))
comptime _DAWSON_SPLIT = bitcast[DType.uint64](Float64(6.25))
comptime _FRESNEL_SPLIT = bitcast[DType.uint64](Float64(1.5))
#: past it x^2 / 2 has no fractional part to speak of and 1 / (pi x) is below the last place of 1/2
comptime _FRESNEL_FAR = bitcast[DType.uint64](Float64(1.0e17))
#: 2^-55: a positive term this far below the sum adds nothing to it
comptime _TERM_STOP = UInt64(0x3C80000000000000)
#: past it w(z) is i / (sqrt(pi) z) to the last place (the next term is 1 / (2 z^2))
comptime _W_FAR = bitcast[DType.uint64](Float64(1.0e8))
#: the rule's step h = 15/32 and what it fixes, so that no element forms them: exp(-h^2 / 4), exp(-h^2), exp(-2 h^2) and
#: exp(-3 h^2), h^2 = 225 / 1024 (by hand: the first by its series in 225 / 4096, the others its powers 4, 8 and 12);
#: pi / h = 32 pi / 15 and 2 h / pi = 15 / (16 pi)
comptime _W_H = bitcast[DType.uint64](Float64(0.46875))
comptime _W_E1 = bitcast[DType.uint64](Float64(0.94654985129815966))
comptime _W_E4 = bitcast[DType.uint64](Float64(0.80273826670042042))
comptime _W_E8 = bitcast[DType.uint64](Float64(0.64438872482519531))
comptime _W_E12 = bitcast[DType.uint64](Float64(0.51727548804747145))
comptime _W_PI_OVER_H = bitcast[DType.uint64](Float64(6.7020643276582256))
comptime _W_2H_OVER_PI = bitcast[DType.uint64](Float64(0.29841551829730375))
comptime _W_NODES = 14
comptime _QUARTER = bitcast[DType.uint64](Float64(0.25))
comptime _THREE_QUARTERS = bitcast[DType.uint64](Float64(0.75))


@always_inline
def _signed(x: D64, negative: Bool) -> D64:
    return dneg(x) if negative else x


@always_inline
def _high(x: D64) -> D64:
    """x with its low word cleared: 21 significant bits, so its square is exact."""
    return x & UInt64(0xFFFFFFFF00000000)


@always_inline
def _exp_neg_square(x: D64) -> D64:
    """exp(-x^2) (module note)."""
    var z = _high(x)
    return dmul(dexp(dneg(dmul(z, z))), dexp(dneg(dmul(dsub(x, z), dadd(x, z)))))


@always_inline
def _exp_half_square(x: D64) -> D64:
    """exp(x^2 / 2): its square is exp(x^2), so a factor between the two halves keeps the product in range."""
    var z = _high(x)
    return dmul(dexp(dmul(D64_HALF, dmul(z, z))), dexp(dmul(D64_HALF, dmul(dsub(x, z), dadd(x, z)))))


# ---------------------------------------------------------------- the inverses


def sx_erfinv(y: D64) -> D64:
    """x with erf(x) = y: the normal quantile of (1 + y) / 2 over sqrt 2. +-inf at +-1, NaN outside and for NaN."""
    if disnan(y) or dgt(dabs(y), D64_ONE):
        return D64_NAN
    var negative = dlt(y, D64_ZERO)
    if deq(dabs(y), D64_ONE):
        return D64_NEG_INF if negative else D64_INF
    var q = dmul(D64_HALF, y)
    if sd_ndtri_is_central(q):
        return ddiv(sd_ndtri_central(q), _SQRT2)
    return ddiv(sd_ndtri_tail(dmul(D64_HALF, dsub(D64_ONE, dabs(y))), negative), _SQRT2)


def sx_erfcinv(y: D64) -> D64:
    """x with erfc(x) = y: minus the normal quantile of y / 2 over sqrt 2. +inf at 0, -inf at 2, NaN outside and for
    NaN."""
    if disnan(y) or dlt(y, D64_ZERO) or dgt(y, D64_TWO):
        return D64_NAN
    if deq(y, D64_ZERO):
        return D64_INF
    if deq(y, D64_TWO):
        return D64_NEG_INF
    var q = dmul(D64_HALF, dsub(D64_ONE, y))
    if sd_ndtri_is_central(q):
        return ddiv(sd_ndtri_central(q), _SQRT2)
    var negative = dlt(q, D64_ZERO)
    var tail = dmul(D64_HALF, dsub(D64_TWO, y) if negative else y)
    return ddiv(sd_ndtri_tail(tail, negative), _SQRT2)


# ---------------------------------------------------------------- erfcx, erfi, Dawson


def _erfcx_pos(x: D64) -> D64:
    """exp(x^2) erfc(x) for a finite x >= 0."""
    var ix = Int(x >> 32)
    if ix < 0x3FF40000:  # x < 1.25
        var half = _exp_half_square(x)
        return dmul(dmul(sd_erfc(x), half), half)
    return ddiv(dexp(dsub(sd_erf_tail_ratio(x, ix, 0x4006DB6D), _C0P5625)), x)


def sx_erfcx(x: D64) -> D64:
    """The scaled complementary error function exp(x^2) erfc(x): 0 at +inf, +inf at -inf and where it overflows (below
    -26.63), NaN for NaN."""
    comptime if is_apple_gpu():
        return _erfcx_form[True](x)
    else:
        return _erfcx_form[False](x)


@always_inline
def _erfcx_form[ONE_SITE: Bool](x: D64) -> D64:
    """`sx_erfcx`'s body, `_erfcx_side`, called as an Apple kernel calls it (ONE_SITE: once, the side of 0 a run-time word) or as
    every other column does (once a side with the word written out). The two are the same words:
    checks/native_tests/one_site_forms.mojo runs both on the host and compares them."""
    if disnan(x):
        return D64_NAN
    if x == D64_INF:
        return D64_ZERO
    comptime if ONE_SITE:
        return _erfcx_side(dabs(x), not dge(x, D64_ZERO))
    else:
        if dge(x, D64_ZERO):
            return _erfcx_side(dabs(x), False)
        return _erfcx_side(dabs(x), True)


@always_inline
def _erfcx_side(ax: D64, below: Bool) -> D64:
    """exp(x^2) erfc(x) from ax = |x| and the side of 0, ONE BODY (lane w961; lane w953 had written the Apple kernel's statements
    beside the other columns'): `_erfcx_pos` at ax itself, or below 0 (where it overflows past 26.63: +inf) 2 exp(x^2) less
    it. `_erfcx_pos` stands at one site ahead of the side's branch (the Mojo compiler's Metal path inlines every call:
    core/tails_d64.mojo's note at its imports; the two sides each named it, some 26,000 instructions a site). `below` is a
    compile-time word everywhere but in an Apple kernel, where each call folds to its side's statements."""
    if below and dgt(ax, _EXP_SQUARE_MAX):
        return D64_INF
    var beyond = _erfcx_pos(ax)
    if not below:
        return beyond
    var half = _exp_half_square(ax)
    return dsub(dmul(dmul(D64_TWO, half), half), beyond)


def _square_series(x: D64) -> D64:
    """S(x) of the module note, 0 <= x < 6.25 (at most some 115 terms: the term k is about 39^k / k!)."""
    var y = dmul(x, x)
    var term = x
    var total = x
    for k in range(1, 200):  # small-loop(the series' terms of one scalar)
        term = ddiv(dmul(term, y), dfrom_int(k))
        var add = ddiv(term, dfrom_int(2 * k + 1))
        total = dadd(total, add)
        if dle(add, dmul(total, _TERM_STOP)):
            break
    return total


def _dawson_far(x: D64) -> D64:
    """D(x) = (1 + 1/(2x^2) + 1 3/(2x^2)^2 + 1 3 5/(2x^2)^3 + ...) / (2 x) for x >= 6.25, to the smallest term."""
    var r = ddiv(D64_HALF, dmul(x, x))
    var term = D64_ONE
    var total = D64_ONE
    for k in range(1, 60):  # small-loop(the series' terms of one scalar)
        var next = dmul(dmul(term, dfrom_int(2 * k - 1)), r)
        if dge(next, term) or dle(next, _TERM_STOP):
            break
        total = dadd(total, next)
        term = next
    return ddiv(total, dmul(D64_TWO, x))


def sx_dawsn(x: D64) -> D64:
    """Dawson's integral exp(-x^2) int_0^x exp(t^2) dt, odd; 0 at +-inf, NaN for NaN."""
    if disnan(x):
        return D64_NAN
    var ax = dabs(x)
    var negative = dlt(x, D64_ZERO)
    if dlt(ax, _DAWSON_SPLIT):
        return _signed(dmul(_exp_neg_square(ax), _square_series(ax)), negative)
    return _signed(_dawson_far(ax), negative)


def sx_erfi(x: D64) -> D64:
    """The imaginary error function -i erf(i x) = 2 / sqrt(pi) int_0^x exp(t^2) dt, odd; +-inf where it overflows (past
    26.64), NaN for NaN."""
    if disnan(x):
        return D64_NAN
    var ax = dabs(x)
    var negative = dlt(x, D64_ZERO)
    if dlt(ax, _DAWSON_SPLIT):
        return _signed(dmul(_TWO_OVER_SQRT_PI, _square_series(ax)), negative)
    if dgt(ax, _EXP_SQUARE_MAX):
        return _signed(D64_INF, negative)
    var half = _exp_half_square(ax)
    return _signed(dmul(dmul(dmul(_TWO_OVER_SQRT_PI, _dawson_far(ax)), half), half), negative)


# ---------------------------------------------------------------- the Faddeeva function


@always_inline
def _times(a: D64, b: D64) -> D64:
    """a b, and 0 where b is 0 whatever a is (an infinite scale of a vanishing sine)."""
    return D64_ZERO if deq(b, D64_ZERO) else dmul(a, b)


def _exp_neg_z_square(x: D64, y: D64) -> SIMD[DType.uint64, 2]:
    """exp(-z^2) = exp((y - x)(y + x)) (cos(2 x y) - i sin(2 x y))."""
    var scale = dexp(dmul(dsub(y, x), dadd(y, x)))
    if deq(scale, D64_ZERO):
        return SIMD[DType.uint64, 2](D64_ZERO, D64_ZERO)
    var turns = _times(dmul(y, _ONE_OVER_PI), dmul(D64_TWO, x))  # 0 on the imaginary axis, however far out
    return SIMD[DType.uint64, 2](_times(scale, dcospi(turns)), dneg(_times(scale, dsinpi(turns))))


def sx_exp_neg_square_times(x: D64, y: D64, w: SIMD[DType.uint64, 2]) -> SIMD[DType.uint64, 2]:
    """exp(-z^2) w, z = x + i y: the turn first and then the size in two halves, so that a product inside float64's range is met
    where exp(-z^2) alone is not, and one past it is an infinity in each part and no difference of two."""
    var half = dexp(dmul(D64_HALF, dmul(dsub(y, x), dadd(y, x))))
    if deq(half, D64_ZERO):
        return SIMD[DType.uint64, 2](D64_ZERO, D64_ZERO)
    var turns = _times(dmul(y, _ONE_OVER_PI), dmul(D64_TWO, x))
    var c = dcospi(turns)
    var s = dneg(dsinpi(turns))
    var re = dsub(dmul(c, w[0]), dmul(s, w[1]))
    var im = dadd(dmul(c, w[1]), dmul(s, w[0]))
    return SIMD[DType.uint64, 2](_times(half, _times(half, re)), _times(half, _times(half, im)))


def _w_upper(x: D64, y: D64) -> SIMD[DType.uint64, 2]:
    """(Re, Im) of w(x + i y) for x >= 0, y >= 0 (module note)."""
    var m = dmax(x, y)
    if dge(m, _W_FAR):
        if m == D64_INF:
            return SIMD[DType.uint64, 2](D64_ZERO, D64_ZERO)
        var a = ddiv(x, m)
        var b = ddiv(y, m)
        var d = dmul(_SQRT_PI, dadd(dmul(a, a), dmul(b, b)))
        return SIMD[DType.uint64, 2](ddiv(ddiv(b, d), m), ddiv(ddiv(a, d), m))
    var inside = dlt(y, _W_PI_OVER_H)
    var u = ddiv(x, _W_H)
    var f = dsub(u, dfloor(u))
    # the nodes k h when x is nearer the middle between two of them; else, and above the strip, the nodes (k + 1/2) h
    var whole = inside and dge(f, _QUARTER) and dle(f, _THREE_QUARTERS)
    var y2 = dmul(y, y)
    var x2 = dmul(x, x)
    var r2 = dadd(x2, y2)
    var cross = dmul(dmul(D64_TWO, x), y)
    var cross2 = dmul(cross, cross)
    # exp(-t^2) at the first node, the ratio to the next, and the ratio of the ratios, exp(-2 h^2)
    var weight = _W_E4 if whole else _W_E1
    var ratio = _W_E12 if whole else _W_E8
    var node = _W_H if whole else dmul(D64_HALF, _W_H)
    var re = D64_ZERO
    var im = D64_ZERO
    for _ in range(_W_NODES):  # small-loop(the rule's fourteen nodes)
        var near = dmul(dsub(x, node), dadd(x, node))
        var a = dsub(near, y2)
        var share = ddiv(weight, dadd(dmul(a, a), cross2))
        re = dadd(re, dmul(share, dadd(r2, dmul(node, node))))
        im = dadd(im, dmul(share, dadd(near, y2)))
        weight = dmul(weight, ratio)
        ratio = dmul(ratio, _W_E8)
        node = dadd(node, _W_H)
    if whole:
        # the node t = 0, half a weight of the full line's: (i h / pi) / z
        var half = ddiv(D64_HALF, r2)
        re = dadd(re, half)
        im = dadd(im, half)
    re = dmul(dmul(_W_2H_OVER_PI, y), re)
    im = dmul(dmul(_W_2H_OVER_PI, x), im)
    if not inside:
        return SIMD[DType.uint64, 2](re, im)
    # the pole: 2 exp(-z^2) / (1 -+ G), G = exp(-2 pi i z / h) = exp(2 pi y / h) (cos(2 pi u) - i sin(2 pi u))
    var top = _exp_neg_z_square(x, y)
    if deq(top[0], D64_ZERO) and deq(top[1], D64_ZERO):
        return SIMD[DType.uint64, 2](re, im)
    var turns = dmul(D64_TWO, u)
    var grow = dexp(dmul(dmul(D64_TWO, _W_PI_OVER_H), y))
    var gr = dmul(grow, dcospi(turns))
    var gi = dneg(dmul(grow, dsinpi(turns)))
    if whole:
        gr = dneg(gr)
        gi = dneg(gi)
    var dr = dadd(D64_ONE, gr)
    var size = dadd(dmul(dr, dr), dmul(gi, gi))
    var pr = dadd(dmul(top[0], dr), dmul(top[1], gi))
    var pi = dsub(dmul(top[1], dr), dmul(top[0], gi))
    return SIMD[DType.uint64, 2](
        dadd(re, ddiv(dmul(D64_TWO, pr), size)), dadd(im, ddiv(dmul(D64_TWO, pi), size)),
    )


def sx_wofz(x: D64, y: D64) -> SIMD[DType.uint64, 2]:
    """(Re, Im) of the Faddeeva function w(z) = exp(-z^2) erfc(-i z), z = x + i y: the upper half plane above, w(-conj z)
    = conj w(z) for x < 0, and w(z) = 2 exp(-z^2) - w(-z) below the real axis, where it overflows as exp(y^2 - x^2) does.
    NaN for a NaN part."""
    if disnan(x) or disnan(y):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var ax = dabs(x)
    if dge(y, D64_ZERO):
        var w = _w_upper(ax, dabs(y))
        return SIMD[DType.uint64, 2](w[0], _signed(w[1], dlt(x, D64_ZERO)))
    var w = _w_upper(ax, dabs(y))
    var top = _exp_neg_z_square(x, y)
    # -z = -x + i |y|: its real part is below 0 where x is above
    return SIMD[DType.uint64, 2](
        dsub(dmul(D64_TWO, top[0]), w[0]), dsub(dmul(D64_TWO, top[1]), _signed(w[1], dgt(x, D64_ZERO))),
    )


# erfcx, Dawson's integral and erfi of a complex argument z = x + i y (lane w744a), each made of w. The accuracy is that
# of the value as a whole: a part far smaller than the other carries the other's rounding (the results are complex64).


def sx_erfcx_complex(x: D64, y: D64) -> SIMD[DType.uint64, 2]:
    """erfcx(z) = exp(z^2) erfc(z) = w(i z)."""
    return sx_wofz(dneg(y), x)


def _odd_series(x: D64, y: D64, dawson: Bool) -> SIMD[DType.uint64, 2]:
    """For |z| < 1/2, where the closed forms cancel: D(z) = sum_k (-2 z^2)^k z / (2k + 1)!! (`dawson`), or
    S(z) = sum_k z^(2k+1) / (k! (2k + 1))."""
    var sr = dmul(dsub(x, y), dadd(x, y))
    var si = dmul(dmul(D64_TWO, x), y)
    if dawson:
        sr = dmul(dneg(D64_TWO), sr)
        si = dmul(dneg(D64_TWO), si)
    var tr = x
    var ti = y
    var re = x
    var im = y
    for k in range(1, 24):  # small-loop(the series' terms of one scalar: under twenty at |z| = 1/2)
        var by = dfrom_int(2 * k + 1 if dawson else k)
        var next = ddiv(dsub(dmul(tr, sr), dmul(ti, si)), by)
        ti = ddiv(dadd(dmul(tr, si), dmul(ti, sr)), by)
        tr = next
        var share = D64_ONE if dawson else dfrom_int(2 * k + 1)
        var ar = ddiv(tr, share)
        var ai = ddiv(ti, share)
        re = dadd(re, ar)
        im = dadd(im, ai)
        if dle(dadd(dabs(ar), dabs(ai)), dmul(dadd(dabs(re), dabs(im)), _TERM_STOP)):
            break
    return SIMD[DType.uint64, 2](re, im)


@always_inline
def _is_small(x: D64, y: D64) -> Bool:
    """|z| < 1/2."""
    return dlt(dadd(dmul(x, x), dmul(y, y)), _QUARTER)


def sx_dawsn_complex(x: D64, y: D64) -> SIMD[DType.uint64, 2]:
    """D(z) = i sqrt(pi) / 2 (exp(-z^2) - w(z)) for y >= 0, -D(-z) below."""
    if disnan(x) or disnan(y):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    if _is_small(x, y):
        return _odd_series(x, y, True)
    var below = dlt(y, D64_ZERO)
    var a = _signed(x, below)
    var b = dabs(y)
    var top = _exp_neg_z_square(a, b)
    var w = sx_wofz(a, b)
    return SIMD[DType.uint64, 2](
        _signed(dmul(_HALF_SQRT_PI, dsub(w[1], top[1])), below), _signed(dmul(_HALF_SQRT_PI, dsub(top[0], w[0])), below),
    )


def sx_erfi_complex(x: D64, y: D64) -> SIMD[DType.uint64, 2]:
    """erfi(z) = -i erf(i z) = i (exp(z^2) w(-z) - 1) for y <= 0, -erfi(-z) above."""
    if disnan(x) or disnan(y):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    if deq(y, D64_ZERO):
        return SIMD[DType.uint64, 2](sx_erfi(x), y)
    if _is_small(x, y):
        var s = _odd_series(x, y, False)
        return SIMD[DType.uint64, 2](dmul(_TWO_OVER_SQRT_PI, s[0]), dmul(_TWO_OVER_SQRT_PI, s[1]))
    var above = dgt(y, D64_ZERO)
    var a = _signed(x, above)
    var b = dneg(dabs(y))
    # exp(z^2) = exp(-(i z)^2), i z = -b + i a
    var part = sx_exp_neg_square_times(dneg(b), a, sx_wofz(dneg(a), dneg(b)))
    # i (part - 1)
    return SIMD[DType.uint64, 2](_signed(dneg(part[1]), above), _signed(dsub(part[0], D64_ONE), above))


def sx_voigt_profile(x: D64, sigma: D64, gamma: D64) -> D64:
    """Voigt's profile, the convolution of a normal density of standard deviation sigma with a Cauchy density of half
    width gamma: Re w((x + i gamma) / (sigma sqrt 2)) / (sigma sqrt(2 pi)); at sigma = 0 the Cauchy density, at gamma = 0
    the normal one, at both the unit mass at 0 (+inf there, 0 elsewhere). NaN for NaN."""
    if disnan(x) or disnan(sigma) or disnan(gamma):
        return D64_NAN
    if deq(sigma, D64_ZERO):
        if deq(gamma, D64_ZERO):
            return D64_INF if deq(x, D64_ZERO) else D64_ZERO
        return ddiv(ddiv(gamma, D64_PI), dadd(dmul(x, x), dmul(gamma, gamma)))
    var u = ddiv(ddiv(x, sigma), _SQRT2)
    var height: D64
    if deq(gamma, D64_ZERO):
        height = _exp_neg_square(dabs(u))
    else:
        height = sx_wofz(u, ddiv(ddiv(gamma, sigma), _SQRT2))[0]
    return ddiv(ddiv(height, sigma), _SQRT_2PI)


# ---------------------------------------------------------------- the Fresnel integrals


def _fresnel_series(x: D64) -> SIMD[DType.uint64, 2]:
    """(S, C) for 0 <= x < 1.5: with t = pi x^2 / 2, x t^j / (j! (2 j + 1)) goes to C for an even j and to S for an odd
    one, the signs of each alternating."""
    var t = dmul(_HALF_PI, dmul(x, x))
    var power = x
    var s = D64_ZERO
    var c = x
    for j in range(1, 40):  # small-loop(the series' terms of one scalar: t is at most 3.54)
        power = ddiv(dmul(power, t), dfrom_int(j))
        var term = ddiv(power, dfrom_int(2 * j + 1))
        var turn = j & 3
        if turn == 0:
            c = dadd(c, term)
        elif turn == 1:
            s = dadd(s, term)
        elif turn == 2:
            c = dsub(c, term)
        else:
            s = dsub(s, term)
        if dle(term, dmul(s, _TERM_STOP)):
            break
    return SIMD[DType.uint64, 2](s, c)


def sx_fresnel(x: D64) -> SIMD[DType.uint64, 2]:
    """The Fresnel integrals (S, C) = (int_0^x sin(pi t^2 / 2) dt, int_0^x cos(pi t^2 / 2) dt), odd; +-1/2 at +-inf, NaN
    for NaN."""
    if disnan(x):
        return SIMD[DType.uint64, 2](D64_NAN, D64_NAN)
    var ax = dabs(x)
    var negative = dlt(x, D64_ZERO)
    if dlt(ax, _FRESNEL_SPLIT):
        var small = _fresnel_series(ax)
        return SIMD[DType.uint64, 2](_signed(small[0], negative), _signed(small[1], negative))
    if dgt(ax, _FRESNEL_FAR):
        return SIMD[DType.uint64, 2](_signed(D64_HALF, negative), _signed(D64_HALF, negative))
    # x^2 / 2 half turns, with the rounding of the square put back after its whole turns are dropped
    var square = dmul(ax, ax)
    var lost = dfma(ax, ax, dneg(square))
    var half = dmul(D64_HALF, square)
    var turns = dadd(dsub(half, dmul(D64_TWO, dfloor(dmul(D64_HALF, half)))), dmul(D64_HALF, lost))
    var c = dcospi(turns)
    var s = dsinpi(turns)
    var a = dmul(_HALF_SQRT_PI, ax)
    var w = _w_upper(a, a)
    var pr = dsub(D64_ONE, dsub(dmul(c, w[0]), dmul(s, w[1])))
    var pi = dadd(dmul(c, w[1]), dmul(s, w[0]))
    return SIMD[DType.uint64, 2](
        _signed(dmul(D64_HALF, dsub(pr, pi)), negative), _signed(dmul(D64_HALF, dadd(pr, pi)), negative),
    )
