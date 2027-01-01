# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MOMENTS AND ENTROPIES OF EVERY FURTHER CONTINUOUS LAW BY ITS ROW NUMBER (lane w803, 2026-12-23): `law_stat` (mean,
variance, skewness, excess kurtosis), `law_raw_moment` (E (loc + scale z)^n) and `law_entropy`. A row of core/contin_d64.mojo is
core/contin_moments.mojo's; the rows of core/contin_laws.mojo are here.

CLOSED FORMS where the law has one that keeps its digits (SciPy's `_stats` and `_entropy`, and the gamma law's entropy
carried through a power). ELSEWHERE one rule: the mean of g(x) is the integral of g(x(p)) over the probability p, x(p) the law's
own quantile, each half measured from its own tail by the tanh-sinh rule p = p0 + (p1 - p0) s, s = 1 / (1 + e^(-pi sinh t)), at
the 150 nodes t = j / 16, -97 <= j <= 52 (`quantile_node`, the summaries' expect takes the same nodes). In t the integrand is
analytic for |Im t| < 1.1, so the rule errs by e^(-2 pi 1.1 16) of its size; left out is p below 1e-293 of the range, where a
tail p^(-1 / b) holds 1e-293^(1 - k / b) of the k-th moment: below 1e-14 while k is not within a twentieth of b, and within a
tenth of it the closed raw moments are taken (`_near_end`). A central moment is the mean of (x - mean)^k, never a difference of raw ones. The piece is cut where a law's quantile has a corner
(`law_corner`: crystalball, laplace_asymmetric, trapezoid).

WHERE A MOMENT DOES NOT EXIST (`_reach`: the order each tail's moments end at): core/contin_moments.mojo's rule: +inf where
the positive side alone diverges, or either side at an even order, -inf where the negative side alone does at an odd one, NaN
where both do; a skewness or kurtosis whose own moment is not finite is NaN.

No state, no allocation, no launch.
"""
from std.memory import bitcast
from std.sys import is_defined
from core.contin_d64 import CONT_COUNT, CONT_INVGAUSS, CONT_LOGNORM, CONT_VONMISES
from core.contin_laws import (
    LAW_ALPHA, LAW_ANGLIT, LAW_ARCSINE, LAW_BETAPRIME, LAW_BRADFORD, LAW_BURR, LAW_BURR12, LAW_COSINE, LAW_CRYSTALBALL,
    LAW_DGAMMA, LAW_DWEIBULL, LAW_ERLANG, LAW_EXPONNORM, LAW_FATIGUELIFE, LAW_FOLDCAUCHY, LAW_FOLDNORM, LAW_GENGAMMA,
    LAW_GENHALFLOGISTIC, LAW_GENLOGISTIC, LAW_GENNORM, LAW_GIBRAT, LAW_HALFGENNORM, LAW_HALFLOGISTIC, LAW_HYPSECANT,
    LAW_INVWEIBULL, LAW_JF_SKEW_T, LAW_KAPPA3, LAW_KAPPA4, LAW_LAPLACE_ASYMMETRIC, LAW_LEVY, LAW_LEVY_L, LAW_LOGUNIFORM,
    LAW_LOMAX, LAW_MIELKE, LAW_MOYAL, LAW_NAKAGAMI, LAW_PEARSON3, LAW_RDIST, LAW_RECIPINVGAUSS, LAW_REL_BREITWIGNER,
    LAW_SEMICIRCULAR, LAW_SKEWCAUCHY, LAW_TRAPEZOID, LAW_TRUNCEXPON, LAW_TRUNCPARETO, LAW_TUKEYLAMBDA, LAW_VONMISES_LINE,
    LAW_WALD, LAW_WRAPCAUCHY, _PEARSON_NORMAL, _exponnorm_part, _crystal_tail_mass, _crystal_whole, _trapezoid_height, is_power_law,
    _burr_shapes, law_log_quantile, law_log_shape, law_logpdf_at, law_quantile,
)
from core.contin_laws import (  # lane w808
    LAW_DPARETO_LOGNORM, LAW_GAUSSHYPER, LAW_GENHYPERBOLIC, LAW_INTEGRAL_FIRST, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO, LAW_LANDAU,
    LAW_LEVY_STABLE, LAW_NORMINVGAUSS, LAW_STUDENTIZED_RANGE, integral_place, law_lower, law_upper,
)
from core.contin_laws import breit_entropy, breit_mean, breit_var  # lane w866
from core.contin_laws_integral import LT_GAUSS_LOWER, _line_end  # lane w866
from core.contin_laws_integral import (
    LinePeak, _mix_root, pareto_lognorm_log_density, range_raw_moment, stable_logpdf, stable_zeta,
)
from core.quantile_nodes import QUANTILE_HIGH, QUANTILE_LOW, quantile_node
from core.special_dist_d64 import gl16_at
from core.contin_moments import (
    CONT_MEAN, CONT_SKEW, CONT_VAR, _excess, _ipow, _over_three_halves, cont_entropy, cont_raw_moment, cont_stat,
    d_entropy_g, log_moments_part, stat_of_logs,
)
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dsqrt, dneg, dabs, deq, dge, dgt, dle, dlt, disnan, dfrom_int, dto_int, dmax, dmin,
)
from core.special_d64 import (
    sd_digamma, sd_erf, sd_expit, sd_expm1, sd_gammaln, sd_gammaln_pub, sd_log1mexp, sd_log1p, sd_ndtr, sd_softplus,
)
from core.tails_d64 import _q, d_log_beta, d_log_gamma_ratio, d_log_ndtr, d_norm_logpdf

comptime _PI = UInt64(0x400921FB54442D18)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)
comptime _LOG_SQRT_2PI = UInt64(0x3FED67F1C864BEB5)  # 0.91893853320467274178
comptime _LOG_PI = bitcast[DType.uint64](Float64(1.1447298858494002))
comptime _LOG_4PI = bitcast[DType.uint64](Float64(2.5310242469692907))
comptime _LOG_2PI = bitcast[DType.uint64](Float64(1.8378770664093453))
comptime _SQRT_2PI = bitcast[DType.uint64](Float64(2.5066282746310002))
comptime _SQRT2 = bitcast[DType.uint64](Float64(1.4142135623730951))
comptime _EULER = bitcast[DType.uint64](Float64(0.5772156649015329))
#: 28 sqrt(2) zeta(3) / pi^3, the skewness of the Moyal law
comptime _MOYAL_SKEW = bitcast[DType.uint64](Float64(1.535141590722906))
comptime _THREE = bitcast[DType.uint64](Float64(3.0))
comptime _FOUR = bitcast[DType.uint64](Float64(4.0))
comptime _SIX = bitcast[DType.uint64](Float64(6.0))
comptime _THREE_HALVES = bitcast[DType.uint64](Float64(1.5))
comptime _TEN = bitcast[DType.uint64](Float64(10.0))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime _SIXTEENTH = bitcast[DType.uint64](Float64(0.0625))
comptime _EIGHTH = bitcast[DType.uint64](Float64(0.125))
#: `power_rest`: a node's part of an integral below which what lies past it is not looked at, and the slope from which the integral
#: has no end
comptime REST_LEAST = bitcast[DType.uint64](Float64(1.0e-17))
comptime REST_ENDLESS = bitcast[DType.uint64](Float64(0.999999999999))
#: the nodes from the outermost to the one its slope is read against (a whole unit of t: 1e-293 to 1e-114)
comptime REST_APART = 16
comptime _E_18 = bitcast[DType.uint64](Float64(1.0e-18))
comptime P_LEAST = bitcast[DType.uint64](Float64(1.0e-300))
comptime _TENTH = bitcast[DType.uint64](Float64(0.1))
#: what the rule takes the mean of: (c0 + c1 x)^n, minus the log density, or (c0 + c1 (x - 1))^n of an `is_power_law` law, whose
#: large power makes it narrow about 1 (lane w831)
comptime _POWER = 0
comptime _ENTROPY = 1
comptime _FROM_ONE = 2


# ================================================================ the rule


@always_inline
def quantile_place(p0: D64, width: D64, s: D64) -> D64:
    """The probability p0 + width s, held above the end of the float64 range."""
    return dmax(P_LEAST, dadd(p0, dmul(width, s)))


def power_rest(slope: D64, lead: D64, first: Int) -> D64:
    """What the tanh-sinh rule's nodes below j = `first` (<= 0) add to the integral over a tail whose integrand goes there as
    s^-slope, slope < 1, in units of the integrand at the node s = e^lead: the sum over j < first of the node's weight times
    (s_j / s)^-slope, from s_j's logarithm, for s_j has left the float64 range (lane w834). A mean beside the order where it ends has
    much of itself there: half of lomax(1.001)'s. The terms rise while (1 - slope) pi cosh t < 1 and fall double exponentially after."""
    var fall = dsub(D64_ONE, slope)
    var head = dmul(slope, lead)
    var total = D64_ZERO
    for j in range(1 - first, 800):  # small-loop(the nodes: some seventy at 1 - slope = 1e-3, five hundred at 1e-12)
        var e = dexp(dmul(_SIXTEENTH, dfrom_int(j)))
        var back = ddiv(D64_ONE, e)
        var depth = dmul(_HALF_PI, dsub(e, back))
        var near = sd_log1p(dexp(dneg(depth)))  # s = 1 / (1 + e^depth): log s = -(depth + near), log(1 - s) = -near
        var term = dmul(dadd(e, back), dexp(dsub(dsub(head, dmul(fall, dadd(depth, near))), near)))
        total = dadd(total, term)
        if not dgt(term, dmul(_E_18, total)):
            break
    return total


@always_inline
def rest_slope(outer: D64, inner: D64, apart: D64) -> D64:
    """The slope of a tail's integrand from its values at two nodes, `apart` the logarithm of their probabilities' quotient (the inner
    one's over the outer one's); 0 where the values are of two signs or one is 0."""
    var quotient = ddiv(outer, inner)
    return ddiv(dlog(quotient), apart) if dgt(quotient, D64_ZERO) else D64_ZERO


def law_has_corner(dist: Int) -> Bool:
    """(compile time) The law's quantile has a corner inside (0, 1)."""
    return dist == LAW_CRYSTALBALL or dist == LAW_LAPLACE_ASYMMETRIC or dist == LAW_TRAPEZOID


@always_inline
def law_corner[DIST: Int, UPPER: Bool](k: Int, s1: D64, s2: D64) -> D64:
    """The lower (or UPPER) tail at corner k (0, 1) of the law's quantile, the smaller first; 0 for none."""
    comptime if DIST == LAW_CRYSTALBALL:
        if k == 1:
            return D64_ZERO
        var part = dmul(_SQRT_2PI, sd_ndtr(s1)) if UPPER else _crystal_tail_mass(s1, s2)
        return ddiv(part, _crystal_whole(s1, s2))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        if k == 1:
            return D64_ZERO
        var square = dmul(s1, s1)
        return ddiv(D64_ONE if UPPER else square, dadd(D64_ONE, square))
    elif DIST == LAW_TRAPEZOID:
        var half = dmul(D64_HALF, _trapezoid_height(s1, s2))
        var left = dmul(half, s1)
        var right = dmul(half, dsub(D64_ONE, s2))
        comptime if UPPER:
            return right if k == 0 else dsub(D64_ONE, left)
        else:
            return left if k == 0 else dsub(D64_ONE, right)
    else:
        return D64_ZERO


def _piece[DIST: Int, WHAT: Int, PAIR: Bool, UPPER: Bool](p0: D64, p1: D64, n: Int, c0: D64, c1: D64, s1: D64, s2: D64,
                                                         s3: D64, shape: D64) -> SIMD[DType.uint64, 2]:
    """The integral of (c0 + c1 x(p))^n, or of minus the log density at x(p), over [p0, p1] of the lower (or UPPER) tail, and
    for PAIR of the square beside it (n >= 2), at the rule's nodes."""
    var width = dsub(p1, p0)
    var total = D64_ZERO
    var square = D64_ZERO
    var mass = D64_ZERO
    for j in range(-QUANTILE_LOW, QUANTILE_HIGH + 1):  # small-loop(the rule's fixed nodes)
        var node = quantile_node(j)
        var weight = node[1]
        var x: D64
        comptime if WHAT == _FROM_ONE:
            x = sd_expm1(law_log_quantile[DIST, UPPER](quantile_place(p0, width, node[0]), s1, s2))
        else:
            x = law_quantile[DIST, UPPER](quantile_place(p0, width, node[0]), s1, s2, s3)
        mass = dadd(mass, weight)
        comptime if WHAT == _ENTROPY:
            var value = law_logpdf_at[DIST](x, s1, s2, s3, shape)
            if not deq(dabs(value), D64_INF):  # (a node rounded onto an end of the support adds nothing)
                total = dsub(total, dmul(weight, value))
        else:
            var f = dadd(c0, dmul(c1, x))
            comptime if PAIR:
                var f2 = dmul(f, f)
                square = dadd(square, dmul(weight, f2))
                total = dadd(total, dmul(weight, dmul(f2, _ipow(f, n - 2))))
            else:
                total = dadd(total, dmul(weight, _ipow(f, n)))
    var share = ddiv(width, mass)
    return SIMD[DType.uint64, 2](dmul(share, total), dmul(share, square))


@always_inline
def _half[DIST: Int, WHAT: Int, PAIR: Bool, UPPER: Bool](n: Int, c0: D64, c1: D64, s1: D64, s2: D64, s3: D64,
                                                        shape: D64) -> SIMD[DType.uint64, 2]:
    """`_piece` over a tail's [0, 1/2], cut at the law's corners."""
    comptime if law_has_corner(DIST):
        var at = D64_ZERO
        var total = D64_ZERO
        var square = D64_ZERO
        for k in range(3):  # small-loop(the pieces: at most three)
            var end = D64_HALF if k == 2 else law_corner[DIST, UPPER](k, s1, s2)
            if not (dgt(end, at) and not dgt(end, D64_HALF)):
                continue
            var part = _piece[DIST, WHAT, PAIR, UPPER](at, end, n, c0, c1, s1, s2, s3, shape)
            total = dadd(total, part[0])
            square = dadd(square, part[1])
            at = end
        return SIMD[DType.uint64, 2](total, square)
    else:
        return _piece[DIST, WHAT, PAIR, UPPER](D64_ZERO, D64_HALF, n, c0, c1, s1, s2, s3, shape)


@always_inline
def _rule[DIST: Int, WHAT: Int, PAIR: Bool](n: Int, c0: D64, c1: D64, s1: D64, s2: D64, s3: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 x)^n (and of the square), or the entropy: both halves of the probability."""
    var shape = law_log_shape[DIST](s1, s2, s3) if WHAT == _ENTROPY else D64_ZERO
    var low = _half[DIST, WHAT, PAIR, False](n, c0, c1, s1, s2, s3, shape)
    var high = _half[DIST, WHAT, PAIR, True](n, c0, c1, s1, s2, s3, shape)
    return SIMD[DType.uint64, 2](dadd(low[0], high[0]), dadd(low[1], high[1]))


# ================================================================ the rule over the density (lane w808)
#
# A row from LAW_INTEGRAL_FIRST on has a quantile that is a solved integral: its means are taken over the density instead, at the
# nodes of core/contin_laws.mojo `integral_place`'s variable w, where every such density falls at least as e^(-c |w|): the
# trapezoid rule from the peak outwards, over the sum of its own weights. irwinhall, ksone and kstwo are polynomials between
# the multiples of a step: they are taken piece by piece (`_cells`), 16 Gauss-Legendre nodes each, exact there up to degree 31.


def _by_cells(dist: Int) -> Bool:
    return dist == LAW_IRWINHALL or dist == LAW_KSONE or dist == LAW_KSTWO


@always_inline
def _taken[WHAT: Int](x: D64, lp: D64, n: Int, c0: D64, c1: D64) -> D64:
    comptime if WHAT == _ENTROPY:
        return D64_ZERO if deq(dabs(lp), D64_INF) else dneg(lp)
    else:
        return _ipow(dadd(c0, dmul(c1, x)), n)


def _cells[DIST: Int, WHAT: Int, PAIR: Bool](n: Int, c0: D64, c1: D64, s1: D64) -> SIMD[DType.uint64, 2]:
    """The means over the density's pieces; the first and the last, where it goes as a power of the distance to its end, by the
    tanh-sinh rule."""
    var lower = law_lower[DIST](s1, D64_ZERO, D64_ZERO)
    var upper = law_upper[DIST](s1, D64_ZERO, D64_ZERO)
    var count: Int
    var width: D64
    var root = dsqrt(s1)
    var fine = 0  # pieces of `fine_width` from 0 on, before those of `width` from `lower`
    var fine_width = D64_ZERO
    comptime if DIST == LAW_IRWINHALL:
        # cells of a whole number of units, at most half a deviation, over twelve deviations a side
        var units = max(1, dto_int(ddiv(root, dfrom_int(7))))
        count = (dto_int(dmin(s1, dfrom_int(1 << 40))) + units - 1) // units
        width = ddiv(s1, dfrom_int(count))
        if count > 100:
            var half = dmul(dfrom_int(4), root)
            lower = dsub(dmul(D64_HALF, s1), half)
            count = 100
            width = ddiv(half, dfrom_int(50))
    else:
        # steps of 1 / n (kstwo's of 1 / (2 n)), up to a hundred. For a larger n 40 pieces up to 7 / sqrt n (the rest: e^-98), and
        # sixteen steps of 1 / n before them: ksone's density jumps by 1 at 1 / n, turns at 2 / n and so on, a trace that falls as
        # e^(-2.09 n x) (the first zeros of z - 1 + e^-z), and kstwo's turns at the same places. (lane w841: kstwo's were left inside the
        # pieces: 1e-8 of the moments at n = 51 and 1e-10 at n = 140, where it has mass from its third step on. Its turns between two
        # steps, at an odd multiple of 1 / (2 n), are of twice the order and leave 1e-12)
        var steps = dsub(dmul(D64_TWO, s1), D64_ONE) if DIST == LAW_KSTWO else s1
        count = 100
        if dgt(steps, dfrom_int(count)):
            count = 40
            upper = dmin(D64_ONE, ddiv(dfrom_int(7), root))
            fine = 16
            fine_width = ddiv(D64_ONE, s1)
            lower = dmul(dfrom_int(fine), fine_width)
        else:
            count = dto_int(steps)
        width = ddiv(dsub(upper, lower), dfrom_int(count))
        count += fine
    var total = D64_ZERO
    var square = D64_ZERO
    var mass = D64_ZERO
    for k in range(count):  # small-loop(the pieces: at most a hundred)
        var wide = fine_width if k < fine else width
        var from_ = dmul(wide, dfrom_int(k)) if k < fine else dadd(lower, dmul(wide, dfrom_int(k - fine)))
        var ends = k == 0 or k == count - 1
        for j in range(-QUANTILE_LOW if ends else 0, QUANTILE_HIGH + 1 if ends else 16):  # small-loop(a rule's nodes)
            var share: D64
            var weight: D64
            if ends:
                var node = quantile_node(j)
                share = node[0]
                weight = ddiv(node[1], dfrom_int(32))  # (the weights' sum is 32 / pi)
                weight = dmul(weight, _PI)
            else:
                var gx = D64_ZERO
                var gw = D64_ZERO
                gl16_at(j // 2, gx, gw)
                share = dmul(D64_HALF, dadd(D64_ONE, gx if (j & 1) == 0 else dneg(gx)))
                weight = dmul(D64_HALF, gw)
            var x = dmin(upper, dadd(from_, dmul(wide, share)))
            var lp = law_logpdf_at[DIST](x, s1, D64_ZERO, D64_ZERO, D64_ZERO)
            var w = dmul(dmul(weight, wide), dexp(lp))
            mass = dadd(mass, w)
            var value = _taken[WHAT](x, lp, n, c0, c1)
            total = dadd(total, dmul(w, value))
            comptime if PAIR:
                var f = dadd(c0, dmul(c1, x))
                square = dadd(square, dmul(w, dmul(f, f)))
    return SIMD[DType.uint64, 2](ddiv(total, mass), ddiv(square, mass))


@always_inline
def _level[DIST: Int](w: D64, lower: D64, upper: D64, shape: D64, s1: D64, s2: D64, s3: D64,
                      s4: D64) -> SIMD[DType.uint64, 4]:
    """The logarithm of the density over w, x and the log density at x."""
    comptime if DIST == LAW_GAUSSHYPER:
        # w is the log odds of x: log x and log(1 - x) from w itself. From 37 on x is 1 to rounding, and the density formed from x
        # infinite there for b below 1 (lane w817). 1 + z x = (1 - x) + (1 + z) x
        var log_x = dneg(sd_softplus(dneg(w)))
        var log_rest = dneg(sd_softplus(w))
        var x = sd_expit(w)
        var turned = dmul(s3, dlog(dadd(sd_expit(dneg(w)), dmul(dadd(D64_ONE, s4), x))))
        var lp = dadd(shape, dadd(dmul(dsub(s1, D64_ONE), log_x), dmul(dsub(s2, D64_ONE), log_rest)))
        lp = dsub(lp, turned)
        return SIMD[DType.uint64, 4](dadd(lp, dadd(log_x, log_rest)), x, lp, D64_ZERO)
    elif DIST == LAW_DPARETO_LOGNORM:
        # w is log x itself: at a small b the law goes on where x has left the float64 range (lane w867)
        var over = pareto_lognorm_log_density(w, s1, s2, s3, s4)
        return SIMD[DType.uint64, 4](over, dexp(w), dsub(over, w), D64_ZERO)
    else:
        var place = integral_place[DIST](w, lower, upper)
        var lp = law_logpdf_at[DIST](place[0], s1, s2, s3, shape, s4)
        return SIMD[DType.uint64, 4](dadd(lp, place[1]), place[0], lp, D64_ZERO)


def _integral_rule[DIST: Int, WHAT: Int, PAIR: Bool](n: Int, c0: D64, c1: D64, s1: D64, s2: D64, s3: D64,
                                                     s4: D64) -> SIMD[DType.uint64, 2]:
    """The mean of (c0 + c1 x)^n (and for PAIR of the square beside it), or the entropy, over the density (above)."""
    comptime if _by_cells(DIST):
        return _cells[DIST, WHAT, PAIR](n, c0, c1, s1)
    else:
        var shape = law_log_shape[DIST](s1, s2, s3, s4)
        var lower = law_lower[DIST](s1, s2, s3)
        var upper = law_upper[DIST](s1, s2, s3)
        var peak = s1 if DIST == LAW_DPARETO_LOGNORM else D64_ZERO
        var step = D64_ONE
        var top = _level[DIST](peak, lower, upper, shape, s1, s2, s3, s4)
        for _ in range(400):  # small-loop(the search of one scalar's peak)
            var right = _level[DIST](dadd(peak, step), lower, upper, shape, s1, s2, s3, s4)
            if dgt(right[0], top[0]):
                peak = dadd(peak, step)
                top = right
                step = dmul(D64_TWO, step)
                continue
            var left = _level[DIST](dsub(peak, step), lower, upper, shape, s1, s2, s3, s4)
            if dgt(left[0], top[0]):
                peak = dsub(peak, step)
                top = left
                step = dmul(D64_TWO, step)
                continue
            if dle(dsub(top[0], dmin(left[0], right[0])), D64_HALF):
                break
            step = dmul(D64_HALF, step)
        var h = dmin(_SIXTEENTH, dmul(D64_HALF, step))
        var mass = D64_ONE
        var value = _taken[WHAT](top[1], top[2], n, c0, c1)
        var total = value
        var size = dabs(value)
        var f0 = dadd(c0, dmul(c1, top[1]))
        var square = dmul(f0, f0) if PAIR else D64_ZERO
        for side in range(2):  # small-loop(right of the peak, then left)
            var nodes = 40000
            var unended = False
            comptime if DIST == LAW_GAUSSHYPER:
                # (lane w866) where an end's weight has become e^(-rate |w|) to rounding the nodes past it are a geometric
                # series, summed below: a shape of a thousandth falls so slowly that the 40000 nodes left e^-2.5 of each end
                # out, a thousandth of the moments, and the rule divided by the mass it had seen
                var end = _line_end[LT_GAUSS_LOWER](side == 0, s1, s2, s3, s4, D64_ONE)
                var steps = ddiv(dsub(end[0], peak if side == 0 else dneg(peak)), h)
                nodes = 1 + dto_int(dmin(dfrom_int(39999), dmax(D64_ZERO, steps)))
                unended = True
            for j in range(1, nodes):  # small-loop(the rule's nodes: until a term is lost)
                var off = dmul(h, dfrom_int(j))
                var at = _level[DIST](dadd(peak, off) if side == 0 else dsub(peak, off), lower, upper, shape, s1, s2, s3, s4)
                var w = dexp(dsub(at[0], top[0]))
                if not dgt(w, D64_ZERO):
                    unended = False
                    break
                value = _taken[WHAT](at[1], at[2], n, c0, c1)
                var part = dmul(w, value)
                mass = dadd(mass, w)
                total = dadd(total, part)
                size = dadd(size, dabs(part))
                comptime if PAIR:
                    var f = dadd(c0, dmul(c1, at[1]))
                    square = dadd(square, dmul(w, dmul(f, f)))
                if dlt(w, dmul(_E_18, mass)) and not dgt(dabs(part), dmul(_E_18, size)):
                    unended = False
                    break
            comptime if DIST == LAW_GAUSSHYPER:
                if unended:
                    # from node `nodes` on: weights w r^m, r = e^(-rate h); the value is the end's own (x is 0 or 1 to
                    # rounding), and minus the log density moves by (rate - 1) h a node
                    var rate = s2 if side == 0 else s1
                    var off = dmul(h, dfrom_int(nodes))
                    var at = _level[DIST](dadd(peak, off) if side == 0 else dsub(peak, off), lower, upper, shape, s1, s2, s3, s4)
                    var w = dexp(dsub(at[0], top[0]))
                    var less = dneg(sd_expm1(dneg(dmul(rate, h))))  # 1 - r
                    var whole = ddiv(w, less)
                    value = _taken[WHAT](at[1], at[2], n, c0, c1)
                    var part = dmul(whole, value)
                    comptime if WHAT == _ENTROPY:
                        var drift = dmul(dmul(dsub(rate, D64_ONE), h), ddiv(dsub(D64_ONE, less), less))
                        part = dmul(whole, dadd(value, drift))
                    mass = dadd(mass, whole)
                    total = dadd(total, part)
                    comptime if PAIR:
                        var f = dadd(c0, dmul(c1, at[1]))
                        square = dadd(square, dmul(whole, dmul(f, f)))
        return SIMD[DType.uint64, 2](ddiv(total, mass), ddiv(square, mass))


def _stable_entropy(alpha: D64, beta: D64) -> D64:
    """levy_stable's entropy (lane w817), the same in both parameterizations: minus the mean of the log density over each side of S1's 0,
    x = e^v and x = -e^v. In v the density times x rises as e^v and falls as e^(-alpha v) at every shape, where over the line
    itself it is a spike of height Gamma(1 + 1 / alpha) / pi at a small alpha and no power series about 0 converges."""
    var total = D64_ZERO
    var mass = D64_ZERO
    for side in range(2):  # small-loop(above 0, then below)
        var lean = beta if side == 0 else dneg(beta)
        if dlt(alpha, D64_ONE) and deq(lean, dneg(D64_ONE)):
            continue  # (no mass on this side)
        var hill = LinePeak(D64_ZERO, stable_logpdf(D64_ONE, alpha, lean, D64_ZERO))
        for _ in range(400):  # small-loop(the search of one scalar's peak)
            var after = dadd(hill.peak, hill.step)
            var right = dadd(stable_logpdf(dexp(after), alpha, lean, D64_ZERO), after)
            if hill.climbs(after, right):
                continue
            var before = dsub(hill.peak, hill.step)
            var left = dadd(stable_logpdf(dexp(before), alpha, lean, D64_ZERO), before)
            if hill.climbs(before, left):
                continue
            if hill.settled(right, left):
                break
        if deq(hill.top, D64_NEG_INF):
            continue
        var h = dmin(_SIXTEENTH, hill.spacing())
        var part = D64_ZERO
        var own = D64_ZERO
        var size = D64_ZERO
        for way in range(2):  # small-loop(from the peak right, then left)
            for j in range(way, 40000):  # small-loop(the rule's nodes: until a term is lost; the peak once)
                var off = dmul(h, dfrom_int(j))
                var v = dadd(hill.peak, off) if way == 0 else dsub(hill.peak, off)
                var x = dexp(v)
                var lp = stable_logpdf(x, alpha, lean, D64_ZERO)
                var w = dexp(dsub(dadd(lp, v), hill.top))
                if deq(x, D64_INF) or not dgt(w, D64_ZERO):
                    break
                var value = dmul(w, lp)
                own = dadd(own, w)
                part = dsub(part, value)
                size = dadd(size, dabs(value))
                if dlt(w, dmul(_E_18, own)) and not dgt(dabs(value), dmul(_E_18, size)):
                    break
        var scale = dmul(h, dexp(hill.top))
        total = dadd(total, dmul(scale, part))
        mass = dadd(mass, dmul(scale, own))
    return ddiv(total, mass)


# ---------------------------------------------------------------- dpareto_lognorm (lane w867)
# X = e^(u + s Z) P Q, P the Pareto variable e^(E1 / a) and Q the power variable e^(-E2 / b), all independent: its moments are closed,
# and its entropy is that of log X and the mean of log X. The rule over log x (`_integral_rule`) had neither the range of a small
# b, whose half e^(b w) goes on for 40 / b, nor the step of an s far below 1 / a and 1 / b, where the density turns within s.


@always_inline
def _power_central(a: D64) -> SIMD[DType.uint64, 4]:
    """The second, third and fourth central moments of P over its mean at a; at -b those of Q over its."""
    var a2 = dsub(a, D64_TWO)
    var a3 = dsub(a, _THREE)
    var second = ddiv(ddiv(D64_ONE, a), a2)
    var third = ddiv(ddiv(dmul(D64_TWO, dadd(a, D64_ONE)), a), a3)
    var fourth = dadd(dmul(dadd(dmul(_THREE, a), D64_ONE), a), D64_TWO)  # 3 a^2 + a + 2
    fourth = ddiv(ddiv(ddiv(dmul(_THREE, fourth), a), a), dmul(a3, dsub(a, _FOUR)))
    return SIMD[DType.uint64, 4](second, dmul(second, third), dmul(second, fourth), D64_ZERO)


@always_inline
def _product_central(p: SIMD[DType.uint64, 4], q: SIMD[DType.uint64, 4]) -> SIMD[DType.uint64, 4]:
    """The central moments of A B from those of A and B, independent and of mean 1: A B - 1 = (A - 1) B + (B - 1)."""
    var both = dmul(p[0], q[0])
    var second = dadd(dadd(p[0], q[0]), both)
    var third = dadd(dadd(p[1], q[1]), dmul(p[1], q[1]))
    third = dadd(third, dmul(_THREE, dadd(dmul(p[1], q[0]), dmul(p[0], q[1]))))
    third = dadd(third, dmul(_SIX, both))
    # E B^4, E B^3 (B - 1) and E B^2 (B - 1)^2
    var one = dadd(dadd(D64_ONE, dmul(_SIX, q[0])), dadd(dmul(_FOUR, q[1]), q[2]))
    var two = dadd(dmul(_THREE, dadd(q[0], q[1])), q[2])
    var three = dadd(dadd(q[0], dmul(D64_TWO, q[1])), q[2])
    var fourth = dadd(dadd(dmul(p[2], one), dmul(dmul(_FOUR, p[1]), two)), dadd(dmul(dmul(_SIX, p[0]), three), q[2]))
    return SIMD[DType.uint64, 4](second, third, fourth, D64_ZERO)


def _pareto_lognorm_stat[WHICH: Int](u: D64, s: D64, a: D64, b: D64) -> D64:
    """The variance, skewness or excess kurtosis: from the logarithms of the raw moments where they do not cancel (a wide law), else
    from the three factors' central moments."""
    var t = dmul(s, s)
    var levels = SIMD[DType.uint64, 4](
        _pareto_lognorm_level(D64_ONE, t, a, b), _pareto_lognorm_level(D64_TWO, t, a, b),
        _pareto_lognorm_level(_THREE, t, a, b), _pareto_lognorm_level(_FOUR, t, a, b))
    if log_moments_part(levels):
        var r = stat_of_logs[WHICH](levels)
        return dmul(dexp(dmul(D64_TWO, u)), r) if WHICH == CONT_VAR else r
    # e^(s Z - s^2 / 2): e, e^2 (3 + e) and e^2 (3 + 16 e + 15 e^2 + 6 e^3 + e^4), e = expm1(s^2)
    var e = sd_expm1(t)
    var rest = dadd(dfrom_int(16), dmul(e, dadd(dfrom_int(15), dmul(e, dadd(_SIX, e)))))
    var e2 = dmul(e, e)
    var normal = SIMD[DType.uint64, 4](e, dmul(e2, dadd(_THREE, e)), dmul(e2, dadd(_THREE, dmul(e, rest))), D64_ZERO)
    var whole = _product_central(_product_central(_power_central(a), _power_central(dneg(b))), normal)
    comptime if WHICH == CONT_VAR:
        return dmul(dexp(dmul(D64_TWO, dadd(u, levels[0]))), whole[0])
    elif WHICH == CONT_SKEW:
        return _over_three_halves(whole[1], whole[0])
    else:
        return _excess(whole[2], whole[0])


@always_inline
def _pareto_lognorm_level(k: D64, t: D64, a: D64, b: D64) -> D64:
    """log E X^k at u = 0, t = s^2 (no number from the order a on, which the caller does not ask for)."""
    var rise = dmul(D64_HALF, dmul(dmul(k, k), t))
    return dsub(dsub(rise, sd_log1p(dneg(ddiv(k, a)))), sd_log1p(ddiv(k, b)))


def _pareto_lognorm_entropy(u: D64, s: D64, a: D64, b: D64) -> D64:
    """The entropy of log X, over z = (log x - u) / s, and u + 1 / a - 1 / b, the mean of log X. Past a s + 9 above and -(b s + 9)
    below the density over log x is e^(-a w) and e^(b w) to rounding (an a s or b s above 4 leaves nothing there): a share g / a of
    the law, g the density at the end, whose logarithm has the mean log g - 1. Between them, at most 26 long, 16 Gauss-Legendre
    nodes on each piece of at most 1: the density has no zero within 1 of the line."""
    var nine = dfrom_int(9)
    var left = dneg(dadd(nine, dmin(_FOUR, dmul(b, s))))
    var right = dadd(nine, dmin(_FOUR, dmul(a, s)))
    var count = dto_int(dsub(right, left)) + 1
    var half = ddiv(dmul(D64_HALF, dsub(right, left)), dfrom_int(count))
    var total = D64_ZERO
    var mass = D64_ZERO
    for i in range(count):  # small-loop(the pieces: at most 27)
        var middle = dadd(left, dmul(half, dfrom_int(2 * i + 1)))
        for k in range(16):  # small-loop(the rule's nodes)
            var gx = D64_ZERO
            var gw = D64_ZERO
            gl16_at(k // 2, gx, gw)
            var off = dmul(half, gx)
            var z = dadd(middle, off) if (k & 1) == 0 else dsub(middle, off)
            var level = pareto_lognorm_log_density(dmul(s, z), D64_ZERO, s, a, b)
            var weight = dmul(gw, dexp(level))
            mass = dadd(mass, weight)
            total = dsub(total, dmul(weight, level))
    var unit = dmul(half, s)
    mass = dmul(mass, unit)
    total = dmul(total, unit)
    for side in range(2):  # small-loop(the two ends)
        var level = pareto_lognorm_log_density(dmul(s, right if side == 0 else left), D64_ZERO, s, a, b)
        var share = ddiv(dexp(level), a if side == 0 else b)
        mass = dadd(mass, share)
        total = dadd(total, dmul(share, dsub(D64_ONE, level)))
    return dadd(ddiv(total, mass), dadd(u, dsub(ddiv(D64_ONE, a), ddiv(D64_ONE, b))))


@always_inline
def _integral_reach[DIST: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
    """`_reach` of these rows."""
    comptime if DIST == LAW_LANDAU:
        return D64_ONE if UPPER else D64_INF
    elif DIST == LAW_DPARETO_LOGNORM:
        return s3 if UPPER else D64_INF
    elif DIST == LAW_STUDENTIZED_RANGE:
        return s2 if UPPER else D64_INF
    elif DIST == LAW_GENHYPERBOLIC:
        # b = a or -a (p < 0): that tail's density falls as |x|^(p - 1)
        return dneg(s1) if deq(s3, s2 if UPPER else dneg(s2)) else D64_INF
    elif DIST == LAW_LEVY_STABLE:
        if deq(s1, D64_TWO) or deq(s2, dneg(D64_ONE) if UPPER else D64_ONE):
            return D64_INF
        return s1
    else:
        return D64_INF


def _integral_stat[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """`law_stat` of these rows."""
    comptime MEAN = WHICH == CONT_MEAN
    comptime VAR = WHICH == CONT_VAR
    comptime SKEW = WHICH == CONT_SKEW
    comptime if DIST == LAW_IRWINHALL:
        comptime if MEAN:
            return dmul(D64_HALF, s1)
        elif VAR:
            return ddiv(s1, dfrom_int(12))
        else:
            return D64_ZERO if SKEW else dneg(ddiv(_SIX, dmul(dfrom_int(5), s1)))
    elif DIST == LAW_NORMINVGAUSS:
        # closed (scipy.stats.norminvgauss' `_stats`), g = sqrt(a^2 - b^2): b / g, a^2 / g^3, 3 b / (a sqrt g), 3 (1 + 4 b^2 / a^2) / g
        var g = _mix_root(s1, s2)
        var share = ddiv(s2, s1)
        comptime if MEAN:
            return ddiv(s2, g)
        elif VAR:
            var r = ddiv(s1, g)
            return ddiv(dmul(r, r), g)
        elif SKEW:
            return ddiv(dmul(_THREE, share), dsqrt(g))
        else:
            return ddiv(dmul(_THREE, dadd(D64_ONE, dmul(_FOUR, dmul(share, share)))), g)
    else:
        comptime ORDER = 1 if MEAN else (2 if VAR else (3 if SKEW else 4))
        var none = _divergent[DIST](ORDER, s1, s2, s3)
        if not deq(none, D64_ZERO):
            comptime if MEAN:
                return none
            elif VAR:
                return D64_NAN if disnan(_divergent[DIST](1, s1, s2, s3)) else D64_INF
            else:
                return D64_NAN
        comptime if DIST == LAW_LEVY_STABLE and MEAN:
            # S1's variable has its mean at 0; S0's is it and zeta
            return D64_ZERO if deq(s3, D64_ZERO) else stable_zeta(s1, s2)
        elif DIST == LAW_DPARETO_LOGNORM and MEAN:
            # log X = u + s Z + E1 / a - E2 / b: the product of the three means (scipy.stats' `_munp` at 1)
            var rise = dexp(dadd(s1, dmul(D64_HALF, dmul(s2, s2))))
            return dmul(rise, dmul(ddiv(s3, dsub(s3, D64_ONE)), ddiv(s4, dadd(s4, D64_ONE))))
        elif DIST == LAW_DPARETO_LOGNORM:
            return _pareto_lognorm_stat[WHICH](s1, s2, s3, s4)
        elif DIST == LAW_LEVY_STABLE:
            return D64_TWO if VAR else D64_ZERO  # alpha = 2: the normal law
        elif DIST == LAW_STUDENTIZED_RANGE:
            # the raw moments are closed but for the range's own; the deviation is at least a tenth of the mean
            var m1 = range_raw_moment(1, s1, s2)
            comptime if MEAN:
                return m1
            else:
                var m2 = range_raw_moment(2, s1, s2)
                var square = dsub(m2, dmul(m1, m1))
                comptime if VAR:
                    return square
                else:
                    var m3 = range_raw_moment(3, s1, s2)
                    var third = dadd(dsub(m3, dmul(dmul(_THREE, m1), m2)), dmul(D64_TWO, dmul(m1, dmul(m1, m1))))
                    comptime if SKEW:
                        return _over_three_halves(third, square)
                    else:
                        var fourth = dsub(range_raw_moment(4, s1, s2), dmul(dmul(_FOUR, m1), m3))
                        var rest = dsub(dmul(dmul(_SIX, dmul(m1, m1)), m2), dmul(_THREE, dmul(dmul(m1, m1), dmul(m1, m1))))
                        return _excess(dadd(fourth, rest), square)
        else:
            comptime if _has_powers(DIST):
                if _near_end[DIST](ORDER, s1, s2, s3):
                    return _stat_of_powers[DIST, WHICH](s1, s2, s3, s4)
            var mean = _integral_rule[DIST, _POWER, False](1, D64_ZERO, D64_ONE, s1, s2, s3, s4)[0]
            comptime if MEAN:
                return mean
            elif VAR:
                return _integral_rule[DIST, _POWER, False](2, dneg(mean), D64_ONE, s1, s2, s3, s4)[0]
            else:
                var both = _integral_rule[DIST, _POWER, True](ORDER, dneg(mean), D64_ONE, s1, s2, s3, s4)
                return _over_three_halves(both[0], both[1]) if SKEW else _excess(both[0], both[1])


# ================================================================ which moments exist


@always_inline
def _reach[DIST: Int, UPPER: Bool](s1: D64, s2: D64) -> D64:
    """The order from which the moments of the upper (or lower) tail diverge: b where the tail falls as |x|^-b, else +inf."""
    comptime if UPPER:
        comptime if DIST == LAW_ALPHA or DIST == LAW_FOLDCAUCHY or DIST == LAW_SKEWCAUCHY:
            return D64_ONE
        elif DIST == LAW_LEVY:
            return D64_HALF
        elif DIST == LAW_BETAPRIME or DIST == LAW_MIELKE:
            return s2
        elif DIST == LAW_BURR or DIST == LAW_LOMAX or DIST == LAW_INVWEIBULL or DIST == LAW_KAPPA3:
            return s1
        elif DIST == LAW_BURR12:
            return dmul(s1, s2)
        elif DIST == LAW_GENGAMMA:
            return dneg(dmul(s1, s2)) if dlt(s2, D64_ZERO) else D64_INF
        elif DIST == LAW_JF_SKEW_T:
            return dmul(D64_TWO, s2)
        elif DIST == LAW_KAPPA4:
            return dneg(ddiv(D64_ONE, s2)) if dlt(s2, D64_ZERO) else D64_INF
        elif DIST == LAW_REL_BREITWIGNER:
            return _THREE
        elif DIST == LAW_TUKEYLAMBDA:
            return dneg(ddiv(D64_ONE, s1)) if dlt(s1, D64_ZERO) else D64_INF
        else:
            return D64_INF
    else:
        comptime if DIST == LAW_SKEWCAUCHY:
            return D64_ONE
        elif DIST == LAW_LEVY_L:
            return D64_HALF
        elif DIST == LAW_CRYSTALBALL:
            return dsub(s2, D64_ONE)
        elif DIST == LAW_JF_SKEW_T:
            return dmul(D64_TWO, s1)
        elif DIST == LAW_KAPPA4:
            # h < 0 < k: the lower tail falls as |x|^(1 / (h k))
            return dneg(ddiv(D64_ONE, dmul(s1, s2))) if dlt(s1, D64_ZERO) and dgt(s2, D64_ZERO) else D64_INF
        elif DIST == LAW_TUKEYLAMBDA:
            return dneg(ddiv(D64_ONE, s1)) if dlt(s1, D64_ZERO) else D64_INF
        else:
            return D64_INF


@always_inline
def law_end_diverges[DIST: Int, UPPER: Bool](n: Int, s1: D64, s2: D64, s3: D64) -> Bool:
    """The integral of |x|^n over the upper (or lower) tail alone is infinite (rows of core/contin_laws.mojo)."""
    comptime if DIST >= LAW_INTEGRAL_FIRST:
        return not dlt(dfrom_int(n), _integral_reach[DIST, UPPER](s1, s2, s3))
    else:
        return not dlt(dfrom_int(n), _reach[DIST, UPPER](s1, s2))


@always_inline
def _divergent[DIST: Int](n: Int, s1: D64, s2: D64, s3: D64) -> D64:
    """What E x^n is where it diverges (the module note), 0 where it exists."""
    var up = law_end_diverges[DIST, True](n, s1, s2, s3)
    var down = law_end_diverges[DIST, False](n, s1, s2, s3)
    if not up and not down:
        return D64_ZERO
    if n % 2 == 0:
        return D64_INF
    if up:
        return D64_NAN if down else D64_INF
    return D64_NEG_INF


def law_raw_moment[DIST: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64,
                              s4: D64 = D64_ZERO) -> D64:
    """E (loc + scale z)^n."""
    comptime if DIST < CONT_COUNT:
        return cont_raw_moment[DIST](order, s1, s2, s3, loc, scale)
    elif DIST == LAW_GIBRAT:
        return cont_raw_moment[CONT_LOGNORM](order, D64_ONE, s2, s3, loc, scale)
    elif DIST == LAW_WALD:
        return cont_raw_moment[CONT_INVGAUSS](order, D64_ONE, s2, s3, loc, scale)
    elif DIST == LAW_VONMISES_LINE:
        return cont_raw_moment[CONT_VONMISES](order, s1, s2, s3, loc, scale)
    else:
        var n = dto_int(order)
        if n == 0:
            return D64_ONE
        var none = _divergent[DIST](n, s1, s2, s3)
        if not deq(none, D64_ZERO):
            return none
        comptime if DIST == LAW_REL_BREITWIGNER:
            # (lane w866) closed: the mean, and E x^2 = rho sqrt(1 + rho^2); from the third on they do not exist (above)
            var m1 = breit_mean(s1)
            if n == 1:
                return dadd(loc, dmul(scale, m1))
            var m2 = dmul(s1, dsqrt(dadd(D64_ONE, dmul(s1, s1))))
            var cross = dmul(dmul(D64_TWO, dmul(loc, scale)), m1)
            return dadd(dadd(dmul(loc, loc), cross), dmul(dmul(scale, scale), m2))
        comptime if DIST == LAW_DPARETO_LOGNORM:
            # closed where no term has another sign, and where the density turns within less than the rule's step (lane w867)
            if not dlt(loc, D64_ZERO) or not dgt(dmul(s2, dmin(s3, s4)), D64_ONE):
                return _raw_of_powers[DIST](n, loc, scale, s1, s2, s3, s4)
        comptime if _has_powers(DIST):
            if _near_end[DIST](n, s1, s2, s3):
                return _raw_of_powers[DIST](n, loc, scale, s1, s2, s3, s4)
        comptime if DIST == LAW_STUDENTIZED_RANGE:
            # closed but for the range's own integral a power (core/contin_laws_integral.mojo `range_raw_moment`), as the
            # mean and the variance are (lane w944: this integrated x^n over a density that is an integral of integrals).
            # Where loc is not below 0 no term has another sign, so the sum holds the moments' own error
            if not dlt(loc, D64_ZERO):
                return _raw_of_powers[DIST](n, loc, scale, s1, s2, s3, s4)
        comptime if DIST >= LAW_INTEGRAL_FIRST:
            if n == 1:  # (exact where the mean is)
                return dadd(loc, dmul(scale, _integral_stat[DIST, CONT_MEAN](s1, s2, s3, s4)))
            return _integral_rule[DIST, _POWER, False](n, loc, scale, s1, s2, s3, s4)[0]
        else:
            return _rule[DIST, _POWER, False](n, loc, scale, s1, s2, s3)[0]


# ================================================================ mean, variance, skewness, kurtosis


def _is_even(dist: Int) -> Bool:
    """(compile time) The law is symmetric about 0 at every shape and has all its moments (`_even_stat`)."""
    return (dist == LAW_ANGLIT or dist == LAW_COSINE or dist == LAW_DGAMMA or dist == LAW_DWEIBULL or dist == LAW_GENNORM
            or dist == LAW_HYPSECANT or dist == LAW_RDIST or dist == LAW_SEMICIRCULAR)


def _by_rule[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The variance, skewness or excess kurtosis from the central moments, about the mean (of a power law the mean of x - 1)."""
    comptime WHAT = _FROM_ONE if is_power_law(DIST) else _POWER
    var mean: D64
    comptime if is_power_law(DIST):
        mean = _rule[DIST, _FROM_ONE, False](1, D64_ZERO, D64_ONE, s1, s2, s3)[0]
    else:
        mean = _law_mean[DIST](s1, s2, s3)
    comptime if WHICH == CONT_VAR:
        return _rule[DIST, WHAT, False](2, dneg(mean), D64_ONE, s1, s2, s3)[0]
    elif WHICH == CONT_SKEW:
        var both = _rule[DIST, WHAT, True](3, dneg(mean), D64_ONE, s1, s2, s3)
        return _over_three_halves(both[0], both[1])
    else:
        var both = _rule[DIST, WHAT, True](4, dneg(mean), D64_ONE, s1, s2, s3)
        return _excess(both[0], both[1])


# ---------------------------------------------------------------- the moments beside the order where they end (lane w831)
# The quantile rule leaves out p below 1e-293, which holds 1e-293^(1 - k / b) of the k-th moment of a tail p^(-1 / b): half of
# lomax(1.001)'s mean. Where k is within a tenth of b the closed raw moments are taken: the highest one is then most of the
# answer, so their differences lose nothing.


def _has_powers(dist: Int) -> Bool:
    """(compile time) `_power_moment` has the law's raw moments in closed form."""
    return (dist == LAW_LOMAX or dist == LAW_BETAPRIME or dist == LAW_BURR or dist == LAW_MIELKE or dist == LAW_BURR12
            or dist == LAW_INVWEIBULL or dist == LAW_KAPPA3 or dist == LAW_KAPPA4 or dist == LAW_GENGAMMA
            or dist == LAW_JF_SKEW_T or dist == LAW_TUKEYLAMBDA or dist == LAW_CRYSTALBALL
            or dist == LAW_DPARETO_LOGNORM or dist == LAW_GENHYPERBOLIC)


@always_inline
def _near_end[DIST: Int](k: Int, s1: D64, s2: D64, s3: D64) -> Bool:
    """The k-th moment exists and k is within a tenth of the order b where a tail's moments end (or within 0.1 of it)."""
    var up: D64
    var down: D64
    comptime if DIST >= LAW_INTEGRAL_FIRST:
        up = _integral_reach[DIST, True](s1, s2, s3)
        down = _integral_reach[DIST, False](s1, s2, s3)
    else:
        up = _reach[DIST, True](s1, s2)
        down = _reach[DIST, False](s1, s2)
    var end = dmin(up, down)
    return dlt(dsub(end, dfrom_int(k)), dmul(_TENTH, dmax(D64_ONE, end)))


def _crystal_power(k: Int, beta: D64, m: D64) -> D64:
    """crystalball's E x^k, k < m - 1: over the power tail, x = B - y with B = m / beta - beta and y from Y = m / beta on, it is
    e^(-beta^2 / 2) Y sum_i C(k, i) B^(k - i) (-Y)^i / (m - 1 - i); over the normal part the recurrence N_k = (k - 1) N_(k - 2) +
    (-beta)^(k - 1) e^(-beta^2 / 2)."""
    var edge = dexp(dneg(dmul(D64_HALF, dmul(beta, beta))))
    var y = ddiv(m, beta)
    var base = dsub(y, beta)
    var tail = D64_ZERO
    var weight = D64_ONE  # C(k, i) (-Y)^i
    for i in range(k + 1):  # small-loop(the binomial's terms)
        tail = dadd(tail, ddiv(dmul(weight, _ipow(base, k - i)), dsub(dsub(m, D64_ONE), dfrom_int(i))))
        weight = ddiv(dmul(dmul(weight, dneg(y)), dfrom_int(k - i)), dfrom_int(i + 1))
    tail = dmul(dmul(edge, y), tail)
    var last = D64_ZERO
    var core = dmul(_SQRT_2PI, sd_ndtr(beta))
    var power = D64_ONE  # (-beta)^(j - 1)
    for j in range(1, k + 1):  # small-loop(the recurrence)
        var next_ = dadd(dmul(dfrom_int(j - 1), last), dmul(power, edge))
        last = core
        core = next_
        power = dmul(power, dneg(beta))
    return ddiv(dadd(tail, core), _crystal_whole(beta, m))


#: -D MOJOLEARN_CORE_FAST_TUKEY_LOG_BETA (default off, no A/B yet: docs/plans/OPEN_WORK_0.9.2.md section G): the Tukey lambda law's
#: moments by core/tails_d64.mojo `d_log_beta`, which costs a max, a min and up to ten steps of a recurrence more for each
#: term. Its arguments are between 0 and 1 here (`_near_end`), where three log-gammas keep their digits.
comptime TUKEY_ONE_LOG_BETA = is_defined["MOJOLEARN_CORE_FAST_TUKEY_LOG_BETA"]()


@always_inline
def _tukey_log_beta(a: D64, b: D64) -> D64:
    comptime if TUKEY_ONE_LOG_BETA:
        return d_log_beta(a, b)
    else:
        return dsub(dadd(sd_gammaln(a), sd_gammaln(b)), sd_gammaln(dadd(a, b)))


def _kappa4_factor(s: D64, h: D64) -> D64:
    """kappa4's E t^s, its lower tail (1 - h t)^(1 / h): h^(-s - 1) B(1 + s, 1 / h), Gamma(1 + s) at h = 0, and for h < 0
    |h|^(-s - 1) B(1 + s, 1 / |h| - s)."""
    var up = dadd(D64_ONE, s)
    if deq(h, D64_ZERO):
        return dexp(sd_gammaln(up))
    var size = dabs(h)
    var other = ddiv(D64_ONE, size) if dgt(h, D64_ZERO) else dsub(ddiv(D64_ONE, size), s)
    return dexp(dsub(d_log_beta(up, other), dmul(up, dlog(size))))


def _power_moment[DIST: Int](k: Int, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """E x^k in closed form, k >= 1 below the order where it ends."""
    var kk = dfrom_int(k)
    comptime if DIST == LAW_LOMAX or DIST == LAW_BETAPRIME:
        # k! / ((c - 1) .. (c - k)), and a .. (a + k - 1) / ((b - 1) .. (b - k))
        var r = D64_ONE
        for i in range(k):  # small-loop(the order's factors)
            var top = dfrom_int(i + 1) if DIST == LAW_LOMAX else dadd(s1, dfrom_int(i))
            r = dmul(r, ddiv(top, dsub(s1 if DIST == LAW_LOMAX else s2, dfrom_int(i + 1))))
        return r
    elif DIST == LAW_BURR or DIST == LAW_MIELKE or DIST == LAW_KAPPA3:
        # Gamma(d + k / c) Gamma(1 - k / c) / Gamma(d); kappa3 is a^(1 / a) times burr's at (a, 1 / a)
        var c = s1 if DIST != LAW_MIELKE else s2
        var d = ddiv(D64_ONE, s1) if DIST == LAW_KAPPA3 else (ddiv(s1, s2) if DIST == LAW_MIELKE else s2)
        var t = ddiv(kk, c)
        var level = dsub(dadd(sd_gammaln(dadd(d, t)), sd_gammaln(dsub(D64_ONE, t))), sd_gammaln(d))
        comptime if DIST == LAW_KAPPA3:
            level = dadd(level, dmul(t, dlog(s1)))
        return dexp(level)
    elif DIST == LAW_BURR12:
        var t = ddiv(kk, s1)
        return dexp(dsub(dadd(sd_gammaln(dadd(D64_ONE, t)), sd_gammaln(dsub(s2, t))), sd_gammaln(s2)))
    elif DIST == LAW_STUDENTIZED_RANGE:
        return range_raw_moment(k, s1, s2)
    elif DIST == LAW_INVWEIBULL:
        return dexp(sd_gammaln(dsub(D64_ONE, ddiv(kk, s1))))
    elif DIST == LAW_GENGAMMA:
        return _gamma_quotient(dadd(s1, ddiv(kk, s2)), s1)
    elif DIST == LAW_KAPPA4:
        # x = (1 - t^k) / k
        var total = D64_ZERO
        var weight = D64_ONE  # C(k, j) (-1)^j
        for j in range(k + 1):  # small-loop(the binomial's terms)
            total = dadd(total, dmul(weight, _kappa4_factor(dmul(dfrom_int(j), s2), s1)))
            weight = dneg(ddiv(dmul(weight, dfrom_int(k - j)), dfrom_int(j + 1)))
        return ddiv(total, _ipow(s2, k))
    elif DIST == LAW_JF_SKEW_T:
        # x = sqrt(a + b) (r^(1/2) - r^(-1/2)) / 2, r betaprime: E r^h = Gamma(a + h) Gamma(b - h) / (Gamma(a) Gamma(b))
        var base = dadd(sd_gammaln(s1), sd_gammaln(s2))
        var total = D64_ZERO
        var weight = D64_ONE  # C(k, j) (-1)^j
        for j in range(k + 1):  # small-loop(the binomial's terms)
            var h = dmul(D64_HALF, dfrom_int(k - 2 * j))
            var level = dsub(dadd(sd_gammaln(dadd(s1, h)), sd_gammaln(dsub(s2, h))), base)
            total = dadd(total, dmul(weight, dexp(level)))
            weight = dneg(ddiv(dmul(weight, dfrom_int(k - j)), dfrom_int(j + 1)))
        return dmul(total, _ipow(dmul(D64_HALF, dsqrt(dadd(s1, s2))), k))
    elif DIST == LAW_TUKEYLAMBDA:
        # (p^l - (1 - p)^l)^k / l^k: 0 at an odd k, else sum_j C(k, j) (-1)^j B(1 + (k - j) l, 1 + j l)
        if k % 2 == 1:
            return D64_ZERO
        var total = D64_ZERO
        var weight = D64_ONE
        for j in range(k + 1):  # small-loop(the binomial's terms)
            var one = dadd(D64_ONE, dmul(dfrom_int(k - j), s1))
            total = dadd(total, dmul(weight, dexp(_tukey_log_beta(one, dadd(D64_ONE, dmul(dfrom_int(j), s1))))))
            weight = dneg(ddiv(dmul(weight, dfrom_int(k - j)), dfrom_int(j + 1)))
        return ddiv(total, _ipow(s1, k))
    elif DIST == LAW_CRYSTALBALL:
        return _crystal_power(k, s1, s2)
    elif DIST == LAW_DPARETO_LOGNORM:
        # log X = u + s Z + E1 / a - E2 / b
        var ks = dmul(kk, s2)
        var rise = dexp(dadd(dmul(kk, s1), dmul(D64_HALF, dmul(ks, ks))))
        return dmul(rise, dmul(ddiv(s3, dsub(s3, kk)), ddiv(s4, dadd(s4, kk))))
    else:
        comptime assert DIST == LAW_GENHYPERBOLIC, "a law without closed raw moments"
        # at |b| = a, V = 1 / (2 G) with G of the gamma law -p, and X = b V + sqrt(V) Z: sum over the even powers of Z of
        # C(k, 2 i) (2 i - 1)!! b^(k - 2 i) E V^(k - i), E V^j = Gamma(-p - j) / (2^j Gamma(-p))
        var a = dneg(s1)
        var total = D64_ZERO
        var weight = D64_ONE  # C(k, 2 i) (2 i - 1)!!
        for i in range(k // 2 + 1):  # small-loop(the even powers)
            var order = k - i
            var spread = dmul(_gamma_quotient(dsub(a, dfrom_int(order)), a), _ipow(D64_HALF, order))
            total = dadd(total, dmul(weight, dmul(_ipow(s3, k - 2 * i), spread)))
            weight = ddiv(dmul(weight, dfrom_int((k - 2 * i) * (k - 2 * i - 1))), dfrom_int(2 * i + 2))
        return total


def _stat_of_powers[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """`law_stat` from the closed raw moments (`_near_end`)."""
    var m1 = _power_moment[DIST](1, s1, s2, s3, s4)
    comptime if WHICH == CONT_MEAN:
        return m1
    else:
        var sq = dmul(m1, m1)
        var m2 = _power_moment[DIST](2, s1, s2, s3, s4)
        var square = dsub(m2, sq)
        comptime if WHICH == CONT_VAR:
            return square
        else:
            var m3 = _power_moment[DIST](3, s1, s2, s3, s4)
            comptime if WHICH == CONT_SKEW:
                var third = dadd(dsub(m3, dmul(dmul(_THREE, m1), m2)), dmul(D64_TWO, dmul(m1, sq)))
                return _over_three_halves(third, square)
            else:
                var fourth = dsub(_power_moment[DIST](4, s1, s2, s3, s4), dmul(dmul(_FOUR, m1), m3))
                fourth = dadd(fourth, dsub(dmul(dmul(_SIX, sq), m2), dmul(_THREE, dmul(sq, sq))))
                return _excess(fourth, square)


def _raw_of_powers[DIST: Int](n: Int, loc: D64, scale: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """E (loc + scale z)^n from the closed raw moments, by Horner in loc."""
    var total = D64_ONE
    var weight = D64_ONE  # C(n, k) scale^k
    for k in range(1, n + 1):  # small-loop(the binomial's terms)
        weight = ddiv(dmul(dmul(weight, scale), dfrom_int(n - k + 1)), dfrom_int(k))
        total = dadd(dmul(total, loc), dmul(weight, _power_moment[DIST](k, s1, s2, s3, s4)))
    return total


def _half_power_mean(t: D64) -> D64:
    """E e^(-t W) of the half logistic W, the integral of 2 v^t / (1 + v)^2 over v in (0, 1): with (1 + v)^-2 = sum_m (m + 1) q^m / 4,
    q = (1 - v) / 2, it is half the sum of (m + 1) m! 2^-m / ((t + 1) .. (t + m + 1)), positive terms that at least halve."""
    var term = ddiv(D64_ONE, dadd(t, D64_ONE))
    var total = term
    for m in range(2, 66):  # small-loop(the series' terms of one scalar: at most sixty)
        term = ddiv(dmul(term, dfrom_int(m)), dmul(D64_TWO, dadd(t, dfrom_int(m))))
        total = dadd(total, term)
        if not dgt(term, dmul(_E_18, total)):
            break
    return dmul(D64_HALF, total)


def _steep_half_logistic[WHICH: Int](c: D64) -> D64:
    """genhalflogistic's mean, variance, skewness and excess kurtosis at c >= 1 (lane w867): x = (1 - Y) / c, Y = e^(-c W), whose raw
    moments are closed (`_half_power_mean`) and of the order 1 / c, so their differences lose nothing. The rule over the
    probability has a quantile that turns within 1 / c of the end there, and left 3e-11 of the variance at c = 1000."""
    var m1 = _half_power_mean(c)
    comptime if WHICH == CONT_MEAN:
        return ddiv(dsub(D64_ONE, m1), c)
    else:
        var sq = dmul(m1, m1)
        var m2 = _half_power_mean(dmul(D64_TWO, c))
        var square = dsub(m2, sq)
        comptime if WHICH == CONT_VAR:
            return ddiv(ddiv(square, c), c)
        else:
            var m3 = _half_power_mean(dmul(_THREE, c))
            comptime if WHICH == CONT_SKEW:
                var third = dadd(dsub(m3, dmul(dmul(_THREE, m1), m2)), dmul(D64_TWO, dmul(m1, sq)))
                return dneg(_over_three_halves(third, square))
            else:
                var fourth = dsub(_half_power_mean(dmul(_FOUR, c)), dmul(dmul(_FOUR, m1), m3))
                fourth = dadd(fourth, dsub(dmul(dmul(_SIX, sq), m2), dmul(_THREE, dmul(sq, sq))))
                return _excess(fourth, square)


@always_inline
def _gamma_quotient(a: D64, b: D64) -> D64:
    """Gamma(a) / Gamma(b)."""
    return dexp(dsub(sd_gammaln(a), sd_gammaln(b)))


def law_stat[DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """The standardized law's mean, variance, skewness or excess kurtosis (WHICH), parameters in their domain."""
    comptime MEAN = WHICH == CONT_MEAN
    comptime VAR = WHICH == CONT_VAR
    comptime SKEW = WHICH == CONT_SKEW
    comptime if DIST < CONT_COUNT:
        return cont_stat[DIST, WHICH](s1, s2, s3)
    elif DIST >= LAW_INTEGRAL_FIRST:
        return _integral_stat[DIST, WHICH](s1, s2, s3, s4)
    elif DIST == LAW_GIBRAT:
        return cont_stat[CONT_LOGNORM, WHICH](D64_ONE, s2, s3)
    elif DIST == LAW_WALD:
        return cont_stat[CONT_INVGAUSS, WHICH](D64_ONE, s2, s3)
    elif DIST == LAW_VONMISES_LINE:
        return cont_stat[CONT_VONMISES, WHICH](s1, s2, s3)
    elif DIST == LAW_ERLANG:
        comptime if MEAN or VAR:
            return s1
        else:
            return ddiv(D64_TWO, dsqrt(s1)) if SKEW else ddiv(_SIX, s1)
    elif DIST == LAW_PEARSON3:
        comptime if MEAN:
            return D64_ZERO
        elif VAR:
            return D64_ONE
        else:
            return s1 if SKEW else dmul(_THREE_HALVES, dmul(s1, s1))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        var back = ddiv(D64_ONE, s1)
        var k2 = dmul(s1, s1)
        var k4 = dmul(k2, k2)
        comptime if MEAN:
            return dsub(back, s1)
        elif VAR:
            return dadd(dmul(back, back), k2)
        elif SKEW:
            return dmul(D64_TWO, _over_three_halves(dsub(D64_ONE, dmul(k4, k2)), dadd(D64_ONE, k4)))
        else:
            var square = dadd(D64_ONE, k4)
            return dmul(_SIX, ddiv(dadd(D64_ONE, dmul(k4, k4)), dmul(square, square)))
    elif DIST == LAW_EXPONNORM:
        var k2 = dmul(s1, s1)
        var square = dadd(D64_ONE, k2)
        comptime if MEAN:
            return s1
        elif VAR:
            return square
        elif SKEW:
            return _over_three_halves(dmul(D64_TWO, dmul(s1, k2)), square)
        else:
            var share = ddiv(k2, square)
            return dmul(_SIX, dmul(share, share))
    elif DIST == LAW_FATIGUELIFE:
        var c2 = dmul(s1, s1)
        var den = dadd(dmul(dfrom_int(5), c2), _FOUR)
        comptime if MEAN:
            return dadd(D64_ONE, dmul(D64_HALF, c2))
        elif VAR:
            return ddiv(dmul(c2, den), _FOUR)
        elif SKEW:
            return _over_three_halves(dmul(dmul(_FOUR, s1), dadd(dmul(dfrom_int(11), c2), _SIX)), den)
        else:
            var top = dmul(dmul(_SIX, c2), dadd(dmul(dfrom_int(93), c2), dfrom_int(40)))
            return ddiv(top, dmul(den, den))
    elif DIST == LAW_MOYAL:
        comptime if MEAN:
            return dadd(_EULER, _LN2)
        elif VAR:
            return dmul(D64_HALF, dmul(_PI, _PI))
        else:
            return _MOYAL_SKEW if SKEW else _FOUR
    elif DIST == LAW_ARCSINE:
        comptime if MEAN:
            return D64_HALF
        elif VAR:
            return _q(1, 8)
        else:
            return D64_ZERO if SKEW else dneg(_THREE_HALVES)
    elif _is_even(DIST):
        comptime if MEAN or SKEW:
            return D64_ZERO
        else:
            return _even_stat[DIST, WHICH](s1)
    else:
        var none = _divergent[DIST](WHICH, s1, s2, s3)
        comptime if MEAN:
            if not deq(none, D64_ZERO):
                return none
        elif VAR:
            if not deq(none, D64_ZERO):
                return D64_NAN if disnan(_divergent[DIST](1, s1, s2, s3)) else D64_INF
        else:
            if not deq(none, D64_ZERO):
                return D64_NAN
        comptime if DIST == LAW_TUKEYLAMBDA and (MEAN or SKEW):
            return D64_ZERO
        elif DIST == LAW_WRAPCAUCHY and (MEAN or SKEW):
            return _PI if MEAN else D64_ZERO
        elif DIST == LAW_REL_BREITWIGNER and VAR:
            return breit_var(s1)  # (its skewness and kurtosis do not exist: answered above)
        else:
            comptime if DIST == LAW_GENHALFLOGISTIC:
                if dge(s1, D64_ONE):
                    return _steep_half_logistic[WHICH](s1)
            comptime if _has_powers(DIST):
                if _near_end[DIST](WHICH, s1, s2, s3):
                    return _stat_of_powers[DIST, WHICH](s1, s2, s3, s4)
            comptime if not MEAN and (DIST == LAW_HALFGENNORM or DIST == LAW_GENGAMMA):
                # x = g^t of the gamma law a, E x^k = Gamma(a + k t) / Gamma(a), where the power leaves the float64 range (lane w834)
                var t = ddiv(D64_ONE, s1 if DIST == LAW_HALFGENNORM else s2)
                var a = t if DIST == LAW_HALFGENNORM else s1
                if dge(t, _TEN):
                    var base = sd_gammaln(a)
                    var levels = SIMD[DType.uint64, 4](
                        dsub(sd_gammaln(dadd(a, t)), base), dsub(sd_gammaln(dadd(a, dmul(D64_TWO, t))), base),
                        dsub(sd_gammaln(dadd(a, dmul(_THREE, t))), base), dsub(sd_gammaln(dadd(a, dmul(_FOUR, t))), base))
                    if log_moments_part(levels):
                        return stat_of_logs[WHICH](levels)
            comptime if MEAN:
                return _law_mean[DIST](s1, s2, s3)
            else:
                return _by_rule[DIST, WHICH](s1, s2, s3)


@always_inline
def _law_mean[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    """The mean of a law that has one: closed for foldnorm, halflogistic, betaprime, mielke, recipinvgauss, tukeylambda and
    wrapcauchy, else the rule's."""
    comptime if DIST == LAW_FOLDNORM:
        return dadd(dmul(D64_TWO, dexp(d_norm_logpdf(s1))), dmul(s1, sd_erf(ddiv(s1, _SQRT2))))
    elif DIST == LAW_HALFLOGISTIC:
        return dmul(D64_TWO, _LN2)
    elif DIST == LAW_BETAPRIME:
        return ddiv(s1, dsub(s2, D64_ONE))
    elif DIST == LAW_RECIPINVGAUSS:
        return dadd(D64_ONE, ddiv(D64_ONE, s1))
    elif DIST == LAW_TUKEYLAMBDA:
        return D64_ZERO
    elif DIST == LAW_WRAPCAUCHY:
        return _PI
    elif DIST == LAW_REL_BREITWIGNER:
        return breit_mean(s1)
    elif DIST == LAW_MIELKE:
        # Gamma(d + 1 / s) Gamma(1 - 1 / s) / Gamma(d), d = k / s: `_power_moment`'s, the quotient of the two by its own form at a large d
        # (lane w868: the rule leaves p below 1e-293 out, 3e-12 of the mean at s = 2.01)
        var t = ddiv(D64_ONE, s2)
        return dexp(dadd(d_log_gamma_ratio(ddiv(s1, s2), t), sd_gammaln_pub(dsub(D64_ONE, t))))
    else:
        return _rule[DIST, _POWER, False](1, D64_ZERO, D64_ONE, s1, s2, s3)[0]


def _even_stat[DIST: Int, WHICH: Int](s1: D64) -> D64:
    """The variance or excess kurtosis of a law symmetric about 0, in closed form."""
    comptime VAR = WHICH == CONT_VAR
    var p2 = dmul(_PI, _PI)
    comptime if DIST == LAW_ANGLIT:
        comptime if VAR:
            return dsub(ddiv(p2, dfrom_int(16)), D64_HALF)
        else:
            var low = dsub(p2, dfrom_int(8))
            return ddiv(dmul(dneg(D64_TWO), dsub(dmul(p2, p2), dfrom_int(96))), dmul(low, low))
    elif DIST == LAW_COSINE:
        comptime if VAR:
            return dsub(ddiv(p2, _THREE), D64_TWO)
        else:
            var low = dsub(p2, _SIX)
            var top = dmul(dneg(_SIX), dsub(dmul(p2, p2), dfrom_int(90)))
            return ddiv(top, dmul(dfrom_int(5), dmul(low, low)))
    elif DIST == LAW_HYPSECANT:
        return ddiv(p2, _FOUR) if VAR else D64_TWO
    elif DIST == LAW_SEMICIRCULAR:
        return _q(1, 4) if VAR else dneg(D64_ONE)
    elif DIST == LAW_RDIST:
        return ddiv(D64_ONE, dadd(s1, D64_ONE)) if VAR else dneg(ddiv(_SIX, dadd(s1, _THREE)))
    elif DIST == LAW_DGAMMA:
        var square = dmul(s1, dadd(s1, D64_ONE))
        comptime if VAR:
            return square
        else:
            return dsub(ddiv(dmul(dadd(s1, D64_TWO), dadd(s1, _THREE)), square), _THREE)
    elif DIST == LAW_DWEIBULL:
        var square = sd_gammaln(dadd(D64_ONE, ddiv(D64_TWO, s1)))
        comptime if VAR:
            return dexp(square)
        else:
            # (the quotient over its logarithm: at a small c both moments pass the float64 range, their quotient does not: lane w831)
            var fourth = sd_gammaln(dadd(D64_ONE, ddiv(_FOUR, s1)))
            return dsub(dexp(dsub(fourth, dmul(D64_TWO, square))), _THREE)
    else:
        # gennorm: E |x|^k = Gamma((k + 1) / beta) / Gamma(1 / beta)
        var one = ddiv(D64_ONE, s1)
        comptime if VAR:
            return _gamma_quotient(ddiv(_THREE, s1), one)
        else:
            var square = sd_gammaln(ddiv(_THREE, s1))
            var fourth = dadd(sd_gammaln(ddiv(dfrom_int(5), s1)), sd_gammaln(one))
            return dsub(dexp(dsub(fourth, dmul(D64_TWO, square))), _THREE)


# ================================================================ the entropy


def _exponnorm_entropy(scale: D64) -> D64:
    """exponnorm's at K = `scale` (lane w867: the rule over the probability left 5e-10 of it at K = 1000, whose density rises within a
    thousandth of its length). With h = 1 / K and Q = h e^(h^2 / 2 - h x) Phi(x - h) the density, -log Q is log K - h^2 / 2 + h x -
    log Phi(x - h), of which h x has the mean 1 and the last one is lost past x = h + 9: only that is integrated, for an h up to
    4; past it, where h^2 / 2 would cancel, -log Q itself, for Q has then fallen by e^-48 at x = 16. Both integrands are analytic to
    2.8 from the line (Phi's first zero) and fall as the normal density: the trapezoid rule of step 1/8 over [-12, 16]."""
    var h = ddiv(D64_ONE, scale)
    var log_scale = dlog(scale)
    var wide = not dgt(h, _FOUR)
    var total = D64_ZERO
    for j in range(-96, 129):  # small-loop(the rule's fixed nodes)
        var x = dmul(_EIGHTH, dfrom_int(j))
        var part = _exponnorm_part(x, h)
        var level = d_log_ndtr(dsub(x, h)) if wide else dsub(part, log_scale)
        total = dsub(total, dmul(dexp(dsub(part, log_scale)), level))
    total = dmul(_EIGHTH, total)
    if wide:
        return dadd(total, dadd(D64_ONE, dsub(log_scale, dmul(D64_HALF, dmul(h, h)))))
    return total


def law_entropy[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64 = D64_ZERO) -> D64:
    """The standardized differential entropy (nats), parameters in their domain."""
    comptime if DIST < CONT_COUNT:
        return cont_entropy[DIST](s1, s2, s3)
    elif DIST == LAW_LEVY_STABLE:
        return _stable_entropy(s1, s2)
    elif DIST == LAW_DPARETO_LOGNORM:
        return _pareto_lognorm_entropy(s1, s2, s3, s4)
    elif DIST >= LAW_INTEGRAL_FIRST:
        return _integral_rule[DIST, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2, s3, s4)[0]
    elif DIST == LAW_GIBRAT:
        return cont_entropy[CONT_LOGNORM](D64_ONE, s2, s3)
    elif DIST == LAW_WALD:
        return cont_entropy[CONT_INVGAUSS](D64_ONE, s2, s3)
    elif DIST == LAW_VONMISES_LINE:
        return cont_entropy[CONT_VONMISES](s1, s2, s3)
    elif DIST == LAW_ANGLIT:
        return dsub(D64_ONE, _LN2)
    elif DIST == LAW_ARCSINE:
        return dsub(_LOG_PI, dmul(D64_TWO, _LN2))
    elif DIST == LAW_JF_SKEW_T:
        # u = r / (1 + r) is beta(a, b) and the density u^(a + 1/2) (1 - u)^(b + 1/2) 4 / (sqrt(a + b) B(a, b)): the beta law's entropy
        # with half an order more on either side, g as `d_entropy_g` (lane w868: at small shapes the odds leave the float64 range)
        var both = dadd(s1, s2)
        var g = dsub(dadd(d_entropy_g(s1), d_entropy_g(s2)), d_entropy_g(both))
        var psi = dsub(dmul(D64_TWO, sd_digamma(both)), dmul(_THREE_HALVES, dadd(sd_digamma(s1), sd_digamma(s2))))
        return dadd(dadd(g, psi), dsub(dmul(D64_HALF, dlog(both)), dmul(D64_TWO, _LN2)))
    elif DIST == LAW_BETAPRIME:
        # log B(a, b) - (a - 1) psi(a) - (b + 1) psi(b) + (a + b) psi(a + b), from g (lane w867: the rule's nodes at a small a have
        # quantiles below the float64 range: -156 for -994 at a = 0.001)
        var both = dadd(s1, s2)
        var head = dsub(dadd(d_entropy_g(s1), d_entropy_g(s2)), d_entropy_g(both))
        return dadd(head, dsub(sd_digamma(both), dmul(D64_TWO, sd_digamma(s2))))
    elif DIST == LAW_BRADFORD:
        var k = sd_log1p(s1)
        return dsub(dmul(D64_HALF, k), dlog(ddiv(s1, k)))
    elif DIST == LAW_BURR or DIST == LAW_MIELKE:
        # x^c is betaprime at (d, 1): E log(1 + x^-c) = 1 / d and E log x = (psi(d) + gamma) / c, so with psi(d) + 1 / d = psi(d + 1)
        # it is 1 + gamma + psi(d + 1) + (psi(d) + gamma) / c - log(c d) (lane w867, as betaprime's; mielke at c = s, d = k / s, lane w868)
        var cd = _burr_shapes[DIST](s1, s2)
        var head = dadd(dadd(D64_ONE, _EULER), sd_digamma(dadd(cd[1], D64_ONE)))
        head = dadd(head, ddiv(dadd(sd_digamma(cd[1]), _EULER), cd[0]))
        return dsub(head, dadd(dlog(cd[0]), dlog(cd[1])))
    elif DIST == LAW_COSINE:
        return dsub(_LOG_4PI, D64_ONE)
    elif DIST == LAW_CRYSTALBALL:
        # log of the normalizer W and the mean of what the density's exponent is: x^2 / 2 over the normal part, whose integral is
        # (sqrt(2 pi) Phi(beta) - beta e^(-beta^2 / 2)) / 2, and beta^2 / 2 + m log(1 + u) over the power's, log(1 + u) exponential
        # there at the rate m - 1 (lane w867: the rule left out nearly all of a tail that ends at m = 1)
        var tail = _crystal_tail_mass(s1, s2)
        var whole = _crystal_whole(s1, s2)
        var square = dmul(D64_HALF, dmul(s1, s1))
        var core = dmul(D64_HALF, dsub(dmul(_SQRT_2PI, sd_ndtr(s1)), dmul(s1, dexp(dneg(square)))))
        var far = dadd(square, ddiv(s2, dsub(s2, D64_ONE)))
        return dadd(dlog(whole), dadd(ddiv(core, whole), dmul(ddiv(tail, whole), far)))
    elif DIST == LAW_EXPONNORM:
        return _exponnorm_entropy(s1)
    elif DIST == LAW_DGAMMA:
        return dadd(d_entropy_g(s1), _LN2)
    elif DIST == LAW_DWEIBULL:
        return dadd(dadd(dsub(dmul(_EULER, dsub(D64_ONE, ddiv(D64_ONE, s1))), dlog(s1)), D64_ONE), _LN2)
    elif DIST == LAW_ERLANG:
        return d_entropy_g(s1)
    elif DIST == LAW_FOLDCAUCHY:
        # log(4 pi) + log(r / (1 + r)), r = sqrt(1 + c^2): under a Cauchy law about c the mean of log((x - b)^2 + a^2) is
        # log((c - b)^2 + (1 + a)^2), and the density is 2 (x^2 + r^2) / (pi (1 + (x - c)^2) (1 + (x + c)^2))
        var r = dsqrt(dadd(D64_ONE, dmul(s1, s1)))
        return dadd(_LOG_4PI, dlog(ddiv(r, dadd(D64_ONE, r))))
    elif DIST == LAW_GENGAMMA:
        # the gamma law's through y = x^c: + (1 / c - 1) psi(a) - log |c|
        return dsub(dadd(d_entropy_g(s1), dmul(dsub(ddiv(D64_ONE, s2), D64_ONE), sd_digamma(s1))), dlog(dabs(s2)))
    elif DIST == LAW_NAKAGAMI:
        # gengamma's at c = 2, over sqrt(nu)
        var head = dsub(d_entropy_g(s1), dmul(D64_HALF, sd_digamma(s1)))
        return dsub(dsub(head, _LN2), dmul(D64_HALF, dlog(s1)))
    elif DIST == LAW_GENNORM or DIST == LAW_HALFGENNORM:
        var one = ddiv(D64_ONE, s1)
        var r = dsub(dadd(one, sd_gammaln(one)), dlog(s1))
        return dadd(r, _LN2) if DIST == LAW_GENNORM else r
    elif DIST == LAW_HALFLOGISTIC:
        return dsub(D64_TWO, _LN2)
    elif DIST == LAW_GENHALFLOGISTIC:
        return dsub(D64_TWO, dmul(dadd(dmul(D64_TWO, s1), D64_ONE), _LN2))
    elif DIST == LAW_GENLOGISTIC:
        return dadd(dsub(dadd(sd_digamma(dadd(s1, D64_ONE)), _EULER), dlog(s1)), D64_ONE)
    elif DIST == LAW_HYPSECANT:
        return _LOG_2PI
    elif DIST == LAW_INVWEIBULL:
        return dsub(dadd(dadd(D64_ONE, _EULER), ddiv(_EULER, s1)), dlog(s1))
    elif DIST == LAW_LAPLACE_ASYMMETRIC:
        return dadd(D64_ONE, dlog(dadd(s1, ddiv(D64_ONE, s1))))
    elif DIST == LAW_LEVY or DIST == LAW_LEVY_L:
        # (1 + 3 gamma + log(16 pi)) / 2
        var top = dadd(dadd(D64_ONE, dmul(_THREE, _EULER)), dadd(_LOG_4PI, dmul(D64_TWO, _LN2)))
        return dmul(D64_HALF, top)
    elif DIST == LAW_LOGUNIFORM:
        # the mean of log x, and minus the density's constant
        return dsub(dmul(D64_HALF, dadd(dlog(s1), dlog(s2))), law_log_shape[DIST](s1, s2, s3))
    elif DIST == LAW_LOMAX:
        return dsub(dadd(D64_ONE, ddiv(D64_ONE, s1)), dlog(s1))
    elif DIST == LAW_MOYAL:
        return dadd(dmul(D64_HALF, dadd(dadd(_EULER, _LN2), D64_ONE)), _LOG_SQRT_2PI)
    elif DIST == LAW_PEARSON3:
        if dlt(dabs(s1), _PEARSON_NORMAL):
            return dadd(_LOG_SQRT_2PI, D64_HALF)
        return dsub(d_entropy_g(ddiv(_FOUR, dmul(s1, s1))), dsub(_LN2, dlog(dabs(s1))))
    elif DIST == LAW_RDIST:
        # the beta law's of c / 2 and c / 2, over twice the interval
        var a = dmul(D64_HALF, s1)
        var both = dsub(dmul(D64_TWO, d_entropy_g(a)), d_entropy_g(s1))
        return dadd(dsub(both, sd_digamma(s1)), _LN2)
    elif DIST == LAW_SEMICIRCULAR:
        return dsub(_LOG_PI, D64_HALF)
    elif DIST == LAW_SKEWCAUCHY:
        return _LOG_4PI
    elif DIST == LAW_TRAPEZOID:
        var gap = dsub(s2, s1)
        var wide = dadd(D64_ONE, gap)
        return dadd(ddiv(dmul(D64_HALF, dsub(D64_ONE, gap)), wide), dlog(dmul(D64_HALF, wide)))
    elif DIST == LAW_TRUNCEXPON:
        # the mean 1 - b / (e^b - 1), and log(1 - e^-b)
        return dadd(dsub(D64_ONE, ddiv(s1, sd_expm1(s1))), sd_log1mexp(s1))
    elif DIST == LAW_TRUNCPARETO:
        # (b + 1) times the mean of log x, (1 - T / (e^T - 1)) / b, T = b log c
        var whole = dmul(s1, dlog(s2))
        # below 1/16 by its series T / 2 - T^2 / 12 + T^4 / 720 - T^6 / 30240 + T^8 / 1209600 (lane w831)
        var part = dsub(D64_ONE, ddiv(whole, sd_expm1(whole)))
        if dlt(dabs(whole), _SIXTEENTH):
            var t2 = dmul(whole, whole)
            var s = dsub(_q(1, 30240), dmul(t2, _q(1, 1209600)))
            s = dsub(_q(1, 12), dmul(t2, dsub(_q(1, 720), dmul(t2, s))))
            part = dmul(whole, dsub(D64_HALF, dmul(whole, s)))
        var mean = ddiv(part, s1)
        return dsub(dmul(dadd(s1, D64_ONE), mean), law_log_shape[DIST](s1, s2, s3))
    elif DIST == LAW_WRAPCAUCHY:
        return dadd(_LOG_2PI, dadd(sd_log1p(dneg(s1)), sd_log1p(s1)))
    elif DIST == LAW_REL_BREITWIGNER:
        return breit_entropy(s1)
    else:
        return _rule[DIST, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2, s3)[0]
