# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MOMENTS AND ENTROPIES OF THE LAST GROUP'S LAWS, `LastMoments` (out of core/contin_laws_moments.mojo, whose statements these
are, lane w1434, 2027-01-01): the rows from LAW_INTEGRAL_FIRST on, whose tails are an integral or a finite sum, and the laws
added later. The moments' rules, and what is answered where a moment does not exist, are core/law_moments_maps.mojo's module note;
this file compiles the last group's laws (core/law_last.mojo) and no map's.

No state, no allocation, no launch."""
from std.memory import bitcast
from core.contin_laws_integral import LT_GAUSS_LOWER, _line_end  # lane w866
from core.contin_laws_integral import (
    LinePeak, _mix_root, pareto_lognorm_log_density, range_raw_moment, stable_logpdf, stable_zeta,
)
from core.contin_moments import (
    CONT_MEAN, CONT_SKEW, CONT_VAR, _excess, _ipow, _over_three_halves, log_moments_part, stat_of_logs,
)
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_HALF, D64_TWO, D64_NAN, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dexp, dlog,
    dsqrt, dneg, dabs, deq, dgt, dle, dlt, disnan, dfrom_int, dto_int, dmax, dmin,
)
from core.law_codes import (
    LAW_DPARETO_LOGNORM, LAW_GAUSSHYPER, LAW_GENHYPERBOLIC, LAW_IRWINHALL, LAW_KSONE, LAW_KSTWO, LAW_LANDAU, LAW_LEVY_STABLE,
    LAW_NORMINVGAUSS, LAW_STUDENTIZED_RANGE,
)
from core.law_kinds import law_code
from core.law_last import LastLaws, integral_place
from core.law_moments import (
    E_18, FOUR as _FOUR, LawMoments, SIX as _SIX, SIXTEENTH as _SIXTEENTH, THREE as _THREE, divergent, gamma_quotient, near_end,
    raw_of_powers, stat_of_powers,
)
from core.quantile_nodes import QUANTILE_HIGH, QUANTILE_LOW, quantile_node
from core.special_d64 import sd_expit, sd_expm1, sd_log1p, sd_softplus
from core.special_dist_d64 import gl16_at

comptime _PI = UInt64(0x400921FB54442D18)
comptime _E_18 = E_18
#: what the rule takes the mean of: (c0 + c1 x)^n, or minus the log density
comptime _POWER = 0
comptime _ENTROPY = 1


# ================================================================ the group's own reads by a row


@always_inline
def law_lower[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    return LastLaws.lower[law_code(DIST)](s1, s2, s3)


@always_inline
def law_upper[DIST: Int](s1: D64, s2: D64, s3: D64) -> D64:
    return LastLaws.upper[law_code(DIST)](s1, s2, s3)


@always_inline
def law_log_shape[DIST: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    return LastLaws.log_shape[law_code(DIST)](s1, s2, s3, s4)


@always_inline
def law_logpdf_at[DIST: Int](x: D64, s1: D64, s2: D64, s3: D64, shape: D64, s4: D64 = D64_ZERO) -> D64:
    return LastLaws.logpdf_at[law_code(DIST)](x, s1, s2, s3, shape, s4)


# ================================================================ the rule over the density (lane w808)
#
# A row from LAW_INTEGRAL_FIRST on has a quantile that is a solved integral: its means are taken over the density instead, at the
# nodes of core/law_last.mojo `integral_place`'s variable w, where every such density falls at least as e^(-c |w|): the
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


# ================================================================ the table


def _has_powers(dist: Int) -> Bool:
    """(compile time) `LastMoments.power` is taken beside the order where the moments end (core/law_moments.mojo `near_end`)."""
    return dist == LAW_DPARETO_LOGNORM or dist == LAW_GENHYPERBOLIC


struct LastMoments(LawMoments):
    """Rows LAW_INTEGRAL_FIRST .. LAW_COUNT - 1."""

    @staticmethod
    @always_inline
    def reach[ROW: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        comptime if ROW == LAW_LANDAU:
            return D64_ONE if UPPER else D64_INF
        elif ROW == LAW_DPARETO_LOGNORM:
            return s3 if UPPER else D64_INF
        elif ROW == LAW_STUDENTIZED_RANGE:
            return s2 if UPPER else D64_INF
        elif ROW == LAW_GENHYPERBOLIC:
            # b = a or -a (p < 0): that tail's density falls as |x|^(p - 1)
            return dneg(s1) if deq(s3, s2 if UPPER else dneg(s2)) else D64_INF
        elif ROW == LAW_LEVY_STABLE:
            if deq(s1, D64_TWO) or deq(s2, dneg(D64_ONE) if UPPER else D64_ONE):
                return D64_INF
            return s1
        else:
            return D64_INF

    @staticmethod
    def power[ROW: Int](k: Int, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if ROW == LAW_STUDENTIZED_RANGE:
            return range_raw_moment(k, s1, s2)
        elif ROW == LAW_DPARETO_LOGNORM:
            # log X = u + s Z + E1 / a - E2 / b
            var kk = dfrom_int(k)
            var ks = dmul(kk, s2)
            var rise = dexp(dadd(dmul(kk, s1), dmul(D64_HALF, dmul(ks, ks))))
            return dmul(rise, dmul(ddiv(s3, dsub(s3, kk)), ddiv(s4, dadd(s4, kk))))
        else:
            comptime assert ROW == LAW_GENHYPERBOLIC, "a law without closed raw moments"
            # at |b| = a, V = 1 / (2 G) with G of the gamma law -p, and X = b V + sqrt(V) Z: sum over the even powers of Z of
            # C(k, 2 i) (2 i - 1)!! b^(k - 2 i) E V^(k - i), E V^j = Gamma(-p - j) / (2^j Gamma(-p))
            var a = dneg(s1)
            var total = D64_ZERO
            var weight = D64_ONE  # C(k, 2 i) (2 i - 1)!!
            for i in range(k // 2 + 1):  # small-loop(the even powers)
                var order = k - i
                var spread = dmul(gamma_quotient(dsub(a, dfrom_int(order)), a), _ipow(D64_HALF, order))
                total = dadd(total, dmul(weight, dmul(_ipow(s3, k - 2 * i), spread)))
                weight = ddiv(dmul(weight, dfrom_int((k - 2 * i) * (k - 2 * i - 1))), dfrom_int(2 * i + 2))
            return total

    @staticmethod
    @always_inline
    def corner[ROW: Int, UPPER: Bool](k: Int, s1: D64, s2: D64) -> D64:
        return D64_ZERO

    @staticmethod
    def stat[ROW: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime MEAN = WHICH == CONT_MEAN
        comptime VAR = WHICH == CONT_VAR
        comptime SKEW = WHICH == CONT_SKEW
        comptime if ROW == LAW_IRWINHALL:
            comptime if MEAN:
                return dmul(D64_HALF, s1)
            elif VAR:
                return ddiv(s1, dfrom_int(12))
            else:
                return D64_ZERO if SKEW else dneg(ddiv(_SIX, dmul(dfrom_int(5), s1)))
        elif ROW == LAW_NORMINVGAUSS:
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
            var none = divergent[LastMoments, ROW](ORDER, s1, s2, s3)
            if not deq(none, D64_ZERO):
                comptime if MEAN:
                    return none
                elif VAR:
                    return D64_NAN if disnan(divergent[LastMoments, ROW](1, s1, s2, s3)) else D64_INF
                else:
                    return D64_NAN
            comptime if ROW == LAW_LEVY_STABLE and MEAN:
                # S1's variable has its mean at 0; S0's is it and zeta
                return D64_ZERO if deq(s3, D64_ZERO) else stable_zeta(s1, s2)
            elif ROW == LAW_DPARETO_LOGNORM and MEAN:
                # log X = u + s Z + E1 / a - E2 / b: the product of the three means (scipy.stats' `_munp` at 1)
                var rise = dexp(dadd(s1, dmul(D64_HALF, dmul(s2, s2))))
                return dmul(rise, dmul(ddiv(s3, dsub(s3, D64_ONE)), ddiv(s4, dadd(s4, D64_ONE))))
            elif ROW == LAW_DPARETO_LOGNORM:
                return _pareto_lognorm_stat[WHICH](s1, s2, s3, s4)
            elif ROW == LAW_LEVY_STABLE:
                return D64_TWO if VAR else D64_ZERO  # alpha = 2: the normal law
            elif ROW == LAW_STUDENTIZED_RANGE:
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
                comptime if _has_powers(ROW):
                    if near_end[LastMoments, ROW](ORDER, s1, s2, s3):
                        return stat_of_powers[LastMoments, ROW, WHICH](s1, s2, s3, s4)
                var mean = _integral_rule[ROW, _POWER, False](1, D64_ZERO, D64_ONE, s1, s2, s3, s4)[0]
                comptime if MEAN:
                    return mean
                elif VAR:
                    return _integral_rule[ROW, _POWER, False](2, dneg(mean), D64_ONE, s1, s2, s3, s4)[0]
                else:
                    var both = _integral_rule[ROW, _POWER, True](ORDER, dneg(mean), D64_ONE, s1, s2, s3, s4)
                    return _over_three_halves(both[0], both[1]) if SKEW else _excess(both[0], both[1])

    @staticmethod
    def raw[ROW: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64) -> D64:
        var n = dto_int(order)
        if n == 0:
            return D64_ONE
        var none = divergent[LastMoments, ROW](n, s1, s2, s3)
        if not deq(none, D64_ZERO):
            return none
        comptime if ROW == LAW_DPARETO_LOGNORM:
            # closed where no term has another sign, and where the density turns within less than the rule's step (lane w867)
            if not dlt(loc, D64_ZERO) or not dgt(dmul(s2, dmin(s3, s4)), D64_ONE):
                return raw_of_powers[LastMoments, ROW](n, loc, scale, s1, s2, s3, s4)
        comptime if _has_powers(ROW):
            if near_end[LastMoments, ROW](n, s1, s2, s3):
                return raw_of_powers[LastMoments, ROW](n, loc, scale, s1, s2, s3, s4)
        comptime if ROW == LAW_STUDENTIZED_RANGE:
            # closed but for the range's own integral a power (core/contin_laws_integral.mojo `range_raw_moment`), as the
            # mean and the variance are (lane w944: this integrated x^n over a density that is an integral of integrals).
            # Where loc is not below 0 no term has another sign, so the sum holds the moments' own error
            if not dlt(loc, D64_ZERO):
                return raw_of_powers[LastMoments, ROW](n, loc, scale, s1, s2, s3, s4)
        if n == 1:  # (exact where the mean is)
            return dadd(loc, dmul(scale, LastMoments.stat[ROW, CONT_MEAN](s1, s2, s3, s4)))
        return _integral_rule[ROW, _POWER, False](n, loc, scale, s1, s2, s3, s4)[0]

    @staticmethod
    def entropy[ROW: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        comptime if ROW == LAW_LEVY_STABLE:
            return _stable_entropy(s1, s2)
        elif ROW == LAW_DPARETO_LOGNORM:
            return _pareto_lognorm_entropy(s1, s2, s3, s4)
        else:
            return _integral_rule[ROW, _ENTROPY, False](0, D64_ZERO, D64_ZERO, s1, s2, s3, s4)[0]
