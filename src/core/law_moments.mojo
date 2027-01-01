# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MOMENTS OF THE FURTHER CONTINUOUS LAWS, AS A TABLE OF FUNCTIONS (out of core/contin_laws_moments.mojo unchanged, lane w1434,
2027-01-01; the twin of core/law_table.mojo): `LawMoments`, whose static methods read a law by its ROW number (core/law_kinds.mojo
`law_row`), and what every group's moments and the partial expectations share. Until then one file held every group's moments, so
each unit of the summaries compiled every law for its own range's.

THE TABLES: `FurtherMoments` (core/law_moments_further.mojo over core/contin_moments.mojo: core/contin_d64.mojo's 36 rows), `MapMoments`
(core/law_moments_maps.mojo: the 56 maps), `LastMoments` (core/law_moments_last.mojo: the rows from LAW_INTEGRAL_FIRST on) and
`AllMoments` (core/law_moments_all.mojo), for the units that hold every law. What a moment is, and the rules by which it is formed:
core/law_moments_maps.mojo's module note.

Everything here folds away or is a body the tables call. No law's body, no state."""
from std.memory import bitcast
from core.contin_moments import CONT_MEAN, CONT_SKEW, CONT_VAR, _excess, _over_three_halves
from core.d64_words import (
    D64, D64_HALF, D64_INF, D64_NAN, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, dexp, dfrom_int, dgt, dlog, dlt, dmax,
    dmin, dmul, dneg, dsub,
)
from core.law_codes import LAW_CRYSTALBALL, LAW_LAPLACE_ASYMMETRIC, LAW_TRAPEZOID
from core.special_d64 import sd_gammaln, sd_log1p

comptime THREE = bitcast[DType.uint64](Float64(3.0))
comptime FOUR = bitcast[DType.uint64](Float64(4.0))
comptime SIX = bitcast[DType.uint64](Float64(6.0))
comptime _HALF_PI = bitcast[DType.uint64](Float64(1.5707963267948966))
comptime SIXTEENTH = bitcast[DType.uint64](Float64(0.0625))
#: `power_rest`: a node's part of an integral below which what lies past it is not looked at, and the slope from which the integral
#: has no end
comptime REST_LEAST = bitcast[DType.uint64](Float64(1.0e-17))
comptime REST_ENDLESS = bitcast[DType.uint64](Float64(0.999999999999))
#: the nodes from the outermost to the one its slope is read against (a whole unit of t: 1e-293 to 1e-114)
comptime REST_APART = 16
comptime E_18 = bitcast[DType.uint64](Float64(1.0e-18))
comptime P_LEAST = bitcast[DType.uint64](Float64(1.0e-300))
comptime _TENTH = bitcast[DType.uint64](Float64(0.1))


trait LawMoments:
    """The reads by a law's row ROW, parameters in their domain."""

    @staticmethod
    def reach[ROW: Int, UPPER: Bool](s1: D64, s2: D64, s3: D64) -> D64:
        """The order from which the moments of the upper (or lower) tail diverge: b where the tail falls as |x|^-b, else +inf."""
        ...

    @staticmethod
    def power[ROW: Int](k: Int, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        """E x^k in closed form, k >= 1 below the order where it ends, of a row that has one."""
        ...

    @staticmethod
    def corner[ROW: Int, UPPER: Bool](k: Int, s1: D64, s2: D64) -> D64:
        """The lower (or UPPER) tail at corner k (0, 1) of the law's quantile, the smaller first; 0 for none."""
        ...

    @staticmethod
    def stat[ROW: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        """The standardized law's mean, variance, skewness or excess kurtosis (WHICH)."""
        ...

    @staticmethod
    def raw[ROW: Int](order: D64, s1: D64, s2: D64, s3: D64, loc: D64, scale: D64, s4: D64) -> D64:
        """E (loc + scale z)^n."""
        ...

    @staticmethod
    def entropy[ROW: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
        """The standardized differential entropy (nats)."""
        ...


# ================================================================ the probability rule's places and its rest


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
        var e = dexp(dmul(SIXTEENTH, dfrom_int(j)))
        var back = ddiv(D64_ONE, e)
        var depth = dmul(_HALF_PI, dsub(e, back))
        var near = sd_log1p(dexp(dneg(depth)))  # s = 1 / (1 + e^depth): log s = -(depth + near), log(1 - s) = -near
        var term = dmul(dadd(e, back), dexp(dsub(dsub(head, dmul(fall, dadd(depth, near))), near)))
        total = dadd(total, term)
        if not dgt(term, dmul(E_18, total)):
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


# ================================================================ which moments exist


@always_inline
def law_end_diverges[M: LawMoments, DIST: Int, UPPER: Bool](n: Int, s1: D64, s2: D64, s3: D64) -> Bool:
    """The integral of |x|^n over the upper (or lower) tail alone is infinite (rows of core/contin_laws.mojo)."""
    return not dlt(dfrom_int(n), M.reach[DIST, UPPER](s1, s2, s3))


@always_inline
def divergent[M: LawMoments, DIST: Int](n: Int, s1: D64, s2: D64, s3: D64) -> D64:
    """What E x^n is where it diverges (the module note of core/law_moments_maps.mojo), 0 where it exists."""
    var up = law_end_diverges[M, DIST, True](n, s1, s2, s3)
    var down = law_end_diverges[M, DIST, False](n, s1, s2, s3)
    if not up and not down:
        return D64_ZERO
    if n % 2 == 0:
        return D64_INF
    if up:
        return D64_NAN if down else D64_INF
    return D64_NEG_INF


# ---------------------------------------------------------------- the moments beside the order where they end (lane w831)
# The quantile rule leaves out p below 1e-293, which holds 1e-293^(1 - k / b) of the k-th moment of a tail p^(-1 / b): half of
# lomax(1.001)'s mean. Where k is within a tenth of b the closed raw moments are taken: the highest one is then most of the
# answer, so their differences lose nothing.


@always_inline
def near_end[M: LawMoments, DIST: Int](k: Int, s1: D64, s2: D64, s3: D64) -> Bool:
    """The k-th moment exists and k is within a tenth of the order b where a tail's moments end (or within 0.1 of it)."""
    var up = M.reach[DIST, True](s1, s2, s3)
    var down = M.reach[DIST, False](s1, s2, s3)
    var end = dmin(up, down)
    return dlt(dsub(end, dfrom_int(k)), dmul(_TENTH, dmax(D64_ONE, end)))


def stat_of_powers[M: LawMoments, DIST: Int, WHICH: Int](s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """`LawMoments.stat` from the closed raw moments (`near_end`)."""
    var m1 = M.power[DIST](1, s1, s2, s3, s4)
    comptime if WHICH == CONT_MEAN:
        return m1
    else:
        var sq = dmul(m1, m1)
        var m2 = M.power[DIST](2, s1, s2, s3, s4)
        var square = dsub(m2, sq)
        comptime if WHICH == CONT_VAR:
            return square
        else:
            var m3 = M.power[DIST](3, s1, s2, s3, s4)
            comptime if WHICH == CONT_SKEW:
                var third = dadd(dsub(m3, dmul(dmul(THREE, m1), m2)), dmul(D64_TWO, dmul(m1, sq)))
                return _over_three_halves(third, square)
            else:
                var fourth = dsub(M.power[DIST](4, s1, s2, s3, s4), dmul(dmul(FOUR, m1), m3))
                fourth = dadd(fourth, dsub(dmul(dmul(SIX, sq), m2), dmul(THREE, dmul(sq, sq))))
                return _excess(fourth, square)


def raw_of_powers[M: LawMoments, DIST: Int](n: Int, loc: D64, scale: D64, s1: D64, s2: D64, s3: D64, s4: D64) -> D64:
    """E (loc + scale z)^n from the closed raw moments, by Horner in loc."""
    var total = D64_ONE
    var weight = D64_ONE  # C(n, k) scale^k
    for k in range(1, n + 1):  # small-loop(the binomial's terms)
        weight = ddiv(dmul(dmul(weight, scale), dfrom_int(n - k + 1)), dfrom_int(k))
        total = dadd(dmul(total, loc), dmul(weight, M.power[DIST](k, s1, s2, s3, s4)))
    return total


@always_inline
def gamma_quotient(a: D64, b: D64) -> D64:
    """Gamma(a) / Gamma(b)."""
    return dexp(dsub(sd_gammaln(a), sd_gammaln(b)))
