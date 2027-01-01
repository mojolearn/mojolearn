# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE UNITS OF THE MULTIPLE COMPARISONS (lane w765b, 2026-12-23): scipy.stats `tukey_hsd` and `dunnett` and the confidence
intervals of their results, in the prep lane's program model (x_prep/common.mojo). x_prep/stats_multiple_entry.mojo stages
them. Their op words are further rows of the summary statistics' kind of the stage table (x_prep/stats_summary.mojo,
x_prep/stage_split.mojo): no kind is added.

ONE BODY EACH: the samples' means and sums of squares are `_fold` and `_finish` of x_prep/stats_summary.mojo, the normal
distribution function core/special_d64.mojo's.

THE TWO INTEGRALS. With s the root of a chi-square variable of v degrees of freedom over v and z a standard normal one:
  Tukey    P(range of k normal means / s <= q)    = E_s [ k E_z (Phi(z) - Phi(z - q s))^(k - 1) ]
  Dunnett  P(|T_i| <= c for all i)                = E_s E_z prod_i [ Phi((c s - l_i z) / r_i) - Phi((-c s - l_i z) / r_i) ]
           P(T_i <= c for all i)                  = E_s E_z prod_i Phi((c s - l_i z) / r_i)
where Dunnett's correlations are products, l_i^2 = n_i / (n_0 + n_i) and r_i^2 = 1 - l_i^2 (Dunnett 1955), so SciPy's
integral over as many dimensions as there are samples is this one over two, and nothing is drawn.
THE QUADRATURE is the trapezoid rule, whose error falls exponentially in 1 / step for an analytic integrand that vanishes at
both ends: over z on [-8.5, 8.5], step 1/8, or an eighth of the length r_i / l_i over which Dunnett's sharpest factor turns;
and over x = log s, whose density is proportional to exp(v x - v exp(2 x) / 2), at SQ_NODES places of w with
x = w + 1 - exp(-w): the tail exp(v x) to the left, 40 / v long, is a dozen units of x or 47 but never more than 4 of w, so few
degrees of freedom (Games and Howell's may be near 1) get as fine a step as many. One unit a place of s; the sums over s are
divided by the density's own sum. The probability is within 1e-13 for up to a hundred samples and 1e-10 for a thousand (the
rule's error for the double exponential tail of the largest of k normal values, step 1/8). SciPy integrates Tukey's
adaptively to the same digits, Dunnett's by random points to three or four.
THE CRITICAL VALUE by bisection of c = sinh(x), x in [-30, 30]: SQ_ROUNDS halvings leave a relative 1e-16.

Every product is pinned (`dmul`), a NaN answer is the one quiet NaN word. No state, no allocation, no launch.
"""
from x_prep.common import FP, IP, p, ldi
from core.prep_stage_words import SQ_BASE
from x_prep.stats_measures import _dk, _get_d, _put_d
from x_prep.stats_summary import _ipow
from core.d64_words import (
    D64, D64_ZERO, D64_ONE, D64_NAN, D64_HALF, D64_TWO, D64_INF, D64_NEG_INF, dadd, dsub, dmul, ddiv, dsqrt, dexp, dlog, disnan,
    dgt, dneg, dabs, dfrom_int, dmin, dmax,
)
from core.special_d64 import sd_ndtr
from core.tails_d64 import D_TAIL_GREATER, D_TAIL_LESS

comptime SQ_PAIRS = SQ_BASE + 0
comptime SQ_AGAINST = SQ_BASE + 1
#: three rows: Tukey's range, Dunnett's two-sided, his one-sided probability
comptime SQ_NODE = SQ_BASE + 2
comptime SQ_TAIL = SQ_BASE + 5
comptime SQ_START = SQ_BASE + 6
comptime SQ_STEP = SQ_BASE + 7
comptime SQ_BOUNDS = SQ_BASE + 8
comptime SQ_N = 9

comptime SQK_RANGE = 0
comptime SQK_TWO_SIDED = 1
comptime SQK_ONE_SIDED = 2

#: places of log s, and halvings of the critical value's bracket
comptime SQ_NODES = 384
comptime SQ_ROUNDS = 60


@always_inline
def _squares(f: FP, q: IP, u: Int) -> D64:
    """Sample u's sum of squares about its mean, from its mean square (word 1 of q) and its size (word 2)."""
    return dmul(_get_d(f, p(q, 1) + 2 * u), dfrom_int(ldi(f, p(q, 2) + u)))


def sq_pairs_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, SQUARE, SIZES, k, EQUAL, DIFF, SE, DF, STAT, POOLED]; t = i k + j. Tukey's (or, not EQUAL, Games and Howell's)
    comparison of samples i and j from their means and mean squares about them: the difference of the means, its standard
    error over sqrt(2), the degrees of freedom, and the studentized range of the pair (NaN below the diagonal: the pair above
    it is the same one, `sq_tail_unit`).
    EQUAL 2, t = 0: what every comparison under one variance reads, once a call: at DIFF the sum of the squares about the means
    of the first k samples and its degrees of freedom (POOLED of the others)."""
    var k = p(q, 3)
    if p(q, 4) == 2:
        var total = 0
        var squares = D64_ZERO
        for u in range(k):  # the samples
            total += ldi(f, p(q, 2) + u)
            squares = dadd(squares, _squares(f, q, u))
        _put_d(f, p(q, 5), squares)
        _put_d(f, p(q, 5) + 2, dfrom_int(total - k))
        return
    var i = t // k
    var j = t - i * k
    var ni = dfrom_int(ldi(f, p(q, 2) + i))
    var nj = dfrom_int(ldi(f, p(q, 2) + j))
    var gap = dsub(_get_d(f, p(q, 0) + 2 * i), _get_d(f, p(q, 0) + 2 * j))
    var se: D64
    var df: D64
    if p(q, 4) != 0:
        df = _get_d(f, p(q, 9) + 2)
        var by = dmul(D64_HALF, dadd(ddiv(D64_ONE, ni), ddiv(D64_ONE, nj)))
        se = dsqrt(dmul(by, ddiv(_get_d(f, p(q, 9)), df)))
    else:
        var mi = dsub(ni, D64_ONE)
        var mj = dsub(nj, D64_ONE)
        var vi = ddiv(ddiv(_squares(f, q, i), mi), ni)
        var vj = ddiv(ddiv(_squares(f, q, j), mj), nj)
        var both = dadd(vi, vj)
        se = dsqrt(dmul(D64_HALF, both))
        df = ddiv(dmul(both, both), dadd(ddiv(dmul(vi, vi), mi), ddiv(dmul(vj, vj), mj)))
    _put_d(f, p(q, 5) + 2 * t, gap)
    _put_d(f, p(q, 6) + 2 * t, se)
    _put_d(f, p(q, 7) + 2 * t, df)
    _put_d(f, p(q, 8) + 2 * t, ddiv(dabs(gap), se) if i <= j else D64_NAN)


def sq_against_unit(t: Int, f: FP, q: IP):
    """q = [MEAN, SQUARE, SIZES, k, ALT, DIFF, SE, STAT, C, DF, POOLED]; t = sample. Dunnett's comparison of sample t with the
    control (entry k of the tables): the difference of the means, its standard error, their quotient, the bound C the others
    are held to, and the degrees of freedom. POOLED: `sq_pairs_unit`'s, of the samples and the control."""
    var k = p(q, 3)
    var squares = _get_d(f, p(q, 10))
    var df = _get_d(f, p(q, 10) + 2)
    var gap = dsub(_get_d(f, p(q, 0) + 2 * t), _get_d(f, p(q, 0) + 2 * k))
    var by = dadd(ddiv(D64_ONE, dfrom_int(ldi(f, p(q, 2) + t))), ddiv(D64_ONE, dfrom_int(ldi(f, p(q, 2) + k))))
    var root = dsqrt(ddiv(squares, df))
    var stat = ddiv(ddiv(gap, dsqrt(by)), root)
    _put_d(f, p(q, 5) + 2 * t, gap)
    _put_d(f, p(q, 6) + 2 * t, dmul(root, dsqrt(by)))
    _put_d(f, p(q, 7) + 2 * t, stat)
    var bound = dabs(stat)
    if p(q, 4) == D_TAIL_GREATER:
        bound = stat
    elif p(q, 4) == D_TAIL_LESS:
        bound = dneg(stat)
    _put_d(f, p(q, 8) + 2 * t, bound)
    _put_d(f, p(q, 9) + 2 * t, df)


@always_inline
def _node[KIND: Int](t: Int, f: FP, q: IP):
    """q = [C, DF, k, LOADS, nz, REC, PLACES]; t = r SQ_NODES + u. At place u of log s for problem r (the bound C[r], the degrees of
    freedom DF[r]): the density, and the density times 1 less the probability given s. LOADS: k pairs (l_i, r_i), binary64.
    PLACES: the nz places of z, `sq_start_unit`'s, the same for every unit."""
    var r = t // SQ_NODES
    var u = t - r * SQ_NODES
    var c = _get_d(f, p(q, 0) + 2 * r)
    var df = _get_d(f, p(q, 1) + 2 * r)
    var k = p(q, 2)
    var weight = D64_NAN
    var part = D64_NAN
    if not disnan(c) and dgt(df, D64_ZERO):
        var ten = ddiv(dfrom_int(10), dsqrt(dmul(D64_TWO, df)))
        var low = dneg(dadd(ddiv(dfrom_int(40), df), ten))
        var high = dmin(ten, _dk[2.3]())
        # (both bounds of w lie beyond low's: x(low / 2) and x(-log(1 - low)) are below low)
        var first = dmax(dmul(D64_HALF, low), dneg(dlog(dsub(D64_ONE, low))))
        var w = dadd(first, dmul(dsub(high, first), ddiv(dfrom_int(u), dfrom_int(SQ_NODES - 1))))
        var back = dexp(dneg(w))
        var x = dadd(w, dsub(D64_ONE, back))
        # dx / dw times the density, whose logarithm is 0 at its top x = 0
        weight = dmul(dadd(D64_ONE, back),
                      dexp(dmul(df, dsub(x, dmul(D64_HALF, dsub(dexp(dmul(D64_TWO, x)), D64_ONE))))))
        var bound = dmul(c, dexp(x))
        var nz = p(q, 4)
        var inside = D64_ZERO
        var mass = D64_ZERO
        for i in range(nz):  # the places of z
            var z = _get_d(f, p(q, 6) + 6 * i)
            var phi = _get_d(f, p(q, 6) + 6 * i + 2)
            mass = dadd(mass, phi)
            comptime if KIND == SQK_RANGE:
                # (plain tails, here and below: shares of a sum that 1 is taken less, held to 1e-16 of 1)
                var held = dsub(_get_d(f, p(q, 6) + 6 * i + 4), sd_ndtr(dsub(z, bound)))
                inside = dadd(inside, dmul(phi, dmul(dfrom_int(k), _ipow(held, k - 1))))
            else:
                var all_ = phi
                for j in range(k):  # the samples
                    var load = dmul(_get_d(f, p(q, 3) + 4 * j), z)
                    var rest = _get_d(f, p(q, 3) + 4 * j + 2)
                    var one = sd_ndtr(ddiv(dsub(bound, load), rest))
                    comptime if KIND == SQK_TWO_SIDED:
                        one = dsub(one, sd_ndtr(ddiv(dsub(dneg(bound), load), rest)))
                    all_ = dmul(all_, one)
                inside = dadd(inside, all_)
        part = dmul(weight, dsub(D64_ONE, ddiv(inside, mass)))
    _put_d(f, p(q, 5) + 4 * t, weight)
    _put_d(f, p(q, 5) + 4 * t + 2, part)


@always_inline
def _beyond(f: FP, rec: Int) -> D64:
    """The probability beyond the bound from one problem's places, in [0, 1]."""
    var weights = D64_ZERO
    var parts = D64_ZERO
    for u in range(SQ_NODES):  # the places of log s
        weights = dadd(weights, _get_d(f, rec + 4 * u))
        parts = dadd(parts, _get_d(f, rec + 4 * u + 2))
    var r = ddiv(parts, weights)
    return r if disnan(r) else dmin(dmax(r, D64_ZERO), D64_ONE)


def sq_tail_unit(t: Int, f: FP, q: IP):
    """q = [REC, PV, FIRST, SIDE]; t = problem FIRST + t of PV. The p-value. SIDE not 0: the problems are the cells of a square of
    that side, one value for both orders of a pair: the cell on or above the diagonal writes both, and the other nothing."""
    var cell = p(q, 2) + t
    var side = p(q, 3)
    if side == 0:
        _put_d(f, p(q, 1) + 2 * cell, _beyond(f, p(q, 0) + 4 * SQ_NODES * t))
        return
    var i = cell // side
    var j = cell - i * side
    if i <= j:
        var pv = _beyond(f, p(q, 0) + 4 * SQ_NODES * t)
        _put_d(f, p(q, 1) + 2 * cell, pv)
        _put_d(f, p(q, 1) + 2 * (j * side + i), pv)


def sq_start_unit(t: Int, f: FP, q: IP):
    """q = [STATE, C, nz]; t = problem. The bracket [-30, 30] of x and its middle's bound, 0; or (nz not 0) t = place of z, one of nz
    from -8.5 to 8.5: z, its density but for the constant, and the probability below it, three binary64 words at STATE."""
    if p(q, 2) != 0:
        var z = dadd(_dk[-8.5](), dmul(dfrom_int(t), ddiv(dfrom_int(17), dfrom_int(p(q, 2) - 1))))
        _put_d(f, p(q, 0) + 6 * t, z)
        _put_d(f, p(q, 0) + 6 * t + 2, dexp(dneg(dmul(D64_HALF, dmul(z, z)))))
        _put_d(f, p(q, 0) + 6 * t + 4, sd_ndtr(z))
        return
    _put_d(f, p(q, 0) + 4 * t, dfrom_int(-30))
    _put_d(f, p(q, 0) + 4 * t + 2, dfrom_int(30))
    _put_d(f, p(q, 1) + 2 * t, D64_ZERO)


def sq_step_unit(t: Int, f: FP, q: IP):
    """q = [REC, STATE, C, LEVEL]; t = problem. The half of the bracket that holds the bound left with probability 1 - LEVEL
    beyond it, and the bound of its middle."""
    var beyond = _beyond(f, p(q, 0) + 4 * SQ_NODES * t)
    var at = p(q, 1) + 4 * t
    var low = _get_d(f, at)
    var high = _get_d(f, at + 2)
    var middle = dmul(D64_HALF, dadd(low, high))
    if dgt(beyond, dsub(D64_ONE, _get_d(f, p(q, 3)))):
        low = middle
    else:
        high = middle
    middle = dmul(D64_HALF, dadd(low, high))
    _put_d(f, at, low)
    _put_d(f, at + 2, high)
    var c = dmul(D64_HALF, dsub(dexp(middle), dexp(dneg(middle))))
    _put_d(f, p(q, 2) + 2 * t, D64_NAN if disnan(beyond) else c)


def sq_bounds_unit(t: Int, f: FP, q: IP):
    """q = [DIFF, SE, C, EACH, ALT, LOW, HIGH]; t = comparison. The interval of a difference: the bound C (one a comparison,
    EACH 1, or one for all, EACH 0) times its standard error to both sides, or to the side the alternative asks for."""
    var gap = _get_d(f, p(q, 0) + 2 * t)
    var reach = dmul(_get_d(f, p(q, 2) + 2 * t * p(q, 3)), _get_d(f, p(q, 1) + 2 * t))
    var low = dsub(gap, reach)
    var high = dadd(gap, reach)
    if p(q, 4) == D_TAIL_GREATER:
        high = D64_INF
    elif p(q, 4) == D_TAIL_LESS:
        low = D64_NEG_INF
    _put_d(f, p(q, 5) + 2 * t, low)
    _put_d(f, p(q, 6) + 2 * t, high)


@always_inline
def run_sq_unit[OP: Int](t: Int, f: FP, q: IP):
    comptime if OP == SQ_PAIRS:
        sq_pairs_unit(t, f, q)
    elif OP == SQ_AGAINST:
        sq_against_unit(t, f, q)
    elif OP < SQ_TAIL:
        _node[OP - SQ_NODE](t, f, q)
    elif OP == SQ_TAIL:
        sq_tail_unit(t, f, q)
    elif OP == SQ_START:
        sq_start_unit(t, f, q)
    elif OP == SQ_STEP:
        sq_step_unit(t, f, q)
    elif OP == SQ_BOUNDS:
        sq_bounds_unit(t, f, q)
