# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE PROBABILITY THAT A THOMPSON SAMPLER TAKES AN ARM, one function a launch (bandits/cells.mojo; the driver: bandits/decide.mojo
`bd_thompson_on`). The arms' draws X_j are independent, so

    P(arm k) = integral of f_k(y) prod_(j != k) F_j(y) dy,

f the density and F the distribution function of an arm's draw. A normal draw (GaussianTS, LinTS and LogisticTS without features shared by the
arms) is integrated as it is, a Beta draw B over y = log(B / (1 - B)), where its density B^a (1 - B)^b has no pole for any a, b > 0.

THE PIECES. The integral is cut at every arm's centre c_j and at c_j -+ s_j, 2 s_j, 4 s_j and so on, s_j the width of its law, as far as its law
reaches: between two cuts every factor is smooth on the piece's own length, wide and narrow laws together. Each piece takes the 16 nodes of Gauss
and Legendre. The integral of f_k by the same nodes divides it, so no constant of a density is needed. The cuts are found one after another, each
the least above the one before, so nothing is sorted or kept.

An arm whose law has no width (a context of zeros, alpha = 0) is a point, and of points that are equal the first arm is taken, as BC_LARGEST does.

COST: an arm of K has about 9 K pieces of a normal law (a Beta law adds one a doubling of its reach), 16 nodes each, K factors a node. Pure functions
of words; no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dexp, dfma, dfrom_f32, dgt, dle, dlog, dlt, dmin, dmul, dneg, dsqrt, dsub, dto_f32,
)
from core.special_d64 import sd_expit, sd_ndtr, sd_softplus
from core.special_dist_d64 import gl16_at
from core.tails_d64 import d_betainc, d_log_beta
from optimize.quad_words import QuadArgs
from bandits.arm_cells import bd_posterior
from bandits.linear_cells import bd_whitened
from bandits.words import BK_BETA, BK_LIN_TS, BK_NORMAL, BW, F_AN, F_AS, F_AT, F_D, F_K, F_P0, F_P1, F_X, fw

#: an arm's law: its centre and width, and of a Beta law a and b
comptime TL_CENTRE = 0
comptime TL_WIDTH = 1
comptime TL_A = 2
comptime TL_B = 3
comptime TL_LEN = 4

#: past 8.5 widths a normal law holds less than 1e-16
comptime _NORMAL_REACH = UInt64(0x4021000000000000)
comptime _FORTY = UInt64(0x4044000000000000)  # e^-40: what is left of a tail
comptime _EIGHT = UInt64(0x4020000000000000)
comptime _FAR = UInt64(0x4085E00000000000)    # 700: past it a probability and its rest are not both float64 numbers


@always_inline
def bd_law[KIND: Int](u: Int, a: QuadArgs, w: BW, own: BW):
    """BC_LAW. The law of the draw of arm u % K in row u // K, to i0 + TL_LEN u. KIND: BK_NORMAL, BK_BETA, or BK_LIN_TS for every policy of a context.
    `own`: D words of the last."""
    var k = fw(w, F_K)
    var row = u // k
    var arm = u - row * k
    var to = w.unsafe_offset(a.i0 + TL_LEN * u)
    to[unsafe_offset=TL_A] = D64_ZERO
    to[unsafe_offset=TL_B] = D64_ZERO
    comptime if KIND == BK_BETA:
        var n = w[unsafe_offset=fw(w, F_AN) + arm]
        var sum = w[unsafe_offset=fw(w, F_AS) + arm]
        # (the float32 shapes that BC_SCORE draws by)
        var first = dfrom_f32(dto_f32(dadd(w[unsafe_offset=F_P0], sum)))
        var second = dfrom_f32(dto_f32(dadd(w[unsafe_offset=F_P1], dsub(n, sum))))
        to[unsafe_offset=TL_CENTRE] = dlog(ddiv(first, second))
        to[unsafe_offset=TL_WIDTH] = dsqrt(dadd(ddiv(D64_ONE, first), ddiv(D64_ONE, second)))
        to[unsafe_offset=TL_A] = first
        to[unsafe_offset=TL_B] = second
    elif KIND == BK_NORMAL:
        var precision = D64_ZERO
        to[unsafe_offset=TL_CENTRE] = bd_posterior(w, arm, precision)
        to[unsafe_offset=TL_WIDTH] = ddiv(D64_ONE, dsqrt(precision))
    else:
        var d = fw(w, F_D)
        var x = w.unsafe_offset(fw(w, F_X) + row * d)
        var theta = w.unsafe_offset(fw(w, F_AT) + arm * d)
        var mean = D64_ZERO
        for p in range(d):  # the context's numbers
            mean = dfma(x[unsafe_offset=p], theta[unsafe_offset=p], mean)
        to[unsafe_offset=TL_CENTRE] = mean
        to[unsafe_offset=TL_WIDTH] = dmul(w[unsafe_offset=F_P0], dsqrt(bd_whitened(w, row, arm, own, own.unsafe_offset(d))))


@always_inline
def _reach[BETA: Bool](law: BW, below: Bool) -> D64:
    """How far from its centre an arm's law goes, below it or above."""
    var width = law[unsafe_offset=TL_WIDTH]
    comptime if BETA:
        # (the tails fall as e^(a y) and e^(-b y))
        return dfma(_EIGHT, width, ddiv(_FORTY, law[unsafe_offset=TL_A if below else TL_B]))
    else:
        return dmul(_NORMAL_REACH, width)


@always_inline
def _next_cut[BETA: Bool](laws: BW, k: Int, at: D64, high: D64) -> D64:
    """The least cut above `at`, `high` where there is none below it."""
    var best = high
    for j in range(k):  # the arms
        var law = laws.unsafe_offset(TL_LEN * j)
        var centre = law[unsafe_offset=TL_CENTRE]
        var width = law[unsafe_offset=TL_WIDTH]
        if dgt(centre, at):
            best = dmin(best, centre)
        if not dgt(width, D64_ZERO):
            continue
        var most = _reach[BETA](law, False)
        var step = width
        while dle(step, most):  # (the cuts above the centre ascend)
            var cut = dadd(centre, step)
            if dgt(cut, at):
                best = dmin(best, cut)
                break
            step = dmul(D64_TWO, step)
        most = _reach[BETA](law, True)
        step = width
        while dle(step, most):  # (those below it descend)
            var cut = dsub(centre, step)
            if not dgt(cut, at):
                break
            best = dmin(best, cut)
            step = dmul(D64_TWO, step)
    return best


@always_inline
def _beta_log(law: BW, y: D64) -> D64:
    """The logarithm of B^a (1 - B)^b at log(B / (1 - B)) = y."""
    return dneg(dadd(dmul(law[unsafe_offset=TL_A], sd_softplus(dneg(y))), dmul(law[unsafe_offset=TL_B], sd_softplus(y))))


@always_inline
def _density[BETA: Bool](law: BW, peak: D64, y: D64) -> D64:
    """An arm's density at y over its value at the centre; `peak`: of a Beta law `_beta_log` there."""
    comptime if BETA:
        return dexp(dsub(_beta_log(law, y), peak))
    else:
        var z = ddiv(dsub(y, law[unsafe_offset=TL_CENTRE]), law[unsafe_offset=TL_WIDTH])
        return dexp(dneg(dmul(D64_HALF, dmul(z, z))))


@always_inline
def _below[BETA: Bool](law: BW, y: D64) -> D64:
    """The probability that an arm's draw is below y; the arm has a width."""
    comptime if BETA:
        var first = law[unsafe_offset=TL_A]
        var second = law[unsafe_offset=TL_B]
        if dgt(y, _FAR):  # (the rest is its tail's leading term)
            return dsub(D64_ONE, dexp(dneg(dadd(dfma(second, y, dlog(second)), d_log_beta(first, second)))))
        if dlt(y, dneg(_FAR)):
            return dexp(dsub(dmul(first, y), dadd(dlog(first), d_log_beta(first, second))))
        return d_betainc(first, second, sd_expit(y), sd_expit(dneg(y)))
    else:
        return sd_ndtr(ddiv(dsub(y, law[unsafe_offset=TL_CENTRE]), law[unsafe_offset=TL_WIDTH]))


@always_inline
def _all_below[BETA: Bool](laws: BW, k: Int, arm: Int, y: D64) -> D64:
    """The probability that no other arm's draw is above y; a point at y itself is no better where it comes later."""
    var product = D64_ONE
    for j in range(k):  # the other arms
        if j == arm:
            continue
        var law = laws.unsafe_offset(TL_LEN * j)
        if dgt(law[unsafe_offset=TL_WIDTH], D64_ZERO):
            product = dmul(product, _below[BETA](law, y))
        else:
            var point = law[unsafe_offset=TL_CENTRE]
            if dgt(point, y) or (deq(point, y) and j < arm):
                return D64_ZERO
    return product


@always_inline
def bd_chance[BETA: Bool](u: Int, a: QuadArgs, w: BW):
    """BC_CHANCE. The probability of arm u % K in row u // K, whose laws stand at i0 + TL_LEN K row, to i1 + u."""
    var k = fw(w, F_K)
    var row = u // k
    var arm = u - row * k
    var laws = w.unsafe_offset(a.i0 + TL_LEN * k * row)
    var law = laws.unsafe_offset(TL_LEN * arm)
    var centre = law[unsafe_offset=TL_CENTRE]
    if not dgt(law[unsafe_offset=TL_WIDTH], D64_ZERO):
        w[unsafe_offset=a.i1 + u] = _all_below[BETA](laws, k, arm, centre)
        return
    var peak = D64_ZERO
    comptime if BETA:
        peak = _beta_log(law, centre)
    var at = dsub(centre, _reach[BETA](law, True))
    var high = dadd(centre, _reach[BETA](law, False))
    var won = D64_ZERO
    var whole = D64_ZERO
    while dlt(at, high):  # the pieces
        var end = _next_cut[BETA](laws, k, at, high)
        var half = dmul(D64_HALF, dsub(end, at))
        var middle = dmul(D64_HALF, dadd(end, at))
        for t in range(16):  # the nodes
            var node = D64_ZERO
            var weight = D64_ZERO
            gl16_at(t >> 1, node, weight)
            var y = dfma(half, node if (t & 1) == 0 else dneg(node), middle)
            var mass = dmul(dmul(half, weight), _density[BETA](law, peak, y))
            if dgt(mass, D64_ZERO):
                whole = dadd(whole, mass)
                won = dfma(mass, _all_below[BETA](laws, k, arm, y), won)
        at = end
    w[unsafe_offset=a.i1 + u] = ddiv(won, whole)
