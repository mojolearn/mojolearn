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

THE SHARED NORMALS of a LinTS whose arms have features of their own: a draw is c_a + alpha (q_a' e + |w_a| e_a), e the s normals that the round's arms
share (bandits/linear_cells.mojo). Given e the draws are independent, with their centres moved by alpha q_a' e, and the probability is the integral
above; its mean over e is taken over TL_PAIRS held draws of e, each with its negative: those that suggest takes in the rounds from this one on. The
same record so has the same answer; its error falls as the root of their number, and there is none where the arms move alike.

An arm whose law has no width (a context of zeros, alpha = 0) is a point, and of points that are equal the first arm is taken, as BC_LARGEST does.

THE GRADIENT, of g_k the one in P(arm k). Integrating by parts, with q_j(y) = sum_(k != j) (g_j - g_k) f_k(y) prod_(i != j, k) F_i(y),
    in the centre of a normal draw j   integral of f_j q_j dy,      in its width   integral of f_j (y - c_j) / s_j q_j dy,
    in the sum S of an arm's rewards, a = a0 + S and b = b0 + n - S   -integral of (dF_j / dS) q_j dy,
    dF_j / dS (y) = integral up to y of f_j(t) (t - E t) dt,   E t = psi(a) - psi(b),   t the log-odds log(B / (1 - B)).
The last one is added up from piece to piece, and inside a piece by 16 nodes from its start to y. An arm whose law is a point (every arm's is then one)
has no slope: its probability is 0 or 1 and steps.

COST: an arm of K has about 9 K pieces of a normal law (a Beta law adds one a doubling of its reach), 16 nodes each, K factors a node; the gradient
the same pieces and nodes, a density beside each factor. Pure functions of words; no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfma, dfrom_f32, dfrom_int, dgt, dle, dlog, dlt, dmin, dmul, dneg, dsqrt, dsub, dto_f32,
)
from core.special_d64 import sd_digamma, sd_expit, sd_ndtr, sd_softplus
from core.special_dist_d64 import gl16_at
from core.tails_d64 import d_betainc, d_log_beta
from optimize.quad_words import QuadArgs
from bandits.arm_cells import bd_held_sum, bd_normal, bd_posterior
from bandits.linear_cells import bd_shared_row, bd_whitened
from bandits.words import BK_BETA, BK_LIN_TS, BK_NORMAL, BW, F_AB, F_AN, F_AT, F_D, F_K, F_P0, F_P1, F_ROUND, F_S, F_X, F_Z, fw

#: an arm's law: its centre and width, of a Beta law a and b, and what its density needs to hold 1: of a normal law 1 / (s sqrt(2 pi)), 0 of a point,
#: of a Beta law the logarithm of the factor
comptime TL_CENTRE = 0
comptime TL_WIDTH = 1
comptime TL_A = 2
comptime TL_B = 3
comptime TL_SCALE = 4
comptime TL_LEN = 5

#: the held draws of the shared normals, and the parts a probability's are split into, a thread each
comptime TL_PAIRS = 512
comptime TL_PARTS = 32

comptime _OVER_ROOT_2PI = UInt64(0x3FD9884533D43651)  # 1 / sqrt(2 pi)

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
        var moved = D64_ZERO
        var sum = bd_held_sum(w, arm, moved)
        # (the float32 shapes that BC_SCORE draws by; `moved` is 0 but in a call that moves the record by a little)
        var first = dadd(dfrom_f32(dto_f32(dadd(w[unsafe_offset=F_P0], sum))), moved)
        var second = dsub(dfrom_f32(dto_f32(dadd(w[unsafe_offset=F_P1], dsub(n, sum)))), moved)
        to[unsafe_offset=TL_CENTRE] = dlog(ddiv(first, second))
        to[unsafe_offset=TL_WIDTH] = dsqrt(dadd(ddiv(D64_ONE, first), ddiv(D64_ONE, second)))
        to[unsafe_offset=TL_A] = first
        to[unsafe_offset=TL_B] = second
        to[unsafe_offset=TL_SCALE] = dneg(d_log_beta(first, second))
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
        var s = fw(w, F_S)
        var z = w.unsafe_offset(fw(w, F_Z) + u * s)
        var beta = w.unsafe_offset(fw(w, F_AB))
        for j in range(s):  # the arm's own
            mean = dfma(z[unsafe_offset=j], beta[unsafe_offset=j], mean)
        to[unsafe_offset=TL_CENTRE] = mean
        to[unsafe_offset=TL_WIDTH] = dmul(w[unsafe_offset=F_P0], dsqrt(bd_whitened(w, row, arm, own, own.unsafe_offset(d))))
    comptime if KIND != BK_BETA:
        var width = to[unsafe_offset=TL_WIDTH]
        to[unsafe_offset=TL_SCALE] = ddiv(_OVER_ROOT_2PI, width) if dgt(width, D64_ZERO) else D64_ZERO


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
        if dgt(dabs(y), _FAR):  # (what is beyond is a tail's leading term; one site of each function for the two sides: a Metal kernel's size)
            var shape = second if dgt(y, D64_ZERO) else first
            var beyond = dexp(dneg(dadd(dfma(shape, dabs(y), dlog(shape)), d_log_beta(first, second))))
            return dsub(D64_ONE, beyond) if dgt(y, D64_ZERO) else beyond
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
    w[unsafe_offset=a.i1 + u] = _chance[BETA](w.unsafe_offset(a.i0 + TL_LEN * k * row), k, u - row * k)


@always_inline
def bd_law_shared(u: Int, a: QuadArgs, w: BW, own: BW):
    """BC_LAW_SHARED. q = V0 v of arm u % K in row u // K (bandits/linear_cells.mojo): how its draw moves with the round's s shared normals, over
    alpha; s words to i0 + s u. `own`: d + s words."""
    var k = fw(w, F_K)
    var d = fw(w, F_D)
    var s = fw(w, F_S)
    var row = u // k
    var rest = own.unsafe_offset(d)
    _ = bd_whitened(w, row, u - row * k, own, rest)
    for j in range(s):  # the shared numbers
        w[unsafe_offset=a.i0 + s * u + j] = bd_shared_row(w, rest, j)


@always_inline
def bd_chance_held(unit: Int, a: QuadArgs, w: BW, own: BW):
    """BC_CHANCE_HELD (module note THE SHARED NORMALS). Part unit % TL_PARTS of the probability of arm u % K in row u // K, u = unit // TL_PARTS, to
    i2 + unit: over its TL_PAIRS / TL_PARTS of the held draws, each and its negative, the mean of the probabilities given them. The laws at i0, q at
    i1. `own`: TL_LEN K words."""
    var k = fw(w, F_K)
    var s = fw(w, F_S)
    var u = unit // TL_PARTS
    var part = unit - u * TL_PARTS
    var row = u // k
    var arm = u - row * k
    var laws = w.unsafe_offset(a.i0 + TL_LEN * k * row)
    var moves = w.unsafe_offset(a.i1 + s * k * row)
    var alpha = w[unsafe_offset=F_P0]
    for t in range(TL_LEN * k):  # the arms' laws
        own[unsafe_offset=t] = laws[unsafe_offset=t]
    var each = TL_PAIRS // TL_PARTS
    var total = D64_ZERO
    for c in range(2 * each):  # the part's draws, and their negatives
        var first = UInt64((fw(w, F_ROUND) + row + part * each + (c >> 1)) * (s + k))
        for other in range(k):  # the arms
            var move = D64_ZERO
            for j in range(s):  # the shared normals
                move = dfma(moves[unsafe_offset=s * other + j], bd_normal(w, first + UInt64(j)), move)
            move = dmul(alpha, move)
            own[unsafe_offset=TL_LEN * other + TL_CENTRE] = dadd(laws[unsafe_offset=TL_LEN * other + TL_CENTRE], move if (c & 1) == 0 else dneg(move))
        total = dadd(total, _chance[False](own, k, arm))
    w[unsafe_offset=a.i2 + unit] = ddiv(total, dfrom_int(2 * TL_PAIRS))


@always_inline
def _chance[BETA: Bool](laws: BW, k: Int, arm: Int) -> D64:
    """The probability that the arm's draw is the largest of the k independent ones with these laws."""
    var law = laws.unsafe_offset(TL_LEN * arm)
    var centre = law[unsafe_offset=TL_CENTRE]
    comptime if not BETA:  # (a Beta law is never a point: its kernel holds the incomplete Beta function once)
        if not dgt(law[unsafe_offset=TL_WIDTH], D64_ZERO):
            return _all_below[False](laws, k, arm, centre)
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
    return ddiv(won, whole)


# ---------------------------------------------------------------- the gradient


@always_inline
def _mass[BETA: Bool](law: BW, y: D64) -> D64:
    """An arm's density at y."""
    var scale = law[unsafe_offset=TL_SCALE]
    comptime if BETA:
        return dexp(dadd(_beta_log(law, y), scale))
    else:
        return dmul(scale, _density[False](law, D64_ZERO, y))


@always_inline
def _rivals[BETA: Bool](laws: BW, bars: BW, k: Int, arm: Int, y: D64) -> D64:
    """q_arm(y) of the module note, in one pass over the other arms: with the factor F and the term t of each, the sum goes on as sum F + product t."""
    var product = D64_ONE
    var total = D64_ZERO
    var own = bars[unsafe_offset=arm]
    for j in range(k):  # the other arms
        if j == arm:
            continue
        var law = laws.unsafe_offset(TL_LEN * j)
        var below: D64
        var mass = D64_ZERO
        if dgt(law[unsafe_offset=TL_WIDTH], D64_ZERO):
            below = _below[BETA](law, y)
            mass = _mass[BETA](law, y)
        else:
            below = D64_ONE if dgt(y, law[unsafe_offset=TL_CENTRE]) else D64_ZERO
        total = dfma(total, below, dmul(product, dmul(dsub(own, bars[unsafe_offset=j]), mass)))
        product = dmul(product, below)
    return total


@always_inline
def _leaned(law: BW, mean: D64, low: D64, high: D64) -> D64:
    """The integral of a Beta law's f(t) (t - mean) from `low` to `high`, one piece."""
    var half = dmul(D64_HALF, dsub(high, low))
    var middle = dmul(D64_HALF, dadd(high, low))
    var total = D64_ZERO
    for t in range(16):  # the nodes
        var node = D64_ZERO
        var weight = D64_ZERO
        gl16_at(t >> 1, node, weight)
        var y = dfma(half, node if (t & 1) == 0 else dneg(node), middle)
        total = dfma(dmul(weight, _mass[True](law, y)), dsub(y, mean), total)
    return dmul(half, total)


@always_inline
def bd_chance_back[BETA: Bool](u: Int, a: QuadArgs, w: BW):
    """BC_CHANCE_BACK. Of the gradients at i1 + K row in the probabilities of row u // K, whose laws stand at i0 + TL_LEN K row, that in arm u % K's law
    (module note): in its centre, to i2 + u, and its width, to i3 + u; of a Beta law in the sum of the arm's rewards, to i2 + u."""
    var k = fw(w, F_K)
    var row = u // k
    var in_width = D64_ZERO
    w[unsafe_offset=a.i2 + u] = _chance_back[BETA](w.unsafe_offset(a.i0 + TL_LEN * k * row), w.unsafe_offset(a.i1 + k * row), k, u - row * k, in_width)
    comptime if not BETA:
        w[unsafe_offset=a.i3 + u] = in_width


@always_inline
def bd_chance_held_back(unit: Int, a: QuadArgs, w: BW, own: BW):
    """BC_CHANCE_HELD_BACK. The same of arms that share draws: part r = unit % TL_PARTS of the gradients of arm u % K in row u // K, u = unit // TL_PARTS,
    over the draws BC_CHANCE_HELD takes there: in its centre, its width and each of the s numbers of alpha q, which a draw e moves the centre by e_j times
    as much as. To i3 + ((s + 2) u + number) TL_PARTS + r; the laws at i0, q at i1, the gradients in the probabilities at i2. `own`: TL_LEN K + 2 s + 2
    words."""
    var k = fw(w, F_K)
    var s = fw(w, F_S)
    var u = unit // TL_PARTS
    var part = unit - u * TL_PARTS
    var row = u // k
    var arm = u - row * k
    var laws = w.unsafe_offset(a.i0 + TL_LEN * k * row)
    var moves = w.unsafe_offset(a.i1 + s * k * row)
    var bars = w.unsafe_offset(a.i2 + k * row)
    var normals = own.unsafe_offset(TL_LEN * k)
    var total = normals.unsafe_offset(s)
    var alpha = w[unsafe_offset=F_P0]
    for t in range(TL_LEN * k):  # the arms' laws
        own[unsafe_offset=t] = laws[unsafe_offset=t]
    for j in range(s + 2):  # the numbers
        total[unsafe_offset=j] = D64_ZERO
    var each = TL_PAIRS // TL_PARTS
    for c in range(2 * each):  # the part's draws, and their negatives
        var first = UInt64((fw(w, F_ROUND) + row + part * each + (c >> 1)) * (s + k))
        for j in range(s):  # the shared normals
            var e = bd_normal(w, first + UInt64(j))
            normals[unsafe_offset=j] = e if (c & 1) == 0 else dneg(e)
        for other in range(k):  # the arms
            var move = D64_ZERO
            for j in range(s):
                move = dfma(moves[unsafe_offset=s * other + j], normals[unsafe_offset=j], move)
            own[unsafe_offset=TL_LEN * other + TL_CENTRE] = dfma(alpha, move, laws[unsafe_offset=TL_LEN * other + TL_CENTRE])
        var in_width = D64_ZERO
        var in_centre = _chance_back[False](own, bars, k, arm, in_width)
        total[unsafe_offset=0] = dadd(total[unsafe_offset=0], in_centre)
        total[unsafe_offset=1] = dadd(total[unsafe_offset=1], in_width)
        for j in range(s):
            total[unsafe_offset=2 + j] = dfma(in_centre, normals[unsafe_offset=j], total[unsafe_offset=2 + j])
    for j in range(s + 2):
        w[unsafe_offset=a.i3 + ((s + 2) * u + j) * TL_PARTS + part] = ddiv(total[unsafe_offset=j], dfrom_int(2 * TL_PAIRS))


@always_inline
def _chance_back[BETA: Bool](laws: BW, bars: BW, k: Int, arm: Int, mut in_width: D64) -> D64:
    """Of the gradients `bars` in the probabilities of k independent draws with these laws that in the arm's centre, or in its sum; and in its width."""
    var law = laws.unsafe_offset(TL_LEN * arm)
    var centre = law[unsafe_offset=TL_CENTRE]
    var width = law[unsafe_offset=TL_WIDTH]
    var first = D64_ZERO
    var second = D64_ZERO
    if dgt(width, D64_ZERO):
        var mean = D64_ZERO
        var told = D64_ZERO  # dF / dS at the piece's start
        comptime if BETA:
            mean = dsub(sd_digamma(law[unsafe_offset=TL_A]), sd_digamma(law[unsafe_offset=TL_B]))
        var at = dsub(centre, _reach[BETA](law, True))
        var high = dadd(centre, _reach[BETA](law, False))
        while dlt(at, high):  # the pieces
            var end = _next_cut[BETA](laws, k, at, high)
            var half = dmul(D64_HALF, dsub(end, at))
            var middle = dmul(D64_HALF, dadd(end, at))
            for t in range(16):  # the nodes
                var node = D64_ZERO
                var weight = D64_ZERO
                gl16_at(t >> 1, node, weight)
                var y = dfma(half, node if (t & 1) == 0 else dneg(node), middle)
                var share = dmul(dmul(half, weight), _rivals[BETA](laws, bars, k, arm, y))
                comptime if BETA:
                    first = dsub(first, dmul(share, dadd(told, _leaned(law, mean, at, y))))
                else:
                    share = dmul(share, _mass[False](law, y))
                    first = dadd(first, share)
                    second = dfma(share, ddiv(dsub(y, centre), width), second)
            comptime if BETA:
                told = dadd(told, _leaned(law, mean, at, end))
            at = end
    in_width = second
    return first
