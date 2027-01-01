# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT ROUNDS TEACH A POLICY: the record after a batch of them, made where the column runs. A batch is added at once: each sum of the record gets the
batch's own, in runs of BD_RUN rounds whose sums are added in order, and what is made of the sums (a factor, the weights of a regression) is made once.
So telling n rounds one by one and together gives the same policy to rounding, but for the three that a round's own choice has a part in: EXP3, EXP4 and
the gradient policy take every round of a batch to have been chosen by the record as it stands (or with the propensities given), which it was.

LOGISTIC REWARDS: max_iter Newton steps, a fixed count, so the host reads nothing to end them (bandits/linear_cells.mojo LOGISTIC REWARDS). The loops
over a factor's columns and over the steps are the algorithm's own order. No state."""
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from bandits.admit import BdGiven, BdIds
from bandits.check import bd_check_on, bd_check_room, bd_unsure_on
from bandits.decide import BdRounds, bd_chances_on, bd_shares_on
from bandits.words import (
    BC_COPY, BC_CROSS, BC_FACTOR, BC_FOLD, BC_GAIN, BC_GRAM, BC_INVERSE, BC_LESS, BC_LOGIT, BC_LOWER, BC_PLACE, BC_PULL, BC_RADIUS, BC_REWARD_BACK, BC_RIGHT,
    BC_SCHUR, BC_START, BC_STEP, BC_TALLY, BC_UPPER, BC_USUAL, BH_P3, BH_ROUNDS, BK_BETA, BK_EXP3, BK_EXP3_IX, BK_EXP4, BK_EXP4_IX, BK_GRADIENT, BK_KL,
    BK_SOFTMAX, BdPlaces, F_AH, F_ARM, F_COUNT, F_LEN, F_ORDER, F_PROP, F_REW, F_START, RB_IMPLICIT, RB_LINEAR, RB_SHARE, RB_STEP, RB_SUMS, bd_has_experts, bd_is_linear, bd_is_logistic, bd_is_weighed, bd_runs,
)
from core.d64_words import dw


def bd_factor_on[C: WordColumn](mut c: C, src: Int, stride: Int, apart: Int, n: Int, count: Int, factor: Int, inverse: Int) raises:
    """Of `count` n x n matrices at `src` (rows `stride` apart, matrices `apart`) the Cholesky factors, to `factor`, and their inverses, to `inverse`."""
    for j in range(n):  # driver-loop: over the factor's columns, each of which reads the ones before it
        c.run[BC_FACTOR](count * (n - j), 0, 0, 4 * (j + 1), QuadArgs(j, src, factor, n, stride, apart))
    c.run[BC_INVERSE](count * n, 0, 0, n * n, QuadArgs(factor, inverse, n))


struct _Lists(ImplicitlyCopyable, Movable):
    """Where a call keeps its parts."""

    var arms: Int
    var rewards: Int
    var chances: Int
    var room: Int        # the checks' counts
    var parts: Int       # the runs' sums, 3 K of them
    var counts: Int      # the batch's rounds of each arm
    var start: Int
    var order: Int
    var own: Int         # what one kind of policy needs beside

    def __init__(out self, rounds: BdRounds):
        var n = rounds.n
        var k = rounds.head.places().k
        var runs = bd_runs(n)
        self.arms = rounds.end()
        self.rewards = self.arms + n
        self.chances = self.rewards + n
        self.room = self.chances + n
        var vectors = n * rounds.head.places().m if bd_has_experts(rounds.head.kind()) else n
        self.parts = self.room + bd_check_room(max(n, vectors))
        self.counts = self.parts + 3 * k * runs
        self.start = self.counts + k
        self.order = self.start + k * runs
        self.own = self.order + n


def _own_words(rounds: BdRounds) -> Int:
    var p = rounds.head.places()
    var n = rounds.n
    var kind = rounds.head.kind()
    if bd_is_logistic(kind):
        return p.k * (2 * p.d * p.d + 4 * p.d + 1) + 2 * n
    if bd_is_linear(kind):
        return p.k * (p.d * p.d + p.d) + 2 * p.s * p.s + 2 * p.s
    return p.m * bd_runs(n) + p.m + p.k + (rounds.cells() if bd_has_experts(kind) else p.k) + 1


def bd_learn_on[C: WordColumn](rounds: BdRounds, arms: BdGiven, rewards: BdGiven, chances: BdGiven, to: BdGiven, where: String) raises:
    """The record after the rounds, to `to`. `chances` of address 0: an arm's probability is the record's own."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var l = _Lists(rounds)
    var c = C(l.own + _own_words(rounds), 1)
    var frame = rounds.frame()
    frame[F_ARM] = UInt64(l.arms)
    frame[F_REW] = UInt64(l.rewards)
    frame[F_PROP] = UInt64(l.chances if chances.address != 0 else 0)
    frame[F_ORDER] = UInt64(l.order)
    frame[F_START] = UInt64(l.start)
    frame[F_COUNT] = UInt64(l.counts)
    c.put(0, frame^)
    rounds.load[C](c)
    var ids = BdIds()
    ids.load[C](c, l.arms, arms, n)
    c.load(l.rewards, rewards.address, n, False, rewards.there)
    c.load(l.chances, chances.address, n, False, chances.there)
    var shares = (kind == BK_KL or kind == BK_BETA or (bd_is_weighed(kind) and kind != BK_SOFTMAX and kind != BK_GRADIENT) or bd_is_logistic(kind))
    bd_check_on[C](c, n, p.k, l.room, shares, where)
    _ = ids.held()  # read by the launches the check waited for
    if bd_has_experts(kind):
        bd_unsure_on[C](c, rounds.advice_at(), n * p.m, p.k, l.room, String("advice"), where)
    var runs = bd_runs(n)
    c.run[BC_TALLY](p.k * runs, 0, 0, n // runs * 4, QuadArgs(l.parts, runs))
    if bd_is_weighed(kind) and kind != BK_SOFTMAX:
        _weights_on[C](c, rounds, l, runs)
    # (the counts, the sums and the squares stand one behind another, in the record as among the parts)
    c.run[BC_FOLD](3 * p.k, 0, 0, runs, QuadArgs(F_LEN + p.counts(), l.parts, runs, F_LEN + p.counts()))
    if bd_is_linear(kind):
        c.run[BC_FOLD](p.k, 0, 0, runs, QuadArgs(l.counts, l.parts, runs))
        c.run[BC_START](p.k * runs, 0, 0, p.k + runs, QuadArgs(l.parts, runs))
        c.run[BC_PLACE](n, 0, 0, 128, QuadArgs(0, runs))
        if bd_is_logistic(kind):
            _logistic_on[C](c, rounds, l, runs)
        else:
            _linear_on[C](c, rounds, l, runs)
    var told: List[UInt64] = [dw(head.numbers[BH_ROUNDS] + Float64(n))]
    c.put(F_LEN + BH_ROUNDS, told^)
    c.give(F_LEN, p.total(), to.address, to.wide, to.there)
    c.finish()


def bd_learn_bar_on[C: WordColumn](rounds: BdRounds, arms: BdGiven, rewards: BdGiven, chances: BdGiven, bar: BdGiven, to: BdGiven, where: String) raises:
    """Of the gradients `bar` in the record the rounds left those in their rewards, to `to`. The record of `rounds` is the one before them, by which
    the weights moved, or of a linear policy the one after, whose factors stand in it. Not for a logistic one."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var wide = p.wide()
    var experts = bd_has_experts(kind)
    var rows = n if experts else 1
    var taken = rounds.end()
    var told = taken + n
    var odds_given = told + n
    var bars = odds_given + n
    var answer = bars + p.total()
    var room = answer + n
    var own = room + bd_check_room(n)
    # of a policy with weights: their shares and the arms' probabilities; of a linear one what its solve needs
    var shares = own
    var odds = shares + p.m + p.k
    var right = own
    var white = right + p.k * wide
    var shared = white + p.k * p.d
    var below = shared + p.s * p.s
    var half = below + p.s
    var c = C(max(odds + rows * p.k, half + p.s), 1)
    var frame = rounds.frame()
    frame[F_ARM] = UInt64(taken)
    frame[F_REW] = UInt64(told)
    frame[F_PROP] = UInt64(odds_given if chances.address != 0 else 0)
    if bd_is_linear(kind):
        frame[F_AH] = UInt64(right)  # (the solve reads its sums there)
    c.put(0, frame^)
    rounds.load[C](c)
    c.load(told, rewards.address, n, False, rewards.there)
    c.load(odds_given, chances.address, n, False, chances.there)
    c.load(bars, bar.address, p.total(), False, bar.there)
    var ids = BdIds()
    ids.load[C](c, taken, arms, n)
    bd_check_on[C](c, n, p.k, room, False, where)
    _ = ids.held()  # read by the launches the check waited for
    var a = QuadArgs(bars, answer, odds, rows, p.m if experts else 0, bars + p.slopes())
    if bd_is_linear(kind):
        c.run[BC_RIGHT](p.k * wide, 0, 0, 1, QuadArgs(right, bars))
        _solved_on[C](c, p, white, shared, below, half, 0)
        c.run[BC_REWARD_BACK, RB_LINEAR](n, 0, 0, 4 * wide, a)
    elif bd_is_weighed(kind) and kind != BK_SOFTMAX:
        bd_shares_on[C](c, head, F_LEN + p.weights(), shares, shares)
        bd_chances_on[C](c, head, rows, shares, odds)
        if kind == BK_GRADIENT:
            c.run[BC_REWARD_BACK, RB_STEP](n, 0, 0, 4 * p.k, a)
        elif kind == BK_EXP3 or kind == BK_EXP4:
            c.run[BC_REWARD_BACK, RB_SHARE](n, 0, 0, 8 + 2 * p.m, a)
        else:
            c.run[BC_REWARD_BACK, RB_IMPLICIT](n, 0, 0, 8 + 2 * p.m, a)
    else:
        c.run[BC_REWARD_BACK, RB_SUMS](n, 0, 0, 6, a)
    c.give(answer, n, to.address, False, to.there)
    c.finish()


def _weights_on[C: WordColumn](mut c: C, rounds: BdRounds, l: _Lists, runs: Int) raises:
    """The logarithms of the weights, read and written in the record before its counts move."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var experts = bd_has_experts(kind)
    var gains = l.own
    var shares = gains + p.m * runs
    var odds = shares + p.m + p.k
    var usual = odds + (rounds.cells() if experts else p.k)
    var rows = rounds.n if experts else 1
    var at = F_LEN + p.weights()
    bd_shares_on[C](c, head, at, shares, shares)
    bd_chances_on[C](c, head, rows, shares, odds)
    var a = QuadArgs(gains, runs, odds, rows, usual, p.m)
    var work = 20 * (rounds.n // runs)
    if kind == BK_EXP3 or kind == BK_EXP4:
        c.run[BC_GAIN, 0](p.m * runs, 0, 0, work, a)
    elif kind == BK_EXP3_IX or kind == BK_EXP4_IX:
        c.run[BC_GAIN, 1](p.m * runs, 0, 0, work, a)
    else:
        c.run[BC_USUAL](1, 0, 0, 4 * p.k, QuadArgs(usual))
        c.run[BC_GAIN, 2](p.m * runs, 0, 0, work, a)
    c.run[BC_FOLD](p.m, 0, 0, runs, QuadArgs(at, gains, runs, at))


def _gram_work(rounds: BdRounds) -> Int:
    return 8 * (rounds.n // rounds.head.places().k + 1)


def _linear_on[C: WordColumn](mut c: C, rounds: BdRounds, l: _Lists, runs: Int) raises:
    """The sums of products, and the regression they make (bandits/linear_cells.mojo THE MODEL)."""
    var p = rounds.head.places()
    var wide = p.wide()
    var gram = F_LEN + p.gram()
    var slopes = F_LEN + p.slopes()
    var inverse = F_LEN + p.inverse()
    var factor = l.own
    var white = factor + p.k * p.d * p.d
    var shared = white + p.k * p.d
    var shared_factor = shared + p.s * p.s
    var right = shared_factor + p.s * p.s
    var half = right + p.s
    c.run[BC_GRAM, 0](p.k * wide * (wide + 1), 0, 0, _gram_work(rounds), QuadArgs(gram, slopes, gram, slopes, l.rewards, 0, runs))
    bd_factor_on[C](c, gram, wide, wide * wide, p.d, p.k, factor, inverse)
    _solved_on[C](c, p, white, shared, right, half, shared_factor)


def _solved_on[C: WordColumn](mut c: C, p: BdPlaces, white: Int, shared: Int, right: Int, half: Int, factor: Int) raises:
    """The coefficients of the sums at F_AH, to the record's places, by the arms' inverse factors there. `factor`: room for the shared part's, which is
    made; 0: its inverse stands in the record already."""
    var inverse = F_LEN + p.inverse()
    c.run[BC_CROSS](p.k * p.d * (p.s + 1), 0, 0, 2 * p.d, QuadArgs(white))
    if p.s > 0:
        var shared_inverse = F_LEN + p.shared_inverse()
        c.run[BC_SCHUR](p.s * (p.s + 1), 0, 0, 2 * p.k * (p.d + 1), QuadArgs(white, shared, right))
        if factor != 0:
            bd_factor_on[C](c, shared, p.s, p.s * p.s, p.s, 1, factor, shared_inverse)
        c.run[BC_LOWER](p.s, 0, 0, 2 * p.s, QuadArgs(half, shared_inverse, right, p.s))
        c.run[BC_UPPER](p.s, 0, 0, 2 * p.s, QuadArgs(F_LEN + p.beta(), shared_inverse, half, p.s))
        c.run[BC_LESS](p.k * p.d, 0, 0, 2 * p.s, QuadArgs(white))
    c.run[BC_UPPER](p.k * p.d, 0, 0, 2 * p.d, QuadArgs(F_LEN + p.theta(), inverse, white, p.d))


def _logistic_on[C: WordColumn](mut c: C, rounds: BdRounds, l: _Lists, runs: Int) raises:
    """Newton's steps from the record's thetas, then the curvature where they end."""
    ref head = rounds.head
    var p = head.places()
    var d = p.d
    var n = rounds.n
    var gram = F_LEN + p.gram()
    var inverse = F_LEN + p.inverse()
    var kept = F_LEN + p.theta()
    var curved = l.own                       # the objective's second derivatives
    var factor = curved + p.k * d * d
    var slopes = factor + p.k * d * d
    var half = slopes + p.k * d
    var step = half + p.k * d
    var theta = step + p.k * d
    var longest = theta + p.k * d
    var weight = longest + p.k
    var rest = weight + n
    var gram_work = _gram_work(rounds)
    c.run[BC_RADIUS](p.k, 0, 0, gram_work * d, QuadArgs(longest, runs))
    c.run[BC_COPY](p.k * d, 0, 0, 1, QuadArgs(theta, kept))
    for _ in range(head.whole(BH_P3)):  # driver-loop: over Newton's steps, each from where the one before ended
        c.run[BC_LOGIT](n, 0, 0, 2 * d + 30, QuadArgs(theta, weight, rest))
        c.run[BC_GRAM, 1](p.k * d * (d + 1), 0, 0, gram_work, QuadArgs(curved, slopes, gram, 0, rest, weight, runs))
        c.run[BC_PULL](p.k * d, 0, 0, 2 * d, QuadArgs(slopes, theta))
        bd_factor_on[C](c, curved, d, d * d, d, p.k, factor, inverse)
        c.run[BC_LOWER](p.k * d, 0, 0, 2 * d, QuadArgs(half, inverse, slopes, d))
        c.run[BC_UPPER](p.k * d, 0, 0, 2 * d, QuadArgs(step, inverse, half, d))
        c.run[BC_STEP](p.k, 0, 0, 4 * d + 60, QuadArgs(step, theta, longest))
    c.run[BC_LOGIT](n, 0, 0, 2 * d + 30, QuadArgs(theta, weight, rest))
    c.run[BC_GRAM, 1](p.k * d * (d + 1), 0, 0, gram_work, QuadArgs(gram, slopes, gram, 0, rest, weight, runs))
    bd_factor_on[C](c, gram, d, d * d, d, p.k, factor, inverse)
    c.run[BC_COPY](p.k * d, 0, 0, 1, QuadArgs(kept, theta))
