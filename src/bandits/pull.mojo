# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE GRADIENTS OF observe, AND OF THE ARMS' NUMBERS IN THE RECORD: the drivers of bandits/pull_cells.mojo (the mathematics) and of BC_ARM_BACK,
BC_ODDS_BACK, BC_TOLD_BACK and BC_LEAN_BACK in bandits/arm_cells.mojo. Each makes what its `wrt` asks for and nothing else, where the column runs; the
host reads how many arms are none of the policy's.

WHICH RECORD. A policy without contexts was moved by the record before the batch, whose weights' probabilities the rounds had. A regression's gradient
is made by the record after it, whose factors made the coefficients; of a logistic one the gradient in the record before reads that one's precision and
coefficients beside. No state."""
from core.d64_words import D64_ONE
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven, WordIds
from bandits.check import bd_check_on, bd_check_room
from bandits.decide import BdRounds, bd_chances_on, bd_laws_on, bd_shares_on
from bandits.learn import bd_listed_on, bd_solved_on
from bandits.pull_cells import bd_width_parts
from bandits.thompson_cells import TL_LEN, TL_PAIRS, TL_PARTS
from bandits.words import (
    BC_ADVISE, BC_ARM_BACK, BC_BENT, BC_BETA_BACK, BC_CHANCE_BACK, BC_CHANCE_HELD_BACK, BC_LAW_SHARED, BC_COPY, BC_LINEAR_BACK, BC_CROSS_BACK, BC_CURVE_BACK, BC_FOLD, BC_GAIN, BC_GRAM_BACK, BC_HALF, BC_INVERSE_BACK, BC_LEAN_BACK,
    BC_LOGIT, BC_LOGIT_BACK, BC_LOWER, BC_ODDS_BACK, BC_PROB_BACK, BC_PROB_PART, BC_RECORD_BACK, BC_REWARD_BACK, BC_RIGHT, BC_ROUND_BACK,
    BC_SHARED_BACK, BC_SLOPES, BC_STATE_BACK, BC_TALLY, BC_TIMES, BC_TOLD_BACK, BC_UPPER, BC_USUAL, BC_WIDTH_BACK, BK_BETA, BK_EPSILON, BK_EXP3, BK_EXP4,
    BK_GRADIENT, BK_KL, BK_LIN_TS, BK_LIN_UCB, BK_LOGIT_TS, BK_LOGIT_UCB, BK_NORMAL, BK_SOFTMAX, BK_TUNED, BdPlaces, F_AH, F_ARM, F_COUNT,
    F_LEN, F_ORDER, F_PROP, F_REW, F_START, GF_GIVEN, GF_IMPLICIT, GF_SHARE, RB_IMPLICIT, RB_LINEAR, RB_LOGISTIC, RB_SHARE, RB_STEP, RB_SUMS, WRT_ADVICE,
    WRT_ARM_FEATURES, WRT_CONTEXTS, WRT_PROPENSITIES, WRT_REWARDS, WRT_STATE, bd_has_experts, bd_is_linear, bd_is_logistic, bd_is_weighed, bd_runs,
)


struct _Room(Movable):
    """The words of a column as a driver lays them out, one part behind another."""

    var end: Int

    def __init__(out self, end: Int):
        self.end = end

    def part(mut self, count: Int) -> Int:
        """The first word of a part of `count` words."""
        var at = self.end
        self.end += count
        return at


# ---------------------------------------------------------------- the arms' numbers, in the record


def bd_scored_state_bar_on[C: WordColumn](rounds: BdRounds, bar: WordGiven, to: WordGiven) raises:
    """Of the gradients `bar` in the arms' numbers in n rounds (bd_scored_on) that in the record, to `to`. Not for EXP4, which has none. A Beta draw's
    is that of the quantile at the draw's level (bandits/arm_cells.mojo `_beta_slope`)."""
    ref head = rounds.head
    var p = head.places()
    var n = rounds.n
    var runs = bd_runs(n)
    var linear = bd_is_linear(head.kind())
    var room = _Room(rounds.end())
    var g = room.part(rounds.cells())
    var answer = room.part(p.total())
    var kind = head.kind()
    var wide = bd_width_parts(p.d, p.s) if linear and not _is_mean(kind) else 0
    var parts = room.part(rounds.cells() * wide if linear else p.k * runs)
    var shared = room.part(p.k * p.s * (p.s + 1))
    var folded = room.part(p.k)
    var c = C(room.end, 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    c.load(g, bar.address, rounds.cells(), bar.wide, bar.there)
    c.run[BC_COPY](p.total(), 0, 0, 1, QuadArgs(answer))
    if linear:
        var a = QuadArgs(g, parts, answer + p.inverse(), F_LEN + p.inverse())
        var b = QuadArgs(g, parts, shared)
        var work = 24 * (p.d + 2) * (p.wide() + 2) + 24 * p.s * p.s
        if kind == BK_LIN_UCB or kind == BK_LOGIT_UCB:
            c.run[BC_WIDTH_BACK, 1](rounds.cells(), 0, 0, work, a)
            _record_back_on[C, 1](c, p, n, a, b)
        elif kind == BK_LIN_TS or kind == BK_LOGIT_TS:
            c.run[BC_WIDTH_BACK, 2](rounds.cells(), 0, 0, work + 400 * (p.s + 1), a)
            _record_back_on[C, 2](c, p, n, a, b)
        else:
            _record_back_on[C, 0](c, p, n, a, b)
        # (V0 and beta stand one behind the other)
        c.run[BC_FOLD](p.s * (p.s + 1), 0, 0, p.k, QuadArgs(answer + p.shared_inverse(), shared, p.k))
    elif kind == BK_BETA:
        # (a Beta draw's slope in the sum is its own in every round, so an arm goes through its rounds itself)
        c.run[BC_BETA_BACK](p.k, 0, 0, 2000 * n, QuadArgs(g, answer, n))
    else:
        c.run[BC_PROB_PART](p.k * runs, 0, 0, n // runs, QuadArgs(g, runs, parts))
        c.run[BC_FOLD](p.k, 0, 0, runs, QuadArgs(folded, parts, runs))
        var a = QuadArgs(folded, answer)
        if kind == BK_TUNED:
            c.run[BC_ARM_BACK, BK_TUNED](p.k, 0, 0, 200, a)
        elif kind == BK_KL:
            c.run[BC_ARM_BACK, BK_KL](p.k, 0, 0, 10000, a)
        elif kind == BK_NORMAL:
            c.run[BC_ARM_BACK, BK_NORMAL](p.k, 0, 0, 10, a)
        elif kind == BK_SOFTMAX:
            c.run[BC_ARM_BACK, BK_SOFTMAX](p.k, 0, 0, 10, a)
        elif bd_is_weighed(kind):
            c.run[BC_ARM_BACK, BK_EXP3](p.k, 0, 0, 2, a)
        else:  # (UCB1's width has no part of the sums: a mean's slope)
            c.run[BC_ARM_BACK, BK_EPSILON](p.k, 0, 0, 10, a)
    c.give(answer, p.total(), to.address, to.wide, to.there)
    c.finish()


def _shared_bar_on[C: WordColumn](rounds: BdRounds, bar: WordGiven, wrt: Int, to: WordGiven) raises:
    """`bd_thompson_bar_on` of arms that share draws: the mean over the held ones of the gradients given them, in each arm's centre and width and in how its
    draw moves with the shared normals."""
    ref head = rounds.head
    var p = head.places()
    var units = rounds.cells()
    var numbers = p.s + 2
    var count = p.total()
    if wrt == WRT_CONTEXTS:
        count = rounds.n * p.d
    elif wrt == WRT_ARM_FEATURES:
        count = units * p.s
    var room = _Room(rounds.end())
    var g = room.part(units)
    var laws = room.part(TL_LEN * units)
    var moves = room.part(units * p.s)
    var parts = room.part(units * numbers * TL_PARTS)
    var told = room.part(units * numbers)
    var centre = room.part(units)
    var ones = room.part(units)
    var in_x = room.part(rounds.n * p.d)
    var in_z = room.part(units * p.s)
    var answer = room.part(p.total())
    var turned = room.part(units * bd_width_parts(p.d, p.s) if wrt == WRT_STATE else 0)
    var shared = room.part(p.k * p.s * (p.s + 1))
    var c = C(room.end, 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    c.load(g, bar.address, units, bar.wide, bar.there)
    c.put(ones, List[UInt64](length=units, fill=D64_ONE))
    bd_laws_on[C](c, head, rounds.n, laws)
    var wide = p.wide()
    c.run[BC_LAW_SHARED](units, wide, 0, 8 * (wide + 2) * (wide + 2), QuadArgs(moves))
    c.run[BC_CHANCE_HELD_BACK](units * TL_PARTS, TL_LEN * p.k + 2 * p.s + 2, 0, 2 * TL_PAIRS // TL_PARTS * 144 * p.k * p.k * 150, QuadArgs(laws, moves, g, parts))
    c.run[BC_FOLD](units * numbers, 0, 0, TL_PARTS, QuadArgs(told, parts, TL_PARTS))
    c.run[BC_COPY](units, 0, 0, 1, QuadArgs(centre, told, numbers))
    if wrt != WRT_STATE:
        c.run[BC_LINEAR_BACK, 4](rounds.n, 2 * wide, 0, 24 * p.k * (wide + 2) * (wide + 2), QuadArgs(centre, in_x, in_z, told))
        c.give(in_x if wrt == WRT_CONTEXTS else in_z, count, to.address, to.wide, to.there)
        c.finish()
        return
    c.run[BC_COPY](count, 0, 0, 1, QuadArgs(answer))
    var a = QuadArgs(ones, turned, answer + p.inverse(), F_LEN + p.inverse(), told)
    c.run[BC_WIDTH_BACK, 4](units, 0, 0, 24 * (wide + 2) * (wide + 2), a)
    c.run[BC_RECORD_BACK, 1](p.theta() - p.inverse(), 0, 0, 3 * rounds.n, a)
    c.run[BC_RECORD_BACK, 0](p.k * p.d, 0, 0, 3 * rounds.n, QuadArgs(centre, 0, answer + p.theta(), F_LEN + p.theta()))
    c.run[BC_SHARED_BACK, 1](p.k * p.s * (p.s + 1), 0, 0, 3 * rounds.n, QuadArgs(centre, turned, shared))
    c.run[BC_FOLD](p.s * (p.s + 1), 0, 0, p.k, QuadArgs(answer + p.shared_inverse(), shared, p.k))
    c.give(answer, count, to.address, to.wide, to.there)
    c.finish()


def bd_thompson_bar_on[C: WordColumn](rounds: BdRounds, bar: WordGiven, wrt: Int, to: WordGiven) raises:
    """Of the gradients `bar` in a Thompson sampler's probabilities (bd_thompson_on) that in its record, or by `wrt` (WRT_*) in its contexts or its arms'
    features, to `to`. What the probabilities are made of is the centre and the width of each arm's draw (bandits/thompson_cells.mojo), and those pass theirs
    on as a mean and a bound's width do. Where no context tells two rounds apart the rounds' gradients are added first."""
    ref head = rounds.head
    var p = head.places()
    if p.s > 0:
        _shared_bar_on[C](rounds, bar, wrt, to)
        return
    var by_contexts = wrt == WRT_CONTEXTS
    var kind = head.kind()
    var n = rounds.n
    var runs = bd_runs(n)
    var linear = bd_is_linear(kind)
    var rows = n if linear else 1
    var units = rows * p.k
    var count = n * p.d if by_contexts else p.total()
    var by_width = linear and not by_contexts
    var room = _Room(rounds.end())
    var g = room.part(rounds.cells())
    var answer = room.part(count)
    var laws = room.part(TL_LEN * units)
    var parts = room.part(0 if linear else p.k * runs)
    var folded = room.part(0 if linear else p.k)
    var centre = room.part(units)
    var width = room.part(units)
    var turned = room.part(units * bd_width_parts(p.d, 0) if by_width else 0)
    var c = C(room.end, 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    c.load(g, bar.address, rounds.cells(), bar.wide, bar.there)
    bd_laws_on[C](c, head, rows, laws)
    if not by_contexts:
        c.run[BC_COPY](count, 0, 0, 1, QuadArgs(answer))
    if not linear:
        c.run[BC_PROB_PART](p.k * runs, 0, 0, n // runs, QuadArgs(g, runs, parts))
        c.run[BC_FOLD](p.k, 0, 0, runs, QuadArgs(folded, parts, runs))
    # (9 pieces an arm, 16 nodes a piece, a factor and a density an arm)
    if kind == BK_BETA:
        c.run[BC_CHANCE_BACK, 1](units, 0, 0, 144 * p.k * (p.k * 2200 + 3200), QuadArgs(laws, folded, answer + p.sums()))
    else:
        c.run[BC_CHANCE_BACK, 0](units, 0, 0, 144 * p.k * p.k * 150, QuadArgs(laws, g if linear else folded, centre, width))
    if by_contexts:
        c.run[BC_LINEAR_BACK, 3](n, 2 * p.d, 0, 24 * p.k * (p.d + 2) * (p.d + 2), QuadArgs(centre, answer, 0, width))
    elif linear:
        var a = QuadArgs(width, turned, answer + p.inverse(), F_LEN + p.inverse())
        c.run[BC_WIDTH_BACK, 1](units, 0, 0, 24 * (p.d + 2) * (p.d + 2), a)
        c.run[BC_RECORD_BACK, 1](p.k * p.d * p.d, 0, 0, 3 * n, a)
        c.run[BC_RECORD_BACK, 0](p.k * p.d, 0, 0, 3 * n, QuadArgs(centre, 0, answer + p.theta(), F_LEN + p.theta()))
    elif kind == BK_NORMAL:
        c.run[BC_ARM_BACK, BK_NORMAL](p.k, 0, 0, 10, QuadArgs(centre, answer))
    c.give(answer, count, to.address, to.wide, to.there)
    c.finish()


def _is_mean(kind: Int) -> Bool:
    """Whether a regression's arms are judged by their means alone."""
    return not (kind == BK_LIN_UCB or kind == BK_LIN_TS or kind == BK_LOGIT_UCB or kind == BK_LOGIT_TS)


def _record_back_on[C: WordColumn, FORM: Int](mut c: C, p: BdPlaces, n: Int, a: QuadArgs, b: QuadArgs) raises:
    c.run[BC_RECORD_BACK, FORM](p.shared_inverse() - p.inverse(), 0, 0, 3 * n, a)
    c.run[BC_SHARED_BACK, FORM](p.k * p.s * (p.s + 1), 0, 0, 3 * n, b)


# ---------------------------------------------------------------- observe


struct _Batch(Movable):
    """Where a gradient of observe keeps the batch and the gradients it is given."""

    var arms: Int
    var rewards: Int
    var chances: Int
    var bars: Int
    var check: Int

    def __init__(out self, mut room: _Room, rounds: BdRounds):
        var n = rounds.n
        self.arms = room.part(n)
        self.rewards = room.part(n)
        self.chances = room.part(n)
        self.bars = room.part(rounds.head.places().total())
        self.check = room.part(bd_check_room(n))

    def frame(self, rounds: BdRounds, chances: WordGiven) -> List[UInt64]:
        var words = rounds.frame()
        words[F_ARM] = UInt64(self.arms)
        words[F_REW] = UInt64(self.rewards)
        words[F_PROP] = UInt64(self.chances if chances.address != 0 else 0)
        return words^

    def load[C: WordColumn](self, mut c: C, rounds: BdRounds, arms: WordGiven, rewards: WordGiven, chances: WordGiven, bar: WordGiven, where: String) raises:
        """The batch, its arms checked."""
        var p = rounds.head.places()
        rounds.load[C](c)
        c.load(self.rewards, rewards.address, rounds.n, rewards.wide, rewards.there)
        c.load(self.chances, chances.address, rounds.n, chances.wide, chances.there)
        c.load(self.bars, bar.address, p.total(), bar.wide, bar.there)
        var ids = WordIds()
        ids.load[C](c, self.arms, arms, rounds.n)
        bd_check_on[C](c, rounds.n, p.k, self.check, False, where)
        _ = ids.held()  # read by the launches the check waited for


def bd_learn_bar_on[C: WordColumn](rounds: BdRounds, before: WordGiven, arms: WordGiven, rewards: WordGiven, chances: WordGiven, bar: WordGiven, wrt: Int,
                                   to: WordGiven, where: String) raises:
    """Of the gradients `bar` in the record the rounds left those in `wrt` (WRT_*), to `to`. The record of `rounds` is the one that makes them (module
    note), `before` the one before the batch."""
    if bd_is_logistic(rounds.head.kind()):
        _logistic_bar_on[C](rounds, before, arms, rewards, bar, wrt, to, where)
    elif bd_is_linear(rounds.head.kind()):
        _linear_bar_on[C](rounds, arms, rewards, bar, wrt, to, where)
    else:
        _plain_bar_on[C](rounds, arms, rewards, chances, bar, wrt, to, where)


def _plain_bar_on[C: WordColumn](rounds: BdRounds, arms: WordGiven, rewards: WordGiven, chances: WordGiven, bar: WordGiven, wrt: Int, to: WordGiven,
                                 where: String) raises:
    """Of a policy without contexts."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var experts = p.m if bd_has_experts(kind) else 0
    var rows = n if experts > 0 else 1
    var weighs = bd_is_weighed(kind) and kind != BK_SOFTMAX
    var count = n
    if wrt == WRT_STATE:
        count = p.total()
    elif wrt == WRT_ADVICE:
        count = rounds.cells() * p.m
    var room = _Room(rounds.end())
    var l = _Batch(room, rounds)
    var answer = room.part(count)
    var shares = room.part(p.m + p.k if weighs else 0)
    var odds = room.part(rows * p.k if weighs else 0)
    var in_odds = room.part(n if weighs and wrt != WRT_REWARDS else 0)
    var own = room.end
    if weighs and wrt == WRT_STATE:
        _ = room.part(_weights_room(p, kind, bd_runs(n)))
    var c = C(room.end, 1)
    c.put(0, l.frame(rounds, chances))
    l.load[C](c, rounds, arms, rewards, chances, bar, where)
    var weights = l.bars + p.weights()
    if weighs:
        bd_shares_on[C](c, head, F_LEN + p.weights(), shares, shares)
        bd_chances_on[C](c, head, rows, shares, odds)
    var uniform = kind == BK_EXP3 or kind == BK_EXP4
    if wrt == WRT_REWARDS:
        var a = QuadArgs(l.bars, answer, odds, rows, experts)
        if not weighs:
            c.run[BC_REWARD_BACK, RB_SUMS](n, 0, 0, 6, a)
        elif kind == BK_GRADIENT:
            c.run[BC_REWARD_BACK, RB_STEP](n, 0, 0, 4 * p.k, a)
        elif uniform:
            c.run[BC_REWARD_BACK, RB_SHARE](n, 0, 0, 8 + 2 * experts, a)
        else:
            c.run[BC_REWARD_BACK, RB_IMPLICIT](n, 0, 0, 8 + 2 * experts, a)
    else:
        # (a round that brought its propensity: the weights and the advice had no part in it)
        if weighs and kind != BK_GRADIENT and (chances.address == 0 or wrt == WRT_PROPENSITIES):
            var a = QuadArgs(weights, in_odds if wrt != WRT_PROPENSITIES else answer, odds, rows, experts)
            if uniform:
                c.run[BC_ODDS_BACK, GF_SHARE](n, 0, 0, 10 + 2 * experts, a)
            else:
                c.run[BC_ODDS_BACK, GF_IMPLICIT](n, 0, 0, 10 + 2 * experts, a)
        if wrt == WRT_ADVICE:
            var a = QuadArgs(weights, answer, odds, rows, experts, in_odds, shares, 1 if uniform else 0)
            if uniform:
                c.run[BC_TOLD_BACK, GF_SHARE](n * p.m, 0, 0, 12 + p.k, a)
            else:
                c.run[BC_TOLD_BACK, GF_IMPLICIT](n * p.m, 0, 0, 12 + p.k, a)
        elif wrt == WRT_STATE:
            # the sums, their squares and the weights pass theirs on; the settings and the counts have 0
            c.run[BC_COPY](count, 0, 0, 1, QuadArgs(answer))
            c.run[BC_COPY](2 * p.k + p.m, 0, 0, 1, QuadArgs(answer + p.sums(), l.bars + p.sums()))
            if weighs and (kind == BK_GRADIENT or chances.address == 0):
                _weights_bar_on[C](c, rounds, l, answer, shares, odds, in_odds, own)
    c.give(answer, count, to.address, to.wide, to.there)
    c.finish()


def _weights_room(p: BdPlaces, kind: Int, runs: Int) -> Int:
    return 3 * p.k * runs + 3 * p.k + 2 if kind == BK_GRADIENT else p.m * (runs + 1)


def _weights_bar_on[C: WordColumn](mut c: C, rounds: BdRounds, l: _Batch, answer: Int, shares: Int, odds: Int, in_odds: Int, own: Int) raises:
    """What the weights before the batch did through the probabilities they made, added to the gradient in the record at `answer`; `own`: _weights_room
    words."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var runs = bd_runs(n)
    var at = answer + p.weights()
    if kind == BK_GRADIENT:
        var batch = own + 3 * p.k * runs
        var in_shares = batch + 2 * p.k
        var usual = in_shares + p.k
        c.run[BC_TALLY](runs, 0, 0, n // runs * 6 + 3 * p.k, QuadArgs(own, runs))
        c.run[BC_FOLD](2 * p.k, 0, 0, runs, QuadArgs(batch, own, runs))
        c.run[BC_USUAL](1, 0, 0, 6 * p.k, QuadArgs(usual, batch, batch + p.k))
        c.run[BC_LEAN_BACK](1, 0, 0, 10 * p.k, QuadArgs(l.bars + p.weights(), batch, 0, odds, usual, in_shares, answer + p.sums()))
        c.run[BC_PROB_BACK](1, 0, 0, 8 * p.m, QuadArgs(in_shares, shares, p.m, at, 0, 0, at))
        return
    var folded = own + p.m * runs
    if bd_has_experts(kind):
        c.run[BC_ADVISE, GF_GIVEN](p.m * runs, 0, 0, 4 * (n // runs), QuadArgs(own, runs, 0, 0, in_odds, p.m))
    else:
        c.run[BC_GAIN, GF_GIVEN](runs, 0, 0, 3 * (n // runs) + p.k, QuadArgs(own, runs, 0, 0, in_odds))
    c.run[BC_FOLD](p.m, 0, 0, runs, QuadArgs(folded, own, runs))
    c.run[BC_PROB_BACK](1, 0, 0, 8 * p.m, QuadArgs(folded, shares, p.m, at, 1 if kind == BK_EXP3 or kind == BK_EXP4 else 0, 0, at))


def _bent_on[C: WordColumn](mut c: C, src: Int, inverse: Int, n: Int, count: Int, half: Int, dst: Int) raises:
    """Of the gradients at `src` in `count` inverse factors at `inverse` those in the matrices, to `dst` (module note of pull_cells); `half`: as many
    words."""
    var units = count * n * n
    c.run[BC_HALF](units, 0, 0, 2 * n, QuadArgs(src, inverse, dst, n))
    c.run[BC_TIMES](units, 0, 0, 2 * n, QuadArgs(dst, inverse, half, n))
    c.run[BC_BENT](units, 0, 0, 4 * n, QuadArgs(half, inverse, dst, n))


def _linear_bar_on[C: WordColumn](rounds: BdRounds, arms: WordGiven, rewards: WordGiven, bar: WordGiven, wrt: Int, to: WordGiven, where: String) raises:
    """Of a linear policy; the record is the one after the batch."""
    var p = rounds.head.places()
    var n = rounds.n
    var d = p.d
    var s = p.s
    var wide = p.wide()
    var in_x = n * d
    var in_z = rounds.cells() * s
    var by_rounds = wrt == WRT_CONTEXTS or wrt == WRT_ARM_FEATURES
    var room = _Room(rounds.end())
    var l = _Batch(room, rounds)
    var answer = room.part(n if wrt == WRT_REWARDS else (in_x + in_z if by_rounds else p.total()))
    var right = room.part(p.k * wide)
    var white = room.part(p.k * d)
    var shared = room.part(s * s)
    var below = room.part(s)
    var half = room.part(s)
    var tail = p.total() - p.theta()          # the thetas, V0 and beta
    var kept = room.part(tail)
    var whole = wrt != WRT_REWARDS
    var tables = room.part(p.k * wide * wide if whole else 0)
    var in_shared = room.part(s * s if whole else 0)
    var in_cross = room.part(p.k * d * s if whole else 0)
    var in_inverse = room.part(p.k * d * d if whole else 0)
    var bent = room.part(p.k * d * d if whole else 0)
    var work = room.part(max(p.k * d * d, s * s) if whole else 0)
    var c = C(room.end, 1)
    var frame = l.frame(rounds, WordGiven())
    frame[F_AH] = UInt64(right)  # (the solve reads its sums there)
    c.put(0, frame^)
    l.load[C](c, rounds, arms, rewards, WordGiven(), bar, where)
    if whole:
        c.run[BC_COPY](tail, 0, 0, 1, QuadArgs(kept, F_LEN + p.theta()))
    c.run[BC_RIGHT](p.k * wide, 0, 0, 1, QuadArgs(right, l.bars))
    bd_solved_on[C](c, p, white, shared, below, half, 0)
    if wrt == WRT_REWARDS:
        c.run[BC_REWARD_BACK, RB_LINEAR](n, 0, 0, 4 * wide, QuadArgs(l.bars, answer, 0, 0, 0, l.bars + p.slopes()))
        c.give(answer, n, to.address, to.wide, to.there)
        c.finish()
        return
    if s > 0:
        _bent_on[C](c, l.bars + p.shared_inverse(), F_LEN + p.shared_inverse(), s, 1, work, in_shared)
        c.run[BC_CROSS_BACK](p.k * d * s, 0, 0, 2 * s, QuadArgs(l.bars + p.cross(), in_shared, in_cross))
    c.run[BC_INVERSE_BACK](p.k * d * d, 0, 0, 2 * s + 2, QuadArgs(l.bars + p.inverse(), in_cross, in_inverse))
    _bent_on[C](c, in_inverse, F_LEN + p.inverse(), d, p.k, work, bent)
    c.run[BC_GRAM_BACK](p.k * wide * wide, 0, 0, 2 * d + 10,
                        QuadArgs(l.bars, bent, in_cross, in_shared, tables, F_LEN + p.theta(), F_LEN + p.beta(), kept, kept + p.beta() - p.theta()))
    if by_rounds:
        c.run[BC_ROUND_BACK](n, 0, 0, 3 * wide * wide + p.k * s, QuadArgs(tables, l.bars, answer, answer + in_x))
        if wrt == WRT_CONTEXTS:
            c.give(answer, in_x, to.address, to.wide, to.there)
        else:
            c.give(answer + in_x, in_z, to.address, to.wide, to.there)
    else:
        c.run[BC_STATE_BACK, 0](p.total(), 0, 0, 4, QuadArgs(l.bars, tables, answer))
        c.give(answer, p.total(), to.address, to.wide, to.there)
    c.finish()


def _logistic_bar_on[C: WordColumn](rounds: BdRounds, before: WordGiven, arms: WordGiven, rewards: WordGiven, bar: WordGiven, wrt: Int, to: WordGiven,
                                    where: String) raises:
    """Of a logistic policy; the record is the one after the batch, `before` is read for the gradient in it alone."""
    var p = rounds.head.places()
    var n = rounds.n
    var d = p.d
    var runs = bd_runs(n)
    var square = p.k * d * d
    var count = n
    if wrt == WRT_STATE:
        count = p.total()
    elif wrt == WRT_CONTEXTS:
        count = n * d
    var room = _Room(rounds.end())
    var l = _Batch(room, rounds)
    var answer = room.part(count)
    var parts = room.part(3 * p.k * runs)
    var counts = room.part(p.k)
    var start = room.part(p.k * runs)
    var order = room.part(n)
    var tables = room.part(square)
    var bent = room.part(square)
    var work = room.part(square)
    var weight = room.part(n)
    var rest = room.part(n)
    var curve = room.part(n)
    var slopes = room.part(p.k * d)
    var half = room.part(p.k * d)
    var solved = room.part(p.k * d)
    var earlier = room.part(p.total() if wrt == WRT_STATE else 0)
    var c = C(room.end, 1)
    var frame = l.frame(rounds, WordGiven())
    frame[F_ORDER] = UInt64(order)
    frame[F_START] = UInt64(start)
    frame[F_COUNT] = UInt64(counts)
    c.put(0, frame^)
    if wrt == WRT_STATE:
        c.load(earlier, before.address, p.total(), before.wide, before.there)
    l.load[C](c, rounds, arms, rewards, WordGiven(), bar, where)
    c.run[BC_TALLY](runs, 0, 0, n // runs * 6 + 3 * p.k, QuadArgs(parts, runs))
    c.run[BC_FOLD](p.k, 0, 0, runs, QuadArgs(counts, parts, runs))
    bd_listed_on[C](c, p.k, n, runs, parts)
    var inverse = F_LEN + p.inverse()
    _bent_on[C](c, l.bars + p.inverse(), inverse, d, p.k, work, bent)
    c.run[BC_GRAM_BACK](square, 0, 0, 4, QuadArgs(l.bars, bent, 0, 0, tables))
    c.run[BC_LOGIT](n, 0, 0, 2 * d + 30, QuadArgs(F_LEN + p.theta(), weight, rest))
    c.run[BC_CURVE_BACK](n, 0, 0, 2 * d * d + 6, QuadArgs(tables, weight, rest, curve))
    c.run[BC_SLOPES](p.k * d, 0, 0, 2 * (n // p.k + 1), QuadArgs(slopes, l.bars + p.theta(), curve, runs))
    c.run[BC_LOWER](p.k * d, 0, 0, 2 * d, QuadArgs(half, inverse, slopes, d))
    c.run[BC_UPPER](p.k * d, 0, 0, 2 * d, QuadArgs(solved, inverse, half, d))
    if wrt == WRT_REWARDS:
        c.run[BC_REWARD_BACK, RB_LOGISTIC](n, 0, 0, 2 * d + 6, QuadArgs(l.bars, answer, 0, 0, 0, solved))
    elif wrt == WRT_CONTEXTS:
        c.run[BC_LOGIT_BACK](n, 0, 0, 2 * d * d + 8 * d, QuadArgs(tables, weight, rest, curve, solved, answer))
    else:
        c.run[BC_STATE_BACK, 1](p.total(), 0, 0, 2 * d + 6, QuadArgs(l.bars, tables, answer, solved, earlier))
    c.give(answer, count, to.address, to.wide, to.there)
    c.finish()
