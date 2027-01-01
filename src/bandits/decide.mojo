# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A POLICY ANSWERS FOR ROUNDS: the arms it takes, what it judges the arms by, its probabilities, and their gradients. Each is a few launches over
all the rounds and arms at once on the column the library runs on (optimize/word_column.mojo); the host reads nothing but the record's settings, which
its caller read. Written against `WordColumn`, so both columns make the same words. No state."""
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven, WordIds
from bandits.record import BdHead
from bandits.thompson_cells import TL_LEN, TL_PAIRS, TL_PARTS
from bandits.words import (
    BC_CHANCE, BC_CHANCE_HELD, BC_LAW, BC_LAW_SHARED, BC_ADVICE_BACK, BC_ADVISE, BC_COPY, BC_DRAW, BC_EXPLORE, BC_FOLD, BC_GAIN, BC_LARGEST, BC_LINEAR, BC_LINEAR_BACK, BC_MIX, BC_PROB_BACK, BC_PROB_PART,
    BC_SCORE, BC_SOFT_BACK, BC_SPIKE, BC_WEIGH, BK_BETA, BK_EPSILON, BK_EXP3, BK_EXP4, BK_KL, BK_LIN_TS, BK_LIN_UCB, BK_LOGIT_TS, BK_LOGIT_UCB, BK_NORMAL,
    BK_SOFTMAX, BK_TUNED, BK_UCB1, F_ADV, F_ARM, F_HELD, F_LEN, F_N, F_P0, F_X, F_Z, GF_GIVEN, bd_explores, bd_has_experts, bd_is_linear, bd_is_sampled,
    bd_is_weighed, bd_runs,
)
from core.d64_words import D64_ONE, dw


struct BdRounds(Movable):
    """The rounds of a call: how many, the record's words and what the rounds bring (none: address 0), and where the column has them."""

    var head: BdHead
    var n: Int
    var pending: Int
    var state: WordGiven
    var x: WordGiven
    var z: WordGiven
    var advice: WordGiven
    #: of a call that moves an argument by a little (bandits/along.mojo): the record the state was moved from (none: address 0), and that a number a
    #: little outside its range is no mistake of the caller's
    var held: WordGiven
    var loose: Bool

    def __init__(out self, var head: BdHead, n: Int, pending: Int, state: WordGiven):
        self.held = WordGiven()
        self.loose = False
        self.head = head^
        self.n = n
        self.pending = pending
        self.state = state
        self.x = WordGiven()
        self.z = WordGiven()
        self.advice = WordGiven()

    def cells(self) -> Int:
        """Rounds times arms."""
        return self.n * self.head.places().k

    def x_at(self) -> Int:
        return F_LEN + self.head.places().total()

    def z_at(self) -> Int:
        return self.x_at() + self.n * self.head.places().d

    def advice_at(self) -> Int:
        return self.z_at() + self.cells() * self.head.places().s

    def end(self) -> Int:
        """The first word behind them: a driver's own."""
        return self._held_at() + (self.head.places().total() if self.held.address != 0 else 0)

    def _held_at(self) -> Int:
        return self.advice_at() + (self.cells() * self.head.places().m if bd_has_experts(self.head.kind()) else 0)

    def frame(self) -> List[UInt64]:
        var words = self.head.frame(F_LEN, self.pending)
        words[F_N] = UInt64(self.n)
        words[F_X] = UInt64(self.x_at())
        words[F_Z] = UInt64(self.z_at())
        if bd_has_experts(self.head.kind()):
            words[F_ADV] = UInt64(self.advice_at())
        if self.held.address != 0:
            words[F_HELD] = UInt64(self._held_at())
        return words^

    def load[C: WordColumn](self, mut c: C) raises:
        var p = self.head.places()
        c.load(F_LEN, self.state.address, p.total(), self.state.wide, self.state.there)
        c.load(self.x_at(), self.x.address, self.n * p.d, self.x.wide, self.x.there)
        c.load(self.z_at(), self.z.address, self.cells() * p.s, self.z.wide, self.z.there)
        if bd_has_experts(self.head.kind()):
            c.load(self.advice_at(), self.advice.address, self.cells() * p.m, self.advice.wide, self.advice.there)
        if self.held.address != 0:
            c.load(self._held_at(), self.held.address, p.total(), self.held.wide, self.held.there)


def _linear_on[C: WordColumn](mut c: C, head: BdHead, units: Int, to: Int) raises:
    var p = head.places()
    var kind = head.kind()
    var wide = p.wide()
    var work = 8 * (p.d + 2) * (wide + 2) + 8 * p.s * p.s
    var a = QuadArgs(to)
    if kind == BK_LIN_UCB or kind == BK_LOGIT_UCB:
        c.run[BC_LINEAR, 1](units, wide, 0, work, a)
    elif kind == BK_LIN_TS or kind == BK_LOGIT_TS:
        c.run[BC_LINEAR, 2](units, wide, 0, work + 200 * (p.s + 1), a)
    else:
        c.run[BC_LINEAR, 0](units, 0, 0, 2 * wide, a)


def bd_scores_on[C: WordColumn](mut c: C, head: BdHead, n: Int, to: Int) raises:
    """What the arms are judged by in n rounds, to the n K words at `to`."""
    var kind = head.kind()
    var units = n * head.places().k
    var a = QuadArgs(to)
    if bd_is_linear(kind):
        _linear_on[C](c, head, units, to)
    elif kind == BK_UCB1:
        c.run[BC_SCORE, BK_UCB1](units, 0, 0, 100, a)
    elif kind == BK_TUNED:
        c.run[BC_SCORE, BK_TUNED](units, 0, 0, 150, a)
    elif kind == BK_KL:
        c.run[BC_SCORE, BK_KL](units, 0, 0, 10000, a)
    elif kind == BK_BETA:
        c.run[BC_SCORE, BK_BETA](units, 0, 0, 1000, a)
    elif kind == BK_NORMAL:
        c.run[BC_SCORE, BK_NORMAL](units, 0, 0, 200, a)
    elif kind == BK_SOFTMAX:
        c.run[BC_SCORE, BK_SOFTMAX](units, 0, 0, 10, a)
    elif bd_is_weighed(kind):
        c.run[BC_SCORE, BK_EXP3](units, 0, 0, 4, a)
    else:
        c.run[BC_SCORE, BK_EPSILON](units, 0, 0, 8, a)


def _score_rows(head: BdHead, n: Int) -> Int:
    """How many rows of scores differ: one where no context and no draw tells two rounds apart."""
    return n if bd_is_linear(head.kind()) or bd_is_sampled(head.kind()) else 1


def bd_shares_on[C: WordColumn](mut c: C, head: BdHead, weights: Int, scores: Int, shares: Int) raises:
    """The softmax of a policy's weights, M numbers to `shares`: of the logarithms at `weights`, or of the mean rewards over tau (by `scores`, K words)."""
    var p = head.places()
    if head.kind() == BK_SOFTMAX:
        bd_scores_on[C](c, head, 1, scores)
        c.run[BC_WEIGH](1, 0, 0, 60 * p.k, QuadArgs(scores, shares, p.k))
    else:
        c.run[BC_WEIGH](1, 0, 0, 60 * p.m, QuadArgs(weights, shares, p.m))


def bd_chances_on[C: WordColumn](mut c: C, head: BdHead, n: Int, shares: Int, to: Int) raises:
    """The arms' probabilities in n rounds (rows) of a policy that draws by weights, whose shares stand at `shares`, to `to`."""
    var p = head.places()
    var kind = head.kind()
    var mixed = 1 if kind == BK_EXP3 or kind == BK_EXP4 else 0
    c.run[BC_MIX](n * p.k, 0, 0, 8 + 4 * p.m, QuadArgs(shares, to, p.m if bd_has_experts(kind) else 0, mixed))


def _weights_at(head: BdHead) -> Int:
    return F_LEN + head.places().weights()


def bd_suggest_on[C: WordColumn](rounds: BdRounds, arms: WordGiven, chances: WordGiven) raises:
    """The arms of the rounds, and (address 0: not asked) the probability with which each was taken."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var taken = rounds.end()
    var odds = taken + n
    var scores = odds + n
    var rows = _score_rows(head, n)
    if bd_is_weighed(kind):
        rows = n if bd_has_experts(kind) else 1
    var shares = scores + rows * p.k
    var c = C(shares + p.m + p.k, 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    if bd_is_weighed(kind):
        bd_shares_on[C](c, head, _weights_at(head), scores, shares)
        bd_chances_on[C](c, head, rows, shares, scores)
        c.run[BC_DRAW](n, 0, 0, 40 + 4 * p.k, QuadArgs(scores, rows, taken, odds))
    else:
        bd_scores_on[C](c, head, rows, scores)
        var first = 1 if kind == BK_UCB1 or kind == BK_TUNED or kind == BK_KL else 0
        c.run[BC_LARGEST](n, 0, 0, 4 * p.k, QuadArgs(scores, rows, taken, first, odds))
        if bd_explores(kind):
            c.run[BC_EXPLORE](n, 0, 0, 200, QuadArgs(taken, odds))
    var ids = WordIds()
    ids.give[C](c, taken, n, arms)
    c.give(odds, n, chances.address, False, chances.there)
    c.finish()
    _ = ids.held()  # read by the launches the wait ended


def bd_scored_on[C: WordColumn](rounds: BdRounds, to: WordGiven) raises:
    """What the arms are judged by, (n, K)."""
    var at = rounds.end()
    var c = C(at + rounds.cells(), 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    bd_scores_on[C](c, rounds.head, rounds.n, at)
    c.give(at, rounds.cells(), to.address, to.wide, to.there)
    c.finish()


def bd_probabilities_on[C: WordColumn](rounds: BdRounds, to: WordGiven) raises:
    """The probability of each arm, (n, K), of a policy that is no Thompson sampler."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var at = rounds.end()
    var rows = _score_rows(head, n)
    var scores = at + rounds.cells()
    var best = scores + rows * p.k
    var c = C(best + n + p.m, 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    if bd_is_weighed(kind):
        bd_shares_on[C](c, head, _weights_at(head), scores, best)
        bd_chances_on[C](c, head, n, best, at)
    else:
        bd_scores_on[C](c, head, rows, scores)
        var first = 1 if kind == BK_UCB1 or kind == BK_TUNED or kind == BK_KL else 0
        c.run[BC_LARGEST](n, 0, 0, 4 * p.k, QuadArgs(scores, rows, best, first))
        if bd_explores(kind):
            c.run[BC_SPIKE, 1](rounds.cells(), 0, 0, 60, QuadArgs(best, at))
        else:
            c.run[BC_SPIKE, 0](rounds.cells(), 0, 0, 4, QuadArgs(best, at))
    c.give(at, rounds.cells(), to.address, to.wide, to.there)
    c.finish()


def bd_laws_on[C: WordColumn](mut c: C, head: BdHead, rows: Int, to: Int) raises:
    """The laws of a Thompson sampler's draws in `rows` rounds, TL_LEN words an arm and round, to `to`."""
    var p = head.places()
    var kind = head.kind()
    var units = rows * p.k
    var a = QuadArgs(to)
    if bd_is_linear(kind):
        c.run[BC_LAW, BK_LIN_TS](units, p.wide(), 0, 8 * (p.d + 2) * (p.d + 2), a)
    elif kind == BK_BETA:
        c.run[BC_LAW, BK_BETA](units, 0, 0, 200, a)
    else:
        c.run[BC_LAW, BK_NORMAL](units, 0, 0, 20, a)


def bd_thompson_on[C: WordColumn](rounds: BdRounds, to: WordGiven) raises:
    """The probability of each arm, (n, K), of a Thompson sampler (bandits/thompson_cells.mojo): of one round where no context tells two apart, which
    every round then has. Where the arms share draws (features of their own) the mean over the held ones."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var rows = n if bd_is_linear(kind) else 1
    var laws = rounds.end()
    var odds = laws + TL_LEN * rows * p.k
    var spread = odds + rows * p.k
    var at = spread if rows < n else odds
    var units = rows * p.k
    var moves = spread + (rounds.cells() if rows < n else 0)
    var parts = moves + units * p.s
    var c = C(parts + (units * TL_PARTS if p.s > 0 else 0), 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    bd_laws_on[C](c, head, rows, laws)
    # (9 pieces an arm, 16 nodes a piece, a factor an arm)
    if p.s > 0:
        c.run[BC_LAW_SHARED](units, p.wide(), 0, 8 * (p.wide() + 2) * (p.wide() + 2), QuadArgs(moves))
        c.run[BC_CHANCE_HELD](units * TL_PARTS, TL_LEN * p.k, 0, 2 * TL_PAIRS // TL_PARTS * 144 * p.k * p.k * 100, QuadArgs(laws, moves, parts))
        c.run[BC_FOLD](units, 0, 0, TL_PARTS, QuadArgs(odds, parts, TL_PARTS))
    elif kind == BK_BETA:
        c.run[BC_CHANCE, 1](units, 0, 0, 144 * p.k * p.k * 2000, QuadArgs(laws, odds))
    else:
        c.run[BC_CHANCE, 0](units, 0, 0, 144 * p.k * p.k * 100, QuadArgs(laws, odds))
    if rows < n:
        c.run[BC_MIX](rounds.cells(), 0, 0, 2, QuadArgs(odds, spread))
    c.give(at, rounds.cells(), to.address, to.wide, to.there)
    c.finish()


# ---------------------------------------------------------------- their gradients


def bd_scored_bar_on[C: WordColumn](rounds: BdRounds, bar: WordGiven, in_x: WordGiven, in_z: WordGiven) raises:
    """Of the gradients `bar` in a linear or logistic policy's scores those in the contexts, or in the arms' features (the other one's address 0)."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var wide = p.wide()
    var g = rounds.end()
    var to_x = g + rounds.cells()
    var to_z = to_x + n * p.d
    var c = C(to_z + rounds.cells() * p.s, 1)
    c.put(0, rounds.frame())
    rounds.load[C](c)
    c.load(g, bar.address, rounds.cells(), bar.wide, bar.there)
    var work = 24 * p.k * (p.d + 2) * (wide + 2) + 24 * p.k * p.s * p.s
    var a = QuadArgs(g, to_x, to_z)
    if kind == BK_LIN_UCB or kind == BK_LOGIT_UCB:
        c.run[BC_LINEAR_BACK, 1](n, 2 * wide, 0, work, a)
    elif kind == BK_LIN_TS or kind == BK_LOGIT_TS:
        c.run[BC_LINEAR_BACK, 2](n, 2 * wide, 0, work + 400 * p.k * (p.s + 1), a)
    else:
        c.run[BC_LINEAR_BACK, 0](n, 2 * wide, 0, 4 * p.k * wide, a)
    c.give(to_x, n * p.d, in_x.address, in_x.wide, in_x.there)
    c.give(to_z, rounds.cells() * p.s, in_z.address, in_z.wide, in_z.there)
    c.finish()


def bd_probabilities_bar_on[C: WordColumn](rounds: BdRounds, bar: WordGiven, taken: Bool, advised: Bool, to: WordGiven) raises:
    """Of the gradients `bar` in a weighed policy's probabilities that in its record: in the logarithms of the weights, or of the softmax policy in the
    sums of the arms' rewards; 0 elsewhere. Or (`advised`) that in EXP4's advice. `taken`: a gradient a round, in the probability of the arm the policy
    takes in it, which is drawn again."""
    ref head = rounds.head
    var p = head.places()
    var kind = head.kind()
    var n = rounds.n
    var experts = bd_has_experts(kind)
    var rows = n if experts else 1
    var runs = bd_runs(n)
    var given = n if taken else rounds.cells()
    var g = rounds.end()
    var arms = g + given        # (the arms taken, and the probabilities BC_DRAW says beside them)
    var scores = arms + 2 * n
    var shares = scores + p.k
    var parts = shares + p.m
    var folded = parts + p.m * runs
    var answer = folded + p.m
    var count = rounds.cells() * p.m if advised else p.total()
    var odds = answer + count
    var c = C(odds + (rows * p.k if taken else 0), 1)
    var frame = rounds.frame()
    frame[F_ARM] = UInt64(arms)
    c.put(0, frame^)
    rounds.load[C](c)
    c.load(g, bar.address, given, bar.wide, bar.there)
    bd_shares_on[C](c, head, _weights_at(head), scores, shares)
    if taken:
        bd_chances_on[C](c, head, rows, shares, odds)
        c.run[BC_DRAW](n, 0, 0, 40 + 4 * p.k, QuadArgs(odds, rows, arms, arms + n))
    var mixed = 1 if kind == BK_EXP3 or kind == BK_EXP4 else 0
    if advised:
        c.run[BC_ADVICE_BACK](count, 0, 0, 6, QuadArgs(shares, answer, p.m, g, mixed, 1 if taken else 0))
    else:
        if taken and experts:
            c.run[BC_ADVISE, GF_GIVEN](p.m * runs, 0, 0, 4 * (n // runs), QuadArgs(parts, runs, 0, 0, g, p.m))
        elif taken:
            c.run[BC_GAIN, GF_GIVEN](runs, 0, 0, 3 * (n // runs) + p.k, QuadArgs(parts, runs, 0, 0, g))
        else:
            c.run[BC_PROB_PART](p.m * runs, 0, 0, n // runs * (p.k if experts else 1), QuadArgs(g, runs, parts, p.m if experts else 0))
        c.run[BC_FOLD](p.m, 0, 0, runs, QuadArgs(folded, parts, runs))
        c.run[BC_COPY](count, 0, 0, 1, QuadArgs(answer))
        var soft = kind == BK_SOFTMAX
        c.run[BC_PROB_BACK](1, 0, 0, 8 * p.m, QuadArgs(folded, shares, p.m, answer + (p.sums() if soft else p.weights()), mixed, 1 if soft else 0))
    c.give(answer, count, to.address, to.wide, to.there)
    c.finish()


# ---------------------------------------------------------------- a choice from rewards that another model expects


struct BdTable(Movable):
    """(n, K) numbers and the rule to choose by: softmax over tau, or the largest with a share epsilon of exploration."""

    var n: Int
    var k: Int
    var table: WordGiven
    var softmax: Bool
    var rate: Float64
    var seed: UInt64
    var first: Int

    def __init__(out self, n: Int, k: Int, table: WordGiven, softmax: Bool, rate: Float64, seed: UInt64, first: Int):
        self.n = n
        self.k = k
        self.table = table
        self.softmax = softmax
        self.rate = rate
        self.seed = seed
        self.first = first

    def frame(self) -> List[UInt64]:
        var head = BdHead(BK_EPSILON, self.k, 0, 0, self.k)
        head.set_seed(self.seed)
        var words = head.frame(0, self.first)
        words[F_N] = UInt64(self.n)
        words[F_P0] = dw(self.rate)
        words[F_P0 + 2] = D64_ONE  # (no decay)
        return words^


def bd_choose_on[C: WordColumn](t: BdTable, arms: WordGiven, chances: WordGiven) raises:
    var scores = F_LEN
    var shares = scores + t.n * t.k
    var taken = shares + (t.n * t.k if t.softmax else 0)
    var odds = taken + t.n
    var c = C(odds + t.n, 1)
    c.put(0, t.frame())
    c.load(scores, t.table.address, t.n * t.k, False, t.table.there)
    if t.softmax:
        c.run[BC_WEIGH](t.n, 0, 0, 60 * t.k, QuadArgs(scores, shares, t.k, F_P0))
        c.run[BC_DRAW](t.n, 0, 0, 40 + 4 * t.k, QuadArgs(shares, t.n, taken, odds))
    else:
        c.run[BC_LARGEST](t.n, 0, 0, 4 * t.k, QuadArgs(scores, t.n, taken))
        c.run[BC_EXPLORE](t.n, 0, 0, 200, QuadArgs(taken, odds))
    var ids = WordIds()
    ids.give[C](c, taken, t.n, arms)
    c.give(odds, t.n, chances.address, False, chances.there)
    c.finish()
    _ = ids.held()  # read by the launches the wait ended


def bd_choose_bar_on[C: WordColumn](t: BdTable, bar: WordGiven, to: WordGiven) raises:
    """Of the gradients `bar` in the probabilities of the arms a softmax takes that in the numbers it is made of: the arms are drawn again, the same ones."""
    var scores = F_LEN
    var shares = scores + t.n * t.k
    var answer = shares + t.n * t.k
    var taken = answer + t.n * t.k
    var odds = taken + t.n
    var g = odds + t.n
    var c = C(g + t.n, 1)
    var words = t.frame()
    words[F_ARM] = UInt64(taken)
    c.put(0, words^)
    c.load(scores, t.table.address, t.n * t.k, False, t.table.there)
    c.load(g, bar.address, t.n, False, bar.there)
    c.run[BC_WEIGH](t.n, 0, 0, 60 * t.k, QuadArgs(scores, shares, t.k, F_P0))
    c.run[BC_DRAW](t.n, 0, 0, 40 + 4 * t.k, QuadArgs(shares, t.n, taken, odds))
    c.run[BC_SOFT_BACK](t.n * t.k, 0, 0, 10, QuadArgs(shares, g, answer))
    c.give(answer, t.n * t.k, to.address, False, to.there)
    c.finish()
