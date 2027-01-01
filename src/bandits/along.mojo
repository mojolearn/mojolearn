# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DERIVATIVE OF A POLICY'S ANSWER, OR OF ITS GRADIENT, ALONG A DIRECTION in one of its arguments (lane w1432, 2027-01-01): what the gradients of a record
are differentiated by again (bandits/rules_bandits.mojo AND AGAIN).

THE SECOND DERIVATIVES. With F a policy's answer, g the gradient given in it, and phi = g . F, the gradient in the argument v_w is G_w = d phi / d v_w. Of a
gradient C in G_w that in another argument v_j is d (C . G_w) / d v_j = d/de G_j(v_w + e C), and that in g is d/de F(v_w + e C), at e = 0: each is a
derivative along C of what the library answers already.

HOW IT IS TAKEN. The answers and the gradients are float64 numbers made by explicit steps (a logistic policy's by a fixed count of Newton's), so the
derivative is the difference of two of them, at v_w + h C and v_w - h C, over 2 h. What a difference leaves out is of the order of d^2 and what it loses to
rounding of the order of 1e-16 / d, d the farthest any number of v_w is moved as a share of its MEASURE (bandits/along_cells.mojo): with d = 2^-17 both are near
1e-11, below float32's spacing, which the answer is rounded to. The same two runs on every column, so the same bits. It is not for the corners: where a step
crosses one (a tie, the cap of UCB1-Tuned's variance) it answers a number between the two sides'.

A BETA DRAW is a float32 draw by acceptance, which a moved shape would draw anew: it is held, and moved along its level (bandits/arm_cells.mojo `bd_held_sum`).
What a caller's number may not be (a reward above 1) a moved one may: `BdRounds.loose`.

CARE: two runs of the driver a call, and three short launches; the host reads one number, the step. State: none. Unsafe memory operations: none but the
addresses of the two runs' words, whose owner is named after the last one."""
from core.d64_words import D64_ZERO, deq, ddiv, dw
from core.session_context import sequence_ctx
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from max.gpu.host import DeviceBuffer
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven, WordIds
from bandits.along_cells import AL_ONE, AL_OWN, AL_PARTS, AL_PLAIN, AL_STATE, AL_TAU
from bandits.decide import (
    BdRounds, bd_chances_on, bd_probabilities_bar_on, bd_probabilities_on, bd_scored_bar_on, bd_scored_on, bd_shares_on, bd_thompson_on,
)
from bandits.learn import bd_learn_on
from bandits.pull import bd_learn_bar_on, bd_scored_state_bar_on, bd_thompson_bar_on
from bandits.words import (
    BC_ALONG_MOST, BC_ALONG_MOVE, BC_ALONG_SLOPE, BC_ALONG_STEP, BC_ALONG_TAKEN, BC_COPY, BC_DRAW, BK_BETA, BK_SOFTMAX, F_LEN, WRT_ADVICE,
    WRT_ARM_FEATURES, WRT_CONTEXTS, WRT_PROPENSITIES, WRT_STATE, bd_has_experts, bd_is_linear, bd_is_sampled, bd_runs,
)

# ---- what is asked
comptime AL_SCORES = 0
comptime AL_CHANCES = 1       # the arms' probabilities
comptime AL_LEARN = 2         # the record after rounds

#: d of the module note: 2^-17
comptime _SHARE = 7.62939453125e-06


struct _Held(Movable):
    """The words of the two runs, where the column runs."""
    var hosts: List[List[UInt64]]
    var there: List[DeviceBuffer[DType.uint64]]

    def __init__(out self):
        self.hosts = List[List[UInt64]]()
        self.there = List[DeviceBuffer[DType.uint64]]()

    def room(mut self, count: Int) raises -> WordGiven:
        """`count` float64 numbers."""
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.hosts.append(List[UInt64](length=max(count, 1), fill=UInt64(0)))
            return WordGiven(Int(self.hosts[len(self.hosts) - 1].unsafe_ptr()), True, False)
        else:
            self.there.append(sequence_ctx().enqueue_create_buffer[DType.uint64](max(count, 1)))
            return WordGiven(Int(self.there[len(self.there) - 1].unsafe_ptr()), True, True)


def _behind(x: WordGiven, count: Int) -> WordGiven:
    """The float64 numbers from number `count` of x on."""
    return WordGiven(x.address + 8 * count, x.wide, x.there)


struct BdAsked(Movable):
    """One question to a policy: an answer (`wrt` -1), or its gradient in the argument `wrt` (WRT_*)."""
    var what: Int
    var wrt: Int
    var rounds: BdRounds
    var arms: WordGiven
    var rewards: WordGiven
    var chances: WordGiven
    var bar: WordGiven

    def __init__(out self, what: Int, wrt: Int, var rounds: BdRounds, bar: WordGiven):
        self.what = what
        self.wrt = wrt
        self.rounds = rounds^
        self.arms = WordGiven()
        self.rewards = WordGiven()
        self.chances = WordGiven()
        self.bar = bar

    def given(self, of: Int) -> WordGiven:
        if of == WRT_STATE:
            return self.rounds.state
        if of == WRT_CONTEXTS:
            return self.rounds.x
        if of == WRT_ARM_FEATURES:
            return self.rounds.z
        if of == WRT_ADVICE:
            return self.rounds.advice
        return self.chances if of == WRT_PROPENSITIES else self.rewards

    def put(mut self, of: Int, x: WordGiven):
        if of == WRT_STATE:
            self.rounds.state = x
        elif of == WRT_CONTEXTS:
            self.rounds.x = x
        elif of == WRT_ARM_FEATURES:
            self.rounds.z = x
        elif of == WRT_ADVICE:
            self.rounds.advice = x
        elif of == WRT_PROPENSITIES:
            self.chances = x
        else:
            self.rewards = x

    def count(self, of: Int) -> Int:
        """The numbers of an argument."""
        var p = self.rounds.head.places()
        if of == WRT_STATE:
            return p.total()
        if of == WRT_CONTEXTS:
            return self.rounds.n * p.d
        if of == WRT_ARM_FEATURES:
            return self.rounds.cells() * p.s
        return self.rounds.cells() * p.m if of == WRT_ADVICE else self.rounds.n

    def answers(self) -> Int:
        if self.wrt >= 0:
            return self.count(self.wrt)
        return self.rounds.head.places().total() if self.what == AL_LEARN else self.rounds.cells()

    def run[C: WordColumn](mut self, to: WordGiven, where: String) raises:
        """The answer to `to`, by the drivers of every other call."""
        var kind = self.rounds.head.kind()
        if self.what == AL_SCORES:
            if self.wrt < 0:
                bd_scored_on[C](self.rounds, to)
            elif self.wrt == WRT_STATE:
                bd_scored_state_bar_on[C](self.rounds, self.bar, to)
            elif self.wrt == WRT_CONTEXTS:
                bd_scored_bar_on[C](self.rounds, self.bar, to, WordGiven())
            else:
                bd_scored_bar_on[C](self.rounds, self.bar, WordGiven(), to)
        elif self.what == AL_LEARN:
            if self.wrt < 0:
                bd_learn_on[C](self.rounds, self.arms, self.rewards, self.chances, to, where)
                return
            var before = self.rounds.state
            var held = _Held()
            if bd_is_linear(kind):
                # (the gradient reads the factors of the record the rounds leave, which moves with the argument)
                var after = held.room(self.rounds.head.places().total())
                bd_learn_on[C](self.rounds, self.arms, self.rewards, self.chances, after, where)
                self.rounds.state = after
            bd_learn_bar_on[C](self.rounds, before, self.arms, self.rewards, self.chances, self.bar, self.wrt, to, where)
            self.rounds.state = before
            _ = len(held.hosts) + len(held.there)  # read by the run above, which waited
        elif bd_is_sampled(kind):
            if self.wrt < 0:
                bd_thompson_on[C](self.rounds, to)
            else:
                bd_thompson_bar_on[C](self.rounds, self.bar, self.wrt, to)
        elif self.wrt < 0:
            bd_probabilities_on[C](self.rounds, to)
        else:
            bd_probabilities_bar_on[C](self.rounds, self.bar, False, self.wrt == WRT_ADVICE, to)


def bd_along_taken_on[C: WordColumn](mut asked: BdAsked, of: Int, along: WordGiven, arms: WordGiven, to: WordGiven, where: String) raises:
    """`bd_along_on` of suggest's propensities (the probabilities of the arms it takes, which are drawn by the record as it stands and held), or, with
    `asked.wrt`, of a gradient given in them: one in the probabilities of all arms, 0 but in the ones taken. `arms` (address 0: not asked): the arms."""
    var head = asked.rounds.head.copy()
    var n = asked.rounds.n
    var cells = asked.rounds.cells()
    var p = head.places()
    var experts = bd_has_experts(head.kind())
    var rows = n if experts else 1
    var held = _Held()
    var table = held.room(cells)
    if asked.wrt < 0:
        bd_along_on[C](asked, of, along, table, where)
    var scores = asked.rounds.end()
    var shares = scores + p.k
    var odds = shares + p.m
    var taken = odds + rows * p.k
    var given = taken + 2 * n
    var made = given + cells
    var c = C(made + cells, 1)
    c.put(0, asked.rounds.frame())
    asked.rounds.load[C](c)
    bd_shares_on[C](c, head, F_LEN + p.weights(), scores, shares)
    bd_chances_on[C](c, head, rows, shares, odds)
    c.run[BC_DRAW](n, 0, 0, 40 + 4 * p.k, QuadArgs(odds, rows, taken, taken + n))
    var ids = WordIds()
    if asked.wrt < 0:
        c.load(given, table.address, cells, True, table.there)
        c.run[BC_ALONG_TAKEN, 0](n, 0, 0, 2, QuadArgs(taken, given, made))
        c.give(made, n, to.address, to.wide, to.there)
        ids.give[C](c, taken, n, arms)
        c.finish()
    else:
        c.load(given, asked.bar.address, n, asked.bar.wide, asked.bar.there)
        c.run[BC_ALONG_TAKEN, 1](cells, 0, 0, 2, QuadArgs(taken, given, made))
        c.give(made, cells, table.address, True, table.there)
        c.finish()
        asked.bar = table
        bd_along_on[C](asked, of, along, to, where)
    _ = ids.held()  # read by the launches the wait ended
    _ = len(held.hosts) + len(held.there)  # the table's words


def bd_along_on[C: WordColumn](mut asked: BdAsked, of: Int, along: WordGiven, to: WordGiven, where: String) raises:
    """The derivative of what is asked along the direction `along` in the argument `of` (WRT_*), to `to` (module note)."""
    var kind = asked.rounds.head.kind()
    var count = asked.count(of)
    var answers = asked.answers()
    var base = asked.given(of)
    var held = _Held()
    var both = held.room(2 * count)
    var step: UInt64
    if of == WRT_STATE:
        step = _moved_on[C, AL_TAU](asked, base, count, along, both) if kind == BK_SOFTMAX else _moved_on[C, AL_STATE](asked, base, count, along, both)
    elif of == WRT_ADVICE:
        step = _moved_on[C, AL_ONE](asked, base, count, along, both)
    elif of == WRT_PROPENSITIES:
        step = _moved_on[C, AL_OWN](asked, base, count, along, both)
    else:
        step = _moved_on[C, AL_PLAIN](asked, base, count, along, both)
    var c = C(F_LEN + 3 * answers + 1, 1)
    if deq(step, D64_ZERO):  # (a direction of zeros)
        c.run[BC_COPY](answers, 0, 0, 1, QuadArgs(F_LEN))
        c.give(F_LEN, answers, to.address, to.wide, to.there)
        c.finish()
        return
    var made = held.room(2 * answers)
    asked.rounds.loose = True
    if kind == BK_BETA and of == WRT_STATE and asked.what != AL_LEARN:
        asked.rounds.held = base
    asked.put(of, both)
    asked.run[C](made, where)
    asked.put(of, _behind(both, count))
    asked.run[C](_behind(made, answers), where)
    asked.put(of, base)
    asked.rounds.held = WordGiven()
    asked.rounds.loose = False
    c.load(F_LEN, made.address, 2 * answers, True, made.there)
    var word: List[UInt64] = [step]
    c.put(F_LEN + 3 * answers, word^)
    c.run[BC_ALONG_SLOPE](answers, 0, 0, 3, QuadArgs(F_LEN, F_LEN + 2 * answers, answers, F_LEN + 3 * answers))
    c.give(F_LEN + 2 * answers, answers, to.address, to.wide, to.there)
    c.finish()
    _ = len(held.hosts) + len(held.there)  # the two runs' words, read until here


def _moved_on[C: WordColumn, KIND: Int](asked: BdAsked, x: WordGiven, count: Int, along: WordGiven, to: WordGiven) raises -> UInt64:
    """The `count` numbers x moved both ways by the step h along `along`, one behind the other to `to`; h, 0 for a direction of zeros."""
    var runs = bd_runs(max(count, 1))
    var direction = F_LEN + count
    var most = direction + count
    var parts = most + AL_PARTS * runs
    var step = parts + runs
    var moved = step + 1
    var c = C(moved + 2 * count, 1)
    c.put(0, asked.rounds.head.frame(F_LEN, asked.rounds.pending))  # (of a record the places are those of the numbers x, loaded at F_LEN)
    c.load(F_LEN, x.address, count, x.wide, x.there)
    c.load(direction, along.address, count, along.wide, along.there)
    var a = QuadArgs(F_LEN, most, count, runs, parts, direction)
    c.run[BC_ALONG_MOST, KIND](runs, 0, 0, 2 * (count // runs + 1), a)
    c.run[BC_ALONG_STEP, KIND](runs, AL_PARTS, 0, 8 * (count // runs + 1) + AL_PARTS * runs, a)
    var found = c.take(parts, runs)
    var largest = D64_ZERO
    for r in range(runs):  # small-loop(the runs' largest: a number a 256 of the argument's)
        largest = max(largest, found[r])  # (the bits of numbers of at least 0 stand in their order)
    if deq(largest, D64_ZERO):
        c.finish()
        return D64_ZERO
    var h = ddiv(dw(_SHARE), largest)
    var word: List[UInt64] = [h]
    c.put(step, word^)
    c.run[BC_ALONG_MOVE, KIND](count, 0, 0, 3, QuadArgs(F_LEN, 0, count, 0, step, direction, moved))
    c.give(moved, 2 * count, to.address, True, to.there)
    c.finish()
    return h
