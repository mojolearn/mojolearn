# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE TABULAR AGENTS: the record one is (rl/words.mojo A TABLE), what it learns on a given decision process, from transitions it is told, and what it
answers, by the launches of rl/table_cells.mojo on the column the library runs on.

LEARNING ON A PROCESS with many environments is two launches a step: all act, then the pairs take their targets; an agent that plans adds its model's launch
and two launches a round of planning. The host waits for none of them but once in FLUSH launches, so that the queue stays short. One environment alone is
walked WALK steps a launch. The record comes up once and goes down once. No state."""
from core.d64_words import dto_int, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven, WordIds
from rl.admit import RL_MOST
from rl.mdp import RlMdp, rl_room, rl_sum_on, rl_sure_on
from rl.words import (
    F_A, F_EACH, F_END, F_EPS0, F_EPS1, F_EPSN, F_FIRST, F_FIRSTS, F_GAMMA, F_GAMMAM, F_LEN, F_M, F_MODEL, F_N, F_P, F_PLAN, F_QT, F_R, F_S, F_SEED, F_TAU,
    F_TE, F_TEW, F_TK, RC_COPY, RC_MEAN, RC_STRANGE, RC_TABLE_ACT, RC_TABLE_BACK, RC_TABLE_BEST, RC_TABLE_MODEL, RC_TABLE_PLAN, RC_TABLE_TAKE,
    RC_TABLE_TELL, RC_TABLE_VALUES_BACK, RC_TABLE_WALK, TABLE_MAGIC, TE_ACTION, TE_EPISODE, TE_RING, TE_STATE, TH_A, TH_ALPHA, TH_EPS0, TH_EPS1,
    TH_FRACTION, TH_GAMMA, TH_KIND, TH_LEN, TH_M, TH_MAGIC, TH_N, TH_PLAN, TH_PLANNED, TH_S, TH_SEED_HIGH, TH_SEED_LOW, TH_STEPS, TM_PARTS,
)

#: the launches between two waits, and the steps of one launch of an environment alone
comptime FLUSH = 256
comptime WALK = 16384


struct RlTable(Copyable, Movable):
    """A table's settings on the host."""

    var numbers: List[Float64]

    def __init__(out self, var numbers: List[Float64]):
        self.numbers = numbers^

    def whole(self, field: Int) -> Int:
        return Int(self.numbers[field])

    def pairs(self) -> Int:
        return self.whole(TH_S) * self.whole(TH_A)

    def wide(self) -> Int:
        """An environment's numbers."""
        return TE_RING + 2 * self.whole(TH_M)

    def plans(self) -> Bool:
        return self.whole(TH_PLAN) > 0

    def model(self) -> Int:
        """The number the model begins at."""
        return TH_LEN + self.pairs() + self.whole(TH_N) * self.wide()

    def total(self) -> Int:
        return self.model() + (TM_PARTS * self.pairs() + 1 if self.plans() else 0)

    def seed(self) -> UInt64:
        return UInt64(self.whole(TH_SEED_LOW)) | (UInt64(self.whole(TH_SEED_HIGH)) << 16)

    def frame(self, at: Int) -> List[UInt64]:
        """The frame of a call over the record at `at`."""
        var words = List[UInt64](length=F_LEN, fill=UInt64(0))
        words[F_S] = UInt64(self.whole(TH_S))
        words[F_A] = UInt64(self.whole(TH_A))
        words[F_N] = UInt64(self.whole(TH_N))
        words[F_TK] = UInt64(self.whole(TH_KIND))
        words[F_M] = UInt64(self.whole(TH_M))
        words[F_TEW] = UInt64(self.wide())
        words[F_PLAN] = UInt64(self.whole(TH_PLAN))
        words[F_MODEL] = UInt64(at + self.model() if self.plans() else 0)
        words[F_SEED] = self.seed()
        words[F_QT] = UInt64(at + TH_LEN)
        words[F_TE] = UInt64(at + TH_LEN + self.pairs())
        words[F_GAMMA] = dw(self.numbers[TH_GAMMA])
        var power = 1.0
        for _ in range(self.whole(TH_M)):  # small-loop(a target's rewards)
            power *= self.numbers[TH_GAMMA]
        words[F_GAMMAM] = dw(power)
        words[F_TAU] = dw(self.numbers[TH_ALPHA])
        words[F_EPS0] = dw(self.numbers[TH_EPS0])
        words[F_EPS1] = dw(self.numbers[TH_EPS1])
        return words^


def rl_table_begun(var settings: List[Float64], seed: UInt64, where: String) raises -> List[Float64]:
    """A record with a table of zeros and no episode begun. `settings`: TH_LEN numbers, the seed not among them yet."""
    settings[TH_MAGIC] = Float64(TABLE_MAGIC)
    settings[TH_SEED_LOW] = Float64(Int(seed & 0xFFFF))
    settings[TH_SEED_HIGH] = Float64(Int((seed >> 16) & 0xFFFF))
    var head = RlTable(settings^)
    if head.total() > RL_MOST:
        raise Error("ValueError: " + where + ": the table passes 2147483647 numbers")
    var numbers = head.numbers.copy()
    numbers.resize(head.total(), 0.0)
    var at = TH_LEN + head.pairs()
    for e in range(head.whole(TH_N)):  # small-loop(the environments: once an agent)
        numbers[at + e * head.wide() + TE_STATE] = -1.0
        numbers[at + e * head.wide() + TE_ACTION] = -1.0
    return numbers^


def rl_table_of(var numbers: List[Float64], length: Int, where: String) raises -> RlTable:
    """The table whose first TH_LEN numbers these are, of a record of `length`."""
    var refusal = String("TypeError: ") + where + ": state must be a QLearning, SARSA or ExpectedSARSA of mojolearn.rl, or the float64 array one holds"
    if len(numbers) < TH_LEN or numbers[TH_MAGIC] != Float64(TABLE_MAGIC):
        raise Error(refusal)
    for k in range(TH_ALPHA):  # small-loop(the sizes)
        if not (numbers[k] >= 0.0 and numbers[k] <= 9007199254740992.0):
            raise Error(refusal)
    var made = RlTable(numbers^)
    if made.whole(TH_S) < 1 or made.whole(TH_A) < 1 or made.whole(TH_N) < 1 or made.whole(TH_M) < 1 or made.total() != length:
        raise Error(refusal)
    return made^


def _within_on[C: WordColumn](mut c: C, at: Int, count: Int, bound: Int, flags: Int, room: Int, name: String, where: String) raises:
    """Refuses whole numbers that are not from 0 to `bound` - 1."""
    c.run[RC_STRANGE](count, 0, 0, 2, QuadArgs(at, flags, bound))
    var to = room + rl_room(count) - 1
    rl_sum_on[C](c, flags, 1, count, 1, room, to)
    var found = dto_int(c.take(to, 1)[0])
    if found > 0:
        raise Error("ValueError: " + where + ": " + String(found) + " of the numbers of " + name + " are not from 0 to " + String(bound - 1))


def _take_on[C: WordColumn](mut c: C, table: RlTable, pairs: Int, targets: Int, count: Int) raises:
    """The pairs take their targets. Every thread walks over all of them, so there is one a target or one a cell, whichever are fewer."""
    if table.pairs() < count:
        c.run[RC_TABLE_TAKE, 1](table.pairs(), 0, 0, 2 * count, QuadArgs(pairs, targets, count))
    else:
        c.run[RC_TABLE_TAKE, 0](count, 0, 0, 2 * count, QuadArgs(pairs, targets, count))


def _plan_on[C: WordColumn](mut c: C, table: RlTable, seen: Int, pairs: Int, targets: Int, count: Int, first: Int) raises:
    """`count` steps at `seen` into the model, and planning_steps rounds of one pair of the model for each, the first of them round `first`."""
    c.run[RC_TABLE_MODEL](1, 0, 0, 12 * count, QuadArgs(seen, count))
    for p in range(table.whole(TH_PLAN)):  # driver-loop: over the rounds of planning, each from the table the one before left
        c.run[RC_TABLE_PLAN](count, 0, 0, 60 + 2 * table.whole(TH_A), QuadArgs(pairs, targets, first + p))
        _take_on[C](c, table, pairs, targets, count)


# ---------------------------------------------------------------- learning on a process


def rl_table_learn_on[C: WordColumn](table: RlTable, m: RlMdp, steps: Int, ends: WordGiven, firsts: WordGiven, n_firsts: Int, state: WordGiven,
                                     to: WordGiven, where: String) raises:
    """`steps` steps of each environment. `ends` (address 0: none): the states that end an episode; `firsts` (none: state 0) those it begins in."""
    var n = table.whole(TH_N)
    var each = n * table.whole(TH_M)      # the targets of a step
    var total = table.total()
    var p = F_LEN + total
    var r = p + m.pairs() * m.n
    var end = r + m.prices()
    var first = end + m.n
    var count = max(n_firsts, 1)
    var flags = first + count
    var widest = max(m.pairs(), count)
    var room = flags + widest
    var pairs = room + rl_room(widest)
    var targets = pairs + each
    var seen = targets + each
    var c = C(seen + 3 * n, 1)
    var words = table.frame(F_LEN)
    words[F_P] = UInt64(p)
    words[F_R] = UInt64(r)
    words[F_EACH] = UInt64(1 if m.each else 0)
    words[F_END] = UInt64(end if ends.address != 0 else 0)
    words[F_FIRST] = UInt64(first)
    words[F_FIRSTS] = UInt64(count)
    words[F_EPSN] = UInt64(Int(table.numbers[TH_FRACTION] * Float64(steps)))
    c.put(0, words^)
    c.load(F_LEN, state.address, total, state.wide, state.there)
    c.load(p, m.transitions.address, m.pairs() * m.n, False, m.transitions.there)
    c.load(r, m.rewards.address, m.prices(), False, m.rewards.there)
    c.load(end, ends.address, m.n, False, ends.there)
    var ids = WordIds()
    if n_firsts > 0:
        ids.load[C](c, first, firsts, n_firsts)
        _within_on[C](c, first, n_firsts, m.n, flags, room, String("initial_states"), where)
    else:
        c.put(first, List[UInt64](length=1, fill=UInt64(0)))
    rl_sure_on[C](c, p, m.pairs(), m.n, flags, room, String("transitions"), where)
    var begun = table.whole(TH_STEPS)
    var plans = table.whole(TH_PLAN)
    var planned = table.whole(TH_PLANNED)
    var work = 4 * (m.n + m.na) + 200 + 8 * table.whole(TH_M)
    if n == 1:
        var t = 0
        while t < steps:  # driver-loop: over the launches of a long walk
            var span = min(WALK, steps - t)
            c.run[RC_TABLE_WALK](1, 0, 0, span * (work + plans * (80 + 2 * m.na)),
                                 QuadArgs(begun + t, span, 0, begun, pairs, targets, seen, planned + t * plans))
            t += span
    else:
        var queued = 0
        for t in range(steps):  # driver-loop: over the steps, each from the table the one before left
            c.run[RC_TABLE_ACT](n, 0, 0, work, QuadArgs(pairs, targets, begun + t, begun, seen))
            _take_on[C](c, table, pairs, targets, each)
            if plans > 0:
                _plan_on[C](c, table, seen, pairs, targets, n, planned + t * plans)
            queued += 2 + (1 + 2 * plans if plans > 0 else 0)
            if queued >= FLUSH:
                c.finish()
                queued = 0
    c.put(F_LEN + TH_STEPS, List[UInt64](length=1, fill=dw(Float64(begun + steps))))
    c.put(F_LEN + TH_PLANNED, List[UInt64](length=1, fill=dw(Float64(planned + steps * plans))))
    c.give(F_LEN, total, to.address, True, to.there)
    c.finish()
    _ = ids.held()  # read by the launches the waits ended


# ---------------------------------------------------------------- transitions it is told


struct RlTold(Movable):
    """n transitions (address 0: not given)."""

    var n: Int
    var states: WordGiven
    var actions: WordGiven
    var rewards: WordGiven
    var next_states: WordGiven
    var ends: WordGiven
    var next_actions: WordGiven

    def __init__(out self, n: Int):
        self.n = n
        self.states = WordGiven()
        self.actions = WordGiven()
        self.rewards = WordGiven()
        self.next_states = WordGiven()
        self.ends = WordGiven()
        self.next_actions = WordGiven()


struct _Told(ImplicitlyCopyable, Movable):
    """Where they stand in a column behind the record."""

    var states: Int
    var pairs: Int
    var targets: Int
    var seen: Int
    var flags: Int
    var room: Int
    var end: Int

    def __init__(out self, table: RlTable, n: Int):
        self.states = F_LEN + table.total()
        self.pairs = self.states + 6 * n      # the states, actions, rewards, next states, ends and next actions
        self.targets = self.pairs + n
        self.seen = self.targets + n
        self.flags = self.seen + (3 * n if table.plans() else 0)
        self.room = self.flags + n
        self.end = self.room + rl_room(n)


def _told_on[C: WordColumn](mut c: C, mut ids: WordIds, table: RlTable, g: RlTold, s: _Told, state: WordGiven, where: String) raises:
    """The record and the transitions, checked, and each one's pair and target."""
    var n = g.n
    c.put(0, table.frame(F_LEN))  # (F_EPSN 0: the exploration is at its end)
    c.load(F_LEN, state.address, table.total(), state.wide, state.there)
    ids.load[C](c, s.states, g.states, n)
    ids.load[C](c, s.states + n, g.actions, n)
    c.load(s.states + 2 * n, g.rewards.address, n, False, g.rewards.there)
    ids.load[C](c, s.states + 3 * n, g.next_states, n)
    c.load(s.states + 4 * n, g.ends.address, n, False, g.ends.there)
    ids.load[C](c, s.states + 5 * n, g.next_actions, n)
    _within_on[C](c, s.states, n, table.whole(TH_S), s.flags, s.room, String("states"), where)
    _within_on[C](c, s.states + n, n, table.whole(TH_A), s.flags, s.room, String("actions"), where)
    _within_on[C](c, s.states + 3 * n, n, table.whole(TH_S), s.flags, s.room, String("next_states"), where)
    if g.next_actions.address != 0:
        _within_on[C](c, s.states + 5 * n, n, table.whole(TH_A), s.flags, s.room, String("next_actions"), where)
    c.run[RC_TABLE_TELL](n, 0, 0, 2 * table.whole(TH_A) + 8,
                         QuadArgs(s.pairs, s.targets, n, s.states, s.states + n, s.states + 2 * n, s.states + 3 * n,
                                  s.states + 4 * n if g.ends.address != 0 else 0, s.states + 5 * n if g.next_actions.address != 0 else 0,
                                  s.seen if table.plans() else 0))


def rl_table_tell_on[C: WordColumn](table: RlTable, g: RlTold, state: WordGiven, to: WordGiven, where: String) raises:
    var s = _Told(table, g.n)
    var c = C(s.end, 1)
    var ids = WordIds()
    _told_on[C](c, ids, table, g, s, state, where)
    _take_on[C](c, table, s.pairs, s.targets, g.n)
    if table.plans():
        _plan_on[C](c, table, s.seen, s.pairs, s.targets, g.n, table.whole(TH_PLANNED))
        c.put(F_LEN + TH_PLANNED, List[UInt64](length=1, fill=dw(Float64(table.whole(TH_PLANNED) + table.whole(TH_PLAN)))))
    c.give(F_LEN, table.total(), to.address, True, to.there)
    c.finish()
    _ = ids.held()  # read by the launches the waits ended


def rl_table_tell_bar_on[C: WordColumn](table: RlTable, g: RlTold, state: WordGiven, bar: WordGiven, to: WordGiven, where: String) raises:
    """Of the gradient `bar` in the record after the transitions that in their rewards."""
    var s = _Told(table, g.n)
    var back = s.end
    var made = back + table.total()
    var c = C(made + g.n, 1)
    var ids = WordIds()
    _told_on[C](c, ids, table, g, s, state, where)
    c.load(back, bar.address, table.total(), False, bar.there)
    c.run[RC_TABLE_BACK](g.n, 0, 0, 2 * g.n, QuadArgs(s.pairs, 0, g.n, back + TH_LEN, made))
    c.give(made, g.n, to.address, False, to.there)
    c.finish()
    _ = ids.held()  # read by the launches the waits ended


# ---------------------------------------------------------------- what it answers


def rl_table_best_on[C: WordColumn](table: RlTable, states: WordGiven, n: Int, state: WordGiven, actions: WordGiven, where: String) raises:
    """The best action of each of n states."""
    var total = table.total()
    var asked = F_LEN + total
    var best = asked + n
    var worth = best + n
    var room = worth + n
    var c = C(room + rl_room(n), 1)
    c.put(0, table.frame(F_LEN))
    c.load(F_LEN, state.address, total, state.wide, state.there)
    var ids = WordIds()
    ids.load[C](c, asked, states, n)
    _within_on[C](c, asked, n, table.whole(TH_S), worth, room, String("states"), where)
    c.run[RC_TABLE_BEST](n, 0, 0, table.whole(TH_A), QuadArgs(best, worth, asked))
    ids.give[C](c, best, n, actions)
    c.finish()
    _ = ids.held()  # read by the launches the waits ended


def _episodes_on[C: WordColumn](mut c: C, table: RlTable, room: Int, sums: Int) raises:
    """The episodes that ended, the returns under way and the returns that ended, each summed over the environments, to `sums`."""
    rl_sum_on[C](c, F_LEN + TH_LEN + table.pairs() + TE_EPISODE, table.wide(), table.whole(TH_N), 3, room, sums)


def rl_table_values_on[C: WordColumn](table: RlTable, state: WordGiven, q_values: WordGiven, values: WordGiven, policy: WordGiven, ended: WordGiven,
                                      mean: WordGiven) raises:
    """The table, each state's best action and its worth, the episodes that ended and their mean return (not a number where none did)."""
    var total = table.total()
    var n = table.whole(TH_S)
    var best = F_LEN + total
    var worth = best + n
    var sums = worth + n
    var room = sums + 3
    var c = C(room + rl_room(table.whole(TH_N), 3), 1)
    c.put(0, table.frame(F_LEN))
    c.load(F_LEN, state.address, total, state.wide, state.there)
    c.run[RC_TABLE_BEST](n, 0, 0, table.whole(TH_A), QuadArgs(best, worth))
    _episodes_on[C](c, table, room, sums)
    c.give(F_LEN + TH_LEN, table.pairs(), q_values.address, False, q_values.there)
    c.give(worth, n, values.address, False, values.there)
    c.give(sums, 1, ended.address, False, ended.there)
    c.run[RC_MEAN](1, 0, 0, 1, QuadArgs(sums + 2, sums))
    c.give(sums + 2, 1, mean.address, False, mean.there)
    var ids = WordIds()
    ids.give[C](c, best, n, policy)
    c.finish()
    _ = ids.held()  # read by the launches the wait ended


def rl_table_values_bar_on[C: WordColumn](table: RlTable, state: WordGiven, of_q: WordGiven, of_values: WordGiven, of_mean: WordGiven,
                                          to: WordGiven) raises:
    """Of the gradients in the table, in the states' values and in the mean return (address 0: none) that in the record."""
    var total = table.total()
    var n = table.whole(TH_S)
    var q = F_LEN + total
    var values = q + table.pairs()
    var mean = values + n
    var sums = mean + 1
    var room = sums + 3
    var made = room + rl_room(table.whole(TH_N), 3)
    var c = C(made + total, 1)
    c.put(0, table.frame(F_LEN))
    c.load(F_LEN, state.address, total, state.wide, state.there)
    c.load(q, of_q.address, table.pairs(), False, of_q.there)
    c.load(values, of_values.address, n, False, of_values.there)
    c.load(mean, of_mean.address, 1, False, of_mean.there)
    _episodes_on[C](c, table, room, sums)
    c.run[RC_COPY](total, 0, 0, 1, QuadArgs(made))
    c.run[RC_TABLE_VALUES_BACK](table.pairs() + table.whole(TH_N), 0, 0, table.whole(TH_A) + 4,
                                QuadArgs(q if of_q.address != 0 else 0, values if of_values.address != 0 else 0, mean if of_mean.address != 0 else 0, sums,
                                         made + TH_LEN, made + TH_LEN + table.pairs()))
    c.give(made, total, to.address, False, to.there)
    c.finish()
