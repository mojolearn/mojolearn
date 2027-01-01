# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""DYNAMIC PROGRAMMING ON A GIVEN DECISION PROCESS: the value of a policy, the best values by value and by policy iteration, and the gradients of the
values, by the launches of rl/value_cells.mojo on the column the library runs on.

A SWEEP IS ONE LAUNCH over all states. The sweeps follow each other by nature; SWEEPS of them are made between two reads of the largest change, the one
number the host decides by. The arrays are read where they lie and the answers stay there. No state."""
from core.d64_words import dto_int, dv, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from optimize.word_given import WordGiven, WordIds
from rl.words import (
    F_A, F_EACH, F_GAMMA, F_LEN, F_P, F_R, F_S, F_TAU, RC_COSTATE, RC_FOLD, RC_IMPROVE, RC_MOST, RC_Q, RC_RUNS, RC_SHARE_P, RC_SHARE_PI, RC_SHARE_R,
    RC_SWEEP, RC_UNSURE, SW_BEST, SW_POLICY, SW_TAKEN, rl_runs,
)

#: the sweeps between two reads of the largest change
comptime SWEEPS = 8


# ---------------------------------------------------------------- sums and the largest, for every driver of this family


def rl_room(n: Int, columns: Int = 1) -> Int:
    """The words the runs of n numbers a column take."""
    return max(columns, 2) * rl_runs(n) + 4


def rl_sum_on[C: WordColumn](mut c: C, src: Int, stride: Int, n: Int, columns: Int, room: Int, dst: Int, over: Int = 0) raises:
    """The sums of the first `columns` numbers of n rows of `stride`, to `dst`, over `over` where it is above 0."""
    var runs = rl_runs(n)
    c.run[RC_RUNS](columns * runs, 0, 0, n // max(runs, 1), QuadArgs(src, stride, n, room, runs))
    c.run[RC_FOLD](columns, 0, 0, runs, QuadArgs(room, runs, dst, over))


def rl_most_on[C: WordColumn](mut c: C, src: Int, n: Int, room: Int) raises -> Float64:
    """The largest of n numbers, none below 0, on the host."""
    var at = src
    var count = n
    var to = room
    while True:  # driver-loop: over the levels of runs
        var runs = rl_runs(count)
        c.run[RC_MOST](runs, 0, 0, count // max(runs, 1), QuadArgs(at, 0, count, to))
        if runs <= 1:
            break
        at = to
        count = runs
        to += runs
    return dv(c.take(to, 1)[0])


def rl_sure_on[C: WordColumn](mut c: C, at: Int, rows: Int, width: Int, flags: Int, room: Int, name: String, where: String) raises:
    """Refuses rows of `width` numbers that are no probabilities; `flags`: a word a row."""
    c.run[RC_UNSURE](rows, 0, 0, width, QuadArgs(at, flags, width))
    var to = room + rl_room(rows) - 1
    rl_sum_on[C](c, flags, 1, rows, 1, room, to)
    var found = dto_int(c.take(to, 1)[0])
    if found > 0:
        raise Error("ValueError: " + where + ": " + name + " must hold probabilities, each row along the last axis of the sum 1; " + String(found)
                    + " of its rows are none")


# ---------------------------------------------------------------- a decision process


struct RlMdp(Movable):
    """A decision process of n states and na actions, and how long to sweep over it."""

    var n: Int
    var na: Int
    var each: Bool           # the rewards are given for each next state
    var transitions: WordGiven
    var rewards: WordGiven
    var gamma: Float64
    var tol: Float64
    var most: Int            # the most sweeps

    def __init__(out self, n: Int, na: Int, each: Bool, gamma: Float64, tol: Float64, most: Int):
        self.n = n
        self.na = na
        self.each = each
        self.transitions = WordGiven()
        self.rewards = WordGiven()
        self.gamma = gamma
        self.tol = tol
        self.most = most

    def pairs(self) -> Int:
        return self.n * self.na

    def prices(self) -> Int:
        """The numbers of the rewards."""
        return self.pairs() * (self.n if self.each else 1)


struct _Spots(ImplicitlyCopyable, Movable):
    """Where a call's parts stand in its column."""

    var p: Int
    var r: Int
    var policy: Int     # (S, A) probabilities, or an action a state
    var v: Int          # the values, and those of the sweep before
    var after: Int
    var q: Int
    var l: Int          # the costate, twice
    var l_after: Int
    var g: Int          # the gradient in the values
    var flags: Int      # a word a row of probabilities, or a state's change
    var room: Int
    var of_r: Int
    var of_p: Int
    var of_policy: Int
    var end: Int

    def __init__(out self, m: RlMdp, given_policy: Bool, pulls: Bool):
        var held = m.pairs() if given_policy else m.n
        self.p = F_LEN
        self.r = self.p + m.pairs() * m.n
        self.policy = self.r + m.prices()
        self.v = self.policy + held
        self.after = self.v + m.n
        self.q = self.after + m.n
        self.l = self.q + m.pairs()
        self.l_after = self.l + (m.n if pulls else 0)
        self.g = self.l_after + (m.n if pulls else 0)
        self.flags = self.g + (m.n if pulls else 0)
        self.room = self.flags + m.pairs()
        self.of_r = self.room + rl_room(m.pairs())
        self.of_p = self.of_r + (m.prices() if pulls else 0)
        self.of_policy = self.of_p + (m.pairs() * m.n if pulls else 0)
        self.end = self.of_policy + (m.pairs() if pulls and given_policy else 0)


def _begun_on[C: WordColumn](mut c: C, m: RlMdp, s: _Spots, margin: Float64, where: String) raises:
    """The frame, the process and its check; the values start at 0 (a column's words are not cleared, so they are put)."""
    var words = List[UInt64](length=F_LEN, fill=UInt64(0))
    words[F_S] = UInt64(m.n)
    words[F_A] = UInt64(m.na)
    words[F_P] = UInt64(s.p)
    words[F_R] = UInt64(s.r)
    words[F_EACH] = UInt64(1 if m.each else 0)
    words[F_GAMMA] = dw(m.gamma)
    words[F_TAU] = dw(margin)
    c.put(0, words^)
    c.load(s.p, m.transitions.address, m.pairs() * m.n, False, m.transitions.there)
    c.load(s.r, m.rewards.address, m.prices(), False, m.rewards.there)
    c.put(s.v, List[UInt64](length=m.n, fill=UInt64(0)))
    rl_sure_on[C](c, s.p, m.pairs(), m.n, s.flags, s.room, String("transitions"), where)


def _swept_on[C: WordColumn, CELL: Int, KIND: Int](mut c: C, m: RlMdp, s: _Spots, first: Int, second: Int, most: Int) raises -> Tuple[Int, Int]:
    """Sweeps of CELL from the numbers at `first`, in turn with those at `second`, until none moves by more than tol or `most` are made: how many, and
    where the last ones stand."""
    var at = first
    var to = second
    var made = 0
    while made < most:  # driver-loop: over the sweeps, each from the one before
        for _ in range(min(SWEEPS, most - made)):  # driver-loop: over the sweeps between two reads
            c.run[CELL, KIND](m.n, 0, 0, 2 * m.pairs(), QuadArgs(at, to, s.flags, s.policy, s.g))
            var kept = at
            at = to
            to = kept
            made += 1
        if rl_most_on[C](c, s.flags, m.n, s.room) <= m.tol:
            break
    return (made, at)


def rl_evaluate_on[C: WordColumn](m: RlMdp, policy: WordGiven, values: WordGiven, q_values: WordGiven, where: String) raises -> Int:
    """The values of a policy, (S, A) probabilities, and of each action before it goes on by the policy. How many sweeps were made."""
    var s = _Spots(m, True, False)
    var c = C(s.end, 1)
    _begun_on[C](c, m, s, 0.0, where)
    c.load(s.policy, policy.address, m.pairs(), False, policy.there)
    rl_sure_on[C](c, s.policy, m.n, m.na, s.flags, s.room, String("policy"), where)
    var ran = _swept_on[C, RC_SWEEP, SW_POLICY](c, m, s, s.v, s.after, m.most)
    c.run[RC_Q](m.pairs(), 0, 0, 2 * m.n, QuadArgs(ran[1], s.q))
    c.give(ran[1], m.n, values.address, False, values.there)
    c.give(s.q, m.pairs(), q_values.address, False, q_values.there)
    c.finish()
    return ran[0]


def _best_on[C: WordColumn](mut c: C, m: RlMdp, s: _Spots) raises -> Tuple[Int, Int]:
    """The best values by value iteration, their Q and the first best action of each state: how many sweeps, and where the values stand."""
    var ran = _swept_on[C, RC_SWEEP, SW_BEST](c, m, s, s.v, s.after, m.most)
    c.put(s.policy, List[UInt64](length=m.n, fill=UInt64(0)))
    c.run[RC_Q](m.pairs(), 0, 0, 2 * m.n, QuadArgs(ran[1], s.q))
    c.run[RC_IMPROVE](m.n, 0, 0, m.na, QuadArgs(s.q, s.policy, s.flags))
    return (ran[0], ran[1])


def _optimum_given[C: WordColumn](mut c: C, m: RlMdp, s: _Spots, at: Int, values: WordGiven, q_values: WordGiven, policy: WordGiven) raises:
    c.give(at, m.n, values.address, False, values.there)
    c.give(s.q, m.pairs(), q_values.address, False, q_values.there)
    var ids = WordIds()
    ids.give[C](c, s.policy, m.n, policy)
    c.finish()
    _ = ids.held()  # read by the launches the wait ended


def rl_value_iteration_on[C: WordColumn](m: RlMdp, values: WordGiven, q_values: WordGiven, policy: WordGiven, where: String) raises -> Int:
    """How many sweeps were made."""
    var s = _Spots(m, False, False)
    var c = C(s.end, 1)
    _begun_on[C](c, m, s, 0.0, where)
    var ran = _best_on[C](c, m, s)
    _optimum_given[C](c, m, s, ran[1], values, q_values, policy)
    return ran[0]


def rl_policy_iteration_on[C: WordColumn](m: RlMdp, rounds: Int, values: WordGiven, q_values: WordGiven, policy: WordGiven, where: String) raises -> Int:
    """Evaluations and improvements in turn, from action 0 everywhere, until no state's action changes or `rounds` are made: how many. An action gives way
    to one that is worth more by more than what the evaluation's tolerance can hide, so the turns end."""
    var s = _Spots(m, False, False)
    var c = C(s.end, 1)
    var margin = 2.0 * m.tol / (1.0 - m.gamma) if m.gamma < 1.0 else m.tol
    _begun_on[C](c, m, s, margin, where)
    c.put(s.policy, List[UInt64](length=m.n, fill=UInt64(0)))
    var at = s.v
    var made = 0
    var changed = s.room + rl_room(m.n) - 1
    while made < rounds:  # driver-loop: over the turns, each from the policy before
        var ran = _swept_on[C, RC_SWEEP, SW_TAKEN](c, m, s, at, s.after if at == s.v else s.v, m.most)
        at = ran[1]
        c.run[RC_Q](m.pairs(), 0, 0, 2 * m.n, QuadArgs(at, s.q))
        c.run[RC_IMPROVE](m.n, 0, 0, m.na, QuadArgs(s.q, s.policy, s.flags))
        made += 1
        rl_sum_on[C](c, s.flags, 1, m.n, 1, s.room, changed)
        if dto_int(c.take(changed, 1)[0]) == 0:
            break
    _optimum_given[C](c, m, s, at, values, q_values, policy)
    return made


# ---------------------------------------------------------------- their gradients


def _pulled_on[C: WordColumn, KIND: Int](mut c: C, m: RlMdp, s: _Spots, values: Int, bar: WordGiven, in_p: WordGiven, in_r: WordGiven) raises -> Int:
    """Of the gradient `bar` in the values those in the process; where the costate stands."""
    c.load(s.g, bar.address, m.n, False, bar.there)
    c.load(s.l, bar.address, m.n, False, bar.there)
    var ran = _swept_on[C, RC_COSTATE, KIND](c, m, s, s.l, s.l_after, m.most)
    c.run[RC_SHARE_R, KIND](m.prices(), 0, 0, 6, QuadArgs(ran[1], s.of_r, 0, s.policy))
    c.run[RC_SHARE_P, KIND](m.pairs() * m.n, 0, 0, 8, QuadArgs(ran[1], s.of_p, values, s.policy))
    c.give(s.of_r, m.prices(), in_r.address, False, in_r.there)
    c.give(s.of_p, m.pairs() * m.n, in_p.address, False, in_p.there)
    return ran[1]


def rl_evaluate_bar_on[C: WordColumn](m: RlMdp, policy: WordGiven, bar: WordGiven, in_p: WordGiven, in_r: WordGiven, in_policy: WordGiven, where: String) raises:
    var s = _Spots(m, True, True)
    var c = C(s.end, 1)
    _begun_on[C](c, m, s, 0.0, where)
    c.load(s.policy, policy.address, m.pairs(), False, policy.there)
    rl_sure_on[C](c, s.policy, m.n, m.na, s.flags, s.room, String("policy"), where)
    var ran = _swept_on[C, RC_SWEEP, SW_POLICY](c, m, s, s.v, s.after, m.most)
    var costate = _pulled_on[C, SW_POLICY](c, m, s, ran[1], bar, in_p, in_r)
    c.run[RC_SHARE_PI](m.pairs(), 0, 0, 2 * m.n, QuadArgs(costate, s.of_policy, ran[1]))
    c.give(s.of_policy, m.pairs(), in_policy.address, False, in_policy.there)
    c.finish()


def rl_optimum_bar_on[C: WordColumn](m: RlMdp, bar: WordGiven, in_p: WordGiven, in_r: WordGiven, where: String) raises:
    """Of the best values: those of the best policy, which does not change for a small change of the process (the envelope of the maximum)."""
    var s = _Spots(m, False, True)
    var c = C(s.end, 1)
    _begun_on[C](c, m, s, 0.0, where)
    var ran = _best_on[C](c, m, s)
    _ = _pulled_on[C, SW_TAKEN](c, m, s, ran[1], bar, in_p, in_r)
    c.finish()
