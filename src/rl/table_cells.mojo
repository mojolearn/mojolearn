# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEARNING A TABLE OF ACTION VALUES: one function a launch (rl/cells.mojo; the driver: rl/table.mojo). With a pair (s, a), its reward r, the state s' after
it and y its target,
    Q(s, a) <- Q(s, a) + alpha (y - Q(s, a))                   R. Sutton and A. Barto, 2nd edition, equations 6.7 to 6.9:
    Q-learning      y = r + gamma max_b Q(s', b)
    SARSA           y = r + gamma Q(s', a'), a' the action taken next, chosen before the update
    Expected SARSA  y = r + gamma sum_b pi(b | s') Q(s', b), pi the epsilon-greedy policy of that step
and y = r where s' ends the episode.

N-STEP TARGETS (their sections 7.1 to 7.3): y = r_1 + gamma r_2 + ... + gamma^(m - 1) r_m + gamma^m times what the state after the m-th reward is worth, as
above. A pair is taught m steps after it was taken; where the episode ends its last pairs are taught by the rewards that are left. An m-step Q-learning
does not correct for the exploring actions in between.

DYNA-Q (their section 8.2): every step is also kept in a model, the last reward and next state of each pair, and after it `planning_steps` rounds teach a
pair drawn evenly from those that were ever taken by what the model remembers of it.

THE ORDER OF MANY ENVIRONMENTS (or transitions told together): every target is worked out from the table as it stands; then each Q(s, a) takes the targets
that are its own one after another, in the order of the environments. One environment alone is the published algorithm, step by step.

A thread an environment, or the first one of those that share a pair, or a cell of the table; no two threads write one number. No allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfma, dfrom_int, dgt, dlt, dmul, dneg, dsub, dto_int
from optimize.quad_words import QuadArgs
from rl.env_body import rl_epsilon, rl_explored, rl_one_of, rl_uniform
from rl.value_cells import rl_alive, rl_bootstrapped, rl_drawn_toward, rl_largest
from rl.words import (
    F_A, F_EACH, F_END, F_FIRST, F_FIRSTS, F_GAMMA, F_GAMMAM, F_M, F_MODEL, F_N, F_P, F_PLAN, F_QT, F_R, F_S, F_TAU, F_TE, F_TEW, F_TK, RS_ACT, RS_ENV,
    RS_PLAN, RS_RESET, RW, TE_ACTION, TE_EPISODE, TE_HELD, TE_RETURN, TE_RING, TE_STATE, TE_TOTAL, TK_Q, TK_SARSA, TM_LIST, TM_NEXT, TM_PARTS, TM_REWARD, fw,
)

#: in the place of a pair: there is no target
comptime NO_PAIR = ~UInt64(0)


@always_inline
def _after(w: RW, next_state: Int, next_action: Int, rate: D64) -> D64:
    """What the next state is worth to the table's kind; `next_action`: SARSA's."""
    var na = fw(w, F_A)
    var row = w.unsafe_offset(fw(w, F_QT) + next_state * na)
    var kind = fw(w, F_TK)
    if kind == TK_SARSA:
        return row[unsafe_offset=next_action]
    var best = row[unsafe_offset=rl_largest(row, na)]
    if kind == TK_Q:
        return best
    var total = D64_ZERO
    for b in range(na):  # the actions
        total = dadd(total, row[unsafe_offset=b])
    return dfma(ddiv(rate, dfrom_int(na)), total, dmul(dsub(D64_ONE, rate), best))


@always_inline
def _drawn_state(w: RW, pair: Int, u: D64) -> Int:
    """The next state: the first whose running probability is above u, else the last that is possible."""
    var n = fw(w, F_S)
    var p = w.unsafe_offset(fw(w, F_P) + pair * n)
    var running = D64_ZERO
    var last = 0
    for t in range(n):  # the next states
        if dgt(p[unsafe_offset=t], D64_ZERO):
            last = t
            running = dadd(running, p[unsafe_offset=t])
            if dlt(u, running):
                break
    return last


@always_inline
def _remembered(w: RW, to: Int, apart: Int, i: Int, pair: Int, reward: D64, next_state: Int, alive: D64):
    """A step for the model: its pair, its reward and its next state + 1, negative where it ended the episode, `apart` words apart from word `to` + i on."""
    w[unsafe_offset=to + i] = UInt64(pair)
    w[unsafe_offset=to + apart + i] = reward
    var code = dfrom_int(next_state + 1)
    w[unsafe_offset=to + 2 * apart + i] = code if dgt(alive, D64_ZERO) else dneg(code)


@always_inline
def _moved(w: RW, e: Int, t: Int, begun: Int, pairs: Int, targets: Int, model: Int):
    """Environment e's step number t, in a call whose first step is `begun`. The pairs it teaches, in the order they were taken, and their targets, to the m
    words of e at `pairs` and `targets` (NO_PAIR: none), and, for an agent that plans, the step itself to `model`. Its own numbers move on."""
    var na = fw(w, F_A)
    var n = fw(w, F_S)
    var m = fw(w, F_M)
    var own = w.unsafe_offset(fw(w, F_TE) + e * fw(w, F_TEW))
    var rate = rl_epsilon(w, t - begun)
    var s = dto_int(own[unsafe_offset=TE_STATE])
    if dlt(own[unsafe_offset=TE_STATE], D64_ZERO):
        s = fw(w, fw(w, F_FIRST) + rl_one_of(rl_uniform(w, RS_RESET, e, dto_int(own[unsafe_offset=TE_EPISODE])), fw(w, F_FIRSTS)))
    var table = w.unsafe_offset(fw(w, F_QT))
    var b = dto_int(own[unsafe_offset=TE_ACTION])
    if dlt(own[unsafe_offset=TE_ACTION], D64_ZERO):
        b = rl_explored(w, RS_ACT, e, t, table.unsafe_offset(s * na), na, rate)
    var pair = s * na + b
    var after = _drawn_state(w, pair, rl_uniform(w, RS_ENV, e, t))
    var reward = w[unsafe_offset=fw(w, F_R) + (pair * n + after if fw(w, F_EACH) == 1 else pair)]
    var alive = rl_alive(w, fw(w, F_END), after)
    var follows = -1
    if fw(w, F_TK) == TK_SARSA:
        follows = rl_explored(w, RS_ACT, e, t + 1, table.unsafe_offset(after * na), na, rl_epsilon(w, t + 1 - begun))
    if fw(w, F_MODEL) != 0:
        _remembered(w, model, fw(w, F_N), e, pair, reward, after, alive)
    # the step's place in the ring of the last m, and the steps the episode now has
    var held = dto_int(own[unsafe_offset=TE_HELD])
    var ring = own.unsafe_offset(TE_RING)
    ring[unsafe_offset=held % m] = dfrom_int(pair)
    ring[unsafe_offset=m + held % m] = reward
    for k in range(m):  # small-loop(a target's rewards)
        w[unsafe_offset=pairs + e * m + k] = NO_PAIR
    var gamma = w[unsafe_offset=F_GAMMA]
    var earned = dadd(own[unsafe_offset=TE_RETURN], reward)
    if dgt(alive, D64_ZERO):
        if held + 1 >= m:
            var y = _after(w, after, max(follows, 0), rate)
            for back in range(m):  # small-loop(a target's rewards, the last first)
                y = rl_bootstrapped(ring[unsafe_offset=m + (held - back) % m], gamma, D64_ONE, y)
            w[unsafe_offset=pairs + e * m] = UInt64(dto_int(ring[unsafe_offset=(held + 1) % m]))
            w[unsafe_offset=targets + e * m] = y
        own[unsafe_offset=TE_STATE] = dfrom_int(after)
        own[unsafe_offset=TE_ACTION] = dfrom_int(follows)
        own[unsafe_offset=TE_RETURN] = earned
        own[unsafe_offset=TE_HELD] = dfrom_int(held + 1)
        return
    var left = min(held + 1, m)
    var y = D64_ZERO
    for back in range(left):  # small-loop(the pairs that wait, the last first)
        y = rl_bootstrapped(ring[unsafe_offset=m + (held - back) % m], gamma, D64_ONE, y)
        w[unsafe_offset=pairs + e * m + left - 1 - back] = UInt64(dto_int(ring[unsafe_offset=(held - back) % m]))
        w[unsafe_offset=targets + e * m + left - 1 - back] = y
    own[unsafe_offset=TE_STATE] = dneg(D64_ONE)
    own[unsafe_offset=TE_ACTION] = dneg(D64_ONE)
    own[unsafe_offset=TE_EPISODE] = dadd(own[unsafe_offset=TE_EPISODE], D64_ONE)
    own[unsafe_offset=TE_RETURN] = D64_ZERO
    own[unsafe_offset=TE_TOTAL] = dadd(own[unsafe_offset=TE_TOTAL], earned)
    own[unsafe_offset=TE_HELD] = D64_ZERO


@always_inline
def rl_table_act(e: Int, a: QuadArgs, w: RW):
    """RC_TABLE_ACT. Environment e's step number i2 of a call that began at i3: its pairs to i0, its targets to i1, m an environment, and the step to i4."""
    _moved(w, e, a.i2, a.i3, a.i0, a.i1, a.i4)


# ---------------------------------------------------------------- the model


@always_inline
def _kept(w: RW, seen: Int, apart: Int, i: Int):
    """Step i of those at `seen` (`_remembered`) into the model."""
    var cells = fw(w, F_S) * fw(w, F_A)
    var model = fw(w, F_MODEL)
    var pair = Int(w[unsafe_offset=seen + i])
    var next_at = model + TM_NEXT * cells + pair
    if w[unsafe_offset=next_at] == D64_ZERO:
        var count = model + TM_PARTS * cells
        var taken = dto_int(w[unsafe_offset=count])
        w[unsafe_offset=model + TM_LIST * cells + taken] = dfrom_int(pair)
        w[unsafe_offset=count] = dfrom_int(taken + 1)
    w[unsafe_offset=model + TM_REWARD * cells + pair] = w[unsafe_offset=seen + apart + i]
    w[unsafe_offset=next_at] = w[unsafe_offset=seen + 2 * apart + i]


@always_inline
def rl_table_model(a: QuadArgs, w: RW):
    """RC_TABLE_MODEL. The i1 steps at i0 into the model, in their order: the last one of a pair is what the model remembers of it. A few words a step."""
    for i in range(a.i1):  # the steps
        _kept(w, a.i0, a.i1, i)


@always_inline
def _planned(w: RW, e: Int, place: Int, pairs: Int, targets: Int, at: Int):
    """A pair of the model by draw `place` of environment e, and its target by what the model remembers, to word `at` of `pairs` and `targets`."""
    var cells = fw(w, F_S) * fw(w, F_A)
    var model = fw(w, F_MODEL)
    var taken = dto_int(w[unsafe_offset=model + TM_PARTS * cells])
    var which = rl_one_of(rl_uniform(w, RS_PLAN, e, place), taken)
    var pair = dto_int(w[unsafe_offset=model + TM_LIST * cells + which])
    var code = w[unsafe_offset=model + TM_NEXT * cells + pair]
    var alive = D64_ZERO if dlt(code, D64_ZERO) else D64_ONE
    w[unsafe_offset=pairs + at] = UInt64(pair)
    w[unsafe_offset=targets + at] = rl_bootstrapped(w[unsafe_offset=model + TM_REWARD * cells + pair], w[unsafe_offset=F_GAMMA], alive,
                                                    _after(w, dto_int(dabs(code)) - 1, 0, D64_ZERO))


@always_inline
def rl_table_plan(e: Int, a: QuadArgs, w: RW):
    """RC_TABLE_PLAN. Round i2 of planning: environment e's pair of the model to i0 + e, its target to i1 + e."""
    _planned(w, e, a.i2, a.i0, a.i1, e)


# ---------------------------------------------------------------- teaching


@always_inline
def _taught(w: RW, pair: UInt64, target: D64):
    """One pair takes its target."""
    if pair == NO_PAIR:
        return
    var at = fw(w, F_QT) + Int(pair)
    w[unsafe_offset=at] = rl_drawn_toward(w[unsafe_offset=F_TAU], w[unsafe_offset=at], target)


@always_inline
def rl_table_walk(a: QuadArgs, w: RW):
    """RC_TABLE_WALK. One environment alone: i1 steps from number i0 on, each taught before the next (serial by nature), in a call that began at i3. i4, i5
    and i6: room for the pairs and the targets of a step and for the step itself. i7: the rounds of planning before these steps."""
    var m = fw(w, F_M)
    var plans = fw(w, F_PLAN)
    for t in range(a.i1):  # the steps
        _moved(w, 0, a.i0 + t, a.i3, a.i4, a.i5, a.i6)
        for k in range(m):  # small-loop(the pairs a step teaches)
            _taught(w, w[unsafe_offset=a.i4 + k], w[unsafe_offset=a.i5 + k])
        if plans > 0:
            _kept(w, a.i6, 1, 0)
        for p in range(plans):  # the rounds of planning, each from the table the one before left
            _planned(w, 0, a.i7 + t * plans + p, a.i4, a.i5, 0)
            _taught(w, w[unsafe_offset=a.i4], w[unsafe_offset=a.i5])


@always_inline
def rl_table_tell(i: Int, a: QuadArgs, w: RW):
    """RC_TABLE_TELL. Transition i's pair, to i0 + i, and target, to i1 + i: its state at i3, action at i4, reward at i5, next state at i6, end at i7 (0:
    none), next action at i8 (0: none). Of an agent of n-step targets a transition is n steps long, so what follows counts gamma^n. i9: where an agent that
    plans is told the step (0: none), i2 transitions in all."""
    var pair = fw(w, a.i3 + i) * fw(w, F_A) + fw(w, a.i4 + i)
    var after = fw(w, a.i6 + i)
    var alive = rl_alive(w, a.i7, i)
    var reward = w[unsafe_offset=a.i5 + i]
    w[unsafe_offset=a.i0 + i] = UInt64(pair)
    var follows = fw(w, a.i8 + i) if a.i8 != 0 else 0
    w[unsafe_offset=a.i1 + i] = rl_bootstrapped(reward, w[unsafe_offset=F_GAMMAM], alive, _after(w, after, follows, rl_epsilon(w, 0)))
    if a.i9 != 0:
        _remembered(w, a.i9, a.i2, i, pair, reward, after, alive)


@always_inline
def rl_table_take[CELLS: Bool](i: Int, a: QuadArgs, w: RW):
    """RC_TABLE_TAKE. Q of a pair takes every target at i1 of those of the i2 pairs at i0 that are its own, in their order: a thread the first of them, or
    (CELLS) a thread a cell of the table, which makes the same words and is less work where there are fewer cells than targets."""
    var pair = UInt64(i)
    var first = 0
    comptime if not CELLS:
        pair = w[unsafe_offset=a.i0 + i]
        first = i
        if pair == NO_PAIR:
            return
        for j in range(i):  # those before it
            if w[unsafe_offset=a.i0 + j] == pair:
                return
    var at = fw(w, F_QT) + Int(pair)
    var q = w[unsafe_offset=at]
    for j in range(first, a.i2):  # its own
        if w[unsafe_offset=a.i0 + j] == pair:
            q = rl_drawn_toward(w[unsafe_offset=F_TAU], q, w[unsafe_offset=a.i1 + j])
    w[unsafe_offset=at] = q


# ---------------------------------------------------------------- what it answers, and the gradients


@always_inline
def rl_table_best(i: Int, a: QuadArgs, w: RW):
    """RC_TABLE_BEST. The best action of state i, or of the i-th state at i2 (0: none), to i0 + i, and what it is worth, to i1 + i."""
    var na = fw(w, F_A)
    var s = fw(w, a.i2 + i) if a.i2 != 0 else i
    var row = w.unsafe_offset(fw(w, F_QT) + s * na)
    var best = rl_largest(row, na)
    w[unsafe_offset=a.i0 + i] = UInt64(best)
    w[unsafe_offset=a.i1 + i] = row[unsafe_offset=best]


@always_inline
def rl_table_back(i: Int, a: QuadArgs, w: RW):
    """RC_TABLE_BACK. Of the gradient at i3 in the table after the i2 transitions whose pairs stand at i0 that in reward i, to i4 + i: alpha, and a factor
    1 - alpha for every later transition of the same pair."""
    var pair = w[unsafe_offset=a.i0 + i]
    var kept = dsub(D64_ONE, w[unsafe_offset=F_TAU])
    var g = dmul(w[unsafe_offset=F_TAU], w[unsafe_offset=a.i3 + Int(pair)])
    for j in range(i + 1, a.i2):  # those after it
        if w[unsafe_offset=a.i0 + j] == pair:
            g = dmul(g, kept)
    w[unsafe_offset=a.i4 + i] = g


@always_inline
def rl_table_values_back(u: Int, a: QuadArgs, w: RW):
    """RC_TABLE_VALUES_BACK. Of the gradients in the table at i0, in the states' values at i1 and in the mean return at i2 (0: none) that in cell u, whose
    state's value is the best cell's, or, behind the cells, in environment u - S A's sum of the returns that ended, of which there are as many as the word at
    i3 says: into the gradient of the record, whose table begins at i4 and whose environments at i5."""
    var na = fw(w, F_A)
    var cells = fw(w, F_S) * na
    if u >= cells:
        var ended = w[unsafe_offset=a.i3]
        if a.i2 != 0 and dgt(ended, D64_ZERO):
            w[unsafe_offset=a.i5 + (u - cells) * fw(w, F_TEW) + TE_TOTAL] = ddiv(w[unsafe_offset=a.i2], ended)
        return
    var s = u // na
    var g = w[unsafe_offset=a.i0 + u] if a.i0 != 0 else D64_ZERO
    if a.i1 != 0 and rl_largest(w.unsafe_offset(fw(w, F_QT) + s * na), na) == u - s * na:
        g = dadd(g, w[unsafe_offset=a.i1 + s])
    w[unsafe_offset=a.i4 + u] = g
