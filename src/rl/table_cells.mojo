# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LEARNING A TABLE OF ACTION VALUES: one function a launch (rl/cells.mojo; the driver: rl/table.mojo). With a transition (s, a, r, s') and y its target,
    Q(s, a) <- Q(s, a) + alpha (y - Q(s, a))                   R. Sutton and A. Barto, 2nd edition, equations 6.7 to 6.9:
    Q-learning      y = r + gamma max_b Q(s', b)
    SARSA           y = r + gamma Q(s', a'), a' the action taken next, chosen before the update
    Expected SARSA  y = r + gamma sum_b pi(b | s') Q(s', b), pi the epsilon-greedy policy of that step
and y = r where s' ends the episode.

THE ORDER OF MANY ENVIRONMENTS (or transitions told together): every target is worked out from the table as it stands; then each Q(s, a) takes the targets
that are its own one after another, in the order of the environments. One environment alone is the published algorithm, step by step.

A thread an environment, or the first one of those that share a pair; no two threads write one number. No allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dfma, dfrom_int, dgt, dlt, dmax, dmul, dneg, dsub, dto_int
from optimize.quad_words import QuadArgs
from rl.env_body import rl_epsilon, rl_explored, rl_uniform
from rl.value_cells import rl_alive, rl_bootstrapped, rl_drawn_toward, rl_largest
from rl.words import (
    F_A, F_EACH, F_END, F_FIRST, F_FIRSTS, F_GAMMA, F_N, F_P, F_QT, F_R, F_S, F_TAU, F_TE, F_TK, RS_ENV, RS_RESET, RW, TE_ACTION, TE_EPISODE, TE_RETURN,
    TE_STATE, TE_TOTAL, TE_WORDS, TK_Q, TK_SARSA, fw,
)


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
def _moved(w: RW, e: Int, t: Int, begun: Int) -> Tuple[Int, D64]:
    """Environment e's step number t, in a call whose first step is `begun`: the pair it teaches and the pair's target. Its own numbers move on."""
    var na = fw(w, F_A)
    var n = fw(w, F_S)
    var place = t * fw(w, F_N) + e
    var own = w.unsafe_offset(fw(w, F_TE) + e * TE_WORDS)
    var rate = rl_epsilon(w, t - begun)
    var s = dto_int(own[unsafe_offset=TE_STATE])
    if dlt(own[unsafe_offset=TE_STATE], D64_ZERO):
        var count = fw(w, F_FIRSTS)
        var which = dto_int(dmul(rl_uniform(w, RS_RESET, dto_int(own[unsafe_offset=TE_EPISODE]) * fw(w, F_N) + e), dfrom_int(count)))
        s = fw(w, fw(w, F_FIRST) + min(which, count - 1))
    var table = w.unsafe_offset(fw(w, F_QT))
    var b = dto_int(own[unsafe_offset=TE_ACTION])
    if dlt(own[unsafe_offset=TE_ACTION], D64_ZERO):
        b = rl_explored(w, place, table.unsafe_offset(s * na), na, rate)
    var pair = s * na + b
    var after = _drawn_state(w, pair, rl_uniform(w, RS_ENV, place))
    var reward = w[unsafe_offset=fw(w, F_R) + (pair * n + after if fw(w, F_EACH) == 1 else pair)]
    var alive = rl_alive(w, fw(w, F_END), after)
    var follows = -1
    if fw(w, F_TK) == TK_SARSA:
        follows = rl_explored(w, place + fw(w, F_N), table.unsafe_offset(after * na), na, rl_epsilon(w, t + 1 - begun))
    var target = rl_bootstrapped(reward, w[unsafe_offset=F_GAMMA], alive, _after(w, after, max(follows, 0), rate))
    var earned = dadd(own[unsafe_offset=TE_RETURN], reward)
    if dgt(alive, D64_ZERO):
        own[unsafe_offset=TE_STATE] = dfrom_int(after)
        own[unsafe_offset=TE_ACTION] = dfrom_int(follows)
        own[unsafe_offset=TE_RETURN] = earned
    else:
        own[unsafe_offset=TE_STATE] = dneg(D64_ONE)
        own[unsafe_offset=TE_ACTION] = dneg(D64_ONE)
        own[unsafe_offset=TE_EPISODE] = dadd(own[unsafe_offset=TE_EPISODE], D64_ONE)
        own[unsafe_offset=TE_RETURN] = D64_ZERO
        own[unsafe_offset=TE_TOTAL] = dadd(own[unsafe_offset=TE_TOTAL], earned)
    return (pair, target)


@always_inline
def rl_table_act(e: Int, a: QuadArgs, w: RW):
    """RC_TABLE_ACT. Environment e's step number i2 of a call that began at i3: its pair to i0 + e, its target to i1 + e."""
    var made = _moved(w, e, a.i2, a.i3)
    w[unsafe_offset=a.i0 + e] = UInt64(made[0])
    w[unsafe_offset=a.i1 + e] = made[1]


@always_inline
def rl_table_walk(a: QuadArgs, w: RW):
    """RC_TABLE_WALK. One environment alone: i1 steps from number i0 on, each taught before the next (serial by nature), in a call that began at i3."""
    var table = w.unsafe_offset(fw(w, F_QT))
    for t in range(a.i0, a.i0 + a.i1):  # the steps
        var made = _moved(w, 0, t, a.i3)
        table[unsafe_offset=made[0]] = rl_drawn_toward(w[unsafe_offset=F_TAU], table[unsafe_offset=made[0]], made[1])


@always_inline
def rl_table_tell(i: Int, a: QuadArgs, w: RW):
    """RC_TABLE_TELL. Transition i's pair, to i0 + i, and target, to i1 + i: its state at i3, action at i4, reward at i5, next state at i6, end at i7 (0:
    none), next action at i8 (0: none)."""
    w[unsafe_offset=a.i0 + i] = UInt64(fw(w, a.i3 + i) * fw(w, F_A) + fw(w, a.i4 + i))
    var follows = fw(w, a.i8 + i) if a.i8 != 0 else 0
    w[unsafe_offset=a.i1 + i] = rl_bootstrapped(w[unsafe_offset=a.i5 + i], w[unsafe_offset=F_GAMMA], rl_alive(w, a.i7, i),
                                                _after(w, fw(w, a.i6 + i), follows, rl_epsilon(w, 0)))


@always_inline
def rl_table_take(i: Int, a: QuadArgs, w: RW):
    """RC_TABLE_TAKE. Where i is the first of the i2 pairs at i0 that is its own, Q of that pair takes every target at i1 of it, in their order."""
    var pair = w[unsafe_offset=a.i0 + i]
    for j in range(i):  # those before it
        if w[unsafe_offset=a.i0 + j] == pair:
            return
    var at = fw(w, F_QT) + Int(pair)
    var q = w[unsafe_offset=at]
    for j in range(i, a.i2):  # it and those after it
        if w[unsafe_offset=a.i0 + j] == pair:
            q = rl_drawn_toward(w[unsafe_offset=F_TAU], q, w[unsafe_offset=a.i1 + j])
    w[unsafe_offset=at] = q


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
