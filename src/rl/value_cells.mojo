# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE VALUES OF STATES, WHAT REWARDS ARE WORTH, AND THE LOSSES' TERMS: one function a launch (rl/cells.mojo), and the scalar bodies the agents' launches
call too (rl/agent_cells.mojo), so that each formula is written once.

DYNAMIC PROGRAMMING over S states and A actions: P at F_P is (S, A, S), R at F_R (S, A) or, with F_EACH, (S, A, S), and
    Q(s, a) = sum_t P(s, a, t) (R + gamma V(t))        R. Sutton and A. Barto, Reinforcement Learning, 2nd edition, equations 4.4 to 4.10
A sweep values every state from the values before it (a thread a state), so the order of the states does not matter.

THE GRADIENT of the values V = R_pi + gamma P_pi V: with g that in V, the costate l solves l = g + gamma P_pi' l, by sweeps as well, and then
    dR(s, a) = l(s) pi(s, a)      dP(s, a, t) = l(s) pi(s, a) (gamma V(t) + R(s, a, t))      dpi(s, a) = l(s) Q(s, a)
where R is inside the second only when it is given for each next state.

THE SUMS over samples are in runs of RL_RUN and then over the runs, in their order. No allocation, no state."""
from core.d64_words import D64, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, ddiv, dexp, dfma, dfrom_int, dgt, dlt, dmax, dmin, dmul, dneg, dsqrt, dsub, dw
from optimize.quad_words import QuadArgs
from rl.words import (
    F_A, F_BATCH, F_CLIP, F_EACH, F_GAMMA, F_LAMBDA, F_N, F_P, F_R, F_S, F_T, F_TAU, RL_RUN, RW, SW_BEST, SW_TAKEN, fw,
)

#: how far the sum of a row of probabilities may be from 1: a float32 row's own rounding is far below
comptime _UNSURE = dw(1e-4)


# ---------------------------------------------------------------- the scalar bodies


@always_inline
def rl_alive(w: RW, at: Int, i: Int) -> D64:
    """1 where flag i of those at `at` (0: none are given) is 0, else 0: whether what comes after counts."""
    if at == 0:
        return D64_ONE
    return D64_ZERO if dgt(w[unsafe_offset=at + i], D64_ZERO) else D64_ONE


@always_inline
def rl_bootstrapped(reward: D64, gamma: D64, alive: D64, after: D64) -> D64:
    """reward + gamma after, where the episode goes on."""
    return dfma(dmul(gamma, alive), after, reward)


@always_inline
def rl_advantage(reward: D64, value: D64, after: D64, alive: D64, gamma: D64, lam: D64, behind: D64) -> D64:
    """A_t = delta_t + gamma lambda A_(t + 1), delta_t = r_t + gamma V_(t + 1) - V_t (J. Schulman et al., 2016, equation 16): `behind` is A_(t + 1)."""
    var delta = dsub(rl_bootstrapped(reward, gamma, alive, after), value)
    return dfma(dmul(dmul(gamma, lam), alive), behind, delta)


@always_inline
def rl_clipped(log_prob: D64, old: D64, advantage: D64, clip: D64) -> SIMD[DType.uint64, 4]:
    """PPO's clipped term -min(r A, clip(r) A), r = e^(log_prob - old) (J. Schulman et al., 2017, equation 7): the term, its slope in log_prob, its slope
    in A, and r. Where the clipped product is the smaller, r has left the interval and the term does not move with it."""
    var ratio = dexp(dsub(log_prob, old))
    var held = dmax(dmin(ratio, dadd(D64_ONE, clip)), dsub(D64_ONE, clip))
    var free = dmul(advantage, ratio)
    var bound = dmul(advantage, held)
    if dgt(free, bound):
        return SIMD[DType.uint64, 4](dneg(bound), D64_ZERO, dneg(held), ratio)
    return SIMD[DType.uint64, 4](dneg(free), dneg(free), dneg(ratio), ratio)


@always_inline
def rl_apart(ratio: D64, log_prob: D64, old: D64) -> D64:
    """(r - 1) - log r, whose mean over a batch is the approximate divergence of the new policy from the old one."""
    return dsub(dsub(ratio, D64_ONE), dsub(log_prob, old))


@always_inline
def rl_value_held(value: D64, old: D64, clip: D64) -> D64:
    """A value no further than `clip` from what it was when the rollout was made; itself, word for word, where it is not."""
    var moved = dsub(value, old)
    if dgt(moved, clip):
        return dadd(old, clip)
    if dlt(moved, dneg(clip)):
        return dsub(old, clip)
    return value


@always_inline
def rl_largest(values: RW, count: Int) -> Int:
    """The place of the largest of `count` numbers, the first of equal ones."""
    var best = 0
    for b in range(1, count):  # the actions
        if dgt(values[unsafe_offset=b], values[unsafe_offset=best]):
            best = b
    return best


@always_inline
def rl_drawn_toward(tau: D64, target: D64, source: D64) -> D64:
    """(1 - tau) target + tau source: a target network's soft update."""
    return dfma(tau, source, dmul(dsub(D64_ONE, tau), target))


# ---------------------------------------------------------------- sums


@always_inline
def rl_runs_of(u: Int, a: QuadArgs, w: RW):
    """RC_RUNS. Of i2 rows of i1 numbers at i0 the sum of column u // i4 over run u % i4, of i4 runs, to i3 + u."""
    var column = u // a.i4
    var r = u - column * a.i4
    var total = D64_ZERO
    for i in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i2)):  # the run
        total = dadd(total, w[unsafe_offset=a.i0 + i * a.i1 + column])
    w[unsafe_offset=a.i3 + u] = total


@always_inline
def rl_fold(c: Int, a: QuadArgs, w: RW):
    """RC_FOLD. Column c's sum over its i1 runs at i0, to i2 + c, over i3 where that is above 0."""
    var total = D64_ZERO
    for r in range(a.i1):  # the runs
        total = dadd(total, w[unsafe_offset=a.i0 + c * a.i1 + r])
    w[unsafe_offset=a.i2 + c] = ddiv(total, dfrom_int(a.i3)) if a.i3 > 0 else total


@always_inline
def rl_added(u: Int, a: QuadArgs, w: RW):
    """RC_ADDED. Number u at i1 added to that at i0, times the word i2 where that is not 0."""
    var x = w[unsafe_offset=a.i1 + u]
    if a.i2 != 0:
        x = dmul(w[unsafe_offset=a.i2], x)
    w[unsafe_offset=a.i0 + u] = dadd(w[unsafe_offset=a.i0 + u], x)


@always_inline
def rl_mean(a: QuadArgs, w: RW):
    """RC_MEAN. The sum at i0 over the count at i1, in its place; not a number where the count is 0."""
    var count = w[unsafe_offset=a.i1]
    w[unsafe_offset=a.i0] = ddiv(w[unsafe_offset=a.i0], count) if dgt(count, D64_ZERO) else D64_NAN


@always_inline
def rl_deviation(a: QuadArgs, w: RW):
    """RC_DEVIATION. The standard deviation of numbers whose mean is at i0 and whose mean square behind it, in the latter's place."""
    var mean = w[unsafe_offset=a.i0]
    w[unsafe_offset=a.i0 + 1] = dsqrt(dmax(dsub(w[unsafe_offset=a.i0 + 1], dmul(mean, mean)), D64_ZERO))


@always_inline
def rl_most(r: Int, a: QuadArgs, w: RW):
    """RC_MOST. The largest of run r of the i2 numbers at i0, none below 0, to i3 + r."""
    var most = D64_ZERO
    for i in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i2)):  # the run
        most = dmax(most, w[unsafe_offset=a.i0 + i])
    w[unsafe_offset=a.i3 + r] = most


@always_inline
def rl_unsure(r: Int, a: QuadArgs, w: RW):
    """RC_UNSURE. 1 to i1 + r where row r of the rows of i2 numbers at i0 is no probability vector, else 0."""
    var row = w.unsafe_offset(a.i0 + r * a.i2)
    var total = D64_ZERO
    var wrong = False
    for k in range(a.i2):  # the row
        var p = row[unsafe_offset=k]
        wrong = wrong or dlt(p, D64_ZERO)
        total = dadd(total, p)
    wrong = wrong or dgt(dabs(dsub(total, D64_ONE)), _UNSURE)
    w[unsafe_offset=a.i1 + r] = D64_ONE if wrong else D64_ZERO


@always_inline
def rl_strange(i: Int, a: QuadArgs, w: RW):
    """RC_STRANGE. 1 to i1 + i where whole number i at i0 is not below i2, else 0 (a negative one is a very large word)."""
    w[unsafe_offset=a.i1 + i] = D64_ZERO if w[unsafe_offset=a.i0 + i] < UInt64(a.i2) else D64_ONE


# ---------------------------------------------------------------- dynamic programming


@always_inline
def _action_value(w: RW, s: Int, b: Int, values: Int) -> D64:
    """Q(s, b) of the values at `values`."""
    var n = fw(w, F_S)
    var pair = s * fw(w, F_A) + b
    var p = w.unsafe_offset(fw(w, F_P) + pair * n)
    var v = w.unsafe_offset(values)
    var gamma = w[unsafe_offset=F_GAMMA]
    var total = D64_ZERO
    if fw(w, F_EACH) == 1:
        var r = w.unsafe_offset(fw(w, F_R) + pair * n)
        for t in range(n):  # the next states
            total = dfma(p[unsafe_offset=t], dfma(gamma, v[unsafe_offset=t], r[unsafe_offset=t]), total)
        return total
    for t in range(n):  # the next states
        total = dfma(p[unsafe_offset=t], v[unsafe_offset=t], total)
    return dfma(gamma, total, w[unsafe_offset=fw(w, F_R) + pair])


@always_inline
def _share[KIND: Int](w: RW, s: Int, b: Int, policy: Int) -> D64:
    """The probability with which the policy at `policy` takes b in s: (S, A) numbers, or (SW_TAKEN) the one action of each state."""
    comptime if KIND == SW_TAKEN:
        return D64_ONE if fw(w, policy + s) == b else D64_ZERO
    else:
        return w[unsafe_offset=policy + s * fw(w, F_A) + b]


@always_inline
def rl_sweep[KIND: Int](s: Int, a: QuadArgs, w: RW):
    """RC_SWEEP. State s's value from the values at i0, to i1 + s, and how far it moved, to i2 + s: by the best action, by the policy at i3, or by its one
    action."""
    var value: D64
    comptime if KIND == SW_TAKEN:
        value = _action_value(w, s, fw(w, a.i3 + s), a.i0)
    elif KIND == SW_BEST:
        value = _action_value(w, s, 0, a.i0)
        for b in range(1, fw(w, F_A)):  # the actions
            value = dmax(value, _action_value(w, s, b, a.i0))
    else:
        value = D64_ZERO
        for b in range(fw(w, F_A)):  # the actions
            value = dfma(_share[KIND](w, s, b, a.i3), _action_value(w, s, b, a.i0), value)
    w[unsafe_offset=a.i1 + s] = value
    w[unsafe_offset=a.i2 + s] = dabs(dsub(value, w[unsafe_offset=a.i0 + s]))


@always_inline
def rl_q(u: Int, a: QuadArgs, w: RW):
    """RC_Q. Q of state u // A and action u % A by the values at i0, to i1 + u."""
    var na = fw(w, F_A)
    var s = u // na
    w[unsafe_offset=a.i1 + u] = _action_value(w, s, u - s * na, a.i0)


@always_inline
def rl_improve(s: Int, a: QuadArgs, w: RW):
    """RC_IMPROVE. State s's action at i1 + s, left where no other is worth more by F_TAU, by the (S, A) values at i0; 1 to i2 + s where it changed."""
    var na = fw(w, F_A)
    var row = w.unsafe_offset(a.i0 + s * na)
    var old = fw(w, a.i1 + s)
    var best = old
    for b in range(na):  # the actions
        if dgt(row[unsafe_offset=b], dadd(row[unsafe_offset=best], w[unsafe_offset=F_TAU])):
            best = b
    w[unsafe_offset=a.i1 + s] = UInt64(best)
    w[unsafe_offset=a.i2 + s] = D64_ZERO if best == old else D64_ONE


@always_inline
def rl_costate[KIND: Int](t: Int, a: QuadArgs, w: RW):
    """RC_COSTATE. l(t) from the costate at i0, to i1 + t, its change to i2 + t: the policy at i3, the gradient in the values at i4."""
    var n = fw(w, F_S)
    var na = fw(w, F_A)
    var p = w.unsafe_offset(fw(w, F_P) + t)
    var total = D64_ZERO
    for s in range(n):  # the states before
        var l = w[unsafe_offset=a.i0 + s]
        comptime if KIND == SW_TAKEN:
            total = dfma(p[unsafe_offset=(s * na + fw(w, a.i3 + s)) * n], l, total)
        else:
            for b in range(na):  # the actions
                total = dfma(dmul(_share[KIND](w, s, b, a.i3), p[unsafe_offset=(s * na + b) * n]), l, total)
    var made = dfma(w[unsafe_offset=F_GAMMA], total, w[unsafe_offset=a.i4 + t])
    w[unsafe_offset=a.i1 + t] = made
    w[unsafe_offset=a.i2 + t] = dabs(dsub(made, w[unsafe_offset=a.i0 + t]))


@always_inline
def rl_share_r[KIND: Int](u: Int, a: QuadArgs, w: RW):
    """RC_SHARE_R. The gradient in reward u, to i1 + u: the costate at i0, the policy at i3."""
    var na = fw(w, F_A)
    var pair = u // fw(w, F_S) if fw(w, F_EACH) == 1 else u
    var s = pair // na
    var g = dmul(w[unsafe_offset=a.i0 + s], _share[KIND](w, s, pair - s * na, a.i3))
    if fw(w, F_EACH) == 1:
        g = dmul(g, w[unsafe_offset=fw(w, F_P) + u])
    w[unsafe_offset=a.i1 + u] = g


@always_inline
def rl_share_p[KIND: Int](u: Int, a: QuadArgs, w: RW):
    """RC_SHARE_P. The gradient in transition probability u, to i1 + u: the costate at i0, the values at i2, the policy at i3."""
    var n = fw(w, F_S)
    var na = fw(w, F_A)
    var pair = u // n
    var s = pair // na
    var worth = dmul(w[unsafe_offset=F_GAMMA], w[unsafe_offset=a.i2 + u - pair * n])
    if fw(w, F_EACH) == 1:
        worth = dadd(worth, w[unsafe_offset=fw(w, F_R) + u])
    w[unsafe_offset=a.i1 + u] = dmul(dmul(w[unsafe_offset=a.i0 + s], _share[KIND](w, s, pair - s * na, a.i3)), worth)


@always_inline
def rl_share_pi(u: Int, a: QuadArgs, w: RW):
    """RC_SHARE_PI. The gradient in the policy's probability u, to i1 + u: the costate at i0, the values at i2."""
    var na = fw(w, F_A)
    var s = u // na
    w[unsafe_offset=a.i1 + u] = dmul(w[unsafe_offset=a.i0 + s], _action_value(w, s, u - s * na, a.i2))


# ---------------------------------------------------------------- what rewards are worth


@always_inline
def rl_gae[PLAIN: Bool](e: Int, a: QuadArgs, w: RW):
    """RC_GAE. Column e of a trajectory of T steps of N environments, the last step first (each step needs the one after it): the advantages to i4 and
    advantage + value to i5, of the rewards at i0, the values at i1, the ends at i2 and the values behind the last step at i3 (0: none are given).
    PLAIN: the discounted sums of the rewards alone, to i5."""
    var n = fw(w, F_N)
    var steps = fw(w, F_T)
    var gamma = w[unsafe_offset=F_GAMMA]
    var after = w[unsafe_offset=a.i3 + e] if a.i3 != 0 else D64_ZERO
    var behind = D64_ZERO
    for back in range(steps):  # the steps, the last first
        var i = (steps - 1 - back) * n + e
        var alive = rl_alive(w, a.i2, i)
        comptime if PLAIN:
            after = rl_bootstrapped(w[unsafe_offset=a.i0 + i], gamma, alive, after)
            w[unsafe_offset=a.i5 + i] = after
        else:
            var value = w[unsafe_offset=a.i1 + i]
            behind = rl_advantage(w[unsafe_offset=a.i0 + i], value, after, alive, gamma, w[unsafe_offset=F_LAMBDA], behind)
            w[unsafe_offset=a.i4 + i] = behind
            w[unsafe_offset=a.i5 + i] = dadd(behind, value)
            after = value


@always_inline
def rl_gae_back[PLAIN: Bool](e: Int, a: QuadArgs, w: RW):
    """RC_GAE_BACK. Of the gradients in the advantages at i0 and in the returns at i1 (0: none) those in column e of the rewards, to i3, the values, to i4,
    and the values behind the last step, to i5; the ends at i2. The first step first: what reaches a step is what reached the one before, discounted."""
    var n = fw(w, F_N)
    var gamma = w[unsafe_offset=F_GAMMA]
    var far = D64_ZERO     # what the step before passes on by the advantage, and by the value
    var near = D64_ZERO
    for t in range(fw(w, F_T)):  # the steps
        var i = t * n + e
        var of_return = w[unsafe_offset=a.i1 + i] if a.i1 != 0 else D64_ZERO
        var g = dadd(of_return, far)
        comptime if not PLAIN:
            if a.i0 != 0:
                g = dadd(g, w[unsafe_offset=a.i0 + i])
            w[unsafe_offset=a.i4 + i] = dadd(dsub(of_return, g), near)
        w[unsafe_offset=a.i3 + i] = g
        near = dmul(dmul(gamma, rl_alive(w, a.i2, i)), g)
        comptime if PLAIN:
            far = near
        else:
            far = dmul(w[unsafe_offset=F_LAMBDA], near)
    w[unsafe_offset=a.i5 + e] = near


@always_inline
def _chosen(i: Int, a: QuadArgs, w: RW) -> Int:
    """The action row i is valued by: the best of its A values at i1, or, where others are at i3, of those (double Q-learning)."""
    var na = fw(w, F_A)
    return rl_largest(w.unsafe_offset((a.i3 if a.i3 != 0 else a.i1) + i * na), na)


@always_inline
def rl_target(i: Int, a: QuadArgs, w: RW):
    """RC_TARGET. The target of transition i, to i4 + i: its reward at i0, the next state's values at i1, its end at i2 (0: none), the online network's
    values at i3 (0: none)."""
    var q = w[unsafe_offset=a.i1 + i * fw(w, F_A) + _chosen(i, a, w)]
    w[unsafe_offset=a.i4 + i] = rl_bootstrapped(w[unsafe_offset=a.i0 + i], w[unsafe_offset=F_GAMMA], rl_alive(w, a.i2, i), q)


@always_inline
def rl_target_back(i: Int, a: QuadArgs, w: RW):
    """RC_TARGET_BACK. Of the gradient at i5 + i in target i that in the next state's values, to i6 + i A (that in the reward is itself)."""
    var na = fw(w, F_A)
    var to = w.unsafe_offset(a.i6 + i * na)
    for b in range(na):  # the actions
        to[unsafe_offset=b] = D64_ZERO
    to[unsafe_offset=_chosen(i, a, w)] = dmul(dmul(w[unsafe_offset=F_GAMMA], rl_alive(w, a.i2, i)), w[unsafe_offset=a.i5 + i])


@always_inline
def rl_clipped_term(i: Int, a: QuadArgs, w: RW):
    """RC_CLIPPED. Three numbers of sample i, to i3 + 3 i: PPO's clipped term, (r - 1) - log r, whose mean is the approximate divergence, and whether r
    left the interval. The log-probabilities at i0, the old ones at i1, the advantages at i2."""
    var log_prob = w[unsafe_offset=a.i0 + i]
    var old = w[unsafe_offset=a.i1 + i]
    var clip = w[unsafe_offset=F_CLIP]
    var made = rl_clipped(log_prob, old, w[unsafe_offset=a.i2 + i], clip)
    var past = dsub(made[3], D64_ONE)
    var to = w.unsafe_offset(a.i3 + 3 * i)
    to[unsafe_offset=0] = made[0]
    to[unsafe_offset=1] = rl_apart(made[3], log_prob, old)
    to[unsafe_offset=2] = D64_ONE if dgt(dabs(past), clip) else D64_ZERO


@always_inline
def rl_clipped_back(i: Int, a: QuadArgs, w: RW):
    """RC_CLIPPED_BACK. Of the gradient at i3 in the mean of the terms those in sample i's log-probability, to i4 + i, its old one, to i5 + i, and its
    advantage, to i6 + i."""
    var g = ddiv(w[unsafe_offset=a.i3], dfrom_int(fw(w, F_BATCH)))
    var made = rl_clipped(w[unsafe_offset=a.i0 + i], w[unsafe_offset=a.i1 + i], w[unsafe_offset=a.i2 + i], w[unsafe_offset=F_CLIP])
    var moved = dmul(g, made[1])
    w[unsafe_offset=a.i4 + i] = moved
    w[unsafe_offset=a.i5 + i] = dneg(moved)
    w[unsafe_offset=a.i6 + i] = dmul(g, made[2])


@always_inline
def rl_polyak(u: Int, a: QuadArgs, w: RW):
    """RC_POLYAK. Number u of the target at i0 drawn toward that at i1, to i2 + u."""
    w[unsafe_offset=a.i2 + u] = rl_drawn_toward(w[unsafe_offset=F_TAU], w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i1 + u])
