# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE AGENTS LEARN BY: one function a launch (rl/cells.mojo; the driver: rl/agent.mojo). The networks are evaluated, forward and backward, by
usermodel/eval.mojo over plans whose constants are their weights (rl/net.mojo), in turns of one loop, so a kernel holds the evaluator once (rl/env_body.mojo
ONE SITE). The walks that make the transitions: rl/walk_cells.mojo.

A TRANSITION'S ROW holds the observation (no numbers), the action (na: a numbered one's number; of an agent with critics in [-1, 1]), the reward, whether
the episode ended, and then, of an agent that learns from a ring, the next observation (and, of a prioritized one, its priority), or, of one that learns
from its rollout, the value, the action's log-probability, the advantage and the return.

THE LOSSES, each a mean over the batch of B samples:
  DQN       w huber(Q(s, a) - y), y = r + gamma max_b Q'(s', b), Q' the target network; double: b by the network itself        (V. Mnih et al., 2015;
            dueling: Q = V + A - mean A; w 1, or of a prioritized replay the importance weight                H. van Hasselt et al., 2016; Z. Wang et al.,
            n_steps n: y = r_1 + gamma r_2 + ... + gamma^n max_b Q'(s_n, b), fewer where the steps end       2016; T. Schaul et al., 2016; M. Hessel et
                                                                                                                al., 2018)
  A2C       -log pi(a | s) A + vf_coef (V(s) - R)^2 - ent_coef H                                                              (V. Mnih et al., 2016)
            without the baseline A is the return itself and the value is left out: REINFORCE                                   (R. Williams, 1992)
  PPO       the same with the clipped term (rl/value_cells.mojo rl_clipped); with clip_range_vf c the value in its error is   (J. Schulman et al., 2017)
            V_old + the change V - V_old held to [-c, c], V_old the rollout's; past c it does not move
  DDPG, TD3 critics sum_k (Q_k(s, a) - y)^2, y = r + gamma min_k Q'_k(s', pi'(s') + clipped noise); actor -Q_1(s, pi(s))      (T. Lillicrap et al., 2016;
                                                                                                                    S. Fujimoto et al., 2018)
  SAC       critics sum_k (Q_k - y)^2 / 2, y = r + gamma (min_k Q'_k(s', a') - alpha log pi(a' | s')); actor alpha log pi(a | s) - min_k Q_k(s, a);
            log alpha: -log alpha (log pi + target_entropy)                                                                   (T. Haarnoja et al., 2018)

A PRIORITIZED REPLAY draws row i with the probability p_i / sum p, p_i = (|what it was off by| + eps)^alpha. The priorities' sums stand in runs of RL_RUN,
runs of runs and so on, each level one launch over the level below, made anew before a batch: so a sum is a function of the priorities alone and not of
the order they changed in, and the same on every column. A sample walks down the levels. Its loss weighs (least p / p_i)^beta, which is the importance
weight (N P(i))^-beta over the largest one.

A thread a sample, a weight or a run. No allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfma, dfrom_int, dgt, dlt, dmax, dmin, dmul, dneg, dpow, dsqrt, dsub, dto_int, dw,
)
from optimize.quad_words import QuadArgs
from randstreams.stream import rs_integer_at, rs_permutation_at
from rl.env_body import rl_answer, rl_copied, rl_epsilon, rl_evaluated, rl_gathered, rl_normal, rl_stream, rl_swept, rl_uniform
from rl.net import LAYER_WORDS, LY_A, LY_FIRST, LY_IN, LY_OUT, LY_Z
from rl.policy_cells import (
    HALF_LOG_TWO_PI, LOG_HIGH, LOG_LOW, SQUASH_EDGE, drawn, half_span, log_prob, log_total, of_answer, q_row, squashed, surest, to_env, value_place,
)
from rl.value_cells import rl_advantage, rl_alive, rl_apart, rl_bootstrapped, rl_clipped, rl_drawn_toward, rl_largest, rl_value_held
from rl.words import (
    AK_A2C, AK_DQN, AK_PPO, AK_SAC, F_ADV, F_BASE, F_CAP, F_DOUBLE, F_DUEL, F_ENT, F_GAMMA, F_HIGH, F_LALPHA, F_LAMBDA, F_LOGP, F_LOSS, F_LOW, F_M, F_MAXNORM,
    F_N, F_NA, F_ND, F_NO, F_NORMAL, F_OFF, F_OWN_A, F_PALPHA, F_PEPS, F_PI, F_PICK, F_PRIOR, F_Q, F_ROW, F_ROWS, F_SCQ, F_SCR, F_SCW, F_TAU, F_TCLIP,
    F_TENT, F_TOP, F_TPI, F_TQ, F_TREE, F_TSIGMA, F_TWIN, F_VF,
    OP_ADAM, OP_RMSPROP, OP_RMSPROP_TF, RL_RUN, RS_ASKED_ACT, RS_ASKED_GAUSS, RS_CURRENT, RS_PICK,
    RS_SHUFFLE, RS_TARGET, RW, fw, rl_runs,
)

comptime _BETA1 = dw(0.9)
comptime _BETA2 = dw(0.999)
comptime _ADAM_EPS = dw(1e-8)
comptime _RMS_KEEP = dw(0.99)
comptime _NORM_EPS = dw(1e-6)
comptime _SPREAD_EPS = dw(1e-8)
comptime _FINER = dw(5.9604644775390625e-08)   # 2^-24: a uniform's own step


@always_inline
def rl_sample_words(w: RW, b: Int) -> RW:
    """Sample b's own words: a network's evaluation and its adjoints."""
    return w.unsafe_offset(fw(w, F_SCR) + b * fw(w, F_SCW))


# ---------------------------------------------------------------- transitions it is told, and what a rollout is worth


@always_inline
def rl_tell(i: Int, a: QuadArgs, w: RW):
    """RC_TELL. Transition i into row i5 + i (of a ring modulo its size, i6 1): the observation at i0, the action at i1, the reward at i2, the end at i3 (0:
    none), and the next observation at i4. i7 1: the action is laid back from its bounds to [-1, 1]. Of a prioritized ring the priority is the largest
    one given so far."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var slot = (a.i5 + i) % fw(w, F_CAP) if a.i6 == 1 else a.i5 + i
    var row = w.unsafe_offset(fw(w, F_ROWS) + slot * fw(w, F_ROW))
    rl_copied(w.unsafe_offset(a.i0 + i * no), no, row)
    for j in range(na):  # the action's numbers
        var x = w[unsafe_offset=a.i1 + i * na + j]
        if a.i7 == 1:
            var low = w.unsafe_offset(fw(w, F_LOW))
            x = dsub(ddiv(dsub(x, low[unsafe_offset=j]), half_span(low, w.unsafe_offset(fw(w, F_HIGH)), j)), D64_ONE)
        row[unsafe_offset=no + j] = x
    row[unsafe_offset=no + na] = w[unsafe_offset=a.i2 + i]
    row[unsafe_offset=no + na + 1] = dsub(D64_ONE, rl_alive(w, a.i3, i))
    if a.i4 != 0:
        rl_copied(w.unsafe_offset(a.i4 + i * no), no, row.unsafe_offset(no + na + 2))
    if fw(w, F_PRIOR) == 1:
        row[unsafe_offset=fw(w, F_ROW) - 1] = w[unsafe_offset=fw(w, F_TOP)]


@always_inline
def rl_tell_back(i: Int, a: QuadArgs, w: RW):
    """RC_TELL_BACK. Of the gradient in a ring's record those in transition i, whose row is number i5 + i: in its observation, to i0, its action, to i1
    (i7 1: as the environment took it), its reward, to i2, its next observation, to i4, and, of a prioritized ring, in its priority, to i3."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var row = w.unsafe_offset(fw(w, F_ROWS) + (a.i5 + i) % fw(w, F_CAP) * fw(w, F_ROW))
    rl_copied(row, no, w.unsafe_offset(a.i0 + i * no))
    for j in range(na):  # the action's numbers
        var g = row[unsafe_offset=no + j]
        if a.i7 == 1:
            g = ddiv(g, half_span(w.unsafe_offset(fw(w, F_LOW)), w.unsafe_offset(fw(w, F_HIGH)), j))
        w[unsafe_offset=a.i1 + i * na + j] = g
    w[unsafe_offset=a.i2 + i] = row[unsafe_offset=no + na]
    rl_copied(row.unsafe_offset(no + na + 2), no, w.unsafe_offset(a.i4 + i * no))
    w[unsafe_offset=a.i3 + i] = row[unsafe_offset=fw(w, F_ROW) - 1] if fw(w, F_PRIOR) == 1 else D64_ZERO


@always_inline
def rl_rows_kept(r: Int, a: QuadArgs, w: RW):
    """RC_ROWS_KEPT. Row r of a ring that was told i1 transitions behind i0: where one of them took its place nothing of it counts."""
    var cap = fw(w, F_CAP)
    if (r - a.i0 % cap + cap) % cap >= a.i1:
        return
    var wide = fw(w, F_ROW)
    var row = w.unsafe_offset(fw(w, F_ROWS) + r * wide)
    for j in range(wide):  # a row's numbers
        row[unsafe_offset=j] = D64_ZERO


@always_inline
def rl_appraise(u: Int, a: QuadArgs, w: RW, own: RW):
    """RC_APPRAISE. The value and the log-probability of row u of a rollout it is told, or, for u from i0 on, the value of observation u - i0 of those at i1,
    which follow the last step, to i2 + u - i0."""
    var no = fw(w, F_NO)
    var behind = u >= a.i0
    var row = w.unsafe_offset(a.i1 + (u - a.i0) * no if behind else fw(w, F_ROWS) + u * fw(w, F_ROW))
    rl_copied(row, no, own)
    var y = rl_evaluated(w, fw(w, F_PI), own)
    var value = y[unsafe_offset=value_place(w)]
    if behind:
        w[unsafe_offset=a.i2 + u - a.i0] = value
        return
    var tail = row.unsafe_offset(no + fw(w, F_NA))
    tail[unsafe_offset=2] = value
    tail[unsafe_offset=3] = log_prob(w, y, row.unsafe_offset(no))


@always_inline
def rl_roll_gae(e: Int, a: QuadArgs, w: RW):
    """RC_ROLL_GAE. The advantages and the returns of environment e's i0 rows, the last first; its value behind them at i1 + e. Without the baseline
    (F_BASE 0) every value counts as 0, so that both are the discounted rewards of the rollout."""
    var n = fw(w, F_N)
    var base = fw(w, F_BASE) == 1
    var after = w[unsafe_offset=a.i1 + e] if base else D64_ZERO
    var behind = D64_ZERO
    for back in range(a.i0):  # the steps, the last first
        var tail = w.unsafe_offset(fw(w, F_ROWS) + ((a.i0 - 1 - back) * n + e) * fw(w, F_ROW) + fw(w, F_NO) + fw(w, F_NA))
        var alive = D64_ZERO if dgt(tail[unsafe_offset=1], D64_ZERO) else D64_ONE
        var value = tail[unsafe_offset=2] if base else D64_ZERO
        behind = rl_advantage(tail[unsafe_offset=0], value, after, alive, w[unsafe_offset=F_GAMMA], w[unsafe_offset=F_LAMBDA], behind)
        tail[unsafe_offset=4] = behind
        tail[unsafe_offset=5] = dadd(behind, value)
        after = value


# ---------------------------------------------------------------- a batch


@always_inline
def rl_rolled_slot(w: RW, b: Int, a: QuadArgs) -> Int:
    """The row of sample b of a batch of a rollout of i3 rows: number i0 + b of pass i2's order, the pass's own permutation (i2 below 0: the rows as they
    stand)."""
    var at = a.i0 + b
    if a.i2 >= 0:
        at = Int(rs_permutation_at(rl_stream(w, RS_SHUFFLE, a.i2), UInt64(a.i3), UInt64(at)))
    return at


@always_inline
def rl_rolled(w: RW, b: Int, a: QuadArgs) -> RW:
    return w.unsafe_offset(fw(w, F_ROWS) + rl_rolled_slot(w, b, a) * fw(w, F_ROW))


@always_inline
def _picked_slot(w: RW, b: Int, a: QuadArgs) -> Int:
    """The row sample b of update i0's batch takes of a ring that holds i3 rows: any of them, each as likely."""
    return Int(rs_integer_at(rl_stream(w, RS_PICK, a.i0), UInt64(b), Int64(0), UInt64(a.i3)))


@always_inline
def _picked(w: RW, b: Int, a: QuadArgs) -> RW:
    return w.unsafe_offset(fw(w, F_ROWS) + _picked_slot(w, b, a) * fw(w, F_ROW))


@always_inline
def _ahead(w: RW, slot: Int, k: Int) -> Int:
    """The word at which the row stands that its environment told k steps after row `slot`: the environments' steps lie side by side."""
    return fw(w, F_ROWS) + (slot + k * fw(w, F_N)) % fw(w, F_CAP) * fw(w, F_ROW)


@always_inline
def _in_a_row(w: RW, slot: Int, told: Int) -> Int:
    """How many rewards the target of row `slot` sums, of a ring that was told `told` transitions: at most n_steps, none past an end or past the last
    step told. Steps follow each other where the next row begins with what the one before saw last; where an episode was cut by its time, or a walk was
    left for another, they do not, and the sum ends there."""
    var most = fw(w, F_M)
    if most == 1:
        return 1
    var no = fw(w, F_NO)
    var left = (told - 1 - slot) % fw(w, F_CAP) // fw(w, F_N)   # the steps its environment told after it
    var made = 1
    while made < most and made <= left:  # small-loop(a target's rewards)
        var before = w.unsafe_offset(_ahead(w, slot, made - 1) + no + 2)   # its end, then what it saw last
        var after = w.unsafe_offset(_ahead(w, slot, made))
        var follows = not dgt(before[unsafe_offset=0], D64_ZERO)
        for j in range(no):  # small-loop(an observation's numbers)
            follows = follows and before[unsafe_offset=1 + j] == after[unsafe_offset=j]
        if not follows:
            break
        made += 1
    return made


@always_inline
def _node(w: RW, level: Int, k: Int) -> Int:
    """The word a priority (level 0) or a run's sum (the levels above) stands in."""
    if level == 0:
        return fw(w, F_ROWS) + (k + 1) * fw(w, F_ROW) - 1
    return fw(w, F_TREE + level - 1) + 2 * k


@always_inline
def rl_tree(r: Int, a: QuadArgs, w: RW):
    """RC_TREE. Run r of level i0 + 1: the sum and the least of its numbers of level i0, which holds i1 of them."""
    var first = _node(w, a.i0, r * RL_RUN)
    var total = D64_ZERO
    var least = w[unsafe_offset=first + (0 if a.i0 == 0 else 1)]
    for k in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i1)):  # the run
        var at = _node(w, a.i0, k)
        total = dadd(total, w[unsafe_offset=at])
        least = dmin(least, w[unsafe_offset=at + (0 if a.i0 == 0 else 1)])
    var to = _node(w, a.i0 + 1, r)
    w[unsafe_offset=to] = total
    w[unsafe_offset=to + 1] = least


@always_inline
def _prioritized(w: RW, b: Int, a: QuadArgs, mut weight: D64) -> Int:
    """The row sample b of update i0's batch takes of a prioritized ring of i3 rows, whose runs' levels are made, and its loss' weight, by the exponent i4
    (a float64 word). Two uniforms make the place: one alone has 2^24 values."""
    var counts = 1
    var levels = 0
    var left = a.i3
    while True:  # small-loop(the levels: at most 4)
        left = rl_runs(left)
        levels += 1
        if left <= counts:
            break
    var top = _node(w, levels, 0)
    var u = dfma(rl_uniform(w, RS_PICK, a.i0, 2 * b + 1), _FINER, rl_uniform(w, RS_PICK, a.i0, 2 * b))
    var mass = dmul(u, w[unsafe_offset=top])
    var node = 0
    for down in range(levels):  # small-loop(the levels, the highest first)
        var level = levels - 1 - down
        var count = a.i3
        for _ in range(level):  # small-loop(the levels below)
            count = rl_runs(count)
        var first = node * RL_RUN
        var last = min(first + RL_RUN, count)
        node = first
        for k in range(first, last):  # the run
            var p = w[unsafe_offset=_node(w, level, k)]
            if dgt(p, D64_ZERO):  # (what rounding leaves behind the last one falls to it)
                node = k
            if dlt(mass, p):
                break
            mass = dsub(mass, p)
    weight = dpow(ddiv(w[unsafe_offset=top + 1], w[unsafe_offset=_node(w, 0, node)]), UInt64(a.i4))
    return node


@always_inline
def rl_prior(b: Int, a: QuadArgs, w: RW):
    """RC_PRIOR. The new priority of sample b of i0, in the place of how far it was off, and to its row, which the first of the samples that took it
    writes."""
    var p = dpow(dadd(w[unsafe_offset=fw(w, F_OFF) + b], w[unsafe_offset=F_PEPS]), w[unsafe_offset=F_PALPHA])
    w[unsafe_offset=fw(w, F_OFF) + b] = p
    var row = w[unsafe_offset=fw(w, F_PICK) + b]
    for c in range(b):  # the samples before it
        if w[unsafe_offset=fw(w, F_PICK) + c] == row:
            return
    w[unsafe_offset=_node(w, 0, Int(row))] = p


@always_inline
def rl_top(a: QuadArgs, w: RW):
    """RC_TOP. The largest priority given so far, over those of the i0 samples."""
    var most = w[unsafe_offset=fw(w, F_TOP)]
    for b in range(a.i0):  # the samples
        most = dmax(most, w[unsafe_offset=fw(w, F_OFF) + b])
    w[unsafe_offset=fw(w, F_TOP)] = most


@always_inline
def rl_moments(r: Int, a: QuadArgs, w: RW):
    """RC_MOMENTS. Over run r of the batch's i1 samples the sum of the advantages, to i4 + r, and of their squares, to i4 + i5 + r, of i5 runs."""
    var at = fw(w, F_NO) + fw(w, F_NA) + 4
    var total = D64_ZERO
    var squares = D64_ZERO
    for b in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i1)):  # the run
        var x = rl_rolled(w, b, a)[unsafe_offset=at]
        total = dadd(total, x)
        squares = dfma(x, x, squares)
    w[unsafe_offset=a.i4 + r] = total
    w[unsafe_offset=a.i4 + a.i5 + r] = squares


@always_inline
def rl_spread(a: QuadArgs, w: RW):
    """RC_SPREAD. The advantages' mean and 1 / (their deviation + 10^-8), to F_ADV, of the sums of i5 runs at i4; i1 samples, at least 2."""
    var total = D64_ZERO
    var squares = D64_ZERO
    for r in range(a.i5):  # the runs
        total = dadd(total, w[unsafe_offset=a.i4 + r])
        squares = dadd(squares, w[unsafe_offset=a.i4 + a.i5 + r])
    var mean = ddiv(total, dfrom_int(a.i1))
    var variance = ddiv(dmax(dsub(squares, dmul(mean, total)), D64_ZERO), dfrom_int(a.i1 - 1))
    w[unsafe_offset=fw(w, F_ADV)] = mean
    w[unsafe_offset=fw(w, F_ADV) + 1] = ddiv(D64_ONE, dadd(dsqrt(variance), _SPREAD_EPS))


@always_inline
def _rollout_sample[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """A2C's and PPO's loss of sample b and the gradients back through the network (`rl_rollout_seeds`)."""
    var row = rl_rolled(w, b, a)
    var scr = rl_sample_words(w, b)
    rl_copied(row, fw(w, F_NO), scr)
    var y = rl_evaluated(w, fw(w, F_PI), scr)
    var seeds = own.unsafe_offset(fw(w, F_OWN_A))
    var count = rl_rollout_seeds[KIND](b, a, w, row, y, seeds)
    _ = rl_swept(w, fw(w, F_PI), scr, seeds, count)


@always_inline
def rl_weighed(w: RW, a: QuadArgs, advantage: D64) -> D64:
    """What an advantage counts as in its batch of i1 samples: itself, or brought to the mean 0 and the deviation 1."""
    if fw(w, F_NORMAL) == 1 and a.i1 > 1:
        return dmul(dsub(advantage, w[unsafe_offset=fw(w, F_ADV)]), w[unsafe_offset=fw(w, F_ADV) + 1])
    return advantage


@always_inline
def rl_rollout_seeds[KIND: Int](b: Int, a: QuadArgs, w: RW, row: RW, y: RW, seeds: RW) -> Int:
    """The loss of sample b, whose row of the rollout is given and whose network answered y, to F_LOSS + b, and its gradient in y to `seeds`; how many
    numbers that is. i6 and i7: PPO's clip range and the value's (0: none), float64 words. Where F_LOGP is a place the sample's share of the approximate
    divergence, (r - 1) - log r, goes there."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var nd = fw(w, F_ND)
    var over = dfrom_int(a.i1)
    var action = row.unsafe_offset(no)
    var tail = row.unsafe_offset(no + na)
    var np = value_place(w)
    var advantage = rl_weighed(w, a, tail[unsafe_offset=4])
    var now = log_prob(w, y, action)
    var loss: D64
    var slope: D64
    comptime if KIND == AK_PPO:
        var made = rl_clipped(now, tail[unsafe_offset=3], advantage, UInt64(a.i6))
        loss = made[0]
        slope = made[1]
        var apart = fw(w, F_LOGP)
        if apart != 0:
            w[unsafe_offset=apart + b] = rl_apart(made[3], now, tail[unsafe_offset=3])
    else:
        slope = dneg(advantage)
        loss = dmul(slope, now)
    var ent = w[unsafe_offset=F_ENT]
    var entropy = D64_ZERO
    if nd > 0:
        var whole = log_total(y, nd)
        for c in range(nd):  # the actions
            var l = dsub(y[unsafe_offset=c], whole)
            entropy = dsub(entropy, dmul(dexp(l), l))
        var taken = dto_int(action[unsafe_offset=0])
        for c in range(nd):
            var l = dsub(y[unsafe_offset=c], whole)
            var p = dexp(l)
            var g = dmul(slope, dsub(D64_ONE if c == taken else D64_ZERO, p))
            seeds[unsafe_offset=c] = ddiv(dfma(dmul(ent, p), dadd(l, entropy), g), over)
    else:
        for j in range(na):  # the action's numbers
            var spread = y[unsafe_offset=na + 1 + j]
            var width = dexp(spread)
            var z = ddiv(dsub(action[unsafe_offset=j], y[unsafe_offset=j]), width)
            entropy = dadd(entropy, dadd(spread, dadd(D64_HALF, HALF_LOG_TWO_PI)))
            seeds[unsafe_offset=j] = ddiv(ddiv(dmul(slope, z), width), over)
            seeds[unsafe_offset=na + 1 + j] = ddiv(dsub(dmul(slope, dsub(dmul(z, z), D64_ONE)), ent), over)
    # (without the baseline the value is not learned)
    var value = y[unsafe_offset=np]
    var moves = True
    comptime if KIND == AK_PPO:
        if a.i7 != 0:
            var held = rl_value_held(value, tail[unsafe_offset=2], UInt64(a.i7))
            moves = held == value
            value = held
    var off = dsub(value, tail[unsafe_offset=5]) if fw(w, F_BASE) == 1 else D64_ZERO
    var vf = w[unsafe_offset=F_VF]
    seeds[unsafe_offset=np] = ddiv(dmul(dmul(D64_TWO, vf), off), over) if moves else D64_ZERO
    w[unsafe_offset=fw(w, F_LOSS) + b] = dsub(dfma(dmul(vf, off), off, loss), dmul(ent, entropy))
    return np + 1 + (0 if nd > 0 else na)


@always_inline
def _dqn_sample(b: Int, a: QuadArgs, w: RW, own: RW):
    """DQN's loss of sample b and the gradients back through the network: the target network in the observation behind the target's rewards, where double the
    network there, and the network in the observation, whose evaluation stays in the sample's words. i2: the transitions the ring was told."""
    var no = fw(w, F_NO)
    var nd = fw(w, F_ND)
    var weight = D64_ONE
    var prior = fw(w, F_PRIOR) == 1
    var slot: Int
    if prior:
        slot = _prioritized(w, b, a, weight)
        w[unsafe_offset=fw(w, F_PICK) + b] = UInt64(slot)
    else:
        slot = _picked_slot(w, b, a)
    var steps = _in_a_row(w, slot, a.i2)
    var row = w.unsafe_offset(_ahead(w, slot, 0))
    var behind = w.unsafe_offset(_ahead(w, slot, steps - 1) + no + 3)
    var values = own.unsafe_offset(fw(w, F_OWN_A))
    var others = values.unsafe_offset(nd + 1)
    var scr = rl_sample_words(w, b)
    var best = 0
    var worth = D64_ZERO
    for part in range(3):  # small-loop(the evaluations: one site of the evaluator)
        if part == 1 and fw(w, F_DOUBLE) == 0:
            continue
        if part == 2:
            rl_copied(row, no, scr)
        else:
            rl_copied(behind, no, scr)
        var y = rl_evaluated(w, fw(w, F_TPI) if part == 0 else fw(w, F_PI), scr)
        if part == 1:
            q_row(w, y, others)
            best = rl_largest(others, nd)
            worth = values[unsafe_offset=best]
            continue
        q_row(w, y, values)
        if part == 0:
            best = rl_largest(values, nd)
            worth = values[unsafe_offset=best]
    var target = worth
    for back in range(steps):  # small-loop(the target's rewards, the last first)
        var tail = w.unsafe_offset(_ahead(w, slot, steps - 1 - back) + no + 1)
        var alive = D64_ZERO if dgt(tail[unsafe_offset=1], D64_ZERO) else D64_ONE
        target = rl_bootstrapped(tail[unsafe_offset=0], w[unsafe_offset=F_GAMMA], alive, target)
    var taken = dto_int(row[unsafe_offset=no])
    var off = dsub(values[unsafe_offset=taken], target)
    var size = dabs(off)
    if prior:
        w[unsafe_offset=fw(w, F_OFF) + b] = size
    var near = not dgt(size, D64_ONE)
    w[unsafe_offset=fw(w, F_LOSS) + b] = dmul(weight, dmul(D64_HALF, dmul(off, off)) if near else dsub(size, D64_HALF))
    var g = ddiv(dmul(weight, dmax(dmin(off, D64_ONE), dneg(D64_ONE))), dfrom_int(a.i1))
    var dueling = fw(w, F_DUEL)
    for c in range(nd):  # the actions
        var own_part = D64_ONE if c == taken else D64_ZERO
        if dueling == 1:
            own_part = dsub(own_part, ddiv(D64_ONE, dfrom_int(nd)))
        values[unsafe_offset=dueling + c] = dmul(g, own_part)
    if dueling == 1:
        values[unsafe_offset=0] = g
    _ = rl_swept(w, fw(w, F_PI), scr, values, nd + dueling)


@always_inline
def _critic_sample[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """The critics' loss of sample b and the gradients back through them: the action taken next, what the target critics give it, and the critics in the
    row's own, whose evaluation stays in the sample's words."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var twin = fw(w, F_TWIN)
    var row = _picked(w, b, a)
    var tail = row.unsafe_offset(no + na)
    var after = own.unsafe_offset(fw(w, F_OWN_A))
    var scr = rl_sample_words(w, b)
    var paid = D64_ZERO
    var least = D64_ZERO
    for part in range(3):  # small-loop(the evaluations: one site of the evaluator)
        var at: Int
        if part == 2:
            at = fw(w, F_Q)
            rl_copied(row, no + na, scr)
        else:
            rl_copied(tail.unsafe_offset(2), no, scr)
            if part == 1:
                at = fw(w, F_TQ)
                rl_copied(after, na, scr.unsafe_offset(no))
            else:
                at = fw(w, F_PI) if KIND == AK_SAC else fw(w, F_TPI)
        var y = rl_evaluated(w, at, scr)
        if part == 0:
            comptime if KIND == AK_SAC:
                paid = dmul(dexp(w[unsafe_offset=fw(w, F_LALPHA)]), squashed(w, y, RS_TARGET, a.i0, b, after))
            else:
                var bound = w[unsafe_offset=F_TCLIP]
                for j in range(na):  # the action's numbers
                    var noise = dmul(w[unsafe_offset=F_TSIGMA], rl_normal(w, RS_TARGET, a.i0, b * na + j))
                    var moved = dadd(y[unsafe_offset=j], dmax(dmin(noise, bound), dneg(bound)))
                    after[unsafe_offset=j] = dmax(dmin(moved, D64_ONE), dneg(D64_ONE))
        elif part == 1:
            least = y[unsafe_offset=0]
            for k in range(1, twin):  # small-loop(the critics)
                least = dmin(least, y[unsafe_offset=k])
    var alive = D64_ZERO if dgt(tail[unsafe_offset=1], D64_ZERO) else D64_ONE
    var target = rl_bootstrapped(tail[unsafe_offset=0], w[unsafe_offset=F_GAMMA], alive, dsub(least, paid))
    var y = rl_answer(w.unsafe_offset(fw(w, F_Q)), scr)
    var half = D64_HALF if KIND == AK_SAC else D64_ONE
    var loss = D64_ZERO
    for k in range(twin):  # small-loop(the critics)
        var off = dsub(y[unsafe_offset=k], target)
        loss = dfma(dmul(half, off), off, loss)
        after[unsafe_offset=k] = ddiv(dmul(dmul(D64_TWO, half), off), dfrom_int(a.i1))
    w[unsafe_offset=fw(w, F_LOSS) + b] = loss
    _ = rl_swept(w, fw(w, F_Q), scr, after, twin)


@always_inline
def rl_sample[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """RC_SAMPLE. Sample b of a batch of i1 (`rl_rolled`, `_picked`, `_prioritized`): its loss, and the adjoints of its evaluation left in its words."""
    comptime if KIND == AK_DQN:
        _dqn_sample(b, a, w, own)
    elif KIND == AK_A2C or KIND == AK_PPO:
        _rollout_sample[KIND](b, a, w, own)
    else:
        _critic_sample[KIND](b, a, w, own)


@always_inline
def rl_actor[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ACTOR. The gradient of the actor's loss of sample b of update i0's batch: the actor, the critics in the action it takes now and back to the action,
    and back through the actor, whose evaluation and adjoints stay in the sample's words; the critics' are in the sample's second ones. SAC's
    log-probability to F_LOGP + b. (The loss an agent reports stays the critics'.)"""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var over = dfrom_int(a.i1)
    var row = _picked(w, b, a)
    var taken = own.unsafe_offset(fw(w, F_OWN_A))
    var seeds = taken.unsafe_offset(na)
    var acts = rl_sample_words(w, b)
    for part in range(3):  # small-loop(the actor, the critics and back, the actor back: one site of each sweep)
        var at = fw(w, F_Q) if part == 1 else fw(w, F_PI)
        var scr = w.unsafe_offset((fw(w, F_SCQ) if part == 1 else fw(w, F_SCR)) + b * fw(w, F_SCW))
        var count = 0
        if part < 2:
            rl_copied(row, no, scr)
            if part == 1:
                rl_copied(taken, na, scr.unsafe_offset(no))
            var y = rl_evaluated(w, at, scr)
            if part == 0:
                comptime if KIND == AK_SAC:
                    w[unsafe_offset=fw(w, F_LOGP) + b] = squashed(w, y, RS_CURRENT, a.i0, b, taken)
                else:
                    rl_copied(y, na, taken)
                continue
            count = fw(w, F_TWIN)
            var which = 0
            comptime if KIND == AK_SAC:
                for k in range(1, count):  # small-loop(the critics)
                    if dlt(y[unsafe_offset=k], y[unsafe_offset=which]):
                        which = k
            for k in range(count):  # small-loop(the critics)
                seeds[unsafe_offset=k] = ddiv(dneg(D64_ONE), over) if k == which else D64_ZERO
        else:
            count = 2 * na if KIND == AK_SAC else na
        var adj = rl_swept(w, at, scr, seeds, count)
        if part == 2:
            return
        var of_action = adj.unsafe_offset(no)
        comptime if KIND == AK_SAC:
            var y = rl_answer(w.unsafe_offset(fw(w, F_PI)), acts)
            var price = ddiv(dexp(w[unsafe_offset=fw(w, F_LALPHA)]), over)
            for j in range(na):  # the action's numbers
                var act = taken[unsafe_offset=j]
                var rest = dsub(D64_ONE, dmul(act, act))
                # -log(1 - a^2 + edge) falls by -2 a over its argument
                var of_a = dfma(price, ddiv(dmul(D64_TWO, act), dadd(rest, SQUASH_EDGE)), of_action[unsafe_offset=j])
                var of_u = dmul(of_a, rest)
                var raw = y[unsafe_offset=na + j]
                var spread = dmax(dmin(raw, LOG_HIGH), LOG_LOW)
                var z = rl_normal(w, RS_CURRENT, a.i0, b * na + j)
                var of_l = dsub(dmul(dmul(of_u, dexp(spread)), z), price)
                # (a deviation at its bound does not move)
                var free = not dgt(raw, LOG_HIGH) and not dlt(raw, LOG_LOW)
                seeds[unsafe_offset=j] = of_u
                seeds[unsafe_offset=na + j] = of_l if free else D64_ZERO
        else:
            rl_copied(of_action, na, seeds)


# ---------------------------------------------------------------- an action asked


@always_inline
def rl_predict[KIND: Int](i: Int, a: QuadArgs, w: RW, own: RW):
    """RC_PREDICT. The action for observation i of those at i0, as the environment takes it, to i1 + i na: the surest one (i2 1), or draw i3 + i."""
    var no = fw(w, F_NO)
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    rl_copied(w.unsafe_offset(a.i0 + i * no), no, own)
    var y = rl_evaluated(w, fw(w, F_PI), own)
    if a.i2 == 1:
        surest[KIND](w, y, chosen)
    else:
        drawn[KIND](w, y, RS_ASKED_ACT, RS_ASKED_GAUSS, 0, a.i3 + i, rl_epsilon(w, 0), chosen)
    to_env[KIND](w, chosen, w.unsafe_offset(a.i1 + i * fw(w, F_NA)))


@always_inline
def rl_predict_back[KIND: Int](i: Int, a: QuadArgs, w: RW, own: RW):
    """RC_PREDICT_BACK. Of the gradient at i1 in the surest action for observation i at i0 that in the observation, to i2 + i no."""
    var no = fw(w, F_NO)
    var at = fw(w, F_PI)
    var seeds = own.unsafe_offset(fw(w, F_OWN_A))
    rl_copied(w.unsafe_offset(a.i0 + i * no), no, own)
    var y = rl_evaluated(w, at, own)
    var count = of_answer[KIND](w, y, w.unsafe_offset(a.i1 + i * fw(w, F_NA)), seeds)
    rl_gathered(w, at, rl_swept(w, at, own, seeds, count), w.unsafe_offset(a.i2 + i * no))


# ---------------------------------------------------------------- the weights


@always_inline
def rl_weight_spot(p: Int, table: Int, layers: Int, w: RW) -> Tuple[Int, Int]:
    """Of weight p of a network of `layers` layers whose table stands at `table` (rl/net.mojo) the slot of the value it multiplies (-1: a bias) and the
    slot of the layer's output it is part of."""
    var k = 0
    while k < layers - 1 and p >= fw(w, table + (k + 1) * LAYER_WORDS + LY_FIRST):  # small-loop(the layers)
        k += 1
    var layer = w.unsafe_offset(table + k * LAYER_WORDS)
    var q = p - fw(layer, LY_FIRST)
    var wide = fw(layer, LY_OUT)
    var i = q // wide
    return (fw(layer, LY_A) + i if i < fw(layer, LY_IN) else -1, fw(layer, LY_Z) + q - i * wide)


@always_inline
def _gradient(p: Int, table: Int, layers: Int, samples: Int, slots: Int, w: RW) -> D64:
    """The gradient in weight p of a network (`rl_weight_spot`): over the samples the sum of the adjoint of its output, which stands `slots` words behind
    the value, times its input."""
    var spot = rl_weight_spot(p, table, layers, w)
    var begun = fw(w, F_SCR)
    var stride = fw(w, F_SCW)
    var z = begun + slots + spot[1]
    var total = D64_ZERO
    if spot[0] >= 0:
        var x = begun + spot[0]
        for b in range(samples):  # the samples
            total = dfma(w[unsafe_offset=z + stride * b], w[unsafe_offset=x + stride * b], total)
    else:
        for b in range(samples):  # the samples
            total = dadd(total, w[unsafe_offset=z + stride * b])
    return total


@always_inline
def rl_weights(p: Int, a: QuadArgs, w: RW):
    """RC_WEIGHTS. The gradient in weight p (`_gradient` of i0 to i3) to i4 + p."""
    w[unsafe_offset=a.i4 + p] = _gradient(p, a.i0, a.i1, a.i2, a.i3, w)


@always_inline
def rl_squares(r: Int, a: QuadArgs, w: RW):
    """RC_SQUARES. The sum of the squares of run r of the i1 numbers at i0, to i2 + r."""
    var total = D64_ZERO
    for p in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i1)):  # the run
        var g = w[unsafe_offset=a.i0 + p]
        total = dfma(g, g, total)
    w[unsafe_offset=a.i2 + r] = total


@always_inline
def rl_held(a: QuadArgs, w: RW):
    """RC_HELD. What the gradients are multiplied by so that their norm, of the squares' sums of i1 runs at i0, does not pass F_MAXNORM, to i2."""
    var total = D64_ZERO
    for r in range(a.i1):  # the runs
        total = dadd(total, w[unsafe_offset=a.i0 + r])
    w[unsafe_offset=a.i2] = dmin(ddiv(w[unsafe_offset=F_MAXNORM], dadd(dsqrt(total), _NORM_EPS)), D64_ONE)


def rl_rates(opt: Int, lr: D64, t: Int, rms_eps: Float64) -> Tuple[Int, Int]:
    """Of the optimizer's step t (from 1) the rate, and what Adam's root of the second moment is over, or RMSprop's small number, as float64 words in whole
    numbers, which a launch takes by value. Host, once an update, by the words' own functions, so every column has the same two."""
    if opt != OP_ADAM:
        return (Int(lr), Int(dw(rms_eps)))
    var n = dfrom_int(t)
    return (Int(ddiv(lr, dsub(D64_ONE, dpow(_BETA1, n)))), Int(dsqrt(dsub(D64_ONE, dpow(_BETA2, n)))))


@always_inline
def _stepped[OPT: Int](w: RW, at: Int, g: D64, m: Int, v: Int, rate: D64, root: D64):
    """One optimizer step of the number at `at` by its gradient, its moments at m and v: Adam (D. Kingma and J. Ba, 2015), RMSprop with the small number
    `root` added to the root (PyTorch's) or under it (TensorFlow's), or the gradient itself."""
    comptime if OPT == OP_ADAM:
        var first = dfma(_BETA1, w[unsafe_offset=m], dmul(dsub(D64_ONE, _BETA1), g))
        var second = dfma(_BETA2, w[unsafe_offset=v], dmul(dsub(D64_ONE, _BETA2), dmul(g, g)))
        w[unsafe_offset=m] = first
        w[unsafe_offset=v] = second
        w[unsafe_offset=at] = dsub(w[unsafe_offset=at], ddiv(dmul(rate, first), dadd(ddiv(dsqrt(second), root), _ADAM_EPS)))
    elif OPT == OP_RMSPROP or OPT == OP_RMSPROP_TF:
        var square = dfma(_RMS_KEEP, w[unsafe_offset=v], dmul(dsub(D64_ONE, _RMS_KEEP), dmul(g, g)))
        w[unsafe_offset=v] = square
        var over: D64
        comptime if OPT == OP_RMSPROP:
            over = dadd(dsqrt(square), root)
        else:
            over = dsqrt(dadd(square, root))
        w[unsafe_offset=at] = dsub(w[unsafe_offset=at], ddiv(dmul(rate, g), over))
    else:
        w[unsafe_offset=at] = dsub(w[unsafe_offset=at], dmul(rate, g))


@always_inline
def rl_descend[OPT: Int](p: Int, a: QuadArgs, w: RW):
    """RC_DESCEND. Weight p of those at i4 by its gradient (`_gradient` of i0 to i3), its moments at i5, those of the squares i6 numbers behind: the step
    whose rate and root are the words i7 and i8. Nothing bounds the gradients' norm, so the gradient and the step are one launch."""
    _stepped[OPT](w, a.i4 + p, _gradient(p, a.i0, a.i1, a.i2, a.i3, w), a.i5 + p, a.i5 + a.i6 + p, UInt64(a.i7), UInt64(a.i8))


@always_inline
def rl_step[OPT: Int](p: Int, a: QuadArgs, w: RW):
    """RC_STEP. The same of a bounded norm: the gradients stand at i3, what they are multiplied by at i2."""
    _stepped[OPT](w, a.i4 + p, dmul(w[unsafe_offset=a.i2], w[unsafe_offset=a.i3 + p]), a.i5 + p, a.i5 + a.i6 + p, UInt64(a.i7), UInt64(a.i8))


@always_inline
def rl_alpha[OPT: Int](a: QuadArgs, w: RW):
    """RC_ALPHA. SAC's entropy coefficient by the log-probabilities of the i0 samples: a step of its logarithm, whose moments stand behind it, of the rate
    and the root i7 and i8."""
    var total = D64_ZERO
    for b in range(a.i0):  # the samples
        total = dadd(total, w[unsafe_offset=fw(w, F_LOGP) + b])
    var g = dneg(dadd(ddiv(total, dfrom_int(a.i0)), w[unsafe_offset=F_TENT]))
    var at = fw(w, F_LALPHA)
    _stepped[OPT](w, at, g, at + 1, at + 2, UInt64(a.i7), UInt64(a.i8))


@always_inline
def rl_follow(u: Int, a: QuadArgs, w: RW):
    """RC_FOLLOW. The soft update of two target networks in one launch: number u of the first i2, at i0 toward i1, or of the others, at i3 toward i4."""
    var second = u >= a.i2
    var at = a.i3 + u - a.i2 if second else a.i0 + u
    var source = a.i4 + u - a.i2 if second else a.i1 + u
    w[unsafe_offset=at] = rl_drawn_toward(w[unsafe_offset=F_TAU], w[unsafe_offset=at], w[unsafe_offset=source])
