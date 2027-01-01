# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE AGENTS LEARN BY: one function a launch (rl/cells.mojo; the driver: rl/agent.mojo). The networks are evaluated, forward and backward, by
usermodel/eval.mojo over plans whose constants are their weights (rl/net.mojo).

A TRANSITION'S ROW holds the observation (no numbers), the action (na: a numbered one's number; of an agent with critics in [-1, 1]), the reward, whether
the episode ended, and then, of an agent that learns from a ring, the next observation, or, of one that learns from its rollout, the value, the action's
log-probability, the advantage and the return.

THE LOSSES, each a mean over the batch of B samples:
  DQN       huber(Q(s, a) - y), y = r + gamma max_b Q'(s', b), Q' the target network; double: b by the network itself          (V. Mnih et al., 2015;
            dueling: Q = V + A - mean A                                            H. van Hasselt et al., 2016; Z. Wang et al., 2016)
  A2C       -log pi(a | s) A + vf_coef (V(s) - R)^2 - ent_coef H                                                              (V. Mnih et al., 2016)
  PPO       the same with the clipped term (rl/value_cells.mojo rl_clipped)                                                   (J. Schulman et al., 2017)
  DDPG, TD3 critics sum_k (Q_k(s, a) - y)^2, y = r + gamma min_k Q'_k(s', pi'(s') + clipped noise); actor -Q_1(s, pi(s))      (T. Lillicrap et al., 2016;
                                                                                                                    S. Fujimoto et al., 2018)
  SAC       critics sum_k (Q_k - y)^2 / 2, y = r + gamma (min_k Q'_k(s', a') - alpha log pi(a' | s')); actor alpha log pi(a | s) - min_k Q_k(s, a);
            log alpha: -log alpha (log pi + target_entropy)                                                                   (T. Haarnoja et al., 2018)
  APG       -sum_t gamma^t r_t over a short horizon, back through the environment's own programs

A thread an environment, a sample or a weight. A walk's steps are serial by nature, each from the state before it. No allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_NEG_INF, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dexp, dfma, dfrom_int, dge, dgt, dlog, dlt, dmax, dmin, dmul, dneg, dpow, dsqrt,
    dsub, dto_int, dw,
)
from optimize.quad_words import QuadArgs
from randstreams.stream import rs_integer_at, rs_permutation_at, rs_stream
from rl.env_body import (
    W64, env_begin, env_pull, env_see, env_step, rl_answer, rl_copied, rl_epsilon, rl_explored, rl_normal, rl_uniform,
)
from rl.net import LAYER_WORDS, LY_A, LY_FIRST, LY_IN, LY_OUT, LY_Z
from rl.value_cells import rl_advantage, rl_alive, rl_bootstrapped, rl_clipped, rl_largest
from rl.words import (
    AK_A2C, AK_APG, AK_DDPG, AK_DQN, AK_PPO, AK_SAC, AK_TD3, ES_ELAPSED, ES_ENDED, ES_EPISODE, ES_RETURN, ES_RETURNS, ES_WORDS, F_ADV, F_BOUNDED, F_CAP,
    F_CLIP, F_DOUBLE, F_DUEL, F_ENT, F_ES, F_GAMMA, F_HIGH, F_LALPHA, F_LAMBDA, F_LIMIT, F_LOGP, F_LOSS, F_LOW, F_LR, F_MAXNORM, F_N, F_NA, F_ND,
    F_NO, F_NORMAL, F_NS, F_NU, F_OWN_A, F_OWN_ENV, F_OWN_O, F_OWN_U, F_PI, F_Q, F_ROW, F_ROWS, F_SCR, F_SEE, F_SEED, F_SIGMA, F_TCLIP, F_TENT, F_TPI,
    F_TQ, F_TSIGMA, F_TWIN, F_VF, OP_ADAM, OP_RMSPROP, RL_RUN, RS_ACT, RS_CURRENT, RS_ENV, RS_EVAL, RS_GAUSS, RS_PICK, RS_RESET, RS_SHUFFLE, RS_TARGET,
    RW, fw,
)
from usermodel.arith import utanh
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_load_inputs, um_read_inputs
from usermodel.words import UH_OUT, UH_SLOTS

comptime _HALF_LOG_TWO_PI = dw(0.9189385332046727)
#: what keeps log(1 - a^2) finite (the published implementations' 10^-6)
comptime _EDGE = dw(1e-6)
comptime _LOG_LOW = dw(-20.0)
comptime _LOG_HIGH = dw(2.0)
comptime _BETA1 = dw(0.9)
comptime _BETA2 = dw(0.999)
comptime _ADAM_EPS = dw(1e-8)
comptime _RMS_KEEP = dw(0.99)
comptime _RMS_EPS = dw(1e-5)
comptime _NORM_EPS = dw(1e-6)
comptime _SPREAD_EPS = dw(1e-8)


# ---------------------------------------------------------------- a network


@always_inline
def _net(w: RW, at: Int, scr: RW) -> RW:
    """The answer of the network whose plan stands at `at`, its input in the first words of `scr`."""
    var plan = w.unsafe_offset(at)
    um_forward[W64](plan, scr)
    return rl_answer(plan, scr)


@always_inline
def _net_back(w: RW, at: Int, scr: RW, seeds: RW, count: Int) -> RW:
    """After `_net` in the same words: the adjoints of every value for the gradients `seeds` in the answer's `count` numbers; the input's come first."""
    var plan = w.unsafe_offset(at)
    var adj = um_adjoints_zeroed[W64](plan, scr)
    rl_copied(seeds, count, adj.unsafe_offset(um_header[W64](plan, UH_OUT)))
    um_backward[W64](plan, scr)
    return adj


@always_inline
def _sample(w: RW, at: Int, b: Int) -> RW:
    """Sample b's own words for the network at `at`."""
    return w.unsafe_offset(fw(w, F_SCR) + b * 2 * um_header[W64](w.unsafe_offset(at), UH_SLOTS))


# ---------------------------------------------------------------- what a policy's numbers mean


@always_inline
def _on_policy[KIND: Int]() -> Bool:
    return KIND == AK_A2C or KIND == AK_PPO


@always_inline
def _critics[KIND: Int]() -> Bool:
    return KIND == AK_DDPG or KIND == AK_TD3 or KIND == AK_SAC


@always_inline
def _log_total(logits: RW, count: Int) -> D64:
    """log sum_b e^(l_b)."""
    var most = D64_NEG_INF
    for b in range(count):  # the actions
        most = dmax(most, logits[unsafe_offset=b])
    var total = D64_ZERO
    for b in range(count):
        total = dadd(total, dexp(dsub(logits[unsafe_offset=b], most)))
    return dadd(most, dlog(total))


@always_inline
def _log_prob(w: RW, y: RW, action: RW) -> D64:
    """log pi(action) of a rollout's policy: y holds the logits, or the means, then the value and the logarithms of the deviations."""
    var nd = fw(w, F_ND)
    if nd > 0:
        return dsub(y[unsafe_offset=dto_int(action[unsafe_offset=0])], _log_total(y, nd))
    var na = fw(w, F_NA)
    var total = D64_ZERO
    for j in range(na):  # the action's numbers
        var spread = y[unsafe_offset=na + 1 + j]
        var z = ddiv(dsub(action[unsafe_offset=j], y[unsafe_offset=j]), dexp(spread))
        total = dsub(total, dadd(dfma(dmul(D64_HALF, z), z, spread), _HALF_LOG_TWO_PI))
    return total


@always_inline
def _q_row(w: RW, y: RW, dst: RW):
    """The action values out of a network's answer: itself, or V + A - mean A."""
    var nd = fw(w, F_ND)
    if fw(w, F_DUEL) == 0:
        rl_copied(y, nd, dst)
        return
    var total = D64_ZERO
    for b in range(nd):  # the actions
        total = dadd(total, y[unsafe_offset=1 + b])
    var base = dsub(y[unsafe_offset=0], ddiv(total, dfrom_int(nd)))
    for b in range(nd):
        dst[unsafe_offset=b] = dadd(base, y[unsafe_offset=1 + b])


@always_inline
def _tanh(x: D64) -> D64:
    """The evaluator's tanh, which a squashed network's last instruction is too."""
    return utanh[W64](x)


@always_inline
def _squashed(w: RW, y: RW, stream: UInt64, place: Int, dst: RW) -> D64:
    """SAC's action a = tanh(m + e^l z) to `dst`, z the normals of `place`, and its log-probability."""
    var na = fw(w, F_NA)
    var total = D64_ZERO
    for j in range(na):  # the action's numbers
        var z = rl_normal(w, stream, place * na + j)
        var spread = dmax(dmin(y[unsafe_offset=na + j], _LOG_HIGH), _LOG_LOW)
        var a = _tanh(dfma(dexp(spread), z, y[unsafe_offset=j]))
        dst[unsafe_offset=j] = a
        var inner = dadd(dfma(dmul(D64_HALF, z), z, spread), _HALF_LOG_TWO_PI)
        total = dsub(total, dadd(inner, dlog(dadd(dsub(D64_ONE, dmul(a, a)), _EDGE))))
    return total


@always_inline
def _to_env[KIND: Int](w: RW, action: RW, dst: RW):
    """What the environment is given for an action as a row holds it: a rollout's is held to the bounds; one in [-1, 1] is laid over them."""
    var na = fw(w, F_NA)
    if fw(w, F_ND) > 0 or fw(w, F_BOUNDED) == 0:
        rl_copied(action, na, dst)
        return
    var low = w.unsafe_offset(fw(w, F_LOW))
    var high = w.unsafe_offset(fw(w, F_HIGH))
    for j in range(na):  # the action's numbers
        comptime if KIND == AK_A2C or KIND == AK_PPO:
            dst[unsafe_offset=j] = dmax(dmin(action[unsafe_offset=j], high[unsafe_offset=j]), low[unsafe_offset=j])
        else:
            dst[unsafe_offset=j] = dfma(_half_span(low, high, j), dadd(action[unsafe_offset=j], D64_ONE), low[unsafe_offset=j])


@always_inline
def _half_span(low: RW, high: RW, j: Int) -> D64:
    return dmul(D64_HALF, dsub(high[unsafe_offset=j], low[unsafe_offset=j]))


@always_inline
def _surest[KIND: Int](w: RW, y: RW, dst: RW):
    """The action a policy takes when nothing is drawn: the likeliest or the best numbered one, the mean, or the mean's tanh."""
    var nd = fw(w, F_ND)
    comptime if KIND == AK_DQN:
        _q_row(w, y, dst.unsafe_offset(1))
        dst[unsafe_offset=0] = dfrom_int(rl_largest(dst.unsafe_offset(1), nd))
    else:
        if nd > 0:
            dst[unsafe_offset=0] = dfrom_int(rl_largest(y, nd))
            return
        for j in range(fw(w, F_NA)):  # the action's numbers
            comptime if KIND == AK_SAC:
                dst[unsafe_offset=j] = _tanh(y[unsafe_offset=j])
            elif KIND == AK_APG:
                dst[unsafe_offset=j] = _tanh(y[unsafe_offset=j]) if fw(w, F_BOUNDED) == 1 else y[unsafe_offset=j]
            else:
                dst[unsafe_offset=j] = y[unsafe_offset=j]


@always_inline
def _drawn[KIND: Int](w: RW, y: RW, place: Int, rate: D64, dst: RW):
    """An action drawn by the policy, draw number `place`; `rate`: DQN's share of exploration. An actor's without a law of its own moves by action_noise."""
    var nd = fw(w, F_ND)
    var na = fw(w, F_NA)
    comptime if KIND == AK_DQN:
        _q_row(w, y, dst.unsafe_offset(1))
        dst[unsafe_offset=0] = dfrom_int(rl_explored(w, place, dst.unsafe_offset(1), nd, rate))
    elif KIND == AK_SAC:
        _ = _squashed(w, y, RS_GAUSS, place, dst)
    elif KIND == AK_A2C or KIND == AK_PPO:
        if nd > 0:
            var whole = _log_total(y, nd)
            var u = rl_uniform(w, RS_ACT, 2 * place + 1)
            var running = D64_ZERO
            var taken = nd - 1
            for b in range(nd):  # the actions
                running = dadd(running, dexp(dsub(y[unsafe_offset=b], whole)))
                if dlt(u, running):
                    taken = b
                    break
            dst[unsafe_offset=0] = dfrom_int(taken)
            return
        for j in range(na):  # the action's numbers
            dst[unsafe_offset=j] = dfma(dexp(y[unsafe_offset=na + 1 + j]), rl_normal(w, RS_GAUSS, place * na + j), y[unsafe_offset=j])
    elif KIND == AK_APG:
        _surest[KIND](w, y, dst)  # (it draws nothing)
    else:
        _surest[KIND](w, y, dst)
        for j in range(na):  # the action's numbers
            var moved = dfma(w[unsafe_offset=F_SIGMA], rl_normal(w, RS_GAUSS, place * na + j), dst[unsafe_offset=j])
            dst[unsafe_offset=j] = dmax(dmin(moved, D64_ONE), dneg(D64_ONE))


# ---------------------------------------------------------------- the environments' walk


@always_inline
def _advanced(w: RW, plans: RW, own: RW, state: RW, stream: UInt64, place: Int, action: RW) -> Tuple[D64, Bool, Bool]:
    """One step of the environment whose numbers are at `state`: its state and its counters move on. The reward, whether the episode ended, and whether it
    was cut by its time."""
    var ns = fw(w, F_NS)
    var made = env_step(w, plans, own.unsafe_offset(fw(w, F_OWN_ENV)), own.unsafe_offset(fw(w, F_OWN_U)), stream, place, state, action)
    rl_copied(made, ns, state)
    var reward = made[unsafe_offset=ns]
    var ended = dgt(made[unsafe_offset=ns + 1], D64_ZERO)
    var counters = state.unsafe_offset(ns)
    var elapsed = dadd(counters[unsafe_offset=ES_ELAPSED], D64_ONE)
    counters[unsafe_offset=ES_ELAPSED] = elapsed
    counters[unsafe_offset=ES_RETURN] = dadd(counters[unsafe_offset=ES_RETURN], reward)
    var late = not ended and fw(w, F_LIMIT) > 0 and dge(elapsed, dfrom_int(fw(w, F_LIMIT)))
    return (reward, ended, late)


@always_inline
def _renewed(w: RW, plans: RW, own: RW, state: RW, e: Int):
    """The episode is counted and the next one begun."""
    var counters = state.unsafe_offset(fw(w, F_NS))
    counters[unsafe_offset=ES_ENDED] = dadd(counters[unsafe_offset=ES_ENDED], D64_ONE)
    counters[unsafe_offset=ES_RETURNS] = dadd(counters[unsafe_offset=ES_RETURNS], counters[unsafe_offset=ES_RETURN])
    _first(w, plans, own, state, e)


@always_inline
def _first(w: RW, plans: RW, own: RW, state: RW, e: Int):
    var counters = state.unsafe_offset(fw(w, F_NS))
    var episode = dto_int(counters[unsafe_offset=ES_EPISODE])
    env_begin(w, plans, own.unsafe_offset(fw(w, F_OWN_ENV)), own.unsafe_offset(fw(w, F_OWN_U)), RS_RESET, episode * fw(w, F_N) + e, state)
    counters[unsafe_offset=ES_EPISODE] = dfrom_int(episode + 1)
    counters[unsafe_offset=ES_ELAPSED] = D64_ZERO
    counters[unsafe_offset=ES_RETURN] = D64_ZERO


@always_inline
def rl_start(e: Int, a: QuadArgs, plans: RW, w: RW, own: RW):
    """RC_START. Before a call's first walk: environment e's sums of the episodes that end in it at 0, and (i0 1) its first episode begun."""
    var state = w.unsafe_offset(fw(w, F_ES) + e * (fw(w, F_NS) + ES_WORDS))
    var counters = state.unsafe_offset(fw(w, F_NS))
    counters[unsafe_offset=ES_ENDED] = D64_ZERO
    counters[unsafe_offset=ES_RETURNS] = D64_ZERO
    if a.i0 == 1:
        counters[unsafe_offset=ES_EPISODE] = D64_ZERO
        _first(w, plans, own, state, e)


@always_inline
def rl_walk[KIND: Int](e: Int, a: QuadArgs, plans: RW, w: RW, own: RW):
    """RC_WALK. i1 steps of environment e, the first of them its step number i0, into the rows from number i2 on, one environment behind another (of a ring
    modulo its size). i3: the steps of the call before these, for DQN's exploration; i4 1: every action is drawn evenly; i5: where a rollout's values
    behind its last step go."""
    var ns = fw(w, F_NS)
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var nd = fw(w, F_ND)
    var n = fw(w, F_N)
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    var given = chosen.unsafe_offset(1 + max(na, nd))
    var seen = own.unsafe_offset(fw(w, F_OWN_O))
    var state = w.unsafe_offset(fw(w, F_ES) + e * (ns + ES_WORDS))
    env_see(w, plans, own.unsafe_offset(fw(w, F_OWN_ENV)), state, seen)
    for t in range(a.i1):  # the steps, each from the state before it
        var place = (a.i0 + t) * n + e
        var slot = a.i2 + t * n + e
        comptime if not _on_policy[KIND]():
            slot = slot % fw(w, F_CAP)
        var row = w.unsafe_offset(fw(w, F_ROWS) + slot * fw(w, F_ROW))
        var tail = row.unsafe_offset(no + na)
        rl_copied(seen, no, row)
        if a.i4 == 1:
            for j in range(na):  # the action's numbers
                var u = rl_uniform(w, RS_ACT, 2 * (place * na + j) + 1)
                if nd > 0:
                    chosen[unsafe_offset=j] = dfrom_int(min(dto_int(dmul(u, dfrom_int(nd))), nd - 1))
                else:
                    chosen[unsafe_offset=j] = dsub(dmul(D64_TWO, u), D64_ONE)
        else:
            rl_copied(seen, no, own)
            var y = _net(w, fw(w, F_PI), own)
            _drawn[KIND](w, y, place, rl_epsilon(w, a.i3 + t * n), chosen)
            comptime if _on_policy[KIND]():
                tail[unsafe_offset=2] = y[unsafe_offset=nd if nd > 0 else na]
                tail[unsafe_offset=3] = _log_prob(w, y, chosen)
        rl_copied(chosen, na, row.unsafe_offset(no))
        _to_env[KIND](w, chosen, given)
        var made = _advanced(w, plans, own, state, RS_ENV, place, given)
        var over = made[1] or made[2]
        env_see(w, plans, own.unsafe_offset(fw(w, F_OWN_ENV)), state, seen)
        var reward = made[0]
        comptime if _on_policy[KIND]():
            if made[2]:
                # (an episode cut by its time goes on in the value of the state it was cut at)
                rl_copied(seen, no, own)
                reward = dfma(w[unsafe_offset=F_GAMMA], _net(w, fw(w, F_PI), own)[unsafe_offset=nd if nd > 0 else na], reward)
            tail[unsafe_offset=1] = D64_ONE if over else D64_ZERO
        else:
            tail[unsafe_offset=1] = D64_ONE if made[1] else D64_ZERO
            rl_copied(seen, no, tail.unsafe_offset(2))
        tail[unsafe_offset=0] = reward
        if over:
            _renewed(w, plans, own, state, e)
            env_see(w, plans, own.unsafe_offset(fw(w, F_OWN_ENV)), state, seen)
    comptime if _on_policy[KIND]():
        rl_copied(seen, no, own)
        w[unsafe_offset=a.i5 + e] = _net(w, fw(w, F_PI), own)[unsafe_offset=nd if nd > 0 else na]


@always_inline
def rl_ended(a: QuadArgs, w: RW):
    """RC_ENDED. The episodes that ended in the call and the sum of their returns, over the environments, to i0 and i0 + 1."""
    var ns = fw(w, F_NS)
    var ended = D64_ZERO
    var returns = D64_ZERO
    for e in range(fw(w, F_N)):  # the environments
        var counters = w.unsafe_offset(fw(w, F_ES) + e * (ns + ES_WORDS) + ns)
        ended = dadd(ended, counters[unsafe_offset=ES_ENDED])
        returns = dadd(returns, counters[unsafe_offset=ES_RETURNS])
    w[unsafe_offset=a.i0] = ended
    w[unsafe_offset=a.i0 + 1] = returns


# ---------------------------------------------------------------- transitions it is told


@always_inline
def rl_tell(i: Int, a: QuadArgs, w: RW):
    """RC_TELL. Transition i into row i5 + i (of a ring modulo its size, i6 1): the observation at i0, the action at i1, the reward at i2, the end at i3 (0:
    none), and the next observation at i4. i7 1: the action is laid back from its bounds to [-1, 1]."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var slot = (a.i5 + i) % fw(w, F_CAP) if a.i6 == 1 else a.i5 + i
    var row = w.unsafe_offset(fw(w, F_ROWS) + slot * fw(w, F_ROW))
    rl_copied(w.unsafe_offset(a.i0 + i * no), no, row)
    for j in range(na):  # the action's numbers
        var x = w[unsafe_offset=a.i1 + i * na + j]
        if a.i7 == 1:
            var low = w.unsafe_offset(fw(w, F_LOW))
            x = dsub(ddiv(dsub(x, low[unsafe_offset=j]), _half_span(low, w.unsafe_offset(fw(w, F_HIGH)), j)), D64_ONE)
        row[unsafe_offset=no + j] = x
    row[unsafe_offset=no + na] = w[unsafe_offset=a.i2 + i]
    row[unsafe_offset=no + na + 1] = dsub(D64_ONE, rl_alive(w, a.i3, i))
    if a.i4 != 0:
        rl_copied(w.unsafe_offset(a.i4 + i * no), no, row.unsafe_offset(no + na + 2))


@always_inline
def rl_appraise(u: Int, a: QuadArgs, w: RW, own: RW):
    """RC_APPRAISE. The value and the log-probability of row u of a rollout it is told, or, for u from i0 on, the value of observation u - i0 of those at i1,
    which follow the last step, to i2 + u - i0."""
    var no = fw(w, F_NO)
    var nd = fw(w, F_ND)
    var at = nd if nd > 0 else fw(w, F_NA)
    if u >= a.i0:
        rl_copied(w.unsafe_offset(a.i1 + (u - a.i0) * no), no, own)
        w[unsafe_offset=a.i2 + u - a.i0] = _net(w, fw(w, F_PI), own)[unsafe_offset=at]
        return
    var row = w.unsafe_offset(fw(w, F_ROWS) + u * fw(w, F_ROW))
    rl_copied(row, no, own)
    var y = _net(w, fw(w, F_PI), own)
    var tail = row.unsafe_offset(no + fw(w, F_NA))
    tail[unsafe_offset=2] = y[unsafe_offset=at]
    tail[unsafe_offset=3] = _log_prob(w, y, row.unsafe_offset(no))


@always_inline
def rl_roll_gae(e: Int, a: QuadArgs, w: RW):
    """RC_ROLL_GAE. The advantages and the returns of environment e's i0 rows, the last first; its value behind them at i1 + e."""
    var n = fw(w, F_N)
    var after = w[unsafe_offset=a.i1 + e]
    var behind = D64_ZERO
    for back in range(a.i0):  # the steps, the last first
        var tail = w.unsafe_offset(fw(w, F_ROWS) + ((a.i0 - 1 - back) * n + e) * fw(w, F_ROW) + fw(w, F_NO) + fw(w, F_NA))
        var alive = D64_ZERO if dgt(tail[unsafe_offset=1], D64_ZERO) else D64_ONE
        var value = tail[unsafe_offset=2]
        behind = rl_advantage(tail[unsafe_offset=0], value, after, alive, w[unsafe_offset=F_GAMMA], w[unsafe_offset=F_LAMBDA], behind)
        tail[unsafe_offset=4] = behind
        tail[unsafe_offset=5] = dadd(behind, value)
        after = value


# ---------------------------------------------------------------- a batch


@always_inline
def _rolled(w: RW, b: Int, a: QuadArgs) -> RW:
    """Sample b of a batch of a rollout of i3 rows: number i0 + b of pass i2's order, the seed's own permutation (i2 below 0: the rows as they stand)."""
    var at = a.i0 + b
    if a.i2 >= 0:
        at = Int(rs_permutation_at(rs_stream(w[unsafe_offset=F_SEED], RS_SHUFFLE + UInt64(a.i2)), UInt64(a.i3), UInt64(at)))
    return w.unsafe_offset(fw(w, F_ROWS) + at * fw(w, F_ROW))


@always_inline
def _picked(w: RW, b: Int, a: QuadArgs) -> RW:
    """Sample b of a batch of a ring that holds i3 rows: any of them, each as likely, by draw i0 + b."""
    var at = Int(rs_integer_at(rs_stream(w[unsafe_offset=F_SEED], RS_PICK), UInt64(a.i0 + b), Int64(0), UInt64(a.i3)))
    return w.unsafe_offset(fw(w, F_ROWS) + at * fw(w, F_ROW))


@always_inline
def rl_moments(r: Int, a: QuadArgs, w: RW):
    """RC_MOMENTS. Over run r of the batch's i1 samples the sum of the advantages, to i4 + r, and of their squares, to i4 + i5 + r, of i5 runs."""
    var at = fw(w, F_NO) + fw(w, F_NA) + 4
    var total = D64_ZERO
    var squares = D64_ZERO
    for b in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i1)):  # the run
        var x = _rolled(w, b, a)[unsafe_offset=at]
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
    """A2C's and PPO's loss of sample b and the gradients back through the network."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var nd = fw(w, F_ND)
    var over = dfrom_int(a.i1)
    var row = _rolled(w, b, a)
    var action = row.unsafe_offset(no)
    var tail = row.unsafe_offset(no + na)
    var scr = _sample(w, fw(w, F_PI), b)
    rl_copied(row, no, scr)
    var y = _net(w, fw(w, F_PI), scr)
    var np = nd if nd > 0 else na
    var seeds = own
    var advantage = tail[unsafe_offset=4]
    if fw(w, F_NORMAL) == 1 and a.i1 > 1:
        advantage = dmul(dsub(advantage, w[unsafe_offset=fw(w, F_ADV)]), w[unsafe_offset=fw(w, F_ADV) + 1])
    var log_prob = _log_prob(w, y, action)
    var loss: D64
    var slope: D64
    comptime if KIND == AK_PPO:
        var made = rl_clipped(log_prob, tail[unsafe_offset=3], advantage, w[unsafe_offset=F_CLIP])
        loss = made[0]
        slope = made[1]
    else:
        slope = dneg(advantage)
        loss = dmul(slope, log_prob)
    var ent = w[unsafe_offset=F_ENT]
    var entropy = D64_ZERO
    if nd > 0:
        var whole = _log_total(y, nd)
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
            entropy = dadd(entropy, dadd(spread, dadd(D64_HALF, _HALF_LOG_TWO_PI)))
            seeds[unsafe_offset=j] = ddiv(ddiv(dmul(slope, z), width), over)
            seeds[unsafe_offset=na + 1 + j] = ddiv(dsub(dmul(slope, dsub(dmul(z, z), D64_ONE)), ent), over)
    var off = dsub(y[unsafe_offset=np], tail[unsafe_offset=5])
    var vf = w[unsafe_offset=F_VF]
    seeds[unsafe_offset=np] = ddiv(dmul(dmul(D64_TWO, vf), off), over)
    w[unsafe_offset=fw(w, F_LOSS) + b] = dsub(dfma(dmul(vf, off), off, loss), dmul(ent, entropy))
    _ = _net_back(w, fw(w, F_PI), scr, seeds, np + 1 + (0 if nd > 0 else na))


@always_inline
def _dqn_sample(b: Int, a: QuadArgs, w: RW, own: RW):
    """DQN's loss of sample b and the gradients back through the network."""
    var no = fw(w, F_NO)
    var nd = fw(w, F_ND)
    var row = _picked(w, b, a)
    var tail = row.unsafe_offset(no + 1)
    var values = own.unsafe_offset(fw(w, F_OWN_A))
    rl_copied(tail.unsafe_offset(2), no, own)
    _q_row(w, _net(w, fw(w, F_TPI), own), values)
    var best = rl_largest(values, nd)
    if fw(w, F_DOUBLE) == 1:
        var others = values.unsafe_offset(nd)
        rl_copied(tail.unsafe_offset(2), no, own)
        _q_row(w, _net(w, fw(w, F_PI), own), others)
        best = rl_largest(others, nd)
    var alive = D64_ZERO if dgt(tail[unsafe_offset=1], D64_ZERO) else D64_ONE
    var target = rl_bootstrapped(tail[unsafe_offset=0], w[unsafe_offset=F_GAMMA], alive, values[unsafe_offset=best])
    var scr = _sample(w, fw(w, F_PI), b)
    rl_copied(row, no, scr)
    var y = _net(w, fw(w, F_PI), scr)
    _q_row(w, y, values)
    var taken = dto_int(row[unsafe_offset=no])
    var off = dsub(values[unsafe_offset=taken], target)
    var size = dabs(off)
    var near = not dgt(size, D64_ONE)
    w[unsafe_offset=fw(w, F_LOSS) + b] = dmul(D64_HALF, dmul(off, off)) if near else dsub(size, D64_HALF)
    var g = ddiv(dmax(dmin(off, D64_ONE), dneg(D64_ONE)), dfrom_int(a.i1))
    var dueling = fw(w, F_DUEL)
    for c in range(nd):  # the actions
        var own_part = D64_ONE if c == taken else D64_ZERO
        if dueling == 1:
            own_part = dsub(own_part, ddiv(D64_ONE, dfrom_int(nd)))
        values[unsafe_offset=dueling + c] = dmul(g, own_part)
    if dueling == 1:
        values[unsafe_offset=0] = g
    _ = _net_back(w, fw(w, F_PI), scr, values, nd + dueling)


@always_inline
def _critic_sample[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """The critics' loss of sample b and the gradients back through them."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var twin = fw(w, F_TWIN)
    var row = _picked(w, b, a)
    var tail = row.unsafe_offset(no + na)
    var after = own.unsafe_offset(fw(w, F_OWN_A))
    rl_copied(tail.unsafe_offset(2), no, own)
    var paid = D64_ZERO
    comptime if KIND == AK_SAC:
        paid = dmul(dexp(w[unsafe_offset=fw(w, F_LALPHA)]), _squashed(w, _net(w, fw(w, F_PI), own), RS_TARGET, a.i0 + b, after))
    else:
        var aimed = _net(w, fw(w, F_TPI), own)
        var bound = w[unsafe_offset=F_TCLIP]
        for j in range(na):  # the action's numbers
            var noise = dmul(w[unsafe_offset=F_TSIGMA], rl_normal(w, RS_TARGET, (a.i0 + b) * na + j))
            var moved = dadd(aimed[unsafe_offset=j], dmax(dmin(noise, bound), dneg(bound)))
            after[unsafe_offset=j] = dmax(dmin(moved, D64_ONE), dneg(D64_ONE))
    rl_copied(tail.unsafe_offset(2), no, own)
    rl_copied(after, na, own.unsafe_offset(no))
    var worth = _net(w, fw(w, F_TQ), own)
    var least = worth[unsafe_offset=0]
    for k in range(1, twin):  # small-loop(the critics)
        least = dmin(least, worth[unsafe_offset=k])
    var alive = D64_ZERO if dgt(tail[unsafe_offset=1], D64_ZERO) else D64_ONE
    var target = rl_bootstrapped(tail[unsafe_offset=0], w[unsafe_offset=F_GAMMA], alive, dsub(least, paid))
    var scr = _sample(w, fw(w, F_Q), b)
    rl_copied(row, no + na, scr)
    var y = _net(w, fw(w, F_Q), scr)
    var half = D64_HALF if KIND == AK_SAC else D64_ONE
    var loss = D64_ZERO
    for k in range(twin):  # small-loop(the critics)
        var off = dsub(y[unsafe_offset=k], target)
        loss = dfma(dmul(half, off), off, loss)
        after[unsafe_offset=k] = ddiv(dmul(dmul(D64_TWO, half), off), dfrom_int(a.i1))
    w[unsafe_offset=fw(w, F_LOSS) + b] = loss
    _ = _net_back(w, fw(w, F_Q), scr, after, twin)


@always_inline
def rl_sample[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """RC_SAMPLE. Sample b of the batch of i1 that begins at i0 (`_rolled`, `_picked`): its loss, and the adjoints of its evaluation left in its words."""
    comptime if KIND == AK_DQN:
        _dqn_sample(b, a, w, own)
    elif KIND == AK_A2C or KIND == AK_PPO:
        _rollout_sample[KIND](b, a, w, own)
    else:
        _critic_sample[KIND](b, a, w, own)


@always_inline
def rl_actor[KIND: Int](b: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ACTOR. The actor's loss of sample b: the critics' judgment of the action it takes now, back through the critic to the action and on through the
    actor. SAC's log-probability to F_LOGP + b."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var over = dfrom_int(a.i1)
    var row = _picked(w, b, a)
    var scr = _sample(w, fw(w, F_PI), b)
    var taken = own.unsafe_offset(fw(w, F_OWN_A))
    rl_copied(row, no, scr)
    var y = _net(w, fw(w, F_PI), scr)
    var log_prob = D64_ZERO
    comptime if KIND == AK_SAC:
        log_prob = _squashed(w, y, RS_CURRENT, a.i0 + b, taken)
        w[unsafe_offset=fw(w, F_LOGP) + b] = log_prob
    else:
        rl_copied(y, na, taken)
    rl_copied(row, no, own)
    rl_copied(taken, na, own.unsafe_offset(no))
    var worth = _net(w, fw(w, F_Q), own)
    var which = 0
    comptime if KIND == AK_SAC:
        for k in range(1, fw(w, F_TWIN)):  # small-loop(the critics)
            if dlt(worth[unsafe_offset=k], worth[unsafe_offset=which]):
                which = k
    var q = worth[unsafe_offset=which]
    var seeds = taken.unsafe_offset(na)
    for k in range(fw(w, F_TWIN)):  # small-loop(the critics)
        seeds[unsafe_offset=k] = ddiv(dneg(D64_ONE), over) if k == which else D64_ZERO
    var of_action = _net_back(w, fw(w, F_Q), own, seeds, fw(w, F_TWIN)).unsafe_offset(no)
    comptime if KIND == AK_SAC:
        var alpha = dexp(w[unsafe_offset=fw(w, F_LALPHA)])
        w[unsafe_offset=fw(w, F_LOSS) + b] = dsub(dmul(alpha, log_prob), q)
        var price = ddiv(alpha, over)
        for j in range(na):  # the action's numbers
            var act = taken[unsafe_offset=j]
            var rest = dsub(D64_ONE, dmul(act, act))
            # -log(1 - a^2 + edge) falls by -2 a over its argument
            var of_a = dfma(price, ddiv(dmul(D64_TWO, act), dadd(rest, _EDGE)), of_action[unsafe_offset=j])
            var of_u = dmul(of_a, rest)
            var raw = y[unsafe_offset=na + j]
            var spread = dmax(dmin(raw, _LOG_HIGH), _LOG_LOW)
            var z = rl_normal(w, RS_CURRENT, (a.i0 + b) * na + j)
            var of_l = dsub(dmul(dmul(of_u, dexp(spread)), z), price)
            # (a deviation at its bound does not move)
            var free = not dgt(raw, _LOG_HIGH) and not dlt(raw, _LOG_LOW)
            seeds[unsafe_offset=j] = of_u
            seeds[unsafe_offset=na + j] = of_l if free else D64_ZERO
        _ = _net_back(w, fw(w, F_PI), scr, seeds, 2 * na)
    else:
        w[unsafe_offset=fw(w, F_LOSS) + b] = dneg(q)
        _ = _net_back(w, fw(w, F_PI), scr, of_action, na)


# ---------------------------------------------------------------- the weights


@always_inline
def rl_weights(p: Int, a: QuadArgs, w: RW):
    """RC_WEIGHTS. The gradient in weight p, to i3 + p, of a network of i1 layers whose table stands at i0: over the i2 samples, whose words begin at i4, 2 i5
    each, the sum of the adjoint of its output times its input (rl/net.mojo)."""
    var k = 0
    while k < a.i1 - 1 and p >= fw(w, a.i0 + (k + 1) * LAYER_WORDS + LY_FIRST):  # small-loop(the layers)
        k += 1
    var layer = w.unsafe_offset(a.i0 + k * LAYER_WORDS)
    var q = p - fw(layer, LY_FIRST)
    var wide = fw(layer, LY_OUT)
    var i = q // wide
    var z = a.i4 + a.i5 + fw(layer, LY_Z) + q - i * wide
    var total = D64_ZERO
    if i < fw(layer, LY_IN):
        var x = a.i4 + fw(layer, LY_A) + i
        for b in range(a.i2):  # the samples
            total = dfma(w[unsafe_offset=z + 2 * a.i5 * b], w[unsafe_offset=x + 2 * a.i5 * b], total)
    else:
        for b in range(a.i2):  # the samples
            total = dadd(total, w[unsafe_offset=z + 2 * a.i5 * b])
    w[unsafe_offset=a.i3 + p] = total


@always_inline
def rl_squares(r: Int, a: QuadArgs, w: RW):
    """RC_SQUARES. The sum of the squares of run r of the i1 numbers at i0, to i2 + r."""
    var total = D64_ZERO
    for p in range(r * RL_RUN, min((r + 1) * RL_RUN, a.i1)):  # the run
        var g = w[unsafe_offset=a.i0 + p]
        total = dfma(g, g, total)
    w[unsafe_offset=a.i2 + r] = total


@always_inline
def _rates[OPT: Int](w: RW, t: Int) -> Tuple[D64, D64]:
    """Step t's (from 1) rate, and what Adam's root of the second moment is over."""
    var lr = w[unsafe_offset=F_LR]
    comptime if OPT == OP_ADAM:
        var n = dfrom_int(t)
        return (ddiv(lr, dsub(D64_ONE, dpow(_BETA1, n))), dsqrt(dsub(D64_ONE, dpow(_BETA2, n))))
    else:
        return (lr, D64_ONE)


@always_inline
def rl_rate[OPT: Int](a: QuadArgs, w: RW):
    """RC_RATE. Three numbers of step i3, to i2: what the gradients are multiplied by so that their norm, of the squares' sums of i1 runs at i0, does not pass
    F_MAXNORM (0: 1), and `_rates`."""
    var held = D64_ONE
    if dgt(w[unsafe_offset=F_MAXNORM], D64_ZERO):
        var total = D64_ZERO
        for r in range(a.i1):  # the runs
            total = dadd(total, w[unsafe_offset=a.i0 + r])
        held = dmin(ddiv(w[unsafe_offset=F_MAXNORM], dadd(dsqrt(total), _NORM_EPS)), D64_ONE)
    var made = _rates[OPT](w, a.i3)
    w[unsafe_offset=a.i2] = held
    w[unsafe_offset=a.i2 + 1] = made[0]
    w[unsafe_offset=a.i2 + 2] = made[1]


@always_inline
def _stepped[OPT: Int](w: RW, at: Int, g: D64, m: Int, v: Int, rate: D64, root: D64):
    """One optimizer step of the number at `at` by its gradient, its moments at m and v: Adam (D. Kingma and J. Ba, 2015), RMSprop with the small number under
    the root, or the gradient itself."""
    comptime if OPT == OP_ADAM:
        var first = dfma(_BETA1, w[unsafe_offset=m], dmul(dsub(D64_ONE, _BETA1), g))
        var second = dfma(_BETA2, w[unsafe_offset=v], dmul(dsub(D64_ONE, _BETA2), dmul(g, g)))
        w[unsafe_offset=m] = first
        w[unsafe_offset=v] = second
        w[unsafe_offset=at] = dsub(w[unsafe_offset=at], ddiv(dmul(rate, first), dadd(ddiv(dsqrt(second), root), _ADAM_EPS)))
    elif OPT == OP_RMSPROP:
        var square = dfma(_RMS_KEEP, w[unsafe_offset=v], dmul(dsub(D64_ONE, _RMS_KEEP), dmul(g, g)))
        w[unsafe_offset=v] = square
        w[unsafe_offset=at] = dsub(w[unsafe_offset=at], ddiv(dmul(rate, g), dsqrt(dadd(square, _RMS_EPS))))
    else:
        w[unsafe_offset=at] = dsub(w[unsafe_offset=at], dmul(rate, g))


@always_inline
def rl_step[OPT: Int](p: Int, a: QuadArgs, w: RW):
    """RC_STEP. Weight p of those at i0 by its gradient at i1, its moments at i2 and i3, the step's three numbers at i4."""
    _stepped[OPT](w, a.i0 + p, dmul(w[unsafe_offset=a.i4], w[unsafe_offset=a.i1 + p]), a.i2 + p, a.i3 + p, w[unsafe_offset=a.i4 + 1],
                  w[unsafe_offset=a.i4 + 2])


@always_inline
def rl_alpha[OPT: Int](a: QuadArgs, w: RW):
    """RC_ALPHA. SAC's entropy coefficient by the log-probabilities of the i0 samples: step i1 of its logarithm, whose moments stand behind it."""
    var total = D64_ZERO
    for b in range(a.i0):  # the samples
        total = dadd(total, w[unsafe_offset=fw(w, F_LOGP) + b])
    var g = dneg(dadd(ddiv(total, dfrom_int(a.i0)), w[unsafe_offset=F_TENT]))
    var made = _rates[OPT](w, a.i1)
    var at = fw(w, F_LALPHA)
    _stepped[OPT](w, at, g, at + 1, at + 2, made[0], made[1])


# ---------------------------------------------------------------- what an agent answers


@always_inline
def rl_predict[KIND: Int](i: Int, a: QuadArgs, w: RW, own: RW):
    """RC_PREDICT. The action for observation i of those at i0, as the environment takes it, to i1 + i na: the surest one (i2 1), or draw i3 + i."""
    var no = fw(w, F_NO)
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    rl_copied(w.unsafe_offset(a.i0 + i * no), no, own)
    var y = _net(w, fw(w, F_PI), own)
    if a.i2 == 1:
        _surest[KIND](w, y, chosen)
    else:
        _drawn[KIND](w, y, a.i3 + i, rl_epsilon(w, 0), chosen)
    _to_env[KIND](w, chosen, w.unsafe_offset(a.i1 + i * fw(w, F_NA)))


@always_inline
def _of_answer[KIND: Int](w: RW, y: RW, g: RW, dst: RW) -> Int:
    """Of the gradient g in the environment's action, the surest one of an answer y, that in y; how many numbers of y it is in."""
    var na = fw(w, F_NA)
    var bounded = fw(w, F_BOUNDED) == 1
    var low = w.unsafe_offset(fw(w, F_LOW))
    var high = w.unsafe_offset(fw(w, F_HIGH))
    var count = na
    for j in range(na):  # the action's numbers
        var x = g[unsafe_offset=j]
        comptime if KIND == AK_A2C or KIND == AK_PPO:
            # (an action at its bound does not move)
            if bounded and (dgt(y[unsafe_offset=j], high[unsafe_offset=j]) or dlt(y[unsafe_offset=j], low[unsafe_offset=j])):
                x = D64_ZERO
        else:
            if bounded:
                x = dmul(x, _half_span(low, high, j))
                comptime if KIND == AK_SAC or KIND == AK_APG:
                    var act = _tanh(y[unsafe_offset=j])
                    x = dmul(x, dsub(D64_ONE, dmul(act, act)))
        dst[unsafe_offset=j] = x
    comptime if KIND == AK_A2C or KIND == AK_PPO:
        for j in range(na + 1):  # the value, the deviations
            dst[unsafe_offset=na + j] = D64_ZERO
        count = 2 * na + 1
    elif KIND == AK_SAC:
        for j in range(na):  # the deviations
            dst[unsafe_offset=na + j] = D64_ZERO
        count = 2 * na
    return count


@always_inline
def rl_predict_back[KIND: Int](i: Int, a: QuadArgs, w: RW, own: RW):
    """RC_PREDICT_BACK. Of the gradient at i1 in the surest action for observation i at i0 that in the observation, to i2 + i no."""
    var no = fw(w, F_NO)
    var seeds = own.unsafe_offset(fw(w, F_OWN_A))
    rl_copied(w.unsafe_offset(a.i0 + i * no), no, own)
    var y = _net(w, fw(w, F_PI), own)
    var count = _of_answer[KIND](w, y, w.unsafe_offset(a.i1 + i * fw(w, F_NA)), seeds)
    rl_copied(_net_back(w, fw(w, F_PI), own, seeds, count), no, w.unsafe_offset(a.i2 + i * no))


@always_inline
def rl_episode[KIND: Int](k: Int, a: QuadArgs, plans: RW, w: RW, own: RW):
    """RC_EPISODE. Episode k of evaluate_policy, from its own first state to its end or i1 steps: its return to i0 + k, its length to i2 + k; i3 1: by the
    surest actions. The episode's numbers stand at i4, ns + ES_WORDS each."""
    var ns = fw(w, F_NS)
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    var given = chosen.unsafe_offset(1 + max(fw(w, F_NA), fw(w, F_ND)))
    var scr = own.unsafe_offset(fw(w, F_OWN_ENV))
    var state = w.unsafe_offset(a.i4 + k * (ns + ES_WORDS))
    var counters = state.unsafe_offset(ns)
    env_begin(w, plans, scr, own.unsafe_offset(fw(w, F_OWN_U)), RS_EVAL, k, state)
    for j in range(ES_WORDS):  # small-loop(the counters)
        counters[unsafe_offset=j] = D64_ZERO
    var length = 0
    while length < a.i1:  # the steps, each from the state before it
        env_see(w, plans, scr, state, own)
        var y = _net(w, fw(w, F_PI), own)
        var place = k * a.i1 + length
        if a.i3 == 1:
            _surest[KIND](w, y, chosen)
        else:
            _drawn[KIND](w, y, place, rl_epsilon(w, 0), chosen)
        _to_env[KIND](w, chosen, given)
        var made = _advanced(w, plans, own, state, RS_EVAL + UInt64(1), place, given)
        length += 1
        if made[1] or made[2]:
            break
    w[unsafe_offset=a.i0 + k] = counters[unsafe_offset=ES_RETURN]
    w[unsafe_offset=a.i2 + k] = dfrom_int(length)


# ---------------------------------------------------------------- through the environment


@always_inline
def rl_through(e: Int, a: QuadArgs, plans: RW, w: RW, own: RW):
    """RC_THROUGH. Analytic policy gradients: i1 steps of environment e from where it stands (the first its step number i0), each step's state, action and
    counters kept in a row, and then the gradient of -sum_t gamma^t r_t / N back through the environment's programs and the policy, the last step first. The
    adjoints of the policy's evaluations are left in the samples' words, t N + e; the loss to F_LOSS + e. Nothing passes back over the end of an
    episode."""
    var ns = fw(w, F_NS)
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var n = fw(w, F_N)
    var scr = own.unsafe_offset(fw(w, F_OWN_ENV))
    var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
    var given = own.unsafe_offset(fw(w, F_OWN_A))
    var turned = own.unsafe_offset(fw(w, F_OWN_O))           # the inputs' gradients of a step
    var state = w.unsafe_offset(fw(w, F_ES) + e * (ns + ES_WORDS))
    var loss = D64_ZERO
    var weight = D64_ONE
    for t in range(a.i1):  # the steps, each from the state before it
        var b = t * n + e
        var row = w.unsafe_offset(fw(w, F_ROWS) + b * fw(w, F_ROW))
        rl_copied(state, ns, row)
        var eval = _sample(w, fw(w, F_PI), b)
        env_see(w, plans, scr, state, eval)
        var y = _net(w, fw(w, F_PI), eval)
        _surest[AK_APG](w, y, given)
        _to_env[AK_APG](w, given, row.unsafe_offset(ns))
        var made = _advanced(w, plans, own, state, RS_ENV, (a.i0 + t) * n + e, row.unsafe_offset(ns))
        loss = dsub(loss, dmul(weight, made[0]))
        row[unsafe_offset=ns + na + 1] = weight
        weight = dmul(weight, w[unsafe_offset=F_GAMMA])
        var over = made[1] or made[2]
        row[unsafe_offset=ns + na] = D64_ONE if over else D64_ZERO
        if over:
            _renewed(w, plans, own, state, e)
    w[unsafe_offset=fw(w, F_LOSS) + e] = loss
    var of_state = turned.unsafe_offset(ns + na + fw(w, F_NU))
    var of_seen = of_state.unsafe_offset(ns)
    for j in range(ns):  # small-loop(a state's numbers)
        of_state[unsafe_offset=j] = D64_ZERO
    for back in range(a.i1):  # the steps, the last first
        var t = a.i1 - 1 - back
        var b = t * n + e
        var row = w.unsafe_offset(fw(w, F_ROWS) + b * fw(w, F_ROW))
        if dgt(row[unsafe_offset=ns + na], D64_ZERO):
            for j in range(ns):  # small-loop(a state's numbers)
                of_state[unsafe_offset=j] = D64_ZERO
        _ = env_step(w, plans, scr, uniforms, RS_ENV, (a.i0 + t) * n + e, row, row.unsafe_offset(ns))
        env_pull(w, plans, scr, of_state, ddiv(dneg(row[unsafe_offset=ns + na + 1]), dfrom_int(n)), turned)
        var eval = _sample(w, fw(w, F_PI), b)
        var y = rl_answer(w.unsafe_offset(fw(w, F_PI)), eval)
        var count = _of_answer[AK_APG](w, y, turned.unsafe_offset(ns), given)
        var adj = _net_back(w, fw(w, F_PI), eval, given, count)
        # what is seen of the state carries the policy's part back to it
        if fw(w, F_SEE) == 0:
            rl_copied(adj, ns, of_seen)
        else:
            var plan = plans.unsafe_offset(fw(w, F_SEE))
            um_load_inputs[W64](plan, scr, row)
            um_forward[W64](plan, scr)
            var seen = um_adjoints_zeroed[W64](plan, scr)
            var at = um_header[W64](plan, UH_OUT)
            if at >= 0:
                rl_copied(adj, no, seen.unsafe_offset(at))
                um_backward[W64](plan, scr)
            um_read_inputs[W64](plan, seen, of_seen)
        for j in range(ns):  # small-loop(a state's numbers)
            of_state[unsafe_offset=j] = dadd(turned[unsafe_offset=j], of_seen[unsafe_offset=j])
