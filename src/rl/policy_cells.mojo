# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT A POLICY'S NUMBERS MEAN: the action of a network's answer, drawn or the surest, its log-probability, what the environment is given for it, and the
gradient of the surest one. Scalar bodies that the launches of the agents call (rl/agent_cells.mojo, walk_cells.mojo, asked_cells.mojo), each formula once.
No allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, dexp, dfma, dfrom_int, dgt, dlog, dlt, dmax, dmin, dmul, dneg, dsub, dto_int, dw,
)
from rl.env_body import rl_copied, rl_explored, rl_normal, rl_one_of, rl_uniform
from rl.value_cells import rl_largest
from rl.words import AK_A2C, AK_APG, AK_DDPG, AK_DQN, AK_PPO, AK_SAC, AK_TD3, F_BOUNDED, F_DUEL, F_HIGH, F_LOW, F_NA, F_ND, F_SIGMA, RL_NOISE_PLACE, RW, fw
from usermodel.arith import utanh

comptime HALF_LOG_TWO_PI = dw(0.9189385332046727)
#: what keeps log(1 - a^2) finite (the published implementations' 10^-6)
comptime SQUASH_EDGE = dw(1e-6)
comptime LOG_LOW = dw(-20.0)
comptime LOG_HIGH = dw(2.0)


@always_inline
def on_policy[KIND: Int]() -> Bool:
    return KIND == AK_A2C or KIND == AK_PPO


@always_inline
def log_total(logits: RW, count: Int) -> D64:
    """log sum_b e^(l_b)."""
    var most = D64_NEG_INF
    for b in range(count):  # the actions
        most = dmax(most, logits[unsafe_offset=b])
    var total = D64_ZERO
    for b in range(count):
        total = dadd(total, dexp(dsub(logits[unsafe_offset=b], most)))
    return dadd(most, dlog(total))


@always_inline
def value_place(w: RW) -> Int:
    """Where a rollout's network answers the value: behind the logits, or the means."""
    var nd = fw(w, F_ND)
    return nd if nd > 0 else fw(w, F_NA)


@always_inline
def log_prob(w: RW, y: RW, action: RW) -> D64:
    """log pi(action) of a rollout's policy: y holds the logits, or the means, then the value and the logarithms of the deviations."""
    var nd = fw(w, F_ND)
    if nd > 0:
        return dsub(y[unsafe_offset=dto_int(action[unsafe_offset=0])], log_total(y, nd))
    var na = fw(w, F_NA)
    var total = D64_ZERO
    for j in range(na):  # the action's numbers
        var spread = y[unsafe_offset=na + 1 + j]
        var z = ddiv(dsub(action[unsafe_offset=j], y[unsafe_offset=j]), dexp(spread))
        total = dsub(total, dadd(dfma(dmul(D64_HALF, z), z, spread), HALF_LOG_TWO_PI))
    return total


@always_inline
def q_row(w: RW, y: RW, dst: RW):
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
def squash(x: D64) -> D64:
    """The evaluator's tanh, which a squashed network's last instruction is too."""
    return utanh[DType.uint64](x)


@always_inline
def squashed(w: RW, y: RW, kind: Int, whose: Int, place: Int, dst: RW) -> D64:
    """SAC's action a = tanh(m + e^l z) to `dst`, z the normals of draw `place`, and its log-probability."""
    var na = fw(w, F_NA)
    var total = D64_ZERO
    for j in range(na):  # the action's numbers
        var z = rl_normal(w, kind, whose, place * na + j)
        var spread = dmax(dmin(y[unsafe_offset=na + j], LOG_HIGH), LOG_LOW)
        var a = squash(dfma(dexp(spread), z, y[unsafe_offset=j]))
        dst[unsafe_offset=j] = a
        var inner = dadd(dfma(dmul(D64_HALF, z), z, spread), HALF_LOG_TWO_PI)
        total = dsub(total, dadd(inner, dlog(dadd(dsub(D64_ONE, dmul(a, a)), SQUASH_EDGE))))
    return total


@always_inline
def half_span(low: RW, high: RW, j: Int) -> D64:
    return dmul(D64_HALF, dsub(high[unsafe_offset=j], low[unsafe_offset=j]))


@always_inline
def to_env[KIND: Int](w: RW, action: RW, dst: RW):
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
            dst[unsafe_offset=j] = dfma(half_span(low, high, j), dadd(action[unsafe_offset=j], D64_ONE), low[unsafe_offset=j])


@always_inline
def surest[KIND: Int](w: RW, y: RW, dst: RW):
    """The action a policy takes when nothing is drawn: the likeliest or the best numbered one, the mean, or the mean's tanh. `dst`: 1 + the actions."""
    var nd = fw(w, F_ND)
    comptime if KIND == AK_DQN:
        q_row(w, y, dst.unsafe_offset(1))
        dst[unsafe_offset=0] = dfrom_int(rl_largest(dst.unsafe_offset(1), nd))
    else:
        if nd > 0:
            dst[unsafe_offset=0] = dfrom_int(rl_largest(y, nd))
            return
        for j in range(fw(w, F_NA)):  # the action's numbers
            comptime if KIND == AK_SAC:
                dst[unsafe_offset=j] = squash(y[unsafe_offset=j])
            elif KIND == AK_APG:
                dst[unsafe_offset=j] = squash(y[unsafe_offset=j]) if fw(w, F_BOUNDED) == 1 else y[unsafe_offset=j]
            else:
                dst[unsafe_offset=j] = y[unsafe_offset=j]


@always_inline
def _noised(w: RW, normals: Int, whose: Int, place: Int, act: D64) -> D64:
    """A number of an action in [-1, 1] moved by action_noise times normal number `place`, and held there."""
    var moved = dfma(w[unsafe_offset=F_SIGMA], rl_normal(w, normals, whose, place), act)
    return dmax(dmin(moved, D64_ONE), dneg(D64_ONE))


@always_inline
def drawn[KIND: Int](w: RW, y: RW, kind: Int, normals: Int, whose: Int, place: Int, rate: D64, dst: RW):
    """An action drawn by the policy, draw number `place` of the streams of the uniforms (`kind`) and the normals of `whose`; `rate`: DQN's share of
    exploration. An actor's without a law of its own moves by action_noise, and SAC's drawn one too where it is above 0."""
    var nd = fw(w, F_ND)
    var na = fw(w, F_NA)
    comptime if KIND == AK_DQN:
        q_row(w, y, dst.unsafe_offset(1))
        dst[unsafe_offset=0] = dfrom_int(rl_explored(w, kind, whose, place, dst.unsafe_offset(1), nd, rate))
    elif KIND == AK_SAC:
        _ = squashed(w, y, normals, whose, place, dst)
        if dgt(w[unsafe_offset=F_SIGMA], D64_ZERO):
            for j in range(na):  # the action's numbers
                dst[unsafe_offset=j] = _noised(w, normals, whose, RL_NOISE_PLACE + place * na + j, dst[unsafe_offset=j])
    elif KIND == AK_A2C or KIND == AK_PPO:
        if nd > 0:
            var whole = log_total(y, nd)
            var u = rl_uniform(w, kind, whose, 2 * place + 1)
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
            dst[unsafe_offset=j] = dfma(dexp(y[unsafe_offset=na + 1 + j]), rl_normal(w, normals, whose, place * na + j), y[unsafe_offset=j])
    elif KIND == AK_APG:
        surest[KIND](w, y, dst)  # (it draws nothing)
    else:
        surest[KIND](w, y, dst)
        for j in range(na):  # the action's numbers
            dst[unsafe_offset=j] = _noised(w, normals, whose, place * na + j, dst[unsafe_offset=j])


@always_inline
def evenly[KIND: Int](w: RW, kind: Int, normals: Int, whose: Int, place: Int, dst: RW):
    """An action of which each is as likely: a number, or numbers over [-1, 1], which action_noise moves as it moves the drawn ones."""
    var na = fw(w, F_NA)
    var nd = fw(w, F_ND)
    for j in range(na):  # the action's numbers
        var u = rl_uniform(w, kind, whose, 2 * (place * na + j) + 1)
        dst[unsafe_offset=j] = dfrom_int(rl_one_of(u, nd)) if nd > 0 else dfma(dadd(D64_ONE, D64_ONE), u, dneg(D64_ONE))
    comptime if KIND == AK_SAC or KIND == AK_DDPG or KIND == AK_TD3:
        if dgt(w[unsafe_offset=F_SIGMA], D64_ZERO):
            var first = place * na + (RL_NOISE_PLACE if KIND == AK_SAC else 0)
            for j in range(na):  # the action's numbers
                dst[unsafe_offset=j] = _noised(w, normals, whose, first + j, dst[unsafe_offset=j])


@always_inline
def of_answer[KIND: Int](w: RW, y: RW, g: RW, dst: RW) -> Int:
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
                x = dmul(x, half_span(low, high, j))
                comptime if KIND == AK_SAC or KIND == AK_APG:
                    var act = squash(y[unsafe_offset=j])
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
