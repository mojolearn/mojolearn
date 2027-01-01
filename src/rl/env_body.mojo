# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ENVIRONMENT INSIDE A LAUNCH: its programs are evaluated by usermodel/eval.mojo in the thread of the environment that steps, so any number of them step
together, and a walk of many steps is one launch. The step program (rl/env.mojo puts it together out of the caller's) takes the state, the action and the step's uniforms and answers the next state, the
reward and a number above 0 where the episode ends; the reset program takes uniforms and answers a state; the observation program takes a state.

`scr` is the evaluation's own 2 S words (rl/words.mojo F_OWN_*). The uniforms are at stated places of stated streams: a step's by the step's number and
the environment's, an episode's by the episode's. No allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dfloor, dfma, dfrom_f32, dfrom_int, dge, dgt, dlt, dmul, dsub, dto_int
from optimize.quad_words import QuadArgs
from randstreams.stream import rs_normal_at, rs_stream, rs_uniform_at
from rl.value_cells import rl_largest
from rl.words import (
    F_EPS0, F_EPS1, F_EPSN, F_LIMIT, F_N, F_NA, F_NO, F_NR, F_NS, F_NU, F_OWN_ENV, F_OWN_O, F_OWN_U, F_RESET, F_SEE, F_SEED, F_STEP, RS_ACT, RS_ENV,
    RS_RESET, RW, fw,
)
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_load_inputs, um_load_three, um_read_inputs, um_ref
from usermodel.words import UH_OUT

comptime W64 = DType.uint64


@always_inline
def rl_uniform(w: RW, stream: UInt64, place: Int) -> D64:
    """Uniform number `place` of a stream of the call's seed, in [0, 1)."""
    return dfrom_f32(rs_uniform_at(rs_stream(w[unsafe_offset=F_SEED], stream), UInt64(place), Float32(0), Float32(1)))


@always_inline
def rl_normal(w: RW, stream: UInt64, place: Int) -> D64:
    return dfrom_f32(rs_normal_at(rs_stream(w[unsafe_offset=F_SEED], stream), UInt64(place), Float32(0), Float32(1)))


@always_inline
def rl_epsilon(w: RW, step: Int) -> D64:
    """The share of exploration after `step` steps: from F_EPS0 to F_EPS1 along a line of F_EPSN steps, and then F_EPS1."""
    var over = fw(w, F_EPSN)
    if step >= over:
        return w[unsafe_offset=F_EPS1]
    var fall = dsub(w[unsafe_offset=F_EPS1], w[unsafe_offset=F_EPS0])
    return dfma(ddiv(dfrom_int(step), dfrom_int(over)), fall, w[unsafe_offset=F_EPS0])


@always_inline
def rl_explored(w: RW, place: Int, values: RW, count: Int, rate: D64) -> Int:
    """An action of `count`: the one of the largest value, or, where uniform 2 place of the actions' stream is below `rate`, the one that uniform
    2 place + 1 falls on, each as likely (the choice of a bandits.EpsilonGreedy)."""
    if dlt(rl_uniform(w, RS_ACT, 2 * place), rate):
        return min(dto_int(dfloor(dmul(rl_uniform(w, RS_ACT, 2 * place + 1), dfrom_int(count)))), count - 1)
    return rl_largest(values, count)


@always_inline
def rl_copied(src: RW, count: Int, dst: RW):
    for j in range(count):  # small-loop(a row's numbers)
        dst[unsafe_offset=j] = src[unsafe_offset=j]


@always_inline
def rl_answer(plan: RW, scr: RW) -> RW:
    """The first word of an evaluation's answer."""
    return um_ref[W64](plan, scr, um_header[W64](plan, UH_OUT))


@always_inline
def env_see(w: RW, plans: RW, scr: RW, state: RW, dst: RW):
    """What is seen of a state."""
    if fw(w, F_SEE) == 0:
        rl_copied(state, fw(w, F_NO), dst)
        return
    var plan = plans.unsafe_offset(fw(w, F_SEE))
    um_load_inputs[W64](plan, scr, state)
    um_forward[W64](plan, scr)
    rl_copied(rl_answer(plan, scr), fw(w, F_NO), dst)


@always_inline
def env_begin(w: RW, plans: RW, scr: RW, uniforms: RW, stream: UInt64, place: Int, state: RW):
    """The first state of episode number `place` of the stream (a number of the environment's and the episode's)."""
    var nr = fw(w, F_NR)
    for j in range(nr):  # small-loop(a reset's uniforms)
        uniforms[unsafe_offset=j] = rl_uniform(w, stream, place * nr + j)
    var plan = plans.unsafe_offset(fw(w, F_RESET))
    um_load_inputs[W64](plan, scr, uniforms)
    um_forward[W64](plan, scr)
    rl_copied(rl_answer(plan, scr), fw(w, F_NS), state)


@always_inline
def env_step(w: RW, plans: RW, scr: RW, uniforms: RW, stream: UInt64, place: Int, state: RW, action: RW) -> RW:
    """One step: the next state, the reward and the end, ns + 2 words of the evaluation's own."""
    var nu = fw(w, F_NU)
    for j in range(nu):  # small-loop(a step's uniforms)
        uniforms[unsafe_offset=j] = rl_uniform(w, stream, place * nu + j)
    var plan = plans.unsafe_offset(fw(w, F_STEP))
    um_load_three[W64](plan, scr, state, fw(w, F_NS), action, fw(w, F_NA), uniforms)
    um_forward[W64](plan, scr)
    return rl_answer(plan, scr)


@always_inline
def env_pull(w: RW, plans: RW, scr: RW, of_state: RW, of_reward: D64, dst: RW):
    """After `env_step` in the same words: of the gradients in the next state and in the reward those in the step's inputs, the state's first, to `dst`."""
    var plan = plans.unsafe_offset(fw(w, F_STEP))
    var ns = fw(w, F_NS)
    var adj = um_adjoints_zeroed[W64](plan, scr)
    var at = um_header[W64](plan, UH_OUT)
    if at >= 0:
        rl_copied(of_state, ns, adj.unsafe_offset(at))
        adj[unsafe_offset=at + ns] = of_reward
        um_backward[W64](plan, scr)
    um_read_inputs[W64](plan, adj, dst)


# ---------------------------------------------------------------- the launches of reset_env, step_env and its gradient


@always_inline
def rl_env_reset(e: Int, a: QuadArgs, plans: RW, w: RW, own: RW):
    """RC_ENV_RESET. Environment e's first state, and the steps behind it, 0, to i0, what is seen of it to i1; i2: the episode's number."""
    var ns = fw(w, F_NS)
    var scr = own.unsafe_offset(fw(w, F_OWN_ENV))
    var state = w.unsafe_offset(a.i0 + e * (ns + 1))
    env_begin(w, plans, scr, own.unsafe_offset(fw(w, F_OWN_U)), RS_RESET, a.i2 * fw(w, F_N) + e, state)
    state[unsafe_offset=ns] = D64_ZERO
    env_see(w, plans, scr, state, w.unsafe_offset(a.i1 + e * fw(w, F_NO)))


@always_inline
def rl_env_step(e: Int, a: QuadArgs, plans: RW, w: RW, own: RW):
    """RC_ENV_STEP. Environment e from its state at i0 by its action at i1: the next state to i2, what is seen of it to i3, the reward to i4, whether the
    episode ended to i5, and whether its time did to i6; i7: the step's number."""
    var ns = fw(w, F_NS)
    var scr = own.unsafe_offset(fw(w, F_OWN_ENV))
    var state = w.unsafe_offset(a.i0 + e * (ns + 1))
    var after = w.unsafe_offset(a.i2 + e * (ns + 1))
    var made = env_step(w, plans, scr, own.unsafe_offset(fw(w, F_OWN_U)), RS_ENV, a.i7 * fw(w, F_N) + e, state, w.unsafe_offset(a.i1 + e * fw(w, F_NA)))
    rl_copied(made, ns, after)
    var elapsed = dadd(state[unsafe_offset=ns], D64_ONE)
    after[unsafe_offset=ns] = elapsed
    w[unsafe_offset=a.i4 + e] = made[unsafe_offset=ns]
    var ended = dgt(made[unsafe_offset=ns + 1], D64_ZERO)
    var late = fw(w, F_LIMIT) > 0 and dge(elapsed, dfrom_int(fw(w, F_LIMIT)))
    w[unsafe_offset=a.i5 + e] = D64_ONE if ended else D64_ZERO
    w[unsafe_offset=a.i6 + e] = D64_ONE if late and not ended else D64_ZERO
    env_see(w, plans, scr, after, w.unsafe_offset(a.i3 + e * fw(w, F_NO)))  # (last: it takes the step's own words)


@always_inline
def rl_env_back(e: Int, a: QuadArgs, plans: RW, w: RW, own: RW):
    """RC_ENV_BACK. Of the gradients in the next state at i2, in what is seen of it at i3 and in the reward at i4 those in the state, to i5, and in the
    action, to i6; the state at i0, the action at i1, the step's number i7. The step's words are the unit's first, the observation's behind them."""
    var ns = fw(w, F_NS)
    var na = fw(w, F_NA)
    var no = fw(w, F_NO)
    var of_after = own.unsafe_offset(fw(w, F_OWN_O))      # the next state's gradient, then the step's inputs'
    var inputs = of_after.unsafe_offset(ns)
    var state = w.unsafe_offset(a.i0 + e * (ns + 1))
    var made = env_step(w, plans, own, own.unsafe_offset(fw(w, F_OWN_U)), RS_ENV, a.i7 * fw(w, F_N) + e, state, w.unsafe_offset(a.i1 + e * na))
    var given = w.unsafe_offset(a.i2 + e * (ns + 1))
    var seen = w.unsafe_offset(a.i3 + e * no)
    if fw(w, F_SEE) == 0:
        rl_copied(seen, ns, of_after)
    else:
        var plan = plans.unsafe_offset(fw(w, F_SEE))
        var scr = own.unsafe_offset(fw(w, F_OWN_ENV))
        um_load_inputs[W64](plan, scr, made)
        um_forward[W64](plan, scr)
        var adj = um_adjoints_zeroed[W64](plan, scr)
        var at = um_header[W64](plan, UH_OUT)
        if at >= 0:
            rl_copied(seen, no, adj.unsafe_offset(at))
            um_backward[W64](plan, scr)
        um_read_inputs[W64](plan, adj, of_after)
    for j in range(ns):  # small-loop(a state's numbers)
        of_after[unsafe_offset=j] = dadd(of_after[unsafe_offset=j], given[unsafe_offset=j])
    env_pull(w, plans, own, of_after, w[unsafe_offset=a.i4 + e], inputs)
    var to = w.unsafe_offset(a.i5 + e * (ns + 1))
    rl_copied(inputs, ns, to)
    to[unsafe_offset=ns] = given[unsafe_offset=ns]
    rl_copied(inputs.unsafe_offset(ns), na, w.unsafe_offset(a.i6 + e * na))
