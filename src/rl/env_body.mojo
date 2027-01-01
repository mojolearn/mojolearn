# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN ENVIRONMENT INSIDE A LAUNCH, and the draws and evaluations every launch of this family is made of. An environment's programs are evaluated by
usermodel/eval.mojo in the thread of the environment that steps, so any number of them step together, and a walk of many steps is one launch. The step
program (rl/env.mojo puts it together out of the caller's) takes the state, the action and the step's uniforms and answers the next state, the reward and
a number above 0 where the episode ends; the reset program takes uniforms and answers a state; the observation program takes a state.

ONE SITE OF THE EVALUATOR A KERNEL. A launch that evaluates several plans takes them in turns of one loop, which holds the evaluator once (and its reverse
sweep once), as control/traj_cells.mojo `_roll` does: an Apple kernel inlines every call, so a second site would be a second copy of every operation in
software float64 words (tools/ops/metal_isolate.py THE INLINED SIZE). A turn costs a few compares beside an evaluation. The plans, the weights and every
evaluation's words lie in the column or in the unit's own words.

THE DRAWS are rl/words.mojo's: a uniform or a normal at a stated place of a stated stream. No allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dfloor, dfma, dfrom_f32, dfrom_int, dge, dgt, dlt, dmul, dsub, dto_int
from optimize.quad_words import QuadArgs
from randstreams.stream import RandStream, rs_normal_at, rs_stream, rs_uniform_at
from rl.value_cells import rl_largest
from rl.words import (
    F_EPS0, F_EPS1, F_EPSN, F_LIMIT, F_NA, F_NO, F_NR, F_NS, F_NU, F_OWN_O, F_OWN_U, F_RESET, F_SEE, F_SEED, F_STEP, RS_ENV, RS_KINDS, RS_RESET, RW, fw,
)
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_load_inputs, um_load_three, um_read_inputs, um_ref
from usermodel.words import UH_OUT

comptime W64 = DType.uint64


# ---------------------------------------------------------------- the draws


@always_inline
def rl_stream(w: RW, kind: Int, whose: Int) -> RandStream:
    """The stream of a kind of draw (RS_*) that belongs to environment, update, pass or episode `whose`."""
    return rs_stream(w[unsafe_offset=F_SEED], UInt64(whose) * UInt64(RS_KINDS) + UInt64(kind))


@always_inline
def rl_uniform(w: RW, kind: Int, whose: Int, place: Int) -> D64:
    """Uniform number `place` of a stream, in [0, 1)."""
    return dfrom_f32(rs_uniform_at(rl_stream(w, kind, whose), UInt64(place), Float32(0), Float32(1)))


@always_inline
def rl_normal(w: RW, kind: Int, whose: Int, place: Int) -> D64:
    return dfrom_f32(rs_normal_at(rl_stream(w, kind, whose), UInt64(place), Float32(0), Float32(1)))


@always_inline
def rl_uniforms(w: RW, kind: Int, whose: Int, place: Int, count: Int, dst: RW):
    """The `count` uniforms of step or episode number `place`."""
    for j in range(count):  # small-loop(a program's uniforms)
        dst[unsafe_offset=j] = rl_uniform(w, kind, whose, place * count + j)


@always_inline
def rl_epsilon(w: RW, step: Int) -> D64:
    """The share of exploration after `step` steps: from F_EPS0 to F_EPS1 along a line of F_EPSN steps, and then F_EPS1."""
    var over = fw(w, F_EPSN)
    if step >= over:
        return w[unsafe_offset=F_EPS1]
    var fall = dsub(w[unsafe_offset=F_EPS1], w[unsafe_offset=F_EPS0])
    return dfma(ddiv(dfrom_int(step), dfrom_int(over)), fall, w[unsafe_offset=F_EPS0])


@always_inline
def rl_one_of(u: D64, count: Int) -> Int:
    """The number of 0 to `count` - 1 that the uniform u falls on, each as likely."""
    return min(dto_int(dfloor(dmul(u, dfrom_int(count)))), count - 1)


@always_inline
def rl_explored(w: RW, kind: Int, whose: Int, place: Int, values: RW, count: Int, rate: D64) -> Int:
    """An action of `count`: the one of the largest value, or, where uniform 2 place of the stream is below `rate`, the one that uniform 2 place + 1
    falls on, each as likely (the choice of a bandits.EpsilonGreedy)."""
    if dlt(rl_uniform(w, kind, whose, 2 * place), rate):
        return rl_one_of(rl_uniform(w, kind, whose, 2 * place + 1), count)
    return rl_largest(values, count)


@always_inline
def rl_copied(src: RW, count: Int, dst: RW):
    for j in range(count):  # small-loop(a row's numbers)
        dst[unsafe_offset=j] = src[unsafe_offset=j]


# ---------------------------------------------------------------- an evaluation


@always_inline
def rl_answer(plan: RW, scr: RW) -> RW:
    """The first word of an evaluation's answer."""
    return um_ref[W64](plan, scr, um_header[W64](plan, UH_OUT))


@always_inline
def rl_evaluated(w: RW, at: Int, scr: RW) -> RW:
    """The answer of the plan that stands at word `at`, whose input's words are in `scr`. ONE CALL A KERNEL (module note)."""
    var plan = w.unsafe_offset(at)
    um_forward[W64](plan, scr)
    return rl_answer(plan, scr)


@always_inline
def rl_swept(w: RW, at: Int, scr: RW, seeds: RW, count: Int) -> RW:
    """After `rl_evaluated` in the same words: the adjoints of every value for the gradients `seeds` in the answer's first `count` numbers. ONE CALL A
    KERNEL (module note)."""
    var plan = w.unsafe_offset(at)
    var adj = um_adjoints_zeroed[W64](plan, scr)
    var answer = um_header[W64](plan, UH_OUT)
    if answer >= 0:  # (an answer that is a constant moves with nothing)
        rl_copied(seeds, count, adj.unsafe_offset(answer))
        um_backward[W64](plan, scr)
    return adj


@always_inline
def rl_gathered(w: RW, at: Int, adj: RW, dst: RW):
    """The adjoints of a plan's inputs, in their order, to `dst`."""
    um_read_inputs[W64](w.unsafe_offset(at), adj, dst)


@always_inline
def rl_loaded(w: RW, at: Int, scr: RW, x: RW):
    """A plan's inputs out of one place."""
    um_load_inputs[W64](w.unsafe_offset(at), scr, x)


@always_inline
def rl_step_loaded(w: RW, scr: RW, state: RW, action: RW, uniforms: RW):
    """The step program's inputs."""
    um_load_three[W64](w.unsafe_offset(fw(w, F_STEP)), scr, state, fw(w, F_NS), action, fw(w, F_NA), uniforms)


# ---------------------------------------------------------------- the launches of reset_env, step_env and its gradient


@always_inline
def rl_env_reset(e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ENV_RESET. Environment e's first state, and the steps behind it, 0, to i0, what is seen of it to i1; i2: the episode's number."""
    var ns = fw(w, F_NS)
    var state = w.unsafe_offset(a.i0 + e * (ns + 1))
    var seen = w.unsafe_offset(a.i1 + e * fw(w, F_NO))
    var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
    rl_uniforms(w, RS_RESET, e, a.i2, fw(w, F_NR), uniforms)
    for part in range(2):  # small-loop(the first state, then what is seen of it: one site of the evaluator)
        var at = fw(w, F_RESET) if part == 0 else fw(w, F_SEE)
        if at == 0:
            rl_copied(state, ns, seen)
            break
        if part == 0:
            rl_loaded(w, at, own, uniforms)
        else:
            rl_loaded(w, at, own, state)
        var y = rl_evaluated(w, at, own)
        if part == 0:
            rl_copied(y, ns, state)
            state[unsafe_offset=ns] = D64_ZERO
        else:
            rl_copied(y, fw(w, F_NO), seen)


@always_inline
def rl_over(w: RW, made_end: D64, elapsed: D64) -> Tuple[Bool, Bool]:
    """Whether a step ended its episode, and whether the episode's time did, which counts only where the step did not."""
    var ended = dgt(made_end, D64_ZERO)
    var late = fw(w, F_LIMIT) > 0 and dge(elapsed, dfrom_int(fw(w, F_LIMIT)))
    return (ended, late and not ended)


@always_inline
def rl_env_step(e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ENV_STEP. Environment e from its state at i0 by its action at i1: the next state to i2, what is seen of it to i3, the reward to i4, whether the
    episode ended to i5, and whether its time did to i6; i7: the step's number."""
    var ns = fw(w, F_NS)
    var state = w.unsafe_offset(a.i0 + e * (ns + 1))
    var after = w.unsafe_offset(a.i2 + e * (ns + 1))
    var seen = w.unsafe_offset(a.i3 + e * fw(w, F_NO))
    var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
    rl_uniforms(w, RS_ENV, e, a.i7, fw(w, F_NU), uniforms)
    for part in range(2):  # small-loop(the step, then what is seen after it: one site of the evaluator)
        var at = fw(w, F_STEP) if part == 0 else fw(w, F_SEE)
        if at == 0:
            rl_copied(after, ns, seen)
            break
        if part == 0:
            rl_step_loaded(w, own, state, w.unsafe_offset(a.i1 + e * fw(w, F_NA)), uniforms)
        else:
            rl_loaded(w, at, own, after)
        var y = rl_evaluated(w, at, own)
        if part == 0:
            rl_copied(y, ns, after)
            var elapsed = dadd(state[unsafe_offset=ns], D64_ONE)
            after[unsafe_offset=ns] = elapsed
            w[unsafe_offset=a.i4 + e] = y[unsafe_offset=ns]
            var over = rl_over(w, y[unsafe_offset=ns + 1], elapsed)
            w[unsafe_offset=a.i5 + e] = D64_ONE if over[0] else D64_ZERO
            w[unsafe_offset=a.i6 + e] = D64_ONE if over[1] else D64_ZERO
        else:
            rl_copied(y, fw(w, F_NO), seen)


@always_inline
def rl_env_back(e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ENV_BACK. Of the gradients in the next state at i2, in what is seen of it at i3 and in the reward at i4 those in the state, to i5, and in the
    action, to i6; the state at i0, the action at i1, the step's number i7. The step is evaluated, then what is seen after it, evaluated and swept back,
    then the step again and back: its values are the unit's first words each time."""
    var ns = fw(w, F_NS)
    var na = fw(w, F_NA)
    var no = fw(w, F_NO)
    var seeds = own.unsafe_offset(fw(w, F_OWN_O))         # a sweep's seeds: of the step the next state's, the reward's and the end's
    var inputs = seeds.unsafe_offset(max(ns + 2, no))     # the gradients a sweep leaves in its inputs
    var state = w.unsafe_offset(a.i0 + e * (ns + 1))
    var action = w.unsafe_offset(a.i1 + e * na)
    var given = w.unsafe_offset(a.i2 + e * (ns + 1))
    var seen = w.unsafe_offset(a.i3 + e * no)
    var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
    rl_uniforms(w, RS_ENV, e, a.i7, fw(w, F_NU), uniforms)
    var looks = fw(w, F_SEE)
    for part in range(0 if looks != 0 else 2, 3):  # small-loop(the step, what is seen, the step and back: one site of each sweep)
        var at = looks if part == 1 else fw(w, F_STEP)
        if part == 1:
            rl_loaded(w, at, own, inputs)
        else:
            rl_step_loaded(w, own, state, action, uniforms)
        var y = rl_evaluated(w, at, own)
        if part == 0:
            rl_copied(y, ns, inputs)  # (the next state, which the next turn looks at)
            continue
        if part == 1:
            rl_copied(seen, no, seeds)
        else:
            for j in range(ns):  # small-loop(a state's numbers)
                var through = inputs[unsafe_offset=j] if looks != 0 else seen[unsafe_offset=j]
                seeds[unsafe_offset=j] = dadd(through, given[unsafe_offset=j])
            seeds[unsafe_offset=ns] = w[unsafe_offset=a.i4 + e]
            seeds[unsafe_offset=ns + 1] = D64_ZERO
        var adj = rl_swept(w, at, own, seeds, no if part == 1 else ns + 2)
        rl_gathered(w, at, adj, inputs)
    var to = w.unsafe_offset(a.i5 + e * (ns + 1))
    rl_copied(inputs, ns, to)
    to[unsafe_offset=ns] = given[unsafe_offset=ns]
    rl_copied(inputs.unsafe_offset(ns), na, w.unsafe_offset(a.i6 + e * na))
