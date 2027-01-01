# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WALKS: an agent's policy and its environment's programs step by step, a thread an environment, in one launch (rl/agent.mojo): the steps that make
transitions, the episodes of evaluate_policy, and the walk that is differentiated, forward and then back through the programs and the policy. A walk's
steps are serial by nature, each from the state before it. An environment whose programs are replayed walks by rl/asked_cells.mojo's launches instead,
which call the same bodies.

TURNS. Each evaluation is a turn of one loop, which says what is evaluated next by what the one before left (rl/env_body.mojo ONE SITE). No allocation, no
state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dfma, dfrom_int, dgt, dmul, dneg, dto_int
from optimize.quad_words import QuadArgs
from rl.agent_cells import rl_sample_words
from rl.env_body import (
    rl_answer, rl_copied, rl_epsilon, rl_evaluated, rl_gathered, rl_loaded, rl_over, rl_step_loaded, rl_swept, rl_uniforms,
)
from rl.policy_cells import drawn, evenly, log_prob, of_answer, on_policy, surest, to_env, value_place
from rl.words import (
    AK_APG, ES_ELAPSED, ES_ENDED, ES_EPISODE, ES_RETURN, ES_RETURNS, ES_WORDS, F_BASE, F_CAP, F_ENVS, F_ENVW, F_ES, F_GAMMA, F_LOSS, F_N, F_NA, F_ND, F_NO,
    F_NR, F_NS, F_NU, F_OWN_A, F_OWN_O, F_OWN_U, F_PI, F_PRIOR, F_RESET, F_ROW, F_ROWS, F_SCR, F_SCW, F_SEE, F_STEP, F_TOP, RS_ACT, RS_ENV, RS_EVAL, RS_EVAL_ACT,
    RS_EVAL_ENV, RS_EVAL_GAUSS, RS_GAUSS, RS_RESET, RW, fw,
)

# what a turn evaluates
comptime TURN_SEE = 0        # the observation of the state
comptime TURN_ACT = 1        # the policy in it
comptime TURN_STEP = 2       # the step
comptime TURN_CUT = 3        # the policy's value where the time ended an episode
comptime TURN_BEGIN = 4      # an episode's first state
comptime TURN_LAST = 5       # the value behind a rollout
comptime TURN_STEP_BACK = 6  # the step again, and back through it
comptime TURN_ACT_BACK = 7   # back through the policy
comptime TURN_SEE_BACK = 8   # the observation again, and back through it
comptime TURN_OVER = 9


# ---------------------------------------------------------------- what a turn does, for the walks here and the replayed ones


@always_inline
def walk_row(w: RW, slot: Int) -> RW:
    return w.unsafe_offset(fw(w, F_ROWS) + slot * fw(w, F_ROW))


@always_inline
def walk_slot[KIND: Int](w: RW, first: Int, t: Int, e: Int) -> Int:
    """The row of environment e's step t of a walk whose rows begin at number `first`: of a ring modulo its size."""
    var slot = first + t * fw(w, F_N) + e
    comptime if on_policy[KIND]():
        return slot
    else:
        return slot % fw(w, F_CAP)


@always_inline
def walk_acted[KIND: Int](w: RW, y: RW, e: Int, place: Int, before: Int, even: Bool, seen: RW, chosen: RW, given: RW, row: RW):
    """The policy's answer y for what is seen: the action of environment e's step `place`, drawn (`even`: each as likely; `before`: the steps of the call
    so far, for DQN's exploration), and the head of its row; what the environment is given for it to `given`."""
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    rl_copied(seen, no, row)
    if even:
        evenly[KIND](w, RS_ACT, RS_GAUSS, e, place, chosen)
    else:
        drawn[KIND](w, y, RS_ACT, RS_GAUSS, e, place, rl_epsilon(w, before), chosen)
        comptime if on_policy[KIND]():
            row[unsafe_offset=no + na + 2] = y[unsafe_offset=value_place(w)]
            row[unsafe_offset=no + na + 3] = log_prob(w, y, chosen)
    rl_copied(chosen, na, row.unsafe_offset(no))
    to_env[KIND](w, chosen, given)


@always_inline
def walk_moved(w: RW, state: RW, after: RW, reward: D64, end: D64) -> Tuple[Bool, Bool]:
    """A step's answer into an environment's numbers: its state and its counters move on. Whether the episode ended, and whether its time ended it."""
    var ns = fw(w, F_NS)
    rl_copied(after, ns, state)
    var counters = state.unsafe_offset(ns)
    var elapsed = dadd(counters[unsafe_offset=ES_ELAPSED], D64_ONE)
    counters[unsafe_offset=ES_ELAPSED] = elapsed
    counters[unsafe_offset=ES_RETURN] = dadd(counters[unsafe_offset=ES_RETURN], reward)
    return rl_over(w, end, elapsed)


@always_inline
def walk_told[KIND: Int](w: RW, row: RW, reward: D64, ended: Bool, late: Bool, seen: RW):
    """The tail of a step's row; `seen`: after it. A ring's row tells an end from a cut: what follows a cut counts on."""
    var no = fw(w, F_NO)
    var tail = row.unsafe_offset(no + fw(w, F_NA))
    tail[unsafe_offset=0] = reward
    comptime if on_policy[KIND]():
        tail[unsafe_offset=1] = D64_ONE if ended or late else D64_ZERO
    else:
        tail[unsafe_offset=1] = D64_ONE if ended else D64_ZERO
        rl_copied(seen, no, tail.unsafe_offset(2))
        if fw(w, F_PRIOR) == 1:
            row[unsafe_offset=fw(w, F_ROW) - 1] = w[unsafe_offset=fw(w, F_TOP)]


@always_inline
def walk_counted(w: RW, state: RW):
    """The episode that ended, and its return, in the sums of the call."""
    var counters = state.unsafe_offset(fw(w, F_NS))
    counters[unsafe_offset=ES_ENDED] = dadd(counters[unsafe_offset=ES_ENDED], D64_ONE)
    counters[unsafe_offset=ES_RETURNS] = dadd(counters[unsafe_offset=ES_RETURNS], counters[unsafe_offset=ES_RETURN])


@always_inline
def walk_begun(w: RW, state: RW, first: RW):
    """The next episode's first state."""
    var ns = fw(w, F_NS)
    var counters = state.unsafe_offset(ns)
    rl_copied(first, ns, state)
    counters[unsafe_offset=ES_EPISODE] = dadd(counters[unsafe_offset=ES_EPISODE], D64_ONE)
    counters[unsafe_offset=ES_ELAPSED] = D64_ZERO
    counters[unsafe_offset=ES_RETURN] = D64_ZERO


@always_inline
def walk_episode(w: RW, state: RW) -> Int:
    """The number of an environment's next episode."""
    return dto_int(state[unsafe_offset=fw(w, F_NS) + ES_EPISODE])


@always_inline
def walk_cleared(w: RW, state: RW, all: Bool):
    """Before a call's first walk an environment's sums of the episodes that end in it at 0; `all`: every counter."""
    var counters = state.unsafe_offset(fw(w, F_NS))
    counters[unsafe_offset=ES_ENDED] = D64_ZERO
    counters[unsafe_offset=ES_RETURNS] = D64_ZERO
    if all:
        counters[unsafe_offset=ES_ELAPSED] = D64_ZERO
        counters[unsafe_offset=ES_RETURN] = D64_ZERO
        counters[unsafe_offset=ES_EPISODE] = D64_ZERO


@always_inline
def rl_environment(w: RW, e: Int) -> RW:
    """Environment e's state and counters."""
    return w.unsafe_offset(fw(w, F_ES) + e * (fw(w, F_NS) + ES_WORDS))


# ---------------------------------------------------------------- the launches


@always_inline
def rl_start(e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_START. Before a call's first walk: environment e's sums of the episodes that end in it at 0, and (i0 1) its first episode begun."""
    var state = rl_environment(w, e)
    walk_cleared(w, state, a.i0 == 1)
    if a.i0 == 1:
        var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
        rl_uniforms(w, RS_RESET, e, 0, fw(w, F_NR), uniforms)
        rl_loaded(w, fw(w, F_RESET), own, uniforms)
        walk_begun(w, state, rl_evaluated(w, fw(w, F_RESET), own))


@always_inline
def rl_walk[KIND: Int](e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_WALK. i1 steps of environment e, the first of them its step number i0, into the rows from number i2 on, one environment behind another (of a ring
    modulo its size). i3: the steps of the call before these, for DQN's exploration; i4 1: every action is drawn evenly; i5: where a rollout's values
    behind its last step go."""
    var ns = fw(w, F_NS)
    var no = fw(w, F_NO)
    var n = fw(w, F_N)
    var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    var given = chosen.unsafe_offset(1 + max(fw(w, F_NA), fw(w, F_ND)))
    var seen = own.unsafe_offset(fw(w, F_OWN_O))
    var state = rl_environment(w, e)
    var turn = TURN_SEE
    var t = 0
    var reward = D64_ZERO
    var ended = False
    var late = False
    var stepped = False    # a step was made and its row is not closed
    while turn != TURN_OVER:  # the evaluations
        var at = 0
        if turn == TURN_SEE:
            at = fw(w, F_SEE)
            if at != 0:
                rl_loaded(w, at, own, state)
        elif turn == TURN_STEP:
            at = fw(w, F_STEP)
            rl_uniforms(w, RS_ENV, e, a.i0 + t, fw(w, F_NU), uniforms)
            rl_step_loaded(w, own, state, given, uniforms)
        elif turn == TURN_BEGIN:
            at = fw(w, F_RESET)
            rl_uniforms(w, RS_RESET, e, walk_episode(w, state), fw(w, F_NR), uniforms)
            rl_loaded(w, at, own, uniforms)
        elif turn != TURN_ACT or a.i4 == 0:  # (an action that is drawn evenly asks no network)
            at = fw(w, F_PI)
            rl_copied(seen, no, own)
        var y = own
        if at != 0:
            y = rl_evaluated(w, at, own)
        var closes = False
        if turn == TURN_SEE:
            if at == 0:
                rl_copied(state, no, seen)
            else:
                rl_copied(y, no, seen)
            turn = TURN_ACT if t < a.i1 else TURN_LAST
            if stepped:
                comptime if on_policy[KIND]():
                    closes = not late or fw(w, F_BASE) == 0
                    turn = TURN_CUT
                else:
                    closes = True
        elif turn == TURN_ACT:
            walk_acted[KIND](w, y, e, a.i0 + t, a.i3 + t * n, a.i4 == 1, seen, chosen, given, walk_row(w, walk_slot[KIND](w, a.i2, t, e)))
            turn = TURN_STEP
        elif turn == TURN_STEP:
            reward = y[unsafe_offset=ns]
            var over = walk_moved(w, state, y, reward, y[unsafe_offset=ns + 1])
            ended = over[0]
            late = over[1]
            stepped = True
            turn = TURN_SEE
        elif turn == TURN_CUT:
            # (an episode cut by its time goes on in the value of the state it was cut at)
            reward = dfma(w[unsafe_offset=F_GAMMA], y[unsafe_offset=value_place(w)], reward)
            closes = True
        elif turn == TURN_BEGIN:
            walk_begun(w, state, y)
            turn = TURN_SEE
        else:  # TURN_LAST
            w[unsafe_offset=a.i5 + e] = y[unsafe_offset=value_place(w)]
            turn = TURN_OVER
        if closes:
            walk_told[KIND](w, walk_row(w, walk_slot[KIND](w, a.i2, t, e)), reward, ended, late, seen)
            stepped = False
            t += 1
            turn = TURN_ACT if t < a.i1 else TURN_LAST
            if ended or late:
                walk_counted(w, state)
                turn = TURN_BEGIN
        comptime if not on_policy[KIND]():
            if turn == TURN_LAST:
                turn = TURN_OVER  # (a ring needs no value behind the walk)


@always_inline
def rl_ended(a: QuadArgs, w: RW):
    """RC_ENDED. The episodes that ended in the call and the sum of their returns, over the environments, to i0 and i0 + 1."""
    var ended = D64_ZERO
    var returns = D64_ZERO
    for e in range(fw(w, F_N)):  # the environments
        var counters = rl_environment(w, e).unsafe_offset(fw(w, F_NS))
        ended = dadd(ended, counters[unsafe_offset=ES_ENDED])
        returns = dadd(returns, counters[unsafe_offset=ES_RETURNS])
    w[unsafe_offset=a.i0] = ended
    w[unsafe_offset=a.i0 + 1] = returns


@always_inline
def rl_episode[KIND: Int](k: Int, a: QuadArgs, w: RW, own: RW):
    """RC_EPISODE. Episode k of evaluate_policy, from its own first state to its end or i1 steps: its return to i0 + k, its length to i2 + k; i3 1: by the
    surest actions. The episode's numbers stand at i4, ns + ES_WORDS each."""
    var ns = fw(w, F_NS)
    var no = fw(w, F_NO)
    var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    var given = chosen.unsafe_offset(1 + max(fw(w, F_NA), fw(w, F_ND)))
    var seen = own.unsafe_offset(fw(w, F_OWN_O))
    var state = w.unsafe_offset(a.i4 + k * (ns + ES_WORDS))
    walk_cleared(w, state, True)
    var turn = TURN_BEGIN
    var t = 0
    while turn != TURN_OVER:  # the evaluations
        var at: Int
        if turn == TURN_BEGIN:
            at = fw(w, F_RESET)
            rl_uniforms(w, RS_EVAL, k, 0, fw(w, F_NR), uniforms)
            rl_loaded(w, at, own, uniforms)
        elif turn == TURN_SEE:
            at = fw(w, F_SEE)
            if at != 0:
                rl_loaded(w, at, own, state)
        elif turn == TURN_ACT:
            at = fw(w, F_PI)
            rl_copied(seen, no, own)
        else:
            at = fw(w, F_STEP)
            rl_uniforms(w, RS_EVAL_ENV, k, t, fw(w, F_NU), uniforms)
            rl_step_loaded(w, own, state, given, uniforms)
        var y = own
        if at != 0:
            y = rl_evaluated(w, at, own)
        if turn == TURN_BEGIN:
            walk_begun(w, state, y)
            turn = TURN_SEE
        elif turn == TURN_SEE:
            if at == 0:
                rl_copied(state, no, seen)
            else:
                rl_copied(y, no, seen)
            turn = TURN_ACT
        elif turn == TURN_ACT:
            judged_acted[KIND](w, y, k, t, a.i3 == 1, chosen, given)
            turn = TURN_STEP
        else:
            var over = walk_moved(w, state, y, y[unsafe_offset=ns], y[unsafe_offset=ns + 1])
            t += 1
            turn = TURN_OVER if over[0] or over[1] or t >= a.i1 else TURN_SEE
    w[unsafe_offset=a.i0 + k] = state[unsafe_offset=ns + ES_RETURN]
    w[unsafe_offset=a.i2 + k] = dfrom_int(t)


@always_inline
def judged_acted[KIND: Int](w: RW, y: RW, k: Int, t: Int, sure: Bool, chosen: RW, given: RW):
    """The action of step t of episode k of an evaluation, and what the environment is given for it."""
    if sure:
        surest[KIND](w, y, chosen)
    else:
        drawn[KIND](w, y, RS_EVAL_ACT, RS_EVAL_GAUSS, k, t, rl_epsilon(w, 0), chosen)
    to_env[KIND](w, chosen, given)


# ---------------------------------------------------------------- through the environment


@always_inline
def rl_prices(k: Int, a: QuadArgs, w: RW):
    """RC_PRICES. What a reward of episode k of i0 weighs in the number whose gradients in the mean return, the returns' standard deviation and episode k's
    own return stand at i1, i2 and i3 + k (0: none), by the returns at i4 and their mean and deviation at i5: to i6 + k. Of equal returns the deviation
    does not move."""
    var price = D64_ZERO
    if a.i1 != 0:
        price = ddiv(w[unsafe_offset=a.i1], dfrom_int(a.i0))
    if a.i2 != 0 and dgt(w[unsafe_offset=a.i5 + 1], D64_ZERO):
        var off = dadd(w[unsafe_offset=a.i4 + k], dneg(w[unsafe_offset=a.i5]))
        price = dfma(w[unsafe_offset=a.i2], ddiv(off, dmul(dfrom_int(a.i0), w[unsafe_offset=a.i5 + 1])), price)
    if a.i3 != 0:
        price = dadd(price, w[unsafe_offset=a.i3 + k])
    w[unsafe_offset=a.i6 + k] = price


@always_inline
def rl_through[KIND: Int, JUDGED: Bool](e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_THROUGH and RC_THROUGH_JUDGED. i1 steps forward, each one's state, action and price kept in a row, and back through the environment's programs and
    the policy, the last step first. The adjoints of the policy's evaluations are left in the samples' words, t N + e.
    Analytic policy gradients: environment e from where it stands, its first step number i0, the price of a reward -gamma^t / N, the loss to F_LOSS + e; an
    episode that ends is followed by the next, and nothing passes back over its end.
    JUDGED: episode e of evaluate_policy by the surest actions, its numbers at i4, the price the one at i6 + e; behind its end no step is made, and the
    words of the samples that are not made are 0 before the launch."""
    var ns = fw(w, F_NS)
    var no = fw(w, F_NO)
    var na = fw(w, F_NA)
    var n = fw(w, F_N)
    var uniforms = own.unsafe_offset(fw(w, F_OWN_U))
    var given = own.unsafe_offset(fw(w, F_OWN_A))             # an action
    var turned = own.unsafe_offset(fw(w, F_OWN_O))            # the gradients a sweep leaves in its inputs
    var of_state = turned.unsafe_offset(max(no, ns + na + fw(w, F_NU)))
    var seeds = of_state.unsafe_offset(ns)
    var scr = w.unsafe_offset(fw(w, F_ENVS) + e * fw(w, F_ENVW))
    var state: RW
    var turn = TURN_SEE
    comptime if JUDGED:
        state = w.unsafe_offset(a.i4 + e * (ns + ES_WORDS))
        walk_cleared(w, state, True)
        turn = TURN_BEGIN
    else:
        state = rl_environment(w, e)
    var loss = D64_ZERO
    var weight = D64_ONE
    var t = 0
    while turn != TURN_OVER:  # the evaluations, the forward ones and then those that go back
        var b = t * n + e
        var row = walk_row(w, b)
        var eval = rl_sample_words(w, b)
        var policy = turn == TURN_ACT or turn == TURN_ACT_BACK
        var at: Int
        if policy:
            at = fw(w, F_PI)
        elif turn == TURN_SEE or turn == TURN_SEE_BACK:
            at = fw(w, F_SEE)
            if at != 0:
                if turn == TURN_SEE:
                    rl_loaded(w, at, scr, state)
                else:
                    rl_loaded(w, at, scr, row)
        elif turn == TURN_BEGIN:
            at = fw(w, F_RESET)
            comptime if JUDGED:
                rl_uniforms(w, RS_EVAL, e, 0, fw(w, F_NR), uniforms)
            else:
                rl_uniforms(w, RS_RESET, e, walk_episode(w, state), fw(w, F_NR), uniforms)
            rl_loaded(w, at, scr, uniforms)
        else:
            at = fw(w, F_STEP)
            comptime if JUDGED:
                rl_uniforms(w, RS_EVAL_ENV, e, t, fw(w, F_NU), uniforms)
            else:
                rl_uniforms(w, RS_ENV, e, a.i0 + t, fw(w, F_NU), uniforms)
            rl_step_loaded(w, scr, row, row.unsafe_offset(ns), uniforms)
        # (a place is chosen, never a pointer: usermodel/eval.mojo `um_ref`'s rule)
        var words = w.unsafe_offset(fw(w, F_SCR) + b * fw(w, F_SCW) if policy else fw(w, F_ENVS) + e * fw(w, F_ENVW))
        if at != 0 and turn != TURN_ACT_BACK:
            _ = rl_evaluated(w, at, words)
        if turn >= TURN_STEP_BACK and at != 0:
            var count = ns + 2
            if turn == TURN_STEP_BACK:
                # (an end passes nothing back from the episode behind it)
                var over = dgt(row[unsafe_offset=ns + na], D64_ZERO)
                for j in range(ns):  # small-loop(a state's numbers)
                    seeds[unsafe_offset=j] = D64_ZERO if over else of_state[unsafe_offset=j]
                seeds[unsafe_offset=ns] = row[unsafe_offset=ns + na + 1]
                seeds[unsafe_offset=ns + 1] = D64_ZERO
            elif turn == TURN_ACT_BACK:
                count = of_answer[KIND](w, rl_answer(w.unsafe_offset(at), eval), turned.unsafe_offset(ns), seeds)
            else:
                count = no
                rl_copied(turned, no, seeds)
            rl_gathered(w, at, rl_swept(w, at, words, seeds, count), turned)
        var backs = False
        if turn == TURN_BEGIN:
            walk_begun(w, state, rl_answer(w.unsafe_offset(at), scr))
            turn = TURN_SEE
            backs = t >= a.i1
        elif turn == TURN_SEE:
            if at == 0:
                rl_copied(state, no, eval)
            else:
                rl_copied(rl_answer(w.unsafe_offset(at), scr), no, eval)
            turn = TURN_ACT
        elif turn == TURN_ACT:
            rl_copied(state, ns, row)
            surest[KIND](w, rl_answer(w.unsafe_offset(at), eval), given)
            to_env[KIND](w, given, row.unsafe_offset(ns))
            turn = TURN_STEP
        elif turn == TURN_STEP:
            var made = rl_answer(w.unsafe_offset(at), scr)
            var over = walk_moved(w, state, made, made[unsafe_offset=ns], made[unsafe_offset=ns + 1])
            row[unsafe_offset=ns + na] = D64_ONE if over[0] or over[1] else D64_ZERO
            comptime if JUDGED:
                row[unsafe_offset=ns + na + 1] = w[unsafe_offset=a.i6 + e]
            else:
                loss = dfma(dneg(weight), made[unsafe_offset=ns], loss)
                row[unsafe_offset=ns + na + 1] = ddiv(dneg(weight), dfrom_int(n))
                weight = dmul(weight, w[unsafe_offset=F_GAMMA])
            t += 1
            turn = TURN_SEE
            backs = t >= a.i1
            if over[0] or over[1]:
                comptime if JUDGED:
                    backs = True
                else:
                    walk_counted(w, state)
                    turn = TURN_BEGIN
                    backs = False
        elif turn == TURN_STEP_BACK:
            rl_copied(turned, ns, of_state)
            turn = TURN_ACT_BACK
        elif turn == TURN_ACT_BACK and fw(w, F_SEE) != 0:
            turn = TURN_SEE_BACK
        else:
            # what is seen of the state carries the policy's part back to it
            for j in range(ns):  # small-loop(a state's numbers)
                of_state[unsafe_offset=j] = dadd(of_state[unsafe_offset=j], turned[unsafe_offset=j])
            turn = TURN_STEP_BACK
            t -= 1
            if t < 0:
                turn = TURN_OVER
        if backs:
            for j in range(ns):  # small-loop(a state's numbers)
                of_state[unsafe_offset=j] = D64_ZERO
            turn = TURN_STEP_BACK
            t -= 1
    comptime if not JUDGED:
        w[unsafe_offset=fw(w, F_LOSS) + e] = loss
