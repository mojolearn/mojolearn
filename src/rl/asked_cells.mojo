# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT STANDS BETWEEN TWO REPLAYS OF AN ENVIRONMENT'S PROGRAMS: one function a launch (rl/cells.mojo; the driver: rl/asked.mojo). Each does for every
environment what a turn of a walk does (rl/walk_cells.mojo, whose bodies it calls), and lays out what the next replay reads.

THE ROOM of the replays, at F_AT, whose numbers the driver copies to the float32 words the session reads and back (AS_*): the states, the actions and the
next states of all environments; the uniforms; the rewards, the ends, what is seen and the first states that the programs answer; and of the pulls the
seeds and what each leaves. Of a program the session maps over the environments an input is every environment's numbers, one behind another (F_BESIDE 1);
of one it does not, an environment's state, action and next state lie side by side and it is replayed once for each.

A thread an environment. No allocation, no state."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dadd, ddiv, dfma, dfrom_int, dgt, dmul, dneg
from optimize.quad_words import QuadArgs
from rl.agent_cells import rl_sample_words
from rl.env_body import rl_answer, rl_copied, rl_evaluated, rl_gathered, rl_over, rl_swept, rl_uniforms
from rl.policy_cells import of_answer, on_policy, surest, to_env, value_place
from rl.walk_cells import (
    judged_acted, rl_environment, walk_acted, walk_begun, walk_cleared, walk_counted, walk_episode, walk_moved, walk_row, walk_slot, walk_told,
)
from rl.words import (
    ES_RETURN, F_AT, F_BASE, F_BESIDE, F_GAMMA, F_LOSS, F_N, F_NA, F_ND, F_NO, F_NR, F_NS, F_NU, F_OWN_A, F_OWN_O, F_OWN_U, F_PI, F_ROW, F_SEE, F_SEEN,
    RS_ENV, RS_EVAL_ENV, RW, fw,
)

comptime AS_ROWS = 0         # N (2 ns + na): `ask_row`
comptime AS_UNIFORMS = 1     # N max(nu, nr), a step's or a reset's, an environment behind another
comptime AS_EARNED = 2       # N
comptime AS_OVER = 3         # N
comptime AS_SEEN = 4         # N no
comptime AS_FIRST = 5        # N ns
comptime AS_VALUE = 6        # N max(ns, no): the values a pull answers beside, which nothing reads
comptime AS_SEEDS = 7        # N max(ns, no)
comptime AS_PRICES = 8       # N
comptime AS_OF_SEEN = 9      # N ns
comptime AS_OF_EARNED = 10   # as AS_ROWS
comptime AS_OF_STEP = 11     # as AS_ROWS
comptime AS_END = 12

#: the parts of a row
comptime AR_STATE = 0
comptime AR_ACTION = 1
comptime AR_NEXT = 2


@always_inline
def ask_spot(part: Int, n: Int, ns: Int, na: Int, no: Int, uniforms: Int) -> Int:
    """Where a part of the room begins, from its first word: the driver's and the launches' one layout."""
    var most = max(ns, no)
    var wide = 2 * ns + na
    var at = 0
    if part > AS_ROWS:
        at += wide
    if part > AS_UNIFORMS:
        at += uniforms
    if part > AS_EARNED:
        at += 1
    if part > AS_OVER:
        at += 1
    if part > AS_SEEN:
        at += no
    if part > AS_FIRST:
        at += ns
    if part > AS_VALUE:
        at += most
    if part > AS_SEEDS:
        at += most
    if part > AS_PRICES:
        at += 1
    if part > AS_OF_SEEN:
        at += ns
    if part > AS_OF_EARNED:
        at += wide
    if part > AS_OF_STEP:
        at += wide
    return n * at


@always_inline
def ask_at(w: RW, part: Int) -> Int:
    """The word a part of the room begins at."""
    return fw(w, F_AT) + ask_spot(part, fw(w, F_N), fw(w, F_NS), fw(w, F_NA), fw(w, F_NO), max(fw(w, F_NU), fw(w, F_NR)))


@always_inline
def ask_row(w: RW, rows: Int, what: Int, e: Int) -> RW:
    """Environment e's numbers of a part (AR_*) of the rows that begin at `rows`, which lie together in either layout."""
    var ns = fw(w, F_NS)
    var na = fw(w, F_NA)
    var before = 0
    if what > AR_STATE:
        before += ns
    if what > AR_ACTION:
        before += na
    if fw(w, F_BESIDE) == 1:
        return w.unsafe_offset(rows + fw(w, F_N) * before + e * (na if what == AR_ACTION else ns))
    return w.unsafe_offset(rows + e * (2 * ns + na) + before)


@always_inline
def _asked_step(w: RW, kind: Int, e: Int, place: Int, state: RW, action: RW):
    """What the replay of a step reads of environment e: its state, its action and the step's uniforms."""
    rl_copied(state, fw(w, F_NS), ask_row(w, ask_at(w, AS_ROWS), AR_STATE, e))
    rl_copied(action, fw(w, F_NA), ask_row(w, ask_at(w, AS_ROWS), AR_ACTION, e))
    var nu = fw(w, F_NU)
    rl_uniforms(w, kind, e, place, nu, w.unsafe_offset(ask_at(w, AS_UNIFORMS) + e * nu))


@always_inline
def _asked_reset(w: RW, kind: Int, e: Int, place: Int):
    """What the replay of a reset reads."""
    var nr = fw(w, F_NR)
    rl_uniforms(w, kind, e, place, nr, w.unsafe_offset(ask_at(w, AS_UNIFORMS) + e * nr))


@always_inline
def _seen_next(w: RW, e: Int) -> RW:
    """What is seen of the next state the replays answered."""
    if fw(w, F_SEE) == 0:
        return ask_row(w, ask_at(w, AS_ROWS), AR_NEXT, e)
    return w.unsafe_offset(ask_at(w, AS_SEEN) + e * fw(w, F_NO))


@always_inline
def _end_of(w: RW, e: Int) -> D64:
    return w[unsafe_offset=ask_at(w, AS_OVER) + e]


@always_inline
def _earned(w: RW, e: Int) -> D64:
    return w[unsafe_offset=ask_at(w, AS_EARNED) + e]


# ---------------------------------------------------------------- step_env and reset_env


@always_inline
def ask_lay(e: Int, a: QuadArgs, w: RW):
    """RC_ASK_LAY. Environment e's state at i0, rows i1 apart, its action at i2, rows i3 apart, and the uniforms of step i4 of the streams i5. i6 not 0: the
    price of its reward, out of the numbers at i6, i7 apart, for the pulls."""
    _asked_step(w, a.i5, e, a.i4, w.unsafe_offset(a.i0 + e * a.i1), w.unsafe_offset(a.i2 + e * a.i3))
    if a.i6 != 0:
        w[unsafe_offset=ask_at(w, AS_PRICES) + e] = w[unsafe_offset=a.i6 + e * a.i7]


@always_inline
def ask_stepped(e: Int, a: QuadArgs, w: RW):
    """RC_ASK_STEPPED. What step_env answers of environment e, whose state is at i0: the next state to i1, what is seen of it to i2, the reward to i3, the
    two ends to i4 and i5. i6 1: of reset_env, whose states the resets answered: the state to i1, 0 steps behind it, and what is seen to i2."""
    var ns = fw(w, F_NS)
    var no = fw(w, F_NO)
    var after = w.unsafe_offset(a.i1 + e * (ns + 1))
    var seen = w.unsafe_offset(a.i2 + e * no)
    if a.i6 == 1:
        rl_copied(ask_row(w, ask_at(w, AS_ROWS), AR_STATE, e), ns, after)
        after[unsafe_offset=ns] = D64_ZERO
        if fw(w, F_SEE) == 0:
            rl_copied(after, ns, seen)
        else:
            rl_copied(w.unsafe_offset(ask_at(w, AS_SEEN) + e * no), no, seen)
        return
    var elapsed = dadd(w[unsafe_offset=a.i0 + e * (ns + 1) + ns], D64_ONE)
    rl_copied(ask_row(w, ask_at(w, AS_ROWS), AR_NEXT, e), ns, after)
    after[unsafe_offset=ns] = elapsed
    rl_copied(_seen_next(w, e), no, seen)
    w[unsafe_offset=a.i3 + e] = _earned(w, e)
    var over = rl_over(w, _end_of(w, e), elapsed)
    w[unsafe_offset=a.i4 + e] = D64_ONE if over[0] else D64_ZERO
    w[unsafe_offset=a.i5 + e] = D64_ONE if over[1] else D64_ZERO


# ---------------------------------------------------------------- a walk


@always_inline
def ask_begin(e: Int, a: QuadArgs, w: RW):
    """RC_ASK_BEGIN. Before a walk: environment e's sums of the episodes that end in it at 0 and (i0 1) every counter, whether its episode is yet to begin,
    i0, to i1 + e, and the uniforms of the episode that would, of the streams i2. i3 not below 0: the uniforms of episode i3 and nothing else."""
    if a.i3 >= 0:
        _asked_reset(w, a.i2, e, a.i3)
        return
    var state = rl_environment(w, e)
    walk_cleared(w, state, a.i0 == 1)
    w[unsafe_offset=a.i1 + e] = UInt64(a.i0)
    _asked_reset(w, a.i2, e, walk_episode(w, state))


@always_inline
def ask_renew(e: Int, a: QuadArgs, w: RW):
    """RC_ASK_RENEW. Where the flag at i0 + e is 1 the first state the resets answered becomes environment e's (i1 1: nothing is an environment's, and the
    first states are taken as they are); its state is laid out to be looked at, and, where the state is what is seen, seen."""
    var ns = fw(w, F_NS)
    var first = w.unsafe_offset(ask_at(w, AS_FIRST) + e * ns)
    var shown = ask_row(w, ask_at(w, AS_ROWS), AR_STATE, e)
    if a.i1 == 1:
        rl_copied(first, ns, shown)
        return
    var state = rl_environment(w, e)
    if fw(w, a.i0 + e) == 1:
        walk_begun(w, state, first)
    rl_copied(state, ns, shown)
    if fw(w, F_SEE) == 0:
        rl_copied(state, ns, w.unsafe_offset(fw(w, F_SEEN) + e * ns))


@always_inline
def ask_act[KIND: Int](e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ASK_ACT. The action of environment e's step number i0 by what it sees, the head of its row, number i1 + e (of a ring modulo its size), and what
    the step's replays read. i2: the steps of the call before; i3 1: drawn evenly."""
    var no = fw(w, F_NO)
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    var given = chosen.unsafe_offset(1 + max(fw(w, F_NA), fw(w, F_ND)))
    var seen = w.unsafe_offset(fw(w, F_SEEN) + e * no)
    var y = own
    if a.i3 == 0:
        rl_copied(seen, no, own)
        y = rl_evaluated(w, fw(w, F_PI), own)
    walk_acted[KIND](w, y, e, a.i0, a.i2, a.i3 == 1, seen, chosen, given, walk_row(w, walk_slot[KIND](w, a.i1, 0, e)))
    _asked_step(w, RS_ENV, e, a.i0, rl_environment(w, e), given)


@always_inline
def ask_take[KIND: Int](e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ASK_TAKE. What the step's replays answered into environment e and the tail of its row, number i1 + e: whether its next episode begins, to i0 + e,
    and that one's uniforms, of the streams i2."""
    var state = rl_environment(w, e)
    var seen = _seen_next(w, e)
    var reward = _earned(w, e)
    var over = walk_moved(w, state, ask_row(w, ask_at(w, AS_ROWS), AR_NEXT, e), reward, _end_of(w, e))
    comptime if on_policy[KIND]():
        if over[1] and fw(w, F_BASE) == 1:
            # (an episode cut by its time goes on in the value of the state it was cut at)
            rl_copied(seen, fw(w, F_NO), own)
            reward = dfma(w[unsafe_offset=F_GAMMA], rl_evaluated(w, fw(w, F_PI), own)[unsafe_offset=value_place(w)], reward)
    walk_told[KIND](w, walk_row(w, walk_slot[KIND](w, a.i1, 0, e)), reward, over[0], over[1], seen)
    var ends = over[0] or over[1]
    if ends:
        walk_counted(w, state)
    w[unsafe_offset=a.i0 + e] = UInt64(1 if ends else 0)
    _asked_reset(w, a.i2, e, walk_episode(w, state))


# ---------------------------------------------------------------- evaluate_policy


@always_inline
def ask_judge_act[KIND: Int](k: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ASK_JUDGE_ACT. The action of step i0 of episode k by what is seen, the surest one (i1 1) or drawn, and what the step's replays read."""
    var no = fw(w, F_NO)
    var chosen = own.unsafe_offset(fw(w, F_OWN_A))
    var given = chosen.unsafe_offset(1 + max(fw(w, F_NA), fw(w, F_ND)))
    rl_copied(w.unsafe_offset(fw(w, F_SEEN) + k * no), no, own)
    judged_acted[KIND](w, rl_evaluated(w, fw(w, F_PI), own), k, a.i0, a.i1 == 1, chosen, given)
    _asked_step(w, RS_EVAL_ENV, k, a.i0, rl_environment(w, k), given)


@always_inline
def ask_judge_take(k: Int, a: QuadArgs, w: RW):
    """RC_ASK_JUDGE_TAKE. What the step's replays answered into episode k, while it runs (the word at i0 + k is 0): its return to i1 + k, its steps to
    i2 + k. An episode that ended stands still."""
    if fw(w, a.i0 + k) == 1:
        return
    var state = rl_environment(w, k)
    var over = walk_moved(w, state, ask_row(w, ask_at(w, AS_ROWS), AR_NEXT, k), _earned(w, k), _end_of(w, k))
    rl_copied(_seen_next(w, k), fw(w, F_NO), w.unsafe_offset(fw(w, F_SEEN) + k * fw(w, F_NO)))
    w[unsafe_offset=a.i1 + k] = state[unsafe_offset=fw(w, F_NS) + ES_RETURN]
    w[unsafe_offset=a.i2 + k] = dfrom_int(a.i3 + 1)
    w[unsafe_offset=a.i0 + k] = UInt64(1 if over[0] or over[1] else 0)


@always_inline
def ask_left(a: QuadArgs, w: RW):
    """RC_ASK_LEFT. How many of the i1 words at i0 are 0, to i2 as a whole number: the episodes that run."""
    var left = 0
    for k in range(a.i1):  # the episodes
        if fw(w, a.i0 + k) == 0:
            left += 1
    w[unsafe_offset=a.i2] = UInt64(left)


# ---------------------------------------------------------------- the pulls


@always_inline
def ask_sum(e: Int, a: QuadArgs, w: RW):
    """RC_ASK_SUM. The seeds of the dynamics' pull: the gradient in environment e's next state at i0, rows i1 apart (nothing where the word at i2 + e i3, a
    flag of an end, is above 0; i2 0: none is asked), what the reward's pull left in it (i4 1), and that through what is seen of it, which a pull left (i5 1)
    or which stands at i6 (0: none)."""
    var ns = fw(w, F_NS)
    var to = w.unsafe_offset(ask_at(w, AS_SEEDS) + e * ns)
    var cut = False
    if a.i2 != 0:
        cut = dgt(w[unsafe_offset=a.i2 + e * a.i3], D64_ZERO)
    var earned = ask_row(w, ask_at(w, AS_OF_EARNED), AR_NEXT, e)
    for j in range(ns):  # small-loop(a state's numbers)
        var g = D64_ZERO if cut else w[unsafe_offset=a.i0 + e * a.i1 + j]
        if a.i4 == 1:
            g = dadd(g, earned[unsafe_offset=j])
        if a.i5 == 1:
            g = dadd(g, w[unsafe_offset=ask_at(w, AS_OF_SEEN) + e * ns + j])
        elif a.i6 != 0:
            g = dadd(g, w[unsafe_offset=a.i6 + e * ns + j])
        to[unsafe_offset=j] = g


@always_inline
def ask_back(e: Int, a: QuadArgs, w: RW):
    """RC_ASK_BACK. The gradients in environment e's state, to i0, rows i1 apart, and its action, to i2, rows i3 apart: what the pulls of the dynamics and
    of the reward left. i4 not 0: the number behind a state, whose gradient passes on, out of the rows at i4."""
    var ns = fw(w, F_NS)
    for part in range(2):  # small-loop(the state, the action)
        var what = AR_STATE if part == 0 else AR_ACTION
        var of_step = ask_row(w, ask_at(w, AS_OF_STEP), what, e)
        var of_earned = ask_row(w, ask_at(w, AS_OF_EARNED), what, e)
        var to = w.unsafe_offset(a.i0 + e * a.i1 if part == 0 else a.i2 + e * a.i3)
        for j in range(ns if part == 0 else fw(w, F_NA)):  # small-loop(a row's numbers)
            to[unsafe_offset=j] = dadd(of_step[unsafe_offset=j], of_earned[unsafe_offset=j])
    if a.i4 != 0:
        w[unsafe_offset=a.i0 + e * a.i1 + ns] = w[unsafe_offset=a.i4 + e * a.i1 + ns]


# ---------------------------------------------------------------- a walk that is differentiated


@always_inline
def ask_forth[KIND: Int](e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ASK_FORTH. Step i0 of a walk that is differentiated, its row and its sample number i0 N + e: the surest action by what is seen, whose evaluation
    stays in the sample's words, and what the step's replays read, of the streams i1 at place i2. i3 not 0: of an episode that ended (the word at i3 + e is
    1) no step is made: its row says so and its sample's words are 0."""
    var ns = fw(w, F_NS)
    var na = fw(w, F_NA)
    var b = a.i0 * fw(w, F_N) + e
    var row = walk_row(w, b)
    var given = own.unsafe_offset(fw(w, F_OWN_A))
    var state = rl_environment(w, e)
    rl_copied(state, ns, row)
    for j in range(na + 2):  # small-loop(a row's numbers)
        row[unsafe_offset=ns + j] = D64_ZERO
    var runs = a.i3 == 0
    if not runs:
        runs = fw(w, a.i3 + e) == 0
    if runs:
        var eval = rl_sample_words(w, b)
        rl_copied(w.unsafe_offset(fw(w, F_SEEN) + e * fw(w, F_NO)), fw(w, F_NO), eval)
        surest[KIND](w, rl_evaluated(w, fw(w, F_PI), eval), given)
        to_env[KIND](w, given, row.unsafe_offset(ns))
    else:
        row[unsafe_offset=ns + na] = dfrom_int(2)
    _asked_step(w, a.i1, e, a.i2, state, row.unsafe_offset(ns))


@always_inline
def ask_paid(e: Int, a: QuadArgs, w: RW):
    """RC_ASK_PAID. What the replays of step i0 answered: the environment moves on, and the row takes whether the episode ended and the price of its reward.
    i1: the words of the episodes' ends. i2 0: analytic policy gradients: the price -gamma^i0 / N, the word i3 its power, the loss to F_LOSS + e, and the
    uniforms of the next episode, of the streams i4. Else episodes of an evaluation, whose prices stand at i2, and one that ended stands still."""
    var ns = fw(w, F_NS)
    var na = fw(w, F_NA)
    var row = walk_row(w, a.i0 * fw(w, F_N) + e)
    if dgt(row[unsafe_offset=ns + na], D64_ONE):
        return
    var state = rl_environment(w, e)
    var reward = _earned(w, e)
    var over = walk_moved(w, state, ask_row(w, ask_at(w, AS_ROWS), AR_NEXT, e), reward, _end_of(w, e))
    var ends = over[0] or over[1]
    row[unsafe_offset=ns + na] = D64_ONE if ends else D64_ZERO
    w[unsafe_offset=a.i1 + e] = UInt64(1 if ends else 0)
    if a.i2 != 0:
        row[unsafe_offset=ns + na + 1] = w[unsafe_offset=a.i2 + e]
        rl_copied(_seen_next(w, e), fw(w, F_NO), w.unsafe_offset(fw(w, F_SEEN) + e * fw(w, F_NO)))
        return
    var weight = UInt64(a.i3)
    var at = fw(w, F_LOSS) + e
    var before = D64_ZERO if a.i0 == 0 else w[unsafe_offset=at]
    w[unsafe_offset=at] = dfma(dneg(weight), reward, before)
    row[unsafe_offset=ns + na + 1] = ddiv(dneg(weight), dfrom_int(fw(w, F_N)))
    if ends:
        walk_counted(w, state)
    _asked_reset(w, a.i4, e, walk_episode(w, state))


@always_inline
def ask_sweep[KIND: Int](e: Int, a: QuadArgs, w: RW, own: RW):
    """RC_ASK_SWEEP. Back through the policy at step i0: of the gradient in environment e's action at i1 that in what it saw, to i2 + e no; the adjoints of
    the sample's evaluation stay in its words. Of a step that was not made: 0."""
    var no = fw(w, F_NO)
    var b = a.i0 * fw(w, F_N) + e
    var to = w.unsafe_offset(a.i2 + e * no)
    var ended = walk_row(w, b)[unsafe_offset=fw(w, F_NS) + fw(w, F_NA)]
    if dgt(ended, D64_ONE):
        for j in range(no):  # small-loop(an observation's numbers)
            to[unsafe_offset=j] = D64_ZERO
        return
    var at = fw(w, F_PI)
    var eval = rl_sample_words(w, b)
    var seeds = own.unsafe_offset(fw(w, F_OWN_O))
    var count = of_answer[KIND](w, rl_answer(w.unsafe_offset(at), eval), w.unsafe_offset(a.i1 + e * fw(w, F_NA)), seeds)
    rl_gathered(w, at, rl_swept(w, at, eval, seeds, count), to)
