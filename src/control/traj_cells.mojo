# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TRAJECTORY OPTIMIZATION, A STEP AT A TIME (lane w1296): `trajectory_item`, the steps CT_* (control/words.mojo) that control/traj_run.mojo runs
on this library's column (control/traj_body.mojo), one body for the host and every GPU. The mathematics is in docs/families/control.md.

  minimize   sum over t < T of l(x_t, u_t, a_t)  +  e(x_T, a_T)     over u,  x_(t+1) = f(x_t, u_t, a_t),  lo <= u_t <= hi

AN ITERATION. Every stage's derivatives at once, a thread a stage (CT_JACOBIAN, CT_SECOND); the Riccati sweep, a thread a problem
(CT_SWEEP; control/stage_solve.mojo); every step length at once, a thread a problem and length (CT_ROLL); the longest one that lowers the cost
enough is taken (CT_PICK). iLQR leaves out the dynamics' second derivatives; DDP adds them weighed by the value function's gradient
behind the stage (CT_VALUES, then CT_SECOND with CK_DYNAMICS, a stage at a time).

MULTIPLE SHOOTING (Bock and Plitt 1984; the sweep and the roll of Giftthaler and others 2018 and Mastalli and others 2020). The states are
unknowns beside the controls: a plan may start with stages that do not join, d_t = f(x_t, u_t) - x_(t+1) their gaps, from states that are given
or from the first one held, so no first trajectory is rolled out and none can run away. Every stage's gap is made at once with its cost. The sweep
takes the gaps as part of the linear plant, a step of length s leaves the share 1 - s of them, and the lengths are judged by the cost and the
gaps together (`joined`, `_sweep`, `_pick`: GAPS). A solution has no gap, and is the same as iLQR's.

THE GRADIENT, by the implicit function theorem at the solution (Amos and others 2018, with the dynamics' second derivatives): the stationary
point's own linear system, whose matrix is the Lagrangian's second derivative (CT_COSTATE, CT_SECOND with CK_DYNAMICS), solved for the gradient
given by one more sweep with the controls at their bounds held (CT_ADJOINT, CT_FORWARD), and its product with the mixed second derivatives
in args (CT_PARTS, summed by CT_SUBTOTAL and CT_TOTAL). What the adjoint leaves in a held control's row is the gradient in its bound (CT_BOUNDS). A
gradient given in the plan's cost is one in its states and controls, the cost's own slopes (CT_PRICED), and args' own slope beside it.

THE CLOSED LOOP. The plan's first control is applied to the plan's own dynamics, so the next state is the plan's second one (CT_KEEP); its
gradient goes back a step at a time (CT_REACH, the step's own adjoint, CT_CARRY).

THE NUMBERS are float64 in 64-bit words, the programs' too (usermodel/eval.mojo in its 64-bit form). An item writes words that no other item of
its step reads. No launch, no allocation, no state. UNSAFE MEMORY OPERATIONS: offsets inside the call's two arrays, the family's form."""
from std.memory import bitcast
from control.stage_solve import HP, WP, dot_from, stage_slots, stage_solve, stage_value
from control.words import (
    CF_STANDS, CH_LOWER, CH_UPPER, CI_GIVEN, CT_BOUNDS, CT_PICK_GAPS, CT_PRICED, CT_ROLL_GAPS, CT_SWEEP_GAPS, CW_GAP, CW_PRICE, CW_PUSH, CW_TOLL,
    CI_B, CI_BOUNDED, CI_FAILED, CI_HELD, CI_K, CI_M, CI_N, CI_ROWS, CI_STATE, CI_STEPS, CI_T, CI_TRIES, CI_TURNS, CK_COST, CK_DYNAMICS, CK_END,
    CM_EPS, CM_LARGEST, CM_MU, CM_SLOPE, CM_WORDS, CS_CROSSED, CS_DONE, CS_RUNNING, CS_STUCK, CS_WILD, CT_ADJOINT, CT_CARRY, CT_COPY, CT_COSTATE, CT_FILL,
    CT_FORWARD, CT_JACOBIAN, CT_KEEP, CT_NARROW, CT_PARTS, CT_PICK, CT_REACH, CT_RECALL, CT_ROLL, CT_SECOND, CT_SUBTOTAL, CT_SWEEP, CT_TOTAL,
    CT_VALUES, CT_WEAVE, CT_WIDEN, CW_ALPHA, CW_ARGS, CW_ASK, CW_BAR, CW_CARRY, CW_CU, CW_CUBAR, CW_CX, CW_CXBAR, CW_DL, CW_DZ, CW_E, CW_F, CW_FZ, CW_G,
    CW_GAIN, CW_H, CW_HI, CW_J, CW_JA, CW_L, CW_LAM, CW_LO, CW_MOOD, CW_PART, CW_PU, CW_PX, CW_SCRATCH, CW_SUB, CW_U, CW_UA, CW_VALUE, CW_X,
    CW_X0, CW_XA,
)
from core.d64_words import (
    D64, D64_INF, D64_ONE, D64_ZERO, dabs, dadd, dcanon, ddiv, dfma, dfrom_f32, dgt, dle, dlt, dmul, dsub, dto_f32, dw,
)
from core.step_run import StepInts
from usermodel.eval import (
    um_adjoints_zeroed, um_backward, um_forward, um_header, um_hessian_product, um_jacobian_column, um_load_three, um_read_inputs, um_ref,
)
from usermodel.words import UH_D, UH_OUT, UH_OUTN, UH_SLOTS

comptime _W = DType.uint64
comptime _MU_FIRST = dw(1.0e-6)
comptime _MU_MOST = dw(1.0e10)
comptime _TEN = dw(10.0)
comptime _TENTH = dw(0.1)
comptime _ENOUGH = dw(1.0e-4)     # Armijo's share of the predicted change
comptime _HALF = dw(0.5)
comptime _TWICE = dw(2.0)


@always_inline
def ci(h: HP, k: Int) -> Int:
    return Int(h[unsafe_offset=k])


@always_inline
def _copied(w: WP, src: Int, dst: Int, count: Int):
    """`count` words from `src` on to `dst` on, ascending: the places are read from the description once, not once a word."""
    for k in range(count):  # the words
        w[unsafe_offset=dst + k] = w[unsafe_offset=src + k]


@always_inline
def asked_of(h: HP, every: Int, problem: Int) -> Bool:
    """Whether a launch of derivatives makes this problem's: at every problem (`every`), or where the optimization goes on and the plan moved since
    they were last made (`_pick`)."""
    return every != 0 or (ci(h, ci(h, CI_STATE) + problem) == CS_RUNNING and ci(h, ci(h, CI_FAILED) + problem) != CF_STANDS)


@always_inline
def args_at(h: HP, step: Int, stage: Int) -> Int:
    """The word args' numbers of a stage begin at: the row of its time, the last one held past the end."""
    var row = step + stage
    var last = ci(h, CI_ROWS) - 1
    if row > last:
        row = last
    return ci(h, CW_ARGS) + row * ci(h, CI_K)


@always_inline
def load_point(plan: WP, scr: WP, w: WP, x: Int, n: Int, u: Int, m: Int, args: Int):
    """A program's inputs in its order: the n numbers of the state, the m of the control, then args'."""
    um_load_three[_W](plan, scr, w.unsafe_offset(x), n, w.unsafe_offset(u), m, w.unsafe_offset(args))


@always_inline
def program_of(h: HP, kind: Int) -> Int:
    if kind == CK_COST:
        return ci(h, CW_L)
    return ci(h, CW_E) if kind == CK_END else ci(h, CW_F)


@always_inline
def aim(h: HP, w: WP, problem: Int, run: Int, t: Int, scale: D64, first: Bool):
    """The control of stage t of trajectory `run` into its place: u + scale k + K (x - x of the plan), inside the bounds; `first`: u alone."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var stage = problem * T + t
    var x = ci(h, CW_XA) + (run * (T + 1) + t) * n
    var old = ci(h, CW_X) + (problem * (T + 1) + t) * n
    var u = ci(h, CW_U) + stage * m
    var to = ci(h, CW_UA) + (run * T + t) * m
    for a in range(m):  # small-loop(the controls)
        var v = w[unsafe_offset=u + a]
        if not first:
            var gain = ci(h, CW_GAIN) + (stage * m + a) * (1 + n)
            v = dfma(scale, w[unsafe_offset=gain], v)
            for c in range(n):  # the states
                v = dfma(w[unsafe_offset=gain + 1 + c], dsub(w[unsafe_offset=x + c], w[unsafe_offset=old + c]), v)
        if ci(h, CI_BOUNDED) != 0:
            var low = w[unsafe_offset=ci(h, CW_LO) + t * m + a]
            var high = w[unsafe_offset=ci(h, CW_HI) + t * m + a]
            if dlt(v, low):
                v = low
            if dgt(v, high):
                v = high
        w[unsafe_offset=to + a] = v


@always_inline
def start_run(h: HP, w: WP, problem: Int, run: Int):
    """Trajectory `run` stands at the problem's first state, its cost 0."""
    var n = ci(h, CI_N)
    var to = ci(h, CW_XA) + run * (ci(h, CI_T) + 1) * n
    var src = ci(h, CW_X0) + problem * n
    for c in range(n):  # the states
        w[unsafe_offset=to + c] = w[unsafe_offset=src + c]
    w[unsafe_offset=ci(h, CW_JA) + run] = D64_ZERO


@always_inline
def roll_places(t: Int, q: StepInts, h: HP, mut problem: Int, mut run: Int, mut scale: D64, w: WP) -> Bool:
    """The problem, the trajectory and the step length of unit t of a launch of tries; False: nothing is tried of it."""
    var tries = ci(h, CI_TRIES)
    var first = q.a4 != 0
    problem = t if first else t // tries
    run = t * tries if first else t
    scale = D64_ZERO if first else w[unsafe_offset=ci(h, CW_ALPHA) + (t - problem * tries)]
    return first or (ci(h, ci(h, CI_STATE) + problem) == CS_RUNNING and ci(h, ci(h, CI_FAILED) + problem) == 0)


@always_inline
def joined(h: HP, w: WP, problem: Int, stage: Int, c: Int, step: Int, first: Bool, scale: D64, made: D64) -> D64:
    """Number c of the state behind a stage in a plan by multiple shooting, `made` what the plant makes of the stage. `first`: the state the plan
    starts with there, and the gap between the two is kept. Else the gap less the share that the step length closes: f(x, u) - (1 - scale) d, so
    that a whole step leaves none, and what is left is that share of the old gap."""
    var n = ci(h, CI_N)
    var gap = ci(h, CW_GAP) + (problem * ci(h, CI_T) + stage) * n + c
    if first:
        var start = ci(h, CW_X) + (problem * (ci(h, CI_T) + 1) + stage + 1) * n + c
        if ci(h, CI_GIVEN) == 0 and step == 0:  # (no states were given: the first one stands at every stage)
            start = ci(h, CW_X0) + problem * n + c
        var state = w[unsafe_offset=start]
        w[unsafe_offset=gap] = dsub(made, state)
        return state
    return dfma(dsub(scale, D64_ONE), w[unsafe_offset=gap], made)


@always_inline
def _roll[GAPS: Bool = False](t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """Stages a2 .. a3 of one trajectory: the control, the cost's share and the next state; behind the last stage the terminal cost."""
    var problem = 0
    var run = 0
    var scale = D64_ZERO
    if not roll_places(t, q, h, problem, run, scale, w):
        return
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var cost = ci(h, CW_JA) + run
    if q.a2 == 0:
        start_run(h, w, problem, run)
    var states = ci(h, CW_XA) + run * (T + 1) * n
    var controls = ci(h, CW_UA) + run * T * m
    for stage in range(q.a2, q.a3 + 2):  # driver-loop: over the stages, each from the one before
        var ends = stage == q.a3 + 1
        if ends and stage != T:
            break
        if not ends:
            aim(h, w, problem, run, stage, scale, q.a4 != 0)
        for part in range(2):  # small-loop(the stage's cost, then its dynamics: one site of the evaluator)
            var kind = CK_END if ends else (CK_COST if part == 0 else CK_DYNAMICS)
            var plan_at = program_of(h, kind)
            if plan_at < 0 or (ends and part == 1):
                continue
            var plan = w.unsafe_offset(plan_at)
            load_point(plan, scr, w, states + stage * n, n, controls + stage * m, 0 if ends else m, args_at(h, q.a1, stage))
            um_forward[_W](plan, scr)
            var answer = um_ref[_W](plan, scr, um_header[_W](plan, UH_OUT))
            if kind == CK_DYNAMICS:
                for c in range(n):  # the states
                    comptime if GAPS:
                        w[unsafe_offset=states + (stage + 1) * n + c] = joined(h, w, problem, stage, c, q.a1, q.a4 != 0, scale,
                                                                               answer[unsafe_offset=c])
                    else:
                        w[unsafe_offset=states + (stage + 1) * n + c] = answer[unsafe_offset=c]
            else:
                w[unsafe_offset=cost] = dadd(w[unsafe_offset=cost], answer[unsafe_offset=0])


@always_inline
def _gaps_left(b: Int, h: HP, w: WP, share: D64) -> D64:
    """Problem b's gaps times `share`, and the sum of their sizes."""
    var n = ci(h, CI_N)
    var at = ci(h, CW_GAP) + b * ci(h, CI_T) * n
    var total = D64_ZERO
    for k in range(ci(h, CI_T) * n):  # the gaps
        var left = dmul(share, w[unsafe_offset=at + k])
        w[unsafe_offset=at + k] = left
        total = dadd(total, dabs(left))
    return total


@always_inline
def _pick[GAPS: Bool = False](b: Int, q: StepInts, h: HP, w: WP):
    """The longest step that lowers problem b's cost by a share of what the sweep predicted, or a heavier mu. GAPS: what is lowered is the cost and
    the gaps' sizes, each counted as the sweep says (`_sweep`): the exact l1 penalty of sequential quadratic programming."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var tries = ci(h, CI_TRIES)
    var state = ci(h, CI_STATE) + b
    var turns = ci(h, CI_TURNS) + b
    var mood = ci(h, CW_MOOD) + b * CM_WORDS
    var cost = ci(h, CW_J) + b
    var taken = -1
    if q.a4 != 0:
        taken = 0
        h[unsafe_offset=turns] = Int32(0)
        h[unsafe_offset=ci(h, CI_FAILED) + b] = Int32(0)
        w[unsafe_offset=mood + CM_MU] = D64_ZERO
        w[unsafe_offset=mood + CM_SLOPE] = D64_ZERO
        h[unsafe_offset=state] = Int32(CS_RUNNING)
        if not dlt(dabs(w[unsafe_offset=ci(h, CW_JA) + b * tries]), D64_INF):
            h[unsafe_offset=state] = Int32(CS_WILD)
        comptime if GAPS:
            var open = _gaps_left(b, h, w, D64_ONE)
            w[unsafe_offset=ci(h, CW_TOLL) + 2 * b] = open
            w[unsafe_offset=ci(h, CW_TOLL) + 2 * b + 1] = D64_ONE
            if not dlt(open, D64_INF):
                h[unsafe_offset=state] = Int32(CS_WILD)
        if ci(h, CI_BOUNDED) != 0:
            for a in range(T * m):  # the bounds
                if not dle(w[unsafe_offset=ci(h, CW_LO) + a], w[unsafe_offset=ci(h, CW_HI) + a]):
                    h[unsafe_offset=state] = Int32(CS_CROSSED)
    else:
        if ci(h, state) != CS_RUNNING:
            return
        h[unsafe_offset=turns] = h[unsafe_offset=turns] + Int32(1)
        if ci(h, ci(h, CI_FAILED) + b) == 0:
            var now = w[unsafe_offset=cost]
            # (what the cost's own rounding can hide; the word behind the moods, larger for programs of float32 values)
            var hidden = dmul(w[unsafe_offset=ci(h, CW_MOOD) + ci(h, CI_B) * CM_WORDS], dadd(D64_ONE, dabs(now)))
            for a in range(tries):  # small-loop(the step lengths, the longest first)
                var made = w[unsafe_offset=ci(h, CW_JA) + b * tries + a]
                var change = w[unsafe_offset=mood + CM_SLOPE]
                comptime if GAPS:
                    # (both sides hold the gaps' count: a step of length s leaves 1 - s of them. Half of it pays for what closing them costs)
                    var count = dmul(w[unsafe_offset=ci(h, CW_TOLL) + 2 * b], w[unsafe_offset=ci(h, CW_TOLL) + 2 * b + 1])
                    made = dsub(made, dmul(w[unsafe_offset=ci(h, CW_ALPHA) + a], count))
                    change = dsub(change, dmul(_HALF, count))
                var enough = dfma(dmul(_ENOUGH, w[unsafe_offset=ci(h, CW_ALPHA) + a]), change, hidden)
                if dlt(dabs(made), D64_INF) and dle(dsub(made, now), enough):
                    taken = a
                    break
        var mu = w[unsafe_offset=mood + CM_MU]
        if taken < 0:
            mu = _MU_FIRST if mu == D64_ZERO else dmul(mu, _TEN)
            w[unsafe_offset=mood + CM_MU] = mu
            comptime if GAPS:
                var toll = ci(h, CW_TOLL) + 2 * b + 1
                w[unsafe_offset=toll] = dmul(w[unsafe_offset=toll], _TEN)
            if dgt(mu, _MU_MOST):
                h[unsafe_offset=state] = Int32(CS_STUCK)
            if q.a1 != 0:  # (the plan did not move, and the sweep leaves its derivatives as they are)
                h[unsafe_offset=ci(h, CI_FAILED) + b] = Int32(CF_STANDS)
            return
        var joins = True
        comptime if GAPS:
            var left = _gaps_left(b, h, w, dsub(D64_ONE, w[unsafe_offset=ci(h, CW_ALPHA) + taken]))
            w[unsafe_offset=ci(h, CW_TOLL) + 2 * b] = left
            joins = left == D64_ZERO
        if joins and mu == D64_ZERO and dle(w[unsafe_offset=mood + CM_LARGEST], w[unsafe_offset=mood + CM_EPS]):
            h[unsafe_offset=state] = Int32(CS_DONE)
        mu = dmul(mu, _TENTH)
        w[unsafe_offset=mood + CM_MU] = D64_ZERO if dlt(mu, _MU_FIRST) else mu
    var run = b * tries + taken
    _copied(w, ci(h, CW_XA) + run * (T + 1) * n, ci(h, CW_X) + b * (T + 1) * n, (T + 1) * n)  # the trajectory taken
    _copied(w, ci(h, CW_UA) + run * T * m, ci(h, CW_U) + b * T * m, T * m)
    w[unsafe_offset=cost] = w[unsafe_offset=ci(h, CW_JA) + run]


@always_inline
def _jacobian(t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """The n x z derivative of the dynamics at one stage of one problem, a column a sweep."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var problem = t // T
    var stage = t - problem * T
    if not asked_of(h, q.a6, problem):
        return
    var plan = w.unsafe_offset(ci(h, CW_F))
    load_point(plan, scr, w, ci(h, CW_X) + (problem * (T + 1) + stage) * n, n, ci(h, CW_U) + t * m, m, args_at(h, q.a1, stage))
    um_forward[_W](plan, scr)
    var slots = um_header[_W](plan, UH_SLOTS)
    var column = scr.unsafe_offset(2 * slots)
    var z = n + m
    var to = ci(h, CW_FZ) + t * n * z
    for j in range(z):  # the columns
        um_jacobian_column[_W](plan, scr, scr.unsafe_offset(slots), j, column)
        for c in range(n):
            w[unsafe_offset=to + c * z + j] = column[unsafe_offset=c]


@always_inline
def _seeded(plan: WP, scr: WP, w: WP, seeds: Int, more: Int):
    """The program's backward from a cotangent of its values: the words at `seeds` (-1: 1 for its one value), and those at `more` (-1: none)."""
    var adjoint = um_adjoints_zeroed[_W](plan, scr)
    var answer = um_header[_W](plan, UH_OUT)
    if answer < 0:
        return
    for e in range(um_header[_W](plan, UH_OUTN)):  # the program's values
        var seed = D64_ONE if seeds < 0 else w[unsafe_offset=seeds + e]
        if more >= 0:
            seed = dadd(seed, w[unsafe_offset=more + e])
        adjoint[unsafe_offset=answer + e] = seed
    um_backward[_W](plan, scr)


@always_inline
def second_place(t: Int, q: StepInts, h: HP, mut problem: Int, mut stage: Int):
    """The problem and the stage of unit t of a launch of second derivatives (CT_SECOND's a2, a3)."""
    var T = ci(h, CI_T)
    if q.a2 == CK_END or q.a3 >= 0:
        problem = t
        stage = T if q.a2 == CK_END else q.a3
    else:
        problem = t // T
        stage = t - problem * T


@always_inline
def _second(t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """The gradient and the second derivative of one stage's cost, or the dynamics' second derivative weighed by the costate behind the stage, added."""
    var problem = 0
    var stage = 0
    second_place(t, q, h, problem, stage)
    if not asked_of(h, q.a6, problem):
        return
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var z = n + m
    var place = problem * (T + 1) + stage
    var gradient = ci(h, CW_G) + place * z
    var matrix = ci(h, CW_H) + place * z * z
    var plan_at = program_of(h, q.a2)
    if plan_at < 0:  # (no terminal cost)
        for e in range(z):
            w[unsafe_offset=gradient + e] = D64_ZERO
        for e in range(z * z):
            w[unsafe_offset=matrix + e] = D64_ZERO
        return
    var plan = w.unsafe_offset(plan_at)
    var slots = um_header[_W](plan, UH_SLOTS)
    var d = um_header[_W](plan, UH_D)
    var own = n if q.a2 == CK_END else z
    var along = scr.unsafe_offset(4 * slots)
    var product = along.unsafe_offset(d)
    load_point(plan, scr, w, ci(h, CW_X) + place * n, n, ci(h, CW_U) + (problem * T + stage) * m, own - n, args_at(h, q.a1, stage))
    um_forward[_W](plan, scr)
    _seeded(plan, scr, w, ci(h, CW_LAM) + (place + 1) * n if q.a2 == CK_DYNAMICS else -1, -1)
    if q.a2 != CK_DYNAMICS:
        um_read_inputs[_W](plan, scr.unsafe_offset(slots), product)
        for e in range(own):
            w[unsafe_offset=gradient + e] = product[unsafe_offset=e]
    for j in range(d):
        along[unsafe_offset=j] = D64_ZERO
    for j in range(own):  # the columns
        along[unsafe_offset=j] = D64_ONE
        um_hessian_product[_W](plan, scr, scr.unsafe_offset(2 * slots), along, product)
        along[unsafe_offset=j] = D64_ZERO
        for e in range(own):
            var to = matrix + e * z + j
            if q.a2 == CK_DYNAMICS:
                w[unsafe_offset=to] = dadd(w[unsafe_offset=to], product[unsafe_offset=e])
            else:
                w[unsafe_offset=to] = product[unsafe_offset=e]


@always_inline
def sweep_slots(n: Int, m: Int) -> Int:
    """The words of a sweep's own: V F, Q, its gradient, and the stage solve's."""
    var z = n + m
    return n * z + z * z + z + stage_slots(n, m)


@always_inline
def _sweep[ADJOINT: Bool, GAPS: Bool = False](b: Int, q: StepInts, h: HP, w: WP, own: Int):
    """The Riccati sweep of problem b over stages a2 down to a3: Q = H + F' V F, its gradient, the stage's k and K, and the value handed on. The
    value lies among the call's words, so a sweep goes on in another launch. ADJOINT: the gradient is the one given and the controls held are the
    solution's. GAPS: a whole step moves the state behind a stage by its gap d too, so the value's gradient there is v + V d; the largest of
    them, a multiplier of the plant's equation, says what a gap counts: twice that, and never less than before."""
    if not ADJOINT and ci(h, ci(h, CI_STATE) + b) != CS_RUNNING:
        return
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var z = n + m
    var failed = ci(h, CI_FAILED) + b
    var value = ci(h, CW_VALUE) + b * (n * n + n)
    var mood = ci(h, CW_MOOD) + b * CM_WORDS
    var gradients = ci(h, CW_ASK) if ADJOINT else ci(h, CW_G)
    var mu = D64_ZERO if ADJOINT else w[unsafe_offset=mood + CM_MU]
    if q.a2 == T - 1:
        h[unsafe_offset=failed] = Int32(0)
        w[unsafe_offset=mood + CM_SLOPE] = D64_ZERO
        w[unsafe_offset=mood + CM_LARGEST] = D64_ZERO
        var last = b * (T + 1) + T
        for r in range(n):
            for c in range(r + 1):  # (the lower triangle is read, here and below)
                var element = w[unsafe_offset=ci(h, CW_H) + last * z * z + r * z + c]
                w[unsafe_offset=value + r * n + c] = element
                w[unsafe_offset=value + c * n + r] = element
            w[unsafe_offset=value + n * n + r] = w[unsafe_offset=gradients + last * z + r]
    if ci(h, failed) != 0:
        return
    var vf = own
    var square = vf + n * z
    var slope = square + z * z
    var rest = slope + z
    var stage = q.a2
    while stage >= q.a3:  # driver-loop: over the stages, the last first
        var place = b * (T + 1) + stage
        var fz = ci(h, CW_FZ) + (b * T + stage) * n * z
        var matrix = ci(h, CW_H) + place * z * z
        comptime if GAPS:
            var gap = ci(h, CW_GAP) + (b * T + stage) * n
            var toll = ci(h, CW_TOLL) + 2 * b + 1
            for r in range(n):
                var moved = dot_from(w, value + r * n, 1, gap, 1, n, w[unsafe_offset=value + n * n + r])
                w[unsafe_offset=value + n * n + r] = moved
                var least = dmul(_TWICE, dabs(moved))
                if dgt(least, w[unsafe_offset=toll]):
                    w[unsafe_offset=toll] = least
        for r in range(n):
            for j in range(z):
                w[unsafe_offset=vf + r * z + j] = dot_from(w, value + r * n, 1, fz + j, z, n, D64_ZERO)
        for r in range(z):
            for c in range(r + 1):
                var element = dot_from(w, fz + r, z, vf + c, z, n, w[unsafe_offset=matrix + r * z + c])
                w[unsafe_offset=square + r * z + c] = element
                w[unsafe_offset=square + c * z + r] = element
            w[unsafe_offset=slope + r] = dot_from(w, fz + r, z, value + n * n, 1, n, w[unsafe_offset=gradients + place * z + r])
        var gain = ci(h, CW_GAIN) + (b * T + stage) * m * (1 + n)
        var held = h.unsafe_offset(ci(h, CI_HELD) + (b * T + stage) * m)
        if not stage_solve[ADJOINT](w, rest, square + n * z + n, z, slope + n, mu, n, m, ci(h, CI_BOUNDED) != 0, ci(h, CW_LO) + stage * m,
                                    ci(h, CW_HI) + stage * m, ci(h, CW_U) + (b * T + stage) * m, held, gain):
            h[unsafe_offset=failed] = Int32(1)
            return
        for a in range(m):  # small-loop(the controls)
            var k = w[unsafe_offset=gain + a * (1 + n)]
            w[unsafe_offset=mood + CM_SLOPE] = dfma(k, w[unsafe_offset=slope + n + a], w[unsafe_offset=mood + CM_SLOPE])
            var size = ddiv(dabs(k), dadd(D64_ONE, dabs(w[unsafe_offset=ci(h, CW_U) + (b * T + stage) * m + a])))
            if not dle(size, w[unsafe_offset=mood + CM_LARGEST]):
                w[unsafe_offset=mood + CM_LARGEST] = size
        stage_value(w, rest, square, z, slope, n, m, gain, value)
        stage -= 1


@always_inline
def _costate(b: Int, h: HP, w: WP):
    """The multipliers of the dynamics at the solution, from the last stage back, and which controls their bounds hold: one at a bound whose
    gradient pushes outward."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var z = n + m
    var lam = ci(h, CW_LAM) + b * (T + 1) * n
    for c in range(n):
        w[unsafe_offset=lam + T * n + c] = w[unsafe_offset=ci(h, CW_G) + (b * (T + 1) + T) * z + c]
    var stage = T - 1
    while stage >= 0:  # driver-loop: over the stages, the last first
        var fz = ci(h, CW_FZ) + (b * T + stage) * n * z
        var gradient = ci(h, CW_G) + (b * (T + 1) + stage) * z
        for c in range(n):
            w[unsafe_offset=lam + stage * n + c] = dot_from(w, fz + c, z, lam + (stage + 1) * n, 1, n, w[unsafe_offset=gradient + c])
        for a in range(m):  # small-loop(the controls)
            var holds = 0
            if ci(h, CI_BOUNDED) != 0:
                var push = dot_from(w, fz + n + a, z, lam + (stage + 1) * n, 1, n, w[unsafe_offset=gradient + n + a])
                var u = w[unsafe_offset=ci(h, CW_U) + (b * T + stage) * m + a]
                var low = w[unsafe_offset=ci(h, CW_LO) + stage * m + a]
                var high = w[unsafe_offset=ci(h, CW_HI) + stage * m + a]
                if (dle(u, low) and dgt(push, D64_ZERO)) or (dle(high, u) and dlt(push, D64_ZERO)) or dle(high, low):
                    holds = CH_UPPER if dlt(push, D64_ZERO) else CH_LOWER  # (of two equal bounds the one the control pushes at)
            h[unsafe_offset=ci(h, CI_HELD) + (b * T + stage) * m + a] = Int32(holds)
        stage -= 1


@always_inline
def _forward(b: Int, h: HP, w: WP):
    """The adjoint's move (dx, du) from dx = 0 by its gains, and its multipliers dl_t = g + H (dx, du) + F' dl_(t+1), of the states' rows. In the
    row of a control the same sum is 0 where the control is free; where it is held it is the gradient in the bound that holds it."""
    if ci(h, ci(h, CI_FAILED) + b) != 0:
        return
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var z = n + m
    var move = ci(h, CW_DZ) + b * (T + 1) * z
    for c in range(n):
        w[unsafe_offset=move + c] = D64_ZERO
    for stage in range(T):  # driver-loop: over the stages, each from the one before
        var here = move + stage * z
        for a in range(m):  # small-loop(the controls)
            var gain = ci(h, CW_GAIN) + ((b * T + stage) * m + a) * (1 + n)
            w[unsafe_offset=here + n + a] = dot_from(w, gain + 1, 1, here, 1, n, w[unsafe_offset=gain])
        for c in range(n):
            w[unsafe_offset=here + z + c] = dot_from(w, ci(h, CW_FZ) + ((b * T + stage) * n + c) * z, 1, here, 1, z, D64_ZERO)
    for a in range(m):  # small-loop(the terminal stage has no control)
        w[unsafe_offset=move + T * z + n + a] = D64_ZERO
    var stage = T
    while stage >= 0:  # driver-loop: over the stages, the last first
        var place = b * (T + 1) + stage
        var own = n if stage == T else z
        for c in range(n):
            var part = w[unsafe_offset=ci(h, CW_ASK) + place * z + c]
            for j in range(own):  # (H by its lower triangle, as the sweep reads it)
                var at = c * z + j if j <= c else j * z + c
                part = dfma(w[unsafe_offset=ci(h, CW_H) + place * z * z + at], w[unsafe_offset=move + stage * z + j], part)
            if stage < T:
                part = dot_from(w, ci(h, CW_FZ) + (b * T + stage) * n * z + c, z, ci(h, CW_DL) + (place + 1) * n, 1, n, part)
            w[unsafe_offset=ci(h, CW_DL) + place * n + c] = part
        if stage < T and ci(h, CW_PUSH) >= 0:
            for a in range(m):  # small-loop(the controls)
                var rest = D64_ZERO
                if h[unsafe_offset=ci(h, CI_HELD) + (b * T + stage) * m + a] != Int32(0):
                    var r = n + a
                    rest = w[unsafe_offset=ci(h, CW_ASK) + place * z + r]
                    for j in range(z):  # (H by its lower triangle, as above)
                        var at = r * z + j if j <= r else j * z + r
                        rest = dfma(w[unsafe_offset=ci(h, CW_H) + place * z * z + at], w[unsafe_offset=move + stage * z + j], rest)
                    rest = dot_from(w, ci(h, CW_FZ) + (b * T + stage) * n * z + r, z, ci(h, CW_DL) + (place + 1) * n, 1, n, rest)
                w[unsafe_offset=ci(h, CW_PUSH) + (b * T + stage) * m + a] = rest
        stage -= 1


@always_inline
def _parts(t: Int, q: StepInts, h: HP, w: WP, scr: WP):
    """What one stage gives to the gradient in args: the move's product with the mixed second derivative of the cost and of the dynamics weighed
    by the costate, and the dynamics' own derivative weighed by the adjoint's multipliers (a2 1: and at stage 0 by what the closed loop's later steps
    ask of the state it leads to)."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var count = ci(h, CI_K)
    var z = n + m
    var problem = t // (T + 1)
    var stage = t - problem * (T + 1)
    var to = ci(h, CW_PART) + t * count
    for e in range(count):
        w[unsafe_offset=to + e] = D64_ZERO
    var ends = stage == T
    var own = n if ends else z
    for part in range(3):  # small-loop(the three products: one site of the evaluator)
        var kind = CK_END if ends else (CK_COST if part == 0 else CK_DYNAMICS)
        var plan_at = program_of(h, kind)
        if plan_at < 0 or (ends and part > 0):
            continue
        var plan = w.unsafe_offset(plan_at)
        var slots = um_header[_W](plan, UH_SLOTS)
        var d = um_header[_W](plan, UH_D)
        var along = scr.unsafe_offset(4 * slots)
        var product = along.unsafe_offset(d)
        load_point(plan, scr, w, ci(h, CW_X) + t * n, n, ci(h, CW_U) + (problem * T + stage) * m, own - n, args_at(h, q.a1, stage))
        um_forward[_W](plan, scr)
        var seeds = -1
        var more = -1
        if part == 1:
            seeds = ci(h, CW_LAM) + (t + 1) * n
        if part == 2:
            seeds = ci(h, CW_DL) + (t + 1) * n
            if q.a2 != 0 and stage == 0:
                more = ci(h, CW_CARRY) + problem * n
        _seeded(plan, scr, w, seeds, more)
        if part == 0 and ci(h, CW_PRICE) >= 0:  # (the gradient given in the cost: args' own part of it)
            um_read_inputs[_W](plan, scr.unsafe_offset(slots), product)
            for e in range(count):
                w[unsafe_offset=to + e] = dfma(w[unsafe_offset=ci(h, CW_PRICE) + problem], product[unsafe_offset=own + e], w[unsafe_offset=to + e])
        if part == 2:
            um_read_inputs[_W](plan, scr.unsafe_offset(slots), product)
        else:
            for j in range(d):
                along[unsafe_offset=j] = w[unsafe_offset=ci(h, CW_DZ) + t * z + j] if j < own else D64_ZERO
            um_hessian_product[_W](plan, scr, scr.unsafe_offset(2 * slots), along, product)
        for e in range(count):
            w[unsafe_offset=to + e] = dadd(w[unsafe_offset=to + e], product[unsafe_offset=own + e])


@always_inline
def _keep(b: Int, q: StepInts, h: HP, w: WP):
    """Step a1 of problem b's closed loop taken: the first control and the state it leads to; the plan kept (a2) and, one stage on, the next step's
    first trajectory."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var problems = ci(h, CI_B)
    var x = ci(h, CW_X) + b * (T + 1) * n
    var u = ci(h, CW_U) + b * T * m
    for a in range(m):  # small-loop(the controls)
        w[unsafe_offset=ci(h, CW_CU) + (b * ci(h, CI_STEPS) + q.a1) * m + a] = w[unsafe_offset=u + a]
    for c in range(n):
        if q.a1 == 0:  # (and the state the loop starts from)
            w[unsafe_offset=ci(h, CW_CX) + b * (ci(h, CI_STEPS) + 1) * n + c] = w[unsafe_offset=x + c]
        w[unsafe_offset=ci(h, CW_CX) + (b * (ci(h, CI_STEPS) + 1) + q.a1 + 1) * n + c] = w[unsafe_offset=x + n + c]
        w[unsafe_offset=ci(h, CW_X0) + b * n + c] = w[unsafe_offset=x + n + c]
    if q.a2 != 0:
        _copied(w, x, ci(h, CW_PX) + (q.a1 * problems + b) * (T + 1) * n, (T + 1) * n)
        _copied(w, u, ci(h, CW_PU) + (q.a1 * problems + b) * T * m, T * m)
    _copied(w, u + m, u, (T - 1) * m)  # the plan one stage on (ascending, over itself); its last control stays
    if ci(h, CW_GAP) >= 0:  # (by multiple shooting its states too: the next step starts from them; its last state stays)
        _copied(w, x + n, x, T * n)


@always_inline
def _recall(b: Int, q: StepInts, h: HP, w: WP):
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var place = q.a1 * ci(h, CI_B) + b
    _copied(w, ci(h, CW_PX) + place * (T + 1) * n, ci(h, CW_X) + b * (T + 1) * n, (T + 1) * n)
    _copied(w, ci(h, CW_PU) + place * T * m, ci(h, CW_U) + b * T * m, T * m)


@always_inline
def _reach(b: Int, q: StepInts, h: HP, w: WP):
    """What the closed loop's later steps ask of step a1: of its control, through the dynamics, the one gradient of its plan's adjoint; of its
    state, kept for `_carry`. The words at CW_CARRY hold the gradient in the next state."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var z = n + m
    var carry = ci(h, CW_CARRY) + b * n
    var kept = carry + ci(h, CI_B) * n
    var fz = ci(h, CW_FZ) + b * T * n * z
    var asks = ci(h, CW_ASK) + b * (T + 1) * z
    for k in range((T + 1) * z):
        w[unsafe_offset=asks + k] = D64_ZERO
    var steps = ci(h, CI_STEPS)
    if q.a1 == steps - 1:  # (nothing comes after the last state but the gradient given in it)
        for c in range(n):
            w[unsafe_offset=carry + c] = w[unsafe_offset=ci(h, CW_CXBAR) + (b * (steps + 1) + steps) * n + c]
    for a in range(m):  # small-loop(the controls)
        w[unsafe_offset=asks + n + a] = dot_from(w, fz + n + a, z, carry, 1, n, w[unsafe_offset=ci(h, CW_CUBAR) + (b * steps + q.a1) * m + a])
    for c in range(n):
        w[unsafe_offset=kept + c] = dot_from(w, fz + c, z, carry, 1, n, w[unsafe_offset=ci(h, CW_CXBAR) + (b * (steps + 1) + q.a1) * n + c])


@always_inline
def _carry(b: Int, h: HP, w: WP):
    """The gradient in this step's state: what `_reach` kept, and the plan's own multiplier of it."""
    var n = ci(h, CI_N)
    var carry = ci(h, CW_CARRY) + b * n
    var kept = carry + ci(h, CI_B) * n
    for c in range(n):
        w[unsafe_offset=carry + c] = dadd(w[unsafe_offset=kept + c], w[unsafe_offset=ci(h, CW_DL) + b * (ci(h, CI_T) + 1) * n + c])


@always_inline
def _subtotal(t: Int, q: StepInts, h: HP, w: WP):
    """One problem's stages added into one number of args, the first stage first."""
    var count = ci(h, CI_K)
    var rows = ci(h, CI_ROWS)
    var T = ci(h, CI_T)
    var each = rows * count
    var problem = t // each
    var row = (t - problem * each) // count
    var e = t - problem * each - row * count
    var total = D64_ZERO
    # (the stages that read this row, `args_at`'s: the one of its time, and of the last row every later one too)
    var end = T + 1 if row == rows - 1 else min(row - q.a1, T) + 1
    for stage in range(max(row - q.a1, 0), end):
        total = dadd(total, w[unsafe_offset=ci(h, CW_PART) + (problem * (T + 1) + stage) * count + e])
    w[unsafe_offset=ci(h, CW_SUB) + t] = total


@always_inline
def _total(t: Int, h: HP, w: WP):
    """The problems' subtotals of one number of args added to it, in their order."""
    var total = w[unsafe_offset=ci(h, CW_BAR) + t]
    for b in range(ci(h, CI_B)):
        total = dadd(total, w[unsafe_offset=ci(h, CW_SUB) + b * ci(h, CI_ROWS) * ci(h, CI_K) + t])
    w[unsafe_offset=ci(h, CW_BAR) + t] = total


@always_inline
def _values(b: Int, q: StepInts, h: HP, w: WP):
    """The sweep's value gradient as the costate behind stage a2; at the last stage, where the sweep has not begun, the terminal cost's."""
    var n = ci(h, CI_N)
    var T = ci(h, CI_T)
    var place = b * (T + 1) + q.a2 + 1
    var src = ci(h, CW_G) + place * (n + ci(h, CI_M))
    if q.a2 != T - 1:
        src = ci(h, CW_VALUE) + b * (n * n + n) + n * n
    for c in range(n):
        w[unsafe_offset=ci(h, CW_LAM) + place * n + c] = w[unsafe_offset=src + c]


@always_inline
def _weave(t: Int, h: HP, w: WP):
    """One stage of the gradient given: its state's part, and its control's (none at the last stage)."""
    var n = ci(h, CI_N)
    var m = ci(h, CI_M)
    var T = ci(h, CI_T)
    var problem = t // (T + 1)
    var stage = t - problem * (T + 1)
    var to = ci(h, CW_ASK) + t * (n + m)
    for c in range(n):
        w[unsafe_offset=to + c] = w[unsafe_offset=ci(h, CW_DL) + t * n + c]
    for a in range(m):  # small-loop(the controls)
        w[unsafe_offset=to + n + a] = D64_ZERO
        if stage < T:
            w[unsafe_offset=to + n + a] = w[unsafe_offset=ci(h, CW_DZ) + (problem * T + stage) * m + a]


@always_inline
def _priced(t: Int, h: HP, w: WP):
    """One stage of the gradient given in the cost J: J's own gradient in the stage's state and control, that many times. (The adjoint of it moves
    no control and has the plan's costates for multipliers: the envelope theorem.)"""
    var n = ci(h, CI_N)
    var z = n + ci(h, CI_M)
    var T = ci(h, CI_T)
    var problem = t // (T + 1)
    var own = n if t - problem * (T + 1) == T else z
    for j in range(own):
        var to = ci(h, CW_ASK) + t * z + j
        w[unsafe_offset=to] = dfma(w[unsafe_offset=ci(h, CW_PRICE) + problem], w[unsafe_offset=ci(h, CW_G) + t * z + j], w[unsafe_offset=to])


@always_inline
def _bounds(t: Int, q: StepInts, h: HP, w: WP):
    """Number t of a bound: the rests of the controls it holds, problem by problem and stage by stage, added to it."""
    var each = ci(h, CI_T) * ci(h, CI_M)
    var total = w[unsafe_offset=q.a1 + t]
    for b in range(ci(h, CI_B)):
        for k in range(t, each, q.a2):  # the controls that take this number
            if Int(h[unsafe_offset=ci(h, CI_HELD) + b * each + k]) == q.a3:
                total = dadd(total, w[unsafe_offset=ci(h, CW_PUSH) + b * each + k])
    w[unsafe_offset=q.a1 + t] = total


@always_inline
def trajectory_item[STEP: Int](t: Int, q: StepInts, h: HP, w: WP):
    """Unit q.a0 + t of a step (module note); its own words are slice t of the scratch."""
    comptime if STEP == CT_WIDEN:
        w[unsafe_offset=q.a1 + t] = dfrom_f32(bitcast[DType.float32](h[unsafe_offset=q.a2 + t]))
    elif STEP == CT_NARROW:
        h[unsafe_offset=q.a2 + t] = bitcast[DType.int32](dto_f32(dcanon(w[unsafe_offset=q.a1 + t])))
    elif STEP == CT_COPY:
        w[unsafe_offset=q.a2 + t] = w[unsafe_offset=q.a1 + t % q.a3]
    elif STEP == CT_FILL:
        w[unsafe_offset=q.a1 + t] = D64_ZERO
    elif STEP == CT_PICK:
        _pick(t, q, h, w)
    elif STEP == CT_PICK_GAPS:
        _pick[True](t, q, h, w)
    elif STEP == CT_ROLL_GAPS:
        _roll[True](q.a0 + t, q, h, w, w.unsafe_offset(ci(h, CW_SCRATCH) + t * q.a7))
    elif STEP == CT_SWEEP_GAPS:
        _sweep[False, True](q.a0 + t, q, h, w, ci(h, CW_SCRATCH) + t * q.a7)
    elif STEP == CT_COSTATE:
        _costate(t, h, w)
    elif STEP == CT_FORWARD:
        _forward(t, h, w)
    elif STEP == CT_KEEP:
        _keep(t, q, h, w)
    elif STEP == CT_RECALL:
        _recall(t, q, h, w)
    elif STEP == CT_REACH:
        _reach(t, q, h, w)
    elif STEP == CT_CARRY:
        _carry(t, h, w)
    elif STEP == CT_SUBTOTAL:
        _subtotal(t, q, h, w)
    elif STEP == CT_TOTAL:
        _total(t, h, w)
    elif STEP == CT_VALUES:
        _values(t, q, h, w)
    elif STEP == CT_WEAVE:
        _weave(t, h, w)
    elif STEP == CT_PRICED:
        _priced(t, h, w)
    elif STEP == CT_BOUNDS:
        _bounds(t, q, h, w)
    elif STEP == CT_SWEEP or STEP == CT_ADJOINT:
        _sweep[STEP == CT_ADJOINT](q.a0 + t, q, h, w, ci(h, CW_SCRATCH) + t * q.a7)
    elif STEP == CT_ROLL:
        _roll(q.a0 + t, q, h, w, w.unsafe_offset(ci(h, CW_SCRATCH) + t * q.a7))
    elif STEP == CT_JACOBIAN:
        _jacobian(q.a0 + t, q, h, w, w.unsafe_offset(ci(h, CW_SCRATCH) + t * q.a7))
    elif STEP == CT_SECOND:
        _second(q.a0 + t, q, h, w, w.unsafe_offset(ci(h, CW_SCRATCH) + t * q.a7))
    else:
        _parts(q.a0 + t, q, h, w, w.unsafe_offset(ci(h, CW_SCRATCH) + t * q.a7))
