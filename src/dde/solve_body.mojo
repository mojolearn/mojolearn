# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE TRAJECTORY of a delay equation from t0 to its end by THE METHOD OF STEPS over an explicit Runge-Kutta pair: what a device thread
or a turn of a host task runs, DP_LAUNCH steps a launch. Where a launch ends, and where the history buffer is made longer, changes no
word: everything a trajectory needs lies in its own workspace and ints.

THE STEP is integrate.solve_ivp's (pkpd/ode_bodies.mojo `ode_step`) over a right-hand side that looks the delayed states up
(dde/field.mojo). It is no longer than the smallest delay, so every delayed time of it lies in the steps before it: the step stays
explicit. (A longer one would need its own interpolant while it is made, an iteration whose count varies, and its derivative the
solution of a linear system.) Constant delays bound every step by the smallest of them; a program's by the smallest at the step's start,
and a stage that still reaches past the solution's end refuses the step, which is tried again shorter.

DISCONTINUITIES. At t0 the history's slope is not the equation's, so y' jumps there, y'' at t0 + tau, y''' at t0 + 2 tau, and so on through
sums of the delays; where y0 is given y itself may jump at t0, and each of these is one derivative lower. Inside a step such a time
costs the pair its order, so steps end on the ones that matter to it (a jump in a derivative up to its order):
  constant delays   they are known before the first step (dde/dde_entry.mojo `_breaks`): each bounds the step before it, whose end is
                    then that number itself
  a program's       delay j meets one where its delayed time t - tau_j(t, y) passes an earlier one. The step is made first; where a delayed
                    time crosses a remembered time inside it, the crossing is found by Brent's method on the step's interpolant and the step is made
                    again to end there
Where the state jumps at t0, y' has two values at a time whose delayed time is t0: the step before ends with the left one (the history's) and f is
evaluated again for the next one's first slope (R_FRESH).

THE EVENTS are solve_ivp's: a crossing of zero between a step's ends, found on the interpolant; those of one step are taken in the order of
their times up to the one that ends the integration.

THE RESETS (RESETS, a compile-time word: an ordinary call's instances hold nothing of it; `reset` and `event_times`) are integrate.solve_ivp's too, whose
rules optimize/hybrid_body.mojo states: the FIRST root of a step counts, the step is cut there, the events that happen there are reset in the order of their
index, a scheduled time last, and the method begins anew. The value of an event that has just happened is read a 1/128th of the next step later; one that has
happened again at the very time of its own last reset ends the integration, in words (DD_CROWDED). What a delay adds:
  the state jumps at the reset's time T and, read through the delay, makes y' jump at T + tau, y'' at T + tau + tau', ..: one order lower than t0's own
  jumps without y0. T is remembered with order 0 (`_remember`), and each time a delay passes a remembered one a step ends there. Constant delays
  remember their times as a program's do, since they are not known before the first step, and meet the next one at that time plus the delay itself
  (`_arrival`): no root is looked for
  the history buffer keeps both states at T: the step that ends there has the one before, whatever its interpolant does past it, and the next one starts
  with the one after. A delayed time that has not passed T reads the first, one that has the second (dde/field.mojo `_sided`)
  the reset's program reads the delayed states as f and the events do, at T, before a delay that arrives there passes
  where a program gives the delays they jump with the state: each delay's place among the remembered times is looked up again (`_begun`)
At the solver's own steps T has two rows, before and after: the first is a row of the history buffer of no length, which no lookup meets.

float32; no allocation, no state."""
from checks.numerics import _nd_nan
from dde.extension import dd_eval, dd_row_at
from dde.field import DdField, dd_history, dd_run, dd_values
from dde.words import (
    DC_FIRST_STEP, DC_GAP, DC_MAX_STEP, DC_REACH, DC_SPAN, DD_CROWDED, DD_DONE, DD_ENDED, DD_FAILED, DD_FULL_HITS, DD_FULL_ROWS, DD_NOT_FINITE, DD_RUNNING,
    DD_VANISHED, DI_BREAK, DI_FAIL, DI_FRESH, DI_HAPPENED, DI_HITS, DI_LEN, DI_NFEV, DI_STATE, DI_TAKEN, DI_TIMES, DI_WAITS, DP_AT_RESET, DP_GATES, DP_HIT,
    DP_ASKS, DP_ASK_D, DP_ASK_ROOM, DP_ASK_ROWS, DP_AT_ASK, DP_AT_AHEAD, DP_AT_BRENT, DP_AT_EVENTS, DP_AT_F, DP_AT_G, DP_AT_G_NEW, DP_AT_HIST, DP_AT_HITS, DP_AT_LAG, DP_AT_LAST, DP_AT_NOW,
    DP_AT_ROOTS, DP_AT_SEEN, DP_AT_SIDE, DP_AT_SOLVER, DP_AT_TAU, DP_AT_WEIGHTS, DP_AT_X, DP_BREAKS, DP_BY_PROGRAM, DP_EVENTS,
    DP_HITS_ROOM, DP_JUMP, DP_KEEP, DP_LAGS, DP_LAUNCH, DP_LIMITS, DP_N, DP_NARGS, DP_NBREAKS, DP_NE, DP_NHIST, DP_NT, DP_ORDER,
    DP_PB, DP_RESET, DP_ROOM, DP_ROW, DP_SEEN_MOST, DP_SEEN_ROOM, DP_SIGNS, DP_TAU, DP_TIMED_ROWS, DP_TIMES, DW_ANEW, DW_RESET, DW_RUNS, DW_YOUNG,
    R_END, R_FRESH, R_H, R_SIDES, R_START, RW_LEN, RW_TIME, W_H, W_H_PREV, W_KNOWN, W_LEN, W_ROWS, W_SEEN,
    W_SHORT, W_T, W_T_OLD, dd_ints, dd_row_state, dp,
)
from optimize.asked_step_cells import (  # lane w1253: read by the instances with ASKS alone
    SA_BEGUN, SR_LEN, STEP_ASK_EVENTS, step_asked, step_copy, step_copy_ints, step_report, step_run_begins,
    step_saved_at, step_taken,
)
from optimize.root_body import RR_X, root_brent
from optimize.scalar_body import OptScalarFn
from optimize.stepper_field import stepper_args, stepper_crossed
from pkpd.bodies import FPtr, IPtr, pk_a, pk_finite, pk_fma, pk_m, pk_min, pk_s
from pkpd.ode_bodies import (
    PK_ODE_OK, PK_ODE_TOO_SMALL, PkOde, _select_initial_step, ode_error_order, ode_layout, ode_prepare, ode_rk_rows, ode_start, ode_step,
)
from usermodel.arith import int_word, word_int

#: the root finder as integrate.solve_ivp calls it (optimize/ivp_body.mojo)
comptime _XTOL = Float32(8.881784197001252e-16)
comptime _MAXITER = 100
#: eight spacings of a float32: a crossing this near a step's end is at it
comptime _NEAR = Float32(9.5367431640625e-07)
#: how often one step is made again to a crossing found in it, before it is taken as it is
comptime _AGAIN = 8
#: the time of an event that did not happen in the step: after every other
comptime _NONE = Float32(3.0e38)
#: the part of the first step after a reset at which an event that has just happened is read (optimize/hybrid_body.mojo `_NUDGE`)
comptime _NUDGE = Float32(0.0078125)


struct _Crossing[M: Int, ASKS: Bool = False, RESETS: Bool = False](Movable, OptScalarFn):
    """A number along the last step's interpolant whose zero is looked for: event `which`, or (which = -1 - j) delay j's delayed time less
    `level`. Its values at the step's two ends are the ones that showed the crossing, so the bracket's signs hold whatever the
    interpolant's rounding. (A struct field cannot expose AnyOrigin: the pointers are held untracked; the caller's words outlive every
    call. It is made on the thread that runs it and never captured by a launch.)"""

    var ws: MutPointer[Float32, MutUntrackedOrigin]
    var prm: MutPointer[Float32, MutUntrackedOrigin]
    var spec: MutPointer[Int32, MutUntrackedOrigin]
    var row: Int
    var which: Int
    var level: Float32
    var a: Float32
    var b: Float32
    var at_a: Float32
    var at_b: Float32

    def __init__(out self, ws: FPtr, prm: FPtr, spec: IPtr, row: Int, which: Int, level: Float32, a: Float32, b: Float32, at_a: Float32,
                 at_b: Float32):
        self.ws = ws.unsafe_origin_cast[MutUntrackedOrigin]()
        self.prm = prm.unsafe_origin_cast[MutUntrackedOrigin]()
        self.spec = spec.unsafe_origin_cast[MutUntrackedOrigin]()
        self.row = row
        self.which = which
        self.level = level
        self.a = a
        self.b = b
        self.at_a = at_a
        self.at_b = at_b

    @always_inline
    def at(self, t: Float32) -> Float32:
        if t == self.a:
            return self.at_a
        if t == self.b:
            return self.at_b
        var ws = self.ws.unsafe_origin_cast[MutAnyOrigin]()
        var prm = self.prm.unsafe_origin_cast[MutAnyOrigin]()
        var spec = self.spec.unsafe_origin_cast[MutAnyOrigin]()
        var x = ws.unsafe_offset(dp(spec, DP_AT_X))
        dd_eval[Self.M](prm, dp(spec, DP_PB) + 2 * dp(spec, DP_N), spec, ws, self.row, t, ws.unsafe_offset(dp(spec, DP_AT_WEIGHTS)), x)
        var plan = dp(spec, DP_EVENTS)
        dd_run[Self.M, Self.ASKS, RESETS=Self.RESETS](prm, spec, ws, x, t, plan, dp(spec, DP_AT_EVENTS), self.which >= 0)
        if self.which < 0:
            return pk_s(ws[unsafe_offset=dp(spec, DP_AT_LAG) - 1 - self.which], self.level)
        return dd_values[Self.ASKS](prm, spec, ws, plan, dp(spec, DP_AT_EVENTS), STEP_ASK_EVENTS)[unsafe_offset=self.which]


@always_inline
def _root[M: Int, ASKS: Bool, RESETS: Bool](ws: FPtr, prm: FPtr, spec: IPtr, crossing: _Crossing[M, ASKS, RESETS]) -> Float32:
    var words = ws.unsafe_offset(dp(spec, DP_AT_BRENT))
    root_brent[_Crossing[M, ASKS, RESETS], False](crossing, crossing.a, crossing.b, _XTOL, Float32(0), _MAXITER, words)
    return words[unsafe_offset=RR_X]


@always_inline
def _event_values[M: Int, ASKS: Bool, RESETS: Bool](prm: FPtr, spec: IPtr, ws: FPtr, y: FPtr, t: Float32, dst: Int):
    """Every event of the events' program at (t, y) into ws[dst ..]."""
    var plan = dp(spec, DP_EVENTS)
    dd_run[M, ASKS, RESETS=RESETS](prm, spec, ws, y, t, plan, dp(spec, DP_AT_EVENTS), True)
    var v = dd_values[ASKS](prm, spec, ws, plan, dp(spec, DP_AT_EVENTS), STEP_ASK_EVENTS)
    for e in range(dp(spec, DP_GATES)):
        ws[unsafe_offset=dst + e] = v[unsafe_offset=e]


@always_inline
def _copy(ws: FPtr, src: Int, dst: Int, count: Int):
    for k in range(count):
        ws[unsafe_offset=dst + k] = ws[unsafe_offset=src + k]


@always_inline
def _set_sides(prm: FPtr, spec: IPtr, ws: FPtr, t: Float32) -> Int:
    """Of constant delays: which read the solution over a step that starts at t; 1 + the last one that has changed, 0 when none has."""
    var changed = 0
    var from_t = pk_a(t, prm[unsafe_offset=DC_GAP])
    for j in range(dp(spec, DP_LAGS)):
        var side = 1 if from_t >= prm[unsafe_offset=dp(spec, DP_TAU) + j] else 0
        var at = dp(spec, DP_AT_SIDE) + j
        if word_int(ws[unsafe_offset=at]) != side:
            ws[unsafe_offset=at] = int_word(side)
            changed = j + 1
    return changed


@always_inline
def _store[M: Int](spec: IPtr, ws: FPtr, o: PkOde, row: Int, fresh: Int):
    """The step that has just been made as the row at ws[row ..]."""
    var n = o.n
    var lags = dp(spec, DP_LAGS)
    ws[unsafe_offset=row + R_START] = o.t_old
    ws[unsafe_offset=row + R_H] = o.h_prev
    ws[unsafe_offset=row + R_END] = o.t
    ws[unsafe_offset=row + R_FRESH] = int_word(fresh)
    for j in range(lags):
        var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
        ws[unsafe_offset=row + R_SIDES + j] = int_word(1 if side > 0 else 0)
    var y = row + dd_row_state(spec)
    _copy(ws, o.yo, y, n)
    _copy(ws, o.k, y + n, ode_rk_rows(M) * n)


@always_inline
def _dropped(prm: FPtr, spec: IPtr, ws: FPtr, rows: Int, t: Float32) -> Int:
    """The rows left once those that end before the largest delay's reach from t are gone and the others moved to the front; -1 where
    fewer than half would go, for then the buffer is made longer: so a row is moved at most once a step on the average."""
    if dp(spec, DP_KEEP) != 0:
        return -1
    var least = pk_s(pk_s(t, prm[unsafe_offset=DC_REACH]), prm[unsafe_offset=DC_GAP])
    var gone = 0
    while gone < rows and ws[unsafe_offset=dd_row_at(spec, gone) + R_END] < least:
        gone += 1
    if 2 * gone < rows:
        return -1
    var from_at = dd_row_at(spec, gone)
    var to_at = dd_row_at(spec, 0)
    for k in range((rows - gone) * dp(spec, DP_ROW)):  # (ascending, and to_at is before from_at)
        ws[unsafe_offset=to_at + k] = ws[unsafe_offset=from_at + k]
    return rows - gone


@always_inline
def _first_crossing[M: Int, ASKS: Bool, RESETS: Bool](prm: FPtr, spec: IPtr, ws: FPtr, row: Int, a: Float32, b: Float32, mut when: Float32,
                            mut backward: Bool) -> Int:
    """The delay whose delayed time is the first to pass a remembered time inside the step (a, b) at ws[row ..], -1 for none; `when`: the
    time; `backward`: it passes it toward smaller times, as it does where the delay grows faster than the time. DP_AT_NOW and
    DP_AT_AHEAD hold the delayed times at the two ends."""
    var found = -1
    var seen = word_int(ws[unsafe_offset=W_SEEN])
    var seen_at = dp(spec, DP_AT_SEEN)
    var near = pk_m(_NEAR, b)
    for j in range(dp(spec, DP_LAGS)):
        var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
        var before = ws[unsafe_offset=dp(spec, DP_AT_NOW) + j]
        var after = ws[unsafe_offset=dp(spec, DP_AT_AHEAD) + j]
        var up = side < seen and after >= ws[unsafe_offset=seen_at + side]
        # (by more than rounding: a delayed time that stands at the time it passed last has not gone back)
        var down = not up and side > 0 and pk_a(after, near) < ws[unsafe_offset=seen_at + side - 1]
        if not (up or down):
            continue
        var level = ws[unsafe_offset=seen_at + (side if up else side - 1)]
        var at_a = pk_s(before, level)
        var at_b = pk_s(after, level)
        var root = a  # rounding left the step's start on the other side already
        if (at_a < Float32(0)) != (at_b < Float32(0)):
            root = _root[M, ASKS, RESETS](ws, prm, spec, _Crossing[M, ASKS, RESETS](ws, prm, spec, row, -1 - j, level, a, b, at_a, at_b))
        if found < 0 or root < when:
            found = j
            when = root
            backward = down
    return found


@always_inline
def _remember(spec: IPtr, ws: FPtr, t: Float32, order: Int):
    """The solution's derivative of this order (0: the solution) jumps at t, no earlier than any time remembered. At one time the lowest order counts.
    A reset's has room always (DP_SEEN_ROOM)."""
    var seen = word_int(ws[unsafe_offset=W_SEEN])
    var seen_at = dp(spec, DP_AT_SEEN)
    var orders = seen_at + dp(spec, DP_SEEN_ROOM)
    var last = ws[unsafe_offset=seen_at + seen - 1]
    if t > last:
        if order > 0 and seen >= dp(spec, DP_SEEN_MOST):
            return
        ws[unsafe_offset=seen_at + seen] = t
        ws[unsafe_offset=orders + seen] = int_word(order)
        ws[unsafe_offset=W_SEEN] = int_word(seen + 1)
    elif t == last and order < word_int(ws[unsafe_offset=orders + seen - 1]):
        ws[unsafe_offset=orders + seen - 1] = int_word(order)


@always_inline
def _passed(spec: IPtr, ws: FPtr, j: Int, backward: Bool, t: Float32) -> Int:
    """Delay j's delayed time has passed the remembered time beside it. The solution's derivative of the next order jumps at t, which is
    remembered too where that still matters to the pair. Answers j + 1 where the state jumps at the time passed, else 0."""
    var side_at = dp(spec, DP_AT_SIDE) + j
    var side = word_int(ws[unsafe_offset=side_at])
    var passed = side - 1 if backward else side
    ws[unsafe_offset=side_at] = int_word(side - 1 if backward else side + 1)
    var order = word_int(ws[unsafe_offset=dp(spec, DP_AT_SEEN) + dp(spec, DP_SEEN_ROOM) + passed]) + 1
    if order < dp(spec, DP_ORDER):
        _remember(spec, ws, t, order)
    return j + 1 if order == 1 else 0


@always_inline
def _all_passed(spec: IPtr, ws: FPtr, first: Int, backward: Bool, t: Float32) -> Int:
    """`_passed` of delay `first`, for which the step ended at t, and of every other whose delayed time stands at its next remembered time
    there but for rounding."""
    var changed = _passed(spec, ws, first, backward, t)
    var near = pk_m(_NEAR, t)
    for j in range(dp(spec, DP_LAGS)):
        if j == first:
            continue
        var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
        if side >= word_int(ws[unsafe_offset=W_SEEN]):
            continue
        var level = ws[unsafe_offset=dp(spec, DP_AT_SEEN) + side]
        if level < t and pk_a(ws[unsafe_offset=dp(spec, DP_AT_AHEAD) + j], near) >= level:
            var also = _passed(spec, ws, j, False, t)
            changed = also if also > 0 else changed
    return changed


# ---------------------------------------------------------------- the resets (module note THE RESETS), read by the instances with RESETS alone
@always_inline
def _arrival(prm: FPtr, spec: IPtr, ws: FPtr, bound: Float32) -> Float32:
    """Of constant delays: the first time at which one of them meets its next remembered time, or `bound` where that is earlier."""
    var first = bound
    var seen = word_int(ws[unsafe_offset=W_SEEN])
    for j in range(dp(spec, DP_LAGS)):
        var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
        if side < seen:
            first = pk_min(first, pk_a(ws[unsafe_offset=dp(spec, DP_AT_SEEN) + side], prm[unsafe_offset=dp(spec, DP_TAU) + j]))
    return first


@always_inline
def _arrived(prm: FPtr, spec: IPtr, ws: FPtr, t: Float32) -> Int:
    """Of constant delays: `_passed` of every one that meets a remembered time at t, two times nearer than DC_GAP being one. Then, where the list is full,
    the times that every delay is past are dropped, but for t0 and the last of them."""
    var changed = 0
    var seen_at = dp(spec, DP_AT_SEEN)
    var side_at = dp(spec, DP_AT_SIDE)
    var until = pk_a(t, prm[unsafe_offset=DC_GAP])
    var least = word_int(ws[unsafe_offset=W_SEEN])
    for j in range(dp(spec, DP_LAGS)):
        var tau = prm[unsafe_offset=dp(spec, DP_TAU) + j]
        var side = word_int(ws[unsafe_offset=side_at + j])
        while side < word_int(ws[unsafe_offset=W_SEEN]) and pk_a(ws[unsafe_offset=seen_at + side], tau) <= until:  # small-loop(times nearer than DC_GAP)
            var also = _passed(spec, ws, j, False, t)
            changed = also if also > 0 else changed
            side += 1
        least = min(least, side)
    var seen = word_int(ws[unsafe_offset=W_SEEN])
    var gone = least - 2
    if seen >= dp(spec, DP_SEEN_MOST) and gone > 0:
        var orders = seen_at + dp(spec, DP_SEEN_ROOM)
        for k in range(1, seen - gone):  # (ascending, to the front)
            ws[unsafe_offset=seen_at + k] = ws[unsafe_offset=seen_at + k + gone]
            ws[unsafe_offset=orders + k] = ws[unsafe_offset=orders + k + gone]
        ws[unsafe_offset=W_SEEN] = int_word(seen - gone)
        for j in range(dp(spec, DP_LAGS)):
            ws[unsafe_offset=side_at + j] = int_word(word_int(ws[unsafe_offset=side_at + j]) - gone)
    return changed


@always_inline
def _begun[M: Int](mut o: PkOde, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, bound: Float32):
    """The method begun on ws[o.y ..] at o.t < `bound`, at t0 or after a reset: a program's delays and their places among the remembered times, the slope, the
    first step, the events' values there and, in DP_AT_ROOTS until the step is made, the change of each along the slope, which shows the side it leaves 0 on."""
    comptime Field = DdField[M, False, True]
    var n = o.n
    var lags = dp(spec, DP_LAGS)
    var pb = dp(spec, DP_PB)
    var r_at = dp(spec, DP_AT_F)
    var now_at = dp(spec, DP_AT_NOW)
    var by_program = dp(spec, DP_BY_PROGRAM) != 0
    o.t_old = o.t
    o.h_prev = Float32(0)
    if by_program:
        dd_run[M, RESETS=True](prm, spec, ws, ws.unsafe_offset(o.y), o.t, 0, 0, False)
        for j in range(lags):
            var lag = ws[unsafe_offset=dp(spec, DP_AT_LAG) + j]
            ws[unsafe_offset=now_at + j] = lag
            var side = 0
            while side < word_int(ws[unsafe_offset=W_SEEN]) and ws[unsafe_offset=dp(spec, DP_AT_SEEN) + side] <= lag:  # small-loop(the remembered times)
                side += 1
            ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j] = int_word(side)
    Field.rhs(prm, pb, spec, n, ws, o.y, r_at, o.f, o.t)
    o.nfev += 1
    if o.first_step > Float32(0):
        o.h_abs = pk_min(o.first_step, pk_s(bound, o.t))
    else:
        o.h_abs = _select_initial_step[Field, False](o, ws, prm, pb, spec, r_at, bound, ode_error_order(M))
    var gates = dp(spec, DP_GATES)
    if gates > 0:
        var g_at = dp(spec, DP_AT_G)
        var root_at = dp(spec, DP_AT_ROOTS)
        var ahead = dp(spec, DP_AT_RESET) + RW_LEN
        var probe = ahead + n
        _event_values[M, False, True](prm, spec, ws, ws.unsafe_offset(o.y), o.t, g_at)
        var h = o.h_abs
        if by_program:  # (no further than the solution is known)
            for j in range(lags):
                h = pk_min(h, pk_s(o.t, ws[unsafe_offset=now_at + j]))
        for i in range(n):
            ws[unsafe_offset=ahead + i] = pk_fma(h, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.y + i])
        _event_values[M, False, True](prm, spec, ws, ws.unsafe_offset(ahead), pk_a(o.t, h), probe)
        for e in range(gates):
            ws[unsafe_offset=root_at + e] = pk_s(ws[unsafe_offset=probe + e], ws[unsafe_offset=g_at + e])
    ws[unsafe_offset=W_SHORT] = Float32(0)  # (an evaluation here is no step's)
    iw[unsafe_offset=DI_WAITS] = Int32(DW_YOUNG)


@always_inline
def _happened[M: Int](o: PkOde, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, row: Int, due: Float32, mut tl: Float32) -> Int:
    """The events that happen first in the step at ws[row ..], listed in the ints in the order of their index, and how many; `tl`: in, the step's end; out,
    their time. Where that is before the end the state there is left in DP_AT_RESET's. `due`: the next scheduled time, which no step passes."""
    var ne = dp(spec, DP_NE)
    var gates = dp(spec, DP_GATES)
    var flags = DI_LEN + ne
    var list = flags + ne
    var young = Int(iw[unsafe_offset=DI_WAITS]) == DW_YOUNG
    iw[unsafe_offset=DI_WAITS] = Int32(DW_RUNS)
    var active = 0
    if gates > 0:
        var n = o.n
        var tab = dp(spec, DP_PB) + 2 * n
        var g_at = dp(spec, DP_AT_G)
        var new_at = dp(spec, DP_AT_G_NEW)
        var root_at = dp(spec, DP_AT_ROOTS)
        var state = dp(spec, DP_AT_RESET) + RW_LEN
        var probe = state + n
        var weights = ws.unsafe_offset(dp(spec, DP_AT_WEIGHTS))
        var signs = prm.unsafe_offset(dp(spec, DP_SIGNS))
        _event_values[M, False, True](prm, spec, ws, ws.unsafe_offset(o.y), o.t, new_at)
        var nudged = False
        for e in range(gates):
            if young and (iw[unsafe_offset=flags + e] != Int32(0) or ws[unsafe_offset=g_at + e] == Float32(0)):
                nudged = True
            else:
                ws[unsafe_offset=root_at + e] = o.t_old  # where event e's bracket begins
        if nudged:  # (the first step after a reset)
            var later = pk_fma(pk_s(o.t, o.t_old), _NUDGE, o.t_old)
            dd_eval[M](prm, tab, spec, ws, row, later, weights, ws.unsafe_offset(state))
            _event_values[M, False, True](prm, spec, ws, ws.unsafe_offset(state), later, probe)
            for e in range(gates):
                if iw[unsafe_offset=flags + e] != Int32(0) or ws[unsafe_offset=g_at + e] == Float32(0):
                    var rise = ws[unsafe_offset=root_at + e]
                    var value = ws[unsafe_offset=probe + e]
                    var aside = (rise > Float32(0) and not (value > Float32(0))) or (rise < Float32(0) and not (value < Float32(0)))
                    ws[unsafe_offset=g_at + e] = rise if aside else value
                    ws[unsafe_offset=root_at + e] = Float32(-1) if aside else later  # (-1: at once, at the reset's own time)
        for e in range(gates):
            var ga = ws[unsafe_offset=g_at + e]
            if (not young or ga != Float32(0)) and stepper_crossed(ga, ws[unsafe_offset=new_at + e], signs[unsafe_offset=e]):
                iw[unsafe_offset=list + active] = Int32(e)
                active += 1
        if active > 0:
            for a in range(active):  # small-loop(the step's few events)
                var e = Int(iw[unsafe_offset=list + a])
                var root = o.t_old
                if ws[unsafe_offset=root_at + e] >= Float32(0):
                    root = _root[M, False, True](ws, prm, spec, _Crossing[M, False, True](
                        ws, prm, spec, row, e, Float32(0), ws[unsafe_offset=root_at + e], o.t, ws[unsafe_offset=g_at + e], ws[unsafe_offset=new_at + e]))
                ws[unsafe_offset=root_at + a] = root  # (a <= e: no later bracket is written over)
                tl = pk_min(tl, root)
            if tl == o.t:
                _copy(ws, o.y, state, n)
            else:
                dd_eval[M](prm, tab, spec, ws, row, tl, weights, ws.unsafe_offset(state))
            # those whose roots the word does not separate have happened too
            _event_values[M, False, True](prm, spec, ws, ws.unsafe_offset(state), tl, probe)
            var kept = 0
            for a in range(active):  # small-loop(as above)
                var e = Int(iw[unsafe_offset=list + a])
                if ws[unsafe_offset=root_at + a] == tl or stepper_crossed(
                        ws[unsafe_offset=g_at + e], ws[unsafe_offset=probe + e], signs[unsafe_offset=e]):
                    iw[unsafe_offset=list + kept] = Int32(e)
                    kept += 1
            active = kept
        else:
            _copy(ws, new_at, g_at, gates)
    if tl >= due:
        iw[unsafe_offset=list + active] = Int32(gates)
        active += 1
    return active


@always_inline
def _reset[M: Int](mut o: PkOde, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, ys: FPtr, mut rows: Int, mut taken: Int, mut hits: Int, mut reached: Int,
                   mut next_break: Int) -> Int:
    """The resets of the events that happened at o.t, on the state at ws[o.y ..]. Answers the trajectory's state (DD_*); where it goes on the method waits for
    its start."""
    var n = o.n
    var ne = dp(spec, DP_NE)
    var nt = dp(spec, DP_NT)
    var gates = dp(spec, DP_GATES)
    var counts = DI_LEN
    var flags = counts + ne
    var list = flags + ne
    var own = dp(spec, DP_AT_RESET)
    var scr = own + RW_LEN + n + ne
    var plan = dp(spec, DP_RESET)
    var limits = prm.unsafe_offset(dp(spec, DP_LIMITS))
    while reached < nt and prm[unsafe_offset=dp(spec, DP_TIMES) + reached] <= o.t:  # small-loop(a time of t_eval at t0, where a reset is scheduled)
        for i in range(n):
            ys[unsafe_offset=i * nt + reached] = ws[unsafe_offset=o.y + i]
        reached += 1
    if nt == 0:  # (the time's row before the reset)
        var row = dd_row_at(spec, rows)
        for k in range(dp(spec, DP_ROW)):
            ws[unsafe_offset=row + k] = Float32(0)
        ws[unsafe_offset=row + R_START] = o.t
        ws[unsafe_offset=row + R_H] = Float32(1)
        ws[unsafe_offset=row + R_END] = o.t
        _copy(ws, o.y, row + dd_row_state(spec), n)
        rows += 1
        taken += 1
        ws[unsafe_offset=W_ROWS] = int_word(rows)
    if o.t != ws[unsafe_offset=own + RW_TIME]:
        for e in range(ne):
            iw[unsafe_offset=flags + e] = Int32(0)
        ws[unsafe_offset=own + RW_TIME] = o.t
    var ended = False
    var crowded = False
    var finite = True
    for a in range(Int(iw[unsafe_offset=DI_HAPPENED])):  # small-loop(the events of one time)
        var e = Int(iw[unsafe_offset=list + a])
        crowded = crowded or iw[unsafe_offset=flags + e] != Int32(0)
        iw[unsafe_offset=flags + e] = Int32(1)
        iw[unsafe_offset=counts + e] += Int32(1)
        var limit = word_int(limits[unsafe_offset=e])
        ended = ended or (limit > 0 and Int(iw[unsafe_offset=counts + e]) >= limit)
        var hit = dp(spec, DP_AT_HITS) + hits * dp(spec, DP_HIT)
        ws[unsafe_offset=hit] = int_word(e)
        ws[unsafe_offset=hit + 1] = o.t
        _copy(ws, o.y, hit + 2, n)
        if plan != 0:
            dd_run[M, RESETS=True](prm, spec, ws, ws.unsafe_offset(o.y), o.t, plan, scr, True)
            var answer = dd_values[False](prm, spec, ws, plan, scr, STEP_ASK_EVENTS)
            var line = e + (next_break if e == gates and dp(spec, DP_TIMED_ROWS) != 0 else 0)
            for i in range(n):
                var value = answer[unsafe_offset=line * n + i]
                ws[unsafe_offset=o.y + i] = value
                finite = finite and pk_finite(value)
        if e == gates:
            next_break += 1
        _copy(ws, o.y, hit + 2 + n, n)
        hits += 1
    var last = dp(spec, DP_AT_LAST)
    ws[unsafe_offset=last] = o.t
    _copy(ws, o.y, last + 1, n)
    if not finite:
        iw[unsafe_offset=DI_FAIL] = Int32(DD_NOT_FINITE)
        return DD_FAILED
    if ended:
        return DD_ENDED
    if not (o.t < prm[unsafe_offset=DC_SPAN]):
        return DD_DONE
    if crowded:
        iw[unsafe_offset=DI_FAIL] = Int32(DD_CROWDED)
        return DD_FAILED
    if dp(spec, DP_BY_PROGRAM) == 0:
        _ = _arrived(prm, spec, ws, o.t)
    _remember(spec, ws, o.t, 0 if plan != 0 else 1)
    iw[unsafe_offset=DI_WAITS] = Int32(DW_ANEW)
    return DD_RUNNING


def dd_solve[M: Int, ASKS: Bool = False, RESETS: Bool = False](
    y0: FPtr, args: FPtr, hist: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, ys: FPtr, start: Bool):
    """The trajectory's next DP_LAUNCH steps by the pair M. Every pointer but `prm` and `spec`, the call's own words, is this
    trajectory's: y0 (n, read where DP_JUMP), args, history_args, its workspace (DP_WORDS), its ints (`dd_ints`), its states at t_eval
    (n, DP_NT). ASKS (lane w1253): the programs call the library; `dd_asked` alone calls that instance, a step a call. RESETS: module note; never
    with ASKS."""
    comptime Field = DdField[M, ASKS, RESETS]
    var n = dp(spec, DP_N)
    var lags = dp(spec, DP_LAGS)
    var ne = dp(spec, DP_NE)
    var nt = dp(spec, DP_NT)
    var pb = dp(spec, DP_PB)
    var tab = pb + 2 * n
    var r_at = dp(spec, DP_AT_F)
    var by_program = dp(spec, DP_BY_PROGRAM) != 0
    var span = prm[unsafe_offset=DC_SPAN]
    var breaks = prm.unsafe_offset(dp(spec, DP_BREAKS))
    var nbreaks = dp(spec, DP_NBREAKS)
    var lag_at = dp(spec, DP_AT_LAG)
    var now_at = dp(spec, DP_AT_NOW)
    var ahead_at = dp(spec, DP_AT_AHEAD)
    var g_at = dp(spec, DP_AT_G)
    var new_at = dp(spec, DP_AT_G_NEW)
    var root_at = dp(spec, DP_AT_ROOTS)
    var x_at = dp(spec, DP_AT_X)
    var last_at = dp(spec, DP_AT_LAST)
    var weights = ws.unsafe_offset(dp(spec, DP_AT_WEIGHTS))
    var times = prm.unsafe_offset(dp(spec, DP_TIMES))
    var o = ode_layout[M](n, dp(spec, DP_AT_SOLVER), 0, prm[unsafe_offset=pb], prm[unsafe_offset=DC_MAX_STEP], prm[unsafe_offset=DC_FIRST_STEP])
    if start:
        for k in range(dd_ints(ne)):
            iw[unsafe_offset=k] = Int32(0)
        for k in range(W_LEN):
            ws[unsafe_offset=k] = Float32(0)  # (no row, the solution known up to t0)
        for j in range(lags):
            ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j] = int_word(0)
        var nargs = dp(spec, DP_NARGS)
        stepper_args(ws.unsafe_offset(r_at), n + lags * n, args, nargs)
        if by_program:
            stepper_args(ws.unsafe_offset(dp(spec, DP_AT_TAU)), n, args, nargs)
        if dp(spec, DP_GATES) > 0:
            stepper_args(ws.unsafe_offset(dp(spec, DP_AT_EVENTS)), n + lags * n, args, nargs)
        stepper_args(ws.unsafe_offset(dp(spec, DP_AT_HIST)), 0, hist, dp(spec, DP_NHIST))
        if dp(spec, DP_JUMP) != 0:
            for i in range(n):
                ws[unsafe_offset=o.y + i] = y0[unsafe_offset=i]
        else:
            dd_history[ASKS](prm, spec, ws, ws.unsafe_offset(o.y))
        # t0 itself is the first time remembered: the order of the derivative that jumps there
        ws[unsafe_offset=dp(spec, DP_AT_SEEN)] = Float32(0)
        ws[unsafe_offset=dp(spec, DP_AT_SEEN) + dp(spec, DP_SEEN_ROOM)] = int_word(0 if dp(spec, DP_JUMP) != 0 else 1)
        ws[unsafe_offset=W_SEEN] = int_word(1)
        comptime if RESETS:
            o.t = Float32(0)
            o.t_old = Float32(0)
            o.h_abs = Float32(0)
            o.h_prev = Float32(0)
            ws[unsafe_offset=dp(spec, DP_AT_RESET) + RW_TIME] = Float32(-1)
            if dp(spec, DP_RESET) != 0:
                stepper_args(ws.unsafe_offset(dp(spec, DP_AT_RESET) + RW_LEN + n + ne), n + lags * n, args, nargs)
            iw[unsafe_offset=DI_WAITS] = Int32(DW_ANEW)
            if nbreaks > 0 and not (breaks[unsafe_offset=0] > Float32(0)):  # (a reset scheduled for t0 itself)
                iw[unsafe_offset=DI_WAITS] = Int32(DW_RESET)
                iw[unsafe_offset=DI_HAPPENED] = Int32(1)
                iw[unsafe_offset=DI_LEN + 2 * ne] = Int32(dp(spec, DP_GATES))
        else:
            ode_start[Field, M](o, ws, prm, pb, spec, r_at, breaks[unsafe_offset=0] if nbreaks > 0 else span)
            if by_program:
                dd_run[M, ASKS](prm, spec, ws, ws.unsafe_offset(o.y), Float32(0), 0, 0, False)
                _copy(ws, lag_at, now_at, lags)
            if ne > 0:
                _event_values[M, ASKS, RESETS](prm, spec, ws, ws.unsafe_offset(o.y), Float32(0), g_at)
    else:
        var was = Int(iw[unsafe_offset=DI_STATE])
        if was == DD_FULL_ROWS or was == DD_FULL_HITS:  # (the caller has made room)
            iw[unsafe_offset=DI_STATE] = Int32(DD_RUNNING)
        elif was != DD_RUNNING:
            return
        o.t = ws[unsafe_offset=W_T]
        o.t_old = ws[unsafe_offset=W_T_OLD]
        o.h_abs = ws[unsafe_offset=W_H]
        o.h_prev = ws[unsafe_offset=W_H_PREV]
        o.nfev = Int(iw[unsafe_offset=DI_NFEV])
    var state = DD_RUNNING
    var rows = word_int(ws[unsafe_offset=W_ROWS])
    var hits = Int(iw[unsafe_offset=DI_HITS])
    var reached = Int(iw[unsafe_offset=DI_TIMES])
    var next_break = Int(iw[unsafe_offset=DI_BREAK])
    var fresh = Int(iw[unsafe_offset=DI_FRESH])
    var taken = Int(iw[unsafe_offset=DI_TAKEN])
    for _ in range(dp(spec, DP_LAUNCH)):  # driver-loop: over the steps of one launch
        if ne > 0 and hits + ne > dp(spec, DP_HITS_ROOM):
            state = DD_FULL_HITS
            break
        if rows >= dp(spec, DP_ROOM):
            var left = _dropped(prm, spec, ws, rows, o.t)
            if left < 0:
                state = DD_FULL_ROWS
                break
            rows = left
            ws[unsafe_offset=W_ROWS] = int_word(rows)
        comptime if RESETS:
            if Int(iw[unsafe_offset=DI_WAITS]) == DW_RESET:
                state = _reset[M](o, prm, spec, ws, iw, ys, rows, taken, hits, reached, next_break)
                if state != DD_RUNNING:
                    break
                continue
        # how far the step may go
        var bound = span
        if next_break < nbreaks:
            bound = breaks[unsafe_offset=next_break]
        ws[unsafe_offset=W_SHORT] = Float32(0)
        comptime if RESETS:
            bound = pk_min(bound, span)
            if not by_program:
                bound = _arrival(prm, spec, ws, bound)
            if Int(iw[unsafe_offset=DI_WAITS]) == DW_ANEW:
                _begun[M](o, prm, spec, ws, iw, bound)
        if by_program:
            var shortest = prm[unsafe_offset=DC_MAX_STEP]
            for j in range(lags):
                shortest = pk_min(pk_s(o.t, ws[unsafe_offset=now_at + j]), shortest)
            o.max_step = shortest
            if not (shortest > Float32(0)):
                state = DD_FAILED
                iw[unsafe_offset=DI_FAIL] = Int32(DD_VANISHED)
                break
        var wanted = o.h_abs
        var row = dd_row_at(spec, rows)
        var status = PK_ODE_OK
        var crossed = -1  # the delay whose delayed time passes a remembered time at the step's end
        var backward = False
        for again in range(_AGAIN):  # small-loop(the step, then the shorter one to a crossing found in it)
            status = ode_step[Field, M](o, ws, iw, prm, pb, spec, r_at, bound)
            if status != PK_ODE_OK:
                break
            _copy(ws, lag_at, ahead_at, lags)  # (the step's last evaluation is that of its end)
            ode_prepare[Field, M](o, ws, prm, pb, spec, r_at)
            _store[M](spec, ws, o, row, fresh)
            if not by_program or (crossed >= 0 and o.t == bound):
                break
            crossed = -1
            var when = o.t
            var found = _first_crossing[M, ASKS, RESETS](prm, spec, ws, row, o.t_old, o.t, when, backward)
            if found < 0:
                break
            var near = pk_m(_NEAR, o.t)
            var at_start = when <= pk_a(o.t_old, near)
            if not at_start:
                crossed = found
            if again == _AGAIN - 1 or (not at_start and pk_a(when, near) >= o.t):
                break
            # the step again: to end at the crossing, or (rounding had left its start on the crossing's other side) from its other side
            _copy(ws, o.yo, o.y, n)
            _copy(ws, o.k, o.f, n)
            o.t = o.t_old
            if at_start:
                o.h_abs = o.h_prev
                var jumped = _passed(spec, ws, found, backward, o.t)
                if jumped > 0:
                    fresh = jumped
                    Field.rhs(prm, pb, spec, n, ws, o.y, r_at, o.f, o.t)
                    o.nfev += 1
            else:
                o.h_abs = pk_s(when, o.t)
                bound = when
        if status != PK_ODE_OK:
            state = DD_FAILED
            var vanished = status == PK_ODE_TOO_SMALL and ws[unsafe_offset=W_SHORT] != Float32(0)
            iw[unsafe_offset=DI_FAIL] = Int32(DD_VANISHED if vanished else status)
            break
        # the time and the state the step ends at: a terminal event moves both back
        var tl = o.t
        var y_at = o.y
        var ended = False
        var happened = 0  # with resets: the events the step ends at
        comptime if RESETS:
            happened = _happened[M](o, prm, spec, ws, iw, row, breaks[unsafe_offset=next_break] if next_break < nbreaks else _NONE, tl)
            if tl < o.t:
                y_at = dp(spec, DP_AT_RESET) + RW_LEN
        if not RESETS and ne > 0:
            _event_values[M, ASKS, RESETS](prm, spec, ws, ws.unsafe_offset(o.y), o.t, new_at)
            var signs = prm.unsafe_offset(dp(spec, DP_SIGNS))
            var limits = prm.unsafe_offset(dp(spec, DP_LIMITS))
            var active = 0
            for e in range(ne):
                var ga = ws[unsafe_offset=g_at + e]
                var gb = ws[unsafe_offset=new_at + e]
                var root = _NONE
                if stepper_crossed(ga, gb, signs[unsafe_offset=e]):
                    root = _root[M, ASKS, RESETS](ws, prm, spec, _Crossing[M, ASKS, RESETS](
                        ws, prm, spec, row, e, Float32(0), o.t_old, o.t, ga, gb))
                    active += 1
                ws[unsafe_offset=root_at + e] = root
            for _ in range(active):  # small-loop(the step's few events, the earliest first)
                var e = 0
                for k in range(1, ne):
                    if ws[unsafe_offset=root_at + k] < ws[unsafe_offset=root_at + e]:
                        e = k
                var when = ws[unsafe_offset=root_at + e]
                ws[unsafe_offset=root_at + e] = _NONE
                var hit = dp(spec, DP_AT_HITS) + hits * (2 + n)
                ws[unsafe_offset=hit] = int_word(e)
                ws[unsafe_offset=hit + 1] = when
                if when == o.t:
                    _copy(ws, o.y, hit + 2, n)
                else:
                    dd_eval[M](prm, tab, spec, ws, row, when, weights, ws.unsafe_offset(hit + 2))
                hits += 1
                iw[unsafe_offset=DI_LEN + e] += Int32(1)
                var limit = word_int(limits[unsafe_offset=e])
                if limit > 0 and Int(iw[unsafe_offset=DI_LEN + e]) >= limit:
                    ended = True
                    tl = when
                    y_at = hit + 2
                    break
            _copy(ws, new_at, g_at, ne)
        while reached < nt and times[unsafe_offset=reached] <= tl:  # driver-loop: over the times of t_eval inside the step
            var t = times[unsafe_offset=reached]
            if t == o.t:
                _copy(ws, o.y, x_at, n)
            else:
                dd_eval[M](prm, tab, spec, ws, row, t, weights, ws.unsafe_offset(x_at))
            for i in range(n):
                ys[unsafe_offset=i * nt + reached] = ws[unsafe_offset=x_at + i]
            reached += 1
        # the step is the solution's
        rows += 1
        taken += 1
        fresh = 0
        ws[unsafe_offset=W_ROWS] = int_word(rows)
        ws[unsafe_offset=W_KNOWN] = o.t
        ws[unsafe_offset=last_at] = tl
        _copy(ws, y_at, last_at + 1, n)
        comptime if RESETS:
            if happened > 0:  # (the step is cut there; what would have come later in it is found again after the resets)
                if tl < o.t:
                    _copy(ws, y_at, o.y, n)
                    o.t = tl
                    ws[unsafe_offset=row + R_END] = tl
                    ws[unsafe_offset=W_KNOWN] = tl
                iw[unsafe_offset=DI_HAPPENED] = Int32(happened)
                iw[unsafe_offset=DI_WAITS] = Int32(DW_RESET)
                continue
        if ended or not (o.t < span):
            state = DD_ENDED if ended else DD_DONE
            break
        if o.t == bound and wanted > o.h_abs:  # (a step cut to end on a time does not shorten the next one)
            o.h_abs = wanted
        if by_program:
            if crossed >= 0:
                fresh = _all_passed(spec, ws, crossed, backward, o.t)
            _copy(ws, ahead_at, now_at, lags)
        elif RESETS:
            fresh = _arrived(prm, spec, ws, o.t)
        elif next_break < nbreaks and o.t == breaks[unsafe_offset=next_break]:
            next_break += 1
            var changed = _set_sides(prm, spec, ws, o.t)
            fresh = changed if dp(spec, DP_JUMP) != 0 else 0
        if fresh > 0:  # (the equation's right-hand limit)
            Field.rhs(prm, pb, spec, n, ws, o.y, r_at, o.f, o.t)
            o.nfev += 1
    if state == DD_FAILED or state == DD_ENDED:
        for j in range(reached, nt):  # driver-loop: over the times the trajectory did not reach
            for i in range(n):
                ys[unsafe_offset=i * nt + j] = _nd_nan()
        if taken == 0:
            ws[unsafe_offset=last_at] = Float32(0)
            _copy(ws, o.y, last_at + 1, n)
    ws[unsafe_offset=W_T] = o.t
    ws[unsafe_offset=W_T_OLD] = o.t_old
    ws[unsafe_offset=W_H] = o.h_abs
    ws[unsafe_offset=W_H_PREV] = o.h_prev
    iw[unsafe_offset=DI_STATE] = Int32(state)
    iw[unsafe_offset=DI_NFEV] = Int32(o.nfev)
    iw[unsafe_offset=DI_TIMES] = Int32(reached)
    iw[unsafe_offset=DI_BREAK] = Int32(next_break)
    iw[unsafe_offset=DI_HITS] = Int32(hits)
    iw[unsafe_offset=DI_TAKEN] = Int32(taken)
    iw[unsafe_offset=DI_FRESH] = Int32(fresh)


@always_inline
def dd_report_ints(ne: Int) -> Int:
    """Lane w1253: the ints beside a trajectory's own that a call whose programs call the library has: their copy at the last
    step, then the report of a run (optimize/asked_step_cells.mojo)."""
    return dd_ints(ne) + SR_LEN


def dd_asked[M: Int](y0: FPtr, args: FPtr, hist: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, beside: IPtr, ys: FPtr, which: Int,
                     tapes: Int, start: Bool):
    """Trajectory `which`'s (of `tapes`) run of a round (lane w1253; optimize/asked_step_cells.mojo): `dd_solve` a step at a time (DP_LAUNCH is 1), the
    fixed part of the workspace and the ints kept before each, until a step asks what the tape does not answer: then they are put
    back and the report, behind `beside`'s first `dd_ints` words, says what was asked. A row of the history buffer and an event's are
    written behind those the trajectory has, so such a step's are written again. Rows that no delay reaches any more are dropped
    HERE, before the state is kept: `dd_solve` then finds room, and moves none in a step that may be put back."""
    var ints = dd_ints(dp(spec, DP_NE))
    var d = dp(spec, DP_ASK_D)
    var room = dp(spec, DP_ASK_ROOM)
    var fixed = dp(spec, DP_AT_ASK)
    var scr = ws.unsafe_offset(fixed)
    var saved = scr.unsafe_offset(step_saved_at(d, room))
    step_run_begins(scr, dp(spec, DP_ASKS), tapes, which, dp(spec, DP_ASK_ROWS), d, room, start)
    var first = word_int(scr[unsafe_offset=SA_BEGUN]) == 0
    if not first and (Int(iw[unsafe_offset=DI_STATE]) == DD_FULL_ROWS or Int(iw[unsafe_offset=DI_STATE]) == DD_FULL_HITS):
        iw[unsafe_offset=DI_STATE] = Int32(DD_RUNNING)  # (the caller has made room)
    while first or Int(iw[unsafe_offset=DI_STATE]) == DD_RUNNING:  # driver-loop: over the steps of one run
        if not first:
            var rows = word_int(ws[unsafe_offset=W_ROWS])
            if rows >= dp(spec, DP_ROOM):
                var left = _dropped(prm, spec, ws, rows, ws[unsafe_offset=W_T])
                if left >= 0:
                    ws[unsafe_offset=W_ROWS] = int_word(left)
            step_copy(ws, saved, fixed)
            step_copy_ints(iw, beside, ints)
        dd_solve[M, True](y0, args, hist, prm, spec, ws, iw, ys, first)
        if step_asked(scr):
            if first:
                iw[unsafe_offset=DI_STATE] = Int32(DD_RUNNING)
            else:
                step_copy(saved, ws, fixed)
                step_copy_ints(beside, iw, ints)
            break
        step_taken(scr)
        scr[unsafe_offset=SA_BEGUN] = int_word(1)
        first = False
    step_report(scr, beside.unsafe_offset(ints))


@always_inline
def dd_step_at(spec: IPtr, ws: FPtr, iw: IPtr, r: Int, mut t: Float32) -> Int:
    """Time r of the solver's own, 0 .. the steps taken, and where the workspace holds the state there: a step's start, or the end."""
    if r < Int(iw[unsafe_offset=DI_TAKEN]):
        var row = dd_row_at(spec, r)
        t = ws[unsafe_offset=row + R_START]
        return row + dd_row_state(spec)
    var last = dp(spec, DP_AT_LAST)
    t = ws[unsafe_offset=last]
    return last + 1
