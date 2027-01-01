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

THE WORD W is the call's (lane S10b; pkpd/width_steps.mojo): float32, or a binary64 in 64 bits (dtype='float64'), one body, its words compared
through core/width_words.mojo. Programs that call the library are float32's alone (`dd_asked`). No allocation, no state."""
from core.width_words import ueq, uge, ugt, ule, ult, unan
from dde.extension import dd_eval, dd_row_at
from dde.field import DdField, dd_history, dd_run, dd_values
from dde.words import (
    DC_FIRST_STEP, DC_GAP, DC_MAX_STEP, DC_REACH, DC_SPAN, DD_DONE, DD_ENDED, DD_FAILED, DD_FULL_HITS, DD_FULL_ROWS, DD_RUNNING,
    DD_SEEN, DD_VANISHED, DI_BREAK, DI_FAIL, DI_FRESH, DI_HITS, DI_LEN, DI_NFEV, DI_SEEN, DI_STATE, DI_TAKEN, DI_TIMES,
    DP_ASKS, DP_ASK_D, DP_ASK_ROOM, DP_ASK_ROWS, DP_AT_ASK, DP_AT_AHEAD, DP_AT_BRENT, DP_AT_EVENTS, DP_AT_F, DP_AT_G, DP_AT_G_NEW, DP_AT_HIST, DP_AT_HITS, DP_AT_LAG, DP_AT_LAST, DP_AT_NOW,
    DP_AT_ROOTS, DP_AT_SEEN, DP_AT_SIDE, DP_AT_SOLVER, DP_AT_TAU, DP_AT_WEIGHTS, DP_AT_X, DP_BREAKS, DP_BY_PROGRAM, DP_EVENTS,
    DP_HITS_ROOM, DP_JUMP, DP_KEEP, DP_LAGS, DP_LAUNCH, DP_LIMITS, DP_N, DP_NARGS, DP_NBREAKS, DP_NE, DP_NHIST, DP_NT, DP_ORDER,
    DP_PB, DP_ROOM, DP_ROW, DP_SIGNS, DP_TAU, DP_TIMES, R_END, R_FRESH, R_H, R_SIDES, R_START, W_H, W_H_PREV, W_KNOWN, W_LEN, W_ROWS,
    W_SHORT, W_T, W_T_OLD, dd_ints, dd_row_state, dp,
)
from optimize.asked_step_cells import (  # lane w1253: read by the instances with ASKS alone
    SA_BEGUN, SR_LEN, STEP_ASK_EVENTS, step_asked, step_copy, step_copy_ints, step_report, step_run_begins,
    step_saved_at, step_taken,
)
from optimize.root_body import RR_X, root_brent
from optimize.scalar_body import OptScalarFn
from optimize.stepper_field import stepper_args, stepper_crossed, stepper_int
from pkpd.bodies import FPtr, IPtr
from pkpd.ode_bodies import (
    OdeState, PK_ODE_OK, PK_ODE_TOO_SMALL, ode_layout, ode_pair_prepare, ode_pair_start, ode_pair_step, ode_rk_rows,
)
from pkpd.width_steps import WPtr, oa, om, omin, onum, os
from usermodel.arith import int_word, word_int

#: the root finder as integrate.solve_ivp calls it (optimize/ivp_body.mojo)
comptime _XTOL = 8.881784197001252e-16
comptime _MAXITER = 100
#: how often one step is made again to a crossing found in it, before it is taken as it is
comptime _AGAIN = 8


@always_inline
def _near[W: DType]() -> Scalar[W]:
    """Eight spacings of the word: a crossing this near a step's end is at it."""
    return onum[W, 1.7763568394002505e-15]() if W == DType.uint64 else onum[W, 9.5367431640625e-07]()


@always_inline
def _none[W: DType]() -> Scalar[W]:
    """The time of an event that did not happen in the step: after every other."""
    return onum[W, 1.7e308]() if W == DType.uint64 else onum[W, 3.0e38]()


struct _Crossing[W: DType, M: Int, ASKS: Bool = False](Movable, OptScalarFn):
    """A number along the last step's interpolant whose zero is looked for: event `which`, or (which = -1 - j) delay j's delayed time less
    `level`. Its values at the step's two ends are the ones that showed the crossing, so the bracket's signs hold whatever the
    interpolant's rounding. (A struct field cannot expose AnyOrigin: the pointers are held untracked; the caller's words outlive every
    call. It is made on the thread that runs it and never captured by a launch.)"""

    var ws: MutPointer[Scalar[Self.W], MutUntrackedOrigin]
    var prm: MutPointer[Scalar[Self.W], MutUntrackedOrigin]
    var spec: MutPointer[Int32, MutUntrackedOrigin]
    var row: Int
    var which: Int
    var level: Scalar[Self.W]
    var a: Scalar[Self.W]
    var b: Scalar[Self.W]
    var at_a: Scalar[Self.W]
    var at_b: Scalar[Self.W]

    def __init__(out self, ws: WPtr[Self.W], prm: WPtr[Self.W], spec: IPtr, row: Int, which: Int, level: Scalar[Self.W], a: Scalar[Self.W],
                 b: Scalar[Self.W], at_a: Scalar[Self.W], at_b: Scalar[Self.W]):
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
        return self.at_in[DType.float32](t)

    @always_inline
    def at_in[V: DType](self, t: Scalar[V]) -> Scalar[V]:
        """V is the crossing's own word: what the root finder is called with."""
        var when = rebind[Scalar[Self.W]](t)
        if ueq(when, self.a):
            return rebind[Scalar[V]](self.at_a)
        if ueq(when, self.b):
            return rebind[Scalar[V]](self.at_b)
        var ws = self.ws.unsafe_origin_cast[MutAnyOrigin]()
        var prm = self.prm.unsafe_origin_cast[MutAnyOrigin]()
        var spec = self.spec.unsafe_origin_cast[MutAnyOrigin]()
        var x = ws.unsafe_offset(dp(spec, DP_AT_X))
        dd_eval[Self.M](prm, dp(spec, DP_PB) + 2 * dp(spec, DP_N), spec, ws, self.row, when, ws.unsafe_offset(dp(spec, DP_AT_WEIGHTS)), x)
        var plan = dp(spec, DP_EVENTS)
        dd_run[Self.M, Self.ASKS](prm, spec, ws, x, when, plan, dp(spec, DP_AT_EVENTS), self.which >= 0)
        if self.which < 0:
            return rebind[Scalar[V]](os(ws[unsafe_offset=dp(spec, DP_AT_LAG) - 1 - self.which], self.level))
        return rebind[Scalar[V]](dd_values[Self.ASKS](prm, spec, ws, plan, dp(spec, DP_AT_EVENTS), STEP_ASK_EVENTS)[unsafe_offset=self.which])


@always_inline
def _root[W: DType, //, M: Int, ASKS: Bool](ws: WPtr[W], prm: WPtr[W], spec: IPtr, crossing: _Crossing[W, M, ASKS]) -> Scalar[W]:
    var words = ws.unsafe_offset(dp(spec, DP_AT_BRENT))
    root_brent[_Crossing[W, M, ASKS], False, W](crossing, crossing.a, crossing.b, onum[W, _XTOL](), onum[W, 0.0](), _MAXITER, words)
    return words[unsafe_offset=RR_X]


@always_inline
def _event_values[W: DType, //, M: Int, ASKS: Bool](prm: WPtr[W], spec: IPtr, ws: WPtr[W], y: WPtr[W], t: Scalar[W], dst: Int):
    """Every event at (t, y) into ws[dst ..]."""
    var plan = dp(spec, DP_EVENTS)
    dd_run[M, ASKS](prm, spec, ws, y, t, plan, dp(spec, DP_AT_EVENTS), True)
    var v = dd_values[ASKS](prm, spec, ws, plan, dp(spec, DP_AT_EVENTS), STEP_ASK_EVENTS)
    for e in range(dp(spec, DP_NE)):
        ws[unsafe_offset=dst + e] = v[unsafe_offset=e]


@always_inline
def _copy[W: DType, //](ws: WPtr[W], src: Int, dst: Int, count: Int):
    for k in range(count):
        ws[unsafe_offset=dst + k] = ws[unsafe_offset=src + k]


@always_inline
def _set_sides[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], t: Scalar[W]) -> Int:
    """Of constant delays: which read the solution over a step that starts at t; 1 + the last one that has changed, 0 when none has."""
    var changed = 0
    var from_t = oa(t, prm[unsafe_offset=DC_GAP])
    for j in range(dp(spec, DP_LAGS)):
        var side = 1 if uge(from_t, prm[unsafe_offset=dp(spec, DP_TAU) + j]) else 0
        var at = dp(spec, DP_AT_SIDE) + j
        if word_int(ws[unsafe_offset=at]) != side:
            ws[unsafe_offset=at] = stepper_int[W](side)
            changed = j + 1
    return changed


@always_inline
def _store[W: DType, //, M: Int](spec: IPtr, ws: WPtr[W], o: OdeState[W], row: Int, fresh: Int):
    """The step that has just been made as the row at ws[row ..]."""
    var n = o.n
    var lags = dp(spec, DP_LAGS)
    ws[unsafe_offset=row + R_START] = o.t_old
    ws[unsafe_offset=row + R_H] = o.h_prev
    ws[unsafe_offset=row + R_END] = o.t
    ws[unsafe_offset=row + R_FRESH] = stepper_int[W](fresh)
    for j in range(lags):
        var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
        ws[unsafe_offset=row + R_SIDES + j] = stepper_int[W](1 if side > 0 else 0)
    var y = row + dd_row_state(spec)
    _copy(ws, o.yo, y, n)
    _copy(ws, o.k, y + n, ode_rk_rows(M) * n)


@always_inline
def _dropped[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], rows: Int, t: Scalar[W]) -> Int:
    """The rows left once those that end before the largest delay's reach from t are gone and the others moved to the front; -1 where
    fewer than half would go, for then the buffer is made longer: so a row is moved at most once a step on the average."""
    if dp(spec, DP_KEEP) != 0:
        return -1
    var least = os(os(t, prm[unsafe_offset=DC_REACH]), prm[unsafe_offset=DC_GAP])
    var gone = 0
    while gone < rows and ult(ws[unsafe_offset=dd_row_at(spec, gone) + R_END], least):
        gone += 1
    if 2 * gone < rows:
        return -1
    var from_at = dd_row_at(spec, gone)
    var to_at = dd_row_at(spec, 0)
    for k in range((rows - gone) * dp(spec, DP_ROW)):  # (ascending, and to_at is before from_at)
        ws[unsafe_offset=to_at + k] = ws[unsafe_offset=from_at + k]
    return rows - gone


@always_inline
def _first_crossing[W: DType, //, M: Int, ASKS: Bool](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, row: Int, a: Scalar[W], b: Scalar[W],
                                                      mut when: Scalar[W], mut backward: Bool) -> Int:
    """The delay whose delayed time is the first to pass a remembered time inside the step (a, b) at ws[row ..], -1 for none; `when`: the
    time; `backward`: it passes it toward smaller times, as it does where the delay grows faster than the time. DP_AT_NOW and
    DP_AT_AHEAD hold the delayed times at the two ends."""
    var found = -1
    var seen = Int(iw[unsafe_offset=DI_SEEN])
    var seen_at = dp(spec, DP_AT_SEEN)
    var near = om(_near[W](), b)
    for j in range(dp(spec, DP_LAGS)):
        var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
        var before = ws[unsafe_offset=dp(spec, DP_AT_NOW) + j]
        var after = ws[unsafe_offset=dp(spec, DP_AT_AHEAD) + j]
        var up = side < seen and uge(after, ws[unsafe_offset=seen_at + side])
        # (by more than rounding: a delayed time that stands at the time it passed last has not gone back)
        var down = not up and side > 0 and ult(oa(after, near), ws[unsafe_offset=seen_at + side - 1])
        if not (up or down):
            continue
        var level = ws[unsafe_offset=seen_at + (side if up else side - 1)]
        var at_a = os(before, level)
        var at_b = os(after, level)
        var root = a  # rounding left the step's start on the other side already
        if ult(at_a, onum[W, 0.0]()) != ult(at_b, onum[W, 0.0]()):
            root = _root[M, ASKS](ws, prm, spec, _Crossing[W, M, ASKS](ws, prm, spec, row, -1 - j, level, a, b, at_a, at_b))
        if found < 0 or ult(root, when):
            found = j
            when = root
            backward = down
    return found


@always_inline
def _passed[W: DType, //](spec: IPtr, ws: WPtr[W], iw: IPtr, j: Int, backward: Bool, t: Scalar[W]) -> Int:
    """Delay j's delayed time has passed the remembered time beside it. The solution's derivative of the next order jumps at t, which is
    remembered too where that still matters to the pair. Answers j + 1 where the time passed is t0 and the state jumps there,
    else 0."""
    var side_at = dp(spec, DP_AT_SIDE) + j
    var side = word_int(ws[unsafe_offset=side_at])
    var seen = Int(iw[unsafe_offset=DI_SEEN])
    var seen_at = dp(spec, DP_AT_SEEN)
    var orders = DI_LEN + dp(spec, DP_NE)
    var passed = side - 1 if backward else side
    ws[unsafe_offset=side_at] = stepper_int[W](side - 1 if backward else side + 1)
    var order = Int(iw[unsafe_offset=orders + passed]) + 1
    if order < dp(spec, DP_ORDER) and seen < DD_SEEN and ugt(t, ws[unsafe_offset=seen_at + seen - 1]):
        ws[unsafe_offset=seen_at + seen] = t
        iw[unsafe_offset=orders + seen] = Int32(order)
        iw[unsafe_offset=DI_SEEN] = Int32(seen + 1)
    return j + 1 if passed == 0 and dp(spec, DP_JUMP) != 0 else 0


@always_inline
def _all_passed[W: DType, //](spec: IPtr, ws: WPtr[W], iw: IPtr, first: Int, backward: Bool, t: Scalar[W]) -> Int:
    """`_passed` of delay `first`, for which the step ended at t, and of every other whose delayed time stands at its next remembered time
    there but for rounding."""
    var changed = _passed(spec, ws, iw, first, backward, t)
    var near = om(_near[W](), t)
    for j in range(dp(spec, DP_LAGS)):
        if j == first:
            continue
        var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
        if side >= Int(iw[unsafe_offset=DI_SEEN]):
            continue
        var level = ws[unsafe_offset=dp(spec, DP_AT_SEEN) + side]
        if ult(level, t) and uge(oa(ws[unsafe_offset=dp(spec, DP_AT_AHEAD) + j], near), level):
            var also = _passed(spec, ws, iw, j, False, t)
            changed = also if also > 0 else changed
    return changed


def dd_solve[W: DType, //, M: Int, ASKS: Bool = False](y0: WPtr[W], args: WPtr[W], hist: WPtr[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W],
                                                       iw: IPtr, ys: WPtr[W], start: Bool):
    """The trajectory's next DP_LAUNCH steps by the pair M. Every pointer but `prm` and `spec`, the call's own words, is this
    trajectory's: y0 (n, read where DP_JUMP), args, history_args, its workspace (DP_WORDS), its ints (`dd_ints`), its states at t_eval
    (n, DP_NT). ASKS (lane w1253): the programs call the library; `dd_asked` alone calls that instance, a step a call."""
    comptime Field = DdField[M, ASKS]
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
    var zero = onum[W, 0.0]()
    var o = ode_layout[M, W](n, dp(spec, DP_AT_SOLVER), 0, prm[unsafe_offset=pb], prm[unsafe_offset=DC_MAX_STEP], prm[unsafe_offset=DC_FIRST_STEP])
    if start:
        for k in range(dd_ints(ne)):
            iw[unsafe_offset=k] = Int32(0)
        for k in range(W_LEN):
            ws[unsafe_offset=k] = zero  # (no row, the solution known up to t0)
        for j in range(lags):
            ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j] = stepper_int[W](0)
        var nargs = dp(spec, DP_NARGS)
        stepper_args[W](ws.unsafe_offset(r_at), n + lags * n, args, nargs)
        if by_program:
            stepper_args[W](ws.unsafe_offset(dp(spec, DP_AT_TAU)), n, args, nargs)
        if ne > 0:
            stepper_args[W](ws.unsafe_offset(dp(spec, DP_AT_EVENTS)), n + lags * n, args, nargs)
        stepper_args[W](ws.unsafe_offset(dp(spec, DP_AT_HIST)), 0, hist, dp(spec, DP_NHIST))
        if dp(spec, DP_JUMP) != 0:
            for i in range(n):
                ws[unsafe_offset=o.y + i] = y0[unsafe_offset=i]
        else:
            dd_history[ASKS](prm, spec, ws, ws.unsafe_offset(o.y))
        # t0 itself is the first time remembered: the order of the derivative that jumps there
        ws[unsafe_offset=dp(spec, DP_AT_SEEN)] = zero
        iw[unsafe_offset=DI_LEN + ne] = Int32(0 if dp(spec, DP_JUMP) != 0 else 1)
        iw[unsafe_offset=DI_SEEN] = Int32(1)
        ode_pair_start[Field, M, W](o, ws, prm, pb, spec, r_at, breaks[unsafe_offset=0] if nbreaks > 0 else span)
        if by_program:
            dd_run[M, ASKS](prm, spec, ws, ws.unsafe_offset(o.y), zero, 0, 0, False)
            _copy(ws, lag_at, now_at, lags)
        if ne > 0:
            _event_values[M, ASKS](prm, spec, ws, ws.unsafe_offset(o.y), zero, g_at)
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
            ws[unsafe_offset=W_ROWS] = stepper_int[W](rows)
        # how far the step may go
        var bound = span
        if next_break < nbreaks:
            bound = breaks[unsafe_offset=next_break]
        ws[unsafe_offset=W_SHORT] = zero
        if by_program:
            var shortest = prm[unsafe_offset=DC_MAX_STEP]
            for j in range(lags):
                shortest = omin(os(o.t, ws[unsafe_offset=now_at + j]), shortest)
            o.max_step = shortest
            if not ugt(shortest, zero):
                state = DD_FAILED
                iw[unsafe_offset=DI_FAIL] = Int32(DD_VANISHED)
                break
        var wanted = o.h_abs
        var row = dd_row_at(spec, rows)
        var status = PK_ODE_OK
        var crossed = -1  # the delay whose delayed time passes a remembered time at the step's end
        var backward = False
        for again in range(_AGAIN):  # small-loop(the step, then the shorter one to a crossing found in it)
            status = ode_pair_step[Field, M, W](o, ws, prm, pb, spec, r_at, bound)
            if status != PK_ODE_OK:
                break
            _copy(ws, lag_at, ahead_at, lags)  # (the step's last evaluation is that of its end)
            ode_pair_prepare[Field, M, W](o, ws, prm, pb, spec, r_at)
            _store[M](spec, ws, o, row, fresh)
            if not by_program or (crossed >= 0 and ueq(o.t, bound)):
                break
            crossed = -1
            var when = o.t
            var found = _first_crossing[M, ASKS](prm, spec, ws, iw, row, o.t_old, o.t, when, backward)
            if found < 0:
                break
            var near = om(_near[W](), o.t)
            var at_start = ule(when, oa(o.t_old, near))
            if not at_start:
                crossed = found
            if again == _AGAIN - 1 or (not at_start and uge(oa(when, near), o.t)):
                break
            # the step again: to end at the crossing, or (rounding had left its start on the crossing's other side) from its other side
            _copy(ws, o.yo, o.y, n)
            _copy(ws, o.k, o.f, n)
            o.t = o.t_old
            if at_start:
                o.h_abs = o.h_prev
                var jumped = _passed(spec, ws, iw, found, backward, o.t)
                if jumped > 0:
                    fresh = jumped
                    Field.rhs_in[W](prm, pb, spec, n, ws, o.y, r_at, o.f, o.t)
                    o.nfev += 1
            else:
                o.h_abs = os(when, o.t)
                bound = when
        if status != PK_ODE_OK:
            state = DD_FAILED
            var vanished = status == PK_ODE_TOO_SMALL and not ueq(ws[unsafe_offset=W_SHORT], zero)
            iw[unsafe_offset=DI_FAIL] = Int32(DD_VANISHED if vanished else status)
            break
        # the time and the state the step ends at: a terminal event moves both back
        var tl = o.t
        var y_at = o.y
        var ended = False
        if ne > 0:
            _event_values[M, ASKS](prm, spec, ws, ws.unsafe_offset(o.y), o.t, new_at)
            var signs = prm.unsafe_offset(dp(spec, DP_SIGNS))
            var limits = prm.unsafe_offset(dp(spec, DP_LIMITS))
            var active = 0
            for e in range(ne):
                var ga = ws[unsafe_offset=g_at + e]
                var gb = ws[unsafe_offset=new_at + e]
                var root = _none[W]()
                if stepper_crossed[W](ga, gb, signs[unsafe_offset=e]):
                    root = _root[M, ASKS](ws, prm, spec, _Crossing[W, M, ASKS](ws, prm, spec, row, e, zero, o.t_old, o.t, ga, gb))
                    active += 1
                ws[unsafe_offset=root_at + e] = root
            for _ in range(active):  # small-loop(the step's few events, the earliest first)
                var e = 0
                for k in range(1, ne):
                    if ult(ws[unsafe_offset=root_at + k], ws[unsafe_offset=root_at + e]):
                        e = k
                var when = ws[unsafe_offset=root_at + e]
                ws[unsafe_offset=root_at + e] = _none[W]()
                var hit = dp(spec, DP_AT_HITS) + hits * (2 + n)
                ws[unsafe_offset=hit] = stepper_int[W](e)
                ws[unsafe_offset=hit + 1] = when
                if ueq(when, o.t):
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
        while reached < nt and ule(times[unsafe_offset=reached], tl):  # driver-loop: over the times of t_eval inside the step
            var t = times[unsafe_offset=reached]
            if ueq(t, o.t):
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
        ws[unsafe_offset=W_ROWS] = stepper_int[W](rows)
        ws[unsafe_offset=W_KNOWN] = o.t
        ws[unsafe_offset=last_at] = tl
        _copy(ws, y_at, last_at + 1, n)
        if ended or not ult(o.t, span):
            state = DD_ENDED if ended else DD_DONE
            break
        if ueq(o.t, bound) and ugt(wanted, o.h_abs):  # (a step cut to end on a time does not shorten the next one)
            o.h_abs = wanted
        if by_program:
            if crossed >= 0:
                fresh = _all_passed(spec, ws, iw, crossed, backward, o.t)
            _copy(ws, ahead_at, now_at, lags)
        elif next_break < nbreaks and ueq(o.t, breaks[unsafe_offset=next_break]):
            next_break += 1
            var changed = _set_sides(prm, spec, ws, o.t)
            fresh = changed if dp(spec, DP_JUMP) != 0 else 0
        if fresh > 0:  # (the equation's right-hand limit)
            Field.rhs_in[W](prm, pb, spec, n, ws, o.y, r_at, o.f, o.t)
            o.nfev += 1
    if state == DD_FAILED or state == DD_ENDED:
        for j in range(reached, nt):  # driver-loop: over the times the trajectory did not reach
            for i in range(n):
                ys[unsafe_offset=i * nt + j] = unan[W]()
        if taken == 0:
            ws[unsafe_offset=last_at] = zero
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
def dd_step_at[W: DType, //](spec: IPtr, ws: WPtr[W], iw: IPtr, r: Int, mut t: Scalar[W]) -> Int:
    """Time r of the solver's own, 0 .. the steps taken, and where the workspace holds the state there: a step's start, or the end."""
    if r < Int(iw[unsafe_offset=DI_TAKEN]):
        var row = dd_row_at(spec, r)
        t = ws[unsafe_offset=row + R_START]
        return row + dd_row_state(spec)
    var last = dp(spec, DP_AT_LAST)
    t = ws[unsafe_offset=last]
    return last + 1
