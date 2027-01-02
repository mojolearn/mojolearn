# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE INITIAL VALUE PROBLEM WHOSE STATE IS RESET AT EVENTS (lanes S5 and S5a: `reset` and `event_times` of integrate.solve_ivp and
dae.solve_dae; a hybrid dynamical system): the integration runs to the first event of a step or the next scheduled time, the reset program writes the
state after it, and the method begins anew there, until the end of t_span. The steps, the interpolants, the events' values and the root finder are
optimize/ivp_body.mojo's and its steppers' (`IvpStepper`: the equations and their word, float32 or float64); what is here is the loop with resets, which
the device kernel (optimize/device_ivp.mojo, one thread a state) and the host column (optimize/host/host_ivp.mojo) both call. So the states of a batch,
whose events fall at different times, stay one launch set. A call without resets runs `stepper_problem` and holds nothing of this.

THE EVENTS. Event e < `gates` is a value of the events' program that crosses 0 (the last, e = gates, is the scheduled times' where there are any). In a
step the FIRST root counts: the step is cut there, and what would have happened later in it is found again after the reset.
  SIMULTANEOUS events, whose roots are one number or whose values at the first root have crossed already (roots that the word does not separate),
happen together, in the order of their index; each reset reads the state the one before it left. A scheduled time comes after them.
  AFTER A RESET the events that have just happened have a value of 0 to rounding, of either sign. In the first step after it their value is read a 1/128th
of the step later (_NUDGE), so the event is not found again where it was, and is found at the end of a flight that is shorter than the step. The
same for an event whose value is exactly 0 where the integration begins or begins anew: that is no crossing. An event that the reset itself carries
across 0 has not happened.
  TIMES THAT ACCUMULATE (a ball that comes to rest). The side such an event leaves 0 on is the sign of its change along the new slope, one step's length
from the reset's state (`rise`: of a flight shorter than the spacing of the times the time's own part rounds away, and the state's shows the side). Where
its value a 1/128th of the step later is not on that side, and the step ends across 0 from it, the event has happened again at the very time of its last
reset: the integration can go no further, stops, and says so (HYBRID_CROWDED). A state that a reset leaves AT REST on an event (a ball without rebound) has
no such side: the reset then changes the right side too, by a mode, or the event does not hold it.
  A scheduled time ends a step exactly (the step's bound), so nothing is interpolated there.

THE ANSWER. Each event gives the record two rows [event, time, state]: its own, the state before, and IV_NE + event, the state after. A time of t_eval
that is an event's has the state before. At the solver's own steps the time of a reset has two rows, before and after. A terminal event's
reset is applied, and ends the integration.

MODES need no word here: a component of y whose rate is 0 is carried exactly by every method, and a reset writes it.

AT EVERY STEP (lane S14a: `reset_steps`; IV_STEP_ROW) the last row of the reset program, P(t, y, args), takes the state back to what the equations keep but
the steps do not: a constraint, an energy, a norm (the projection of E. Hairer, C. Lubich and G. Wanner, Geometric Numerical Integration, IV.4; of E. Eich,
1993, for the multistep methods). It is applied to the end of every accepted step before the next one begins, to the state an event's reset left, and to each
state answered at t_eval; the state at t0 is the caller's. It is no event: nothing is counted or recorded of it.
  NOTHING OF THE METHOD BEGINS ANEW: the step to try next, its order, its differences and its Jacobian go on. P moves the end y of a step of order p by
d = O(h^(p + 1)), what the step's own error is off by. What the next step still reads of the moved state's surroundings is off by a multiple of d, and its share
of a step is O(h d) = O(h^(p + 2)), below the step's own error: the slope an explicit pair or Radau begins with, and the differences of BDF and LSODA, whose
first row alone is the state (moving every past state by d moves that row and no difference). So no step costs an evaluation of f more, and the order of each
method is kept. The events' values are those of the step's own end, so a sign that changed is seen once. A differential-algebraic system's algebraic components
are found again for the state moved (`settle`), its differential ones as P wrote them.

THE START of the method, at t0 and after each reset, is `hybrid_start`: a part of the loop, or (STARTS False) a launch of its own before each launch of the
steps, which then ends at a reset. The device column does that where the word is 64 bits, as optimize/ivp_body.mojo `stepper_begins` does and for its
reason: a Metal kernel holds the caller's programs whole at every place that evaluates them. Where a launch ends changes no word.

CARE, per step: the events' values once (as `stepper_problem`), one compare with the next scheduled time and two with a number read before the loop (the row
of AT EVERY STEP). With that row: one evaluation of the reset program more, and one a time of t_eval. Per event that happened: the roots of the
events that crossed, one reset and one start of the method. No allocation, no state but the caller's words."""
from core.width_words import ueq, uge, ugt, ule, ult
from optimize.hybrid_words import HB_ANEW, HB_FIRST, HB_RUNS, HB_YOUNG, HI_NEXT, HI_RESTART, HW_LEN, HW_TIME, hybrid_ints
from optimize.ivp_body import (
    IvpStepper, _EVENT_MAXITER, _EVENT_XTOL, _EventFn, _FAR, _FS_LEN, _put_by, _taken_up, ivp_fun_scratch, ivp_ints, ivp_time,
)
from optimize.lsoda_body import ivs_pivots, ivs_words
from optimize.root_body import RR_LEN, RR_X, root_brent
from optimize.stepper_field import stepper_args, stepper_crossed, stepper_int, stepper_value
from optimize.words import (
    HYBRID_CROWDED, HYBRID_NOT_FINITE, IC_DIR, IC_FIRST_STEP, IC_MAX_STEP, IC_RTOL, IC_SPAN, IN_FAIL, IN_HITS, IN_LEN, IN_STATE, IN_STEPS, IN_TIMES, IVJ_CONSTANT,
    IVP_EVENT, IVP_FAILED, IVP_FINISHED, IVP_FULL, IVP_METHOD_LSODA, IVP_RUNNING, IV_ARGS, IV_DENSE, IV_EVENT_SLOTS, IV_FUN_SLOTS, IV_JAC_FORM,
    IV_JAC_SLOTS, IV_LIMITS, IV_N, IV_NARGS, IV_NE, IV_NT, IV_PAIR, IV_PB, IV_RECORD, IV_RESET, IV_RESET_SLOTS, IV_ROOM, IV_SIGNS, IV_STEPS, IV_STEP_ROW, IV_TIMED,
    IV_TIMED_AT, IV_TIMED_ROWS, IV_TIMES,
)
from pkpd.bodies import IPtr
from pkpd.codes import PK_METHOD_BDF
from pkpd.ode_bodies import OdeState, PK_ODE_OK
from pkpd.width_steps import WPtr, oa, ofinite, ofma, oint, om, omin, onum, os
from usermodel.arith import word_int

#: where in the first step after a reset the value of an event that has just happened is read: small beside a flight the step control resolves, and
#: far above the root's own error (four spacings of the time)
comptime _NUDGE = 0.0078125


struct _At(Copyable, Movable):
    """Where a state's words and ints stand: optimize/ivp_body.mojo `stepper_problem`'s (`ivp_words`, `ivp_ints`), then this loop's own (`hybrid_words`,
    `hybrid_ints`)."""

    var n: Int
    var ne: Int
    var timed: Int
    var gates: Int  # the events that the program of the events has
    var pb: Int
    var r: Int      # the equations' scratch
    var e: Int      # the events'
    var g: Int      # their values before the step, after it, inside it, and their roots
    var new: Int
    var probe: Int
    var root: Int
    var yr: Int     # one state
    var rr: Int     # the root finder's
    var own: Int
    var x: Int      # the reset program's scratch
    var spare: Int  # IV_RESET_SPARE
    var count: Int  # ints: each event's count, the events of one step, those that happened at HW_TIME, then HI_*
    var hit: Int
    var seen: Int
    var next: Int
    var anew: Int

    @always_inline
    def __init__(out self, M: Int, spec: IPtr):
        self.n = Int(spec[unsafe_offset=IV_N])
        self.ne = Int(spec[unsafe_offset=IV_NE])
        self.timed = Int(spec[unsafe_offset=IV_TIMED])
        self.gates = self.ne - 1 if self.timed > 0 else self.ne
        self.pb = Int(spec[unsafe_offset=IV_PB])
        self.r = _FS_LEN + ivs_words(M, self.n)
        self.e = self.r + ivp_fun_scratch(M, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]))
        self.g = self.e + Int(spec[unsafe_offset=IV_EVENT_SLOTS])
        self.new = self.g + self.ne
        self.probe = self.new + self.ne
        self.root = self.probe + self.ne
        self.yr = self.root + self.ne
        self.rr = self.yr + self.n
        self.own = self.rr + RR_LEN
        self.x = self.own + HW_LEN
        self.spare = self.x + Int(spec[unsafe_offset=IV_RESET_SLOTS])
        self.count = IN_LEN + ivs_pivots(M, self.n)
        self.hit = self.count + self.ne
        self.seen = self.hit + self.ne
        self.next = self.seen + self.ne + HI_NEXT
        self.anew = self.seen + self.ne + HI_RESTART


@always_inline
def _laid[M: Int, S: IvpStepper](prm: WPtr[S.W], spec: IPtr, n: Int) -> OdeState[S.W]:
    var o = S.layout(n, _FS_LEN, IN_LEN, prm[unsafe_offset=IC_RTOL], prm[unsafe_offset=IC_MAX_STEP], prm[unsafe_offset=IC_FIRST_STEP])
    o.jac_const = Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_CONSTANT
    return o^


@always_inline
def _next_bound[W: DType](at: _At, prm: WPtr[W], spec: IPtr, iw: IPtr) -> Scalar[W]:
    """The next scheduled time, or the end."""
    var next = Int(iw[unsafe_offset=at.next])
    var span = prm[unsafe_offset=IC_SPAN]
    if next >= at.timed:
        return span
    return omin(span, prm[unsafe_offset=Int(spec[unsafe_offset=IV_TIMED_AT]) + next])


@always_inline
def _ready[M: Int, S: IvpStepper](at: _At, mut o: OdeState[S.W], y0: WPtr[S.W], prm: WPtr[S.W], spec: IPtr, ws: WPtr[S.W], iw: IPtr,
                                  bound: Scalar[S.W]):
    """The method begun on ws[o.y ..] at o.t < `bound`, where the state waits for it (HB_FIRST, HB_ANEW): its start, the events' values there, and each one's
    `rise`, kept in the words of the brackets until the step is made."""
    if Int(iw[unsafe_offset=at.anew]) == HB_FIRST:
        S.start(o, y0, ws, prm, at.pb, spec, at.r, prm[unsafe_offset=IC_SPAN])
        if o.jac_const:
            o.njev = 0  # (no evaluation of a constant matrix is counted)
    else:
        S.anew(o, ws, prm, at.pb, spec, at.r, at.spare, bound)
    if at.gates > 0:
        S.events(prm, spec, at.n, at.gates, ws, at.e, o.y, o.t, at.g)
        for i in range(at.n):
            ws[unsafe_offset=at.yr + i] = ofma(o.h_abs, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.y + i])
        S.events(prm, spec, at.n, at.gates, ws, at.e, at.yr, oa(o.t, o.h_abs), at.probe)
        for e in range(at.gates):
            ws[unsafe_offset=at.root + e] = os(ws[unsafe_offset=at.probe + e], ws[unsafe_offset=at.g + e])
    iw[unsafe_offset=at.anew] = Int32(HB_YOUNG)


def _opened[S: IvpStepper](at: _At, o: OdeState[S.W], y0: WPtr[S.W], prm: WPtr[S.W], spec: IPtr, ws: WPtr[S.W], iw: IPtr, ints: Int):
    """One state at (t0, y0): its ints, the programs' numbers, the state; the method has not begun."""
    for k in range(ints):
        iw[unsafe_offset=k] = Int32(0)  # IVP_RUNNING, nothing recorded, no event seen, no time past
    S.load(prm, spec, at.n, at.gates, ws, at.r, at.e)
    if spec[unsafe_offset=IV_RESET] != Int32(0):  # (without a program there is no scratch)
        stepper_args[S.W](ws.unsafe_offset(at.x), at.n, prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS])), Int(spec[unsafe_offset=IV_NARGS]))
    for i in range(at.n):
        ws[unsafe_offset=o.y + i] = y0[unsafe_offset=i]
    if spec[unsafe_offset=IV_PAIR] != Int32(0):  # (the slope given with the start: a reset at t0 itself settles from it)
        for i in range(at.n):
            ws[unsafe_offset=o.f + i] = om(prm[unsafe_offset=IC_DIR], y0[unsafe_offset=at.n + i])
    ws[unsafe_offset=at.own + HW_TIME] = onum[S.W, -1.0]()
    iw[unsafe_offset=at.anew] = Int32(HB_FIRST)


@always_inline
def _by_row[W: DType](at: _At, prm: WPtr[W], spec: IPtr, ws: WPtr[W], tl: Scalar[W], y: WPtr[W], line: Int) -> Int:
    """The state `y` at time tl by row `line` of the reset program, in place: PK_ODE_OK, or HYBRID_NOT_FINITE."""
    var answer = stepper_value[W](prm.unsafe_offset(Int(spec[unsafe_offset=IV_RESET])), ws.unsafe_offset(at.x), at.n, ivp_time[W](prm, tl), y)
    var found = PK_ODE_OK
    for i in range(at.n):
        y[unsafe_offset=i] = answer[unsafe_offset=line * at.n + i]
        if not ofinite(y[unsafe_offset=i]):
            found = HYBRID_NOT_FINITE
    return found


def hybrid_start[M: Int, S: IvpStepper](y0: WPtr[S.W], prm: WPtr[S.W], spec: IPtr, ws: WPtr[S.W], iw: IPtr, start: Bool):
    """What a launch of the steps without starts (`hybrid_problem`, STARTS False) needs before it: a state that waits for its method's start gets it.
    `start`: it is at (t0, y0)."""
    var at = _At(M, spec)
    var o = _laid[M, S](prm, spec, at.n)
    if start:
        o.t = oint[S.W](0)
        o.t_old = oint[S.W](0)
        o.h_abs = oint[S.W](0)
        o.h_prev = oint[S.W](0)
        _opened[S](at, o, y0, prm, spec, ws, iw, ivp_ints(M, at.n, at.ne) + hybrid_ints(at.ne))
    else:
        var waits = Int(iw[unsafe_offset=at.anew])
        if Int(iw[unsafe_offset=IN_STATE]) != IVP_RUNNING or (waits != HB_FIRST and waits != HB_ANEW):
            return
        _taken_up[S.W](o, ws, iw)
    var bound = _next_bound[S.W](at, prm, spec, iw)
    if ult(o.t, bound):
        _ready[M, S](at, o, y0, prm, spec, ws, iw, bound)
    _put_by[S.W](o, ws, iw, IVP_RUNNING, Int(iw[unsafe_offset=IN_STEPS]), Int(iw[unsafe_offset=IN_HITS]), Int(iw[unsafe_offset=IN_TIMES]))


def hybrid_problem[M: Int, S: IvpStepper, STARTS: Bool = True](
    y0: WPtr[S.W], prm: WPtr[S.W], spec: IPtr, ws: WPtr[S.W], iw: IPtr, yev: WPtr[S.W], rec: WPtr[S.W], start: Bool, fresh: Bool):
    """One state's next steps with resets, of the equations S by the method M: optimize/ivp_body.mojo `stepper_problem`'s contract. STARTS False: an
    instance that begins no method; it ends, still running, where `hybrid_start` has to."""
    comptime W = S.W
    var zero = oint[W](0)
    var at = _At(M, spec)
    var n = at.n
    var ne = at.ne
    var gates = at.gates
    var pb = at.pb
    var nt = Int(spec[unsafe_offset=IV_NT])
    var span = prm[unsafe_offset=IC_SPAN]
    var o = _laid[M, S](prm, spec, n)
    comptime if STARTS:
        if start:
            o.t = zero
            o.t_old = zero
            o.h_abs = zero
            o.h_prev = zero
            _opened[S](at, o, y0, prm, spec, ws, iw, ivp_ints(M, n, ne) + hybrid_ints(ne))
    if not STARTS or not start:
        if fresh:
            iw[unsafe_offset=IN_STEPS] = Int32(0)
            iw[unsafe_offset=IN_HITS] = Int32(0)
            if Int(iw[unsafe_offset=IN_STATE]) == IVP_FULL:
                iw[unsafe_offset=IN_STATE] = Int32(IVP_RUNNING)
        if Int(iw[unsafe_offset=IN_STATE]) != IVP_RUNNING:
            return
        _taken_up[W](o, ws, iw)
    var dense = Int(spec[unsafe_offset=IV_DENSE])
    var record = spec[unsafe_offset=IV_RECORD] != Int32(0)
    var cap = Int(spec[unsafe_offset=IV_STEPS])
    var room = Int(spec[unsafe_offset=IV_ROOM])
    var times = prm.unsafe_offset(Int(spec[unsafe_offset=IV_TIMES]))
    var signs = prm.unsafe_offset(Int(spec[unsafe_offset=IV_SIGNS]))
    var limits = prm.unsafe_offset(Int(spec[unsafe_offset=IV_LIMITS]))
    var reset_at = Int(spec[unsafe_offset=IV_RESET])
    var step_row = Int(spec[unsafe_offset=IV_STEP_ROW]) - 1  # (-1: none)
    var wide = 1 + n + dense
    var hits_at = cap * wide if record else 0
    var rows = Int(iw[unsafe_offset=IN_STEPS])
    var hits = Int(iw[unsafe_offset=IN_HITS])
    var reached = Int(iw[unsafe_offset=IN_TIMES])
    var state = IVP_RUNNING
    var left = cap
    while left > 0:  # driver-loop: over the accepted steps of one launch
        if (record and rows + 2 > cap) or hits + 2 * ne > room:
            state = IVP_FULL
            break
        left -= 1
        var next = Int(iw[unsafe_offset=at.next])
        var bound = _next_bound[W](at, prm, spec, iw)
        var moved = ult(o.t, bound)  # else t0 == tf, or the first scheduled time is t0
        var phase = Int(iw[unsafe_offset=at.anew])
        if moved and (phase == HB_FIRST or phase == HB_ANEW):
            comptime if STARTS:
                _ready[M, S](at, o, y0, prm, spec, ws, iw, bound)
            else:
                break
        var young = moved and phase != HB_RUNS
        if moved:
            var status = S.step(o, ws, iw, prm, pb, spec, at.r, bound)
            if status != PK_ODE_OK:
                state = IVP_FAILED
                iw[unsafe_offset=IN_FAIL] = Int32(status)
                break
            iw[unsafe_offset=at.anew] = Int32(HB_RUNS)
        var ready = False  # the interpolant's own evaluations are done (once a step that needs them)
        var tl = o.t       # the time and the state the step ends at: an event moves both back
        var y_at = o.y
        var active = 0
        if moved and gates > 0:
            S.events(prm, spec, n, gates, ws, at.e, o.y, tl, at.new)
            var nudged = False
            for e in range(gates):
                if young and (iw[unsafe_offset=at.seen + e] != Int32(0) or ueq(ws[unsafe_offset=at.g + e], zero)):
                    nudged = True
                else:
                    ws[unsafe_offset=at.root + e] = o.t_old  # where event e's bracket begins
            if nudged:  # (the first step after a reset: module note AFTER A RESET)
                S.prepare(o, ws, prm, pb, spec, at.r)
                ready = True
                var later = ofma(os(tl, o.t_old), onum[W, _NUDGE](), o.t_old)
                S.value_at(o, ws, prm, pb, later, ws, at.yr)
                S.events(prm, spec, n, gates, ws, at.e, at.yr, later, at.probe)
                for e in range(gates):
                    if iw[unsafe_offset=at.seen + e] != Int32(0) or ueq(ws[unsafe_offset=at.g + e], zero):
                        var rise = ws[unsafe_offset=at.root + e]
                        var value = ws[unsafe_offset=at.probe + e]
                        var aside = (ugt(rise, zero) and not ugt(value, zero)) or (ult(rise, zero) and not ult(value, zero))
                        ws[unsafe_offset=at.g + e] = rise if aside else value
                        ws[unsafe_offset=at.root + e] = onum[W, -1.0]() if aside else later  # (-1: at once, at the reset's own time)
            for e in range(gates):
                if stepper_crossed[W](ws[unsafe_offset=at.g + e], ws[unsafe_offset=at.new + e], signs[unsafe_offset=e]):
                    if not young or not ueq(ws[unsafe_offset=at.g + e], zero):
                        iw[unsafe_offset=at.hit + active] = Int32(e)
                        active += 1
            if active > 0:
                if not ready:
                    S.prepare(o, ws, prm, pb, spec, at.r)
                    ready = True
                var event = _EventFn[S](o, ws, prm, spec, at.e, at.yr, at.probe, gates)
                for a in range(active):
                    event.which = Int(iw[unsafe_offset=at.hit + a])
                    var root = o.t_old
                    if uge(ws[unsafe_offset=at.root + event.which], zero):
                        event.ga = ws[unsafe_offset=at.g + event.which]
                        event.gb = ws[unsafe_offset=at.new + event.which]
                        root_brent[_EventFn[S], False, W](event, ws[unsafe_offset=at.root + event.which], o.t, onum[W, _EVENT_XTOL](), zero,
                                                          _EVENT_MAXITER, ws.unsafe_offset(at.rr))
                        root = ws[unsafe_offset=at.rr + RR_X]
                    ws[unsafe_offset=at.root + a] = root  # (a <= the event's index: no later bracket is written over)
                    tl = omin(tl, root)
                # the first root, and the events that have happened there
                S.value_at(o, ws, prm, pb, tl, ws, at.yr)
                y_at = at.yr
                S.events(prm, spec, n, gates, ws, at.e, at.yr, tl, at.probe)
                var kept = 0
                for a in range(active):
                    var e = Int(iw[unsafe_offset=at.hit + a])
                    if ueq(ws[unsafe_offset=at.root + a], tl) or stepper_crossed[W](
                            ws[unsafe_offset=at.g + e], ws[unsafe_offset=at.probe + e], signs[unsafe_offset=e]):
                        iw[unsafe_offset=at.hit + kept] = Int32(e)
                        kept += 1
                active = kept
        if next < at.timed and uge(tl, prm[unsafe_offset=Int(spec[unsafe_offset=IV_TIMED_AT]) + next]):
            iw[unsafe_offset=at.hit + active] = Int32(gates)
            active += 1
            iw[unsafe_offset=at.next] = Int32(next + 1)
        var asked = reached
        while reached < nt and ule(times[unsafe_offset=reached], tl):  # driver-loop: over the times of t_eval inside the step
            if moved and not ready:
                S.prepare(o, ws, prm, pb, spec, at.r)
                ready = True
            S.value_at(o, ws, prm, pb, times[unsafe_offset=reached], yev, reached * n)
            reached += 1
        if step_row >= 0:  # (module note AT EVERY STEP)
            if y_at != at.yr:
                for i in range(n):
                    ws[unsafe_offset=at.yr + i] = ws[unsafe_offset=y_at + i]
                y_at = at.yr
            var status = PK_ODE_OK
            for k in range(asked, reached + 1):  # driver-loop: over those times, and the step's end behind them
                var inside = k < reached
                status = _by_row[W](at, prm, spec, ws, times[unsafe_offset=k] if inside else tl,
                                    yev.unsafe_offset(k * n) if inside else ws.unsafe_offset(at.yr), step_row)
            if status == PK_ODE_OK:
                status = S.settle(o, ws, iw, prm, spec, at.spare, tl, at.yr)
            if status != PK_ODE_OK:
                state = IVP_FAILED
                iw[unsafe_offset=IN_FAIL] = Int32(status)
                reached = asked
                break
        if record and (moved or active == 0):  # (a reset at t0 itself: the start is the answer's first row already)
            var row = rows * wide
            rec[unsafe_offset=row] = tl
            for i in range(n):
                rec[unsafe_offset=row + 1 + i] = ws[unsafe_offset=y_at + i]
            comptime if S.DENSE:
                if dense > 0:
                    if moved and not ready:
                        S.prepare(o, ws, prm, pb, spec, at.r)
                        ready = True
                    S.keep(o, ws, prm, pb, spec, at.r, moved, tl, y_at, rec.unsafe_offset(row + 1 + n))
            rows += 1
        if active == 0:
            for e in range(gates):  # (the values at the step's own end, of a state that is moved there too: no sign is lost between two steps)
                ws[unsafe_offset=at.g + e] = ws[unsafe_offset=at.new + e]
            if step_row >= 0:
                for i in range(n):
                    ws[unsafe_offset=o.y + i] = ws[unsafe_offset=at.yr + i]
                    comptime if M == PK_METHOD_BDF or M == IVP_METHOD_LSODA:  # (the history's first row is the state; its differences stay)
                        ws[unsafe_offset=o.dd + i] = ws[unsafe_offset=at.yr + i]
            if not ult(o.t, span):
                state = IVP_FINISHED
                break
            continue
        # ---- the resets, in the events' order, on the state at ws[yr ..]
        if y_at != at.yr:
            for i in range(n):
                ws[unsafe_offset=at.yr + i] = ws[unsafe_offset=y_at + i]
        if not ueq(tl, ws[unsafe_offset=at.own + HW_TIME]):
            for e in range(ne):
                iw[unsafe_offset=at.seen + e] = Int32(0)
            ws[unsafe_offset=at.own + HW_TIME] = tl
        var ended = False
        var crowded = False
        var stopped = PK_ODE_OK
        for a in range(active):
            var e = Int(iw[unsafe_offset=at.hit + a])
            crowded = crowded or iw[unsafe_offset=at.seen + e] != Int32(0)
            iw[unsafe_offset=at.seen + e] = Int32(1)
            iw[unsafe_offset=at.count + e] += Int32(1)
            var limit = word_int(limits[unsafe_offset=e])
            ended = ended or (limit > 0 and Int(iw[unsafe_offset=at.count + e]) >= limit)
            var row = hits_at + hits * (2 + n)
            rec[unsafe_offset=row] = stepper_int[W](e)
            rec[unsafe_offset=row + 1] = tl
            for i in range(n):
                rec[unsafe_offset=row + 2 + i] = ws[unsafe_offset=at.yr + i]
            if reset_at != 0:
                var answer = stepper_value[W](prm.unsafe_offset(reset_at), ws.unsafe_offset(at.x), n, ivp_time[W](prm, tl), ws.unsafe_offset(at.yr))
                var line = e
                if e == gates and spec[unsafe_offset=IV_TIMED_ROWS] != Int32(0):
                    line += next
                for i in range(n):
                    ws[unsafe_offset=at.yr + i] = answer[unsafe_offset=line * n + i]
                    if not ofinite(ws[unsafe_offset=at.yr + i]):
                        stopped = HYBRID_NOT_FINITE
                if step_row >= 0 and stopped == PK_ODE_OK:
                    stopped = _by_row[W](at, prm, spec, ws, tl, ws.unsafe_offset(at.yr), step_row)
            if stopped == PK_ODE_OK:
                stopped = S.settle(o, ws, iw, prm, spec, at.spare, tl, at.yr)
            row += 2 + n
            rec[unsafe_offset=row] = stepper_int[W](ne + e)
            rec[unsafe_offset=row + 1] = tl
            for i in range(n):
                rec[unsafe_offset=row + 2 + i] = ws[unsafe_offset=at.yr + i]
            hits += 2
        if record:
            var row = rows * wide
            rec[unsafe_offset=row] = tl
            for i in range(n):
                rec[unsafe_offset=row + 1 + i] = ws[unsafe_offset=at.yr + i]
            comptime if S.DENSE:
                if dense > 0:
                    S.keep(o, ws, prm, pb, spec, at.r, False, tl, at.yr, rec.unsafe_offset(row + 1 + n))
            rows += 1
        if stopped != PK_ODE_OK:
            state = IVP_FAILED
            iw[unsafe_offset=IN_FAIL] = Int32(stopped)
            break
        if ended:
            state = IVP_EVENT
            break
        if not ult(tl, span):
            state = IVP_FINISHED
            break
        if crowded:
            state = IVP_FAILED
            iw[unsafe_offset=IN_FAIL] = Int32(HYBRID_CROWDED)
            break
        for i in range(n):
            ws[unsafe_offset=o.y + i] = ws[unsafe_offset=at.yr + i]
        o.t = tl
        iw[unsafe_offset=at.anew] = Int32(HB_ANEW)
    _put_by[W](o, ws, iw, state, rows, hits, reached)
