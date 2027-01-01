# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE INITIAL VALUE PROBLEM WHOSE STATE IS RESET AT EVENTS (lane S5: integrate.solve_ivp's `reset` and `event_times`; a hybrid dynamical system): the
integration runs to the first event of a step or the next scheduled time, the reset program writes the state after it, and the method begins anew
there, until the end of t_span. The steps, the interpolants, the events' values and the root finder are optimize/ivp_body.mojo's and its steppers';
what is here is the loop with resets, which the device kernel (optimize/device_ivp.mojo, one thread a state) and the host column
(optimize/host/host_ivp.mojo) both call. So the states of a batch, whose events fall at different times, stay one launch set. A call without resets
runs `stepper_problem` and holds nothing of this.

THE EVENTS. Event e < `gates` is a value of the events' program that crosses 0 (the last, e = gates, is the scheduled times' where there are any). In a
step the FIRST root counts: the step is cut there, and what would have happened later in it is found again after the reset.
  SIMULTANEOUS events, whose roots are one number or whose values at the first root have crossed already (roots that float32 does not separate),
happen together, in the order of their index; each reset reads the state the one before it left. A scheduled time comes after them.
  AFTER A RESET the events that have just happened have a value of 0 to rounding, of either sign. In the first step after it their value is read a 1/128th
of the step later (_NUDGE), so the event is not found again where it was, and is found at the end of a flight that is shorter than the step. The
same for an event whose value is exactly 0 where the integration begins or begins anew: that is no crossing. An event that the reset itself carries
across 0 has not happened.
  TIMES THAT ACCUMULATE (a ball that comes to rest). The side such an event leaves 0 on is the sign of its change along the new slope, one step's length
from the reset's state (`rise`: no time is added, so it is known where the flight is shorter than the spacing of the times). Where its value a 1/128th of the
step later is not on that side, and the step ends across 0 from it, the event has happened again at the very time of its last reset: the integration can
go no further, stops, and says so (HYBRID_CROWDED). A state that a reset leaves AT REST on an event (a ball without rebound) has no such side: the reset
then changes the right side too, by a mode, or the event does not hold it.
  A scheduled time ends a step exactly (the step's bound), so nothing is interpolated there.

THE ANSWER. Each event gives the record two rows [event, time, state]: its own, the state before, and IV_NE + event, the state after. A time of t_eval
that is an event's has the state before. At the solver's own steps the time of a reset has two rows, before and after. A terminal event's
reset is applied, and ends the integration.

MODES need no word here: a component of y whose rate is 0 is carried exactly by every method, and a reset writes it.

CARE, per step: the events' values once (as `stepper_problem`), one compare with the next scheduled time. Per event that happened: the roots of the
events that crossed, one reset and one start of the method. No allocation, no state but the caller's words."""
from optimize.hybrid_words import HI_NEXT, HI_RESTART, HW_LEN, HW_TIME, hybrid_ints
from optimize.ivp_body import (
    _EVENT_MAXITER, _EVENT_XTOL, _EventFn, _FAR, _FS_LEN, ProgramStepper, _event_values, _put_by, _taken_up, ivp_fun_scratch, ivp_ints, ivp_time,
)
from optimize.lsoda_body import _LS_H, _start as lsoda_start, ivs_eval, ivs_layout, ivs_pivots, ivs_words
from optimize.root_body import RR_LEN, RR_X, root_brent
from optimize.stepper_field import stepper_args, stepper_crossed, stepper_value
from optimize.words import (
    HYBRID_CROWDED, HYBRID_NOT_FINITE, IC_FIRST_STEP, IC_MAX_STEP, IC_RTOL, IC_SPAN, IN_FAIL, IN_HITS, IN_LEN, IN_STATE, IN_STEPS, IN_TIMES, IVJ_CONSTANT,
    IVP_EVENT, IVP_FAILED, IVP_FINISHED, IVP_FULL, IVP_METHOD_LSODA, IVP_RUNNING, IV_ARGS, IV_DENSE, IV_EVENT_SLOTS, IV_FUN_SLOTS, IV_JAC_FORM,
    IV_JAC_SLOTS, IV_LIMITS, IV_N, IV_NARGS, IV_NE, IV_NT, IV_PB, IV_RECORD, IV_RESET, IV_ROOM, IV_SIGNS, IV_STEPS, IV_TIMED, IV_TIMED_AT,
    IV_TIMED_ROWS, IV_TIMES,
)
from pkpd.bodies import FPtr, IPtr, pk_finite, pk_fma, pk_min, pk_s
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_RADAU
from pkpd.ode_bodies import OdeField, PkOde, PK_ODE_OK, _radau_begin, _rhs, _select_initial_step, bdf_begin, ode_error_order
from usermodel.arith import int_word, word_int

#: where in the first step after a reset the value of an event that has just happened is read: small beside a flight the step control resolves, and
#: far above the root's own error (four spacings of the time)
comptime _NUDGE = Float32(0.0078125)


@always_inline
def hybrid_start[F: OdeField, M: Int](mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, bound: Float32):
    """The method M anew at its time o.t on the state ws[o.y ..], as a solve that begins there starts it: the slope, the first step toward `bound` (the
    call's first_step where it has one) and an implicit method's Jacobian. The counts go on."""
    o.t_old = o.t
    o.h_prev = Float32(0)
    o.lu_ok = False
    comptime if M == IVP_METHOD_LSODA:
        lsoda_start[F](o, ws, prm, pb, spec, r_at, pk_s(bound, o.t), o.t)
        o.h_abs = ws[unsafe_offset=o.rr + _LS_H]  # (its own word of the step; this one is no step's of LSODA)
    else:
        _rhs[F](o, ws, prm, pb, spec, o.y, r_at, o.f, o.t)
        if o.first_step > Float32(0):
            o.h_abs = pk_min(o.first_step, pk_s(bound, o.t))
        else:
            o.h_abs = _select_initial_step[F, False](o, ws, prm, pb, spec, r_at, bound, ode_error_order(M))
        comptime if M == PK_METHOD_BDF or M == PK_METHOD_RADAU:
            F.jac(prm, pb, spec, o.n, ws, o.y, r_at, o.jm, o.t)
            o.njev += 1
        comptime if M == PK_METHOD_BDF:
            bdf_begin(o, ws)
        elif M == PK_METHOD_RADAU:
            _radau_begin(o, ws)


def hybrid_problem[M: Int](y0: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, yev: FPtr, rec: FPtr, start: Bool, fresh: Bool):
    """One state's next steps with resets, by the method M: optimize/ivp_body.mojo `stepper_problem`'s contract, its words (`ivp_words`, `ivp_ints`) and
    behind them this loop's own (`hybrid_words`, `hybrid_ints`)."""
    comptime S = ProgramStepper[M, False]
    var n = Int(spec[unsafe_offset=IV_N])
    var nt = Int(spec[unsafe_offset=IV_NT])
    var ne = Int(spec[unsafe_offset=IV_NE])
    var timed = Int(spec[unsafe_offset=IV_TIMED])
    var gates = ne - 1 if timed > 0 else ne  # the events that the program of the events has
    var pb = Int(spec[unsafe_offset=IV_PB])
    var span = prm[unsafe_offset=IC_SPAN]
    var r_at = _FS_LEN + ivs_words(M, n)
    var e_at = r_at + ivp_fun_scratch(M, Int(spec[unsafe_offset=IV_FUN_SLOTS]), Int(spec[unsafe_offset=IV_JAC_SLOTS]))
    var g_at = e_at + Int(spec[unsafe_offset=IV_EVENT_SLOTS])
    var new_at = g_at + ne
    var probe_at = new_at + ne
    var root_at = probe_at + ne
    var yr_at = root_at + ne
    var rr_at = yr_at + n
    var own_at = rr_at + RR_LEN
    var x_at = own_at + HW_LEN
    var count_at = IN_LEN + ivs_pivots(M, n)
    var hit_at = count_at + ne
    var seen_at = hit_at + ne
    var next_at = seen_at + ne + HI_NEXT
    var anew_at = seen_at + ne + HI_RESTART
    var o = ivs_layout[M](n, _FS_LEN, IN_LEN, prm[unsafe_offset=IC_RTOL], prm[unsafe_offset=IC_MAX_STEP], prm[unsafe_offset=IC_FIRST_STEP])
    o.jac_const = Int(spec[unsafe_offset=IV_JAC_FORM]) == IVJ_CONSTANT
    if start:
        for k in range(ivp_ints(M, n, ne) + hybrid_ints(ne)):
            iw[unsafe_offset=k] = Int32(0)  # IVP_RUNNING, nothing recorded, no event seen, no time past
        S.load(prm, spec, n, gates, ws, r_at, e_at)
        stepper_args(ws.unsafe_offset(x_at), n, prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS])), Int(spec[unsafe_offset=IV_NARGS]))
        for i in range(n):
            ws[unsafe_offset=o.y + i] = y0[unsafe_offset=i]
        ws[unsafe_offset=own_at + HW_TIME] = Float32(-1)
        iw[unsafe_offset=anew_at] = Int32(1)
    else:
        if fresh:
            iw[unsafe_offset=IN_STEPS] = Int32(0)
            iw[unsafe_offset=IN_HITS] = Int32(0)
            if Int(iw[unsafe_offset=IN_STATE]) == IVP_FULL:
                iw[unsafe_offset=IN_STATE] = Int32(IVP_RUNNING)
        if Int(iw[unsafe_offset=IN_STATE]) != IVP_RUNNING:
            return
        _taken_up(o, ws, iw)
    var dense = Int(spec[unsafe_offset=IV_DENSE])
    var record = spec[unsafe_offset=IV_RECORD] != Int32(0)
    var cap = Int(spec[unsafe_offset=IV_STEPS])
    var room = Int(spec[unsafe_offset=IV_ROOM])
    var times = prm.unsafe_offset(Int(spec[unsafe_offset=IV_TIMES]))
    var dues = prm.unsafe_offset(Int(spec[unsafe_offset=IV_TIMED_AT]))
    var signs = prm.unsafe_offset(Int(spec[unsafe_offset=IV_SIGNS]))
    var limits = prm.unsafe_offset(Int(spec[unsafe_offset=IV_LIMITS]))
    var reset_at = Int(spec[unsafe_offset=IV_RESET])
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
        var next = Int(iw[unsafe_offset=next_at])
        var due = dues[unsafe_offset=next] if next < timed else _FAR
        var bound = pk_min(span, due)
        var moved = o.t < bound  # else t0 == tf, or the first scheduled time is t0
        var young = iw[unsafe_offset=anew_at] != Int32(0)
        if moved:
            if young:
                hybrid_start[S.Field, M](o, ws, prm, pb, spec, r_at, bound)
                if o.jac_const:
                    o.njev = 0  # (no evaluation of a constant matrix is counted)
                if gates > 0:
                    _event_values[False](prm, spec, n, gates, ws, e_at, o.y, o.t, g_at)
                    for i in range(n):
                        ws[unsafe_offset=yr_at + i] = pk_fma(o.h_abs, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.y + i])
                    _event_values[False](prm, spec, n, gates, ws, e_at, yr_at, o.t, probe_at)
                    for e in range(gates):  # `rise`, kept over the step where the brackets' starts stand after it
                        ws[unsafe_offset=root_at + e] = pk_s(ws[unsafe_offset=probe_at + e], ws[unsafe_offset=g_at + e])
                iw[unsafe_offset=anew_at] = Int32(0)
            var status = S.step(o, ws, iw, prm, pb, spec, r_at, bound)
            if status != PK_ODE_OK:
                state = IVP_FAILED
                iw[unsafe_offset=IN_FAIL] = Int32(status)
                break
        var ready = False  # the interpolant's own evaluations are done (once a step that needs them)
        var tl = o.t       # the time and the state the step ends at: an event moves both back
        var y_at = o.y
        var active = 0
        if moved and gates > 0:
            _event_values[False](prm, spec, n, gates, ws, e_at, o.y, tl, new_at)
            var nudged = False
            for e in range(gates):
                if young and (iw[unsafe_offset=seen_at + e] != Int32(0) or ws[unsafe_offset=g_at + e] == Float32(0)):
                    nudged = True
                else:
                    ws[unsafe_offset=root_at + e] = o.t_old  # where event e's bracket begins
            if nudged:  # (the first step after a reset: module note AFTER A RESET)
                S.prepare(o, ws, prm, pb, spec, r_at)
                ready = True
                var later = pk_fma(pk_s(tl, o.t_old), _NUDGE, o.t_old)
                ivs_eval[M](o, ws, prm, pb, later, ws, yr_at)
                _event_values[False](prm, spec, n, gates, ws, e_at, yr_at, later, probe_at)
                for e in range(gates):
                    if iw[unsafe_offset=seen_at + e] != Int32(0) or ws[unsafe_offset=g_at + e] == Float32(0):
                        var rise = ws[unsafe_offset=root_at + e]
                        var value = ws[unsafe_offset=probe_at + e]
                        var aside = (rise > Float32(0) and not (value > Float32(0))) or (rise < Float32(0) and not (value < Float32(0)))
                        ws[unsafe_offset=g_at + e] = rise if aside else value
                        ws[unsafe_offset=root_at + e] = Float32(-1) if aside else later  # (-1: at once, at the reset's own time)
            for e in range(gates):
                if stepper_crossed(ws[unsafe_offset=g_at + e], ws[unsafe_offset=new_at + e], signs[unsafe_offset=e]):
                    if not young or ws[unsafe_offset=g_at + e] != Float32(0):
                        iw[unsafe_offset=hit_at + active] = Int32(e)
                        active += 1
            if active > 0:
                if not ready:
                    S.prepare(o, ws, prm, pb, spec, r_at)
                    ready = True
                var event = _EventFn[M, False](o, ws, prm, spec, e_at, yr_at, probe_at, gates)
                for a in range(active):
                    event.which = Int(iw[unsafe_offset=hit_at + a])
                    var root = o.t_old
                    if ws[unsafe_offset=root_at + event.which] >= Float32(0):
                        event.ga = ws[unsafe_offset=g_at + event.which]
                        event.gb = ws[unsafe_offset=new_at + event.which]
                        root_brent[_EventFn[M, False], False](event, ws[unsafe_offset=root_at + event.which], o.t, _EVENT_XTOL, Float32(0),
                                                              _EVENT_MAXITER, ws.unsafe_offset(rr_at))
                        root = ws[unsafe_offset=rr_at + RR_X]
                    ws[unsafe_offset=root_at + a] = root  # (a <= the event's index: no later bracket is written over)
                    tl = pk_min(tl, root)
                # the first root, and the events that have happened there
                ivs_eval[M](o, ws, prm, pb, tl, ws, yr_at)
                y_at = yr_at
                _event_values[False](prm, spec, n, gates, ws, e_at, yr_at, tl, probe_at)
                var kept = 0
                for a in range(active):
                    var e = Int(iw[unsafe_offset=hit_at + a])
                    if ws[unsafe_offset=root_at + a] == tl or stepper_crossed(
                            ws[unsafe_offset=g_at + e], ws[unsafe_offset=probe_at + e], signs[unsafe_offset=e]):
                        iw[unsafe_offset=hit_at + kept] = Int32(e)
                        kept += 1
                active = kept
        if next < timed and not (tl < due):
            iw[unsafe_offset=hit_at + active] = Int32(gates)
            active += 1
            iw[unsafe_offset=next_at] = Int32(next + 1)
        if record and (moved or active == 0):  # (a reset at t0 itself: the start is the answer's first row already)
            var row = rows * wide
            rec[unsafe_offset=row] = tl
            for i in range(n):
                rec[unsafe_offset=row + 1 + i] = ws[unsafe_offset=y_at + i]
            if dense > 0:
                if moved and not ready:
                    S.prepare(o, ws, prm, pb, spec, r_at)
                    ready = True
                S.keep(o, ws, prm, pb, spec, r_at, moved, tl, y_at, rec.unsafe_offset(row + 1 + n))
            rows += 1
        while reached < nt and times[unsafe_offset=reached] <= tl:  # driver-loop: over the times of t_eval inside the step
            if moved and not ready:
                S.prepare(o, ws, prm, pb, spec, r_at)
                ready = True
            ivs_eval[M](o, ws, prm, pb, times[unsafe_offset=reached], yev, reached * n)
            reached += 1
        if active == 0:
            for e in range(gates):
                ws[unsafe_offset=g_at + e] = ws[unsafe_offset=new_at + e]
            if not (o.t < span):
                state = IVP_FINISHED
                break
            continue
        # ---- the resets, in the events' order, on the state at ws[yr_at ..]
        if y_at != yr_at:
            for i in range(n):
                ws[unsafe_offset=yr_at + i] = ws[unsafe_offset=y_at + i]
        if tl != ws[unsafe_offset=own_at + HW_TIME]:
            for e in range(ne):
                iw[unsafe_offset=seen_at + e] = Int32(0)
            ws[unsafe_offset=own_at + HW_TIME] = tl
        var ended = False
        var crowded = False
        var finite = True
        for a in range(active):
            var e = Int(iw[unsafe_offset=hit_at + a])
            crowded = crowded or iw[unsafe_offset=seen_at + e] != Int32(0)
            iw[unsafe_offset=seen_at + e] = Int32(1)
            iw[unsafe_offset=count_at + e] += Int32(1)
            var limit = word_int(limits[unsafe_offset=e])
            ended = ended or (limit > 0 and Int(iw[unsafe_offset=count_at + e]) >= limit)
            var row = hits_at + hits * (2 + n)
            rec[unsafe_offset=row] = int_word(e)
            rec[unsafe_offset=row + 1] = tl
            for i in range(n):
                rec[unsafe_offset=row + 2 + i] = ws[unsafe_offset=yr_at + i]
            if reset_at != 0:
                var answer = stepper_value(prm.unsafe_offset(reset_at), ws.unsafe_offset(x_at), n, ivp_time(prm, tl), ws.unsafe_offset(yr_at))
                var line = e
                if e == gates and spec[unsafe_offset=IV_TIMED_ROWS] != Int32(0):
                    line += next
                for i in range(n):
                    ws[unsafe_offset=yr_at + i] = answer[unsafe_offset=line * n + i]
                    finite = finite and pk_finite(ws[unsafe_offset=yr_at + i])
            row += 2 + n
            rec[unsafe_offset=row] = int_word(ne + e)
            rec[unsafe_offset=row + 1] = tl
            for i in range(n):
                rec[unsafe_offset=row + 2 + i] = ws[unsafe_offset=yr_at + i]
            hits += 2
        if record:
            var row = rows * wide
            rec[unsafe_offset=row] = tl
            for i in range(n):
                rec[unsafe_offset=row + 1 + i] = ws[unsafe_offset=yr_at + i]
            if dense > 0:
                S.keep(o, ws, prm, pb, spec, r_at, False, tl, yr_at, rec.unsafe_offset(row + 1 + n))
            rows += 1
        if not finite:
            state = IVP_FAILED
            iw[unsafe_offset=IN_FAIL] = Int32(HYBRID_NOT_FINITE)
            break
        if ended:
            state = IVP_EVENT
            break
        if not (tl < span):
            state = IVP_FINISHED
            break
        if crowded:
            state = IVP_FAILED
            iw[unsafe_offset=IN_FAIL] = Int32(HYBRID_CROWDED)
            break
        for i in range(n):
            ws[unsafe_offset=o.y + i] = ws[unsafe_offset=yr_at + i]
        o.t = tl
        iw[unsafe_offset=anew_at] = Int32(1)
    _put_by(o, ws, iw, state, rows, hits, reached)
