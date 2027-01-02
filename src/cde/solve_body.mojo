# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ONE TRAJECTORY of a controlled equation dz = f(t, z, args) dX, forward: what a device thread or an item of a host task runs, CP_LAUNCH
steps a launch. Where a launch ends changes no word: a trajectory's state lies in its own workspace and ints.

THE RIGHT-HAND SIDE is F X'(t), F = f(t, z, args) a matrix of n rows and c columns from the caller's program and X' the path's derivative: an
`OdeField` (pkpd/ode_bodies.mojo), so the pairs' step, its error control and its first step are integrate.solve_ivp's and nothing of them is
written here. A fixed step (`cd_fixed_step`) is the same stages by a table in the float block, without an error.

EVERY STEP ENDS ON A STOP (cde/words.mojo), so a step lies in one piece of the path: its three rows of coefficients stand in the workspace
(CP_AT_PIECE) and no evaluation looks for them. X' may jump from one piece to the next (a linear path's does), so the first slope of a
piece is evaluated anew (R_FRESH) and never taken over from the step before. The times of the answer are stops too: an answer is a
step's end, and no interpolant is formed.

PROGRAMS THAT CALL THE LIBRARY (ASKS, a compile-time word): a run is a step at a time, the workspace and the ints kept before each, until a
step asks what its tape does not answer (optimize/asked_step_cells.mojo); then they are put back.

THE WORD W (lane S10b; pkpd/width_steps.mojo): float32, or a binary64 in 64 bits, of every pointer but the ints'; the field says it
(`CdeSweep.W`), the gradients' sweeps too (lane w1464). No allocation, no state."""
from cde.words import (
    CC_FIRST_STEP, CC_MAX_STEP, CC_T0, CDE_FIXED, CD_DONE, CD_FAILED, CD_RUNNING, CI_FRESH, CI_INSIDE, CI_LEN, CI_NFEV, CI_REPORT,
    CI_STATE, CI_STOP, CI_TAKEN, CP_ASKS, CP_ASK_D, CP_ASK_ROOM, CP_ASK_ROWS, CP_AT_ASK, CP_AT_DX, CP_AT_F, CP_AT_PIECE, CP_AT_SOLVER,
    CP_C, CP_F, CP_K, CP_KEEP, CP_KNOTS, CP_LAUNCH, CP_LINEAR, CP_M, CP_N, CP_PB, CP_ROWS, CP_STAGES, CP_STOPS, CP_STOP_T, CP_WIDTHS, CS_ANSWER,
    CS_PIECE, CS_STEPS, R_ANSWER, R_END, R_FRESH, R_H, R_LEN, R_PIECE, R_START, W_H, W_PIECE, W_PIECE_T, W_T, cd_row_words, cd_stop, cp,
)
from optimize.asked_step_cells import (  # read by the instances with ASKS alone
    SA_BEGUN, STEP_ASK_FUN, step_ask, step_asked, step_copy, step_copy_ints, step_point, step_report, step_run_begins, step_saved_at,
    step_taken,
)
from core.width_words import ueq, ugt, unan
from optimize.stepper_field import stepper_args, stepper_int, stepper_load
from pkpd.bodies import FPtr, IPtr
from pkpd.ode_bodies import (
    OdeField, OdeState, PK_ODE_OK, _rk_a, _rk_b, _rk_c, ode_layout, ode_start, ode_step,
)
from pkpd.width_steps import WPtr, oa, ofinite, ofma, oint, oq, os
from usermodel.arith import int_word, word_int
from usermodel.eval import um_forward, um_header, um_ref
from usermodel.words import UH_OUT

#: a fixed step's table, behind the tolerances: four rows of a, then b and c
comptime CT_B = 16
comptime CT_C = 20
comptime CT_LEN = 24


# ---------------------------------------------------------------- the methods' coefficients, of a pair or of a fixed step
@always_inline
def cd_a[M: Int, W: DType](prm: WPtr[W], tab: Int, s: Int, j: Int) -> Scalar[W]:
    comptime if M == CDE_FIXED:
        return prm[unsafe_offset=tab + 4 * s + j]
    else:
        return _rk_a[M, W](prm, tab, s, j)


@always_inline
def cd_b[M: Int, W: DType](prm: WPtr[W], tab: Int, j: Int) -> Scalar[W]:
    comptime if M == CDE_FIXED:
        return prm[unsafe_offset=tab + CT_B + j]
    else:
        return _rk_b[M, W](prm, tab, j)


@always_inline
def cd_c[M: Int, W: DType](prm: WPtr[W], tab: Int, s: Int) -> Scalar[W]:
    comptime if M == CDE_FIXED:
        return prm[unsafe_offset=tab + CT_C + s]
    else:
        return _rk_c[M, W](prm, tab, s)


# ---------------------------------------------------------------- the path
@always_inline
def cd_piece[W: DType = DType.float32](prm: WPtr[W], spec: IPtr, x: WPtr[W], ws: WPtr[W], piece: Int):
    """Piece `piece` of the trajectory's path into CP_AT_PIECE: b, 2c and 3d, X' = b + (2c + 3d f) f, f the time since its start."""
    var c = cp(spec, CP_C)
    var dst = cp(spec, CP_AT_PIECE)
    ws[unsafe_offset=W_PIECE] = stepper_int[W](piece)
    ws[unsafe_offset=W_PIECE_T] = prm[unsafe_offset=cp(spec, CP_KNOTS) + piece]
    if cp(spec, CP_LINEAR) != 0:
        var wide = prm[unsafe_offset=cp(spec, CP_WIDTHS) + piece]
        for j in range(c):
            ws[unsafe_offset=dst + j] = oq(os(x[unsafe_offset=(piece + 1) * c + j], x[unsafe_offset=piece * c + j]), wide)
        for j in range(c, 3 * c):
            ws[unsafe_offset=dst + j] = Scalar[W](0)
        return
    for j in range(3 * c):
        ws[unsafe_offset=dst + j] = x[unsafe_offset=(4 * piece + 1) * c + j]


@always_inline
def cd_control[W: DType = DType.float32](spec: IPtr, ws: WPtr[W], t: Scalar[W]):
    """X'(t) of the piece in the workspace, into CP_AT_DX."""
    var c = cp(spec, CP_C)
    var piece = cp(spec, CP_AT_PIECE)
    var dst = cp(spec, CP_AT_DX)
    var f = os(t, ws[unsafe_offset=W_PIECE_T])
    for j in range(c):
        var bend = ofma(ws[unsafe_offset=piece + 2 * c + j], f, ws[unsafe_offset=piece + c + j])
        ws[unsafe_offset=dst + j] = ofma(bend, f, ws[unsafe_offset=piece + j])


# ---------------------------------------------------------------- the right-hand side
@always_inline
def cd_inputs(spec: IPtr) -> Int:
    """The numbers f's program takes: the time, the state, args."""
    return 1 + cp(spec, CP_N) + cp(spec, CP_K)


@always_inline
def cd_matrix[ASKS: Bool, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, ws: WPtr[W], x: WPtr[W], t: Scalar[W]) -> WPtr[W]:
    """Where f(t0 + t, x, args) stands, n rows of c: in its scratch, among its plan's constants, or (ASKS) behind its inputs, from the tape
    (zeros where the tape has no answer)."""
    var n = cp(spec, CP_N)
    var scr = ws.unsafe_offset(cp(spec, CP_AT_F))
    stepper_load[W](scr, n, oa(prm[unsafe_offset=CC_T0], t), x)
    comptime if ASKS:
        comptime assert W == DType.float32, "a program that calls the library has no float64 answer"
        var count = cd_inputs(spec)
        var d = cp(spec, CP_ASK_D)
        var ask = rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK)))
        var point = rebind[WPtr[W]](step_point(ask))
        for e in range(d):
            point[unsafe_offset=e] = scr[unsafe_offset=e] if e < count else Scalar[W](0)
        var answer = rebind[WPtr[W]](step_ask(rebind[FPtr](prm), ask, d, cp(spec, CP_ASK_ROOM), STEP_ASK_FUN))
        for e in range(n * cp(spec, CP_C)):
            scr[unsafe_offset=count + e] = answer[unsafe_offset=e]
        return scr.unsafe_offset(count)
    else:
        var plan = prm.unsafe_offset(cp(spec, CP_F))
        um_forward[W](plan, scr)
        return um_ref[W](plan, scr, um_header[W](plan, UH_OUT))


@always_inline
def cd_slope[W: DType = DType.float32](spec: IPtr, ws: WPtr[W], v: WPtr[W], f_at: Int):
    """F X' into ws[f_at ..], n numbers: v the matrix F, X' in CP_AT_DX."""
    var c = cp(spec, CP_C)
    var dx = cp(spec, CP_AT_DX)
    for i in range(cp(spec, CP_N)):
        var acc = Scalar[W](0)
        for j in range(c):
            acc = ofma(v[unsafe_offset=i * c + j], ws[unsafe_offset=dx + j], acc)
        ws[unsafe_offset=f_at + i] = acc


trait CdeSweep(OdeField):
    """What `cd_solve` carries over the stops, one way or the other: the state forward (`CdeField`), or the adjoint equations from the
    last time to the first (cde/adjoint_body.mojo), whose stops are the same ones counted from the end. `y`: where the solver's state
    stands in ws. `first`, `own` and `zs`: `cd_solve`'s arrays."""

    comptime JUMPS: Bool  # the state is changed at a time of the answer, so the next step's first slope is evaluated anew
    comptime W: DType     # the word of the sweep (module note)

    @staticmethod
    def begin(spec: IPtr, ws: WPtr[Self.W], y: Int, first: WPtr[Self.W], own: WPtr[Self.W], zs: WPtr[Self.W]) -> Bool:
        """The state at the start. False: there is nothing to go on from."""
        ...

    @staticmethod
    def reach(spec: IPtr, ws: WPtr[Self.W], y: Int, first: WPtr[Self.W], zs: WPtr[Self.W], answer: Int):
        """Time `answer` of the answer is reached."""
        ...

    @staticmethod
    def left(prm: WPtr[Self.W], spec: IPtr, ws: WPtr[Self.W], y: Int, own: WPtr[Self.W], piece: Int):
        """The last step in `piece` is made, and what comes after it is evaluated: once a step, the last thing it does."""
        ...

    @staticmethod
    def failed(spec: IPtr, ws: WPtr[Self.W], own: WPtr[Self.W], zs: WPtr[Self.W], stop: Int):
        """No step could be made toward stop `stop`."""
        ...


struct CdeField[ASKS: Bool, WORD: DType = DType.float32](CdeSweep):
    """z' = f(t, z, args) X'(t) (module note): prm the call's float block, spec its ints, ws the trajectory's workspace."""

    comptime TIMED = True
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = False
    comptime JUMPS = False
    comptime W = Self.WORD

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        Self.rhs_in[DType.float32](prm, pb, spec, n, ws, x_at, r_at, f_at, t)

    @staticmethod
    def rhs_in[W: DType](prm: WPtr[W], pb: Int, spec: IPtr, n: Int, ws: WPtr[W], x_at: Int, r_at: Int, f_at: Int, t: Scalar[W]):
        var v = cd_matrix[Self.ASKS, W](prm, spec, ws, ws.unsafe_offset(x_at), t)
        cd_control[W](spec, ws, t)
        cd_slope[W](spec, ws, v, f_at)

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        """No method here reads one."""
        pass

    @staticmethod
    def begin(spec: IPtr, ws: WPtr[Self.W], y: Int, first: WPtr[Self.W], own: WPtr[Self.W], zs: WPtr[Self.W]) -> Bool:
        for i in range(cp(spec, CP_N)):
            ws[unsafe_offset=y + i] = first[unsafe_offset=i]
            zs[unsafe_offset=i] = first[unsafe_offset=i]
        return True

    @staticmethod
    def reach(spec: IPtr, ws: WPtr[Self.W], y: Int, first: WPtr[Self.W], zs: WPtr[Self.W], answer: Int):
        var n = cp(spec, CP_N)
        for i in range(n):
            zs[unsafe_offset=answer * n + i] = ws[unsafe_offset=y + i]

    @staticmethod
    def left(prm: WPtr[Self.W], spec: IPtr, ws: WPtr[Self.W], y: Int, own: WPtr[Self.W], piece: Int):
        pass

    @staticmethod
    def failed(spec: IPtr, ws: WPtr[Self.W], own: WPtr[Self.W], zs: WPtr[Self.W], stop: Int):
        var n = cp(spec, CP_N)
        for s in range(stop, cp(spec, CP_STOPS)):  # driver-loop: over the times the trajectory did not reach
            var answer = cd_stop(spec, s, CS_ANSWER)
            if answer >= 0:
                for i in range(n):
                    zs[unsafe_offset=answer * n + i] = unan[Self.W]()


# ---------------------------------------------------------------- a fixed step
def cd_fixed_step[F: OdeField, W: DType](mut o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, spec: IPtr, r_at: Int, bound: Scalar[W],
                                         left: Int) -> Bool:
    """One of the `left` equal steps from o.t to `bound`, whose last one ends on `bound` itself. False: the state is no longer finite."""
    var n = o.n
    var tab = pb + 2 * n
    var stages = cp(spec, CP_STAGES)
    var end = bound
    if left > 1:
        end = oa(o.t, oq(os(bound, o.t), oint[W](left)))
    var h = os(end, o.t)
    for s in range(stages):  # small-loop(the stages: at most 4)
        for i in range(n):
            var acc = Scalar[W](0)
            for j in range(s):
                acc = ofma(prm[unsafe_offset=tab + 4 * s + j], ws[unsafe_offset=o.k + j * n + i], acc)
            ws[unsafe_offset=o.t1 + i] = ofma(h, acc, ws[unsafe_offset=o.y + i])
        F.rhs_in[W](prm, pb, spec, n, ws, o.t1, r_at, o.k + s * n, ofma(prm[unsafe_offset=tab + CT_C + s], h, o.t))
        o.nfev += 1
    var finite = True
    for i in range(n):
        var acc = Scalar[W](0)
        for j in range(stages):
            acc = ofma(prm[unsafe_offset=tab + CT_B + j], ws[unsafe_offset=o.k + j * n + i], acc)
        var before = ws[unsafe_offset=o.y + i]
        var after = ofma(h, acc, before)
        ws[unsafe_offset=o.yo + i] = before
        ws[unsafe_offset=o.y + i] = after
        finite = finite and ofinite(after)
    o.t_old = o.t
    o.t = end
    o.h_prev = h
    return finite


# ---------------------------------------------------------------- the trajectory
@always_inline
def _store[W: DType](spec: IPtr, ws: WPtr[W], o: OdeState[W], kept: WPtr[W], fresh: Int, answer: Int):
    """The step that has just been made as a kept one."""
    var n = o.n
    kept[unsafe_offset=R_START] = o.t_old
    kept[unsafe_offset=R_H] = o.h_prev
    kept[unsafe_offset=R_END] = o.t
    kept[unsafe_offset=R_FRESH] = stepper_int[W](fresh)
    kept[unsafe_offset=R_PIECE] = ws[unsafe_offset=W_PIECE]
    kept[unsafe_offset=R_ANSWER] = stepper_int[W](answer + 1)
    for i in range(n):
        kept[unsafe_offset=R_LEN + i] = ws[unsafe_offset=o.yo + i]
    for e in range(cp(spec, CP_ROWS) * n):
        kept[unsafe_offset=R_LEN + n + e] = ws[unsafe_offset=o.k + e]


def cd_solve[F: CdeSweep, M: Int](first: WPtr[F.W], args: WPtr[F.W], x: WPtr[F.W], prm: WPtr[F.W], spec: IPtr, ws: WPtr[F.W], iw: IPtr,
                                  own: WPtr[F.W], zs: WPtr[F.W], start: Bool):
    """The trajectory's next CP_LAUNCH steps of F by the method M. Every pointer but prm and spec is the trajectory's own: `first` z0 (n), args,
    its path (CP_X_WORDS), its workspace, its ints, `own` CP_KEEP kept steps, zs its states at the answer's times (CP_NT rows of n). Of the
    adjoint equations `first` is the gradient in those states and `own` the path's."""
    comptime W = F.W
    var n = cp(spec, CP_N)
    var m = cp(spec, CP_M)
    var pb = cp(spec, CP_PB)
    var r_at = cp(spec, CP_AT_F)
    var stops = cp(spec, CP_STOPS)
    var times = prm.unsafe_offset(cp(spec, CP_STOP_T))
    var keep = cp(spec, CP_KEEP)
    var o = ode_layout[M, W](m, cp(spec, CP_AT_SOLVER), 0, prm[unsafe_offset=pb], prm[unsafe_offset=CC_MAX_STEP], prm[unsafe_offset=CC_FIRST_STEP])
    if start:
        for k in range(CI_LEN):  # small-loop(the trajectory's ints)
            iw[unsafe_offset=k] = Int32(0)
        stepper_args[W](ws.unsafe_offset(r_at), n, args, cp(spec, CP_K))
        if not F.begin(spec, ws, o.y, first, own, zs):
            iw[unsafe_offset=CI_STATE] = Int32(CD_FAILED)
            return
        if stops == 0:  # (one time: the start itself)
            iw[unsafe_offset=CI_STATE] = Int32(CD_DONE)
            return
        cd_piece[W](prm, spec, x, ws, cd_stop(spec, 0, CS_PIECE))
        iw[unsafe_offset=CI_FRESH] = Int32(1)
        comptime if M != CDE_FIXED:
            ode_start[F, M, W](o, ws, prm, pb, spec, r_at, times[unsafe_offset=0])
    else:
        if Int(iw[unsafe_offset=CI_STATE]) != CD_RUNNING:
            return
        o.t = ws[unsafe_offset=W_T]
        o.h_abs = ws[unsafe_offset=W_H]
        o.nfev = Int(iw[unsafe_offset=CI_NFEV])
    var state = CD_RUNNING
    var stop = Int(iw[unsafe_offset=CI_STOP])
    var inside = Int(iw[unsafe_offset=CI_INSIDE])
    var taken = Int(iw[unsafe_offset=CI_TAKEN])
    var fresh = Int(iw[unsafe_offset=CI_FRESH])
    for _ in range(cp(spec, CP_LAUNCH)):  # driver-loop: over the steps of one launch
        var bound = times[unsafe_offset=stop]
        comptime if M == CDE_FIXED:
            if not cd_fixed_step[F, W](o, ws, prm, pb, spec, r_at, bound, cd_stop(spec, stop, CS_STEPS) - inside):
                state = CD_FAILED
        else:
            var wanted = o.h_abs
            if ode_step[F, M, W](o, ws, iw, prm, pb, spec, r_at, bound) != PK_ODE_OK:  # (a pair reads no pivots)
                state = CD_FAILED
            elif ueq(o.t, bound) and ugt(wanted, o.h_abs):  # (a step cut to end on a stop does not shorten the next one)
                o.h_abs = wanted
        if state == CD_FAILED:
            break
        var landed = ueq(o.t, bound)
        var answer = cd_stop(spec, stop, CS_ANSWER) if landed else -1
        if keep > 0:
            _store[W](spec, ws, o, own.unsafe_offset(taken * cd_row_words(n, cp(spec, CP_ROWS))), fresh, answer)
        taken += 1
        inside += 1
        fresh = 0
        if not landed:
            continue
        if answer >= 0:
            F.reach(spec, ws, o.y, first, zs, answer)
        stop += 1
        inside = 0
        var before = word_int(ws[unsafe_offset=W_PIECE])
        if stop == stops:
            state = CD_DONE
            F.left(prm, spec, ws, o.y, own, before)
            break
        var next = cd_stop(spec, stop, CS_PIECE)
        var turns = next != before
        if turns:
            cd_piece[W](prm, spec, x, ws, next)
        if turns or (F.JUMPS and answer >= 0):
            fresh = 1
            comptime if M != CDE_FIXED:  # (the slope on the new piece's side)
                F.rhs_in[W](prm, pb, spec, m, ws, o.y, r_at, o.f, o.t)
                o.nfev += 1
        if turns:
            F.left(prm, spec, ws, o.y, own, before)
    if state == CD_FAILED:
        F.failed(spec, ws, own, zs, stop)
    ws[unsafe_offset=W_T] = o.t
    ws[unsafe_offset=W_H] = o.h_abs
    iw[unsafe_offset=CI_STATE] = Int32(state)
    iw[unsafe_offset=CI_NFEV] = Int32(o.nfev)
    iw[unsafe_offset=CI_STOP] = Int32(stop)
    iw[unsafe_offset=CI_INSIDE] = Int32(inside)
    iw[unsafe_offset=CI_TAKEN] = Int32(taken)
    iw[unsafe_offset=CI_FRESH] = Int32(fresh)


def cd_solve_asked[F: CdeSweep, M: Int](first: FPtr, args: FPtr, x: FPtr, prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, own: FPtr, zs: FPtr,
                                        start: Bool, which: Int, tapes: Int):
    """Trajectory `which`'s (of `tapes`) run of a round (module note, PROGRAMS THAT CALL THE LIBRARY); CP_LAUNCH is 1. What a step writes
    outside the workspace and the ints, a kept step and an answer, stands behind those the trajectory has, so a step run again writes it
    again; what it ADDS outside them (`F.left`) it adds only where every evaluation was answered."""
    var d = cp(spec, CP_ASK_D)
    var room = cp(spec, CP_ASK_ROOM)
    var fixed = cp(spec, CP_AT_ASK)
    var scr = ws.unsafe_offset(fixed)
    var saved = scr.unsafe_offset(step_saved_at(d, room))
    var beside = iw.unsafe_offset(CI_LEN)
    step_run_begins(scr, cp(spec, CP_ASKS), tapes, which, cp(spec, CP_ASK_ROWS), d, room, start)
    var begins = word_int(scr[unsafe_offset=SA_BEGUN]) == 0
    while begins or Int(iw[unsafe_offset=CI_STATE]) == CD_RUNNING:  # driver-loop: over the steps of one run
        if not begins:
            step_copy(ws, saved, fixed)
            step_copy_ints(iw, beside, CI_LEN)
        cd_solve[F, M](rebind[WPtr[F.W]](first), rebind[WPtr[F.W]](args), rebind[WPtr[F.W]](x), rebind[WPtr[F.W]](prm), spec,
                       rebind[WPtr[F.W]](ws), iw, rebind[WPtr[F.W]](own), rebind[WPtr[F.W]](zs), begins)
        if step_asked(scr):
            if begins:
                iw[unsafe_offset=CI_STATE] = Int32(CD_RUNNING)
            else:
                step_copy(saved, ws, fixed)
                step_copy_ints(beside, iw, CI_LEN)
            break
        step_taken(scr)
        scr[unsafe_offset=SA_BEGUN] = int_word(1)
        begins = False
    step_report(scr, iw.unsafe_offset(CI_REPORT))
