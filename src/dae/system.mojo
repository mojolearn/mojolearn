# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE EQUATIONS F(t, y, y') = 0 OF A CALL, evaluated: the residual, its two matrices J = dF/dy and M = dF/dy', and its reverse
sweep. Two forms, a compile-time word:

  IMPLICIT       F is the caller's program of (t, y, y', *args)
  not IMPLICIT   F = mass(t, y) y' - f(t, y): f a program of (t, y, *args), the mass matrix n x n numbers or a program of the same
                 inputs that answers them, a row an equation

TIME AND SLOPES are the solver's: time since t0 along the integration, and s = dy/d(that time). The program's y' is
IC_DIR times s, and M here is dF/ds, so an integration toward smaller times needs nothing else.

THE SCRATCH at `r_at` (one state's; `DAE_*`): M column-major (n x n), two words of dae/stepper.mojo, then the program of f or
F, its S values and S more for a sweep's tangents or adjoints, then the mass matrix's program in the same way. args are loaded
once a state (`dae_load_args`): no instruction of a program writes an input's words.

The matrices are the programs' exact derivatives, one forward sweep a column (usermodel/eval.mojo). ARITHMETIC: the seams of
pkpd/bodies.mojo and of the evaluator, one order on every column. One thread; the caller's words only; no state.

THE WORD W (lane S10c, 2027-01-01) of the evaluation, the residual, the matrices and (lane w1467) the reverse sweeps: float32, or a float64 as
its 64 bits (pkpd/width_steps.mojo), the solver's. The replayed calls are float32's alone.

ASKS (a compile-time word; lane w1253a): THE PROGRAMS CALL FUNCTIONS OF THE LIBRARY and are replayed between the runs of a step
(optimize/asked_step_cells.mojo). Behind M and the two words stands the asking scratch in the programs' place. `dae_evaluate` then
lays the point alone; the residual asks F (or f, and mass), the matrices ask the derivatives: a pull an equation, whose row
has both J and M of the implicit form. A POINT is (t, y, along y') there, (t, y) with a matrix of numbers, and with a mass
program (t, y, W): W = (n - 1) n zeros, s, (n - 1) n zeros, in which n words before each other stand the n cotangents
e_i s^T of the program's n x n values, so that d(mass s) / dy is n pulls more (`dae_ask_point`). A matrix a step has no answer
for yet is the identity: such a step is put back whatever it does, and it then ends at once.

THE GRADIENT OF SUCH A CALL (lane w1265; DAE_ASK_WHOLE). Its reverse sweeps are pulls (optimize/asked_stepper.mojo THE BACKWARD PASS), which
answer args' part too: a point holds args behind (t, y, y') or (t, y), and then the pull's cotangent, or W, in the same words. The
derivative of the matrix M of the implicit form, which the gradient through a start needs, is a second derivative of F: a difference of two
pulls, about four digits of that one term (`_asked_form_pull`); every other term is a pull."""
from optimize.asked_step_cells import (
    STEP_ASK_FUN, STEP_ASK_JAC, STEP_ASK_PULLS, STEP_ASK_SLOPES, step_ask, step_asked, step_point,
)
from optimize.ivp_body import ivp_time
from optimize.stepper_field import stepper_args, stepper_load
from optimize.words import (
    IC_DIR, IV_ARGS, IV_ASK_LAST, IV_ASK_POINT, IV_ASK_ROOM, IV_FUN, IV_FUN_SLOTS, IV_JAC, IV_JAC_FORM, IV_NARGS,
)
from core.width_words import uneg
from pkpd.bodies import FPtr, IPtr, pk_a, pk_abs, pk_fma, pk_m, pk_max, pk_q, pk_s
from pkpd.width_steps import WPtr, oa, ofinite, ofma, oint, om, os
from usermodel.eval import um_backward, um_backward_tangent, um_forward, um_header, um_jacobian_column, um_ref, um_tangent
from usermodel.words import UH_OUT, UH_SLOTS

#: IV_JAC_FORM of these calls: what stands at IV_JAC (none of solve_ivp's IVJ_* codes, whose constant matrix is a Jacobian)
comptime DAE_NO_MASS = 0
comptime DAE_MASS_PROGRAM = 4
comptime DAE_MASS_MATRIX = 5

#: the scratch's words behind M: the order of the step being taken, and the length of the one before it
comptime DAE_ORDER = 0
comptime DAE_PRIOR = 1
comptime DAE_NOTES = 2

#: the mass matrix's program among a tape's (the kind the steppers of one right-hand side give the caller's Jacobian)
comptime DAE_ASK_MASS = STEP_ASK_JAC


#: 1: the call is a gradient, whose points hold args behind what the programs take before them (module note, THE GRADIENT); the word
#: of the order of a program's inputs, which a system's programs do not leave open
comptime DAE_ASK_WHOLE = IV_ASK_LAST


def dae_ask_point(n: Int, form: Int, turns: Bool = False, nargs: Int = 0) -> Int:
    """The words of a replayed call's point (module note, ASKS). `turns`: of a gradient's, args and a cotangent among them."""
    var args = nargs if turns else 0
    var given = n if turns else 0  # (behind a mass program's inputs W has room for its n x n)
    if form == DAE_NO_MASS:
        return 1 + 2 * n + args + given
    return 1 + n + args + (2 * n - 1) * n if form == DAE_MASS_PROGRAM else 1 + n + args + given


@always_inline
def dae_ask_slope_at(n: Int, args: Int) -> Int:
    """Where s stands in the point of a call with a mass program; `args`: the numbers of args before W."""
    return 1 + n * n + args


@always_inline
def _asked_args(spec: IPtr) -> Int:
    """The numbers of args in a replayed call's points."""
    return Int(spec[unsafe_offset=IV_NARGS]) if spec[unsafe_offset=DAE_ASK_WHOLE] != Int32(0) else 0


@always_inline
def dae_scratch_head(n: Int) -> Int:
    """The scratch's words before the programs' (IV_JAC_SLOTS)."""
    return n * n + DAE_NOTES


@always_inline
def _fun[W: DType, //](prm: WPtr[W], spec: IPtr) -> WPtr[W]:
    return prm.unsafe_offset(Int(spec[unsafe_offset=IV_FUN]))


@always_inline
def _mass_plan[W: DType, //](prm: WPtr[W], spec: IPtr) -> WPtr[W]:
    return prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC]))


@always_inline
def _mass_scratch[W: DType, //](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int) -> WPtr[W]:
    return ws.unsafe_offset(r_at + dae_scratch_head(n) + 2 * um_header[W](_fun(prm, spec), UH_SLOTS))


@always_inline
def dae_mass_moves(spec: IPtr) -> Bool:
    """Whether the mass matrix is a program."""
    return Int(spec[unsafe_offset=IV_JAC_FORM]) == DAE_MASS_PROGRAM


def dae_load_args[IMPLICIT: Bool, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int):
    """args' numbers into the programs' inputs: once a state."""
    var args = prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS]))
    var count = Int(spec[unsafe_offset=IV_NARGS])
    comptime if IMPLICIT:
        stepper_args[W](ws.unsafe_offset(r_at + dae_scratch_head(n)), 2 * n, args, count)
    else:
        stepper_args[W](ws.unsafe_offset(r_at + dae_scratch_head(n)), n, args, count)
        if dae_mass_moves(spec):
            stepper_args[W](_mass_scratch(prm, spec, n, ws, r_at), n, args, count)


@always_inline
def _answer(prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, kind: Int) -> FPtr:
    """What the tape answers for program `kind` at the point `dae_evaluate` laid (ASKS)."""
    return step_ask(prm, ws.unsafe_offset(r_at + dae_scratch_head(n)), Int(spec[unsafe_offset=IV_ASK_POINT]),
                    Int(spec[unsafe_offset=IV_ASK_ROOM]), kind)


@always_inline
def _numbers[IMPLICIT: Bool](spec: IPtr, n: Int) -> Int:
    """The numbers a program of a gradient's call takes, args with them: its cotangent stands behind them in a point."""
    comptime if IMPLICIT:
        return 1 + 2 * n + Int(spec[unsafe_offset=IV_NARGS])
    else:
        return 1 + n + Int(spec[unsafe_offset=IV_NARGS])


@always_inline
def _asked_evaluate[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, t: Float32, y_at: Int, s_at: Int):
    """`dae_evaluate` of a replayed call: the point alone (module note, ASKS)."""
    var point = step_point(ws.unsafe_offset(r_at + dae_scratch_head(n)))
    stepper_load(point, n, ivp_time(prm, t), ws.unsafe_offset(y_at))
    if spec[unsafe_offset=DAE_ASK_WHOLE] != Int32(0):  # (a gradient's: args, and zeros where a pull's cotangent stood)
        var count = Int(spec[unsafe_offset=IV_NARGS])
        var args = prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS]))
        var behind = _numbers[IMPLICIT](spec, n) - count
        for e in range(count):
            point[unsafe_offset=behind + e] = args[unsafe_offset=e]
        for e in range(behind + count, Int(spec[unsafe_offset=IV_ASK_POINT])):
            point[unsafe_offset=e] = Float32(0)
    comptime if IMPLICIT:
        for i in range(n):
            point[unsafe_offset=1 + n + i] = pk_m(prm[unsafe_offset=IC_DIR], ws[unsafe_offset=s_at + i])
    else:
        if dae_mass_moves(spec):  # (the zeros around s stand since the run began, or since the lines above)
            var at = dae_ask_slope_at(n, _asked_args(spec))
            for i in range(n):
                point[unsafe_offset=at + i] = ws[unsafe_offset=s_at + i]


def dae_evaluate[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int,
                                                                               t: Scalar[W], y_at: Int, s_at: Int):
    """The programs run at (t, ws[y_at ..], ws[s_at ..]), their values left in their scratch for the functions below."""
    comptime if ASKS:
        _asked_evaluate[IMPLICIT](rebind[FPtr](prm), spec, n, rebind[FPtr](ws), r_at, rebind[Float32](t), y_at, s_at)
        return
    var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
    var time = ivp_time[W](prm, t)
    stepper_load[W](scr, n, time, ws.unsafe_offset(y_at))
    comptime if IMPLICIT:
        var along = prm[unsafe_offset=IC_DIR]
        for i in range(n):
            scr[unsafe_offset=1 + n + i] = om(along, ws[unsafe_offset=s_at + i])
    um_forward[W](_fun(prm, spec), scr)
    comptime if not IMPLICIT:
        if dae_mass_moves(spec):
            var own = _mass_scratch(prm, spec, n, ws, r_at)
            stepper_load[W](own, n, time, ws.unsafe_offset(y_at))
            um_forward[W](_mass_plan(prm, spec), own)


@always_inline
def _mass_rows[ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int) -> WPtr[W]:
    """The mass matrix, a row an equation: the call's numbers, or the program's answer after `dae_evaluate`."""
    var plan = _mass_plan(prm, spec)
    if not dae_mass_moves(spec):
        return plan
    comptime if ASKS:
        return rebind[WPtr[W]](_answer(rebind[FPtr](prm), spec, n, rebind[FPtr](ws), r_at, DAE_ASK_MASS))
    return um_ref[W](plan, _mass_scratch(prm, spec, n, ws, r_at), um_header[W](plan, UH_OUT))


def dae_residual[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int,
                                                                               s_at: Int, dst: Int) -> Bool:
    """F into ws[dst ..] after `dae_evaluate` at the same slopes; False where it is not finite."""
    var values: WPtr[W]
    comptime if ASKS:
        values = rebind[WPtr[W]](_answer(rebind[FPtr](prm), spec, n, rebind[FPtr](ws), r_at, STEP_ASK_FUN))
    else:
        var plan = _fun(prm, spec)
        values = um_ref[W](plan, ws.unsafe_offset(r_at + dae_scratch_head(n)), um_header[W](plan, UH_OUT))
    var fin = True
    comptime if IMPLICIT:
        for i in range(n):
            ws[unsafe_offset=dst + i] = values[unsafe_offset=i]
            if not ofinite(values[unsafe_offset=i]):
                fin = False
    else:
        var rows = _mass_rows[ASKS, W](prm, spec, n, ws, r_at)
        var along = prm[unsafe_offset=IC_DIR]
        for i in range(n):
            var acc = oint[W](0)
            for k in range(n):
                acc = ofma(rows[unsafe_offset=i * n + k], ws[unsafe_offset=s_at + k], acc)
            var v = os(om(along, acc), values[unsafe_offset=i])
            ws[unsafe_offset=dst + i] = v
            if not ofinite(v):
                fin = False
    return fin


def _asked_matrices[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, j_at: Int):
    """`dae_matrices` from the tape (module note, ASKS)."""
    var along = prm[unsafe_offset=IC_DIR]
    var slopes = _answer(prm, spec, n, ws, r_at, STEP_ASK_SLOPES + STEP_ASK_FUN)
    comptime if IMPLICIT:
        var wide = 1 + 2 * n + _asked_args(spec)
        for k in range(n):
            for i in range(n):
                ws[unsafe_offset=j_at + k * n + i] = slopes[unsafe_offset=i * wide + 1 + k]
                ws[unsafe_offset=r_at + k * n + i] = pk_m(along, slopes[unsafe_offset=i * wide + 1 + n + k])
    else:
        var wide = 1 + n + _asked_args(spec)
        var rows = _mass_rows[True](prm, spec, n, ws, r_at)
        for k in range(n):
            for i in range(n):
                ws[unsafe_offset=j_at + k * n + i] = -slopes[unsafe_offset=i * wide + 1 + k]
                ws[unsafe_offset=r_at + k * n + i] = pk_m(along, rows[unsafe_offset=i * n + k])
        if dae_mass_moves(spec):
            var turns = _answer(prm, spec, n, ws, r_at, STEP_ASK_SLOPES + DAE_ASK_MASS)
            for k in range(n):
                for i in range(n):
                    ws[unsafe_offset=j_at + k * n + i] = pk_fma(along, turns[unsafe_offset=i * wide + 1 + k],
                                                                ws[unsafe_offset=j_at + k * n + i])
    if step_asked(ws.unsafe_offset(r_at + dae_scratch_head(n))):
        for k in range(n):
            for i in range(n):
                ws[unsafe_offset=j_at + k * n + i] = Float32(0)
                ws[unsafe_offset=r_at + k * n + i] = Float32(1) if i == k else Float32(0)


def dae_matrices[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int,
                                                                               s_at: Int, j_at: Int):
    """J into ws[j_at ..] and M into ws[r_at ..], both column-major, after `dae_evaluate` at the same slopes. The derivative of
    the mass matrix along y is in J."""
    comptime if ASKS:
        _asked_matrices[IMPLICIT](rebind[FPtr](prm), spec, n, rebind[FPtr](ws), r_at, j_at)
        return
    var plan = _fun(prm, spec)
    var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
    var tan = scr.unsafe_offset(um_header[W](plan, UH_SLOTS))
    var along = prm[unsafe_offset=IC_DIR]
    for k in range(n):  # the state's components: the unknowns 1 .. n (t is 0)
        um_jacobian_column[W](plan, scr, tan, 1 + k, ws.unsafe_offset(j_at + k * n))
    comptime if IMPLICIT:
        for k in range(n):  # the slopes: the unknowns n + 1 .. 2 n
            um_jacobian_column[W](plan, scr, tan, 1 + n + k, ws.unsafe_offset(r_at + k * n))
            for i in range(n):
                ws[unsafe_offset=r_at + k * n + i] = om(along, ws[unsafe_offset=r_at + k * n + i])
    else:
        var rows = _mass_rows[False, W](prm, spec, n, ws, r_at)
        for k in range(n):
            for i in range(n):
                ws[unsafe_offset=j_at + k * n + i] = uneg(ws[unsafe_offset=j_at + k * n + i])
                ws[unsafe_offset=r_at + k * n + i] = om(along, rows[unsafe_offset=i * n + k])
        if not dae_mass_moves(spec):
            return
        # d(mass(t, y) y') / dy_k: one forward sweep of the mass matrix's program along y_k, times y'
        var own = _mass_plan(prm, spec)
        var own_scr = _mass_scratch(prm, spec, n, ws, r_at)
        var own_tan = own_scr.unsafe_offset(um_header[W](own, UH_SLOTS))
        var o = um_header[W](own, UH_OUT)
        if o < 0:  # (the program's answer is one of its constants)
            return
        var inputs = 1 + n + Int(spec[unsafe_offset=IV_NARGS])
        for k in range(n):
            for e in range(inputs):
                own_tan[unsafe_offset=e] = oint[W](0)
            own_tan[unsafe_offset=1 + k] = oint[W](1)
            um_tangent[W](own, own_scr, own_tan)
            for i in range(n):
                var acc = oint[W](0)
                for e in range(n):
                    acc = ofma(own_tan[unsafe_offset=o + i * n + e], ws[unsafe_offset=s_at + e], acc)
                ws[unsafe_offset=j_at + k * n + i] = ofma(along, acc, ws[unsafe_offset=j_at + k * n + i])


def _asked_pull[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, s_at: Int, mu_at: Int, y_bar: Int, s_bar: Int,
                                theta: Int):
    """`dae_pull` from the tape (module note, THE GRADIENT): one pull a program, its cotangent behind the point's numbers."""
    var count = Int(spec[unsafe_offset=IV_NARGS])
    var numbers = _numbers[IMPLICIT](spec, n)
    var point = step_point(ws.unsafe_offset(r_at + dae_scratch_head(n)))
    var along = prm[unsafe_offset=IC_DIR]
    for i in range(n):
        comptime if IMPLICIT:
            point[unsafe_offset=numbers + i] = ws[unsafe_offset=mu_at + i]
        else:
            point[unsafe_offset=numbers + i] = -ws[unsafe_offset=mu_at + i]
    var adj = _answer(prm, spec, n, ws, r_at, STEP_ASK_PULLS + STEP_ASK_FUN)
    for i in range(n):
        ws[unsafe_offset=y_bar + i] = adj[unsafe_offset=1 + i]
    for e in range(count):
        ws[unsafe_offset=theta + e] = pk_s(ws[unsafe_offset=theta + e], adj[unsafe_offset=numbers - count + e])
    comptime if IMPLICIT:
        for i in range(n):
            ws[unsafe_offset=s_bar + i] = pk_m(along, adj[unsafe_offset=1 + n + i])
    else:
        var rows = _mass_rows[True](prm, spec, n, ws, r_at)
        for k in range(n):
            var acc = Float32(0)
            for i in range(n):
                acc = pk_fma(rows[unsafe_offset=i * n + k], ws[unsafe_offset=mu_at + i], acc)
            ws[unsafe_offset=s_bar + k] = pk_m(along, acc)
        if not dae_mass_moves(spec):
            return
        var own = _asked_mass_pull(prm, spec, n, ws, r_at, along, mu_at, s_at)
        for i in range(n):
            ws[unsafe_offset=y_bar + i] = pk_a(ws[unsafe_offset=y_bar + i], own[unsafe_offset=1 + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = pk_s(ws[unsafe_offset=theta + e], own[unsafe_offset=1 + n + e])


@always_inline
def _asked_mass_pull(prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, along: Float32, u_at: Int, v_at: Int) -> FPtr:
    """The gradient of along (u^T M v), u = ws[u_at ..] and v = ws[v_at ..] held, in the numbers the mass matrix's program takes: one
    pull of it at the point `dae_evaluate` laid."""
    var numbers = _numbers[False](spec, n)
    var point = step_point(ws.unsafe_offset(r_at + dae_scratch_head(n)))
    for i in range(n):
        var given = pk_m(along, ws[unsafe_offset=u_at + i])
        for k in range(n):
            point[unsafe_offset=numbers + i * n + k] = pk_m(given, ws[unsafe_offset=v_at + k])
    return _answer(prm, spec, n, ws, r_at, STEP_ASK_PULLS + DAE_ASK_MASS)


def _asked_form_pull[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, u_at: Int, v_at: Int, along: Float32, extra: Int,
                                     y_bar: FPtr, yp_bar: FPtr, theta: Int):
    """`dae_form_pull` from the tape (module note, THE GRADIENT). The implicit form's is a second derivative of F: the difference of two
    pulls of along u, at y' + e v and y' - e v, over 2 e, e = eps^(1/3) max(1, |y'|) / |v| in the largest component."""
    var count = Int(spec[unsafe_offset=IV_NARGS])
    comptime if not IMPLICIT:
        var own = _asked_mass_pull(prm, spec, n, ws, r_at, along, u_at, v_at)
        for i in range(n):
            y_bar[unsafe_offset=i] = pk_a(y_bar[unsafe_offset=i], own[unsafe_offset=1 + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = pk_a(ws[unsafe_offset=theta + e], own[unsafe_offset=1 + n + e])
    else:
        var numbers = _numbers[True](spec, n)
        var point = step_point(ws.unsafe_offset(r_at + dae_scratch_head(n)))
        var largest = Float32(1)
        var reach = Float32(0)
        for i in range(n):
            largest = pk_max(largest, pk_abs(point[unsafe_offset=1 + n + i]))
            reach = pk_max(reach, pk_abs(ws[unsafe_offset=v_at + i]))
            ws[unsafe_offset=extra + i] = point[unsafe_offset=1 + n + i]
            point[unsafe_offset=numbers + i] = pk_m(along, ws[unsafe_offset=u_at + i])
        if not (reach > Float32(0)):  # (no direction: its derivative is 0)
            return
        var h = pk_q(pk_m(Float32(4.92156660115185e-03), largest), reach)
        var twice = pk_a(h, h)
        for side in range(2):  # small-loop(the two sides)
            var step = h if side == 0 else -h
            for i in range(n):
                point[unsafe_offset=1 + n + i] = pk_fma(step, ws[unsafe_offset=v_at + i], ws[unsafe_offset=extra + i])
            var turn = _answer(prm, spec, n, ws, r_at, STEP_ASK_PULLS + STEP_ASK_FUN)
            var over = twice if side == 0 else -twice
            for i in range(n):
                y_bar[unsafe_offset=i] = pk_a(y_bar[unsafe_offset=i], pk_q(turn[unsafe_offset=1 + i], over))
                yp_bar[unsafe_offset=i] = pk_a(yp_bar[unsafe_offset=i], pk_q(turn[unsafe_offset=1 + n + i], over))
            for e in range(count):
                ws[unsafe_offset=theta + e] = pk_a(ws[unsafe_offset=theta + e], pk_q(turn[unsafe_offset=1 + 2 * n + e], over))
        for i in range(n):
            point[unsafe_offset=1 + n + i] = ws[unsafe_offset=extra + i]


def dae_pull[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int, s_at: Int,
                                                                           mu_at: Int, y_bar: Int, s_bar: Int, theta: Int):
    """After `dae_evaluate`, with mu = ws[mu_at ..]: J^T mu into ws[y_bar ..], M^T mu into ws[s_bar ..], and (dF/dargs)^T mu TAKEN
    from ws[theta ..]: the implicit function rule subtracts it. One reverse sweep a program."""
    comptime if ASKS:
        _asked_pull[IMPLICIT](rebind[FPtr](prm), spec, n, rebind[FPtr](ws), r_at, s_at, mu_at, y_bar, s_bar, theta)
        return
    var count = Int(spec[unsafe_offset=IV_NARGS])
    var plan = _fun(prm, spec)
    var slots = um_header[W](plan, UH_SLOTS)
    var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
    var adj = scr.unsafe_offset(slots)
    var along = prm[unsafe_offset=IC_DIR]
    var o = um_header[W](plan, UH_OUT)
    for e in range(slots):
        adj[unsafe_offset=e] = oint[W](0)
    if o >= 0:
        for i in range(n):
            comptime if IMPLICIT:
                adj[unsafe_offset=o + i] = ws[unsafe_offset=mu_at + i]
            else:
                adj[unsafe_offset=o + i] = uneg(ws[unsafe_offset=mu_at + i])
        um_backward[W](plan, scr)
    for i in range(n):
        ws[unsafe_offset=y_bar + i] = adj[unsafe_offset=1 + i]
    comptime if IMPLICIT:
        for i in range(n):
            ws[unsafe_offset=s_bar + i] = om(along, adj[unsafe_offset=1 + n + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = os(ws[unsafe_offset=theta + e], adj[unsafe_offset=1 + 2 * n + e])
    else:
        for e in range(count):
            ws[unsafe_offset=theta + e] = os(ws[unsafe_offset=theta + e], adj[unsafe_offset=1 + n + e])
        var rows = _mass_rows[False, W](prm, spec, n, ws, r_at)
        for k in range(n):
            var acc = oint[W](0)
            for i in range(n):
                acc = ofma(rows[unsafe_offset=i * n + k], ws[unsafe_offset=mu_at + i], acc)
            ws[unsafe_offset=s_bar + k] = om(along, acc)
        if not dae_mass_moves(spec):
            return
        var own = _mass_plan(prm, spec)
        var own_slots = um_header[W](own, UH_SLOTS)
        var own_scr = _mass_scratch(prm, spec, n, ws, r_at)
        var own_adj = own_scr.unsafe_offset(own_slots)
        var own_out = um_header[W](own, UH_OUT)
        if own_out < 0:
            return
        for e in range(own_slots):
            own_adj[unsafe_offset=e] = oint[W](0)
        for i in range(n):
            var given = om(along, ws[unsafe_offset=mu_at + i])
            for k in range(n):
                own_adj[unsafe_offset=own_out + i * n + k] = om(given, ws[unsafe_offset=s_at + k])
        um_backward[W](own, own_scr)
        for i in range(n):
            ws[unsafe_offset=y_bar + i] = oa(ws[unsafe_offset=y_bar + i], own_adj[unsafe_offset=1 + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = os(ws[unsafe_offset=theta + e], own_adj[unsafe_offset=1 + n + e])


@always_inline
def dae_form_scratch(spec: IPtr) -> Int:
    """The words `dae_form_pull` takes at `extra`: the implicit form's tangents of the values and of the adjoints."""
    return Int(spec[unsafe_offset=IV_FUN_SLOTS]) if Int(spec[unsafe_offset=IV_JAC_FORM]) == DAE_NO_MASS else 0


def dae_form_pull[IMPLICIT: Bool, ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, n: Int, ws: WPtr[W], r_at: Int, u_at: Int,
                                                                                v_at: Int, sign: Scalar[W], extra: Int, y_bar: WPtr[W],
                                                                                yp_bar: WPtr[W], theta: Int):
    """After `dae_evaluate`: the gradient of sign (u^T M v), u = ws[u_at ..] and v = ws[v_at ..] held, added to y_bar (in y), to
    yp_bar (in the program's y') and to ws[theta ..] (in args). A mass matrix's program: one reverse sweep. The implicit form,
    whose M is dF/dy': the reverse sweep of u^T F differentiated along v in y', a second derivative of the program. Not for a
    mass matrix of numbers, which has none."""
    var count = Int(spec[unsafe_offset=IV_NARGS])
    var along = om(sign, prm[unsafe_offset=IC_DIR])
    comptime if ASKS:
        _asked_form_pull[IMPLICIT](rebind[FPtr](prm), spec, n, rebind[FPtr](ws), r_at, u_at, v_at, rebind[Float32](along), extra,
                                   rebind[FPtr](y_bar), rebind[FPtr](yp_bar), theta)
        return
    comptime if IMPLICIT:
        var plan = _fun(prm, spec)
        var slots = um_header[W](plan, UH_SLOTS)
        var o = um_header[W](plan, UH_OUT)
        if o < 0:  # (the program's answer is one of its constants)
            return
        var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
        var adj = scr.unsafe_offset(slots)
        var tan = ws.unsafe_offset(extra)
        var turn = tan.unsafe_offset(slots)
        for e in range(slots):
            adj[unsafe_offset=e] = oint[W](0)
            tan[unsafe_offset=e] = oint[W](0)
            turn[unsafe_offset=e] = oint[W](0)
        for i in range(n):
            adj[unsafe_offset=o + i] = om(along, ws[unsafe_offset=u_at + i])
            tan[unsafe_offset=1 + n + i] = ws[unsafe_offset=v_at + i]
        um_backward[W](plan, scr)
        um_tangent[W](plan, scr, tan)
        um_backward_tangent[W](plan, scr, tan, turn)
        for i in range(n):
            y_bar[unsafe_offset=i] = oa(y_bar[unsafe_offset=i], turn[unsafe_offset=1 + i])
            yp_bar[unsafe_offset=i] = oa(yp_bar[unsafe_offset=i], turn[unsafe_offset=1 + n + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = oa(ws[unsafe_offset=theta + e], turn[unsafe_offset=1 + 2 * n + e])
    else:
        var plan = _mass_plan(prm, spec)
        var slots = um_header[W](plan, UH_SLOTS)
        var o = um_header[W](plan, UH_OUT)
        if o < 0:
            return
        var scr = _mass_scratch(prm, spec, n, ws, r_at)
        var adj = scr.unsafe_offset(slots)
        for e in range(slots):
            adj[unsafe_offset=e] = oint[W](0)
        for i in range(n):
            var given = om(along, ws[unsafe_offset=u_at + i])
            for k in range(n):
                adj[unsafe_offset=o + i * n + k] = om(given, ws[unsafe_offset=v_at + k])
        um_backward[W](plan, scr)
        for i in range(n):
            y_bar[unsafe_offset=i] = oa(y_bar[unsafe_offset=i], adj[unsafe_offset=1 + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = oa(ws[unsafe_offset=theta + e], adj[unsafe_offset=1 + n + e])
