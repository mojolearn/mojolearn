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
pkpd/bodies.mojo and of the evaluator, one order on every column. One thread; the caller's words only; no state."""
from optimize.ivp_body import ivp_time
from optimize.stepper_field import stepper_args, stepper_load
from optimize.words import IC_DIR, IV_ARGS, IV_FUN, IV_FUN_SLOTS, IV_JAC, IV_JAC_FORM, IV_NARGS
from pkpd.bodies import FPtr, IPtr, pk_a, pk_finite, pk_fma, pk_m, pk_s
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


@always_inline
def dae_scratch_head(n: Int) -> Int:
    """The scratch's words before the programs' (IV_JAC_SLOTS)."""
    return n * n + DAE_NOTES


@always_inline
def _fun(prm: FPtr, spec: IPtr) -> FPtr:
    return prm.unsafe_offset(Int(spec[unsafe_offset=IV_FUN]))


@always_inline
def _mass_plan(prm: FPtr, spec: IPtr) -> FPtr:
    return prm.unsafe_offset(Int(spec[unsafe_offset=IV_JAC]))


@always_inline
def _mass_scratch(prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int) -> FPtr:
    return ws.unsafe_offset(r_at + dae_scratch_head(n) + 2 * um_header(_fun(prm, spec), UH_SLOTS))


@always_inline
def dae_mass_moves(spec: IPtr) -> Bool:
    """Whether the mass matrix is a program."""
    return Int(spec[unsafe_offset=IV_JAC_FORM]) == DAE_MASS_PROGRAM


def dae_load_args[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int):
    """args' numbers into the programs' inputs: once a state."""
    var args = prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS]))
    var count = Int(spec[unsafe_offset=IV_NARGS])
    comptime if IMPLICIT:
        stepper_args(ws.unsafe_offset(r_at + dae_scratch_head(n)), 2 * n, args, count)
    else:
        stepper_args(ws.unsafe_offset(r_at + dae_scratch_head(n)), n, args, count)
        if dae_mass_moves(spec):
            stepper_args(_mass_scratch(prm, spec, n, ws, r_at), n, args, count)


def dae_evaluate[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, t: Float32, y_at: Int, s_at: Int):
    """The programs run at (t, ws[y_at ..], ws[s_at ..]), their values left in their scratch for the functions below."""
    var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
    var time = ivp_time(prm, t)
    stepper_load(scr, n, time, ws.unsafe_offset(y_at))
    comptime if IMPLICIT:
        var along = prm[unsafe_offset=IC_DIR]
        for i in range(n):
            scr[unsafe_offset=1 + n + i] = pk_m(along, ws[unsafe_offset=s_at + i])
    um_forward(_fun(prm, spec), scr)
    comptime if not IMPLICIT:
        if dae_mass_moves(spec):
            var own = _mass_scratch(prm, spec, n, ws, r_at)
            stepper_load(own, n, time, ws.unsafe_offset(y_at))
            um_forward(_mass_plan(prm, spec), own)


@always_inline
def _mass_rows(prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int) -> FPtr:
    """The mass matrix, a row an equation: the call's numbers, or the program's answer after `dae_evaluate`."""
    var plan = _mass_plan(prm, spec)
    if not dae_mass_moves(spec):
        return plan
    return um_ref(plan, _mass_scratch(prm, spec, n, ws, r_at), um_header(plan, UH_OUT))


def dae_residual[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, s_at: Int, dst: Int) -> Bool:
    """F into ws[dst ..] after `dae_evaluate` at the same slopes; False where it is not finite."""
    var plan = _fun(prm, spec)
    var values = um_ref(plan, ws.unsafe_offset(r_at + dae_scratch_head(n)), um_header(plan, UH_OUT))
    var fin = True
    comptime if IMPLICIT:
        for i in range(n):
            ws[unsafe_offset=dst + i] = values[unsafe_offset=i]
            if not pk_finite(values[unsafe_offset=i]):
                fin = False
    else:
        var rows = _mass_rows(prm, spec, n, ws, r_at)
        var along = prm[unsafe_offset=IC_DIR]
        for i in range(n):
            var acc = Float32(0)
            for k in range(n):
                acc = pk_fma(rows[unsafe_offset=i * n + k], ws[unsafe_offset=s_at + k], acc)
            var v = pk_s(pk_m(along, acc), values[unsafe_offset=i])
            ws[unsafe_offset=dst + i] = v
            if not pk_finite(v):
                fin = False
    return fin


def dae_matrices[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, s_at: Int, j_at: Int):
    """J into ws[j_at ..] and M into ws[r_at ..], both column-major, after `dae_evaluate` at the same slopes. The derivative of
    the mass matrix along y is in J."""
    var plan = _fun(prm, spec)
    var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
    var tan = scr.unsafe_offset(um_header(plan, UH_SLOTS))
    var along = prm[unsafe_offset=IC_DIR]
    for k in range(n):  # the state's components: the unknowns 1 .. n (t is 0)
        um_jacobian_column(plan, scr, tan, 1 + k, ws.unsafe_offset(j_at + k * n))
    comptime if IMPLICIT:
        for k in range(n):  # the slopes: the unknowns n + 1 .. 2 n
            um_jacobian_column(plan, scr, tan, 1 + n + k, ws.unsafe_offset(r_at + k * n))
            for i in range(n):
                ws[unsafe_offset=r_at + k * n + i] = pk_m(along, ws[unsafe_offset=r_at + k * n + i])
    else:
        var rows = _mass_rows(prm, spec, n, ws, r_at)
        for k in range(n):
            for i in range(n):
                ws[unsafe_offset=j_at + k * n + i] = -ws[unsafe_offset=j_at + k * n + i]
                ws[unsafe_offset=r_at + k * n + i] = pk_m(along, rows[unsafe_offset=i * n + k])
        if not dae_mass_moves(spec):
            return
        # d(mass(t, y) y') / dy_k: one forward sweep of the mass matrix's program along y_k, times y'
        var own = _mass_plan(prm, spec)
        var own_scr = _mass_scratch(prm, spec, n, ws, r_at)
        var own_tan = own_scr.unsafe_offset(um_header(own, UH_SLOTS))
        var o = um_header(own, UH_OUT)
        if o < 0:  # (the program's answer is one of its constants)
            return
        var inputs = 1 + n + Int(spec[unsafe_offset=IV_NARGS])
        for k in range(n):
            for e in range(inputs):
                own_tan[unsafe_offset=e] = Float32(0)
            own_tan[unsafe_offset=1 + k] = Float32(1)
            um_tangent(own, own_scr, own_tan)
            for i in range(n):
                var acc = Float32(0)
                for e in range(n):
                    acc = pk_fma(own_tan[unsafe_offset=o + i * n + e], ws[unsafe_offset=s_at + e], acc)
                ws[unsafe_offset=j_at + k * n + i] = pk_fma(along, acc, ws[unsafe_offset=j_at + k * n + i])


def dae_pull[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, s_at: Int, mu_at: Int, y_bar: Int, s_bar: Int,
                             theta: Int):
    """After `dae_evaluate`, with mu = ws[mu_at ..]: J^T mu into ws[y_bar ..], M^T mu into ws[s_bar ..], and (dF/dargs)^T mu TAKEN
    from ws[theta ..]: the implicit function rule subtracts it. One reverse sweep a program."""
    var count = Int(spec[unsafe_offset=IV_NARGS])
    var plan = _fun(prm, spec)
    var slots = um_header(plan, UH_SLOTS)
    var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
    var adj = scr.unsafe_offset(slots)
    var along = prm[unsafe_offset=IC_DIR]
    var o = um_header(plan, UH_OUT)
    for e in range(slots):
        adj[unsafe_offset=e] = Float32(0)
    if o >= 0:
        for i in range(n):
            comptime if IMPLICIT:
                adj[unsafe_offset=o + i] = ws[unsafe_offset=mu_at + i]
            else:
                adj[unsafe_offset=o + i] = -ws[unsafe_offset=mu_at + i]
        um_backward(plan, scr)
    for i in range(n):
        ws[unsafe_offset=y_bar + i] = adj[unsafe_offset=1 + i]
    comptime if IMPLICIT:
        for i in range(n):
            ws[unsafe_offset=s_bar + i] = pk_m(along, adj[unsafe_offset=1 + n + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = pk_s(ws[unsafe_offset=theta + e], adj[unsafe_offset=1 + 2 * n + e])
    else:
        for e in range(count):
            ws[unsafe_offset=theta + e] = pk_s(ws[unsafe_offset=theta + e], adj[unsafe_offset=1 + n + e])
        var rows = _mass_rows(prm, spec, n, ws, r_at)
        for k in range(n):
            var acc = Float32(0)
            for i in range(n):
                acc = pk_fma(rows[unsafe_offset=i * n + k], ws[unsafe_offset=mu_at + i], acc)
            ws[unsafe_offset=s_bar + k] = pk_m(along, acc)
        if not dae_mass_moves(spec):
            return
        var own = _mass_plan(prm, spec)
        var own_slots = um_header(own, UH_SLOTS)
        var own_scr = _mass_scratch(prm, spec, n, ws, r_at)
        var own_adj = own_scr.unsafe_offset(own_slots)
        var own_out = um_header(own, UH_OUT)
        if own_out < 0:
            return
        for e in range(own_slots):
            own_adj[unsafe_offset=e] = Float32(0)
        for i in range(n):
            var given = pk_m(along, ws[unsafe_offset=mu_at + i])
            for k in range(n):
                own_adj[unsafe_offset=own_out + i * n + k] = pk_m(given, ws[unsafe_offset=s_at + k])
        um_backward(own, own_scr)
        for i in range(n):
            ws[unsafe_offset=y_bar + i] = pk_a(ws[unsafe_offset=y_bar + i], own_adj[unsafe_offset=1 + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = pk_s(ws[unsafe_offset=theta + e], own_adj[unsafe_offset=1 + n + e])


@always_inline
def dae_form_scratch(spec: IPtr) -> Int:
    """The words `dae_form_pull` takes at `extra`: the implicit form's tangents of the values and of the adjoints."""
    return Int(spec[unsafe_offset=IV_FUN_SLOTS]) if Int(spec[unsafe_offset=IV_JAC_FORM]) == DAE_NO_MASS else 0


def dae_form_pull[IMPLICIT: Bool](prm: FPtr, spec: IPtr, n: Int, ws: FPtr, r_at: Int, u_at: Int, v_at: Int, sign: Float32,
                                  extra: Int, y_bar: FPtr, yp_bar: FPtr, theta: Int):
    """After `dae_evaluate`: the gradient of sign (u^T M v), u = ws[u_at ..] and v = ws[v_at ..] held, added to y_bar (in y), to
    yp_bar (in the program's y') and to ws[theta ..] (in args). A mass matrix's program: one reverse sweep. The implicit form,
    whose M is dF/dy': the reverse sweep of u^T F differentiated along v in y', a second derivative of the program. Not for a
    mass matrix of numbers, which has none."""
    var count = Int(spec[unsafe_offset=IV_NARGS])
    var along = pk_m(sign, prm[unsafe_offset=IC_DIR])
    comptime if IMPLICIT:
        var plan = _fun(prm, spec)
        var slots = um_header(plan, UH_SLOTS)
        var o = um_header(plan, UH_OUT)
        if o < 0:  # (the program's answer is one of its constants)
            return
        var scr = ws.unsafe_offset(r_at + dae_scratch_head(n))
        var adj = scr.unsafe_offset(slots)
        var tan = ws.unsafe_offset(extra)
        var turn = tan.unsafe_offset(slots)
        for e in range(slots):
            adj[unsafe_offset=e] = Float32(0)
            tan[unsafe_offset=e] = Float32(0)
            turn[unsafe_offset=e] = Float32(0)
        for i in range(n):
            adj[unsafe_offset=o + i] = pk_m(along, ws[unsafe_offset=u_at + i])
            tan[unsafe_offset=1 + n + i] = ws[unsafe_offset=v_at + i]
        um_backward(plan, scr)
        um_tangent(plan, scr, tan)
        um_backward_tangent(plan, scr, tan, turn)
        for i in range(n):
            y_bar[unsafe_offset=i] = pk_a(y_bar[unsafe_offset=i], turn[unsafe_offset=1 + i])
            yp_bar[unsafe_offset=i] = pk_a(yp_bar[unsafe_offset=i], turn[unsafe_offset=1 + n + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = pk_a(ws[unsafe_offset=theta + e], turn[unsafe_offset=1 + 2 * n + e])
    else:
        var plan = _mass_plan(prm, spec)
        var slots = um_header(plan, UH_SLOTS)
        var o = um_header(plan, UH_OUT)
        if o < 0:
            return
        var scr = _mass_scratch(prm, spec, n, ws, r_at)
        var adj = scr.unsafe_offset(slots)
        for e in range(slots):
            adj[unsafe_offset=e] = Float32(0)
        for i in range(n):
            var given = pk_m(along, ws[unsafe_offset=u_at + i])
            for k in range(n):
                adj[unsafe_offset=o + i * n + k] = pk_m(given, ws[unsafe_offset=v_at + k])
        um_backward(plan, scr)
        for i in range(n):
            y_bar[unsafe_offset=i] = pk_a(y_bar[unsafe_offset=i], adj[unsafe_offset=1 + i])
        for e in range(count):
            ws[unsafe_offset=theta + e] = pk_a(ws[unsafe_offset=theta + e], adj[unsafe_offset=1 + n + e])
