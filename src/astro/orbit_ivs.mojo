# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The propagators 'RK23', 'DOP853', 'Radau', 'BDF' and 'LSODA': the step bodies scipy.integrate.solve_ivp runs here
(optimize/lsoda_body.mojo `ivs_*` over pkpd/ode_bodies.mojo; nothing of a method is written here) on the force models of
astro/orbit.mojo, one body of the ensemble a device thread or a host task's item.

TIME is kept as the time since t0, as those bodies keep it. THE JACOBIAN of the implicit methods (Radau, BDF, LSODA) is the
forward differences of the force model's own right-hand side, as solve_ivp's without `jac` is: one body for every force. A
step is sqrt(eps) of the length of the position, or of the velocity, the component belongs to (a component may be 0 where
its vector is not); the words are the same on every column.

A body that cannot go on, or passes max_steps accepted steps, has its remaining output rows NaN, as the other methods'.

THE WORDS. Floats: astro/plan.mojo's F_LEN, then the six components' rtol and atol, then the method's coefficients
(`orbit_ivs_floats`). Ints: W_LEN, then the force's rows, then each body's pivots, which the kernel writes
(`orbit_ivs_ints`). Scratch: `orbit_ivs_scratch` a body. No allocation in a body, no state.

THE FORCE'S ROW (audit w1227a): the steps ask the field for the force at every evaluation, and the field's own words are the
step bodies' `spec`: a row of _ROW int32 words, the force model and then the bits of its constants F_MU .. F_G. A call that
gives each constant as one number has one row, the host's (`orbit_ivs_row`), which every body reads. A call that gives one
body by body (astro/plan.mojo) has a row a body, which the body writes before its first step. Which row is one compare a
body; a step reads the same number of words either way and tests nothing, so the two are one kernel."""
from std.memory import bitcast

from core.rk_tableau import dop853_words, rk23_words
from optimize.lsoda_body import ivs_eval, ivs_layout, ivs_pivots, ivs_start, ivs_step, ivs_words
from optimize.lsoda_table import LsodaOptions, lsoda_words
from optimize.words import IVP_METHOD_LSODA
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_DOP853, PK_METHOD_RADAU, PK_METHOD_RK23
from pkpd.ode_bodies import OdeField, PK_ODE_OK, ode_prepare
from astro.math import FPtr, IPtr, as_a, as_m, as_norm3, as_q, as_s
from astro.orbit import Forces, _rhs, _st, _write_nan, _write_state, forces_of_body, forces_served
from astro.plan import (
    ASTRO_CONSTANTS, ASTRO_OP_PROPAGATE_BDF, ASTRO_OP_PROPAGATE_DOP853, ASTRO_OP_PROPAGATE_RADAU, ASTRO_OP_PROPAGATE_RK23,
    F_ATOL, F_BC, F_FIRST, F_G, F_H0, F_HSCALE, F_J2, F_LEN, F_MAXSTEP, F_MU, F_OMEGA, F_REQ, F_RHO0, F_RTOL, F_T0, OW_FORCE,
    OW_GIVEN, OW_MAXIT, OW_T, W_LEN, W_N,
)

comptime _N = 6       # a body's state: position, velocity
comptime _FIELD = 18  # the Jacobian's words: the shifted state and two derivatives
comptime _ROW = 1 + ASTRO_CONSTANTS  # THE FORCE'S ROW: the model, then constant F_ word k at 1 + k
comptime _ROOT_EPS = Float32(3.4526698300124393e-04)


@always_inline
def orbit_ivs_method(op: Int) -> Int:
    """The step bodies' code of an operation's method."""
    if op == ASTRO_OP_PROPAGATE_RK23:
        return PK_METHOD_RK23
    if op == ASTRO_OP_PROPAGATE_DOP853:
        return PK_METHOD_DOP853
    if op == ASTRO_OP_PROPAGATE_RADAU:
        return PK_METHOD_RADAU
    if op == ASTRO_OP_PROPAGATE_BDF:
        return PK_METHOD_BDF
    return IVP_METHOD_LSODA


@always_inline
def orbit_ivs_scratch(op: Int) -> Int:
    """Float32 words of one body: the method's, the Jacobian's, an output state."""
    return ivs_words(orbit_ivs_method(op), _N) + _FIELD + _N


def orbit_ivs_ints(op: Int, p: List[Int]) -> Int:
    """Int32 words of a call behind its W_LEN: the force's rows, one or one a body, then the bodies' pivots."""
    return (p[W_N] if p[OW_GIVEN] != 0 else 1) * _ROW + p[W_N] * ivs_pivots(orbit_ivs_method(op), _N)


def orbit_ivs_row(mut ints: List[Int32], f: List[Float64]):
    """The force's row of the call's own words, behind them in `ints`. Once a call."""
    ints[W_LEN] = ints[OW_FORCE]
    for k in range(ASTRO_CONSTANTS):  # small-loop(the constants)
        ints[W_LEN + 1 + k] = bitcast[DType.int32](Float32(f[F_MU + k]))


def orbit_ivs_floats(op: Int, mut f: List[Float64], last: Float64):
    """The call's float words for `op` behind its F_LEN ones (module note); `last`: the last output time."""
    for _ in range(_N):  # small-loop(the state's components)
        f.append(f[F_RTOL])
    for _ in range(_N):  # small-loop(the state's components)
        f.append(f[F_ATOL])
    var method = orbit_ivs_method(op)
    var table = List[Float32]()
    if method == PK_METHOD_RK23:
        table = rk23_words()
    elif method == PK_METHOD_DOP853:
        table = dop853_words()
    elif method == IVP_METHOD_LSODA:
        table = lsoda_words(LsodaOptions(), f[F_T0], last)
    for k in range(len(table)):  # small-loop(the method's coefficients)
        f.append(Float64(table[k]))


@always_inline
def _row_word(row: IPtr, k: Int) -> Float32:
    """Constant F_ word k of the force's row."""
    return bitcast[DType.float32](row[unsafe_offset=1 + k])


@always_inline
def _row_forces(row: IPtr) -> Forces:
    """`forces_of` from the force's row (module note)."""
    return Forces(Int(row[unsafe_offset=0]), _row_word(row, F_MU), _row_word(row, F_J2), _row_word(row, F_REQ),
                  _row_word(row, F_BC), _row_word(row, F_RHO0), _row_word(row, F_H0), _row_word(row, F_HSCALE),
                  _row_word(row, F_OMEGA), _row_word(row, F_G))


@always_inline
def _row_write(fc: Forces, row: IPtr):
    """A body's own force into its row. Once a body."""
    row[unsafe_offset=0] = Int32(fc.model)
    row[unsafe_offset=1 + F_MU] = bitcast[DType.int32](fc.mu)
    row[unsafe_offset=1 + F_J2] = bitcast[DType.int32](fc.j2)
    row[unsafe_offset=1 + F_REQ] = bitcast[DType.int32](fc.req)
    row[unsafe_offset=1 + F_BC] = bitcast[DType.int32](fc.bc)
    row[unsafe_offset=1 + F_RHO0] = bitcast[DType.int32](fc.rho0)
    row[unsafe_offset=1 + F_H0] = bitcast[DType.int32](fc.h0)
    row[unsafe_offset=1 + F_HSCALE] = bitcast[DType.int32](fc.hs)
    row[unsafe_offset=1 + F_OMEGA] = bitcast[DType.int32](fc.omega)
    row[unsafe_offset=1 + F_G] = bitcast[DType.int32](fc.g)


struct OrbitField(OdeField):
    """dy/dt = (v, a(r, v)) of the body's force: spec its row (module note); prm the call's float words, not read here."""

    comptime TIMED = False
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = False

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        _rhs(_row_forces(spec), ws, x_at, f_at)

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        var fc = _row_forces(spec)
        var here = r_at + _N
        var there = here + _N
        for i in range(_N):  # small-loop(the state's components)
            ws[unsafe_offset=r_at + i] = ws[unsafe_offset=x_at + i]
        _rhs(fc, ws, r_at, here)
        for k in range(_N):  # small-loop(the Jacobian's columns)
            var part = r_at + (k // 3) * 3
            var x = ws[unsafe_offset=x_at + k]
            var size = as_norm3(ws[unsafe_offset=x_at + (k // 3) * 3], ws[unsafe_offset=x_at + (k // 3) * 3 + 1],
                                ws[unsafe_offset=x_at + (k // 3) * 3 + 2])
            var moved = as_a(x, as_m(_ROOT_EPS, size) if size > Float32(0) else _ROOT_EPS)
            var step = as_s(moved, x)  # the step float32 took
            ws[unsafe_offset=part + k % 3] = moved
            _rhs(fc, ws, r_at, there)
            ws[unsafe_offset=part + k % 3] = x
            for i in range(_N):  # small-loop(one column)
                ws[unsafe_offset=j_at + k * _N + i] = as_q(as_s(ws[unsafe_offset=there + i], ws[unsafe_offset=here + i]), step)


@always_inline
def propagate_ivs_item[OP: Int](r0: FPtr, v0: FPtr, te: FPtr, ro: FPtr, vo: FPtr, ws: FPtr, pc: FPtr, iw: IPtr, fw: FPtr, i: Int):
    """One body from (r0, v0) at t0 to every output time te[0 .. T) (non-decreasing, >= t0) by OP's method, the times
    inside a step from its interpolant: astro/orbit.mojo `propagate_item` for the methods here. `pc`: the constants given body
    by body, read where there are any (one compare a body)."""
    comptime M = orbit_ivs_method(OP)
    var t_count = Int(iw[unsafe_offset=OW_T])
    var most = Int(iw[unsafe_offset=OW_MAXIT])
    var t0 = fw[unsafe_offset=F_T0]
    var wb = i * orbit_ivs_scratch(OP)
    var r_at = wb + ivs_words(M, _N)
    var y_out = r_at + _FIELD
    var base = i * 3 * t_count
    var pb = F_LEN
    var row = 0
    var rows = 1
    if iw[unsafe_offset=OW_GIVEN] != 0:
        var fc = forces_of_body(iw, fw, pc, i)
        if not forces_served(fc):
            _write_nan(ro, vo, base, 0, t_count)
            return
        row = i
        rows = Int(iw[unsafe_offset=W_N])
        _row_write(fc, iw.unsafe_offset(W_LEN + row * _ROW))
    var spec = iw.unsafe_offset(W_LEN + row * _ROW)
    var o = ivs_layout[M](_N, wb, W_LEN + rows * _ROW + i * ivs_pivots(M, _N), fw[unsafe_offset=F_RTOL],
                          fw[unsafe_offset=F_MAXSTEP], fw[unsafe_offset=F_FIRST])
    var rb = i * _st(iw, 0)
    var vb = i * _st(iw, 1)
    for c in range(3):  # small-loop(three words)
        ws[unsafe_offset=o.y + c] = r0[unsafe_offset=rb + c]
        ws[unsafe_offset=o.y + 3 + c] = v0[unsafe_offset=vb + c]
    var k = 0
    while k < t_count and not (te[unsafe_offset=k] > t0):  # data-loop: output times at the start time
        _write_state(ws, o.y, ro, base + 3 * k, vo, base + 3 * k)
        k += 1
    if k >= t_count:
        return
    var bound = as_s(te[unsafe_offset=t_count - 1], t0)
    ivs_start[OrbitField, M](o, ws, fw, pb, spec, r_at, bound)
    var steps = 0
    while k < t_count:  # data-loop: the accepted steps of one body, at most max_steps
        if steps >= most:
            _write_nan(ro, vo, base, k, t_count)
            return
        if ivs_step[OrbitField, M](o, ws, iw, fw, pb, spec, r_at, bound) != PK_ODE_OK:
            _write_nan(ro, vo, base, k, t_count)
            return
        steps += 1
        var ready = False  # the interpolant's own evaluations are done (once a step that needs them)
        while k < t_count and not (as_s(te[unsafe_offset=k], t0) > o.t):  # data-loop: the output times this step covers
            var tl = as_s(te[unsafe_offset=k], t0)
            if tl < o.t and not ready:
                ode_prepare[OrbitField, M](o, ws, fw, pb, spec, r_at)
                ready = True
            ivs_eval[M](o, ws, fw, pb, tl, ws, y_out)
            _write_state(ws, y_out, ro, base + 3 * k, vo, base + 3 * k)
            k += 1
