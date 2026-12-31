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
(`orbit_ivs_floats`). Ints: W_LEN, then each body's pivots (`orbit_ivs_ints` a body, which the kernel writes). Scratch:
`orbit_ivs_scratch` a body. No allocation in a body, no state.

A FORCE'S CONSTANTS BODY BY BODY (lane w1227; astro/plan.mojo): the steps ask the field for the force at every evaluation, so
which words it reads is a compile-time choice: the call's float words (OrbitField[False]), or, in the operations
ASTRO_BODIES_SHIFT on, the body's own, written once behind its other scratch (OrbitField[True])."""
from core.rk_tableau import dop853_words, rk23_words
from optimize.lsoda_body import ivs_eval, ivs_layout, ivs_pivots, ivs_start, ivs_step, ivs_words
from optimize.lsoda_table import LsodaOptions, lsoda_words
from optimize.words import IVP_METHOD_LSODA
from pkpd.codes import PK_METHOD_BDF, PK_METHOD_DOP853, PK_METHOD_RADAU, PK_METHOD_RK23
from pkpd.ode_bodies import OdeField, PK_ODE_OK, ode_prepare
from astro.math import FPtr, IPtr, as_a, as_m, as_norm3, as_q, as_s
from astro.orbit import Forces, _rhs, _st, _write_nan, _write_state, forces_of, forces_of_body, forces_served
from astro.plan import (
    ASTRO_BODIES_SHIFT, ASTRO_CONSTANTS, ASTRO_OP_PROPAGATE_BDF, ASTRO_OP_PROPAGATE_DOP853, ASTRO_OP_PROPAGATE_RADAU,
    ASTRO_OP_PROPAGATE_RK23, ASTRO_OP_PROPAGATE_RK23_BODIES, F_ATOL, F_BC, F_FIRST, F_G, F_H0, F_HSCALE, F_J2, F_LEN, F_MAXSTEP,
    F_MU, F_OMEGA, F_REQ, F_RHO0, F_RTOL, F_T0, OW_MAXIT, OW_T, W_LEN,
)

comptime _N = 6              # a body's state: position, velocity
comptime _FIELD = 18         # the Jacobian's words: the shifted state and two derivatives
comptime _OWN = _FIELD + _N  # behind them and an output state: a body's own constants, F_MU .. F_G
comptime _ROOT_EPS = Float32(3.4526698300124393e-04)


@always_inline
def orbit_ivs_method(op: Int) -> Int:
    """The step bodies' code of an operation's method."""
    var plain = op - ASTRO_BODIES_SHIFT if orbit_ivs_bodies(op) else op
    if plain == ASTRO_OP_PROPAGATE_RK23:
        return PK_METHOD_RK23
    if plain == ASTRO_OP_PROPAGATE_DOP853:
        return PK_METHOD_DOP853
    if plain == ASTRO_OP_PROPAGATE_RADAU:
        return PK_METHOD_RADAU
    if plain == ASTRO_OP_PROPAGATE_BDF:
        return PK_METHOD_BDF
    return IVP_METHOD_LSODA


@always_inline
def orbit_ivs_bodies(op: Int) -> Bool:
    """Whether an operation's bodies have constants of their own (module note)."""
    return op >= ASTRO_OP_PROPAGATE_RK23_BODIES


@always_inline
def orbit_ivs_scratch(op: Int) -> Int:
    """Float32 words of one body: the method's, the Jacobian's, an output state, its own constants where it has any."""
    return ivs_words(orbit_ivs_method(op), _N) + _OWN + (ASTRO_CONSTANTS if orbit_ivs_bodies(op) else 0)


@always_inline
def orbit_ivs_ints(op: Int) -> Int:
    """Int32 words of one body, behind the call's."""
    return ivs_pivots(orbit_ivs_method(op), _N)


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
def _forces_keep(fc: Forces, ws: FPtr, at: Int):
    """A body's constants into its scratch, in the order of the float words. Once a body."""
    ws[unsafe_offset=at + F_MU] = fc.mu
    ws[unsafe_offset=at + F_J2] = fc.j2
    ws[unsafe_offset=at + F_REQ] = fc.req
    ws[unsafe_offset=at + F_BC] = fc.bc
    ws[unsafe_offset=at + F_RHO0] = fc.rho0
    ws[unsafe_offset=at + F_H0] = fc.h0
    ws[unsafe_offset=at + F_HSCALE] = fc.hs
    ws[unsafe_offset=at + F_OMEGA] = fc.omega
    ws[unsafe_offset=at + F_G] = fc.g


struct OrbitField[OWN: Bool](OdeField):
    """dy/dt = (v, a(r, v)) of the call's force model: prm the call's float words, spec its ints. OWN: the constants are the
    body's, at ws[r_at + _OWN ..] (module note)."""

    comptime TIMED = False
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = False

    @staticmethod
    @always_inline
    def _forces(prm: FPtr, spec: IPtr, ws: FPtr, r_at: Int) -> Forces:
        comptime if Self.OWN:
            return forces_of(spec, ws.unsafe_offset(r_at + _OWN))
        else:
            return forces_of(spec, prm)

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        _rhs(Self._forces(prm, spec, ws, r_at), ws, x_at, f_at)

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        var fc = Self._forces(prm, spec, ws, r_at)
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
    by body, read by the operations whose bodies have their own."""
    comptime M = orbit_ivs_method(OP)
    comptime Field = OrbitField[orbit_ivs_bodies(OP)]
    var t_count = Int(iw[unsafe_offset=OW_T])
    var most = Int(iw[unsafe_offset=OW_MAXIT])
    var t0 = fw[unsafe_offset=F_T0]
    var wb = i * orbit_ivs_scratch(OP)
    var r_at = wb + ivs_words(M, _N)
    var y_out = r_at + _FIELD
    var base = i * 3 * t_count
    var pb = F_LEN
    comptime if orbit_ivs_bodies(OP):
        var fc = forces_of_body(iw, fw, pc, i)
        if not forces_served(fc):
            _write_nan(ro, vo, base, 0, t_count)
            return
        _forces_keep(fc, ws, r_at + _OWN)
    var o = ivs_layout[M](_N, wb, W_LEN + i * orbit_ivs_ints(OP), fw[unsafe_offset=F_RTOL], fw[unsafe_offset=F_MAXSTEP],
                          fw[unsafe_offset=F_FIRST])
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
    ivs_start[Field, M](o, ws, fw, pb, iw, r_at, bound)
    var steps = 0
    while k < t_count:  # data-loop: the accepted steps of one body, at most max_steps
        if steps >= most:
            _write_nan(ro, vo, base, k, t_count)
            return
        if ivs_step[Field, M](o, ws, iw, fw, pb, iw, r_at, bound) != PK_ODE_OK:
            _write_nan(ro, vo, base, k, t_count)
            return
        steps += 1
        var ready = False  # the interpolant's own evaluations are done (once a step that needs them)
        while k < t_count and not (as_s(te[unsafe_offset=k], t0) > o.t):  # data-loop: the output times this step covers
            var tl = as_s(te[unsafe_offset=k], t0)
            if tl < o.t and not ready:
                ode_prepare[Field, M](o, ws, fw, pb, iw, r_at)
                ready = True
            ivs_eval[M](o, ws, fw, pb, tl, ws, y_out)
            _write_state(ws, y_out, ro, base + 3 * k, vo, base + 3 * k)
            k += 1
