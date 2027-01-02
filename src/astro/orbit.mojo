# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Orbits and trajectories (lane nf-orbit, 2026-12-01): force models, the propagators of an ENSEMBLE of bodies (one
item per body: a device thread or a host task's body), Kepler elements to and from state vectors and the analytic
Kepler propagator.

REUSE. The Dormand-Prince 5(4) tableau and its dense-output matrix are the pharmacometrics family's
(core/rk_tableau.mojo `rk45_a`, `rk45_b`, `rk45_e`, `rk45_p`: SciPy's RK45 coefficients), and the step-size controller
below is that file's `_rk45_step` / `_select_initial_step` rule for rule (SciPy 1.16 `rk.py`, `common.py`: safety
0.9, factors 0.2 and 10, error exponent -1/5, the minimum step 10 spacing(t)). The pkpd integrator itself cannot be
called: its right-hand side is the compartment model's (`pk_rhs`), not a parameter. What differs here is only the
right-hand side and the time origin (absolute time: an orbit has no dose restarts).

THE PINNED DECISIONS (hazard rows, docs/families/astro.md):
- RK45 accept / reject: the scaled RMS error norm of the step (squares folded component 0..5) is compared `< 1`
  to accept, as SciPy; the next step size is a product through the pinned `pow`; so every body takes the same
  steps on every column. A body that needs a step below 10 spacing(t), meets a non-finite state or passes
  `max_steps` accepted steps has its remaining output rows NaN (SciPy returns status -1).
- Fixed-step methods (RK4, leapfrog, Yoshida 4): between two output times the interval is cut into
  ceil(interval / dt) equal steps (the quotient and the ceil on float32 words), so every output time is hit exactly.
- The symplectic methods require a force that depends on position only; drag is refused by the door, not here.
- Kepler: the eccentric anomaly by a FIXED count of Newton iterations (no convergence test), started at M for
  e < 0.8 and at pi otherwise (Vallado); only elliptic orbits (0 <= e < 1, a > 0): any other body's rows are NaN.
- state_to_kepler: circular when e < 1e-6, equatorial when |i| < 1e-6 (poliastro `rv2coe`'s four cases; its tol
  is 1e-8 in float64).
"""
from astro.math import (
    FPtr, IPtr, as_m, as_q, as_a, as_s, as_fma, as_sqrt, as_exp, as_pow, as_abs, as_max, as_min, as_finite, as_nan,
    as_sin, as_cos, as_atan2, as_acos, as_ceil_int, as_wrap_2pi, as_wrap_pi, as_norm3, as_dot3, as_diff2, AS_PI,
    AS_DEG, AS_RAD,
)
from pkpd.bodies import pk_ulp_next
from core.split_flow import SplitFlow, split_leapfrog, split_stage
from core.rk_tableau import rk45_a as _dp_a, rk45_b as _dp_b, rk45_e as _dp_e, rk45_p as _dp_p  # lane w883: their one home
from astro.plan import (
    W_N, W_STR, OW_DEG, OW_EACH, OW_GIVEN, OW_MAXIT, OW_T, OW_FORCE, F_PARAM, F_MU, F_J2, F_REQ, F_BC, F_RHO0, F_H0, F_HSCALE, F_OMEGA, F_G,
    F_DT, F_RTOL, F_ATOL, F_MAXSTEP, F_FIRST, F_T0, ASTRO_WS, ASTRO_FORCE_J2, ASTRO_FORCE_DRAG, ASTRO_FORCE_J2_DRAG,
    ASTRO_FORCE_BALLISTIC,
)

comptime _SAFETY = Float32(0.9)
comptime _MIN_FACTOR = Float32(0.2)
comptime _MAX_FACTOR = Float32(10.0)
comptime _MIN_STEP_FLOOR = Float32(1.1754943508222875e-37)
comptime _COE_TOL = Float32(1.0e-6)

# Yoshida (1990) fourth order: w1 = 1 / (2 - 2^(1/3)), w0 = -2^(1/3) / (2 - 2^(1/3)); drifts c, kicks d.
comptime _Y_C1 = Float32(0.6756035959798289)
comptime _Y_C2 = Float32(-0.17560359597982877)
comptime _Y_D1 = Float32(1.3512071919596578)
comptime _Y_D2 = Float32(-1.7024143839193153)

# The workspace of one body (ASTRO_WS words): the state, its derivative, the seven RK45 stages, the new and the
# old state, two scratch states.
comptime WS_Y = 0
comptime WS_F = 6
comptime WS_K = 12
comptime WS_YN = 54
comptime WS_YO = 60
comptime WS_T1 = 66
comptime WS_T2 = 72

comptime ASTRO_PROP_OK = 0
comptime ASTRO_PROP_TOO_SMALL = 1
comptime ASTRO_PROP_NONFINITE = 2


@always_inline
def _st(iw: IPtr, s: Int) -> Int:
    return Int(iw[unsafe_offset=W_STR + s])


@fieldwise_init
struct Forces(Copyable, Movable):
    """The force model's words, read once per body (float32)."""
    var model: Int
    var mu: Float32
    var j2: Float32
    var req: Float32
    var bc: Float32
    var rho0: Float32
    var h0: Float32
    var hs: Float32
    var omega: Float32
    var g: Float32


@always_inline
def forces_of(iw: IPtr, fw: FPtr) -> Forces:
    return Forces(Int(iw[unsafe_offset=OW_FORCE]), fw[unsafe_offset=F_MU], fw[unsafe_offset=F_J2], fw[unsafe_offset=F_REQ], fw[unsafe_offset=F_BC], fw[unsafe_offset=F_RHO0], fw[unsafe_offset=F_H0], fw[unsafe_offset=F_HSCALE],
                  fw[unsafe_offset=F_OMEGA], fw[unsafe_offset=F_G])


@always_inline
def _constant_of(iw: IPtr, fw: FPtr, pc: FPtr, k: Int, i: Int, mut at: Int) -> Float32:
    """Constant `k` (F_MU + k) of body `i`: its word in the constants' slot `pc`, whose next array starts at `at`, or the
    call's float word where it is one number for all (astro/plan.mojo A FORCE'S CONSTANTS BODY BY BODY)."""
    if (iw[unsafe_offset=OW_GIVEN] >> Int32(k)) & 1 == 0:
        return fw[unsafe_offset=k]
    var here = at
    if (iw[unsafe_offset=OW_EACH] >> Int32(k)) & 1 != 0:
        here += i
        at += Int(iw[unsafe_offset=W_N])
    else:
        at += 1
    return pc[unsafe_offset=here]


@always_inline
def forces_of_body(iw: IPtr, fw: FPtr, pc: FPtr, i: Int) -> Forces:
    """`forces_of` for body `i` of a call that gives a constant body by body. Once a body."""
    var at = 0
    var mu = _constant_of(iw, fw, pc, F_MU, i, at)
    var j2 = _constant_of(iw, fw, pc, F_J2, i, at)
    var req = _constant_of(iw, fw, pc, F_REQ, i, at)
    var bc = _constant_of(iw, fw, pc, F_BC, i, at)
    var rho0 = _constant_of(iw, fw, pc, F_RHO0, i, at)
    var h0 = _constant_of(iw, fw, pc, F_H0, i, at)
    var hs = _constant_of(iw, fw, pc, F_HSCALE, i, at)
    var omega = _constant_of(iw, fw, pc, F_OMEGA, i, at)
    var g = _constant_of(iw, fw, pc, F_G, i, at)
    return Forces(Int(iw[unsafe_offset=OW_FORCE]), mu, j2, req, bc, rho0, h0, hs, omega, g)


@always_inline
def forces_served(fc: Forces) -> Bool:
    """What the entry refuses of a constant given as one number (mu, r_eq and the scale height above 0, the ballistic coefficient
    not below), asked of a body's own, and that each is finite. A body that fails has rows of NaN and takes no step."""
    var fine = as_finite(fc.bc) and as_finite(fc.rho0) and as_finite(fc.h0) and as_finite(fc.hs)
    fine = fine and fc.bc >= Float32(0) and fc.hs > Float32(0)
    if fc.model == ASTRO_FORCE_BALLISTIC:
        return fine and as_finite(fc.g)
    fine = fine and fc.mu > Float32(0) and fc.req > Float32(0)
    return fine and as_finite(fc.mu) and as_finite(fc.j2) and as_finite(fc.req) and as_finite(fc.omega)


@always_inline
def mu_of_body(iw: IPtr, fw: FPtr, pc: FPtr, i: Int) -> Float32:
    """The gravitational parameter of orbit `i` of a Kepler operation: the call's, or its own (NaN where it is not finite and
    above 0). One compare an orbit."""
    if iw[unsafe_offset=OW_GIVEN] == 0:
        return fw[unsafe_offset=F_PARAM]
    var at = i if iw[unsafe_offset=OW_EACH] != 0 else 0
    var mu = pc[unsafe_offset=at]
    return mu if mu > Float32(0) and as_finite(mu) else as_nan()


@always_inline
def _drag(fc: Forces, height: Float32, vx: Float32, vy: Float32, vz: Float32, mut ax: Float32, mut ay: Float32,
          mut az: Float32):
    """a += -1/2 rho(h) B |v| v, rho(h) = rho0 exp(-(h - h0) / H), for the velocity v relative to the air."""
    var rho = as_m(fc.rho0, as_exp(-as_q(as_s(height, fc.h0), fc.hs)))
    var kd = as_m(as_m(Float32(-0.5), as_m(rho, fc.bc)), as_norm3(vx, vy, vz))
    ax = as_fma(kd, vx, ax)
    ay = as_fma(kd, vy, ay)
    az = as_fma(kd, vz, az)


@always_inline
def accel(fc: Forces, x: Float32, y: Float32, z: Float32, vx: Float32, vy: Float32, vz: Float32, mut ax: Float32,
          mut ay: Float32, mut az: Float32):
    """The acceleration of the force model at (r, v)."""
    if fc.model == ASTRO_FORCE_BALLISTIC:
        ax = Float32(0)
        ay = Float32(0)
        az = -fc.g
        if fc.bc != Float32(0):
            _drag(fc, z, vx, vy, vz, ax, ay, az)
        return
    var r2 = as_fma(z, z, as_fma(y, y, as_m(x, x)))
    var r = as_sqrt(r2)
    var k3 = as_q(fc.mu, as_m(r2, r))  # mu / r^3
    ax = as_m(-k3, x)
    ay = as_m(-k3, y)
    az = as_m(-k3, z)
    if fc.model == ASTRO_FORCE_J2 or fc.model == ASTRO_FORCE_J2_DRAG:
        # (3/2) J2 mu R^2 / r^5 (x (5 z^2/r^2 - 1), y (5 z^2/r^2 - 1), z (5 z^2/r^2 - 3)), as (mu / r^3) (R / r)^2
        var q = as_q(fc.req, r)
        var c = as_m(as_m(as_m(Float32(1.5), fc.j2), k3), as_m(q, q))
        var f5 = as_m(Float32(5.0), as_q(as_m(z, z), r2))
        ax = as_fma(as_m(c, x), as_s(f5, Float32(1.0)), ax)
        ay = as_fma(as_m(c, y), as_s(f5, Float32(1.0)), ay)
        az = as_fma(as_m(c, z), as_s(f5, Float32(3.0)), az)
    if fc.model == ASTRO_FORCE_DRAG or fc.model == ASTRO_FORCE_J2_DRAG:
        # the atmosphere turns with the Earth about z: v_rel = v - omega x r
        _drag(fc, as_s(r, fc.req), as_fma(fc.omega, y, vx), as_fma(-fc.omega, x, vy), vz, ax, ay, az)


@always_inline
def _rhs(fc: Forces, ws: FPtr, y_at: Int, f_at: Int):
    """ws[f_at .. +6] = (v, a(r, v)) of the state ws[y_at .. +6]."""
    var ax = Float32(0)
    var ay = Float32(0)
    var az = Float32(0)
    accel(fc, ws[unsafe_offset=y_at], ws[unsafe_offset=y_at + 1], ws[unsafe_offset=y_at + 2], ws[unsafe_offset=y_at + 3], ws[unsafe_offset=y_at + 4], ws[unsafe_offset=y_at + 5], ax, ay, az)
    ws[unsafe_offset=f_at] = ws[unsafe_offset=y_at + 3]
    ws[unsafe_offset=f_at + 1] = ws[unsafe_offset=y_at + 4]
    ws[unsafe_offset=f_at + 2] = ws[unsafe_offset=y_at + 5]
    ws[unsafe_offset=f_at + 3] = ax
    ws[unsafe_offset=f_at + 4] = ay
    ws[unsafe_offset=f_at + 5] = az


# ---------------------------------------------------------------------------------------------------- fixed steps


@always_inline
def rk4_step(fc: Forces, ws: FPtr, wb: Int, h: Float32):
    """Classical RK4: y += h/6 (k1 + 2 k2 + 2 k3 + k4), the bracket folded k1, k2, k3, k4."""
    var y = wb + WS_Y
    var t1 = wb + WS_T1
    var k = wb + WS_K
    var h2 = as_m(Float32(0.5), h)
    _rhs(fc, ws, y, k)
    for c in range(6):  # small-loop(the six state words)
        ws[unsafe_offset=t1 + c] = as_fma(h2, ws[unsafe_offset=k + c], ws[unsafe_offset=y + c])
    _rhs(fc, ws, t1, k + 6)
    for c in range(6):  # small-loop(the six state words)
        ws[unsafe_offset=t1 + c] = as_fma(h2, ws[unsafe_offset=k + 6 + c], ws[unsafe_offset=y + c])
    _rhs(fc, ws, t1, k + 12)
    for c in range(6):  # small-loop(the six state words)
        ws[unsafe_offset=t1 + c] = as_fma(h, ws[unsafe_offset=k + 12 + c], ws[unsafe_offset=y + c])
    _rhs(fc, ws, t1, k + 18)
    var h6 = as_q(h, Float32(6.0))
    for c in range(6):  # small-loop(the six state words)
        var s = as_fma(Float32(2.0), ws[unsafe_offset=k + 6 + c], ws[unsafe_offset=k + c])
        s = as_fma(Float32(2.0), ws[unsafe_offset=k + 12 + c], s)
        s = as_a(s, ws[unsafe_offset=k + 18 + c])
        ws[unsafe_offset=y + c] = as_fma(h6, s, ws[unsafe_offset=y + c])


struct _OrbitFlow(SplitFlow):
    """A body's two flows (core/split_flow.mojo): the kick by the acceleration held in ws[F], the drift by the velocity. Made once a body.
    (A struct's field can not hold an any-origin pointer: AGENTS.md part 6.)"""

    comptime W = DType.float32

    var fc: Forces
    var ws: MutPointer[Float32, MutUntrackedOrigin]
    var y: Int
    var f: Int

    @always_inline
    def __init__(out self, fc: Forces, ws: FPtr, wb: Int):
        self.fc = fc.copy()
        self.ws = ws.unsafe_origin_cast[MutUntrackedOrigin]()
        self.y = wb + WS_Y
        self.f = wb + WS_F

    @always_inline
    def kick(mut self, h: Float32):
        for c in range(3):  # small-loop(three velocity words)
            self.ws[unsafe_offset=self.y + 3 + c] = as_fma(h, self.ws[unsafe_offset=self.f + 3 + c], self.ws[unsafe_offset=self.y + 3 + c])

    @always_inline
    def drift(mut self, h: Float32):
        for c in range(3):  # small-loop(three position words)
            self.ws[unsafe_offset=self.y + c] = as_fma(h, self.ws[unsafe_offset=self.y + 3 + c], self.ws[unsafe_offset=self.y + c])

    @always_inline
    def force(mut self):
        _rhs(self.fc, self.ws.unsafe_origin_cast[MutAnyOrigin](), self.y, self.f)


@always_inline
def yoshida4_step(mut flow: _OrbitFlow, h: Float32):
    """Yoshida's fourth-order composition: drift c1, kick d1, drift c2, kick d2, drift c2, kick d1, drift c1. (It begins with a drift,
    mechanics' composed leapfrog with a kick: the same order, another method.)"""
    split_stage(flow, as_m(_Y_C1, h), as_m(_Y_D1, h))
    split_stage(flow, as_m(_Y_C2, h), as_m(_Y_D2, h))
    split_stage(flow, as_m(_Y_C2, h), as_m(_Y_D1, h))
    flow.drift(as_m(_Y_C1, h))


# ---------------------------------------------------------------------------------------------------- RK45


@fieldwise_init
struct Rk45(Copyable, Movable):
    var t: Float32
    var t_old: Float32
    var h_abs: Float32
    var h_prev: Float32
    var rtol: Float32
    var atol: Float32
    var max_step: Float32


@always_inline
def _scale(o: Rk45, a: Float32, b: Float32) -> Float32:
    """atol + rtol max(|a|, |b|) (SciPy's error scale)."""
    return as_fma(as_max(as_abs(a), as_abs(b)), o.rtol, o.atol)


@always_inline
def rk45_initial_step(o: Rk45, fc: Forces, ws: FPtr, wb: Int, t_bound: Float32) -> Float32:
    """SciPy `select_initial_step` (order 4) for y = ws[Y], f0 = ws[F] (pkpd/ode_bodies.mojo
    `_select_initial_step`'s steps)."""
    var y = wb + WS_Y
    var f = wb + WS_F
    var t1 = wb + WS_T1
    var t2 = wb + WS_T2
    var interval = as_s(t_bound, o.t)
    if not (interval > Float32(0)):
        return Float32(0)
    var s0 = Float32(0)
    var s1 = Float32(0)
    for c in range(6):  # small-loop(the six state words, folded ascending)
        var sc = as_fma(as_abs(ws[unsafe_offset=y + c]), o.rtol, o.atol)
        var a = as_q(ws[unsafe_offset=y + c], sc)
        var b = as_q(ws[unsafe_offset=f + c], sc)
        s0 = as_fma(a, a, s0)
        s1 = as_fma(b, b, s1)
    var d0 = as_sqrt(as_q(s0, Float32(6.0)))
    var d1 = as_sqrt(as_q(s1, Float32(6.0)))
    var h0: Float32
    if d0 < Float32(1e-5) or d1 < Float32(1e-5):
        h0 = Float32(1e-6)
    else:
        h0 = as_m(Float32(0.01), as_q(d0, d1))
    h0 = as_min(h0, interval)
    for c in range(6):  # small-loop(the six state words)
        ws[unsafe_offset=t1 + c] = as_fma(h0, ws[unsafe_offset=f + c], ws[unsafe_offset=y + c])
    _rhs(fc, ws, t1, t2)
    var s2 = Float32(0)
    for c in range(6):  # small-loop(the six state words, folded ascending)
        var sc = as_fma(as_abs(ws[unsafe_offset=y + c]), o.rtol, o.atol)
        var d = as_q(as_s(ws[unsafe_offset=t2 + c], ws[unsafe_offset=f + c]), sc)
        s2 = as_fma(d, d, s2)
    var d2 = as_q(as_sqrt(as_q(s2, Float32(6.0))), h0)
    var h1: Float32
    if d1 <= Float32(1e-15) and d2 <= Float32(1e-15):
        h1 = as_max(Float32(1e-6), as_m(h0, Float32(1e-3)))
    else:
        h1 = as_pow(as_q(Float32(0.01), as_max(d1, d2)), Float32(0.2))
    return as_min(as_min(as_min(as_m(Float32(100.0), h0), h1), interval), o.max_step)


@always_inline
def rk45_step(mut o: Rk45, fc: Forces, ws: FPtr, wb: Int, t_bound: Float32) -> Int:
    """One accepted SciPy RK45 step that never passes t_bound (the rejected trials inside)."""
    var y = wb + WS_Y
    var f = wb + WS_F
    var k = wb + WS_K
    var yn = wb + WS_YN
    var yo = wb + WS_YO
    var t1 = wb + WS_T1
    var t = o.t
    var min_step = as_max(as_m(Float32(10.0), pk_ulp_next(t)), _MIN_STEP_FLOOR)
    var h_abs = o.h_abs
    if h_abs > o.max_step:
        h_abs = o.max_step
    elif h_abs < min_step:
        h_abs = min_step
    var rejected = False
    while True:  # data-loop: the rejected trials of one step (each shrinks h by a factor 0.2..0.9)
        if h_abs < min_step:
            return ASTRO_PROP_TOO_SMALL
        var t_new = as_a(t, h_abs)
        if t_new > t_bound:
            t_new = t_bound
        var h = as_s(t_new, t)
        h_abs = h
        for c in range(6):  # small-loop(the six state words)
            ws[unsafe_offset=k + c] = ws[unsafe_offset=f + c]
        for s in range(1, 6):  # small-loop(the five inner stages)
            for c in range(6):  # small-loop(the six state words)
                var acc = Float32(0)
                for j in range(s):  # small-loop(the stage's earlier stages, ascending)
                    acc = as_fma(_dp_a(s, j), ws[unsafe_offset=k + j * 6 + c], acc)
                ws[unsafe_offset=t1 + c] = as_fma(h, acc, ws[unsafe_offset=y + c])
            _rhs(fc, ws, t1, k + s * 6)
        for c in range(6):  # small-loop(the six state words)
            var acc = Float32(0)
            for j in range(6):  # small-loop(the six weights, ascending)
                acc = as_fma(_dp_b(j), ws[unsafe_offset=k + j * 6 + c], acc)
            ws[unsafe_offset=yn + c] = as_fma(h, acc, ws[unsafe_offset=y + c])
        _rhs(fc, ws, yn, k + 36)
        var s2 = Float32(0)
        var finite = True
        for c in range(6):  # small-loop(the six state words, the norm folded ascending)
            var e = Float32(0)
            for j in range(7):  # small-loop(the seven error weights, ascending)
                e = as_fma(_dp_e(j), ws[unsafe_offset=k + j * 6 + c], e)
            e = as_m(e, h)
            var w = as_q(e, _scale(o, ws[unsafe_offset=y + c], ws[unsafe_offset=yn + c]))
            s2 = as_fma(w, w, s2)
            if not as_finite(ws[unsafe_offset=yn + c]):
                finite = False
        if not finite:
            return ASTRO_PROP_NONFINITE
        var err = as_sqrt(as_q(s2, Float32(6.0)))
        # RULE: accept when err < 1 (strict, SciPy)
        if err < Float32(1.0):
            var factor: Float32
            if err == Float32(0):
                factor = _MAX_FACTOR
            else:
                factor = as_min(_MAX_FACTOR, as_m(_SAFETY, as_pow(err, Float32(-0.2))))
            if rejected:
                factor = as_min(Float32(1.0), factor)
            o.h_prev = h
            for c in range(6):  # small-loop(the six state words)
                ws[unsafe_offset=yo + c] = ws[unsafe_offset=y + c]
                ws[unsafe_offset=y + c] = ws[unsafe_offset=yn + c]
                ws[unsafe_offset=f + c] = ws[unsafe_offset=k + 36 + c]
            o.t_old = t
            o.t = t_new
            o.h_abs = as_m(h_abs, factor)
            return ASTRO_PROP_OK
        h_abs = as_m(h_abs, as_max(_MIN_FACTOR, as_m(_SAFETY, as_pow(err, Float32(-0.2)))))
        rejected = True
    return ASTRO_PROP_TOO_SMALL  # not reached: the loop returns


@always_inline
def rk45_dense(o: Rk45, ws: FPtr, wb: Int, tt: Float32, dst: FPtr, db: Int, vdst: FPtr, vb: Int):
    """y(tt) for tt in [t_old, t] (SciPy RkDenseOutput), position words to dst[db..], velocity to vdst[vb..]."""
    var k = wb + WS_K
    var yo = wb + WS_YO
    var h = o.h_prev
    var x = as_q(as_s(tt, o.t_old), h)
    var p1 = x
    var p2 = as_m(p1, x)
    var p3 = as_m(p2, x)
    var p4 = as_m(p3, x)
    for c in range(6):  # small-loop(the six state words)
        var acc = Float32(0)
        for s in range(7):  # small-loop(the seven stages, ascending)
            var w = as_m(_dp_p(s, 0), p1)
            w = as_fma(_dp_p(s, 1), p2, w)
            w = as_fma(_dp_p(s, 2), p3, w)
            w = as_fma(_dp_p(s, 3), p4, w)
            acc = as_fma(ws[unsafe_offset=k + s * 6 + c], w, acc)
        var v = as_fma(h, acc, ws[unsafe_offset=yo + c])
        if c < 3:
            dst[unsafe_offset=db + c] = v
        else:
            vdst[unsafe_offset=vb + c - 3] = v


# ---------------------------------------------------------------------------------------------------- the propagators


@always_inline
def _write_state(ws: FPtr, y: Int, ro: FPtr, rb: Int, vo: FPtr, vb: Int):
    for c in range(3):  # small-loop(three words)
        ro[unsafe_offset=rb + c] = ws[unsafe_offset=y + c]
        vo[unsafe_offset=vb + c] = ws[unsafe_offset=y + 3 + c]


@always_inline
def _write_nan(ro: FPtr, vo: FPtr, base: Int, k0: Int, t_count: Int):
    for k in range(k0, t_count):  # data-loop: the body's remaining output rows (NaN: the body stopped)
        for c in range(3):  # small-loop(three words)
            ro[unsafe_offset=base + 3 * k + c] = as_nan()
            vo[unsafe_offset=base + 3 * k + c] = as_nan()


@always_inline
def propagate_item[METHOD: Int](r0: FPtr, v0: FPtr, te: FPtr, ro: FPtr, vo: FPtr, ws: FPtr, pc: FPtr, iw: IPtr, fw: FPtr,
                                i: Int):
    """One body of the ensemble from (r0, v0) at t0 to every output time te[0..T) (non-decreasing, >= t0: the run
    checked). METHOD 0 RK4, 1 RK45, 2 leapfrog, 3 Yoshida 4. `pc`: the constants given body by body, read where there are
    any (one compare a body)."""
    var fc = forces_of(iw, fw)
    var t_count = Int(iw[unsafe_offset=OW_T])
    var max_steps = Int(iw[unsafe_offset=OW_MAXIT])
    var wb = i * ASTRO_WS
    var y = wb + WS_Y
    var base = i * 3 * t_count
    if iw[unsafe_offset=OW_GIVEN] != 0:
        fc = forces_of_body(iw, fw, pc, i)
        if not forces_served(fc):
            _write_nan(ro, vo, base, 0, t_count)
            return
    var rb = i * _st(iw, 0)
    var vbb = i * _st(iw, 1)
    for c in range(3):  # small-loop(three words)
        ws[unsafe_offset=y + c] = r0[unsafe_offset=rb + c]
        ws[unsafe_offset=y + 3 + c] = v0[unsafe_offset=vbb + c]
    var t = fw[unsafe_offset=F_T0]
    _rhs(fc, ws, y, wb + WS_F)
    var k = 0
    comptime if METHOD == 1:
        var o = Rk45(t, t, Float32(0), Float32(0), fw[unsafe_offset=F_RTOL], fw[unsafe_offset=F_ATOL], fw[unsafe_offset=F_MAXSTEP])
        while k < t_count and not (te[unsafe_offset=k] > t):  # data-loop: output times at the start time
            _write_state(ws, y, ro, base + 3 * k, vo, base + 3 * k)
            k += 1
        if k >= t_count:
            return
        var t_bound = te[unsafe_offset=t_count - 1]
        var first = fw[unsafe_offset=F_FIRST]
        if first > Float32(0):
            o.h_abs = as_min(first, as_s(t_bound, t))
        else:
            o.h_abs = rk45_initial_step(o, fc, ws, wb, t_bound)
        var steps = 0
        while k < t_count:  # data-loop: the accepted steps of one body
            if steps >= max_steps:
                _write_nan(ro, vo, base, k, t_count)
                return
            var status = rk45_step(o, fc, ws, wb, t_bound)
            steps += 1
            if status != ASTRO_PROP_OK:
                _write_nan(ro, vo, base, k, t_count)
                return
            # RULE: every output time tt <= t (the new step's end) is read from this step's dense output
            while k < t_count and not (te[unsafe_offset=k] > o.t):  # data-loop: the output times this step covers
                rk45_dense(o, ws, wb, te[unsafe_offset=k], ro, base + 3 * k, vo, base + 3 * k)
                k += 1
        return
    else:
        var dt = fw[unsafe_offset=F_DT]
        var total = 0
        var flow = _OrbitFlow(fc, ws, wb)  # (read by the two split methods)
        while k < t_count:  # data-loop: the output times of one body, in order
            var target = te[unsafe_offset=k]
            var span = as_s(target, t)
            if span > Float32(0):
                var nsteps = as_ceil_int(as_q(span, dt))
                if nsteps < 1:
                    nsteps = 1
                total += nsteps
                if total > max_steps:
                    _write_nan(ro, vo, base, k, t_count)
                    return
                var h = as_q(span, Float32(nsteps))
                for _ in range(nsteps):  # data-loop: the fixed steps of one interval
                    comptime if METHOD == 0:
                        rk4_step(fc, ws, wb, h)
                    elif METHOD == 2:
                        # (ws[F] holds a(r) before and after: the last kick's force is the next step's first, one evaluation a step)
                        split_leapfrog(flow, as_m(Float32(0.5), h), h)
                    else:
                        yoshida4_step(flow, h)
                t = target
            var ok = True
            for c in range(6):  # small-loop(the six state words)
                if not as_finite(ws[unsafe_offset=y + c]):
                    ok = False
            if not ok:
                _write_nan(ro, vo, base, k, t_count)
                return
            _write_state(ws, y, ro, base + 3 * k, vo, base + 3 * k)
            k += 1


# ---------------------------------------------------------------------------------------------------- Kepler


@always_inline
def coe_to_rv(a: Float32, e: Float32, inc: Float32, raan: Float32, argp: Float32, nu: Float32, mu: Float32,
              mut rx: Float32, mut ry: Float32, mut rz: Float32, mut vx: Float32, mut vy: Float32, mut vz: Float32):
    """Classical elements (radians) to the state: the perifocal state rotated by R3(-raan) R1(-inc) R3(-argp)."""
    var p = as_m(a, as_fma(-e, e, Float32(1.0)))
    var cn = as_cos(as_wrap_pi(nu))
    var sn = as_sin(as_wrap_pi(nu))
    var rp = as_q(p, as_fma(e, cn, Float32(1.0)))
    var xp = as_m(rp, cn)
    var yp = as_m(rp, sn)
    var sq = as_sqrt(as_q(mu, p))
    var vxp = as_m(-sq, sn)
    var vyp = as_m(sq, as_a(e, cn))
    var co = as_cos(as_wrap_pi(raan))
    var so = as_sin(as_wrap_pi(raan))
    var cw = as_cos(as_wrap_pi(argp))
    var sw = as_sin(as_wrap_pi(argp))
    var ci = as_cos(as_wrap_pi(inc))
    var si = as_sin(as_wrap_pi(inc))
    # the perifocal P and Q axes in the inertial frame
    var px = as_diff2(co, cw, as_m(so, sw), ci)
    var py = as_fma(as_m(co, sw), ci, as_m(so, cw))
    var pz = as_m(sw, si)
    var qx = as_fma(-as_m(so, cw), ci, -as_m(co, sw))
    var qy = as_diff2(as_m(co, cw), ci, so, sw)
    var qz = as_m(cw, si)
    rx = as_fma(yp, qx, as_m(xp, px))
    ry = as_fma(yp, qy, as_m(xp, py))
    rz = as_fma(yp, qz, as_m(xp, pz))
    vx = as_fma(vyp, qx, as_m(vxp, px))
    vy = as_fma(vyp, qy, as_m(vxp, py))
    vz = as_fma(vyp, qz, as_m(vxp, pz))


@always_inline
def rv_to_coe(rx: Float32, ry: Float32, rz: Float32, vx: Float32, vy: Float32, vz: Float32, mu: Float32,
              mut a: Float32, mut ecc: Float32, mut inc: Float32, mut raan: Float32, mut argp: Float32,
              mut nu: Float32):
    """poliastro `rv2coe` (its four cases), with a = p / (1 - e^2) in place of p; angles in radians, raan and argp
    in [0, 2 pi), nu in [-pi, pi)."""
    var hx = as_diff2(ry, vz, rz, vy)
    var hy = as_diff2(rz, vx, rx, vz)
    var hz = as_diff2(rx, vy, ry, vx)
    var nx = -hy
    var ny = hx
    var rn = as_norm3(rx, ry, rz)
    var v2 = as_dot3(vx, vy, vz, vx, vy, vz)
    var rv = as_dot3(rx, ry, rz, vx, vy, vz)
    var c1 = as_s(v2, as_q(mu, rn))
    var ex = as_q(as_diff2(c1, rx, rv, vx), mu)
    var ey = as_q(as_diff2(c1, ry, rv, vy), mu)
    var ez = as_q(as_diff2(c1, rz, rv, vz), mu)
    ecc = as_norm3(ex, ey, ez)
    var hn = as_norm3(hx, hy, hz)
    var p = as_q(as_dot3(hx, hy, hz, hx, hy, hz), mu)
    inc = as_acos(as_q(hz, hn))
    var circular = ecc < _COE_TOL
    var equatorial = as_abs(inc) < _COE_TOL
    # h x n and e x r, for the in-plane angles
    var hnx = as_diff2(hy, Float32(0), hz, ny)
    var hny = as_diff2(hz, nx, hx, Float32(0))
    var hnz = as_diff2(hx, ny, hy, nx)
    var erx = as_diff2(ey, rz, ez, ry)
    var ery = as_diff2(ez, rx, ex, rz)
    var erz = as_diff2(ex, ry, ey, rx)
    if equatorial and not circular:
        raan = Float32(0)
        argp = as_wrap_2pi(as_atan2(ey, ex))
        nu = as_atan2(as_q(as_dot3(hx, hy, hz, erx, ery, erz), hn), as_dot3(rx, ry, rz, ex, ey, ez))
    elif not equatorial and circular:
        raan = as_wrap_2pi(as_atan2(ny, nx))
        argp = Float32(0)
        nu = as_atan2(as_q(as_dot3(rx, ry, rz, hnx, hny, hnz), hn), as_dot3(rx, ry, rz, nx, ny, Float32(0)))
    elif equatorial and circular:
        raan = Float32(0)
        argp = Float32(0)
        nu = as_wrap_2pi(as_atan2(ry, rx))
    else:
        raan = as_wrap_2pi(as_atan2(ny, nx))
        nu = as_atan2(as_q(as_dot3(hx, hy, hz, erx, ery, erz), hn), as_dot3(rx, ry, rz, ex, ey, ez))
        var px = as_dot3(rx, ry, rz, nx, ny, Float32(0))
        var py = as_q(as_dot3(rx, ry, rz, hnx, hny, hnz), hn)
        argp = as_wrap_2pi(as_s(as_atan2(py, px), nu))
    nu = as_wrap_pi(nu)
    a = as_q(p, as_fma(-ecc, ecc, Float32(1.0)))


@always_inline
def kepler_solve(m: Float32, e: Float32, iters: Int) -> Float32:
    """E with E - e sin E = M by `iters` Newton steps from M (e < 0.8) or pi (Vallado)."""
    var ea = m if e < Float32(0.8) else AS_PI
    for _ in range(iters):  # small-loop(a fixed count of Newton steps, no convergence test)
        var fval = as_s(as_fma(-e, as_sin(ea), ea), m)
        var fp = as_fma(-e, as_cos(ea), Float32(1.0))
        ea = as_s(ea, as_q(fval, fp))
    return ea


@always_inline
def kepler_to_state_item(pa: FPtr, pe: FPtr, pi_: FPtr, po: FPtr, pw: FPtr, pn: FPtr, ro: FPtr, vo: FPtr, pc: FPtr,
                         iw: IPtr, fw: FPtr, i: Int):
    var deg = iw[unsafe_offset=OW_DEG] != 0
    var inc = pi_[unsafe_offset=i * _st(iw, 2)]
    var raan = po[unsafe_offset=i * _st(iw, 3)]
    var argp = pw[unsafe_offset=i * _st(iw, 4)]
    var nu = pn[unsafe_offset=i * _st(iw, 5)]
    if deg:
        inc = as_m(inc, AS_DEG)
        raan = as_m(raan, AS_DEG)
        argp = as_m(argp, AS_DEG)
        nu = as_m(nu, AS_DEG)
    var rx = Float32(0)
    var ry = Float32(0)
    var rz = Float32(0)
    var vx = Float32(0)
    var vy = Float32(0)
    var vz = Float32(0)
    coe_to_rv(pa[unsafe_offset=i * _st(iw, 0)], pe[unsafe_offset=i * _st(iw, 1)], inc, raan, argp, nu, mu_of_body(iw, fw, pc, i), rx, ry, rz, vx, vy, vz)
    ro[unsafe_offset=i * 3] = rx
    ro[unsafe_offset=i * 3 + 1] = ry
    ro[unsafe_offset=i * 3 + 2] = rz
    vo[unsafe_offset=i * 3] = vx
    vo[unsafe_offset=i * 3 + 1] = vy
    vo[unsafe_offset=i * 3 + 2] = vz


@always_inline
def state_to_kepler_item(rr: FPtr, vv: FPtr, oa: FPtr, oe: FPtr, oi: FPtr, oo: FPtr, ow: FPtr, on: FPtr, pc: FPtr, iw: IPtr,
                         fw: FPtr, i: Int):
    var rb = i * _st(iw, 0)
    var vb = i * _st(iw, 1)
    var a = Float32(0)
    var e = Float32(0)
    var inc = Float32(0)
    var raan = Float32(0)
    var argp = Float32(0)
    var nu = Float32(0)
    rv_to_coe(rr[unsafe_offset=rb], rr[unsafe_offset=rb + 1], rr[unsafe_offset=rb + 2], vv[unsafe_offset=vb], vv[unsafe_offset=vb + 1], vv[unsafe_offset=vb + 2], mu_of_body(iw, fw, pc, i), a, e, inc, raan, argp, nu)
    if iw[unsafe_offset=OW_DEG] != 0:
        inc = as_m(inc, AS_RAD)
        raan = as_m(raan, AS_RAD)
        argp = as_m(argp, AS_RAD)
        nu = as_m(nu, AS_RAD)
    oa[unsafe_offset=i] = a
    oe[unsafe_offset=i] = e
    oi[unsafe_offset=i] = inc
    oo[unsafe_offset=i] = raan
    ow[unsafe_offset=i] = argp
    on[unsafe_offset=i] = nu


@always_inline
def kepler_propagate_item(r0: FPtr, v0: FPtr, tt: FPtr, ro: FPtr, vo: FPtr, pc: FPtr, iw: IPtr, fw: FPtr, i: Int):
    """The two-body closed form: the elements of (r0, v0), the mean anomaly advanced by n t, Kepler's equation,
    the state. Elliptic orbits only (other bodies' rows are NaN)."""
    var mu = mu_of_body(iw, fw, pc, i)
    var t_count = Int(iw[unsafe_offset=OW_T])
    var iters = Int(iw[unsafe_offset=OW_MAXIT])
    var base = i * 3 * t_count
    var rb = i * _st(iw, 0)
    var vb = i * _st(iw, 1)
    var a = Float32(0)
    var e = Float32(0)
    var inc = Float32(0)
    var raan = Float32(0)
    var argp = Float32(0)
    var nu0 = Float32(0)
    rv_to_coe(r0[unsafe_offset=rb], r0[unsafe_offset=rb + 1], r0[unsafe_offset=rb + 2], v0[unsafe_offset=vb], v0[unsafe_offset=vb + 1], v0[unsafe_offset=vb + 2], mu, a, e, inc, raan, argp, nu0)
    if not (e >= Float32(0) and e < Float32(1.0) and a > Float32(0) and as_finite(a)):
        _write_nan(ro, vo, base, 0, t_count)
        return
    var sp = as_sqrt(as_a(Float32(1.0), e))
    var sm = as_sqrt(as_s(Float32(1.0), e))
    var half = as_m(Float32(0.5), nu0)
    var e0 = as_m(Float32(2.0), as_atan2(as_m(sm, as_sin(half)), as_m(sp, as_cos(half))))
    var m0 = as_fma(-e, as_sin(e0), e0)
    var n = as_q(as_sqrt(as_q(mu, a)), a)
    for k in range(t_count):  # data-loop: the output times of one body
        var m = as_wrap_2pi(as_fma(n, tt[unsafe_offset=k], m0))
        var ea = kepler_solve(m, e, iters)
        var he = as_m(Float32(0.5), ea)
        var nu = as_m(Float32(2.0), as_atan2(as_m(sp, as_sin(he)), as_m(sm, as_cos(he))))
        var rx = Float32(0)
        var ry = Float32(0)
        var rz = Float32(0)
        var vx = Float32(0)
        var vy = Float32(0)
        var vz = Float32(0)
        coe_to_rv(a, e, inc, raan, argp, nu, mu, rx, ry, rz, vx, vy, vz)
        ro[unsafe_offset=base + 3 * k] = rx
        ro[unsafe_offset=base + 3 * k + 1] = ry
        ro[unsafe_offset=base + 3 * k + 2] = rz
        vo[unsafe_offset=base + 3 * k] = vx
        vo[unsafe_offset=base + 3 * k + 1] = vy
        vo[unsafe_offset=base + 3 * k + 2] = vz


def astro_times_check(te_addr: Int, t_count: Int, t0: Float64) raises:
    """The output times of a propagation: finite, non-decreasing, none before t0 (read once on the host before
    any work: the call's admission, not a step of the computation). A time that is not finite is named before one that
    falls, wherever they stand, as the launch over lent times names them (astro/times_lent.mojo)."""
    var te = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=te_addr)
    var prev = Float32(t0)
    var falls = False
    for k in range(t_count):  # admission: one pass over the call's output times
        var v = te[unsafe_offset=k]
        if not as_finite(v) or v != v:
            raise Error("ValueError: t_eval must be finite")
        falls = falls or v < prev
        prev = v
    if falls:
        raise Error("ValueError: t_eval must be non-decreasing and not before t0")
