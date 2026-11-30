# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ODE integrators of one subject (lane pk-ode-1): SciPy's `RK45` (explicit Dormand-Prince 5(4) with its quartic
dense output) and SciPy's `BDF` (variable order 1 to 5, quasi-constant step, NDF corrections, Newton iterations with
an analytic Jacobian), ported step for step from `scipy/integrate/_ivp/rk.py` and `bdf.py` (SciPy 1.16) in float32.

THE STEP-SIZE CONTROLLER IS FIXED ARITHMETIC: every error norm, power and factor goes through the IDENTICAL seams in
one order, so the accept / reject decisions and every step size are the same words on every device and on the host
column: each subject takes the same steps everywhere. A subject is integrated by one thread (one host task), so no
subject waits on another's step.

The state of one solver is `PkOde` (integers and words only: the arrays are spans of the subject's workspace at the
offsets it holds). A solver is (re)started at every discontinuity of the input (`pk_ode_begin`), as `solve_ivp`
restarted on each piece; `pk_ode_step` takes one accepted step that never passes `t_bound`; `pk_ode_eval` evaluates
the dense output of the last step.
"""
from pkpd.bodies import (
    FPtr, IPtr, pk_a, pk_m, pk_q, pk_s, pk_fma, pk_pow, pk_sqrt, pk_abs, pk_max, pk_min, pk_finite, pk_rms,
    pk_ulp_next, pk_inf, pk_copy, pk_fill,
)
from pkpd.rhs_bodies import pk_rhs, pk_jac
from core.lu_inverse import lu_inverse

from pkpd.codes import PK_METHOD_RK45, PK_METHOD_BDF

comptime PK_ODE_OK = 0
comptime PK_ODE_MAX_STEPS = 4
comptime PK_ODE_TOO_SMALL = 5
comptime PK_ODE_NONFINITE = 6
comptime PK_ODE_SINGULAR = 9

comptime _SAFETY = Float32(0.9)
comptime _MIN_FACTOR = Float32(0.2)
comptime _MAX_FACTOR = Float32(10.0)
comptime _NEWTON_MAXITER = 4
comptime _MAX_ORDER = 5
comptime _EPS32 = Float32(1.1920928955078125e-07)
# Piece time starts at 0, where 10 * spacing(0) is subnormal and flushes to zero: the floor keeps the smallest-step
# test meaningful there (ten times the smallest normal float32; SciPy's float64 floor at 0 is 10 * 5e-324).
comptime _MIN_STEP_FLOOR = Float32(1.1754943508222875e-37)


@always_inline
def pk_ode_ws_words(method: Int, n: Int) -> Int:
    """RK45: y, f, K (7 n), y_new, y_old, two scratch vectors. BDF: y, f, D (8 n), J, M^-1, the LU copy (3 n^2), the
    three 6 x 6 step-change blocks, a 6 n D copy and nine vectors."""
    if method == PK_METHOD_RK45:
        return 13 * n
    return 2 * n + 8 * n + 3 * n * n + 3 * 36 + 6 * n + 9 * n


@fieldwise_init
struct PkOde(Copyable, Movable):
    var method: Int
    var n: Int
    var y: Int
    var f: Int
    var k: Int
    var yn: Int
    var yo: Int
    var t1: Int
    var t2: Int
    var dd: Int
    var jm: Int
    var mi: Int
    var luw: Int
    var rr: Int
    var dcopy: Int
    var yp: Int
    var psi: Int
    var dv: Int
    var dy: Int
    var sc: Int
    var er: Int
    var piv: Int
    var t: Float32
    var t_old: Float32
    var h_abs: Float32
    var h_prev: Float32
    var order: Int
    var n_equal: Int
    var lu_ok: Bool
    var jac_const: Bool
    var rtol: Float32
    var atol: Float32
    var max_step: Float32
    var first_step: Float32
    var newton_tol: Float32
    var nfev: Int
    var njev: Int
    var nlu: Int
    var nsteps: Int
    var max_steps: Int
    # The piece origin: o.t, o.t_old and the bounds the steps see are times since the piece began (pk_ode_begin),
    # so float32 resolves steps after a dose to 10 ulps of the elapsed time, not of the absolute record time.
    var t0: Float32


def pk_ode_layout(method: Int, n: Int, wb: Int, pivb: Int, rtol: Float32, atol: Float32, max_step: Float32,
                  first_step: Float32, max_steps: Int) -> PkOde:
    var y = wb
    var f = y + n
    var k = f + n
    var yn = k + 7 * n
    var yo = yn + n
    var t1 = yo + n
    var t2 = t1 + n
    var dd = f + n
    var jm = dd + 8 * n
    var mi = jm + n * n
    var luw = mi + n * n
    var rr = luw + n * n
    var dcopy = rr + 3 * 36
    var yp = dcopy + 6 * n
    var psi = yp + n
    var dv = psi + n
    var dy = dv + n
    var sc = dy + n
    var er = sc + n
    if method == PK_METHOD_BDF:
        t1 = er + n
        t2 = t1 + n
        yn = t2 + n
    # newton_tol = max(10 EPS / rtol, min(0.03, rtol ** 0.5))
    var ntol = pk_max(pk_q(pk_m(Float32(10.0), _EPS32), rtol), pk_min(Float32(0.03), pk_sqrt(rtol)))
    return PkOde(method, n, y, f, k, yn, yo, t1, t2, dd, jm, mi, luw, rr, dcopy, yp, psi, dv, dy, sc, er, pivb,
                 Float32(0), Float32(0), Float32(0), Float32(0), 1, 0, False, False, rtol, atol, max_step, first_step,
                 ntol, 0, 0, 0, 0, max_steps, Float32(0))


# ---------------------------------------------------------------- Dormand-Prince 5(4) coefficients (SciPy RK45)
@always_inline
def _dp_c(s: Int) -> Float32:
    if s == 1:
        return Float32(1.0 / 5.0)
    if s == 2:
        return Float32(3.0 / 10.0)
    if s == 3:
        return Float32(4.0 / 5.0)
    if s == 4:
        return Float32(8.0 / 9.0)
    return Float32(1.0)


@always_inline
def _dp_a(s: Int, j: Int) -> Float32:
    if s == 1:
        return Float32(1.0 / 5.0)
    if s == 2:
        return Float32(3.0 / 40.0) if j == 0 else Float32(9.0 / 40.0)
    if s == 3:
        if j == 0:
            return Float32(44.0 / 45.0)
        if j == 1:
            return Float32(-56.0 / 15.0)
        return Float32(32.0 / 9.0)
    if s == 4:
        if j == 0:
            return Float32(19372.0 / 6561.0)
        if j == 1:
            return Float32(-25360.0 / 2187.0)
        if j == 2:
            return Float32(64448.0 / 6561.0)
        return Float32(-212.0 / 729.0)
    # s == 5
    if j == 0:
        return Float32(9017.0 / 3168.0)
    if j == 1:
        return Float32(-355.0 / 33.0)
    if j == 2:
        return Float32(46732.0 / 5247.0)
    if j == 3:
        return Float32(49.0 / 176.0)
    return Float32(-5103.0 / 18656.0)


@always_inline
def _dp_b(j: Int) -> Float32:
    if j == 0:
        return Float32(35.0 / 384.0)
    if j == 1:
        return Float32(0.0)
    if j == 2:
        return Float32(500.0 / 1113.0)
    if j == 3:
        return Float32(125.0 / 192.0)
    if j == 4:
        return Float32(-2187.0 / 6784.0)
    return Float32(11.0 / 84.0)


@always_inline
def _dp_e(j: Int) -> Float32:
    if j == 0:
        return Float32(-71.0 / 57600.0)
    if j == 1:
        return Float32(0.0)
    if j == 2:
        return Float32(71.0 / 16695.0)
    if j == 3:
        return Float32(-71.0 / 1920.0)
    if j == 4:
        return Float32(17253.0 / 339200.0)
    if j == 5:
        return Float32(-22.0 / 525.0)
    return Float32(1.0 / 40.0)


@always_inline
def _dp_p(s: Int, q: Int) -> Float32:
    """SciPy RK45.P[s, q] (Shampine's c6-optimal quartic dense output)."""
    if s == 0:
        if q == 0:
            return Float32(1.0)
        if q == 1:
            return Float32(-8048581381.0 / 2820520608.0)
        if q == 2:
            return Float32(8663915743.0 / 2820520608.0)
        return Float32(-12715105075.0 / 11282082432.0)
    if s == 1:
        return Float32(0.0)
    if q == 0:
        return Float32(0.0)
    if s == 2:
        if q == 1:
            return Float32(131558114200.0 / 32700410799.0)
        if q == 2:
            return Float32(-68118460800.0 / 10900136933.0)
        return Float32(87487479700.0 / 32700410799.0)
    if s == 3:
        if q == 1:
            return Float32(-1754552775.0 / 470086768.0)
        if q == 2:
            return Float32(14199869525.0 / 1410260304.0)
        return Float32(-10690763975.0 / 1880347072.0)
    if s == 4:
        if q == 1:
            return Float32(127303824393.0 / 49829197408.0)
        if q == 2:
            return Float32(-318862633887.0 / 49829197408.0)
        return Float32(701980252875.0 / 199316789632.0)
    if s == 5:
        if q == 1:
            return Float32(-282668133.0 / 205662961.0)
        if q == 2:
            return Float32(2019193451.0 / 616988883.0)
        return Float32(-1453857185.0 / 822651844.0)
    # s == 6
    if q == 1:
        return Float32(40617522.0 / 29380423.0)
    if q == 2:
        return Float32(-110615467.0 / 29380423.0)
    return Float32(69997945.0 / 29380423.0)


# ---------------------------------------------------------------- BDF constants (SciPy BDF.__init__)
@always_inline
def _bdf_gamma(k: Int) -> Float32:
    if k == 0:
        return Float32(0.0)
    if k == 1:
        return Float32(1.0)
    if k == 2:
        return Float32(1.0 + 1.0 / 2.0)
    if k == 3:
        return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0)
    if k == 4:
        return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0)
    return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0)


@always_inline
def _bdf_alpha(k: Int) -> Float32:
    """(1 - kappa) gamma, kappa = [0, -0.1850, -1/9, -0.0823, -0.0415, 0]."""
    if k == 0:
        return Float32(0.0)
    if k == 1:
        return Float32((1.0 + 0.1850) * 1.0)
    if k == 2:
        return Float32((1.0 + 1.0 / 9.0) * (1.0 + 1.0 / 2.0))
    if k == 3:
        return Float32((1.0 + 0.0823) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0))
    if k == 4:
        return Float32((1.0 + 0.0415) * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0))
    return Float32(1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0 + 1.0 / 5.0)


@always_inline
def _bdf_error_const(k: Int) -> Float32:
    """kappa gamma + 1 / (k + 1)."""
    if k == 0:
        return Float32(1.0)
    if k == 1:
        return Float32(-0.1850 * 1.0 + 1.0 / 2.0)
    if k == 2:
        return Float32(-(1.0 / 9.0) * (1.0 + 1.0 / 2.0) + 1.0 / 3.0)
    if k == 3:
        return Float32(-0.0823 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0) + 1.0 / 4.0)
    if k == 4:
        return Float32(-0.0415 * (1.0 + 1.0 / 2.0 + 1.0 / 3.0 + 1.0 / 4.0) + 1.0 / 5.0)
    return Float32(1.0 / 6.0)


# ---------------------------------------------------------------- shared pieces
def _rhs(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, x_at: Int, r_at: Int, f_at: Int):
    pk_rhs(prm, pb, spec, o.n, ws, x_at, ws, r_at, ws, f_at)
    o.nfev += 1


def _select_initial_step(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t_bound: Float32,
                         order: Int) -> Float32:
    """SciPy `select_initial_step` (common.py) for y = ws[o.y], f0 = ws[o.f]; scratch o.t1, o.t2."""
    var n = o.n
    var interval = pk_s(t_bound, o.t)
    if not (interval > Float32(0)):
        return Float32(0)
    var s0 = Float32(0)
    var s1 = Float32(0)
    for i in range(n):
        var scale = pk_fma(pk_abs(ws[o.y + i]), o.rtol, o.atol)
        var a = pk_q(ws[o.y + i], scale)
        var b = pk_q(ws[o.f + i], scale)
        s0 = pk_fma(a, a, s0)
        s1 = pk_fma(b, b, s1)
    var d0 = pk_sqrt(pk_q(s0, Float32(n)))
    var d1 = pk_sqrt(pk_q(s1, Float32(n)))
    var h0: Float32
    if d0 < Float32(1e-5) or d1 < Float32(1e-5):
        h0 = Float32(1e-6)
    else:
        h0 = pk_m(Float32(0.01), pk_q(d0, d1))
    h0 = pk_min(h0, interval)
    for i in range(n):
        ws[o.t1 + i] = pk_fma(h0, ws[o.f + i], ws[o.y + i])
    _rhs(o, ws, prm, pb, spec, o.t1, r_at, o.t2)
    var s2 = Float32(0)
    for i in range(n):
        var scale = pk_fma(pk_abs(ws[o.y + i]), o.rtol, o.atol)
        var c = pk_q(pk_s(ws[o.t2 + i], ws[o.f + i]), scale)
        s2 = pk_fma(c, c, s2)
    var d2 = pk_q(pk_sqrt(pk_q(s2, Float32(n))), h0)
    var h1: Float32
    if d1 <= Float32(1e-15) and d2 <= Float32(1e-15):
        h1 = pk_max(Float32(1e-6), pk_m(h0, Float32(1e-3)))
    else:
        h1 = pk_pow(pk_q(Float32(0.01), pk_max(d1, d2)), pk_q(Float32(1.0), Float32(order + 1)))
    return pk_min(pk_min(pk_min(pk_m(Float32(100.0), h0), h1), interval), o.max_step)


def pk_ode_begin(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t: Float32, t_bound: Float32):
    """Restart the solver at (t, ws[o.y]) under the input ws[r_at]: a new piece, as `solve_ivp` starts one. The
    piece runs in local time from 0 (o.t0 = t): the right-hand side does not read time, and SciPy's floor
    10 * spacing(t) then bounds a step by the time since the piece began, as float64 absolute time does in SciPy.
    Absolute float32 time made that floor 1.9e-5 h at t = 24, above the steps a fast transient after a dose needs
    (fn-pkpd-simulate-bdf, TMDD kon 50, refused at its ADDL dose on the L40S smokes of 1a2b017793 and 79542eaaa0)."""
    var n = o.n
    o.t0 = t
    o.t = Float32(0)
    o.t_old = Float32(0)
    o.h_prev = Float32(0)
    var t_end = pk_s(t_bound, t)
    _rhs(o, ws, prm, pb, spec, o.y, r_at, o.f)
    var order = 4 if o.method == PK_METHOD_RK45 else 1
    if o.first_step > Float32(0):
        o.h_abs = pk_min(o.first_step, t_end)
    else:
        o.h_abs = _select_initial_step(o, ws, prm, pb, spec, r_at, t_end, order)
    if o.method == PK_METHOD_BDF:
        for i in range(n):
            ws[o.dd + i] = ws[o.y + i]
            ws[o.dd + n + i] = pk_m(ws[o.f + i], o.h_abs)
        for i in range(2 * n, 8 * n):
            ws[o.dd + i] = Float32(0)
        o.order = 1
        o.n_equal = 0
        o.lu_ok = False
        pk_jac(prm, pb, spec, n, ws, o.y, ws, o.jm)
        o.njev += 1


# ---------------------------------------------------------------- RK45
def _rk45_step(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t_bound: Float32) -> Int:
    var n = o.n
    var t = o.t
    var min_step = pk_max(pk_m(Float32(10.0), pk_ulp_next(t)), _MIN_STEP_FLOOR)
    var h_abs = o.h_abs
    if h_abs > o.max_step:
        h_abs = o.max_step
    elif h_abs < min_step:
        h_abs = min_step
    var rejected = False
    while True:  # driver-loop: over the rejected trials of one step (each shrinks h by at least 0.2..0.9)
        if h_abs < min_step:
            return PK_ODE_TOO_SMALL
        var t_new = pk_a(t, h_abs)
        if t_new > t_bound:
            t_new = t_bound
        var h = pk_s(t_new, t)
        h_abs = h
        # stages: K0 = f; Ks = f(y + h sum_{j<s} a_sj Kj)
        for i in range(n):
            ws[o.k + i] = ws[o.f + i]
        for s in range(1, 6):
            for i in range(n):
                var acc = Float32(0)
                for j in range(s):
                    acc = pk_fma(_dp_a(s, j), ws[o.k + j * n + i], acc)
                ws[o.t1 + i] = pk_fma(h, acc, ws[o.y + i])
            _rhs(o, ws, prm, pb, spec, o.t1, r_at, o.k + s * n)
        for i in range(n):
            var acc = Float32(0)
            for j in range(6):
                acc = pk_fma(_dp_b(j), ws[o.k + j * n + i], acc)
            ws[o.yn + i] = pk_fma(h, acc, ws[o.y + i])
        _rhs(o, ws, prm, pb, spec, o.yn, r_at, o.k + 6 * n)
        var s2 = Float32(0)
        var finite = True
        for i in range(n):
            var e = Float32(0)
            for j in range(7):
                e = pk_fma(_dp_e(j), ws[o.k + j * n + i], e)
            e = pk_m(e, h)
            var scale = pk_fma(pk_max(pk_abs(ws[o.y + i]), pk_abs(ws[o.yn + i])), o.rtol, o.atol)
            var w = pk_q(e, scale)
            s2 = pk_fma(w, w, s2)
            if not pk_finite(ws[o.yn + i]):
                finite = False
        if not finite:
            return PK_ODE_NONFINITE
        var err = pk_sqrt(pk_q(s2, Float32(n)))
        if err < Float32(1.0):
            var factor: Float32
            if err == Float32(0):
                factor = _MAX_FACTOR
            else:
                factor = pk_min(_MAX_FACTOR, pk_m(_SAFETY, pk_pow(err, Float32(-0.2))))
            if rejected:
                factor = pk_min(Float32(1.0), factor)
            h_abs = pk_m(h_abs, factor)
            o.h_prev = h
            for i in range(n):
                ws[o.yo + i] = ws[o.y + i]
                ws[o.y + i] = ws[o.yn + i]
                ws[o.f + i] = ws[o.k + 6 * n + i]
            o.t_old = t
            o.t = t_new
            o.h_abs = h_abs
            return PK_ODE_OK
        h_abs = pk_m(h_abs, pk_max(_MIN_FACTOR, pk_m(_SAFETY, pk_pow(err, Float32(-0.2)))))
        rejected = True
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


def _rk45_dense(o: PkOde, ws: FPtr, tt: Float32, dst: FPtr, db: Int):
    """y(tt) for tt in [t_old, t] (SciPy RkDenseOutput: y_old + h Q p, Q = K^T P, p = (x, x^2, x^3, x^4))."""
    var n = o.n
    var h = o.h_prev
    var x = pk_q(pk_s(tt, o.t_old), h)
    var p1 = x
    var p2 = pk_m(p1, x)
    var p3 = pk_m(p2, x)
    var p4 = pk_m(p3, x)
    for i in range(n):
        var acc = Float32(0)
        for s in range(7):
            var w = pk_m(_dp_p(s, 0), p1)
            w = pk_fma(_dp_p(s, 1), p2, w)
            w = pk_fma(_dp_p(s, 2), p3, w)
            w = pk_fma(_dp_p(s, 3), p4, w)
            acc = pk_fma(ws[o.k + s * n + i], w, acc)
        dst[db + i] = pk_fma(h, acc, ws[o.yo + i])


# ---------------------------------------------------------------- BDF
def _compute_r(ws: FPtr, at: Int, order: Int, factor: Float32):
    """SciPy `compute_R(order, factor)`, (order + 1)^2 words row-major with stride 6 at ws[at]."""
    for j in range(order + 1):
        ws[at + j] = Float32(1.0)
    for i in range(1, order + 1):
        for j in range(order + 1):
            var mij: Float32
            if j == 0:
                mij = Float32(0)
            else:
                mij = pk_q(pk_s(Float32(i - 1), pk_m(factor, Float32(j))), Float32(i))
            ws[at + i * 6 + j] = pk_m(ws[at + (i - 1) * 6 + j], mij)


def _change_d(o: PkOde, ws: FPtr, order: Int, factor: Float32):
    """SciPy `change_D`: D[:order+1] = (R U)^T D[:order+1]."""
    var n = o.n
    var r_at = o.rr
    var u_at = o.rr + 36
    var ru = o.rr + 72
    _compute_r(ws, r_at, order, factor)
    _compute_r(ws, u_at, order, Float32(1.0))
    for i in range(order + 1):
        for j in range(order + 1):
            var acc = Float32(0)
            for k in range(order + 1):
                acc = pk_fma(ws[r_at + i * 6 + k], ws[u_at + k * 6 + j], acc)
            ws[ru + i * 6 + j] = acc
    for i in range((order + 1) * n):
        ws[o.dcopy + i] = ws[o.dd + i]
    for i in range(order + 1):
        for c in range(n):
            var acc = Float32(0)
            for k in range(order + 1):
                acc = pk_fma(ws[ru + k * 6 + i], ws[o.dcopy + k * n + c], acc)
            ws[o.dd + i * n + c] = acc


def _bdf_lu(mut o: PkOde, ws: FPtr, piv: IPtr, c: Float32) -> Bool:
    """M^-1 = (I - c J)^-1 through `lu_inverse` (on a copy: it factors in place)."""
    var n = o.n
    for j in range(n):
        for i in range(n):
            var v = -pk_m(c, ws[o.jm + i + j * n])
            if i == j:
                v = pk_a(Float32(1.0), v)
            ws[o.luw + i + j * n] = v
    o.nlu += 1
    var info = lu_inverse(ws, o.luw, ws, o.mi, n, piv, o.piv)
    o.lu_ok = info == Int32(0)
    return o.lu_ok


def _scaled_rms(ws: FPtr, v: Int, sc: Int, n: Int, mult: Float32) -> Float32:
    var s = Float32(0)
    for i in range(n):
        var w = pk_q(pk_m(mult, ws[v + i]), ws[sc + i])
        s = pk_fma(w, w, s)
    return pk_sqrt(pk_q(s, Float32(n)))


def _bdf_step(mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
              t_bound: Float32) -> Int:
    var n = o.n
    var t = o.t
    var min_step = pk_max(pk_m(Float32(10.0), pk_ulp_next(t)), _MIN_STEP_FLOOR)
    var h_abs: Float32
    if o.h_abs > o.max_step:
        h_abs = o.max_step
        _change_d(o, ws, o.order, pk_q(o.max_step, o.h_abs))
        o.n_equal = 0
    elif o.h_abs < min_step:
        h_abs = min_step
        _change_d(o, ws, o.order, pk_q(min_step, o.h_abs))
        o.n_equal = 0
    else:
        h_abs = o.h_abs
    var order = o.order
    var current_jac = o.jac_const
    var t_new = t
    var n_iter = 0
    while True:  # driver-loop: over the trials of one step (each halves h or shrinks it by the error factor)
        if h_abs < min_step:
            return PK_ODE_TOO_SMALL
        t_new = pk_a(t, h_abs)
        if t_new > t_bound:
            t_new = t_bound
            _change_d(o, ws, order, pk_q(pk_s(t_new, t), h_abs))
            o.n_equal = 0
            o.lu_ok = False
        var h = pk_s(t_new, t)
        h_abs = h
        # y_predict = sum D[:order+1]; scale; psi = D[1:order+1]^T gamma[1:order+1] / alpha[order]
        for i in range(n):
            var acc = Float32(0)
            for k in range(order + 1):
                acc = pk_a(acc, ws[o.dd + k * n + i])
            ws[o.yp + i] = acc
            ws[o.sc + i] = pk_fma(o.rtol, pk_abs(acc), o.atol)
            var ps = Float32(0)
            for k in range(1, order + 1):
                ps = pk_fma(ws[o.dd + k * n + i], _bdf_gamma(k), ps)
            ws[o.psi + i] = pk_q(ps, _bdf_alpha(order))
        var c = pk_q(h, _bdf_alpha(order))
        var converged = False
        while not converged:  # driver-loop: over at most two Newton solves (the second with a fresh Jacobian)
            if not o.lu_ok:
                if not _bdf_lu(o, ws, piv, c):
                    return PK_ODE_SINGULAR
            # solve_bdf_system
            for i in range(n):
                ws[o.yn + i] = ws[o.yp + i]
                ws[o.dv + i] = Float32(0)
            var dy_norm_old = Float32(-1)
            n_iter = 0
            for kk in range(_NEWTON_MAXITER):
                n_iter = kk + 1
                _rhs(o, ws, prm, pb, spec, o.yn, r_at, o.f)
                var fin = True
                for i in range(n):
                    if not pk_finite(ws[o.f + i]):
                        fin = False
                if not fin:
                    break
                for i in range(n):
                    ws[o.t1 + i] = pk_s(pk_s(pk_m(c, ws[o.f + i]), ws[o.psi + i]), ws[o.dv + i])
                for i in range(n):
                    var acc = Float32(0)
                    for k in range(n):
                        acc = pk_fma(ws[o.mi + i + k * n], ws[o.t1 + k], acc)
                    ws[o.dy + i] = acc
                var dy_norm = _scaled_rms(ws, o.dy, o.sc, n, Float32(1.0))
                var have_rate = dy_norm_old >= Float32(0)
                var rate = Float32(0)
                if have_rate:
                    rate = pk_q(dy_norm, dy_norm_old)
                    if rate >= Float32(1.0):
                        break
                    var pw = Float32(1.0)
                    for _ in range(_NEWTON_MAXITER - kk):
                        pw = pk_m(pw, rate)
                    if pk_m(pk_q(pw, pk_s(Float32(1.0), rate)), dy_norm) > o.newton_tol:
                        break
                for i in range(n):
                    ws[o.yn + i] = pk_a(ws[o.yn + i], ws[o.dy + i])
                    ws[o.dv + i] = pk_a(ws[o.dv + i], ws[o.dy + i])
                if dy_norm == Float32(0) or (
                    have_rate and pk_m(pk_q(rate, pk_s(Float32(1.0), rate)), dy_norm) < o.newton_tol
                ):
                    converged = True
                    break
                dy_norm_old = dy_norm
            if not converged:
                if current_jac:
                    break
                pk_jac(prm, pb, spec, n, ws, o.yp, ws, o.jm)
                o.njev += 1
                o.lu_ok = False
                current_jac = True
        if not converged:
            h_abs = pk_m(h_abs, Float32(0.5))
            _change_d(o, ws, order, Float32(0.5))
            o.n_equal = 0
            o.lu_ok = False
            continue
        var safety = pk_q(pk_m(_SAFETY, Float32(2 * _NEWTON_MAXITER + 1)), Float32(2 * _NEWTON_MAXITER + n_iter))
        for i in range(n):
            ws[o.sc + i] = pk_fma(o.rtol, pk_abs(ws[o.yn + i]), o.atol)
        var error_norm = _scaled_rms(ws, o.dv, o.sc, n, _bdf_error_const(order))
        if error_norm > Float32(1.0):
            var factor = pk_max(_MIN_FACTOR,
                                pk_m(safety, pk_pow(error_norm, pk_q(Float32(-1.0), Float32(order + 1)))))
            h_abs = pk_m(h_abs, factor)
            _change_d(o, ws, order, factor)
            o.n_equal = 0
            continue
        # accepted
        o.n_equal += 1
        o.t_old = t
        o.t = t_new
        o.h_abs = h_abs
        o.h_prev = h_abs
        for i in range(n):
            if not pk_finite(ws[o.yn + i]):
                return PK_ODE_NONFINITE
            ws[o.y + i] = ws[o.yn + i]
        # D[order+2] = d - D[order+1]; D[order+1] = d; D[i] += D[i+1] for i = order .. 0
        for i in range(n):
            ws[o.dd + (order + 2) * n + i] = pk_s(ws[o.dv + i], ws[o.dd + (order + 1) * n + i])
            ws[o.dd + (order + 1) * n + i] = ws[o.dv + i]
        var ii = order
        while ii >= 0:  # driver-loop: over the difference rows (at most six)
            for i in range(n):
                ws[o.dd + ii * n + i] = pk_a(ws[o.dd + ii * n + i], ws[o.dd + (ii + 1) * n + i])
            ii -= 1
        if o.n_equal < order + 1:
            return PK_ODE_OK
        var em = pk_inf()
        if order > 1:
            em = _scaled_rms(ws, o.dd + order * n, o.sc, n, _bdf_error_const(order - 1))
        var ep = pk_inf()
        if order < _MAX_ORDER:
            ep = _scaled_rms(ws, o.dd + (order + 2) * n, o.sc, n, _bdf_error_const(order + 1))
        # factors = norms ** (-1 / (order, order + 1, order + 2)); argmax (first maximum, as numpy)
        var f0 = _norm_factor(em, order)
        var f1 = _norm_factor(error_norm, order + 1)
        var f2 = _norm_factor(ep, order + 2)
        var delta = -1
        var best = f0
        if f1 > best:
            best = f1
            delta = 0
        if f2 > best:
            best = f2
            delta = 1
        order += delta
        o.order = order
        var factor = pk_min(_MAX_FACTOR, pk_m(safety, best))
        o.h_abs = pk_m(o.h_abs, factor)
        _change_d(o, ws, order, factor)
        o.n_equal = 0
        o.lu_ok = False
        return PK_ODE_OK
    return PK_ODE_TOO_SMALL  # not reached: the loop returns


@always_inline
def _norm_factor(norm: Float32, k: Int) -> Float32:
    """norm ** (-1 / k) with numpy's limits: inf -> 0, 0 -> inf."""
    if not pk_finite(norm):
        return Float32(0)
    if norm == Float32(0):
        return pk_inf()
    return pk_pow(norm, pk_q(Float32(-1.0), Float32(k)))


def _bdf_dense(o: PkOde, ws: FPtr, tt: Float32, dst: FPtr, db: Int):
    """SciPy BdfDenseOutput: y = D0 + sum_j D_{j+1} prod_{q<=j} (tt - (t - h q)) / (h (1 + q))."""
    var n = o.n
    var h = o.h_abs
    for i in range(n):
        dst[db + i] = ws[o.dd + i]
    var p = Float32(1.0)
    for j in range(o.order):
        var shift = pk_s(o.t, pk_m(h, Float32(j)))
        var x = pk_q(pk_s(tt, shift), pk_m(h, Float32(1 + j)))
        p = pk_m(p, x)
        for i in range(n):
            dst[db + i] = pk_fma(ws[o.dd + (j + 1) * n + i], p, dst[db + i])


# ---------------------------------------------------------------- the solver's public face
def pk_ode_step(mut o: PkOde, ws: FPtr, piv: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int,
                t_bound: Float32) -> Int:
    """One accepted step from o.t toward t_bound (never past it), both in piece time (`pk_ode_local`)."""
    if o.nsteps >= o.max_steps:
        return PK_ODE_MAX_STEPS
    o.nsteps += 1
    if o.method == PK_METHOD_RK45:
        return _rk45_step(o, ws, prm, pb, spec, r_at, t_bound)
    return _bdf_step(o, ws, piv, prm, pb, spec, r_at, t_bound)


@always_inline
def pk_ode_local(o: PkOde, tt: Float32) -> Float32:
    """An absolute time in the current piece's local time (the subtraction every bound and stop goes through, so
    the comparisons agree with the steps exactly)."""
    return pk_s(tt, o.t0)


def pk_ode_eval(o: PkOde, ws: FPtr, tt: Float32, dst: FPtr, db: Int):
    """The state at absolute time tt, inside [o.t_old, o.t] in piece time: the current state itself at the step's end,
    else the step's dense output."""
    var tl = pk_s(tt, o.t0)
    if tl == o.t:
        for i in range(o.n):
            dst[db + i] = ws[o.y + i]
        return
    if o.method == PK_METHOD_RK45:
        _rk45_dense(o, ws, tl, dst, db)
    else:
        _bdf_dense(o, ws, tl, dst, db)
