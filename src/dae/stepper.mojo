# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BDF AND RADAU IIA ON F(t, y, y') = 0: what integrate's two implicit steps (pkpd/ode_bodies.mojo `bdf_step_of`,
`radau_step_of`) and its loop over the steps (optimize/ivp_body.mojo `stepper_problem`) ask of a differential-algebraic
system. The predictor, the Newton iteration, the error, the step sizes, the order, the interpolant, the events and the times
of t_eval are theirs; here is the system alone (dae/system.mojo has its evaluation).

  BDF    at order k with c = h / alpha_k: y = y_pred + d, y' = (psi + d) / c, F(t, y, y') = 0. Newton: (M + c J) dd = -c F
  Radau  the stages Y_s = y + Z_s with slopes K = A^-1 Z / h, F(t_s, Y_s, K_s) = 0. Newton in W = T^-1 Z:
         (mu M + h J) dW = -h T^-1 F, mu an eigenvalue of A^-1; the error (mu_0 M + h J)^-1 M (h y'_0 + e . Z), Hairer and
         Wanner's for a mass matrix (Solving Ordinary Differential Equations II, IV.8) with M y'_0 in the place of f(t_0, y_0)
Both methods are stiffly accurate, so the algebraic equations hold at every step's end to the Newton tolerance.

THE ERROR OF AN ALGEBRAIC COMPONENT is tested as any other's. Radau's estimate is filtered by the solve above: M takes the
algebraic equations' rows out of the right-hand side, so what is left in an algebraic component is what the differential ones'
error makes of it. BDF's is a constant times d, unfiltered, IDA's default: for index 1 the component converges at the method's
order (Brenan, Campbell and Petzold), and leaving it out of the test, IDA's option for index 2, would let it be wrong.

THE FIRST STEP is IDA's: the smaller of a thousandth of the interval and half a unit of the slope's scaled norm (Brenan,
Campbell and Petzold, Numerical Solution of Initial-Value Problems in Differential-Algebraic Equations, 5.2); first_step
otherwise. The start is a consistent pair (dae/start_body.mojo).

A RESET (lane S5a; optimize/hybrid_body.mojo) leaves a state that the algebraic equations need not hold: `settle` makes it a consistent pair at the event's own
time, by the start's Newton iteration and in its sense (the differential components stay as the reset wrote them), and `anew` begins the method on that pair.

KEPT: the stepper of a gradient's forward pass (dae/pull_body.mojo). A row then holds what the step was, not its interpolant:
DK_OLD, DK_ORDER, DK_NEXT, DK_PRIOR, then for BDF the slope the step's equation was solved with (n), for Radau the state at its
start and its stages Z (4 n). One thread, no allocation, no state."""
from dae.start_body import DAE_START_OK, SB_S, dae_settled
from dae.system import (
    DAE_ORDER, DAE_PRIOR, dae_evaluate, dae_load_args, dae_matrices, dae_residual, dae_scratch_head,
)
from optimize.dense_steps import ds_keep
from optimize.ivp_body import IvpStepper, event_values
from optimize.stepper_field import stepper_args
from optimize.words import HYBRID_NO_START, IC_DIR, IN_LEN, IV_ARGS, IV_NARGS
from pkpd.bodies import FPtr, IPtr, pk_a, pk_abs, pk_fma, pk_m, pk_min, pk_q, pk_s, pk_sqrt
from pkpd.codes import PK_METHOD_BDF
from pkpd.ode_bodies import (
    ImplicitSystem, PK_ODE_OK, PkOde, _bdf_alpha, _dot3, _radau_begin, _radau_c, _radau_ti0, _radau_ti1, _radau_ti2, bdf_begin, bdf_step_of,
    ode_eval, ode_layout, radau_step_of,
)

comptime _S6 = 2.449489742783178  # 6^(1/2), a compile-time word
# A^-1 of the three-stage Radau IIA method, a row a stage: the slope at the stage's time of the cubic through 0 and the
# stages' increments, over h
comptime _K00 = Float32(2.0 + _S6 / 2.0)
comptime _K01 = Float32(-1.2 + 29.0 * _S6 / 30.0)
comptime _K02 = Float32(0.4 - 4.0 * _S6 / 15.0)
comptime _K10 = Float32(-1.2 - 29.0 * _S6 / 30.0)
comptime _K11 = Float32(2.0 - _S6 / 2.0)
comptime _K12 = Float32(0.4 + 4.0 * _S6 / 15.0)
comptime _K20 = Float32(-1.0 + 8.0 * _S6 / 3.0)
comptime _K21 = Float32(-1.0 - 8.0 * _S6 / 3.0)
comptime _K22 = Float32(5.0)

# ---- a kept step's words behind its time and state
comptime DK_OLD = 0     # the time it began at
comptime DK_ORDER = 1   # BDF's order in it; 0: no step (an interval of length 0)
comptime DK_NEXT = 2    # and after it
comptime DK_PRIOR = 3   # the length of the step before it; 0: it is the first
comptime DK_HEAD = 4


@always_inline
def dae_kept_words(method: Int, n: Int) -> Int:
    return DK_HEAD + (n if method == PK_METHOD_BDF else 4 * n)


@always_inline
def dae_radau_rate(s: Int, j: Int) -> Float32:
    """A^-1[s, j]."""
    if s == 0:
        return _K00 if j == 0 else (_K01 if j == 1 else _K02)
    if s == 1:
        return _K10 if j == 0 else (_K11 if j == 1 else _K12)
    return _K20 if j == 0 else (_K21 if j == 1 else _K22)


@always_inline
def dae_stage_slope(ws: FPtr, z_at: Int, n: Int, s: Int, h: Float32, dst: Int):
    """K_s, the slope at stage s of the increments ws[z_at ..], into ws[dst ..]."""
    var a = dae_radau_rate(s, 0)
    var b = dae_radau_rate(s, 1)
    var c = dae_radau_rate(s, 2)
    for i in range(n):
        ws[unsafe_offset=dst + i] = pk_q(_dot3(a, ws[unsafe_offset=z_at + i], b, ws[unsafe_offset=z_at + n + i], c,
                                               ws[unsafe_offset=z_at + 2 * n + i]), h)


@always_inline
def _bdf_slope(o: PkOde, ws: FPtr, c: Float32):
    """(psi + d) / c into ws[o.f ..]."""
    for i in range(o.n):
        ws[unsafe_offset=o.f + i] = pk_q(pk_a(ws[unsafe_offset=o.psi + i], ws[unsafe_offset=o.dv + i]), c)


struct DaeSystem[IMPLICIT: Bool, ASKS: Bool = False](ImplicitSystem):
    comptime W = DType.float32
    comptime RETRY = True
    comptime MIXED = True

    @staticmethod
    @always_inline
    def rtol(o: PkOde, prm: FPtr, pb: Int, i: Int) -> Float32:
        return prm[unsafe_offset=pb + i]

    @staticmethod
    @always_inline
    def atol(o: PkOde, prm: FPtr, pb: Int, i: Int) -> Float32:
        return prm[unsafe_offset=pb + o.n + i]

    @staticmethod
    @always_inline
    def entry(o: PkOde, ws: FPtr, r_at: Int, mu: Float32, h: Float32, i: Int, j: Int) -> Float32:
        return pk_fma(h, ws[unsafe_offset=o.jm + i + j * o.n], pk_m(mu, ws[unsafe_offset=r_at + i + j * o.n]))

    @staticmethod
    @always_inline
    def mass(o: PkOde, ws: FPtr, r_at: Int, mu: Float32, i: Int, j: Int) -> Float32:
        return pk_m(mu, ws[unsafe_offset=r_at + i + j * o.n])

    @staticmethod
    @always_inline
    def bdf_right(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, c: Float32, t: Float32) -> Bool:
        _bdf_slope(o, ws, c)
        dae_evaluate[Self.IMPLICIT, Self.ASKS](prm, spec, o.n, ws, r_at, t, o.yn, o.f)
        o.nfev += 1
        if not dae_residual[Self.IMPLICIT, Self.ASKS](prm, spec, o.n, ws, r_at, o.f, o.t1):
            return False
        for i in range(o.n):
            ws[unsafe_offset=o.t1 + i] = -pk_m(c, ws[unsafe_offset=o.t1 + i])
        return True

    @staticmethod
    @always_inline
    def bdf_matrices(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, c: Float32, t: Float32):
        for i in range(o.n):  # the predicted slope: d is 0
            ws[unsafe_offset=o.f + i] = pk_q(ws[unsafe_offset=o.psi + i], c)
        dae_evaluate[Self.IMPLICIT, Self.ASKS](prm, spec, o.n, ws, r_at, t, o.yp, o.f)
        dae_matrices[Self.IMPLICIT, Self.ASKS](prm, spec, o.n, ws, r_at, o.f, o.jm)

    @staticmethod
    @always_inline
    def radau_right(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, t: Float32, h: Float32, h_lu: Float32,
                    m_real: Float32, m_re: Float32, m_im: Float32) -> Bool:
        var n = o.n
        var fin = True
        for s in range(3):
            for i in range(n):
                ws[unsafe_offset=o.t1 + i] = pk_a(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.dcopy + s * n + i])
            dae_stage_slope(ws, o.dcopy, n, s, h, o.t2)
            dae_evaluate[Self.IMPLICIT, Self.ASKS](prm, spec, n, ws, r_at, pk_fma(_radau_c(s), h, t), o.t1, o.t2)
            o.nfev += 1
            if not dae_residual[Self.IMPLICIT, Self.ASKS](prm, spec, n, ws, r_at, o.t2, o.dv + s * n):
                fin = False
        if not fin:
            return False
        for i in range(n):
            var a = ws[unsafe_offset=o.dv + i]
            var b = ws[unsafe_offset=o.dv + n + i]
            var c = ws[unsafe_offset=o.dv + 2 * n + i]
            ws[unsafe_offset=o.dv + i] = -pk_m(h_lu, _radau_ti0(a, b, c))
            ws[unsafe_offset=o.dv + n + i] = -pk_m(h_lu, _radau_ti1(a, b, c))
            ws[unsafe_offset=o.dv + 2 * n + i] = -pk_m(h_lu, _radau_ti2(a, b, c))
        return True

    @staticmethod
    @always_inline
    def radau_matrices(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, x_at: Int, t: Float32):
        dae_evaluate[Self.IMPLICIT, Self.ASKS](prm, spec, o.n, ws, r_at, t, x_at, o.f)
        dae_matrices[Self.IMPLICIT, Self.ASKS](prm, spec, o.n, ws, r_at, o.f, o.jm)

    @staticmethod
    @always_inline
    def radau_error(o: PkOde, ws: FPtr, r_at: Int):
        for i in range(o.n):  # (ws[o.t2 ..] is written by the solve that follows)
            ws[unsafe_offset=o.t2 + i] = ws[unsafe_offset=o.t1 + i]
        for i in range(o.n):
            var acc = Float32(0)
            for k in range(o.n):
                acc = pk_fma(ws[unsafe_offset=r_at + i + k * o.n], ws[unsafe_offset=o.t2 + k], acc)
            ws[unsafe_offset=o.t1 + i] = acc

    @staticmethod
    @always_inline
    def radau_error_again(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, h_lu: Float32, t: Float32):
        """f(t, y + e) is M y' - F(t, y + e, y') at the step's own first slope."""
        var n = o.n
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = pk_a(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.t2 + i])
        dae_evaluate[Self.IMPLICIT, Self.ASKS](prm, spec, n, ws, r_at, t, o.t1, o.f)
        o.nfev += 1
        _ = dae_residual[Self.IMPLICIT, Self.ASKS](prm, spec, n, ws, r_at, o.f, o.dv)  # (one not finite makes the error so, which is tested)
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = pk_fma(h_lu, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.er + i])
        Self.radau_error(o, ws, r_at)
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = pk_fma(-h_lu, ws[unsafe_offset=o.dv + i], ws[unsafe_offset=o.t1 + i])

    @staticmethod
    @always_inline
    def radau_slope(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, h: Float32, t: Float32):
        dae_stage_slope(ws, o.dcopy, o.n, 2, h, o.f)  # (the last stage is the step's end)


def _first_step(o: PkOde, ws: FPtr, prm: FPtr, pb: Int, span: Float32) -> Float32:
    """The module note's; o.first_step where the caller gives one. `span`: how far the end lies."""
    if o.first_step > Float32(0):
        return pk_min(o.first_step, span)
    var n = o.n
    var total = Float32(0)
    for i in range(n):
        var scale = pk_fma(pk_abs(ws[unsafe_offset=o.y + i]), prm[unsafe_offset=pb + i], prm[unsafe_offset=pb + n + i])
        var part = pk_q(ws[unsafe_offset=o.f + i], scale)
        total = pk_fma(part, part, total)
    var norm = pk_sqrt(pk_q(total, Float32(n)))
    var h = pk_m(Float32(0.001), span)
    if pk_m(norm, h) > Float32(0.5):
        h = pk_q(Float32(0.5), norm)
    return pk_min(h, o.max_step)


struct DaeStepper[IMPLICIT: Bool, M: Int, KEPT: Bool, ASKED: Bool = False](IvpStepper):
    """The system by the method M, PK_METHOD_BDF or PK_METHOD_RADAU. A start is y0 and the slope there (IV_PAIR). ASKED: the
    trait's ASKS (dae/system.mojo's note; not with KEPT)."""

    comptime ASKS = Self.ASKED
    comptime W = DType.float32
    comptime DENSE = True

    @staticmethod
    @always_inline
    def layout(n: Int, wb: Int, pivb: Int, rtol: Float32, max_step: Float32, first_step: Float32) -> PkOde:
        return ode_layout[Self.M](n, wb, pivb, rtol, max_step, first_step)

    @staticmethod
    @always_inline
    def value_at(o: PkOde, ws: FPtr, prm: FPtr, pb: Int, tl: Float32, dst: FPtr, db: Int):
        ode_eval[Self.M](o, ws, prm, pb, tl, dst, db)

    @staticmethod
    @always_inline
    def events(prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, e_at: Int, y_at: Int, t: Float32, dst: Int):
        event_values[Self.ASKED](prm, spec, n, ne, ws, e_at, y_at, t, dst)

    @staticmethod
    @always_inline
    def load(prm: FPtr, spec: IPtr, n: Int, ne: Int, ws: FPtr, r_at: Int, e_at: Int):
        comptime if Self.ASKED:  # (a replayed program is given args where it is replayed)
            return
        dae_load_args[Self.IMPLICIT](prm, spec, n, ws, r_at)
        if ne > 0:
            stepper_args(ws.unsafe_offset(e_at), n, prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS])), Int(spec[unsafe_offset=IV_NARGS]))

    @staticmethod
    @always_inline
    def start(mut o: PkOde, y0: FPtr, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, span: Float32):
        var n = o.n
        var along = prm[unsafe_offset=IC_DIR]
        for i in range(n):
            ws[unsafe_offset=o.f + i] = pk_m(along, y0[unsafe_offset=n + i])
        o.t0 = Float32(0)
        o.t = Float32(0)
        Self._begin(o, ws, prm, pb, spec, r_at, span)

    @staticmethod
    @always_inline
    def _begin(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, span: Float32):
        """The method at o.t on the consistent pair (ws[o.y ..], ws[o.f ..]), `span` before the end."""
        o.t_old = o.t
        o.h_prev = Float32(0)
        o.h_abs = _first_step(o, ws, prm, pb, span)
        o.lu_ok = False
        comptime if Self.M == PK_METHOD_BDF:
            bdf_begin(o, ws)
        else:
            _radau_begin(o, ws)
        DaeSystem[Self.IMPLICIT, Self.ASKED].radau_matrices(o, ws, prm, pb, spec, r_at, o.y, o.t)
        o.njev += 1

    @staticmethod
    @always_inline
    def settle(o: PkOde, ws: FPtr, iw: IPtr, prm: FPtr, spec: IPtr, spare: Int, t: Float32, y_at: Int) -> Int:
        """The pair nearest to what the reset left that satisfies the equations (dae/start_body.mojo), from the slope of the last step's end: a reset writes
        the differential components, and the algebraic ones follow."""
        comptime assert not Self.ASKED and not Self.KEPT, "a call with resets has programs of its own, and no gradient"
        if dae_settled[Self.IMPLICIT](prm, spec, ws.unsafe_offset(spare), iw.unsafe_offset(IN_LEN), t, ws.unsafe_offset(y_at),
                                      ws.unsafe_offset(o.f)) != DAE_START_OK:
            return HYBRID_NO_START
        return PK_ODE_OK

    @staticmethod
    @always_inline
    def anew(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, spare: Int, bound: Float32):
        for i in range(o.n):
            ws[unsafe_offset=o.f + i] = ws[unsafe_offset=spare + SB_S * o.n + i]
        Self._begin(o, ws, prm, pb, spec, r_at, pk_s(bound, o.t))

    @staticmethod
    @always_inline
    def step(mut o: PkOde, ws: FPtr, iw: IPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, bound: Float32) -> Int:
        comptime if Self.KEPT:
            var notes = r_at + dae_scratch_head(o.n) - 2
            ws[unsafe_offset=notes + DAE_ORDER] = Float32(o.order)
            ws[unsafe_offset=notes + DAE_PRIOR] = o.h_prev
        comptime if Self.M == PK_METHOD_BDF:
            return bdf_step_of[DaeSystem[Self.IMPLICIT, Self.ASKED]](o, ws, iw, prm, pb, spec, r_at, bound)
        else:
            return radau_step_of[DaeSystem[Self.IMPLICIT, Self.ASKED]](o, ws, iw, prm, pb, spec, r_at, bound)

    @staticmethod
    @always_inline
    def prepare(mut o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int):
        pass

    @staticmethod
    @always_inline
    def keep(o: PkOde, ws: FPtr, prm: FPtr, pb: Int, spec: IPtr, r_at: Int, moved: Bool, tl: Float32, y_at: Int, row: FPtr):
        comptime if not Self.KEPT:
            ds_keep[Self.M](o, ws, prm, pb, moved, tl, y_at, row)
            return
        var n = o.n
        for k in range(dae_kept_words(Self.M, n)):
            row[unsafe_offset=k] = Float32(0)
        row[unsafe_offset=DK_OLD] = o.t_old
        if not moved:
            return  # (DK_ORDER 0: no step)
        var notes = r_at + dae_scratch_head(n) - 2
        row[unsafe_offset=DK_ORDER] = ws[unsafe_offset=notes + DAE_ORDER]
        row[unsafe_offset=DK_NEXT] = Float32(o.order)
        row[unsafe_offset=DK_PRIOR] = ws[unsafe_offset=notes + DAE_PRIOR]
        comptime if Self.M == PK_METHOD_BDF:
            # psi and d stand as the accepted iterate left them
            var c = pk_q(pk_s(o.t, o.t_old), _bdf_alpha(Int(ws[unsafe_offset=notes + DAE_ORDER])))
            for i in range(n):
                row[unsafe_offset=DK_HEAD + i] = pk_q(pk_a(ws[unsafe_offset=o.psi + i], ws[unsafe_offset=o.dv + i]), c)
        else:
            for i in range(n):
                row[unsafe_offset=DK_HEAD + i] = ws[unsafe_offset=o.yo + i]
            for i in range(3 * n):
                row[unsafe_offset=DK_HEAD + n + i] = ws[unsafe_offset=o.dcopy + i]
