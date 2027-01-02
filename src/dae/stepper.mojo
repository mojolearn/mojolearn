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
from core.width_words import uabs, ugt, ult, uneg
from pkpd.bodies import IPtr
from pkpd.codes import PK_METHOD_BDF
from pkpd.width_steps import WPtr, oa, ocount, ofma, oint, om, omin, onum, oq, os, osqrt
from pkpd.ode_bodies import (
    ImplicitSystem, PK_ODE_OK, OdeState, _bdf_alpha, _dot3, _radau_begin, _radau_c, _radau_ti0, _radau_ti1, _radau_ti2, bdf_begin, bdf_step_of,
    ode_eval, ode_layout, radau_step_of,
)

comptime _S6: Float64 = 2.449489742783178  # 6^(1/2), a compile-time word
# A^-1 of the three-stage Radau IIA method, a row a stage: the slope at the stage's time of the cubic through 0 and the
# stages' increments, over h (rounded to the integration's word where they are read)
comptime _K00: Float64 = 2.0 + _S6 / 2.0
comptime _K01: Float64 = -1.2 + 29.0 * _S6 / 30.0
comptime _K02: Float64 = 0.4 - 4.0 * _S6 / 15.0
comptime _K10: Float64 = -1.2 - 29.0 * _S6 / 30.0
comptime _K11: Float64 = 2.0 - _S6 / 2.0
comptime _K12: Float64 = 0.4 + 4.0 * _S6 / 15.0
comptime _K20: Float64 = -1.0 + 8.0 * _S6 / 3.0
comptime _K21: Float64 = -1.0 - 8.0 * _S6 / 3.0
comptime _K22: Float64 = 5.0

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
def dae_radau_rate[W: DType = DType.float32](s: Int, j: Int) -> Scalar[W]:
    """A^-1[s, j]."""
    if s == 0:
        return onum[W, _K00]() if j == 0 else (onum[W, _K01]() if j == 1 else onum[W, _K02]())
    if s == 1:
        return onum[W, _K10]() if j == 0 else (onum[W, _K11]() if j == 1 else onum[W, _K12]())
    return onum[W, _K20]() if j == 0 else (onum[W, _K21]() if j == 1 else onum[W, _K22]())


@always_inline
def dae_stage_slope[W: DType, //](ws: WPtr[W], z_at: Int, n: Int, s: Int, h: Scalar[W], dst: Int):
    """K_s, the slope at stage s of the increments ws[z_at ..], into ws[dst ..]."""
    var a = dae_radau_rate[W](s, 0)
    var b = dae_radau_rate[W](s, 1)
    var c = dae_radau_rate[W](s, 2)
    for i in range(n):
        ws[unsafe_offset=dst + i] = oq(_dot3(a, ws[unsafe_offset=z_at + i], b, ws[unsafe_offset=z_at + n + i], c,
                                               ws[unsafe_offset=z_at + 2 * n + i]), h)


@always_inline
def _bdf_slope[W: DType, //](o: OdeState[W], ws: WPtr[W], c: Scalar[W]):
    """(psi + d) / c into ws[o.f ..]."""
    for i in range(o.n):
        ws[unsafe_offset=o.f + i] = oq(oa(ws[unsafe_offset=o.psi + i], ws[unsafe_offset=o.dv + i]), c)


struct DaeSystem[IMPLICIT: Bool, ASKS: Bool = False, E: DType = DType.float32](ImplicitSystem):
    """E: the word (dae/system.mojo's note THE WORD W)."""

    comptime W = Self.E
    comptime RETRY = True
    comptime MIXED = True

    @staticmethod
    @always_inline
    def rtol(o: OdeState[Self.E], prm: WPtr[Self.E], pb: Int, i: Int) -> Scalar[Self.E]:
        return prm[unsafe_offset=pb + i]

    @staticmethod
    @always_inline
    def atol(o: OdeState[Self.E], prm: WPtr[Self.E], pb: Int, i: Int) -> Scalar[Self.E]:
        return prm[unsafe_offset=pb + o.n + i]

    @staticmethod
    @always_inline
    def entry(o: OdeState[Self.E], ws: WPtr[Self.E], r_at: Int, mu: Scalar[Self.E], h: Scalar[Self.E], i: Int, j: Int) -> Scalar[Self.E]:
        return ofma(h, ws[unsafe_offset=o.jm + i + j * o.n], om(mu, ws[unsafe_offset=r_at + i + j * o.n]))

    @staticmethod
    @always_inline
    def mass(o: OdeState[Self.E], ws: WPtr[Self.E], r_at: Int, mu: Scalar[Self.E], i: Int, j: Int) -> Scalar[Self.E]:
        return om(mu, ws[unsafe_offset=r_at + i + j * o.n])

    @staticmethod
    @always_inline
    def bdf_right(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, c: Scalar[Self.E],
                  t: Scalar[Self.E]) -> Bool:
        _bdf_slope(o, ws, c)
        dae_evaluate[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, o.n, ws, r_at, t, o.yn, o.f)
        o.nfev += 1
        if not dae_residual[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, o.n, ws, r_at, o.f, o.t1):
            return False
        for i in range(o.n):
            ws[unsafe_offset=o.t1 + i] = uneg(om(c, ws[unsafe_offset=o.t1 + i]))
        return True

    @staticmethod
    @always_inline
    def bdf_matrices(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, c: Scalar[Self.E],
                     t: Scalar[Self.E]):
        for i in range(o.n):  # the predicted slope: d is 0
            ws[unsafe_offset=o.f + i] = oq(ws[unsafe_offset=o.psi + i], c)
        dae_evaluate[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, o.n, ws, r_at, t, o.yp, o.f)
        dae_matrices[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, o.n, ws, r_at, o.f, o.jm)

    @staticmethod
    @always_inline
    def radau_right(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, t: Scalar[Self.E],
                    h: Scalar[Self.E], h_lu: Scalar[Self.E], m_real: Scalar[Self.E], m_re: Scalar[Self.E], m_im: Scalar[Self.E]) -> Bool:
        var n = o.n
        var fin = True
        for s in range(3):
            for i in range(n):
                ws[unsafe_offset=o.t1 + i] = oa(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.dcopy + s * n + i])
            dae_stage_slope(ws, o.dcopy, n, s, h, o.t2)
            dae_evaluate[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, n, ws, r_at, ofma(_radau_c[Self.E](s), h, t), o.t1, o.t2)
            o.nfev += 1
            if not dae_residual[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, n, ws, r_at, o.t2, o.dv + s * n):
                fin = False
        if not fin:
            return False
        for i in range(n):
            var a = ws[unsafe_offset=o.dv + i]
            var b = ws[unsafe_offset=o.dv + n + i]
            var c = ws[unsafe_offset=o.dv + 2 * n + i]
            ws[unsafe_offset=o.dv + i] = uneg(om(h_lu, _radau_ti0(a, b, c)))
            ws[unsafe_offset=o.dv + n + i] = uneg(om(h_lu, _radau_ti1(a, b, c)))
            ws[unsafe_offset=o.dv + 2 * n + i] = uneg(om(h_lu, _radau_ti2(a, b, c)))
        return True

    @staticmethod
    @always_inline
    def radau_matrices(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, x_at: Int,
                       t: Scalar[Self.E]):
        dae_evaluate[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, o.n, ws, r_at, t, x_at, o.f)
        dae_matrices[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, o.n, ws, r_at, o.f, o.jm)

    @staticmethod
    @always_inline
    def radau_error(o: OdeState[Self.E], ws: WPtr[Self.E], r_at: Int):
        for i in range(o.n):  # (ws[o.t2 ..] is written by the solve that follows)
            ws[unsafe_offset=o.t2 + i] = ws[unsafe_offset=o.t1 + i]
        for i in range(o.n):
            var acc = oint[Self.E](0)
            for k in range(o.n):
                acc = ofma(ws[unsafe_offset=r_at + i + k * o.n], ws[unsafe_offset=o.t2 + k], acc)
            ws[unsafe_offset=o.t1 + i] = acc

    @staticmethod
    @always_inline
    def radau_error_again(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int,
                          h_lu: Scalar[Self.E], t: Scalar[Self.E]):
        """f(t, y + e) is M y' - F(t, y + e, y') at the step's own first slope."""
        var n = o.n
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = oa(ws[unsafe_offset=o.y + i], ws[unsafe_offset=o.t2 + i])
        dae_evaluate[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, n, ws, r_at, t, o.t1, o.f)
        o.nfev += 1
        _ = dae_residual[Self.IMPLICIT, Self.ASKS, Self.E](prm, spec, n, ws, r_at, o.f, o.dv)  # (one not finite makes the error so, which is tested)
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = ofma(h_lu, ws[unsafe_offset=o.f + i], ws[unsafe_offset=o.er + i])
        Self.radau_error(o, ws, r_at)
        for i in range(n):
            ws[unsafe_offset=o.t1 + i] = ofma(uneg(h_lu), ws[unsafe_offset=o.dv + i], ws[unsafe_offset=o.t1 + i])

    @staticmethod
    @always_inline
    def radau_slope(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, h: Scalar[Self.E],
                    t: Scalar[Self.E]):
        dae_stage_slope(ws, o.dcopy, o.n, 2, h, o.f)  # (the last stage is the step's end)


def _first_step[W: DType, //](o: OdeState[W], ws: WPtr[W], prm: WPtr[W], pb: Int, span: Scalar[W]) -> Scalar[W]:
    """The module note's; o.first_step where the caller gives one. `span`: how far the end lies."""
    if ugt(o.first_step, oint[W](0)):
        return omin(o.first_step, span)
    var n = o.n
    var total = oint[W](0)
    for i in range(n):
        var scale = ofma(uabs(ws[unsafe_offset=o.y + i]), prm[unsafe_offset=pb + i], prm[unsafe_offset=pb + n + i])
        var part = oq(ws[unsafe_offset=o.f + i], scale)
        total = ofma(part, part, total)
    var norm = osqrt(oq(total, oint[W](n)))
    var h = om(onum[W, 0.001](), span)
    if ugt(om(norm, h), onum[W, 0.5]()):
        h = oq(onum[W, 0.5](), norm)
    return omin(h, o.max_step)


struct DaeStepper[IMPLICIT: Bool, M: Int, KEPT: Bool, ASKED: Bool = False, E: DType = DType.float32](IvpStepper):
    """The system by the method M, PK_METHOD_BDF or PK_METHOD_RADAU. A start is y0 and the slope there (IV_PAIR). ASKED: the
    trait's ASKS (dae/system.mojo's note; not with KEPT). E: the word; a float64 has neither ASKED nor KEPT."""

    comptime ASKS = Self.ASKED
    comptime W = Self.E
    comptime DENSE = True
    comptime System = DaeSystem[Self.IMPLICIT, Self.ASKED, Self.E]

    @staticmethod
    @always_inline
    def layout(n: Int, wb: Int, pivb: Int, rtol: Scalar[Self.E], max_step: Scalar[Self.E], first_step: Scalar[Self.E]) -> OdeState[Self.E]:
        return ode_layout[Self.M, Self.E](n, wb, pivb, rtol, max_step, first_step)

    @staticmethod
    @always_inline
    def value_at(o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, tl: Scalar[Self.E], dst: WPtr[Self.E], db: Int):
        ode_eval[Self.M, Self.E](o, ws, prm, pb, tl, dst, db)

    @staticmethod
    @always_inline
    def events(prm: WPtr[Self.E], spec: IPtr, n: Int, ne: Int, ws: WPtr[Self.E], e_at: Int, y_at: Int, t: Scalar[Self.E], dst: Int):
        event_values[Self.ASKED, Self.E](prm, spec, n, ne, ws, e_at, y_at, t, dst)

    @staticmethod
    @always_inline
    def load(prm: WPtr[Self.E], spec: IPtr, n: Int, ne: Int, ws: WPtr[Self.E], r_at: Int, e_at: Int):
        comptime if Self.ASKED:  # (a replayed program is given args where it is replayed)
            return
        dae_load_args[Self.IMPLICIT, Self.E](prm, spec, n, ws, r_at)
        if ne > 0:
            stepper_args[Self.E](ws.unsafe_offset(e_at), n, prm.unsafe_offset(Int(spec[unsafe_offset=IV_ARGS])),
                                 Int(spec[unsafe_offset=IV_NARGS]))

    @staticmethod
    @always_inline
    def start(mut o: OdeState[Self.E], y0: WPtr[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int,
              span: Scalar[Self.E]):
        var n = o.n
        var along = prm[unsafe_offset=IC_DIR]
        for i in range(n):
            ws[unsafe_offset=o.f + i] = om(along, y0[unsafe_offset=n + i])
        o.t0 = oint[Self.E](0)
        o.t = oint[Self.E](0)
        Self._begin(o, ws, prm, pb, spec, r_at, span)

    @staticmethod
    @always_inline
    def _begin(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, span: Scalar[Self.E]):
        """The method at o.t on the consistent pair (ws[o.y ..], ws[o.f ..]), `span` before the end."""
        o.t_old = o.t
        o.h_prev = oint[Self.E](0)
        o.h_abs = _first_step(o, ws, prm, pb, span)
        o.lu_ok = False
        comptime if Self.M == PK_METHOD_BDF:
            bdf_begin(o, ws)
        else:
            _radau_begin(o, ws)
        Self.System.radau_matrices(o, ws, prm, pb, spec, r_at, o.y, o.t)
        o.njev += 1

    @staticmethod
    @always_inline
    def settle(o: OdeState[Self.E], ws: WPtr[Self.E], iw: IPtr, prm: WPtr[Self.E], spec: IPtr, spare: Int, t: Scalar[Self.E], y_at: Int) -> Int:
        """The pair nearest to what the reset left that satisfies the equations (dae/start_body.mojo), from the slope of the last step's end: a reset writes
        the differential components, and the algebraic ones follow."""
        comptime assert not Self.ASKED and not Self.KEPT, "a call with resets has programs of its own, and no gradient"
        if dae_settled[Self.IMPLICIT, Self.E](prm, spec, ws.unsafe_offset(spare), iw.unsafe_offset(IN_LEN), t, ws.unsafe_offset(y_at),
                                      ws.unsafe_offset(o.f)) != DAE_START_OK:
            return HYBRID_NO_START
        return PK_ODE_OK

    @staticmethod
    @always_inline
    def anew(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, spare: Int, bound: Scalar[Self.E]):
        for i in range(o.n):
            ws[unsafe_offset=o.f + i] = ws[unsafe_offset=spare + SB_S * o.n + i]
        Self._begin(o, ws, prm, pb, spec, r_at, os(bound, o.t))

    @staticmethod
    @always_inline
    def step(mut o: OdeState[Self.E], ws: WPtr[Self.E], iw: IPtr, prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, bound: Scalar[Self.E]) -> Int:
        comptime if Self.KEPT:
            var notes = r_at + dae_scratch_head(o.n) - 2
            ws[unsafe_offset=notes + DAE_ORDER] = oint[Self.E](o.order)
            ws[unsafe_offset=notes + DAE_PRIOR] = o.h_prev
        comptime if Self.M == PK_METHOD_BDF:
            return bdf_step_of[Self.System](o, ws, iw, prm, pb, spec, r_at, bound)
        else:
            return radau_step_of[Self.System](o, ws, iw, prm, pb, spec, r_at, bound)

    @staticmethod
    @always_inline
    def prepare(mut o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int):
        pass

    @staticmethod
    @always_inline
    def keep(o: OdeState[Self.E], ws: WPtr[Self.E], prm: WPtr[Self.E], pb: Int, spec: IPtr, r_at: Int, moved: Bool, tl: Scalar[Self.E],
             y_at: Int, row: WPtr[Self.E]):
        comptime if not Self.KEPT:
            ds_keep[Self.M, Self.E](o, ws, prm, pb, moved, tl, y_at, row)
            return
        var n = o.n
        for k in range(dae_kept_words(Self.M, n)):
            row[unsafe_offset=k] = oint[Self.E](0)
        row[unsafe_offset=DK_OLD] = o.t_old
        if not moved:
            return  # (DK_ORDER 0: no step)
        var notes = r_at + dae_scratch_head(n) - 2
        row[unsafe_offset=DK_ORDER] = ws[unsafe_offset=notes + DAE_ORDER]
        row[unsafe_offset=DK_NEXT] = oint[Self.E](o.order)
        row[unsafe_offset=DK_PRIOR] = ws[unsafe_offset=notes + DAE_PRIOR]
        comptime if Self.M == PK_METHOD_BDF:
            # psi and d stand as the accepted iterate left them
            var c = oq(os(o.t, o.t_old), _bdf_alpha[Self.E](ocount[Self.E](ws[unsafe_offset=notes + DAE_ORDER])))
            for i in range(n):
                row[unsafe_offset=DK_HEAD + i] = oq(oa(ws[unsafe_offset=o.psi + i], ws[unsafe_offset=o.dv + i]), c)
        else:
            for i in range(n):
                row[unsafe_offset=DK_HEAD + i] = ws[unsafe_offset=o.yo + i]
            for i in range(3 * n):
                row[unsafe_offset=DK_HEAD + n + i] = ws[unsafe_offset=o.dcopy + i]
