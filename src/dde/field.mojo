# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RIGHT-HAND SIDE OF A DELAY EQUATION as the ordinary steps take one: y'(t) = f(t, y, y(t - tau_1), .., y(t - tau_k), args), an
`OdeField` (pkpd/ode_bodies.mojo) whose evaluation first finds the delayed states. So the explicit pairs' step, its error control and
its first step are the ones integrate.solve_ivp runs, and nothing of them is written here.

ONE EVALUATION (`dd_run`), in the workspace of its trajectory:
  the delayed times   d_j = t - tau_j, tau constant or the answer of the delays' program of (t, y, args)
  the delayed states  before t0 the history's program at t0 + d_j; after it the history buffer's step that holds d_j (dde/extension.mojo)
  the program         of (t, y, the delayed states one behind another, args), its inputs' words in that order: f, or the events

WHICH SIDE OF t0 a delay reads is not asked of d_j: a step never passes a time where d_j passes t0, so all its stages are on one side,
which the step's caller has set (DP_AT_SIDE). A d_j that rounding puts on the other side is taken as t0 itself. Where the state jumps at t0
(y0 given) that is the difference between the two one-sided limits.

A TIME THE SOLUTION HAS NOT COME TO. Constant delays bound the step, so there is none but for rounding. A program's delay may be
shorter at a stage than at the step's start: the delayed state is then NaN, and the step is tried again shorter, as one whose
values overflow is (`RETRY`). The same for a delay under 0, or one that is no number.

CARE: one evaluator call in a loop over the programs, so a kernel holds it once for each evaluation. args and history_args are loaded
once a trajectory. No allocation, no state."""
from checks.numerics import _nd_nan
from dde.extension import dd_eval, dd_find, dd_row_at
from dde.words import (
    DC_T0, DP_AT_HIST, DP_AT_LAG, DP_AT_SIDE, DP_AT_TAU, DP_AT_WEIGHTS, DP_BY_PROGRAM, DP_F, DP_HIST, DP_LAGS, DP_N, DP_PB,
    DP_TAU, W_KNOWN, W_ROWS, W_SHORT, dp,
)
from optimize.stepper_field import stepper_load
from pkpd.bodies import FPtr, IPtr, pk_a, pk_finite, pk_m, pk_s
from pkpd.ode_bodies import OdeField
from usermodel.arith import word_int
from usermodel.eval import um_forward, um_header, um_ref
from usermodel.words import UH_OUT

#: four spacings of a float32: how far past the solution's end rounding can put a delayed time
comptime _SLACK = Float32(4.76837158203125e-07)


@always_inline
def dd_clamped(ws: FPtr, s: Float32) -> Float32:
    """A delayed time on the solution's side, inside what is known."""
    if s < Float32(0):
        return Float32(0)
    var known = ws[unsafe_offset=W_KNOWN]
    return known if s > known else s


@always_inline
def _nothing(ws: FPtr, at: Int, n: Int):
    """No delayed state (module note)."""
    ws[unsafe_offset=W_SHORT] = Float32(1)
    for i in range(n):
        ws[unsafe_offset=at + i] = _nd_nan()


@always_inline
def dd_run[M: Int](prm: FPtr, spec: IPtr, ws: FPtr, x: FPtr, t: Float32, plan_at: Int, scr_at: Int, whole: Bool):
    """The delayed times at (t, x) into DP_AT_LAG and, `whole`, the delayed states and the program at prm[plan_at ..], whose values are left
    in its scratch at ws[scr_at ..]. x: n words, none of them in a program's scratch."""
    var n = dp(spec, DP_N)
    var lags = dp(spec, DP_LAGS)
    var lag_at = dp(spec, DP_AT_LAG)
    var by_program = dp(spec, DP_BY_PROGRAM) != 0
    var time = pk_a(prm[unsafe_offset=DC_T0], t)
    if not by_program:
        var tau = dp(spec, DP_TAU)
        for j in range(lags):
            ws[unsafe_offset=lag_at + j] = pk_s(t, prm[unsafe_offset=tau + j])
    # turn 0 the delays' program, 1 .. lags a delayed state each, then the program asked for
    for turn in range(0 if by_program else 1, lags + 2 if whole else 1):
        var plan = plan_at
        var scr = scr_at
        if turn > 0 and turn <= lags:
            var s = ws[unsafe_offset=lag_at + turn - 1]
            var into = scr_at + 1 + turn * n
            if not (s <= t) or not pk_finite(s):
                _nothing(ws, into, n)
                continue
            if word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + turn - 1]) > 0:
                var rows = word_int(ws[unsafe_offset=W_ROWS])
                var past = by_program and s > pk_a(ws[unsafe_offset=W_KNOWN], pk_m(_SLACK, t))
                if rows < 1 or past:
                    _nothing(ws, into, n)
                    continue
                var at = dd_clamped(ws, s)
                dd_eval[M](prm, dp(spec, DP_PB) + 2 * n, spec, ws, dd_row_at(spec, dd_find(spec, ws, rows, at)), at,
                           ws.unsafe_offset(dp(spec, DP_AT_WEIGHTS)), ws.unsafe_offset(into))
                continue
            plan = dp(spec, DP_HIST)
            scr = dp(spec, DP_AT_HIST)
            ws[unsafe_offset=scr] = pk_a(prm[unsafe_offset=DC_T0], s if s < Float32(0) else Float32(0))
        else:
            if turn == 0:
                plan = dp(spec, DP_TAU)
                scr = dp(spec, DP_AT_TAU)
            stepper_load(ws.unsafe_offset(scr), n, time, x)
        var program = prm.unsafe_offset(plan)
        um_forward(program, ws.unsafe_offset(scr))
        if turn > lags:
            continue
        var v = um_ref(program, ws.unsafe_offset(scr), um_header(program, UH_OUT))
        if turn == 0:
            for j in range(lags):
                ws[unsafe_offset=lag_at + j] = pk_s(t, v[unsafe_offset=j])
        else:
            for i in range(n):
                ws[unsafe_offset=scr_at + 1 + turn * n + i] = v[unsafe_offset=i]


@always_inline
def dd_history(prm: FPtr, spec: IPtr, ws: FPtr, dst: FPtr):
    """The history at t0, n words at dst."""
    var program = prm.unsafe_offset(dp(spec, DP_HIST))
    var scr = ws.unsafe_offset(dp(spec, DP_AT_HIST))
    scr[unsafe_offset=0] = prm[unsafe_offset=DC_T0]
    um_forward(program, scr)
    var v = um_ref(program, scr, um_header(program, UH_OUT))
    for i in range(dp(spec, DP_N)):
        dst[unsafe_offset=i] = v[unsafe_offset=i]


struct DdField[M: Int](OdeField):
    """f with its delayed states (module note): prm the call's float block, spec its ints, ws the trajectory's workspace."""

    comptime TIMED = True
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = False

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        var plan = dp(spec, DP_F)
        dd_run[Self.M](prm, spec, ws, ws.unsafe_offset(x_at), t, plan, r_at, True)
        var program = prm.unsafe_offset(plan)
        var v = um_ref(program, ws.unsafe_offset(r_at), um_header(program, UH_OUT))
        for i in range(n):
            ws[unsafe_offset=f_at + i] = v[unsafe_offset=i]

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        """The explicit pairs read none."""
        pass
