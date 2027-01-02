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

THE WORD W is the integration's (lane S10b; pkpd/width_steps.mojo): float32, or a binary64 in 64 bits, one body. Programs that call the library
(ASKS) are answered in float32 alone, and so is the gradient's pull.

CARE: one evaluator call in a loop over the programs, so a kernel holds it once for each evaluation. args and history_args are loaded
once a trajectory. No allocation, no state."""
from core.width_words import uge, ugt, ule, ult, unan
from dde.extension import dd_eval, dd_find, dd_row_at
from dde.words import (
    DC_T0, DD_WEIGHTS, DP_ASK_D, DP_ASK_ROOM, DP_AT_ASK, DP_AT_HIST, DP_AT_LAG, DP_AT_SEEN, DP_AT_SIDE, DP_AT_TAU, DP_AT_WEIGHTS, DP_BY_PROGRAM, DP_F,
    DP_HIST, DP_LAGS, DP_N, DP_NARGS, DP_NE, DP_NHIST, DP_PB, DP_SEEN_ROOM, DP_TAU, W_KNOWN, W_ROWS, W_SEEN, W_SHORT, dp,
)
from optimize.asked_step_cells import (  # lane w1253: read by the instances with ASKS alone
    STEP_ASK_DELAYS, STEP_ASK_EVENTS, STEP_ASK_FUN, STEP_ASK_HISTORY, STEP_ASK_PULLS, step_ask, step_point,
)
from optimize.stepper_field import stepper_int, stepper_load
from pkpd.bodies import FPtr, IPtr
from pkpd.ode_bodies import OdeField
from pkpd.width_steps import WPtr, oa, ofinite, om, onum, os
from usermodel.arith import word_int
from usermodel.eval import um_forward, um_header, um_ref
from usermodel.words import UH_OUT


@always_inline
def _slack[W: DType]() -> Scalar[W]:
    """Four spacings of the word: how far past the solution's end rounding can put a delayed time."""
    return onum[W, 8.881784197001252e-16]() if W == DType.uint64 else onum[W, 4.76837158203125e-07]()


@always_inline
def dd_clamped[W: DType, //](ws: WPtr[W], s: Scalar[W]) -> Scalar[W]:
    """A delayed time on the solution's side, inside what is known."""
    if ult(s, onum[W, 0.0]()):
        return onum[W, 0.0]()
    var known = ws[unsafe_offset=W_KNOWN]
    return known if ugt(s, known) else s


@always_inline
def _sided[W: DType, //](spec: IPtr, ws: WPtr[W], j: Int, mut at: Scalar[W]) -> Bool:
    """Of a call with resets: delay j's delayed time `at`, kept between the resets it has passed and the next one (DP_AT_SIDE: a step ends where it
    passes one, so all its stages are between the same two). True: it stands at that next one, where the state before the reset is meant."""
    var side = word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j])
    var times = dp(spec, DP_AT_SEEN)
    var orders = times + dp(spec, DP_SEEN_ROOM)
    var passed = ws[unsafe_offset=times + side - 1]
    if ult(at, passed) and word_int(ws[unsafe_offset=orders + side - 1]) == 0:
        at = passed
    if side < word_int(ws[unsafe_offset=W_SEEN]) and word_int(ws[unsafe_offset=orders + side]) == 0 and uge(at, ws[unsafe_offset=times + side]):
        at = ws[unsafe_offset=times + side]
        return True
    return False


@always_inline
def _nothing[W: DType, //](ws: WPtr[W], at: Int, n: Int):
    """No delayed state (module note)."""
    ws[unsafe_offset=W_SHORT] = onum[W, 1.0]()
    for i in range(n):
        ws[unsafe_offset=at + i] = unan[W]()


@always_inline
def dd_inputs(spec: IPtr, kind: Int) -> Int:
    """The words of a program's inputs (optimize/asked_step_cells.mojo STEP_ASK_*), args or history_args among them."""
    if kind == STEP_ASK_HISTORY:
        return 1 + dp(spec, DP_NHIST)
    return 1 + dp(spec, DP_N) * (1 if kind == STEP_ASK_DELAYS else 1 + dp(spec, DP_LAGS)) + dp(spec, DP_NARGS)


@always_inline
def _asked(prm: FPtr, spec: IPtr, ws: FPtr, scr_at: Int, kind: Int):
    """Lane w1253: `um_forward` of a program that calls the library: its inputs, which stand at ws[scr_at ..], are the point;
    the tape's answer (or zeros) goes behind them (`dd_values`)."""
    var count = dd_inputs(spec, kind)
    var outputs = dp(spec, DP_N)
    if kind == STEP_ASK_DELAYS:
        outputs = dp(spec, DP_LAGS)
    elif kind == STEP_ASK_EVENTS:
        outputs = dp(spec, DP_NE)
    var d = dp(spec, DP_ASK_D)
    var ask = ws.unsafe_offset(dp(spec, DP_AT_ASK))
    var point = step_point(ask)
    for e in range(d):
        point[unsafe_offset=e] = ws[unsafe_offset=scr_at + e] if e < count else Float32(0)
    var answer = step_ask(prm, ask, d, dp(spec, DP_ASK_ROOM), kind)
    for e in range(outputs):
        ws[unsafe_offset=scr_at + count + e] = answer[unsafe_offset=e]


@always_inline
def dd_asked_pull(prm: FPtr, spec: IPtr, ws: FPtr, scr_at: Int, kind: Int, seeds: Int, count: Int, dst: Int):
    """Lane w1265: the reverse sweep of a program that calls the library: ONE pull of it at the inputs that stand at ws[scr_at ..], by the
    `count` words of ws[seeds ..], the gradient in its answer; the gradients of its inputs, in their order, into ws[dst ..]: the tape's
    answer, or zeros."""
    var numbers = dd_inputs(spec, kind)
    var d = dp(spec, DP_ASK_D)
    var ask = ws.unsafe_offset(dp(spec, DP_AT_ASK))
    var point = step_point(ask)
    for e in range(d):
        var x = Float32(0)
        if e < numbers:
            x = ws[unsafe_offset=scr_at + e]
        elif e < numbers + count:
            x = ws[unsafe_offset=seeds + e - numbers]
        point[unsafe_offset=e] = x
    var answer = step_ask(prm, ask, d, dp(spec, DP_ASK_ROOM), STEP_ASK_PULLS + kind)
    for e in range(numbers):
        ws[unsafe_offset=dst + e] = answer[unsafe_offset=e]


@always_inline
def dd_values[W: DType, //, ASKS: Bool](prm: WPtr[W], spec: IPtr, ws: WPtr[W], plan_at: Int, scr_at: Int, kind: Int) -> WPtr[W]:
    """Where the values of the program last run in the scratch at ws[scr_at ..] stand."""
    comptime if ASKS:
        return ws.unsafe_offset(scr_at + dd_inputs(spec, kind))
    else:
        var program = prm.unsafe_offset(plan_at)
        return um_ref[W](program, ws.unsafe_offset(scr_at), um_header[W](program, UH_OUT))


@always_inline
def dd_run[W: DType, //, M: Int, ASKS: Bool = False, VALUES: Bool = True, KEEPS: Bool = False, RESETS: Bool = False](
    prm: WPtr[W], spec: IPtr, ws: WPtr[W], x: WPtr[W], t: Scalar[W], plan_at: Int, scr_at: Int, whole: Bool):
    """The delayed times at (t, x) into DP_AT_LAG and, `whole`, the delayed states and the program at prm[plan_at ..], whose values are left
    in its scratch at ws[scr_at ..]. x: n words, none of them in a program's scratch. VALUES False (lane w1265, with ASKS): the
    program's inputs are left there and it is not asked its values: the backward pass wants its pull alone. KEEPS: each delayed state's
    row of the history and its weights are left for that pass (`DP_AT_LAG`'s second words, `DP_AT_WEIGHTS`). RESETS: a delayed time is read on its
    own side of a reset (`_sided`)."""
    var n = dp(spec, DP_N)
    var lags = dp(spec, DP_LAGS)
    var lag_at = dp(spec, DP_AT_LAG)
    var by_program = dp(spec, DP_BY_PROGRAM) != 0
    var time = oa(prm[unsafe_offset=DC_T0], t)
    if not by_program:
        var tau = dp(spec, DP_TAU)
        for j in range(lags):
            ws[unsafe_offset=lag_at + j] = os(t, prm[unsafe_offset=tau + j])
    # turn 0 the delays' program, 1 .. lags a delayed state each, then the program asked for
    for turn in range(0 if by_program else 1, lags + 2 if whole else 1):
        var plan = plan_at
        var scr = scr_at
        if turn > 0 and turn <= lags:
            var s = ws[unsafe_offset=lag_at + turn - 1]
            var into = scr_at + 1 + turn * n
            if not ule(s, t) or not ofinite(s):
                _nothing(ws, into, n)
                continue
            if word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + turn - 1]) > 0:
                var rows = word_int(ws[unsafe_offset=W_ROWS])
                var past = by_program and ugt(s, oa(ws[unsafe_offset=W_KNOWN], om(_slack[W](), t)))
                if rows < 1 or past:
                    _nothing(ws, into, n)
                    continue
                var at = dd_clamped(ws, s)
                var left = False
                comptime if RESETS:
                    left = _sided(spec, ws, turn - 1, at)
                var found = dd_find[RESETS](spec, ws, rows, at, left)
                var weights = dp(spec, DP_AT_WEIGHTS)
                comptime if KEEPS:
                    ws[unsafe_offset=lag_at + lags + turn - 1] = stepper_int[W](found)
                    weights += (turn - 1) * DD_WEIGHTS
                dd_eval[M](prm, dp(spec, DP_PB) + 2 * n, spec, ws, dd_row_at(spec, found), at, ws.unsafe_offset(weights),
                           ws.unsafe_offset(into))
                continue
            plan = dp(spec, DP_HIST)
            scr = dp(spec, DP_AT_HIST)
            ws[unsafe_offset=scr] = oa(prm[unsafe_offset=DC_T0], s if ult(s, onum[W, 0.0]()) else onum[W, 0.0]())
        else:
            if turn == 0:
                plan = dp(spec, DP_TAU)
                scr = dp(spec, DP_AT_TAU)
            stepper_load[W](ws.unsafe_offset(scr), n, time, x)
        var kind = 0  # (the instances with ASKS alone set it and read it)
        comptime if ASKS:
            comptime assert W == DType.float32, "a program that calls the library has no float64 answer"
            kind = STEP_ASK_DELAYS if turn == 0 else STEP_ASK_HISTORY
            if turn > lags:
                comptime if not VALUES:
                    continue
                kind = STEP_ASK_FUN if plan_at == dp(spec, DP_F) else STEP_ASK_EVENTS
            _asked(rebind[FPtr](prm), spec, rebind[FPtr](ws), scr, kind)
        else:
            um_forward[W](prm.unsafe_offset(plan), ws.unsafe_offset(scr))
        if turn > lags:
            continue
        var v = dd_values[ASKS](prm, spec, ws, plan, scr, kind)
        if turn == 0:
            for j in range(lags):
                ws[unsafe_offset=lag_at + j] = os(t, v[unsafe_offset=j])
        else:
            for i in range(n):
                ws[unsafe_offset=scr_at + 1 + turn * n + i] = v[unsafe_offset=i]


@always_inline
def dd_history[W: DType, //, ASKS: Bool = False](prm: WPtr[W], spec: IPtr, ws: WPtr[W], dst: WPtr[W]):
    """The history at t0, n words at dst."""
    var scr = ws.unsafe_offset(dp(spec, DP_AT_HIST))
    scr[unsafe_offset=0] = prm[unsafe_offset=DC_T0]
    comptime if ASKS:
        _asked(rebind[FPtr](prm), spec, rebind[FPtr](ws), dp(spec, DP_AT_HIST), STEP_ASK_HISTORY)
    else:
        um_forward[W](prm.unsafe_offset(dp(spec, DP_HIST)), scr)
    var v = dd_values[ASKS](prm, spec, ws, dp(spec, DP_HIST), dp(spec, DP_AT_HIST), STEP_ASK_HISTORY)
    for i in range(dp(spec, DP_N)):
        dst[unsafe_offset=i] = v[unsafe_offset=i]


struct DdField[M: Int, ASKS: Bool = False, RESETS: Bool = False](OdeField):
    """f with its delayed states (module note): prm the call's float block, spec its ints, ws the trajectory's workspace.
    ASKS (lane w1253): the programs call the library (`_asked`). RESETS: `dd_run`'s."""

    comptime TIMED = True
    comptime VECTOR_TOL = True
    comptime RETRY = True
    comptime CONTROLLED = False

    @staticmethod
    def rhs(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, f_at: Int, t: Float32):
        Self.rhs_in[DType.float32](prm, pb, spec, n, ws, x_at, r_at, f_at, t)

    @staticmethod
    def rhs_in[W: DType](prm: WPtr[W], pb: Int, spec: IPtr, n: Int, ws: WPtr[W], x_at: Int, r_at: Int, f_at: Int, t: Scalar[W]):
        var plan = dp(spec, DP_F)
        dd_run[Self.M, Self.ASKS, RESETS=Self.RESETS](prm, spec, ws, ws.unsafe_offset(x_at), t, plan, r_at, True)
        var v = dd_values[Self.ASKS](prm, spec, ws, plan, r_at, STEP_ASK_FUN)
        for i in range(n):
            ws[unsafe_offset=f_at + i] = v[unsafe_offset=i]

    @staticmethod
    def jac(prm: FPtr, pb: Int, spec: IPtr, n: Int, ws: FPtr, x_at: Int, r_at: Int, j_at: Int, t: Float32):
        """The explicit pairs read none."""
        pass
