# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENT OF ONE TRAJECTORY of a delay equation: the discrete adjoint of the steps `dd_solve` took (dde/solve_body.mojo), their ends
held as they were (the derivation: docs/families/dde.md).

Each step n is y' = y + h sum_j b_j K_j, K_s = f(t_s, Y_s, z_s), Y_s = y + h sum_(j<s) a_sj K_j, and a delayed state z is the interpolant of an
EARLIER step m at t_s - tau: y_m + h_m sum_r w_r K_(m, r). So the gradient in z_s belongs to step m's own state and slopes: that is the
advanced term of the adjoint equation, the solution at t being read again at t + tau. Every step's row holds the gradient in its state and
in its slopes; the steps are taken last to first, so when step n is reached every later step that read it has added its part.

One step backward: its slopes last to first, each by the reverse sweep of f's program at the state and the delayed states it was
evaluated at, made again from the row (the slopes themselves are there, so nothing else is). The sweep's gradient in Y_s goes to y and to
the slopes before s, that in args to theta, that in each z to the row it was read from, or, before t0, through the history's program to
history_args. Where a program gives the delays, z moves with its time too: -v . y'(t_s - tau) is the gradient in tau, which the reverse sweep
of the delays' program takes to Y_s and args.

WHERE THE STATE JUMPS AT t0 (y0 given) and a program gives the delays, the time t* at which a delayed time reaches t0 moves with y and args, and
the equation's right-hand side has two values there, f- before and f+ after. With t* - tau(t*, y, args) = 0,
    dt* = (tau_y . dy + tau_args . dargs) / (1 - tau_t - tau_y . f-),    and the state after t* moves by (f- - f+) dt*.
(Constant delays move nothing; and where the state does not jump f- = f+.)

One thread; the caller's words only; float32 on the evaluator's and the solver's seams; no allocation, no state."""
from checks.numerics import _nd_nan
from dde.extension import dd_along, dd_find, dd_row_at, dd_spread
from dde.field import dd_clamped, dd_history, dd_run
from dde.words import (
    DD_DONE, DD_ENDED, DD_PULLED, DI_ROW, DI_STATE, DI_TAKEN, DI_TIMES, DP_AT_F, DP_AT_HIST, DP_AT_LAG, DP_AT_LAM, DP_AT_PSI, DP_AT_PULLED,
    DP_AT_PUSH, DP_AT_SIDE, DP_AT_SLOPES, DP_AT_TAU, DP_AT_THETA, DP_AT_WEIGHTS, DP_AT_X, DP_BY_PROGRAM, DP_F, DP_F_SLOTS, DP_HIST,
    DP_HIST_SLOTS, DP_JUMP, DP_LAGS, DP_LAUNCH, DP_N, DP_NARGS, DP_NHIST, DP_NT, DP_PB, DP_TAU, DP_TAU_SLOTS, DP_TIMES, DC_T0, R_END,
    R_FRESH, R_H, R_SIDES, R_START, W_KNOWN, W_ROWS, dd_row_state, dp,
)
from pkpd.bodies import FPtr, IPtr, pk_a, pk_fma, pk_m, pk_q, pk_s
from pkpd.codes import PK_METHOD_RK45
from pkpd.ode_bodies import _rk_a, _rk_b, _rk_c, ode_rk_rows, ode_rk_stages
from usermodel.arith import int_word, word_int
from usermodel.eval import um_backward, um_forward, um_header
from usermodel.words import UH_OUT


@always_inline
def _zero(ws: FPtr, at: Int, count: Int):
    for k in range(count):
        ws[unsafe_offset=at + k] = Float32(0)


@always_inline
def _add(ws: FPtr, src: Int, dst: Int, count: Int):
    for k in range(count):
        ws[unsafe_offset=dst + k] = pk_a(ws[unsafe_offset=dst + k], ws[unsafe_offset=src + k])


@always_inline
def _coefficient[M: Int](prm: FPtr, tab: Int, s: Int, j: Int) -> Float32:
    """The part of slope j in the state slope s is evaluated at; the last stage's state is the step's end (its row of the table is b)."""
    comptime if M == PK_METHOD_RK45:
        return _rk_b[M](prm, tab, j) if s == ode_rk_stages(M) else _rk_a[M](prm, tab, s, j)
    else:
        return _rk_a[M](prm, tab, s, j)


@always_inline
def _swept(prm: FPtr, ws: FPtr, plan_at: Int, scr_at: Int, slots: Int, seeds: Int, count: Int) -> Int:
    """The reverse sweep of the program at prm[plan_at ..] whose values stand at ws[scr_at ..], from the gradient ws[seeds ..] (`count` words)
    in its answer. Where the gradients of its inputs stand; -1 where the answer is one of its constants and has none."""
    var program = prm.unsafe_offset(plan_at)
    var o = um_header(program, UH_OUT)
    if o < 0:
        return -1
    var adj = scr_at + slots
    _zero(ws, adj, slots)
    for k in range(count):
        ws[unsafe_offset=adj + o + k] = ws[unsafe_offset=seeds + k]
    um_backward(program, ws.unsafe_offset(scr_at))
    return adj


@always_inline
def _history_back(prm: FPtr, spec: IPtr, ws: FPtr, seeds: Int) -> Float32:
    """The gradient ws[seeds ..] in the history at the time its scratch holds, taken to history_args; answers that in the time."""
    var adj = _swept(prm, ws, dp(spec, DP_HIST), dp(spec, DP_AT_HIST), dp(spec, DP_HIST_SLOTS), seeds, dp(spec, DP_N))
    if adj < 0:
        return Float32(0)
    _add(ws, adj + 1, dp(spec, DP_AT_PSI), dp(spec, DP_NHIST))
    return ws[unsafe_offset=adj]


def _slope_back[M: Int](prm: FPtr, spec: IPtr, ws: FPtr, t: Float32, bar: Int):
    """The gradient ws[bar ..] in a slope evaluated at the time t and the state DP_AT_X: that in the state into DP_AT_PULLED, the others
    where they belong (module note). W_ROWS, W_KNOWN and DP_AT_SIDE stand as they did at that evaluation."""
    var n = dp(spec, DP_N)
    var lags = dp(spec, DP_LAGS)
    var pulled = dp(spec, DP_AT_PULLED)
    var by_program = dp(spec, DP_BY_PROGRAM) != 0
    var x = ws.unsafe_offset(dp(spec, DP_AT_X))
    _zero(ws, pulled, n)
    dd_run[M](prm, spec, ws, x, t, dp(spec, DP_F), dp(spec, DP_AT_F), True)
    var adj = _swept(prm, ws, dp(spec, DP_F), dp(spec, DP_AT_F), dp(spec, DP_F_SLOTS), bar, n)
    if adj < 0:
        return
    var nargs = dp(spec, DP_NARGS)
    _add(ws, adj + 1, pulled, n)
    _add(ws, adj + 1 + n + lags * n, dp(spec, DP_AT_THETA), nargs)
    var push = dp(spec, DP_AT_PUSH)
    var tab = dp(spec, DP_PB) + 2 * n
    for j in range(lags):
        var given = adj + 1 + n + j * n
        var s = ws[unsafe_offset=dp(spec, DP_AT_LAG) + j]
        var along: Float32
        if word_int(ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j]) > 0:
            var at = dd_clamped(ws, s)
            var row = dd_row_at(spec, dd_find(spec, ws, word_int(ws[unsafe_offset=W_ROWS]), at))
            dd_spread[M](prm, tab, spec, ws, row, at, ws.unsafe_offset(dp(spec, DP_AT_WEIGHTS)), ws.unsafe_offset(given))
            along = Float32(0)
            if by_program:
                along = dd_along[M](prm, tab, spec, ws, row, at, ws.unsafe_offset(dp(spec, DP_AT_SLOPES)), ws.unsafe_offset(given))
        else:
            var scr = dp(spec, DP_AT_HIST)
            ws[unsafe_offset=scr] = pk_a(prm[unsafe_offset=DC_T0], s if s < Float32(0) else Float32(0))
            um_forward(prm.unsafe_offset(dp(spec, DP_HIST)), ws.unsafe_offset(scr))
            along = _history_back(prm, spec, ws, given)
        ws[unsafe_offset=push + j] = -along
    if not by_program:
        return
    var late = _swept(prm, ws, dp(spec, DP_TAU), dp(spec, DP_AT_TAU), dp(spec, DP_TAU_SLOTS), push, lags)
    if late < 0:
        return
    _add(ws, late + 1, pulled, n)
    _add(ws, late + 1 + n, dp(spec, DP_AT_THETA), nargs)


def _arrival_back[M: Int](prm: FPtr, spec: IPtr, ws: FPtr, row: Int, before: Int, j: Int):
    """The gradient in the time at which delay j's delayed time reaches t0, where the state jumps (module note): the step at ws[row ..]
    starts there, `before` is the step that ends there."""
    var n = dp(spec, DP_N)
    var lags = dp(spec, DP_LAGS)
    var state = row + dd_row_state(spec)
    var left = before + dd_row_state(spec) + (1 + ode_rk_stages(M)) * n  # f-, the last slope of the step before
    var right = state + n                                               # f+, the first of this one
    var bars = state + (1 + ode_rk_rows(M)) * n
    var moved = Float32(0)
    for i in range(n):
        moved = pk_fma(ws[unsafe_offset=bars + i], pk_s(ws[unsafe_offset=left + i], ws[unsafe_offset=right + i]), moved)
    dd_run[M](prm, spec, ws, ws.unsafe_offset(state), ws[unsafe_offset=row + R_START], 0, 0, False)
    var push = dp(spec, DP_AT_PUSH)
    for k in range(lags):
        ws[unsafe_offset=push + k] = Float32(1) if k == j else Float32(0)
    var late = _swept(prm, ws, dp(spec, DP_TAU), dp(spec, DP_AT_TAU), dp(spec, DP_TAU_SLOTS), push, lags)
    if late < 0:
        return
    var rate = ws[unsafe_offset=late]
    for i in range(n):
        rate = pk_fma(ws[unsafe_offset=late + 1 + i], ws[unsafe_offset=left + i], rate)
    var share = pk_q(moved, pk_s(Float32(1), rate))
    for i in range(n):
        ws[unsafe_offset=bars + i] = pk_fma(share, ws[unsafe_offset=late + 1 + i], ws[unsafe_offset=bars + i])
    var theta = dp(spec, DP_AT_THETA)
    for e in range(dp(spec, DP_NARGS)):
        ws[unsafe_offset=theta + e] = pk_fma(share, ws[unsafe_offset=late + 1 + n + e], ws[unsafe_offset=theta + e])


def _step_back[M: Int](prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, given: FPtr, m: Int):
    """Step m backward: its row's gradients taken to its start and to the steps before it."""
    comptime STAGES = ode_rk_stages(M)
    comptime ROWS = ode_rk_rows(M)
    var n = dp(spec, DP_N)
    var nt = dp(spec, DP_NT)
    var tab = dp(spec, DP_PB) + 2 * n
    var row = dd_row_at(spec, m)
    var state = row + dd_row_state(spec)
    var slopes = state + n
    var bars = state + (1 + ROWS) * n
    var slope_bars = bars + n
    var start = ws[unsafe_offset=row + R_START]
    var h = ws[unsafe_offset=row + R_H]
    var end = ws[unsafe_offset=row + R_END]
    var lam = dp(spec, DP_AT_LAM)
    var x_at = dp(spec, DP_AT_X)
    var pulled = dp(spec, DP_AT_PULLED)
    # what an evaluation of this step finds: the rows before it, and the sides it read
    ws[unsafe_offset=W_ROWS] = int_word(m)
    ws[unsafe_offset=W_KNOWN] = start
    for j in range(dp(spec, DP_LAGS)):
        ws[unsafe_offset=dp(spec, DP_AT_SIDE) + j] = ws[unsafe_offset=row + R_SIDES + j]
    # the gradient in the step's end: that in the next step's state (none behind the last)
    _zero(ws, lam, n)
    if m + 1 < Int(iw[unsafe_offset=DI_TAKEN]):
        _add(ws, dd_row_at(spec, m + 1) + dd_row_state(spec) + (1 + ROWS) * n, lam, n)
    var times = prm.unsafe_offset(dp(spec, DP_TIMES))
    var left = Int(iw[unsafe_offset=DI_TIMES])
    while left > 0 and (m == 0 or times[unsafe_offset=left - 1] > start):  # driver-loop: over the answered times inside the step
        left -= 1
        var t = times[unsafe_offset=left]
        for i in range(n):
            ws[unsafe_offset=x_at + i] = given[unsafe_offset=i * nt + left]
        if t == end:
            _add(ws, x_at, lam, n)
        else:
            dd_spread[M](prm, tab, spec, ws, row, t, ws.unsafe_offset(dp(spec, DP_AT_WEIGHTS)), ws.unsafe_offset(x_at))
    iw[unsafe_offset=DI_TIMES] = Int32(left)
    var fresh = word_int(ws[unsafe_offset=row + R_FRESH])
    for back in range(ROWS):  # small-loop(the slopes, the last first)
        var s = ROWS - 1 - back
        var bar = slope_bars + s * n
        if s == 0 and m > 0 and fresh == 0:  # (the first slope is the last one of the step before)
            _add(ws, bar, dd_row_at(spec, m - 1) + dd_row_state(spec) + (2 + ROWS + STAGES) * n, n)
            break
        for i in range(n):
            var acc = Float32(0)
            for j in range(s):
                acc = pk_fma(_coefficient[M](prm, tab, s, j), ws[unsafe_offset=slopes + j * n + i], acc)
            ws[unsafe_offset=x_at + i] = pk_fma(h, acc, ws[unsafe_offset=state + i]) if s > 0 else ws[unsafe_offset=state + i]
        var t = start
        if s == STAGES:
            t = end
        elif s > 0:
            t = pk_fma(_rk_c[M](prm, tab, s), h, start)
        _slope_back[M](prm, spec, ws, t, bar)
        var into = pulled
        if s == STAGES:  # (its state is the step's end, whose whole gradient goes through b with it)
            _add(ws, pulled, lam, n)
            into = lam
        _add(ws, into, bars, n)
        for j in range(s):
            var w = pk_m(h, _coefficient[M](prm, tab, s, j))
            for i in range(n):
                var cell = slope_bars + j * n + i
                ws[unsafe_offset=cell] = pk_fma(w, ws[unsafe_offset=into + i], ws[unsafe_offset=cell])
    if fresh > 0 and m > 0 and dp(spec, DP_BY_PROGRAM) != 0:
        _arrival_back[M](prm, spec, ws, row, dd_row_at(spec, m - 1), fresh - 1)


def dd_pull[M: Int](prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, given: FPtr, y0_bar: FPtr, args_bar: FPtr, hist_bar: FPtr, start: Bool):
    """The next DP_LAUNCH steps backward of a trajectory that `dd_solve` has ended with its rows kept (DP_PULL). `given`: the gradient in its
    states at t_eval, (n, DP_NT); y0_bar (n), args_bar and hist_bar are the trajectory's own."""
    var n = dp(spec, DP_N)
    var nargs = dp(spec, DP_NARGS)
    var nhist = dp(spec, DP_NHIST)
    var theta = dp(spec, DP_AT_THETA)
    var psi = dp(spec, DP_AT_PSI)
    var bars = dd_row_state(spec) + (1 + ode_rk_rows(M)) * n  # in a row
    var was = Int(iw[unsafe_offset=DI_STATE])
    if was == DD_PULLED:
        return
    if start:
        if was != DD_DONE and was != DD_ENDED:  # (a trajectory that failed has no gradient)
            for i in range(n):
                y0_bar[unsafe_offset=i] = _nd_nan()
            for e in range(nargs):
                args_bar[unsafe_offset=e] = _nd_nan()
            for e in range(nhist):
                hist_bar[unsafe_offset=e] = _nd_nan()
            iw[unsafe_offset=DI_STATE] = Int32(DD_PULLED)
            return
        _zero(ws, theta, nargs)
        _zero(ws, psi, nhist)
        for m in range(Int(iw[unsafe_offset=DI_TAKEN])):  # driver-loop: over the steps kept
            _zero(ws, dd_row_at(spec, m) + bars, (1 + ode_rk_rows(M)) * n)
        iw[unsafe_offset=DI_ROW] = iw[unsafe_offset=DI_TAKEN] - Int32(1)
    var m = Int(iw[unsafe_offset=DI_ROW])
    for _ in range(dp(spec, DP_LAUNCH)):  # driver-loop: over the steps of one launch
        if m < 0:
            break
        _step_back[M](prm, spec, ws, iw, given, m)
        m -= 1
    iw[unsafe_offset=DI_ROW] = Int32(m)
    if m >= 0:
        return
    var first = dd_row_at(spec, 0) + bars
    if dp(spec, DP_JUMP) == 0:  # (the state at t0 is the history's)
        dd_history(prm, spec, ws, ws.unsafe_offset(dp(spec, DP_AT_X)))
        _ = _history_back(prm, spec, ws, first)
    for i in range(n):
        y0_bar[unsafe_offset=i] = ws[unsafe_offset=first + i]
    for e in range(nargs):
        args_bar[unsafe_offset=e] = ws[unsafe_offset=theta + e]
    for e in range(nhist):
        hist_bar[unsafe_offset=e] = ws[unsafe_offset=psi + e]
    iw[unsafe_offset=DI_STATE] = Int32(DD_PULLED)
