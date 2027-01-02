# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GRADIENT OF ONE TRAJECTORY of a controlled equation: the discrete adjoint of the steps `cd_solve` took (cde/solve_body.mojo), their
ends held as they were (the derivation: docs/families/cde.md).

A step is z' = z + h sum_j b_j K_j, K_s = F(t_s, x_s) X'(t_s), x_s = z + h sum_(j<s) a_sj K_j; a pair has one slope more, at the step's end, which is
the first one of the step after unless that one's was evaluated anew. Backward, the slopes last to first: with u the gradient in K_s,
  that in F is u X'^T, which the reverse sweep of f's program takes to x_s and args;
  that in X' is F^T u, which goes to the piece's b, 2c and 3d by 1, f and f^2 (a path of values: over the piece's length, to its two rows).
The kept steps hold the states and the slopes, so a stage's state is made again from them and nothing else is.

PROGRAMS THAT CALL THE LIBRARY (ASKS): each reverse sweep is one pull of the program's replay, which answers F too, for the path's gradient. A step that asked what its tape does not answer is run again: args' part is put back and nothing else of it is kept.

THE WORD W (lane w1464; pkpd/width_steps.mojo): float32, or with dtype='float64' a binary64 in 64 bits, as the steps' own; with ASKS float32 alone.

One thread; the caller's words only; no allocation, no state."""
from core.width_words import ueq, unan
from cde.solve_body import cd_a, cd_b, cd_c, cd_control, cd_inputs, cd_matrix, cd_piece, cd_slope
from cde.words import (
    CC_T0, CDE_FIXED, CD_FAILED, CD_PULLED, CI_REPORT, CI_ROW, CI_STATE, CI_TAKEN, CP_ASKS, CP_ASK_D, CP_ASK_ROOM, CP_ASK_ROWS, CP_AT_ASK,
    CP_AT_BARS, CP_AT_BEFORE, CP_AT_CARRY, CP_AT_DX, CP_AT_F, CP_AT_LAM, CP_AT_NEW, CP_AT_THETA, CP_AT_X, CP_AT_XB, CP_AT_ZB, CP_C, CP_F,
    CP_F_SLOTS, CP_K, CP_LAUNCH, CP_LINEAR, CP_N, CP_PB, CP_ROWS, CP_STAGES, CP_WIDTHS, CP_X_BAR, CP_X_WORDS, R_ANSWER, R_END, R_FRESH, R_H,
    R_LEN, R_PIECE, R_START, W_PIECE, W_PIECE_T, cd_row_words, cp,
)
from optimize.asked_step_cells import (  # read by the instances with ASKS alone
    STEP_ASK_FUN, STEP_ASK_PULLS, step_ask, step_asked, step_point, step_report, step_run_begins, step_taken,
)
from optimize.stepper_field import stepper_int, stepper_load
from pkpd.bodies import FPtr, IPtr
from pkpd.width_steps import WPtr, oa, ofma, om, oq, os
from usermodel.arith import word_int
from usermodel.eval import um_backward, um_header
from usermodel.words import UH_OUT


@always_inline
def cd_zero[W: DType, //](ws: WPtr[W], at: Int, count: Int):
    for e in range(count):
        ws[unsafe_offset=at + e] = Scalar[W](0)


@always_inline
def _add[W: DType, //](ws: WPtr[W], src: Int, dst: Int, count: Int):
    for e in range(count):
        ws[unsafe_offset=dst + e] = oa(ws[unsafe_offset=dst + e], ws[unsafe_offset=src + e])


@always_inline
def _path_part[W: DType, //](spec: IPtr, ws: WPtr[W], t: Scalar[W], bar: Int, v: WPtr[W]):
    """F^T u, v the matrix F and u = ws[bar ..], to the piece's b, 2c and 3d at the time t."""
    var c = cp(spec, CP_C)
    var xb = cp(spec, CP_AT_XB)
    var f = os(t, ws[unsafe_offset=W_PIECE_T])
    var square = om(f, f)
    for j in range(c):
        var acc = Scalar[W](0)
        for i in range(cp(spec, CP_N)):
            acc = ofma(v[unsafe_offset=i * c + j], ws[unsafe_offset=bar + i], acc)
        ws[unsafe_offset=xb + j] = oa(ws[unsafe_offset=xb + j], acc)
        ws[unsafe_offset=xb + c + j] = ofma(f, acc, ws[unsafe_offset=xb + c + j])
        ws[unsafe_offset=xb + 2 * c + j] = ofma(square, acc, ws[unsafe_offset=xb + 2 * c + j])


def cd_slope_back[W: DType, //, ASKS: Bool, VALUE: Bool](prm: WPtr[W], spec: IPtr, ws: WPtr[W], t: Scalar[W], state_at: Int, bar: Int,
                                                         slope_at: Int):
    """The gradient ws[bar ..] in the slope evaluated at the time t and the state ws[state_at ..]: that in the state into CP_AT_ZB; args' and
    the piece's parts are added to CP_AT_THETA and CP_AT_XB. VALUE: the slope itself into ws[slope_at ..] too."""
    var n = cp(spec, CP_N)
    var c = cp(spec, CP_C)
    var k = cp(spec, CP_K)
    var zb = cp(spec, CP_AT_ZB)
    cd_zero(ws, zb, n)
    var reached = False
    for i in range(n):
        reached = reached or not ueq(ws[unsafe_offset=bar + i], Scalar[W](0))  # (true of a NaN)
    comptime if not VALUE:
        if not reached:
            return
    var state = ws.unsafe_offset(state_at)
    var scr_at = cp(spec, CP_AT_F)
    var dx = cp(spec, CP_AT_DX)
    cd_control[W](spec, ws, t)
    var wants_x = cp(spec, CP_X_BAR) != 0
    var given = scr_at + cp(spec, CP_F_SLOTS)  # the gradients in the program's inputs
    comptime if ASKS:
        if not reached:  # (VALUE: the slope alone is asked)
            cd_slope[W](spec, ws, cd_matrix[True, W](prm, spec, ws, state, t), slope_at)
            return
        var inputs = cd_inputs(spec)
        var d = cp(spec, CP_ASK_D)
        var ask = rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK)))
        var point = rebind[WPtr[W]](step_point(ask))
        stepper_load[W](ws.unsafe_offset(scr_at), n, oa(prm[unsafe_offset=CC_T0], t), state)
        for e in range(d):
            point[unsafe_offset=e] = ws[unsafe_offset=scr_at + e] if e < inputs else Scalar[W](0)
        for i in range(n):
            for j in range(c):
                point[unsafe_offset=inputs + i * c + j] = om(ws[unsafe_offset=bar + i], ws[unsafe_offset=dx + j])
        var answer = rebind[WPtr[W]](step_ask(rebind[FPtr](prm), ask, d, cp(spec, CP_ASK_ROOM), STEP_ASK_PULLS + STEP_ASK_FUN))
        # (the pull evaluates F on its way: it stands behind the gradient, optimize/asked_stepper.mojo `AskedSteps.valued`)
        var v = answer.unsafe_offset(inputs)
        comptime if VALUE:
            cd_slope[W](spec, ws, v, slope_at)
        if wants_x:
            _path_part(spec, ws, t, bar, v)
        for e in range(inputs):
            ws[unsafe_offset=given + e] = answer[unsafe_offset=e]
    else:
        var v = cd_matrix[False, W](prm, spec, ws, state, t)
        comptime if VALUE:
            cd_slope[W](spec, ws, v, slope_at)
            if not reached:
                return
        if wants_x:
            _path_part(spec, ws, t, bar, v)
        var plan = prm.unsafe_offset(cp(spec, CP_F))
        var o = um_header[W](plan, UH_OUT)
        if o < 0:  # (f's answer is one of its constants)
            return
        cd_zero(ws, given, cp(spec, CP_F_SLOTS))
        for i in range(n):
            for j in range(c):
                ws[unsafe_offset=given + o + i * c + j] = om(ws[unsafe_offset=bar + i], ws[unsafe_offset=dx + j])
        um_backward[W](plan, ws.unsafe_offset(scr_at))
    _add(ws, given + 1, zb, n)
    _add(ws, given + 1 + n, cp(spec, CP_AT_THETA), k)


@always_inline
def cd_spread[W: DType, //](prm: WPtr[W], spec: IPtr, ws: WPtr[W], xb: Int, piece: Int, x_bar: WPtr[W]):
    """The gradient ws[xb ..] in a piece's b, 2c and 3d, added to the path's own."""
    var c = cp(spec, CP_C)
    if cp(spec, CP_LINEAR) != 0:
        var wide = prm[unsafe_offset=cp(spec, CP_WIDTHS) + piece]
        for j in range(c):
            var part = oq(ws[unsafe_offset=xb + j], wide)
            var low = piece * c + j
            x_bar[unsafe_offset=low] = os(x_bar[unsafe_offset=low], part)
            x_bar[unsafe_offset=low + c] = oa(x_bar[unsafe_offset=low + c], part)
        return
    var at = (4 * piece + 1) * c
    for e in range(3 * c):
        x_bar[unsafe_offset=at + e] = oa(x_bar[unsafe_offset=at + e], ws[unsafe_offset=xb + e])


@always_inline
def _stage_state[W: DType, //](kept: WPtr[W], ws: WPtr[W], dst: Int, n: Int, h: Scalar[W], i: Int, acc: Scalar[W]):
    ws[unsafe_offset=dst + i] = ofma(h, acc, kept[unsafe_offset=R_LEN + i])


def _step_back[W: DType, //, M: Int, ASKS: Bool](prm: WPtr[W], spec: IPtr, ws: WPtr[W], kept: WPtr[W], x: WPtr[W], given: WPtr[W],
                                                 x_bar: WPtr[W]) -> Bool:
    """The kept step backward: CP_AT_LAM, the gradient in its end, becomes that in its start. False: the tape did not answer it, and the
    trajectory stands where it stood."""
    comptime PAIR = M != CDE_FIXED
    var n = cp(spec, CP_N)
    var k = cp(spec, CP_K)
    var stages = cp(spec, CP_STAGES)
    var tab = cp(spec, CP_PB) + 2 * n
    var h = kept[unsafe_offset=R_H]
    var start = kept[unsafe_offset=R_START]
    var end = kept[unsafe_offset=R_END]
    var fresh = word_int(kept[unsafe_offset=R_FRESH]) != 0
    var piece = word_int(kept[unsafe_offset=R_PIECE])
    var answer = word_int(kept[unsafe_offset=R_ANSWER]) - 1
    var slopes = kept.unsafe_offset(R_LEN + n)
    var lam = cp(spec, CP_AT_LAM)
    var carry = cp(spec, CP_AT_CARRY)
    var new = cp(spec, CP_AT_NEW)
    var bars = cp(spec, CP_AT_BARS)
    var state = cp(spec, CP_AT_X)
    var zb = cp(spec, CP_AT_ZB)
    var theta = cp(spec, CP_AT_THETA)
    if piece != word_int(ws[unsafe_offset=W_PIECE]):
        cd_piece[W](prm, spec, x, ws, piece)
    comptime if ASKS:
        for e in range(k):
            ws[unsafe_offset=cp(spec, CP_AT_BEFORE) + e] = ws[unsafe_offset=theta + e]
    cd_zero(ws, cp(spec, CP_AT_XB), 3 * cp(spec, CP_C))
    cd_zero(ws, bars, cp(spec, CP_ROWS) * n)
    for i in range(n):
        var own = ws[unsafe_offset=lam + i]
        ws[unsafe_offset=new + i] = oa(own, given[unsafe_offset=answer * n + i]) if answer >= 0 else own
        comptime if PAIR:
            ws[unsafe_offset=bars + stages * n + i] = ws[unsafe_offset=carry + i]
    var passes = False  # the first slope's gradient belongs to the step before
    for turn in range(stages + (1 if PAIR else 0)):  # small-loop(the slopes, the last first)
        var s = stages - turn - (0 if PAIR else 1)
        var last = s == stages  # (a pair's slope at the step's end, whose state is the end itself)
        if not last and turn == (1 if PAIR else 0):  # the whole gradient in the end goes through b
            for j in range(stages):
                var w = om(h, cd_b[M, W](prm, tab, j))
                for i in range(n):
                    var cell = bars + j * n + i
                    ws[unsafe_offset=cell] = ofma(w, ws[unsafe_offset=new + i], ws[unsafe_offset=cell])
        if PAIR and s == 0 and not fresh:
            passes = True
            break
        var ts = end
        if not last:
            ts = ofma(cd_c[M, W](prm, tab, s), h, start) if s > 0 else start
        for i in range(n):
            var acc = Scalar[W](0)
            for j in range(s):
                var part = cd_b[M, W](prm, tab, j) if last else cd_a[M, W](prm, tab, s, j)
                acc = ofma(part, slopes[unsafe_offset=j * n + i], acc)
            _stage_state(kept, ws, state, n, h, i, acc)
        cd_slope_back[ASKS, False](prm, spec, ws, ts, state, bars + s * n, 0)
        _add(ws, zb, new, n)
        if last:
            continue
        for j in range(s):
            var w = om(h, cd_a[M, W](prm, tab, s, j))
            for i in range(n):
                var cell = bars + j * n + i
                ws[unsafe_offset=cell] = ofma(w, ws[unsafe_offset=zb + i], ws[unsafe_offset=cell])
    comptime if ASKS:
        if step_asked(rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK)))):
            for e in range(k):
                ws[unsafe_offset=theta + e] = ws[unsafe_offset=cp(spec, CP_AT_BEFORE) + e]
            return False
    for i in range(n):
        ws[unsafe_offset=lam + i] = ws[unsafe_offset=new + i]
        ws[unsafe_offset=carry + i] = ws[unsafe_offset=bars + i] if passes else Scalar[W](0)
    if cp(spec, CP_X_BAR) != 0:
        cd_spread(prm, spec, ws, cp(spec, CP_AT_XB), piece, x_bar)
    return True


def cd_pull[W: DType, //, M: Int, ASKS: Bool](x: WPtr[W], prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, kept: WPtr[W], given: WPtr[W],
                                              z0_bar: WPtr[W], args_bar: WPtr[W], x_bar: WPtr[W], start: Bool, which: Int, tapes: Int):
    """The next CP_LAUNCH steps backward of a trajectory that `cd_solve` ended with its steps kept. `given`: the gradient in its states at the
    answer's times, (CP_NT, n); z0_bar (n), args_bar and x_bar (CP_X_WORDS, written where CP_X_BAR) are the trajectory's own. A
    trajectory that failed has no gradient: NaN."""
    var n = cp(spec, CP_N)
    var k = cp(spec, CP_K)
    var theta = cp(spec, CP_AT_THETA)
    var path_words = cp(spec, CP_X_WORDS) if cp(spec, CP_X_BAR) != 0 else 0
    comptime if ASKS:
        var ask = rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK)))
        step_run_begins(ask, cp(spec, CP_ASKS), tapes, which, cp(spec, CP_ASK_ROWS), cp(spec, CP_ASK_D), cp(spec, CP_ASK_ROOM), start)
        step_report(ask, iw.unsafe_offset(CI_REPORT))  # (what a run that takes no step reports)
    if start:
        var failed = Int(iw[unsafe_offset=CI_STATE]) == CD_FAILED
        var fill = unan[W]() if failed else Scalar[W](0)
        for e in range(path_words):
            x_bar[unsafe_offset=e] = fill
        if failed:
            for i in range(n):
                z0_bar[unsafe_offset=i] = fill
            for e in range(k):
                args_bar[unsafe_offset=e] = fill
            iw[unsafe_offset=CI_STATE] = Int32(CD_PULLED)
            return
        cd_zero(ws, cp(spec, CP_AT_LAM), n)
        cd_zero(ws, cp(spec, CP_AT_CARRY), n)
        cd_zero(ws, theta, k)
        ws[unsafe_offset=W_PIECE] = stepper_int[W](1 << 30)  # (no piece's number: the first step loads its own)
        iw[unsafe_offset=CI_ROW] = iw[unsafe_offset=CI_TAKEN] - Int32(1)
    if Int(iw[unsafe_offset=CI_STATE]) == CD_PULLED:
        return
    var row = Int(iw[unsafe_offset=CI_ROW])
    var wide = cd_row_words(n, cp(spec, CP_ROWS))
    for _ in range(cp(spec, CP_LAUNCH)):  # driver-loop: over the steps of one launch
        if row < 0:
            break
        if not _step_back[M, ASKS](prm, spec, ws, kept.unsafe_offset(row * wide), x, given, x_bar):
            break
        comptime if ASKS:
            step_taken(rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK))))
        row -= 1
    iw[unsafe_offset=CI_ROW] = Int32(row)
    comptime if ASKS:
        step_report(rebind[FPtr](ws.unsafe_offset(cp(spec, CP_AT_ASK))), iw.unsafe_offset(CI_REPORT))
    if row >= 0:
        return
    for i in range(n):  # (the first time of the answer is the start)
        z0_bar[unsafe_offset=i] = oa(ws[unsafe_offset=cp(spec, CP_AT_LAM) + i], given[unsafe_offset=i])
    for e in range(k):
        args_bar[unsafe_offset=e] = ws[unsafe_offset=theta + e]
    iw[unsafe_offset=CI_STATE] = Int32(CD_PULLED)
