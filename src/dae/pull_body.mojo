# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE STEPS OF A SOLVE TAKEN BACKWARD: the discrete adjoint of BDF and Radau IIA on F(t, y, y') = 0, from the rows that
dae/stepper.mojo keeps (KEPT). Exact for the steps taken, their lengths and orders held, to the tolerance of the forward pass's
Newton iterations; docs/families/dae.md has the derivation.

AN IMPLICIT STEP'S ADJOINT is one linear solve with the transposed iteration matrix, made at the step's own solution:
  BDF, order k, c = h / alpha_k. The state between two steps is the backward differences D_0 .. D_k; the step rescales them to its
  length (D' = (R U)^T D), solves F(t, sum D' + d, (sum gamma_l D'_l / alpha_k + d) / c) = 0 for d, and adds d up the rows. Backward:
  db = the sum of the rows' gradients; (M + c J)^T mu = c db; row l gets the sum of the gradients of rows 0 .. l, less J^T mu, less
  gamma_l / h M^T mu; then R U.
  Radau. F(t_s, y + Z_s, (A^-1 Z)_s / h) = 0 for the three stages: (h dG/dZ)^T mu = h Zb, a system of 3 n; the start's gradient
  is the end's less the stages' J^T mu.
In both, args lose (dF/dargs)^T mu. An answered time inside a step enters through the interpolant's weights.

THE START: the gradient in the consistent pair, taken to what the caller gave by dae/start_body.mojo.

THE WORD W (lane w1467) of the kept rows, the given gradient, the workspace and the answers is the forward pass's: float32, or a float64 as its 64
bits (dae/system.mojo). A replayed pass (ASKS below) is float32's.

A state's rows come in chunks, the last first; what the backward pass holds between two of them is in its workspace. One thread;
the caller's words only; no state.

ASKS (a compile-time word; lane w1265): the programs call functions of the library, and their derivatives are pulls between the runs of a step
(dae/system.mojo's note, optimize/asked_stepper.mojo THE BACKWARD PASS). A step's gradients are kept before it and put back where it asked what
its tape does not answer; the start's own backward is run whole, from what the steps left. A round reads again the asks of one step, at
most the derivatives at three stages (n pulls each) and a pull a program a stage."""
from core.lu_inverse import lu_solve
from core.width_words import ueq, ugt, unan, uneg
from dae.start_body import SB_S, SB_Y, dae_back_words, dae_start_back, dae_start_words
from dae.stepper import (
    DK_HEAD, DK_NEXT, DK_OLD, DK_ORDER, DK_PRIOR, dae_kept_words, dae_radau_rate, dae_stage_slope,
)
from dae.system import dae_evaluate, dae_load_args, dae_matrices, dae_pull, dae_scratch_head
from optimize.asked_step_cells import (  # lane w1265: read by the instances with ASKS alone
    SR_LEN, step_asked, step_copy, step_report, step_run_begins, step_saved_at, step_taken,
)
from optimize.words import (
    IC_DIR, IV_ASKS, IV_ASK_POINT, IV_ASK_ROOM, IV_ASK_ROWS, IV_COUNT, IV_FUN_SLOTS, IV_N, IV_NARGS, IV_NT, IV_RECORD, IV_TIMES,
)
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_METHOD_BDF
from pkpd.implicit_coefficients import (
    _bdf_alpha, _bdf_gamma, _compute_r, _radau_c, RX_P00, RX_P01, RX_P02, RX_P10, RX_P11, RX_P12, RX_P20, RX_P21, RX_P22,
)
from pkpd.width_steps import WPtr, oa, ocount, ofma, oint, om, onum, oq, os

comptime _ROWS = 8        # the differences' gradients: rows 0 .. 6 are used
comptime _TURNS = 72      # two 6 x 6 matrices of a rescaling

comptime PI_NEXT = 0      # the answered time whose gradient comes next
comptime PI_PIVOTS = 1


@fieldwise_init
struct _Pull(Copyable, Movable):
    """Where the backward pass's workspace holds what, behind the start's own places (dae/start_body.mojo), whose pair, J and
    scratch it uses."""

    var n: Int
    var k: Int
    var j: Int      # J; M is the scratch's head
    var r: Int
    var theta: Int  # args' gradient, and behind it what the start's own backward takes (`dae_back_words`)
    var bars: Int   # _ROWS x n: the gradients in the differences, or row 0 the gradient in the state
    var next: Int   # the same, being made
    var mu: Int     # 3 n
    var y_bar: Int
    var s_bar: Int
    var turns: Int
    var a: Int      # the transposed iteration matrix
    var words: Int


@always_inline
def _pull_places(method: Int, spec: IPtr) -> _Pull:
    var n = Int(spec[unsafe_offset=IV_N])
    var k = Int(spec[unsafe_offset=IV_NARGS])
    var whole = dae_start_words(spec)
    var r = whole - Int(spec[unsafe_offset=IV_FUN_SLOTS]) - dae_scratch_head(n)
    var bars = whole + dae_back_words(spec)
    var next = bars + _ROWS * n
    var mu = next + _ROWS * n
    var turns = mu + 5 * n
    var a = turns + _TURNS
    var m = n if method == PK_METHOD_BDF else 3 * n
    return _Pull(n, k, r - 4 * n * n, r, whole, bars, next, mu, mu + 3 * n, mu + 4 * n, turns, a, a + m * m)


@always_inline
def dae_pull_words(method: Int, spec: IPtr) -> Int:
    return _pull_places(method, spec).words


@always_inline
def dae_pull_ints(n: Int) -> Int:
    return PI_PIVOTS + 3 * n


def dae_pull_begin[IMPLICIT: Bool, M: Int, ASKS: Bool = False, W: DType = DType.float32](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr):
    """Before a state's last rows: every gradient 0."""
    var P = _pull_places(M, spec)
    for e in range(P.k):
        ws[unsafe_offset=P.theta + e] = oint[W](0)
    for e in range(_ROWS * P.n):
        ws[unsafe_offset=P.bars + e] = oint[W](0)
    iw[unsafe_offset=PI_NEXT] = spec[unsafe_offset=IV_NT] - Int32(1)
    comptime if not ASKS:  # (a replayed program's points hold them)
        dae_load_args[IMPLICIT, W](prm, spec, P.n, ws, P.r)


#: a state's int32 words of a replayed backward pass: the steps of the chunk that are done, then the report of the run
comptime DAE_BACK_INTS = 1 + SR_LEN


@always_inline
def dae_back_saved_words(n: Int, nargs: Int) -> Int:
    """What a step backward changes and the next one reads: the differences' gradients and args' (module note, ASKS)."""
    return _ROWS * n + nargs


@always_inline
def _back_begins(method: Int, spec: IPtr, ws: FPtr, which: Int, start: Bool) -> FPtr:
    """A run of a round of the backward pass: its asking scratch."""
    var n = Int(spec[unsafe_offset=IV_N])
    var scr = ws.unsafe_offset(_pull_places(method, spec).r + dae_scratch_head(n))
    step_run_begins(scr, Int(spec[unsafe_offset=IV_ASKS]), Int(spec[unsafe_offset=IV_COUNT]), which,
                    Int(spec[unsafe_offset=IV_ASK_ROWS]), Int(spec[unsafe_offset=IV_ASK_POINT]), Int(spec[unsafe_offset=IV_ASK_ROOM]), start)
    return scr


@always_inline
def _back_kept(P: _Pull, spec: IPtr, ws: FPtr, scr: FPtr, back: Bool):
    """The words of `dae_back_saved_words` into the place the forward pass keeps its steps in, or (`back`) from there."""
    var saved = scr.unsafe_offset(step_saved_at(Int(spec[unsafe_offset=IV_ASK_POINT]), Int(spec[unsafe_offset=IV_ASK_ROOM])))
    var rows = ws.unsafe_offset(P.bars)
    var args = ws.unsafe_offset(P.theta)
    if back:
        step_copy(saved, rows, _ROWS * P.n)
        step_copy(saved.unsafe_offset(_ROWS * P.n), args, P.k)
    else:
        step_copy(rows, saved, _ROWS * P.n)
        step_copy(args, saved.unsafe_offset(_ROWS * P.n), P.k)


def dae_pull_rows_asked[IMPLICIT: Bool, M: Int](prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, rows: FPtr, steps: Int, given: FPtr, told: IPtr,
                                                which: Int, start: Bool):
    """`dae_pull_rows` of one chunk for programs that call the library: one run of a round, a step at a time until one asks what
    state `which`'s tape does not answer: that step is put back (module note, ASKS). `told`: DAE_BACK_INTS words, kept from run to
    run of the chunk."""
    var P = _pull_places(M, spec)
    var scr = _back_begins(M, spec, ws, which, start)
    if start:
        told[unsafe_offset=0] = Int32(0)
    var done = Int(told[unsafe_offset=0])
    while done < steps:  # driver-loop: over the steps of one run, backward
        var next = iw[unsafe_offset=PI_NEXT]
        _back_kept(P, spec, ws, scr, False)
        dae_pull_rows[IMPLICIT, M, True](prm, spec, ws, iw, rows, steps - done, given)
        if step_asked(scr):
            _back_kept(P, spec, ws, scr, True)
            iw[unsafe_offset=PI_NEXT] = next
            break
        step_taken(scr)
        done += 1
    told[unsafe_offset=0] = Int32(done)
    step_report(scr, told.unsafe_offset(1))


def dae_pull_end_asked[IMPLICIT: Bool, M: Int](prm: FPtr, spec: IPtr, ws: FPtr, iw: IPtr, pair: FPtr, y0: FPtr, yp0: FPtr, guessed: Bool,
                                               given: FPtr, whole: Bool, y_bar: FPtr, yp_bar: FPtr, args_bar: FPtr, told: IPtr, which: Int,
                                               start: Bool):
    """`dae_pull_end` for programs that call the library: one run of a round; its answers stand once a run asked nothing."""
    var P = _pull_places(M, spec)
    var scr = _back_begins(M, spec, ws, which, start)
    _back_kept(P, spec, ws, scr, False)
    dae_pull_end[IMPLICIT, M, True](prm, spec, ws, iw, pair, y0, yp0, guessed, given, whole, y_bar, yp_bar, args_bar)
    if step_asked(scr):
        _back_kept(P, spec, ws, scr, True)
    step_report(scr, told.unsafe_offset(1))


@always_inline
def _add[W: DType, //](ws: WPtr[W], at: Int, weight: Scalar[W], given: WPtr[W], m: Int, j: Int, n: Int):
    """weight times the gradient given at answered time j, added to ws[at ..]."""
    for i in range(n):
        ws[unsafe_offset=at + i] = ofma(weight, given[unsafe_offset=i * m + j], ws[unsafe_offset=at + i])


def _solved[W: DType, //](ws: WPtr[W], iw: IPtr, a: Int, mu: Int, m: Int):
    """The system of m equations at ws[a ..], factored in place, its right-hand side ws[mu ..] replaced by the solution; NaN where it
    is singular."""
    if lu_solve(ws, a, ws, mu, m, iw, PI_PIVOTS, 1) != Int32(0):
        for e in range(m):
            ws[unsafe_offset=mu + e] = unan[W]()


def _bdf_back[IMPLICIT: Bool, ASKS: Bool, W: DType](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, P: _Pull, row: WPtr[W], h: Scalar[W]):
    """One step of BDF: P.bars, the gradients in the differences after it, become those in the differences before it, or for the first
    step rows 0 and 1 those in the start's state and slope."""
    var n = P.n
    var order = ocount(row[unsafe_offset=1 + n + DK_ORDER])
    var prior = row[unsafe_offset=1 + n + DK_PRIOR]
    var c = oq(h, _bdf_alpha[W](order))
    for i in range(n):
        ws[unsafe_offset=SB_Y * n + i] = row[unsafe_offset=1 + i]
        ws[unsafe_offset=SB_S * n + i] = row[unsafe_offset=1 + n + DK_HEAD + i]
    dae_evaluate[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, row[unsafe_offset=0], SB_Y * n, SB_S * n)
    dae_matrices[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, P.j)
    for k in range(n):
        for i in range(n):  # (M + c J)^T
            ws[unsafe_offset=P.a + i + k * n] = ofma(c, ws[unsafe_offset=P.j + k + i * n], ws[unsafe_offset=P.r + k + i * n])
    for i in range(n):
        var total = oint[W](0)
        for l in range(order + 2):
            total = oa(total, ws[unsafe_offset=P.bars + l * n + i])
        ws[unsafe_offset=P.mu + i] = om(c, total)
    _solved(ws, iw, P.a, P.mu, n)
    dae_pull[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, P.mu, P.y_bar, P.s_bar, P.theta)
    for i in range(n):
        var total = oint[W](0)
        for l in range(order + 1):
            total = oa(total, ws[unsafe_offset=P.bars + l * n + i])
            ws[unsafe_offset=P.next + l * n + i] = ofma(uneg(oq(_bdf_gamma[W](l), h)), ws[unsafe_offset=P.s_bar + i],
                                                        os(total, ws[unsafe_offset=P.y_bar + i]))
    for e in range(_ROWS * n):
        ws[unsafe_offset=P.bars + e] = oint[W](0)
    if ueq(prior, oint[W](0)):  # the first step, of order 1: D_0 = y, D_1 = h y'
        for i in range(n):
            ws[unsafe_offset=P.bars + i] = ws[unsafe_offset=P.next + i]
            ws[unsafe_offset=P.bars + n + i] = om(h, ws[unsafe_offset=P.next + n + i])
        return
    var factor = oq(h, prior)
    if ueq(factor, oint[W](1)):
        for e in range((order + 1) * n):
            ws[unsafe_offset=P.bars + e] = ws[unsafe_offset=P.next + e]
        return
    _compute_r(ws, P.turns, order, factor)
    _compute_r(ws, P.turns + 36, order, oint[W](1))
    for i in range(order + 1):
        for l in range(order + 1):
            var acc = oint[W](0)
            for e in range(order + 1):
                acc = ofma(ws[unsafe_offset=P.turns + i * 6 + e], ws[unsafe_offset=P.turns + 36 + e * 6 + l], acc)
            for u in range(n):  # D'_l has (R U)[i, l] of D_i: transposed
                ws[unsafe_offset=P.bars + i * n + u] = ofma(acc, ws[unsafe_offset=P.next + l * n + u], ws[unsafe_offset=P.bars + i * n + u])


@always_inline
def _stage[W: DType, //](ws: WPtr[W], P: _Pull, h: Scalar[W], row: WPtr[W], s: Int):
    """Stage s's state and slope at the pair's places; its increments are at P.next + n (three vectors)."""
    var n = P.n
    for i in range(n):
        ws[unsafe_offset=SB_Y * n + i] = oa(row[unsafe_offset=1 + n + DK_HEAD + i], ws[unsafe_offset=P.next + (1 + s) * n + i])
    dae_stage_slope(ws, P.next + n, n, s, h, SB_S * n)


def _radau_back[IMPLICIT: Bool, ASKS: Bool, W: DType](prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, P: _Pull, row: WPtr[W], h: Scalar[W]):
    """One step of Radau: row 0 of P.bars, the gradient in the step's end, becomes that in its start. Rows 1 to 3 hold what the
    answered times inside the step gave the stages, row 4 what they gave the start."""
    var n = P.n
    var m = 3 * n
    var before = row[unsafe_offset=1 + n + DK_OLD]
    for i in range(m):
        ws[unsafe_offset=P.next + n + i] = row[unsafe_offset=1 + n + DK_HEAD + n + i]
    for i in range(n):  # the end is the start and the last increment
        ws[unsafe_offset=P.bars + 3 * n + i] = oa(ws[unsafe_offset=P.bars + 3 * n + i], ws[unsafe_offset=P.bars + i])
        ws[unsafe_offset=P.bars + i] = oa(ws[unsafe_offset=P.bars + i], ws[unsafe_offset=P.bars + 4 * n + i])
    for i in range(m):
        ws[unsafe_offset=P.mu + i] = om(h, ws[unsafe_offset=P.bars + n + i])
    for s in range(3):
        _stage(ws, P, h, row, s)
        dae_evaluate[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, ofma(_radau_c[W](s), h, before), SB_Y * n, SB_S * n)
        dae_matrices[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, P.j)
        for e in range(3):
            var rate = dae_radau_rate[W](s, e)
            for q in range(n):
                for u in range(n):  # the transposed block (e, s): column q of it is stage s's equation q
                    var v = om(rate, ws[unsafe_offset=P.r + q + u * n])
                    if e == s:
                        v = ofma(h, ws[unsafe_offset=P.j + q + u * n], v)
                    ws[unsafe_offset=P.a + e * n + u + (s * n + q) * m] = v
    _solved(ws, iw, P.a, P.mu, m)
    for back in range(3):
        var s = 2 - back
        if back > 0:  # (the last stage's values stand in the scratch)
            _stage(ws, P, h, row, s)
            dae_evaluate[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, ofma(_radau_c[W](s), h, before), SB_Y * n, SB_S * n)
        dae_pull[IMPLICIT, ASKS, W](prm, spec, n, ws, P.r, SB_S * n, P.mu + s * n, P.y_bar, P.s_bar, P.theta)
        for i in range(n):
            ws[unsafe_offset=P.bars + i] = os(ws[unsafe_offset=P.bars + i], ws[unsafe_offset=P.y_bar + i])
    for e in range(n, 5 * n):
        ws[unsafe_offset=P.bars + e] = oint[W](0)


def _answered[M: Int, W: DType](ws: WPtr[W], P: _Pull, row: WPtr[W], tl: Scalar[W], tt: Scalar[W], h: Scalar[W], given: WPtr[W], m: Int, j: Int):
    """The gradient in the state answered at tt, inside the step that ended at tl, into the interpolant's parts."""
    var n = P.n
    comptime if M == PK_METHOD_BDF:
        _add(ws, P.bars, oint[W](1), given, m, j, n)
        if ueq(tt, tl):
            return
        var p = oint[W](1)
        for l in range(ocount(row[unsafe_offset=1 + n + DK_NEXT])):  # Newton's weights over t, t - h, ..
            var x = oq(os(tt, os(tl, om(h, oint[W](l)))), om(h, oint[W](1 + l)))
            p = om(p, x)
            _add(ws, P.bars + (1 + l) * n, p, given, m, j, n)
    else:
        if ueq(tt, tl):
            _add(ws, P.bars, oint[W](1), given, m, j, n)
            return
        var x = oq(os(tt, row[unsafe_offset=1 + n + DK_OLD]), h)
        _add(ws, P.bars + 4 * n, oint[W](1), given, m, j, n)
        _add(ws, P.bars + n, om(x, ofma(x, ofma(x, onum[W, RX_P02](), onum[W, RX_P01]()), onum[W, RX_P00]())), given, m, j, n)
        _add(ws, P.bars + 2 * n, om(x, ofma(x, ofma(x, onum[W, RX_P12](), onum[W, RX_P11]()), onum[W, RX_P10]())), given, m, j, n)
        _add(ws, P.bars + 3 * n, om(x, ofma(x, ofma(x, onum[W, RX_P22](), onum[W, RX_P21]()), onum[W, RX_P20]())), given, m, j, n)


def dae_pull_rows[IMPLICIT: Bool, M: Int, ASKS: Bool = False, W: DType = DType.float32](
    prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, rows: WPtr[W], steps: Int, given: WPtr[W]):
    """The steps of one chunk of a state's rows, the last first. `given`: the state's gradient, (n, IV_NT), a column a time: those
    at IV_TIMES or, with IV_RECORD, the start and the end of every step. ASKS: the last of them alone (`dae_pull_rows_asked`)."""
    var P = _pull_places(M, spec)
    var n = P.n
    var m = Int(spec[unsafe_offset=IV_NT])
    var stepwise = spec[unsafe_offset=IV_RECORD] != Int32(0)
    var times = prm.unsafe_offset(Int(spec[unsafe_offset=IV_TIMES]))
    var wide = 1 + n + dae_kept_words(M, n)
    var j = Int(iw[unsafe_offset=PI_NEXT])
    for back in range(_taken[ASKS](steps)):  # driver-loop: over the steps, backward
        var row = rows.unsafe_offset((steps - 1 - back) * wide)
        var tl = row[unsafe_offset=0]
        var before = row[unsafe_offset=1 + n + DK_OLD]
        var h = os(tl, before)
        if stepwise:
            _add(ws, P.bars, oint[W](1), given, m, j, n)
            j -= 1
        else:
            var first = ueq(row[unsafe_offset=1 + n + DK_PRIOR], oint[W](0))
            while j >= 0 and (first or ugt(times[unsafe_offset=j], before)):  # driver-loop: over the times inside the step
                _answered[M, W](ws, P, row, tl, times[unsafe_offset=j], h, given, m, j)
                j -= 1
        if ueq(row[unsafe_offset=1 + n + DK_ORDER], oint[W](0)):
            continue  # (an interval of length 0: the end is the start)
        comptime if M == PK_METHOD_BDF:
            _bdf_back[IMPLICIT, ASKS, W](prm, spec, ws, iw, P, row, h)
        else:
            _radau_back[IMPLICIT, ASKS, W](prm, spec, ws, iw, P, row, h)
    iw[unsafe_offset=PI_NEXT] = Int32(j)


@always_inline
def _taken[ASKS: Bool](steps: Int) -> Int:
    """The steps one call of `dae_pull_rows` takes."""
    comptime if ASKS:
        return min(steps, 1)
    else:
        return steps


def dae_pull_end[IMPLICIT: Bool, M: Int, ASKS: Bool = False, W: DType = DType.float32](
    prm: WPtr[W], spec: IPtr, ws: WPtr[W], iw: IPtr, pair: WPtr[W], y0: WPtr[W], yp0: WPtr[W], guessed: Bool, given: WPtr[W], whole: Bool,
    y_bar: WPtr[W], yp_bar: WPtr[W], args_bar: WPtr[W]):
    """After a state's first rows: its answers, the gradients in y0, y'0 and args. `pair`: the consistent start of `y0`, `yp0` and
    `guessed` (dae/start_body.mojo). `whole`: the integration reached its end; else they are NaN."""
    var P = _pull_places(M, spec)
    var n = P.n
    if not whole:
        for i in range(n):
            y_bar[unsafe_offset=i] = unan[W]()
            yp_bar[unsafe_offset=i] = unan[W]()
        for e in range(P.k):
            args_bar[unsafe_offset=e] = unan[W]()
        return
    if spec[unsafe_offset=IV_RECORD] != Int32(0):  # the first column is the start itself
        _add(ws, P.bars, oint[W](1), given, Int(spec[unsafe_offset=IV_NT]), 0, n)
    # the slope's gradient is in the solver's: the pair holds the program's y' (IC_DIR)
    var along = prm[unsafe_offset=IC_DIR]
    for i in range(n):
        y_bar[unsafe_offset=i] = ws[unsafe_offset=P.bars + i]
        yp_bar[unsafe_offset=i] = om(along, ws[unsafe_offset=P.bars + n + i])
    for e in range(P.k):
        args_bar[unsafe_offset=e] = ws[unsafe_offset=P.theta + e]
    dae_start_back[IMPLICIT, ASKS, W](prm, spec, ws, iw.unsafe_offset(PI_PIVOTS), pair, y0, yp0, guessed, y_bar, yp_bar, args_bar, P.k,
                                      P.theta)
