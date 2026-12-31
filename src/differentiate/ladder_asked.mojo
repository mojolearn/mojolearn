# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE ITERATION OF scipy.differentiate FOR A PROGRAM THAT CALLS THE LIBRARY (lane w1256, 2026-12-31; docs/plans/SCIENTIFIC_COMPOSITION.md
part (g)): differentiate/ladder_body.mojo's, stopped at each evaluation. That body runs all its iterations in one thread; here a unit is a
STATE between two evaluations, and a round is two launches with a replay between (optimize/points_asked_run.mojo):

  dl_ask    the unit's next point into its words, or nothing where it has ended (the first round opens the unit)
  dl_take   the point's values into the rings, the estimate where they complete an iteration, and the place of the next point

THE SAME NUMBERS in the same order: the points (`dq_moved`), the estimates (`dq_slope`), the three tests (`_verdict`), the counts and what is
published are the other body's functions; what is written again here is the order they are called in, which one thread there holds in
its loops' counters. A Hessian's unit is the iteration inside the iteration, so it has two sets of counters.

THE UNIT'S WORDS are differentiate/words.mojo's, then LA_LEN counters from DQ_WORDS on. No launch, no allocation, no state."""
from core.d64_words import D64_NAN, D64_ZERO, dabs, dadd, dsub
from differentiate.ladder_body import _published, _step, _verdict, dq_inputs
from differentiate.stencil import dq_moved, dq_slope
from differentiate.words import (
    DK_ELEMENTS, DK_JACOBIAN, DK_WHOLE, DQ_AT_BASE, DQ_AT_DF, DQ_AT_ERROR, DQ_AT_MARK, DQ_AT_MIDDLE, DQ_AT_NFEV, DQ_AT_NIT, DQ_AT_OUTER,
    DQ_AT_RING, DQ_AT_SIDE, DQ_AT_STEP, DQ_D, DQ_GIVES_X, DQ_HALF, DQ_KIND, DQ_M, DQ_MAXITER, DQ_MOVED, DQ_OUT, DQ_PLAN, DQ_POINTS, DQ_WORDS,
    MARK_BROKEN, MARK_LIMIT, MARK_RUNNING, PB, PI, PR_ATOL, PR_INNER, PR_RTOL, PW, ROW_PICK, ROW_STEP, SIDE_CENTRAL, dq, dq_pair, dq_place,
)
from optimize.points_asked_cells import EV_ASK, EV_TAKE, pa_begin, pa_forward

# ---- the counters (whole numbers but for the four named)
comptime LA_GOES = 0       # 1: the unit asks on
comptime LA_POINT = 1      # the place of the point asked: 0 is x itself, g + 1 the stencil's point g
comptime LA_ITERATION = 2  # the iterations ended
comptime LA_COUNT = 3      # the evaluations
comptime LO_POINT = 4      # the same three of a Hessian's outer iteration
comptime LO_ITERATION = 5
comptime LO_COUNT = 6
comptime LO_X = 7          # numbers: the outer input where it stands, the inner derivative there, the estimate and its error
comptime LO_MIDDLE = 8
comptime LO_VALUE = 9
comptime LO_ERROR = 10
comptime LA_LEN = 11


@always_inline
def _count(at: PW, word: Int) -> Int:
    return Int(at[unsafe_offset=word])


@always_inline
def _open(spec: PI, ws: PW, at: PW):
    """An iteration begins (`dq_ladder`'s first statements)."""
    for t in range(dq(spec, DQ_OUT)):  # the values followed
        ws[unsafe_offset=dq(spec, DQ_AT_DF) + t] = D64_NAN
        ws[unsafe_offset=dq(spec, DQ_AT_ERROR) + t] = D64_NAN
        ws[unsafe_offset=dq(spec, DQ_AT_MARK) + t] = UInt64(MARK_RUNNING)
    at[unsafe_offset=LA_POINT] = UInt64(0)
    at[unsafe_offset=LA_ITERATION] = UInt64(0)
    at[unsafe_offset=LA_COUNT] = UInt64(0)


@always_inline
def _ahead(spec: PI, at: PW, point: Int, iteration: Int) -> Bool:
    """The counters moved past the point just read; whether it was the last of its iteration (`iteration`: the iterations ended before)."""
    var place = _count(at, point)
    at[unsafe_offset=point] = UInt64(place + 1)
    return place == 2 * iteration + 2 * dq(spec, DQ_HALF)


@always_inline
def _outer_point(prm: PW, spec: PI, step: PW, ws: PW, at: PW, b: Int, i: Int):
    """The outer stencil's next place of input i."""
    var g = _count(at, LO_POINT) - 1
    var h = step[unsafe_offset=dq_place(spec, ROW_STEP, i * dq(spec, DQ_POINTS) + b)]
    var x = at[unsafe_offset=LO_X]
    ws[unsafe_offset=dq(spec, DQ_AT_BASE) + i] = dadd(x, dq_moved(prm, spec, SIDE_CENTRAL, g, h)) if g >= 0 else x


@always_inline
def _moves[HESSIAN: Bool](spec: PI, u: Int, mut b: Int, mut i: Int, mut j: Int) -> Int:
    """The first input a unit moves; of a Hessian its point and its pair too."""
    comptime if HESSIAN:
        var points = dq(spec, DQ_POINTS)
        b = u % points
        dq_pair(dq(spec, DQ_M), u // points, i, j)
        return j
    else:
        return u // dq(spec, DQ_POINTS) if dq(spec, DQ_KIND) == DK_JACOBIAN else 0


@always_inline
def dl_ask[HESSIAN: Bool](u: Int, prm: PW, spec: PI, x: PW, args: PW, step: PW, side: PW, ws: PW, start: Bool):
    """The asking pass of unit u (module note)."""
    var plan = prm.unsafe_offset(dq(spec, DQ_PLAN))
    var at = ws.unsafe_offset(dq(spec, DQ_WORDS))
    pa_begin[DType.uint64](plan, ws, 1)
    var b = 0
    var i = 0
    var j = 0
    var first = _moves[HESSIAN](spec, u, b, i, j)
    var base = ws.unsafe_offset(dq(spec, DQ_AT_BASE))
    if start:
        dq_inputs(spec, x, args, u, base)
        _open(spec, ws, at)
        at[unsafe_offset=LA_GOES] = UInt64(1)
        comptime if HESSIAN:
            ws[unsafe_offset=dq(spec, DQ_AT_SIDE)] = UInt64(SIDE_CENTRAL)
            ws[unsafe_offset=dq(spec, DQ_AT_STEP)] = step[unsafe_offset=dq_place(spec, ROW_STEP, j * dq(spec, DQ_POINTS) + b)]
            at[unsafe_offset=LO_POINT] = UInt64(0)
            at[unsafe_offset=LO_ITERATION] = UInt64(0)
            at[unsafe_offset=LO_COUNT] = UInt64(0)
            at[unsafe_offset=LO_X] = base[unsafe_offset=i]
            at[unsafe_offset=LO_MIDDLE] = D64_ZERO
            at[unsafe_offset=LO_VALUE] = D64_NAN
            at[unsafe_offset=LO_ERROR] = D64_NAN
        else:
            for k in range(dq(spec, DQ_MOVED)):  # the inputs moved
                _step(spec, step, side, k if dq(spec, DQ_KIND) == DK_WHOLE else u, ws, k)
    if _count(at, LA_GOES) == 0:
        return
    for k in range(dq(spec, DQ_D)):  # the program's inputs
        ws[unsafe_offset=k] = base[unsafe_offset=k]
    var g = _count(at, LA_POINT) - 1
    if g >= 0:
        for k in range(dq(spec, DQ_MOVED)):  # the inputs moved
            var moved = dq_moved(prm, spec, _count(ws, dq(spec, DQ_AT_SIDE) + k), g, ws[unsafe_offset=dq(spec, DQ_AT_STEP) + k])
            ws[unsafe_offset=first + k] = dadd(base[unsafe_offset=first + k], moved)
    pa_forward[EV_ASK, DType.uint64](plan, ws, 0)


@always_inline
def _estimates(prm: PW, spec: PI, ws: PW, at: PW, first: Int, rtol: UInt64) -> Int:
    """The iteration that has its values: every value's estimate and how it stands (`dq_ladder`'s); how many go on."""
    var n = _count(at, LA_ITERATION) + 1
    at[unsafe_offset=LA_ITERATION] = UInt64(n)
    var ring = 2 * dq(spec, DQ_HALF)
    var alive = 0
    for t in range(dq(spec, DQ_OUT)):  # the values followed
        var held = dq(spec, DQ_AT_MARK) + t
        if _count(ws, held) != MARK_RUNNING:
            continue
        var k = t if dq(spec, DQ_MOVED) > 1 else 0
        var slope = ws.unsafe_offset(dq(spec, DQ_AT_DF) + t)
        var gap = ws.unsafe_offset(dq(spec, DQ_AT_ERROR) + t)
        var value = dq_slope(prm, spec, ws.unsafe_offset(dq(spec, DQ_AT_RING) + t * ring), ws[unsafe_offset=dq(spec, DQ_AT_MIDDLE) + t],
                             _count(ws, dq(spec, DQ_AT_SIDE) + k), ws[unsafe_offset=dq(spec, DQ_AT_STEP) + k], n - 1)
        var error = dabs(dsub(value, slope[unsafe_offset=0]))
        var mark = _verdict(value, error, gap[unsafe_offset=0], ws[unsafe_offset=dq(spec, DQ_AT_BASE) + first + k], prm[unsafe_offset=PR_ATOL],
                            rtol)
        if mark == MARK_RUNNING:
            alive += 1
            if n == dq(spec, DQ_MAXITER):
                mark = MARK_LIMIT
        slope[unsafe_offset=0] = value if mark != MARK_BROKEN else D64_NAN
        gap[unsafe_offset=0] = error
        ws[unsafe_offset=held] = UInt64(mark)
        ws[unsafe_offset=dq(spec, DQ_AT_NIT) + t] = UInt64(n)
        ws[unsafe_offset=dq(spec, DQ_AT_NFEV) + t] = at[unsafe_offset=LA_COUNT]
    return 0 if n == dq(spec, DQ_MAXITER) else alive


@always_inline
def _outer_estimate(prm: PW, spec: PI, step: PW, ws: PW, at: PW, b: Int, i: Int) -> Bool:
    """The inner derivative that has ended, read by the outer iteration (`dq_second`'s statements); whether that has ended too, its answer
    then where the inner one's stood."""
    var g = _count(at, LO_POINT) - 1
    var ring = 2 * dq(spec, DQ_HALF)
    var outer = ws.unsafe_offset(dq(spec, DQ_AT_OUTER))
    if g < 0:
        at[unsafe_offset=LO_MIDDLE] = ws[unsafe_offset=dq(spec, DQ_AT_DF)]
    else:
        outer[unsafe_offset=g % ring] = ws[unsafe_offset=dq(spec, DQ_AT_DF)]
    at[unsafe_offset=LO_COUNT] = UInt64(_count(at, LO_COUNT) + _count(ws, dq(spec, DQ_AT_NFEV)))
    var n = _count(at, LO_ITERATION)
    if not _ahead(spec, at, LO_POINT, n):
        return False
    n += 1
    at[unsafe_offset=LO_ITERATION] = UInt64(n)
    var h = step[unsafe_offset=dq_place(spec, ROW_STEP, i * dq(spec, DQ_POINTS) + b)]
    var value = dq_slope(prm, spec, outer, at[unsafe_offset=LO_MIDDLE], SIDE_CENTRAL, h, n - 1)
    var error = dabs(dsub(value, at[unsafe_offset=LO_VALUE]))
    var mark = _verdict(value, error, at[unsafe_offset=LO_ERROR], at[unsafe_offset=LO_X], prm[unsafe_offset=PR_ATOL], prm[unsafe_offset=PR_RTOL])
    at[unsafe_offset=LO_VALUE] = value
    at[unsafe_offset=LO_ERROR] = error
    if mark == MARK_RUNNING and n == dq(spec, DQ_MAXITER):
        mark = MARK_LIMIT
    if mark == MARK_RUNNING:
        return False
    ws[unsafe_offset=dq(spec, DQ_AT_DF)] = value if mark != MARK_BROKEN else D64_NAN
    ws[unsafe_offset=dq(spec, DQ_AT_ERROR)] = error
    ws[unsafe_offset=dq(spec, DQ_AT_MARK)] = UInt64(mark)
    ws[unsafe_offset=dq(spec, DQ_AT_NIT)] = UInt64(n)
    ws[unsafe_offset=dq(spec, DQ_AT_NFEV)] = at[unsafe_offset=LO_COUNT]
    return True


@always_inline
def dl_take[HESSIAN: Bool](u: Int, prm: PW, spec: PI, step: PW, ws: PW) -> Bool:
    """The second pass of unit u: whether it asks on (module note)."""
    var at = ws.unsafe_offset(dq(spec, DQ_WORDS))
    if _count(at, LA_GOES) == 0:
        return False
    var b = 0
    var i = 0
    var j = 0
    var first = _moves[HESSIAN](spec, u, b, i, j)
    pa_forward[EV_TAKE, DType.uint64](prm.unsafe_offset(dq(spec, DQ_PLAN)), ws, 0)
    var pick = 0
    comptime if not HESSIAN:
        if dq(spec, DQ_KIND) == DK_ELEMENTS:
            pick = dq_place(spec, ROW_PICK, u)
    var values = ws.unsafe_offset(dq(spec, DQ_D) + pick)  # (behind the inputs: optimize/points_asked_cells.mojo)
    var ring = 2 * dq(spec, DQ_HALF)
    var g = _count(at, LA_POINT) - 1
    for t in range(dq(spec, DQ_OUT)):  # the values followed
        if g < 0:
            ws[unsafe_offset=dq(spec, DQ_AT_MIDDLE) + t] = values[unsafe_offset=t]
        else:
            ws[unsafe_offset=dq(spec, DQ_AT_RING) + t * ring + g % ring] = values[unsafe_offset=t]
    at[unsafe_offset=LA_COUNT] = UInt64(_count(at, LA_COUNT) + 1)
    if not _ahead(spec, at, LA_POINT, _count(at, LA_ITERATION)):
        return True
    var goes = _estimates(prm, spec, ws, at, first, prm[unsafe_offset=PR_INNER if HESSIAN else PR_RTOL]) > 0
    comptime if HESSIAN:
        if not goes:
            if not _outer_estimate(prm, spec, step, ws, at, b, i):
                _outer_point(prm, spec, step, ws, at, b, i)
                _open(spec, ws, at)
                goes = True
    if not goes:
        at[unsafe_offset=LA_GOES] = UInt64(0)
    return goes


@always_inline
def dl_publish[HESSIAN: Bool](u: Int, spec: PI, ws: PW, df: PW, error: PW, status: PI, nit: PI, nfev: PI, success: PB, given_x: PW):
    """Unit u's elements of the answer, once it has ended (`dq_unit`'s last statements)."""
    comptime if HESSIAN:
        var b = 0
        var i = 0
        var j = 0
        _ = _moves[True](spec, u, b, i, j)
        var m = dq(spec, DQ_M)
        var points = dq(spec, DQ_POINTS)
        _published[False](spec, ws, 0, (i * m + j) * points + b, df, error, status, nit, nfev, success)
        if i != j:  # (the two derivatives are one number)
            _published[False](spec, ws, 0, (j * m + i) * points + b, df, error, status, nit, nfev, success)
    else:
        var kind = dq(spec, DQ_KIND)
        var whole = kind == DK_WHOLE
        var first = u // dq(spec, DQ_POINTS) if kind == DK_JACOBIAN else 0
        var apart = 1 if whole else dq(spec, DQ_M) * dq(spec, DQ_POINTS)
        for t in range(dq(spec, DQ_OUT)):  # the values followed
            var e = u + t * apart
            _published[True](spec, ws, t, e, df, error, status, nit, nfev, success)
            if dq(spec, DQ_GIVES_X) != 0:
                given_x[unsafe_offset=e] = ws[unsafe_offset=dq(spec, DQ_AT_BASE) + first + (t if whole else 0)]
