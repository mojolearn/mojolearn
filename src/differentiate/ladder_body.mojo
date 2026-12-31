# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ITERATION OF scipy.differentiate, one unit of it (differentiate/words.mojo): the estimate at a step h, then at h / c, h / c^2, .., each with two
new points, until the difference of two estimates is under atol + rtol |estimate|, or grows more than ten times (the cancellation of the
values has overtaken the stencil's error), or a value is not finite, or maxiter is reached. Every value a unit follows stops by
itself: that is SciPy's elementwise convergence, and an answer does not depend on what stands beside it in the call.

A UNIT RUNS ALL ITS ITERATIONS IN ONE THREAD, so a call is one launch and nothing is read back between two iterations: the state SciPy
compresses to the active elements is a word a value here. A Hessian's unit runs the iteration twice, one inside the other: the outer
stencil moves x_i, and its values are derivatives in x_j. There is one evaluation of the program in either form of the kernel.

THE PROGRAM is evaluated in binary64 (usermodel/eval.mojo over 64-bit words, as the quadrature functions run it): a difference of two values
loses the digits they share, and float32 has few to lose.

TANGENT: the value followed is the derivative of the program's value in one more input `along` (one forward sweep), which makes a Hessian's
gradient the Hessian of that derivative.

One thread; the caller's words only; no allocation, no state."""
from core.d64_words import D64, D64_INF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, dfrom_f32, dgt, disnan, dlt, dmul, dsub
from differentiate.stencil import dq_moved, dq_slope
from differentiate.words import (
    DK_ELEMENTS, DK_JACOBIAN, DK_WHOLE, DQ_ARGS, DQ_ARG_STEP, DQ_AT_BASE, DQ_AT_DF, DQ_AT_ERROR, DQ_AT_MARK, DQ_AT_MIDDLE, DQ_AT_NFEV,
    DQ_AT_NIT, DQ_AT_OUTER, DQ_AT_RING, DQ_AT_SIDE, DQ_AT_STEP, DQ_D, DQ_GIVES_X, DQ_HALF, DQ_KIND, DQ_M, DQ_MAXITER, DQ_MOVED, DQ_OUT,
    DQ_PLAN, DQ_POINTS, DQ_SLOTS, MARK_BROKEN, MARK_CONVERGED, MARK_LIMIT, MARK_RUNNING, MARK_WORSE, PB, PF, PI, PR_ATOL,
    PR_INNER, PR_RTOL, PW, ROW_ARGS, ROW_PICK, ROW_SIDE, ROW_STEP, ROW_X, SIDE_CENTRAL, SIDE_LEFT, SIDE_RIGHT, dq, dq_pair,
    dq_place,
)
from usermodel.eval import um_forward, um_header, um_ref, um_tangent
from usermodel.words import UH_OUT

comptime _TEN = D64(0x4024000000000000)


@always_inline
def _finite(x: D64) -> Bool:
    return dlt(dabs(x), D64_INF)


@always_inline
def _verdict(value: D64, error: D64, before: D64, x: D64, atol: D64, rtol: D64) -> Int:
    """How an estimate stands: SciPy's three tests in its order. A NaN error (the first estimate's) meets none but the second."""
    if dlt(error, dadd(atol, dmul(rtol, dabs(value)))):
        return MARK_CONVERGED
    if not (_finite(x) and _finite(value)):
        return MARK_BROKEN
    if dgt(error, dmul(before, _TEN)):
        return MARK_WORSE
    return MARK_RUNNING


@always_inline
def dq_inputs(spec: PI, x: PW, args: PW, u: Int, base: PW):
    """The inputs of the program at a unit's element or point."""
    if dq(spec, DQ_KIND) == DK_ELEMENTS:
        base[unsafe_offset=0] = x[unsafe_offset=dq_place(spec, ROW_X, u)]
        var own = dq_place(spec, ROW_ARGS, u)
        for k in range(dq(spec, DQ_D) - 1):  # the arrays of args
            base[unsafe_offset=1 + k] = args[unsafe_offset=k * dq(spec, DQ_ARG_STEP) + own]
        return
    var m = dq(spec, DQ_M)
    var points = dq(spec, DQ_POINTS)
    var b = u % points
    for k in range(m):  # the variables
        base[unsafe_offset=k] = x[unsafe_offset=k * points + b]
    for k in range(dq(spec, DQ_ARGS)):  # args' numbers
        base[unsafe_offset=m + k] = args[unsafe_offset=k]


@always_inline
def _side(direction: D64) -> Int:
    if dlt(direction, D64_ZERO):
        return SIDE_LEFT
    return SIDE_RIGHT if dgt(direction, D64_ZERO) else SIDE_CENTRAL


@always_inline
def _step(spec: PI, step: PW, side: PW, e: Int, ws: PW, k: Int):
    """Moved input k's first step and side, those of element e of the grid. A direction that is no number has no stencil: its step is
    no number either."""
    var direction = side[unsafe_offset=dq_place(spec, ROW_SIDE, e)]
    ws[unsafe_offset=dq(spec, DQ_AT_SIDE) + k] = UInt64(_side(direction))
    var h = step[unsafe_offset=dq_place(spec, ROW_STEP, e)]
    ws[unsafe_offset=dq(spec, DQ_AT_STEP) + k] = D64_NAN if disnan(direction) else h


def dq_ladder[TANGENT: Bool](prm: PW, spec: PI, ws: PW, first: Int, pick: Int, rtol: D64):
    """The iteration (module note) from the inputs, steps and sides in `ws`: inputs first .. first + DQ_MOVED - 1 move. Leaves each value's
    derivative, error, mark, iterations and evaluations there."""
    var plan = prm.unsafe_offset(dq(spec, DQ_PLAN))
    var scr = ws  # an evaluation's words are the workspace's first
    var base = ws.unsafe_offset(dq(spec, DQ_AT_BASE))
    var steps = ws.unsafe_offset(dq(spec, DQ_AT_STEP))
    var sides = ws.unsafe_offset(dq(spec, DQ_AT_SIDE))
    var rings = ws.unsafe_offset(dq(spec, DQ_AT_RING))
    var middles = ws.unsafe_offset(dq(spec, DQ_AT_MIDDLE))
    var slopes = ws.unsafe_offset(dq(spec, DQ_AT_DF))
    var errors = ws.unsafe_offset(dq(spec, DQ_AT_ERROR))
    var marks = ws.unsafe_offset(dq(spec, DQ_AT_MARK))
    var moved = dq(spec, DQ_MOVED)
    var followed = dq(spec, DQ_OUT)
    var ring = 2 * dq(spec, DQ_HALF)
    var maxiter = dq(spec, DQ_MAXITER)
    var atol = prm[unsafe_offset=PR_ATOL]
    for k in range(dq(spec, DQ_D)):  # (an instruction never writes an input: they are loaded once, the moved ones again)
        scr[unsafe_offset=k] = base[unsafe_offset=k]
    for t in range(followed):
        slopes[unsafe_offset=t] = D64_NAN
        errors[unsafe_offset=t] = D64_NAN
        marks[unsafe_offset=t] = UInt64(MARK_RUNNING)
    var o = um_header[DType.uint64](plan, UH_OUT)
    var y = um_ref[DType.uint64](plan, scr, o)
    comptime if TANGENT:
        y = scr.unsafe_offset(dq(spec, DQ_SLOTS) + max(o, 0))
    var evaluations = 0
    var i = 0
    var alive = followed
    while alive > 0 and i < maxiter:  # the iterations (each reads the values of those before it)
        var from_g = 2 * i + ring - 2 if i > 0 else -1  # (-1: x itself, which SciPy evaluates and counts for every stencil)
        for g in range(from_g, 2 * i + ring):  # the new points
            for k in range(moved):
                var at = base[unsafe_offset=first + k]
                if g >= 0:
                    at = dadd(at, dq_moved(prm, spec, Int(sides[unsafe_offset=k]), g, steps[unsafe_offset=k]))
                scr[unsafe_offset=first + k] = at
            um_forward[DType.uint64](plan, scr)
            comptime if TANGENT:
                um_tangent[DType.uint64](plan, scr, scr.unsafe_offset(dq(spec, DQ_SLOTS)))
            for t in range(followed):
                var value = y[unsafe_offset=pick + t]
                comptime if TANGENT:
                    if o < 0:  # (the program's value is one of its constants)
                        value = D64_ZERO
                if g < 0:
                    middles[unsafe_offset=t] = value
                else:
                    rings[unsafe_offset=t * ring + g % ring] = value
            evaluations += 1
        i += 1
        alive = 0
        for t in range(followed):
            if Int(marks[unsafe_offset=t]) != MARK_RUNNING:
                continue
            var k = t if moved > 1 else 0
            var last = slopes[unsafe_offset=t]
            var value = dq_slope(prm, spec, rings.unsafe_offset(t * ring), middles[unsafe_offset=t], Int(sides[unsafe_offset=k]),
                                 steps[unsafe_offset=k], i - 1)
            var error = dabs(dsub(value, last))
            var mark = _verdict(value, error, errors[unsafe_offset=t], base[unsafe_offset=first + k], atol, rtol)
            if mark == MARK_RUNNING:
                alive += 1
                if i == maxiter:
                    mark = MARK_LIMIT
            slopes[unsafe_offset=t] = value if mark != MARK_BROKEN else D64_NAN
            errors[unsafe_offset=t] = error
            marks[unsafe_offset=t] = UInt64(mark)
            ws[unsafe_offset=dq(spec, DQ_AT_NIT) + t] = UInt64(i)
            ws[unsafe_offset=dq(spec, DQ_AT_NFEV) + t] = UInt64(evaluations)


@always_inline
def dq_second[TANGENT: Bool](prm: PW, spec: PI, step: PW, ws: PW, b: Int, i: Int, j: Int):
    """The derivative in x_i of the derivative in x_j, at the inputs in `ws`: the iteration over values that are `dq_ladder`'s, to a hundredth of the
    tolerance. Leaves what `dq_ladder` leaves of one value; the evaluations are all of them."""
    var points = dq(spec, DQ_POINTS)
    var base = ws.unsafe_offset(dq(spec, DQ_AT_BASE))
    var outer = ws.unsafe_offset(dq(spec, DQ_AT_OUTER))
    var ring = 2 * dq(spec, DQ_HALF)
    var maxiter = dq(spec, DQ_MAXITER)
    var h = step[unsafe_offset=dq_place(spec, ROW_STEP, i * points + b)]
    ws[unsafe_offset=dq(spec, DQ_AT_SIDE)] = UInt64(SIDE_CENTRAL)
    ws[unsafe_offset=dq(spec, DQ_AT_STEP)] = step[unsafe_offset=dq_place(spec, ROW_STEP, j * points + b)]
    var x = base[unsafe_offset=i]
    var value = D64_NAN
    var error = D64_NAN
    var mark = MARK_RUNNING
    var middle = D64_ZERO  # the inner derivative at x itself (written at g = -1, before it is read)
    var evaluations = 0
    var n = 0
    while mark == MARK_RUNNING:  # the outer iterations
        for g in range(2 * n + ring - 2 if n > 0 else -1, 2 * n + ring):  # the new points, x itself the first
            base[unsafe_offset=i] = dadd(x, dq_moved(prm, spec, SIDE_CENTRAL, g, h)) if g >= 0 else x
            dq_ladder[TANGENT](prm, spec, ws, j, 0, prm[unsafe_offset=PR_INNER])
            if g < 0:
                middle = ws[unsafe_offset=dq(spec, DQ_AT_DF)]
            else:
                outer[unsafe_offset=g % ring] = ws[unsafe_offset=dq(spec, DQ_AT_DF)]
            evaluations += Int(ws[unsafe_offset=dq(spec, DQ_AT_NFEV)])
        n += 1
        var last = value
        var before = error
        value = dq_slope(prm, spec, outer, middle, SIDE_CENTRAL, h, n - 1)
        error = dabs(dsub(value, last))
        mark = _verdict(value, error, before, x, prm[unsafe_offset=PR_ATOL], prm[unsafe_offset=PR_RTOL])
        if mark == MARK_RUNNING and n == maxiter:
            mark = MARK_LIMIT
    ws[unsafe_offset=dq(spec, DQ_AT_DF)] = value if mark != MARK_BROKEN else D64_NAN
    ws[unsafe_offset=dq(spec, DQ_AT_ERROR)] = error
    ws[unsafe_offset=dq(spec, DQ_AT_MARK)] = UInt64(mark)
    ws[unsafe_offset=dq(spec, DQ_AT_NIT)] = UInt64(n)
    ws[unsafe_offset=dq(spec, DQ_AT_NFEV)] = UInt64(evaluations)


@always_inline
def _published[COUNTS: Bool](spec: PI, ws: PW, t: Int, e: Int, df: PW, error: PW, status: PI, nit: PI, nfev: PI, success: PB):
    """Value t of a unit as element e of the answer, in SciPy's words. COUNTS: the iterations are answered too."""
    var mark = Int(ws[unsafe_offset=dq(spec, DQ_AT_MARK) + t])
    df[unsafe_offset=e] = ws[unsafe_offset=dq(spec, DQ_AT_DF) + t]
    error[unsafe_offset=e] = ws[unsafe_offset=dq(spec, DQ_AT_ERROR) + t]
    status[unsafe_offset=e] = Int32(0) if mark == MARK_CONVERGED else Int32(1 - mark)
    comptime if COUNTS:
        nit[unsafe_offset=e] = Int32(Int(ws[unsafe_offset=dq(spec, DQ_AT_NIT) + t]))
    nfev[unsafe_offset=e] = Int32(Int(ws[unsafe_offset=dq(spec, DQ_AT_NFEV) + t]))
    success[unsafe_offset=e] = UInt8(1) if mark == MARK_CONVERGED else UInt8(0)


@always_inline
def dq_unit[HESSIAN: Bool](u: Int, prm: PW, spec: PI, x: PW, args: PW, step: PW, side: PW, df: PW, error: PW, status: PI, nit: PI,
                           nfev: PI, success: PB, given_x: PW, ws: PW):
    """Unit u of derivative and jacobian, or (HESSIAN) of hessian: its elements of the answer."""
    var base = ws.unsafe_offset(dq(spec, DQ_AT_BASE))
    dq_inputs(spec, x, args, u, base)
    comptime if HESSIAN:
        var m = dq(spec, DQ_M)
        var points = dq(spec, DQ_POINTS)
        var b = u % points
        var i = 0
        var j = 0
        dq_pair(m, u // points, i, j)
        dq_second[False](prm, spec, step, ws, b, i, j)
        _published[False](spec, ws, 0, (i * m + j) * points + b, df, error, status, nit, nfev, success)
        if i != j:  # (the two derivatives are one number)
            _published[False](spec, ws, 0, (j * m + i) * points + b, df, error, status, nit, nfev, success)
    else:
        var kind = dq(spec, DQ_KIND)
        var whole = kind == DK_WHOLE
        for k in range(dq(spec, DQ_MOVED)):
            _step(spec, step, side, k if whole else u, ws, k)
        var first = u // dq(spec, DQ_POINTS) if kind == DK_JACOBIAN else 0
        var pick = dq_place(spec, ROW_PICK, u) if kind == DK_ELEMENTS else 0
        dq_ladder[False](prm, spec, ws, first, pick, prm[unsafe_offset=PR_RTOL])
        var apart = 1 if whole else dq(spec, DQ_M) * dq(spec, DQ_POINTS)
        for t in range(dq(spec, DQ_OUT)):  # the values followed
            var e = u + t * apart
            _published[True](spec, ws, t, e, df, error, status, nit, nfev, success)
            if dq(spec, DQ_GIVES_X) != 0:
                given_x[unsafe_offset=e] = base[unsafe_offset=first + (t if whole else 0)]


@always_inline
def dq_third(u: Int, prm: PW, spec: PI, x: PW, args: PW, step: PW, given: PF, terms: PW, ws: PW):
    """Term u = (k P + p) B + b of a Hessian's gradient: the derivative of its pair p at point b in input k, times the gradient given in the pair
    (both of its places). The derivative is the Hessian's own formula over the program's exact derivative in input k."""
    var m = dq(spec, DQ_M)
    var points = dq(spec, DQ_POINTS)
    var pairs = m * (m + 1) // 2
    var row = u // points
    var b = u - row * points
    var along = row // pairs
    var i = 0
    var j = 0
    dq_pair(m, row - along * pairs, i, j)
    var base = ws.unsafe_offset(dq(spec, DQ_AT_BASE))
    dq_inputs(spec, x, args, b, base)
    var seeds = ws.unsafe_offset(dq(spec, DQ_SLOTS))
    for k in range(dq(spec, DQ_D)):  # (no sweep writes an input's tangent)
        seeds[unsafe_offset=k] = D64_ONE if k == along else D64_ZERO
    dq_second[True](prm, spec, step, ws, b, i, j)
    var weight = dfrom_f32(given[unsafe_offset=(i * m + j) * points + b])
    if i != j:
        weight = dadd(weight, dfrom_f32(given[unsafe_offset=(j * m + i) * points + b]))
    terms[unsafe_offset=u] = dmul(weight, ws[unsafe_offset=dq(spec, DQ_AT_DF)])
