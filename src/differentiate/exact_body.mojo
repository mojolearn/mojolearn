# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PROGRAM'S OWN DERIVATIVES beside the numerical ones (usermodel/eval.mojo's float32 sweeps, which every optimizer runs):

  dq_row        a row of the Jacobian by one reverse sweep, and how far it is from the numerical one (check_gradient)
  dq_pulled     the gradient of a derivative or of a Jacobian. The answer approximates f', whose derivative is f'': for one direction v moved
                (x itself, or variable j) and the gradient g given in the values, one sweep forward over reverse gives sum_o g_o d(df_o / dv) / dz in
                every input z at once, exactly but for rounding. No stencil is read again
  dq_summed,    the terms of a gradient added up into x's and args' own shapes: over the directions, and over the axes along which an array was
  dq_ended      repeated. A long sum is cut in runs of DQ_RUN terms, a thread a run, in float64 and in a fixed order

One thread a unit; the caller's words only; no allocation, no state."""
from core.d64_words import D64_ONE, D64_ZERO, dabs, dadd, ddiv, dfrom_f32, dgt, dle, dmul, dsub, dto_f32
from differentiate.ladder_body import dq_inputs
from differentiate.words import (
    DK_ELEMENTS, DK_JACOBIAN, DK_WHOLE, DQ_ARG_STEP, DQ_D, DQ_KIND, DQ_M, DQ_OUT, DQ_PAIRS, DQ_PLAN, DQ_POINTS, DQ_RUN, DQ_SLOTS, PB, PF, PI,
    PR_AGREE_ATOL, PR_AGREE_RTOL, PW, ROW_ARGS, ROW_PICK, ROW_X, dq, dq_place, dq_spread,
)
from optimize.points_asked_cells import EV_ASK, EV_TAKE, pa_begin, pa_forward, pa_gradient, pa_rounded
from usermodel.eval import um_backward, um_backward_tangent, um_forward, um_header, um_tangent
from usermodel.words import UH_D, UH_OUT


@always_inline
def _values(plan: PF, spec: PI, x: PW, args: PW, u: Int, held: PW, ws: PF, clear: Int):
    """The program's values at a unit's point in ws[0 .. S), and the `clear` words behind them at zero."""
    dq_inputs(spec, x, args, u, held)
    for k in range(dq(spec, DQ_D)):
        ws[unsafe_offset=k] = dto_f32(held[unsafe_offset=k])
    var slots = dq(spec, DQ_SLOTS)
    for k in range(clear):
        ws[unsafe_offset=slots + k] = Float32(0)
    um_forward(plan, ws)


@always_inline
def dq_row(u: Int, plan: PF, prm: PW, spec: PI, x: PW, args: PW, df: PW, exact: PW, apart: PW, agrees: PB, held: PW, ws: PF):
    """Unit u = o B + b: row o of the program's Jacobian at point b. `held`: DQ_D words, `ws`: 2 S."""
    var points = dq(spec, DQ_POINTS)
    var m = dq(spec, DQ_M)
    var row = u // points
    var b = u - row * points
    var slots = dq(spec, DQ_SLOTS)
    _values(plan, spec, x, args, b, held, ws, slots)
    var o = um_header(plan, UH_OUT)
    if o >= 0:
        ws[unsafe_offset=slots + o + row] = Float32(1)
        um_backward(plan, ws)
    for j in range(m):  # the variables
        dq_compared((row * m + j) * points + b, dfrom_f32(ws[unsafe_offset=slots + j]), prm, df, exact, apart, agrees)


@always_inline
def dq_row_ask(b: Int, prm: PW, spec: PI, x: PW, args: PW, ws: PW):
    """Every row of the Jacobian (`dq_row`) of a program that calls the library (optimize/points_asked_cells.mojo): the asking pass at
    point b, one evaluation, whose replay pulls each value."""
    var plan = prm.unsafe_offset(dq(spec, DQ_PLAN))
    pa_begin[DType.uint64](plan, ws, 1)
    dq_inputs(spec, x, args, b, ws)
    pa_forward[EV_ASK, DType.uint64](plan, ws, 0)


@always_inline
def dq_row_take(b: Int, prm: PW, spec: PI, df: PW, exact: PW, apart: PW, agrees: PB, ws: PW):
    """And the rows from the replay's own derivative, a row a value of the program and a number an input of it."""
    var slopes = pa_gradient[DType.uint64](prm.unsafe_offset(dq(spec, DQ_PLAN)), ws, 0)
    var m = dq(spec, DQ_M)
    for row in range(dq(spec, DQ_OUT)):  # the program's values
        for j in range(m):  # the variables
            dq_compared((row * m + j) * dq(spec, DQ_POINTS) + b, slopes[unsafe_offset=row * dq(spec, DQ_D) + j], prm, df, exact, apart, agrees)


@always_inline
def dq_compared(e: Int, slope: UInt64, prm: PW, df: PW, exact: PW, apart: PW, agrees: PB):
    """Element e of check_gradient: the program's own derivative beside the numerical one."""
    var other = df[unsafe_offset=e]
    var gap = dsub(slope, other)
    var room = dadd(prm[unsafe_offset=PR_AGREE_ATOL], dmul(prm[unsafe_offset=PR_AGREE_RTOL], dabs(other)))
    agrees[unsafe_offset=e] = UInt8(1) if dle(dabs(gap), room) else UInt8(0)  # (a NaN agrees with nothing)
    exact[unsafe_offset=e] = slope
    apart[unsafe_offset=e] = gap


@always_inline
def dq_pulled(u: Int, plan: PF, spec: PI, x: PW, args: PW, given: PF, terms: PW, held: PW, ws: PF):
    """Unit u of a derivative or a Jacobian: its terms of the gradient in every input. `held`: DQ_D words, `ws`: 4 S (values, adjoints,
    and the tangents of both)."""
    var kind = dq(spec, DQ_KIND)
    var points = dq(spec, DQ_POINTS)
    var slots = dq(spec, DQ_SLOTS)
    var span = dq(spec, DQ_PAIRS) * points
    var d = dq(spec, DQ_D)
    _values(plan, spec, x, args, u, held, ws, 3 * slots)
    var o = um_header(plan, UH_OUT)
    var tangents = ws.unsafe_offset(2 * slots)
    var bars = ws.unsafe_offset(3 * slots)
    if o >= 0:
        var first = u // points if kind == DK_JACOBIAN else 0
        for k in range(dq(spec, DQ_M) if kind == DK_WHOLE else 1):  # the inputs the unit moved
            tangents[unsafe_offset=first + k] = Float32(1)
        if kind == DK_ELEMENTS:
            ws[unsafe_offset=slots + o + dq_place(spec, ROW_PICK, u)] = given[unsafe_offset=u]
        else:
            var apart = 1 if kind == DK_WHOLE else span
            for t in range(dq(spec, DQ_OUT)):  # the program's values
                ws[unsafe_offset=slots + o + t] = given[unsafe_offset=u + t * apart]
        um_tangent(plan, ws, tangents)
        um_backward(plan, ws)
        um_backward_tangent(plan, ws, tangents, bars)
    for k in range(d):  # the inputs
        terms[unsafe_offset=k * span + u] = dfrom_f32(bars[unsafe_offset=k])


#: the evaluations a unit of a gradient asks of a program that calls functions of the library
comptime DQ_PULL_ASKS = 2


@always_inline
def _pull_reach(spec: PI, ws: PW, first: Int, moved: Int) -> UInt64:
    """How far the two points of `dq_pull_ask` lie from the unit's own, whose inputs stand in ws: eps^(1/3) of float32, the word a replay
    answers in, times max(1, |x|) of the moved inputs."""
    var largest = D64_ONE
    for k in range(moved):  # the inputs the unit moved
        var size = dabs(ws[unsafe_offset=first + k])
        if dgt(size, largest):
            largest = size
    return dmul(dfrom_f32(Float32(4.92156660115185e-03)), largest)


@always_inline
def dq_pull_ask(u: Int, prm: PW, spec: PI, x: PW, args: PW, given: PF, ws: PW):
    """`dq_pulled` of a program that calls functions of the library (lane w1265): the asking pass. What the sweep forward over reverse gives
    exactly, the slope along v of the pull by the gradient given, is the difference of two pulls, at x + h v and x - h v, over 2 h: about four
    digits. The plan is that of the program's weighed slopes (optimize/points_form.mojo), whose inputs are the program's and then the
    weights of its values."""
    var plan = prm.unsafe_offset(dq(spec, DQ_PLAN))
    var kind = dq(spec, DQ_KIND)
    var points = dq(spec, DQ_POINTS)
    var d = dq(spec, DQ_D)
    var inputs = um_header[DType.uint64](plan, UH_D)
    var first = u // points if kind == DK_JACOBIAN else 0
    var moved = dq(spec, DQ_M) if kind == DK_WHOLE else 1
    pa_begin[DType.uint64](plan, ws, DQ_PULL_ASKS)
    for side in range(DQ_PULL_ASKS):  # the two points
        dq_inputs(spec, x, args, u, ws)
        for k in range(d, inputs):  # the program's values
            ws[unsafe_offset=k] = D64_ZERO
        if kind == DK_ELEMENTS:
            ws[unsafe_offset=d + dq_place(spec, ROW_PICK, u)] = dfrom_f32(given[unsafe_offset=u])
        else:
            var apart = 1 if kind == DK_WHOLE else dq(spec, DQ_PAIRS) * points
            for t in range(dq(spec, DQ_OUT)):  # the program's values
                ws[unsafe_offset=d + t] = dfrom_f32(given[unsafe_offset=u + t * apart])
        var h = _pull_reach(spec, ws, first, moved)
        for k in range(moved):  # the inputs the unit moved
            var at = ws[unsafe_offset=first + k]
            ws[unsafe_offset=first + k] = dadd(at, h) if side == 0 else dsub(at, h)
        pa_forward[EV_ASK, DType.uint64](plan, ws, side)


@always_inline
def dq_pull_take(u: Int, prm: PW, spec: PI, x: PW, args: PW, terms: PW, ws: PW):
    """And the terms from the two pulls. The distance of the points is that of the float32 numbers the replay was given; where a unit moves
    every input of x at once, each by the same h, it is 2 h."""
    var plan = prm.unsafe_offset(dq(spec, DQ_PLAN))
    var kind = dq(spec, DQ_KIND)
    var points = dq(spec, DQ_POINTS)
    var d = dq(spec, DQ_D)
    var span = dq(spec, DQ_PAIRS) * points
    var first = u // points if kind == DK_JACOBIAN else 0
    var moved = dq(spec, DQ_M) if kind == DK_WHOLE else 1
    dq_inputs(spec, x, args, u, ws)
    var h = _pull_reach(spec, ws, first, moved)
    var at = ws[unsafe_offset=first]
    var width = dsub(pa_rounded[DType.uint64](dadd(at, h)), pa_rounded[DType.uint64](dsub(at, h)))
    if kind == DK_WHOLE:
        width = dadd(h, h)
    var answer = ws.unsafe_offset(um_header[DType.uint64](plan, UH_D))
    pa_forward[EV_TAKE, DType.uint64](plan, ws, 0)
    for k in range(d):  # the inputs
        terms[unsafe_offset=k * span + u] = answer[unsafe_offset=k]
    pa_forward[EV_TAKE, DType.uint64](plan, ws, 1)
    for k in range(d):  # the inputs
        terms[unsafe_offset=k * span + u] = ddiv(dsub(terms[unsafe_offset=k * span + u], answer[unsafe_offset=k]), width)


@always_inline
def _term(spec: PI, of_args: Bool, target: Int, f: Int) -> Int:
    """Where term f of a number of x's or args' gradient lies: input k's term of direction p at point b is number (k P + p) B + b."""
    var points = dq(spec, DQ_POINTS)
    if dq(spec, DQ_KIND) == DK_ELEMENTS:
        if not of_args:
            return dq_spread(spec, ROW_X, target, f)
        var own = dq(spec, DQ_ARG_STEP)
        var k = target // own
        return (1 + k) * points + dq_spread(spec, ROW_ARGS, target - k * own, f)
    var span = dq(spec, DQ_PAIRS) * points
    if of_args:
        return (dq(spec, DQ_M) + target) * span + f
    var k = target // points
    return k * span + f * points + (target - k * points)


@always_inline
def dq_summed(u: Int, spec: PI, of_args: Bool, count: Int, terms: PW, parts: PW):
    """Unit u = target R + r: run r of the `count` terms of a number of the gradient, R the runs."""
    var runs = (count + DQ_RUN - 1) // DQ_RUN
    var target = u // runs
    var r = u - target * runs
    var total = D64_ZERO
    for f in range(r * DQ_RUN, min((r + 1) * DQ_RUN, count)):  # the run's terms
        total = dadd(total, terms[unsafe_offset=_term(spec, of_args, target, f)])
    parts[unsafe_offset=u] = total


@always_inline
def dq_ended(target: Int, count: Int, parts: PW, dst: PF):
    """A number of the gradient from its runs."""
    var runs = (count + DQ_RUN - 1) // DQ_RUN
    var total = D64_ZERO
    for r in range(runs):  # the runs, in order
        total = dadd(total, parts[unsafe_offset=target * runs + r])
    dst[unsafe_offset=target] = dto_f32(total)


# ---------------------------------------------------------------- check_gradient(mode='forward'): the Jacobian by columns
# (lane w1401; at the file's end so that no line above moves under the fault arms cut against it)


@always_inline
def dq_column(u: Int, plan: PF, prm: PW, spec: PI, x: PW, args: PW, df: PW, exact: PW, apart: PW, agrees: PB, held: PW, ws: PF):
    """Unit u = j B + b: column j of the program's Jacobian at point b by ONE FORWARD SWEEP (usermodel/eval.mojo `um_tangent`:
    the derivative of every value along variable j), each number beside the numerical one as `dq_row`'s. `held`: DQ_D words,
    `ws`: 2 S (the values, then their tangents). The rule of each instruction read forward, where `dq_row` reads it backward:
    the two agree where both are right, so a check in both modes tells a wrong forward rule from a wrong backward one."""
    var points = dq(spec, DQ_POINTS)
    var m = dq(spec, DQ_M)
    var j = u // points
    var b = u - j * points
    var slots = dq(spec, DQ_SLOTS)
    _values(plan, spec, x, args, b, held, ws, slots)
    var o = um_header(plan, UH_OUT)
    var tangents = ws.unsafe_offset(slots)
    if o >= 0:
        tangents[unsafe_offset=j] = Float32(1)
        um_tangent(plan, ws, tangents)
    for row in range(dq(spec, DQ_OUT)):  # the program's values
        var slope = Float32(0)
        if o >= 0:
            slope = tangents[unsafe_offset=o + row]
        dq_compared((row * m + j) * points + b, dfrom_f32(slope), prm, df, exact, apart, agrees)


@always_inline
def dq_column_take(b: Int, prm: PW, spec: PI, df: PW, exact: PW, apart: PW, agrees: PB, ws: PW):
    """`dq_row_take` of a launch answered BY COLUMNS (optimize/points_asked_run.mojo `PointsAsked._pushed`: the replay's
    products J e_j, each the pull of the pull, so every function the program calls has its rule differentiated a second
    time). The asking pass is `dq_row_ask`: one evaluation at point b. Column j, a number a value of the program, lies j
    DQ_OUT words on; of a program of one value that is the rows' own layout."""
    var slopes = pa_gradient[DType.uint64](prm.unsafe_offset(dq(spec, DQ_PLAN)), ws, 0)
    var m = dq(spec, DQ_M)
    var values = dq(spec, DQ_OUT)
    var points = dq(spec, DQ_POINTS)
    for row in range(values):  # the program's values
        for j in range(m):  # the variables
            dq_compared((row * m + j) * points + b, slopes[unsafe_offset=j * values + row], prm, df, exact, apart, agrees)
