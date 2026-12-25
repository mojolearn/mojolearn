# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAVED PROGRAM OVER AN ARRAY'S WINDOWS, PLACES, LINES AND GROUPS (lane w864, 2026-12-25): the functions of scipy.ndimage that
take a caller's function, one function a launch, on the quadrature functions' columns (optimize/quad_column.mojo): the CPU
column and the device kernel call `program_cell` for the launches from PG_FIRST on. The driver is optimize/program_over.mojo, a
window's table optimize/program_request.mojo's.

A SMALL INPUT (a window, a place, a group) is one thread's: it gathers the elements into the evaluation's own words and runs the
program there (usermodel/eval.mojo `um_forward`). A LINE OR A WHOLE ARRAY is not: its evaluation's words stand among the
column's, its instructions are launched one after another, a thread an element of what each writes (`um_forward_element`).

One body for both columns, 64-bit words (core/d64_words.mojo); no allocation, no state."""
from core.d64_words import D64, dadd, dcanon, dfrom_int
from optimize.program_request import (
    PT_AXIS_WORDS, PT_CONSTANT, PT_EDGE, PT_HEAD, PT_KEPT, PT_LEAD, PT_LENGTH, PT_MAX_RANK, PT_RANK, PT_STEP, PT_UNITS,
)
from optimize.quad_cells import PW, _int, _load_tail
from optimize.quad_words import QuadArgs
from usermodel.eval import um_forward, um_forward_element, um_header, um_ref
from usermodel.words import UH_OUT

# ---- the launches (after optimize/density_cells.mojo's DN_*; below optimize/quad_words.mojo's QC_LOGS)
comptime PG_FIRST = 55
comptime PG_WINDOW = 55   # one window's answers
comptime PG_PLACE = 56    # one place's answers
comptime PG_LOAD = 57     # one input word of one line's evaluation
comptime PG_STEP = 58     # one element of one instruction of one line's evaluation
comptime PG_LINE = 59     # one answer of one line into the array
comptime PG_FOLD = 60     # one answer of a whole array's evaluation into the sum over the axes
comptime PG_GROUP = 61    # one group's answer

#: a group's words: its first element, how many it has, its program's place, its answer's place
comptime PG_GROUP_WORDS = 4

comptime _OUTSIDE = ~UInt64(0)  # PT_OUTSIDE as a word


@always_inline
def _coordinates(axes: PW, words: Int, rank: Int, u: Int, mut c: Array[Int, PT_MAX_RANK]):
    """The coordinates of place u (row-major) of an array whose axis k has axes[k words] places."""
    var rest = u
    var k = rank - 1
    while k >= 0:  # small-loop(rank <= PT_MAX_RANK)
        var span = _int(axes[k * words])
        var up = rest // span
        c[k] = rest - up * span
        rest = up
        k -= 1


@always_inline
def _element(x: PW, g: PW, rank: Int, c: Array[Int, PT_MAX_RANK], k: Int) -> D64:
    """Kept element k of the window at c, the array x continued past its edges."""
    var place = g + (PT_HEAD + rank * PT_AXIS_WORDS + k * rank)
    var at = 0
    for a in range(rank):  # small-loop(rank <= PT_MAX_RANK)
        var own = g + (PT_HEAD + a * PT_AXIS_WORDS)
        var d = _int(own[PT_LENGTH])
        var lead = _int(own[PT_LEAD])
        var p = c[a] + _int(place[a]) - lead
        if p >= 0 and p < d:
            at += p * _int(own[PT_STEP])
        else:
            var edge = g[_int(own[PT_EDGE]) + (p + lead if p < 0 else p - d + lead)]
            if edge == _OUTSIDE:
                return g[PT_CONSTANT]
            at += _int(edge)
    return x[at]


@always_inline
def _window(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """PG_WINDOW. i0 the array, i1 the answers (i5 a window), i2 the table, i3 args' numbers at i6, i4 the first window, i9 the
    plan's place."""
    var g = w + a.i2
    var rank = _int(g[PT_RANK])
    var kept = _int(g[PT_KEPT])
    var c = Array[Int, PT_MAX_RANK](fill=0)
    _coordinates(g + PT_HEAD, PT_AXIS_WORDS, rank, a.i4 + u, c)
    var x = w + a.i0
    for k in range(kept):  # the window's elements
        scr[k] = _element(x, g, rank, c, k)
    _load_tail(scr, kept, w + a.i6, a.i3)
    _run_into(a, plan + a.i9, scr, w + (a.i1 + (a.i4 + u) * a.i5), 1)


@always_inline
def _run_into(a: QuadArgs, plan: PW, scr: PW, dst: PW, step: Int):
    """The program of the inputs in scr, its i5 answers `step` words apart."""
    um_forward[DType.uint64](plan, scr)
    var y = um_ref[DType.uint64](plan, scr, um_header[DType.uint64](plan, UH_OUT))
    for e in range(a.i5):  # the outputs
        dst[e * step] = dcanon(y[e])


@always_inline
def _place(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """PG_PLACE. i1 the answers, answer e of the i7 places a run of its own; i2 the lengths of the i4 axes, i3 args' numbers at
    i6, i9 the plan's place."""
    var c = Array[Int, PT_MAX_RANK](fill=0)
    _coordinates(w + a.i2, 1, a.i4, u, c)
    for k in range(a.i4):  # small-loop(rank <= PT_MAX_RANK)
        scr[k] = dfrom_int(c[k])
    _load_tail(scr, a.i4, w + a.i6, a.i3)
    _run_into(a, plan + a.i9, scr, w + (a.i1 + u), a.i7)


@always_inline
def _load(u: Int, a: QuadArgs, w: PW):
    """PG_LOAD. i0 the array, i1 the evaluations (i5 words each), i2 the table (-1: the array as it lies), i3 args' numbers at i6,
    i4 the elements a line's evaluation takes, i8 the first line."""
    var each = a.i4 + a.i3
    var b = u // each
    var k = u - b * each
    var v: D64
    if k >= a.i4:
        v = w[a.i6 + k - a.i4]
    elif a.i2 < 0:
        v = w[a.i0 + k]
    else:
        var g = w + a.i2
        var rank = _int(g[PT_RANK])
        var c = Array[Int, PT_MAX_RANK](fill=0)
        _coordinates(g + PT_HEAD, PT_AXIS_WORDS, rank, a.i8 + b, c)
        v = _element(w + a.i0, g, rank, c, k)
    w[a.i1 + b * a.i5 + k] = v


@always_inline
def _step(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_STEP. i1 the evaluations (i5 words each), i4 the elements instruction i6 writes, i9 the plan's place."""
    var b = u // a.i4
    um_forward_element[DType.uint64](plan + a.i9, w + (a.i1 + b * a.i5), a.i6, u - b * a.i4)


@always_inline
def _answer_word(b: Int, e: Int, a: QuadArgs, plan: PW, w: PW) -> D64:
    """Answer e of evaluation b."""
    var pl = plan + a.i9
    return um_ref[DType.uint64](pl, w + (a.i1 + b * a.i5), um_header[DType.uint64](pl, UH_OUT))[e]


@always_inline
def _line(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_LINE. PG_STEP's words, i0 the answers' array, i4 a line's elements, i2 the step of their axis, i8 the first line."""
    var b = u // a.i4
    var e = u - b * a.i4
    var line = a.i8 + b
    var outer = line // a.i2
    w[a.i0 + (outer * a.i4 + e) * a.i2 + (line - outer * a.i2)] = dcanon(_answer_word(b, e, a, plan, w))


@always_inline
def _fold(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_FOLD. PG_STEP's words, i0 the sum, i4 0 for the first axis."""
    var v = _answer_word(0, u, a, plan, w)
    w[a.i0 + u] = dcanon(v if a.i4 == 0 else dadd(w[a.i0 + u], v))


@always_inline
def _group(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """PG_GROUP. i0 the elements in the groups' order, i1 the answers, i2 the groups' words, i3 the elements' positions (-1: not
    passed), i4 the first group of the launch."""
    var own = w + (a.i2 + (a.i4 + u) * PG_GROUP_WORDS)
    var first = _int(own[0])
    var count = _int(own[1])
    _load_tail(scr, 0, w + (a.i0 + first), count)
    if a.i3 >= 0:
        _load_tail(scr, count, w + (a.i3 + first), count)
    _run_into(a, plan + _int(own[2]), scr, w + (a.i1 + _int(own[3])), 1)


@always_inline
def program_cell[CELL: Int](u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """Unit u of the launch CELL (PG_*): optimize/quad_cells.mojo `quad_cell`'s words."""
    comptime if CELL == PG_WINDOW:
        _window(u, a, plan, w, scr)
    elif CELL == PG_PLACE:
        _place(u, a, plan, w, scr)
    elif CELL == PG_LOAD:
        _load(u, a, w)
    elif CELL == PG_STEP:
        _step(u, a, plan, w)
    elif CELL == PG_LINE:
        _line(u, a, plan, w)
    elif CELL == PG_FOLD:
        _fold(u, a, plan, w)
    else:
        comptime assert CELL == PG_GROUP, "optimize/program_cells.mojo: a launch"
        _group(u, a, plan, w, scr)
