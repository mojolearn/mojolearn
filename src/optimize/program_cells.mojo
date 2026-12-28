# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A SAVED PROGRAM OVER AN ARRAY'S WINDOWS, PLACES, LINES AND GROUPS (lane w864, 2026-12-25): the functions of scipy.ndimage that
take a caller's function, one function a launch, on the quadrature functions' columns (optimize/quad_column.mojo): the CPU
column and the device kernel call `program_cell` for the launches from PG_FIRST on. The driver is optimize/program_over.mojo, a
window's table optimize/program_request.mojo's.

A SMALL INPUT (a window, a place, a small group) is one thread's: it gathers the elements into the evaluation's own words and
runs the program there (usermodel/eval.mojo `um_forward`). A LINE, A WHOLE ARRAY OR A LARGE GROUP is not: its evaluation's
words stand among the column's, and a thread makes one element of what a stage of the program writes (`um_forward_element`).
A stage is as many instructions one after another as a thread can run for its element alone (audit w865).

A LONG SUM (a reduction or a matrix product of more than PG_RUN terms) of such an evaluation is cut in runs of PG_RUN terms, a
thread a run, each in the fold order of a sum of its own; the runs' sums are summed the same way, in runs, until one is left. The
order depends on the number of terms alone, so it is the same on every column.

One body for both columns, 64-bit words (core/d64_words.mojo); no allocation, no state."""
from core.d64_words import D64, dadd, dcanon, dfrom_int
from optimize.program_request import (
    PT_AXIS_WORDS, PT_CONSTANT, PT_EDGE, PT_HEAD, PT_KEPT, PT_LEAD, PT_LENGTH, PT_MAX_RANK, PT_RANK, PT_STEP,
)
from optimize.quad_cells import PW, _int, _load_tail
from optimize.quad_words import QuadArgs
from usermodel.eval import _reduce_one, um_forward, um_forward_element, um_header, um_ref, um_sum_terms
from usermodel.words import UH_OUT

# ---- the launches (past every sum of optimize/quad_words.mojo's QC_LOGS and QC_PICKS)
comptime PG_FIRST = 256
comptime PG_WINDOW = 256        # one window's answers
comptime PG_PLACE = 257         # one place's answers
comptime PG_LOAD = 258          # one input word of one line's evaluation
comptime PG_STEP = 259          # one element of one stage of one evaluation
comptime PG_TERMS = 260         # one run of a long sum
comptime PG_MEET = 261          # one run of the runs' sums
comptime PG_LINE = 262          # one answer of one line into the array
comptime PG_FOLD = 263          # one answer of a whole array's evaluation into the sum over the axes
comptime PG_GROUP = 264         # one small group's answer
comptime PG_GROUP_LOAD = 265    # one input word of one large group's evaluation
comptime PG_GROUP_ANSWER = 266  # one large group's answer

#: a group's words: its first element, how many it has, its program's place, its answer's place
comptime PG_GROUP_WORDS = 4
#: The terms one thread sums, and the most words of an evaluation that is one thread's: about the work of a launch's own cost, so
#: a group of fewer words gains nothing from launches of its own, and no sum inside it is long.
comptime PG_RUN = 4096

comptime _OUTSIDE = ~UInt64(0)  # PT_OUTSIDE as a word


@always_inline
def pg_runs(terms: Int) -> Int:
    """The runs of a sum of `terms`."""
    return (terms + PG_RUN - 1) // PG_RUN


@always_inline
def _coordinates(axes: PW, words: Int, rank: Int, u: Int, mut c: Array[Int, PT_MAX_RANK]):
    """The coordinates of place u (row-major) of an array whose axis k has axes[k words] places."""
    var rest = u
    var k = rank - 1
    while k >= 0:  # small-loop(rank <= PT_MAX_RANK)
        var span = _int(axes[unsafe_offset=k * words])
        var up = rest // span
        c[k] = rest - up * span
        rest = up
        k -= 1


@always_inline
def _offset(g: PW, a: Int, q: Int) -> UInt64:
    """Along axis a, the offset of the element `lead` places before place q, the axis continued past its ends; _OUTSIDE where the
    constant stands."""
    var own = g.unsafe_offset(PT_HEAD + a * PT_AXIS_WORDS)
    var d = _int(own[unsafe_offset=PT_LENGTH])
    var lead = _int(own[unsafe_offset=PT_LEAD])
    var p = q - lead
    if p >= 0 and p < d:
        return UInt64(p * _int(own[unsafe_offset=PT_STEP]))
    return g[unsafe_offset=_int(own[unsafe_offset=PT_EDGE]) + (q if p < 0 else p - d + lead)]


@always_inline
def _element(x: PW, g: PW, rank: Int, c: Array[Int, PT_MAX_RANK], k: Int) -> D64:
    """Kept element k of the window at c, the array x continued past its edges."""
    var place = g.unsafe_offset(PT_HEAD + rank * PT_AXIS_WORDS + k * rank)
    var at = 0
    for a in range(rank):  # small-loop(rank <= PT_MAX_RANK)
        var offset = _offset(g, a, c[a] + _int(place[unsafe_offset=a]))
        if offset == _OUTSIDE:
            return g[unsafe_offset=PT_CONSTANT]
        at += _int(offset)
    return x[unsafe_offset=at]


@always_inline
def _window(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """PG_WINDOW. i0 the array, i1 the answers (i5 a window), i2 the table, i3 args' numbers at i6, i4 the first window, i9 the
    plan's place."""
    var g = w.unsafe_offset(a.i2)
    var rank = _int(g[unsafe_offset=PT_RANK])
    var kept = _int(g[unsafe_offset=PT_KEPT])
    var c = Array[Int, PT_MAX_RANK](fill=0)
    _coordinates(g.unsafe_offset(PT_HEAD), PT_AXIS_WORDS, rank, a.i4 + u, c)
    var x = w.unsafe_offset(a.i0)
    for k in range(kept):  # the window's elements
        scr[unsafe_offset=k] = _element(x, g, rank, c, k)
    _load_tail(scr, kept, w.unsafe_offset(a.i6), a.i3)
    _run_into(a, plan.unsafe_offset(a.i9), scr, w.unsafe_offset(a.i1 + (a.i4 + u) * a.i5), 1)


@always_inline
def _run_into(a: QuadArgs, plan: PW, scr: PW, dst: PW, step: Int):
    """The program of the inputs in scr, its i5 answers `step` words apart."""
    um_forward[DType.uint64](plan, scr)
    var y = um_ref[DType.uint64](plan, scr, um_header[DType.uint64](plan, UH_OUT))
    for e in range(a.i5):  # the outputs
        dst[unsafe_offset=e * step] = dcanon(y[unsafe_offset=e])


@always_inline
def _place(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """PG_PLACE. i1 the answers, answer e of the i7 places a run of its own; i2 the lengths of the i4 axes, i3 args' numbers at
    i6, i9 the plan's place."""
    var c = Array[Int, PT_MAX_RANK](fill=0)
    _coordinates(w.unsafe_offset(a.i2), 1, a.i4, u, c)
    for k in range(a.i4):  # small-loop(rank <= PT_MAX_RANK)
        scr[unsafe_offset=k] = dfrom_int(c[k])
    _load_tail(scr, a.i4, w.unsafe_offset(a.i6), a.i3)
    _run_into(a, plan.unsafe_offset(a.i9), scr, w.unsafe_offset(a.i1 + u), a.i7)


@always_inline
def _load(u: Int, a: QuadArgs, w: PW):
    """PG_LOAD. i0 the array, i1 the evaluations (i5 words each), i2 the table (-1: the array as it lies), i7 the lines' axis, i3
    args' numbers at i6, i4 the elements a line's evaluation takes, i8 the first line."""
    var each = a.i4 + a.i3
    var b = u // each
    var k = u - b * each
    var v: D64
    if k >= a.i4:
        v = w[unsafe_offset=a.i6 + k - a.i4]
    elif a.i2 < 0:
        v = w[unsafe_offset=a.i0 + k]
    else:
        var g = w.unsafe_offset(a.i2)
        var rank = _int(g[unsafe_offset=PT_RANK])
        var c = Array[Int, PT_MAX_RANK](fill=0)
        _coordinates(g.unsafe_offset(PT_HEAD), PT_AXIS_WORDS, rank, a.i8 + b, c)
        var along = _offset(g, a.i7, k)  # (one line lies along its axis: its coordinate there is 0)
        if along == _OUTSIDE:
            v = g[unsafe_offset=PT_CONSTANT]
        else:
            var at = _int(along)
            for e in range(rank):  # small-loop(rank <= PT_MAX_RANK)
                at += c[e] * _int(g[unsafe_offset=PT_HEAD + e * PT_AXIS_WORDS + PT_STEP])
            v = w[unsafe_offset=a.i0 + at]
    w[unsafe_offset=a.i1 + b * a.i5 + k] = v


@always_inline
def _step(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_STEP. i1 the evaluations (i5 words each), i4 the elements that each of the i7 instructions from i6 on writes, i9 the
    plan's place."""
    var b = u // a.i4
    for s in range(a.i6, a.i6 + a.i7):  # the stage's instructions: each reads this thread's own elements of the ones before
        um_forward_element[DType.uint64](plan.unsafe_offset(a.i9), w.unsafe_offset(a.i1 + b * a.i5), s, u - b * a.i4)


@always_inline
def _terms(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_TERMS. PG_STEP's words for the one instruction i6, i3 the terms of its sum, i2 their runs, i0 the runs' sums."""
    var q = u // a.i2
    var b = q // a.i4
    var first = (u - q * a.i2) * PG_RUN
    w[unsafe_offset=a.i0 + u] = um_sum_terms[DType.uint64](plan.unsafe_offset(a.i9), w.unsafe_offset(a.i1 + b * a.i5), a.i6, q - b * a.i4, first,
                                             min(PG_RUN, a.i3 - first))


@always_inline
def _meet(u: Int, a: QuadArgs, w: PW):
    """PG_MEET. i0 the sums of a level, i3 for each of the i4 elements of an evaluation; i1 where the next level's go, i2 an
    element, the evaluations' i5 words apart."""
    var q = u // a.i2
    var r = u - q * a.i2
    var b = q // a.i4
    var first = r * PG_RUN
    w[unsafe_offset=a.i1 + b * a.i5 + (q - b * a.i4) * a.i2 + r] = _reduce_one[DType.uint64](
        w, a.i0 + q * a.i3 + first, 1, min(PG_RUN, a.i3 - first))


@always_inline
def _answer_word(b: Int, e: Int, a: QuadArgs, plan: PW, w: PW) -> D64:
    """Answer e of evaluation b."""
    var pl = plan.unsafe_offset(a.i9)
    return um_ref[DType.uint64](pl, w.unsafe_offset(a.i1 + b * a.i5), um_header[DType.uint64](pl, UH_OUT))[unsafe_offset=e]


@always_inline
def _line(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_LINE. i1, i5 and i9 as PG_STEP's, i0 the answers' array, i4 a line's elements, i2 the step of their axis, i8 the first
    line."""
    var b = u // a.i4
    var e = u - b * a.i4
    var line = a.i8 + b
    var outer = line // a.i2
    w[unsafe_offset=a.i0 + (outer * a.i4 + e) * a.i2 + (line - outer * a.i2)] = dcanon(_answer_word(b, e, a, plan, w))


@always_inline
def _fold(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_FOLD. i1, i5 and i9 as PG_STEP's, i0 the sum, i4 0 for the first axis."""
    var v = _answer_word(0, u, a, plan, w)
    w[unsafe_offset=a.i0 + u] = dcanon(v if a.i4 == 0 else dadd(w[unsafe_offset=a.i0 + u], v))


@always_inline
def _group(u: Int, a: QuadArgs, plan: PW, w: PW, scr: PW):
    """PG_GROUP. i0 the elements in the groups' order, i1 the answers, i2 the groups' words, i3 the elements' positions (-1: not
    passed), i4 the first group of the launch."""
    var own = w.unsafe_offset(a.i2 + (a.i4 + u) * PG_GROUP_WORDS)
    var first = _int(own[unsafe_offset=0])
    var count = _int(own[unsafe_offset=1])
    _load_tail(scr, 0, w.unsafe_offset(a.i0 + first), count)
    if a.i3 >= 0:
        _load_tail(scr, count, w.unsafe_offset(a.i3 + first), count)
    _run_into(a, plan.unsafe_offset(_int(own[unsafe_offset=2])), scr, w.unsafe_offset(a.i1 + _int(own[unsafe_offset=3])), 1)


@always_inline
def _group_load(u: Int, a: QuadArgs, w: PW):
    """PG_GROUP_LOAD. PG_GROUP's i0, i2 and i3, i1 the evaluations (i5 words each), i4 the elements of each group, i6 the inputs
    of an evaluation, i8 the first group."""
    var b = u // a.i6
    var k = u - b * a.i6
    var first = _int(w[unsafe_offset=a.i2 + (a.i8 + b) * PG_GROUP_WORDS])
    w[unsafe_offset=a.i1 + b * a.i5 + k] = w[unsafe_offset=(a.i0 + first + k) if k < a.i4 else (a.i3 + first + k - a.i4)]


@always_inline
def _group_answer(u: Int, a: QuadArgs, plan: PW, w: PW):
    """PG_GROUP_ANSWER. i1, i5 and i9 as PG_STEP's, i0 the answers, i2 the groups' words, i8 the first group."""
    w[unsafe_offset=a.i0 + _int(w[unsafe_offset=a.i2 + (a.i8 + u) * PG_GROUP_WORDS + 3])] = dcanon(_answer_word(u, 0, a, plan, w))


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
    elif CELL == PG_TERMS:
        _terms(u, a, plan, w)
    elif CELL == PG_MEET:
        _meet(u, a, w)
    elif CELL == PG_LINE:
        _line(u, a, plan, w)
    elif CELL == PG_FOLD:
        _fold(u, a, plan, w)
    elif CELL == PG_GROUP_LOAD:
        _group_load(u, a, w)
    elif CELL == PG_GROUP_ANSWER:
        _group_answer(u, a, plan, w)
    else:
        comptime assert CELL == PG_GROUP, "optimize/program_cells.mojo: a launch"
        _group(u, a, plan, w, scr)
