# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""LISTS OF POINTS on a column of mojolearn.bayesopt, one function a launch: which points of a baseline are ever the best, the rows that are kept,
a gradient put back at the points that were given, which choices are among points to be avoided, how many, and the best of those left. The
words: bayesopt/words.mojo; what calls them: bayesopt/acquire.mojo, loop.mojo, model_pull.mojo. No allocation, no state."""
from core.d64_words import D64_ONE, D64_ZERO, deq, dfrom_f32, dfrom_int, dgt, dto_f32, dto_int
from optimize.quad_words import QuadArgs
from bayesopt.fit_cells import bw
from bayesopt.kernel import BW
from bayesopt.words import PK_REF, PK_SLOPES, W_M, W_PICK, W_S


@always_inline
def bo_kept(t: Int, a: QuadArgs, w: BW):
    """BC_KEPT. 1 where point t of the front is what a sample counts an improvement from (BC_PICK told it), else 0, to i0 + t."""
    var each = PK_SLOPES + bw(w, W_M)
    var picks = w.unsafe_offset(bw(w, W_PICK) + PK_REF)
    var found = D64_ZERO
    for s in range(bw(w, W_S)):  # the samples
        if dto_int(picks[unsafe_offset=s * each]) == t:
            found = D64_ONE
            break
    w[unsafe_offset=a.i0 + t] = found


@always_inline
def bo_gather(u: Int, a: QuadArgs, w: BW):
    """BC_GATHER. Number u = (row, variable) of the rows kept, to i0 + u: rows of i3 numbers at i1, their places at i2."""
    var row = u // a.i3
    w[unsafe_offset=a.i0 + u] = w[unsafe_offset=a.i1 + dto_int(w[unsafe_offset=a.i2 + row]) * a.i3 + u - row * a.i3]


@always_inline
def bo_scatter(u: Int, a: QuadArgs, w: BW):
    """BC_SCATTER. Number u = (point given, variable) of a gradient, to i0 + u: that of the row at i1, of i4, whose place at i2 is this point, and 0
    where no row's is. i3: the variables."""
    var point = u // a.i3
    var found = D64_ZERO
    for t in range(a.i4):  # the front's points
        if dto_int(w[unsafe_offset=a.i2 + t]) == point:
            found = w[unsafe_offset=a.i1 + t * a.i3 + u - point * a.i3]
            break
    w[unsafe_offset=a.i0 + u] = found


@always_inline
def bo_avoided(t: Int, a: QuadArgs, w: BW):
    """BC_AVOIDED. 1 where row t at i1 is one of the i4 rows at i2, else 0, to i0 + t. i3: the numbers of a row."""
    var found = D64_ZERO
    for r in range(a.i4):  # the rows to avoid
        var same = True
        for j in range(a.i3):  # the variables
            if not deq(w[unsafe_offset=a.i1 + t * a.i3 + j], w[unsafe_offset=a.i2 + r * a.i3 + j]):
                same = False
                break
        if same:
            found = D64_ONE
            break
    w[unsafe_offset=a.i0 + t] = found


@always_inline
def bo_tally(u: Int, a: QuadArgs, w: BW):
    """BC_TALLY. The sum of run u, of i3 numbers, of the i2 whole numbers at i1, to i0 + u."""
    var total = 0
    for e in range(u * a.i3, min((u + 1) * a.i3, a.i2)):  # the run
        total += dto_int(w[unsafe_offset=a.i1 + e])
    w[unsafe_offset=a.i0 + u] = dfrom_int(total)


@always_inline
def bo_best[OF_RUNS: Bool](u: Int, a: QuadArgs, w: BW):
    """BC_BEST. The place of the largest of the values at i1, compared as the float32 numbers they are answered as, whose word at i4 is 0: the
    first of equal ones, a value that is not a number passed over, -1 where there is none. Of run u, of i3 places of i2, to i0 + u; or,
    OF_RUNS, of the i2 places at i5 that the runs found, to i0, its value behind it, and, i6 being 1, its word at i4 is set: it is not taken
    again."""
    var best = -1
    var top = D64_ZERO
    var first = 0
    var last = a.i2
    comptime if not OF_RUNS:
        first = u * a.i3
        last = min(first + a.i3, a.i2)
    for e in range(first, last):  # the run, or the runs
        var place = e
        comptime if OF_RUNS:
            place = dto_int(w[unsafe_offset=a.i5 + e])
            if place < 0:
                continue
        else:
            if dgt(w[unsafe_offset=a.i4 + e], D64_ZERO):
                continue
        var value = dfrom_f32(dto_f32(w[unsafe_offset=a.i1 + place]))
        if deq(value, value) and (best < 0 or dgt(value, top)):
            best = place
            top = value
    w[unsafe_offset=a.i0 + u] = dfrom_int(best)
    comptime if OF_RUNS:
        w[unsafe_offset=a.i0 + 1] = top
        if best >= 0 and a.i6 == 1:
            w[unsafe_offset=a.i4 + best] = D64_ONE
