# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STEPS OF TRANSPORT ON A LINE, column by column (ot/line.mojo queues them). With x and y sorted and A, B the running sums of
their weights, the optimal plan of every cost |x - y|^p, p >= 1, is the merge of the two quantile functions: the breakpoints of A
and B put in one ascending list cut the mass in n + m pieces, and piece k joins the item i of x and the item j of y whose steps it
lies in, with the mass

    min(A_i, B_j) - max(A_(i-1), B_(j-1)).

Piece k is found by itself, by bisection along the merge's k-th diagonal (a breakpoint of A before an equal one of B), a thread a
piece. A running sum is made in runs of OT_FOLD, their totals carried by one thread a column, so its order is fixed.

No launch, no allocation, no state."""
from core.d64_words import D64, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dle, dmax, dmin, dmul, dpow, dsub
from core.step_run import StepInts
from core.step_words import StepInt32s, StepUInt64s
from formats.sparse_make_body import sort_key
from ot.scaling_cells import runs_of
from ot.words import (
    LQ_A, LQ_B, LQ_COL, LQ_COST, LQ_FROM, LQ_M, LQ_MASS, LQ_N, LQ_POWER, LQ_ROW, LQ_SHAPE, LQ_TO, LQ_X, LQ_Y, OK_LN_ADD, OK_LN_CARRY,
    OK_LN_KEY, OK_LN_LEVEL, OK_LN_MERGE, OK_LN_PLAN, OK_LN_RUN, OK_LN_SHARE, OK_LN_TAKE, OK_LN_WEIGHT, OT_FOLD,
)


@always_inline
def _powered(gap: D64, shape: Int, p: D64) -> D64:
    """The gap to the power: 1 the gap, 2 its square, 0 any."""
    if shape == 1:
        return gap
    if shape == 2:
        return dmul(gap, gap)
    return dpow(gap, p) if dgt(gap, D64_ZERO) else D64_ZERO


@always_inline
def line_step[KIND: Int](t: Int, q: StepInts, i: StepInt32s, u: StepUInt64s):
    """Item t of a step; each says its numbers."""
    comptime if KIND == OK_LN_KEY:  # word a1 + t: the column, of a2 items, of the item int a0 + t names
        u.store(q.a1 + t, sort_key(Int(i.load(q.a0 + t)) // q.a2))
    elif KIND == OK_LN_TAKE:  # the order by value at a0, then by column at a1 (-1: one column); a2 items a column, values at a3
        var at = t if q.a1 < 0 else Int(i.load(q.a1 + t))
        var id = Int(i.load(q.a0 + at))
        u.store(q.a4 + t, u.load(q.a3 + id))
        i.store(q.a5 + t, Int32(id % q.a2))
    elif KIND == OK_LN_WEIGHT:  # weights at a0, a4 words from one column to the next; the rows at a1; to a2, a3 items a column
        u.store(q.a2 + t, u.load(q.a0 + (t // q.a3) * q.a4 + Int(i.load(q.a1 + t))))
    elif KIND == OK_LN_RUN:  # the weights at a0, a1 a column; the runs' totals to a2
        var runs = runs_of(q.a1, OT_FOLD)
        var column = t // runs
        var first = (t - column * runs) * OT_FOLD
        var acc = D64_ZERO
        for k in range(first, min(first + OT_FOLD, q.a1)):  # the run's weights
            acc = dadd(acc, u.load(q.a0 + column * q.a1 + k))
            u.store(q.a0 + column * q.a1 + k, acc)
        u.store(q.a2 + t, acc)
    elif KIND == OK_LN_CARRY:  # the runs' totals at a2, a1 weights a column; a column's total to a3
        var runs = runs_of(q.a1, OT_FOLD)
        var acc = D64_ZERO
        for r in range(t * runs, (t + 1) * runs):  # the column's runs
            var here = u.load(q.a2 + r)
            u.store(q.a2 + r, acc)
            acc = dadd(acc, here)
        u.store(q.a3 + t, acc)
    elif KIND == OK_LN_ADD:
        var column = t // q.a1
        var run = column * runs_of(q.a1, OT_FOLD) + (t - column * q.a1) // OT_FOLD
        u.store(q.a0 + t, dadd(u.load(q.a0 + t), u.load(q.a2 + run)))
    elif KIND == OK_LN_SHARE:  # to a0, a1 items a column
        u.store(q.a0 + t, ddiv(dfrom_int(t % q.a1 + 1), dfrom_int(q.a1)))
    elif KIND == OK_LN_LEVEL:  # the sums at a0, a1 a column, of the totals at a2, brought to those at a3
        var column = t // q.a1
        var whole = u.load(q.a3 + column)
        if t % q.a1 == q.a1 - 1:
            u.store(q.a0 + t, whole)
        else:
            u.store(q.a0 + t, ddiv(dmul(u.load(q.a0 + t), whole), u.load(q.a2 + column)))
    elif KIND == OK_LN_MERGE:  # the description at a0
        var s = q.a0
        var n = Int(i.load(s + LQ_N))
        var m = Int(i.load(s + LQ_M))
        var column = t // (n + m)
        var piece = t - column * (n + m)
        var a = Int(i.load(s + LQ_A)) + column * n
        var b = Int(i.load(s + LQ_B)) + column * m
        var low = max(0, piece - m)
        var high = min(piece, n)
        while low < high:  # bisection: how many of A's breakpoints stand before this piece
            var mid = (low + high) // 2
            if dle(u.load(a + mid), u.load(b + piece - mid - 1)):
                low = mid + 1
            else:
                high = mid
        var j = piece - low
        var mass = D64_ZERO
        var cost = D64_ZERO
        var from_ = 0
        var to = 0
        if low < n and j < m:
            var start = D64_ZERO
            if low > 0:
                start = u.load(a + low - 1)
            if j > 0:
                start = dmax(start, u.load(b + j - 1))
            mass = dmax(dsub(dmin(u.load(a + low), u.load(b + j)), start), D64_ZERO)
            var gap = dabs(dsub(u.load(Int(i.load(s + LQ_X)) + column * n + low), u.load(Int(i.load(s + LQ_Y)) + column * m + j)))
            cost = dmul(mass, _powered(gap, Int(i.load(s + LQ_SHAPE)), u.load(Int(i.load(s + LQ_POWER)))))
            from_ = Int(i.load(Int(i.load(s + LQ_ROW)) + column * n + low))
            to = Int(i.load(Int(i.load(s + LQ_COL)) + column * m + j))
        u.store(Int(i.load(s + LQ_COST)) + t, cost)
        u.store(Int(i.load(s + LQ_MASS)) + t, mass)
        i.store(Int(i.load(s + LQ_FROM)) + t, Int32(from_))
        i.store(Int(i.load(s + LQ_TO)) + t, Int32(to))
    else:
        comptime assert KIND == OK_LN_PLAN  # the description at a0; the plan, of one column, at a1
        var s = q.a0
        var mass = u.load(Int(i.load(s + LQ_MASS)) + t)
        if dgt(mass, D64_ZERO):
            u.store(q.a1 + Int(i.load(Int(i.load(s + LQ_FROM)) + t)) * Int(i.load(s + LQ_M)) + Int(i.load(Int(i.load(s + LQ_TO)) + t)),
                    mass)
