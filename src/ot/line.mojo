# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TRANSPORT ON A LINE, column by column: the plans over ot/line_cells.mojo. Both sides are sorted (the arena's stable sort, by value
and then by column), their weights summed in that order, and the two running sums merged. All columns run together. No state."""
from ot.run import OtRun, ot_sized
from ot.scaling_cells import runs_of
from ot.words import (
    LQ_A, LQ_B, LQ_COL, LQ_COST, LQ_D, LQ_FROM, LQ_M, LQ_MASS, LQ_N, LQ_POWER, LQ_ROW, LQ_SHAPE, LQ_TO, LQ_WORDS, LQ_X, LQ_Y,
    OK_LN_ADD, OK_LN_CARRY, OK_LN_KEY, OK_LN_LEVEL, OK_LN_MERGE, OK_LN_PLAN, OK_LN_RUN, OK_LN_SHARE, OK_LN_TAKE, OK_LN_WEIGHT,
    OT_FOLD,
)


struct LineSide(ImplicitlyCopyable, Movable):
    """One side of a problem on a line: `rows` values a column, by the word they stand at, and their weights: a word at, and how far
    one column's are from the next (0: one list for all); `weights` -1: equal ones."""
    var values: Int
    var rows: Int
    var weights: Int
    var apart: Int

    def __init__(out self, values: Int, rows: Int, weights: Int, apart: Int):
        self.values = values
        self.rows = rows
        self.weights = weights
        self.apart = apart


struct _Sorted(ImplicitlyCopyable, Movable):
    var values: Int
    var rows: Int
    var sums: Int
    var totals: Int

    def __init__(out self, values: Int, rows: Int, sums: Int, totals: Int):
        self.values = values
        self.rows = rows
        self.sums = sums
        self.totals = totals


def _sorted(mut r: OtRun, side: LineSide, columns: Int) raises -> _Sorted:
    """A side's columns ascending, the rows they came from, and the running sums of their weights with every column's total."""
    var n = side.rows
    var count = n * columns
    ot_sized("ot", count)
    var by_value = r.m.order(side.values, count)
    var by_column = -1
    if columns > 1:
        var key = r.m.take_words(count)
        r.step[OK_LN_KEY](count, count, by_value, key, n)
        by_column = r.m.order(key, count)
    var values = r.m.take_words(count)
    var rows = r.m.take_ints(count)
    r.step[OK_LN_TAKE](count, 4 * count, by_value, by_column, n, side.values, values, rows)
    var sums = r.m.take_words(count)
    if side.weights < 0:
        r.step[OK_LN_SHARE](count, 4 * count, sums, n)
        var one = r.filled(columns, 1.0)
        return _Sorted(values, rows, sums, one)
    r.step[OK_LN_WEIGHT](count, 2 * count, side.weights, rows, sums, n, side.apart)
    var runs = columns * runs_of(n, OT_FOLD)
    var carried = r.m.take_words(runs)
    var totals = r.m.take_words(columns)
    r.step[OK_LN_RUN](runs, count, sums, n, carried)
    r.step[OK_LN_CARRY](columns, runs, 0, n, carried, totals)
    r.step[OK_LN_ADD](count, 2 * count, sums, n, carried)
    return _Sorted(values, rows, sums, totals)


struct Merged(Movable):
    """The pieces of the merged quantiles of every column: the description, where their costs, their masses and the rows they join stand,
    and how many a column has."""
    var s: Int
    var cost: Int
    var mass: Int
    var from_: Int
    var to: Int
    var pieces: Int
    var total_x: Int
    var total_y: Int

    def __init__(out self, s: Int, cost: Int, mass: Int, from_: Int, to: Int, pieces: Int, total_x: Int, total_y: Int):
        self.s = s
        self.cost = cost
        self.mass = mass
        self.from_ = from_
        self.to = to
        self.pieces = pieces
        self.total_x = total_x
        self.total_y = total_y


def line_transport(mut r: OtRun, x: LineSide, y: LineSide, columns: Int, p: Float64) raises -> Merged:
    """The optimal plans of the cost |x - y|^p, p >= 1, of `columns` problems. y's weights are brought to the total of x's."""
    var a = _sorted(r, x, columns)
    var b = _sorted(r, y, columns)
    if x.weights >= 0 or y.weights >= 0:
        r.step[OK_LN_LEVEL](y.rows * columns, 4 * y.rows * columns, b.sums, y.rows, b.totals, a.totals)
    var pieces = x.rows + y.rows
    var count = pieces * columns
    ot_sized("ot", count)
    var q = List[Int](length=LQ_WORDS, fill=0)
    q[LQ_N] = x.rows
    q[LQ_M] = y.rows
    q[LQ_D] = columns
    q[LQ_X] = a.values
    q[LQ_Y] = b.values
    q[LQ_A] = a.sums
    q[LQ_B] = b.sums
    q[LQ_ROW] = a.rows
    q[LQ_COL] = b.rows
    q[LQ_POWER] = r.number(p)
    q[LQ_SHAPE] = 1 if p == 1.0 else (2 if p == 2.0 else 0)
    q[LQ_COST] = r.m.take_words(count)
    q[LQ_MASS] = r.m.take_words(count)
    q[LQ_FROM] = r.m.take_ints(count)
    q[LQ_TO] = r.m.take_ints(count)
    var s = r.table(q)
    r.step[OK_LN_MERGE](count, 40 * count, s)
    return Merged(s, q[LQ_COST], q[LQ_MASS], q[LQ_FROM], q[LQ_TO], pieces, a.totals, b.totals)


def line_costs(mut r: OtRun, made: Merged, columns: Int) raises -> Int:
    """Every column's cost: the word they stand at."""
    return r.folded(made.cost, made.pieces, columns)


def line_plan(mut r: OtRun, made: Merged, n: Int, m: Int) raises -> Int:
    """The plan of a problem of one column, n x m: its word."""
    var plan = r.filled(n * m, 0.0)
    r.step[OK_LN_PLAN](made.pieces, made.pieces, made.s, plan)
    return plan
