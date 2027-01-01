# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Alternating least squares behind the C interface (recsys/als_cells.mojo has the mathematics): the fit, one side's rows from the other's, the
transpose of that step, and why a user's score is what it is.

A FIT: Y'Y of the items, every user's row in one launch, X'X of the users, every item's row in one launch, a pass. The Y'Y that a pass' loss
needs is the next pass' own. CARE: what a fit's launches read (the matrix both ways, the floats, the scratch) is made once; a pass allocates
nothing of its own beside the product's pool matrices, and the host reads nothing until the end. State: none."""
from cde.column import CdeArgs, CdeColumn, Words
from cde.request import Answers, all_finite
from cde.run import copy_words, fold_rows
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_shape_text
from recsys.als_cells import AlsLoss, AlsOtherBack, AlsPair, AlsRow, AlsValuesBack, AlsWhy, RowSize, als_scratch
from recsys.matrix import Interactions, RunHead, rs_refused, rs_shape
from recsys.rank_cells import Best
from recsys.run import (
    Products, Scratch, Table, rs_drawn, rs_filled, rs_fold_room, rs_given, rs_land_ints, rs_number, rs_place_ints, rs_plain_head, rs_ranges, rs_scratch,
    rs_seed, rs_table, rs_there, rs_whole,
)
from recsys.words import (
    A_GRAD, A_ITEMS, A_MATRIX, A_USERS, F_ALPHA, F_REG, I_DTYPE, Q_CG, Q_CG_STEPS, Q_EXPLICIT, Q_FACTORS, Q_FORM, Q_ITEM, Q_ITERATIONS, Q_LOSSES,
    Q_N, Q_WITH_X,
)
from core.sparse_admit import SPARSE_LAYOUT_BIT
from core.pinned_scalar import pk_inf

comptime _USER_STREAM = 200
comptime _ITEM_STREAM = 201


struct AlsAsk(ImplicitlyCopyable, Movable):
    """The settings every one of these calls has."""

    var explicit: Bool
    var reg: Float32
    var alpha: Float32

    def __init__(out self, q: F5IntPtr, f: F5FloatPtr, who: String) raises:
        self.explicit = q[unsafe_offset=Q_EXPLICIT] != 0
        self.reg = rs_number(f[unsafe_offset=F_REG], String("regularization"), who)
        self.alpha = rs_number(f[unsafe_offset=F_ALPHA], String("alpha"), who)


def _solved(at: Int, count: Int, there: Bool, who: String) raises:
    """Refuses rows that a matrix without an inverse left without numbers; after `finish`."""
    if not all_finite(at, count, there):
        raise rs_refused(who, "the least squares of a row have no one answer, or none in float32: give a larger regularization")


def _half[E: CdeColumn, SIDE: Int](mut col: E, m: Interactions, ask: AlsAsk, steps: Bool, given: CdeArgs, room: Scratch, k: Int) raises:
    """Every line of side SIDE, one launch."""
    var args = given
    args.d = m.value(SIDE)
    args.p = m.ints
    var lines = m.cols if SIDE == 1 else m.rows
    var work = (m.entries + lines) * k * (k + 2) + lines * k * k * k // 3
    if ask.explicit:
        if steps:
            rs_ranges[E, AlsRow[SIDE, True, True]](col, args, room, lines, 0, work)
        else:
            rs_ranges[E, AlsRow[SIDE, True, False]](col, args, room, lines, 0, work)
    elif steps:
        rs_ranges[E, AlsRow[SIDE, False, True]](col, args, room, lines, 0, work)
    else:
        rs_ranges[E, AlsRow[SIDE, False, False]](col, args, room, lines, 0, work)


def _start[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, k: Int, rows: Int, wide: Int, name: String, who: String, seed: UInt64, stream: Int,
                         dst: Words) raises:
    """The first rows of a table: the caller's, or drawn in [0, 0.01)."""
    if not rs_given(a, q, k):
        rs_drawn[E, False](col, dst, wide, seed, stream, Float32(0), Float32(0.01))
        return
    var given = rs_table(col, a, q, k, name, who)
    if given.rows != rows or given.wide != wide:
        raise rs_refused(who, name + " has shape " + f5_shape_text(rs_shape(q, k)) + " for " + String(rows) + " rows of " + String(wide)
                         + " factors")
    copy_words(col, given.words, dst)


def als_fit[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var who = String("als_fit")
    var ask = AlsAsk(q, f, who)
    var k = rs_whole(q[unsafe_offset=Q_FACTORS], 1, String("factors"), who)
    var passes = rs_whole(q[unsafe_offset=Q_ITERATIONS], 0, String("iterations"), who)
    var steps = q[unsafe_offset=Q_CG] != 0
    var seed = rs_seed(q, who)
    var head = RunHead(seed, k)
    head.a = rs_whole(q[unsafe_offset=Q_CG_STEPS], 1, String("cg_steps"), who)
    var m = Interactions(a, q, A_MATRIX, String("user_items"), who, True, head)
    var products = Products(a)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_USERS) or rs_there(a, q, A_ITEMS)
    var answers = Answers(there)
    var users_at = answers.place("user_factors", [m.rows, k])
    var items_at = answers.place("item_factors", [m.cols, k])
    var users = col.answer(users_at, m.rows * k, there)
    var items = col.answer(items_at, m.cols * k, there)
    _start(col, a, q, A_USERS, m.rows, k, String("user_factors"), who, seed, _USER_STREAM, users)
    _start(col, a, q, A_ITEMS, m.cols, k, String("item_factors"), who, seed, _ITEM_STREAM, items)
    var told = q[unsafe_offset=Q_LOSSES] != 0 and passes > 0
    var losses_at = answers.place("losses", [passes if told else 0])
    var losses = Words()
    var parts = Words()
    var fold = Words()
    if told:
        losses = col.answer(losses_at, passes, there)
        parts = col.rent(m.rows + m.cols)
        fold = rs_fold_room(col, m.rows + m.cols)
    var squares = col.rent(k * k)
    var floats = col.put([ask.reg, ask.alpha])
    var room = rs_scratch(col, als_scratch(k, steps), max(m.rows, m.cols))
    var of_users = CdeArgs()
    of_users.a = users
    of_users.b = items
    of_users.c = squares
    of_users.e = floats
    of_users.h = users
    var of_items = of_users
    of_items.a = items
    of_items.b = users
    of_items.h = items
    if not ask.explicit:
        products.times(items, m.cols, items, m.cols, k, squares, True)
    for turn in range(passes):  # driver-loop: over the passes
        _half[E, 0](col, m, ask, steps, of_users, room, k)
        if not ask.explicit:
            products.times(users, m.rows, users, m.rows, k, squares, True)
        _half[E, 1](col, m, ask, steps, of_items, room, k)
        if not ask.explicit and (turn + 1 < passes or told):
            products.times(items, m.cols, items, m.cols, k, squares, True)
        if told:
            _loss(col, m, ask, of_users, parts, fold, losses.part(turn, 1), k)
    col.land(users, users_at, there)
    col.land(items, items_at, there)
    if told:
        col.land(losses, losses_at, there)
    col.finish()
    _solved(users_at, m.rows * k, there, who)
    _solved(items_at, m.cols * k, there, who)
    answers.mint(result)
    m.keep()


def _loss[E: CdeColumn](mut col: E, m: Interactions, ask: AlsAsk, of_users: CdeArgs, parts: Words, fold: Words, dst: Words, k: Int) raises:
    """The loss of the rows as they are, one number."""
    var args = of_users
    args.d = m.value(0)
    args.p = m.ints
    args.h = parts
    var work = (m.entries + m.rows * k) * k
    if ask.explicit:
        col.cells[AlsLoss[True]](m.rows, 0, 0, args, work)
    else:
        col.cells[AlsLoss[False]](m.rows, 0, 0, args, work)
    args.a = of_users.b
    col.cells[RowSize](m.cols, 0, m.rows, args, m.cols * k)
    fold_rows(col, parts, m.rows + m.cols, 1, dst, fold)


struct AlsStep(Movable):
    """One side's half-step as the three calls below begin it: the matrix by that side's lines, the other side's rows, its Y'Y and the floats."""

    var ask: AlsAsk
    var other: Table
    var m: Interactions
    var args: CdeArgs
    var k: Int

    def __init__[E: CdeColumn](out self, mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, products: Products, matrix: String, factors: String,
                               who: String, both: Bool, item: Int) raises:
        self.ask = AlsAsk(q, f, who)
        self.other = rs_table(col, a, q, A_ITEMS, factors, who)
        self.k = self.other.wide
        var head = RunHead(UInt64(0), self.k)
        head.a = item
        self.m = Interactions(a, q, A_MATRIX, matrix, who, both, head)
        if self.m.cols != self.other.rows:
            raise rs_refused(who, matrix + " has " + String(self.m.cols) + " columns and " + factors + " " + String(self.other.rows) + " rows")
        var args = CdeArgs()
        args.b = self.other.words
        args.d = self.m.value(0)
        args.e = col.put([self.ask.reg, self.ask.alpha])
        args.p = self.m.ints
        if not self.ask.explicit:
            args.c = col.rent(self.k * self.k)
            products.times(self.other.words, self.other.rows, self.other.words, self.other.rows, self.k, args.c, True)
        self.args = args


def _named(q: F5IntPtr, mut who: String, mut matrix: String, mut factors: String):
    """The words of the function that was called: of users (Q_FORM 0) or of items."""
    var items = q[unsafe_offset=Q_FORM] != 0
    who = String("als_recalculate_item") if items else String("als_recalculate_user")
    matrix = String("item_users") if items else String("user_items")
    factors = String("user_factors") if items else String("item_factors")


def als_recalculate[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The rows of one side from the other's: one half-step by the exact solve."""
    var who = String("")
    var matrix = String("")
    var factors = String("")
    _named(q, who, matrix, factors)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_ITEMS)
    var step = AlsStep(col, a, q, f, Products(a), matrix, factors, who, False, 0)
    var rows = step.m.rows
    var k = step.k
    var answers = Answers(there)
    var at = answers.place("factors", [rows, k])
    var args = step.args
    args.h = col.answer(at, rows * k, there)
    var room = rs_scratch(col, als_scratch(k, False), rows)
    _half[E, 0](col, step.m, step.ask, False, args, room, k)
    col.land(args.h, at, there)
    col.finish()
    _solved(at, rows * k, there, who)
    answers.mint(result)
    step.m.keep()


def als_recalculate_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The gradient in the other side's rows, and in a dense matrix' numbers, from that in the rows `als_recalculate` answers."""
    var who = String("als_recalculate_vjp")
    var products = Products(a)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_ITEMS) or rs_there(a, q, A_GRAD)
    var step = AlsStep(col, a, q, f, products, String("interactions"), String("other_factors"), who, True, 0)
    var rows = step.m.rows
    var cols = step.m.cols
    var k = step.k
    var given = rs_table(col, a, q, A_GRAD, String("grad_factors"), who)
    if given.rows != rows or given.wide != k:
        raise rs_refused(who, "grad_factors has the shape of the rows, (" + String(rows) + ", " + String(k) + "), got "
                         + f5_shape_text(rs_shape(q, A_GRAD)))
    var with_x = q[unsafe_offset=Q_WITH_X] != 0
    if with_x and (q[unsafe_offset=I_DTYPE + A_MATRIX] & SPARSE_LAYOUT_BIT) != 0:
        raise rs_refused(who, "the gradient in the interactions is that of a dense array's numbers: pass with_grad_interactions=False for a sparse matrix")
    var x = col.rent(rows * k)
    var l = col.rent(rows * k)
    var pair = step.args
    pair.a = given.words
    pair.f = x
    pair.h = l
    var room = rs_scratch(col, k * k, rows)
    var work = (step.m.entries + rows) * k * (k + 2) + rows * k * k * k // 3
    if step.ask.explicit:
        rs_ranges[E, AlsPair[True]](col, pair, room, rows, 0, work)
    else:
        rs_ranges[E, AlsPair[False]](col, pair, room, rows, 0, work)
    var answers = Answers(there)
    var at = answers.place("grad_other_factors", [cols, k])
    var back = step.args
    back.a = x
    back.f = l
    back.d = step.m.value(1)
    back.h = col.answer(at, cols * k, there)
    if step.ask.explicit:
        col.cells[AlsOtherBack[True]](cols, 0, 0, back, 6 * step.m.entries * k)
    else:
        back.c = col.rent(k * k)
        products.times(l, rows, x, rows, k, back.c, True)
        col.cells[AlsOtherBack[False]](cols, 0, 0, back, 6 * step.m.entries * k + cols * k * k)
    col.land(back.h, at, there)
    var x_at = 0
    if with_x:
        x_at = answers.place("grad_interactions", [rows, cols])
        back.d = step.m.value(0)
        back.h = col.answer(x_at, rows * cols, there)
        if step.ask.explicit:
            col.cells[AlsValuesBack[True]](rows, 0, 0, back, rows * cols + 4 * step.m.entries * k)
        else:
            col.cells[AlsValuesBack[False]](rows, 0, 0, back, rows * cols + 4 * step.m.entries * k)
        col.land(back.h, x_at, there)
    col.finish()
    _solved(at, cols * k, there, who)
    answers.mint(result)
    step.m.keep()


def als_explain[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """A user's score of an item as a sum over the items the user has."""
    var who = String("als_explain")
    var item = q[unsafe_offset=Q_ITEM]
    var most = rs_whole(q[unsafe_offset=Q_N], 1, String("N"), who)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_ITEMS)
    var step = AlsStep(col, a, q, f, Products(a), String("user_items"), String("item_factors"), who, False, item)
    var cols = step.m.cols
    if step.m.rows != 1:
        raise rs_refused(who, "user_items is one user's row, got " + String(step.m.rows) + " rows")
    if item < 0 or item >= cols:
        raise rs_refused(who, "itemid is " + String(item) + ": the items are 0 .. " + String(cols - 1))
    var n = min(most, cols)
    var answers = Answers(there)
    var total_at = answers.place("total_score", List[Int]())
    var ids_at = 0
    var ids = rs_place_ints(col, answers, String("ids"), [n], ids_at)
    var parts_at = answers.place("contributions", [n])
    var parts = col.rent(cols)
    rs_filled(col, parts, -pk_inf())
    var why = step.args
    why.f = col.answer(total_at, 1, there)
    why.g = col.rent(step.k * step.k + step.k)
    why.h = parts
    col.cells[AlsWhy](1, 0, 0, why, (step.m.entries + step.k) * step.k * step.k)
    var best = CdeArgs()
    best.a = parts
    best.h = col.answer(parts_at, n, there)
    best.p = rs_plain_head(col, 1, cols, 1)
    best.q = ids
    col.cells[Best](1, 0, n << 2, best, 4 * cols)
    col.land(why.f, total_at, there)
    col.land(best.h, parts_at, there)
    rs_land_ints(col, ids, ids_at, there)
    col.finish()
    _solved(total_at, 1, there, who)
    answers.mint(result)
    step.m.keep()
