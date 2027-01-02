# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Alternating least squares behind the C interface (recsys/als_cells.mojo has the mathematics): the fit, one side's rows from the other's, the
transpose of that step, and why a user's score is what it is. The half-step is the library's one body, x_decomp/als_cells.mojo, asked for through
x_decomp's table (recsys/run.mojo `Products.least_squares`); mojolearn.AlternatingLeastSquares is the other caller.

A FIT: Y'Y of the items, every user's row in one launch, X'X of the users, every item's row in one launch, a pass. The Y'Y that a pass' loss
needs is the next pass' own. CARE: what a fit's launches read (the matrix both ways, the floats, the scratch) is made once; a pass allocates
nothing of its own beside the product's pool matrices, and the host reads nothing until the end. State: none."""
from cde.column import CdeArgs, CdeColumn, Words
from cde.request import Answers, all_finite
from cde.row_sums import fold_rows
from cde.run import copy_words
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_shape_text
from recsys.als_cells import AlsLoss, AlsOtherBack, AlsPair, AlsValuesBack, AlsWhy, RowSize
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
from x_decomp.als_cells import ALS_RAISED, ALS_RATED, ALS_WEIGHED, als_listed_words

comptime _USER_STREAM = 200
comptime _ITEM_STREAM = 201


struct AlsAsk(ImplicitlyCopyable, Movable):
    """The settings every one of these calls has."""

    var explicit: Bool
    var weights: Int  # what a stored number says (x_decomp/als_cells.mojo W)
    var reg: Float32
    var alpha: Float32

    def __init__(out self, q: F5IntPtr, f: F5FloatPtr, who: String) raises:
        self.explicit = q[unsafe_offset=Q_EXPLICIT] != 0
        self.weights = ALS_RATED if self.explicit else ALS_RAISED
        self.reg = rs_number(f[unsafe_offset=F_REG], String("regularization"), who)
        self.alpha = rs_number(f[unsafe_offset=F_ALPHA], String("alpha"), who)

    def __init__(out self, weights: Int, reg: Float32):
        """The estimator's: its matrix holds the confidences themselves, or ratings."""
        self.explicit = weights == ALS_RATED
        self.weights = weights
        self.reg = reg
        self.alpha = Float32(1)


def als_solved(at: Int, count: Int, there: Bool, who: String) raises:
    """Refuses rows that a matrix without an inverse left without numbers; after `finish`."""
    if not all_finite(at, count, there):
        raise rs_refused(who, "the least squares of a row have no one answer, or none in float32: give a larger regularization")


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
    var steps = rs_whole(q[unsafe_offset=Q_CG_STEPS], 1, String("cg_steps"), who)
    if q[unsafe_offset=Q_CG] == 0:
        steps = 0  # (the exact solve)
    var seed = rs_seed(q, who)
    var head = RunHead(seed, k)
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
    if told:
        losses = col.answer(losses_at, passes, there)
    var run = AlsPasses(col, m, ask, users, items, k, steps, told)
    run.go(col, products, m, ask, passes, losses)
    col.land(users, users_at, there)
    col.land(items, items_at, there)
    if told:
        col.land(losses, losses_at, there)
    col.finish()
    als_solved(users_at, m.rows * k, there, who)
    als_solved(items_at, m.cols * k, there, who)
    answers.mint(result)
    m.keep()


struct AlsPasses(ImplicitlyCopyable, Movable):
    """The passes of a fit, for als_fit and for the estimator (recsys/als_estimator.mojo): what their launches read and write, rented once."""

    var users: Words
    var items: Words
    var k: Int
    var steps: Int
    var told: Bool
    var squares: Words
    var room: Scratch
    var parts: Words
    var fold: Words
    var judged: CdeArgs  # what a pass' loss reads

    def __init__[E: CdeColumn](out self, mut col: E, m: Interactions, ask: AlsAsk, users: Words, items: Words, k: Int, steps: Int, told: Bool) raises:
        self.users = users
        self.items = items
        self.k = k
        self.steps = steps
        self.told = told
        self.parts = Words()
        self.fold = Words()
        if told:
            self.parts = col.rent(m.rows + m.cols)
            self.fold = rs_fold_room(col, m.rows + m.cols)
        self.squares = col.rent(k * k)
        self.room = rs_scratch(col, als_listed_words(k, steps), max(m.rows, m.cols))
        var judged = CdeArgs()  # (made as a local and moved in whole: a field of a field is not replaced in place)
        judged.a = users
        judged.b = items
        judged.c = self.squares
        if told:
            judged.e = col.put([ask.reg, ask.alpha])
        self.judged = judged^

    def go[E: CdeColumn](self, mut col: E, products: Products, m: Interactions, ask: AlsAsk, passes: Int, losses: Words) raises:
        """The passes, queued; the loss after each to `losses` where they are told."""
        var users = self.users
        var items = self.items
        var squares = self.squares
        var k = self.k
        if not ask.explicit:
            products.times(items, m.cols, items, m.cols, k, squares, True)
        for turn in range(passes):  # driver-loop: over the passes
            products.least_squares(m, 0, ask.weights, items, squares, users, k, self.steps, ask.reg, ask.alpha, self.room)
            if not ask.explicit:
                products.times(users, m.rows, users, m.rows, k, squares, True)
            products.least_squares(m, 1, ask.weights, users, squares, items, k, self.steps, ask.reg, ask.alpha, self.room)
            if not ask.explicit and (turn + 1 < passes or self.told):
                products.times(items, m.cols, items, m.cols, k, squares, True)
            if self.told:
                _loss(col, m, ask, self.judged, self.parts, self.fold, losses.part(turn, 1), k)


def _loss[E: CdeColumn](mut col: E, m: Interactions, ask: AlsAsk, judged: CdeArgs, parts: Words, fold: Words, dst: Words, k: Int) raises:
    """The loss of the rows as they are, one number."""
    var args = judged
    args.d = m.value(0)
    args.p = m.ints
    args.h = parts
    var work = (m.entries + m.rows * k) * k
    if ask.explicit:
        col.cells[AlsLoss[ALS_RATED]](m.rows, 0, 0, args, work)
    elif ask.weights == ALS_WEIGHED:
        col.cells[AlsLoss[ALS_WEIGHED]](m.rows, 0, 0, args, work)
    else:
        col.cells[AlsLoss[ALS_RAISED]](m.rows, 0, 0, args, work)
    args.a = judged.b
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
    var products = Products(a)
    var step = AlsStep(col, a, q, f, products, matrix, factors, who, False, 0)
    var rows = step.m.rows
    var k = step.k
    var answers = Answers(there)
    var at = answers.place("factors", [rows, k])
    var made = col.answer(at, rows * k, there)
    var room = rs_scratch(col, als_listed_words(k, 0), rows)
    products.least_squares(step.m, 0, step.ask.weights, step.args.b, step.args.c, made, k, 0, step.ask.reg, step.ask.alpha, room)
    col.land(made, at, there)
    col.finish()
    als_solved(at, rows * k, there, who)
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
        rs_ranges[E, AlsPair[ALS_RATED]](col, pair, room, rows, 0, work)
    else:
        rs_ranges[E, AlsPair[ALS_RAISED]](col, pair, room, rows, 0, work)
    var answers = Answers(there)
    var at = answers.place("grad_other_factors", [cols, k])
    var back = step.args
    back.a = x
    back.f = l
    back.d = step.m.value(1)
    back.h = col.answer(at, cols * k, there)
    if step.ask.explicit:
        col.cells[AlsOtherBack[ALS_RATED]](cols, 0, 0, back, 6 * step.m.entries * k)
    else:
        back.c = col.rent(k * k)
        products.times(l, rows, x, rows, k, back.c, True)
        col.cells[AlsOtherBack[ALS_RAISED]](cols, 0, 0, back, 6 * step.m.entries * k + cols * k * k)
    col.land(back.h, at, there)
    var x_at = 0
    if with_x:
        x_at = answers.place("grad_interactions", [rows, cols])
        back.d = step.m.value(0)
        back.h = col.answer(x_at, rows * cols, there)
        if step.ask.explicit:
            col.cells[AlsValuesBack[ALS_RATED]](rows, 0, 0, back, rows * cols + 4 * step.m.entries * k)
        else:
            col.cells[AlsValuesBack[ALS_RAISED]](rows, 0, 0, back, rows * cols + 4 * step.m.entries * k)
        col.land(back.h, x_at, there)
    col.finish()
    als_solved(at, cols * k, there, who)
    answers.mint(result)
    step.m.keep()


def als_why[E: CdeColumn](mut col: E, args: CdeArgs, ask: AlsAsk, k: Int, m: Interactions, n: Int, total: Words, ids: Words, listed: Words) raises:
    """The score of item RI_A of m's ints for its one user, to `total`, and the n items that add the most to it: `ids` and `listed`. `args`: b the
    items' rows, c their Y'Y (of ratings none), d the user's numbers, e the penalty and alpha, p m's ints."""
    var parts = col.rent(m.cols)
    rs_filled(col, parts, -pk_inf())
    var why = args
    why.f = total
    why.g = col.rent(k * k + k)
    why.h = parts
    var work = (m.entries + k) * k * k
    if ask.explicit:
        col.cells[AlsWhy[ALS_RATED]](1, 0, 0, why, work)
    elif ask.weights == ALS_WEIGHED:
        col.cells[AlsWhy[ALS_WEIGHED]](1, 0, 0, why, work)
    else:
        col.cells[AlsWhy[ALS_RAISED]](1, 0, 0, why, work)
    var best = CdeArgs()
    best.a = parts
    best.h = listed
    best.p = rs_plain_head(col, 1, m.cols, 1)
    best.q = ids
    col.cells[Best](1, 0, n << 2, best, 4 * m.cols)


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
    var total = col.answer(total_at, 1, there)
    var listed = col.answer(parts_at, n, there)
    als_why(col, step.args, step.ask, step.k, step.m, n, total, ids, listed)
    col.land(total, total_at, there)
    col.land(listed, parts_at, there)
    rs_land_ints(col, ids, ids_at, there)
    col.finish()
    als_solved(total_at, 1, there, who)
    answers.mint(result)
    step.m.keep()
