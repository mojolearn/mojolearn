# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The transposes of lists of scores, of neighbours, of the weightings and of a score explained behind the C interface (recsys/back_cells.mojo has
the mathematics). Each is given what its function was given, what it chose (the items listed, the neighbours kept) and the gradient in its
numbers, and answers the gradients in the numbers it read.

CARE: once a call; a handful of launches, nothing by hand of the host but their order. Of whole numbers the caller gives one word comes home,
whether one is out of range. What neighbours recommend keeps the gradients in the scores as rows x columns. State: none."""
from cde.column import CdeArgs, CdeColumn, Words
from cde.request import Answers, all_finite
from cde.run import fold_rows
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text
from core.sparse_admit import SPARSE_LAYOUT_BIT
from recsys.als_entry import AlsStep
from recsys.back_cells import (
    LinePull, NoneLast, NumbersBack, PartPull, PlaceKept, ProductsBack, RowBack, RowRepeated, ScoresSpread, SimilarBack, UnitBack, WhyItemsBack,
    WhyNumberBack, WhySolved,
)
from recsys.matrix import HeldInts, Interactions, RunHead, rs_refused, rs_shape
from recsys.rank_cells import LineSize, Over, RowsUnit, WEIGHT_BM25, WEIGHT_COSINE, WEIGHT_NONE, WEIGHT_TFIDF
from recsys.rank_entry import asked_rows, neighbour_rows, not_negative, weigh_kind, weight_floats
from recsys.run import Products, Table, rs_by_line, rs_filled, rs_fold_room, rs_table, rs_there, rs_within
from recsys.sgd_entry import PairBars, _joined, _part
from recsys.words import (
    A_GRAD, A_ITEMS, A_ITEM_BIAS, A_MATRIX, A_OTHERS, A_SECOND, A_THIRD, A_USERS, A_USER_BIAS, I_DTYPE, Q_BY_USER, Q_FORM, Q_ITEM, Q_WEIGHTING,
    Q_WITH_X,
)

comptime _MOST = 2147483647


# ---------------------------------------------------------------- what the caller gives back


def _pulls[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, k: Int, count: Int, name: String, what: String, who: String) raises -> Words:
    """Array k, a gradient of `count` numbers."""
    var shape = rs_shape(q, k)
    if a[unsafe_offset=k] == 0 or f5_count(shape) != count:
        raise rs_refused(who, name + " has " + what + ", " + String(count) + " in all, got shape " + f5_shape_text(shape))
    return col.lend(a[unsafe_offset=k], count, rs_there(a, q, k))


def _chosen[E: CdeColumn](mut col: E, mut held: HeldInts, a: F5IntPtr, q: F5IntPtr, k: Int, lines: Int, below: Int, name: String,
                          who: String) raises -> Words:
    """Array k, `lines` lists of whole numbers from -1 to `below` - 1."""
    var count = f5_count(rs_shape(q, k))
    if a[unsafe_offset=k] == 0 or count < 1 or count % lines != 0:
        raise rs_refused(who, name + " has a list for each of " + String(lines) + ", got shape " + f5_shape_text(rs_shape(q, k)))
    var words = held.take(a[unsafe_offset=k], count, on_device(q[unsafe_offset=I_DTYPE + k]))
    rs_within[E, -1](col, words, below, name, who)
    return words


def _dense_only(q: F5IntPtr, name: String, flag: String, who: String) raises:
    if (q[unsafe_offset=I_DTYPE + A_MATRIX] & SPARSE_LAYOUT_BIT) != 0:
        raise rs_refused(who, "the gradient in " + name + " is that of a dense array's numbers" + flag)


def _by_place[E: CdeColumn](mut col: E, near: Words, lines: Int) raises -> Interactions:
    """The places of a table of whole numbers by the line they name; those of a -1 behind the others."""
    var args = CdeArgs()
    args.p = near
    args.q = col.rent_ints(near.count)
    col.cells[NoneLast](near.count, 0, lines, args, near.count)
    return rs_by_line(col, List[Words](length=1, fill=args.q), lines + 1, 0)


# ---------------------------------------------------------------- lists


def lists_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Of `recommend` in both tables, or (Q_FORM 1) of `similar_items` and `similar_users` in theirs."""
    var alike = q[unsafe_offset=Q_FORM] != 0
    var who = String("similar_vjp") if alike else String("recommend_vjp")
    var y = rs_table(col, a, q, A_ITEMS, String("factors") if alike else String("item_factors"), who)
    var x = y
    if not alike:
        x = rs_table(col, a, q, A_USERS, String("user_factors"), who)
    if x.wide != y.wide:
        raise rs_refused(who, "user_factors has rows of " + String(x.wide) + " numbers and item_factors of " + String(y.wide))
    var k = x.wide
    var held = HeldInts()
    var rows = asked_rows(col, held, a, q, x.rows, String("itemid") if alike else String("userid"), who)
    var ids = _chosen(col, held, a, q, A_SECOND, rows.count, y.rows, String("ids"), who)
    var given = _pulls(col, a, q, A_GRAD, ids.count, String("grad_scores"), String("the shape of ids"), who)
    var n = ids.count // rows.count
    var kept = CdeArgs()
    kept.a = given
    kept.p = ids
    kept.q = col.rent_ints(ids.count)
    kept.h = col.rent(ids.count)
    col.cells[PlaceKept](ids.count, 0, 0, kept, ids.count)
    var query = CdeArgs()
    query.p = rows
    query.q = col.rent_ints(ids.count)
    col.cells[RowRepeated](ids.count, 0, n, query, ids.count)
    var unit = CdeArgs()
    var one = x
    var two = y
    if alike:
        unit.a = x.words
        unit.h = col.rent(x.rows * k)
        col.cells[RowsUnit](x.rows, 0, k, unit, 3 * x.rows * k)
        one.words = unit.h
        two.words = unit.h
    var pairs = CdeArgs()
    pairs.p = query.q
    pairs.q = kept.q
    pairs.a = _joined(col, a, q, one, A_USER_BIAS, String("user_biases"), who)
    pairs.b = _joined(col, a, q, two, A_ITEM_BIAS, String("item_biases"), who)
    var bars = PairBars(col, pairs, kept.h, x.rows, y.rows, k, False)
    var there = rs_there(a, q, A_USERS) or rs_there(a, q, A_ITEMS) or rs_there(a, q, A_GRAD)
    var answers = Answers(there)
    if alike:
        var at = answers.place("grad_factors", [x.rows, k])
        var back = CdeArgs()
        back.a = bars.users
        back.b = x.words
        back.c = unit.h
        back.d = bars.items
        back.h = col.answer(at, x.rows * k, there)
        col.cells[UnitBack](x.rows, 0, k, back, 8 * x.rows * k)
        col.land(back.h, at, there)
    else:
        _part(col, answers, String("grad_user_factors"), bars.users, x.rows, k + 1, 0, k, False)
        _part(col, answers, String("grad_item_factors"), bars.items, y.rows, k + 1, 0, k, False)
    col.finish()
    bars.keep()
    held.keep()
    answers.mint(result)


def neighbours_recommend_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Of `neighbours_recommend`'s scores in the similarities and a dense user_items."""
    var who = String("neighbor_recommend_vjp")
    var by_user = q[unsafe_offset=Q_BY_USER] != 0
    var with_x = q[unsafe_offset=Q_WITH_X] != 0
    if with_x:
        _dense_only(q, String("user_items"), String(": pass with_grad_user_items=False for a sparse matrix"), who)
    var m = Interactions(a, q, A_MATRIX, String("user_items"), who, True, RunHead(UInt64(0), 1))
    var sims = rs_table(col, a, q, A_THIRD, String("similarities"), who)
    if sims.rows != (m.rows if by_user else m.cols):
        raise rs_refused(who, "similarities has " + String(sims.rows) + " rows for the " + (String("users") if by_user else String("items"))
                         + " of user_items, " + String(m.rows if by_user else m.cols))
    if m.rows > _MOST // m.cols:
        raise rs_refused(who, "user_items has more than 2^31 - 1 places: the gradients in the scores have one for each")
    var held = HeldInts()
    var near = _chosen(col, held, a, q, A_SECOND, sims.rows, sims.rows, String("neighbors"), who)
    if near.count != sims.words.count:
        raise rs_refused(who, "neighbors and similarities have one shape, got " + f5_shape_text(rs_shape(q, A_SECOND)) + " and "
                         + f5_shape_text(rs_shape(q, A_THIRD)))
    var rows = neighbour_rows(col, held, a, q, m, by_user, who)
    var ids = _chosen(col, held, a, q, A_OTHERS, rows.count, m.cols, String("ids"), who)
    var given = _pulls(col, a, q, A_GRAD, ids.count, String("grad_scores"), String("the shape of ids"), who)
    var n = ids.count // rows.count
    var by_row = rs_by_line(col, List[Words](length=1, fill=rows), m.rows, 0)
    var spread = CdeArgs()
    spread.a = given
    spread.p = by_row.ints
    spread.q = ids
    spread.h = col.rent(m.rows * m.cols)
    col.cells[ScoresSpread](m.rows, 0, (n << 32) | m.cols, spread, m.rows * m.cols + 2 * ids.count)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_THIRD) or rs_there(a, q, A_GRAD)
    var answers = Answers(there)
    var k = sims.wide
    var at = answers.place("grad_similarities", [sims.rows, k])
    var back = CdeArgs()
    back.a = spread.h
    back.p = m.ints
    back.q = near
    back.h = col.answer(at, sims.rows * k, there)
    var work = 4 * (m.entries + 1) * k
    if by_user:
        back.d = m.value(0)
        col.cells[SimilarBack[True]](sims.rows, 0, k, back, work)
    else:
        back.d = m.value(1)
        col.cells[SimilarBack[False]](sims.rows, 0, k, back, work)
    col.land(back.h, at, there)
    var by_near = List[Interactions]()
    if with_x:
        var x_at = answers.place("grad_user_items", [m.rows, m.cols])
        back.b = sims.words
        back.h = col.answer(x_at, m.rows * m.cols, there)
        if by_user:
            by_near.append(_by_place(col, near, m.rows))
            back.q = by_near[0].ints
            col.cells[RowBack[True]](m.rows, 0, k, back, m.rows * m.cols + work)
        else:
            col.cells[RowBack[False]](m.rows, 0, k, back, m.rows * m.cols + work)
        col.land(back.h, x_at, there)
    col.finish()
    m.keep()
    by_row.keep()
    held.keep()
    _ = len(by_near)  # read by the launches `finish` ended
    answers.mint(result)


# ---------------------------------------------------------------- weightings and similarities


def _numbers[E: CdeColumn, OF: Int, GIVEN: Int, KIND: Int, LENGTH: Bool](mut col: E, m: Interactions, floats: Words, pulls: Words,
                                                                        dst: Words) raises:
    """The gradient in a dense matrix' numbers at `dst`, from that in their weighted ones, `pulls` in side GIVEN's order; the lines of side OF are
    weighted."""
    rs_filled(col, dst, Float32(0))
    var lines = m.cols if OF == 1 else m.rows
    var size = CdeArgs()
    size.d = m.value(OF)
    size.p = m.ints
    size.h = col.rent(lines)
    col.cells[LineSize[OF, KIND]](lines, 0, 0, size, 8 * m.entries + lines)
    var args = CdeArgs()
    args.a = size.h
    args.b = pulls
    args.c = col.rent(1)
    args.d = m.value(OF)
    args.e = floats
    args.p = m.ints
    var asked = col.rent(lines)
    var of_all = col.rent(1)
    comptime if LENGTH or KIND == WEIGHT_BM25:
        var fold = rs_fold_room(col, lines)
        var mean = CdeArgs()
        mean.a = col.rent(1)
        mean.h = args.c
        fold_rows(col, size.h, lines, 1, mean.a, fold)
        col.cells[Over](1, 0, lines, mean, 1)
        args.h = asked
        args.f = col.rent(lines)
        col.cells[LinePull[OF, GIVEN, KIND]](lines, 0, 0, args, 60 * m.entries + lines)
        comptime if KIND == WEIGHT_BM25:
            fold_rows(col, args.f, lines, 1, of_all, fold)
    args.f = asked
    args.g = of_all
    args.h = dst
    col.cells[NumbersBack[OF, GIVEN, KIND, LENGTH]](lines, 0, 0, args, 60 * m.entries + lines)


def weighted_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Of `tfidf_weight` or `bm25_weight` in the numbers of a dense matrix."""
    var who = String("weight_vjp")
    _dense_only(q, String("X"), String(""), who)
    var kind = q[unsafe_offset=Q_WEIGHTING]
    if kind != WEIGHT_TFIDF and kind != WEIGHT_BM25:
        raise rs_refused(who, "weighting is 'tfidf' or 'bm25'")
    var floats = weight_floats(col, f, who)
    var m = Interactions(a, q, A_MATRIX, String("X"), who, True, RunHead(UInt64(0), 1))
    not_negative(col, m, who, String("X"))
    var given = _pulls(col, a, q, A_GRAD, m.entries, String("grad_weighted"), String("a number for each entry of X that is not 0, row by row"), who)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_GRAD)
    var answers = Answers(there)
    var at = answers.place("grad_X", [m.rows, m.cols])
    var dst = col.answer(at, m.rows * m.cols, there)
    if kind == WEIGHT_TFIDF:
        _numbers[E, 0, 0, WEIGHT_TFIDF, False](col, m, floats, given, dst)
    else:
        _numbers[E, 0, 0, WEIGHT_BM25, False](col, m, floats, given, dst)
    col.land(dst, at, there)
    col.finish()
    m.keep()
    answers.mint(result)


def neighbours_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Of the similarities of `neighbours_fit` in the numbers of a dense matrix."""
    if q[unsafe_offset=Q_BY_USER] != 0:
        _neighbours_back[E, 1](col, a, q, f, result)
    else:
        _neighbours_back[E, 0](col, a, q, f, result)


def _neighbours_back[E: CdeColumn, ACROSS: Int](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """ACROSS: the side whose lines the sums of products run over; the similarities are between the lines of the other one."""
    var who = String("item_item_fit_vjp")
    _dense_only(q, String("user_items"), String(""), who)
    var kind = q[unsafe_offset=Q_WEIGHTING]
    var floats = weight_floats(col, f, who)
    var m = Interactions(a, q, A_MATRIX, String("user_items"), who, True, RunHead(UInt64(0), 1))
    if kind == WEIGHT_TFIDF or kind == WEIGHT_BM25:
        not_negative(col, m, who, String("user_items"))
    var lines = m.cols if ACROSS == 0 else m.rows
    var held = HeldInts()
    var near = _chosen(col, held, a, q, A_SECOND, lines, lines, String("neighbors"), who)
    var given = _pulls(col, a, q, A_GRAD, near.count, String("grad_similarities"), String("the shape of neighbors"), who)
    var first = m.value(0)
    var second = m.value(1)
    if kind != WEIGHT_NONE:
        first = col.rent(m.entries)
        second = col.rent(m.entries)
        weigh_kind[E, 1 - ACROSS](col, m, kind, floats, first, second)
    var by_near = _by_place(col, near, lines)
    var args = CdeArgs()
    args.a = first if ACROSS == 0 else second
    args.b = given
    args.c = near
    args.p = m.ints
    args.q = by_near.ints
    args.h = col.rent(m.entries)
    var k = near.count // lines
    col.cells[ProductsBack[ACROSS]](m.rows if ACROSS == 0 else m.cols, 0, k, args, 40 * (m.entries + 1) * k)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_GRAD)
    var answers = Answers(there)
    var at = answers.place("grad_user_items", [m.rows, m.cols])
    var dst = col.answer(at, m.rows * m.cols, there)
    if kind == WEIGHT_COSINE:
        _numbers[E, 1 - ACROSS, ACROSS, WEIGHT_COSINE, True](col, m, floats, args.h, dst)
    elif kind == WEIGHT_TFIDF:
        _numbers[E, 1 - ACROSS, ACROSS, WEIGHT_TFIDF, True](col, m, floats, args.h, dst)
    elif kind == WEIGHT_BM25:
        _numbers[E, 1 - ACROSS, ACROSS, WEIGHT_BM25, False](col, m, floats, args.h, dst)
    else:
        _numbers[E, 1 - ACROSS, ACROSS, WEIGHT_NONE, False](col, m, floats, args.h, dst)
    col.land(dst, at, there)
    col.finish()
    m.keep()
    by_near.keep()
    held.keep()
    answers.mint(result)


# ---------------------------------------------------------------- a score explained


def als_explain_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Of `als_explain`'s score and its listed parts in the item rows and the user's numbers."""
    var who = String("als_explain_vjp")
    var with_x = q[unsafe_offset=Q_WITH_X] != 0
    if with_x:
        _dense_only(q, String("user_items"), String(": pass with_grad_user_items=False for a sparse matrix"), who)
    var item = q[unsafe_offset=Q_ITEM]
    var step = AlsStep(col, a, q, f, Products(a), String("user_items"), String("item_factors"), who, False, item)
    var cols = step.m.cols
    var k = step.k
    if step.m.rows != 1:
        raise rs_refused(who, "user_items is one user's row, got " + String(step.m.rows) + " rows")
    if item < 0 or item >= cols:
        raise rs_refused(who, "itemid is " + String(item) + ": the items are 0 .. " + String(cols - 1))
    var held = HeldInts()
    var ids = _chosen(col, held, a, q, A_SECOND, 1, cols, String("ids"), who)
    var total = _pulls(col, a, q, A_THIRD, 1, String("grad_total_score"), String("one number"), who)
    var parts = _pulls(col, a, q, A_GRAD, ids.count, String("grad_contributions"), String("the shape of ids"), who)
    var by_item = _by_place(col, ids, cols)
    var pull = CdeArgs()
    pull.a = total
    pull.b = parts
    pull.p = by_item.ints
    pull.h = col.rent(cols)
    col.cells[PartPull](cols, 0, 0, pull, cols + ids.count)
    var solved = step.args
    solved.a = pull.h
    solved.g = col.rent(k * k)
    solved.h = col.rent(2 * k)
    col.cells[WhySolved](1, 0, 0, solved, (step.m.entries + k) * k * k)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_ITEMS) or rs_there(a, q, A_GRAD)
    var answers = Answers(there)
    var at = answers.place("grad_item_factors", [cols, k])
    var back = step.args
    back.a = pull.h
    back.c = solved.h
    back.h = col.answer(at, cols * k, there)
    col.cells[WhyItemsBack](cols, 0, 0, back, 6 * cols * k)
    col.land(back.h, at, there)
    if with_x:
        var x_at = answers.place("grad_user_items", [1, cols])
        back.h = col.answer(x_at, cols, there)
        col.cells[WhyNumberBack](cols, 0, 0, back, 6 * cols * k)
        col.land(back.h, x_at, there)
    col.finish()
    if not all_finite(at, cols * k, there):
        raise rs_refused(who, "the least squares of the row have no one answer, or none in float32: give a larger regularization")
    step.m.keep()
    by_item.keep()
    held.keep()
    answers.mint(result)
