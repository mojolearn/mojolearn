# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Recommending behind the C interface (recsys/rank_cells.mojo has the cells): the best items for many users at once, the most similar rows, the
neighbours over interactions and what they recommend, the weightings, the measures at K and the splits.

THE SCORES of a range of users are one matrix product, and one launch more finds every user's best: nothing is done user by user. ON A
DEVICE what the caller names by whole numbers is read there and one word comes home, whether one is out of range. A sparse answer stays
there too (recsys/run.mojo `rs_csr_places`, `rs_csr_part`): of a split one word comes home a part, how many entries it has.

CARE: once a call; a range takes the room the first one rented. State: none."""
from cde.column import CdeArgs, CdeColumn, Words
from cde.request import Answers, all_finite
from cde.row_sums import fold_rows
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text
from optimize.words import opt_range
from recsys.matrix import HeldInts, Interactions, RunHead, rs_refused, rs_shape
from recsys.rank_cells import (
    BEST_LIKED_OUT, BEST_MASKED, Best, LineSize, LineWeights, MEASURES, Marked, MeasureEnds, NeighbourScores, Neighbours, Over, RowsTaken, RowsUnit,
    SplitEntry, SplitUser, Unscored, UserMeasures, WEIGHT_BM25, WEIGHT_COSINE, WEIGHT_NONE, WEIGHT_TFIDF,
)
from recsys.run import (
    Products, Table, rs_counted, rs_csr_data, rs_csr_part, rs_csr_places, rs_filled, rs_fold_room, rs_ids, rs_land_ints, rs_number, rs_place_ints,
    rs_plain_head, rs_ranges, rs_scratch, rs_seed, rs_table, rs_there, rs_whole, rs_within,
)
from recsys.words import (
    A_COLUMNS, A_ITEMS, A_MATRIX, A_OTHERS, A_ROWS, A_SECOND, A_THIRD, A_USERS, F_B, F_K1, F_SHARE, I_DTYPE, Q_BY_USER, Q_FACTORS, Q_FORM,
    Q_LEAVE_LIKED, Q_N, Q_WEIGHTING,
)


# ---------------------------------------------------------------- the N best of rows of scores


struct _Lists(Movable):
    """The answer of a call that lists the n best for each of `queries`: where its two fields lie, and the args of `Best`."""

    var ids_at: Int
    var scores_at: Int
    var best: CdeArgs
    var flags: Int
    var n: Int
    var queries: Int

    def __init__[E: CdeColumn](out self, mut col: E, mut answers: Answers, queries: Int, most: Int, cols: Int, scalar: Bool) raises:
        self.n = min(most, cols)
        self.queries = queries
        self.flags = 0
        var shape: List[Int] = [self.n]
        if not scalar:
            shape = [queries, self.n]
        var best = CdeArgs()
        var at = 0
        best.q = rs_place_ints(col, answers, String("ids"), shape, at)
        self.ids_at = at
        self.scores_at = answers.place("scores", shape)
        best.h = col.answer(self.scores_at, queries * self.n, answers.there)
        self.best = best

    def of(mut self, p: Words, rows: Words):
        """The matrix' ints that `Best` reads, and which of its rows is each query's (`rows` empty: none is read)."""
        var best = self.best
        best.p = p
        best.c = rows
        self.best = best

    def masked[E: CdeColumn](mut self, mut col: E, mut held: HeldInts, a: F5IntPtr, q: F5IntPtr, cols: Int, who: String,
                             noun: String = "items") raises:
        """The items the caller leaves out of every list, or the only ones it looks among."""
        var alone = a[unsafe_offset=A_COLUMNS] != 0
        if a[unsafe_offset=A_OTHERS] == 0 and not alone:
            return
        if a[unsafe_offset=A_OTHERS] != 0 and alone:
            raise rs_refused(who, noun + " are the only ones looked among and filter_" + noun + " those left out: give one of the two")
        var args = CdeArgs()
        args.p = rs_ids(col, held, a, q, A_COLUMNS if alone else A_OTHERS, cols, noun.copy() if alone else String("filter_") + noun, who)
        args.h = col.rent(cols)
        rs_filled(col, args.h, Float32(1) if alone else Float32(0))
        args.e = col.put([Float32(0) if alone else Float32(1)])
        col.cells[Marked](args.p.count, 0, 0, args, args.p.count)
        var best = self.best
        best.e = args.h
        self.best = best
        self.flags |= BEST_MASKED

    def found[E: CdeColumn](self, mut col: E, scores: Words, first: Int, count: Int, cols: Int) raises:
        """The lists of a range of the queries, from their rows of scores."""
        var args = self.best
        args.a = scores
        col.cells[Best](count, first, (self.n << 2) | self.flags, args, 4 * count * cols)

    def landed[E: CdeColumn](self, mut col: E, there: Bool) raises:
        col.land(self.best.h, self.scores_at, there)
        rs_land_ints(col, self.best.q, self.ids_at, there)


def asked_rows[E: CdeColumn](mut col: E, mut held: HeldInts, a: F5IntPtr, q: F5IntPtr, rows: Int, name: String, who: String) raises -> Words:
    """The rows asked for, or every one."""
    if a[unsafe_offset=A_ROWS] == 0:
        return rs_counted(col, rows)
    return rs_ids(col, held, a, q, A_ROWS, rows, name, who)


def _products[E: CdeColumn](mut col: E, products: Products, lists: _Lists, rows: Words, x: Table, y: Table) raises:
    """Every query's scores, row rows[query] of x against every row of y, a range of queries a product."""
    var most = opt_range(y.rows + x.wide, lists.queries)
    var taken = CdeArgs()
    taken.a = x.words
    taken.h = col.rent(most * x.wide)
    var scores = col.rent(most * y.rows)
    var first = 0
    while first < lists.queries:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, lists.queries - first)
        taken.p = rows.part(first, count)
        col.cells[RowsTaken](count, 0, x.wide, taken, count * x.wide)
        products.times(taken.h, count, y.words, y.rows, x.wide, scores, False)
        lists.found(col, scores, first, count, y.rows)
        first += count


def _liked_rows(m: Interactions, queries: Int, rows: Int, asked: Words, counted: Words, who: String) raises -> Words:
    """Which row of user_items is each query's: its own number, or, of a matrix with a row for every user, the user's."""
    if m.rows == queries:
        return counted
    if m.rows == rows:
        return asked
    raise rs_refused(who, "user_items has " + String(m.rows) + " rows: one for each of the " + String(queries) + " users asked for, or one for each of the "
                     + String(rows) + " users there are")


def recommend[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Every asked user's N best items by the factors."""
    var who = String("recommend")
    var x = rs_table(col, a, q, A_USERS, String("user_factors"), who)
    var y = rs_table(col, a, q, A_ITEMS, String("item_factors"), who)
    if x.wide != y.wide:
        raise rs_refused(who, "user_factors has rows of " + String(x.wide) + " numbers and item_factors of " + String(y.wide))
    var n = rs_whole(q[unsafe_offset=Q_N], 1, String("N"), who)
    var held = HeldInts()
    var rows = asked_rows(col, held, a, q, x.rows, String("userid"), who)
    var there = rs_there(a, q, A_USERS) or rs_there(a, q, A_ITEMS)
    var answers = Answers(there)
    var lists = _Lists(col, answers, rows.count, n, y.rows, a[unsafe_offset=A_ROWS] != 0 and len(rs_shape(q, A_ROWS)) == 0)
    lists.masked(col, held, a, q, y.rows, who)
    var liked = List[Interactions]()
    if q[unsafe_offset=Q_LEAVE_LIKED] != 0:
        if a[unsafe_offset=A_MATRIX] == 0:
            raise rs_refused(who, "filter_already_liked_items needs user_items, what the users have: give it, or pass filter_already_liked_items=False")
        liked.append(Interactions(a, q, A_MATRIX, String("user_items"), who, False, RunHead(UInt64(0), 1)))
        if liked[0].cols != y.rows:
            raise rs_refused(who, "user_items has " + String(liked[0].cols) + " columns for " + String(y.rows) + " items")
        var counted = rs_counted(col, rows.count)
        lists.of(liked[0].ints, _liked_rows(liked[0], rows.count, x.rows, rows, counted, who))
        lists.flags |= BEST_LIKED_OUT
    else:
        lists.of(rs_plain_head(col, rows.count, y.rows, 1), Words())
    _products(col, Products(a), lists, rows, x, y)
    lists.landed(col, there)
    col.finish()
    held.keep()
    _ = len(liked)  # read by the launches `finish` ended
    answers.mint(result)


def similar[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The N rows of a table at the smallest angle to each asked one, itself among them."""
    var users = q[unsafe_offset=Q_FORM] != 0
    var who = String("similar_users") if users else String("similar_items")
    var x = rs_table(col, a, q, A_ITEMS, String("user_factors") if users else String("item_factors"), who)
    var n = rs_whole(q[unsafe_offset=Q_N], 1, String("N"), who)
    var held = HeldInts()
    var rows = asked_rows(col, held, a, q, x.rows, String("userid") if users else String("itemid"), who)
    var there = rs_there(a, q, A_ITEMS)
    var answers = Answers(there)
    var lists = _Lists(col, answers, rows.count, n, x.rows, a[unsafe_offset=A_ROWS] != 0 and len(rs_shape(q, A_ROWS)) == 0)
    lists.masked(col, held, a, q, x.rows, who, String("users") if users else String("items"))
    lists.of(rs_plain_head(col, rows.count, x.rows, 1), Words())
    var unit = CdeArgs()
    unit.a = x.words
    unit.h = col.rent(x.rows * x.wide)
    col.cells[RowsUnit](x.rows, 0, x.wide, unit, 3 * x.rows * x.wide)
    var y = x
    y.words = unit.h
    _products(col, Products(a), lists, rows, y, y)
    lists.landed(col, there)
    col.finish()
    held.keep()
    answers.mint(result)


# ---------------------------------------------------------------- weightings and neighbours


def _weigh[E: CdeColumn, OF: Int, KIND: Int, LENGTH: Bool](mut col: E, m: Interactions, floats: Words, first: Words, second: Words) raises:
    """The weighted numbers of side 0 at `first` and, where it holds places, of side 1 at `second`, the lines of side OF being weighted."""
    var lines = m.cols if OF == 1 else m.rows
    var size = CdeArgs()
    size.d = m.value(OF)
    size.p = m.ints
    size.h = col.rent(lines)
    col.cells[LineSize[OF, KIND]](lines, 0, 0, size, 8 * m.entries + lines)
    var args = CdeArgs()
    args.a = size.h
    args.c = col.rent(1)
    args.e = floats
    args.p = m.ints
    var fold = rs_fold_room(col, lines)
    var mean = CdeArgs()
    mean.a = col.rent(1)
    mean.h = args.c
    fold_rows(col, size.h, lines, 1, mean.a, fold)
    col.cells[Over](1, 0, lines, mean, 1)
    args.d = m.value(0)
    args.h = first
    col.cells[LineWeights[OF, 0, KIND, LENGTH]](m.rows, 0, 0, args, 40 * m.entries + m.rows)
    if second.count > 0:
        args.d = m.value(1)
        args.h = second
        col.cells[LineWeights[OF, 1, KIND, LENGTH]](m.cols, 0, 0, args, 40 * m.entries + m.cols)


def weight_floats[E: CdeColumn](mut col: E, f: F5FloatPtr, who: String) raises -> Words:
    var k1 = rs_number(f[unsafe_offset=F_K1], String("K1"), who)
    var b = rs_number(f[unsafe_offset=F_B], String("B"), who)
    if b > Float32(1):
        raise rs_refused(who, "B is from 0 to 1, got " + String(b))
    return col.put([k1, b])


def weighted[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """A matrix' numbers weighted by rows: TF-IDF's, or BM25's."""
    var by_length = q[unsafe_offset=Q_WEIGHTING] == WEIGHT_BM25
    var who = String("bm25_weight") if by_length else String("tfidf_weight")
    var floats = weight_floats(col, f, who)
    var m = Interactions(a, q, A_MATRIX, String("X"), who, True, RunHead(UInt64(0), 1))
    not_negative(col, m, who, String("X"))
    var there = rs_there(a, q, A_MATRIX)
    var answers = Answers(there)
    var at = 0
    var made = rs_csr_data(col, answers, String("weighted"), m.entries, at)
    if by_length:
        _weigh[E, 0, WEIGHT_BM25, False](col, m, floats, made, Words())
    else:
        _weigh[E, 0, WEIGHT_TFIDF, False](col, m, floats, made, Words())
    col.land(made, at, there)
    rs_csr_places(col, answers, String("weighted"), m)
    col.finish()
    m.keep()
    answers.mint(result)


def not_negative[E: CdeColumn](mut col: E, m: Interactions, who: String, name: String) raises:
    """Refuses numbers below 0, whose roots are none (one launch looks, and one a line its sum; one word comes home)."""
    var size = CdeArgs()
    size.d = m.value(0)
    size.p = m.ints
    size.h = col.rent(m.rows)
    col.cells[LineSize[0, WEIGHT_TFIDF]](m.rows, 0, 0, size, 8 * m.entries + m.rows)
    if not all_finite(size.h.at, m.rows, True):
        raise rs_refused(who, name + " holds a number below 0")


def neighbours_fit[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The K nearest items of every item, or users of every user."""
    var by_user = q[unsafe_offset=Q_BY_USER] != 0
    var kind = q[unsafe_offset=Q_WEIGHTING]
    var who = String("bm25_item_item_fit") if kind == WEIGHT_BM25 else String("item_item_fit")
    var floats = weight_floats(col, f, who)
    var most = rs_whole(q[unsafe_offset=Q_FACTORS], 1, String("K"), who)
    var m = Interactions(a, q, A_MATRIX, String("user_items"), who, True, RunHead(UInt64(0), 1))
    if kind == WEIGHT_TFIDF or kind == WEIGHT_BM25:
        not_negative(col, m, who, String("user_items"))
    var there = rs_there(a, q, A_MATRIX)
    var first = m.value(0)
    var second = m.value(1)
    if kind != WEIGHT_NONE:
        first = col.rent(m.entries)
        second = col.rent(m.entries)
        if by_user:
            weigh_kind[E, 0](col, m, kind, floats, first, second)
        else:
            weigh_kind[E, 1](col, m, kind, floats, first, second)
    var lines = m.rows if by_user else m.cols
    var k = min(most, lines)
    var answers = Answers(there)
    var ids_at = 0
    var args = CdeArgs()
    args.q = rs_place_ints(col, answers, String("neighbors"), [lines, k], ids_at)
    var at = answers.place("similarities", [lines, k])
    args.h = col.answer(at, lines * k, there)
    args.p = m.ints
    var room = rs_scratch(col, lines, lines)
    var work = lines * lines + 4 * m.entries * (m.entries // max(m.rows if not by_user else m.cols, 1) + 1)
    if by_user:
        args.a = first
        args.b = second
        rs_ranges[E, Neighbours[0]](col, args, room, lines, k, work)
    else:
        args.a = second
        args.b = first
        rs_ranges[E, Neighbours[1]](col, args, room, lines, k, work)
    col.land(args.h, at, there)
    rs_land_ints(col, args.q, ids_at, there)
    col.finish()
    m.keep()
    answers.mint(result)


def weigh_kind[E: CdeColumn, OF: Int](mut col: E, m: Interactions, kind: Int, floats: Words, first: Words, second: Words) raises:
    if kind == WEIGHT_COSINE:
        _weigh[E, OF, WEIGHT_COSINE, True](col, m, floats, first, second)
    elif kind == WEIGHT_TFIDF:
        _weigh[E, OF, WEIGHT_TFIDF, True](col, m, floats, first, second)
    else:
        _weigh[E, OF, WEIGHT_BM25, False](col, m, floats, first, second)


def neighbour_rows[E: CdeColumn](mut col: E, mut held: HeldInts, a: F5IntPtr, q: F5IntPtr, m: Interactions, by_user: Bool,
                                 who: String) raises -> Words:
    """The row of user_items of each user asked for: by items one for each of them is enough, else there is one for every user."""
    if a[unsafe_offset=A_ROWS] != 0 and not by_user and f5_count(rs_shape(q, A_ROWS)) == m.rows:
        return rs_counted(col, m.rows)
    return asked_rows(col, held, a, q, m.rows, String("userid"), who)


def neighbours_recommend[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """Every asked user's N best items by a table of neighbours."""
    var who = String("neighbor_recommend")
    var by_user = q[unsafe_offset=Q_BY_USER] != 0
    var n = rs_whole(q[unsafe_offset=Q_N], 1, String("N"), who)
    var m = Interactions(a, q, A_MATRIX, String("user_items"), who, False, RunHead(UInt64(0), 1))
    var sims = rs_table(col, a, q, A_THIRD, String("similarities"), who)
    var shape = rs_shape(q, A_SECOND)
    if len(shape) != 2 or shape[0] != sims.rows or shape[1] != sims.wide:
        raise rs_refused(who, "neighbors and similarities have one shape, got " + f5_shape_text(shape) + " and " + f5_shape_text(rs_shape(q, A_THIRD)))
    if sims.rows != (m.rows if by_user else m.cols):
        raise rs_refused(who, "neighbors has " + String(sims.rows) + " rows for the " + (String("users") if by_user else String("items"))
                         + " of user_items, " + String(m.rows if by_user else m.cols) + ": by users it is the whole matrix of the fit")
    var held = HeldInts()
    var near = held.take(a[unsafe_offset=A_SECOND], sims.rows * sims.wide, on_device(q[unsafe_offset=I_DTYPE + A_SECOND]))
    rs_within[E, -1](col, near, sims.rows, String("neighbors"), who)
    var rows = neighbour_rows(col, held, a, q, m, by_user, who)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_THIRD)
    var answers = Answers(there)
    var lists = _Lists(col, answers, rows.count, n, m.cols, a[unsafe_offset=A_ROWS] != 0 and len(rs_shape(q, A_ROWS)) == 0)
    lists.masked(col, held, a, q, m.cols, who)
    lists.of(m.ints, rows)
    if q[unsafe_offset=Q_LEAVE_LIKED] != 0:
        lists.flags |= BEST_LIKED_OUT
    var args = CdeArgs()
    args.b = sims.words
    args.c = rows
    args.d = m.value(0)
    args.p = m.ints
    args.q = near
    var most = opt_range(m.cols, rows.count)
    args.h = col.rent(most * m.cols)
    var unscored = CdeArgs()
    unscored.h = args.h
    var each = m.cols + 4 * (m.entries // m.rows + 1) * sims.wide
    var first = 0
    while first < rows.count:  # driver-loop: over the ranges of a call (one unless it is huge)
        var count = min(most, rows.count - first)
        if by_user:
            col.cells[NeighbourScores[True]](count, first, sims.wide, args, count * each)
        else:
            col.cells[NeighbourScores[False]](count, first, sims.wide, args, count * each)
        col.cells[Unscored](count * m.cols, 0, 0, unscored, count * m.cols)
        lists.found(col, args.h, first, count, m.cols)
        first += count
    lists.landed(col, there)
    col.finish()
    m.keep()
    held.keep()
    answers.mint(result)


# ---------------------------------------------------------------- measures and splits

comptime MEASURE_ALL = 5


def measures[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The measures of lists of recommended items against a test matrix: all, or Q_FORM's."""
    var names: List[String] = [String("precision_at_k"), String("mean_average_precision_at_k"), String("ndcg_at_k"), String("AUC_at_k"),
                               String("recall_at_k"), String("ranking_metrics_at_k")]
    var fields: List[String] = [String("precision"), String("map"), String("ndcg"), String("auc"), String("recall")]
    var which = q[unsafe_offset=Q_FORM]
    var who = names[which].copy()
    var most = rs_whole(q[unsafe_offset=Q_N], 1, String("K"), who)
    var m = Interactions(a, q, A_MATRIX, String("test_user_items"), who, False, RunHead(UInt64(0), 1))
    var shape = rs_shape(q, A_SECOND)
    if a[unsafe_offset=A_SECOND] == 0 or len(shape) != 2 or shape[0] != m.rows or shape[1] < 1:
        raise rs_refused(who, "ids has a row of recommended items for each of the " + String(m.rows) + " users of test_user_items, got shape "
                         + f5_shape_text(shape))
    var held = HeldInts()
    var args = CdeArgs()
    args.p = m.ints
    args.q = held.take(a[unsafe_offset=A_SECOND], m.rows * shape[1], on_device(q[unsafe_offset=I_DTYPE + A_SECOND]))
    rs_within[E, -1](col, args.q, m.cols, String("ids"), who)
    args.h = col.rent(m.rows * MEASURES)
    var first = min(most, shape[1])
    col.cells[UserMeasures](m.rows, 0, (shape[1] << 32) | first, args, 40 * m.rows * first)
    var sums = col.rent(MEASURES)
    var fold = rs_fold_room(col, m.rows, MEASURES)
    fold_rows(col, args.h, m.rows, MEASURES, sums, fold)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_SECOND)
    var answers = Answers(there)
    var from_ = 0 if which == MEASURE_ALL else which
    for k in range(from_, MEASURE_ALL if which == MEASURE_ALL else which + 1):  # small-loop(the measures asked for)
        var at = answers.place(fields[k], List[Int]())
        var ends = CdeArgs()
        ends.a = sums
        ends.h = col.answer(at, 1, there)
        col.cells[MeasureEnds](1, 0, k, ends, 1)
        col.land(ends.h, at, there)
    col.finish()
    m.keep()
    held.keep()
    answers.mint(result)


def split[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The stored entries dealt out to a training matrix and a test one: each by its own number, or (Q_FORM 1) k of every user."""
    var by_user = q[unsafe_offset=Q_FORM] != 0
    var who = String("leave_k_out_split") if by_user else String("train_test_split")
    var share = rs_number(f[unsafe_offset=F_SHARE], String("train_only_size") if by_user else String("train_percentage"), who)
    if share > Float32(1):
        raise rs_refused(who, (String("train_only_size") if by_user else String("train_percentage")) + " is a share, from 0 to 1, got " + String(share))
    var k = 0
    if by_user:
        k = rs_whole(q[unsafe_offset=Q_N], 1, String("K"), who)
    var m = Interactions(a, q, A_MATRIX, String("ratings"), who, False, RunHead(rs_seed(q, who, False), 1))
    var args = CdeArgs()
    args.e = col.put([share])
    args.p = m.ints
    args.h = col.rent(m.entries)
    if by_user and k < m.entries:
        var room = rs_scratch(col, 2 * k, m.rows)
        rs_ranges[E, SplitUser](col, args, room, m.rows, k, 40 * m.entries + m.rows)
    elif by_user:  # (no user has more than K entries)
        rs_filled(col, args.h, Float32(0))
    else:
        col.cells[SplitEntry](m.entries, 0, 0, args, 30 * m.entries)
    var answers = Answers(rs_there(a, q, A_MATRIX))
    rs_csr_part[E, False](col, answers, String("train"), m, args.h)
    rs_csr_part[E, True](col, answers, String("test"), m, args.h)
    col.finish()
    m.keep()
    answers.mint(result)
