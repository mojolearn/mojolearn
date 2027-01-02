# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The models fitted by gradient steps behind the C interface (recsys/sgd_cells.mojo has the mathematics and how the steps run in parallel): BPR,
the logistic factors, SVD and SVD++ of ratings; the ratings a model answers and a triple's loss, each with its transpose.

CARE: what the launches of a fit read is made once, before the first pass; a pass is its launches alone, and the host reads nothing until the end.
Of whole numbers the caller names one word comes home, whether one is out of range. State: none."""
from std.math import isfinite
from cde.column import CdeArgs, CdeColumn, Words
from cde.request import Answers
from cde.row_sums import fold_rows
from cde.run import copy_words
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text
from recsys.matrix import HeldInts, Interactions, RunHead, rs_refused, rs_shape
from recsys.rank_cells import Over
from recsys.run import (
    Table, rs_by_line, rs_drawn, rs_filled, rs_fold_room, rs_given, rs_ids, rs_number, rs_seed, rs_table, rs_there, rs_whole,
)
from recsys.sgd_cells import (
    BprItems, BprUsers, LogisticRow, PairBack, PairScore, RatedImplicit, RatedPull, RatedRow, RatedSums, TableJoin, TablePart, TripleItemsBack,
    TripleLoss, TripleUsersBack,
)
from recsys.words import (
    A_COLUMNS, A_GRAD, A_IMPLICIT, A_ITEMS, A_ITEM_BIAS, A_MATRIX, A_OTHERS, A_ROWS, A_THIRD, A_USERS, A_USER_BIAS, F_EACH, F_MEAN, F_RATE,
    F_REG, F_STD, Q_BIASED, Q_FACTORS, Q_GIVEN, Q_ITERATIONS, Q_NEGATIVES, Q_VERIFY,
)

comptime _USER_STREAM = 202
comptime _ITEM_STREAM = 203
comptime _IMPLICIT_STREAM = 204


# ---------------------------------------------------------------- factors from interactions


def ranked_fit[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, logistic: Bool, result: Int) raises:
    """BPR's fit, or the logistic one. A row has its factors and then one or two numbers that make a bias a part of x.y: BPR's users have a 1 where
    the items have their bias; the logistic users have a 1 and then their own bias, the items their bias and then a 1."""
    var who = String("logistic_mf_fit") if logistic else String("bpr_fit")
    var factors = rs_whole(q[unsafe_offset=Q_FACTORS], 1, String("factors"), who)
    var passes = rs_whole(q[unsafe_offset=Q_ITERATIONS], 0, String("iterations"), who)
    var rate = rs_number(f[unsafe_offset=F_RATE], String("learning_rate"), who, True)
    var reg = rs_number(f[unsafe_offset=F_REG], String("regularization"), who)
    var seed = rs_seed(q, who)
    var wide = factors + (2 if logistic else 1)
    var head = RunHead(seed, wide)
    head.fixed_user = factors
    if logistic:
        head.fixed_item = factors + 1
        head.a = rs_whole(q[unsafe_offset=Q_NEGATIVES], 0, String("neg_prop"), who)
    else:
        head.a = 1 if q[unsafe_offset=Q_VERIFY] != 0 else 0
    var m = Interactions(a, q, A_MATRIX, String("user_items"), who, True, head)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_USERS) or rs_there(a, q, A_ITEMS)
    var answers = Answers(there)
    var users_at = answers.place("user_factors", [m.rows, wide])
    var items_at = answers.place("item_factors", [m.cols, wide])
    var users_to = col.answer(users_at, m.rows * wide, there)
    var items_to = col.answer(items_at, m.cols * wide, there)
    # (a launch over one side writes the table beside the one it reads; after an even number of passes the answers' own hold the last rows)
    var users = users_to
    var items = items_to
    var next_users = col.rent(m.rows * wide)
    var next_items = col.rent(m.cols * wide)
    if passes % 2 != 0:
        swap(users, next_users)
        swap(items, next_items)
    var scale = Float32(1) / Float32(factors)
    if rs_given(a, q, A_USERS) or rs_given(a, q, A_ITEMS):
        _again(col, a, q, A_USERS, String("user_factors"), who, m.rows, wide, users)
        _again(col, a, q, A_ITEMS, String("item_factors"), who, m.cols, wide, items)
    elif logistic:
        rs_drawn[E, True](col, users, wide, seed, _USER_STREAM, Float32(0), scale, factors, factors + 1)
        rs_drawn[E, True](col, items, wide, seed, _ITEM_STREAM, Float32(0), scale, factors + 1, factors)
    else:
        rs_drawn[E, False](col, users, wide, seed, _USER_STREAM, Float32(-0.5) * scale, scale, factors, -1)
        rs_drawn[E, False](col, items, wide, seed, _ITEM_STREAM, Float32(-0.5) * scale, scale, -1, factors)
    var floats = col.put([rate, reg])
    var of_users = CdeArgs()
    of_users.p = m.ints
    var of_items = of_users
    var work = 24 * (m.entries + 1) * wide
    if logistic:
        of_users.c = col.rent(m.rows * wide)
        of_items.c = col.rent(m.cols * wide)
        rs_filled(col, of_users.c, Float32(0))
        rs_filled(col, of_items.c, Float32(0))
        of_users.d = m.value(0)
        of_items.d = m.value(1)
        of_users.e = floats
        of_items.e = floats
        work *= 1 + head.a
    else:
        of_users.d = floats
        of_items.d = floats
    for turn in range(passes):  # driver-loop: over the passes
        of_users.a = users
        of_users.b = items
        of_users.h = next_users
        if logistic:
            col.cells[LogisticRow[0]](m.rows, 0, turn, of_users, work)
        else:
            col.cells[BprUsers](m.rows, 0, turn, of_users, work)
        swap(users, next_users)
        of_items.a = items
        of_items.b = users
        of_items.h = next_items
        if logistic:
            col.cells[LogisticRow[1]](m.cols, 0, turn, of_items, work)
        else:
            col.cells[BprItems](m.cols, 0, turn, of_items, 2 * work)
        swap(items, next_items)
    col.land(users_to, users_at, there)
    col.land(items_to, items_at, there)
    col.finish()
    m.keep()
    answers.mint(result)


def _again[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, k: Int, name: String, who: String, rows: Int, wide: Int, dst: Words) raises:
    """The rows a fit goes on from."""
    var given = rs_table(col, a, q, k, name, who)
    if given.rows != rows or given.wide != wide:
        raise rs_refused(who, name + " has shape " + f5_shape_text(rs_shape(q, k)) + " for " + String(rows) + " rows of " + String(wide)
                         + " numbers, what this fit answers")
    copy_words(col, given.words, dst)


# ---------------------------------------------------------------- ratings


def _each(q: F5IntPtr, f: F5FloatPtr, who: String, plus: Bool) raises -> List[Float32]:
    """The steps of the biases of users and items and of their factors, then the four penalties, then the step and the penalty of the implicit
    factors: each its own, or the one of all."""
    var names: List[String] = [String("lr_bu"), String("lr_bi"), String("lr_pu"), String("lr_qi"), String("reg_bu"), String("reg_bi"),
                               String("reg_pu"), String("reg_qi"), String("lr_yj"), String("reg_yj")]
    var rate = rs_number(f[unsafe_offset=F_RATE], String("lr_all"), who)
    var reg = rs_number(f[unsafe_offset=F_REG], String("reg_all"), who)
    var made = List[Float32]()
    for k in range(10 if plus else 8):  # small-loop(the settings)
        var all = reg if (4 <= k and k < 8) or k == 9 else rate
        made.append(rs_number(f[unsafe_offset=F_EACH + k], names[k], who) if q[unsafe_offset=Q_GIVEN + k] != 0 else all)
    return made^


struct RatedRun(Movable):
    """A fit of ratings before its first pass, and its pass: what the fit and its transpose (recsys/fit_back_entry.mojo) both run."""

    var m: Interactions
    var plus: Bool
    var biased: Bool
    var n: Int
    var wide: Int
    var passes: Int
    var mu: Words
    var floats: Words
    var users: Words   # rows of n factors and the bias
    var items: Words
    var z: Words       # the implicit factors, and each user's sum of them
    var s: Words
    var asked: Words
    var next_z: Words

    def __init__[E: CdeColumn](out self, mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, plus: Bool, who: String) raises:
        var n = rs_whole(q[unsafe_offset=Q_FACTORS], 1, String("n_factors"), who)
        self.n = n
        self.plus = plus
        self.passes = rs_whole(q[unsafe_offset=Q_ITERATIONS], 0, String("n_epochs"), who)
        self.floats = col.put(_each(q, f, who, plus))
        var spread = rs_number(f[unsafe_offset=F_STD], String("init_std_dev"), who)
        if not isfinite(f[unsafe_offset=F_MEAN]):
            raise rs_refused(who, "init_mean must be a finite number, got " + String(f[unsafe_offset=F_MEAN]))
        var mean = Float32(f[unsafe_offset=F_MEAN])
        var seed = rs_seed(q, who)
        var wide = n + 1
        self.wide = wide
        var head = RunHead(seed, wide)
        self.biased = plus or q[unsafe_offset=Q_BIASED] != 0
        head.a = 1 if self.biased else 0
        self.m = Interactions(a, q, A_MATRIX, String("ratings"), who, True, head)
        var rows = self.m.rows
        var cols = self.m.cols
        var entries = self.m.entries
        if entries == 0:
            raise rs_refused(who, "ratings stores no number")
        self.mu = col.rent(1)
        if self.biased:
            var sum = CdeArgs()
            sum.a = col.rent(1)
            sum.h = self.mu
            var fold = rs_fold_room(col, entries)
            fold_rows(col, self.m.value(0), entries, 1, sum.a, fold)
            col.cells[Over](1, 0, entries, sum, 1)
        else:
            rs_filled(col, self.mu, Float32(0))
        self.users = col.rent(rows * wide)
        self.items = col.rent(cols * wide)
        rs_drawn[E, True](col, self.users, wide, seed, _USER_STREAM, mean, spread, -1, n)
        rs_drawn[E, True](col, self.items, wide, seed, _ITEM_STREAM, mean, spread, -1, n)
        self.z = Words()
        self.s = Words()
        self.asked = Words()
        self.next_z = Words()
        if plus:
            self.z = col.rent(cols * n)
            self.next_z = col.rent(cols * n)
            self.s = col.rent(rows * n)
            self.asked = col.rent(rows * wide)
            rs_drawn[E, True](col, self.z, n, seed, _IMPLICIT_STREAM, mean, spread)
            _summed(col, self.m, self.z, self.s, n)

    def work(self) -> Int:
        return 8 * self.m.entries * self.wide

    def of(self, side: Int) -> CdeArgs:
        """What a launch over the lines of a side reads (recsys/sgd_cells.mojo `RatedRow`)."""
        var args = CdeArgs()
        args.a = self.items if side == 1 else self.users
        args.b = self.users if side == 1 else self.items
        args.c = self.s
        args.d = self.m.value(side)
        args.e = self.floats
        args.f = self.mu
        args.p = self.m.ints
        return args

    def asked_again[E: CdeColumn](self, mut col: E, pull: CdeArgs) raises:
        """What every user asks of its z, by the tables `pull` names (`RatedPull`)."""
        col.cells[RatedPull](self.m.rows, 0, 0, pull, self.work())

    def turn[E: CdeColumn](mut self, mut col: E) raises:
        """One pass."""
        var rows = self.m.rows
        var cols = self.m.cols
        if not self.plus:
            col.cells[RatedRow[0, False]](rows, 0, 0, self.of(0), self.work())
            col.cells[RatedRow[1, False]](cols, 0, 0, self.of(1), self.work())
            return
        col.cells[RatedRow[0, True]](rows, 0, 0, self.of(0), self.work())
        col.cells[RatedRow[1, True]](cols, 0, 0, self.of(1), self.work())
        var pull = self.of(0)
        pull.h = self.asked
        self.asked_again(col, pull)
        var move = CdeArgs()
        move.a = self.z
        move.b = self.asked
        move.e = self.floats
        move.h = self.next_z
        move.p = self.m.ints
        col.cells[RatedImplicit](cols, 0, 0, move, 2 * self.m.entries * self.n)
        var before = self.z
        self.z = self.next_z
        self.next_z = before
        _summed(col, self.m, self.z, self.s, self.n)


def rated_fit[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, plus: Bool, result: Int) raises:
    """SVD's fit, or SVD++'s."""
    var run = RatedRun(col, a, q, f, plus, String("svdpp_fit") if plus else String("svd_fit"))
    for _ in range(run.passes):  # driver-loop: over the passes
        run.turn(col)
    var there = rs_there(a, q, A_MATRIX)
    var answers = Answers(there)
    var rows = run.m.rows
    var cols = run.m.cols
    var n = run.n
    var wide = run.wide
    var mu_at = answers.place("global_mean", List[Int]())
    var mu = col.answer(mu_at, 1, there)
    copy_words(col, run.mu, mu)
    col.land(mu, mu_at, there)
    _part(col, answers, String("user_factors"), run.users, rows, wide, 0, n, False)
    _part(col, answers, String("item_factors"), run.items, cols, wide, 0, n, False)
    _part(col, answers, String("user_biases"), run.users, rows, wide, n, 1, True)
    _part(col, answers, String("item_biases"), run.items, cols, wide, n, 1, True)
    if plus:
        _part(col, answers, String("implicit_factors"), run.z, cols, n, 0, n, False)
        _part(col, answers, String("user_implicit"), run.s, rows, n, 0, n, False)
    col.finish()
    run.m.keep()
    answers.mint(result)


def _summed[E: CdeColumn](mut col: E, m: Interactions, z: Words, dst: Words, n: Int) raises:
    """Every user's implicit part."""
    var args = CdeArgs()
    args.b = z
    args.h = dst
    args.p = m.ints
    col.cells[RatedSums](m.rows, 0, n, args, (m.entries + m.rows) * n)


def _part[E: CdeColumn](mut col: E, mut answers: Answers, name: String, table: Words, rows: Int, wide: Int, first: Int, some: Int,
                        vector: Bool) raises:
    """Places first .. first + some - 1 of a table's rows as a field of the answer."""
    var shape: List[Int] = [rows]
    if not vector:
        shape.append(some)
    var at = answers.place(name, shape)
    var args = CdeArgs()
    args.a = table
    args.h = col.answer(at, rows * some, answers.there)
    if some == wide:
        copy_words(col, table, args.h)
    else:
        if wide >= 1 << 20:
            raise Error("ValueError: mojolearn.recsys: a row of factors has fewer than 2^20 numbers, got " + String(wide))
        col.cells[TablePart](rows * some, 0, (wide << 40) | (first << 20) | some, args, rows * some)
    col.land(args.h, at, answers.there)


# ---------------------------------------------------------------- the ratings of pairs


struct _Pairs(Movable):
    """What a call over pairs of a user and an item reads: the two tables with the biases in them, the implicit part, the pairs."""

    var held: HeldInts
    var args: CdeArgs  # as recsys/sgd_cells.mojo `PairScore` reads it
    var users: Int
    var items: Int
    var k: Int
    var pairs: Int
    var shift: Bool
    var there: Bool
    var shape: List[Int]

    def __init__[E: CdeColumn](out self, mut col: E, a: F5IntPtr, q: F5IntPtr, who: String) raises:
        var x = rs_table(col, a, q, A_USERS, String("user_factors"), who)
        var y = rs_table(col, a, q, A_ITEMS, String("item_factors"), who)
        if x.wide != y.wide:
            raise rs_refused(who, "user_factors has rows of " + String(x.wide) + " numbers and item_factors of " + String(y.wide))
        self.held = HeldInts()
        var args = CdeArgs()
        self.users = x.rows
        self.items = y.rows
        self.k = x.wide
        self.shift = rs_given(a, q, A_IMPLICIT)
        self.shape = rs_shape(q, A_ROWS)
        self.pairs = f5_count(self.shape)
        self.there = False
        var lies: List[Int] = [A_USERS, A_ITEMS, A_USER_BIAS, A_ITEM_BIAS, A_IMPLICIT, A_THIRD]
        for k in range(len(lies)):  # small-loop(the arrays)
            self.there = self.there or rs_there(a, q, lies[k])
        args.p = rs_ids(col, self.held, a, q, A_ROWS, self.users, String("user_ids"), who)
        args.q = rs_ids(col, self.held, a, q, A_COLUMNS, self.items, String("item_ids"), who)
        if args.q.count != self.pairs:
            raise rs_refused(who, "user_ids names " + String(self.pairs) + " users and item_ids " + String(args.q.count)
                             + " items: a pair has one of each")
        args.a = _joined(col, a, q, x, A_USER_BIAS, String("user_biases"), who)
        args.b = _joined(col, a, q, y, A_ITEM_BIAS, String("item_biases"), who)
        if self.shift:
            var s = rs_table(col, a, q, A_IMPLICIT, String("user_implicit"), who)
            if s.rows != x.rows or s.wide != x.wide:
                raise rs_refused(who, "user_implicit has the shape of user_factors, " + f5_shape_text(rs_shape(q, A_USERS)) + ", got "
                                 + f5_shape_text(rs_shape(q, A_IMPLICIT)))
            args.c = s.words
        if rs_given(a, q, A_THIRD):
            if f5_count(rs_shape(q, A_THIRD)) != 1:
                raise rs_refused(who, "global_mean is one number, got shape " + f5_shape_text(rs_shape(q, A_THIRD)))
            args.f = col.lend(a[unsafe_offset=A_THIRD], 1, rs_there(a, q, A_THIRD))
        else:
            args.f = col.put([Float32(0)])
        self.args = args


def _joined[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, x: Table, k: Int, name: String, who: String) raises -> Words:
    """A table whose rows are x's, each with its bias behind it: array k's number, or 0."""
    var args = CdeArgs()
    args.a = x.words
    args.h = col.rent(x.rows * (x.wide + 1))
    if rs_given(a, q, k):
        var b = rs_table(col, a, q, k, name, who, 1)
        if b.rows != x.rows:
            raise rs_refused(who, name + " has " + String(b.rows) + " numbers for " + String(x.rows) + " rows of factors")
        args.b = b.words
    else:
        args.b = col.rent(x.rows)
        rs_filled(col, args.b, Float32(0))
    col.cells[TableJoin](args.h.count, 0, x.wide, args, args.h.count)
    return args.h


def rated_predict[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The ratings of pairs."""
    var who = String("svd_predict")
    var given = _Pairs(col, a, q, who)
    var answers = Answers(given.there)
    var at = answers.place("ratings", given.shape)
    var args = given.args
    args.h = col.answer(at, given.pairs, given.there)
    if given.shift:
        col.cells[PairScore[True]](given.pairs, 0, given.k, args, 3 * given.pairs * given.k)
    else:
        col.cells[PairScore[False]](given.pairs, 0, given.k, args, 2 * given.pairs * given.k)
    col.land(args.h, at, given.there)
    col.finish()
    given.held.keep()
    answers.mint(result)


struct PairBars(Movable):
    """The gradients in two tables from those in the scores of pairs of their rows: `users` and `items`, a row's factors and then its bias."""

    var by_user: Interactions
    var by_item: Interactions
    var users: Words
    var items: Words

    def __init__[E: CdeColumn](out self, mut col: E, args: CdeArgs, pulls: Words, users: Int, items: Int, k: Int, shift: Bool) raises:
        """`args` as `PairScore` reads them, `pulls` a number a pair."""
        var pairs = args.p.count
        self.by_user = rs_by_line(col, List[Words](length=1, fill=args.p), users, 0)
        self.by_item = rs_by_line(col, List[Words](length=1, fill=args.q), items, 0)
        self.users = col.rent(users * (k + 1))
        self.items = col.rent(items * (k + 1))
        var of_users = CdeArgs()
        of_users.a = args.b
        of_users.d = pulls
        of_users.p = self.by_user.ints
        of_users.q = args.q
        of_users.h = self.users
        col.cells[PairBack[False]](users, 0, k, of_users, 2 * pairs * k)
        var of_items = CdeArgs()
        of_items.a = args.a
        of_items.c = args.c
        of_items.d = pulls
        of_items.p = self.by_item.ints
        of_items.q = args.p
        of_items.h = self.items
        if shift:
            col.cells[PairBack[True]](items, 0, k, of_items, 3 * pairs * k)
        else:
            col.cells[PairBack[False]](items, 0, k, of_items, 2 * pairs * k)

    def keep(self):
        """Named after the last wait for a launch that reads the pairs by their lines."""
        pass


def rated_predict_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradients in what `rated_predict` reads, from that in the ratings. The implicit part's is the users' own."""
    var who = String("svd_predict_vjp")
    var given = _Pairs(col, a, q, who)
    var grad = rs_shape(q, A_GRAD)
    if a[unsafe_offset=A_GRAD] == 0 or f5_count(grad) != given.pairs:
        raise rs_refused(who, "grad_ratings has the shape of the ratings, " + f5_shape_text(given.shape) + ", got " + f5_shape_text(grad))
    var there = given.there or rs_there(a, q, A_GRAD)
    var answers = Answers(there)
    var pulls = col.lend(a[unsafe_offset=A_GRAD], given.pairs, rs_there(a, q, A_GRAD))
    var k = given.k
    var bars = PairBars(col, given.args, pulls, given.users, given.items, k, given.shift)
    _part(col, answers, String("grad_user_factors"), bars.users, given.users, k + 1, 0, k, False)
    _part(col, answers, String("grad_item_factors"), bars.items, given.items, k + 1, 0, k, False)
    _part(col, answers, String("grad_user_biases"), bars.users, given.users, k + 1, k, 1, True)
    _part(col, answers, String("grad_item_biases"), bars.items, given.items, k + 1, k, 1, True)
    var mu_shape = List[Int]()
    if rs_given(a, q, A_THIRD):
        mu_shape = rs_shape(q, A_THIRD)
    var mu_at = answers.place("grad_global_mean", mu_shape)
    var mu = col.answer(mu_at, 1, there)
    var fold = rs_fold_room(col, given.pairs)
    fold_rows(col, pulls, given.pairs, 1, mu, fold)
    col.land(mu, mu_at, there)
    _part(col, answers, String("grad_user_implicit"), bars.users, given.users, k + 1, 0, k, False)
    col.finish()
    bars.keep()
    given.held.keep()
    answers.mint(result)


# ---------------------------------------------------------------- a triple's loss


def triple_loss[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, back: Bool, result: Int) raises:
    """BPR's loss summed over triples, or (`back`) its gradients in the two tables times that in the loss."""
    var who = String("bpr_loss_vjp") if back else String("bpr_loss")
    var x = rs_table(col, a, q, A_USERS, String("user_factors"), who)
    var y = rs_table(col, a, q, A_ITEMS, String("item_factors"), who)
    if x.wide != y.wide:
        raise rs_refused(who, "user_factors has rows of " + String(x.wide) + " numbers and item_factors of " + String(y.wide))
    var reg = rs_number(f[unsafe_offset=F_REG], String("regularization"), who)
    var k = x.wide
    var held = HeldInts()
    var args = CdeArgs()
    args.a = x.words
    args.b = y.words
    args.p = rs_ids(col, held, a, q, A_ROWS, x.rows, String("users"), who)
    args.q = rs_ids(col, held, a, q, A_COLUMNS, y.rows, String("positives"), who)
    args.c = rs_ids(col, held, a, q, A_OTHERS, y.rows, String("negatives"), who)
    var n = args.p.count
    if args.q.count != n or args.c.count != n:
        raise rs_refused(who, "users, positives and negatives name " + String(n) + ", " + String(args.q.count) + " and " + String(args.c.count)
                         + ": a triple has one of each")
    var there = rs_there(a, q, A_USERS) or rs_there(a, q, A_ITEMS) or (back and rs_there(a, q, A_GRAD))
    var answers = Answers(there)
    args.e = col.rent(2)
    var pair = CdeArgs()
    pair.a = col.put([reg])
    pair.b = col.put([Float32(1)])
    if back:
        if a[unsafe_offset=A_GRAD] == 0 or f5_count(rs_shape(q, A_GRAD)) != 1:
            raise rs_refused(who, "grad_loss is one number")
        pair.b = col.lend(a[unsafe_offset=A_GRAD], 1, rs_there(a, q, A_GRAD))
    pair.h = args.e
    col.cells[TableJoin](2, 0, 1, pair, 2)  # (the penalty and the loss' gradient, side by side)
    args.f = col.rent(n)
    args.h = col.rent(n)
    col.cells[TripleLoss](n, 0, k, args, 8 * n * k)
    if not back:
        var at = answers.place("loss", List[Int]())
        var loss = col.answer(at, 1, there)
        var fold = rs_fold_room(col, n)
        fold_rows(col, args.h, n, 1, loss, fold)
        col.land(loss, at, there)
        col.finish()
        held.keep()
        answers.mint(result)
        return
    var by_user = rs_by_line(col, List[Words](length=1, fill=args.p), x.rows, n)
    var twice = List[Words](length=1, fill=args.q)
    twice.append(args.c)
    var by_item = rs_by_line(col, twice, y.rows, n)
    var users_at = answers.place("grad_user_factors", [x.rows, k])
    var of_users = args
    of_users.d = args.f
    of_users.p = by_user.ints
    of_users.h = col.answer(users_at, x.rows * k, there)
    col.cells[TripleUsersBack](x.rows, 0, k, of_users, (3 * n + x.rows) * k)
    col.land(of_users.h, users_at, there)
    var items_at = answers.place("grad_item_factors", [y.rows, k])
    var of_items = args
    of_items.d = args.f
    of_items.p = by_item.ints
    of_items.q = args.p
    of_items.h = col.answer(items_at, y.rows * k, there)
    col.cells[TripleItemsBack](y.rows, 0, k, of_items, (4 * n + y.rows) * k)
    col.land(of_items.h, items_at, there)
    col.finish()
    by_user.keep()
    by_item.keep()
    held.keep()
    answers.mint(result)
