# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The gradients of the fits of ratings and of factorization machines, through their steps, behind the C interface (recsys/fit_back_cells.mojo has the
mathematics). Each makes the fit again, keeping what every step began with, and then takes its steps backward. What the fit draws is held.

CARE: a step of the fit is its own launches and one copy of what it is about to change; a step backward is a handful of launches, nothing
uploaded, rented or read in either. The memory is the steps times the model (`_kept` refuses more than one call's places). State: none."""
from cde.column import CdeArgs, CdeColumn, Words
from cde.request import Answers
from cde.row_sums import fold_rows
from cde.run import copy_words
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text
from core.sparse_admit import SPARSE_LAYOUT_BIT
from recsys.fit_back_cells import (
    AT_MU, AdamBack, Added, AddedPart, FmAlong, FmRowTwice, FmTwice, ImplicitBack, PullBack, PullsFolded, RatedRowBack, RatingsBack, RatingsLaid,
    SumsBack, TargetsBack, block_words,
)
from recsys.fm_cells import FM_LOGISTIC, FM_SQUARED, fm_sums_words
from recsys.fm_entry import FmRun
from recsys.matrix import rs_refused, rs_shape
from recsys.run import rs_filled, rs_fold_room, rs_given, rs_there
from recsys.sgd_cells import TableJoin
from recsys.sgd_entry import RatedRun
from recsys.words import (
    A_GRAD, A_IMPLICIT, A_ITEMS, A_ITEM_BIAS, A_MATRIX, A_SECOND, A_THIRD, A_USERS, A_USER_BIAS, I_DTYPE,
)

comptime _MOST = 2147483647


def _dense_only(q: F5IntPtr, name: String, who: String) raises:
    if (q[unsafe_offset=I_DTYPE + A_MATRIX] & SPARSE_LAYOUT_BIT) != 0:
        raise rs_refused(who, "the gradient in " + name + " is that of a dense array's numbers")


def _kept(words: Int, turns: Int, what: String, who: String) raises:
    """Refuses a fit whose steps, each of `words` numbers, one call can not keep."""
    if words > _MOST // max(turns, 1):
        raise rs_refused(who, "the gradient keeps the model at every one of " + String(turns) + " " + what
                         + ", more than 2^31 - 1 numbers: fewer of them, or a smaller model")


def _bar[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, k: Int, count: Int, name: String, who: String) raises -> Words:
    """The gradient array k in words of the run's own, zeros where it is not given."""
    var made = col.rent(count)
    if not rs_given(a, q, k):
        rs_filled(col, made, Float32(0))
        return made
    if f5_count(rs_shape(q, k)) != count:
        raise rs_refused(who, name + " has " + String(count) + " numbers, as what the fit answers, got shape " + f5_shape_text(rs_shape(q, k)))
    var given = col.lend(a[unsafe_offset=k], count, rs_there(a, q, k))
    copy_words(col, given, made)
    return made


def _joined_bar[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, factors: Int, biases: Int, rows: Int, n: Int, side: String,
                              who: String) raises -> Words:
    """The gradient in a table whose rows are factors and then the bias."""
    var args = CdeArgs()
    args.a = _bar(col, a, q, factors, rows * n, "grad_" + side + "_factors", who)
    args.b = _bar(col, a, q, biases, rows, "grad_" + side + "_biases", who)
    args.h = col.rent(rows * (n + 1))
    col.cells[TableJoin](args.h.count, 0, n, args, args.h.count)
    return args.h


def _add[E: CdeColumn](mut col: E, what: Words, to: Words) raises:
    var args = CdeArgs()
    args.a = what
    args.h = to
    col.cells[Added](to.count, 0, 0, args, to.count)


# ---------------------------------------------------------------- ratings


struct _RatedBars(Movable):
    """The gradients a backward pass moves, and its room."""

    var users: Words
    var items: Words
    var z: Words
    var s: Words
    var blocks: List[Words]  # of the entries of each side
    var floats: Words        # the steps, the penalties and mu
    var to_users: Words      # what one launch gives a table
    var to_items: Words
    var of_items: Words

    def __init__[E: CdeColumn](out self, mut col: E, a: F5IntPtr, q: F5IntPtr, run: RatedRun, who: String) raises:
        var rows = run.m.rows
        var cols = run.m.cols
        var wide = run.wide
        self.users = _joined_bar(col, a, q, A_USERS, A_USER_BIAS, rows, run.n, String("user"), who)
        self.items = _joined_bar(col, a, q, A_ITEMS, A_ITEM_BIAS, cols, run.n, String("item"), who)
        self.z = Words()
        self.s = Words()
        self.of_items = Words()
        if run.plus:
            self.z = _bar(col, a, q, A_IMPLICIT, cols * run.n, String("grad_implicit_factors"), who)
            self.s = _bar(col, a, q, A_GRAD, rows * run.n, String("grad_user_implicit"), who)
            self.of_items = col.rent(cols * wide)
        self.blocks = List[Words]()
        for _ in range(2):  # small-loop(the two sides)
            var made = col.rent(run.m.entries * block_words(wide))
            rs_filled(col, made, Float32(0))
            self.blocks.append(made)
        self.floats = col.rent(AT_MU + 1)
        copy_words(col, run.floats, self.floats.part(0, run.floats.count))
        copy_words(col, run.mu, self.floats.part(AT_MU, 1))
        self.to_users = col.rent(rows * wide)
        self.to_items = col.rent(cols * wide)


def _folded[E: CdeColumn, SIDE: Int](mut col: E, run: RatedRun, bars: _RatedBars) raises:
    """What the entries of side SIDE give the other side's table, added to its gradient."""
    var args = CdeArgs()
    args.g = bars.blocks[SIDE]
    args.p = run.m.ints
    args.h = bars.to_items if SIDE == 0 else bars.to_users
    col.cells[PullsFolded[SIDE]](run.m.cols if SIDE == 0 else run.m.rows, 0, 0, args, run.work())
    _add(col, args.h, bars.items if SIDE == 0 else bars.users)


def _implicit_too[E: CdeColumn](mut col: E, run: RatedRun, bars: _RatedBars) raises:
    """What a launch gave the users' factors is given to their s as well: the two are added in the score."""
    var args = CdeArgs()
    args.a = bars.to_users
    args.h = bars.s
    col.cells[AddedPart](bars.s.count, 0, run.n, args, bars.s.count)


def _rows_back[E: CdeColumn, SIDE: Int](mut col: E, run: RatedRun, bars: _RatedBars, own: Words, other: Words, s: Words) raises:
    """One launch over the lines of side SIDE backward: `own` its table before it, `other` the other side's."""
    var args = CdeArgs()
    args.a = own
    args.b = other
    args.c = s
    args.d = run.m.value(SIDE)
    args.e = bars.floats
    args.f = bars.s
    args.g = bars.blocks[SIDE]
    args.h = bars.users if SIDE == 0 else bars.items
    args.p = run.m.ints
    var lines = run.m.rows if SIDE == 0 else run.m.cols
    if run.plus:
        col.cells[RatedRowBack[SIDE, True]](lines, 0, 0, args, 4 * run.work())
    else:
        col.cells[RatedRowBack[SIDE, False]](lines, 0, 0, args, 4 * run.work())
    _folded[E, SIDE](col, run, bars)


def rated_fit_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, plus: Bool, result: Int) raises:
    """Of `rated_fit` in the numbers of a dense matrix of ratings."""
    var who = String("svdpp_fit_vjp") if plus else String("svd_fit_vjp")
    _dense_only(q, String("ratings"), who)
    var run = RatedRun(col, a, q, f, plus, who)
    var rows = run.m.rows
    var cols = run.m.cols
    var turns = run.passes
    var users = rows * run.wide
    var items = cols * run.wide
    var of_z = cols * run.n if plus else 0
    var of_s = rows * run.n if plus else 0
    var each = users + items + of_z + of_s
    _kept(each, turns + 1, String("epochs"), who)
    var bars = _RatedBars(col, a, q, run, who)
    var tape = col.rent((turns + 1) * each)
    for turn in range(turns + 1):  # driver-loop: over the passes, and the tables after the last one
        var page = tape.part(turn * each, each)
        copy_words(col, run.users, page.part(0, users))
        copy_words(col, run.items, page.part(users, items))
        if plus:
            copy_words(col, run.z, page.part(users + items, of_z))
            copy_words(col, run.s, page.part(users + items + of_z, of_s))
        if turn < turns:
            run.turn(col)
    for back in range(turns):  # driver-loop: over the passes, the last first
        var before = tape.part((turns - 1 - back) * each, each)
        var after = tape.part((turns - back) * each, each)
        var s = before.part(users + items + of_z, of_s)
        if plus:
            _implicit_back(col, run, bars, before.part(users + items, of_z), s, after.part(0, users), after.part(users, items))
        _rows_back[E, 1](col, run, bars, before.part(users, items), after.part(0, users), s)
        if plus:
            _implicit_too(col, run, bars)
        _rows_back[E, 0](col, run, bars, before.part(0, users), before.part(users, items), s)
    var there = rs_there(a, q, A_MATRIX)
    var grads: List[Int] = [A_USERS, A_ITEMS, A_USER_BIAS, A_ITEM_BIAS, A_IMPLICIT, A_GRAD, A_THIRD]
    for k in range(len(grads)):  # small-loop(the gradients given)
        there = there or rs_there(a, q, grads[k])
    var answers = Answers(there)
    var entries = run.m.entries
    var each_one = CdeArgs()
    each_one.a = bars.blocks[0]
    each_one.b = bars.blocks[1]
    each_one.p = run.m.ints
    each_one.h = col.rent(entries)
    col.cells[RatingsBack](rows, 0, 0, each_one, 20 * entries + rows)
    var laid = CdeArgs()
    laid.a = each_one.h
    laid.b = col.rent(1)
    var fold = rs_fold_room(col, entries)
    fold_rows(col, each_one.h, entries, 1, laid.b, fold)
    laid.c = _bar(col, a, q, A_THIRD, 1, String("grad_global_mean"), who)
    laid.p = run.m.ints
    var at = answers.place("grad_ratings", [rows, cols])
    laid.h = col.answer(at, rows * cols, there)
    col.cells[RatingsLaid](rows, 0, entries, laid, rows * cols + entries)
    col.land(laid.h, at, there)
    col.finish()
    run.m.keep()
    answers.mint(result)


def _implicit_back[E: CdeColumn](mut col: E, run: RatedRun, bars: _RatedBars, z: Words, s: Words, users: Words, items: Words) raises:
    """SVD++'s joint step backward: `z` and `s` before it, the tables as it read them. The gradient in the s after it goes to its z first; that in the s
    before begins here."""
    var sums = CdeArgs()
    sums.a = bars.s
    sums.h = bars.z
    sums.p = run.m.ints
    col.cells[SumsBack](run.m.cols, 0, run.n, sums, 2 * run.m.entries * run.n)
    var pull = run.of(0)  # what the users asked, made again
    pull.a = users
    pull.b = items
    pull.c = s
    pull.h = run.asked
    run.asked_again(col, pull)
    var move = CdeArgs()
    move.a = z
    move.b = run.asked
    move.c = col_copy(col, bars.z, run.next_z)
    move.e = bars.floats
    move.g = bars.of_items
    move.h = bars.z
    move.p = run.m.ints
    col.cells[ImplicitBack](run.m.cols, 0, 0, move, 4 * run.m.entries * run.n)
    var give = CdeArgs()
    give.a = users
    give.b = items
    give.c = s
    give.d = run.m.value(0)
    give.e = bars.floats
    give.f = bars.of_items
    give.g = bars.blocks[0]
    give.h = bars.to_users
    give.p = run.m.ints
    col.cells[PullBack](run.m.rows, 0, 0, give, 3 * run.work())
    _folded[E, 0](col, run, bars)
    _add(col, bars.to_users, bars.users)
    rs_filled(col, bars.s, Float32(0))
    _implicit_too(col, run, bars)


def col_copy[E: CdeColumn](mut col: E, src: Words, room: Words) raises -> Words:
    """`src` copied to `room`, for a launch that writes where it would read."""
    copy_words(col, src, room)
    return room


# ---------------------------------------------------------------- machines


def fm_fit_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """Of `fm_fit` in a dense X and, for the squared error, in the targets."""
    var who = String("fm_fit_vjp")
    _dense_only(q, String("X"), who)
    var run = FmRun(col, a, q, f, who, True)
    if run.fielded:
        _machine_back[E, True](col, run, a, q, who, result)
    else:
        _machine_back[E, False](col, run, a, q, who, result)


def _machine_back[E: CdeColumn, FIELDED: Bool](mut col: E, run: FmRun, a: F5IntPtr, q: F5IntPtr, who: String, result: Int) raises:
    var total = run.total
    var rows = run.m.rows
    var cols = run.m.cols
    _kept(3 * total, run.steps + 1, String("steps"), who)
    # the gradients in the parameters, in m and in v, behind the two moments before a step: what `AdamBack` reads
    var moving = col.rent(5 * total)
    rs_filled(col, moving, Float32(0))
    var w0 = _bar(col, a, q, A_THIRD, 1, String("grad_w0"), who)
    var w = _bar(col, a, q, A_ITEMS, cols, String("grad_w"), who)
    var v = _bar(col, a, q, A_USERS, total - 1 - cols, String("grad_V"), who)
    copy_words(col, w0, moving.part(2 * total, 1))
    copy_words(col, w, moving.part(2 * total + 1, cols))
    copy_words(col, v, moving.part(2 * total + 1 + cols, total - 1 - cols))
    var weights = run.score.a
    var tape = col.rent(3 * total * (run.steps + 1))
    for turn in range(run.steps):  # driver-loop: over the steps
        var page = tape.part(3 * total * turn, 3 * total)
        copy_words(col, weights, page.part(0, total))
        copy_words(col, run.step.g, page.part(total, total))
        copy_words(col, run.step.h, page.part(2 * total, total))
        run.scored(col, turn)
        run.moved(col, turn)
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_SECOND) or rs_there(a, q, A_ITEMS) or rs_there(a, q, A_USERS) or rs_there(a, q, A_THIRD)
    var answers = Answers(there)
    var x_at = answers.place("grad_X", [rows, cols])
    var of_x = col.answer(x_at, rows * cols, there)
    rs_filled(col, of_x, Float32(0))
    var y_at = answers.place("grad_y", [rows])
    var of_y = col.answer(y_at, rows, there)
    rs_filled(col, of_y, Float32(0))
    var adam = run.step
    adam.g = moving
    adam.h = col.rent(4 * total)
    var along = run.score
    along.b = run.score.g
    along.c = adam.h.part(0, total)
    along.g = col.rent(run.batch * fm_sums_words(run.rank, run.fields))
    along.h = run.score.f.part(run.batch, run.batch)
    var twice = run.step
    twice.c = along.c
    twice.e = col.rent(1)
    twice.g = along.g
    twice.h = adam.h.part(total, total)
    var of_rows = along
    of_rows.f = run.score.f
    of_rows.h = of_x
    var of_targets = CdeArgs()
    of_targets.a = along.h
    of_targets.h = of_y
    for back in range(run.steps):  # driver-loop: over the steps, the last first
        var turn = run.steps - 1 - back
        var page = tape.part(3 * total * turn, 3 * total)
        copy_words(col, page.part(0, total), weights)
        copy_words(col, page.part(total, 2 * total), moving.part(0, 2 * total))
        run.scored(col, turn)  # (the slopes and the T of the step, made again)
        col.cells[AdamBack[FIELDED]](total, 0, turn, adam, 60 * total + 2 * run.work)
        var count = run.count(turn)
        var first = run.first(turn)
        along.e = run.weight(turn)
        if run.classes:
            col.cells[FmAlong[FIELDED, FM_LOGISTIC]](count, first, 0, along, 2 * run.work)
        else:
            col.cells[FmAlong[FIELDED, FM_SQUARED]](count, first, 0, along, 2 * run.work)
            col.cells[TargetsBack](count, first, 0, of_targets, count)
        fold_rows(col, along.h.part(0, count), count, 1, twice.e, run.fold)
        col.cells[FmTwice[FIELDED]](total, 0, turn, twice, 10 * total + 4 * run.work)
        col.cells[FmRowTwice[FIELDED]](count, first, 0, of_rows, 6 * count * cols * run.fields * run.rank)
        copy_words(col, adam.h.part(total, 3 * total), moving.part(2 * total, 3 * total))
    col.land(of_x, x_at, there)
    col.land(of_y, y_at, there)
    col.finish()
    run.m.keep()
    run.held.keep()
    answers.mint(result)
