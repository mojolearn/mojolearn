# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Factorization machines behind the C interface (recsys/fm_cells.mojo has the mathematics): the fit of a regression or of two classes, a
model's scores, probabilities and classes, and the transpose of the scores.

THE FIT: w0 and w begin at 0 and V at normal numbers of random_state's stream. The rows are taken in the order given, batch_size a step, and a
step is one of Adam (0.9, 0.999, 1e-8) on the batch's mean loss. CARE: the matrix both ways, the floats of every step, the T of a batch and
Adam's moments are made once; a step is its launches, with nothing uploaded, rented or read. The features' fields are read on the host, where
their number lays out V. State: none."""
from std.math import ceildiv
from cde.column import CdeArgs, CdeColumn, Words
from cde.request import Answers
from cde.run import copy_words, fold_rows
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_shape_text, f5_words32
from recsys.fm_cells import (
    FE_BETA1, FE_BETA2, FE_C1, FE_C2, FE_EPS, FE_REG_V, FE_REG_W, FE_STEPS, FM_LOGISTIC, FM_RAW, FM_SQUARED, FmGradient, FmLink, FmRowBack, FmScore,
    FmStep, fm_sums_words,
)
from recsys.matrix import Interactions, RunHead, rs_refused, rs_shape
from recsys.rank_cells import Over
from recsys.run import (
    rs_drawn, rs_filled, rs_fold_room, rs_given, rs_land_ints, rs_number, rs_place_ints, rs_ranges, rs_scratch, rs_seed, rs_table, rs_there, rs_whole,
)
from recsys.words import (
    A_GRAD, A_IMPLICIT, A_ITEMS, A_MATRIX, A_SECOND, A_THIRD, A_USERS, F_RATE, F_REG_V, F_REG_W, F_STD, I_DTYPE, Q_ANSWER, Q_BATCH, Q_BATCH_GIVEN,
    Q_FACTORS, Q_ITERATIONS, Q_LOSSES, Q_TASK, Q_WITH_X,
)
from core.sparse_admit import SPARSE_LAYOUT_BIT
from sequence.opt_torch_body import torch_adam_scalars

comptime _PAIR_STREAM = 205
comptime _MOST = 2147483647
comptime _MOST_FIELDS = 1024

comptime ANSWER_SCORE = 0
comptime ANSWER_PROBABILITY = 1
comptime ANSWER_CLASS = 2


def _fields(a: F5IntPtr, q: F5IntPtr, cols: Int, who: String, mut count: Int) raises -> List[Int]:
    """The features' fields, none for a plain machine; `count` how many there are."""
    var found = List[Int]()
    count = 1
    if not rs_given(a, q, A_IMPLICIT):
        return found^
    var shape = rs_shape(q, A_IMPLICIT)
    if len(shape) != 1 or shape[0] != cols:
        raise rs_refused(who, "fields has shape " + f5_shape_text(shape) + ": one whole number for each of the " + String(cols) + " features")
    var src = f5_words32(a[unsafe_offset=A_IMPLICIT])
    for j in range(cols):  # admission: the features' fields
        var field = Int(src[unsafe_offset=j])
        if field < 0 or field >= _MOST_FIELDS:
            raise rs_refused(who, "fields holds " + String(field) + ": a field is from 0 to " + String(_MOST_FIELDS - 1))
        count = max(count, field + 1)
        found.append(field)
    return found^


def _v_shape(cols: Int, fields: Int, rank: Int, fielded: Bool) -> List[Int]:
    var shape: List[Int] = [cols]
    if fielded:
        shape.append(fields)
    shape.append(rank)
    return shape^


def _sized(cols: Int, fields: Int, rank: Int, rows: Int, who: String) raises:
    """Refuses a model, or the sums of the rows of one launch, past a 32-bit index."""
    var row = fields * fields * rank
    if cols > (_MOST - 1) // (fields * rank + 1) or rows > _MOST // row:
        raise rs_refused(who, "the model, or what a batch of " + String(rows) + " rows needs, has more than 2^31 - 1 numbers: a smaller rank, "
                         + "fewer fields, or a batch_size")


def fm_fit[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """A machine fitted to targets (Q_TASK 0) or to two classes (1)."""
    var classes = q[unsafe_offset=Q_TASK] != 0
    var who = String("fm_classification_fit") if classes else String("fm_regression_fit")
    var rank = rs_whole(q[unsafe_offset=Q_FACTORS], 1, String("rank"), who)
    var passes = rs_whole(q[unsafe_offset=Q_ITERATIONS], 0, String("n_iter"), who)
    var rate = rs_number(f[unsafe_offset=F_RATE], String("step_size"), who, True)
    var spread = rs_number(f[unsafe_offset=F_STD], String("init_stdev"), who)
    var reg_w = rs_number(f[unsafe_offset=F_REG_W], String("l2_reg_w"), who)
    var reg_v = rs_number(f[unsafe_offset=F_REG_V], String("l2_reg_V"), who)
    var seed = rs_seed(q, who)
    var shape = rs_shape(q, A_MATRIX)
    var rows = shape[0] if len(shape) == 2 else 1
    var cols = shape[1] if len(shape) == 2 else 1
    var fields = 1
    var of_field = _fields(a, q, cols, who, fields)
    var fielded = len(of_field) > 0
    var batch = max(rows, 1)
    if q[unsafe_offset=Q_BATCH_GIVEN] != 0:
        batch = min(batch, rs_whole(q[unsafe_offset=Q_BATCH], 1, String("batch_size"), who))
    _sized(cols, fields, rank, batch, who)
    var head = RunHead(seed, rank)
    head.a = fields
    head.b = batch
    var m = Interactions(a, q, A_MATRIX, String("X"), who, True, head)
    var y = rs_table(col, a, q, A_SECOND, String("y"), who, 1)
    if y.rows != rows:
        raise rs_refused(who, "y has " + String(y.rows) + " numbers for the " + String(rows) + " rows of X")
    var there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_SECOND)
    var total = 1 + cols + cols * fields * rank
    var weights = col.rent(total)
    rs_filled(col, weights.part(0, 1 + cols), Float32(0))
    rs_drawn[E, True](col, weights.part(1 + cols, cols * fields * rank), rank, seed, _PAIR_STREAM, Float32(0), spread)
    var batches = ceildiv(rows, batch)
    var last = rows - (batches - 1) * batch
    var steps = passes * batches
    var answers = Answers(there)
    var w0_at = answers.place("w0_", List[Int]())
    var w_at = answers.place("w_", [cols])
    var v_shape = _v_shape(cols, fields, rank, fielded)
    var v_at = answers.place("V_", v_shape)
    var told = q[unsafe_offset=Q_LOSSES] != 0 and steps > 0
    var losses_at = answers.place("losses", [steps if told else 0])
    var losses = Words()
    if told:
        losses = col.answer(losses_at, steps, there)
    var score = CdeArgs()
    score.a = weights
    score.b = y.words
    score.d = m.value(0)
    score.f = col.rent(batch)
    score.g = col.rent(batch * fm_sums_words(rank, fields))
    score.h = col.rent(batch)
    score.p = m.ints
    if fielded:
        score.q = col.put_ints(of_field)
    var step = CdeArgs()
    step.a = weights
    step.b = score.g
    step.c = col.rent(1)
    step.d = m.value(1)
    step.e = col.put(_steps(rate, reg_w, reg_v, steps))
    step.f = score.f
    step.g = col.rent(total)
    step.h = col.rent(total)
    step.p = m.ints
    step.q = score.q
    rs_filled(col, step.g, Float32(0))
    rs_filled(col, step.h, Float32(0))
    var whole = col.put([Float32(1) / Float32(batch)])
    var rest = col.put([Float32(1) / Float32(last)])
    var fold = rs_fold_room(col, batch)
    var mean = CdeArgs()
    mean.a = col.rent(1)
    var work = 4 * (m.entries // batches + 1) * fields * rank
    for turn in range(steps):  # driver-loop: over the steps
        var place = turn % batches
        var count = last if place == batches - 1 else batch
        score.e = rest if place == batches - 1 else whole
        if classes:
            _scored[E, FM_LOGISTIC](col, score, count, place * batch, fielded, work)
        else:
            _scored[E, FM_SQUARED](col, score, count, place * batch, fielded, work)
        fold_rows(col, score.f.part(0, count), count, 1, step.c, fold)
        if told:
            fold_rows(col, score.h.part(0, count), count, 1, mean.a, fold)
            mean.h = losses.part(turn, 1)
            col.cells[Over](1, 0, count, mean, 1)
        if fielded:
            col.cells[FmStep[True]](total, 0, turn, step, 30 * total + 2 * work)
        else:
            col.cells[FmStep[False]](total, 0, turn, step, 30 * total + 2 * work)
    _landed(col, weights.part(0, 1), w0_at, there)
    _landed(col, weights.part(1, cols), w_at, there)
    _landed(col, weights.part(1 + cols, cols * fields * rank), v_at, there)
    if told:
        col.land(losses, losses_at, there)
    col.finish()
    m.keep()
    answers.mint(result)


def _scored[E: CdeColumn, MAKES: Int](mut col: E, args: CdeArgs, count: Int, first: Int, fielded: Bool, work: Int) raises:
    """The rows first .. first + count - 1 scored in one launch, their T kept."""
    if fielded:
        col.cells[FmScore[True, MAKES]](count, first, 0, args, work)
    else:
        col.cells[FmScore[False, MAKES]](count, first, 0, args, work)


def _landed[E: CdeColumn](mut col: E, words: Words, at: Int, there: Bool) raises:
    """A run of the column's words as the answer at `at`."""
    var dst = col.answer(at, words.count, there)
    copy_words(col, words, dst)
    col.land(dst, at, there)


def _steps(rate: Float32, reg_w: Float32, reg_v: Float32, steps: Int) -> List[Float32]:
    """The floats FE_*: Adam's numbers, the penalties and, for every step, the two of its bias corrections."""
    var made = List[Float32](length=FE_STEPS + 2 * steps, fill=Float32(0))
    var beta1 = Float32(0.9)
    var beta2 = Float32(0.999)
    made[FE_BETA1] = beta1
    made[FE_C1] = Float32(1) - beta1
    made[FE_BETA2] = beta2
    made[FE_C2] = Float32(1) - beta2
    made[FE_EPS] = Float32(1e-8)
    made[FE_REG_W] = reg_w
    made[FE_REG_V] = reg_v
    for k in range(steps):  # small-loop(two numbers a step)
        var s = torch_adam_scalars(rate, beta1, beta2, k + 1)
        made[FE_STEPS + 2 * k] = s[5]
        made[FE_STEPS + 2 * k + 1] = s[4]
    return made^


# ---------------------------------------------------------------- a model's answers


struct _Model(Movable):
    """A machine and the rows it is asked about, as recsys/fm_cells.mojo `FmScore` reads them."""

    var m: Interactions
    var args: CdeArgs
    var rows: Int
    var cols: Int
    var rank: Int
    var fields: Int
    var fielded: Bool
    var there: Bool
    var v_shape: List[Int]

    def __init__[E: CdeColumn](out self, mut col: E, a: F5IntPtr, q: F5IntPtr, who: String, both: Bool) raises:
        self.v_shape = rs_shape(q, A_USERS)
        var shape = rs_shape(q, A_MATRIX)
        self.rows = shape[0] if len(shape) == 2 else 1
        self.cols = shape[1] if len(shape) == 2 else 1
        self.fields = 1
        var of_field = _fields(a, q, self.cols, who, self.fields)
        self.fielded = len(of_field) > 0
        if not rs_given(a, q, A_USERS) or not rs_given(a, q, A_ITEMS):
            raise rs_refused(who, "w_ and V_ hold nothing: call fit first")
        var axes = len(self.v_shape)
        if self.fielded and axes == 3 and self.fields <= self.v_shape[1]:
            self.fields = self.v_shape[1]  # (rows of features may leave out the model's last fields)
        self.rank = self.v_shape[axes - 1]
        var fits = (axes == 3 and self.v_shape[1] == self.fields) if self.fielded else axes == 2
        if not fits or self.v_shape[0] != self.cols:
            raise rs_refused(who, "V_ has shape " + f5_shape_text(self.v_shape) + " for " + String(self.cols) + " features"
                             + (String(" and the fields given: (features, fields, rank)") if self.fielded else String(": (features, rank)")))
        _sized(self.cols, self.fields, self.rank, self.rows if both else 1, who)
        var head = RunHead(UInt64(0), self.rank)
        head.a = self.fields
        self.m = Interactions(a, q, A_MATRIX, String("X"), who, both, head)
        self.there = rs_there(a, q, A_MATRIX) or rs_there(a, q, A_USERS) or rs_there(a, q, A_ITEMS) or rs_there(a, q, A_THIRD)
        var w = rs_table(col, a, q, A_ITEMS, String("w_"), who, 1)
        if w.rows != self.cols:
            raise rs_refused(who, "w_ has " + String(w.rows) + " numbers for " + String(self.cols) + " features")
        var pairs = self.cols * self.fields * self.rank
        var weights = col.rent(1 + self.cols + pairs)
        self.args = CdeArgs()
        self.args.a = weights
        self.args.d = self.m.value(0)
        self.args.p = self.m.ints
        if self.fielded:
            self.args.q = col.put_ints(of_field)
        if rs_given(a, q, A_THIRD):
            if f5_count(rs_shape(q, A_THIRD)) != 1:
                raise rs_refused(who, "w0_ is one number, got shape " + f5_shape_text(rs_shape(q, A_THIRD)))
            var w0 = _lent(col, a, q, A_THIRD, 1)
            copy_words(col, w0, weights.part(0, 1))
        else:
            rs_filled(col, weights.part(0, 1), Float32(0))
        copy_words(col, w.words, weights.part(1, self.cols))
        var v = _lent(col, a, q, A_USERS, pairs)
        copy_words(col, v, weights.part(1 + self.cols, pairs))


def _lent[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, k: Int, count: Int) raises -> Words:
    return col.lend(a[unsafe_offset=k], count, rs_there(a, q, k))


def fm_predict[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The rows' scores, the probabilities of the class 1, or the classes (Q_ANSWER)."""
    var what = q[unsafe_offset=Q_ANSWER]
    var who = String("fm_predict")
    if what != ANSWER_SCORE:
        who = String("fm_predict_proba") if what == ANSWER_PROBABILITY else String("fm_classify")
    var x = _Model(col, a, q, who, False)
    var answers = Answers(x.there)
    var at = 0
    var made = Words()
    if what == ANSWER_CLASS:
        made = rs_place_ints(col, answers, String("classes"), [x.rows], at)
    else:
        at = answers.place(String("probabilities") if what == ANSWER_PROBABILITY else String("scores"), [x.rows])
        made = col.answer(at, x.rows, x.there)
    var args = x.args
    args.h = made if what == ANSWER_SCORE else col.rent(x.rows)
    var room = rs_scratch(col, fm_sums_words(x.rank, x.fields), x.rows)
    var work = (4 * x.m.entries + x.rows * x.fields) * x.fields * x.rank
    if x.fielded:
        rs_ranges[E, FmScore[True, FM_RAW]](col, args, room, x.rows, 0, work)
    else:
        rs_ranges[E, FmScore[False, FM_RAW]](col, args, room, x.rows, 0, work)
    if what != ANSWER_SCORE:
        var link = CdeArgs()
        link.a = args.h
        if what == ANSWER_CLASS:
            link.q = made
            col.cells[FmLink[True]](x.rows, 0, 0, link, x.rows)
        else:
            link.h = made
            col.cells[FmLink[False]](x.rows, 0, 0, link, 20 * x.rows)
    if what == ANSWER_CLASS:
        rs_land_ints(col, made, at, x.there)
    else:
        col.land(made, at, x.there)
    col.finish()
    x.m.keep()
    answers.mint(result)


def fm_predict_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The gradients in w0, w, V and a dense X from that in the scores."""
    var who = String("fm_predict_vjp")
    var with_x = q[unsafe_offset=Q_WITH_X] != 0
    if with_x and (q[unsafe_offset=I_DTYPE + A_MATRIX] & SPARSE_LAYOUT_BIT) != 0:
        raise rs_refused(who, "the gradient in X is that of a dense array's numbers: pass with_grad_X=False for a sparse matrix")
    var x = _Model(col, a, q, who, True)
    var shape = rs_shape(q, A_GRAD)
    if a[unsafe_offset=A_GRAD] == 0 or f5_count(shape) != x.rows:
        raise rs_refused(who, "grad_scores has one number for each of the " + String(x.rows) + " rows, got shape " + f5_shape_text(shape))
    var there = x.there or rs_there(a, q, A_GRAD)
    var pulls = _lent(col, a, q, A_GRAD, x.rows)
    var args = x.args
    args.g = col.rent(x.rows * fm_sums_words(x.rank, x.fields))
    args.h = col.rent(x.rows)
    var work = 4 * (x.m.entries + 1) * x.fields * x.rank
    _scored[E, FM_RAW](col, args, x.rows, 0, x.fielded, work)
    var back = x.args
    back.b = args.g
    back.d = x.m.value(1)
    back.f = pulls
    var answers = Answers(there)
    var w0_shape = List[Int]()
    if a[unsafe_offset=A_THIRD] != 0:
        w0_shape = rs_shape(q, A_THIRD)
    var w0_at = answers.place("grad_w0", w0_shape)
    var w0 = col.answer(w0_at, 1, there)
    var fold = rs_fold_room(col, x.rows)
    fold_rows(col, pulls, x.rows, 1, w0, fold)
    col.land(w0, w0_at, there)
    var w_at = answers.place("grad_w", [x.cols])
    back.h = col.answer(w_at, x.cols, there)
    _slopes(col, back, x.cols, 1, x.fielded, work)
    col.land(back.h, w_at, there)
    var v_at = answers.place("grad_V", x.v_shape)
    var pairs = x.cols * x.fields * x.rank
    back.h = col.answer(v_at, pairs, there)
    _slopes(col, back, pairs, 1 + x.cols, x.fielded, work)
    col.land(back.h, v_at, there)
    if with_x:
        var x_at = answers.place("grad_X", [x.rows, x.cols])
        back.d = x.m.value(0)
        back.h = col.answer(x_at, x.rows * x.cols, there)
        if x.fielded:
            col.cells[FmRowBack[True]](x.rows, 0, 0, back, 2 * x.rows * x.cols * x.fields * x.rank)
        else:
            col.cells[FmRowBack[False]](x.rows, 0, 0, back, 2 * x.rows * x.cols * x.rank)
        col.land(back.h, x_at, there)
    col.finish()
    x.m.keep()
    answers.mint(result)


def _slopes[E: CdeColumn](mut col: E, args: CdeArgs, count: Int, first: Int, fielded: Bool, work: Int) raises:
    """The gradient in the parameters first .. first + count - 1."""
    if fielded:
        col.cells[FmGradient[True]](count, 0, first, args, work)
    else:
        col.cells[FmGradient[False]](count, 0, first, args, work)
