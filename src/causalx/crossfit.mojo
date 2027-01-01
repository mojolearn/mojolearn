# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CROSS-FITTING (Chernozhukov et al. 2018; lanes w1363 and w1397): what X and W say of Y and of each treatment, taken out of them by models
that were fitted without the row. The rows are dealt to cv folds by the library's stream words (causal/folds.mojo crossfit_folds; a binary
treatment arm by arm, a group never split); mc_iters cuts are averaged.

THE LINEAR MODEL OF EVERY FOLD IS ONE FACTORIZATION (model_y, model_t None). Z = [1, X, W] = U R of all rows, and e = y - U U'y. Of the
fold's rows f, what the least squares of the other rows leaves is

    e_f + U_f (I - U_f'U_f)^-1 U_f'e_f

(the least squares without a block of rows, by the inverse of a matrix less a product), so a fold costs products with its own rows and one
system of Z's width, and Y and every treatment are sides of it together. It is LinearRegression()'s answer. Where the fold's rows hold a
column of Z almost alone (an eigenvalue of I - U_f'U_f below _LEAST, past which the system loses more than three digits) or Z's columns
are not independent, the models are fitted instead, each on its own rows.

GIVEN MODELS are any estimators of the library, a copy a fold and a target, fitted and asked through core/nested_start.mojo, the one entry
of an estimator fitted inside another's fit. WHICH RUN AT ONCE, by causal/given_models.mojo's rule: on the CPU column every fold's and every
iteration's fits run over the host's cores where the models may (`nested_start_apart`) and there are enough of them to keep half of the
cores busy, each core holding one fit's rows; fewer fits, or a meta-estimator, run one after another, each over all the cores. On a GPU
the folds' fits of a model whose kind fits several members in one operation are made ready together and asked of it once (lane w1443;
`_in_set`; core/nested_start.mojo THE FITS OF A SET): their launches stand in one queue, and a fit's words are its lone fit's. Any other
model's run one after another there. The answers do not depend on which.

THE GPU. X and W go up once; a fold's rows are gathered there, a model that reads its rows on the device gets them there, and one that
leaves its answers there has them read there. THE HOST holds the folds, a number a row, and a binary treatment, which the folds of its arms
are made of; it reads one number a fold of the linear model. State: none."""
from causal.common import f32_at, gather_rows_f32, ptr32, ptr64
from causal.folds import crossfit_folds, crossfit_group_folds, iteration_seed, rows_matching
from causalx.steps import cx_factor, cx_least_value, cx_ones, cx_outside, cx_refused
from core.abi.abi_core import MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_workers
from core.io.io_core import member_device_dst, member_device_x
from core.lent_call import LentCall
from core.member_host_params import member_host_named_state
from core.member_schema import schema_find
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue
from core.member_state_drop import member_state_mint_or_free
from core.nested_block import NestedHeld
from core.nested_start import (
    NESTED_LINEAR_LOGISTIC, NESTED_LINEAR_OLS, nested_start_answer, nested_start_apart, nested_start_fit, nested_start_linear,
    nested_start_mask, nested_start_open, NESTED_SET_MOST, NestedFitSet, nested_start_fit_set, nested_start_together,
)
from core.neural_context import process_ctx
from decomposition.planar_kit import KitPair, MxIntPtr, mx_cols, mx_keep, mx_lend
from decomposition.tri_wave_run import Planar, planar_on
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from dmd.steps import dm_joined, dm_words
from x_decomp.cells import OP_SQRT
from x_decomp.linalg_ops_kit_run import LinKit, OP_ADD, OP_DIV, OP_MUL, OP_SCALE, OP_SUB

#: the least share of a direction of Z that the rows outside a fold must hold for the one factorization to answer for it
comptime _LEAST = 1e-3


struct DmlAsk(Copyable, Movable):
    """The settings of the residuals. model_y, model_t: states of this library, 0 for the default linear ones."""
    var who: String
    var model_y: Int
    var model_t: Int
    var binary: Bool
    var folds: Int
    var iterations: Int
    var seed: UInt64

    def __init__(out self, var who: String):
        self.who = who^
        self.model_y = 0
        self.model_t = 0
        self.binary = False
        self.folds = 2
        self.iterations = 1
        self.seed = 0


struct DmlRows(Movable):
    """The rows of one fit on the kit: y (n, 1), t (n, d), the nuisance models' features (n, p), -1 none, and the weights, -1 none."""
    var y: Int
    var t: Int
    var features: Int
    var weights: Int
    var groups: Int

    def __init__(out self, y: Int, t: Int, features: Int, weights: Int, groups: Int):
        self.y = y
        self.t = t
        self.features = features
        self.weights = weights
        self.groups = groups


struct DmlResiduals(Movable):
    """y (n, 1) and t (n, d), each less what its model says of it."""
    var y: Int
    var t: Int

    def __init__(out self, y: Int, t: Int):
        self.y = y
        self.t = t


def cx_named(name: String, keys: List[String], values: List[SchemaValue]) raises -> Int:
    """An unfitted state of the class `name` with these named values, every other its default, on this library's column: its handle, which
    the caller frees (`member_state_free_made`). One admission, as causal/fn_entry.mojo's default model."""
    var index = schema_find(name)
    if index < 0:
        raise Error("RuntimeError: mojolearn core: no estimator named '" + name + "' in this library's schema")
    var made = member_host_named_state(index, keys, values)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    return member_state_mint_or_free(made.plan, made.state, record^)


def cx_index(mut kit: LinKit, rows: List[Int]) raises -> Int:
    """Row numbers as the kit's index row."""
    var row = kit.zeros(1, len(rows))
    var p = kit.ptr(row)
    for i in range(len(rows)):  # small-loop(one index a row of a fold)
        p[unsafe_offset=i] = Float32(rows[i])
    return row


# ---------------------------------------------------------------- a model's fit and answers


def cx_word[DEVICE: Bool](mut kit: LinKit, m: Int, there: Bool, mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """What a nested fit takes for the matrix m: the hand-off word of its words on the device where the model reads them there
    (`there`), else the address of its host words, which the kit keeps to its end."""
    comptime if DEVICE:
        if there:
            held.append(mx_keep(kit, KitPair(m, -1)))
            return words.word(held[len(held) - 1].at(0), kit.n(m))
    return kit.addr(kit.reshape(m, kit.r(m), kit.c(m)))


def cx_asked[DEVICE: Bool](mut kit: LinKit, fitted: Int, mask: Int, x: Int, rows: Int, cols: Int, width: Int, shares: Bool,
                           mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """The answers (rows, width) of a fitted copy of the rows at the word x: its predictions, or its probabilities (`shares`)."""
    var operation = MEMBER_OP_PREDICT_PROBA if shares else MEMBER_OP_PREDICT
    var made: Planar
    var at: Int
    comptime if DEVICE:
        if member_device_dst(mask, operation):
            made = planar_on(process_ctx[TD_CTX_SLOT](), rows, width, False, False)
            at = words.word(made.at(0), rows * width)
        else:
            made = Planar(rows, width, False)
            at = made.at(0)
    else:
        made = Planar(rows, width, False)
        at = made.at(0)
    _ = nested_start_answer(fitted, x, rows, cols, width, shares, at)
    held.append(made^)
    return mx_lend(kit, held[len(held) - 1]).re


struct CxModel(Movable):
    """One model, unfitted, as the fit holds it."""
    var held: NestedHeld
    var mask: Int

    def __init__(out self, given: Int, logistic: Bool) raises:
        if given != 0:
            self.held = NestedHeld(nested_start_open(given))
        elif logistic:
            # LogisticRegression()'s own defaults: C, tol, max_iter, fit_intercept, l2
            self.held = NestedHeld(nested_start_linear(NESTED_LINEAR_LOGISTIC, [1.0, 1e-4, 100.0, 1.0, 2.0]))
        else:
            self.held = NestedHeld(nested_start_linear(NESTED_LINEAR_OLS, [1.0]))
        self.mask = nested_start_mask(self.held.fitted)

    def reads_there(self, shares: Bool) -> Bool:
        return member_device_x(self.mask, MEMBER_OP_FIT) and member_device_x(
            self.mask, MEMBER_OP_PREDICT_PROBA if shares else MEMBER_OP_PREDICT)


struct CxLaid(Movable):
    """A matrix of the kit that several nested fits read, and its words for them (`cx_word`), each made when the first model asks for it and
    kept: for the models that read the device, and for those that read host words. m -1: none, whose word is 0."""
    var m: Int
    var on_device: Int  # 0: not made yet
    var at_host: Int

    def __init__(out self, m: Int):
        self.m = m
        self.on_device = 0
        self.at_host = 0

    def word[DEVICE: Bool](mut self, mut kit: LinKit, there: Bool, mut words: LentCall, mut held: List[Planar]) raises -> Int:
        if self.m < 0:
            return 0
        if there:
            if self.on_device == 0:
                self.on_device = cx_word[DEVICE](kit, self.m, True, words, held)
            return self.on_device
        if self.at_host == 0:
            self.at_host = cx_word[DEVICE](kit, self.m, False, words, held)
        return self.at_host


def cx_said[DEVICE: Bool](mut kit: LinKit, model: CxModel, mut x: CxLaid, target: Int, codes: List[Int32], mut weights: CxLaid,
                          mut asked: CxLaid, shares: Bool, mut words: LentCall, mut held: List[Planar]) raises -> Int:
    """A copy of the model fitted on x (m, p), the target (m, 1) or the codes 0 and 1, and the weights, asked of `asked`'s rows: its
    predictions (rows, 1), or the probabilities of the 1."""
    var there = model.reads_there(shares)
    var xw = x.word[DEVICE](kit, there, words, held)
    var qw = asked.word[DEVICE](kit, there, words, held)
    var ww = weights.word[DEVICE](kit, there, words, held)
    var yw = Int(codes.unsafe_ptr()) if shares else cx_word[DEVICE](kit, target, there, words, held)
    var fitted = NestedHeld(nested_start_fit(model.held.fitted, xw, yw, ww, kit.r(x.m), kit.c(x.m), 2 if shares else 0))
    _ = len(codes)  # read through its address by the fit above
    var made = cx_asked[DEVICE](kit, fitted.fitted, model.mask, qw, kit.r(asked.m), kit.c(asked.m), 2 if shares else 1, shares, words, held)
    _ = fitted.fitted
    return mx_cols(kit, KitPair(made, -1), 1, 2).re if shares else made


# ---------------------------------------------------------------- the linear model of every fold


struct _Lines(Movable):
    """Z = U R of all rows, each scaled by the root of its weight (`root`, -1: none), and what Z leaves of the targets there, (n, w).
    `back`: R^-1. u -1: Z has not the rank, or the rows, for it."""
    var u: Int
    var rest: Int
    var root: Int
    var back: Int

    def __init__(out self):
        self.u = -1
        self.rest = -1
        self.root = -1
        self.back = -1


def _lines[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, rows: DmlRows, targets: Int, mut held: List[Planar]) raises -> _Lines:
    var made = _Lines()
    var n = kit.r(targets)
    var z = cx_ones(kit, n, 1)
    if rows.features >= 0:
        z = kit.hstack2(z, rows.features)
    if n <= kit.c(z):
        return made^
    var sides = targets
    if rows.weights >= 0:
        made.root = kit.ew(OP_SQRT, rows.weights)
        z = kit.ew(OP_MUL, z, made.root)
        sides = kit.ew(OP_MUL, sides, made.root)
    var rank = 0
    var basis = cx_factor[DEVICE](a, kit, z, rank, held)
    if rank == kit.c(z):
        made.u = basis.u
        made.back = basis.back
        made.rest = cx_outside(kit, sides, basis.u)
    return made^


def _lines_cut[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, lines: _Lines, tests: List[List[Int]], mut held: List[Planar]) raises -> Int:
    """The targets less what the least squares of the other folds' rows says of them, in the rows' own order, `tests` each fold's rows; -1
    where a fold holds a direction of Z almost alone (module note)."""
    var w = kit.c(lines.u)
    var one = kit.eye(w, w)
    var order = List[KitPair](capacity=len(tests))
    var parts = List[KitPair](capacity=len(tests))
    for f in range(len(tests)):  # driver-loop: over the folds (each step's launches run over all of the fold's rows)
        var place = cx_index(kit, tests[f])
        var u = kit.take_rows(lines.u, place)
        var e = kit.take_rows(lines.rest, place)
        var left = kit.ew(OP_SUB, one, kit.mm(u, u, ta=True))
        if cx_least_value[DEVICE](a, kit, left, held) < _LEAST:
            return -1
        var singular = False
        var more = kit.gesv(left, kit.mm(u, e, ta=True), singular)
        if singular:
            return -1
        parts.append(KitPair(kit.ew(OP_ADD, e, kit.mm(u, more)), -1))
        order.append(KitPair(kit.reshape(place, len(tests[f]), 1), -1))
    var back = kit.order(dm_joined(kit, order^, False).re)
    var made = kit.take_rows(dm_joined(kit, parts^, False).re, back)
    return made if lines.root < 0 else kit.ew(OP_DIV, made, lines.root)


# ---------------------------------------------------------------- given models


struct _Targets(Movable):
    """The targets that models are fitted for: each one's column (n, 1), and whether the treatment's model says it."""
    var columns: List[Int]
    var treatment: List[Bool]

    def __init__(out self):
        self.columns = List[Int]()
        self.treatment = List[Bool]()

    def add(mut self, column: Int, treatment: Bool):
        self.columns.append(column)
        self.treatment.append(treatment)


def _codes(arms: List[Float64], rows: List[Int]) -> List[Int32]:
    var codes = List[Int32](capacity=len(rows))
    for i in range(len(rows)):  # small-loop(the fold's arms, which the host has)
        codes.append(Int32(arms[rows[i]]))
    return codes^


def _one_after_another[DEVICE: Bool](mut kit: LinKit, rows: DmlRows, features: Int, targets: _Targets, outcome: CxModel, treatment: CxModel,
                                     binary: Bool, arms: List[Float64], tests: List[List[Int]], trains: List[List[Int]], mut words: LentCall,
                                     mut held: List[Planar]) raises -> Int:
    """What the models say of every target, (n, the targets), of one iteration's folds: each fit over the whole device or all cores."""
    var order = List[KitPair](capacity=len(tests))
    var said = List[KitPair](capacity=len(tests))
    var alone = 0  # the first fold whose fits run one after another
    comptime if DEVICE:
        if len(tests) * len(targets.columns) > 1 and _in_sets(targets, outcome, treatment):
            var per = max(NESTED_SET_MOST // len(targets.columns), 1)
            while alone < len(tests) and len(targets.columns) <= NESTED_SET_MOST:  # driver-loop: over the sets of whole folds
                var last = min(alone + per, len(tests))
                _in_set[DEVICE](kit, rows, features, targets, outcome, treatment, binary, arms, tests, trains, alone, last, words,
                                held, order, said)
                alone = last
    for f in range(alone, len(tests)):  # driver-loop: over the folds (module note WHICH RUN AT ONCE)
        var inside = cx_index(kit, trains[f])
        var place = cx_index(kit, tests[f])
        # (the fold's rows are every target's: laid for the models once a fold, not once a fit)
        var x = CxLaid(kit.take_rows(features, inside))
        var asked = CxLaid(kit.take_rows(features, place))
        var weights = CxLaid(kit.take_rows(rows.weights, inside) if rows.weights >= 0 else -1)
        var columns = -1
        for j in range(len(targets.columns)):  # driver-loop: over the targets, a model each
            var own: Int
            if targets.treatment[j] and binary:
                own = cx_said[DEVICE](kit, treatment, x, -1, _codes(arms, trains[f]), weights, asked, True, words, held)
            else:
                own = cx_said[DEVICE](kit, treatment if targets.treatment[j] else outcome, x, kit.take_rows(targets.columns[j], inside),
                                      List[Int32](), weights, asked, False, words, held)
            columns = own if columns < 0 else kit.hstack2(columns, own)
        said.append(KitPair(columns, -1))
        order.append(KitPair(kit.reshape(place, len(tests[f]), 1), -1))
    # fold after fold, put back in the rows' own order
    var back = kit.order(dm_joined(kit, order^, False).re)
    return kit.take_rows(dm_joined(kit, said^, False).re, back)


def _in_sets(targets: _Targets, outcome: CxModel, treatment: CxModel) raises -> Bool:
    """Whether a target's model fits several folds in one operation (module note WHICH RUN AT ONCE). Once a fit."""
    for j in range(len(targets.columns)):  # small-loop(the targets)
        if nested_start_together(treatment.held.fitted if targets.treatment[j] else outcome.held.fitted):
            return True
    return False


def _set_add[DEVICE: Bool](mut kit: LinKit, model: CxModel, mut x: CxLaid, target: Int, codes: Int, mut weights: CxLaid,
                           mut words: LentCall, mut held: List[Planar], mut fits: NestedFitSet) raises:
    """`cx_said`'s statements before its fit, and the fit put into the set: of the target (m, 1), or (target -1) of the codes 0 and 1 at
    the host address `codes`."""
    var shares = target < 0
    var there = model.reads_there(shares)
    var xw = x.word[DEVICE](kit, there, words, held)
    var ww = weights.word[DEVICE](kit, there, words, held)
    var yw = codes if shares else cx_word[DEVICE](kit, target, there, words, held)
    fits.add(model.held.fitted, xw, yw, ww, kit.r(x.m), kit.c(x.m), 2 if shares else 0)


def _set_said[DEVICE: Bool](mut kit: LinKit, model: CxModel, fitted: Int, mut asked: CxLaid, shares: Bool, mut words: LentCall,
                            mut held: List[Planar]) raises -> Int:
    """`cx_said`'s statements behind its fit: what the fitted copy says of `asked`'s rows, (rows, 1)."""
    var qw = asked.word[DEVICE](kit, model.reads_there(shares), words, held)
    var made = cx_asked[DEVICE](kit, fitted, model.mask, qw, kit.r(asked.m), kit.c(asked.m), 2 if shares else 1, shares, words, held)
    return mx_cols(kit, KitPair(made, -1), 1, 2).re if shares else made


def _in_set[DEVICE: Bool](mut kit: LinKit, rows: DmlRows, features: Int, targets: _Targets, outcome: CxModel, treatment: CxModel,
                          binary: Bool, arms: List[Float64], tests: List[List[Int]], trains: List[List[Int]], first: Int, last: Int,
                          mut words: LentCall, mut held: List[Planar], mut order: List[KitPair], mut said: List[KitPair]) raises:
    """`_one_after_another`'s folds first .. last - 1, every model of them fitted in ONE set (core/nested_start.mojo THE FITS OF A
    SET), then asked: each fit's words and each answer are the ones of that way, and so is the refusal, the first in its order. Every
    fold's rows are laid before the first fit; that way holds them as long, for the kit keeps what it made to its end."""
    var c = len(targets.columns)
    var fits = NestedFitSet()
    var codes = List[List[Int32]]()  # the arms of the folds' rows, which the fits read
    var askeds = List[CxLaid]()
    var places = List[Int]()
    for f in range(first, last):  # driver-loop: over the folds (their rows, and a fit a target)
        var inside = cx_index(kit, trains[f])
        places.append(cx_index(kit, tests[f]))
        var x = CxLaid(kit.take_rows(features, inside))
        askeds.append(CxLaid(kit.take_rows(features, places[len(places) - 1])))
        var weights = CxLaid(kit.take_rows(rows.weights, inside) if rows.weights >= 0 else -1)
        for j in range(c):  # driver-loop: over the targets, a model each
            var shares = targets.treatment[j] and binary
            var target = -1
            var arms_at = 0
            if shares:
                codes.append(_codes(arms, trains[f]))
                arms_at = Int(codes[len(codes) - 1].unsafe_ptr())
            else:
                target = kit.take_rows(targets.columns[j], inside)
            _set_add[DEVICE](kit, treatment if targets.treatment[j] else outcome, x, target, arms_at, weights, words, held, fits)
    nested_start_fit_set(fits)
    var fitted = List[NestedHeld]()
    for i in range(len(fits.fitted)):  # small-loop(the set's fits: each copy is let go with this list)
        fitted.append(NestedHeld(fits.fitted[i]))
    for i in range(len(fits.errors)):  # small-loop(the set's fits: the first refusal in their order)
        if fits.errors[i].byte_length() > 0:
            raise Error(fits.errors[i])
    for f in range(first, last):  # driver-loop: over the folds (their answers)
        var columns = -1
        for j in range(c):  # driver-loop: over the targets
            var own = _set_said[DEVICE](kit, treatment if targets.treatment[j] else outcome, fitted[(f - first) * c + j].fitted,
                                        askeds[f - first], targets.treatment[j] and binary, words, held)
            columns = own if columns < 0 else kit.hstack2(columns, own)
        said.append(KitPair(columns, -1))
        order.append(KitPair(kit.reshape(places[f - first], len(tests[f]), 1), -1))
    _ = len(codes)  # read through their addresses by the fits above
    _ = len(fitted)


def _may_together(targets: _Targets, outcome: CxModel, treatment: CxModel, units: Int) raises -> Bool:
    """Whether `units` fits run at once over the host's cores (module note WHICH RUN AT ONCE). Once a fit."""
    if 2 * units < host_predict_workers():  # fewer would leave most cores idle: each fit is given them all in its turn
        return False
    for j in range(len(targets.columns)):  # small-loop(the targets)
        if not nested_start_apart(treatment.held.fitted if targets.treatment[j] else outcome.held.fitted):
            return False
    return True


def _fold_said(handle: Int, x: Int, p: Int, target: Int, weights: Int, codes: List[Int32], train: List[Int], test: List[Int], shares: Bool,
               table: Int, width: Int, column: Int) raises:
    """One fold's fit of one target on host words, and its answers in their rows of `table` (n, width), column `column`: no other fit
    writes them. x (n, p), target (n,) and weights (n,) (0: none) host addresses."""
    var m = len(train)
    var inside = List[Float32](length=m * p, fill=Float32(0.0))
    gather_rows_f32(f32_at(x), p, train, ptr32(inside))
    var side = List[Float32](length=0 if shares else m, fill=Float32(0.0))
    if not shares:
        gather_rows_f32(f32_at(target), 1, train, ptr32(side))
    var own = List[Float32](length=m if weights != 0 else 0, fill=Float32(0.0))
    if weights != 0:
        gather_rows_f32(f32_at(weights), 1, train, ptr32(own))
    var asked = List[Float32](length=len(test) * p, fill=Float32(0.0))
    gather_rows_f32(f32_at(x), p, test, ptr32(asked))
    var each = 2 if shares else 1
    var answer = List[Float32](length=len(test) * each, fill=Float32(0.0))
    var fitted = NestedHeld(nested_start_fit(handle, Int(inside.unsafe_ptr()), Int(codes.unsafe_ptr()) if shares else Int(side.unsafe_ptr()),
                                             Int(own.unsafe_ptr()) if weights != 0 else 0, m, p, 2 if shares else 0))
    _ = nested_start_answer(fitted.fitted, Int(asked.unsafe_ptr()), len(test), p, each, shares, Int(answer.unsafe_ptr()))
    _ = fitted.fitted
    # read through their addresses by the fit and its answer above
    _ = len(inside)
    _ = len(side)
    _ = len(own)
    _ = len(codes)
    _ = len(asked)
    var dst = f32_at(table)
    for i in range(len(test)):  # native data loop (one fold's rows; the folds run in parallel)
        dst[unsafe_offset=test[i] * width + column] = answer[i * each + each - 1]


def _at_once(mut kit: LinKit, rows: DmlRows, features: Int, targets: _Targets, outcome: CxModel, treatment: CxModel, binary: Bool,
             arms: List[Float64], tests: List[List[List[Int]]], trains: List[List[List[Int]]], mut held: List[Planar]) raises -> Int:
    """`_one_after_another` of every iteration together, over the host's cores: (n, iterations x the targets), the CPU column's."""
    var n = kit.r(features)
    var p = kit.c(features)
    var c = len(targets.columns)
    var width = len(tests) * c
    var x = kit.addr(kit.reshape(features, n, p))
    var weights = kit.addr(kit.reshape(rows.weights, n, 1)) if rows.weights >= 0 else 0
    var sides = List[Int](capacity=c)
    var handles = List[Int](capacity=c)
    var shares = List[Bool](capacity=c)
    for j in range(c):  # small-loop(the targets)
        sides.append(kit.addr(kit.reshape(targets.columns[j], n, 1)))
        handles.append(treatment.held.fitted if targets.treatment[j] else outcome.held.fitted)
        shares.append(targets.treatment[j] and binary)
    var made = Planar(n, width, False)
    var table = made.at(0)
    # a fit is an iteration, a fold of it and a target
    var of_iteration = List[Int]()
    var of_fold = List[Int]()
    var of_target = List[Int]()
    for m in range(len(tests)):  # small-loop(the iterations)
        for f in range(len(tests[m])):  # small-loop(its folds)
            for j in range(c):  # small-loop(the targets)
                of_iteration.append(m)
                of_fold.append(f)
                of_target.append(j)
    var units = len(of_fold)
    var errors = List[String](length=units, fill=String(""))

    def unit(u: Int) {imm of_iteration, imm of_fold, imm of_target, imm handles, imm shares, imm sides, imm x, imm p, imm c, imm weights,
                      imm arms, imm tests, imm trains, imm table, imm width, mut errors}:
        var m = of_iteration[u]
        var f = of_fold[u]
        var j = of_target[u]
        try:
            var codes = _codes(arms, trains[m][f]) if shares[j] else List[Int32]()
            _fold_said(handles[j], x, p, sides[j], weights, codes, trains[m][f], tests[m][f], shares[j], table, width, m * c + j)
        except problem:
            errors[u] = String(problem)

    host_parallelize(unit, units)
    for u in range(units):  # small-loop(one failure word a fit: the first in their order)
        if errors[u].byte_length() > 0:
            raise Error(errors[u])
    held.append(made^)
    return mx_lend(kit, held[len(held) - 1]).re


# ---------------------------------------------------------------- the residuals


struct _Cuts(Movable):
    """Every iteration's folds, those that have rows (groups can leave one empty): each one's own rows, and the others."""
    var tests: List[List[List[Int]]]
    var trains: List[List[List[Int]]]

    def __init__(out self):
        self.tests = List[List[List[Int]]]()
        self.trains = List[List[List[Int]]]()


def _cuts(mut kit: LinKit, rows: DmlRows, ask: DmlAsk, arms: List[Float64]) raises -> _Cuts:
    """The folds of the module note; arms: a binary treatment, a number a row, or zeros."""
    var n = len(arms)
    var k = ask.folds
    if k < 2 or k > n:
        raise cx_refused(ask.who, "cv must be from 2 to the " + String(n) + " rows, got " + String(k))
    if ask.iterations < 1:
        raise cx_refused(ask.who, "mc_iters must be at least 1, got " + String(ask.iterations))
    var names = List[Float64]()
    if rows.groups >= 0:
        var home = dm_words(kit, rows.groups)
        for i in range(n):  # small-loop(a group a row: the folds are the host's)
            names.append(Float64(home[i]))
    var made = _Cuts()
    for m in range(ask.iterations):  # driver-loop: over the iterations
        var seed = iteration_seed(ask.seed, m)
        var folds: List[Int]
        if len(names) > 0:
            folds = crossfit_group_folds(ptr64(arms), ptr64(names), n, k, seed)
        else:
            folds = crossfit_folds(ptr64(arms), n, k, seed)
        var inside = List[List[Int]]()
        var outside = List[List[Int]]()
        for f in range(k):  # driver-loop: over the folds
            var own = rows_matching(folds, ptr64(arms), n, f, True, -1)
            if len(own) == 0:
                continue
            inside.append(own^)
            outside.append(rows_matching(folds, ptr64(arms), n, f, False, -1))
        made.tests.append(inside^)
        made.trains.append(outside^)
    _ = len(names)  # read through its address by the folds above
    return made^


def cx_lines_back[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, rows: DmlRows, g: Int, ask: DmlAsk, mut held: List[Planar]) raises -> Int:
    """The adjoint of the residuals of the default linear models, which are linear in the targets: g (n, w) times the matrix A whose
    product with a target is its residual, transposed. Of one cut A = D^-1 B (I - U U') D, D the roots of the weights and B the folds'
    blocks I + U_f (I - U_f'U_f)^-1 U_f', symmetric as the projection is."""
    var n = kit.r(g)
    var cuts = _cuts(kit, rows, ask, List[Float64](length=n, fill=0.0))
    var lines = _lines[DEVICE](a, kit, rows, g, held)
    var sum = -1
    if lines.u >= 0:
        var blocks = _Lines()
        blocks.u = lines.u
        blocks.rest = g if lines.root < 0 else kit.ew(OP_DIV, g, lines.root)
        for m in range(ask.iterations):  # driver-loop: over the iterations
            var one = _lines_cut[DEVICE](a, kit, blocks, cuts.tests[m], held)
            if one < 0:
                sum = -1
                break
            sum = _averaged(kit, sum, one)
    if sum < 0:
        raise _no_lines(ask.who)
    var made = cx_outside(kit, sum, lines.u)
    if lines.root >= 0:
        made = kit.ew(OP_MUL, made, lines.root)
    return made if ask.iterations == 1 else kit.ew(OP_SCALE, made, scalar=1.0 / Float64(ask.iterations))


def _no_lines(who: String) -> Error:
    return cx_refused(who, "the adjoint needs the linear models of every fold: X and W have columns that depend on one another, or a "
        + "fold holds a direction of them almost alone")


struct CxMoved(Movable):
    """Of a gradient in the residuals of the default linear models those in the targets (n, k), in the models' columns [1, X, W] (n, w), and in the
    weights (n, 1), -1 without weights."""
    var targets: Int
    var columns: Int
    var weights: Int

    def __init__(out self, targets: Int, columns: Int, weights: Int):
        self.targets = targets
        self.columns = columns
        self.weights = weights


def cx_lines_moved[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, rows: DmlRows, targets: Int, g: Int, ask: DmlAsk, mut held: List[Planar]) raises -> CxMoved:
    """The gradients of a number in everything the residuals are made of, given its gradient g (n, k) in those of `targets` (n, k); the folds are held.

    Of fold f, b the least squares of the other rows: A b = Z' O y over them, A = Z' O Z, O the weights, and the fold's residuals are y_f - Z_f b. With
    u = -A^-1 Z_f' g_f and e = y - Z b the others' own residuals, d b = A^-1 (dZ' O e - Z' O dZ b + Z' O dy + Z' dO e) gives

        in Z_f    -g_f b'                     in y_f    g_f
        in Z      O (e u' - (Z u) b')         in y      O Z u          in a weight    the sum over the targets of (Z u) e       (the other rows)

    All of it is made in Z's orthonormal columns: with every row times the root of its weight Z = U R, R b = U'y - s and R u = -t, where
    (1 - U_f'U_f) (s, t) = U_f' (the rows' parts outside U, g_f): one system a fold, the one the residuals solve. Each fold's launches run over all
    rows; 1 or 0 a row says whose they are."""
    var n = kit.r(targets)
    var k = kit.c(targets)
    var cuts = _cuts(kit, rows, ask, List[Float64](length=n, fill=0.0))
    var lines = _lines[DEVICE](a, kit, rows, targets, held)
    if lines.u < 0:
        raise _no_lines(ask.who)
    var w = kit.c(lines.u)
    var sides = targets if lines.root < 0 else kit.ew(OP_MUL, targets, lines.root)
    var given = g if lines.root < 0 else kit.ew(OP_DIV, g, lines.root)
    var whole = kit.mm(lines.u, sides, ta=True)
    var one = kit.eye(w, w)
    var ones = cx_ones(kit, n, 1)
    var in_targets = -1
    var in_columns = -1
    var in_weights = -1
    for m in range(ask.iterations):  # driver-loop: over the iterations
        for f in range(len(cuts.tests[m])):  # driver-loop: over the folds (each step's launches run over all rows)
            var place = cx_index(kit, cuts.tests[m][f])
            var u = kit.take_rows(lines.u, place)
            var left = kit.ew(OP_SUB, one, kit.mm(u, u, ta=True))
            if cx_least_value[DEVICE](a, kit, left, held) < _LEAST:
                raise _no_lines(ask.who)
            var both = kit.hstack2(kit.mm(u, kit.take_rows(lines.rest, place), ta=True), kit.mm(u, kit.take_rows(given, place), ta=True))
            var singular = False
            var solved = kit.gesv(left, both, singular)
            if singular:
                raise _no_lines(ask.who)
            var s = mx_cols(kit, KitPair(solved, -1), 0, k).re
            var t = mx_cols(kit, KitPair(solved, -1), k, 2 * k).re
            var b = kit.ew(OP_SUB, whole, s)
            var inside = _marked(kit, n, cuts.tests[m][f])
            var outside = kit.ew(OP_SUB, ones, inside)
            var e = kit.ew(OP_MUL, kit.ew(OP_ADD, lines.rest, kit.mm(lines.u, s)), outside)
            var turned = kit.ew(OP_MUL, kit.mm(lines.u, t), outside)  # (-Z u)
            var lean = kit.ew(OP_SUB, kit.ew(OP_MUL, given, inside), turned)
            in_targets = _averaged(kit, in_targets, lean)
            var part = kit.ew(OP_ADD, kit.mm(e, t, tb=True), kit.mm(lean, b, tb=True))
            in_columns = _averaged(kit, in_columns, part)
            if lines.root >= 0:
                in_weights = _averaged(kit, in_weights, kit._sum(kit.ew(OP_MUL, turned, e), False))
    var share = 1.0 / Float64(ask.iterations)
    in_columns = kit.ew(OP_SCALE, kit.mm(in_columns, lines.back, tb=True), scalar=-share)
    if lines.root >= 0:
        in_columns = kit.ew(OP_MUL, in_columns, lines.root)
        in_targets = kit.ew(OP_MUL, in_targets, lines.root)
        in_weights = kit.ew(OP_SCALE, kit.ew(OP_DIV, in_weights, rows.weights), scalar=-share)
    return CxMoved(in_targets if ask.iterations == 1 else kit.ew(OP_SCALE, in_targets, scalar=share), in_columns, in_weights)


def _marked(mut kit: LinKit, n: Int, rows: List[Int]) raises -> Int:
    """(n, 1): 1 at `rows`, else 0."""
    var mark = kit.zeros(1, n)
    var p = kit.ptr(mark)
    for i in range(len(rows)):  # small-loop(one mark a row of a fold)
        p[unsafe_offset=rows[i]] = Float32(1.0)
    return kit.reshape(mark, n, 1)


def _averaged(mut kit: LinKit, sum: Int, one: Int) raises -> Int:
    return one if sum < 0 else kit.ew(OP_ADD, sum, one)


def dml_residuals[DEVICE: Bool](a: MxIntPtr, mut kit: LinKit, rows: DmlRows, ask: DmlAsk, mut held: List[Planar]) raises -> DmlResiduals:
    """The residuals of the module note."""
    var who = ask.who
    var n = kit.r(rows.y)
    var d = kit.c(rows.t)
    var k = ask.folds
    var arms = List[Float64](length=n, fill=0.0)
    if ask.binary:
        if d != 1:
            raise cx_refused(who, "a discrete treatment is one column, got " + String(d))
        var home = dm_words(kit, rows.t)
        var treated = 0
        for i in range(n):  # small-loop(the binary treatment, a number a row: the folds of its arms are the host's)
            if home[i] != Float32(0.0) and home[i] != Float32(1.0):
                raise cx_refused(who, "discrete_treatment = True takes a treatment of 0 and 1 (DRLearner takes one of more values)")
            arms[i] = Float64(home[i])
            treated += Int(home[i])
        if treated < k or n - treated < k:
            raise cx_refused(who, "each arm needs a row for each of the " + String(k) + " folds: " + String(treated) + " treated and "
                + String(n - treated) + " control rows")
    var cuts = _cuts(kit, rows, ask, arms)
    # the targets the one factorization answers for: Y, the treatments, or both, which stand side by side
    var line_y = ask.model_y == 0
    var line_t = ask.model_t == 0 and not ask.binary
    var sum_y = -1
    var sum_t = -1
    if line_y or line_t:
        var sides = (kit.hstack2(rows.y, rows.t) if line_t else rows.y) if line_y else rows.t
        var lines = _lines[DEVICE](a, kit, rows, sides, held)
        var sum = -1
        if lines.u >= 0:
            for m in range(ask.iterations):  # driver-loop: over the iterations
                var one = _lines_cut[DEVICE](a, kit, lines, cuts.tests[m], held)
                if one < 0:
                    sum = -1
                    break
                sum = _averaged(kit, sum, one)
        if sum < 0:  # (the models are fitted, each on its own rows: module note)
            line_y = False
            line_t = False
        else:
            if line_y:
                sum_y = mx_cols(kit, KitPair(sum, -1), 0, 1).re
            if line_t:
                var first = 1 if line_y else 0
                sum_t = mx_cols(kit, KitPair(sum, -1), first, first + d).re
    var words = LentCall()
    if not (line_y and line_t):
        var targets = _Targets()
        if not line_y:
            targets.add(rows.y, False)
        if not line_t:
            for j in range(d):  # small-loop(the treatments)
                targets.add(mx_cols(kit, KitPair(rows.t, -1), j, j + 1).re, True)
        var outcome = CxModel(ask.model_y, False)
        var treatment = CxModel(ask.model_t, ask.binary)
        # (models without a feature say a mean: one column that is the same in every row)
        var features = rows.features if rows.features >= 0 else cx_ones(kit, n, 1)
        var c = len(targets.columns)
        var whole = targets.columns[0]
        for j in range(1, c):  # small-loop(the targets)
            whole = kit.hstack2(whole, targets.columns[j])
        var fits = 0
        for m in range(ask.iterations):  # small-loop(the iterations)
            fits += len(cuts.tests[m]) * c
        var together = False
        comptime if not DEVICE:
            together = _may_together(targets, outcome, treatment, fits)
        var every = -1
        if together:
            every = _at_once(kit, rows, features, targets, outcome, treatment, ask.binary, arms, cuts.tests, cuts.trains, held)
        var sum = -1
        for m in range(ask.iterations):  # driver-loop: over the iterations
            var said: Int
            if together:
                said = mx_cols(kit, KitPair(every, -1), m * c, (m + 1) * c).re
            else:
                said = _one_after_another[DEVICE](kit, rows, features, targets, outcome, treatment, ask.binary, arms, cuts.tests[m],
                                                  cuts.trains[m], words, held)
            sum = _averaged(kit, sum, kit.ew(OP_SUB, whole, said))
        if not line_y:
            sum_y = mx_cols(kit, KitPair(sum, -1), 0, 1).re
        if not line_t:
            sum_t = mx_cols(kit, KitPair(sum, -1), c - d, c).re
    _ = len(arms)  # read through its address by the folds above
    if ask.iterations > 1:
        sum_y = kit.ew(OP_SCALE, sum_y, scalar=1.0 / Float64(ask.iterations))
        sum_t = kit.ew(OP_SCALE, sum_t, scalar=1.0 / Float64(ask.iterations))
    words.keep()  # the device words the models read
    return DmlResiduals(sum_y, sum_t)
