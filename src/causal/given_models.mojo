# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LEARNERS OVER MODELS OF ANY CLASS (follow-up w1073b): econml takes any scikit-learn estimator as a nuisance or outcome
model, so IPWEstimator's, DRLearner's and the S-, T- and X-learner's may be a tree, a pipeline, a search or a meta-estimator:
a propensity model is any classifier with predict_proba, an outcome or effect model any regressor.

HOW THEY ARE FITTED. The learner holds an unfitted copy of each model (causal/causal_plans.mojo `CausalNested.given`; where
one is not the linear family's own, all of them, so there is one path) and fits copies of that through the one entry of an
estimator that is fitted inside another member's fit (core/nested_start.mojo, a boosting's `init`): the C fit's own steps, so a
classifier's labels, a search's candidates and a pipeline's steps are what they are outside. THE ANSWERS are the models' own
float32 predictions and probabilities, read in the place of a linear model's decisions: a probability is the classifier's
column itself, never 1 less another one.

THE ORDER OF THE ROWS a model is fitted on is econml's: a fold's training rows and an arm's rows in the order of the fit's, an
X-learner's propensity on the control's rows and then the treatment's (econml/metalearners/_metalearners.py `XLearner.fit`).

WHERE THE ROWS LIE. On a GPU route whose models all read a hand-off slot, X goes up once and each model's rows are gathered on
the device (`GivenRows`); an answer stays there where its model leaves it (causal/device_given.mojo reads it). Else host words.
A fit on slots (causal/fit_there.mojo) of models that all read their targets and weights in one too (`given_fits_there`) gathers
those beside the rows, and no row of the fit's arrays comes home; the arms are numbers of the call, as every fit's.

WHAT IS KEPT. IPWEstimator and DRLearner keep the numbers they keep over linear models. A meta-learner's effect asks its
fitted models (`GivenFit`), so its state holds them, and the X, Y and arms they were fitted on, which a loaded or copied state
fits again: the same estimators on the same words.

THE FITS OF A SET (`models_in_sets`). On a GPU column whose models' kind fits several members in one operation (trees, LogisticRegression,
the GLMs, KernelRidge, KMeans), a T-learner's arms, an X-learner's outcome models and then a treatment's two effect models and propensity
model, and a cross-fitting's folds are fitted in sets (core/nested_start.mojo); each fit's words, and the first refusal in the fits' order,
are the ones of one after another. A set's rows lie on the device together: a cross-fitting's at most SET_ROWS times X's (one model's at
least), which the larger X is the fewer fits a device has the memory for.

MISSING VALUES (allow_missing of an S-, T- or X-learner; `CausalNested.missing`): a NaN in X goes to the models with its row. Each
model's own fit takes it or refuses it in its own words; each answer is asked with the word that the rows may hold one, so that a
tree whose own rows held none still sends it to a side.

COST: a learner over linear models pays one compare a fit and one a call. No module state.

WHICH FITS RUN AT ONCE (`models_together`). On the CPU column a cross-fitting's models, and a bootstrap's replicates, are fitted
over the host's cores where every model may be (ensemble/nested_start_entry.mojo `_apart`: any class but a meta-estimator, one
with an estimator inside or one that draws from a RandomStream) and there are enough fits to keep half of the cores busy; each
core then holds one fit's rows, and each fit runs on one. Fewer fits than that run one after another, each over all the
cores. They run one after another too:
  * on a GPU column, where no set takes them: each fit's launches fill the device, and one device runs one estimator's work at a
    time;
  * for a meta-estimator (a Pipeline, a search, a Stacking): each copy of it is admitted again, its own estimators made and
    freed, under the process lock that the calling thread holds, which a worker thread must never wait for
    (core/process_lock.mojo R1). Its folds and candidates still run over the cores inside its one fit.
The bits do not depend on which."""
from std.memory import bitcast
from core.device_route import DeviceRoute
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_workers
from core.abi.abi_core import MEMBER_CAN_SAMPLE_WEIGHT, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.abi.abi_residency import MEMBER_DEVICE_W_FIT
from core.member_dtypes import MEMBER_F64
from core.io.io_core import (
    MemberHandoff, member_device_dst, member_device_x, member_handoff_input, member_handoff_new, member_handoff_route,
)
from core.io.io_columns import member_handoff_columns, member_handoff_rows, member_identity_columns
from core.member_kept import MemberKept
from core.member_predict_dst import MemberLeft, member_handoff_floats
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.nested_block import NestedBlock, NestedHeld
from core.nested_start import (
    NESTED_SET_MOST, NESTED_SLOT_TARGETS, NESTED_SLOT_WEIGHTS, NestedFitSet, nested_start_answer, nested_start_apart,
    nested_start_drop, nested_start_fit, nested_start_fit_set, nested_start_mask, nested_start_slots, nested_start_together,
)
from core.step_words import StepUInt64s, StepWords
from causal.bodies import dr_given_row, dr_vectors, given_propensity_word, w64, x_given_effect
from causal.causal_plans import CAUSAL_GIVEN_PROPENSITY, CAUSAL_REG_MODEL0, CausalNested, given_at
from causal.common import (
    F64P, f32_at, f64_at, gather_f64, gather_rows_f32, mean_of, ptr32, ptr64, rows_where, tasks_for, to_f32, to_i64,
)
from causal.dr import DrResult, dr_from_table, dr_outcomes, rows_f32
from causal.final_model import predictions_less
from causal.fit_there import DrThere, slot_named, slot_narrow, slot_part, slot_rows, slot_word
from causal.folds import rows_matching
from causal.meta import META_S, META_T, arms_design, impute_answers
from causal.request import (
    DOP_DR_GIVEN, DOP_GIVEN_EFFECT, DOP_X_IMPUTE_GIVEN, GIVEN_TWO, GIVEN_X, GIVEN_X_TURNED, GIVEN_X_TWO, Words, causal_run,
)


struct GivenModel(Copyable, ImplicitlyCopyable, Movable):
    """One model as the learner holds it, unfitted, and what its class answers. One late-entry read, once a fit or call."""
    var handle: Int
    var mask: Int
    var ask: Int  # the operation its answers are: a regressor's PREDICT, a classifier's PREDICT_PROBA
    var missing: Bool  # the rows it answers may hold missing values (`CausalNested.missing`)

    def __init__(out self, handle: Int, classifier: Bool, missing: Bool = False) raises:
        self.handle = handle
        self.missing = missing
        self.mask = nested_start_mask(handle)
        self.ask = MEMBER_OP_PREDICT_PROBA if classifier else MEMBER_OP_PREDICT

    def reads_slots(self) -> Bool:
        return member_device_x(self.mask, MEMBER_OP_FIT) and member_device_x(self.mask, self.ask)

    def fits_there(self, weighted: Bool) raises -> Bool:
        """Whether its fit reads its targets, and `weighted` its sample weights, in slots beside its rows, by the nested fit's own
        answer (core/nested_start.mojo `nested_start_slots`: a search, a stack too). A propensity classifier's targets are the
        arms, numbers of the call, so its rows and weights are asked alone."""
        if not self.reads_slots():
            return False
        if self.ask == MEMBER_OP_PREDICT_PROBA:
            return not weighted or (self.mask & MEMBER_DEVICE_W_FIT) != 0
        var wants = NESTED_SLOT_TARGETS | (NESTED_SLOT_WEIGHTS if weighted else 0)
        return (nested_start_slots(self.handle) & wants) == wants


def _propensity(nested: CausalNested) raises -> GivenModel:
    return GivenModel(nested.given[CAUSAL_GIVEN_PROPENSITY], True, nested.missing)


def _outcome(nested: CausalNested, arm: Int, effect: Bool) raises -> GivenModel:
    """An arm's outcome model, or (`effect`) an X-learner's model of its imputed effects."""
    return GivenModel(nested.given[given_at(nested.reg(arm, effect))], False, nested.missing)


def given_weighted(nested: CausalNested, who: String) raises:
    """Refuse the sample weights of a DRLearner's fit that one of its models does not take. Once a weighted fit."""
    for m in range(len(nested.given)):  # small-loop(the learner's few models)
        if nested.given[m] != 0 and (nested_start_mask(nested.given[m]) & MEMBER_CAN_SAMPLE_WEIGHT) == 0:
            raise Error("TypeError: " + who + ": " + ("model_propensity" if m == CAUSAL_GIVEN_PROPENSITY else "model_regression")
                        + " does not take sample_weight")


def models_together(nested: CausalNested, units: Int) raises -> Bool:
    """Whether `units` independent fits of the learner's models run at once over the host's cores (module note WHICH FITS RUN
    AT ONCE). Once per fit or interval: one compare, then a late-entry read a model."""
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        return False
    if 2 * units < host_predict_workers():  # fewer would leave most cores idle: each fit is given them all in its turn
        return False
    for m in range(len(nested.given)):  # small-loop(the learner's few models)
        if nested.given[m] != 0 and not nested_start_apart(nested.given[m]):
            return False
    return True


struct GivenRows(Movable):
    """A fit's X, outcomes and weights, as each model's own rows of them are taken: X as host rows and, where the models read
    slots, once more on the device; `y` the n float64 outcomes and `weights` the n float64 weights (0: none) at host addresses.
    Of a fit on slots X, `y` (float64) and `weights` (float32) are slots' words, which outlive this value."""
    var x: Int
    var n: Int
    var d: Int
    var route: DeviceRoute
    var there: NestedBlock  # no block: every model's rows are gathered on the host
    var y: Int
    var y32: MemberLeft  # the outcomes of a fit on slots, rounded once to float32 there
    var weights: Int

    def __init__(out self, route: DeviceRoute, x: Int, n: Int, d: Int, slots: Bool, y: Int = 0, weights: Int = 0) raises:
        self.x = x
        self.n = n
        self.d = d
        self.route = route
        self.there = NestedBlock()
        self.y = y
        self.y32 = MemberLeft(MemberHandoff())
        self.weights = weights
        if x < 0:
            self.there = NestedBlock(x, n, d)
        elif slots and member_handoff_route(route):
            self.there = NestedBlock(member_handoff_input(route, x, n, d))
        if y < 0:
            self.y32 = MemberLeft(member_handoff_floats(route, slot_named(route, y, n, 1)))

    def whole(self) -> NestedBlock:
        """Every row, lent: this value outlives it."""
        return NestedBlock(self.there.word if self.there.word != 0 else self.x, self.n, self.d)

    def _gathered(self, word: Int, cols: Int, rows: List[Int]) raises -> NestedBlock:
        """The rows `rows` of the n x cols float32 words of the slot `word` names."""
        return NestedBlock(member_handoff_rows(slot_named(self.route, word, self.n, cols), to_i64(rows)))

    def take(self, rows: List[Int]) raises -> NestedBlock:
        """The rows `rows`, in their order."""
        if self.there.word != 0:
            return self._gathered(self.there.word, self.d, rows)
        var block = NestedBlock(self.route, len(rows), self.d, False)
        gather_rows_f32(f32_at(self.x), self.d, rows, f32_at(block.word))
        return block^

    def targets(self, rows: List[Int]) raises -> NestedBlock:
        """Their outcomes, rounded once to float32."""
        if self.y < 0:
            return self._gathered(slot_word(self.y32), 1, rows)
        return NestedBlock(rows_f32(f64_at(self.y), rows), len(rows), 1)

    def every_target(self) -> NestedBlock:
        """`targets` of every row, a slot's lent: this value outlives it."""
        if self.y < 0:
            return NestedBlock(slot_word(self.y32), self.n, 1)
        var all_rows = List[Float32](length=self.n, fill=0.0)
        to_f32(f64_at(self.y), self.n, ptr32(all_rows))
        return NestedBlock(all_rows^, self.n, 1)

    def weighing(self, rows: List[Int]) raises -> NestedBlock:
        """Their weights as float32, no block of a fit without."""
        if self.weights == 0:
            return NestedBlock()
        if self.weights < 0:
            return self._gathered(self.weights, 1, rows)
        return NestedBlock(rows_f32(f64_at(self.weights), rows), len(rows), 1)


def _fit(model: GivenModel, x: NestedBlock, y: NestedBlock, weights: NestedBlock) raises -> NestedHeld:
    """A copy of a regressor fitted on the block's rows and their float32 targets; `weights` no block: none."""
    return NestedHeld(nested_start_fit(model.handle, x.word, y.word, weights.word, x.rows, x.cols, 0))


def _fit_classes(model: GivenModel, x: NestedBlock, codes: List[Int32], weights: NestedBlock, classes: Int) raises -> NestedHeld:
    """A copy of a classifier fitted on the block's rows and their arms 0 .. classes - 1."""
    var held = NestedHeld(nested_start_fit(model.handle, x.word, Int(codes.unsafe_ptr()), weights.word, x.rows, x.cols, classes))
    _ = len(codes)  # read through its address by the fit above
    return held^


def models_in_sets(nested: CausalNested) raises -> Bool:
    """Whether a model of the learner fits several members in one operation (module note THE FITS OF A SET). Once per fit: a
    late-entry read a model; nothing on the CPU column."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return False
    for m in range(len(nested.given)):  # small-loop(the learner's few models)
        if nested.given[m] != 0 and nested_start_together(nested.given[m]):
            return True
    return False


struct _FitSet(Movable):
    """Fits made ready together (core/nested_start.mojo THE FITS OF A SET) and the rows each reads, which outlive them."""
    var fits: NestedFitSet
    var x: List[NestedBlock]
    var y: List[NestedBlock]
    var weights: List[NestedBlock]
    var codes: List[List[Int32]]

    def __init__(out self):
        self.fits = NestedFitSet()
        self.x = List[NestedBlock]()
        self.y = List[NestedBlock]()
        self.weights = List[NestedBlock]()
        self.codes = List[List[Int32]]()

    def add(mut self, model: GivenModel, var x: NestedBlock, var y: NestedBlock, var weights: NestedBlock):
        """`_fit`'s words."""
        self.fits.add(model.handle, x.word, y.word, weights.word, x.rows, x.cols, 0)
        self.x.append(x^)
        self.y.append(y^)
        self.weights.append(weights^)

    def add_classes(mut self, model: GivenModel, var x: NestedBlock, var codes: List[Int32], var weights: NestedBlock, classes: Int):
        """`_fit_classes`' words."""
        self.fits.add(model.handle, x.word, Int(codes.unsafe_ptr()), weights.word, x.rows, x.cols, classes)
        self.x.append(x^)
        self.codes.append(codes^)  # (its words do not move)
        self.weights.append(weights^)

    def fit(mut self) raises -> List[NestedHeld]:
        """The fitted copies in their order, or the first refusal in it."""
        nested_start_fit_set(self.fits)
        var held = List[NestedHeld]()
        for i in range(len(self.fits.fitted)):  # small-loop(the set's fits: each copy is let go with this list)
            held.append(NestedHeld(self.fits.fitted[i]))
        for i in range(len(self.fits.errors)):  # small-loop(the set's fits)
            if self.fits.errors[i].byte_length() > 0:
                raise Error(self.fits.errors[i])
        return held^


def _lent(block: NestedBlock) -> NestedBlock:
    """The block's rows, lent: it outlives the value."""
    return NestedBlock(block.word, block.rows, block.cols)


def _outcome_fits(nested: CausalNested, source: GivenRows, codes: F64P, arms: Int,
                  mut taken: List[NestedBlock]) raises -> List[NestedHeld]:
    """Every arm's outcome model fitted on the arm's rows, in sets; the rows, each arm's gathered once, into `taken`."""
    var made = List[NestedHeld]()
    for first in range(0, arms, NESTED_SET_MOST):  # driver-loop: over the sets of arms
        var some = _FitSet()
        for a in range(first, min(first + NESTED_SET_MOST, arms)):  # driver-loop: over the arms of the set (their rows gathered)
            var rows = rows_where(codes, source.n, Float64(a))
            taken.append(source.take(rows))
            some.add(_outcome(nested, a, False), _lent(taken[a]), source.targets(rows), NestedBlock())
        var held = some.fit()
        for i in range(len(held)):  # small-loop(the set's fits)
            made.append(NestedHeld(held[i].take()))
        _ = len(some.x)  # read by the fits above
    return made^


def _answer(route: DeviceRoute, model: GivenModel, fitted: Int, x: NestedBlock, cols: Int, mut crossed: Int) raises -> NestedBlock:
    """The fitted copy's answers of the block's rows, `cols` a row, where the model leaves them."""
    var block = _answer_block(route, model, x.rows, cols)
    crossed += nested_start_answer(fitted, x.word, x.rows, x.cols, cols, model.ask == MEMBER_OP_PREDICT_PROBA, block.word,
                                   model.missing)
    return block^


def _answer_block(route: DeviceRoute, model: GivenModel, rows: Int, cols: Int) raises -> NestedBlock:
    """Where the model leaves its answers of `rows` rows, `cols` a row."""
    return NestedBlock(route, rows, cols, member_device_dst(model.mask, model.ask) and member_handoff_route(route))


def _whole_numbers[D: DType](codes: F64P, n: Int) -> List[Scalar[D]]:
    """n arms as whole numbers of type `D`, split over the host's cores."""
    var made = List[Scalar[D]](length=n, fill=Scalar[D](0))
    var into = StepWords[D](made.unsafe_ptr())
    var given = StepWords[DType.float64](codes)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm into, imm given}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            into.store(i, given.load(i).cast[D]())

    host_parallelize(run, units)
    return made^


def _rows_codes(codes: F64P, rows: List[Int]) -> List[Int32]:
    """The arms of the rows `rows` as class codes."""
    var own = List[Float64](length=len(rows), fill=0.0)
    gather_f64(codes, rows, ptr64(own))
    var made = _whole_numbers[DType.int32](ptr64(own), len(rows))
    _ = len(own)
    return made^


# ---------------------------------------------------------------- IPWEstimator


def ipw_given(route: DeviceRoute, nested: CausalNested, x: Int, d: Int, t: F64P, n: Int, mut crossed: Int) raises -> NestedBlock:
    """The propensity classifier fitted on every row, and its n x 2 probabilities of them. `x`: host rows, or the word of a
    slot, for a classifier that reads one."""
    var model = _propensity(nested)
    var source = GivenRows(route, x, n, d, model.reads_slots())
    var rows = source.whole()
    var held = _fit_classes(model, rows, _whole_numbers[DType.int32](t, n), NestedBlock(), 2)
    var answer = _answer(route, model, held.fitted, rows, 2, crossed)
    _ = held.fitted
    _ = source.n  # its rows were read through `rows`
    return answer^


def given_treated(given: NestedBlock, lo: Float64, hi: Float64, dst: F64P):
    """The host column's clipped propensities from the block's n x 2 host words (causal/device_given.mojo
    `k_given_treated`)."""
    var n = given.rows
    var words = StepWords[DType.float32](f32_at(given.word))
    var into = StepUInt64s(w64(Int(dst)))
    var low = bitcast[DType.uint64](lo)
    var high = bitcast[DType.uint64](hi)
    var units = tasks_for(n, n)
    var chunk = host_predict_chunk(n, units)

    def run(unit: Int) {imm chunk, imm n, imm words, imm into, imm low, imm high}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            into.store(i, given_propensity_word(words, 2 * i + 1, low, high))

    host_parallelize(run, units)


# ---------------------------------------------------------------- DRLearner


struct GivenAnswers(Movable):
    """THE CROSS-FITTING's answers (causal/dr.mojo): `order` each iteration's n rows, fold after fold; `asks` a fold's words
    one after another: its rows, then the word of its rows x arms probabilities and of each arm's predictions (0: an empty
    fold's); `blocks` what those words name."""
    var order: List[Int64]
    var asks: List[Int]
    var blocks: List[NestedBlock]

    def __init__(out self):
        self.order = List[Int64]()
        self.asks = List[Int]()
        self.blocks = List[NestedBlock]()

    def add(mut self, var block: NestedBlock):
        self.asks.append(block.word)
        self.blocks.append(block^)


def _fold_model(which: Int, u: Int, k: Int, source: GivenRows, propensity: GivenModel, outcome: GivenModel, t: F64P,
                n: Int, folds: List[Int], arms: Int, asked: NestedBlock, dst: Int) raises -> Int:
    """Model `which` of fold u (0: the propensity classifier, else 1 + the arm of an outcome regressor) fitted on the rows
    outside the fold, and its answers of the fold's own rows `asked` at the word `dst`; how many steps of them came to host
    memory."""
    var train = rows_matching(folds, t, n, u % k, False, which - 1, u // k * n)
    var rows = source.take(train)
    var given = source.weighing(train)
    var crossed = 0
    if which == 0:
        var share = _fit_classes(propensity, rows, _rows_codes(t, train), given, arms)
        crossed = nested_start_answer(share.fitted, asked.word, asked.rows, asked.cols, arms, True, dst)
        _ = share.fitted
    else:
        var mean = _fit(outcome, rows, source.targets(train), given)
        crossed = nested_start_answer(mean.fitted, asked.word, asked.rows, asked.cols, 1, False, dst)
        _ = mean.fitted
    return crossed


#: the rows a set of a cross-fitting's fits keeps on the device at once, in X's own rows
comptime SET_ROWS = 4


def _folds_in_sets(k: Int, source: GivenRows, propensity: GivenModel, outcome: GivenModel, t: F64P, n: Int, folds: List[Int],
                   arms: Int, held: List[NestedBlock], asks: List[Int]) raises -> Int:
    """`_fold_model` of every fold's models in their order, in sets: each set's models are fitted, then asked."""
    var crossed = 0
    var units = len(held) * (arms + 1)
    var next = 0
    while next < units:  # driver-loop: over the sets of fits
        var some = _FitSet()
        var places = List[Int]()
        var rows = 0
        while next < units and len(places) < NESTED_SET_MOST:  # driver-loop: over the set's fits (their rows gathered)
            var u = next // (arms + 1)
            var which = next % (arms + 1)
            if asks[u * (arms + 2) + 1 + which] == 0:  # (an empty fold)
                next += 1
                continue
            var train = rows_matching(folds, t, n, u % k, False, which - 1, u // k * n)
            if len(places) > 0 and rows + len(train) > SET_ROWS * n:
                break
            rows += len(train)
            if which == 0:
                some.add_classes(propensity, source.take(train), _rows_codes(t, train), source.weighing(train), arms)
            else:
                some.add(outcome, source.take(train), source.targets(train), source.weighing(train))
            places.append(next)
            next += 1
        var fitted = some.fit()
        for i in range(len(places)):  # driver-loop: over the set's fits (their answers)
            var u = places[i] // (arms + 1)
            var which = places[i] % (arms + 1)
            crossed += nested_start_answer(fitted[i].fitted, held[u].word, held[u].rows, held[u].cols, arms if which == 0 else 1,
                                           which == 0, asks[u * (arms + 2) + 1 + which])
        _ = len(fitted)
        _ = len(some.x)  # read by the fits above
    return crossed


def dr_given_fits(route: DeviceRoute, nested: CausalNested, x: Int, d: Int, y: F64P, t: F64P, n: Int, folds: List[Int], k: Int,
                  weights: Int, iterations: Int, arms: Int, mut crossed: Int, y_word: Int = 0) raises -> GivenAnswers:
    """Each fold's propensity classifier and each arm's outcome regressor fitted on the rows outside it, with their `weights`
    (the address of n float64; 0: none), and their answers of the fold's own rows: at once over the host's cores, or one after
    another (module note WHICH FITS RUN AT ONCE). `y_word` below 0: a fit on slots, whose X, outcomes and weights are the words
    `x`, `y_word` and `weights` (`GivenRows`); `y` is not read."""
    var propensity = _propensity(nested)
    var outcome = GivenModel(nested.given[given_at(CAUSAL_REG_MODEL0)], False)
    var source = GivenRows(route, x, n, d, propensity.reads_slots() and outcome.reads_slots(), y_word if y_word < 0 else Int(y),
                           weights)
    var made = GivenAnswers()
    var units = iterations * k * (arms + 1)
    var together = models_together(nested, units)
    var sets = models_in_sets(nested)
    var later = together or sets  # (the models are fitted behind this loop)
    var held = List[NestedBlock]()  # each fold's own rows, where its models are fitted at once or in sets
    for u in range(iterations * k):  # driver-loop: over the folds of each iteration
        var test = rows_matching(folds, t, n, u % k, True, -1, u // k * n)
        made.order.extend(to_i64(test))
        made.asks.append(len(test))
        if len(test) == 0:  # (groups can leave a fold empty)
            for _ in range(arms + 1):  # small-loop(the fold's models)
                made.asks.append(0)
            if later:
                held.append(NestedBlock())
            continue
        var asked = source.take(test)
        for which in range(arms + 1):  # driver-loop: over the fold's models
            made.add(_answer_block(route, propensity if which == 0 else outcome, len(test), arms if which == 0 else 1))
            if not later:
                crossed += _fold_model(which, u, k, source, propensity, outcome, t, n, folds, arms, asked,
                                       made.asks[len(made.asks) - 1])
        if later:
            held.append(asked^)
    if sets:
        crossed += _folds_in_sets(k, source, propensity, outcome, t, n, folds, arms, held, made.asks)
        _ = len(held)  # read through their words above
    if not together:
        return made^
    var errors = List[String](length=units, fill=String(""))
    var steps = List[Int](length=units, fill=0)

    def unit(m: Int) {imm k, imm source, imm propensity, imm outcome, imm t, imm n, imm folds, imm arms,
                      imm held, imm made, mut errors, mut steps}:
        var u = m // (arms + 1)
        var which = m % (arms + 1)
        var dst = made.asks[u * (arms + 2) + 1 + which]
        if dst == 0:  # (an empty fold)
            return
        try:
            steps[m] = _fold_model(which, u, k, source, propensity, outcome, t, n, folds, arms, held[u], dst)
        except problem:
            errors[m] = String(problem)

    host_parallelize(unit, units)
    for m in range(units):  # small-loop(one failure word a model: the first in their order)
        if errors[m].byte_length() > 0:
            raise Error(errors[m])
        crossed += steps[m]
    _ = len(held)
    return made^


def dr_given_post(route: DeviceRoute, y: F64P, t: F64P, n: Int, k: Int, answers: GivenAnswers, min_propensity: Float64,
                  mut r: DrResult, weights: Int, iterations: Int, median: Bool) raises:
    """THE ESTIMATE of causal/dr.mojo from the models' answers, on the call's column. `weights`: n float64 summing to n, or 0."""
    var arms = r.treatments + 1
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var vectors = dr_vectors(arms)
        var table = List[Float64](length=iterations * vectors * n, fill=0.0)
        var at = 0  # among `asks`
        for m in range(iterations):  # driver-loop: over the iterations
            var own = ptr64(table).unsafe_offset(m * vectors * n)
            var first = m * n
            for _ in range(k):  # driver-loop: over the folds (each one's rows split over the host's cores)
                if answers.asks[at] > 0:
                    _fold_into(answers.order, answers.asks, at, first, n, arms, min_propensity, own)
                first += answers.asks[at]
                at += arms + 2
            dr_outcomes(y, t, n, arms, own)
        dr_from_table(t, n, ptr64(table), r, weights, iterations, median)
        _ = len(table)
    else:
        var into: List[Int] = [Int(ptr64(r.e)), Int(ptr64(r.mu0)), Int(ptr64(r.mu1)), Int(ptr64(r.phi))]
        _given_estimate(route, Int(y), t, n, k, answers, min_propensity, into, r, weights, iterations, median)
    _ = len(answers.blocks)  # read through `asks`


def _given_estimate(route: DeviceRoute, y: Int, t: F64P, n: Int, k: Int, answers: GivenAnswers, min_propensity: Float64,
                    into: List[Int], mut r: DrResult, weights: Int, iterations: Int, median: Bool) raises:
    """THE ESTIMATE on the device (causal/device_given.mojo `op_dr_given`): the outcomes `y`, the scaled `weights` and the four
    n-sized answers `into` (e, mu0, mu1, phi) each a host address or a slot's word; the statistics into `r`."""
    var w = Words(DOP_DR_GIVEN)
    w.put(y)
    w.put(Int(t))
    w.put(n)
    w.put(Int(answers.order.unsafe_ptr()))
    w.put(k)
    w.put_word(min_propensity)
    w.put_word(1.0 - min_propensity)
    for a in range(len(into)):  # small-loop(the four answers)
        w.put(into[a])
    w.put(Int(ptr64(r.stats)))
    w.put(weights)
    w.put(iterations)
    w.put(1 if median else 0)
    w.put(r.treatments + 1)
    w.put(Int(ptr64(r.cross)))
    for a in range(len(answers.asks)):  # small-loop(a few words a fold)
        w.put(answers.asks[a])
    causal_run(route, w)


def dr_given_there(route: DeviceRoute, y: MemberLeft, t: F64P, n: Int, k: Int, answers: GivenAnswers, min_propensity: Float64,
                   mut r: DrResult, scaled: MemberLeft, iterations: Int, median: Bool) raises -> DrThere:
    """`dr_given_post` of a fit on slots: the outcomes and the `scaled` weights (no slot: none) read where they lie, the n-sized
    answers left in slots."""
    var made = DrThere(route, r.treatments, n)
    var into: List[Int] = [slot_word(made.e), slot_word(made.mu0), slot_word(made.mu1), slot_word(made.phi)]
    _given_estimate(route, slot_word(y), t, n, k, answers, min_propensity, into, r,
                    slot_word(scaled) if scaled.slot.given() else 0, iterations, median)
    _ = len(answers.blocks)  # read through `asks`
    _ = made.e.slot.given()  # each written through its word above
    return made^


def _fold_into(order: List[Int64], asks: List[Int], at: Int, first: Int, n: Int, arms: Int, min_propensity: Float64, table: F64P):
    """One fold's host answers, whose words begin at `asks[at]`, into THE TABLE at its rows' places, `order[first]` on."""
    var q = asks[at]
    var into = StepUInt64s(w64(Int(table)))
    var low = bitcast[DType.uint64](min_propensity)
    var high = bitcast[DType.uint64](1.0 - min_propensity)
    var shares = StepWords[DType.float32](f32_at(asks[at + 1]))
    var units = tasks_for(q, 4 * q * arms)
    var chunk = host_predict_chunk(q, units)

    def propensities(unit: Int) {imm chunk, imm q, imm order, imm first, imm n, imm arms, imm shares, imm low, imm high, imm into}:
        for r in range(unit * chunk, min((unit + 1) * chunk, q)):  # this task's rows
            dr_given_row(r, Int(order[first + r]), n, arms, shares, low, high, into)

    host_parallelize(propensities, units)
    var whole = StepWords[DType.float64](table)
    for a in range(arms):  # driver-loop: over the arms (each one's rows split over the host's cores)
        var told = StepWords[DType.float32](f32_at(asks[at + 2 + a]))
        var start = (arms + a) * n

        def outcomes(unit: Int) {imm chunk, imm q, imm order, imm first, imm start, imm told, imm whole}:
            for r in range(unit * chunk, min((unit + 1) * chunk, q)):  # this task's rows
                whole.store(start + Int(order[first + r]), Float64(told.load(r)))

        host_parallelize(outcomes, units)


# ---------------------------------------------------------------- the meta-learners


struct GivenFit(Copyable, Movable, Defaultable):
    """The fitted copies a meta-learner's effect asks, each held once by the state: an S-learner's one; a T-learner's one an
    arm; for each treatment of an X-learner its two effect models and its propensity classifier. A copy of this value names
    the same ones. `rows`, `outcomes`, `codes`: what they were fitted on, until the state keeps it as its blocks; of a fit on
    slots the first two are copies in slots, `rows_there` and `outcomes_there`."""
    var models: List[Int]
    var rows: List[Float32]
    var outcomes: List[Float64]
    var codes: List[Float64]
    var rows_there: MemberKept
    var outcomes_there: MemberKept

    def __init__(out self):
        self.rows_there = MemberKept()
        self.outcomes_there = MemberKept()
        self.models = List[Int]()
        self.rows = List[Float32]()
        self.outcomes = List[Float64]()
        self.codes = List[Float64]()

    def own(self) -> Bool:
        return len(self.models) > 0

    def drop(mut self):
        """Each let go. Never raises; one compare for a learner over linear models."""
        for m in range(len(self.models)):  # small-loop(the learner's models)
            nested_start_drop(self.models[m])
        self.models.clear()


def _design_there(route: DeviceRoute, x: NestedBlock, arms_of: List[Int64], arms: Int) raises -> NestedBlock:
    """An S-learner's features (causal/meta.mojo `arms_design`) on the device: X's columns, then the row of the arms' identity
    matrix that `arms_of` names for each row."""
    var ones = List[Float32](length=arms * arms, fill=0.0)
    for a in range(arms):  # small-loop(the arms)
        ones[a * arms + a] = 1.0
    var identity = NestedBlock(member_handoff_input(route, Int(ptr32(ones)), arms, arms))
    _ = len(ones)
    var marks = NestedBlock(member_handoff_rows(identity.slot, arms_of))
    var design = NestedBlock(member_handoff_new(route, x.rows, x.cols + arms))
    member_handoff_columns(route, x.view(), member_identity_columns(x.cols), design.view(), 0, 1.0)
    member_handoff_columns(route, marks.view(), member_identity_columns(arms), design.view(), x.cols, 1.0)
    _ = identity.word  # each freed here, after its last reader
    _ = marks.word
    return design^


def _imputed(route: DeviceRoute, by_mu0: NestedBlock, by_mu1: NestedBlock, c: Int, y: Int, t: F64P, m: Int, dst: Int) raises:
    """The X-learner's imputed effects of the c control rows, mu1 - Y, and then the treated ones, Y - mu0, on the call's column,
    from the answers of each half by the other arm's model. `y`, `dst`: m float64 each, host addresses or slots' words."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        var z = List[Float32](length=c, fill=0.0)  # `impute_answers`' two vectors; the halves it does not read are 0
        z.extend(Span(by_mu0.host))
        z.extend(Span(by_mu1.host))
        z.extend(List[Float32](length=m - c, fill=0.0))
        impute_answers(ptr32(z), f64_at(y), t, m, f64_at(dst))
        _ = len(z)
    else:
        var w = Words(DOP_X_IMPUTE_GIVEN)
        w.put(m)
        w.put(c)
        w.put(y)
        w.put(Int(t))
        w.put(by_mu0.word)
        w.put(by_mu1.word)
        w.put(dst)
        causal_run(route, w)


def _effect_targets(route: DeviceRoute, source: GivenRows, both: List[Int], c: Int, arm: F64P, by_mu0: NestedBlock,
                    by_mu1: NestedBlock) raises -> List[NestedBlock]:
    """`_imputed` of the rows `both`, the c control ones first, as the float32 targets of the two effect models: the control
    rows', then the treated ones', where the outcomes lie."""
    var m = len(both)
    var made = List[NestedBlock]()
    if source.y < 0:
        var own = slot_rows(slot_named(route, source.y, source.n, 1), both)
        var there = MemberLeft(member_handoff_new(route, m, 1, MEMBER_F64))
        _imputed(route, by_mu0, by_mu1, c, slot_word(own), arm, m, slot_word(there))
        _ = own.slot.given()  # read by the request above
        var narrow = slot_narrow(route, there)
        for side in range(2):  # small-loop(the two halves)
            var part = slot_part(route, narrow, 0 if side == 0 else c, c if side == 0 else m - c)
            var half = MemberHandoff()
            swap(half, part.slot)
            made.append(NestedBlock(half^))
        return made^
    var outcomes = List[Float64](length=m, fill=0.0)
    gather_f64(f64_at(source.y), both, ptr64(outcomes))
    var effects = List[Float64](length=m, fill=0.0)
    _imputed(route, by_mu0, by_mu1, c, Int(ptr64(outcomes)), arm, m, Int(ptr64(effects)))
    _ = len(outcomes)
    var of_control = List[Float32](length=c, fill=0.0)
    to_f32(ptr64(effects), c, ptr32(of_control))
    var of_treatment = List[Float32](length=m - c, fill=0.0)
    to_f32(ptr64(effects).unsafe_offset(c), m - c, ptr32(of_treatment))
    _ = len(effects)
    made.append(NestedBlock(of_control^, c, 1))
    made.append(NestedBlock(of_treatment^, m - c, 1))
    return made^


def given_read_slots(nested: CausalNested) raises -> Bool:
    """Whether every model given reads a hand-off slot, at its fit and at its answers."""
    for m in range(len(nested.given)):  # small-loop(the learner's few models)
        if nested.given[m] != 0 and not GivenModel(nested.given[m], m == CAUSAL_GIVEN_PROPENSITY).reads_slots():
            return False
    return True


def given_fits_there(nested: CausalNested, weighted: Bool) raises -> Bool:
    """Whether every model given fits on slots (`GivenModel.fits_there`), so that a fit on slots brings nothing home."""
    for m in range(len(nested.given)):  # small-loop(the learner's few models)
        if nested.given[m] != 0 and not GivenModel(nested.given[m], m == CAUSAL_GIVEN_PROPENSITY).fits_there(weighted):
            return False
    return True


def given_query(route: DeviceRoute, nested: CausalNested, x: Int, n: Int, d: Int) raises -> NestedBlock:
    """The n x d rows at the word `x` (host, or a slot's) where the learner's models read them: put on the device once when
    they all read a slot there, else as they lie. The rows at `x` outlive it."""
    if x >= 0 and member_handoff_route(route) and given_read_slots(nested):
        return NestedBlock(member_handoff_input(route, x, n, d))
    return NestedBlock(x, n, d)


def meta_given_fit(route: DeviceRoute, kind: Int, nested: CausalNested, x: Int, d: Int, y: F64P, codes: F64P, n: Int, arms: Int,
                   mut made: GivenFit, mut crossed: Int, y_word: Int = 0) raises:
    """THE FITS of an S-, T- or X-learner (causal/meta.mojo) on the n x d host rows at `x`, the outcomes `y` and the arms
    `codes`, into `made`, which the caller lets go on a refusal. `y_word` below 0: a fit on slots, whose X and float64 outcomes
    are the words `x` and `y_word`; `y` is not read."""
    var source = GivenRows(route, x, n, d, given_read_slots(nested), y_word if y_word < 0 else Int(y))
    var unweighted = NestedBlock()
    if kind == META_S:
        var design = NestedBlock()
        if source.there.word != 0:
            design = _design_there(route, source.there, _whole_numbers[DType.int64](codes, n), arms)
        else:
            design = NestedBlock(arms_design(f32_at(x), d, codes, n, arms), n, d + arms)
        var one = _fit(_outcome(nested, 0, False), design, source.every_target(), unweighted)
        made.models.append(one.take())
        _ = source.n  # its outcomes were read through `every_target`
        return
    var sets = models_in_sets(nested)
    var taken = List[NestedBlock]()  # each arm's rows, and its outcome model, where they are fitted in sets
    var means = List[NestedHeld]()
    if sets:
        means = _outcome_fits(nested, source, codes, arms, taken)
    if kind == META_T and sets:
        for a in range(arms):  # small-loop(the arms)
            made.models.append(means[a].take())
        return
    if kind == META_T:
        for a in range(arms):  # driver-loop: over the arms' models
            var rows = rows_where(codes, n, Float64(a))
            var mean = _fit(_outcome(nested, a, False), source.take(rows), source.targets(rows), unweighted)
            made.models.append(mean.take())
        return
    var controls = rows_where(codes, n, 0.0)
    var c = len(controls)
    var of_controls = NestedBlock()
    var control = _outcome(nested, 0, False)
    if sets:
        of_controls = _lent(taken[0])
    else:
        of_controls = source.take(controls)
        means.append(_fit(control, of_controls, source.targets(controls), unweighted))  # every treatment's
    for j in range(1, arms):  # driver-loop: over the treatments, one learner each
        var treated = rows_where(codes, n, Float64(j))
        var of_treated = NestedBlock()
        var outcome = _outcome(nested, j, False)
        if sets:
            of_treated = _lent(taken[j])
        else:
            of_treated = source.take(treated)
            means.append(_fit(outcome, of_treated, source.targets(treated), unweighted))
        var both = controls.copy()
        both.extend(Span(treated))
        var m = len(both)
        var arm = List[Float64](length=c, fill=0.0)  # the control's rows, then the treatment's
        arm.extend(List[Float64](length=m - c, fill=1.0))
        var by_mu0 = _answer(route, control, means[0].fitted, of_treated, 1, crossed)
        var by_mu1 = _answer(route, outcome, means[j].fitted, of_controls, 1, crossed)
        var effects = _effect_targets(route, source, both, c, ptr64(arm), by_mu0, by_mu1)
        nested_start_drop(means[j].take())  # (its last reader)
        if sets:
            var some = _FitSet()
            some.add(_outcome(nested, 0, True), _lent(of_controls), _lent(effects[0]), NestedBlock())
            some.add(_outcome(nested, j, True), _lent(of_treated), _lent(effects[1]), NestedBlock())
            some.add_classes(_propensity(nested), source.take(both), _whole_numbers[DType.int32](ptr64(arm), m), NestedBlock(), 2)
            _ = len(arm)
            var held = some.fit()
            for i in range(len(held)):  # small-loop(the treatment's three models)
                made.models.append(held[i].take())
            _ = len(some.x)  # each read by the fits above
            _ = len(effects)
            continue
        var tau0 = _fit(_outcome(nested, 0, True), of_controls, effects[0], unweighted)
        made.models.append(tau0.take())
        var tau1 = _fit(_outcome(nested, j, True), of_treated, effects[1], unweighted)
        made.models.append(tau1.take())
        _ = len(effects)
        var g = _fit_classes(_propensity(nested), source.take(both), _whole_numbers[DType.int32](ptr64(arm), m), unweighted, 2)
        _ = len(arm)
        made.models.append(g.take())
    _ = len(means)
    _ = len(taken)  # read through the blocks lent above


def _given_form(kind: Int, control: Int, treated: Int) -> Int:
    """What the answers of a contrast's models make (causal/request.mojo GIVEN_*)."""
    if kind == META_S or kind == META_T:
        return GIVEN_TWO
    if control > 0 and treated > 0:
        return GIVEN_X_TWO
    return GIVEN_X if control == 0 else GIVEN_X_TURNED


def given_asks(route: DeviceRoute, kind: Int, nested: CausalNested, fit: GivenFit, x: Int, n: Int, d: Int, arms: Int, control: Int,
               treated: Int, mut crossed: Int) raises -> List[NestedBlock]:
    """The answers of the n rows at the word `x` (host, or a slot's) that a contrast reads, in their order: an S- or a
    T-learner's of the treated arm and of the control one; an X-learner's tau0, tau1 and probabilities of the one treatment, or
    of the treated one and then of the one the effect is measured from."""
    var blocks = List[NestedBlock]()
    var rows = given_query(route, nested, x, n, d)  # (its two, three or six models read one upload)
    if kind == META_S:
        var model = _outcome(nested, 0, False)
        var there = rows.word < 0
        for side in range(2):  # driver-loop: over the two arms
            var arm = treated if side == 0 else control
            var design = NestedBlock()
            if there:
                design = _design_there(route, rows, List[Int64](length=n, fill=Int64(arm)), arms)
            else:
                var codes = List[Float64](length=n, fill=Float64(arm))
                design = NestedBlock(arms_design(f32_at(x), d, ptr64(codes), n, arms), n, d + arms)
                _ = len(codes)
            blocks.append(_answer(route, model, fit.models[0], design, 1, crossed))
        return blocks^
    if kind == META_T:
        blocks.append(_answer(route, _outcome(nested, treated, False), fit.models[treated], rows, 1, crossed))
        blocks.append(_answer(route, _outcome(nested, control, False), fit.models[control], rows, 1, crossed))
        return blocks^
    for side in range(2 if control > 0 and treated > 0 else 1):  # driver-loop: over the one or two treatments
        var j = treated if side == 0 and treated > 0 else control
        var at = 3 * (j - 1)
        blocks.append(_answer(route, _outcome(nested, 0, True), fit.models[at], rows, 1, crossed))
        blocks.append(_answer(route, _outcome(nested, j, True), fit.models[at + 1], rows, 1, crossed))
        blocks.append(_answer(route, _propensity(nested), fit.models[at + 2], rows, 2, crossed))
    return blocks^


def given_effects(route: DeviceRoute, kind: Int, nested: CausalNested, fit: GivenFit, x: Int, n: Int, d: Int, arms: Int,
                  control: Int, treated: Int, want_mean: Bool, dst: Int, mut crossed: Int) raises -> Float64:
    """A meta-learner's effect of arm `treated` over arm `control` (not the same) for each of the n rows at the word `x`, n
    float64 at `dst`, on the call's column; answers their mean where it is asked."""
    var blocks = given_asks(route, kind, nested, fit, x, n, d, arms, control, treated, crossed)
    var form = _given_form(kind, control, treated)
    var mean = Float64(0.0)
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        if form == GIVEN_TWO:
            predictions_less(f32_at(blocks[0].word), f32_at(blocks[1].word), n, f64_at(dst))
        else:
            _x_effects(blocks, form, n, f64_at(dst))
        if want_mean:
            mean = mean_of(f64_at(dst), n)
    else:
        var told = List[Float64](length=1, fill=0.0)
        var w = Words(DOP_GIVEN_EFFECT)
        w.put(form)
        w.put(n)
        w.put(1 if want_mean else 0)
        w.put(dst)
        w.put(Int(ptr64(told)))
        w.put(len(blocks))
        for b in range(len(blocks)):  # small-loop(the models' few answers)
            w.put(blocks[b].word)
            w.put(blocks[b].rows * blocks[b].cols)
        causal_run(route, w)
        mean = told[0]
    _ = len(blocks)  # read through their words
    return mean


def _x_effects(blocks: List[NestedBlock], form: Int, n: Int, dst: F64P):
    """An X-learner's effects on the host column (the device's `k_given_x`), from its answers' host words."""
    var words = List[Float32](capacity=4 * n * (2 if form == GIVEN_X_TWO else 1))
    for b in range(len(blocks)):  # small-loop(three or six blocks, one after another as the device's)
        words.extend(Span(blocks[b].host))
    var given = StepWords[DType.float32](ptr32(words))
    var into = StepUInt64s(w64(Int(dst)))
    var turned = form == GIVEN_X_TURNED
    var units = tasks_for(n, 8 * n)
    var chunk = host_predict_chunk(n, units)

    def one(unit: Int) {imm chunk, imm n, imm given, imm into, imm turned}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            into.store(i, x_given_effect[False](given, n, i, turned))

    def both(unit: Int) {imm chunk, imm n, imm given, imm into}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # this task's rows
            into.store(i, x_given_effect[True](given, n, i, False))

    if form == GIVEN_X_TWO:
        host_parallelize(both, units)
    else:
        host_parallelize(one, units)
    _ = len(words)
