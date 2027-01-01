# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`scoring` OF RidgeCV AND RidgeClassifierCV (lane w708a; scikit-learn 1.9.1 _ridge.py `_RidgeGCV._score` with cv=None,
GridSearchCV over Ridge / RidgeClassifier with a cv).

The name is resolved once, at admission: core/schema/xlinear.json maps it to the search scorers' code
(core/msel_scorer_words.mojo, an append-only table), a FIT option word; 0 is scoring=None, which never reaches this file.
A score is one call of the metrics' own body (core/seam_scorer.mojo `seam_msel_scorer_value`, what a GridSearchCV fold
runs) on this column's metric program (the route's `third`; the clustering scorers' entry its `second`) or, for r2 / MSE
/ MAE / RMSE of one output unweighted, the public metric's kernel (`fifth`): the same number metrics.* answers.

THE SCORED SIDE (lane w708c, `XlScoredSide`): the rows one score reads. On a GPU column its response stays on the device:
the decision entry, or the kept leave-one-out predictions, write a slot of the resident store, and the metric's kernels
and programs read that slot (metrics/metric_side_run.mojo), the ranking metrics' sorts included. Per score a few words
come home: the metric's own totals, a finite word, and for a scorer of classes the k + 1 group starts that say which
classes are predicted. No scorer of the two estimators downloads a prediction, a class code or a decision value. The
CPU column reads the same words in host memory.

THE LEAVE-ONE-OUT PREDICTIONS (cv=None): the fit makes n x T x A of them (x_linear/ridge.mojo `ridge_predict_cell`, one
launch an alpha on a GPU column, where they stay in a slot: `XlLooPredictions`); per alpha its columns are gathered for
the metric, and the first best score wins. A classifier's prediction is its decision's class: the largest of the T coded
predictions, or with two classes the sign of the one.

TWO CLASSES WITH cv=None (lane w708c). RidgeClassifierCV.fit hands scikit-learn 1.9.1's _RidgeGCV the binarized Y, ONE
column of -1 / 1, whose `_score` takes argmax over that one column, 0 for every row, as the true AND the predicted class:
every alpha has the same score, the first alpha is always chosen, and f1, precision, recall, jaccard and
average_precision fail. The parameter then chooses nothing. Here the leave-one-out decision's sign is the predicted
class and the scorer scores it against y, as it does with a cv and with more classes.

LogisticRegressionCV's `scoring` (lane w999) is the same body over each fold's held-out rows, for every C and elastic-net
ratio, and over the rows of its `score`. It also has scorers of probabilities (neg_log_loss, neg_brier_score,
roc_auc_ovr, ..), whose rows stay on a GPU column as the others' do: of two classes the second's column alone, taken
there from the two the model makes (`XlScoredSide.both`).

A REGRESSION SCORER OF A CLASSIFIER ('r2', 'neg_mean_absolute_error', ..; lane w999): scikit-learn hands its metric the
true and the predicted labels, so the class codes of both sides are read as their labels' numbers (`numbers`, from the
label words of core/member_label_one.mojo): on a GPU column by the metric's own program, which maps the codes there
first (`MetricKeptInputs`' class table, the numbers' float32 bits), on the CPU column by the scorers' host map. The one
exception is RidgeClassifierCV with cv=None, whose reference scores the coded Y: the codes are the numbers.

A SCORE OF LABELS THE FIT DID NOT SEE (`score_numbers`): y and the answer as plain numbers, the form a metric reads of an
estimator that is no classifier (metrics/msel_scorer_run.mojo), whose program lists and codes them. The answer stays where
the other scores' does; y's numbers, made on the host with the labels, go up with the metric, or are written beside y's codes
where those lie in a slot (lane w1177).

COST: per alpha one gather of n x T words, for a scorer of classes one pass for the codes, and one metric run; nothing on
the default path. On a GPU column the true side and the weights are uploaded once a side, not once an alpha. Serial by
nature: one metric runs at a time on the estimator's one device."""
from core.metric_route import MAP_CODES, MetricRoute, MetricKeptInputs
from core.device_route import DeviceRoute, DEVICE_GPU
from core.entry_table import EntryRef
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.abi.abi_core import MEMBER_OP_DECISION, MEMBER_OP_PREDICT_PROBA
# lane w1090f: a true side and weights lent in slots
# lane w1177: `score_numbers` of a true side in a slot
from core.io.io_core import (
    MemberHandoff, member_handoff_input, member_handoff_new, member_handoff_read, member_handoff_route,
    member_handoffs_free, member_x_word, member_word_view,
)
from core.io.io_columns import member_handoff_columns
from core.io.io_fit_output import member_handoff_adopt
from core.io.io_answer import member_handoff_labelled
from core.member_predict_dst import MemberLeft
from core.msel_scorer_words import MselScorer, msel_scorer_ap, msel_scorer_positive_kind, msel_scorer_row, msel_scorer_weighted
from core.member_notice_code_cv_score import MEMBER_NOTICE_CV_SCORE_FAILED
from core.member_notices import member_notice_add
from core.msel_scorer_words import SCORER_POSITIVE_ABSENT, SCORER_POSITIVE_LABEL_ONE, SideLabels, msel_scorer_regression
from core.msel_scorer_words import (  # LogisticRegressionCV's `scoring` (lane w999)
    SCORER_POSITIVE_MARKS, msel_scorer_positive, msel_scorer_roc_problem, msel_scorer_takes_labels,
)
from core.msel_scorer_words import (  # the labels as numbers (lane w999)
    SCORER_LABEL_NUMBER, SCORER_LABEL_UNREAD, SCORER_NUMERIC_WORDS, msel_scorer_cluster, msel_scorer_float_proba,
    msel_scorer_numeric_only, msel_scorer_one_column_proba,
)
from core.member_convert import member_convert
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from std.memory import bitcast
from metrics.mcls_common_run import BRIER_MARK_ONE, BRIER_MARK_ZERO
from core.nan_canon import nan_f64
from core.native_descriptor_abi import NativeDescriptorCall
from core.native_descriptor_fixed_call import native_descriptor_call_fixed
from core.seam_scorer import seam_msel_scorer_value
# (no solver module is imported here: the boosting classes' early stopping scores through this file too,
# gbdt/stage_scorer.mojo, and an edit of a linear solver does not reach their unit)
from x_linear.linear_entry_table_ext import XL_BLOCK_CODES_ADDRESSES, XL_BLOCK_CODES_INTS, XL_OP_BLOCK_CODES

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: `XlScoredSide.blocks` on a GPU column: the response, the true side, then the weights when there are some
comptime _SIDE_RESPONSE = 0
comptime _SIDE_TRUTH = 1
comptime _SIDE_WEIGHTS = 2


struct XlScoredSide(Movable):
    """The rows one score reads (the module's THE SCORED SIDE): `truth`, the host words of `rows` x `truth_cols` float32
    targets (`numbers`) or int32 class codes, `weights` the host words of `rows` float32 weights (0: none), and the
    response, `rows` x `cols` words the caller's entry writes at `response()`. The caller opens it once, scores each
    alpha on it and closes it on every path; the host words outlive it. On a GPU column `truth` and `weights` may each be
    THE FOLD X WORD of a slot that holds exactly those words (negative; lane w1090f: a fit handed y or its weights there),
    which outlives it too."""
    var route: DeviceRoute
    var device: Bool
    var truth: Int
    var truth_cols: Int
    var numbers: Bool
    var weights: Int
    var rows: Int
    var cols: Int
    var blocks: List[MemberHandoff]
    var words: List[Float32]
    #: two classes' probabilities, n x 2 host words, where `open` was asked for them (on a GPU column the last of `blocks`)
    var pairs: List[Float32]
    var paired: Bool
    #: the metric has tested `weights` over this side already: set by the side's first weighted score, and the later ones
    #: walk them no more
    var weights_read: Bool
    #: the classes y's codes hold, listed by the side's first score that asks (`MselScorer.truth_at`)
    var held: SideLabels

    def __init__(out self, route: DeviceRoute, truth: Int, truth_cols: Int, numbers: Bool, weights: Int, rows: Int,
                 cols: Int):
        self.route = route
        self.device = False  # asked by `open`
        self.truth = truth
        self.truth_cols = truth_cols
        self.numbers = numbers
        self.weights = weights
        self.rows = rows
        self.cols = cols
        self.blocks = List[MemberHandoff]()
        self.words = List[Float32]()
        self.pairs = List[Float32]()
        self.paired = False
        self.weights_read = False
        self.held = SideLabels()

    def open(mut self, responds: Bool = True, told: Bool = False, paired: Bool = False) raises:
        """The response's words: host memory, or on a GPU column a slot, with the true side and the weights put beside
        it once. `responds` False: nothing is written at `response()` (the R^2 of a model's own predictions,
        x_linear/door_run.mojo `xl_r2_split_run`), so one word stands for it. `told`: a score of labels the fit did
        not see (`score_numbers`), which reads no true side here. `paired`: room for two classes' probabilities too
        (`both`)."""
        self.device = member_handoff_route(self.route)
        self.paired = paired
        var rows = self.rows if responds else 1
        var cols = self.cols if responds else 1
        if not self.device:
            self.words = List[Float32](length=max(rows * cols, 1), fill=0.0)
            if paired:
                self.pairs = List[Float32](length=max(2 * rows, 1), fill=0.0)
            return
        self.blocks.append(member_handoff_new(self.route, rows, cols))
        if told:
            self.blocks.append(MemberHandoff())  # (its place kept: no slot)
        else:
            self.blocks.append(self._placed(self.truth, self.truth_cols))
        if self.weights != 0:
            self.blocks.append(self._placed(self.weights, 1))
        if paired:
            self.blocks.append(member_handoff_new(self.route, rows, 2))

    def _placed(self, word: Int, cols: Int) raises -> MemberHandoff:
        """The side's rows x `cols` words at `word` in a slot: the slot a negative word names, which stays its owner's
        (`close` leaves it), or one upload of host words."""
        if word < 0:
            return member_handoff_adopt(self.route, member_word_view(word, self.rows, cols))
        return member_handoff_input(self.route, word, self.rows, cols)

    def both(self) -> Int:
        """Where two classes' probabilities (rows x 2) are written: a host address, or a fold X word."""
        if self.device:
            return member_x_word(self.blocks[len(self.blocks) - 1].view())
        return Int(self.pairs.unsafe_ptr())

    def take_second(self) raises:
        """The second class's column of `both` as the response, where the side lies."""
        if self.device:
            var second: List[Int32] = [1]
            member_handoff_columns(self.route, self.blocks[len(self.blocks) - 1].view(), second,
                                   self.blocks[_SIDE_RESPONSE].view(), 0, 1.0)
            return
        member_convert(self.both() + 4, MEMBER_F32, 2, self.response(), MEMBER_F32, self.rows, 1, False)

    def response(self) -> Int:
        """Where the response is written and read: a host address, or a fold X word."""
        if self.device:
            return member_x_word(self.blocks[_SIDE_RESPONSE].view())
        return Int(self.words.unsafe_ptr())

    def truth_word(self) -> Int:
        """Where an x_linear entry reads the true side on this column."""
        return member_x_word(self.blocks[_SIDE_TRUTH].view()) if self.device else self.truth

    def weights_word(self) -> Int:
        """Where an x_linear entry reads the weights on this column (0: none)."""
        if self.weights == 0:
            return 0
        return member_x_word(self.blocks[_SIDE_WEIGHTS].view()) if self.device else self.weights

    def kept(self, mut inputs: MetricKeptInputs, table: List[Int32]) -> Int:
        """Enter the side's slots in `inputs`, the metric run's kept inputs (none on the CPU column); the true side's
        address for the metric: a regressor's targets on the device are named by their slot's word, which their own fit
        tested; class codes by their host words, or by their slot's word where they were lent in one (lane w1090f: the
        metric's programs list the classes they hold there, metrics/metric_side_labels.mojo). `table` (empty: none): the
        word each class code of both sides stands for, which the metric's program puts in its place first; the codes are
        then named by their slot too."""
        if not self.device:
            return self.truth
        var truth = self.truth  # (a lent slot's own word already)
        if self.numbers or len(table) > 0:
            truth = member_x_word(self.blocks[_SIDE_TRUTH].view())
        inputs.add(truth, self.blocks[_SIDE_TRUTH].slot, table.copy())
        inputs.add(self.response(), self.blocks[_SIDE_RESPONSE].slot, table.copy())
        if self.weights != 0:
            inputs.add(self.weights, self.blocks[_SIDE_WEIGHTS].slot, List[Int32]())
        return truth

    def close(mut self) -> String:
        """Free the side's slots; the first failure's words, empty for none. A true side or weights lent in a slot stay
        their owner's."""
        if self.truth < 0 and len(self.blocks) > _SIDE_TRUTH:
            self.blocks[_SIDE_TRUTH].slot = -1
        if self.weights < 0 and len(self.blocks) > _SIDE_WEIGHTS:
            self.blocks[_SIDE_WEIGHTS].slot = -1
        return member_handoffs_free(self.blocks)


struct XlRidgeScorer(Copyable, Movable):
    """A `scoring` resolved for one fit: the table row, this column's metric program, the class count (0: a regressor)
    and the code of the label 1 for the scorers of a positive class."""
    var row: MselScorer
    var program: MetricRoute
    var cluster: EntryRef
    var classes: Int
    var positive: Int
    var refusal: String
    #: the codes a metric's `labels` names (`fold_labels`); empty: the metric's own rule
    var labels: List[Int32]
    #: a regression scorer of a classifier: each class's label as float32 bits and its kind, two words a class
    #: (core/msel_scorer_words.mojo `MselScorer.lv_at`); empty for every other scorer
    var numbers: List[Int32]
    #: a classifier's labels are texts
    var text: Bool

    def __init__(out self, code: Int, route: DeviceRoute, classes: Int, told: List[Float64], estimator: String) raises:
        """`told`: a classifier fit's label words (core/member_label_one.mojo: the label 1's, then the labels as numbers;
        the first alone: a fit on class codes, which are its labels); empty for a regressor's. `refusal`: scikit-learn's
        refusal of every score of this fit, raised by `score`, so that a cv's splits score NaN with a notice, as
        GridSearchCV's; empty for none."""
        if not route.has_third or not route.has_second:
            raise Error("ImportError: mojolearn " + estimator + ": scoring needs the metrics programs, which this "
                        + "route does not carry")
        var gpu = route.device == DEVICE_GPU
        self.row = msel_scorer_row(code)
        self.program = MetricRoute(route.third.call, gpu, True, gpu)
        self.cluster = route.second
        self.classes = classes
        self.positive = -1
        self.refusal = String("")
        self.labels = List[Int32]()
        self.numbers = List[Int32]()
        self.text = len(told) > 2 and Int(told[2]) != SCORER_LABEL_NUMBER
        if msel_scorer_regression(self.row) and classes > 0:
            self._read_numbers(told, estimator)
            return
        if route.has_fifth:
            self.row.kernel = route.fifth
            self.row.kernel_ok = True
        if classes == 0 and not msel_scorer_regression(self.row):
            raise Error("ValueError: mojolearn " + estimator + ": scoring='" + String(self.row.name)
                        + "' does not score this estimator")
        if classes == 0 or msel_scorer_positive_kind(self.row) != SCORER_POSITIVE_LABEL_ONE:
            return
        if self.row.op == MEMBER_OP_DECISION and classes > 2:
            return  # average_precision: one curve a class, which reads no label 1
        if told[0] != told[0]:
            raise Error("ValueError: mojolearn " + estimator + ": scoring='" + String(self.row.name) + "' reads the "
                        + "label 1, whose class code differs between y's outputs; give every output the same labels")
        var label_one = Int(told[0])
        # more than two classes: the metric refuses a side that holds more than two labels ("Target is multiclass but
        # average='binary'") and scores one that holds two, as scikit-learn's
        self.positive = label_one - 1 if label_one > 0 else SCORER_POSITIVE_ABSENT
        if classes == 2 and label_one < 0:
            # utils/_response.py `_get_response_values`, before the metric runs
            self.refusal = "ValueError: pos_label=1 is not a valid label: It should be one of the fit's two classes"

    def _read_numbers(mut self, told: List[Float64], estimator: String) raises:
        """`numbers` from the label words, and the refusal of labels that are none, as the metric converts them."""
        if len(told) == 2:
            raise Error("ValueError: mojolearn " + estimator + ": scoring='" + String(self.row.name) + "' reads the "
                        + "labels as numbers, and they differ between y's outputs; give every output the same labels")
        for c in range(self.classes):  # small-loop(the classes)
            var value = Float32(told[1 + 2 * c]) if len(told) > 1 else Float32(c)
            var kind = Int(told[2 + 2 * c]) if len(told) > 1 else SCORER_LABEL_NUMBER
            self.numbers.append(bitcast[DType.int32](value))
            self.numbers.append(Int32(kind))
            if kind != SCORER_LABEL_NUMBER and msel_scorer_numeric_only(self.row):
                self.refusal = String(SCORER_NUMERIC_WORDS)
            elif kind == SCORER_LABEL_UNREAD and self.refusal.byte_length() == 0:
                self.refusal = "ValueError: could not convert string to float: a label of y is a text that is no number"

    def fold_labels(mut self):
        """LogisticRegressionCV's folds (lane w999; scikit-learn 1.9.1 _logistic.py `_log_reg_scoring_path`): a metric
        with a `labels` parameter is given the fit's classes, since a fold may lack one, and of two classes the second
        is its positive one, whatever its label."""
        var marks = msel_scorer_positive_kind(self.row) == SCORER_POSITIVE_MARKS
        if self.classes == 2 and (marks or msel_scorer_positive(self.row)):
            self.positive = 1
            self.refusal = String("")
            self.row.pos_given = marks
        # (roc_auc of two classes reads one column and no labels)
        if msel_scorer_takes_labels(self.row) and (self.classes > 2 or msel_scorer_roc_problem(self.row) < 0):
            self.labels = List[Int32](capacity=self.classes)
            for c in range(self.classes):  # small-loop(the classes)
                self.labels.append(Int32(c))

    def label_marks(mut self, label_one: Int):
        """The scorer as `get_scorer` gives it, over rows the caller scores: the probability scores of two classes find
        their positive class by the labels 0, -1 and 1 (metrics/mcls_common_run.mojo's marks), told from the label 1's
        code (`label_one` as at the construction)."""
        if msel_scorer_positive_kind(self.row) != SCORER_POSITIVE_MARKS or label_one <= 0:
            return
        self.positive = BRIER_MARK_ONE << (2 * (label_one - 1)) if label_one <= 13 else -1
        if self.classes == 2 and label_one == 2:
            self.positive |= BRIER_MARK_ZERO

    def decision(self) -> Bool:
        """The scorer reads the decision values, not the predicted classes."""
        return self.row.op == MEMBER_OP_DECISION

    def probabilities(self) -> Bool:
        """The scorer reads the class probabilities."""
        return self.row.op == MEMBER_OP_PREDICT_PROBA

    def second_alone(self) -> Bool:
        """The scorer reads the probabilities of two classes, the second's column alone: its side is opened `paired`."""
        return self.classes == 2 and self.probabilities()

    def weighs(self) -> Bool:
        """The scorer's metric takes sample_weight."""
        return msel_scorer_weighted(self.row)

    def sign(self) -> Float32:
        """What the decision values are multiplied by before the metric: -1 for average_precision of two classes whose
        FIRST is the label 1, since the decision is the second class's (scikit-learn 1.9.1 utils/_response.py
        `_get_response_values`: `y_pred *= -1`)."""
        return -1.0 if self.classes == 2 and self.positive == 0 and msel_scorer_ap(self.row) else 1.0

    def score(self, mut side: XlScoredSide, mut notices: List[Float64]) raises -> Float64:
        """scorer(y_true, y_pred) over the side's rows: float32 predictions of a regressor; int32 predicted codes, or a
        float32 decision column, of a classifier. The side's weights are read by the metrics that take them, as
        GridSearchCV passes them."""
        if self.refusal.byte_length() > 0:
            raise Error(self.refusal)
        var row = self.row
        if side.weights != 0 and msel_scorer_weighted(row):
            row.w_at = side.weights
            row.w_n = side.rows
        if len(self.labels) > 0:
            row.sel_at = Int(self.labels.unsafe_ptr())
            row.sel_n = len(self.labels)
        row.w_read = side.weights_read
        if self.classes > 0 and len(self.numbers) == 0:
            row.truth_at = Int(Pointer(to=side.held))  # (y as class codes: which it holds is asked once a side)
        var classes = self.classes
        var table = List[Int32]()
        if len(self.numbers) > 0:
            if side.device:
                # both sides' codes become the labels' numbers in the metric's program: a regressor's sides there
                table = List[Int32](capacity=classes)
                for c in range(classes):  # small-loop(the classes)
                    table.append(self.numbers[2 * c])
                classes = 0
            else:
                row.lv_at = Int(self.numbers.unsafe_ptr())
                row.lv_n = classes
        var no_words = List[String]()
        var inputs = MetricKeptInputs()
        var truth = side.kept(inputs, table)
        var value = seam_msel_scorer_value(self.program.with_kept(inputs), self.cluster, no_words, row, truth,
                                           side.response(), side.rows, classes, side.cols, self.positive, notices)
        _ = len(inputs.slots)  # the run reads them through the route above
        _ = len(side.words)  # and a host response through its address
        _ = side.held.count  # and the classes y holds through `truth_at`
        if side.weights != 0 and msel_scorer_weighted(row):
            side.weights_read = True  # (the score above tested them and refused none)
        _ = len(self.labels)
        _ = len(self.numbers)
        return value

    def score_numbers(self, side: XlScoredSide, told: List[Float64], mut notices: List[Float64]) raises -> Float64:
        """`score` of a side whose y holds labels the fit did not see (the module's third form): `told` the number of each
        row's label, then of each class (core/member_score_labels.mojo). The side is open with `told`."""
        if self.refusal.byte_length() > 0:
            raise Error(self.refusal)
        var rows = side.rows
        # (lane w1177: codes in a slot are among y's own classes, and `told` is the number of each of those, then of each of
        # the fit's: the rows' numbers are written there by one launch over that small table)
        var there = side.truth < 0
        var fitted = len(told) - self.classes
        if fitted < 1 or (not there and fitted != rows):
            raise Error("mojolearn: internal error (please report it): a score of labels the fit did not see needs a number a row and a class")
        var row = self.row
        if side.weights != 0 and msel_scorer_weighted(row):
            row.w_at = side.weights
            row.w_n = rows
        var truth = List[Float32]()
        var numbered = MemberLeft(MemberHandoff())
        var truth_at = 0
        if there:
            var bits = List[Int32](capacity=fitted)
            for c in range(fitted):  # small-loop(y's own classes)
                bits.append(bitcast[DType.int32](Float32(told[c])))
            numbered.slot = member_handoff_labelled(member_handoff_adopt(side.route, member_word_view(side.truth, rows, 1)),
                                                    False, bits, MEMBER_F32)
            truth_at = member_x_word(numbered.slot.view())
        else:
            truth = List[Float32](length=rows, fill=0.0)
            truth_at = Int(truth.unsafe_ptr())
            member_convert(Int(told.unsafe_ptr()), MEMBER_F64, 1, truth_at, MEMBER_F32, rows, 1, False)
        var words: List[String] = [String("1")]
        # the label 1, by its number, for the scorers of a positive class
        row.param_word = 0
        if msel_scorer_positive_kind(row) == SCORER_POSITIVE_LABEL_ONE:
            row.param_given = True
            row.param = 1.0
        var coded = False
        var response = side.response()
        if msel_scorer_cluster(row):
            row.ids = True  # the predicted codes, each a cluster
        elif msel_scorer_float_proba(row):
            if msel_scorer_one_column_proba(row) and side.cols == 1 and self.text:
                raise Error("ValueError: y_true holds text labels and pos_label is not specified: either make y_true take "
                            + "value in {0, 1} or {-1, 1} or pass pos_label explicitly.")
            row.op = MEMBER_OP_DECISION  # (one column is a vector, several a class each)
        else:
            coded = True
        var inputs = MetricKeptInputs()
        if coded:
            # the predicted codes, read as their classes' numbers by the metric's program
            var table = List[Int32](capacity=self.classes)
            for c in range(self.classes):  # small-loop(the classes)
                table.append(bitcast[DType.int32](Float32(told[fitted + c])))
            inputs.map(response, MAP_CODES, table^)
        elif side.device:
            inputs.add(response, side.blocks[_SIDE_RESPONSE].slot, List[Int32]())
        if there:
            inputs.add(truth_at, numbered.slot.slot, List[Int32]())
        if side.device and side.weights != 0:
            inputs.add(side.weights, side.blocks[_SIDE_WEIGHTS].slot, List[Int32]())
        var value = seam_msel_scorer_value(self.program.with_kept(inputs), self.cluster, words, row, truth_at,
                                           response, rows, 0, side.cols, SCORER_POSITIVE_ABSENT, notices)
        _ = len(inputs.slots)  # the run reads them through the route above
        _ = numbered.slot.given()
        _ = len(truth)  # and the numbers through their address, as it does a host response
        _ = len(side.words)
        return value

    def split_score(self, mut side: XlScoredSide, split: Int, alpha: Int, mut notices: List[Float64]) raises -> Float64:
        """`score` of one cv split and alpha: where the metric refuses its input (a negative prediction under
        'neg_mean_poisson_deviance'), NaN and a notice, as GridSearchCV's error_score=nan and its warning. A failure of
        the run itself (a RuntimeError or ImportError, a device's) is raised."""
        try:
            return self.score(side, notices)
        except problem:
            var words = String(problem)
            if words.startswith("RuntimeError") or words.startswith("ImportError"):
                raise Error(words)
            member_notice_add(notices, MEMBER_NOTICE_CV_SCORE_FAILED, Float64(split), Float64(alpha))
            return nan_f64()

    def check_weighted(self, estimator: String) raises:
        """cv=None with sample weights: scikit-learn hands them to the scorer, and one whose metric takes none refuses
        them. (With a cv they are not handed to it.)"""
        if not msel_scorer_weighted(self.row):
            raise Error("TypeError: mojolearn " + estimator + ": scoring='" + String(self.row.name) + "' takes no "
                        + "sample_weight, which cv=None scores with; pass a cv, or fit without sample weights")


def ridge_best_mean(means: List[Float64]) -> Int:
    """GridSearchCV's choice: the first largest mean score, a NaN mean ranked last (every mean NaN: the first)."""
    var best = 0
    for a in range(1, len(means)):  # small-loop(the alpha grid)
        if means[a] > means[best] or (means[best] != means[best] and means[a] == means[a]):
            best = a
    return best


def xl_block_codes_run(entry: NativeDescriptorCall, block: Int, codes: Int, n: Int, k: Int) raises:
    """The int32 class codes of an n x k decision block (XL_OP_BLOCK_CODES, the codes RidgeClassifier's predict gives:
    the first largest column; one column: 1 above 0, else 0). Both are host words, or fold X words on a GPU column."""
    var addresses: Array[Int, XL_BLOCK_CODES_ADDRESSES] = [block, codes]
    var ints: Array[Int, XL_BLOCK_CODES_INTS] = [n, k, 1, 0, 1]
    var floats: Array[Float64, 0] = []
    _ = native_descriptor_call_fixed(entry, XL_OP_BLOCK_CODES, addresses, ints, floats)


struct XlLooPredictions(Movable):
    """The n x T x A leave-one-out predictions of one fit (RIDGE_LOO_PREDICT, (sample, target, alpha) words) where its
    column keeps them: a slot on a GPU column, whose word the fit is handed (`word`), else the fit's own host words
    (`host`). The caller opens it before the fit and closes it on every path."""
    var route: DeviceRoute
    var device: Bool
    var rows: Int
    var targets: Int
    var alphas: Int
    var host: Int
    var blocks: List[MemberHandoff]
    var held: List[Float32]

    def __init__(out self, route: DeviceRoute, rows: Int, targets: Int, alphas: Int):
        self.route = route
        self.device = member_handoff_route(route)
        self.rows = rows
        self.targets = targets
        self.alphas = alphas
        self.host = 0
        self.blocks = List[MemberHandoff]()
        self.held = List[Float32]()

    def open(mut self, codes: Bool) raises:
        """`codes`: a scorer of classes will read them, one alpha's n x T decision block at a time (`codes_into`)."""
        if self.device:
            self.blocks.append(member_handoff_new(self.route, self.rows, self.targets * self.alphas))
            if codes:
                self.blocks.append(member_handoff_new(self.route, self.rows, self.targets))
        elif codes:
            self.held = List[Float32](length=max(self.rows * self.targets, 1), fill=0.0)

    def word(self) -> Int:
        """The fit's `kept` word: the slot on a GPU column, 0 on the CPU column (the fit's own result words)."""
        return member_x_word(self.blocks[0].view()) if self.device else 0

    def values_into(self, a: Int, target: Int, sign: Float32, side: XlScoredSide) raises:
        """Alpha `a`'s predictions times `sign` as the side's response: the n x T rows, or with `target` >= 0 that
        target's n values."""
        if self.device:
            var columns = self._columns(a, target)
            member_handoff_columns(self.route, self.blocks[0].view(), columns, side.blocks[_SIDE_RESPONSE].view(), 0,
                                   Float64(sign))
            return
        ridge_loo_column(self.host, self.rows, self.targets, self.alphas, a, target, sign, side.response())

    def codes_into(self, entry: NativeDescriptorCall, a: Int, side: XlScoredSide) raises:
        """The class codes alpha `a`'s predictions give, as the side's response."""
        if self.device:
            var columns = self._columns(a, -1)
            member_handoff_columns(self.route, self.blocks[0].view(), columns, self.blocks[1].view(), 0, 1.0)
            xl_block_codes_run(entry, member_x_word(self.blocks[1].view()), side.response(), self.rows, self.targets)
            return
        var block = Int(self.held.unsafe_ptr())
        ridge_loo_column(self.host, self.rows, self.targets, self.alphas, a, -1, 1.0, block)
        xl_block_codes_run(entry, block, side.response(), self.rows, self.targets)

    def _columns(self, a: Int, target: Int) -> List[Int32]:
        """Alpha `a`'s columns of the n x (T A) words: every target's, or the one asked for."""
        var columns = List[Int32](capacity=self.targets)
        for t in range(self.targets):  # small-loop(the targets)
            if target < 0 or t == target:
                columns.append(Int32(t * self.alphas + a))
        return columns^

    def read(self, dst: Int) raises:
        """The predictions into the host words at `dst`: store_cv_results' cv_results_, which the caller asked for."""
        member_handoff_read(self.blocks[0], dst)

    def close(mut self) -> String:
        """Free the slots; the first failure's words, empty for none."""
        return member_handoffs_free(self.blocks)


def ridge_loo_column(predictions: Int, n: Int, t_n: Int, a_n: Int, a: Int, target: Int, sign: Float32, dst: Int):
    """Alpha `a`'s predictions times `sign` out of the fit's (sample, target, alpha) host words: n x T row-major, or with
    `target` >= 0 that target's n."""
    var src = _F32P(unsafe_from_address=predictions)
    var out_p = _F32P(unsafe_from_address=dst)
    var width = 1 if target >= 0 else t_n
    var first = max(target, 0)
    var tasks = host_predict_task_count_work(n, n * width)
    var chunk = host_predict_chunk(n, tasks)

    def rows(task: Int) {imm src, imm out_p, imm n, imm t_n, imm a_n, imm a, imm width, imm first, imm sign, imm chunk}:
        for i in range(task * chunk, min(task * chunk + chunk, n)):
            for t in range(width):
                out_p[unsafe_offset=i * width + t] = src[unsafe_offset=(i * t_n + first + t) * a_n + a] * sign

    host_parallelize(rows, tasks)
