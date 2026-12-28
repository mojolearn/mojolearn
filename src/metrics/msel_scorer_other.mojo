# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE SIDE OF A SCORER, AS SCIKIT-LEARN'S SCORER HANDS IT TO THE METRIC (lanes w1001, w1069): the body of
core/seam_scorer.mojo `seam_msel_scorer_value`, which every caller outside the metrics scores a side with. What the metric is
handed is not always what the estimator answered (scikit-learn 1.9.1 utils/_response.py `_get_response_values`,
metrics/_scorer.py `_Scorer._score`): a binary classifier's probabilities are its positive class's column, its decision values
are negated when the positive class is the first, a fold that lacks a class answers for the classes it holds, a make_scorer's
response_method may name another answer than the metric's own. Each of these is a reading of the answer's or of y's words: a
map of the input (core/metric_route.mojo MAP_*), which the metric's own program makes in its first stages. NO ROW IS READ ON
THE HOST; maps of one input compose, so a side that its caller maps already (text labels: model_selection/
msel_scorer_text.mojo) goes through the same code.

  `_binary_view`       the `_BINARY_PROBA` column of a two-class member, or its negated decision values
  `_fold_view_value`   a fold that lacks a class, scored by probabilities or decisions
  `_other_value`       A METRIC OVER ANOTHER ANSWER THAN ITS OWN: roc_auc_score, log_loss, brier_score_loss,
                       average_precision_score, top_k_accuracy_score and the D^2 probability scores over predict or
                       predict_log_proba, a label or clustering metric over probabilities or decision values, on a classifier
                       of one output or on an estimator that is no classifier. y is read as its labels' numbers and the
                       answer as numbers, by the scorer value's own route over plain numbers (metrics/msel_scorer_run.mojo
                       `_float_proba_value`, `_float_label_value`), which makes the metric's checks in its order and words
  `_outputs_value`     a classifier of several outputs: its outputs' labels taken together (accuracy_score, zero_one_loss,
                       hamming_loss), any answer as a column of scores a label (roc_auc_score, average_precision_score, the
                       label-ranking metrics), and a metric over another answer than its own

Rows that do not sum to one are the metric's own warning, numbers that are no clusters its warning too
(metrics/msel_scorer_run.mojo `_cluster_value`).

CARE: once per scored side: tables of the classes and the outputs, never of the rows; a side whose metric reads the answer as
it is pays the tests of `msel_scorer_side_value`. A program more where a check needs what the side holds (`side_marks`,
`side_labels`). No state."""
from std.memory import bitcast
from core.entry_table import EntryRef
from core.hostptr import i32_ptr
from core.member_abi import MEMBER_OP_DECISION, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.metric_route import (
    MAP_CODES, MAP_COLUMNS, MAP_NUMBERS, MAP_PICK, MAP_VALUES, MetricKeptInputs, MetricRoute, metric_pick,
)
from core.msel_scorer_words import (
    MselScorer, SCORER_LABEL_NUMBER, SCORER_LABEL_UNREAD, SCORER_MIXED_WORDS, SCORER_NUMERIC_WORDS, SCORER_POSITIVE_ABSENT,
    SCORER_POSITIVE_KIND, SCORER_POSITIVE_MIXED, _F_ACCURACY, _F_AP, _F_BRIER, _F_CLUSTER, _F_COUNT, _F_D2P, _F_HINGE,
    _F_LOG_LOSS, _F_ROC, _F_TOP_K, msel_scorer_ap, msel_scorer_binary_column, msel_scorer_brier, msel_scorer_float_proba,
    msel_scorer_label_ranks, msel_scorer_labels_from_truth, msel_scorer_log_loss, msel_scorer_pos_words, msel_scorer_positive,
)
from metrics.metric_side_labels import label_table, side_labels, side_read
from metrics.metric_side_run import SIDE_SCAN_SHARE, side_classes, side_flagged, side_marks
from metrics.msel_scorer_run import msel_scorer_value


def msel_scorer_side_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                           response: Int, count: Int, classes: Int, cols: Int, positive: Int,
                           mut notices: List[Float64]) raises -> Float64:
    """The scorer's value on one side (module note), the words of metrics/msel_scorer_run.mojo `msel_scorer_value`, which
    computes it: `truth` class codes, or with `classes` 0 float32 targets (several outputs: codes each output's own);
    `response` as the estimator answered it."""
    if row.counts_at != 0 and row.outs > 1:
        return _outputs_value(route, cluster, label_words, row, truth, response, count, cols, positive, notices)
    if positive == SCORER_POSITIVE_MIXED:
        # MIXED-KIND LABELS (lane mf-msel5b): the metric doors' refusal of a
        # target holding strings and integers, before any pos_label check.
        raise Error(SCORER_MIXED_WORDS)
    if row.held_n > 0 and row.op == MEMBER_OP_PREDICT:
        # a fold estimator holding `held_n` of the classes predicts among its own: their codes among all
        var whole = row
        whole.held_n = 0
        var kept = MetricKeptInputs()
        kept.map(response, MAP_CODES, _held_codes(row))
        kept.beside(route)
        var value = msel_scorer_side_value(route.with_kept(kept), cluster, label_words, whole, truth, response, count, classes,
                                           cols, positive, notices)
        _ = len(kept.slots)  # read by the programs above through the route
        return value
    if row.wrong:
        return _other_value(route, cluster, label_words, row, truth, response, count, classes, cols, positive, notices)
    if row.held_n > 0:
        return _fold_view_value(route, cluster, label_words, row, truth, response, count, classes, cols, positive, notices)
    if classes == 2 and (msel_scorer_ap(row) or msel_scorer_binary_column(row)):
        var pick = _binary_view(label_words, row, classes, cols, positive)
        if len(pick) > 0:
            var kept = MetricKeptInputs()
            kept.map(response, MAP_PICK, pick^)
            kept.beside(route)
            var value = msel_scorer_value(route.with_kept(kept), cluster, label_words, row, truth, response, count, classes,
                                          1, positive, notices)
            _ = len(kept.slots)  # read by the programs above through the route
            return value
    return msel_scorer_value(route, cluster, label_words, row, truth, response, count, classes, cols, positive, notices)


def _binary_view(label_words: List[String], row: MselScorer, classes: Int, cols: Int, positive: Int) raises -> List[Int32]:
    """The `_BINARY_PROBA` column pick of a two-class member's probabilities as the scorer hands it
    (`_get_response_values`: `predict_proba[:, 1]`, or the positive's column for 'average_precision', whose decision values
    are negated when its positive is the first class; lane mf-score5), a MAP_PICK table; none for an answer read as it
    is."""
    if msel_scorer_ap(row) and (positive == SCORER_POSITIVE_ABSENT or positive == SCORER_POSITIVE_KIND):
        # AP-ABSENT (lane mf-msel5): two labels and no label 1. scikit-learn's
        # scorer asks `_get_response_values(..., pos_label=1)`, which refuses a
        # pos_label not among the classifier's classes, printing them as a
        # NumPy array: the labels' reprs, space-separated, in brackets (lane
        # mf-rows8a: the fit's labels only, `_classes_words`).
        raise Error("ValueError: pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                    + " is not a valid label: It should be one of " + _classes_words(label_words, classes))
    if msel_scorer_binary_column(row) and cols == 2:
        if not (msel_scorer_ap(row) or (msel_scorer_brier(row) and row.pos_given)):
            return metric_pick(2, [1])
        # the positive's column (lane mf-tail5b: a given pos_label on brier too)
        if positive < 0 or positive > 1:
            # lane mf-rows8a: a given pos_label that is not one of the
            # binary member's classes (SCORER_POSITIVE_ABSENT): scikit-learn's
            # `_get_response_values` words (sklearn 1.9 utils/_response.py
            # lines 206-210), raised before any metric
            raise Error("ValueError: pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                        + " is not a valid label: It should be one of " + _classes_words(label_words, classes))
        return metric_pick(2, [positive])
    if msel_scorer_ap(row) and cols == 1 and positive == 0:
        return metric_pick(1, [0], True)
    return List[Int32]()


# ---------------------------------------------------------------- the words of the refusals


def _held_codes(row: MselScorer) raises -> List[Int32]:
    """The classes a fold that lacks some holds: their codes among all, ascending."""
    var held = i32_ptr(row.held_at)
    var codes = List[Int32](capacity=row.held_n)
    for j in range(row.held_n):  # small-loop(the fold's held classes)
        codes.append(held[unsafe_offset=j])
    return codes^


def _array_words(label_words: List[String], codes: List[Int32]) -> String:
    """The labels of `codes` as a NumPy array prints them in scikit-learn's
    messages: reprs, space-separated, in brackets."""
    var out = String("[")
    for j in range(len(codes)):  # small-loop(the class codes)
        var c = Int(codes[j])
        out += ("" if j == 0 else " ") + (label_words[c] if c < len(label_words) else String(c))
    return out + "]"


def _present(table: List[Int32]) -> List[Int32]:
    """The classes a `side_classes` table ranks: those the side holds."""
    var codes = List[Int32]()
    for c in range(len(table)):  # small-loop(the class codes)
        if table[c] >= 0:
            codes.append(Int32(c))
    return codes^


def _int_word(word: String) -> Bool:
    """Lane mf-rows8a: a label word that is an integer's repr (digits, an
    optional leading '-')."""
    var bytes = word.as_bytes()
    if len(bytes) == 0:
        return False
    for i in range(len(bytes)):  # small-loop(the word's bytes)
        var c = Int(bytes[i])
        if not ((c >= 48 and c <= 57) or (c == 45 and i == 0 and len(bytes) > 1)):
            return False
    return True


def _classes_words(label_words: List[String], classes: Int) -> String:
    """Lane mf-rows8a: the fit's `classes` labels (codes 0 .. classes-1) as
    `f"{classes}"` prints a classifier's `classes_` array: space-separated
    in brackets; an integer array's entries right-aligned to the widest, as
    NumPy pads them (a string or object array is not padded)."""
    var n = min(classes, len(label_words))
    var ints = n > 0
    var width = 0
    for c in range(n):  # small-loop(the fit's labels)
        ints = ints and _int_word(label_words[c])
        width = max(width, label_words[c].byte_length())
    var out = String("[")
    for c in range(n):  # small-loop(the fit's labels)
        if c > 0:
            out += " "
        if ints:
            for _ in range(width - label_words[c].byte_length()):  # small-loop(the padding)
                out += " "
        out += label_words[c]
    return out + "]"


def _plain_word(word: String) -> String:
    """A label's repr as `str` of a NumPy scalar prints it (`'{0}'.format`):
    a string label without its quotes."""
    var n = word.byte_length()
    if n >= 2 and word.startswith("'") and word.endswith("'"):
        return String(word[byte=1 : n - 1])
    return word


def _shape_words(rows: Int, cols: Int) -> String:
    """A NumPy shape as scikit-learn's messages print it."""
    return "(" + String(rows) + ", " + String(cols) + ")"


# ---------------------------------------------------------------- a fold that lacks a class


def _fold_truth_checks(label_words: List[String], row: MselScorer, table: List[Int32], present: Int, count: Int,
                       classes: Int, view_cols: Int, positive: Int) raises:
    """A FOLD THAT LACKS A CLASS scored by 'average_precision' or
    'neg_brier_score' (lane mf-msel5c): scikit-learn's checks of the side's
    `y_true` (its `classes` ensemble codes; `present` of them on this side,
    ranked by `table`) against the `view_cols` columns the fold estimator
    handed, in their words (scikit-learn 1.9).
    average_precision_score (metrics/_ranking.py): more than two present
    labels need y_score of shape (n_samples, present) (`label_binarize` over
    the present labels); at most two take the binary branch, which refuses a
    pos_label=1 not among two present labels, then `column_or_1d(y_score)`.
    brier_score_loss (metrics/_classification.py): one column is the binary
    branch (its run raises those words); several are
    `_validate_multiclass_probabilistic_prediction` with labels=None, which
    refuses one present label and a present count other than the columns."""
    if msel_scorer_ap(row):
        if present > 2:
            if view_cols != present:
                var shape = (String("(") + String(count) + ",)") if view_cols == 1 else _shape_words(count, view_cols)
                raise Error("ValueError: `y_score` needs to be of shape `(n_samples, n_classes)`, since `y_true` "
                            + "contains multiple classes. Got `y_score.shape=" + shape + "`.")
            return
        if present == 2 and (positive < 0 or positive >= classes or table[positive] < 0):
            raise Error("ValueError: pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                        + " is not a valid label. It should be one of " + _array_words(label_words, _present(table)))
        if view_cols != 1:
            raise Error("ValueError: y should be a 1d array, got an array of shape " + _shape_words(count, view_cols)
                        + " instead.")
        return
    if view_cols == 1:
        return
    if present == 1:
        var only = Int(_present(table)[0])
        raise Error("ValueError: y_true contains only one label ("
                    + _plain_word(label_words[only] if only < len(label_words) else String(only))
                    + "). Please provide the list of all expected class labels explicitly through the labels argument.")
    if present != view_cols:
        raise Error("ValueError: y_true and y_prob contain different number of classes: " + String(present) + " vs "
                    + String(view_cols) + ". Please provide the true labels explicitly through the labels argument. "
                    + "Classes found in y_true: " + _array_words(label_words, _present(table)))


def _fold_view_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                     response: Int, count: Int, classes: Int, cols: Int, positive: Int,
                     mut notices: List[Float64]) raises -> Float64:
    """THE FOLD THAT LACKS A CLASS, scored by probabilities or decisions
    (lane mf-kmeans5): what scikit-learn's scorer hands the metric, from the
    FOLD ESTIMATOR's own `classes_` (the row's `held_n` held classes, ascending
    ensemble codes) and its own `cols` columns, never scattered into
    the ensemble's `classes`. `_get_response_values` (sklearn/utils/
    _response.py): a pos_label outside the fold's classes is refused in its
    words; a fold of at most two classes is a BINARY estimator: its
    predict_proba of one column is refused ("need classifier with two
    classes"), of two columns gives the column of the positive (classes[-1]
    without one), and its 1-D decision is negated when the positive is
    classes[0] (`_process_decision_function`). Then the metric: one whose
    labels come from the side's `y_true` (`msel_scorer_labels_from_truth`:
    roc_auc, log_loss, top_k) reads the side's codes ranked among the labels
    the side holds, with that label count; log_loss with a different count
    raises its words. 'average_precision' and 'neg_brier_score' (lane
    mf-msel5c, `_fold_truth_checks`) first make scikit-learn's checks of
    the side's `y_true` against the columns handed, in its words; then their
    metric reads the ensemble's codes (its runs rank the classes the side
    holds, as `label_binarize(y_true, classes=present)` and
    `LabelBinarizer().fit(y_true)` do). Both views are maps of the metric's
    program."""
    var held = _held_codes(row)
    var held_n = len(held)
    var pos_col = held_n - 1  # pos_label None: classes[-1]
    if positive >= 0 or positive == SCORER_POSITIVE_ABSENT or positive == SCORER_POSITIVE_KIND:
        var at = -1
        for j in range(held_n):  # small-loop(the fold's held classes)
            if Int(held[j]) == positive:
                at = j
        # `_get_response_values` checks pos_label for a BINARY estimator only
        # (`type_of_target(classes) == "binary"`: at most two held classes).
        # lane mf-rows8a: a brier / D^2 brier scorer's given pos_label too
        if (msel_scorer_ap(row) or msel_scorer_positive(row) or (msel_scorer_brier(row) and row.pos_given)) and (
                held_n <= 2):
            if at < 0:
                raise Error("ValueError: pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                            + " is not a valid label: It should be one of " + _array_words(label_words, held))
            pos_col = at
    var kept = MetricKeptInputs()
    var view_cols = cols
    if held_n <= 2:
        if row.op == MEMBER_OP_PREDICT_PROBA:
            if cols < 2:
                raise Error("ValueError: Got predict_proba of shape (" + String(count) + ", " + String(cols)
                            + "), but need classifier with two classes.")
            kept.map(response, MAP_PICK, metric_pick(cols, [pos_col]))  # the positive's probability column
            view_cols = 1
        elif pos_col == 0 and cols == 1:
            kept.map(response, MAP_PICK, metric_pick(1, [0], True))  # the decision of the first class
    var ranked = msel_scorer_labels_from_truth(row)
    var checked = msel_scorer_ap(row) or msel_scorer_brier(row)
    var label_count = classes
    if ranked or checked:
        var present = 0
        var table = side_classes(route, [truth], count, classes, present)
        if checked:
            _fold_truth_checks(label_words, row, table, present, count, classes, view_cols, positive)
        if ranked:
            label_count = present
            var predicted = 2 if view_cols == 1 else view_cols
            if msel_scorer_log_loss(row) and label_count != predicted:
                raise Error("ValueError: y_true and y_pred contain different number of classes " + String(label_count)
                            + ", " + String(predicted) + ". Please provide the true labels explicitly through the "
                            + "labels argument. Classes found in y_true: " + _array_words(label_words, _present(table)))
            kept.map(truth, MAP_CODES, table^)  # (each held class's rank)
    kept.beside(route)
    var plain = row
    plain.held_n = 0
    var value = msel_scorer_value(route.with_kept(kept), cluster, label_words, plain, truth, response, count, label_count,
                                  view_cols, -1 if ranked else positive, notices)
    _ = len(kept.slots)  # read by the programs above through the route
    return value


# ---------------------------------------------------------------- a metric over another answer


struct _LabelNumbers(Movable):
    """The fit labels as the numbers a metric reads: `values` by class code; `numbers` whether every label is one (else
    `values` are the codes, which stand in the labels' order), `kinds` each label's kind."""
    var values: List[Float32]
    var kinds: List[Int]
    var numbers: Bool

    def __init__(out self, row: MselScorer, classes: Int) raises:
        self.values = List[Float32](capacity=classes)
        self.kinds = List[Int](capacity=classes)
        self.numbers = True
        if row.lv_n < classes:
            raise Error("mojolearn: internal error (please report it): a scorer over another response needs one value per fit label")
        var words = i32_ptr(row.lv_at)
        for c in range(classes):  # small-loop(the fit labels)
            self.kinds.append(Int(words[unsafe_offset=2 * c + 1]))
            self.values.append(bitcast[DType.float32](words[unsafe_offset=2 * c]))
            self.numbers = self.numbers and self.kinds[c] == SCORER_LABEL_NUMBER

    def of_y(self, code: Int) -> Float32:
        """y's number for a class code (the code itself where the labels are no numbers)."""
        return self.values[code] if self.numbers else Float32(code)

    def table(self) -> List[Int32]:
        """`of_y` of every class code, as a program reads the codes (MAP_CODES)."""
        var words = List[Int32](capacity=len(self.values))
        for c in range(len(self.values)):  # small-loop(the fit labels)
            words.append(bitcast[DType.int32](self.of_y(c)))
        return words^

    def few_whole(self) -> Bool:
        """Whether the labels are at most two distinct whole numbers (`type_of_target` 'binary')."""
        var first = self.values[0]
        var second = first
        for c in range(len(self.values)):  # small-loop(the labels)
            var v = self.values[c]
            if not (v >= -1.0e9 and v <= 1.0e9) or Float32(Int(v)) != v:
                return False
            if v != first and second == first:
                second = v
            if v != first and v != second:
                return False
        return True


def _label_answer(route: MetricRoute, labels: _LabelNumbers, label_words: List[String], row: MselScorer, response: Int,
                  count: Int) raises -> List[Int32]:
    """The table that reads predicted labels as a metric of scores does, as their numbers, or NumPy's refusal of a text the
    side holds."""
    # (log_loss and the Brier family convert to float, which reads a text that spells a number; the others ask for numbers)
    var converts = row.family == _F_LOG_LOSS or row.family == _F_BRIER or row.family == _F_D2P
    var table = List[Int32](capacity=len(labels.values))
    var bad = List[Bool](capacity=len(labels.values))
    var any_bad = False
    for c in range(len(labels.values)):  # small-loop(the fit labels)
        table.append(bitcast[DType.int32](labels.values[c]))
        bad.append(labels.kinds[c] == SCORER_LABEL_UNREAD or (labels.kinds[c] != SCORER_LABEL_NUMBER and not converts))
        any_bad = any_bad or bad[c]
    if not any_bad:
        return table^
    var marks = List[Int32](length=len(bad), fill=Int32(-1))
    side_marks(route, [response], count, len(bad), marks)
    var held = False
    for c in range(len(bad)):  # small-loop(the fit labels: those the side holds)
        held = held or (bad[c] and marks[c] == 0)
    if held:
        if not converts:
            raise Error(SCORER_NUMERIC_WORDS)
        var read = side_read(route, response, count)
        for i in range(count):  # refusal only: the first row whose label spells no number
            var c = read.i32(i)
            if bad[c]:
                raise Error("ValueError: could not convert string to float: "
                            + (label_words[c] if c < len(label_words) else String(c)))
    return table^


def _kind_words(route: MetricRoute, address: Int, count: Int, width: Int) raises -> String:
    """`type_of_target` of `count` rows of `width` float32 numbers, as the route reads them."""
    var labels = side_labels(route, address, count * width, False, False)
    if not labels.whole:
        return String("continuous") if width == 1 else String("continuous-multioutput")
    if width > 1:
        return String("multilabel-indicator") if labels.count <= 2 else String("multiclass-multioutput")
    return String("binary") if labels.count <= 2 else String("multiclass")


def _mix_error(route: MetricRoute, truth: Int, response: Int, count: Int, width: Int) raises -> Error:
    """scikit-learn's refusal of y and an answer of two types, both read as numbers."""
    return Error("ValueError: Classification metrics can't handle a mix of " + _kind_words(route, truth, count, 1) + " and "
                 + _kind_words(route, response, count, width) + " targets")


def _other_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                 response: Int, count: Int, classes: Int, cols: Int, positive: Int,
                 mut notices: List[Float64]) raises -> Float64:
    """The value of a scorer row whose response is another than its own (`row.wrong`; module note) on one side of one
    output. `truth` class codes (`classes` of them) or, with no classes, float32 targets; `response` as the RUN placed it:
    a classifier's predicted codes, else float32 words of `cols` columns; the row's `held_n` classes of a fold that lacks
    some."""
    if classes > 0 and row.family == _F_HINGE:
        return msel_scorer_value(route, cluster, label_words, row, truth, response, count, classes, cols, positive, notices)
    var width = max(cols, 1)
    var plain = row
    plain.wrong = False
    plain.lv_n = 0
    plain.log = False
    plain.held_n = 0
    var kept = MetricKeptInputs()
    if classes == 0:
        if row.op == MEMBER_OP_PREDICT and row.ids and row.outs <= 1:
            kept.map(response, MAP_NUMBERS, List[Int32]())
            plain.ids = False
        kept.beside(route)
        # (several targets: the metric's own refusal of them)
        var value = _of_numbers(route.with_kept(kept), cluster, label_words, plain, truth, response, count, width, positive,
                                notices)
        _ = len(kept.slots)  # read by the programs above through the route
        return value
    var labels = _LabelNumbers(row, classes)
    var held = _held_codes(row) if row.held_n > 0 else List[Int32]()
    var n = len(held) if len(held) > 0 else classes
    var reads_mark = (msel_scorer_ap(row) or msel_scorer_positive(row)
                      or (msel_scorer_brier(row) and row.pos_given))
    if row.op == MEMBER_OP_PREDICT:
        kept.map(response, MAP_CODES, _label_answer(route, labels, label_words, row, response, count))
    else:
        if n == 1 and row.op == MEMBER_OP_PREDICT_PROBA:
            raise Error("ValueError: Got predict_proba of shape (" + String(count) + ", 1), but need classifier with "
                        + "two classes.")
        if n == 2 and (row.op == MEMBER_OP_PREDICT_PROBA or row.op == MEMBER_OP_DECISION):
            var place = 1  # the positive class's among the fold's two
            if reads_mark:
                place = -1
                for j in range(2):  # small-loop(the fold's two classes)
                    if positive >= 0 and (Int(held[j]) if len(held) > 0 else j) == positive:
                        place = j
                if place < 0:
                    var both = held.copy()
                    if len(both) == 0:
                        both = [Int32(0), Int32(1)]
                    raise Error("ValueError: pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                                + " is not a valid label: It should be one of " + _array_words(label_words, both))
            if width == 2:
                kept.map(response, MAP_PICK, metric_pick(2, [place]))  # the positive class's column
                width = 1
            elif place == 0:
                kept.map(response, MAP_PICK, metric_pick(1, [0], True))  # the negated decision values
    # (a classifier's one column is a vector there: read as decision values are)
    plain.op = MEMBER_OP_DECISION if msel_scorer_float_proba(row) else MEMBER_OP_PREDICT
    if row.sel_n > 0:
        kept.beside(route)
        var chosen = _with_labels(route.with_kept(kept), cluster, label_words, plain, labels, truth, response, count, classes,
                                  width, positive, notices)
        _ = len(kept.slots)  # read by the programs above through the route
        return chosen
    kept.map(truth, MAP_CODES, labels.table())  # y as its labels' numbers
    kept.beside(route)
    var words = label_words.copy()
    var mark = positive
    if reads_mark:
        # pos_label as a number among y's
        plain.param_given = True
        plain.param = Float64(labels.of_y(positive)) if positive >= 0 else 1.0
        if msel_scorer_ap(row) and row.wmode == 1:
            plain.param = 2.0 if plain.param == 1.0 else plain.param  # (given, and not 1)
        plain.param_word = len(words)
        words.append(msel_scorer_pos_words(row, label_words, positive) if positive < 0 or positive >= len(label_words)
                     else label_words[positive].copy())
        mark = SCORER_POSITIVE_KIND if positive == SCORER_POSITIVE_KIND else SCORER_POSITIVE_ABSENT
    elif not labels.numbers and width == 1 and (row.family == _F_BRIER or (row.family == _F_D2P and row.metric != 1)):
        var shown = String("")
        for c in range(classes):  # small-loop(the labels)
            shown += ("" if c == 0 else ", ") + label_words[c]
        raise Error("ValueError: y_true takes value in {" + shown + "} and pos_label is not specified: either make "
                    + "y_true take value in {0, 1} or {-1, 1} or pass pos_label explicitly.")
    var value = _of_numbers(route.with_kept(kept), cluster, words, plain, truth, response, count, width, mark, notices)
    _ = len(kept.slots)  # read by the programs above through the route
    return value


def _of_numbers(route: MetricRoute, cluster: EntryRef, words: List[String], plain: MselScorer, truth: Int, response: Int,
                count: Int, width: Int, mark: Int, mut notices: List[Float64]) raises -> Float64:
    """The metric's row `plain` over y and an answer that the route reads as numbers."""
    if plain.outs <= 1 and plain.family != _F_CLUSTER and not msel_scorer_float_proba(plain) and width > 1:
        raise _mix_error(route, truth, response, count, width)
    return msel_scorer_value(route, cluster, words, plain, truth, response, count, 0, width, mark, notices)


def _with_labels(route: MetricRoute, cluster: EntryRef, words: List[String], plain: MselScorer, labels: _LabelNumbers,
                 truth: Int, response: Int, count: Int, classes: Int, width: Int, positive: Int,
                 mut notices: List[Float64]) raises -> Float64:
    """The same with the metric's own `labels`, which name the fit's class codes: y stays in those codes, and the answer,
    which the route reads as numbers, is coded among them. A label metric's answer that is no label of the fit counts as a
    class of its own."""
    if not msel_scorer_float_proba(plain):
        var called = side_labels(route, response, count * width, False, False)
        var kept = MetricKeptInputs()
        if width > 1 or not called.whole:
            kept.map(truth, MAP_CODES, labels.table())
            kept.beside(route)
            var refused = _mix_error(route.with_kept(kept), truth, response, count, width)
            _ = len(kept.slots)  # read by the programs above through the route
            raise refused^
        var codes = List[Int32](length=len(called.values), fill=Int32(classes))
        for j in range(len(called.values)):  # small-loop(the numbers the answer holds)
            for c in range(classes):  # small-loop(the fit labels: the code of the label each number is)
                if Float64(labels.of_y(c)) == called.values[j]:
                    codes[j] = Int32(c)
        kept.map(response, MAP_VALUES, label_table(called.values, codes))
        kept.beside(route)
        var scored = msel_scorer_value(route.with_kept(kept), cluster, words, plain, truth, response, count, classes + 1, 1,
                                       positive, notices)
        _ = len(kept.slots)  # read by the programs above through the route
        return scored
    if width == 1 and plain.sel_n > 2:
        if plain.family == _F_ROC or plain.family == _F_TOP_K or plain.family == _F_AP:
            raise Error("ValueError: `y_score` needs to be of shape `(n_samples, n_classes)`, since `y_true` contains "
                        + "multiple classes. Got `y_score.shape=(" + String(count) + ",)`.")
        raise Error("ValueError: The number of classes in labels is different from that in y_prob.")
    if (plain.family == _F_LOG_LOSS or plain.family == _F_BRIER or plain.family == _F_D2P) and side_flagged(
            route, response, count * width, SIDE_SCAN_SHARE):
        var read = side_read(route, response, count * width)
        for i in range(count * width):  # refusal only: the first number that is no probability
            var v = Float32(read.f32(i))
            if v > 1.0:
                raise Error("ValueError: y_prob contains values greater than 1: " + String(v))
            if v < 0.0:
                raise Error("ValueError: y_prob contains values lower than 0: " + String(v))
    return msel_scorer_value(route, cluster, words, plain, truth, response, count, classes, width, positive, notices)


# ---------------------------------------------------------------- a classifier of several outputs


def _outputs_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                   response: Int, count: Int, cols: Int, positive: Int, mut notices: List[Float64]) raises -> Float64:
    """The scorer `row` on one side of a classifier of several outputs (lanes w1001, w1033a). `truth` and a predict's
    `response` are codes, rows x outputs; a predict_proba's its outputs' class columns side by side. No metric is computed
    here: outputs whose labels are 0 and 1 are scikit-learn's 'multilabel-indicator' targets, whose programs are the public
    functions' (metrics/mcls_multilabel_run.mojo), reached through the scorer's own value, which refuses any other targets in
    scikit-learn's words."""
    var kept = MetricKeptInputs()
    if row.op == MEMBER_OP_PREDICT and row.mheld_at != 0:
        var table = _held_columns(row)
        if len(table) > 0:
            kept.map(response, MAP_COLUMNS, table^)
    kept.beside(route)
    var on = route.with_kept(kept)
    var plain = row
    plain.wrong = False
    var ranks = row.family == _F_ROC or row.family == _F_AP or msel_scorer_label_ranks(row)
    var together = (row.family == _F_ACCURACY or row.family == _F_COUNT) and row.op == MEMBER_OP_PREDICT and not row.wrong
    var value: Float64
    if ranks or together:
        # (any answer is a column of scores a label: the metric's route reads it, or refuses it)
        value = msel_scorer_value(on, cluster, label_words, plain, truth, response, count, 0, cols, -1, notices)
    elif row.wrong:
        value = _outputs_other_value(on, cluster, label_words, row, truth, response, count, cols, positive, notices)
    else:
        if positive == SCORER_POSITIVE_MIXED:
            raise Error(SCORER_MIXED_WORDS)
        value = msel_scorer_value(on, cluster, label_words, row, truth, response, count, 0, cols, positive, notices)
    _ = len(kept.slots)  # read by the programs above through the route
    return value


def _held_columns(row: MselScorer) -> List[Int32]:
    """The MAP_COLUMNS table that reads each output's codes among the classes the side's fold holds of it as their codes
    among all its classes; none when the fold holds every class of every output."""
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=row.counts_at)
    var folds = MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=row.mheld_at)
    var table: List[Int32] = [Int32(row.outs)]
    var entries = List[Int32]()
    var lacks = False
    for j in range(row.outs):  # small-loop(the outputs)
        table.append(Int32(len(entries)))
        ref held = folds[unsafe_offset=row.fold * row.outs + j]
        lacks = lacks or len(held) > 0
        for c in range(len(held) if len(held) > 0 else counts[unsafe_offset=j]):  # small-loop(the output's classes)
            entries.append(held[c] if len(held) > 0 else Int32(c))
    if not lacks:
        return List[Int32]()
    table.extend(entries^)
    return table^


def _outputs_other_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                         response: Int, count: Int, cols: Int, positive: Int,
                         mut notices: List[Float64]) raises -> Float64:
    """A METRIC OVER ANOTHER ANSWER THAN ITS OWN (`row.wrong`) on one side of a classifier of several outputs that
    `_outputs_value` does not serve otherwise: the numbers scikit-learn hands the metric, to the metric's own route, or the
    metric's refusal of them."""
    var outs = row.outs
    var labels = _LabelNumbers(row, row.lv_n)
    # `type_of_target`: 0 and 1, or any two whole numbers, in every output
    var indicator = labels.numbers and labels.few_whole()
    var plain = row
    plain.wrong = False
    var shape = _shape_words(count, outs)
    if msel_scorer_float_proba(row):
        if row.op != MEMBER_OP_PREDICT_PROBA:
            if row.family == _F_HINGE or row.family == _F_TOP_K:
                raise Error("ValueError: y should be a 1d array, got an array of shape " + shape + " instead.")
            if not labels.numbers:
                raise Error(SCORER_NUMERIC_WORDS)
        # (the logs of the probabilities, read as probabilities are; or the predicted labels, a number a label)
        return msel_scorer_value(route, cluster, label_words, plain, truth, response, count, 0, cols, positive, notices)
    # a label or clustering metric over the probabilities: each output's last column, or the list of them
    if row.family == _F_CLUSTER:
        raise Error("ValueError: labels_true must be 1D: shape is " + shape)
    if not indicator or cols != 2 * outs:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(count) + ", "
                    + String(outs) + "]")
    var last = List[Int](capacity=outs)
    for j in range(outs):  # small-loop(the outputs: the column of each one's larger label)
        last.append(2 * j + 1)
    var picked = MetricKeptInputs()
    picked.map(response, MAP_PICK, metric_pick(cols, last))
    picked.beside(route)
    var called = side_labels(route.with_kept(picked), response, count * outs, False, False)
    if not called.whole:
        raise Error("ValueError: Classification metrics can't handle a mix of multilabel-indicator and "
                    + "continuous-multioutput targets")
    # each output has the same two labels: the code 1 where the number is the larger one
    var codes = List[Int32](capacity=len(called.values))
    for j in range(len(called.values)):  # small-loop(the numbers the answer holds)
        codes.append(Int32(1) if called.values[j] == Float64(labels.values[1]) else Int32(0))
    var kept = MetricKeptInputs()
    kept.map(response, MAP_VALUES, label_table(called.values, codes))
    kept.beside(route.with_kept(picked))
    plain.op = MEMBER_OP_PREDICT
    var value = msel_scorer_value(route.with_kept(kept), cluster, label_words, plain, truth, response, count, 0, outs,
                                  positive, notices)
    _ = len(kept.slots)  # read by the programs above through the route
    _ = len(picked.slots)
    return value
