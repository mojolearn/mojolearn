# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A METRIC OVER ANOTHER ANSWER THAN ITS OWN (lane w1001): make_scorer(metric, response_method=...) whose response method,
or the first of its tuple the class has, is not the one the metric's scorer row reads: roc_auc_score, log_loss,
brier_score_loss, average_precision_score, top_k_accuracy_score and the D^2 probability scores over predict or
predict_log_proba, a label or clustering metric over probabilities or decision values, each on a classifier of one output and
on an estimator that is no classifier (of several outputs: model_selection/msel_scorer_multilabel.mojo).

scikit-learn 1.9.1 (utils/_response.py `_get_response_values`, metrics/_scorer.py `_Scorer._score`) hands the metric y and
the answer as numbers: a binary classifier's probabilities as its positive class's column, its decision values negated
when the positive class is the first, any other answer as it is; the metric then says what it can read. So y is handed on
here as its labels' numbers and the answer as numbers, to the scorer value's own route over an answer of plain numbers
(metrics/msel_scorer_run.mojo `_float_proba_value`, `_float_label_value`), which makes the metric's checks in its order and
words and runs the classifier row's program. hinge_loss keeps the route it had (`_wrong_response_value`).

A clustering metric over numbers that are not whole warns in scikit-learn's words and goes on, each distinct number a cluster
(core/member_notice_code_cluster_continuous.mojo). Probabilities whose rows do not sum to one are the metric's own refusal
(metrics/metrics_exp_rank_run.mojo `proba_check`, metrics/mcls_classify_run.mojo).

CARE: once per scored side of such a scorer: a few passes over the side's rows on the host, in the buffers of this call;
nothing for any other scorer but the one flag its caller tests. No state."""
from std.memory import bitcast
from core.entry_table import EntryRef
from core.member_abi import (
    MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_OP_DECISION, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA,
)
from core.member_convert import member_convert
from core.member_notices import member_notice_add
from core.member_notice_code_cluster_continuous import MEMBER_NOTICE_CLUSTER_CONTINUOUS
from core.metric_route import MetricRoute
from core.msel_scorer_words import (
    MselScorer, SCORER_LABEL_NUMBER, SCORER_LABEL_UNREAD, SCORER_NUMERIC_WORDS, SCORER_POSITIVE_ABSENT,
    SCORER_POSITIVE_KIND, _F_AP, _F_BRIER, _F_CLUSTER, _F_D2P, _F_HINGE, _F_LOG_LOSS, _F_ROC, _F_TOP_K,
    msel_scorer_ap, msel_scorer_brier, msel_scorer_float_proba, msel_scorer_pos_words, msel_scorer_positive,
)
from core.seam_scorer import seam_msel_scorer_value


def _codes_of(address: Int, count: Int) raises -> List[Int32]:
    """`count` int32 words of a buffer, as a list of this call's own."""
    var out = List[Int32](length=max(count, 1), fill=Int32(0))
    if count > 0:
        member_convert(address, MEMBER_I32, 1, Int(out.unsafe_ptr()), MEMBER_I32, count, 1, False)
    return out^


def _floats_of(address: Int, count: Int) raises -> List[Float32]:
    """`count` float32 words of a buffer, as a list of this call's own."""
    var out = List[Float32](length=max(count, 1), fill=0.0)
    if count > 0:
        member_convert(address, MEMBER_F32, 1, Int(out.unsafe_ptr()), MEMBER_F32, count, 1, False)
    return out^


def _integral(values: List[Float32], count: Int) -> Bool:
    for i in range(count):  # driver-loop: over the side's numbers (stops at the first that is not whole)
        var v = values[i]
        if not (v >= -1.0e9 and v <= 1.0e9) or Float32(Int(v)) != v:
            return False
    return True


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
        var words = _codes_of(row.lv_at, 2 * row.lv_n)
        for c in range(classes):  # small-loop(the fit labels)
            self.kinds.append(Int(words[2 * c + 1]))
            self.values.append(bitcast[DType.float32](words[2 * c]))
            self.numbers = self.numbers and self.kinds[c] == SCORER_LABEL_NUMBER

    def of_y(self, code: Int) -> Float32:
        """y's number for a class code (the code itself where the labels are no numbers)."""
        return self.values[code] if self.numbers else Float32(code)


def _label_answer(labels: _LabelNumbers, label_words: List[String], row: MselScorer, codes: List[Int32],
                  count: Int) raises -> List[Float32]:
    """Predicted labels as a metric of scores reads them: their numbers, or NumPy's refusal of text."""
    var out = List[Float32](length=max(count, 1), fill=0.0)
    # (log_loss and the Brier family convert to float, which reads a text that spells a number; the others ask for numbers)
    var converts = row.family == _F_LOG_LOSS or row.family == _F_BRIER or row.family == _F_D2P
    for i in range(count):  # driver-loop: over the side's predicted labels
        var c = Int(codes[i])
        if labels.kinds[c] != SCORER_LABEL_NUMBER and not converts:
            raise Error(SCORER_NUMERIC_WORDS)
        if labels.kinds[c] == SCORER_LABEL_UNREAD:
            raise Error("ValueError: could not convert string to float: "
                        + (label_words[c] if c < len(label_words) else String(c)))
        out[i] = labels.values[c]
    return out^


def _classes_list(label_words: List[String], held: List[Int32], n: Int) -> String:
    """A classifier's `classes_` as NumPy prints it."""
    var shown = String("[")
    for j in range(n):  # small-loop(the classes the fold holds)
        var c = Int(held[j]) if len(held) > 0 else j
        shown += ("" if j == 0 else " ") + (label_words[c] if c < len(label_words) else String(c))
    return shown + "]"


def msel_other_response(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                        response: Int, count: Int, classes: Int, cols: Int, positive: Int, held: Int, held_n: Int,
                        mut notices: List[Float64]) raises -> Float64:
    """The value of a scorer row whose response is another than its own (`row.wrong`; module note) on one side of one
    output. `truth` class codes (`classes` of them) or, with no classes, float32 targets; `response` as the RUN placed it:
    a classifier's predicted codes, else float32 words of `cols` columns; `held` / `held_n` the classes of a fold that
    lacks some."""
    var width = max(cols, 1)
    var plain = row
    plain.wrong = False
    plain.lv_n = 0
    plain.log = False
    var words = label_words.copy()
    var classifier = classes > 0
    var answer = List[Float32]()
    var y = List[Float32]()
    var mark = positive
    if not classifier:
        if row.outs > 1:  # (several targets: the metric's own refusal of them)
            return seam_msel_scorer_value(route, cluster, label_words, plain, truth, response, count, 0, cols, positive, notices)
        if row.op == MEMBER_OP_PREDICT and row.ids:
            var ids = _codes_of(response, count)
            answer = List[Float32](length=max(count, 1), fill=0.0)
            for i in range(count):  # driver-loop: over the side's cluster ids
                answer[i] = Float32(Int(ids[i]))
        else:
            answer = _floats_of(response, count * width)
        plain.ids = False
        y = _floats_of(truth, count)
    else:
        if row.family == _F_HINGE:
            return seam_msel_scorer_value(route, cluster, label_words, row, truth, response, count, classes, cols, positive,
                                          notices)
        var labels = _LabelNumbers(row, classes)
        var codes = _codes_of(truth, count)
        var held_codes = _codes_of(held, held_n) if held_n > 0 else List[Int32]()
        var n = held_n if held_n > 0 else classes
        var reads_mark = (msel_scorer_ap(row) or msel_scorer_positive(row)
                          or (msel_scorer_brier(row) and row.pos_given))
        if row.op == MEMBER_OP_PREDICT:
            answer = _label_answer(labels, label_words, row, _codes_of(response, count), count)
        else:
            var given = _floats_of(response, count * width)
            if n == 1 and row.op == MEMBER_OP_PREDICT_PROBA:
                raise Error("ValueError: Got predict_proba of shape (" + String(count) + ", 1), but need classifier with "
                            + "two classes.")
            if n == 2 and (row.op == MEMBER_OP_PREDICT_PROBA or row.op == MEMBER_OP_DECISION):
                var place = 1  # the positive class's among the fold's two
                if reads_mark:
                    place = -1
                    for j in range(2):  # small-loop(the fold's two classes)
                        if positive >= 0 and (Int(held_codes[j]) if held_n > 0 else j) == positive:
                            place = j
                    if place < 0:
                        raise Error("ValueError: pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                                    + " is not a valid label: It should be one of "
                                    + _classes_list(label_words, held_codes, 2))
                if width == 2:
                    answer = List[Float32](length=max(count, 1), fill=0.0)
                    for i in range(count):  # driver-loop: over the side's rows (the positive class's column)
                        answer[i] = given[2 * i + place]
                    width = 1
                else:
                    if place == 0:
                        for i in range(count):  # driver-loop: over the side's decision values
                            given[i] = -given[i]
                    answer = given^
            else:
                answer = given^
        # (a classifier's one column is a vector there: read as decision values are)
        plain.op = MEMBER_OP_DECISION if msel_scorer_float_proba(row) else MEMBER_OP_PREDICT
        if row.sel_n > 0:
            return _with_labels(route, cluster, words, plain, codes, labels, answer, count, classes, width, positive,
                                notices)
        y = List[Float32](length=max(count, 1), fill=0.0)
        for i in range(count):  # driver-loop: over the side's rows (their labels as numbers)
            y[i] = labels.of_y(Int(codes[i]))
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
    if row.family == _F_CLUSTER:
        return _cluster_ids(route, cluster, words, plain, y, answer, count, width, notices)
    if not msel_scorer_float_proba(row) and width > 1:
        raise Error("ValueError: Classification metrics can't handle a mix of " + _kind_words(y, count, 1) + " and "
                    + _kind_words(answer, count, width) + " targets")
    var value = seam_msel_scorer_value(route, cluster, words, plain, Int(y.unsafe_ptr()), Int(answer.unsafe_ptr()), count,
                                       0, width, mark, notices)
    _ = len(y)  # read by the program above
    _ = len(answer)
    return value


def _kind_words(values: List[Float32], count: Int, width: Int) -> String:
    """`type_of_target` of `count` rows of `width` numbers."""
    var total = count * width
    var distinct = List[Float32]()
    for i in range(total):  # driver-loop: over the side's numbers (at most three distinct ones are kept)
        var seen = len(distinct) > 2
        for j in range(len(distinct)):  # small-loop(the distinct numbers so far)
            seen = seen or distinct[j] == values[i]
        if not seen:
            distinct.append(values[i])
    if not _integral(values, total):
        return String("continuous") if width == 1 else String("continuous-multioutput")
    if width > 1:
        return String("multilabel-indicator") if len(distinct) <= 2 else String("multiclass-multioutput")
    return String("binary") if len(distinct) <= 2 else String("multiclass")


def _cluster_ids(route: MetricRoute, cluster: EntryRef, words: List[String], plain: MselScorer, y: List[Float32],
                 answer: List[Float32], count: Int, width: Int, mut notices: List[Float64]) raises -> Float64:
    """A clustering metric over an answer of numbers: each distinct number is a cluster."""
    if width > 1:
        raise Error("ValueError: labels_pred must be 1D: shape is (" + String(count) + ", " + String(width) + ")")
    var kind_true = _target_code(_kind_words(y, count, 1))
    var kind_pred = _target_code(_kind_words(answer, count, 1))
    var truth = y.copy()
    if kind_true == 2.0 or kind_pred == 2.0:
        # scikit-learn warns and goes on (metrics/cluster/_supervised.py `check_clusterings`)
        member_notice_add(notices, MEMBER_NOTICE_CLUSTER_CONTINUOUS, kind_true, kind_pred)
    if kind_true == 2.0:
        var classes = _distinct_ids(y, count)
        for i in range(count):  # driver-loop: over the side's rows (each distinct true number a class)
            truth[i] = Float32(Int(classes[i]))
    var clusters = _distinct_ids(answer, count)
    var asked = plain
    asked.op = MEMBER_OP_PREDICT
    asked.ids = True
    asked.fpred = 0
    var value = seam_msel_scorer_value(route, cluster, words, asked, Int(truth.unsafe_ptr()), Int(clusters.unsafe_ptr()),
                                       count, 0, 1, -1, notices)
    _ = len(truth)  # read by the program above
    _ = len(clusters)
    return value


def msel_cluster_numbers_value(route: MetricRoute, cluster: EntryRef, words: List[String], row: MselScorer, truth: Int,
                               answer: Int, dtype: Int, count: Int, width: Int, mut served: Bool,
                               mut notices: List[Float64]) raises -> Float64:
    """A clustering scorer of an estimator that is no classifier, whose answers are real numbers (a regressor's) or whose
    true numbers are not whole: scikit-learn takes each distinct number as a cluster, warning when they are not whole.
    `count` true numbers (float32) at `truth`, its answers, of element type `dtype`, at `answer`. `served` False: whole
    numbers against cluster ids, which the scorer's own route reads; nothing was computed. A pass over each, once per such
    scored side; no other scorer comes here."""
    served = False
    if truth == 0 or answer <= 0:  # (no target, or ids kept on the device: the route's own refusal or reading)
        return 0.0
    var y = _floats_of(truth, count)
    if dtype != MEMBER_F32 and dtype != MEMBER_F64 and _integral(y, count):
        return 0.0
    served = True
    var columns = max(width, 1)
    var given = List[Float32](length=max(count * columns, 1), fill=0.0)
    if count > 0:
        member_convert(answer, dtype, 1, Int(given.unsafe_ptr()), MEMBER_F32, count * columns, 1, False)
    return _cluster_ids(route, cluster, words, row, y, given, count, columns, notices)


def _target_code(kind: String) -> Float64:
    """A `_kind_words` word of one column as MEMBER_NOTICE_CLUSTER_CONTINUOUS says it."""
    return 0.0 if kind == "binary" else (1.0 if kind == "multiclass" else 2.0)


def _distinct_ids(values: List[Float32], count: Int) raises -> List[Int32]:
    """Each number's place among the distinct ones, in the order they are met."""
    var place = Dict[UInt32, Int]()
    var ids = List[Int32](length=max(count, 1), fill=Int32(0))
    for i in range(count):  # driver-loop: over the side's rows (one table look-up each: serial by nature)
        var key = bitcast[DType.uint32](values[i] + Float32(0.0))  # (-0.0 is 0.0)
        var at = place.get(key)
        if at:
            ids[i] = Int32(at.value())
        else:
            var fresh = len(place)
            ids[i] = Int32(fresh)
            place[key] = fresh
    return ids^


def _with_labels(route: MetricRoute, cluster: EntryRef, words: List[String], plain: MselScorer, codes: List[Int32],
                 labels: _LabelNumbers, answer: List[Float32], count: Int, classes: Int, width: Int, positive: Int,
                 mut notices: List[Float64]) raises -> Float64:
    """The same with the metric's own `labels`, which name the fit's class codes: y and the answer stay in those codes. A
    label metric's answer that is no label of the fit counts as a class of its own."""
    if not msel_scorer_float_proba(plain):
        if width > 1 or not _integral(answer, count):
            var y = List[Float32](length=max(count, 1), fill=0.0)
            for i in range(count):  # driver-loop: over the side's rows (their labels as numbers)
                y[i] = labels.of_y(Int(codes[i]))
            raise Error("ValueError: Classification metrics can't handle a mix of " + _kind_words(y, count, 1) + " and "
                        + _kind_words(answer, count, width) + " targets")
        var called = List[Int32](length=max(count, 1), fill=Int32(classes))
        for i in range(count):  # driver-loop: over the side's rows (the code of the label each number is)
            for c in range(classes):  # small-loop(the fit labels)
                if labels.of_y(c) == answer[i]:
                    called[i] = Int32(c)
        var scored = seam_msel_scorer_value(route, cluster, words, plain, Int(codes.unsafe_ptr()),
                                            Int(called.unsafe_ptr()), count, classes + 1, 1, positive, notices)
        _ = len(codes)  # read by the program above
        _ = len(called)
        return scored
    if width == 1 and plain.sel_n > 2:
        if plain.family == _F_ROC or plain.family == _F_TOP_K or plain.family == _F_AP:
            raise Error("ValueError: `y_score` needs to be of shape `(n_samples, n_classes)`, since `y_true` contains "
                        + "multiple classes. Got `y_score.shape=(" + String(count) + ",)`.")
        raise Error("ValueError: The number of classes in labels is different from that in y_prob.")
    if plain.family == _F_LOG_LOSS or plain.family == _F_BRIER or plain.family == _F_D2P:
        for i in range(count * width):  # driver-loop: over the side's numbers (each a probability)
            if answer[i] > 1.0:
                raise Error("ValueError: y_prob contains values greater than 1: " + String(answer[i]))
            if answer[i] < 0.0:
                raise Error("ValueError: y_prob contains values lower than 0: " + String(answer[i]))
    var value = seam_msel_scorer_value(route, cluster, words, plain, Int(codes.unsafe_ptr()), Int(answer.unsafe_ptr()),
                                       count, classes, width, positive, notices)
    _ = len(codes)  # read by the program above
    _ = len(answer)
    return value
