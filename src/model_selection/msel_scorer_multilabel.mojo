# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORER OVER MULTILABEL TARGETS (lane w1001): a classifier of several outputs whose labels are 0 and 1, which
scikit-learn's metrics read as 'multilabel-indicator' targets. Each value is made of the one-output programs the metric
already has, so no metric's arithmetic is written again here:

  accuracy_score, zero_one_loss       a row is right when every output is (metrics/_classification.py, subset accuracy)
  hamming_loss                        over every row and output, one after another
  precision, recall, F, Jaccard       average='micro': the label 1's over every row and output; 'macro': the mean of each
                                      output's, those undefined left out; 'weighted': by how many rows hold the label
                                      (`_nanaverage`); 'binary' is refused in scikit-learn's words
  roc_auc_score, average_precision    average='macro', 'micro' and 'weighted' (metrics/_base.py `_average_binary_score`)
                                      over the labels predicted or each output's probability of the label 1

Every other metric, average or option is answered by the caller's own route, which serves or refuses it
(`msel_multilabel_value` leaves `served` False); a metric over another answer than its own by `msel_outputs_other_value`.

CARE: once per scored side of such a classifier: a few passes over the side's rows on the host, in this call's own
buffers. No state."""
from std.math import nan
from checks.numerics import identical_mul64
from core.entry_table import EntryRef
from core.member_abi import MEMBER_OP_DECISION, MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.member_notices import MEMBER_NOTICE_WORDS
from core.metric_codes import (
    LBL_F1, LBL_JACCARD, LBL_MACRO, LBL_MICRO, LBL_PRECISION, LBL_RECALL, LBL_WEIGHTED, ROC_BINARY, ROC_OVO,
    ROC_OVO_WEIGHTED, ROC_OVR, ROC_OVR_MICRO, ROC_OVR_WEIGHTED,
)
from core.metric_route import MetricRoute
from core.msel_scorer_words import (
    MselScorer, SCORER_NUMERIC_WORDS, SCORER_WEIGHTS_OK, _CNT_HAMMING, _F_ACCURACY, _F_AP, _F_BINARY, _F_CLUSTER, _F_COUNT,
    _F_HINGE, _F_LABEL, _F_ROC, _F_TOP_K, msel_scorer_float_proba,
)
from core.seam_scorer import seam_msel_scorer_value
# one body: the fit labels as numbers, a buffer's words, `type_of_target`
from model_selection.msel_scorer_other import _LabelNumbers, _codes_of, _floats_of, _integral, _kind_words

#: How a value is averaged over the outputs.
comptime _BY_MACRO = 0
comptime _BY_WEIGHTED = 1
comptime _BY_MICRO = 2
comptime _BY_OTHER = 3


struct _Sides(Movable):
    """One side's rows x outputs: y as 0 and 1, the answer as 0 and 1 (`called`) or as numbers (`scores`), and a float32
    weight a row (none: empty)."""
    var y: List[Int32]
    var called: List[Int32]
    var scores: List[Float32]
    var weights: List[Float32]

    def __init__(out self):
        self.y = List[Int32]()
        self.called = List[Int32]()
        self.scores = List[Float32]()
        self.weights = List[Float32]()


def _zero_one(values: List[Float32], count: Int) -> Bool:
    for c in range(count):  # small-loop(the labels of every output)
        if values[c] != 0.0 and values[c] != 1.0:
            return False
    return True


def _score_average(row: MselScorer) -> Int:
    """The average of a roc_auc_score or average_precision_score row: its flag word (metrics/metrics_exp_curve_run.mojo's
    codes, a make_scorer's `average`), or what the one-vs-rest and one-vs-one rows are named by: scikit-learn reads no
    multi_class for multilabel targets."""
    if row.family == _F_ROC and row.metric != ROC_BINARY:
        if row.metric == ROC_OVR or row.metric == ROC_OVO:
            return _BY_MACRO
        if row.metric == ROC_OVR_WEIGHTED or row.metric == ROC_OVO_WEIGHTED:
            return _BY_WEIGHTED
        return _BY_MICRO if row.metric == ROC_OVR_MICRO else _BY_OTHER
    if row.flag <= 0:
        return _BY_MACRO
    return row.flag if row.flag == _BY_WEIGHTED or row.flag == _BY_MICRO else _BY_OTHER


def _one_output(row: MselScorer) -> MselScorer:
    """`row` as the scorer of one column of labels 0 and 1 (its weights are set by `_program`)."""
    var one = row
    one.wrong = False
    one.log = False
    one.outs = 0
    one.counts_at = 0
    one.mheld_at = 0
    one.lv_n = 0
    one.w_n = 0
    if row.family == _F_LABEL:
        one.family = _F_BINARY
        one.avg = 0
    elif row.family == _F_ROC or row.family == _F_AP:
        one.op = MEMBER_OP_DECISION
        one.flag = -1
        if row.family == _F_ROC:
            one.metric = ROC_BINARY
    return one


def _program(route: MetricRoute, cluster: EntryRef, label_words: List[String], one: MselScorer, y: List[Int32],
             answer: Int, weights: List[Float32], count: Int, mut notices: List[Float64]) raises -> Float64:
    """The row's one-output program over `count` labels 0 and 1 and the answer's words at `answer`; its positive class is
    the label 1."""
    var weighed = one
    if len(weights) > 0:
        weighed.w_at = Int(weights.unsafe_ptr())
        weighed.w_n = count
    var value = seam_msel_scorer_value(route, cluster, label_words, weighed, Int(y.unsafe_ptr()), answer, count, 2, 1, 1,
                                       notices)
    _ = len(y)  # read by the program above
    _ = len(weights)
    return value


def _notices_once(found: List[Float64], mut notices: List[Float64]):
    """The warnings `found` that `notices` does not hold yet: scikit-learn warns once for a metric over several labels."""
    for q in range(len(found) // MEMBER_NOTICE_WORDS):  # small-loop(the outputs' warnings)
        var held = False
        for p in range(len(notices) // MEMBER_NOTICE_WORDS):  # small-loop(the ones kept)
            var same = True
            for r in range(MEMBER_NOTICE_WORDS):  # small-loop(one notice's words)
                same = same and notices[MEMBER_NOTICE_WORDS * p + r] == found[MEMBER_NOTICE_WORDS * q + r]
            held = held or same
        if not held:
            for r in range(MEMBER_NOTICE_WORDS):  # small-loop(one notice's words)
                notices.append(found[MEMBER_NOTICE_WORDS * q + r])


def _over_outputs(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, sides: _Sides,
                  count: Int, outs: Int, by: Int, mut notices: List[Float64]) raises -> Float64:
    """One program an output, then their mean (`_BY_MACRO`) or the mean weighted by the rows that hold the label 1
    (`_BY_WEIGHTED`)."""
    var one = _one_output(row)
    var called = len(sides.called) > 0
    var labels = row.family == _F_LABEL
    var values = List[Float64](capacity=outs)
    var support = List[Float64](capacity=outs)
    var found = List[Float64]()
    for j in range(outs):  # driver-loop: over the outputs (one metric program each)
        var y = List[Int32](length=max(count, 1), fill=Int32(0))
        var codes = List[Int32](length=max(count, 1) if called else 0, fill=Int32(0))
        var scores = List[Float32](length=0 if called else max(count, 1), fill=0.0)
        var held = Float64(0.0)
        for i in range(count):  # driver-loop: over the side's rows (one output's label and answer)
            y[i] = sides.y[i * outs + j]
            if y[i] != Int32(0):
                held += Float64(sides.weights[i]) if len(sides.weights) > 0 else 1.0
            if called:
                codes[i] = sides.called[i * outs + j]
            else:
                scores[i] = sides.scores[i * outs + j]
        support.append(held)
        values.append(_program(route, cluster, label_words, one, y,
                               Int(codes.unsafe_ptr()) if called else Int(scores.unsafe_ptr()), sides.weights, count, found))
        _ = len(codes)  # read by the program above
        _ = len(scores)
    _notices_once(found, notices)
    var whole = Float64(0.0)
    for j in range(outs):  # small-loop(the outputs)
        if not labels or values[j] == values[j]:
            whole += support[j]
    if by == _BY_WEIGHTED and whole == 0.0 and not labels:
        return 0.0  # (`_average_binary_score`: no row holds a label)
    var weighted = by == _BY_WEIGHTED and whole != 0.0
    var total = Float64(0.0)
    var kept = 0
    for j in range(outs):  # small-loop(the outputs)
        if labels and values[j] != values[j]:
            continue  # (`_nanaverage`: an undefined one is left out)
        total += identical_mul64(values[j], support[j]) if weighted else values[j]
        kept += 1
    if kept == 0:
        return nan[DType.float64]()
    return total / (whole if weighted else Float64(kept))


def msel_multilabel_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                          response: Int, count: Int, counts: List[Int], cols: Int, mut served: Bool,
                          mut notices: List[Float64]) raises -> Float64:
    """The scorer `row` on one side of a classifier of several outputs whose classes number `counts` (module note).
    `truth` and a predict's `response` are codes, rows x outputs; a predict_proba's its outputs' class columns side by
    side. `served` False: not one of these metrics, or labels other than 0 and 1; nothing was computed."""
    served = False
    var outs = len(counts)
    var total = 0
    for j in range(outs):  # small-loop(the outputs)
        total += counts[j]
    var ranks = row.family == _F_ROC or row.family == _F_AP
    var labels = row.family == _F_LABEL and (row.metric == LBL_PRECISION or row.metric == LBL_RECALL
                                             or row.metric == LBL_F1 or row.metric == LBL_JACCARD)
    if not (ranks or labels or row.family == _F_ACCURACY or row.family == _F_COUNT or row.family == _F_BINARY):
        return 0.0
    # (an option none of the programs above reads, or a refusal the caller's route words)
    if (row.lv_n < total or row.refuse_word >= 0 or row.tier_word >= 0 or row.cpu_fast or row.sel_n > 0 or row.w_n < 0
            or row.w_word != SCORER_WEIGHTS_OK or row.avg_none or row.samples or outs < 2):
        return 0.0
    if row.w_n > 0 and row.w_n != count:
        return 0.0
    var predicts = row.op == MEMBER_OP_PREDICT
    if ranks:
        # (max_fpr, a pos_label other than 1; a fold that lacks a class answers no two columns an output)
        if row.param_given or row.wmode != 0 or _score_average(row) == _BY_OTHER:
            return 0.0
        if not predicts and (row.op != MEMBER_OP_PREDICT_PROBA or cols != 2 * outs):
            return 0.0
    elif not predicts or row.wrong:
        return 0.0
    var numbers = _LabelNumbers(row, total)
    if not numbers.numbers or not _zero_one(numbers.values, total):
        return 0.0
    served = True
    if row.family == _F_BINARY:
        raise Error("ValueError: Target is multilabel-indicator but average='binary'. Please choose another average "
                    + "setting, one of [None, 'micro', 'macro', 'weighted', 'samples'].")
    var sides = _Sides()
    if row.w_n > 0:
        sides.weights = _floats_of(row.w_at, count)
    var truths = _codes_of(truth, count * outs)
    var answers = _codes_of(response, count * outs) if predicts else List[Int32]()
    var given = List[Float32]() if predicts else _floats_of(response, 2 * count * outs)
    var size = max(count * outs, 1)
    sides.y = List[Int32](length=size, fill=Int32(0))
    if ranks:
        sides.scores = List[Float32](length=size, fill=0.0)
    else:
        sides.called = List[Int32](length=size, fill=Int32(0))
    for i in range(count):  # driver-loop: over the side's rows
        var first = 0
        for j in range(outs):  # small-loop(the outputs)
            var at = i * outs + j
            sides.y[at] = Int32(Int(numbers.values[first + Int(truths[at])]))
            if not predicts:
                sides.scores[at] = given[2 * at + 1]
            elif ranks:
                sides.scores[at] = numbers.values[first + Int(answers[at])]
            else:
                sides.called[at] = Int32(Int(numbers.values[first + Int(answers[at])]))
            first += counts[j]
    if row.family == _F_ACCURACY or (row.family == _F_COUNT and row.metric != _CNT_HAMMING):
        # a row is right when every output is: its class 1 against a prediction of 1 or 0
        var ones = List[Int32](length=max(count, 1), fill=Int32(1))
        var right = List[Int32](length=max(count, 1), fill=Int32(1))
        for i in range(count):  # driver-loop: over the side's rows
            for j in range(outs):  # small-loop(the outputs)
                if sides.y[i * outs + j] != sides.called[i * outs + j]:
                    right[i] = Int32(0)
        var value = _program(route, cluster, label_words, _one_output(row), ones, Int(right.unsafe_ptr()), sides.weights,
                             count, notices)
        _ = len(right)  # read by the program above
        return value
    var by = _BY_MICRO
    if ranks:
        by = _score_average(row)
    elif labels:
        by = _BY_MICRO if row.avg == LBL_MICRO else (_BY_WEIGHTED if row.avg == LBL_WEIGHTED else _BY_MACRO)
    if by != _BY_MICRO:
        return _over_outputs(route, cluster, label_words, row, sides, count, outs, by, notices)
    # every row and output, one after another, each with its row's weight
    var repeated = List[Float32](capacity=count * outs if row.w_n > 0 else 0)
    for i in range(count if row.w_n > 0 else 0):  # driver-loop: over the side's rows (their weights)
        for _ in range(outs):  # small-loop(the outputs)
            repeated.append(sides.weights[i])
    var value = _program(route, cluster, label_words, _one_output(row), sides.y,
                         Int(sides.scores.unsafe_ptr()) if ranks else Int(sides.called.unsafe_ptr()), repeated, count * outs,
                         notices)
    _ = len(sides.scores)  # read by the program above
    _ = len(sides.called)
    return value


def msel_outputs_other_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                             response: Int, count: Int, counts: List[Int], cols: Int, positive: Int,
                             mut notices: List[Float64]) raises -> Float64:
    """A METRIC OVER ANOTHER ANSWER THAN ITS OWN (`row.wrong`; model_selection/msel_scorer_other.mojo) on one side of a
    classifier of several outputs that `msel_multilabel_value` does not serve: the numbers scikit-learn hands the metric,
    to the metric's own route, or the metric's refusal of them. The words are `msel_multilabel_value`'s."""
    var outs = len(counts)
    var total = 0
    for j in range(outs):  # small-loop(the outputs)
        total += counts[j]
    var labels = _LabelNumbers(row, total)
    # `type_of_target`: 0 and 1, or any two whole numbers, in every output
    var indicator = labels.numbers and _kind_words(labels.values, total, 1) == "binary"
    var plain = row
    plain.wrong = False
    var shape = "(" + String(count) + ", " + String(outs) + ")"
    if msel_scorer_float_proba(row):
        if row.op == MEMBER_OP_PREDICT_PROBA:
            # (the logs of the probabilities, read as probabilities are)
            return seam_msel_scorer_value(route, cluster, label_words, plain, truth, response, count, 0, cols, positive,
                                          notices)
        if row.family == _F_HINGE or row.family == _F_TOP_K:
            raise Error("ValueError: y should be a 1d array, got an array of shape " + shape + " instead.")
        if not labels.numbers:
            raise Error(SCORER_NUMERIC_WORDS)
        if not indicator:
            if row.family == _F_ROC or row.family == _F_AP:
                raise Error("ValueError: multiclass-multioutput format is not supported")
            raise Error("ValueError: Multioutput target data is not supported with label binarization")
        # the predicted labels as each output's (1 - label, label) columns, which the row reads as probabilities
        for j in range(outs):  # small-loop(the outputs)
            if counts[j] != 2:
                raise Error("ValueError: Got predictions of an output with one class, but need two classes.")
        var codes = _codes_of(response, count * outs)
        var block = List[Float32](length=max(2 * count * outs, 1), fill=0.0)
        for i in range(count):  # driver-loop: over the side's rows
            var first = 0
            for j in range(outs):  # small-loop(the outputs)
                var label = labels.values[first + Int(codes[i * outs + j])]
                block[2 * (i * outs + j)] = Float32(1.0) - label
                block[2 * (i * outs + j) + 1] = label
                first += counts[j]
        plain.op = MEMBER_OP_PREDICT_PROBA
        plain.mheld_at = 0
        var value = seam_msel_scorer_value(route, cluster, label_words, plain, truth, Int(block.unsafe_ptr()), count, 0,
                                           2 * outs, positive, notices)
        _ = len(block)  # read by the program above
        return value
    # a label or clustering metric over the probabilities: each output's last column, or the list of them
    if row.family == _F_CLUSTER:
        raise Error("ValueError: labels_true must be 1D: shape is " + shape)
    if not indicator or cols != 2 * outs:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(count) + ", "
                    + String(outs) + "]")
    var given = _floats_of(response, count * cols)
    var picked = List[Float32](length=max(count * outs, 1), fill=0.0)
    var called = List[Int32](length=max(count * outs, 1), fill=Int32(0))
    for i in range(count):  # driver-loop: over the side's rows
        var first = 0
        for j in range(outs):  # small-loop(the outputs)
            var v = given[i * cols + 2 * j + 1]
            picked[i * outs + j] = v
            called[i * outs + j] = Int32(1) if v == labels.values[first + 1] else Int32(0)
            first += counts[j]
    if not _integral(picked, count * outs):
        raise Error("ValueError: Classification metrics can't handle a mix of multilabel-indicator and "
                    + "continuous-multioutput targets")
    plain.op = MEMBER_OP_PREDICT
    var called_at = Int(called.unsafe_ptr())
    var served = False
    var value = msel_multilabel_value(route, cluster, label_words, plain, truth, called_at, count, counts, outs, served,
                                      notices)
    if not served:
        value = seam_msel_scorer_value(route, cluster, label_words, plain, truth, called_at, count, 0, outs, positive,
                                       notices)
    _ = len(called)  # read by the program above
    return value
