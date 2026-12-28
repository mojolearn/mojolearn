# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SCORER OVER THE TARGETS OF SEVERAL OUTPUTS (lane w1001; audit w1033a): which of its metric's routes one side of a
classifier of several outputs takes. No metric is computed here: outputs whose labels are 0 and 1 are scikit-learn's
'multilabel-indicator' targets, whose programs are the public functions' (metrics/mcls_multilabel_run.mojo), reached through
the scorer's own value (metrics/msel_scorer_run.mojo `_multi_output_value`, `_multi_proba_value`), which refuses any other
targets in scikit-learn's words.

  `msel_multilabel_value`      the metrics over a row's labels taken together (accuracy_score, zero_one_loss, hamming_loss), and
                               those that read any answer as a column of scores a label (roc_auc_score,
                               average_precision_score, the label-ranking metrics)
  `msel_outputs_other_value`   a metric over another answer than its own (make_scorer's response_method)

Every other metric is answered by the caller's own route (`served` False).

CARE: once per scored side of such a classifier; a metric over another answer makes one pass over the side's rows on the host,
in this call's own buffers. No state."""
from core.entry_table import EntryRef
from core.member_abi import MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA
from core.metric_route import MetricRoute
from core.msel_scorer_words import (
    MselScorer, SCORER_NUMERIC_WORDS, _F_ACCURACY, _F_AP, _F_CLUSTER, _F_COUNT, _F_HINGE, _F_ROC, _F_TOP_K,
    msel_scorer_float_proba, msel_scorer_label_ranks,
)
from core.seam_scorer import seam_msel_scorer_value
# one body: the fit labels as numbers, a buffer's words, `type_of_target`
from model_selection.msel_scorer_other import _LabelNumbers, _floats_of, _integral, _kind_words


def msel_multilabel_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                          response: Int, count: Int, counts: List[Int], cols: Int, mut served: Bool,
                          mut notices: List[Float64]) raises -> Float64:
    """The scorer `row` on one side of a classifier of several outputs whose classes number `counts` (module note).
    `truth` and a predict's `response` are codes, rows x outputs; a predict_proba's its outputs' class columns side by
    side. `served` False: not one of these metrics; nothing was computed."""
    var ranks = row.family == _F_ROC or row.family == _F_AP or msel_scorer_label_ranks(row)
    var labels = (row.family == _F_ACCURACY or row.family == _F_COUNT) and row.op == MEMBER_OP_PREDICT and not row.wrong
    served = (ranks or labels) and len(counts) > 1
    if not served:
        return 0.0
    var plain = row
    plain.wrong = False  # (any answer is a column of scores a label: the metric's route reads it, or refuses it)
    return seam_msel_scorer_value(route, cluster, label_words, plain, truth, response, count, 0, cols, -1, notices)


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
        if row.op != MEMBER_OP_PREDICT_PROBA:
            if row.family == _F_HINGE or row.family == _F_TOP_K:
                raise Error("ValueError: y should be a 1d array, got an array of shape " + shape + " instead.")
            if not labels.numbers:
                raise Error(SCORER_NUMERIC_WORDS)
        # (the logs of the probabilities, read as probabilities are; or the predicted labels, a number a label)
        return seam_msel_scorer_value(route, cluster, label_words, plain, truth, response, count, 0, cols, positive, notices)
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
    var value = seam_msel_scorer_value(route, cluster, label_words, plain, truth, Int(called.unsafe_ptr()), count, 0, outs,
                                       positive, notices)
    _ = len(called)  # read by the program above
    return value
