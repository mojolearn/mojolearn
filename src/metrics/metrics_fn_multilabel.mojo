# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MULTILABEL TARGETS OF THE PUBLIC METRICS: what stands between a request whose y has several columns and the programs of
metrics/mcls_multilabel_run.mojo. scikit-learn 1.9.1's rules (behaviour read; utils/multiclass.py `type_of_target`,
metrics/_classification.py `_check_targets`, `_check_set_wise_labels`, `multilabel_confusion_matrix`,
`_one_hot_encoding_multiclass_target`):

  - a matrix of at most two whole numbers is 'multilabel-indicator': a cell that is not 0 holds the label; of more it is
    'multiclass-multioutput', which no metric supports; beside a vector it is a mix, which none can handle;
  - `labels` are column numbers, scored in their order; the probability metrics refuse them for such targets.

THE CELLS ARE LABELS: a side's n x k numbers go through THE label step of every metric (metrics/metrics_fn_lent.mojo
`fn_lab_of`), host or lent on the device, and reach the program through its class table (0 for the label 0, else 1).

CARE: once per call: the label step of each side and one program. No state."""
from std.memory import bitcast
from core.member_abi import MEMBER_F32, MEMBER_F64
from metrics.mcls_multilabel_run import (
    ML_BRIER, ML_D2_BRIER, ML_D2_LOG, ML_MICRO, ML_SAMPLES, MlSetScores, ml_proba_run, ml_set_run,
)
from metrics.metric_lent import metric_check_weights
from core.arena_prog_run import MetricKeptInputs
from metrics.metrics_fn_kept import fn_code_input, fn_kept_buffer, fn_kept_open
from metrics.metrics_fn_labels import (
    FnClasses, FnLab, FN_INT32_MAX, fn_given_labels, fn_label_cols, fn_missing, fn_refuse_rank2, fn_selected,
)
from metrics.metrics_fn_lent import fn_lab_of
from metrics.metrics_fn_out import FnOut, FN_NOTICE_UNDEFINED_METRIC, FN_NOTICE_USER
from metrics.metrics_fn_request import (
    FnWords, fn_route, FA_LABELS, FA_PRED, FA_TRUE, FA_WEIGHTS, FI_COLS, FI_LABELS_COUNT, FI_LABELS_DTYPE, FI_LABELS_RANK,
    FI_N, FI_PRED_COLS, FI_PRED_DTYPE, FI_PRED_RANK, FI_PRED_ROWS, FI_TRUE_COLS, FI_TRUE_DTYPE,
)

#: scikit-learn's warning of probabilities whose rows do not sum to one (`_validate_multiclass_probabilistic_prediction`).
comptime FN_SUM_WORDS = "The y_prob values do not sum to one. Make sure to pass probabilities."


@always_inline
def fn_true_multilabel(q: FnWords) -> Bool:
    """y_true has several columns."""
    return fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE]) > 1


@always_inline
def fn_pair_multilabel(q: FnWords) -> Bool:
    """y_true or y_pred has several columns."""
    return fn_true_multilabel(q) or fn_label_cols(q[unsafe_offset=FI_PRED_COLS], q[unsafe_offset=FI_PRED_DTYPE]) > 1


def _type_words(lab: FnLab, cols: Int) -> String:
    """`type_of_target` of a side of whole numbers or texts."""
    if cols > 1:
        return String("multilabel-indicator") if lab.classes.count() <= 2 else String("multiclass-multioutput")
    return String("binary") if lab.classes.count() <= 2 else String("multiclass")


def _held_table(classes: FnClasses) -> List[Int32]:
    """0 for the label 0, 1 for another: whether a cell holds the label."""
    var table = List[Int32](capacity=max(classes.count(), 1))
    for i in range(classes.count()):  # small-loop(the cells' distinct numbers: at most two)
        table.append(Int32(0) if classes.ints[i] == 0 else Int32(1))
    return table^


struct FnMlPair(Movable):
    """Both sides of a multilabel request: n rows of k labels each."""
    var true: FnLab
    var pred: FnLab
    var n: Int
    var k: Int

    def __init__(out self, var true: FnLab, var pred: FnLab, n: Int, k: Int):
        self.true = true^
        self.pred = pred^
        self.n = n
        self.k = k


def fn_ml_pair(a: FnWords, q: FnWords, caller: String) raises -> FnMlPair:
    """The sides of a request of which one has several columns (`fn_pair_multilabel`), refused in scikit-learn's words
    unless both are multilabel-indicator targets of as many labels; the weights' refusals."""
    var n = q[unsafe_offset=FI_N]
    var kt = fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE])
    var kp = fn_label_cols(q[unsafe_offset=FI_PRED_COLS], q[unsafe_offset=FI_PRED_DTYPE])
    if q[unsafe_offset=FI_PRED_ROWS] != n:
        raise Error("ValueError: mojolearn " + caller + ": y_true and y_pred lengths differ")
    if n * max(kt, kp) > FN_INT32_MAX:
        raise Error("ValueError: mojolearn " + caller + ": at most INT32_MAX rows times labels")
    var true = fn_lab_of(a, q, FA_TRUE, n * max(kt, 1), "y_true")
    var pred = fn_lab_of(a, q, FA_PRED, n * max(kp, 1), "y_pred")
    var type_true = _type_words(true, kt)
    var type_pred = _type_words(pred, kp)
    if type_true != type_pred:
        raise Error("ValueError: Classification metrics can't handle a mix of " + type_true + " and " + type_pred
                    + " targets")
    if type_true != "multilabel-indicator":
        raise Error("ValueError: " + type_true + " is not supported")
    if kt != kp:
        raise Error("ValueError: Multi-label binary indicator input with different numbers of labels")
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        metric_check_weights(a[unsafe_offset=FA_WEIGHTS], n, caller)
    return FnMlPair(true^, pred^, n, kt)


def fn_ml_selected(a: FnWords, q: FnWords, k: Int) raises -> List[Int32]:
    """`labels` as the columns that are scored, in their order; empty for None."""
    var picks = List[Int32]()
    if a[unsafe_offset=FA_LABELS] == 0:
        return picks^
    fn_refuse_rank2(q[unsafe_offset=FI_LABELS_RANK], q[unsafe_offset=FI_LABELS_DTYPE], "labels")
    var given = fn_selected(a[unsafe_offset=FA_LABELS], q[unsafe_offset=FI_LABELS_DTYPE],
                            q[unsafe_offset=FI_LABELS_COUNT], False, FnClasses(False))
    var least = given.ints[0]
    var most = given.ints[0]
    for i in range(given.count()):  # small-loop(the caller's labels)
        least = min(least, given.ints[i])
        most = max(most, given.ints[i])
    if most > Int64(k - 1):
        raise Error("ValueError: All labels must be in [0, n labels) for multilabel targets. Got " + String(most) + " > "
                    + String(k - 1))
    if least < 0:
        raise Error("ValueError: All labels must be in [0, n labels) for multilabel targets. Got " + String(least)
                    + " < 0")
    for i in range(given.count()):  # small-loop(the caller's labels)
        picks.append(Int32(Int(given.ints[i])))
    return picks^


def fn_ml_set(a: FnWords, q: FnWords, pair: FnMlPair, jaccard: Bool, which: Int, avg: Int, selected: List[Int32], zd: Int,
              fmode: Int, b2: Float64) raises -> MlSetScores:
    """`ml_set_run` over the request's sides (kept inside a caller-held scope, or lent on the device, as every label
    metric's are: metrics/metrics_fn_kept.mojo). `avg`: FN_AVG_*, whose codes are ML_*'s."""
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var t = List[Int32]()
    var p = List[Int32]()
    var t_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], pair.true,
                             _held_table(pair.true.classes), kept, t)
    var p_at = fn_code_input(route, keeping, a[unsafe_offset=FA_PRED], q[unsafe_offset=FI_PRED_DTYPE], pair.pred,
                             _held_table(pair.pred.classes), kept, p)
    var w = a[unsafe_offset=FA_WEIGHTS]
    fn_kept_buffer(route, keeping, w, pair.n, kept)
    var got = ml_set_run(route.with_kept(kept), jaccard, which, avg, t_at, p_at, w, pair.n, pair.k, selected, zd, fmode, b2)
    _ = len(t)  # read through their addresses above
    _ = len(p)
    _ = len(kept.slots)  # the run reads it through the route above
    _ = len(pair.true.codes)
    _ = len(pair.pred.codes)
    return got^


def fn_ml_warn(metric: Int, avg: Int, count: Int, mut res: FnOut):
    """scikit-learn's UndefinedMetricWarning of a multilabel average (`_warn_prf`): `metric` 0 precision, 1 recall, 2 F,
    3 Jaccard; `count` the values it was taken over (the scored labels; the rows averaged by 'samples'; micro: one)."""
    var names: List[String] = ["Precision", "Recall", "F-score", "Jaccard"]
    var missing: List[String] = ["predicted", "true", "true nor predicted", "true or predicted"]
    var rows = avg == ML_SAMPLES
    var place = String("due to")
    if avg != ML_MICRO and count != 1:
        place = String("in samples with") if rows else String("in labels with")
    res.notice(FN_NOTICE_UNDEFINED_METRIC, names[metric] + " is ill-defined and being set to 0.0 " + place + " no "
               + missing[metric] + (" labels" if rows else " samples")
               + ". Use `zero_division` parameter to control this behavior.")


def _ml_labels_refusal(a: FnWords, q: FnWords, classes: FnClasses) raises:
    """`labels` beside multilabel targets, which the reference's LabelBinarizer never takes: the first of its refusals."""
    fn_refuse_rank2(q[unsafe_offset=FI_LABELS_RANK], q[unsafe_offset=FI_LABELS_DTYPE], "labels")
    var given = fn_given_labels(a[unsafe_offset=FA_LABELS], q[unsafe_offset=FI_LABELS_DTYPE],
                                q[unsafe_offset=FI_LABELS_COUNT], "labels")
    if fn_missing(classes, given):
        raise Error("TypeError: unhashable type: 'numpy.ndarray'")
    if given.count() == 1:
        raise Error("ValueError: The labels array needs to contain at least two labels, got [" + given.item_text(0, True)
                    + "].")
    raise Error("ValueError: The object was not fitted with multilabel input.")


def fn_ml_proba(a: FnWords, q: FnWords, metric: Int, caller: String, normalize: Bool, half_word: Int,
                mut res: FnOut) raises -> Float64:
    """log_loss, brier_score_loss or a D^2 score (`metric`: ML_LOG_LOSS ..) of a request whose y_true has several columns:
    the refusals, the program, the warning of rows that do not sum to one. `half_word`: scale_by_half (2 'auto': fewer
    than three labels; else 0 or 1)."""
    var n = q[unsafe_offset=FI_N]
    var k = q[unsafe_offset=FI_TRUE_COLS]
    var cols = max(q[unsafe_offset=FI_COLS], 1)
    var one_column = q[unsafe_offset=FI_PRED_RANK] == 1 or cols == 1
    if a[unsafe_offset=FA_PRED] == 0 or (q[unsafe_offset=FI_PRED_DTYPE] != MEMBER_F32
                                         and q[unsafe_offset=FI_PRED_DTYPE] != MEMBER_F64):
        raise Error("TypeError: mojolearn " + caller + ": y_proba must have dtype float32 or float64")
    if q[unsafe_offset=FI_PRED_ROWS] != n:
        raise Error("ValueError: y_true and y_proba have different numbers of rows")
    if (metric == ML_D2_LOG or metric == ML_D2_BRIER) and n < 2:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "D^2 score is not well-defined with less than two samples.")
        return bitcast[DType.float64](UInt64(0x7FF8000000000000))
    if one_column and (metric == ML_BRIER or metric == ML_D2_BRIER):
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(n) + ", " + String(k)
                    + ") instead.")
    if n * k > FN_INT32_MAX:
        raise Error("ValueError: mojolearn " + caller + ": at most INT32_MAX rows times labels")
    var lab = fn_lab_of(a, q, FA_TRUE, n * k, "y_true")
    if a[unsafe_offset=FA_LABELS] != 0:
        _ml_labels_refusal(a, q, lab.classes)
    if lab.classes.count() > 2:
        raise Error("ValueError: Multioutput target data is not supported with label binarization")
    # (one column stands for the two of a pair, as it does for two classes)
    var width = 2 if one_column else cols
    if width != k:
        raise Error("ValueError: y_true and y_prob contain different number of classes: " + String(k) + " vs "
                    + String(width) + ". Please provide the true labels explicitly through the labels argument.")
    var w = a[unsafe_offset=FA_WEIGHTS]
    if w != 0:
        metric_check_weights(w, n, caller)
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var y_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab,
                             _held_table(lab.classes), kept, mapped)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_PRED], n if one_column else n * k, kept)
    fn_kept_buffer(route, keeping, w, n, kept)
    var check = 0
    var half = k < 3 if half_word == 2 else half_word != 0
    var value = ml_proba_run(route.with_kept(kept), metric, y_at, a[unsafe_offset=FA_PRED], w, n, k, one_column, normalize,
                             half, check)
    _ = len(mapped)  # read through its address above
    _ = len(kept.slots)
    _ = len(lab.codes)
    if check == 1:
        raise Error("ValueError: mojolearn " + caller + ": y_proba must be finite")
    if check == 2:
        raise Error("ValueError: mojolearn " + caller + ": y_proba must lie in [0, 1]")
    if check == 3:
        res.notice(FN_NOTICE_USER, FN_SUM_WORDS)
    return value
