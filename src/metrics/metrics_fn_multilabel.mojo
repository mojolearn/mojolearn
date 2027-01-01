# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""MULTILABEL TARGETS OF THE PUBLIC METRICS: what stands between a request whose y has several columns and the programs of
metrics/mcls_multilabel_run.mojo. scikit-learn 1.9.1's rules (behaviour read; utils/multiclass.py `type_of_target`,
metrics/_classification.py `_check_targets`, `_check_set_wise_labels`, `multilabel_confusion_matrix`,
`_one_hot_encoding_multiclass_target`, metrics/_base.py `_average_binary_score`):

  - a matrix of at most two whole numbers is 'multilabel-indicator'; of more it is 'multiclass-multioutput', which no metric
    supports; beside a vector it is a mix, which none can handle;
  - a cell that is not 0 holds the label for the counts (precision, recall, F, Jaccard, the confusion matrices); accuracy and
    the Hamming loss compare the numbers themselves; log loss, the Brier score and the D^2 scores read them as they are; ROC
    AUC and average precision take the positive label 1;
  - `labels` are column numbers, scored in their order; the probability metrics refuse them for such targets.

THE CELLS ARE LABELS: a side's n x k numbers go through THE label step of every metric (metrics/metrics_fn_lent.mojo
`fn_lab_of`), host or lent on the device, and reach the program through a class table.

CARE: once per call: the label step of each side and one program. No state."""
from std.memory import bitcast
from core.arena_prog_run import MetricKeptInputs, MetricRoute
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I64
from metrics.mcls_multilabel_run import (
    ML_BRIER, ML_D2_BRIER, ML_D2_LOG, ML_MICRO, ML_NONE, ML_SAMPLES, ML_WEIGHTED, MlCount, MlSetScores, ml_confusion_run,
    ml_count_run, ml_proba_run, ml_rank_run, ml_set_averages_run,
)
from metrics.mcls_ranking_run import ROC_ONE_CLASS_WORDS
from metrics.metric_lent import metric_check_weights
from metrics.metrics_fn_kept import fn_code_input, fn_kept_buffer, fn_kept_open
from metrics.metrics_fn_labels import (
    FnClasses, FnLab, FN_INT32_MAX, fn_curve_pos, fn_flag_table, fn_given_labels, fn_label_cols, fn_missing, fn_refuse_rank2,
    fn_union,
)
from metrics.metrics_fn_lent import fn_lab_number_of, fn_lab_of
from metrics.metrics_fn_out import FnOut, FN_NOTICE_UNDEFINED_METRIC, FN_NOTICE_USER
from metrics.metrics_fn_request import (
    FnAsk, FnWords, fn_route, FA_LABELS, FA_PRED, FA_TRUE, FA_WEIGHTS, FI_COLS, FI_LABELS_COUNT, FI_LABELS_DTYPE,
    FI_LABELS_RANK, FI_N, FI_PRED_COLS, FI_PRED_DTYPE, FI_PRED_RANK, FI_PRED_ROWS, FI_TRUE_COLS, FI_TRUE_DTYPE,
)

#: scikit-learn's warning of probabilities whose rows do not sum to one (`_validate_multiclass_probabilistic_prediction`).
comptime FN_SUM_WORDS = "The y_prob values do not sum to one. Make sure to pass probabilities."
#: scikit-learn's warning of a precision-recall curve without a positive (`precision_recall_curve`).
comptime FN_NO_POSITIVE_WORDS = "No positive class found in y_true, recall is set to one for all thresholds."


@always_inline
def fn_true_multilabel(q: FnWords) -> Bool:
    """y_true has several columns."""
    var ask = FnAsk(q, q)
    return fn_label_cols(ask.word(FI_TRUE_COLS), ask.word(FI_TRUE_DTYPE)) > 1


@always_inline
def fn_pair_multilabel(q: FnWords) -> Bool:
    """y_true or y_pred has several columns."""
    var ask = FnAsk(q, q)
    return fn_true_multilabel(q) or fn_label_cols(ask.word(FI_PRED_COLS), ask.word(FI_PRED_DTYPE)) > 1


def _type_words(lab: FnLab, cols: Int, continuous: Bool) -> String:
    """`type_of_target` of a side."""
    if continuous:
        return String("continuous-multioutput") if cols > 1 else String("continuous")
    if cols > 1:
        return String("multilabel-indicator") if lab.classes.count() <= 2 and not lab.classes.text else String(
            "multiclass-multioutput")
    return String("binary") if lab.classes.count() <= 2 else String("multiclass")


def _held_table(classes: FnClasses) -> List[Int32]:
    """0 for the label 0, 1 for another: whether a cell holds the label. (A float side's classes are order keys, of which 0's
    is 0: metrics/metrics_fn_labels.mojo `fn_float_key`.)"""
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
    var ask = FnAsk(a, q)
    var n = ask.word(FI_N)
    var td = ask.word(FI_TRUE_DTYPE)
    var pd = ask.word(FI_PRED_DTYPE)
    var kt = fn_label_cols(ask.word(FI_TRUE_COLS), td)
    var kp = fn_label_cols(ask.word(FI_PRED_COLS), pd)
    if ask.word(FI_PRED_ROWS) != n:
        raise Error("ValueError: mojolearn " + caller + ": y_true and y_pred lengths differ")
    if n * max(kt, kp) > FN_INT32_MAX:
        raise Error("ValueError: mojolearn " + caller + ": at most INT32_MAX rows times labels")
    # a float side makes both sides numbers compared as floats, as NumPy compares them
    var floats = td == MEMBER_F32 or td == MEMBER_F64 or pd == MEMBER_F32 or pd == MEMBER_F64
    var t_continuous = False
    var p_continuous = False
    var true: FnLab
    var pred: FnLab
    if floats:
        true = fn_lab_number_of(a, q, FA_TRUE, n * max(kt, 1), "y_true", t_continuous)
        pred = fn_lab_number_of(a, q, FA_PRED, n * max(kp, 1), "y_pred", p_continuous)
    else:
        true = fn_lab_of(a, q, FA_TRUE, n * max(kt, 1), "y_true")
        pred = fn_lab_of(a, q, FA_PRED, n * max(kp, 1), "y_pred")
    var type_true = _type_words(true, kt, t_continuous)
    var type_pred = _type_words(pred, kp, p_continuous)
    if type_true != type_pred:
        raise Error("ValueError: Classification metrics can't handle a mix of " + type_true + " and " + type_pred
                    + " targets")
    if type_true != "multilabel-indicator":
        raise Error("ValueError: " + type_true + " is not supported")
    if kt != kp:
        raise Error("ValueError: Multi-label binary indicator input with different numbers of labels")
    if ask.at(FA_WEIGHTS) != 0:
        metric_check_weights(ask.at(FA_WEIGHTS), n, caller)
    return FnMlPair(true^, pred^, n, kt)


def fn_refuse_pair_multilabel(a: FnWords, q: FnWords, caller: String) raises:
    """The metrics of labels in one column (balanced accuracy, Matthews, Cohen's kappa, the likelihood ratios, the confusion
    matrix): a side of several columns is refused by its target type, in scikit-learn's words."""
    if not fn_pair_multilabel(q):
        return
    _ = fn_ml_pair(a, q, caller)  # (a mix, a multi-output side: its own refusals)
    if caller == "class_likelihood_ratios":
        raise Error("ValueError: class_likelihood_ratios only supports binary classification problems, got targets of "
                    + "type: multilabel-indicator")
    raise Error("ValueError: multilabel-indicator is not supported")


def fn_refuse_true_format(a: FnWords, q: FnWords) raises:
    """The curves of a binary y_true: one of several columns is refused by its target type, in the words of scikit-learn's
    `confusion_matrix_at_thresholds`."""
    if not fn_true_multilabel(q):
        return
    var ask = FnAsk(a, q)
    var dtype = ask.word(FI_TRUE_DTYPE)
    var cols = ask.word(FI_TRUE_COLS)
    var words = ask.word(FI_N) * cols
    if words > FN_INT32_MAX:
        raise Error("ValueError: mojolearn metrics: at most INT32_MAX rows times labels")
    var continuous = False
    var kind: String
    if dtype == MEMBER_F32 or dtype == MEMBER_F64:
        var lab = fn_lab_number_of(a, q, FA_TRUE, words, "y_true", continuous)
        kind = _type_words(lab, cols, continuous)
    else:
        var lab = fn_lab_of(a, q, FA_TRUE, words, "y_true")
        kind = _type_words(lab, cols, False)
    raise Error("ValueError: " + kind + " format is not supported")


def fn_refuse_true_columns(q: FnWords) raises:
    """A y_true of several columns where scikit-learn reads one (`column_or_1d`), in its words."""
    if fn_true_multilabel(q):
        var ask = FnAsk(q, q)
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(ask.word(FI_N)) + ", "
                    + String(ask.word(FI_TRUE_COLS)) + ") instead.")


def fn_ml_selected(a: FnWords, q: FnWords, k: Int) raises -> List[Int32]:
    """`labels` as the columns that are scored, in their order, one twice when it is named twice; empty for None."""
    var ask = FnAsk(a, q)
    var picks = List[Int32]()
    if ask.at(FA_LABELS) == 0:
        return picks^
    fn_refuse_rank2(ask.word(FI_LABELS_RANK), ask.word(FI_LABELS_DTYPE), "labels")
    var given = fn_given_labels(ask.at(FA_LABELS), ask.word(FI_LABELS_DTYPE), ask.word(FI_LABELS_COUNT), "labels")
    if given.text:
        raise Error("TypeError: labels must use the same type as the targets")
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


struct _Sides(Movable):
    """Both sides' codes and the weights as a program reads them: kept inside a caller-held scope, lent on the device, or
    mapped here (metrics/metrics_fn_kept.mojo). `t` / `p`: the addresses; the holder names it after the run."""
    var kept: MetricKeptInputs
    var mapped_true: List[Int32]
    var mapped_pred: List[Int32]
    var t: Int
    var p: Int

    def __init__(out self, ask: FnAsk, route: MetricRoute, pair: FnMlPair, var t_table: List[Int32],
                 var p_table: List[Int32]) raises:
        self.kept = MetricKeptInputs()
        self.mapped_true = List[Int32]()
        self.mapped_pred = List[Int32]()
        self.t = 0
        self.p = 0
        var keeping = fn_kept_open(route)
        self.t = fn_code_input(route, keeping, ask.at(FA_TRUE), ask.word(FI_TRUE_DTYPE), pair.true, t_table^, self.kept,
                               self.mapped_true)
        self.p = fn_code_input(route, keeping, ask.at(FA_PRED), ask.word(FI_PRED_DTYPE), pair.pred, p_table^, self.kept,
                               self.mapped_pred)
        fn_kept_buffer(route, keeping, ask.at(FA_WEIGHTS), pair.n, self.kept)

    def held(self) -> Int:
        """Named after the run: the words the run read through their addresses."""
        return len(self.mapped_true) + len(self.mapped_pred) + len(self.kept.slots)


def fn_ml_set(a: FnWords, q: FnWords, pair: FnMlPair, jaccard: Bool, which: Int, averages: List[Int],
              selected: List[Int32], zd: Int, fmode: Int, b2: Float64) raises -> List[MlSetScores]:
    """`ml_set_averages_run` over the request's sides. `averages`: FN_AVG_*, whose codes are ML_*'s."""
    var ask = FnAsk(a, q)
    var route = fn_route(a, q)
    var sides = _Sides(ask, route, pair, _held_table(pair.true.classes), _held_table(pair.pred.classes))
    var got = ml_set_averages_run(route.with_kept(sides.kept), jaccard, which, averages, sides.t, sides.p,
                                  ask.at(FA_WEIGHTS), pair.n, pair.k, selected, zd, fmode, b2)
    _ = sides.held()
    _ = len(pair.true.codes)
    _ = len(pair.pred.codes)
    return got^


def fn_ml_count(a: FnWords, q: FnWords, caller: String, by_row: Bool) raises -> MlCount:
    """accuracy_score's and zero_one_loss's rows (`by_row`) or hamming_loss's cells: `ml_count_run` over the request's sides,
    each number coded by its place among both sides' numbers."""
    var ask = FnAsk(a, q)
    var pair = fn_ml_pair(a, q, caller)
    var t_table = List[Int32]()
    var p_table = List[Int32]()
    var values = fn_union(pair.true.classes, pair.pred.classes, t_table, p_table).count()
    var route = fn_route(a, q)
    var sides = _Sides(ask, route, pair, t_table^, p_table^)
    var got = ml_count_run(route.with_kept(sides.kept), by_row, sides.t, sides.p, ask.at(FA_WEIGHTS), pair.n, pair.k, values)
    _ = sides.held()
    _ = len(pair.true.codes)
    _ = len(pair.pred.codes)
    return got


def fn_ml_confusion(a: FnWords, q: FnWords, caller: String, samplewise: Bool, mut res: FnOut) raises:
    """multilabel_confusion_matrix of multilabel targets as the field "matrix": one 2 x 2 matrix a scored label, or a row."""
    var ask = FnAsk(a, q)
    var pair = fn_ml_pair(a, q, caller)
    var selected = fn_ml_selected(a, q, pair.k)
    var matrices = pair.n if samplewise else (len(selected) if len(selected) > 0 else pair.k)
    var w = ask.at(FA_WEIGHTS)
    var matrix = res.cube("matrix", MEMBER_F64 if w != 0 else MEMBER_I64, matrices, 2, 2)
    var route = fn_route(a, q)
    var sides = _Sides(ask, route, pair, _held_table(pair.true.classes), _held_table(pair.pred.classes))
    ml_confusion_run(route.with_kept(sides.kept), samplewise, sides.t, sides.p, w, pair.n, pair.k, selected, matrix)
    _ = sides.held()
    _ = len(pair.true.codes)
    _ = len(pair.pred.codes)


def fn_ml_rank(a: FnWords, q: FnWords, precision: Bool, avg: Int, max_fpr: Float64, mut res: FnOut) raises:
    """roc_auc_score or average_precision_score (`precision`) of a request whose y_true has several columns, as the field
    "score": a float, or with average=None (`avg` FN_AVG_*) one a label; the warnings of the labels without a score of their
    own. The caller checked the scores (n rows, finite) and the weights."""
    var ask = FnAsk(a, q)
    var n = ask.word(FI_N)
    var k = ask.word(FI_TRUE_COLS)
    if n * k > FN_INT32_MAX:
        raise Error("ValueError: mojolearn metrics: at most INT32_MAX rows times labels")
    var lab = fn_lab_of(a, q, FA_TRUE, n * k, "y_true")
    if lab.classes.count() > 2:
        raise Error("ValueError: multiclass-multioutput format is not supported")
    if ask.word(FI_COLS) != k:
        raise Error("ValueError: y_true and y_score have different shape")
    if not precision:
        _ = fn_curve_pos(lab.classes, False, 0, 0, 0)  # (its refusal: numbers that are not 0 and 1, or -1 and 1)
    var other = Float64(0.0)  # (the number of a cell that is not 1: average='weighted' sums the numbers of a column)
    for c in range(lab.classes.count()):  # small-loop(the targets' numbers: at most two)
        if lab.classes.ints[c] != 1:
            other = Float64(lab.classes.ints[c])
    var one = FnClasses(False)
    one.append_int(1)
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var y = fn_code_input(route, keeping, ask.at(FA_TRUE), ask.word(FI_TRUE_DTYPE), lab, fn_flag_table(lab.classes, one),
                          kept, mapped)
    fn_kept_buffer(route, keeping, ask.at(FA_PRED), n * k, kept)
    fn_kept_buffer(route, keeping, ask.at(FA_WEIGHTS), n, kept)
    var got = ml_rank_run(route.with_kept(kept), precision, avg, y, ask.at(FA_PRED), ask.at(FA_WEIGHTS), n, k, max_fpr,
                          False, other, List[Int32]())
    _ = len(mapped)  # read through its address above
    _ = len(kept.slots)
    _ = len(lab.codes)
    for _ in range(got.undefined):  # small-loop(the labels without a score of their own: one warning each)
        if precision:
            res.notice(FN_NOTICE_USER, FN_NO_POSITIVE_WORDS)
        else:
            res.notice(FN_NOTICE_UNDEFINED_METRIC, ROC_ONE_CLASS_WORDS)
    if avg == ML_NONE:
        res.f64_values("score", got.per, 0, k)
    else:
        res.f64("score", got.value)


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


def _ml_labels_refusal(ask: FnAsk, classes: FnClasses) raises:
    """`labels` beside multilabel targets, which the reference's LabelBinarizer never takes: the first of its refusals."""
    fn_refuse_rank2(ask.word(FI_LABELS_RANK), ask.word(FI_LABELS_DTYPE), "labels")
    var given = fn_given_labels(ask.at(FA_LABELS), ask.word(FI_LABELS_DTYPE), ask.word(FI_LABELS_COUNT), "labels")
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
    var ask = FnAsk(a, q)
    var n = ask.word(FI_N)
    var k = ask.word(FI_TRUE_COLS)
    var cols = max(ask.word(FI_COLS), 1)
    var one_column = ask.word(FI_PRED_RANK) == 1 or cols == 1
    var dtype = ask.word(FI_PRED_DTYPE)
    if ask.at(FA_PRED) == 0 or (dtype != MEMBER_F32 and dtype != MEMBER_F64):
        raise Error("TypeError: mojolearn " + caller + ": y_proba must have dtype float32 or float64")
    if ask.word(FI_PRED_ROWS) != n:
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
    if ask.at(FA_LABELS) != 0:
        _ml_labels_refusal(ask, lab.classes)
    if lab.classes.count() > 2:
        raise Error("ValueError: Multioutput target data is not supported with label binarization")
    # (one column stands for the two of a pair, as it does for two classes)
    var width = 2 if one_column else cols
    if width != k:
        raise Error("ValueError: y_true and y_prob contain different number of classes: " + String(k) + " vs "
                    + String(width) + ". Please provide the true labels explicitly through the labels argument.")
    var w = ask.at(FA_WEIGHTS)
    if w != 0:
        metric_check_weights(w, n, caller)
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    # the cells' numbers are the classes themselves, the smaller the code 0 (one number alone: every code is 0)
    var places: List[Int32] = [Int32(0), Int32(1)]
    var low = Float64(lab.classes.ints[0])
    var high = Float64(lab.classes.ints[lab.classes.count() - 1])
    var y_at = fn_code_input(route, keeping, ask.at(FA_TRUE), ask.word(FI_TRUE_DTYPE), lab, places^, kept, mapped)
    fn_kept_buffer(route, keeping, ask.at(FA_PRED), n if one_column else n * k, kept)
    fn_kept_buffer(route, keeping, w, n, kept)
    var check = 0
    var half = k < 3 if half_word == 2 else half_word != 0
    var value = ml_proba_run(route.with_kept(kept), metric, y_at, ask.at(FA_PRED), w, n, k, one_column, normalize, half,
                             low, high, check)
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
