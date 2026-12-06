# SPDX-License-Identifier: Apache-2.0
"""THE CLASSIFICATION LABEL METRICS OF THE TYPED FUNCTION ENTRY (lane P3-F1B FN-METRICS-REST, 2026-12-06): the door
sequences of bindings/mcls_classify_door.mojo (accuracy_score, confusion_matrix, precision_score / recall_score /
f1_score) and bindings/metrics_exp_cls_door.mojo (the eleven classification metrics of _metrics_classification.py)
moved into core for core/metrics_fn_entry.mojo. ONE BODY: the label step is core/metrics_fn_labels.mojo (THE core
encoder), the programs are the doors' own (core/mcls_classify_run.mojo `cls_request_run`, `mc_sums_stages`,
`mc_count_tail`, `mc_confusion_weighted_stages`; the cluster table's CLUSTER_OP_CONFUSION / CLUSTER_OP_PRF two-phase
runs; the regression default table's MR_ACCURACY runs), the refusal words are the doors' (file:line at each op).
The Python doors keep their own sequence until the Python pass, which switches them here.

WARNINGS are the result word's bits (an adapter raises each with the door's words, listed in the op's schema row);
the doors' UndefinedMetricWarning / UserWarning texts are named at each bit below.

CARE: per call the label step (module note of core/metrics_fn_labels.mojo), one program run; nothing per row in
this file (every row pass is `fn_mapped`'s parallel one). No state.
"""
from std.memory import bitcast, unsafe_memcpy
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MEMBER_LABELS_TEXT
from core.metrics_program_plan import MetricProgramPlan
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.entry_table import EntryRef
from core.admitted_ids import admitted_narrow_i32
from core.metrics_reg_run import reg_check_weights
from core.mcls_classify_run import (
    cls_request_run, CLS_PRFS, CLS_JACCARD, CLS_BALANCED, CLS_MCC, CLS_MLCM, CLS_COUNT, CLS_KAPPA, CLS_CLR,
    CLS_REPORT, CLS_HEAD_WORDS, mc_sums_stages, mc_count_tail, mc_confusion_weighted_stages,
)
from core.metrics_cluster_table import (
    CLUSTER_OP_CONFUSION, CLUSTER_OP_PRF, cluster_load_run, cluster_loaded_run, cluster_free_run,
    cluster_confusion_run,
)
from core.metrics_entry_table import (
    metrics_accuracy_load_run, metrics_accuracy_run, metrics_accuracy_loaded_run, metrics_regression_free_run,
)
from core.metrics_fn_labels import (
    FnClasses, FnLab, FnPair, fn_pair, fn_selected, fn_order, fn_index_in, fn_compose, fn_mapped, fn_pair_codes,
    fn_pos_label, fn_list_text, fn_sized, fn_sized_text, fn_given_labels, fn_text_values, fn_refuse_multilabel,
    fn_i32_labels, FN_NONE, FN_INT32_MAX,
)
from core.metrics_fn_request import (
    FnWords, FnFloats, fn_route, fn_companion, fn_shape, fn_scalar, fn_zero_division, fn_zd_warns,
    FA_TRUE, FA_PRED, FA_WEIGHTS, FA_OUT0, FA_OUT1, FA_OUT2, FA_OUT3, FA_OUT4, FA_OUT5, FA_OUT6, FA_OUT7, FA_OUT8,
    FA_LABELS, FA_CLUSTER, FA_POS_TEXT, FA_NAMES, FA_R2,
    FI_N, FI_TRUE_DTYPE, FI_PRED_DTYPE, FI_POS, FI_FORM, FI_AVERAGE, FI_CHOICE, FI_POS_LENGTH, FI_LABELS_DTYPE,
    FI_LABELS_COUNT, FI_NAMES_COUNT, FI_NAMES_DTYPE, FI_TRUE_COLS, FI_PRED_COLS,
    FF_PARAM, FF_PARAM2,
    FN_AVG_NONE, FN_AVG_MICRO, FN_AVG_MACRO, FN_AVG_WEIGHTED, FN_AVG_SAMPLES, FN_AVG_BINARY,
    FN_ACCURACY, FN_CONFUSION, FN_PRECISION, FN_RECALL, FN_F1, FN_BALANCED_ACCURACY, FN_LIKELIHOOD_RATIOS,
    FN_REPORT, FN_KAPPA, FN_FBETA, FN_HAMMING, FN_JACCARD, FN_MATTHEWS, FN_MLCM, FN_PRFS, FN_ZERO_ONE,
)

comptime _NAN = bitcast[DType.float64](UInt64(0x7FF8000000000000))
#: The exp doors' zero_division words (`mx_zero_division_value`, metrics_exp_common_unpack.mojo:564-575).
comptime _ZD_TEXT = "zero_division must be 'warn', 0.0, 1.0 or np.nan"
#: The precision door's unweighted words (bindings/mcls_classify_door.mojo:603-607).
comptime _ZD_TEXT_01 = "zero_division must be 'warn', 0 or 1"
comptime _SAMPLES = ": average='samples' applies to multilabel targets, which are NOT IMPLEMENTED (metrics/NOT_IMPLEMENTED.tsv)"

#: Result-word warning bits shared by the set-wise ops.
#: precision / recall / F ill-defined (`_prf_warn`: "{Precision|Recall|F-score} is ill-defined and being set to 0.0 in
#: labels with no predicted/true samples. Use `zero_division` parameter to control this behavior.")
comptime FN_WARN_PRECISION = 1
comptime FN_WARN_RECALL = 2
comptime FN_WARN_FSCORE = 4
#: "Note that pos_label (set to {pos_label!r}) is ignored when average != 'binary' (got {average!r}). You may use
#: labels=[pos_label] to specify a single positive class." (UserWarning, `_set_wise_labels`)
comptime FN_WARN_POS_IGNORED = 4096


struct _Head(Movable):
    """The classification entry's result head (CLS_HEAD_WORDS raw arena words; the door's `_ClsHead`)."""
    var words: Array[UInt32, CLS_HEAD_WORDS]

    def __init__(out self):
        self.words = Array[UInt32, CLS_HEAD_WORDS](fill=UInt32(0))

    def address(mut self) -> Int:
        return Int(self.words.unsafe_ptr())

    def i32(self, at: Int) -> Int:
        return Int(bitcast[DType.int32](self.words[at]))

    def i64(self, at: Int) -> Int:
        return Int(bitcast[DType.int64](UInt64(self.words[at]) | (UInt64(self.words[at + 1]) << 32)))

    def f64(self, at: Int) -> Float64:
        return bitcast[DType.float64](UInt64(self.words[at]) | (UInt64(self.words[at + 1]) << 32))


def _run(a: FnWords, q: FnWords, program: Int, t: List[Int32], p: List[Int32], w: Int, labels: Int, k: Int, avg: Int,
         zd: Int, fmode: Int, b2: Float64, wm: Int, mut head: _Head, a0: Int, a1: Int, a2: Int, a3: Int) raises:
    """The door's `_cls_run` without its UNPACK: the classification program (core/mcls_classify_run.mojo
    `cls_request_run`, the body core/metrics_cls_entry.mojo runs) over host codes, on the column's program entry."""
    var n = q[FI_N]
    cls_request_run(fn_route(a, q), program, Int(t.unsafe_ptr()), Int(p.unsafe_ptr()), w, n, labels, k, avg, zd,
                    fmode, b2, wm, List[Int](), head.address(), a0, a1, a2, a3)
    _ = len(t)  # read through its address above
    _ = len(p)


def _pair(a: FnWords, q: FnWords, caller: String) raises -> FnPair:
    """`mx_pair` / `mc_pair` of the request (the multilabel refusals first, as `mx_refuse_multilabel`)."""
    fn_refuse_multilabel(q[FI_TRUE_COLS], "y_true", caller)
    fn_refuse_multilabel(q[FI_PRED_COLS], "y_pred", caller)
    return fn_pair(a[FA_TRUE], q[FI_TRUE_DTYPE], a[FA_PRED], q[FI_PRED_DTYPE], q[FI_N], a[FA_WEIGHTS], caller)


def _route_pair(a: FnWords, q: FnWords, caller: String, weighted: Bool) raises -> FnPair:
    """The precision / confusion doors' two pair forms: weighted `mc_pair(..., caller)` (its words name the caller),
    unweighted `mc_classification_pair` (bindings/mcls_classify_door.mojo:144-155: plain words, no weights; a 2-D
    label array is refused by `mc_label_list`'s rank rule, bindings/mcls_common_unpack.mojo:324-325)."""
    if weighted:
        return _pair(a, q, caller)
    if q[FI_TRUE_COLS] > 1:
        raise Error("y_true must be one-dimensional single-label data")
    if q[FI_PRED_COLS] > 1:
        raise Error("y_pred must be one-dimensional single-label data")
    return fn_pair(a[FA_TRUE], q[FI_TRUE_DTYPE], a[FA_PRED], q[FI_PRED_DTYPE], q[FI_N], 0, "")


def _present_codes(pair: FnPair, mut t: List[Int32], mut p: List[Int32]):
    """Both sides' rows as indices into `present` (the order `_sums(pair, pair.present)` takes)."""
    t = fn_mapped(pair.true.codes, pair.t_union)
    p = fn_mapped(pair.pred.codes, pair.p_union)


def _chosen(a: FnWords, q: FnWords, pair: FnPair) raises -> FnClasses:
    """`mx_selected(labels, kind, present)` of the request's `labels=`."""
    return fn_selected(a[FA_LABELS], q[FI_LABELS_DTYPE], q[FI_LABELS_COUNT], pair.kind_text(), pair.present)


def _pos(a: FnWords, q: FnWords) -> FnClasses:
    return fn_pos_label(q[FI_POS], a[FA_POS_TEXT], q[FI_POS_LENGTH])


def _pos_given(a: FnWords, q: FnWords) -> Bool:
    return a[FA_POS_TEXT] != 0 or q[FI_POS] != FN_NONE


def _pos_repr(a: FnWords, q: FnWords) -> String:
    """`repr(pos_label)` (None, an int, or a str's repr)."""
    if not _pos_given(a, q):
        return "None"
    return _pos(a, q).item_text(0, True)


def _average_repr(avg: Int) -> String:
    if avg == FN_AVG_MICRO:
        return "'micro'"
    if avg == FN_AVG_MACRO:
        return "'macro'"
    if avg == FN_AVG_WEIGHTED:
        return "'weighted'"
    if avg == FN_AVG_SAMPLES:
        return "'samples'"
    if avg == FN_AVG_BINARY:
        return "'binary'"
    return "None"


def _epi_avg(avg: Int) -> Int:
    """`_epi_codes`' AVG (metrics_exp_cls_door.mojo:173-183): 0 per label, 1 micro, 3 weighted, 2 the plain mean."""
    if avg == FN_AVG_NONE:
        return 0
    if avg == FN_AVG_MICRO:
        return 1
    if avg == FN_AVG_WEIGHTED:
        return 3
    return 2


def _set_wise(a: FnWords, q: FnWords, pair: FnPair, avg: Int, caller: String, mut warn: Int) raises -> FnClasses:
    """`_set_wise_labels` (bindings/metrics_exp_cls_door.mojo:191-219; bindings/mcls_classify_door.mojo:502-530 in
    the same words): 'samples' refused, 'binary' the one positive label, otherwise the chosen labels (a pos_label
    other than None / 1 warns: FN_WARN_POS_IGNORED). The average's spelling was checked by the schema."""
    if avg == FN_AVG_SAMPLES:
        raise Error("NotImplementedError: mojolearn " + caller + _SAMPLES)
    if avg == FN_AVG_BINARY:
        if pair.present.count() > 2:
            raise Error("Target is multiclass but average='binary'. Please choose another "
                        + "average setting, one of [None, 'micro', 'macro', 'weighted'].")
        var pos = _pos(a, q)
        if pos.text != pair.kind_text():
            raise Error("pos_label must use the same type as the targets")
        if pair.present.find(pos, 0) < 0 and pair.present.count() >= 2:
            raise Error("pos_label=" + pos.item_text(0, False) + " is not a valid label. It should be one of "
                        + fn_list_text(pair.present))
        return pos^
    # `pos_label not in (None, 1)`: True == 1, and a str never equals 1
    var quiet = not _pos_given(a, q) or (a[FA_POS_TEXT] == 0 and q[FI_POS] == 1)
    if not quiet:
        warn |= FN_WARN_POS_IGNORED
    return _chosen(a, q, pair)


def _per_label(a: FnWords, s: Int, slot: Int, k: Int, dtype: Int) -> Int:
    """An entry-sized per-label output (k values of `dtype`) at address `slot`, its shape answered as output `s`;
    its data address (0 when the call does not ask for it)."""
    if a[slot] == 0:
        return 0
    fn_shape(a, s, k, 0, 0, dtype)
    return fn_sized(a[slot], k, 4 if dtype == MEMBER_F32 or dtype == MEMBER_I32 else 8)


def _beta(f: FnFloats) raises -> Float64:
    """`_check_beta` (metrics_exp_cls_door.mojo:222-225): the schema refused a bool or a non-number."""
    var beta = f[FF_PARAM]
    if not (beta >= 0.0):
        raise Error("beta should be >=0 in the F-beta score")
    return beta


def _fmode(fb: Float64) -> Int:
    """`_fmode` (metrics_exp_cls_door.mojo:228-229): 0 for an infinite beta (inf - inf is NaN; a NaN beta was
    refused by `_beta`), 1 for beta 0, else 2."""
    return 0 if (fb - fb) != (fb - fb) else (1 if fb == 0 else 2)


# ---- precision_recall_fscore_support / fbeta_score (metrics_exp_cls_door.mojo:253-282)


def _prfs(a: FnWords, q: FnWords, f: FnFloats, fbeta_only: Bool) raises -> Int:
    var caller = String("precision_recall_fscore_support")
    var fb = _beta(f)
    var zd = fn_zero_division(f, True, _ZD_TEXT)
    var pair = _pair(a, q, caller)
    var avg = q[FI_AVERAGE]
    var warn = 0
    var chosen = _set_wise(a, q, pair, avg, caller, warn)
    var rank = List[Int32]()
    var order = fn_order(chosen, pair.present, rank)
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    var k = chosen.count()
    var weighted = pair.w != 0
    var a0 = 0
    var a1 = 0
    var a2 = 0
    var a3 = 0
    if avg == FN_AVG_NONE:
        if fbeta_only:
            a2 = _per_label(a, 0, FA_OUT4, k, MEMBER_F64)
        else:
            a0 = _per_label(a, 0, FA_OUT4, k, MEMBER_F64)
            a1 = _per_label(a, 1, FA_OUT5, k, MEMBER_F64)
            a2 = _per_label(a, 2, FA_OUT6, k, MEMBER_F64)
            a3 = _per_label(a, 3, FA_OUT7, k, MEMBER_F64 if weighted else MEMBER_I64)
    var head = _Head()
    _run(a, q, CLS_PRFS, t, p, pair.w, order.count(), k, _epi_avg(avg), zd, _fmode(fb), fb * fb, 0, head, a0, a1, a2,
         a3)
    if fn_zd_warns(f):
        # warn_for: fbeta_score's ("f-score",); precision_recall_fscore_support's default (all three; the schema
        # serves only that default)
        var bad = head.i32(0)
        warn |= (bad & 4) if fbeta_only else (bad & 7)
    if avg != FN_AVG_NONE:
        if fbeta_only:
            fn_scalar(a, FA_OUT0, head.f64(6))
        else:
            fn_scalar(a, FA_OUT0, head.f64(2))
            fn_scalar(a, FA_OUT1, head.f64(4))
            fn_scalar(a, FA_OUT2, head.f64(6))
    return warn


# ---- jaccard_score (metrics_exp_cls_door.mojo:285-307)

#: "Jaccard is ill-defined and being set to 0.0 in labels with no true or predicted samples. Use `zero_division`
#: parameter to control this behavior."
comptime FN_WARN_JACCARD = 1


def _jaccard(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    var caller = String("jaccard_score")
    var zd = fn_zero_division(f, True, _ZD_TEXT)
    var pair = _pair(a, q, caller)
    var avg = q[FI_AVERAGE]
    var warn = 0
    var chosen = _set_wise(a, q, pair, avg, caller, warn)
    var k = chosen.count()
    var rank = List[Int32]()
    var order = fn_order(chosen, pair.present, rank)
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    var scores = 0
    if avg == FN_AVG_NONE:
        scores = _per_label(a, 0, FA_OUT4, k, MEMBER_F64)
    var head = _Head()
    _run(a, q, CLS_JACCARD, t, p, pair.w, order.count(), k, _epi_avg(avg), zd, 0, 0.0, 0, head, scores, 0, 0, 0)
    if head.i32(0) != 0 and fn_zd_warns(f):
        warn |= FN_WARN_JACCARD
    if avg != FN_AVG_NONE:
        fn_scalar(a, FA_OUT0, head.f64(2))
    return warn


# ---- balanced_accuracy_score, matthews_corrcoef, hamming_loss, zero_one_loss (metrics_exp_cls_door.mojo:310-393)

#: "y_pred contains classes not in y_true" (UserWarning)
comptime FN_WARN_PRED_CLASSES = 1


def _present_run(a: FnWords, q: FnWords, caller: String, program: Int, zd: Int,
                 mut head: _Head) raises -> Tuple[Bool, Int]:
    """The pair over its present labels, one program (`_cm_count` / the balanced / matthews door bodies). Answers
    (whether the call is weighted, the present label count)."""
    var pair = _pair(a, q, caller)
    var t = List[Int32]()
    var p = List[Int32]()
    _present_codes(pair, t, p)
    var labels = pair.present.count()
    _run(a, q, program, t, p, pair.w, labels, labels, 0, zd, 0, 0.0, 0, head, 0, 0, 0, 0)
    return (pair.w != 0, labels)


def _balanced(a: FnWords, q: FnWords) raises -> Int:
    var head = _Head()
    var got = _present_run(a, q, "balanced_accuracy_score", CLS_BALANCED, 1 if q[FI_FORM] != 0 else 0, head)
    fn_scalar(a, FA_OUT0, head.f64(2))
    return FN_WARN_PRED_CLASSES if head.i32(1) != got[1] else 0


def _matthews(a: FnWords, q: FnWords) raises -> Int:
    var head = _Head()
    _ = _present_run(a, q, "matthews_corrcoef", CLS_MCC, 0, head)
    if head.i32(0) != 0:
        raise Error("math domain error")
    fn_scalar(a, FA_OUT0, head.f64(2))
    return 0


def _hamming(a: FnWords, q: FnWords) raises -> Int:
    var head = _Head()
    _ = _present_run(a, q, "hamming_loss", CLS_COUNT, 0, head)
    if head.i32(0) != 0:
        raise Error("ZeroDivisionError: float division by zero")
    fn_scalar(a, FA_OUT0, head.f64(6))
    return 0


def _zero_one(a: FnWords, q: FnWords) raises -> Int:
    """normalize (FI_FORM; a bool only: the schema). normalize=False answers the misclassified count: an integer
    (Python's int) unweighted, the weighted sum otherwise; both as the binary64 scalar."""
    var head = _Head()
    var weighted = _present_run(a, q, "zero_one_loss", CLS_COUNT, 0, head)[0]
    if q[FI_FORM] != 0:
        if head.i32(0) != 0:
            raise Error("ZeroDivisionError: " + ("float division by zero" if weighted else "division by zero"))
        fn_scalar(a, FA_OUT0, head.f64(6))
    elif weighted:
        fn_scalar(a, FA_OUT0, head.f64(4))
    else:
        fn_scalar(a, FA_OUT0, Float64(head.i32(10)))
    return 0


# ---- multilabel_confusion_matrix (metrics_exp_cls_door.mojo:339-356)


def _mlcm(a: FnWords, q: FnWords) raises -> Int:
    if q[FI_FORM] != 0:
        raise Error("NotImplementedError: mojolearn multilabel_confusion_matrix: samplewise=True applies to "
                    + "multilabel targets, which are NOT IMPLEMENTED")
    var pair = _pair(a, q, "multilabel_confusion_matrix")
    var chosen = _chosen(a, q, pair)
    var k = chosen.count()
    var rank = List[Int32]()
    var order = fn_order(chosen, pair.present, rank)
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    var weighted = pair.w != 0
    var matrix = 0
    if a[FA_OUT4] != 0:
        fn_shape(a, 0, k, 2, 2, MEMBER_F64 if weighted else MEMBER_I64)
        matrix = fn_sized(a[FA_OUT4], 4 * k, 8)
    var head = _Head()
    _run(a, q, CLS_MLCM, t, p, pair.w, order.count(), k, 0, 0, 0, 0.0, 0, head, matrix, 0, 0, 0)
    return 0


# ---- cohen_kappa_score (metrics_exp_cls_door.mojo:403-442)

#: "`y2` contains no labels that are present in both `y1` and `labels`." (UndefinedMetricWarning; the answer is
#: replace_undefined_by)
comptime FN_WARN_KAPPA_NO_COMMON = 1
#: "`y1`, `y2` and `labels` have only one label in common." (UndefinedMetricWarning; replace_undefined_by)
comptime FN_WARN_KAPPA_ONE_COMMON = 2


def _kappa(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """weights (FI_CHOICE: 0 None, 1 'linear', 2 'quadratic'; the schema refused other values in the door's words
    before any label is read), replace_undefined_by (FF_PARAM, a number)."""
    var wm = q[FI_CHOICE]
    var pair = _pair(a, q, "cohen_kappa_score")
    var chosen = _chosen(a, q, pair)
    var in_y1 = False
    for j in range(chosen.count()):  # small-loop(the chosen labels: one of y1's classes)
        if pair.true.classes.text == chosen.text and pair.true.classes.find(chosen, j) >= 0:
            in_y1 = True
            break
    if not in_y1:
        raise Error("At least one label in `labels` must be present in `y1` (even though "
                    + "`cohen_kappa_score` is otherwise agnostic to the order of `y1` and `y2`).")
    var k = chosen.count()
    if k > 4096:
        raise Error("mojolearn metrics: at most 4096 labels in a confusion matrix")
    # the codes in `chosen`'s order, -1 for a label outside it (`mx_codes`)
    var rank = fn_index_in(chosen, pair.present)
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    var head = _Head()
    _run(a, q, CLS_KAPPA, t, p, pair.w, k, k, 0, 0, 0, 0.0, wm, head, 0, 0, 0, 0)
    var flags = head.i32(0)
    if flags & 1:
        fn_scalar(a, FA_OUT0, f[FF_PARAM])
        return FN_WARN_KAPPA_NO_COMMON
    if flags & 2:
        fn_scalar(a, FA_OUT0, f[FF_PARAM])
        return FN_WARN_KAPPA_ONE_COMMON
    fn_scalar(a, FA_OUT0, head.f64(2))
    return 0


# ---- class_likelihood_ratios (metrics_exp_cls_door.mojo:453-517)

#: "No samples of the positive class are present in `y_true`." (both answers NaN)
comptime FN_WARN_CLR_NO_POSITIVE = 1
#: "`positive_likelihood_ratio` is ill-defined and set to `np.nan`." (LR+ is replace_undefined_by)
comptime FN_WARN_CLR_POS = 2
#: "`negative_likelihood_ratio` is ill-defined and set to `np.nan`." (LR- is replace_undefined_by)
comptime FN_WARN_CLR_NEG = 4


def _likelihood_ratios(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """replace_undefined_by (FF_PARAM, a number: np.nan or 1.0, the replacement of both ratios; a dict is refused by
    the schema in words naming the owed dict reading); the door's "replace_undefined_by must be np.nan, 1.0 or a
    dict" for any other number is checked here, after the pair, in the door's order."""
    var pair = _pair(a, q, "class_likelihood_ratios")
    if pair.present.count() > 2:
        raise Error("class_likelihood_ratios only supports binary classification problems, "
                    + "got targets of type: multiclass")
    var r_pos = f[FF_PARAM]
    var r_neg = f[FF_PARAM]
    if not (r_pos != r_pos or r_pos == 1.0):
        raise Error("replace_undefined_by must be np.nan, 1.0 or a dict")
    var chosen = _chosen(a, q, pair)
    if chosen.count() == 1:
        var unused = List[Int32]()
        chosen = fn_order(chosen, pair.present, unused)
    var k = chosen.count()
    if k > 4096:
        raise Error("mojolearn metrics: at most 4096 labels in a confusion matrix")
    if k != 2:
        raise Error("class_likelihood_ratios needs a 2 x 2 confusion matrix")
    var rank = fn_index_in(chosen, pair.present)
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    var head = _Head()
    _run(a, q, CLS_CLR, t, p, pair.w, k, k, 0, 0, 0, 0.0, 0, head, 0, 0, 0, 0)
    var flags = head.i32(0)
    if flags & 1:
        fn_scalar(a, FA_OUT0, _NAN)
        fn_scalar(a, FA_OUT1, _NAN)
        return FN_WARN_CLR_NO_POSITIVE
    var warn = 0
    var lr_pos = head.f64(2)
    var lr_neg = head.f64(4)
    if flags & 2:
        warn |= FN_WARN_CLR_POS
        lr_pos = r_pos
    if flags & 4:
        warn |= FN_WARN_CLR_NEG
        lr_neg = r_neg
    fn_scalar(a, FA_OUT0, lr_pos)
    fn_scalar(a, FA_OUT1, lr_neg)
    return warn


# ---- classification_report (metrics_exp_cls_door.mojo:531-633), output_dict=True

#: The report's warnings: `_prf_warn` of the per-label values (bits 0-2), of the accuracy / micro avg row (bits 3-5),
#: of the macro avg row (bits 6-8) and of the weighted avg row (bits 9-11), each (precision, recall, F-score).
comptime FN_REPORT_SHIFT_MICRO = 3
comptime FN_REPORT_SHIFT_MACRO = 6
comptime FN_REPORT_SHIFT_WEIGHTED = 9


def _report(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """Outputs: precision / recall / f1-score / support per row label (entry-sized 0-3, FA_OUT4 .. FA_OUT7), the row
    names (TEXT, entry-sized 4, FA_OUT8: target_names, or str(label)), accuracy (entry-sized 5, FA_OUT2: one value,
    or none when labels leave out a present label), micro avg (entry-sized 6, FA_OUT3: precision, recall, f1-score,
    support; only when there is no accuracy row), macro avg and weighted avg (entry-sized 7 / 8, FA_OUT0 / FA_OUT1:
    four values each).
    The support total of the average rows is the integer count (unweighted) or the weight total, as binary64."""
    if q[FI_FORM] == 0:
        raise Error("NotImplementedError: mojolearn core C API: classification_report(output_dict=False) answers "
                    + "formatted text, which the C library does not serve yet (owed: p3-f1b-RESULT.md SHARED NEED "
                    + "S8, a TEXT output, and the report's formatting in core); pass output_dict=True for the same "
                    + "values as named fields")
    var caller = String("precision_recall_fscore_support")
    fn_refuse_multilabel(q[FI_TRUE_COLS], "y_true", caller)
    fn_refuse_multilabel(q[FI_PRED_COLS], "y_pred", caller)
    # the door encodes both sides first (`mx_resident_lab`), then reads labels / target_names
    var pair = fn_pair(a[FA_TRUE], q[FI_TRUE_DTYPE], a[FA_PRED], q[FI_PRED_DTYPE], q[FI_N], 0, caller)
    var labels_given = a[FA_LABELS] != 0
    var chosen_raw = pair.present.copy()
    if labels_given:
        chosen_raw = fn_given_labels(a[FA_LABELS], q[FI_LABELS_DTYPE], q[FI_LABELS_COUNT], "labels")
    var micro_is_accuracy = True
    if labels_given:
        # `set(chosen).issuperset(present)`: every present label is among the chosen ones (a str never equals an int)
        var count = 0
        if chosen_raw.text == pair.present.text:
            var seen = List[Bool](length=max(pair.present.count(), 1), fill=False)
            for j in range(chosen_raw.count()):  # small-loop(the chosen labels: their places among the present)
                var at = pair.present.find(chosen_raw, j)
                if at >= 0 and not seen[at]:
                    seen[at] = True
                    count += 1
        micro_is_accuracy = count == pair.present.count()
    var names = FnClasses(True)
    if a[FA_NAMES] != 0:
        # `mx_str_list(target_names)`: TEXT values as given, numbers as str(number)
        if q[FI_NAMES_DTYPE] == MEMBER_LABELS_TEXT:
            names = fn_text_values(a[FA_NAMES], q[FI_NAMES_COUNT])
        else:
            var given = fn_given_labels(a[FA_NAMES], q[FI_NAMES_DTYPE], q[FI_NAMES_COUNT], "target_names")
            for i in range(given.count()):  # small-loop(the caller's target names)
                var s = given.item_text(i, False)
                names.append_text(Int(s.unsafe_ptr()), s.byte_length())
                _ = s^
        if names.count() != chosen_raw.count():
            raise Error("Number of classes, " + String(chosen_raw.count()) + ", does not match size of target_names, "
                        + String(names.count()) + ". Try specifying the labels parameter")
    var zd = fn_zero_division(f, True, _ZD_TEXT)
    if a[FA_WEIGHTS] != 0:
        # the pair's weights (`mx_resident_pair_of` -> `mx_pair_encoded`: refused after the encoding), the same
        # labels: no second encoding
        reg_check_weights(a[FA_WEIGHTS], q[FI_N], caller)
        pair.w = a[FA_WEIGHTS]
    var warn = 0
    var sel = fn_selected(a[FA_LABELS], q[FI_LABELS_DTYPE], q[FI_LABELS_COUNT], pair.kind_text(), pair.present)
    var rank = List[Int32]()
    var order = fn_order(sel, pair.present, rank)
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    var k = sel.count()
    var weighted = pair.w != 0
    if a[FA_NAMES] == 0:
        for i in range(k):  # small-loop(the report's row labels: str(label))
            var s = sel.item_text(i, False)
            names.append_text(Int(s.unsafe_ptr()), s.byte_length())
            _ = s^
    var ap = _per_label(a, 0, FA_OUT4, k, MEMBER_F64)
    var ar = _per_label(a, 1, FA_OUT5, k, MEMBER_F64)
    var af = _per_label(a, 2, FA_OUT6, k, MEMBER_F64)
    var asup = _per_label(a, 3, FA_OUT7, k, MEMBER_F64 if weighted else MEMBER_I64)
    var head = _Head()
    _run(a, q, CLS_REPORT, t, p, pair.w, order.count(), k, 0, zd, 2, 1.0, 0, head, ap, ar, af, asup)
    if a[FA_OUT8] != 0:
        fn_shape(a, 4, k, 0, 0, MEMBER_LABELS_TEXT)
        _ = fn_sized_text(a[FA_OUT8], names)
    var warns = fn_zd_warns(f)
    if warns:
        warn |= head.i32(0) & 7
    var total = head.f64(32) if weighted else Float64(head.i64(32))
    if micro_is_accuracy:
        if warns:
            warn |= (head.i32(8) & 7) << FN_REPORT_SHIFT_MICRO
        if a[FA_OUT2] != 0:
            fn_shape(a, 5, 1, 0, 0, MEMBER_F64)
            MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=fn_sized(a[FA_OUT2], 1, 8))[] = head.f64(10)
        if a[FA_OUT3] != 0:
            fn_shape(a, 6, 0, 0, 0, MEMBER_F64)
            _ = fn_sized(a[FA_OUT3], 0, 8)
    else:
        if warns:
            warn |= (head.i32(8) & 7) << FN_REPORT_SHIFT_MICRO
        if a[FA_OUT2] != 0:
            fn_shape(a, 5, 0, 0, 0, MEMBER_F64)
            _ = fn_sized(a[FA_OUT2], 0, 8)
        if a[FA_OUT3] != 0:
            fn_shape(a, 6, 4, 0, 0, MEMBER_F64)
            var row = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=fn_sized(a[FA_OUT3], 4, 8))
            row[0] = head.f64(8 + 2)
            row[1] = head.f64(8 + 4)
            row[2] = head.f64(8 + 6)
            row[3] = total
    var slots: List[Int] = [FA_OUT0, FA_OUT1]
    var shifts: List[Int] = [FN_REPORT_SHIFT_MACRO, FN_REPORT_SHIFT_WEIGHTED]
    for r in range(2):  # small-loop(2: the macro and weighted average rows): fixed
        var eo = 8 * (r + 2)
        if warns:
            warn |= (head.i32(eo) & 7) << shifts[r]
        if a[slots[r]] != 0:
            fn_shape(a, 7 + r, 4, 0, 0, MEMBER_F64)
            var row = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=fn_sized(a[slots[r]], 4, 8))
            row[0] = head.f64(eo + 2)
            row[1] = head.f64(eo + 4)
            row[2] = head.f64(eo + 6)
            row[3] = total
    return warn


# ---- accuracy_score (bindings/mcls_classify_door.mojo:190-253)


def fn_i32_pair(a: FnWords, q: FnWords, name_a: String, name_b: String, mut held_a: List[Int32],
                mut held_b: List[Int32]) raises -> Tuple[Int, Int]:
    """`_pair_1d(a, b, name_a, name_b, _as_i32_1d)`: both sides' int32 words, each side's checks in turn (the
    lengths were checked by the call surface in `mc_pair_check`'s words)."""
    var n = q[FI_N]
    var ta = fn_i32_labels(a[FA_TRUE], q[FI_TRUE_DTYPE], n, q[FI_TRUE_COLS], name_a, held_a)
    var pa = fn_i32_labels(a[FA_PRED], q[FI_PRED_DTYPE], n, q[FI_PRED_COLS], name_b, held_b)
    return (ta, pa)


def _accuracy(a: FnWords, q: FnWords) raises -> Int:
    """normalize (FI_FORM; a bool only: the schema). True: the R^2 table's MR_ACCURACY / MR_ACCURACY_WEIGHTED over
    the raw int32 labels (`metrics_accuracy_two_phase`'s body, core/metrics_entry_table.mojo); False: the COUNT
    program over the pair's present labels (`accuracy_count`), the integer count (unweighted, Python's int) or the
    weighted sum, as the binary64 scalar."""
    var n = q[FI_N]
    if q[FI_FORM] == 0:
        var pair = _pair(a, q, "accuracy_score")
        var t = List[Int32]()
        var p = List[Int32]()
        _present_codes(pair, t, p)
        var labels = pair.present.count()
        var weighted = pair.w != 0
        var plan = MetricProgramPlan()
        var s = mc_sums_stages(plan, n, labels, weighted)
        var out = mc_count_tail(plan, s, labels)
        var addresses: List[Int] = [Int(t.unsafe_ptr()), Int(p.unsafe_ptr())]
        var sizes: List[Int] = [n, n]
        if weighted:
            addresses.append(pair.w)
            sizes.append(n)
        var arena = metric_inputs_run(fn_route(a, q), plan, addresses, sizes)
        _ = len(t)  # copied into the program's arena above
        _ = len(p)
        fn_scalar(a, FA_OUT0, arena.f64(out + 2) if weighted else Float64(arena.i32(out + 1)))
        return 0
    var held_t = List[Int32]()
    var held_p = List[Int32]()
    var words = fn_i32_pair(a, q, "y_true", "y_pred", held_t, held_p)
    var weighted = a[FA_WEIGHTS] != 0
    if weighted:
        reg_check_weights(a[FA_WEIGHTS], n, "accuracy_score")
    var entry = fn_companion(a, FA_R2, "regression default table")
    var handle = metrics_accuracy_load_run(entry, weighted, words[0], words[1], a[FA_WEIGHTS], n)
    var value = 0.0
    if handle == 0:
        value = metrics_accuracy_run(entry, weighted, words[0], words[1], a[FA_WEIGHTS], n)
    else:
        try:
            value = metrics_accuracy_loaded_run(entry, handle, weighted, n)
        except error:
            metrics_regression_free_run(entry, handle)
            raise error^
        metrics_regression_free_run(entry, handle)
    _ = len(held_t)  # read through its address above
    _ = len(held_p)
    fn_scalar(a, FA_OUT0, value)
    return 0


# ---- confusion_matrix (bindings/mcls_classify_door.mojo:268-482)


def _confusion(a: FnWords, q: FnWords) raises -> Int:
    """normalize (FI_CHOICE: 0 None, 1 'true', 2 'pred', 3 'all'; the schema refused other values in the door's
    words). Unweighted: the cluster table's CLUSTER_OP_CONFUSION (int64 counts, or float32 ratios when normalized);
    weighted: the weighted confusion program (float64). The k x k matrix is entry-sized output 0 (FA_OUT4)."""
    var norm = q[FI_CHOICE]
    var n = q[FI_N]
    var weighted = a[FA_WEIGHTS] != 0
    var pair = _route_pair(a, q, "confusion_matrix", weighted)
    var chosen = _chosen(a, q, pair)
    var hit = False
    for j in range(chosen.count()):  # small-loop(the chosen labels: one of y_true's classes)
        if pair.true.classes.text == chosen.text and pair.true.classes.find(chosen, j) >= 0:
            hit = True
            break
    if not hit:
        raise Error("At least one label specified must be in y_true")
    var k = chosen.count()
    if k > 4096:
        raise Error("mojolearn metrics: at most 4096 labels in a confusion matrix" if weighted
                    else "confusion_matrix supports at most 4096 output labels")
    var rank = fn_index_in(chosen, pair.present)
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    if weighted:
        # `_confusion_weighted_run`: mode 1 'all', 2 'true', 3 'pred', 4 none
        var mode = 4 if norm == 0 else (2 if norm == 1 else (3 if norm == 2 else 1))
        var plan = MetricProgramPlan()
        var ia = plan.input(n)
        var ib = plan.input(n)
        var got = mc_confusion_weighted_stages(plan, ia, ib, n, k, mode)
        var addresses: List[Int] = [Int(t.unsafe_ptr()), Int(p.unsafe_ptr()), pair.w]
        var sizes: List[Int] = [n, n, n]
        var arena = metric_inputs_run(fn_route(a, q), plan, addresses, sizes)
        _ = len(t)  # copied into the program's arena above
        _ = len(p)
        if a[FA_OUT4] != 0:
            fn_shape(a, 0, k, k, 0, MEMBER_F64)
            var dst = fn_sized(a[FA_OUT4], k * k, 8)
            if k > 0:
                unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst),
                              src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=arena.base() + 4 * got[1]),
                              count=2 * k * k)
        return 0
    var entry = fn_companion(a, FA_CLUSTER, "cluster label-pair table")
    var dtype = MEMBER_I64 if norm == 0 else MEMBER_F32
    var held = List[UInt8]()
    var ra: Int
    if a[FA_OUT4] != 0:
        fn_shape(a, 0, k, k, 0, dtype)
        ra = fn_sized(a[FA_OUT4], k * k, 8 if norm == 0 else 4)
    else:
        held = List[UInt8](length=max(k * k * 8, 8), fill=UInt8(0))
        ra = Int(held.unsafe_ptr())
    var ta = Int(t.unsafe_ptr())
    var pa = Int(p.unsafe_ptr())
    var handle = cluster_load_run(entry, CLUSTER_OP_CONFUSION, ta, pa, n, k, norm, ra, 0)
    if handle == 0:
        _ = cluster_confusion_run(entry, ta, pa, n, k, norm, ra)
    else:
        try:
            _ = cluster_loaded_run(entry, handle, ra, 0, 0)
        except error:
            cluster_free_run(entry, handle)
            raise error^
        cluster_free_run(entry, handle)
    _ = len(t)  # read through its address above
    _ = len(p)
    _ = len(held)
    return 0


# ---- precision_score / recall_score / f1_score (bindings/mcls_classify_door.mojo:485-734)

#: "{Precision|Recall|F-score} is ill-defined and being set to 0.0 due to zero denominator; use zero_division to
#: control this behavior." (the unweighted route's words, `_prf_pack`); the weighted route warns with FN_WARN_*
#: of `_prfs` ("... in labels with no predicted/true samples. ..."): bit 8 marks the unweighted words.
comptime FN_WARN_PRF_DENOMINATOR = 8


def _prf_selected(a: FnWords, q: FnWords, pair: FnPair, binary: Bool, mut positive: Int) raises -> FnClasses:
    """`_prf_order`'s selected labels (bindings/mcls_classify_door.mojo:686-702): average='binary' the observed
    labels with pos_label appended when not observed (`positive` its index), else `mc_selected(labels, ...)`."""
    positive = 0
    if not binary:
        return _chosen(a, q, pair)
    if pair.present.count() > 2:
        raise Error("average='binary' requires at most two observed classes")
    var pos = _pos(a, q)
    if pos.text != pair.kind_text():
        raise Error("pos_label must use the same type as the targets")
    var at = pair.present.find(pos, 0)
    if at < 0 and pair.present.count() == 2:
        raise Error("pos_label is not a valid observed label")
    var selected = pair.present.copy()
    if at < 0:
        selected.append_from(pos, 0)
        positive = selected.count() - 1
    else:
        positive = at
    return selected^


def _prf(a: FnWords, q: FnWords, f: FnFloats, metric: Int) raises -> Int:
    """metric 0 precision, 1 recall, 2 F1. average (FI_AVERAGE), zero_division ('warn', 0, 1; np.nan only with
    sample_weight, as the door's two routes take it). Outputs: the scalar (FA_OUT0) or, average=None, the per-label
    values (entry-sized 0, FA_OUT4: float32 unweighted, float64 weighted, as the door's two routes answer)."""
    var avg = q[FI_AVERAGE]
    var n = q[FI_N]
    var names: List[String] = ["Precision", "Recall", "F-score"]
    if a[FA_WEIGHTS] != 0:
        # `_prf_weighted`: precision_recall_fscore_support(beta=1.0, warn_for=(names[metric],), ...)[metric]
        var caller = String("precision_recall_fscore_support")
        var zd = fn_zero_division(f, True, _ZD_TEXT)
        var pair = _pair(a, q, caller)
        var warn = 0
        var chosen = _set_wise(a, q, pair, avg, caller, warn)
        var rank = List[Int32]()
        var order = fn_order(chosen, pair.present, rank)
        var t = List[Int32]()
        var p = List[Int32]()
        fn_pair_codes(pair, rank, t, p)
        var k = chosen.count()
        var arrays: List[Int] = [0, 0, 0]
        if avg == FN_AVG_NONE:
            arrays[metric] = _per_label(a, 0, FA_OUT4, k, MEMBER_F64)
        var head = _Head()
        _run(a, q, CLS_PRFS, t, p, pair.w, order.count(), k, _epi_avg(avg), zd, 2, 1.0, 0, head, arrays[0], arrays[1],
             arrays[2], 0)
        if fn_zd_warns(f):
            var bit = 1 if metric == 0 else (2 if metric == 1 else 4)
            warn |= head.i32(0) & bit
        if avg != FN_AVG_NONE:
            fn_scalar(a, FA_OUT0, head.f64(2 + 2 * metric))
        return warn
    # `_prf`: the unweighted route (the cluster table's CLUSTER_OP_PRF, float32 words)
    if avg == FN_AVG_SAMPLES:
        raise Error("NotImplementedError: mojolearn precision_recall_fscore_support" + _SAMPLES)
    var warns = fn_zd_warns(f)
    var zero = fn_zero_division(f, False, _ZD_TEXT_01)
    var pair = _route_pair(a, q, "precision_recall_fscore_support", False)
    # `_prf_order` (bindings/mcls_classify_door.mojo:680-707); code: 1 binary, 2 micro, 3 macro, 4 weighted, 0 None
    var code = 0 if avg == FN_AVG_NONE else (1 if avg == FN_AVG_BINARY else (2 if avg == FN_AVG_MICRO else (
        3 if avg == FN_AVG_MACRO else 4)))
    var positive = 0
    var selected = _prf_selected(a, q, pair, code == 1, positive)
    var selected_count = selected.count()
    var rank = List[Int32]()
    var all_labels = fn_order(selected, pair.present, rank)
    if all_labels.count() > 715827882:
        raise Error("classification metrics exceed the native class-index bound")
    var t = List[Int32]()
    var p = List[Int32]()
    fn_pair_codes(pair, rank, t, p)
    var width = selected_count if avg == FN_AVG_NONE else 1
    var words = List[Float32](length=3 * width + 3, fill=Float32(0.0))
    var entry = fn_companion(a, FA_CLUSTER, "cluster label-pair table")
    var ta = Int(t.unsafe_ptr())
    var pa = Int(p.unsafe_ptr())
    var oa = Int(words.unsafe_ptr())
    var handle = cluster_load_run(entry, CLUSTER_OP_PRF, ta, pa, n, all_labels.count(), code, positive, zero,
                                  selected_count)
    try:
        _ = cluster_loaded_run(entry, handle, oa, 0, 0)
    except error:
        cluster_free_run(entry, handle)
        raise error^
    cluster_free_run(entry, handle)
    _ = len(t)  # read through its address above
    _ = len(p)
    var warn = 0
    if warns and words[3 * width + metric] != 0:
        warn = FN_WARN_PRF_DENOMINATOR
    if avg == FN_AVG_NONE:
        var dst = _per_label(a, 0, FA_OUT4, width, MEMBER_F32)
        if dst != 0 and width > 0:
            unsafe_memcpy(dest=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=dst),
                          src=words.unsafe_ptr() + metric * width, count=width)
    else:
        fn_scalar(a, FA_OUT0, Float64(words[metric * width]))
    _ = len(words)
    return warn


def metrics_fn_cls(op: Int, a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """One classification label metric (module note); answers the result word (its warning bits)."""
    if op == FN_ACCURACY:
        return _accuracy(a, q)
    if op == FN_CONFUSION:
        return _confusion(a, q)
    if op == FN_PRECISION:
        return _prf(a, q, f, 0)
    if op == FN_RECALL:
        return _prf(a, q, f, 1)
    if op == FN_F1:
        return _prf(a, q, f, 2)
    if op == FN_BALANCED_ACCURACY:
        return _balanced(a, q)
    if op == FN_LIKELIHOOD_RATIOS:
        return _likelihood_ratios(a, q, f)
    if op == FN_REPORT:
        return _report(a, q, f)
    if op == FN_KAPPA:
        return _kappa(a, q, f)
    if op == FN_FBETA:
        return _prfs(a, q, f, True)
    if op == FN_HAMMING:
        return _hamming(a, q)
    if op == FN_JACCARD:
        return _jaccard(a, q, f)
    if op == FN_MATTHEWS:
        return _matthews(a, q)
    if op == FN_MLCM:
        return _mlcm(a, q)
    if op == FN_PRFS:
        return _prfs(a, q, f, False)
    if op == FN_ZERO_ONE:
        return _zero_one(a, q)
    raise Error("RuntimeError: metrics function entry: " + String(op) + " is not a classification label metric")
