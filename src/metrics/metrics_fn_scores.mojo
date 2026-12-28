# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SCORE AND PROBABILITY LABEL METRICS OF THE TYPED FUNCTION ENTRY (lane P3-F1B FN-METRICS-REST, 2026-12-06;
audit-p3-f1b): the door sequences of bindings/mcls_ranking_door.mojo (roc_auc_score, precision_recall_curve),
bindings/metrics_exp_curve_door.mojo (average_precision_score, top_k_accuracy_score) and
bindings/metrics_exp_rank_door.mojo (brier_score_loss, d2_brier_score, d2_log_loss_score, hinge_loss) moved into core
for core/metrics_fn_entry.mojo. ONE BODY: the labels through core/metrics_fn_labels.mojo; the programs are the
doors' (core/mcls_ranking_run.mojo `mc_roc_binary_stages`, `mc_roc_ovr_stages`, `roc_ovr_micro_run_slot`,
`roc_ovo_run_slot`, `mc_fold_auc_value`; core/metrics_exp_curve_run.mojo `curve_request_run`;
core/metrics_exp_rank_run.mojo `rank_request_run`; the cluster table's CLUSTER_OP_ROC_AUC / CLUSTER_OP_PR_CURVE
two-phase runs), except precision_recall_curve's options program, which only its door built (bindings/
mcls_ranking_door.mojo `_pr_options`): it is built HERE (`pr_options_stages`, the same stage records in the same
order); the door switches to it in the Python pass and its copy is deleted then (a second builder until that pass:
the brief's rule for a door-only sequence, AGENTS.md "The order").

TWO ROUTES, THEIR OWN WORDS (audit-p3-f1b): roc_auc_score and precision_recall_curve read y_score on two routes with
two sets of words (`_binary_scores`: "binary ranking scores ..."; `_scores`: "mojolearn <caller>: y_score ...").
The call surface hands y_score over as given (any numeric dtype cast once to float32, its own row count, its rank and
the CALLER's dtype: THE ONE LIST "dtype_pack writes the caller's dtype", "rank_pack") and each route refuses here in
its words and order (dtype, rank, rows, finiteness: one parallel scan, `host_all_finite_f32`, the doors' scan).

OUTPUTS: roc_auc_score, precision_recall_curve, average_precision_score, top_k_accuracy_score, d2_brier_score and
d2_log_loss_score MINT their RESULT (core/metrics_fn_out.mojo: Python's float or array, the curves in the route's
dtype, every warning a NOTICE in its class and words), as brier_score_loss does; hinge_loss answers one float (`values`).

CARE: per call the label step, one program or table run, one finiteness scan where the door scans; nothing per row
in this file. No state.
"""
from std.memory import bitcast, unsafe_memcpy
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MEMBER_LABELS_TEXT
from core.host_finite_scan import host_all_finite_f32
from core.metrics_program_plan import MetricProgramPlan
from core.arena_prog_run import metric_inputs_run, MetricRoute, MetricKeptInputs
from metrics.metrics_fn_kept import fn_kept_open, fn_kept_buffer, fn_code_input  # THE KEPT INPUTS (`_coded`)
from metrics.slot_ops import MS_ROC_AUC, MS_PR_CURVE
from metrics.mcls_common_run import MC_NONE
from metrics.mcls_ranking_run import (
    mc_roc_binary_stages, mc_roc_ovr_stages, mc_fold_auc_value, roc_ovr_micro_run_slot, roc_ovo_run_slot,
    RocOvo, ROC_OVO_ROWS, ROC_OVO_LABEL, _CO_PR, _CO_EMPTY, _CO_ZERO_CLASS,
)
from metrics.metrics_cluster_table import cluster_roc_auc_run, cluster_pr_curve_run, cluster_slots_run
from metrics.metrics_exp_curve_run import (
    curve_request_run, top_k_threshold, top_k_reads_scores, CV_AP_BINARY, CV_AP_MICRO, CV_AP_OVR, CV_TOP_K,
    CV_RESULT_ZERO_DIVISION,
)
from metrics.metrics_exp_rank_run import rank_request_run, RK_BRIER, RK_D2_LOG, RK_D2_BRIER, RK_HINGE
from metrics.metric_lent import CurveLent, metric_check_weights
from metrics.metric_side_run import side_all_finite
# lane w911: arrays lent on the device
from metrics.metrics_fn_lent import fn_answers_there, fn_codes_home, fn_lab_of, fn_unit_range
from metrics.metrics_fn_labels import (
    FnClasses, FnLab, fn_refuse_multilabel, fn_label_cols, fn_refuse_rank2, fn_selected, fn_index_in,
    fn_mapped, fn_pos_label, fn_binary_set, fn_flag_table, fn_list_text, fn_sorted, fn_is_sorted, fn_missing,
    FN_INT32_MAX, fn_curve_pos,
)
from metrics.metrics_fn_request import (
    FnAsk, FnWords, FnFloats, fn_route, fn_companion, fn_scalar, fn_column, fn_shape_text,
    FA_TRUE, FA_PRED, FA_WEIGHTS, FA_OUT0, FA_LABELS, FA_POS_TEXT, FA_CLUSTER,
    FI_N, FI_TRUE_DTYPE, FI_PRED_DTYPE, FI_POS, FI_FORM, FI_COLS, FI_AVERAGE, FI_CHOICE, FI_POS_LENGTH,
    FI_POS_GIVEN, FI_LABELS_DTYPE, FI_LABELS_COUNT, FI_K, FI_TRUE_COLS, FI_PRED_ROWS, FI_TRUE_RANK, FI_PRED_RANK, FI_LABELS_RANK,
    FF_PARAM, FF_PARAM2, FF_ZD, FF_ZD_NUMBER,
    FN_AVG_NONE, FN_AVG_MICRO, FN_AVG_MACRO, FN_AVG_WEIGHTED, FN_AVG_SAMPLES,
    FN_ROC_AUC, FN_PR_CURVE, FN_AVERAGE_PRECISION, FN_TOP_K, FN_BRIER, FN_D2_BRIER, FN_D2_LOG_LOSS, FN_HINGE,
)
from metrics.metrics_fn_out import FnOut, FN_NOTICE_USER, FN_NOTICE_UNDEFINED_METRIC
from metrics.metrics_fn_text import fn_py_repr
from metrics.mcls_multilabel_run import ml_rank_run, ML_BRIER, ML_D2_BRIER, ML_D2_LOG, ML_SAMPLES
from metrics.metrics_fn_multilabel import (
    fn_ml_proba, fn_ml_rank, fn_true_multilabel, FN_NO_POSITIVE_WORDS, FN_SUM_WORDS,
)

comptime _NAN = bitcast[DType.float64](UInt64(0x7FF8000000000000))
comptime _ROC_ONE_CLASS = "Only one class is present in y_true. ROC AUC score is not defined in that case."
comptime _ROWS_MSG = "ValueError: Target scores need to be probabilities for multiclass roc_auc, i.e. they should sum up to 1.0 over classes"


def _targets(a: FnWords, q: FnWords, caller: String) raises -> FnLab:
    """`mx_targets` / `mc_targets`: the multilabel refusal, then y_true's rank rule and encoding (`mx_encode` /
    `mc_labels`: an (n, 1) column is refused as one-dimensional data)."""
    var ask = FnAsk(a, q)
    fn_refuse_multilabel(fn_label_cols(ask.word(FI_TRUE_COLS), ask.word(FI_TRUE_DTYPE)), "y_true", caller)
    fn_refuse_rank2(ask.word(FI_TRUE_RANK), ask.word(FI_TRUE_DTYPE), "y_true")
    return fn_lab_of(a, q, FA_TRUE, ask.word(FI_N), "y_true")


def _binary_labels(a: FnWords, q: FnWords) raises -> FnLab:
    """`_binary_labels` (bindings/mcls_ranking_door.mojo:122-127): `mc_labels` (its rank rule, no multilabel
    refusal), at most two observed classes."""
    var ask = FnAsk(a, q)
    fn_refuse_rank2(ask.word(FI_TRUE_RANK), ask.word(FI_TRUE_DTYPE), "y_true")
    var lab = fn_lab_of(a, q, FA_TRUE, ask.word(FI_N), "y_true")
    if lab.classes.count() > 2:
        raise Error("ValueError: binary ranking metrics support at most two observed classes")
    return lab^


def _labels(a: FnWords, q: FnWords, text: Bool, present: FnClasses) raises -> FnClasses:
    """`mx_selected(labels, kind, present)` / `mc_selected`, with `labels`' own rank rule first."""
    var ask = FnAsk(a, q)
    if ask.at(FA_LABELS) != 0:
        fn_refuse_rank2(ask.word(FI_LABELS_RANK), ask.word(FI_LABELS_DTYPE), "labels")
    return fn_selected(ask.at(FA_LABELS), ask.word(FI_LABELS_DTYPE), ask.word(FI_LABELS_COUNT), text, present)


def _pos(a: FnWords, q: FnWords) -> FnClasses:
    var ask = FnAsk(a, q)
    return fn_pos_label(ask.word(FI_POS), ask.at(FA_POS_TEXT), ask.word(FI_POS_LENGTH))


def _pos_none(a: FnWords, q: FnWords) -> Bool:
    var ask = FnAsk(a, q)
    return ask.at(FA_POS_TEXT) == 0 and ask.word(FI_POS_GIVEN) == 0


def _fpr_text(f: FnFloats) -> String:
    """`repr(max_fpr)` / `str(max_fpr)`: the schema's int form marks FF_PARAM2 3.0 (an int prints without a point),
    the float form 1.0."""
    if f[unsafe_offset=FF_PARAM2] == 3.0:
        return String(Int(f[unsafe_offset=FF_PARAM]))
    return fn_py_repr(f[unsafe_offset=FF_PARAM])


def _weights(a: FnWords, n: Int, caller: String) raises -> Int:
    """`mx_weights` / `mc_weights`: the refusals of the given weights (`_reg_weights`); their address (0: none)."""
    var w = a[unsafe_offset=FA_WEIGHTS]
    if w != 0:
        metric_check_weights(w, n, caller)
    return w


struct _Coded(Movable):
    """One call's code input (`_coded`) and what it keeps: the kept inputs (`kept`), the host-mapped codes when the
    side is not kept (`mapped`), the address the program or table entry reads as the codes (`at`) and whether this
    call can keep anything (`keeping`, `fn_kept_open`'s answer)."""
    var kept: MetricKeptInputs
    var mapped: List[Int32]
    var at: Int
    var keeping: Bool

    def __init__(out self, keeping: Bool):
        self.kept = MetricKeptInputs()
        self.mapped = List[Int32]()
        self.at = 0
        self.keeping = keeping


def _coded(a: FnWords, q: FnWords, route: MetricRoute, lab: FnLab, var table: List[Int32]) raises -> _Coded:
    """y_true's codes through `table` (`mx_map_eq`'s flags: `fn_flag_table`; `mx_codes`' indices: `_code_table`) as
    the program reads them (metrics/metrics_fn_kept.mojo `fn_code_input`): kept inside a caller-held scope, else one
    parallel row pass on the host, as before. Once per call; the caller keeps `lab` alive through the run."""
    var c = _Coded(fn_kept_open(route))
    c.at = fn_code_input(route, c.keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab, table^, c.kept, c.mapped)
    return c^


def _code_table(lab: FnLab, order: FnClasses, strict: Bool) raises -> List[Int32]:
    """`mx_codes(lab, order, strict)`'s class table: each class's index in `order` (-1 outside it), mapped over the rows
    by `fn_code_input` (the host, or the program inside a caller-held scope); `strict` raises the gather's KeyError
    with the first row whose class is outside `order` (refusal path only: its row scan runs only then)."""
    var table = fn_index_in(order, lab.classes)
    if strict:
        var missing = False
        for c in range(len(table)):  # small-loop(the classes: one outside the order?)
            if lab.classes.count() > c and table[c] < 0:
                missing = True
        if missing:
            var codes = fn_codes_home(lab) if lab.slot >= 0 else lab.codes.copy()  # refusal only
            for r in range(lab.n):  # refusal only: the first row outside the order, as the gather reports it
                var c = Int(codes[r])
                if table[c] < 0:
                    raise Error("KeyError: " + lab.classes.item_text(c, True))
    return table^


def _scores_finite(a: FnWords, q: FnWords, words: Int) raises -> Bool:
    """The host scan of y_score, or for a y_score lent on the device (lane w911) the store's scan of its slot."""
    if a[unsafe_offset=FA_PRED] < 0:
        return side_all_finite(fn_route(a, q), a[unsafe_offset=FA_PRED], words)
    return host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[unsafe_offset=FA_PRED]), words)


def _scores(a: FnWords, q: FnWords, caller: String, name: String, ndim: Int) raises:
    """`mx_scores` / `_scores` (metrics_exp_common_unpack.mojo:535-561, mcls_ranking_door.mojo:80-101) on the
    surface's float32 cast: the caller's dtype (float32 / float64), the rank rule (`ndim` 1 takes a vector or an
    (n, 1) column, 2 a matrix, -1 any), the row count, finiteness, in that order and in those words. Only the routes
    whose schema rows hand the checks to the entry call it (roc_auc_score's options, precision_recall_curve's
    options); the others' words are their schema rows' (one route each)."""
    var dtype = q[unsafe_offset=FI_PRED_DTYPE]
    if dtype != MEMBER_F32 and dtype != MEMBER_F64:
        raise Error("TypeError: mojolearn " + caller + ": " + name + " must have dtype float32 or float64")
    var rank = q[unsafe_offset=FI_PRED_RANK]
    var nd = 1 if (rank == 2 and q[unsafe_offset=FI_COLS] == 1 and ndim == 1) else rank
    if ndim >= 0 and nd != ndim:
        raise Error("ValueError: mojolearn " + caller + ": " + name + " must be " + String(ndim) + "-D, got shape "
                    + fn_shape_text(q, q[unsafe_offset=FI_PRED_ROWS], FI_PRED_RANK, FI_COLS))
    if q[unsafe_offset=FI_PRED_ROWS] != q[unsafe_offset=FI_N]:
        raise Error("ValueError: mojolearn " + caller + ": " + name + " has " + String(q[unsafe_offset=FI_PRED_ROWS]) + " rows for "
                    + String(q[unsafe_offset=FI_N]) + " samples")
    if not _scores_finite(a, q, q[unsafe_offset=FI_PRED_ROWS] * max(q[unsafe_offset=FI_COLS], 1)):
        raise Error("ValueError: mojolearn " + caller + ": " + name + " must be finite")


def _binary_scores(a: FnWords, q: FnWords, n: Int) raises:
    """`_binary_scores` (bindings/mcls_ranking_door.mojo:104-119): float32 / float64, one-dimensional with y_true's
    length (an (n, 1) column is refused here), finite, the INT32 bound; in those words."""
    var dtype = q[unsafe_offset=FI_PRED_DTYPE]
    if dtype != MEMBER_F32 and dtype != MEMBER_F64:
        raise Error("TypeError: binary ranking scores must have dtype float32 or float64")
    if q[unsafe_offset=FI_PRED_RANK] != 1 or q[unsafe_offset=FI_PRED_ROWS] != n:
        raise Error("ValueError: binary ranking scores must be one-dimensional with the same length as y_true")
    if not _scores_finite(a, q, n):
        raise Error("ValueError: binary ranking scores must be finite")
    if n > FN_INT32_MAX:
        raise Error("ValueError: binary ranking metrics exceed the native Int32 indexing bound")


def _score_dims(q: FnWords, caller: String, name: String, ndim: Int) raises:
    """`mx_scores`' rank rule on a route whose dtype, rows and finiteness the schema row refused (one route each):
    `ndim` 1 takes a vector or an (n, 1) column, 2 a matrix (an (n, 1) column included)."""
    var rank = q[unsafe_offset=FI_PRED_RANK]
    var cols = q[unsafe_offset=FI_COLS]
    var nd = 1 if (rank == 2 and cols == 1 and ndim == 1) else rank
    if rank == 0:
        nd = 2 if cols > 1 else 1  # a surface without rank_pack: the old reading
    if ndim >= 0 and nd != ndim:
        raise Error("ValueError: mojolearn " + caller + ": " + name + " must be " + String(ndim) + "-D, got shape "
                    + fn_shape_text(q, q[unsafe_offset=FI_N], FI_PRED_RANK, FI_COLS))


def _two_d(q: FnWords) -> Bool:
    """The scores were given as a matrix (`s.ndim == 2`; an (n, 1) column is one)."""
    if q[unsafe_offset=FI_PRED_RANK] == 0:
        return q[unsafe_offset=FI_COLS] > 1  # a surface without rank_pack: the old reading
    return q[unsafe_offset=FI_PRED_RANK] == 2


def _put_score(mut res: FnOut, value: Float64):
    """A float answer (Python's float, whatever `average`)."""
    res.f64("score", value)


def _zero_division_word(word: Int) raises:
    if word == CV_RESULT_ZERO_DIVISION:
        raise Error("ZeroDivisionError: float division by zero")


# ---- roc_auc_score (bindings/mcls_ranking_door.mojo:209-501)


def _roc_default(a: FnWords, q: FnWords) raises -> Int:
    """`_roc_auc`'s default call: `_binary_labels`, `_binary_scores`, the cluster table's CLUSTER_OP_ROC_AUC (a
    float32 answer widened)."""
    var n = q[unsafe_offset=FI_N]
    var lab = _binary_labels(a, q)
    _binary_scores(a, q, n)
    if lab.classes.count() != 2:
        raise Error("ValueError: roc_auc_score requires both positive and negative classes")
    var pos = FnClasses(lab.classes.text)
    pos.append_from(lab.classes, 1)
    var route = fn_route(a, q)
    var flags = _coded(a, q, route, lab, fn_flag_table(lab.classes, pos))
    fn_kept_buffer(route, flags.keeping, a[unsafe_offset=FA_PRED], n, flags.kept)
    var result: Array[Float32, 1] = [Float32(0.0)]
    var entry = fn_companion(a, FA_CLUSTER, "cluster label-pair table")
    var value: Float64
    if flags.kept.active():
        # THE KEPT INPUTS (2026-12-17): the device-input form of CLUSTER_OP_ROC_AUC (MS_ROC_AUC: the same kernel on
        # the same words), the flags mapped on the device from the kept codes
        var values = List[Float64]()
        var addrs: List[Int] = [flags.at, a[unsafe_offset=FA_PRED]]
        var ints: List[Int] = [n]
        _ = cluster_slots_run(entry, MS_ROC_AUC, flags.kept, addrs, ints, List[Float64](), List[Int](), values)
        value = values[0]
    else:
        # care-classical (2026-12-08): the one-call CLUSTER_OP_ROC_AUC (the two-phase form is the Python door's GIL
        # window; a C call holds none: no heap handle, one entry call, the same body and copies).
        cluster_roc_auc_run(entry, flags.at, a[unsafe_offset=FA_PRED], n, Int(result.unsafe_ptr()))
        value = Float64(result[0])
    _ = len(flags.mapped)  # read through its address above
    _ = len(lab.codes)
    var res = FnOut()
    res.f64("score", value)
    _ = result
    return res.mint()


def _multilabel_rank(a: FnWords, q: FnWords, precision: Bool, avg: Int, max_fpr: Float64, caller: String) raises -> Int:
    """roc_auc_score or average_precision_score (`precision`) of a y_true of several columns, its scores checked."""
    _ = _weights(a, FnAsk(a, q).word(FI_N), caller)  # its refusals
    var res = FnOut()
    fn_ml_rank(a, q, precision, avg, max_fpr, res)
    return res.mint()


def _roc_auc(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """average (FI_AVERAGE: None 0, micro 1, macro 2, weighted 3, samples 4), max_fpr (FF_PARAM; FF_PARAM2 1.0 when
    given), multi_class (FI_CHOICE: 0 'raise', 1 'ovr', 2 'ovo'; FF_ZD 1.0 for another str), labels. The door's
    default call (macro, raise, no labels, no weights, max_fpr None or 1, a 1-D y_score) takes the cluster table;
    every other call `_roc_options`. "score": a float, or with ovr and average=None the k per-class floats; one
    NOTICE per class (or class pair) without both labels."""
    var avg = q[unsafe_offset=FI_AVERAGE]
    var has_fpr = f[unsafe_offset=FF_PARAM2] != 0.0
    var max_fpr = f[unsafe_offset=FF_PARAM]
    var full = not has_fpr or max_fpr == 1.0
    var raise_mode = q[unsafe_offset=FI_CHOICE] == 0 and f[unsafe_offset=FF_ZD] == 0.0
    if fn_true_multilabel(q):
        # (multi_class and labels are for multiclass targets, and max_fpr for these too: scikit-learn's `roc_auc_score`)
        if has_fpr and not (max_fpr > 0 and max_fpr <= 1):
            raise Error("ValueError: Expected max_fpr in range (0, 1], got: " + _fpr_text(f))
        if f[unsafe_offset=FF_ZD_NUMBER] != 0.0:
            raise Error("ValueError: average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
        _scores(a, q, "roc_auc_score", "y_score", 2)
        return _multilabel_rank(a, q, False, avg, max_fpr if has_fpr else 1.0, "roc_auc_score")
    if avg == FN_AVG_MACRO and raise_mode and a[unsafe_offset=FA_LABELS] == 0 and a[unsafe_offset=FA_WEIGHTS] == 0 and full and not _two_d(q):
        return _roc_default(a, q)
    # `_roc_options`: y_true (`mc_targets`), then the multiclass test on y_score's shape, max_fpr
    var n = q[unsafe_offset=FI_N]
    var lab = _targets(a, q, "roc_auc_score")
    var k = q[unsafe_offset=FI_COLS]
    var multiclass = lab.classes.count() > 2 or (_two_d(q) and k > 2)
    if has_fpr and not (max_fpr > 0 and max_fpr <= 1):
        raise Error("ValueError: Expected max_fpr in range (0, 1], got: " + _fpr_text(f))
    var res = FnOut()
    # another average (not None and none of the spellings) is marked in FF_ZD_NUMBER by the schema
    var avg_other = f[unsafe_offset=FF_ZD_NUMBER] != 0.0
    if not multiclass:
        # `_roc_binary` (bindings/mcls_ranking_door.mojo:209-220): its average words first
        if avg_other:
            raise Error("ValueError: average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
        if lab.classes.count() != 2:
            res.notice(FN_NOTICE_UNDEFINED_METRIC, _ROC_ONE_CLASS)
            _put_score(res, _NAN)
            return res.mint()
        _scores(a, q, "roc_auc_score", "y_score", 1)
        var w = _weights(a, n, "roc_auc_score")
        var pos = FnClasses(lab.classes.text)
        pos.append_from(lab.classes, 1)
        var binary_route = fn_route(a, q)
        var flags = _coded(a, q, binary_route, lab, fn_flag_table(lab.classes, pos))  # THE KEPT INPUTS (`_coded`)
        fn_kept_buffer(binary_route, flags.keeping, a[unsafe_offset=FA_PRED], n, flags.kept)
        fn_kept_buffer(binary_route, flags.keeping, w, n, flags.kept)
        var partial = has_fpr and max_fpr != 1
        var mf = max_fpr if partial else 0.0
        var plan = MetricProgramPlan()
        var got_off = mc_roc_binary_stages(plan, n, w != 0, partial, mf)
        var addresses: List[Int] = [a[unsafe_offset=FA_PRED], flags.at]
        var sizes: List[Int] = [n, n]
        if w != 0:
            addresses.append(w)
            sizes.append(n)
        var arena = metric_inputs_run(binary_route.with_kept(flags.kept), plan, addresses, sizes)
        _ = len(flags.mapped)  # copied into the program's arena above
        _ = len(flags.kept.slots)  # the run reads it through the route above
        _ = len(lab.codes)
        var got = mc_fold_auc_value(arena, got_off, partial, mf)
        if not got.defined:
            res.notice(FN_NOTICE_UNDEFINED_METRIC, _ROC_ONE_CLASS)
            _put_score(res, _NAN)
            return res.mint()
        _put_score(res, got.value)
        return res.mint()
    if has_fpr and max_fpr != 1:
        raise Error("ValueError: Partial AUC computation not available in multiclass setting, 'max_fpr' must be "
                    + "set to `None`, received `max_fpr=" + _fpr_text(f) + "` instead")
    var choice = q[unsafe_offset=FI_CHOICE]
    if (choice != 1 and choice != 2) or f[unsafe_offset=FF_ZD] != 0.0:
        raise Error("ValueError: multi_class must be in ('ovo', 'ovr')")
    var ovo = choice == 2
    if ovo and avg_other:
        raise Error("ValueError: average must be one of ('macro', 'weighted', None) for multiclass problems")
    if not ovo and avg_other:
        raise Error("ValueError: average must be one of ('micro', 'macro', 'weighted', None) for multiclass problems")
    if ovo and (avg == FN_AVG_MICRO or avg == FN_AVG_SAMPLES):
        raise Error("ValueError: average must be one of ('macro', 'weighted', None) for multiclass problems")
    if not ovo and avg == FN_AVG_SAMPLES:
        raise Error("ValueError: average must be one of ('micro', 'macro', 'weighted', None) for multiclass problems")
    if avg == FN_AVG_NONE and ovo:
        raise Error("NotImplementedError: average=None is not implemented for multi_class='ovo'.")
    if ovo and a[unsafe_offset=FA_WEIGHTS] != 0:
        raise Error("ValueError: sample_weight is not supported for multiclass one-vs-one ROC AUC, "
                    + "'sample_weight' must be None in this case.")
    _scores(a, q, "roc_auc_score", "y_score", 2)
    var present = lab.classes.copy()
    var classes = present.copy()
    if a[unsafe_offset=FA_LABELS] != 0:
        classes = _labels(a, q, present.text, present)
        if not ovo:
            if not fn_is_sorted(classes):
                raise Error("ValueError: Parameter 'labels' must be ordered")
            if fn_missing(present, classes):
                raise Error("ValueError: 'y_true' contains labels not in parameter 'labels'")
    if classes.count() != k:
        raise Error("ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'")
    var route = fn_route(a, q)
    if ovo:
        var codes = _coded(a, q, route, lab, fn_index_in(classes, lab.classes))  # THE KEPT INPUTS (`_coded`)
        fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n * k, codes.kept)
        var got = roc_ovo_run_slot(route.with_kept(codes.kept), a[unsafe_offset=FA_PRED], codes.at, -1, n, k,
                                   avg == FN_AVG_WEIGHTED)
        _ = len(codes.mapped)  # read through its address above
        _ = len(codes.kept.slots)
        _ = len(lab.codes)
        if got.status == ROC_OVO_ROWS:
            raise Error(_ROWS_MSG)
        if got.status == ROC_OVO_LABEL:
            raise Error("ValueError: mojolearn roc_auc_score: a y_true label is not among the classes")
        for _ in range(got.undefined):  # small-loop(the one-class pair directions: one warning each)
            res.notice(FN_NOTICE_UNDEFINED_METRIC, _ROC_ONE_CLASS)
        _put_score(res, got.value)
        return res.mint()
    var w = _weights(a, n, "roc_auc_score")
    var codes = _coded(a, q, route, lab, fn_index_in(classes, lab.classes))  # THE KEPT INPUTS (`_coded`)
    fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n * k, codes.kept)
    fn_kept_buffer(route, codes.keeping, w, n, codes.kept)
    if avg == FN_AVG_MICRO:
        var got = roc_ovr_micro_run_slot(route.with_kept(codes.kept), a[unsafe_offset=FA_PRED], n * k, codes.at, n, -1, w,
                                         n if w != 0 else -1, n, k)
        _ = len(codes.mapped)  # read through its address above
        _ = len(codes.kept.slots)
        _ = len(lab.codes)
        if not got.rows_ok:
            raise Error(_ROWS_MSG)
        if not got.auc.defined:
            res.notice(FN_NOTICE_UNDEFINED_METRIC, _ROC_ONE_CLASS)
            _put_score(res, _NAN)
            return res.mint()
        _put_score(res, got.auc.value)
        return res.mint()
    var plan = MetricProgramPlan()
    var slots = mc_roc_ovr_stages(plan, n, k, w != 0, avg != FN_AVG_NONE, avg == FN_AVG_WEIGHTED)
    var addresses: List[Int] = [a[unsafe_offset=FA_PRED], codes.at]
    var sizes: List[Int] = [n * k, n]
    if w != 0:
        addresses.append(w)
        sizes.append(n)
    var arena = metric_inputs_run(route.with_kept(codes.kept), plan, addresses, sizes)
    _ = len(codes.mapped)  # copied into the program's arena above
    _ = len(codes.kept.slots)
    _ = len(lab.codes)
    if arena.i32(slots.rows) != 0:
        raise Error(_ROWS_MSG)
    for c in range(k):  # small-loop(the classes: one warning each without both labels)
        if arena.i32(slots.fl + c) == 1:
            res.notice(FN_NOTICE_UNDEFINED_METRIC, _ROC_ONE_CLASS)
    if avg == FN_AVG_NONE:
        res.copy_in("score", MEMBER_F64, arena.base() + 4 * slots.sc, k)
        _ = arena^
    else:
        _put_score(res, arena.f64(slots.res))
    return res.mint()


# ---- precision_recall_curve (bindings/mcls_ranking_door.mojo:507-655)


def pr_options_stages(mut plan: MetricProgramPlan, n: Int, weighted: Bool, drop: Bool,
                      mut curves: CurveLent) raises -> Tuple[Int, Int]:
    """`_pr_options`' program (bindings/mcls_ranking_door.mojo:524-541, the same stage records in the same order:
    the door switches to this builder in the Python pass) over its inputs: the scores (n), the positive flags (n
    int32) and, weighted, the weights (n). (the 6-word head, the 6 (n + 1) output words: precision, recall,
    thresholds as binary64 rows of n + 1)."""
    var s_off = plan.input(n)
    var p_off = plan.input(n)
    var w_off = MC_NONE
    if weighted:
        w_off = plan.input(n)
    var order = plan.scratch(n)
    var cnt = plan.scratch(1)
    var fps = plan.scratch(2 * n)
    var tps = plan.scratch(2 * n)
    var thr = plan.scratch(n)
    plan.stage_op("bin_curve", 1, [s_off, 1, p_off, w_off, n, order, fps, tps, thr, cnt, MC_NONE, 0, 0, 0])
    var head = plan.want(plan.alloc(6), 6, -1, 1)
    var res = plan.alloc(6 * (n + 1))
    for b in range(3):  # driver-loop: over the three output arrays
        curves.want(plan, res + 2 * b * (n + 1), 2 * (n + 1), head)
    plan.stage_op("curve_out", 1, [_CO_PR, n, fps, tps, thr, cnt, 1 if drop else 0, res, head])
    return (head, res)


def _pr_curve(a: FnWords, q: FnWords) raises -> Int:
    """pos_label (int / bool / str / None), drop_intermediate (FI_FORM; a bool only: the schema), sample_weight.
    "precision", "recall", "thresholds": float32 on the default route, float64 on the options route (as the door's
    two routes answer), on both routes for every call (a positive class of zero weight: recall one, with its NOTICE)."""
    var n = q[unsafe_offset=FI_N]
    var caller = String("precision_recall_curve")
    var drop = q[unsafe_offset=FI_FORM] != 0
    var res = FnOut()
    if drop or a[unsafe_offset=FA_WEIGHTS] != 0:
        # `_pr_options`: `mc_targets`, the multiclass and pos_label rules, `_scores(ndim 1)`, the weights
        var lab = _targets(a, q, caller)
        if lab.classes.count() > 2 and _pos_none(a, q):
            raise Error("ValueError: multiclass format is not supported")
        # THE pos_label rule of the binary curves (lane w550-a6: one body, metrics/metrics_fn_labels.mojo)
        var pos = fn_curve_pos(lab.classes, not _pos_none(a, q), q[unsafe_offset=FI_POS], a[unsafe_offset=FA_POS_TEXT], q[unsafe_offset=FI_POS_LENGTH])
        _scores(a, q, caller, "y_score", 1)
        var w = _weights(a, n, caller)
        var options_route = fn_route(a, q)
        var flags = _coded(a, q, options_route, lab, fn_flag_table(lab.classes, pos))  # THE KEPT INPUTS (`_coded`)
        fn_kept_buffer(options_route, flags.keeping, a[unsafe_offset=FA_PRED], n, flags.kept)
        fn_kept_buffer(options_route, flags.keeping, w, n, flags.kept)
        var plan = MetricProgramPlan()
        var curves = CurveLent(fn_answers_there(a, lab))  # lane w928: given an array on the device, the rows stay there
        var got = pr_options_stages(plan, n, w != 0, drop, curves)
        var addresses: List[Int] = [a[unsafe_offset=FA_PRED], flags.at]
        var sizes: List[Int] = [n, n]
        if w != 0:
            addresses.append(w)
            sizes.append(n)
        var arena = metric_inputs_run(options_route.with_kept(flags.kept), plan, addresses, sizes)
        _ = len(flags.mapped)  # copied into the program's arena above
        _ = len(flags.kept.slots)
        _ = len(lab.codes)
        var head = got[0]
        var outs = got[1]
        var m = arena.i32(head)
        var status = arena.i32(head + 1)
        if status == _CO_EMPTY:
            raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
        if arena.f64(head + 4) == 0:
            res.notice(FN_NOTICE_USER, FN_NO_POSITIVE_WORDS)
        # (a positive class of zero weight keeps its curve, recall one: x_metrics/curve_out.mojo `co_emit_unit` writes
        # status CO_ZERO_CLASS for DET only, so the "no curve" return here, which no call reached, is deleted)
        var rows: List[Int] = [m, m, m - 1]
        var names: List[String] = ["precision", "recall", "thresholds"]
        if curves.there():
            curves.land(names, rows, res)
            return res.mint()
        for b in range(3):  # small-loop(3: the three curves): fixed
            res.copy_in(names[b], MEMBER_F64, arena.base() + 4 * (outs + 2 * b * (n + 1)), rows[b])
        return res.mint()
    # the default route (`_pr_curve`): `_binary_labels`, `_binary_scores`, the cluster table's CLUSTER_OP_PR_CURVE
    var lab = _binary_labels(a, q)
    _binary_scores(a, q, n)
    # THE pos_label rule of the binary curves (audit w550-a6a: the default route's fourth copy folded too; it said
    # "pos_label must be specified for labels outside {0,1} or {-1,1}" where scikit-learn's precision_recall_curve says
    # `_check_pos_label_consistency`'s words on both routes)
    var positive = fn_curve_pos(lab.classes, not _pos_none(a, q), q[unsafe_offset=FI_POS], a[unsafe_offset=FA_POS_TEXT], q[unsafe_offset=FI_POS_LENGTH])
    var route = fn_route(a, q)
    var flags = _coded(a, q, route, lab, fn_flag_table(lab.classes, positive))  # THE KEPT INPUTS (`_coded`)
    fn_kept_buffer(route, flags.keeping, a[unsafe_offset=FA_PRED], n, flags.kept)
    # care-classical (2026-12-08): the curve is written straight into the RESULT's three fields at their bounds (n + 1,
    # n + 1, n) and cut to the curve's length, as roc_curve's are (core/metrics_fn_entry.mojo `_curve`): no three
    # scratch Lists of n words and no three copies per call. The one-call CLUSTER_OP_PR_CURVE (no GIL in a C call:
    # no heap handle, one entry call, the same body and copies); inside a caller-held scope its device-input form
    # (MS_PR_CURVE: the same kernel and copies, the flags mapped on the device from the kept codes)
    # lane w928: given an array on the device, the three rows are answers there and the same entry copies them on the device
    # (its outputs are hand-off words: a lent call always takes the device-input form)
    var curves = CurveLent(fn_answers_there(a, lab))
    var precision = curves.place(n + 1) if curves.there() else res.vector("precision", MEMBER_F32, n + 1)
    var recall = curves.place(n + 1) if curves.there() else res.vector("recall", MEMBER_F32, n + 1)
    var thresholds = curves.place(n) if curves.there() else res.vector("thresholds", MEMBER_F32, n)
    var entry = fn_companion(a, FA_CLUSTER, "cluster label-pair table")
    var size: Int
    if flags.kept.active():
        var values = List[Float64]()
        var addrs: List[Int] = [flags.at, a[unsafe_offset=FA_PRED]]
        var ints: List[Int] = [n]
        var outs: List[Int] = [precision, recall, thresholds]
        size = cluster_slots_run(entry, MS_PR_CURVE, flags.kept, addrs, ints, List[Float64](), outs, values)
    else:
        size = cluster_pr_curve_run(entry, flags.at, a[unsafe_offset=FA_PRED], n, precision, recall, thresholds)
    _ = len(flags.mapped)  # read through its address above
    _ = len(lab.codes)
    if not (1 <= size and size <= n):
        raise Error("RuntimeError: precision_recall_curve returned an invalid threshold count")
    if lab.classes.find(positive, 0) < 0 or positive.text != lab.classes.text:
        res.notice(FN_NOTICE_USER, FN_NO_POSITIVE_WORDS)
    if curves.there():
        curves.land(["precision", "recall", "thresholds"], [size + 1, size + 1, size], res, MEMBER_F32)
        return res.mint()
    res.cut("precision", size + 1)
    res.cut("recall", size + 1)
    res.cut("thresholds", size)
    return res.mint()


# ---- average_precision_score (bindings/metrics_exp_curve_door.mojo:337-422)


def _pos_is_one(a: FnWords, q: FnWords, f: FnFloats) -> Bool:
    """`mx_eq(pos_label, 1)`: True == 1 and 1.0 == 1; a str never equals 1."""
    if f[unsafe_offset=FF_PARAM2] == 2.0:
        return f[unsafe_offset=FF_PARAM] == 1.0
    var ask = FnAsk(a, q)
    return ask.at(FA_POS_TEXT) == 0 and ask.word(FI_POS) == 1


def _classes_by_sample(a: FnWords, q: FnWords, lab: FnLab, caller: String) raises -> Int:
    """average_precision_score(average='samples') of a multiclass y_true: its classes' columns are multilabel targets, one
    label a row (metrics/mcls_multilabel_run.mojo `ml_rank_run`)."""
    var ask = FnAsk(a, q)
    _score_dims(q, caller, "y_score", 2)
    var k = ask.word(FI_COLS)
    if lab.classes.count() != k:
        raise Error("ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'")
    var w = _weights(a, lab.n, caller)
    var route = fn_route(a, q)
    var codes = _coded(a, q, route, lab, _code_table(lab, lab.classes, True))
    fn_kept_buffer(route, codes.keeping, ask.at(FA_PRED), lab.n * k, codes.kept)
    fn_kept_buffer(route, codes.keeping, w, lab.n, codes.kept)
    var got = ml_rank_run(route.with_kept(codes.kept), True, ML_SAMPLES, codes.at, ask.at(FA_PRED), w, lab.n, k, 1.0, True,
                          0.0, List[Int32]())
    _ = len(codes.mapped)  # read through its address above
    _ = len(codes.kept.slots)
    _ = len(lab.codes)
    var res = FnOut()
    _put_score(res, got.value)
    return res.mint()


def _average_precision(a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """average (FI_AVERAGE: None 0, micro 1, macro 2, weighted 3, samples 4; the schema refused other spellings in
    the door's words), pos_label (default 1; a float as Python's ==), sample_weight. "score": a float, or with
    average=None on a multiclass target the k per-class floats."""
    var caller = String("average_precision_score")
    var avg = q[unsafe_offset=FI_AVERAGE]
    var n = q[unsafe_offset=FI_N]
    if fn_true_multilabel(q):
        if not _pos_is_one(a, q, f):
            raise Error("ValueError: Parameter pos_label is fixed to 1 for multilabel-indicator y_true. Do not set "
                        + "pos_label or set pos_label to 1.")
        _score_dims(q, caller, "y_score", 2)
        return _multilabel_rank(a, q, True, avg, 1.0, caller)
    var lab = _targets(a, q, caller)
    var route = fn_route(a, q)
    var score: Array[Float64, 1] = [0.0]
    var res = FnOut()
    # the float form of pos_label (FF_PARAM2 2.0): integral -> that int; else no label equals it
    var float_pos = f[unsafe_offset=FF_PARAM2] == 2.0
    var pos_value = f[unsafe_offset=FF_PARAM]
    var integral = (float_pos and pos_value - pos_value == 0.0 and abs(pos_value) < 9.2e18
                    and pos_value == Float64(Int(pos_value)))
    var pos = FnClasses(lab.classes.text)
    var pos_words: String
    if float_pos:
        pos_words = fn_py_repr(pos_value)
        if integral and not lab.classes.text:
            pos = FnClasses(False)
            pos.append_int(Int64(Int(pos_value)))
        else:
            # equal to no label: a one-label list of the other kind matches nothing
            pos = FnClasses(not lab.classes.text)
            if pos.text:
                pos.append_text(Int(pos_words.unsafe_ptr()), 0)
            else:
                pos.append_int(0)
    else:
        pos = _pos(a, q)
        pos_words = String("None") if (a[unsafe_offset=FA_POS_TEXT] == 0 and q[unsafe_offset=FI_POS_GIVEN] == 0) else pos.item_text(0, False)
    if lab.classes.count() <= 2:
        # `_ap_binary`: `pos_label not in present` (None, a label of the other kind and an unequal float are in no
        # present list)
        var absent = (not float_pos and a[unsafe_offset=FA_POS_TEXT] == 0 and q[unsafe_offset=FI_POS_GIVEN] == 0) or pos.text != lab.classes.text
        absent = absent or lab.classes.find(pos, 0) < 0
        if lab.classes.count() == 2 and absent:
            raise Error("ValueError: pos_label=" + pos_words + " is not a valid label. It should be one of "
                        + fn_list_text(lab.classes))
        _score_dims(q, caller, "y_score", 1)
        var w = _weights(a, n, caller)
        var flags = _coded(a, q, route, lab, fn_flag_table(lab.classes, pos))  # THE KEPT INPUTS (`_coded`)
        fn_kept_buffer(route, flags.keeping, a[unsafe_offset=FA_PRED], n, flags.kept)
        fn_kept_buffer(route, flags.keeping, w, n, flags.kept)
        var unheld = 0
        var word = curve_request_run(route.with_kept(flags.kept), CV_AP_BINARY, a[unsafe_offset=FA_PRED], flags.at, w, n, 1, 0, 0,
                                     False, Float32(0.0), List[Int](), Int(score.unsafe_ptr()), 0, unheld)
        _ = len(flags.mapped)  # read through its address above
        _ = len(flags.kept.slots)
        _ = len(lab.codes)
        _zero_division_word(word)
        if unheld != 0:
            res.notice(FN_NOTICE_USER, FN_NO_POSITIVE_WORDS)  # (no positive row, or none with a weight)
        _put_score(res, score[0])
        _ = score
        return res.mint()
    if not _pos_is_one(a, q, f):
        raise Error("ValueError: Parameter pos_label is fixed to 1 for multiclass y_true. Do not set pos_label "
                    + "or set pos_label to 1.")
    if avg == FN_AVG_SAMPLES:
        # the classes' columns are a multilabel target (scikit-learn binarizes y_true, then averages over its rows)
        return _classes_by_sample(a, q, lab, caller)
    _score_dims(q, caller, "y_score", 2)
    var k = q[unsafe_offset=FI_COLS]
    if lab.classes.count() != k:
        raise Error("ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'")
    var w = _weights(a, n, caller)
    var codes = _coded(a, q, route, lab, _code_table(lab, lab.classes, True))  # THE KEPT INPUTS (`_coded`)
    fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n * k, codes.kept)
    fn_kept_buffer(route, codes.keeping, w, n, codes.kept)
    var kept_route = route.with_kept(codes.kept)
    var word = 0
    var unheld = 0
    if avg == FN_AVG_MICRO:
        word = curve_request_run(kept_route, CV_AP_MICRO, a[unsafe_offset=FA_PRED], codes.at, w, n, k, 0, 0, False,
                                 Float32(0.0), List[Int](), Int(score.unsafe_ptr()), 0, unheld)
    elif avg != FN_AVG_NONE:
        word = curve_request_run(kept_route, CV_AP_OVR, a[unsafe_offset=FA_PRED], codes.at, w, n, k,
                                 2 if avg == FN_AVG_WEIGHTED else 1, 0, False, Float32(0.0), List[Int](),
                                 Int(score.unsafe_ptr()), 0, unheld)
    else:
        var per_class = res.vector("score", MEMBER_F64, k)
        word = curve_request_run(kept_route, CV_AP_OVR, a[unsafe_offset=FA_PRED], codes.at, w, n, k, 0, 0, False,
                                 Float32(0.0), List[Int](), Int(score.unsafe_ptr()), per_class, unheld)
    _ = len(codes.mapped)  # read through its address above
    _ = len(codes.kept.slots)
    _ = len(lab.codes)
    _zero_division_word(word)
    for _ in range(unheld):  # small-loop(the classes no row of weight holds: one warning each)
        res.notice(FN_NOTICE_USER, FN_NO_POSITIVE_WORDS)
    if avg != FN_AVG_NONE:
        _put_score(res, score[0])
    _ = score
    return res.mint()


# ---- top_k_accuracy_score (bindings/metrics_exp_curve_door.mojo:428-478)


def _top_k(a: FnWords, q: FnWords) raises -> Int:
    """k (FI_K: a positive integer, the schema refused a bool, a non-integer and the kinds Python refuses in the
    door's words), normalize (FI_FORM, truthy), sample_weight, labels. "score" (a float); the k >= n_classes
    UndefinedMetricWarning as a NOTICE (raised before the weights' refusals, as the door raises it)."""
    var caller = String("top_k_accuracy_score")
    var k = q[unsafe_offset=FI_K]
    if k < 1:
        raise Error("ValueError: k must be a positive integer")
    var n = q[unsafe_offset=FI_N]
    var lab = _targets(a, q, caller)
    var present = lab.classes.copy()
    var cols = q[unsafe_offset=FI_COLS]
    var labels_given = a[unsafe_offset=FA_LABELS] != 0
    var classes = _labels(a, q, present.text, present)
    var binary = present.count() <= 2 and not (labels_given and classes.count() > 2)
    if labels_given:
        if not fn_is_sorted(classes):
            raise Error("ValueError: Parameter 'labels' must be ordered.")
        if fn_missing(present, classes):
            raise Error("ValueError: 'y_true' contains labels not in parameter 'labels'.")
    # `s.cols if s.ndim == 2 else 2`: an (n, 1) column is two-dimensional with one column
    var two_d = _two_d(q)
    var n_score = cols if two_d else 2
    if binary and two_d and cols != 1:
        raise Error("ValueError: `y_true` is binary while y_score is 2d with " + String(cols) + " classes. If `y_true` "
                    + "does not contain all the labels, `labels` must be provided.")
    var nc = classes.count()
    if nc != n_score:
        raise Error("ValueError: Number of classes in 'y_true' (" + String(nc) + ") not equal to the number of "
                    + "classes in 'y_score' (" + String(n_score) + ").")
    var res = FnOut()
    if k >= nc:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "'k' (" + String(k) + ") greater than or equal to 'n_classes' ("
                   + String(nc) + ") will result in a perfect score and is therefore meaningless.")
    var w = _weights(a, n, caller)
    var route = fn_route(a, q)
    var codes = _coded(a, q, route, lab, _code_table(lab, classes, True))  # THE KEPT INPUTS (`_coded`)
    var threshold = Float32(0.0)
    if binary and k == 1:
        if a[unsafe_offset=FA_PRED] < 0:  # lent on the device (lane w911): the same rule, its test a stage there
            threshold = Float32(0.5) if fn_unit_range(route, a[unsafe_offset=FA_PRED], n) else Float32(0.0)
        else:
            threshold = top_k_threshold(a[unsafe_offset=FA_PRED], n)
    var reads = top_k_reads_scores(binary, k)
    if reads:
        fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n if binary else n * cols, codes.kept)
    fn_kept_buffer(route, codes.keeping, w, n, codes.kept)
    var score: Array[Float64, 1] = [0.0]
    var unheld = 0  # (an average precision's word)
    var word = curve_request_run(route.with_kept(codes.kept), CV_TOP_K, a[unsafe_offset=FA_PRED] if reads else 0, codes.at, w,
                                 n, cols, 1 if binary else 0, k, q[unsafe_offset=FI_FORM] != 0, threshold, List[Int](),
                                 Int(score.unsafe_ptr()), 0, unheld)
    _ = len(codes.mapped)  # read through its address above
    _ = len(codes.kept.slots)
    _ = len(lab.codes)
    _zero_division_word(word)
    res.f64("score", score[0])
    _ = score
    return res.mint()


# ---- brier_score_loss, d2_brier_score, d2_log_loss_score (bindings/metrics_exp_rank_door.mojo:160-250)


def _proba(a: FnWords, q: FnWords, caller: String, mut lab: FnLab, mut table: List[Int32], mut k: Int) raises -> Bool:
    """`_proba` (bindings/metrics_exp_rank_door.mojo:160-209), in its order: y_true (`mx_resident_targets`), then
    y_proba's dtype (the caller's: `mx_f32_view`), the one-column rule, the labels / classes, the row count
    ("y_true and y_proba have different numbers of rows", after the classes). Answers whether the probabilities are
    one column; `lab`, the class table of its codes (`table`: the positive flags, or the classes' indices; mapped
    by `_coded`) and `k` (2 for one column)."""
    lab = _targets(a, q, caller)
    if a[unsafe_offset=FA_PRED] == 0:
        # d2_log_loss_score's y_proba=None (its Python default): `mx_f32_view(None)` is NumPy's object array, whose
        # dtype refusal this is (bindings/metrics_exp_rank_door.mojo:165-169 over numpy.asarray(None))
        raise Error("TypeError: mojolearn " + caller + ": y_proba must have dtype float32 or float64")
    var dtype = q[unsafe_offset=FI_PRED_DTYPE]
    if dtype != MEMBER_F32 and dtype != MEMBER_F64:
        raise Error("TypeError: mojolearn " + caller + ": y_proba must have dtype float32 or float64")
    var present = lab.classes.copy()
    var cols = q[unsafe_offset=FI_COLS]
    var binary = q[unsafe_offset=FI_PRED_RANK] == 1 or cols <= 1
    if binary:
        if present.count() > 2:
            raise Error("ValueError: The type of the target inferred from y_true is multiclass but should be binary "
                        + "according to the shape of y_prob.")
        var pos = FnClasses(present.text)
        if a[unsafe_offset=FA_POS_TEXT] == 0 and q[unsafe_offset=FI_POS_GIVEN] == 0:
            if present.text and caller != "d2_log_loss_score":
                # scikit-learn's Brier score and its D^2 name no positive text: `_check_pos_label_consistency`'s refusal
                pos = fn_curve_pos(present, False, 0, 0, 0)
            elif fn_binary_set(present):
                pos.append_int(1)
            else:
                pos.append_from(present, present.count() - 1)
        else:
            pos = _pos(a, q)
            if pos.text != present.text:
                raise Error("ValueError: pos_label must use the same type as y_true")
        table = fn_flag_table(lab.classes, pos)
        k = 2
    else:
        var classes = _labels(a, q, present.text, present)
        if a[unsafe_offset=FA_LABELS] != 0 and fn_missing(present, classes):
            raise Error("ValueError: y_true contains values not belonging to the passed labels")
        classes = fn_sorted(classes)
        k = cols
        if classes.count() != k:
            raise Error("ValueError: y_true and y_proba contain different number of classes: " + String(classes.count())
                        + " vs " + String(k))
        table = _code_table(lab, classes, True)
    if q[unsafe_offset=FI_PRED_ROWS] != q[unsafe_offset=FI_N]:
        raise Error("ValueError: y_true and y_proba have different numbers of rows")
    return binary


def _brier(a: FnWords, q: FnWords) raises -> Int:
    """scale_by_half (FI_CHOICE: 2 'auto', else 0 / 1 truthy). The loss as the RESULT's field "loss"."""
    var caller = String("brier_score_loss")
    var res = FnOut()
    if fn_true_multilabel(q):
        var loss = fn_ml_proba(a, q, ML_BRIER, caller, True, q[unsafe_offset=FI_CHOICE], res)
        res.f64("loss", loss)
        return res.mint()
    var lab = FnLab(FnClasses(False), List[Int32](), 0)
    var table = List[Int32]()
    var k = 0
    var binary = _proba(a, q, caller, lab, table, k)
    var n = q[unsafe_offset=FI_N]
    var w = _weights(a, n, caller)
    var half = (binary or k < 3) if q[unsafe_offset=FI_CHOICE] == 2 else q[unsafe_offset=FI_CHOICE] != 0
    var score: Array[Float64, 1] = [0.0]
    var route = fn_route(a, q)
    var codes = _coded(a, q, route, lab, table^)  # THE KEPT INPUTS (`_coded`)
    fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n if binary else n * k, codes.kept)
    fn_kept_buffer(route, codes.keeping, w, n, codes.kept)
    if rank_request_run(route.with_kept(codes.kept), RK_BRIER, a[unsafe_offset=FA_PRED], codes.at, w, n, k,
                        1 if binary else 0, 1 if half else 0, 0, 0.0, List[Int](), Int(score.unsafe_ptr())):
        res.notice(FN_NOTICE_USER, FN_SUM_WORDS)
    _ = len(codes.mapped)  # read through its address above
    _ = len(codes.kept.slots)
    _ = len(lab.codes)
    res.f64("loss", score[0])
    _ = score
    return res.mint()


def _d2_proba(a: FnWords, q: FnWords, logloss: Bool) raises -> Int:
    var caller = String("d2_log_loss_score") if logloss else String("d2_brier_score")
    if fn_true_multilabel(q):
        var out = FnOut()
        var d2 = fn_ml_proba(a, q, ML_D2_LOG if logloss else ML_D2_BRIER, caller, False, 0, out)
        out.f64("score", d2)
        return out.mint()
    var lab = FnLab(FnClasses(False), List[Int32](), 0)
    var table = List[Int32]()
    var k = 0
    var binary = _proba(a, q, caller, lab, table, k)
    var n = q[unsafe_offset=FI_N]
    var res = FnOut()
    if n < 2:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "D^2 score is not well-defined with less than two samples.")
        res.f64("score", _NAN)
        return res.mint()
    var w = _weights(a, n, caller)
    var score: Array[Float64, 1] = [0.0]
    var route = fn_route(a, q)
    var codes = _coded(a, q, route, lab, table^)  # THE KEPT INPUTS (`_coded`)
    fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n if binary else n * k, codes.kept)
    fn_kept_buffer(route, codes.keeping, w, n, codes.kept)
    if rank_request_run(route.with_kept(codes.kept), RK_D2_LOG if logloss else RK_D2_BRIER, a[unsafe_offset=FA_PRED],
                        codes.at, w, n, k, 1 if binary else 0, 0, 0, 0.0, List[Int](), Int(score.unsafe_ptr())):
        res.notice(FN_NOTICE_USER, FN_SUM_WORDS)
    _ = len(codes.mapped)  # read through its address above
    _ = len(codes.kept.slots)
    _ = len(lab.codes)
    res.f64("score", score[0])
    _ = score
    return res.mint()


# ---- hinge_loss (bindings/metrics_exp_rank_door.mojo:253-292)


def _hinge(a: FnWords, q: FnWords) raises -> Int:
    """labels, sample_weight; pred_decision (n, or n x k float32: the call surface's cast and finiteness scan).
    The loss (`values`)."""
    var caller = String("hinge_loss")
    var n = q[unsafe_offset=FI_N]
    var lab = _targets(a, q, caller)
    var uniq = lab.classes.copy()
    if a[unsafe_offset=FA_LABELS] != 0:
        uniq = fn_sorted(_labels(a, q, lab.classes.text, lab.classes))
    var cols = q[unsafe_offset=FI_COLS]
    var w = _weights(a, n, caller)
    var nu = uniq.count()
    var score: Array[Float64, 1] = [0.0]
    var route = fn_route(a, q)
    if nu > 2:
        if not _two_d(q):
            raise Error("ValueError: The shape of pred_decision cannot be 1d array with a multiclass target.")
        if cols != nu:
            if a[unsafe_offset=FA_LABELS] == 0:
                raise Error("ValueError: Please include all labels in y_true or pass labels as third argument")
            raise Error("ValueError: The shape of pred_decision is not consistent with the number of classes.")
        var codes = _coded(a, q, route, lab, _code_table(lab, uniq, True))  # THE KEPT INPUTS (`_coded`)
        fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n * cols, codes.kept)
        fn_kept_buffer(route, codes.keeping, w, n, codes.kept)
        _ = rank_request_run(route.with_kept(codes.kept), RK_HINGE, a[unsafe_offset=FA_PRED], codes.at, w, n, cols, 1, 0, 0,
                             0.0, List[Int](), Int(score.unsafe_ptr()))
        _ = len(codes.mapped)  # read through its address above
        _ = len(codes.kept.slots)
    else:
        if _two_d(q) and cols != 1:
            raise Error("ValueError: pred_decision must be 1-D for a binary target")
        var pos = FnClasses(uniq.text)
        if nu == 2:
            pos.append_from(uniq, 1)
        # (with fewer than two labels the program reads no codes: `_coded` is not called, nothing is mapped)
        var codes = _Coded(False)
        if nu == 2:
            codes = _coded(a, q, route, lab, fn_flag_table(lab.classes, pos))
        else:
            codes = _Coded(fn_kept_open(route))
        fn_kept_buffer(route, codes.keeping, a[unsafe_offset=FA_PRED], n, codes.kept)
        fn_kept_buffer(route, codes.keeping, w, n, codes.kept)
        _ = rank_request_run(route.with_kept(codes.kept), RK_HINGE, a[unsafe_offset=FA_PRED], codes.at if nu == 2 else 0, w,
                             n, 1, 0, 1 if nu != 2 else 0, 0, 0.0, List[Int](), Int(score.unsafe_ptr()))
        _ = len(codes.mapped)  # read through its address above
        _ = len(codes.kept.slots)
    _ = len(lab.codes)
    fn_scalar(a, FA_OUT0, score[0])
    _ = score
    return 0


def metrics_fn_scores(op: Int, a: FnWords, q: FnWords, f: FnFloats) raises -> Int:
    """One score or probability label metric (module note); answers the result word (the minted RESULT's handle;
    0 for hinge_loss, whose float is in `values`)."""
    if op == FN_ROC_AUC:
        return _roc_auc(a, q, f)
    if op == FN_PR_CURVE:
        return _pr_curve(a, q)
    if op == FN_AVERAGE_PRECISION:
        return _average_precision(a, q, f)
    if op == FN_TOP_K:
        return _top_k(a, q)
    if op == FN_BRIER:
        return _brier(a, q)
    if op == FN_D2_BRIER:
        return _d2_proba(a, q, False)
    if op == FN_D2_LOG_LOSS:
        return _d2_proba(a, q, True)
    if op == FN_HINGE:
        return _hinge(a, q)
    raise Error("RuntimeError: metrics function entry: " + String(op) + " is not a score metric")
