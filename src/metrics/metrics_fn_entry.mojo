# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRICS' TYPED FUNCTION ENTRY (lane P3-F1 FN-METRICS, 2026-12-06; lane P3-F1B; audit-p3-f1b;
docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4 "a RUN the door sequences": the work a Python metrics door does between its
UNPACK and the family's program, moved into core, Python-free). The generic C function call (core/function_call.mojo)
reaches it through the route row of core/function_rows_f1.mojo; the Python doors keep their own sequence until the
Python pass, which switches them to this entry (one body: the programs, the encoder and the refusal words below are
the doors', called, never copied).

  METRICS_FN_LOG_LOSS (0)  log_loss: bindings/mcls_classify_door.mojo `_log_loss` (no sample_weight) and
                           `_log_loss_options` (with it), each in its own words and order (audit-p3-f1b, F1 DOUBT 7:
                           the probabilities' dtype, rank and row count are refused here per route: the call surface
                           hands them over as given), the labels through THE core label step
                           (core/metrics_fn_labels.mojo: integer and TEXT labels; `labels=` an array of the targets'
                           kind), the door's program (core/mcls_classify_run.mojo `mc_log_loss_stages`) run on the
                           column's x_metrics program entry (`metric_inputs_run`), its proba refusals.
  METRICS_FN_ROC_CURVE (1) roc_curve / det_curve: bindings/metrics_exp_curve_door.mojo `_curve_out`, `_roc_curve`,
  METRICS_FN_DET_CURVE (2) `_det_curve`: `mx_targets` (the multilabel refusal, the rank rule, integer and TEXT labels),
                           the multiclass and pos_label rules (`mx_pos_label`), the positive flags mapped over the
                           host's workers, the weights' refusals (core/metrics_reg_run.mojo `reg_check_weights`), the
                           door's program (core/metrics_exp_curve_run.mojo `curve_sized_run`). roc_curve MINTS its
                           RESULT (fpr, tpr, thresholds, always: a class of zero weight gives NaN rates; its two
                           UndefinedMetricWarnings as NOTICES); det_curve's refusals are raised after the run, as the door raises them.
  3 .. 45                  the 43 label metrics (lane P3-F1B): core/metrics_fn_cls.mojo (3-7, 23-33),
                           core/metrics_fn_cluster.mojo (10-22, 40-45), core/metrics_fn_scores.mojo (8, 9, 34-39).
  46 .. 49                 r2_score, mean_squared_error, mean_absolute_error, root_mean_squared_error on the route
                           Python takes for the call (core/metrics_fn_regression.mojo; audit-p3-f1b).
  50, 51                   regression_report (core/metrics_fn_regression.mojo `metrics_fn_regression_report`) and
                           ranking_report (`_ranking_report` below) (lane old-python-core r2 F12).
  52 .. 55                 confusion_matrix_at_thresholds, metric_at_thresholds, calibration_curve (mojolearn.calibration)
                           and consensus_score (lane w550-a6: metrics/metrics_fn_thresholds.mojo; the first two run
                           roc_curve's curve stage, `_curve`'s bin_curve, the same stage in the same order).
Their request words are core/metrics_fn_request.mojo's (one name per slot). THE RESULT WORD: the handle of the RESULT
an op minted (core/metrics_fn_out.mojo), or 0 when the op's answer is in its call-kept outputs.

CARE: once per call: the encoder's pass (the Python door's), one code table (classes long), one parallel pass over
the rows mapping codes (never a serial row loop), the door's program, the RESULT's few allocations. State: none.
"""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MEMBER_LABELS_TEXT
from core.arena_prog_run import MetricRoute, MetricKeptInputs, metric_inputs_run
from metrics.metrics_fn_kept import fn_kept_open, fn_kept_buffer, fn_code_input  # THE KEPT INPUTS (2026-12-17)
from core.metrics_program_plan import MetricProgramPlan
from metrics.mcls_classify_run import mc_log_loss_stages, mc_proba_code
from metrics.metrics_exp_curve_run import curve_sized_run, CV_ROC, CV_DET, CV_RESULT_ZERO_CLASS
from metrics.metrics_exp_curve_run import CV_REPORT, CV_REPORT_ONE_CLASS, CV_REPORT_ZERO_DIVISION, CV_REPORT_NO_POSITIVE
from metrics.metric_lent import CurveLent, MetricLent, metric_check_weights
# lane w911: arrays lent on the device
from metrics.metrics_fn_lent import fn_answers_there, fn_lab_of, fn_lent_request, fn_request_lent
from metrics.metrics_fn_labels import (
    FnClasses, FnLab, fn_refuse_multilabel, fn_label_cols, fn_refuse_rank2, fn_selected, fn_index_in,
    fn_mapped, fn_pos_label, fn_binary_set, fn_flag_table, fn_list_text, fn_sorted, fn_missing, FN_NONE,
    FN_INT32_MAX, fn_curve_pos,
)
from metrics.metrics_fn_request import (
    METRICS_FN_ADDRESSES, METRICS_FN_INTS, METRICS_FN_FLOATS, FnWords, FnFloats, fn_route,
    FA_TRUE, FA_PRED, FA_WEIGHTS, FA_OUT0, FA_OUT1, FA_OUT2, FA_COUNTS, FA_PROGRAM, FA_LABELS, FA_OUT3, FA_POS_TEXT,
    FI_N, FI_TRUE_DTYPE, FI_PRED_DTYPE, FI_POS, FI_FORM, FI_COLS, FI_CAP0, FI_CAP1, FI_CAP2, FI_LABELS_DTYPE,
    FI_LABELS_COUNT, FI_POS_LENGTH, FI_TRUE_COLS, FI_PRED_ROWS, FI_TRUE_RANK, FI_PRED_RANK, FI_LABELS_RANK,
    FN_ACCURACY, FN_F1, FN_ROC_AUC, FN_PR_CURVE, FN_BALANCED_ACCURACY, FN_ZERO_ONE, FN_AVERAGE_PRECISION, FN_HINGE,
    FN_R2, FN_RMSE, FN_REG_REPORT, FN_RANKING_REPORT, FN_CM_THRESHOLDS, FN_METRIC_THRESHOLDS, FN_CALIBRATION,
    FN_CONSENSUS, FN_SILHOUETTE_SAMPLES, FN_SILHOUETTE_SCORE,
)
from metrics.silhouette_forms import SilhouetteRequest, silhouette_request
from metrics.metrics_fn_thresholds import (
    fn_cm_thresholds, fn_metric_thresholds, fn_calibration_curve, fn_consensus_score,
)
from metrics.metrics_fn_out import FnOut, FN_NOTICE_UNDEFINED_METRIC, FN_NOTICE_USER
from metrics.mcls_multilabel_run import ML_LOG_LOSS
from metrics.metrics_fn_multilabel import fn_ml_proba, fn_true_multilabel
from core.fn_words import fn_given  # lane AUDIT-W2-CORE: pos_label's none flag
from metrics.metrics_fn_cls import metrics_fn_cls
from metrics.metrics_fn_cluster import metrics_fn_cluster
from metrics.metrics_fn_scores import metrics_fn_scores
from metrics.metrics_fn_regression import metrics_fn_regression, metrics_fn_regression_report

comptime METRICS_FN_ABI = "mojolearn.metrics.functions.v1"
comptime METRICS_FN_LOG_LOSS = 0
comptime METRICS_FN_ROC_CURVE = 1
comptime METRICS_FN_DET_CURVE = 2
comptime METRICS_FN_OPERATION_COUNT = 56  # lane old-python-core r2 F12: 50 regression_report, 51 ranking_report;
#: lane w550-a6: 52 confusion_matrix_at_thresholds, 53 metric_at_thresholds, 54 calibration_curve, 55 consensus_score
#: pos_label None (the schema's union packs None as this Int64; no label of a real target is it)
comptime METRICS_FN_NONE = FN_NONE
#: lane AUDIT-W2-CORE: pos_label's none_flag_word (core/schema/functions/metrics.json roc_curve / det_curve: nonzero
#: when the caller gave a value, 0 for None)
comptime _FI_POS_GIVEN = 18
#: The int32 indexing bound of the log-loss program (bindings/mcls_classify_door.mojo `MC_INT32_MAX`).
comptime _INT32_MAX = 2147483647

#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime METRICS_FN_OPERATIONS = "0 log_loss -;1 roc_curve -;2 det_curve -;3 accuracy_score -;4 confusion_matrix -;5 precision_score -;6 recall_score -;7 f1_score -;8 roc_auc_score -;9 precision_recall_curve -;10 adjusted_rand_score -;11 completeness_score -;12 entropy -;13 fowlkes_mallows_score -;14 homogeneity_completeness_v_measure -;15 homogeneity_score -;16 kl_divergence -;17 mutual_info_score -;18 rand_score -;19 silhouette_samples -;20 silhouette_score -;21 trustworthiness -;22 v_measure_score -;23 balanced_accuracy_score -;24 class_likelihood_ratios -;25 classification_report -;26 cohen_kappa_score -;27 fbeta_score -;28 hamming_loss -;29 jaccard_score -;30 matthews_corrcoef -;31 multilabel_confusion_matrix -;32 precision_recall_fscore_support -;33 zero_one_loss -;34 average_precision_score -;35 top_k_accuracy_score -;36 brier_score_loss -;37 d2_brier_score -;38 d2_log_loss_score -;39 hinge_loss -;40 adjusted_mutual_info_score -;41 calinski_harabasz_score -;42 contingency_matrix -;43 davies_bouldin_score -;44 normalized_mutual_info_score -;45 pair_confusion_matrix -;46 r2_score -;47 mean_squared_error -;48 mean_absolute_error -;49 root_mean_squared_error -;50 regression_report -;51 ranking_report -;52 confusion_matrix_at_thresholds -;53 metric_at_thresholds -;54 calibration_curve -;55 consensus_score -"


def _proba_two_d(q: FnWords) -> Bool:
    """The probabilities were given as a matrix of more than one column (a vector and an (n, 1) column are one
    column). A surface without `rank_pack` (rank 0) reads the columns alone."""
    return q[unsafe_offset=FI_COLS] > 1


# ---- log_loss


def _log_loss(a: FnWords, q: FnWords) raises -> Int:
    """The loss as the RESULT's field "loss"."""
    var n = q[unsafe_offset=FI_N]
    var cols = q[unsafe_offset=FI_COLS]
    var normalize = q[unsafe_offset=FI_FORM] != 0
    var weighted = a[unsafe_offset=FA_WEIGHTS] != 0
    if not a[unsafe_offset=FA_PRED]:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    var res = FnOut()
    if fn_true_multilabel(q):
        var loss = fn_ml_proba(a, q, ML_LOG_LOSS, "log_loss", normalize, 0, res)
        res.f64("loss", loss)
        return res.mint()
    var dtype = q[unsafe_offset=FI_PRED_DTYPE]
    var two_d = _proba_two_d(q)
    var binary = not two_d
    var k: Int
    var table: List[Int32]
    var lab = FnLab(FnClasses(False), List[Int32](), 0)
    if not weighted:
        # bindings/mcls_classify_door.mojo `_log_loss` (:871-937): `mc_labels` (its rank rule), `mc_selected`, the
        # label counts, then the probabilities in its words
        fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_DTYPE], "y_true")
        lab = fn_lab_of(a, q, FA_TRUE, n, "y_true")
        if a[unsafe_offset=FA_LABELS] != 0:
            fn_refuse_rank2(q[unsafe_offset=FI_LABELS_RANK], q[unsafe_offset=FI_LABELS_DTYPE], "labels")
        # (lane w848) the columns are the SORTED labels', as scikit-learn's LabelBinarizer orders them and as the
        # weighted form below does: labels=[1, 0] read the columns, and the one column's class, the other way round
        var selected = fn_sorted(fn_selected(a[unsafe_offset=FA_LABELS], q[unsafe_offset=FI_LABELS_DTYPE], q[unsafe_offset=FI_LABELS_COUNT], lab.classes.text,
                                             lab.classes))
        if selected.count() < 2:
            raise Error("ValueError: log_loss requires at least two labels; pass labels for one observed class")
        if fn_missing(lab.classes, selected):
            raise Error("ValueError: y_true contains a label missing from labels")
        if dtype != MEMBER_F32 and dtype != MEMBER_F64:
            raise Error("TypeError: log_loss probabilities must have dtype float32 or float64")
        if q[unsafe_offset=FI_PRED_ROWS] != n:
            raise Error("ValueError: y_true and probability row counts differ")
        k = selected.count()
        if binary:
            if k != 2:
                raise Error("ValueError: one-column probabilities require exactly two labels")
        elif cols < 2 or cols != k:
            raise Error("ValueError: probability columns must match the label count (at least two)")
        if n > _INT32_MAX or n * max(cols, 1) > _INT32_MAX or (binary and 2 * n > _INT32_MAX):
            raise Error("ValueError: log_loss exceeds the native Int32 indexing bound")
        table = fn_index_in(selected, lab.classes)
    else:
        # bindings/mcls_classify_door.mojo `_log_loss_options` (:774-868): `mc_targets` (the multilabel refusal, the
        # rank rule), the dtype in its words, the one-column rule, the classes, then the rows
        var caller = String("log_loss")
        fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_DTYPE], "y_true")
        lab = fn_lab_of(a, q, FA_TRUE, n, "y_true")
        if dtype != MEMBER_F32 and dtype != MEMBER_F64:
            raise Error("TypeError: mojolearn log_loss: y_proba must have dtype float32 or float64; cast explicitly")
        if binary:
            if lab.classes.count() > 2:
                raise Error("ValueError: The type of the target inferred from y_true is multiclass but should be binary "
                            + "according to the shape of y_prob.")
            if a[unsafe_offset=FA_LABELS] != 0:
                # (lane w848) labels= was not read here: with one observed class the other label of the two was lost,
                # and that class took the one column whichever of the two it is
                fn_refuse_rank2(q[unsafe_offset=FI_LABELS_RANK], q[unsafe_offset=FI_LABELS_DTYPE], "labels")
                var pair = fn_sorted(fn_selected(a[unsafe_offset=FA_LABELS], q[unsafe_offset=FI_LABELS_DTYPE], q[unsafe_offset=FI_LABELS_COUNT],
                                                 lab.classes.text, lab.classes))
                if fn_missing(lab.classes, pair):
                    raise Error("ValueError: y_true contains values not belonging to the passed labels")
                if pair.count() != 2:
                    raise Error("ValueError: one-column probabilities require exactly two labels")
                table = fn_index_in(pair, lab.classes)
            else:
                # `_pos_label(None, ...)`, its ValueError answered by the last class
                var pos = FnClasses(lab.classes.text)
                if fn_binary_set(lab.classes):
                    pos.append_int(1)
                else:
                    pos.append_from(lab.classes, lab.classes.count() - 1)
                table = fn_flag_table(lab.classes, pos)
            k = 2
        else:
            var classes = lab.classes.copy()
            if a[unsafe_offset=FA_LABELS] != 0:
                fn_refuse_rank2(q[unsafe_offset=FI_LABELS_RANK], q[unsafe_offset=FI_LABELS_DTYPE], "labels")
                classes = fn_selected(a[unsafe_offset=FA_LABELS], q[unsafe_offset=FI_LABELS_DTYPE], q[unsafe_offset=FI_LABELS_COUNT], lab.classes.text,
                                      lab.classes)
                if fn_missing(lab.classes, classes):
                    raise Error("ValueError: y_true contains values not belonging to the passed labels")
            classes = fn_sorted(classes)
            k = cols
            if classes.count() != k:
                raise Error("ValueError: y_true and y_proba contain different number of classes: " + String(classes.count())
                            + " vs " + String(k))
            table = fn_index_in(classes, lab.classes)
        if q[unsafe_offset=FI_PRED_ROWS] != n:
            raise Error("ValueError: y_true and y_proba have different numbers of rows")
        metric_check_weights(a[unsafe_offset=FA_WEIGHTS], n, caller)
    # THE KEPT INPUTS (2026-12-17, metrics/metrics_fn_kept.mojo): inside the caller-held resident scope on a GPU
    # image, y_true's codes over its own classes kept under the caller's label buffer (the program maps them through
    # `table` first) and the probabilities and weights in the scope's x_prep cache; else the host map, as before
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var codes_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab, table^, kept, mapped)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_PRED], n if binary else n * k, kept)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_WEIGHTS], n, kept)
    var plan = MetricProgramPlan()
    var got = mc_log_loss_stages(plan, n, k, binary, weighted, normalize)
    var addresses: List[Int] = [a[unsafe_offset=FA_PRED], codes_at]
    var sizes: List[Int] = [n if binary else n * k, n]
    if weighted:
        addresses.append(a[unsafe_offset=FA_WEIGHTS])
        sizes.append(n)
    var arena = metric_inputs_run(route.with_kept(kept), plan, addresses, sizes)
    _ = len(mapped)  # copied into the program's arena above
    _ = len(kept.slots)  # the run reads it through the route above
    _ = len(lab.codes)
    var code = mc_proba_code(arena, got[0])
    if weighted:
        if code == 1:
            raise Error("ValueError: mojolearn log_loss: y_proba must be finite")
        if code == 2:
            raise Error("ValueError: mojolearn log_loss: y_proba must lie in [0, 1]")
        if code == 3:
            raise Error("ValueError: mojolearn log_loss: y_proba rows must sum to one within sqrt(float32 eps)")
    else:
        if code == 1:
            raise Error("ValueError: log_loss probabilities must be finite")
        if code == 2:
            raise Error("ValueError: log_loss probabilities must lie in [0,1]")
        if code == 3:
            raise Error("ValueError: log_loss probabilities rows must sum to one within sqrt(float32 eps)")
    res.f64("loss", arena.f64(got[1]))
    return res.mint()


# ---- roc_curve / det_curve


def _curve(det: Bool, a: FnWords, q: FnWords) raises -> Int:
    """`_curve_out` then `_roc_curve` / `_det_curve` (module note). The result word: roc_curve's RESULT handle, 0
    for det_curve (its three rows are the call's outputs). Lane w928: given an array on the device, the rows stay there
    (metrics/metric_lent.mojo `CurveLent`); det_curve then answers a RESULT of those the caller gave no buffer."""
    var caller = String("det_curve") if det else String("roc_curve")
    var n = q[unsafe_offset=FI_N]
    if not a[unsafe_offset=FA_PRED] or (det and (not a[unsafe_offset=FA_COUNTS] or not a[unsafe_offset=FA_OUT3])):
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    # `mx_resident_targets` -> `mx_targets`: the multilabel refusal, the rank rule, the encoding
    fn_refuse_multilabel(fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE]), "y_true", caller)
    fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_DTYPE], "y_true")
    var lab = fn_lab_of(a, q, FA_TRUE, n, "y_true")
    var curves = CurveLent(fn_answers_there(a, lab))
    if det and not curves.there() and (not a[unsafe_offset=FA_OUT0] or not a[unsafe_offset=FA_OUT1] or not a[unsafe_offset=FA_OUT2]):
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    # lane AUDIT-W2-CORE: metrics.json packs pos_label None as 0 into int 2 with its none_flag_word 18; the FN_NONE
    # sentinel is never written, so None read as the int label 0. The flag decides (fn_given).
    var pos_none = not fn_given(q, _FI_POS_GIVEN)
    if lab.classes.count() > 2 and pos_none:
        raise Error("ValueError: multiclass format is not supported")
    # `mx_pos_label`: THE pos_label rule of the binary curves (lane w550-a6: one body, metrics_fn_labels.mojo)
    var pos = fn_curve_pos(lab.classes, not pos_none, q[unsafe_offset=FI_POS], a[unsafe_offset=FA_POS_TEXT], q[unsafe_offset=FI_POS_LENGTH])
    # `mx_scores(y_score, n, caller, 1)`: its dtype, rows and finiteness by the schema row (one route), its rank here
    if q[unsafe_offset=FI_COLS] > 1:
        raise Error("ValueError: mojolearn " + caller + ": y_score must be 1-D, got shape (" + String(n) + ", " + String(q[unsafe_offset=FI_COLS])
            + ")")
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        metric_check_weights(a[unsafe_offset=FA_WEIGHTS], n, caller)
    if n <= 0:
        raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
    # THE KEPT INPUTS (`_log_loss`): the flags mapped in the program from y_true's kept codes, the scores and weights
    # kept in the caller-held scope; else the host map, as before
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var flags_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab,
                                 fn_flag_table(lab.classes, pos), kept, mapped)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_PRED], n, kept)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_WEIGHTS], n, kept)
    var res = FnOut()
    var counts: Array[Int, 2] = [0, 0]
    var totals: Array[Float64, 2] = [0.0, 0.0]
    var outs: Array[Int, 6] = [a[unsafe_offset=FA_OUT0], a[unsafe_offset=FA_OUT1], a[unsafe_offset=FA_OUT2], 0, 0, 0]
    var count_at = a[unsafe_offset=FA_COUNTS]
    var totals_at = a[unsafe_offset=FA_OUT3]
    if not det:
        if curves.there():
            outs = [0, 0, 0, 0, 0, 0]  # (roc_curve's request names no row: its rows are the entry's)
        else:
            # roc_curve's rows: the RESULT's own buffers at the bound n + 1, cut to the curve's length (no copy)
            outs[0] = res.vector("fpr", MEMBER_F64, n + 1)
            outs[1] = res.vector("tpr", MEMBER_F64, n + 1)
            outs[2] = res.vector("thresholds", MEMBER_F64, n + 1)
        count_at = Int(counts.unsafe_ptr())
        totals_at = Int(totals.unsafe_ptr())
    elif q[unsafe_offset=FI_CAP0] < n + 1 or q[unsafe_offset=FI_CAP1] < n + 1 or q[unsafe_offset=FI_CAP2] < n + 1:
        raise Error("RuntimeError: metrics function entry: a curve buffer is shorter than n + 1")
    var count = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=count_at)
    count[] = 0
    var word = curve_sized_run(route.with_kept(kept), CV_DET if det else CV_ROC, a[unsafe_offset=FA_PRED], flags_at,
                               a[unsafe_offset=FA_WEIGHTS], n, 1 if q[unsafe_offset=FI_FORM] != 0 else 0, List[Int](), totals_at, count_at,
                               Int(outs.unsafe_ptr()), curves)
    _ = outs  # the request's addresses, alive past the call
    _ = len(mapped)  # read through its address above
    _ = len(kept.slots)
    _ = len(lab.codes)
    var t = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=totals_at)
    if det:
        if word == CV_RESULT_ZERO_CLASS:
            count[] = 0
        if lab.classes.count() != 2:
            raise Error("ValueError: Only one class is present in y_true. Detection error tradeoff curve is not "
                        + "defined in that case.")
        if word == CV_RESULT_ZERO_CLASS:
            raise Error("ZeroDivisionError: float division by zero")
        if curves.there() and len(curves.answers.made) > 0:
            curves.land(["fpr", "fnr", "thresholds"], [count[], count[], count[]], res)
            return res.mint()
        return 0
    if t[unsafe_offset=0] <= 0:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "No negative samples in y_true, false positive value should be "
                   + "meaningless")
    if t[unsafe_offset=1] <= 0:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "No positive samples in y_true, true positive value should be "
                   + "meaningless")
    # a class of zero weight keeps its curve, NaN rates for that class (x_metrics/curve_out.mojo `co_emit_unit`): the ROC
    # program answers CV_RESULT_ZERO_CLASS for DET only (`co_det_unit`), so its "no curve" branch here, which no call
    # reached, is deleted
    var m = counts[0]
    _ = totals
    if curves.there():
        curves.land(["fpr", "tpr", "thresholds"], [m, m, m], res)
        return res.mint()
    res.cut("fpr", m)
    res.cut("tpr", m)
    res.cut("thresholds", m)
    return res.mint()


# ---- ranking_report


def _ranking_report(a: FnWords, q: FnWords) raises -> Int:
    """ranking_report (op FN_RANKING_REPORT; lane old-python-core r2 F12): the old bindings/metrics_exp_curve_door.mojo
    `_ranking_report` (:479-552) in its order: the targets (`mx_resident_targets`: the multilabel refusal, the rank
    rule, the encoding), MORE THAN TWO CLASSES REFUSED (:492-493), pos_label (`mx_pos_label`, as `_curve`), the empty
    refusal, the scores 1-D (`mx_scores`), the weights, then ONE CV_REPORT run (core/metrics_exp_curve_run.mojo
    `curve_sized_run`) with the curves when include_curves (int FI_FORM). The numeric_mode refusal is the schema row's
    (identical only). The RESULT: "roc_auc", "average_precision" (floats); with the curves "roc_fpr", "roc_tpr",
    "roc_thresholds" and "pr_precision", "pr_recall", "pr_thresholds" (the RESULT's own buffers at n + 1, cut: no
    copy); its notices: ROC's one class (UndefinedMetricWarning), no positive class (UserWarning); the AP fold's zero
    division raised in Python's words. CARE: once per call, as `_curve`: one encode, one parallel flag map, one run."""
    var caller = String("ranking_report")
    var n = q[unsafe_offset=FI_N]
    var curves = q[unsafe_offset=FI_FORM] != 0
    if not a[unsafe_offset=FA_PRED]:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    fn_refuse_multilabel(fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE]), "y_true", caller)
    fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_DTYPE], "y_true")
    var lab = fn_lab_of(a, q, FA_TRUE, n, "y_true")
    if lab.classes.count() > 2:
        raise Error("ValueError: ranking_report currently requires binary targets")
    var pos = fn_curve_pos(lab.classes, fn_given(q, _FI_POS_GIVEN), q[unsafe_offset=FI_POS], a[unsafe_offset=FA_POS_TEXT], q[unsafe_offset=FI_POS_LENGTH])
    if n <= 0:
        raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
    if q[unsafe_offset=FI_COLS] > 1:
        raise Error("ValueError: mojolearn " + caller + ": y_score must be 1-D, got shape (" + String(n) + ", " + String(q[unsafe_offset=FI_COLS])
            + ")")
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        metric_check_weights(a[unsafe_offset=FA_WEIGHTS], n, caller)
    # THE KEPT INPUTS (`_log_loss`)
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var flags_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab,
                                 fn_flag_table(lab.classes, pos), kept, mapped)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_PRED], n, kept)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_WEIGHTS], n, kept)
    var res = FnOut()
    var values: Array[Float64, 2] = [0.0, 0.0]
    var counts: Array[Int, 2] = [0, 0]
    var outs: Array[Int, 6] = [0, 0, 0, 0, 0, 0]
    var lent = CurveLent(curves and fn_answers_there(a, lab))  # lane w928: the six rows stay there (`_curve`)
    if curves and not lent.there():
        # the six curve rows at the bound n + 1 (the door's sized outputs), made only with the curves
        outs[0] = res.vector("roc_fpr", MEMBER_F64, n + 1)
        outs[1] = res.vector("roc_tpr", MEMBER_F64, n + 1)
        outs[2] = res.vector("roc_thresholds", MEMBER_F64, n + 1)
        outs[3] = res.vector("pr_precision", MEMBER_F64, n + 1)
        outs[4] = res.vector("pr_recall", MEMBER_F64, n + 1)
        outs[5] = res.vector("pr_thresholds", MEMBER_F64, n + 1)
    var word = curve_sized_run(route.with_kept(kept), CV_REPORT, a[unsafe_offset=FA_PRED], flags_at, a[unsafe_offset=FA_WEIGHTS], n,
                               1 if curves else 0, List[Int](), Int(values.unsafe_ptr()), Int(counts.unsafe_ptr()),
                               Int(outs.unsafe_ptr()) if curves else 0, lent)
    _ = outs  # the request's addresses, alive past the call
    _ = len(mapped)  # read through its address above
    _ = len(kept.slots)
    _ = len(lab.codes)
    if (word & CV_REPORT_ZERO_DIVISION) != 0:
        raise Error("ZeroDivisionError: float division by zero")
    if (word & CV_REPORT_ONE_CLASS) != 0:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "Only one class is present in y_true. ROC AUC score is not defined in "
                   + "that case.")
    if (word & CV_REPORT_NO_POSITIVE) != 0:
        res.notice(FN_NOTICE_USER, "No positive class found in y_true, recall is set to one for all thresholds.")
    res.f64("roc_auc", values[0])
    res.f64("average_precision", values[1])
    if lent.there():
        var r = counts[0]
        var p = counts[1]
        lent.land(["roc_fpr", "roc_tpr", "roc_thresholds", "pr_precision", "pr_recall", "pr_thresholds"],
                  [r, r, r, p, p, p - 1], res)
    elif curves:
        res.cut("roc_fpr", counts[0])
        res.cut("roc_tpr", counts[0])
        res.cut("roc_thresholds", counts[0])
        res.cut("pr_precision", counts[1])
        res.cut("pr_recall", counts[1])
        res.cut("pr_thresholds", max(counts[1] - 1, 0))  # the PR thresholds are one shorter (the door's :547)
    _ = values
    _ = counts
    return res.mint()


def metrics_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != METRICS_FN_ADDRESSES or np != METRICS_FN_INTS or nf != METRICS_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: metrics function entry: the request layout differs")
        if operation < 0 or operation >= METRICS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown metrics function " + String(operation))
        var a = FnWords(unsafe_from_address=aa)
        var q = FnWords(unsafe_from_address=pp)
        if q[unsafe_offset=FI_N] < 0 or not a[unsafe_offset=FA_PROGRAM]:
            raise Error("RuntimeError: metrics function entry: the request layout differs")
        var word = 0
        var f = FnFloats(unsafe_from_address=ff)
        var lent = MetricLent()
        # silhouette's sample and its metric's own distances (metrics/silhouette_forms.mojo), before its lent arrays become slots
        var taken = SilhouetteRequest()
        if operation == FN_SILHOUETTE_SAMPLES or operation == FN_SILHOUETTE_SCORE:
            silhouette_request(a, q, f, operation == FN_SILHOUETTE_SAMPLES, lent, taken)
        # lane w911: the arrays lent on the device, each a slot from here on (metrics/metrics_fn_lent.mojo). One test of a
        # call's three dtype words together; the regression ops (whose int 27 is a count) and consensus_score's lists read
        # their own words
        if fn_request_lent(q) and operation != FN_REG_REPORT and operation != FN_CONSENSUS and (
                operation < FN_R2 or operation > FN_RMSE):
            fn_lent_request(operation, a, q, lent)
        if operation == METRICS_FN_LOG_LOSS:
            word = _log_loss(a, q)
        elif operation == METRICS_FN_ROC_CURVE or operation == METRICS_FN_DET_CURVE:
            word = _curve(operation == METRICS_FN_DET_CURVE, a, q)
        elif operation >= FN_R2 and operation <= FN_RMSE:
            word = metrics_fn_regression(operation, a, q, f)
        elif operation == FN_REG_REPORT:
            word = metrics_fn_regression_report(a, q, f)
        elif operation == FN_RANKING_REPORT:
            word = _ranking_report(a, q)
        elif operation == FN_CM_THRESHOLDS:
            word = fn_cm_thresholds(a, q)
        elif operation == FN_METRIC_THRESHOLDS:
            word = fn_metric_thresholds(a, q)
        elif operation == FN_CALIBRATION:
            word = fn_calibration_curve(a, q)
        elif operation == FN_CONSENSUS:
            word = fn_consensus_score(a, q)
        elif (operation <= FN_F1 or (operation >= FN_BALANCED_ACCURACY and operation <= FN_ZERO_ONE)):
            # 3 .. 7 and 23 .. 33 (the classification label metrics)
            word = metrics_fn_cls(operation, a, q, f)
        elif operation == FN_ROC_AUC or operation == FN_PR_CURVE or (
                operation >= FN_AVERAGE_PRECISION and operation <= FN_HINGE):
            word = metrics_fn_scores(operation, a, q, f)
        else:
            # 10 .. 22 and 40 .. 45 (the clustering metrics)
            word = metrics_fn_cluster(operation, a, q, f)
        _ = lent^  # the slots the op's runs read: freed now, after its last wait
        taken.keep()
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
