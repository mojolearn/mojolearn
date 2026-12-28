# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEARCH SCORERS, TYPED (lane mf-metric4, 2026-11-23): the scorer names
`get_scorer` accepts that a search over native members scores in its RUN
(core/msel_search_run.mojo), one code each, and the one function that turns
a fold side's truth and the member's response into the scorer's value. No
Python: no Python object parameter, field, local or import.

A scorer is (the metric, its fixed options, its sign, the member response it
reads), as python/mojolearn/model_selection.py `_scorer_table` builds it. The
value comes from THE METRIC'S OWN PROGRAM BUILDER, the one its public door
calls (bindings/metrics_reg_run.mojo `reg_metric_run`,
bindings/mcls_classify_run.mojo `label_metric_run` / `log_loss_run`,
bindings/mcls_ranking_run.mojo `roc_auc_run`), run through the operation's
x_metrics route (`MetricRoute`, `metric_inputs_run`). One body per metric.

The member response (`msel_scorer_op`) is the scorer's `response_method`:
`predict` (class codes for the label metrics and accuracy, float32 targets
for the regression metrics), `predict_proba` (rows x classes), or, for
'roc_auc', `decision_function` when the estimator's class has it, else
`predict_proba` (two codes: the UNPACK reads the class's methods once, as
the scorer's `_scorer_response` does). The scorers of `_BINARY_PROBA`
('roc_auc', 'neg_log_loss') read `predict_proba[:, 1]` of a two-class
member; the RUN hands that one column.

THE BINARY LABEL SCORERS (lane mf-search4b): 'f1', 'precision', 'recall'
and 'jaccard' (average 'binary', pos_label=1) read their positive label as
a CLASS CODE the UNPACK maps from the label value (the search plan's
`positives`), through bindings/mcls_classify_run.mojo `label_binary_run`.

THE CURVE, PROBABILITY, TOP-K AND CLUSTERING SCORERS (lane mf-score5):
'average_precision' (its pos_label=1 a class code, the scorer's response
rule: decision_function when the class has it, else predict_proba; a binary
member hands the positive's column, a decision negated when the positive is
the first class, as `_get_response_values` does; more than two classes
take the one-vs-rest 'macro' curves), 'neg_brier_score' (predict_proba;
the label marks of `_pos_label(None, ...)` read at UNPACK), 'top_k_accuracy'
(k=2, the same response rule), and 'normalized_mutual_info_score' /
'adjusted_mutual_info_score' (predict labels against the true labels, a
classifier member's codes) run THE BUILDERS THEIR DOORS CALL
(bindings/metrics_exp_curve_run.mojo `average_precision_run` / `top_k_run`,
bindings/metrics_exp_rank_run.mojo `brier_run`,
bindings/metrics_exp_common_run.mojo `cluster_mi_run`).

THE METRIC WARNINGS (lane mf-score5): every builder answers the warnings its
public metric raises (ill-defined precision / recall / f-score / jaccard,
y_pred classes not in y_true, an r2 / d2 of fewer than two samples, k >=
n_classes); `msel_scorer_value` appends them as notice words
(core/member_notices.mojo MEMBER_NOTICE_METRIC_*), raised at PACK.

THE CLUSTER LABEL-PAIR SCORERS (lane mf-cluster5): 'rand_score',
'adjusted_rand_score', 'mutual_info_score', 'homogeneity_score',
'completeness_score', 'v_measure_score' and 'fowlkes_mallows_score' run
core/metrics_cluster_table.mojo `cluster_pair_run`, the typed RUN their
public doors call, over the metrics image's entry the UNPACK resolved once
(the image's own body: device kernels on a GPU image, the oracle loops on
the CPU column). A CLUSTERER member (no class codes: a search over KMeans
and the other clusterers, `classes` 0) is scored by these and by NMI / AMI
on its predicted cluster ids against the true labels, which the search
hands as float32 words of integer labels (the regressor kind's target
words); they are read back as int32 labels, exactly.

A MAKE_SCORER SCORER (lane mf-cluster5): a native `make_scorer` whose
metric, kwargs and response method are a table row's is that row, its sign
flipped when its greater_is_better differs.

THE SCORER'S OPTIONS (lane mf-tail5b, one layout for every kwarg): the
UNPACK reads a make_scorer's kwargs ONCE into `MselScorerOptions` (the sign
flip, a given pos_label, top_k's k, fbeta's beta, zero_division and a
`labels` list as class codes); the search kind carries them as one word
group per scorer (`msel_scorer_group_words` / `msel_scorer_group_read`, the
only writer and reader of that layout) and `msel_scorer_row` applies them to
the table row. 'fbeta' is the F row of its average with its beta.

A POS_LABEL THAT IS NOT ONE OF THE LABELS (lane mf-cluster5): the binary
label scorers' positive word SCORER_POSITIVE_ABSENT (integer labels, 1 not
among them) or SCORER_POSITIVE_KIND (labels of another type) makes each
side raise the door's words (bindings/mcls_classify_door.mojo
`_set_wise_labels`, with the side's present labels as `label_words` spell
them), or, with fewer than two labels present, score the absent positive
as the door does (0.0 and its ill-defined warning).

THE LAST SCORER OPTIONS (lane mf-score6), read at UNPACK into the word group:
- average=None on an averaged label row: the epilogue's per-label binary64
  values (bindings/mcls_classify_run.mojo `label_metric_options_run`, avg
  LBL_NONE). scikit-learn's `_Scorer._score` returns `sign * array`; its
  model_selection/_validation.py `_score` takes `.item()` of the answer and
  raises "scoring must return a number, got %s (%s) instead. (scorer=%s)"
  for anything that is not then a number. That check runs after the
  scorer's try, so a numeric error_score never replaces it. In a search the
  RUN does the same: one label (a `labels` list of one, or one present
  label) scores its value; more raise those words (SCORER_NUMBER_WORDS) and
  the search raises them whatever the error_score.
- average='samples': scikit-learn's own metrics refuse it on 1-D targets;
  each side here raises its words; multilabel targets are scored by it
  (`_multi_output_value`).
- sample_weight given to make_scorer: the weights' float32 bits ride the
  selection words; every row whose metric has the parameter runs its door's
  weighted program (one body); each side checks the length and values in
  the door's words, as scikit-learn passes the same kwarg to every side.
  A metric without the parameter refuses per side. Weights given to a
  search's fit reach no scorer: scikit-learn routes fit parameters to the
  estimator's fit only (without metadata routing), and Mojolearn's search
  `fit(X, y, groups)` takes none.
- a float pos_label: the binary label rows and brier refuse it per side as
  their doors' `_classification_labels` does (SCORER_FLOAT_POS_WORDS);
  average_precision's door compares it by value, and so does the UNPACK.

THE METRIC ROWS (lane mf-fitadm7): a native make_scorer whose metric has no
get_scorer name but a typed program is a row too, matched by its metric
(`msel_scorer_metric_code`): zero_one_loss (normalize True / False) and
hamming_loss over the COUNT tail (bindings/mcls_classify_run.mojo
`label_count_run`, the program bindings/metrics_exp_cls_door.mojo
`_cm_count` runs), sample_weight as the other weighted rows take it.

EVERY REMAINING SCORER, TYPED (lane mf-score8): a native make_scorer over
any connected metric that returns one number for 1-D targets and has a
typed program is a row, its kwargs read ONCE at UNPACK into the word group:
- the regression metrics (`reg_metric_options_run`, the one body of
  bindings/metrics_reg_door.mojo): mean_pinball_loss and d2_pinball_score
  (`alpha`), mean_tweedie_deviance and d2_tweedie_score (`power`, printed
  as given in the Tweedie domain words), `multioutput` on a 1-D target
  ('raw_values', 'uniform_average', r2 / explained variance's
  'variance_weighted': the door's program of that rule, one output's value),
  `force_finite` (r2, explained variance);
- accuracy_score normalize=False (the COUNT tail's correct count,
  `label_count_run` CNT_CORRECT), balanced_accuracy_score adjusted=True,
  log_loss normalize=False, top_k_accuracy_score normalize=False,
  brier_score_loss scale_by_half (the flag word: -1 'auto', 0, 1);
- cohen_kappa_score (`labels` as class codes in their order, `weights`,
  `replace_undefined_by`; bindings/mcls_classify_run.mojo `kappa_run`, the
  program its door now builds through `kappa_stages`), its two warnings as
  notice words (MEMBER_NOTICE_METRIC_KAPPA);
- a REGRESSION scorer on a CLASSIFIER: scikit-learn scores the predicted
  labels as numbers. The UNPACK reads each fit label's value once (an
  integer, a bool or a real as float32 words; a string as `float(label)`
  when that converts) into two words per label (the value's bits, its kind
  word `SCORER_LABEL_*`); each side maps its codes onto them and runs the
  regression row's program. A string that does not convert raises
  NumPy's words ("could not convert string to float: <repr>", y_true's rows
  first) and median_absolute_error / max_error, which check their targets
  with dtype='numeric', refuse string labels in scikit-learn's words
  (`SCORER_NUMERIC_WORDS`).
A kwarg value the metric's door refuses (a bad multioutput string, custom
multioutput weights on 1-D targets, an alpha outside [0, 1], a power that
is no real, a normalize that is no bool, kappa weights of another name, a
repeated or other-kind `labels` entry) is ONE MORE LABEL WORD the UNPACK
appends (`refuse_word`), raised per side in that door's words, so the
error_score rule applies as scikit-learn's scorer error would.
"""
from std.memory import bitcast
from checks.numerics import identical_mul64
from core.arena_prog_run import MetricRoute
from core.arena_prog_run import metric_inputs_run  # audit seams: `label_accuracy_value`'s run (back from core)
from core.labels_accuracy_plan import label_accuracy_plan  # audit seams: its plan
# LANE seams (2026-12-10): THIS MODULE IS THE SCORER'S VALUE, the metrics' half of the former
# model_selection/msel_scorer_run.mojo (moved here by git mv; the module note above is unchanged). Its table half (the
# codes, `MselScorer`, the rows, the lookups, the group words and the predicates) moved unchanged to
# core/msel_scorer_words.mojo, imported back below; the metric codes are core/metric_codes.mojo's. The model-selection
# code reaches `msel_scorer_value` through core/seam_scorer.mojo (the direct call in the single library; one metricsfn
# unit call per scored side in a split build), so no model-selection module imports a metric run (rule b).
from metrics.metrics_reg_run import reg_metric_options_run, reg_metric_caller, reg_metric_d2
from metrics.mcls_classify_run import (
    label_metric_options_run, label_binary_options_run, label_count_run, log_loss_options_run, kappa_run, clr_run,
)
from metrics.mcls_ranking_run import roc_auc_run, roc_auc_options_run
from metrics.metrics_exp_curve_run import average_precision_run, top_k_options_run, AP_MACRO, AP_NONE, AP_SAMPLES
from metrics.metrics_exp_rank_run import brier_options_run, hinge_run, d2_proba_run
from metrics.metrics_exp_rank_run import rank_request_run, RK_COVERAGE, RK_LRAP, RK_RANKLOSS
# lane w1033: multilabel targets, the public functions' programs
from metrics.mcls_multilabel_run import (
    ml_count_run, ml_proba_run, ml_rank_run, ml_set_value, ML_BRIER, ML_D2_BRIER, ML_D2_LOG, ML_LOG_LOSS, ML_MACRO, ML_MICRO,
    ML_NONE, ML_SAMPLES, ML_WEIGHTED,
)
from metrics.metrics_exp_common_run import cluster_mi_run
from core.metric_codes import (
    REG_MSE, REG_MAE, REG_RMSE, REG_MEDAE, REG_MAX_ERROR, LBL_JACCARD, LBL_BALANCED, LBL_PRECISION, LBL_RECALL,
    LBL_MCC, CNT_LOSS, CNT_COUNT, ROC_BINARY, ROC_OVO, ROC_OVO_WEIGHTED, ROC_OVR_MICRO, ROC_OVR_NONE, ROC_OVR_WEIGHTED,
)
from core.msel_scorer_words import (
    MselScorer, SCORER_CPU_FAST_WORDS, SCORER_FLOAT_POS_WORDS, SCORER_LABEL_NUMBER, SCORER_LABEL_UNREAD,
    SCORER_NUMBER_WORDS, SCORER_NUMERIC_WORDS, SCORER_POSITIVE_ABSENT, SCORER_POSITIVE_KIND, SCORER_REAL_WORDS,
    SCORER_WEIGHTS_EMPTY, _CL_AMI, _CL_PAIR, _CNT_CORRECT, _CNT_HAMMING, _F_ACCURACY, _F_AP, _F_BINARY, _F_BRIER,
    _F_CLR, _F_CLUSTER, _F_COUNT, _F_D2P, _F_HINGE, _F_KAPPA, _F_LABEL, _F_LOG_LOSS, _F_RANKS, _F_REG, _F_ROC, _F_TOP_K,
    RANKS_COVERAGE, RANKS_PRECISION,
    _kernel_row, _multi_type, _nan64, msel_scorer_float_labels, msel_scorer_float_proba,
    msel_scorer_pos_words, msel_scorer_positive_kind,
)
from core.entry_table import EntryRef, entry_ref_unresolved
from metrics.metrics_entry_table import MR_R2, MR_MSE, MR_MAE, MR_RMSE
from core.native_descriptor_call import native_descriptor_call
from core.host_finite_scan import host_all_finite_f32
from metrics.metrics_cluster_table import cluster_pair_run, cluster_union_codes
# a response on the device (lane w708c, `msel_scorer_value`)
from metrics.metrics_cluster_table import cluster_slots_run
from metrics.metric_side_run import side_on_device, side_all_finite, side_host_marks, side_marks, side_ranks
from metrics.slot_ops import (
    MS_RAND, MS_ARI, MS_MI, MS_FM, MS_HOMOG, MS_COMPL, MS_V_MEASURE, MS_R2, MS_MSE, MS_MAE, MS_RMSE,
)
from core.metric_codes import (
    CLUSTER_OP_RAND, CLUSTER_OP_ADJUSTED_RAND, CLUSTER_OP_MUTUAL_INFO, CLUSTER_OP_HOMOGENEITY, CLUSTER_OP_COMPLETENESS,
    CLUSTER_OP_V_MEASURE, CLUSTER_OP_FOWLKES_MALLOWS,
)
from core.arena_prog_run import MetricKeptInputs
from core.fold_x_word import fold_x_slot
from core.member_notices import (
    member_notice_add, MEMBER_NOTICE_METRIC_PRF, MEMBER_NOTICE_METRIC_JACCARD, MEMBER_NOTICE_METRIC_BALANCED,
    MEMBER_NOTICE_METRIC_FEW, MEMBER_NOTICE_METRIC_TOP_K, MEMBER_NOTICE_METRIC_KAPPA, MEMBER_NOTICE_METRIC_CLR,
    MEMBER_NOTICE_METRIC_ROC_ONE,
)
from core.member_notice_code_proba_sum import MEMBER_NOTICE_PROBA_SUM
from core.member_notice_code_no_positive import MEMBER_NOTICE_NO_POSITIVE
# ONE BODY (audit-p3-m-mlpseq SHARED NEED 2): NumPy's array repr is core/numpy_array_repr.mojo's
from core.numpy_array_repr import numpy_float_array_repr as _numpy_array_repr
from core.member_abi import (
    MEMBER_OP_PREDICT, MEMBER_OP_PREDICT_PROBA, MEMBER_OP_DECISION, MEMBER_OP_TRANSFORM, MEMBER_F64, MEMBER_I64,
    MEMBER_I32,
)

# (lane seams, 2026-12-10: the scorer table, from SCORER_MEMBER through `msel_scorer_d2_proba`, moved unchanged to
# core/msel_scorer_words.mojo, imported back above.)


# audit seams (2026-12-10): accuracy's program run stays with the scorer's VALUE (its only caller is `msel_scorer_value` below, once per scored side);
# core/msel_scorer_words.mojo holds the table's words and rules only. Statements unchanged from
# model_selection/msel_scorer_run.mojo at f53987b0d1.
def label_accuracy_value(route: MetricRoute, truth: Int, pred: Int, count: Int, classes: Int) raises -> Float64:
    """`label_accuracy_value` unweighted."""
    return label_accuracy_value(route, truth, pred, count, classes, 0)


def label_accuracy_value(route: MetricRoute, truth: Int, pred: Int, count: Int, classes: Int,
                         w: Int) raises -> Float64:
    """`accuracy_score(y_true, y_pred)` of one side through the native metric
    program (the plan `labels_accuracy` runs; codes in 0 .. classes-1; was
    core/msel_search_run.mojo `_accuracy`). `w` (lane mf-score6): count
    float32 sample weights (0: none), the program's third input as the
    door's weighted accuracy reads them."""
    var acc = label_accuracy_plan(count, classes, w != 0)
    var addresses: List[Int] = [truth, pred]
    var sizes: List[Int] = [count, count]
    if w != 0:
        addresses.append(w)
        sizes.append(count)
    var arena = metric_inputs_run(route, acc.program, addresses, sizes)
    var value = arena.f64(acc.result_offset + 8)
    _ = acc^
    return value


def _target_words(values: List[Float64], two_d: Bool, cols: Int) -> String:
    """`type_of_target` of a response block (count x `cols` when `two_d`):
    1-D 'binary' / 'multiclass' / 'continuous'; 2-D 'multilabel-indicator'
    (only 0 / 1 values, more than one column), 'multiclass-multioutput'
    (integral), 'continuous-multioutput' (any value not integral)."""
    var integral = True
    var zero_one = True
    for i in range(len(values)):  # driver-loop: over the block's values (their kind)
        var v = values[i]
        if not (v - v == 0.0) or Float64(Int(v)) != v:
            integral = False
        if v != 0.0 and v != 1.0:
            zero_one = False
    if two_d and cols > 1:
        if not integral:
            return String("continuous-multioutput")
        return String("multilabel-indicator") if zero_one else String("multiclass-multioutput")
    var kinds: List[String] = ["binary", "multiclass", "continuous"]
    return kinds[_target_type(values)]


def _wrong_response_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer,
                          truth: Int, response: Int, count: Int, classes: Int, cols: Int, positive: Int,
                          mut notices: List[Float64]) raises -> Float64:
    """Lane mf-r9d round b (door :3881): a METRIC ROW whose make_scorer
    response_method tuple resolved, on a classifier, to another response than
    its metric reads (scikit-learn's `_check_response_method` takes the first
    the class has; utils/_response.py hands a binary classifier's
    predict_proba as classes[-1]'s column, its decision 1-D, a multiclass
    one's 2-D block). A LABEL row: `_check_targets` (metrics/_classification.py
    lines 116-138) types y_true ('binary' / 'multiclass' by the side's
    present labels) and the response; different kinds raise "Classification
    metrics can't handle a mix of ..."; an integral response of y_true's kind
    would be read as labels, which no typed row does (refused natively).
    HINGE_LOSS over predict_proba (or its log): the probabilities are the
    decision values (lines 3553-3613), a binary member's classes[-1] column;
    over predict: more than two present labels raise its 1-D shape words, two
    or fewer score the predicted labels' values as decisions (scikit-learn's
    binary branch; the UNPACK hands the fit labels' value words)."""
    var present = _present_count(truth, count, classes) if classes > 0 else 0
    var width = max(cols, 1)
    var binary_column = classes == 2 and width == 2 and row.op == MEMBER_OP_PREDICT_PROBA
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
    var plain = row
    plain.wrong = False
    if row.family == _F_HINGE:
        if row.op == MEMBER_OP_PREDICT:
            if present > 2:
                raise Error("ValueError: The shape of pred_decision cannot be 1d arraywith a multiclass target. "
                            + "pred_decision shape must be (n_samples, n_classes), that is (" + String(count) + ", "
                            + String(present) + "). Got: (" + String(count) + ",)")
            # lane w3f3-b: two or fewer labels score the predicted labels' VALUES
            # as the decisions, as scikit-learn 1.9 does (metrics/_classification.py
            # `hinge_loss`, binary branch: `check_array(pred_decision,
            # ensure_2d=False)` (dtype='numeric': string labels refuse), then
            # `margin = y_true * pred_decision` with y_true binarized -1 / +1 by
            # LabelBinarizer over the labels y_true holds): the decision row's own
            # program over those values (`hinge_run`, one column).
            if row.lv_n != classes:
                raise Error("member ABI: hinge_loss over predict needs one value per fit label")
            var kinds = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
            for c in range(row.lv_n):  # small-loop(the fit labels: their kinds)
                if Int(kinds[unsafe_offset=2 * c + 1]) != SCORER_LABEL_NUMBER:
                    raise Error(SCORER_NUMERIC_WORDS)
            var decisions = List[Float32]()
            _label_floats(label_words, row, response, count, decisions)
            var as_decision = plain
            as_decision.op = MEMBER_OP_DECISION
            var hinge_value = msel_scorer_value(route, cluster, label_words, as_decision, truth,
                                                Int(decisions.unsafe_ptr()), count, classes, 1, positive, notices)
            _ = len(decisions)  # read by the program above
            return hinge_value
        if binary_column:
            var column = List[Float32](length=max(count, 1), fill=0.0)
            for i in range(count):  # driver-loop: over the side's rows (classes[-1]'s probability column)
                column[i] = src[unsafe_offset=2 * i + 1]
            var value = msel_scorer_value(route, cluster, label_words, plain, truth, Int(column.unsafe_ptr()), count,
                                          classes, 1, positive, notices)
            _ = len(column)  # read by the program above
            return value
        return msel_scorer_value(route, cluster, label_words, plain, truth, response, count, classes, width, positive,
                                 notices)
    var values = List[Float64](capacity=max(count * width, 1))
    var two_d = width > 1 and not binary_column
    if binary_column:
        for i in range(count):  # driver-loop: over the side's rows (classes[-1]'s column)
            values.append(Float64(src[unsafe_offset=2 * i + 1]))
    else:
        for i in range(count * width):  # driver-loop: over the side's response words
            values.append(Float64(src[unsafe_offset=i]))
    var kind_true = String("binary") if present <= 2 else String("multiclass")
    var kind_pred = _target_words(values, two_d, width)
    var merged = (kind_true == "binary" or kind_true == "multiclass") and (kind_pred == "binary"
                                                                           or kind_pred == "multiclass")
    if kind_true != kind_pred and not merged:
        raise Error("ValueError: Classification metrics can't handle a mix of " + kind_true + " and " + kind_pred
                    + " targets")
    var asked = String("decision_function") if row.op == MEMBER_OP_DECISION else String("predict_proba")
    raise Error("NotImplementedError: mojolearn: a classification metric over integral " + asked + " values read "
                + "as labels is not served natively by a search; pass response_method='predict'")


# (lane seams: `msel_scorer_float_proba` moved unchanged to core/msel_scorer_words.mojo.)


def _shape_text(count: Int, width: Int, two_d: Bool) -> String:
    """A NumPy shape as Python prints it: (n,) or (n, k)."""
    if two_d:
        return "(" + String(count) + ", " + String(width) + ")"
    return "(" + String(count) + ",)"


def _py_float_text(v: Float64) -> String:
    """`str()` of a NumPy float label (`lb.classes_[0]`): an integral value
    prints with '.0'."""
    if v - v == 0.0 and abs(v) < 1.0e15 and Float64(Int(v)) == v:
        return String(Int(v)) + ".0"
    return String(v)


# ------------------------------------------------- lane w3f2-cal: printed y_true
# scikit-learn prints y_true in some refusals: a continuous y_true in
# LabelBinarizer (`repr` of the one-tuple (y_true,), utils/multiclass.py
# line 111) and the labels of an integer y as integers. These helpers build
# NumPy's default text natively (numpy/_core/arrayprint.py: floatmode
# 'maxprec', precision 8, linewidth 75, threshold 1000, edgeitems 3). They
# run only on a refusal path, never to score.


# The float body that was here (`_NpDigits`, `_np_digits`, `_np_round`, `_np_spaces`, `_np_float_elements`,
# `_np_extend`, `_numpy_array_repr`) moved to core/numpy_array_repr.mojo (lane AUDIT-P3-M-MLPSEQ, ONE BODY with the
# neural doors' class reprs; wired by lane W1C-CORE, audit-p3-m-mlpseq SHARED NEED 2): imported above as
# `_numpy_array_repr`. Its float64 digits now come from schema_float_repr (exact; the CFIX-2 "0.3" bug of
# `String(Float64)`): refusal texts only, no bits.


def _given_int(row: MselScorer) -> Bool:
    """The search was given an integer y (THE GIVEN y, MEMBER_I64 / _I32):
    scikit-learn prints its labels as integers."""
    return row.given != 0 and row.outs <= 1 and (row.given_dtype == MEMBER_I64 or row.given_dtype == MEMBER_I32)


def _label_text(row: MselScorer, v: Float64) -> String:
    """`str()` of one label of the side's y_true (`lb.classes_[0]`): an
    integer y's as an integer, a float y's as a NumPy float (`_py_float_text`)."""
    if _given_int(row):
        return String(Int(v))
    return _py_float_text(v)


def _labels_text(row: MselScorer, values: List[Float64]) -> String:
    """`str()` of the side's distinct labels (np.unique(y_true)): an integer
    y's as NumPy prints an int array ("[0 1]", each right-aligned to the
    widest), a float y's as `_numpy_float_words`."""
    if not _given_int(row):
        return _numpy_float_words(values)
    var parts = List[String]()
    var width = 0
    for i in range(len(values)):  # small-loop(the labels)
        var text = String(Int(values[i]))
        width = max(width, text.byte_length())
        parts.append(text^)
    var out = String("[")
    for i in range(len(parts)):  # small-loop(the labels)
        if i > 0:
            out += " "
        out += _pad_left(parts[i], width)
    return out + "]"


def _unknown_label_words(row: MselScorer, truth: Int, count: Int) -> String:
    """scikit-learn 1.9.1's refusal of a continuous y_true in LabelBinarizer
    (utils/multiclass.py line 111: "Unknown label type: %s" % repr(ys), ys
    the one-tuple (y_true,)). y_true's values are THE GIVEN y's float64
    words at the side's rows when the search was given them, else the
    float32 targets, printed as a float32 array (a float32 y)."""
    var values = List[Float64](capacity=max(count, 1))
    var f32 = True
    if row.given != 0 and row.side_rows != 0 and row.outs <= 1 and row.given_dtype == MEMBER_F64:
        var g = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=row.given)
        var r = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.side_rows)
        for i in range(count):  # driver-loop: over the side's rows (printed words only, a refusal path)
            values.append(g[unsafe_offset=Int(r[unsafe_offset=i])])
        f32 = False
    else:
        var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)
        for i in range(count):  # driver-loop: over the side's rows (printed words only, a refusal path)
            values.append(Float64(t[unsafe_offset=i]))
    return "ValueError: Unknown label type: (" + _numpy_array_repr(values, f32) + ",)"


def _y_prob_range(response: Int, words: Int, less: Bool) raises:
    """scikit-learn 1.9.1's y_prob range checks (metrics/_classification.py
    `_validate_multiclass_probabilistic_prediction` lines 272-275 "lower
    than 0", `_validate_binary_probabilistic_prediction` lines 3675-3678
    "less than 0"): the largest word above 1 first, then the smallest below
    0, each printed as its float32 value (str(np.float32))."""
    if words <= 0:
        return
    var p = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
    var hi = p[unsafe_offset=0]
    var lo = p[unsafe_offset=0]
    for i in range(1, words):  # driver-loop: over the side's response words (one max/min pass)
        hi = max(hi, p[unsafe_offset=i])
        lo = min(lo, p[unsafe_offset=i])
    if hi > 1.0:
        raise Error("ValueError: y_prob contains values greater than 1: " + String(hi))
    if lo < 0.0:
        raise Error("ValueError: y_prob contains values " + (String("less") if less else String("lower"))
                    + " than 0: " + String(lo))


def _float_proba_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer,
                       truth: Int, response: Int, count: Int, cols: Int, positive: Int,
                       mut notices: List[Float64]) raises -> Float64:
    """Lane mf-r9d round b (door :4039): a probability or decision metric over
    a NON-classifier's raw answer (`cols` columns; a decision_function of one
    column is 1-D, a predict_proba is 2-D) and its float targets, in
    scikit-learn 1.9.1's order and words (metrics/_ranking.py `roc_auc_score`,
    `_multiclass_roc_auc_score`, `average_precision_score`,
    `top_k_accuracy_score`; metrics/_classification.py `log_loss`,
    `brier_score_loss`, `hinge_loss`, `d2_log_loss_score`, `d2_brier_score`,
    `_validate_multiclass_probabilistic_prediction`,
    `_validate_binary_probabilistic_prediction`,
    `_one_hot_encoding_multiclass_target`; utils/validation.py
    `column_or_1d`): the structural checks of the metric first, then y_true
    coded by its sorted distinct values (np.unique / LabelBinarizer /
    LabelEncoder order) and the classifier row's own program over the codes
    (a binary side hands its positive's column, as the classifier rows read
    one). Lane w3f2-cal: the y_prob range checks (`_y_prob_range`), a
    continuous y_true's LabelBinarizer words with its NumPy repr
    (`_unknown_label_words`) and an integer y's labels printed as integers
    (`_label_text`, `_labels_text`). Rows that do not sum to one warn
    (MEMBER_NOTICE_PROBA_SUM)."""
    if row.family == _F_ROC and row.metric == ROC_BINARY:
        return _float_roc_value(route, cluster, label_words, row, truth, response, count, cols, positive, notices)
    var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)
    var yt = List[Float64](capacity=max(count, 1))
    for i in range(count):  # driver-loop: over the side's rows (the targets as numbers)
        yt.append(Float64(t[unsafe_offset=i]))
    var kt = _target_type(yt)
    var kinds: List[String] = ["binary", "multiclass", "continuous"]
    var width = max(cols, 1)
    var two_d = row.op == MEMBER_OP_PREDICT_PROBA or width > 1
    var union = List[Float64]()
    for i in range(count):  # driver-loop: over the side's rows (the distinct values)
        var seen = False
        for j in range(len(union)):  # small-loop(the distinct values so far)
            seen = seen or union[j] == yt[i]
        if not seen:
            union.append(yt[i])
    for i in range(1, len(union)):  # small-loop(the distinct values: insertion sort, ascending)
        var v = union[i]
        var j = i - 1
        while j >= 0 and union[j] > v:  # small-loop(shift the larger values)
            union[j + 1] = union[j]
            j -= 1
        union[j + 1] = v
    var n = len(union)
    var codes = List[Int32](length=max(count, 1), fill=Int32(0))
    for i in range(count):  # driver-loop: over the side's rows (their codes)
        for j in range(n):  # small-loop(the distinct values)
            if union[j] == yt[i]:
                codes[i] = Int32(j)
    var scored = row
    var side_positive = -1
    var binary_pick = False  # hand the positive's column (2 columns) as the binary classifier rows read it
    if row.family == _F_ROC:
        # a multiclass roc_auc row (multi_class 'ovr' / 'ovo')
        if kt == 2:
            raise Error("ValueError: continuous format is not supported")
        if kt == 1 or width > 2:
            if not two_d:
                raise Error("ValueError: `y_score` needs to be of shape `(n_samples, n_classes)`, since `y_true` "
                            + "contains multiple classes. Got `y_score.shape=" + _shape_text(count, width, two_d)
                            + "`.")
            if n != width:
                raise Error("ValueError: Number of classes in y_true not equal to the number of columns in "
                            + "'y_score'")
        else:
            # binary targets: roc_auc_score's binary branch ignores multi_class
            return _float_roc_value(route, cluster, label_words, row, truth, response, count, cols, positive,
                                    notices)
    elif row.family == _F_LOG_LOSS or (row.family == _F_D2P and row.metric == 1) or (
            (row.family == _F_BRIER or row.family == _F_D2P) and two_d and width > 1):
        if row.family == _F_D2P and count < 2:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_FEW, 1.0)
            return _nan64()
        # lane w3f2-cal: the range checks come first (before the one-hot encode)
        _y_prob_range(response, count * width, False)
        if kt == 2:
            raise Error(_unknown_label_words(row, truth, count))
        if n == 1:
            raise Error("ValueError: y_true contains only one label (" + _label_text(row, union[0]) + "). Please "
                        + "provide the list of all expected class labels explicitly through the labels argument.")
        var wide = 2 if width == 1 else width
        if n != wide:
            raise Error("ValueError: y_true and y_prob contain different number of classes: "
                        + String(n if n > 2 else 2) + " vs " + String(wide) + ". Please provide the true labels "
                        + "explicitly through the labels argument. Classes found in y_true: "
                        + _labels_text(row, union))
        binary_pick = n == 2 and width == 2
        if (row.family == _F_BRIER or row.family == _F_D2P) and n == 2:
            scored.pos_given = True
            scored.pos_float = False
            side_positive = 1
    elif row.family == _F_BRIER or row.family == _F_D2P:
        # one probability column: `_validate_binary_probabilistic_prediction`
        if row.family == _F_D2P and count < 2:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_FEW, 1.0)
            return _nan64()
        if kt != 0:
            raise Error("ValueError: The type of the target inferred from y_true is " + kinds[kt] + " but should "
                        + "be binary according to the shape of y_prob.")
        # lane w3f2-cal: then the range checks, before the pos_label
        _y_prob_range(response, count * width, True)
        var pv: Float64
        var matched = True
        if row.pos_given and row.param_given:
            pv = row.param
        elif row.pos_given and positive == SCORER_POSITIVE_KIND:
            pv = 0.0
            matched = False  # a string pos_label: no float target equals it
        else:
            # pos_label None: 1 for {0, 1}, {-1, 1}, {0}, {-1}, {1}; else the
            # largest value (`_check_pos_label_consistency` refused, classes[-1])
            var standard = True
            for j in range(n):  # small-loop(the distinct values, at most two)
                standard = standard and (union[j] == 0.0 or union[j] == 1.0 or union[j] == -1.0)
            if n == 2 and union[0] == -1.0 and union[1] == 0.0:
                standard = False
            pv = 1.0 if standard else union[n - 1]
        for i in range(count):  # driver-loop: over the side's rows (positive or not)
            codes[i] = Int32(1) if matched and yt[i] == pv else Int32(0)
        n = 2
        scored.pos_given = True
        scored.pos_float = False
        side_positive = 1
    elif row.family == _F_AP:
        if kt == 2:
            raise Error("ValueError: continuous format is not supported")
        var pv = row.param if row.param_given else 1.0
        var absent = row.pos_float or positive == SCORER_POSITIVE_KIND
        var shown = String("1")
        if row.param_word >= 0 and row.param_word < len(label_words):
            shown = label_words[row.param_word].copy()
        if kt == 0:
            var found = False
            for j in range(n):  # small-loop(the present labels, at most two)
                found = found or (not absent and union[j] == pv)
            if n == 2 and not found:
                raise Error("ValueError: pos_label=" + shown + " is not a valid label. It should be one of "
                            + _labels_text(row, union))
            if two_d and width > 1:
                raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(count) + ", "
                            + String(width) + ") instead.")
            for i in range(count):  # driver-loop: over the side's rows (the positive's code)
                codes[i] = Int32(1) if found and yt[i] == pv else Int32(0)
            n = 2
            side_positive = 1
        else:
            if absent or (row.param_given and pv != 1.0):
                raise Error("ValueError: Parameter pos_label is fixed to 1 for multiclass y_true. Do not set "
                            + "pos_label or set pos_label to 1.")
            if not two_d or width != n:
                raise Error("ValueError: `y_score` needs to be of shape `(n_samples, n_classes)`, since `y_true` "
                            + "contains multiple classes. Got `y_score.shape=" + _shape_text(count, width, two_d)
                            + "`.")
    elif row.family == _F_TOP_K:
        if kt == 2:
            raise Error("ValueError: y type must be 'binary' or 'multiclass', got 'continuous' instead.")
        var score_classes = width if two_d else 2
        if kt == 0:
            if two_d and width != 1:
                raise Error("ValueError: `y_true` is binary while y_score is 2d with " + String(width) + " classes. "
                            + "If `y_true` does not contain all the labels, `labels` must be provided.")
            score_classes = 2
        elif not two_d:
            raise Error("ValueError: `y_score` needs to be of shape `(n_samples, n_classes)`, since `y_true` "
                        + "contains multiple classes. Got `y_score.shape=" + _shape_text(count, width, two_d) + "`.")
        if n != score_classes:
            raise Error("ValueError: Number of classes in 'y_true' (" + String(n) + ") not equal to the number of "
                        + "classes in 'y_score' (" + String(score_classes) + ").You can provide a list of all known "
                        + "classes by assigning it to the `labels` parameter.")
    elif row.family == _F_HINGE:
        if n > 2:
            if not two_d:
                raise Error("ValueError: The shape of pred_decision cannot be 1d arraywith a multiclass target. "
                            + "pred_decision shape must be (n_samples, n_classes), that is (" + String(count) + ", "
                            + String(n) + "). Got: " + _shape_text(count, width, two_d))
            if n != width:
                raise Error("ValueError: Please include all labels in y_true or pass labels as third argument")
        else:
            if two_d and width > 1:
                raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(count) + ", "
                            + String(width) + ") instead.")
            if kt == 2:
                raise Error(_unknown_label_words(row, truth, count))
            n = 2
    var classes = max(n, 2)
    var pred = response
    var pred_cols = width
    var column = List[Float32]()
    if binary_pick:
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
        column = List[Float32](length=max(count, 1), fill=0.0)
        for i in range(count):  # driver-loop: over the side's rows (the positive's probability column)
            column[i] = src[unsafe_offset=2 * i + 1]
        pred = Int(column.unsafe_ptr())
        pred_cols = 1
    elif classes == 2 and width == 1:
        pred_cols = 1
    var value = msel_scorer_value(route, cluster, label_words, scored, Int(codes.unsafe_ptr()), pred, count,
                                  classes, pred_cols, side_positive, notices)
    _ = len(codes)  # read by the program above
    _ = len(column)
    return value


def _float_roc_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                     response: Int, count: Int, cols: Int, positive: Int,
                     mut notices: List[Float64]) raises -> Float64:
    """Lane mf-r9d (door :3960): roc_auc_score(y_true, raw answer) of a
    non-classifier's side, in scikit-learn 1.9's order (metrics/_ranking.py
    `roc_auc_score` lines 708-747, `_average_binary_score`,
    `_binary_roc_auc_score`): `type_of_target(y_true)` multiclass, or binary
    with more than two score columns, is the multiclass branch, whose
    multi_class 'raise' refuses (the words the classifier rows raise);
    continuous fails `_average_binary_score` ("continuous format is not
    supported"); binary codes y_true by its sorted distinct values
    (`label_binarize(..., classes=np.unique(y_true))[:, 0]`: the larger value
    is positive). One class present warns and answers nan
    (`_binary_roc_auc_score`, MEMBER_NOTICE_METRIC_ROC_ONE); two score
    columns then refuse in `column_or_1d`'s words; one column is the
    classifier row's program over the codes (two classes, the score as the
    positive's)."""
    var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)
    var yt = List[Float64](capacity=max(count, 1))
    for i in range(count):  # driver-loop: over the side's rows (the targets as numbers)
        yt.append(Float64(t[unsafe_offset=i]))
    var kt = _target_type(yt)
    var width = max(cols, 1)
    if kt == 1 or (kt == 0 and width > 2):
        raise Error("multi_class must be in ('ovo', 'ovr')")
    if kt == 2:
        raise Error("ValueError: continuous format is not supported")
    # the sorted distinct values (at most two): each value's code
    var union = List[Float64]()
    for i in range(count):  # driver-loop: over the side's rows (the distinct values)
        var seen = False
        for j in range(len(union)):  # small-loop(the distinct values so far, at most two)
            seen = seen or union[j] == yt[i]
        if not seen:
            union.append(yt[i])
    if len(union) == 2 and union[0] > union[1]:
        var v = union[0]
        union[0] = union[1]
        union[1] = v
    if len(union) < 2:
        # one class present: `_binary_roc_auc_score` warns and answers nan
        # before roc_curve reads the score's shape
        member_notice_add(notices, MEMBER_NOTICE_METRIC_ROC_ONE, 1.0)
        return _nan64()
    if width == 2:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(count) + ", 2) instead.")
    var codes = List[Int32](length=max(count, 1), fill=Int32(0))
    for i in range(count):  # driver-loop: over the side's rows (their codes)
        if len(union) == 2 and yt[i] == union[1]:
            codes[i] = Int32(1)
    var value = msel_scorer_value(route, cluster, label_words, row, Int(codes.unsafe_ptr()), response, count, 2, 1,
                                  positive, notices)
    _ = len(codes)  # read by the program above
    return value


# (lane seams: `msel_scorer_float_labels` .. `msel_scorer_binary_column` moved unchanged to core/msel_scorer_words.mojo.)


def _prf_notices(metric: Int, bits: Int, mut notices: List[Float64]):
    """The public metric's warning of a precision / recall / f-score / jaccard
    epilogue (`label_metric_run`'s `warn`): the scorer's one metric
    (`warn_for` = its own name), once."""
    if metric == LBL_JACCARD:
        if bits != 0:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_JACCARD)
        return
    var which = 0 if metric == LBL_PRECISION else (1 if metric == LBL_RECALL else 2)
    var bit = 1 if which == 0 else (2 if which == 1 else 4)
    if (bits & bit) != 0:
        member_notice_add(notices, MEMBER_NOTICE_METRIC_PRF, Float64(which))


def msel_scorer_value(route: MetricRoute, row: MselScorer, truth: Int, response: Int, count: Int, classes: Int,
                      cols: Int, positive: Int, mut notices: List[Float64]) raises -> Float64:
    """`msel_scorer_value` with no cluster entry and no label words (the
    callers whose scorers read neither)."""
    return msel_scorer_value(route, entry_ref_unresolved(), List[String](), row, truth, response, count, classes,
                             cols, positive, notices)


def msel_scorer_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                      response: Int, count: Int, classes: Int, cols: Int, positive: Int,
                      mut notices: List[Float64]) raises -> Float64:
    """The scorer's value on one fold side: `truth` (count int32 class codes
    in 0 .. classes-1, or count float32 targets for a regression scorer),
    `response` the member's answer as the RUN placed it (count int32 codes,
    or count x `cols` float32 words: predictions, probabilities or decision
    values; one column after the `_BINARY_PROBA` column pick), `positive`
    the scorer's positive word (`msel_scorer_positive_kind`; -1 for none;
    SCORER_POSITIVE_ABSENT / _KIND: pos_label=1 is not a label). `cluster`:
    the metrics image's cluster entry (the label-pair scorers); `classes` 0
    with a clustering scorer: a clusterer's ids against float32 words of
    integer labels. `label_words`: the labels' reprs by class code (the
    door's refusal words).
    The public metric's warnings on this side are appended to `notices`
    (core/member_notices.mojo triples, in the metric's order). The metric's
    refusals raise its words (the caller's error rule applies).
    A RESPONSE ON THE DEVICE (lane w708c): `response` a fold X word
    (metrics/metric_side_run.mojo), which `route` carries as a kept input;
    `truth` host class codes, or for a regression scorer a fold X word too,
    its targets tested by the caller's own fit. The metric's kernels and
    programs read the slot: nothing per row comes home. Served for the
    scorers of `_device_family`."""
    var device = side_on_device(response)
    if device and (route.kept == 0 or not _device_family(row, classes)):
        raise Error("RuntimeError: scorer '" + String(row.name) + "' reads a host response")
    # Lane mf-score6, in the door's order (the call's keywords, then
    # bindings/mcls_classify_door.mojo `mc_pair`'s weights, then
    # `_set_wise_labels`' average): a sample_weight the metric does not take
    # (the scorer door's words), the weights' refusal read at UNPACK, their
    # length and values per side (bindings/metrics_reg_door.mojo
    # `_reg_weights`' words), average='samples' (refused for 1-D targets).
    # LANE mf-r9c: a probability row on a MULTI-OUTPUT classifier's side.
    # scikit-learn's `_get_response_values` reads `type_of_target` of the fold
    # estimator's `classes_` (a list, one array per output) before the metric
    # runs; a 'binary' list fails there (`_multi_classes`).
    var mclasses = -1
    var mwidths = List[Int]()
    if row.outs > 1 and row.counts_at != 0 and row.op != MEMBER_OP_PREDICT:
        mclasses = _multi_classes(row, label_words, mwidths)
        if mclasses == _MC_BINARY:
            raise Error("AttributeError: 'list' object has no attribute " + (String("'tolist'") if row.pos_given
                        else String("'shape'")))
    if row.w_n < 0:
        raise Error("TypeError: native metric received an unexpected keyword argument")
    # LANE mf-r9d (door :3789): the native scorer door's mode binding, after
    # its kwargs check and before the metric reads anything (`prepare`): the
    # other tier's image refused (its loader's words, read once at UNPACK),
    # then a host estimator's fast tier
    if row.tier_word >= 0:
        if row.tier_word >= len(label_words):
            raise Error("member ABI: a search scorer's numeric_mode refusal word is missing")
        raise Error(label_words[row.tier_word])
    if row.cpu_fast:
        raise Error(SCORER_CPU_FAST_WORDS)
    if row.wrong:
        # lane mf-r9d round b (door :3881): the metric over another response
        return _wrong_response_value(route, cluster, label_words, row, truth, response, count, classes, cols,
                                     positive, notices)
    if row.w_word == SCORER_WEIGHTS_EMPTY:
        raise Error("mojolearn " + msel_scorer_caller(row) + ": sample_weight has 0 entries for " + String(count)
                    + " samples")
    if row.w_word >= 0:
        if row.w_word >= len(label_words):
            raise Error("member ABI: a search scorer's sample_weight refusal word is missing")
        raise Error(label_words[row.w_word])
    var w = 0
    if row.w_n > 0:
        _check_weights(row, count)
        w = row.w_at
    if row.refuse_word >= 0:
        # lane mf-score8: a kwarg value the metric's door refuses (module note)
        if row.refuse_word >= len(label_words):
            raise Error("member ABI: a search scorer's refusal word is missing")
        raise Error(label_words[row.refuse_word])
    if mclasses >= 0:
        # lane mf-r9c: the metric over the multi-output response, after the
        # kwargs' refusals (the metric's parameter validation)
        return row.sign * _multi_proba_value(route, row, label_words, truth, response, count, cols, w, mclasses,
                                             mwidths, notices)
    if row.outs > 1 and row.family != _F_REG:
        # LANE mf-rows8b (rows :3777 / :3779): a label or clustering scorer on
        # a multi-output target, after the kwargs' refusals (scikit-learn's
        # parameter validation runs first)
        return row.sign * _multi_output_value(route, label_words, row, truth, response, count, w, notices)
    if row.family == _F_RANKS:
        # (lane w1033: the label-ranking metrics take a matrix of labels alone)
        if row.metric == RANKS_COVERAGE:
            raise Error("ValueError: Expected 2D array, got 1D array instead")
        var kinds: List[String] = ["binary", "multiclass", "continuous"]
        var kind = 0
        if classes > 0:
            kind = 0 if _present_count(truth, count, classes) <= 2 else 1
        else:
            var numbers = List[Float64](capacity=max(count, 1))
            for i in range(count):  # driver-loop: over the side's rows (the targets' kind, a refusal's word)
                numbers.append(Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)[unsafe_offset=i]))
            kind = _target_type(numbers)
        raise Error("ValueError: " + kinds[kind] + " format is not supported")
    if row.samples:
        raise Error("ValueError: Samplewise metrics are not available outside of multilabel classification.")
    if classes == 0 and msel_scorer_float_proba(row):
        # lane mf-r9d (door :3960, round b): a probability or decision row on a
        # non-classifier's own columns
        return _float_proba_value(route, cluster, label_words, row, truth, response, count, cols, positive, notices)
    if classes == 0 and msel_scorer_float_labels(row):
        # lane mf-score8 round b: a label row on a non-classifier's side
        return _float_label_value(route, cluster, label_words, row, truth, response, count, cols, positive, notices)
    if row.family == _F_ACCURACY:
        var fraction = label_accuracy_value(route, truth, response, count, classes, w)
        if w != 0 or row.own:
            return fraction
        # the public accuracy_score's unweighted kernel (`row.kernel` note):
        # Float32(matches) / Float32(n), widened. The program's fraction is
        # matches / n correctly rounded, so the count is exact from it.
        # lane w102-census-rest (2026-12-14, census cpc1-0022 LINE msel_scorer_value, fused 1/0): |fraction n - m| <=
        # m 2^-53 < 0.5, so the count is m fused or not (exact by construction); pinned so the census needs no allow
        # entry. Bits unchanged.
        var matches = Int(identical_mul64(fraction, Float64(count)) + 0.5)
        return Float64(Float32(matches) / Float32(count))
    var value: Float64
    var warn = 0
    var unsummed = False  # (lane w1033: the rows of the probabilities do not sum to one)
    if row.family == _F_REG:
        var shown = String("")
        if row.param_word >= 0 and row.param_word < len(label_words):
            shown = label_words[row.param_word].copy()
        if row.op == MEMBER_OP_TRANSFORM:
            # LANE w3f5-b: a transformer's transform(X) block (rows x `cols`
            # output columns) against the side's target (rows x `row.outs`
            # outputs, 1 for a 1-D y), as scikit-learn's regression metric
            # reads y_pred = transform(X): `_check_reg_targets` refuses
            # different numbers of outputs (metrics/_regression.py line 128),
            # else the rows x outputs program a multi-output regressor's side runs
            var outs = max(row.outs, 1)
            if max(cols, 1) != outs:
                raise Error("ValueError: y_true and y_pred have different number of output (" + String(outs) + "!="
                            + String(max(cols, 1)) + ")")
            var per_output = List[Float64]()
            value = reg_metric_options_run(route, row.metric, truth, response, count, outs, w, row.mo, row.ff,
                                           row.param, row.param_given, shown, per_output, warn)
            if len(per_output) > 1:
                _number_error(row, label_words, per_output)
        elif row.op != MEMBER_OP_PREDICT:
            # lane mf-r9c (door :3670): over the make_scorer's own response
            value = _response_regression(route, label_words, row, truth, response, count, classes, cols, w, shown,
                                         warn)
        elif row.outs > 1 and row.counts_at != 0:
            # lane mf-rows8b (row :3779): a regression scorer on a MULTI-OUTPUT
            # classifier: each output's codes as its labels' values, then the
            # rows x outputs program a multi-output regressor's side runs
            var per_output = List[Float64]()
            value = _multi_label_regression(route, label_words, row, truth, response, count, w, shown, per_output,
                                            warn)
            if len(per_output) > 1:
                _number_error(row, label_words, per_output)
        elif row.lv_n > 0:
            # lane mf-score8: a regression scorer on a classifier (module note)
            value = _label_regression(route, label_words, row, truth, response, count, classes, w, shown, warn)
        elif row.ids:
            # lane mf-score8 round b: a clusterer's ids scored as numbers
            var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=response)
            var floats = List[Float32](length=max(count, 1), fill=0.0)
            for i in range(count):  # driver-loop: over the side's rows (the ids as float32)
                floats[i] = Float32(Int(p[unsafe_offset=i]))
            value = reg_metric_options_run(route, row.metric, truth, Int(floats.unsafe_ptr()), count, w, row.mo, row.ff,
                                           row.param, row.param_given, shown, warn)
            _ = len(floats)  # read by the program above
        elif device and _kernel_row(row, w, cols, count) and side_all_finite(route, response, count):
            # (lane w708c) the same kernel over the predictions on the device, by the cluster table's device-input form
            value = _kernel_slots_value(cluster, row.metric, truth, response, count)
        elif not device and _kernel_row(row, w, cols, count) and host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth), count) and (
                host_all_finite_f32(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response), count)):
            # the public metric's default-option kernel (`row.kernel` note);
            # non-finite words and R^2 under two rows stay the program's below
            var out = List[Float64](length=1, fill=0.0)
            var addresses: List[Int] = [truth, response, Int(out.unsafe_ptr())]
            var words: List[Int] = [count]
            var op = MR_R2
            if row.metric == REG_MSE:
                op = MR_MSE
            elif row.metric == REG_MAE:
                op = MR_MAE
            elif row.metric == REG_RMSE:
                op = MR_RMSE
            _ = native_descriptor_call(row.kernel.call, op, addresses, words, List[Float64]())
            value = out[0]
        else:
            # lane mf-score8 round b: `cols` outputs (a multi-output regressor's
            # sides, rows x outputs); 'raw_values' over several is no number
            var per_output = List[Float64]()
            value = reg_metric_options_run(route, row.metric, truth, response, count, max(cols, 1), w, row.mo, row.ff,
                                           row.param, row.param_given, shown, per_output, warn)
            if len(per_output) > 1:
                _number_error(row, label_words, per_output)
        if warn != 0:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_FEW, 1.0 if reg_metric_d2(row.metric) else 0.0)
    elif row.family == _F_BINARY:
        value = _binary_value(route, label_words, row, truth, response, count, classes, positive, w, warn)
        if not row.quiet:
            _prf_notices(row.metric, warn, notices)
    elif row.family == _F_LABEL:
        var per_class = List[Float64]()
        var zd = row.zd
        if row.metric == LBL_BALANCED:
            zd = 1 if row.flag == 1 else 0  # lane mf-score8: balanced_accuracy_score's `adjusted`
        value = label_metric_options_run(route, row.metric, 0 if row.avg_none else row.avg, truth, response, count,
                                         classes, zd, row.fmode, row.b2, row.sel_at, row.sel_n, w, per_class,
                                         warn)
        if row.avg_none:
            # average=None (lane mf-score6): the per-label array. scikit-learn's
            # `_score` takes `.item()` of a one-label array as the score and
            # refuses any other (module note, SCORER_NUMBER_WORDS).
            if len(per_class) != 1:
                var shown = String(row.name)
                if row.repr_word >= 0 and row.repr_word < len(label_words):
                    shown = label_words[row.repr_word].copy()
                raise Error(SCORER_NUMBER_WORDS + _ndarray_words(per_class, row.sign)
                            + " (<class 'numpy.ndarray'>) instead. (scorer=" + shown + ")")
            value = per_class[0]
        if row.metric == LBL_BALANCED:
            if warn != 0:
                member_notice_add(notices, MEMBER_NOTICE_METRIC_BALANCED)
        elif row.metric != LBL_MCC and not row.quiet:
            _prf_notices(row.metric, warn, notices)
    elif row.family == _F_AP:
        # lane mf-score8: its multiclass `average` (the flag word) and a given
        # pos_label that is not 1 (`wmode` 1)
        var ap_per = List[Float64]()
        if row.flag == AP_SAMPLES and _present_count(truth, count, classes) > 2:
            return row.sign * _classes_by_sample(route, row, truth, response, count, cols, classes, w)
        var unheld = 0
        value = average_precision_run(route, truth, response, count, cols, classes, positive, w,
                                      row.flag if row.flag >= 0 else AP_MACRO, row.wmode == 1, ap_per, unheld)
        if unheld > 0:
            member_notice_add(notices, MEMBER_NOTICE_NO_POSITIVE, Float64(unheld))
        if row.flag == AP_NONE and len(ap_per) > 1:
            _number_error(row, label_words, ap_per)
    elif row.family == _F_BRIER:
        if row.pos_float:
            # a float pos_label (lane mf-score6): the door's `mx_pos_label` refusal
            raise Error(SCORER_FLOAT_POS_WORDS)
        if cols == 1 and not row.pos_given:
            _refuse_text_positive(label_words, truth, count, classes)
        # a given pos_label (lane mf-tail5b): its class code, else the label marks
        value = brier_options_run(route, truth, response, count, classes, cols, -1 if row.pos_given else positive,
                                  positive if row.pos_given else -1, w, row.flag, row.sel_at, row.sel_n, unsummed)
    elif row.family == _F_TOP_K:
        value = top_k_options_run(route, truth, response, count, cols, classes, row.metric, w, row.flag != 0,
                                  row.sel_at, row.sel_n, warn)
        if warn != 0:
            var shown_classes = row.sel_n if row.sel_n > 0 else _present_count(truth, count, classes)
            member_notice_add(notices, MEMBER_NOTICE_METRIC_TOP_K, Float64(row.metric), Float64(shown_classes))
    elif row.family == _F_CLUSTER:
        value = _cluster_value(route, cluster, row, truth, response, count, classes)
    elif row.family == _F_COUNT:
        # lane mf-fitadm7: bindings/metrics_exp_cls_door.mojo `_zero_one` /
        # `_hamming` over the same program (`label_count_run`), their
        # ZeroDivisionError words on a zero total
        var zero = False
        var answer = CNT_LOSS
        if row.metric == CNT_COUNT or row.metric == _CNT_CORRECT:
            answer = row.metric  # lane mf-score8: accuracy_score normalize=False's correct count
        value = label_count_run(route, answer, truth, response, count, classes, w, zero)
        if zero:
            raise Error("ZeroDivisionError: " + (String("float division by zero") if (row.metric == _CNT_HAMMING
                        or w != 0) else String("division by zero")))
    elif row.family == _F_LOG_LOSS:
        if cols != (1 if classes == 2 else classes):
            raise Error("probability columns must match the label count (at least two)")
        # lane mf-score8: log_loss's `normalize` (flag 0: the summed loss)
        value = log_loss_options_run(route, truth, response, count, classes, w, row.flag != 0, row.sel_at, row.sel_n,
                                     unsummed)
    elif row.family == _F_KAPPA:
        # lane mf-score8: bindings/metrics_exp_cls_door.mojo `_kappa`'s program
        # (`kappa_run`); its two warnings, then its replace_undefined_by
        var flags = 0
        value = kappa_run(route, truth, response, count, classes, row.sel_at, row.sel_n, row.wmode, w, flags)
        if flags != 0:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_KAPPA, Float64(flags))
            if row.flag == 1:
                # lane mf-rows8a: a replace_undefined_by that is no number (the
                # flag word 1): the native scorer door refuses the object it answers
                raise Error(SCORER_REAL_WORDS)
            value = row.param if row.param_given else _nan64()
    elif row.family == _F_HINGE:
        # lane mf-score8 round b: bindings/metrics_exp_rank_door.mojo `_hinge`'s
        # program (`hinge_run`); a row outside a multiclass `labels` list
        # raises the door's KeyError of its label
        if row.sel_n > 2:
            _check_listed(label_words, row, truth, count)
        # lane core9 (fn-gaps "For you"): the whole text, class word and message (the bare word "KeyError" read as a
        # text naming no class, recorded "ValueError: KeyError" by the C library's default class rule)
        value = hinge_run(route, truth, response, count, cols, classes, row.sel_at, row.sel_n, w,
                          String("KeyError: y_true holds a label the scorer's labels do not list"))
    elif row.family == _F_D2P:
        # lane mf-score8 round b: `_d2_proba`'s program (`d2_proba_run`)
        var few = False
        if row.pos_float:
            raise Error(SCORER_FLOAT_POS_WORDS)  # `_proba`'s `mx_pos_label`, as brier's
        if cols == 1 and row.metric != 1 and count > 1 and not row.pos_given:
            _refuse_text_positive(label_words, truth, count, classes)
        value = d2_proba_run(route, truth, response, count, classes, cols, -1 if row.pos_given else positive,
                             positive if row.pos_given else -1, row.sel_at, row.sel_n, w, row.metric == 1, few, unsummed)
        if few:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_FEW, 1.0)
    elif row.family == _F_CLR:
        # lane mf-score8 round b: `_likelihood_ratios`' program (`clr_run`),
        # replace_undefined_by=1.0 as scikit-learn's two scorers pass it
        var flags = 0
        value = clr_run(route, truth, response, count, classes, w, row.metric, flags)
        if flags != 0:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_CLR, Float64(flags))
    elif row.family == _F_ROC and row.metric == ROC_BINARY and not row.param_given and row.sel_n == 0 and cols == 1:
        # the default call (`_roc_auc` with its defaults)
        if classes > 2:
            raise Error("multi_class must be in ('ovo', 'ovr')")
        value = roc_auc_run(route, row.metric, truth, response, count, classes, w)
    else:
        # lane mf-score8: `_roc_options` (max_fpr, labels, the multiclass
        # averages; a binary member's one column for every multiclass row)
        var shown = String("")
        if row.param_word >= 0 and row.param_word < len(label_words):
            shown = label_words[row.param_word].copy()
        if row.metric != ROC_BINARY and row.flag > AP_MACRO and (cols > 2 or _present_count(truth, count, classes) > 2):
            raise Error("ValueError: average must be one of (" + ("" if row.metric == ROC_OVO else "'micro', ")
                        + "'macro', 'weighted', None) for multiclass problems")
        var roc_per = List[Float64]()
        var undefined = 0
        value = roc_auc_options_run(route, row.metric, truth, response, count, classes, w, cols,
                                    row.param if row.param_given else -1.0, shown, row.sel_at, row.sel_n, roc_per,
                                    undefined)
        if undefined > 0:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_ROC_ONE, Float64(undefined))
        if row.metric == ROC_OVR_NONE and len(roc_per) > 1:
            _number_error(row, label_words, roc_per)
    if unsummed:
        member_notice_add(notices, MEMBER_NOTICE_PROBA_SUM)
    return row.sign * value


def _device_family(row: MselScorer, classes: Int) -> Bool:
    """The scorers whose metric reads a response on the device: over a classifier's class codes, decision values or
    probabilities, or over a regressor's targets, one plain set of named options (no label values, no wrapped response).
    (lane w999) log_loss, brier_score_loss and the D^2 probability scores hand their probabilities to their program as
    they are: its first stage makes the finite, range and sum tests."""
    if row.wrong or row.outs > 1 or row.ids or row.lv_n > 0 or row.samples:
        return False
    if row.family == _F_REG:
        return classes == 0 and row.op == MEMBER_OP_PREDICT
    return classes > 0 and (row.family == _F_ACCURACY or row.family == _F_LABEL or row.family == _F_BINARY
                            or row.family == _F_AP or row.family == _F_TOP_K or row.family == _F_CLUSTER
                            or row.family == _F_CLR or row.family == _F_ROC or row.family == _F_LOG_LOSS
                            or row.family == _F_BRIER or row.family == _F_D2P)


def _kernel_slots_value(cluster: EntryRef, metric: Int, truth: Int, response: Int, count: Int) raises -> Float64:
    """The default-option kernel of r2 / MSE / MAE / RMSE (`_kernel_row`) over targets and predictions on the device:
    the cluster table's CLUSTER_OP_SLOTS (metrics/slot_entry_device.mojo MS_R2 .. MS_RMSE), the same kernel on the same
    words as the host-input entry. One float64 word home."""
    var ms = MS_R2
    if metric == REG_MSE:
        ms = MS_MSE
    elif metric == REG_MAE:
        ms = MS_MAE
    elif metric == REG_RMSE:
        ms = MS_RMSE
    var ints: List[Int] = [count]
    return _side_slots_value(cluster, ms, truth, response, ints, List[Float64](), List[Int32]())


def _side_slots_value(cluster: EntryRef, ms: Int, truth: Int, response: Int, ints: List[Int], floats: List[Float64],
                      table: List[Int32]) raises -> Float64:
    """One scalar of the cluster table's device-input form over a side's two vectors, each its slot or its host words,
    both mapped through the class `table` on the device (empty: as given)."""
    var kept = MetricKeptInputs()
    kept.add(truth, fold_x_slot(truth), table.copy())
    kept.add(response, fold_x_slot(response), table.copy())
    var addrs: List[Int] = [truth, response]
    var values = List[Float64]()
    _ = cluster_slots_run(cluster, ms, kept, addrs, ints, floats, List[Int](), values)
    return values[0]


def _pair_slots_value(route: MetricRoute, cluster: EntryRef, operation: Int, truth: Int, response: Int, count: Int,
                      classes: Int, beta: Float64) raises -> Float64:
    """`cluster_pair_run` over a classifier's side whose predicted codes are on the device: rand and adjusted rand read
    the codes, the others the union codes over [0, k - 1] (the ranks of the classes either side holds, mapped on the
    device)."""
    var ints: List[Int] = [count]
    if operation == CLUSTER_OP_RAND or operation == CLUSTER_OP_ADJUSTED_RAND:
        return _side_slots_value(cluster, MS_RAND if operation == CLUSTER_OP_RAND else MS_ARI, truth, response, ints,
                                 List[Float64](), List[Int32]())
    var table = List[Int32](length=max(classes, 1), fill=Int32(-1))
    side_host_marks(truth, count, classes, table)
    side_marks(route, response, count, classes, table)
    ints.append(0)
    ints.append(side_ranks(table) - 1)
    var floats = List[Float64]()
    var ms = MS_FM
    if operation == CLUSTER_OP_MUTUAL_INFO:
        ms = MS_MI
    elif operation == CLUSTER_OP_HOMOGENEITY:
        ms = MS_HOMOG
    elif operation == CLUSTER_OP_COMPLETENESS:
        ms = MS_COMPL
    elif operation == CLUSTER_OP_V_MEASURE:
        ms = MS_V_MEASURE
        floats.append(beta)
    elif operation != CLUSTER_OP_FOWLKES_MALLOWS:
        raise Error("RuntimeError: unknown label-pair metric " + String(operation))
    return _side_slots_value(cluster, ms, truth, response, ints, floats, table)


def _number_error(row: MselScorer, label_words: List[String], per_class: List[Float64]) raises:
    """scikit-learn's `_score` refusal of a per-label array (lane mf-score6
    words, SCORER_NUMBER_WORDS), the scorer named by its repr word."""
    var shown = String(row.name)
    if row.repr_word >= 0 and row.repr_word < len(label_words):
        shown = label_words[row.repr_word].copy()
    raise Error(SCORER_NUMBER_WORDS + _ndarray_words(per_class, row.sign) + " (<class 'numpy.ndarray'>) instead. "
                + "(scorer=" + shown + ")")


def _target_type(values: List[Float64]) -> Int:
    """`type_of_target` of 1-D numbers: 0 binary (at most two distinct
    integral values), 1 multiclass (more), 2 continuous (a value that is not
    integral or not finite)."""
    var distinct = List[Float64]()
    for i in range(len(values)):  # driver-loop: over the side's values (their kind and distinct count)
        var v = values[i]
        if not (v - v == 0.0) or Float64(Int(v)) != v:
            return 2
        var seen = False
        for j in range(len(distinct)):  # small-loop(the distinct values so far, stops past two)
            seen = seen or distinct[j] == v
        if not seen:
            distinct.append(v)
            if len(distinct) > 2:
                return 1
    return 0


def _float_label_value(route: MetricRoute, cluster: EntryRef, label_words: List[String], row: MselScorer, truth: Int,
                       response: Int, count: Int, cols: Int, positive: Int,
                       mut notices: List[Float64]) raises -> Float64:
    """Lane mf-score8 round b: a label row on a regressor's or a clusterer's
    side: y_true's float32 values and the member's predictions (float32, or
    int32 ids when `row.ids`) checked as scikit-learn's `_check_targets`
    checks them, in its words; then coded by their sorted union (the labels'
    order) and scored by the row as a classifier's side."""
    var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)
    var yt = List[Float64](capacity=max(count, 1))
    var yp = List[Float64](capacity=max(count, 1))
    for i in range(count):  # driver-loop: over the side's rows (the targets as numbers)
        yt.append(Float64(t[unsafe_offset=i]))
    if row.ids:
        var pi = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=response)
        for i in range(count):  # driver-loop: over the side's rows (the ids as numbers)
            yp.append(Float64(Int(pi[unsafe_offset=i])))
    else:
        var pf = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
        for i in range(count):  # driver-loop: over the side's rows (the predictions as numbers)
            yp.append(Float64(pf[unsafe_offset=i]))
    var kt = _target_type(yt)
    var kp = _target_type(yp)
    var names: List[String] = ["binary", "multiclass", "continuous"]
    if kt != kp and not (kt <= 1 and kp <= 1):
        raise Error("ValueError: Classification metrics can't handle a mix of " + names[kt] + " and " + names[kp]
                    + " targets")
    if kt == 2:
        raise Error("ValueError: continuous is not supported")
    # the sorted union of the values: each value's code
    var union = List[Float64]()
    for i in range(count):  # driver-loop: over the side's rows (the distinct values)
        for which in range(2):  # small-loop(y_true, then y_pred)
            var v = yt[i] if which == 0 else yp[i]
            var seen = False
            for j in range(len(union)):  # small-loop(the distinct labels so far)
                seen = seen or union[j] == v
            if not seen:
                union.append(v)
    for i in range(1, len(union)):  # small-loop(the distinct labels: insertion sort, ascending)
        var v = union[i]
        var j = i - 1
        while j >= 0 and union[j] > v:  # small-loop(shift the larger labels)
            union[j + 1] = union[j]
            j -= 1
        union[j + 1] = v
    var tc = List[Int32](length=max(count, 1), fill=Int32(0))
    var pc = List[Int32](length=max(count, 1), fill=Int32(0))
    for i in range(count):  # driver-loop: over the side's rows (their codes)
        for j in range(len(union)):  # small-loop(the distinct labels)
            if union[j] == yt[i]:
                tc[i] = Int32(j)
            if union[j] == yp[i]:
                pc[i] = Int32(j)
    var side_positive = positive
    if row.family == _F_BINARY:
        # lane mf-rows8a: the binary label rows' pos_label among the side's
        # labels, `_check_set_wise_labels`' checks in its order
        side_positive = _float_binary_positive(label_words, row, union, positive)
    var value = msel_scorer_value(route, cluster, label_words, row, Int(tc.unsafe_ptr()), Int(pc.unsafe_ptr()), count,
                                  len(union), cols, side_positive, notices)
    _ = len(tc)  # read by the program above
    _ = len(pc)
    return value


def _float_binary_positive(label_words: List[String], row: MselScorer, union: List[Float64],
                           positive: Int) raises -> Int:
    """Lane mf-rows8a: a binary label row (f1 / precision / recall / jaccard,
    average 'binary') on a regressor's side, after `_check_targets` (sklearn
    1.9 metrics/_classification.py `_check_set_wise_labels`, lines 1911-1919):
    more than two labels refuse ("Target is multiclass ..."); a pos_label the
    metric door reads as no number (`row.pos_float`: None or another object,
    SCORER_FLOAT_POS_WORDS) or a string (`positive` SCORER_POSITIVE_KIND, the
    door's type words) refuse; the pos_label's value (`row.param`, printed as
    given at `param_word`) not among two present labels refuses, the labels
    printed as `f"{present_labels}"` prints NumPy's float array
    (`_numpy_float_words`); else its code, or SCORER_POSITIVE_ABSENT for one
    label present (scored as `labels=[pos_label]`: 0.0 and its warning)."""
    if len(union) > 2:
        raise Error("ValueError: Target is multiclass but average='binary'. Please choose another average setting, "
                    + "one of [None, 'micro', 'macro', 'weighted'].")
    if row.pos_float:
        raise Error(SCORER_FLOAT_POS_WORDS)
    if positive == SCORER_POSITIVE_KIND:
        raise Error("pos_label must use the same type as the targets")
    if not row.param_given or row.param_word < 0 or row.param_word >= len(label_words):
        raise Error("member ABI: a binary label scorer on a non-classifier needs its pos_label value word")
    var at = -1
    for j in range(len(union)):  # small-loop(the side's labels, at most two)
        if union[j] == row.param:
            at = j
    if at >= 0:
        return at
    if len(union) >= 2:
        raise Error("ValueError: pos_label=" + label_words[row.param_word] + " is not a valid label. It should be "
                    + "one of " + _labels_text(row, union))
    return SCORER_POSITIVE_ABSENT


def _int_digit_list(v: Float64) -> List[Int]:
    """Lane mf-rows8a: the exact decimal digits of |v|, most significant
    first, for an integral float64 below 2^128 (a float32 target's value);
    [0] for zero."""
    var a = abs(v)
    var digits = List[Int]()
    if a < 9.0e18:
        var n = Int(a)
        if n == 0:
            digits.append(0)
            return digits^
        while n > 0:  # small-loop(the decimal digits, at most 19)
            digits.append(n % 10)
            n = n // 10
    else:
        var bits = bitcast[DType.uint64](a)
        var mant = ((bits & UInt64(0xFFFFFFFFFFFFF)) | UInt64(0x10000000000000)).cast[DType.uint128]()
        var shift = Int((bits >> UInt64(52)) & UInt64(0x7FF)) - 1075
        var n = mant << UInt128(min(max(shift, 0), 74))
        while n > UInt128(0):  # small-loop(the decimal digits, at most 39)
            digits.append(Int(n % UInt128(10)))
            n = n // UInt128(10)
    digits.reverse()
    return digits^


def _pad_left(text: String, width: Int) -> String:
    """`text.rjust(width)`."""
    var out = String("")
    for _ in range(width - text.byte_length()):  # small-loop(the padding spaces)
        out += " "
    return out + text


def _numpy_float_words(values: List[Float64]) -> String:
    """Lane mf-rows8a: `str(np.array(values))` of integral float labels
    (`_check_targets`' present labels: never continuous here), as NumPy's
    default print options print them (precision 8, floatmode 'maxprec',
    sign '-'; numpy/_core/arrayprint.py `FloatingFormat.fillFormat`):
    positional ("0.", every entry right-aligned to the widest) unless the
    largest nonzero |value| is >= 1e8 or more than 1000 times the smallest,
    then scientific (the shortest digits, at most 8 after the point, every
    mantissa padded to the longest fraction with zeros, the exponent at
    least two digits). One line: two labels at most here."""
    var max_a = 0.0
    var min_a = 0.0
    var nonzero = False
    for i in range(len(values)):  # small-loop(the labels)
        var a = abs(values[i])
        if a == 0.0:
            continue
        if not nonzero or a > max_a:
            max_a = a
        if not nonzero or a < min_a:
            min_a = a
        nonzero = True
    var sci = nonzero and (max_a >= 1.0e8 or max_a / min_a > 1000.0)
    var parts = List[String]()
    var width = 0
    if not sci:
        for i in range(len(values)):  # small-loop(the labels)
            var digits = _int_digit_list(values[i])
            var text = String("-") if values[i] < 0.0 else String("")
            for d in range(len(digits)):  # small-loop(the digits)
                text += String(digits[d])
            text += "."
            width = max(width, text.byte_length())
            parts.append(text^)
    else:
        var heads = List[String]()
        var fracs = List[List[Int]]()
        var exps = List[Int]()
        var precision = 0
        var exp_size = 2
        for i in range(len(values)):  # small-loop(the labels)
            var digits = _int_digit_list(values[i])
            var e = len(digits) - 1 if values[i] != 0.0 else 0
            if len(digits) > 9:
                # precision 8: nine significant digits, rounded
                var up = digits[9] >= 5
                var kept = List[Int]()
                for d in range(9):  # small-loop(the kept digits)
                    kept.append(digits[d])
                var at = 8
                while up and at >= 0:  # small-loop(the carry)
                    kept[at] += 1
                    up = kept[at] == 10
                    if up:
                        kept[at] = 0
                    at -= 1
                if up:
                    kept.insert(0, 1)
                    _ = kept.pop()
                    e += 1
                digits = kept^
            while len(digits) > 1 and digits[len(digits) - 1] == 0:  # small-loop(the trailing zeros)
                _ = digits.pop()
            var head = String("-") if values[i] < 0.0 else String("")
            head += String(digits[0])
            var frac = List[Int]()
            for d in range(1, len(digits)):  # small-loop(the fraction digits)
                frac.append(digits[d])
            precision = max(precision, len(frac))
            exp_size = max(exp_size, String(e).byte_length())
            width = max(width, head.byte_length())
            heads.append(head^)
            fracs.append(frac^)
            exps.append(e)
        for i in range(len(heads)):  # small-loop(the labels)
            var text = _pad_left(heads[i], width) + "."
            for d in range(precision):  # small-loop(the fraction digits, zero padded)
                text += String(fracs[i][d]) if d < len(fracs[i]) else String("0")
            var shown = String(exps[i])
            text += "e+"
            for _ in range(exp_size - shown.byte_length()):  # small-loop(the exponent's zero padding)
                text += "0"
            text += shown
            parts.append(text^)
        width = 0
    var out = String("[")
    for i in range(len(parts)):  # small-loop(the labels)
        if i > 0:
            out += " "
        out += _pad_left(parts[i], width)
    return out + "]"


def _check_listed(label_words: List[String], row: MselScorer, truth: Int, count: Int) raises:
    """Lane mf-score8: the door's strict coding of y_true among a `labels`
    list (`mx_codes(true, uniq, True)`): the first row whose label is not
    listed raises Python's KeyError of that label (its repr)."""
    var sel = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.sel_at)
    var t = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=truth)
    for i in range(count):  # driver-loop: over the side's rows (the first label outside the list)
        var c = Int(t[unsafe_offset=i])
        var listed = False
        for j in range(row.sel_n):  # small-loop(the caller's labels)
            listed = listed or Int(sel[unsafe_offset=j]) == c
        if not listed:
            raise Error("KeyError: " + (label_words[c] if c < len(label_words) else String(c)))


def _label_floats(label_words: List[String], row: MselScorer, codes: Int, count: Int,
                  mut dst: List[Float32]) raises:
    """Lane mf-score8: one side's class codes as their labels' float32
    values (the UNPACK's value words), as NumPy converts the labels; a
    string label `float()` does not convert raises NumPy's words."""
    var lv = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
    var c = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
    dst = List[Float32](length=max(count, 1), fill=0.0)
    for i in range(count):  # driver-loop: over the side's rows (their labels' values)
        var k = Int(c[unsafe_offset=i])
        if k < 0 or k >= row.lv_n:
            raise Error("ValueError: y codes outside [0, n_classes)")
        if Int(lv[unsafe_offset=2 * k + 1]) == SCORER_LABEL_UNREAD:
            raise Error("ValueError: could not convert string to float: "
                        + (label_words[k] if k < len(label_words) else String(k)))
        dst[i] = bitcast[DType.float32](lv[unsafe_offset=2 * k])


def _label_regression(route: MetricRoute, label_words: List[String], row: MselScorer, truth: Int, response: Int,
                      count: Int, classes: Int, w: Int, shown: String, mut warn: Int) raises -> Float64:
    """Lane mf-score8: a regression scorer on a classifier's side: the true
    and the predicted class codes as their labels' values (y_true's rows
    first, as `_check_reg_targets` converts y_true before y_pred), then the
    row's own regression program. median_absolute_error and max_error check
    their targets with dtype='numeric': string labels refuse in
    scikit-learn's words."""
    if row.lv_n != classes:
        raise Error("member ABI: a regression scorer on a classifier needs one value per class")
    if row.metric == REG_MEDAE or row.metric == REG_MAX_ERROR:
        var lv = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
        for c in range(row.lv_n):  # small-loop(the fit labels: their kinds)
            if Int(lv[unsafe_offset=2 * c + 1]) != SCORER_LABEL_NUMBER:
                raise Error(SCORER_NUMERIC_WORDS)
    var yt = List[Float32]()
    var yp = List[Float32]()
    _label_floats(label_words, row, truth, count, yt)
    _label_floats(label_words, row, response, count, yp)
    var value = reg_metric_options_run(route, row.metric, Int(yt.unsafe_ptr()), Int(yp.unsafe_ptr()), count, w, row.mo,
                                       row.ff, row.param, row.param_given, shown, warn)
    _ = len(yt)  # read by the program above
    _ = len(yp)
    return value


def _response_regression(route: MetricRoute, label_words: List[String], row: MselScorer, truth: Int, response: Int,
                         count: Int, classes: Int, cols: Int, w: Int, shown: String, mut warn: Int) raises -> Float64:
    """LANE mf-r9c (door :3670): a regression metric whose make_scorer asks a
    non-predict response the class has (r2_score over predict_proba or
    decision_function). scikit-learn 1.9: `_get_response_values` hands a
    BINARY classifier's positive column (`classes[-1]`, pos_label None: a
    regression metric takes none) or its 1-D decision, a multiclass one its
    (rows, classes) block, a non-classifier its raw answer (utils/
    _response.py lines 199-236); `_check_reg_targets` converts y_true first
    (a classifier's labels as their values, `_label_floats`; dtype='numeric'
    refuses strings for median_absolute_error / max_error), then refuses a
    block of more than one column ("y_true and y_pred have different number
    of output (1!=k)", metrics/_regression.py line 128); one column is
    scored by the row's own program. A fold estimator holding two classes
    hands its one column already (core/msel_search_run.mojo
    `_fold_view_side`)."""
    var yt = List[Float32]()
    if classes > 0:
        if row.lv_n != classes:
            raise Error("member ABI: a regression scorer on a classifier needs one value per class")
        if row.metric == REG_MEDAE or row.metric == REG_MAX_ERROR:
            var lv = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
            for c in range(row.lv_n):  # small-loop(the fit labels: their kinds)
                if Int(lv[unsafe_offset=2 * c + 1]) != SCORER_LABEL_NUMBER:
                    raise Error(SCORER_NUMERIC_WORDS)
        _label_floats(label_words, row, truth, count, yt)
    else:
        var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)
        yt = List[Float32](length=max(count, 1), fill=0.0)
        for i in range(count):  # driver-loop: over the side's rows (its targets)
            yt[i] = t[unsafe_offset=i]
    var width = max(cols, 1)
    var column = List[Float32]()
    var pred = response
    if classes == 2 and width == 2 and row.op == MEMBER_OP_PREDICT_PROBA:
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
        column = List[Float32](length=max(count, 1), fill=0.0)
        for i in range(count):  # driver-loop: over the side's rows (classes[-1]'s probability column)
            column[i] = src[unsafe_offset=2 * i + 1]
        pred = Int(column.unsafe_ptr())
        width = 1
    if width != 1:
        raise Error("ValueError: y_true and y_pred have different number of output (1!=" + String(width) + ")")
    var value = reg_metric_options_run(route, row.metric, Int(yt.unsafe_ptr()), pred, count, w, row.mo, row.ff,
                                       row.param, row.param_given, shown, warn)
    _ = len(yt)  # read by the program above
    _ = len(column)
    return value


def _multi_floats(row: MselScorer, label_words: List[String], codes: Int, count: Int, convert: Bool,
                  mut dst: List[Float32], mut numeric: Bool) raises:
    """Lane mf-rows8b: one multi-output classifier side's codes (count rows x
    `row.outs`, int32, each output's own class codes) as their labels' float32
    values (the UNPACK's value words, the door's `_multi_label_values`);
    `numeric` False when a label of the side is a string (a text label that
    `float()` converts keeps its value, as NumPy's float conversion does).
    `convert` (a regression row): the side's first label, in row order,
    that `float()` does not convert raises NumPy's words (its repr is the
    label word its value word names)."""
    var outs = row.outs
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=row.counts_at)
    var offsets = List[Int](length=outs, fill=0)
    for j in range(1, outs):  # small-loop(the outputs' first labels)
        offsets[j] = offsets[j - 1] + counts[unsafe_offset=j - 1]
    if offsets[outs - 1] + counts[unsafe_offset=outs - 1] != row.lv_n:
        raise Error("member ABI: a multi-output classifier's scorer needs one value per output label")
    var lv = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
    var c = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)
    dst = List[Float32](length=max(count * outs, 1), fill=0.0)
    numeric = True
    for i in range(count * outs):  # driver-loop: over the side's rows x outputs (their labels' values)
        var j = i % outs
        var k = Int(c[unsafe_offset=i])
        if k < 0 or k >= counts[unsafe_offset=j]:
            raise Error("ValueError: y codes outside [0, n_classes)")
        var at = offsets[j] + k
        var kind = Int(lv[unsafe_offset=2 * at + 1])
        if kind != SCORER_LABEL_NUMBER:
            numeric = False
        if kind == SCORER_LABEL_UNREAD:
            if convert:
                var word = Int(lv[unsafe_offset=2 * at])
                raise Error("ValueError: could not convert string to float: "
                            + (label_words[word] if word >= 0 and word < len(label_words) else String(at)))
            continue
        dst[i] = bitcast[DType.float32](lv[unsafe_offset=2 * at])


def _multi_label_regression(route: MetricRoute, label_words: List[String], row: MselScorer, truth: Int,
                            response: Int, count: Int, w: Int, shown: String, mut per_output: List[Float64],
                            mut warn: Int) raises -> Float64:
    """Lane mf-rows8b (row :3779): a regression scorer on a multi-output
    classifier's side, as `_label_regression` per output: y_true's values
    first (`_check_reg_targets` converts y_true before y_pred), a label
    `float()` cannot convert in NumPy's words, median_absolute_error and
    max_error's dtype='numeric' refusal of string labels; then the row's
    rows x outputs program (the multi-output regressor's)."""
    var lv = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
    if row.metric == REG_MEDAE or row.metric == REG_MAX_ERROR:
        for c in range(row.lv_n):  # small-loop(the outputs' labels: their kinds)
            if Int(lv[unsafe_offset=2 * c + 1]) != SCORER_LABEL_NUMBER:
                raise Error(SCORER_NUMERIC_WORDS)
    var yt = List[Float32]()
    var yp = List[Float32]()
    var numeric = True
    _multi_floats(row, label_words, truth, count, True, yt, numeric)
    _multi_floats(row, label_words, response, count, True, yp, numeric)
    var value = reg_metric_options_run(route, row.metric, Int(yt.unsafe_ptr()), Int(yp.unsafe_ptr()), count,
                                       row.outs, w, row.mo, row.ff, row.param, row.param_given, shown, per_output,
                                       warn)
    _ = len(yt)  # read by the program above
    _ = len(yp)
    return value


# (lane seams: `_multi_type` and `msel_multi_output_type` moved unchanged to core/msel_scorer_words.mojo.)


def _held_cells(values: List[Float32]) -> List[Int32]:
    """The cells of multilabel targets as metrics/mcls_multilabel_run.mojo reads them: 1 for a number that is not 0."""
    var cells = List[Int32](length=max(len(values), 1), fill=Int32(0))
    for i in range(len(values)):  # driver-loop: over the side's rows x outputs (its labels as numbers)
        if values[i] != 0.0:
            cells[i] = Int32(1)
    return cells^


def _coded_cells(values: List[Float32], mut numbers: List[Float32]) -> List[Int32]:
    """The place of each value among `numbers`, which grows by those it does not hold yet (multilabel targets: two)."""
    var cells = List[Int32](length=max(len(values), 1), fill=Int32(0))
    for i in range(len(values)):  # driver-loop: over the side's rows x outputs (its labels as numbers)
        var place = -1
        for c in range(len(numbers)):  # small-loop(the distinct numbers: at most two a side)
            if numbers[c] == values[i]:
                place = c
        if place < 0:
            place = len(numbers)
            numbers.append(values[i])
        cells[i] = Int32(place)
    return cells^


def _multilabel_count_value(route: MetricRoute, row: MselScorer, yt: List[Float32], yp: List[Float32], count: Int,
                            w: Int) raises -> Float64:
    """accuracy_score, zero_one_loss or hamming_loss of one side's multilabel targets and answers: the public functions'
    program (metrics/mcls_multilabel_run.mojo `ml_count_run`)."""
    var numbers = List[Float32]()
    var y = _coded_cells(yt, numbers)
    var p = _coded_cells(yp, numbers)
    var by_row = row.family == _F_ACCURACY or row.metric != _CNT_HAMMING
    var got = ml_count_run(route, by_row, Int(y.unsafe_ptr()), Int(p.unsafe_ptr()), w, count, row.outs, len(numbers))
    _ = len(y)  # read by the program above
    _ = len(p)
    if row.family == _F_ACCURACY:
        return got.right_share
    if row.metric == _CNT_CORRECT:
        return got.right
    return got.wrong if row.metric == CNT_COUNT else got.wrong_share


def _rank_average(row: MselScorer) -> Int:
    """The ML_* average of a roc_auc_score or average_precision_score row: its flag word (metrics/metrics_exp_curve_run.mojo's
    codes, a make_scorer's `average`), or what the one-vs-rest and one-vs-one rows are named by: scikit-learn reads no
    multi_class for multilabel targets."""
    if row.family == _F_ROC and row.metric != ROC_BINARY and row.flag <= AP_MACRO:
        if row.metric == ROC_OVR_WEIGHTED or row.metric == ROC_OVO_WEIGHTED:
            return ML_WEIGHTED
        if row.metric == ROC_OVR_MICRO:
            return ML_MICRO
        return ML_NONE if row.metric == ROC_OVR_NONE else ML_MACRO
    if row.flag <= AP_MACRO:
        return ML_MACRO
    var named: List[Int] = [ML_MACRO, ML_WEIGHTED, ML_MICRO, ML_NONE, ML_SAMPLES]  # (AP_*'s order)
    return named[row.flag]


def _multilabel_rank_value(route: MetricRoute, label_words: List[String], row: MselScorer, yt: List[Float32],
                           scores: List[Float32], count: Int, w: Int, mut notices: List[Float64]) raises -> Float64:
    """roc_auc_score or average_precision_score of one side's multilabel targets `yt` over a column of scores a label: the
    public functions' program (metrics/mcls_multilabel_run.mojo `ml_rank_run`)."""
    var precision = row.family == _F_AP
    if precision and (row.wmode == 1 or (row.pos_given and row.param_given and row.param != 1.0)):
        raise Error("ValueError: Parameter pos_label is fixed to 1 for multilabel-indicator y_true. Do not set "
                    + "pos_label or set pos_label to 1.")
    var avg = _rank_average(row)
    var numbers = List[Float32]()
    var y = _coded_cells(yt, numbers)
    var one = Int32(-1)
    var other = Float64(0.0)  # (the number of a cell that is not 1: average='weighted' sums the numbers of a column)
    for c in range(len(numbers)):  # small-loop(the targets' numbers: at most two)
        if numbers[c] == 1.0:
            one = Int32(c)
            continue
        other = Float64(numbers[c])
        if numbers[c] != 0.0 and numbers[c] != -1.0 and not precision:
            raise Error("ValueError: y_true takes value in {" + String(Int(min(numbers[0], numbers[len(numbers) - 1])))
                        + (", " + String(Int(max(numbers[0], numbers[len(numbers) - 1]))) if len(numbers) > 1 else String(""))
                        + "} and pos_label is not specified: either make y_true take value in {0, 1} or {-1, 1} or pass "
                        + "pos_label explicitly.")
    for i in range(len(yt)):  # driver-loop: over the side's rows x outputs (is it the positive label)
        y[i] = Int32(1) if y[i] == one else Int32(0)
    var scores_at = Int(scores.unsafe_ptr())
    if not side_all_finite(route, scores_at, count * row.outs):
        raise Error("ValueError: mojolearn " + msel_scorer_caller(row) + ": y_score must be finite")
    var got = ml_rank_run(route, precision, avg, Int(y.unsafe_ptr()), scores_at, w, count, row.outs,
                          row.param if row.param_given and not precision else 1.0, False, other)
    _ = len(y)  # read by the program above
    _ = len(scores)
    if got.undefined > 0:
        member_notice_add(notices, MEMBER_NOTICE_NO_POSITIVE if precision else MEMBER_NOTICE_METRIC_ROC_ONE,
                          Float64(got.undefined))
    if avg == ML_NONE and len(got.per) > 1:
        _number_error(row, label_words, got.per)
    return got.value


def _classes_by_sample(route: MetricRoute, row: MselScorer, truth: Int, scores: Int, count: Int, cols: Int, classes: Int,
                       w: Int) raises -> Float64:
    """average_precision_score(average='samples') of a multiclass side: its classes' columns are multilabel targets, one
    label a row (metrics/mcls_multilabel_run.mojo `ml_rank_run`), as the public function scores them."""
    if row.wmode == 1:
        raise Error("ValueError: Parameter pos_label is fixed to 1 for multiclass y_true. Do not set pos_label "
                    + "or set pos_label to 1.")
    # the classes y_true holds, in their order: the columns
    var places = List[Int32](length=max(classes, 1), fill=Int32(-1))
    for i in range(count):  # driver-loop: over the side's rows (the classes y_true holds)
        places[_code_at(truth, i)] = Int32(0)
    var held = 0
    for c in range(classes):  # small-loop(the classes)
        if places[c] == Int32(0):
            places[c] = Int32(held)
            held += 1
    if held != cols:
        raise Error("ValueError: Number of classes in y_true not equal to the number of columns in 'y_score'")
    if not side_all_finite(route, scores, count * cols):
        raise Error("ValueError: mojolearn average_precision_score: y_score must be finite")
    var codes = List[Int32](capacity=max(count, 1))
    for i in range(count):  # driver-loop: over the side's rows (their places)
        codes.append(places[_code_at(truth, i)])
    var got = ml_rank_run(route, True, ML_SAMPLES, Int(codes.unsafe_ptr()), scores, w, count, cols, 1.0, True)
    _ = len(codes)  # read by the program above
    return got.value


def _multilabel_scores_value(route: MetricRoute, label_words: List[String], row: MselScorer, yt: List[Float32],
                             type_true: String, scores: List[Float32], count: Int, w: Int,
                             mut notices: List[Float64]) raises -> Float64:
    """A metric over scores of one side: `yt` its count x `row.outs` targets, of scikit-learn's type `type_true`, `scores`
    one number a label: the public functions' programs (metrics/mcls_multilabel_run.mojo `ml_rank_run` and `ml_proba_run`,
    metrics/metrics_exp_rank_run.mojo `rank_request_run`)."""
    var outs = row.outs
    var multilabel = type_true == "multilabel-indicator"
    if row.family == _F_HINGE or row.family == _F_TOP_K:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(count) + ", " + String(outs)
                    + ") instead.")
    if row.family == _F_ROC or row.family == _F_AP:
        if not multilabel:
            raise Error("ValueError: " + type_true + " format is not supported")
        return _multilabel_rank_value(route, label_words, row, yt, scores, count, w, notices)
    if row.family == _F_RANKS:
        if not multilabel:
            raise Error("ValueError: " + type_true + " format is not supported")
        var relevant = List[Float32](length=max(count * outs, 1), fill=0.0)
        for i in range(count * outs):  # driver-loop: over the side's rows x outputs (does the row hold the label)
            relevant[i] = Float32(1.0) if yt[i] != 0.0 else Float32(0.0)
        var program = RK_COVERAGE if row.metric == RANKS_COVERAGE else (RK_LRAP if row.metric == RANKS_PRECISION
                                                                        else RK_RANKLOSS)
        var value: Array[Float64, 1] = [0.0]
        _ = rank_request_run(route, program, Int(scores.unsafe_ptr()), Int(relevant.unsafe_ptr()), w, count, outs, 0, 0, 0,
                             0.0, List[Int](), Int(value.unsafe_ptr()))
        _ = len(relevant)  # read by the program above
        _ = len(scores)
        return value[0]
    if row.family == _F_D2P and count < 2:
        member_notice_add(notices, MEMBER_NOTICE_METRIC_FEW, 1.0)
        return _nan64()
    if not multilabel:
        raise Error("ValueError: Multioutput target data is not supported with label binarization")
    if row.sel_n > 0:
        raise Error("ValueError: The object was not fitted with multilabel input.")  # (`labels`: LabelBinarizer's refusal)
    var metric = ML_LOG_LOSS
    if row.family == _F_BRIER:
        metric = ML_BRIER
    elif row.family == _F_D2P:
        metric = ML_D2_LOG if row.metric == 1 else ML_D2_BRIER
    var numbers = List[Float32]()
    var cells = _coded_cells(yt, numbers)
    var check = 0
    # (the flag word: log_loss's normalize, brier_score_loss's scale_by_half, -1 'auto')
    var value = ml_proba_run(route, metric, Int(cells.unsafe_ptr()), Int(scores.unsafe_ptr()), w, count, outs, False,
                             row.flag != 0, outs < 3 if row.flag < 0 else row.flag == 1, Float64(numbers[0]),
                             Float64(numbers[len(numbers) - 1]), check)
    _ = len(cells)  # read by the program above
    _ = len(scores)
    var caller = msel_scorer_caller(row)
    if check == 1:
        raise Error("ValueError: mojolearn " + caller + ": y_proba must be finite")
    if check == 2:
        raise Error("ValueError: mojolearn " + caller + ": y_proba must lie in [0, 1]")
    if check == 3:
        member_notice_add(notices, MEMBER_NOTICE_PROBA_SUM)
    return value


def _positive_columns(response: Int, count: Int, cols: Int, widths: List[Int]) raises -> List[Float32]:
    """Each output's last probability column (scikit-learn's `_process_predict_proba` of multilabel targets), rows x
    outputs, of the side's outputs side by side, `widths` columns each."""
    var m = len(widths)
    var total = 0
    for j in range(m):  # small-loop(the outputs' block widths)
        total += widths[j]
    if total != cols:
        raise Error("member ABI: a multi-output fold member answered " + String(cols) + " probability columns for "
                    + String(total) + " fold classes")
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
    var picked = List[Float32](length=max(count * m, 1), fill=0.0)
    for i in range(count):  # driver-loop: over the side's rows (each output's positive column)
        var at = 0
        for j in range(m):  # small-loop(the outputs' blocks)
            at += widths[j]
            picked[i * m + j] = src[unsafe_offset=i * cols + at - 1]
    return picked^


def _multi_output_value(route: MetricRoute, label_words: List[String], row: MselScorer, truth: Int, response: Int,
                        count: Int, w: Int, mut notices: List[Float64]) raises -> Float64:
    """LANE mf-rows8b (rows :3777 / :3779): a label or clustering scorer on
    one side of a multi-output target (`row.outs` columns): precision, recall,
    F and Jaccard of multilabel targets (lane w1033: the public functions'
    body, metrics/mcls_multilabel_run.mojo `ml_set_value`), else the metric's
    refusal. scikit-learn (sklearn 1.9):
      * the clustering scorers: `check_clusterings` refuses a 2-D
        labels_true (metrics/cluster/_supervised.py line 72);
      * the label scorers: `_check_targets` (metrics/_classification.py
        lines 116-145) reads both sides' `type_of_target`: different types
        refuse as a mix, 'multiclass-multioutput' and
        'continuous-multioutput' are not supported; two
        'multilabel-indicator' sides go on: confusion_matrix (balanced
        accuracy, cohen_kappa) and matthews_corrcoef refuse them (lines 555,
        1319), class_likelihood_ratios needs binary targets (line 2366),
        average='binary' refuses them; accuracy_score, zero_one_loss and
        hamming_loss score them (`_multilabel_count_value`);
      * a metric over scores (roc_auc, average_precision, log_loss, the
        Brier score, the D^2 scores, the label-ranking metrics) reads the
        answers as a number a label (`_multilabel_scores_value`).
    The side's values: a regressor's float32 targets and predictions (its
    integer ids when `row.ids`), or a multi-output classifier's codes as
    their labels' values (`_multi_floats`)."""
    var outs = row.outs
    if row.family == _F_CLUSTER:
        raise Error("ValueError: labels_true must be 1D: shape is (" + String(count) + ", " + String(outs) + ")")
    var yt = List[Float32]()
    var yp = List[Float32]()
    var true_numeric = True
    var pred_numeric = True
    if row.counts_at != 0:
        _multi_floats(row, List[String](), truth, count, False, yt, true_numeric)
        _multi_floats(row, List[String](), response, count, False, yp, pred_numeric)
    else:
        var t = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)
        yt = List[Float32](length=max(count * outs, 1), fill=0.0)
        yp = List[Float32](length=max(count * outs, 1), fill=0.0)
        for i in range(count * outs):  # driver-loop: over the side's rows x outputs (its targets)
            yt[i] = t[unsafe_offset=i]
        if row.ids:
            var ip = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=response)
            for i in range(count * outs):  # driver-loop: over the side's rows x outputs (the ids as numbers)
                yp[i] = Float32(Int(ip[unsafe_offset=i]))
        else:
            var fp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=response)
            for i in range(count * outs):  # driver-loop: over the side's rows x outputs (its predictions)
                yp[i] = fp[unsafe_offset=i]
    var type_true = _multi_type(yt, true_numeric)
    if row.family == _F_RANKS or msel_scorer_float_proba(row):
        # (lane w1033: a column of scores a label, or predicted labels read as numbers)
        if not pred_numeric:
            raise Error(SCORER_NUMERIC_WORDS)
        return _multilabel_scores_value(route, label_words, row, yt, type_true, yp, count, w, notices)
    var type_pred = _multi_type(yp, pred_numeric)
    if type_true != type_pred:
        raise Error("ValueError: Classification metrics can't handle a mix of " + type_true + " and " + type_pred
                    + " targets")
    if type_true != "multilabel-indicator":
        raise Error("ValueError: " + type_true + " is not supported")
    if row.family == _F_KAPPA or (row.family == _F_LABEL and (row.metric == LBL_MCC or row.metric == LBL_BALANCED)):
        raise Error("ValueError: multilabel-indicator is not supported")
    if row.family == _F_CLR:
        raise Error("ValueError: class_likelihood_ratios only supports binary classification problems, got targets"
                    + " of type: multilabel-indicator")
    if row.family == _F_BINARY:
        raise Error("ValueError: Target is multilabel-indicator but average='binary'. Please choose another average "
                    + "setting, one of [None, 'micro', 'macro', 'weighted', 'samples'].")
    if row.family == _F_LABEL:
        var y = _held_cells(yt)
        var p = _held_cells(yp)
        var selected = List[Int32](capacity=row.sel_n)
        for j in range(row.sel_n):  # small-loop(the caller's labels: column numbers)
            var c = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.sel_at)[unsafe_offset=j]
            if Int(c) < 0 or Int(c) >= outs:
                raise Error("ValueError: All labels must be in [0, n labels) for multilabel targets. Got " + String(Int(c))
                            + (" < 0" if Int(c) < 0 else " > " + String(outs - 1)))
            selected.append(c)
        # (LBL_*'s averages are ML_*'s codes)
        var avg = ML_SAMPLES if row.samples else (ML_NONE if row.avg_none else row.avg)
        var per_label = List[Float64]()
        var warn = 0
        var value = ml_set_value(route, row.metric, avg, Int(y.unsafe_ptr()), Int(p.unsafe_ptr()), w, count, outs, selected,
                                 row.zd, row.fmode, row.b2, per_label, warn)
        _ = len(y)  # read by the program above
        _ = len(p)
        if len(per_label) > 1:
            _number_error(row, label_words, per_label)
        if not row.quiet:
            _prf_notices(row.metric, warn, notices)
        return value
    if row.family == _F_ACCURACY or row.family == _F_COUNT:
        return _multilabel_count_value(route, row, yt, yp, count, w)
    raise Error("RuntimeError: scorer '" + String(row.name) + "' has no multilabel route")


#: Lane mf-r9c: `type_of_target` of a multi-output fold estimator's `classes_`
#: as `_get_response_values` acts on it: any type it hands on unchanged (the
#: per-output probability LIST reaches the metric), 'binary' (it fails on the
#: list), 'multilabel-indicator' (the positive columns, rows x outputs).
comptime _MC_LIST = 0
comptime _MC_BINARY = 1
comptime _MC_MULTILABEL = 2


def _multi_classes(row: MselScorer, label_words: List[String], mut widths: List[Int]) raises -> Int:
    """LANE mf-r9c: the fold estimator's `classes_` on a multi-output
    classifier's side (a list of one array per output: KNeighborsClassifier
    and MultiOutputClassifier hold each output's `np.unique` of its train
    labels; here the fold's held classes, `row.mheld_at`, else every class
    of the output) and `type_of_target` of that list (sklearn 1.9
    utils/multiclass.py `is_multilabel`, `type_of_target`):
      * outputs of different class counts are a ragged list, an object array
        of arrays: 'unknown' (_MC_LIST);
      * equal counts make a 2-D (outputs, count) array: numbers with at most
        two distinct values over two or more columns, all integral, are
        'multilabel-indicator' (_MC_MULTILABEL); a non-integral number is
        'continuous...' (_MC_LIST); one column with at most two distinct
        values (numbers or strings) is 'binary' (_MC_BINARY); any other is
        'multiclass...' (_MC_LIST);
      * numbers and strings together (an object array) take the list reading
        (_MC_LIST; scikit-learn's own fit refuses a mixed-kind column).
    `widths` gets each output's class count (its probability block's
    columns). Strings are told apart by their value word (a `float()`-able
    string) or their repr word. A few dozen words per side."""
    var outs = row.outs
    var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=row.counts_at)
    var lv = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
    widths = List[Int](length=outs, fill=0)
    var numbers = False
    var texts = False
    var integral = True
    var distinct = 0
    var first = Float32(0.0)
    var second = Float32(0.0)
    var seen_text = List[String]()
    var offset = 0
    for j in range(outs):  # small-loop(the outputs: their fold classes)
        var held_n = 0
        var held = 0
        if row.mheld_at != 0:
            # the plan's held-class lists (owned by the caller for the whole RUN)
            held_n = len(MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=row.mheld_at)[
                unsafe_offset=row.fold * outs + j])
            held = Int(MutPointer[List[Int32], MutUntrackedOrigin](unsafe_from_address=row.mheld_at)[
                unsafe_offset=row.fold * outs + j].unsafe_ptr())
        var w = held_n if held_n > 0 else counts[unsafe_offset=j]
        widths[j] = w
        var h = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=held)
        for q in range(w):  # small-loop(output j's fold classes)
            var c = Int(h[unsafe_offset=q]) if held_n > 0 else q
            var at = offset + c
            if at < 0 or 2 * at + 1 >= 2 * row.lv_n:
                raise Error("member ABI: a multi-output classifier's scorer needs one value per output label")
            var kind = Int(lv[unsafe_offset=2 * at + 1])
            if kind == SCORER_LABEL_NUMBER:
                numbers = True
                var v = bitcast[DType.float32](lv[unsafe_offset=2 * at])
                if not (v >= -9.0e18 and v <= 9.0e18) or Float32(Float64(Int(v))) != v:
                    integral = False
                if distinct == 0:
                    first = v
                    distinct = 1
                elif distinct == 1 and v != first:
                    second = v
                    distinct = 2
                elif distinct == 2 and v != first and v != second:
                    distinct = 3
            else:
                texts = True
                var key = String("v") + String(Int(lv[unsafe_offset=2 * at]))
                if kind == SCORER_LABEL_UNREAD:
                    var word = Int(lv[unsafe_offset=2 * at])
                    key = String("r") + (label_words[word] if word >= 0 and word < len(label_words) else String(at))
                var known = False
                for s in range(len(seen_text)):  # small-loop(the distinct strings so far, at most three)
                    known = known or seen_text[s] == key
                if not known and len(seen_text) < 3:
                    seen_text.append(key)
        offset += counts[unsafe_offset=j]
    for j in range(1, outs):  # small-loop(the outputs' class counts)
        if widths[j] != widths[0]:
            return _MC_LIST
    var w0 = widths[0]
    if numbers and texts:
        return _MC_LIST
    if numbers:
        if not integral:
            return _MC_LIST
        if w0 >= 2 and distinct < 3:
            return _MC_MULTILABEL
        if w0 == 1 and distinct <= 2:
            return _MC_BINARY
        return _MC_LIST
    if w0 == 1 and len(seen_text) <= 2:
        return _MC_BINARY
    return _MC_LIST


def _multi_proba_value(route: MetricRoute, row: MselScorer, label_words: List[String], truth: Int, response: Int,
                       count: Int, cols: Int, w: Int, mclasses: Int, widths: List[Int],
                       mut notices: List[Float64]) raises -> Float64:
    """LANE mf-r9c (door :3761): a probability scorer on one side of a
    MULTI-OUTPUT classifier (KNeighborsClassifier, MultiOutputClassifier:
    `predict_proba` is a list of one (rows, classes) block per output; no
    native multi-output kind answers decision_function). After
    `_get_response_values` (`_multi_classes`), the metric as scikit-learn
    1.9 runs it on y_true (rows x outputs) and what it was handed:
      * the LIST (_MC_LIST): `check_array` of it is a 3-D array (equal
        blocks: utils/validation.py line 1083) or NumPy's inhomogeneous-shape
        refusal (ragged blocks). roc_auc_score and log_loss / brier_score_loss
        check it first; average_precision_score first reads y_true's type
        (`pos_label` fixed to 1, then `_average_binary_score`'s format
        refusal, metrics/_base.py line 73, and its length check, where the
        list's length is its outputs); the D^2 scores first check the lengths
        (metrics/_classification.py lines 3947, 4053);
      * the positive columns (_MC_MULTILABEL, rows x outputs): roc_auc_score
        and average_precision_score score a 'multilabel-indicator' y_true and
        refuse any other type in `_average_binary_score`'s words; log_loss,
        brier_score_loss and the D^2 scores binarize y_true
        (`_one_hot_encoding_multiclass_target`): LabelBinarizer refuses a
        multi-output type; with `labels`, the fit of the labels, their
        `_isin` check (a 2-D y_true's `set` is unhashable), the two-label
        check and the transform's multilabel refusal, in that order; a
        multilabel-indicator target without `labels` is scored
        (`_multilabel_scores_value`, lane w1033; as the label-ranking
        metrics are);
      * top_k_accuracy_score: `column_or_1d(y_true)` first.
    The D^2 scores of fewer than two rows over the columns: nan and their
    warning. The side's labels are read through the row's value words
    (`_multi_floats`), never its probabilities. A REGRESSION row over the
    make_scorer's predict_proba (`_response_regression`'s case on several
    outputs): y_true converted first (`_check_reg_targets`), then the list's
    `check_array` refusal, or over the positive columns the row's rows x
    outputs program (the fold estimator's blocks of `widths` columns, each
    output's last column)."""
    var m = row.outs
    if row.family == _F_REG:
        if mclasses == _MC_LIST and count != m:
            # `_check_reg_targets`' first check: the list's length is its outputs
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(count)
                        + ", " + String(m) + ((", " + String(count)) if row.w_n > 0 else String("")) + "]")
        if row.metric == REG_MEDAE or row.metric == REG_MAX_ERROR:
            var lvk = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.lv_at)
            for c in range(row.lv_n):  # small-loop(the outputs' labels: their kinds)
                if Int(lvk[unsafe_offset=2 * c + 1]) != SCORER_LABEL_NUMBER:
                    raise Error(SCORER_NUMERIC_WORDS)
        var yv = List[Float32]()
        var numeric_v = True
        _multi_floats(row, label_words, truth, count, True, yv, numeric_v)
        if mclasses == _MC_LIST:
            var same = True
            for j in range(1, len(widths)):  # small-loop(the outputs' block widths)
                same = same and widths[j] == widths[0]
            if same:
                raise Error("ValueError: Found array with dim 3, while dim <= 2 is required.")
            raise Error("ValueError: setting an array element with a sequence. The requested array has an "
                        + "inhomogeneous shape after 2 dimensions. The detected shape was (" + String(m) + ", "
                        + String(count) + ") + inhomogeneous part.")
        var yp = _positive_columns(response, count, cols, widths)
        var shown = String("")
        if row.param_word >= 0 and row.param_word < len(label_words):
            shown = label_words[row.param_word].copy()
        var per_output = List[Float64]()
        var warn = 0
        var value = reg_metric_options_run(route, row.metric, Int(yv.unsafe_ptr()), Int(yp.unsafe_ptr()), count, m, w,
                                           row.mo, row.ff, row.param, row.param_given, shown, per_output, warn)
        _ = len(yv)  # read by the program above
        _ = len(yp)
        if len(per_output) > 1:
            _number_error(row, label_words, per_output)
        if warn != 0:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_FEW, 1.0 if reg_metric_d2(row.metric) else 0.0)
        return value
    if row.family == _F_TOP_K:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(count) + ", " + String(m)
                    + ") instead.")
    var yt = List[Float32]()
    var numeric = True
    _multi_floats(row, List[String](), truth, count, False, yt, numeric)
    var target = _multi_type(yt, numeric)
    var multilabel = target == "multilabel-indicator"
    var equal = True
    for j in range(1, len(widths)):  # small-loop(the outputs' block widths)
        equal = equal and widths[j] == widths[0]
    var array_words = String("ValueError: Found array with dim 3, while dim <= 2 is required.")
    if not equal:
        array_words = ("ValueError: setting an array element with a sequence. The requested array has an "
                       + "inhomogeneous shape after 2 dimensions. The detected shape was (" + String(m) + ", "
                       + String(count) + ") + inhomogeneous part.")
    var weighted = (", " + String(count)) if row.w_n > 0 else String("")
    if row.family == _F_AP and mclasses == _MC_LIST:
        if multilabel and row.wmode == 1:
            raise Error("ValueError: Parameter pos_label is fixed to 1 for multilabel-indicator y_true. Do not set "
                        + "pos_label or set pos_label to 1.")
        if not multilabel:
            raise Error("ValueError: " + target + " format is not supported")
        if count != m:
            raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(count)
                        + ", " + String(m) + weighted + "]")
        raise Error(array_words)
    if row.family == _F_RANKS or row.family == _F_ROC or row.family == _F_AP:
        if mclasses == _MC_LIST:
            raise Error(array_words)
        return _multilabel_scores_value(route, label_words, row, yt, target, _positive_columns(response, count, cols, widths),
                                        count, w, notices)
    if row.family == _F_LOG_LOSS or row.family == _F_BRIER or row.family == _F_D2P:
        if mclasses == _MC_LIST:
            if row.family == _F_D2P and m != count:
                raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(m)
                            + ", " + String(count) + weighted + "]")
            raise Error(array_words)
        if row.family == _F_D2P and count < 2:
            member_notice_add(notices, MEMBER_NOTICE_METRIC_FEW, 1.0)
            return _nan64()
        if row.sel_n > 0:
            # a `labels` kwarg (the UNPACK's words, `_multi_labels_flags`):
            # one in-labels flag per output label (value-word order), then
            # the fit's empty-labels word and the one-label word (-1: none)
            if row.sel_n != row.lv_n + 2:
                raise Error("member ABI: a multi-output probability scorer's labels flags are cut short")
            var flags = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=row.sel_at)
            var empty_word = Int(flags[unsafe_offset=row.lv_n])
            var one_word = Int(flags[unsafe_offset=row.lv_n + 1])
            if empty_word >= 0:
                if empty_word >= len(label_words):
                    raise Error("member ABI: a search scorer's labels refusal word is missing")
                raise Error(label_words[empty_word])
            var counts = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=row.counts_at)
            var offsets = List[Int](length=m, fill=0)
            for j in range(1, m):  # small-loop(the outputs' first labels)
                offsets[j] = offsets[j - 1] + counts[unsafe_offset=j - 1]
            var t = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=truth)
            for i in range(count * m):  # driver-loop: over the side's rows x outputs (is each label listed)
                var at = offsets[i % m] + Int(t[unsafe_offset=i])
                if at < 0 or at >= row.lv_n:
                    raise Error("ValueError: y codes outside [0, n_classes)")
                if flags[unsafe_offset=at] == Int32(0):
                    raise Error("TypeError: unhashable type: 'numpy.ndarray'")
            if one_word >= 0:
                if one_word >= len(label_words):
                    raise Error("member ABI: a search scorer's labels refusal word is missing")
                raise Error(label_words[one_word])
            if multilabel:
                raise Error("ValueError: The object was not fitted with multilabel input.")
            raise Error("ValueError: Multioutput target data is not supported with label binarization")
        return _multilabel_scores_value(route, label_words, row, yt, target, _positive_columns(response, count, cols, widths),
                                        count, w, notices)
    raise Error("RuntimeError: a multi-output classifier's probability scorer of no typed family")


def _refuse_text_positive(label_words: List[String], truth: Int, count: Int, classes: Int) raises:
    """The Brier score and its D^2 of one column of probabilities name no positive class among texts: scikit-learn's
    `_check_pos_label_consistency` refusal (`label_words`: the classes' reprs first, a text's in quotes)."""
    if classes < 1 or len(label_words) < classes or not (label_words[0].startswith("'") or label_words[0].startswith("\"")):
        return
    var shown = String("")
    for c in range(classes):  # small-loop(at most two classes, a refusal's words)
        for i in range(count):  # refusal only: whether a row of the side holds the class
            if _code_at(truth, i) == c:
                shown += (", " if shown.byte_length() > 0 else "") + label_words[c]
                break
    raise Error("ValueError: y_true takes value in {" + shown + "} and pos_label is not specified: either make "
                + "y_true take value in {0, 1} or {-1, 1} or pass pos_label explicitly.")


@always_inline
def _code_at(codes: Int, i: Int) -> Int:
    """Word i of the int32 class codes at `codes`."""
    return Int(MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=codes)[unsafe_offset=i])


def _present_count(truth: Int, count: Int, classes: Int) -> Int:
    """The number of class codes y_true holds (the warning's n_classes)."""
    var seen = List[Bool](length=max(classes, 1), fill=False)
    var got = 0
    for i in range(count):  # driver-loop: over the side's rows (the classes y_true holds)
        var c = _code_at(truth, i)
        if c >= 0 and c < classes and not seen[c]:
            seen[c] = True
            got += 1
    return got


def _cluster_value(route: MetricRoute, cluster: EntryRef, row: MselScorer, truth: Int, response: Int, count: Int,
                   classes: Int) raises -> Float64:
    """A clustering scorer on one side (lane mf-cluster5). A classifier's
    side: class codes in 0 .. classes-1 on both (codes keep their labels'
    order, so the union codes and the Rand pair counts are the door's). A
    clusterer's side (`classes` 0): the true labels arrive as float32 words
    of integers (read back exactly, else the door's int32 refusal) and the
    member's cluster ids as int32."""
    var labels = List[Int32]()
    var t = truth
    if classes == 0:
        labels = List[Int32](unsafe_uninit_length=max(count, 1))
        var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=truth)
        for i in range(count):  # driver-loop: over the side's rows (the true labels as int32)
            var v = src[unsafe_offset=i]
            if not (v >= -2147483648.0 and v < 2147483648.0) or Float32(Int32(Int(v))) != v:
                raise Error("ValueError: labels_true must hold integer labels that fit in int32")
            labels[i] = Int32(Int(v))
        t = Int(labels.unsafe_ptr())
    if classes == 0 and row.fpred != 0:
        # LANE mf-rows8b (row :3899): a regressor's float predictions under a
        # clustering scorer. The public cluster doors take integer labels
        # only (bindings/mcls_cluster_door.mojo `_pair_i32` / the MI doors,
        # bindings/mcls_common_unpack.mojo `mc_i32_1d`): labels_pred of the
        # member's float buffer refuses in their words, after labels_true's
        # check above (their order), on every side.
        raise Error("mojolearn metrics: labels_pred must be an integer label array, got buffer format "
                    + (String("'d'") if row.fpred == 2 else String("'f'"))
                    + "; the ported kernels take int32 labels")
    var value: Float64
    # lane mf-score8: v_measure's beta (the param word), NMI / AMI's
    # average_method (the flag word: 0 min, 1 geometric, 2 arithmetic, 3 max)
    var beta = row.param if row.param_given else 1.0
    var method = row.flag if row.flag >= 0 else 2
    if row.metric >= _CL_PAIR and side_on_device(response):
        value = _pair_slots_value(route, cluster, row.metric - _CL_PAIR, t, response, count, classes, beta)
    elif row.metric >= _CL_PAIR:
        value = cluster_pair_run(cluster, row.metric - _CL_PAIR, t, response, count, beta)
    elif classes == 0:
        # NMI / AMI read codes in 0 .. k-1: the union codes of the raw labels
        # (order-preserving, so each clustering's own classes are the door's).
        var codes = List[Int32]()
        var k = cluster_union_codes(t, response, count, codes)
        var base = Int(codes.unsafe_ptr())
        # `_average_method('arithmetic')` (the scorers pass no average_method)
        value = cluster_mi_run(route, row.metric == _CL_AMI, base, base + 4 * count, count, k, method)
        _ = len(codes)
    else:
        # `_average_method('arithmetic')` (the scorers pass no average_method)
        value = cluster_mi_run(route, row.metric == _CL_AMI, t, response, count, classes, method)
    _ = len(labels)  # read by the RUN above
    return value


def _present_words(label_words: List[String], seen: List[Bool]) -> String:
    """`str(present)`: the present labels' reprs as a Python list prints them."""
    var out = String("[")
    var first = True
    for c in range(len(seen)):  # small-loop(the class codes present)
        if not seen[c]:
            continue
        if not first:
            out += ", "
        first = False
        out += label_words[c] if c < len(label_words) else String(c)
    return out + "]"


def _binary_value(route: MetricRoute, label_words: List[String], row: MselScorer, truth: Int, response: Int,
                  count: Int, classes: Int, positive: Int, w: Int, mut warn: Int) raises -> Float64:
    """The binary label scorers on one side, the door's `_set_wise_labels`
    order first (bindings/mcls_classify_door.mojo): more than two present
    labels refuse; pos_label of another type refuses; a pos_label not among
    two present labels refuses with them; else
    bindings/mcls_classify_run.mojo `label_binary_run` (an absent positive
    as one more class code that no row holds: scored 0.0, as the door
    scores `labels=[pos_label]`)."""
    var t = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=truth)
    var p = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=response)
    var seen = List[Bool](length=max(classes, 1), fill=False)
    var present = 0
    var marks = List[Int32]()
    var device = side_on_device(response)
    if device:
        # (lane w708c) the predicted codes stay on the device: which classes they hold is counted there
        marks = List[Int32](length=max(classes, 1), fill=Int32(-1))
        side_host_marks(truth, count, classes, marks)
        side_marks(route, response, count, classes, marks)
        for c in range(classes):  # small-loop(the class codes)
            if marks[c] == 0:
                seen[c] = True
                present += 1
    for i in range(0 if device else count):  # driver-loop: over the side's rows (the present labels)
        var a = Int(t[unsafe_offset=i])
        var b = Int(p[unsafe_offset=i])
        if a < 0 or a >= classes or b < 0 or b >= classes:
            raise Error("ValueError: y codes outside [0, n_classes)")
        if not seen[a]:
            seen[a] = True
            present += 1
        if not seen[b]:
            seen[b] = True
            present += 1
    if present > 2:
        raise Error("Target is multiclass but average='binary'. Please choose another average setting, one of "
                    + "[None, 'micro', 'macro', 'weighted'].")
    if row.pos_float:
        # a float pos_label (lane mf-score6): the door's `mc_positive` refusal
        raise Error(SCORER_FLOAT_POS_WORDS)
    if positive == SCORER_POSITIVE_KIND:
        raise Error("pos_label must use the same type as the targets")
    var absent = positive == SCORER_POSITIVE_ABSENT
    if (absent or (positive >= 0 and positive < classes and not seen[positive])) and present >= 2:
        raise Error("pos_label=" + msel_scorer_pos_words(row, label_words, positive)
                    + " is not a valid label. It should be one of " + _present_words(label_words, seen))
    if absent:
        return label_binary_options_run(route, row.metric, truth, response, count, classes + 1, classes, row.zd,
                                        row.fmode, row.b2, w, marks, warn)
    return label_binary_options_run(route, row.metric, truth, response, count, classes, positive, row.zd, row.fmode,
                                    row.b2, w, marks, warn)


def msel_scorer_caller(row: MselScorer) -> String:
    """Lane mf-score6: the `caller` whose words the metric door's weight and
    average refusals carry (bindings/mcls_classify_door.mojo `mc_pair`,
    bindings/metrics_exp_cls_door.mojo `mx_pair`, the curve, rank and
    ranking doors); the UNPACK spells the weights' refusals with it too."""
    if row.family == _F_REG:
        return reg_metric_caller(row.metric)
    if row.family == _F_ACCURACY:
        return String("accuracy_score")
    if row.family == _F_LOG_LOSS:
        return String("log_loss")
    if row.family == _F_AP:
        return String("average_precision_score")
    if row.family == _F_BRIER:
        return String("brier_score_loss")
    if row.family == _F_RANKS:
        return String(row.name)
    if row.family == _F_TOP_K:
        return String("top_k_accuracy_score")
    if row.family == _F_ROC:
        return String("roc_auc_score")
    if row.family == _F_CLUSTER:
        return String(row.name)
    if row.family == _F_COUNT:
        if row.metric == _CNT_CORRECT:
            return String("accuracy_score")
        return String("hamming_loss") if row.metric == _CNT_HAMMING else String("zero_one_loss")
    if row.family == _F_KAPPA:
        return String("cohen_kappa_score")
    if row.family == _F_HINGE:
        return String("hinge_loss")
    if row.family == _F_D2P:
        return String("d2_log_loss_score") if row.metric == 1 else String("d2_brier_score")
    if row.family == _F_CLR:
        return String("class_likelihood_ratios")
    if row.metric == LBL_JACCARD:
        return String("jaccard_score")
    if row.metric == LBL_BALANCED:
        return String("balanced_accuracy_score")
    if row.metric == LBL_MCC:
        return String("matthews_corrcoef")
    return String("precision_recall_fscore_support")


def _check_weights(row: MselScorer, count: Int) raises:
    """Lane mf-score6: a make_scorer's sample_weight on one side, checked as
    the door's `_sample_weight_f32` checks it (bindings/metrics_reg_door.mojo
    `_reg_weights`, in its order and words): as many entries as the side's
    samples (scikit-learn passes the same kwarg to every side, so its
    `check_consistent_length` refuses any other length too), finite and
    nonnegative, a positive largest weight."""
    var caller = msel_scorer_caller(row)
    if row.w_n != count:
        raise Error("mojolearn " + caller + ": sample_weight has " + String(row.w_n) + " entries for " + String(count)
                    + " samples")
    var w = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=row.w_at)
    var most = Float32(0.0)
    for i in range(count):  # driver-loop: over the side's weights (the door's value checks)
        var v = w[unsafe_offset=i]
        if not (v >= 0.0 and v - v == 0.0):
            raise Error("mojolearn " + caller + ": sample_weight must have finite nonnegative entries")
        most = max(most, v)
    if not most > 0.0:
        raise Error("mojolearn " + caller + ": sample_weight must have positive total weight")


def _fraction_digits(v: Float64) -> String:
    """`v` (finite, >= 0) as NumPy's positional 'maxprec' form with
    precision 8 prints it, without padding: the integer part, '.', then at
    most 8 fraction digits with the trailing zeros dropped."""
    var whole = Int(v)
    # lane w102-census-rest (2026-12-14, census cpc1-0022 LINE :1984): error-message digits only (not result
    # arithmetic); pinned so the census needs no allow entry.
    var scaled = Int(identical_mul64(v - Float64(whole), 1e8) + 0.5)
    if scaled >= 100000000:
        whole += 1
        scaled -= 100000000
    var digits = String(scaled)
    while digits.byte_length() < 8:  # small-loop(left zero padding to 8 digits)
        digits = "0" + digits
    var end = digits.byte_length()
    while end > 0 and String(digits[byte=end - 1 : end]) == "0":  # small-loop(the trailing zeros)
        end -= 1
    return String(whole) + "." + String(digits[byte=0:end])


def _ndarray_words(values: List[Float64], sign: Float64) -> String:
    """`str(sign * values)` of a 1-D float64 array as NumPy prints it (the
    positional form: each value's integer part right-aligned and its
    fraction left-aligned to the widest, 'nan' right-aligned, lines wrapped
    at 75 columns with a one-space indent). NumPy switches to its
    exponential form for values >= 1e8, or a smallest nonzero below 1e-4,
    or a spread above 1000; scorer values of label metrics lie in [0, 1]
    and those forms are printed positionally here (an approximation)."""
    var parts = List[String]()
    var lead = 0
    var frac = 0
    for i in range(len(values)):  # small-loop(the labels' values)
        var v = sign * values[i]
        if v != v:
            parts.append(String("nan"))
            continue
        var neg = v < 0.0
        var text = _fraction_digits(-v if neg else v)
        if neg:
            text = "-" + text
        var dot = text.find(".")
        lead = max(lead, dot)
        frac = max(frac, text.byte_length() - dot - 1)
        parts.append(text)
    var cells = List[String]()
    for i in range(len(parts)):  # small-loop(the labels' values: padded)
        var text = parts[i].copy()
        var dot = text.find(".")
        if dot < 0:
            var width = lead + 1 + frac
            while text.byte_length() < width:  # small-loop(left padding)
                text = " " + text
        else:
            while dot < lead:  # small-loop(left padding)
                text = " " + text
                dot += 1
            while text.byte_length() - dot - 1 < frac:  # small-loop(right padding)
                text += " "
        cells.append(text)
    var out = String("")
    var line = String("[")
    for i in range(len(cells)):  # small-loop(the labels' values: NumPy's line wrapping)
        var word = cells[i].copy()
        var limit = 75
        if i + 1 < len(cells):
            word += " "
        else:
            limit = 74
        if line.byte_length() + word.byte_length() > limit and line.byte_length() > 1:
            out += String(line.rstrip()) + "\n"
            line = String(" ")
        line += word
    return out + line + "]"
