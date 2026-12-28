# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE THRESHOLD, CALIBRATION AND BICLUSTER FUNCTIONS OF THE METRICS' TYPED ENTRY (lane w550-a6, 2026-12-20;
~/mojolearn-evidence/briefs-20261220b/w523-result.md task A6). Operations of `mojolearn.metrics.functions.v1`
(metrics/metrics_fn_entry.mojo), their request words metrics/metrics_fn_request.mojo's:

  FN_CM_THRESHOLDS (52)    metrics.confusion_matrix_at_thresholds(y_true, y_score, *, pos_label, sample_weight):
                           scikit-learn 1.9.1 sklearn/metrics/_ranking.py:934. The targets, pos_label and weights in
                           roc_curve's words and order (metrics/metrics_fn_entry.mojo `_curve`), then THE CURVE BODY
                           (x_metrics/ranking.mojo `bin_curve_unit`, the stage roc_curve runs) and one emit unit
                           (x_metrics/thresholds.mojo OP_CMT_EMIT). The RESULT: tns, fps, fns, tps, thresholds
                           (float64; the thresholds are the float32 scores widened, decreasing).
  FN_METRIC_THRESHOLDS (53) metrics.metric_at_thresholds(y_true, y_score, metric_func, *, sample_weight,
                           metric_params): _ranking.py:2260. metric_func is the NAME of one of this library's binary
                           metrics (a Python callable is never called: refused by the schema in words naming the names;
                           ~/mojolearn-evidence/briefs-20261220b/_decisions_expose_sklearn.md); each metric is computed
                           from the same counts at every threshold in one parallel pass (OP_MAT_EMIT + metric).
                           metric_params: the metric's numeric keyword arguments (MAT_* below). The RESULT:
                           metric_values, thresholds.
  FN_CALIBRATION (54)      calibration.calibration_curve(y_true, y_prob, *, pos_label, n_bins, strategy):
                           sklearn/calibration.py (`calibration_curve`), its order: the 1-D rules, pos_label, the
                           [0, 1] range, at most two labels, then the bins on the column (x_metrics/thresholds.mojo
                           OP_CAL_*: the quantile edges by order_quantile over the col_sort order, the searchsorted bin
                           of each row, THE grouped reduction group_sort / group_sum for the counts and the sums, the
                           non-empty bins' ratios). The RESULT: prob_true, prob_pred.
  FN_CONSENSUS (55)        metrics.consensus_score(a, b, *, similarity): sklearn/metrics/cluster/_bicluster.py:100.
                           a and b each an ARRAY LIST of two 2-D indicator arrays (rows, columns); the Jaccard matrix on
                           the column (OP_BIC_SIZE, OP_BIC_PAIR), then the assignment on it too, over that bicluster
                           matrix (optimize/lsa_body.mojo `lsa_min`, the body of optimize.linear_sum_assignment, of
                           1 - matrix) and numpy's pairwise sum of the matched values (`_numpy_pairwise_sum`) over the
                           larger set's size. The RESULT: score.

CARE: once per call: the label encode, one parallel flag map (or the kept codes), one program whose units are parallel
over the rows or the thresholds; the host's own loops are over the RESULT's few rows (one copy each), the bins or the
biclusters (model structure). No caller of another operation pays anything: these are new operations of the entry.
Bits: the curve counts are roc_curve's (the same stages in the same order); each value is one correctly rounded
binary64 operation chain (core/soft_f64.mojo) on every column.
"""
from std.memory import bitcast, unsafe_memcpy
from core.member_abi import MEMBER_F64
from core.fn_words import fn_given
from core.arena_prog_run import MetricKeptInputs, MetricArenaOwner, metric_slots_run_words
from core.metrics_program_plan import MetricProgramPlan
from core.host_finite_scan import host_all_finite_f32
from core.family_cast_impl import family_min_f32, family_max_f32
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from checks.numerics import identical_mul64
from metrics.metrics_exp_common_run import MX_NONE
from core.device_write import on_device
from metrics.metric_lent import CurveLent, MetricLent, metric_check_weights
from metrics.metrics_fn_kept import fn_kept_open, fn_kept_buffer, fn_code_input
from metrics.metrics_fn_lent import fn_answers_there, fn_lab_of, fn_unit_range  # lane w911: arrays lent on the device
from metrics.metrics_fn_labels import (
    FnClasses, fn_refuse_multilabel, fn_label_cols, fn_refuse_rank2, fn_curve_pos, fn_flag_table,
    fn_list_text,
)
from metrics.metrics_fn_request import (
    FnWords, FnFloats, fn_route, FA_TRUE, FA_PRED, FA_WEIGHTS, FA_POS_TEXT, FA_DICT_VALUES, FA_DICT_KEYS, FI_N,
    FI_TRUE_DTYPE, FI_POS, FI_COLS, FI_POS_LENGTH, FI_TRUE_COLS, FI_TRUE_RANK, FI_CHOICE, FI_K, FI_BATCH,
    FI_POS_GIVEN,
)
from metrics.metrics_fn_out import FnOut, FN_NOTICE_UNDEFINED_METRIC, FN_NOTICE_USER
from max.gpu.host import DeviceContext
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from metrics.metrics_store import metrics_store_ctx
from optimize.lsa_body import lsa_min # THE linear sum assignment (optimize.linear_sum_assignment's body; a leaf)
from x_metrics.thresholds import (
    OP_CMT_EMIT, OP_MAT_EMIT, OP_CAL_GATHER, OP_CAL_EDGES, OP_CAL_BIN, OP_CAL_OUT, OP_BIC_SIZE, OP_BIC_PAIR,
    MAT_ACCURACY, MAT_BALANCED_ACCURACY, MAT_COHEN_KAPPA, MAT_F1, MAT_FBETA, MAT_HAMMING, MAT_JACCARD, MAT_MATTHEWS,
    MAT_PRECISION, MAT_RECALL, MAT_ZERO_ONE, MAT_METRICS, MAT_FLAG_NORMALIZE, MAT_FLAG_ADJUSTED, MAT_FLAG_POS_ZERO,
)

comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
#: an ARRAY LIST item's table words (core/function_call.mojo THE ARRAY LIST, an unnamed `any_rank` list): its
#: address, its second extent, its MOJOLEARN dtype, its shape block (rank, then the extents)
comptime _LIST_WORDS = 4
#: the MOJOLEARN dtype codes of an indicator item (capi/mojolearn_core.h): float32 (every other dtype is cast to it by
#: the call) and bool (one byte, taken as given)
comptime _DTYPE_F32 = 0
comptime _DTYPE_BOOL = 16


# ---- the RESULT's rows


def _copy_f64(arena: MetricArenaOwner, at: Int, dst: Int, count: Int):
    """`count` binary64 values at arena word `at` into a RESULT row at `dst` (one copy)."""
    if count > 0:
        unsafe_memcpy(dest=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=dst),
                      src=MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=arena.base() + 4 * at),
                      count=2 * count)


# ---- the targets of the curve functions (roc_curve's rules, metrics/metrics_fn_entry.mojo `_curve`)


def _curve_pos(lab_classes: FnClasses, q: FnWords, a: FnWords) raises -> FnClasses:
    """THE pos_label rule of the binary curves (metrics/metrics_fn_labels.mojo `fn_curve_pos`, roc_curve's)."""
    return fn_curve_pos(lab_classes, fn_given(q, FI_POS_GIVEN), q[unsafe_offset=FI_POS], a[unsafe_offset=FA_POS_TEXT], q[unsafe_offset=FI_POS_LENGTH])


def _counts_stage(mut plan: MetricProgramPlan, n: Int, weighted: Bool, mut S: Int, mut POS: Int,
                  mut fps: Int, mut tps: Int, mut thr: Int, mut cnt: Int) raises:
    """THE CURVE BODY's stage as roc_curve runs it (metrics/metrics_exp_curve_run.mojo `curve_sized_run`, no drop):
    the inputs S (scores), POS (flags) and, weighted, W; the counts' scratch."""
    S = plan.input(n)
    POS = plan.input(n)
    var W = MX_NONE
    if weighted:
        W = plan.input(n)
    var order = plan.scratch(n)
    cnt = plan.scratch(1)
    fps = plan.scratch(2 * n)  # (a binary64 a point)
    tps = plan.scratch(2 * n)
    thr = plan.scratch(n)
    plan.stage_op("bin_curve", 1, [S, 1, POS, W, n, order, fps, tps, thr, cnt, MX_NONE, 0, 0, 0])


# ---- confusion_matrix_at_thresholds


def fn_cm_thresholds(a: FnWords, q: FnWords) raises -> Int:
    """confusion_matrix_at_thresholds (module note); the RESULT handle."""
    var caller = String("confusion_matrix_at_thresholds")
    var n = q[unsafe_offset=FI_N]
    if not a[unsafe_offset=FA_PRED]:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    # `type_of_target`: binary, or multiclass with a pos_label (roc_curve's order: the multilabel refusal, the rank)
    fn_refuse_multilabel(fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE]), "y_true", caller)
    fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_DTYPE], "y_true")
    var lab = fn_lab_of(a, q, FA_TRUE, n, "y_true")
    if lab.classes.count() > 2 and not fn_given(q, FI_POS_GIVEN):
        raise Error("ValueError: multiclass format is not supported")
    var pos = _curve_pos(lab.classes, q, a)
    if q[unsafe_offset=FI_COLS] > 1:
        raise Error("ValueError: mojolearn " + caller + ": y_score must be 1-D, got shape (" + String(n) + ", "
            + String(q[unsafe_offset=FI_COLS]) + ")")
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        metric_check_weights(a[unsafe_offset=FA_WEIGHTS], n, caller)
    if n <= 0:
        raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var flags_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab,
                                 fn_flag_table(lab.classes, pos), kept, mapped)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_PRED], n, kept)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_WEIGHTS], n, kept)
    var weighted = a[unsafe_offset=FA_WEIGHTS] != 0
    var plan = MetricProgramPlan()
    var S = 0
    var POS = 0
    var fps = 0
    var tps = 0
    var thr = 0
    var cnt = 0
    _counts_stage(plan, n, weighted, S, POS, fps, tps, thr, cnt)
    var LEN = plan.want(plan.alloc(6), 6, -1, 1)
    var OUT = plan.alloc(10 * (n + 1))
    var curves = CurveLent(fn_answers_there(a, lab))  # lane w928: given an array on the device, the rows stay there
    for k in range(5):  # small-loop(5: the five output arrays): fixed
        curves.want(plan, OUT + 2 * k * (n + 1), 2 * (n + 1), LEN)
    plan.stage(OP_CMT_EMIT, n + 1, [n, fps, tps, thr, cnt, OUT, LEN])
    var addresses: Array[Int, 3] = [a[unsafe_offset=FA_PRED], flags_at, a[unsafe_offset=FA_WEIGHTS]]
    var sizes: Array[Int, 3] = [n, n, n]
    var arena = metric_slots_run_words(route.with_kept(kept), plan, Int(addresses.unsafe_ptr()),
                                       Int(sizes.unsafe_ptr()), 3 if weighted else 2, List[Int]())
    _ = addresses
    _ = sizes
    _ = len(mapped)  # read through its address above
    _ = len(kept.slots)
    _ = len(lab.codes)
    var m = arena.i32(LEN)
    if arena.i32(LEN + 1) != 0 or m <= 0:
        raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
    var res = FnOut()
    var names: List[String] = [String("tns"), String("fps"), String("fns"), String("tps"), String("thresholds")]
    if curves.there():
        curves.land(names, [m, m, m, m, m], res)
        return res.mint()
    for k in range(5):  # small-loop(5: the five output arrays): fixed
        var dst = res.vector(names[k], MEMBER_F64, m)
        _copy_f64(arena, OUT + 2 * k * (n + 1), dst, m)
    _ = arena  # the copies above read its words through arena.base()
    return res.mint()


# ---- metric_at_thresholds


def _dict_keys(a: FnWords, q: FnWords) raises -> List[String]:  # raises: String.split may (audit w550-a6a)
    """metric_params' keys, lent as one chr(31)-joined text (S-DICT: their bytes at FA_DICT_KEYS, the count FI_BATCH)."""
    var keys = String("")
    var nbytes = q[unsafe_offset=FI_BATCH]
    if a[unsafe_offset=FA_DICT_KEYS] != 0 and nbytes > 0:
        var kp = _U8P(unsafe_from_address=a[unsafe_offset=FA_DICT_KEYS])
        var bytes = List[UInt8](capacity=nbytes)
        for b in range(nbytes):  # small-loop(the key text's bytes: a parameter, once per call)
            bytes.append(kp[unsafe_offset=b])
        keys = String(StringSlice(unsafe_from_utf8=Span(bytes)))
    var named = List[String]()
    var parts = keys.split(chr(31))
    for k in range(q[unsafe_offset=FI_K]):  # small-loop(metric_params' keys, once per call)
        named.append(String(parts[k]) if k < len(parts) else String(""))
    return named^


def _metric_name(code: Int) -> String:
    """metric_func's spelling of a MAT_* code (the schema's spellings, for the refusal words)."""
    if code == MAT_ACCURACY:
        return "accuracy_score"
    if code == MAT_BALANCED_ACCURACY:
        return "balanced_accuracy_score"
    if code == MAT_COHEN_KAPPA:
        return "cohen_kappa_score"
    if code == MAT_F1:
        return "f1_score"
    if code == MAT_FBETA:
        return "fbeta_score"
    if code == MAT_HAMMING:
        return "hamming_loss"
    if code == MAT_JACCARD:
        return "jaccard_score"
    if code == MAT_MATTHEWS:
        return "matthews_corrcoef"
    if code == MAT_PRECISION:
        return "precision_score"
    if code == MAT_RECALL:
        return "recall_score"
    return "zero_one_loss"


def _metric_keys(code: Int) -> String:
    """The metric_params keys metric `code` takes (its numeric keyword arguments; the refusal's words)."""
    if code == MAT_ACCURACY or code == MAT_ZERO_ONE:
        return "'normalize'"
    if code == MAT_BALANCED_ACCURACY:
        return "'adjusted'"
    if code == MAT_FBETA:
        return "'beta', 'pos_label', 'zero_division'"
    if code == MAT_PRECISION or code == MAT_RECALL or code == MAT_F1 or code == MAT_JACCARD:
        return "'pos_label', 'zero_division'"
    return "none"


def _f64_words(value: Float64) -> Tuple[Int32, Int32]:
    """A binary64 as two Int32 words, low first (the arena's form)."""
    var bits = bitcast[DType.uint64](value)
    return (bitcast[DType.int32](UInt32(bits & 0xFFFFFFFF)), bitcast[DType.int32](UInt32(bits >> 32)))


def fn_metric_thresholds(a: FnWords, q: FnWords) raises -> Int:
    """metric_at_thresholds (module note); the RESULT handle."""
    var caller = String("metric_at_thresholds")
    var n = q[unsafe_offset=FI_N]
    var code = q[unsafe_offset=FI_CHOICE]
    if not a[unsafe_offset=FA_PRED] or code < 0 or code >= MAT_METRICS:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    var name = _metric_name(code)
    # metric_params: the metric's numeric keyword arguments, each read once (refused in words when the metric takes
    # no such argument here)
    var beta = Float64(1.0)
    var beta_given = False
    var zd = Float64(0.0)
    var zd_given = False
    var flags = MAT_FLAG_NORMALIZE
    var keys = _dict_keys(a, q)
    if len(keys) > 0 and a[unsafe_offset=FA_DICT_VALUES] == 0:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    for k in range(len(keys)):  # small-loop(metric_params' keys, once per call)
        var key = keys[k]
        var v = FnFloats(unsafe_from_address=a[unsafe_offset=FA_DICT_VALUES])[unsafe_offset=k]
        var takes = False
        if key == "beta" and code == MAT_FBETA:
            if not (v >= 0.0):
                raise Error("ValueError: The 'beta' parameter of fbeta_score must be a float in the range [0.0, inf]. "
                            + "Got " + String(v) + " instead.")
            beta = v
            beta_given = True
            takes = True
        elif key == "zero_division" and (code == MAT_FBETA or code == MAT_PRECISION or code == MAT_RECALL
                                         or code == MAT_F1 or code == MAT_JACCARD):
            if not (v == 0.0 or v == 1.0 or v != v):
                raise Error("ValueError: The 'zero_division' parameter of " + name + " must be a float among {0.0, "
                            + "1.0, nan} (or 'warn', the default). Got " + String(v) + " instead.")
            zd = v
            zd_given = True
            takes = True
        elif key == "normalize" and (code == MAT_ACCURACY or code == MAT_ZERO_ONE):
            flags = (flags | MAT_FLAG_NORMALIZE) if v != 0.0 else (flags & ~MAT_FLAG_NORMALIZE)
            takes = True
        elif key == "adjusted" and code == MAT_BALANCED_ACCURACY:
            flags = (flags | MAT_FLAG_ADJUSTED) if v != 0.0 else (flags & ~MAT_FLAG_ADJUSTED)
            takes = True
        elif key == "pos_label" and (code == MAT_FBETA or code == MAT_PRECISION or code == MAT_RECALL
                                     or code == MAT_F1 or code == MAT_JACCARD):
            # audit w550-a6a: scikit-learn passes metric_params to the metric, whose pos_label picks the class scored;
            # the present labels are the predictions' 0 and 1 (`_check_set_wise_labels`' words otherwise)
            if v == 0.0:
                flags = flags | MAT_FLAG_POS_ZERO
            elif v != 1.0:
                var integral = v > -9.0e15 and v < 9.0e15 and Float64(Int(v)) == v  # NaN and inf fail the bounds
                var shown = String(Int(v)) if integral else String(v)
                raise Error("ValueError: pos_label=" + shown + " is not a valid label. It should be one of [0, 1]")
            takes = True
        if not takes:
            raise Error("TypeError: " + caller + "(): metric_params key '" + key + "' is not an argument " + name
                        + " takes here (its numeric keyword arguments: " + _metric_keys(code) + ")")
    if code == MAT_FBETA and not beta_given:
        raise Error("TypeError: fbeta_score() missing 1 required keyword-only argument: 'beta' (give it in "
                    + "metric_params)")
    # `_sort_inputs_and_compute_classification_thresholds`: the 1-D rules; the thresholded predictions are 0 and 1,
    # so the metric reads y_true's classes as 0 and 1 (its default pos_label 1)
    fn_refuse_multilabel(fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE]), "y_true", caller)
    fn_refuse_rank2(q[unsafe_offset=FI_TRUE_RANK], q[unsafe_offset=FI_TRUE_DTYPE], "y_true")
    var lab = fn_lab_of(a, q, FA_TRUE, n, "y_true")
    # scikit-learn calls the metric on y_true as given and the int predictions 0 / 1 (audit w550-a6a: its own words
    # where it refuses that pair; the multiclass forms it computes for other labels are not computed from two counts)
    if lab.classes.text:
        raise Error("ValueError: Mix of label input types (string and number)")
    var zero_one = True
    for c in range(lab.classes.count()):  # small-loop(the classes, once per call)
        if lab.classes.ints[c] != 0 and lab.classes.ints[c] != 1:
            zero_one = False
    if not zero_one:
        if (code == MAT_FBETA or code == MAT_PRECISION or code == MAT_RECALL or code == MAT_F1
                or code == MAT_JACCARD):
            raise Error("ValueError: Target is multiclass but average='binary'. Please choose another average "
                        + "setting, one of [None, 'micro', 'macro', 'weighted'].")
        raise Error("ValueError: " + caller + "(): y_true takes value in " + fn_list_text(lab.classes) + "; "
                    + name + " is computed here from the two-class confusion counts at each threshold, so y_true "
                    + "takes value in {0, 1}, the thresholded predictions' classes")
    if q[unsafe_offset=FI_COLS] > 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(n) + ", " + String(q[unsafe_offset=FI_COLS])
            + ") instead.")
    if a[unsafe_offset=FA_WEIGHTS] != 0:
        metric_check_weights(a[unsafe_offset=FA_WEIGHTS], n, caller)
    if n <= 0:
        raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
    var pos = FnClasses(False)
    pos.append_int(1)
    var route = fn_route(a, q)
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var flags_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab,
                                 fn_flag_table(lab.classes, pos), kept, mapped)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_PRED], n, kept)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_WEIGHTS], n, kept)
    var weighted = a[unsafe_offset=FA_WEIGHTS] != 0
    var plan = MetricProgramPlan()
    var S = 0
    var POS = 0
    var fps = 0
    var tps = 0
    var thr = 0
    var cnt = 0
    _counts_stage(plan, n, weighted, S, POS, fps, tps, thr, cnt)
    var b = _f64_words(beta)
    var z = _f64_words(zd if zd_given else Float64(0.0))
    var words: List[Int32] = [b[0], b[1], z[0], z[1], Int32(flags)]
    var P = plan.input_words(words^)
    var LEN = plan.want(plan.alloc(6), 6, -1, 1)
    var OUT = plan.alloc(4 * (n + 1))
    var curves = CurveLent(fn_answers_there(a, lab))  # lane w928: given an array on the device, the rows stay there
    curves.want(plan, OUT, 2 * (n + 1), LEN)
    curves.want(plan, OUT + 2 * (n + 1), 2 * (n + 1), LEN)
    plan.stage(OP_MAT_EMIT + code, n + 1, [n, fps, tps, thr, cnt, OUT, LEN, 0, P])
    var addresses: Array[Int, 3] = [a[unsafe_offset=FA_PRED], flags_at, a[unsafe_offset=FA_WEIGHTS]]
    var sizes: Array[Int, 3] = [n, n, n]
    var arena = metric_slots_run_words(route.with_kept(kept), plan, Int(addresses.unsafe_ptr()),
                                       Int(sizes.unsafe_ptr()), 3 if weighted else 2, List[Int]())
    _ = addresses
    _ = sizes
    _ = len(mapped)
    _ = len(kept.slots)
    _ = len(lab.codes)
    var m = arena.i32(LEN)
    if arena.i32(LEN + 1) != 0 or m <= 0:
        raise Error("ValueError: mojolearn metrics: an empty curve has no thresholds")
    var res = FnOut()
    if curves.there():
        curves.land(["metric_values", "thresholds"], [m, m], res)
    else:
        _copy_f64(arena, OUT, res.vector("metric_values", MEMBER_F64, m), m)
        _copy_f64(arena, OUT + 2 * (n + 1), res.vector("thresholds", MEMBER_F64, m), m)
    # the metric's own warnings, once (each call of scikit-learn's metric warns; Python shows one)
    var negatives = arena.f64(LEN + 2)
    var positives = arena.f64(LEN + 4)
    _ = arena
    if (flags & MAT_FLAG_POS_ZERO) != 0:
        # pos_label 0: class 0's samples are the ones recall is taken over
        var swapped = negatives
        negatives = positives
        positives = swapped
    if code == MAT_RECALL and positives == 0.0 and not zd_given:
        res.notice(FN_NOTICE_UNDEFINED_METRIC, "Recall is ill-defined and being set to 0.0 due to no true samples. "
                   + "Use `zero_division` parameter to control this behavior.")
    if code == MAT_BALANCED_ACCURACY and (positives == 0.0 or negatives == 0.0):
        res.notice(FN_NOTICE_USER, "y_pred contains classes not in y_true")
    return res.mint()


# ---- calibration_curve


def _numpy_labels_text(c: FnClasses) -> String:
    """str(np.unique(y_true)) as numpy prints it: "[0 1 2]" or "['a' 'b' 'c']" (a refusal's words only)."""
    var text = String("[")
    for i in range(c.count()):  # small-loop(the labels, refusal text only)
        text += (" " if i > 0 else "") + c.item_text(i, True)
    return text + "]"


def fn_calibration_curve(a: FnWords, q: FnWords) raises -> Int:
    """calibration_curve (module note); the RESULT handle."""
    var caller = String("calibration_curve")
    var n = q[unsafe_offset=FI_N]
    var nb = q[unsafe_offset=FI_K]
    var quantile = q[unsafe_offset=FI_CHOICE] == 1
    if not a[unsafe_offset=FA_PRED] or nb < 1:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    # `column_or_1d` of both (a column vector is one-dimensional), then the labels
    var true_cols = fn_label_cols(q[unsafe_offset=FI_TRUE_COLS], q[unsafe_offset=FI_TRUE_DTYPE])
    if true_cols > 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(n) + ", "
                    + String(true_cols) + ") instead.")
    if q[unsafe_offset=FI_COLS] > 1:
        raise Error("ValueError: y should be a 1d array, got an array of shape (" + String(n) + ", " + String(q[unsafe_offset=FI_COLS])
            + ") instead.")
    var lab = fn_lab_of(a, q, FA_TRUE, n, "y_true")
    # `_check_pos_label_consistency` (roc_curve's words), then the probabilities' range, then at most two labels
    var pos = _curve_pos(lab.classes, q, a)
    if n <= 0:
        # `y_prob.min()` of no sample (audit w550-a6a: numpy's words; was a program over no row)
        raise Error("ValueError: zero-size array to reduction operation minimum which has no identity")
    var route = fn_route(a, q)
    var inside: Bool
    if a[unsafe_offset=FA_PRED] < 0:  # lent on the device (lane w911): the same rule, its test a stage there
        inside = fn_unit_range(route, a[unsafe_offset=FA_PRED], n)
    else:
        var probs = _F32P(unsafe_from_address=a[unsafe_offset=FA_PRED])
        inside = (host_all_finite_f32(probs, n) and family_min_f32(probs, n) >= Float32(0.0)
                  and family_max_f32(probs, n) <= Float32(1.0))
    if not inside:
        raise Error("ValueError: y_prob has values outside [0, 1].")
    if lab.classes.count() > 2:
        raise Error("ValueError: Only binary classification is supported. Provided labels "
                    + _numpy_labels_text(lab.classes) + ".")
    var keeping = fn_kept_open(route)
    var kept = MetricKeptInputs()
    var mapped = List[Int32]()
    var flags_at = fn_code_input(route, keeping, a[unsafe_offset=FA_TRUE], q[unsafe_offset=FI_TRUE_DTYPE], lab,
                                 fn_flag_table(lab.classes, pos), kept, mapped)
    fn_kept_buffer(route, keeping, a[unsafe_offset=FA_PRED], n, kept)
    var plan = MetricProgramPlan()
    var Y = plan.input(n)
    var POS = plan.input(n)
    # the edges: numpy's linspace(0, 1, n_bins + 1) (j * (1 / n_bins) + 0.0, the last 1.0), or np.percentile of y_prob
    # at those quantiles times 100 (percentile divides by 100 again: q_j = (lin_j * 100) / 100), numpy's 'linear'
    # method. BIN MEMBERSHIP IS EXACT (audit w550-a6a, the rule stated): scikit-learn's np.searchsorted(bins[1:-1],
    # y_prob) compares each probability with the edges in the edges' dtype; here each float32 probability is widened
    # exactly to binary64 and compared with (uniform) these binary64 edges, each one correctly rounded product with the
    # product pinned (identical_mul64) and one correctly rounded division, as numpy's float64 linspace computes them, or
    # (quantile) the float32 percentiles widened exactly, as numpy's float32 percentile and float32 searchsorted compare
    # them (x_metrics/thresholds.mojo cal_bin_unit, soft binary64 on every column): a probability on or next to an edge
    # lands in scikit-learn's bin on every column.
    var step = Float64(1.0) / Float64(nb)
    var lin = List[Float64](capacity=nb + 1)
    for j in range(nb + 1):  # driver-loop: over the bin edges (n_bins + 1: a parameter)
        lin.append(Float64(1.0) if j == nb else identical_mul64(Float64(j), step) + Float64(0.0))
    var E: Int
    if quantile:
        var order = plan.scratch(n)
        plan.stage_op("col_sort", 1, [Y, n, 1, order])
        var ascending = plan.scratch(n)
        plan.stage(OP_CAL_GATHER, n, [Y, order, n, ascending])
        var qwords = List[Int32](capacity=2 * (nb + 1))
        for j in range(nb + 1):  # driver-loop: over the bin edges (n_bins + 1: a parameter)
            var qj = identical_mul64(lin[j], Float64(100.0)) / Float64(100.0)
            var bits = bitcast[DType.uint64](qj)
            qwords.append(bitcast[DType.int32](UInt32(bits >> 32)))
            qwords.append(bitcast[DType.int32](UInt32(bits & 0xFFFFFFFF)))
        var QW = plan.input_words(qwords^)
        E = plan.scratch(2 * (nb + 1))
        plan.stage(OP_CAL_EDGES, nb + 1, [ascending, n, QW, nb, E])
    else:
        E = plan.input_f64s(lin)
    var K = plan.scratch(n)
    plan.stage(OP_CAL_BIN, n, [Y, POS, n, E, nb, K])
    # THE grouped reduction (x_metrics/group.mojo): 2 n_bins groups (bin, positive), the scores' sums per group
    var grouped = plan.group(K, n, 2 * nb, Y, 1, MX_NONE, 1)
    var LEN = plan.want(plan.alloc(1), 1, -1, 1)
    var OUT = plan.alloc(4 * nb)
    _ = plan.want(OUT, 2 * nb, LEN, 2)
    _ = plan.want(OUT + 2 * nb, 2 * nb, LEN, 2)
    plan.stage(OP_CAL_OUT, 1, [grouped[0], grouped[1], nb, OUT, LEN])
    var addresses: Array[Int, 2] = [a[unsafe_offset=FA_PRED], flags_at]
    var sizes: Array[Int, 2] = [n, n]
    var arena = metric_slots_run_words(route.with_kept(kept), plan, Int(addresses.unsafe_ptr()),
                                       Int(sizes.unsafe_ptr()), 2, List[Int]())
    _ = addresses
    _ = sizes
    _ = len(mapped)
    _ = len(kept.slots)
    _ = len(lab.codes)
    var m = arena.i32(LEN)
    if m < 0 or m > nb:
        raise Error("RuntimeError: x_metrics: calibration_curve's bin count exceeds n_bins")
    var res = FnOut()
    _copy_f64(arena, OUT, res.vector("prob_true", MEMBER_F64, m), m)
    _copy_f64(arena, OUT + 2 * nb, res.vector("prob_pred", MEMBER_F64, m), m)
    _ = arena
    return res.mint()


# ---- consensus_score


struct _Indicators(Movable):
    """One indicator array of a or b as the program's float32 rows: the caller's float32 words (the call cast any
    other dtype once) or a bool array's bytes written as 0.0 / 1.0 across the host's workers (`held`)."""
    var address: Int
    var rows: Int
    var cols: Int
    var held: List[Float32]

    def __init__(out self, address: Int, rows: Int, cols: Int, var held: List[Float32]):
        self.address = address
        self.rows = rows
        self.cols = cols
        self.held = held^


def _indicators(table: Int, i: Int, which: String, mut lent: MetricLent) raises -> _Indicators:
    """Item i of the ARRAY LIST `which` (a or b): a 2-D array, float32 or bool (module note)."""
    var t = _I64P(unsafe_from_address=table)
    var at = 1 + _LIST_WORDS * i
    var address = Int(t[unsafe_offset=at])
    var dtype = Int(t[unsafe_offset=at + 2])
    var block = Int(t[unsafe_offset=at + 3])
    var rank = 0
    var rows = 0
    var cols = 0
    if block != 0:
        var s = _I64P(unsafe_from_address=block)
        rank = Int(s[unsafe_offset=0])
        if rank >= 1:
            rows = Int(s[unsafe_offset=1])
        if rank >= 2:
            cols = Int(s[unsafe_offset=2])
    if rank != 2:
        raise Error("ValueError: consensus_score: " + which + " holds two 2-D indicator arrays (rows, columns), each "
                    + "(n_biclusters, n); got an array of rank " + String(rank))
    var count = rows * cols
    if on_device(dtype):  # float32 lent on the device (lane w911): the hand-off word of its slot, entered in `lent.kept`
        return _Indicators(lent.side(address, dtype, count), rows, cols, List[Float32]())
    if dtype == _DTYPE_F32:
        return _Indicators(address, rows, cols, List[Float32]())
    if dtype != _DTYPE_BOOL:
        raise Error("RuntimeError: metrics function entry: an indicator array of dtype code " + String(dtype))
    var held = List[Float32](length=max(count, 1), fill=Float32(0.0))
    if count > 0:
        var dst_at = Int(held.unsafe_ptr())
        var tasks = host_predict_task_count_work(count, count)
        var chunk = host_predict_chunk(count, max(tasks, 1))

        def widen(task: Int) {imm address, imm count, imm chunk, imm dst_at}:
            var lo = task * chunk
            var hi = min(lo + chunk, count)
            var d = _F32P(unsafe_from_address=dst_at)
            var s = _U8P(unsafe_from_address=address)
            for e in range(lo, hi):
                d[unsafe_offset=e] = Float32(1.0) if s[unsafe_offset=e] != 0 else Float32(0.0)

        host_parallelize(widen, max(tasks, 1))
    var at_held = Int(held.unsafe_ptr())
    return _Indicators(at_held, rows, cols, held^)


def _pair(table: Int, which: String, mut rows: _Indicators, mut cols: _Indicators, mut lent: MetricLent) raises:
    """`_check_rows_and_columns` of one tuple: exactly two arrays, of one length (`check_consistent_length`)."""
    # an empty tuple lends no table (core/function_call.mojo: address 0 for an ARRAY LIST of no item)
    var items = Int(_I64P(unsafe_from_address=table)[unsafe_offset=0]) if table != 0 else 0
    if items > 2:
        raise Error("ValueError: too many values to unpack (expected 2)")
    if items < 2:
        raise Error("ValueError: not enough values to unpack (expected 2, got " + String(items) + ")")
    rows = _indicators(table, 0, which, lent)
    cols = _indicators(table, 1, which, lent)
    if rows.rows != cols.rows:
        raise Error("ValueError: Found input variables with inconsistent numbers of samples: [" + String(rows.rows)
                    + ", " + String(cols.rows) + "]")


def fn_consensus_score(a: FnWords, q: FnWords) raises -> Int:
    """consensus_score (module note); the RESULT handle."""
    if q[unsafe_offset=FI_CHOICE] != 0:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    var a_rows = _Indicators(0, 0, 0, List[Float32]())
    var a_cols = _Indicators(0, 0, 0, List[Float32]())
    var b_rows = _Indicators(0, 0, 0, List[Float32]())
    var b_cols = _Indicators(0, 0, 0, List[Float32]())
    var lent = MetricLent()
    _pair(a[unsafe_offset=FA_TRUE], "a", a_rows, a_cols, lent)
    _pair(a[unsafe_offset=FA_PRED], "b", b_rows, b_cols, lent)
    var ka = a_rows.rows
    var kb = b_rows.rows
    var nr = a_rows.cols
    var nc = a_cols.cols
    # `_jaccard`'s products of a's and b's rows (numpy broadcasting refuses two lengths)
    if ka > 0 and kb > 0 and b_rows.cols != nr:
        raise Error("ValueError: operands could not be broadcast together with shapes (" + String(nr) + ",) ("
                    + String(b_rows.cols) + ",) ")
    if ka > 0 and kb > 0 and b_cols.cols != nc:
        raise Error("ValueError: operands could not be broadcast together with shapes (" + String(nc) + ",) ("
                    + String(b_cols.cols) + ",) ")
    var res = FnOut()
    var larger = max(ka, kb)
    if ka == 0:
        # scikit-learn's similarity matrix of no row is np.array([]), one-dimensional, which SciPy's assignment refuses
        # (audit w550-a6a: was a score of 0 or NaN)
        raise Error("ValueError: expected a matrix (2-D array), got a 1 array")
    if kb == 0:
        # an (n_a, 0) matrix: no pair to match, the sum of nothing (0.0) over the larger set
        res.f64("score", Float64(0.0) / Float64(larger))
        return res.mint()
    if nr == 0 or nc == 0:
        # every bicluster is empty: 0 / 0 in each similarity, which the assignment refuses
        raise Error("ValueError: matrix contains invalid numeric entries")
    var route = fn_route(a, q)
    var plan = MetricProgramPlan()
    var AR = plan.input(ka * nr)
    var AC = plan.input(ka * nc)
    var BR = plan.input(kb * nr)
    var BC = plan.input(kb * nc)
    var SZ = plan.scratch(2 * (ka + kb))
    var J = plan.want(plan.alloc(2 * ka * kb), 2 * ka * kb, -1, 1)
    plan.stage(OP_BIC_SIZE, ka + kb, [AR, AC, BR, BC, ka, kb, nr, nc, SZ])
    plan.stage(OP_BIC_PAIR, ka * kb, [AR, AC, BR, BC, ka, kb, nr, nc, SZ, J])
    var addresses: List[Int] = [a_rows.address, a_cols.address, b_rows.address, b_cols.address]
    var sizes: List[Int] = [ka * nr, ka * nc, kb * nr, kb * nc]
    var arena = metric_slots_run_words(route.with_kept(lent.kept), plan, Int(addresses.unsafe_ptr()),
                                       Int(sizes.unsafe_ptr()), 4, List[Int]())
    _ = lent^  # its slots and kept words were the run's
    _ = len(addresses)
    _ = len(sizes)
    _ = len(a_rows.held)  # a bool array's float32 rows, read by the run above
    _ = len(a_cols.held)
    _ = len(b_rows.held)
    _ = len(b_cols.held)
    # SciPy's linear_sum_assignment(1 - matrix), then the matched similarities' numpy sum over the larger set
    var matrix = List[Float64](capacity=ka * kb)
    var cost = List[Float64](capacity=ka * kb)
    for t in range(ka * kb):  # driver-loop: over the bicluster pairs (model structure)
        var v = arena.f64(J + 2 * t)
        matrix.append(v)
        cost.append(Float64(1.0) - v)
    _ = arena
    var rows = List[Int]()
    var cols = List[Int]()
    var ctx = List[DeviceContext]()
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        ctx.append(metrics_store_ctx())
    lsa_min(ctx^, Int(cost.unsafe_ptr()), ka, kb, False, rows, cols)
    _ = len(cost)  # read through its address above
    var matched = List[Float64](capacity=len(rows))
    for k in range(len(rows)):  # driver-loop: over the assigned pairs (biclusters)
        matched.append(matrix[rows[k] * kb + cols[k]])
    res.f64("score", _numpy_pairwise_sum(matched, 0, len(matched)) / Float64(larger))
    return res.mint()


def _numpy_pairwise_sum(values: List[Float64], start: Int, n: Int) -> Float64:
    """numpy's float64 `add.reduce` of a contiguous vector, the sum scikit-learn takes of the matched similarities
    (numpy/_core/src/umath/loops_utils.h.src `pairwise_sum`: fewer than 8 values in order, up to 128 with eight
    accumulators, more halved at a multiple of 8; numpy adds it to the identity 0.0, which changes only a -0.0 sum
    and the matched Jaccard coefficients are never -0.0). Moved here from the assignment's module by audit w550-a6a:
    only consensus_score sums this way."""
    if n < 8:
        var res = Float64(-0.0)
        for i in range(n):  # driver-loop: over at most seven values
            res += values[start + i]
        return res
    if n <= 128:
        var r0 = values[start]
        var r1 = values[start + 1]
        var r2 = values[start + 2]
        var r3 = values[start + 3]
        var r4 = values[start + 4]
        var r5 = values[start + 5]
        var r6 = values[start + 6]
        var r7 = values[start + 7]
        var i = 8
        while i < n - (n % 8):  # driver-loop: over blocks of eight values (bicluster pairs)
            r0 += values[start + i]
            r1 += values[start + i + 1]
            r2 += values[start + i + 2]
            r3 += values[start + i + 3]
            r4 += values[start + i + 4]
            r5 += values[start + i + 5]
            r6 += values[start + i + 6]
            r7 += values[start + i + 7]
            i += 8
        var res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7))
        while i < n:  # driver-loop: over the last values (fewer than eight)
            res += values[start + i]
            i += 1
        return res
    var n2 = n // 2
    n2 -= n2 % 8
    return _numpy_pairwise_sum(values, start, n2) + _numpy_pairwise_sum(values, start + n2, n - n2)
