# SPDX-License-Identifier: Apache-2.0
"""THE METRICS' TYPED FUNCTION ENTRY (lane P3-F1 FN-METRICS, 2026-12-06; docs/plans/C_LIBRARY_PASS3_SPEC.md 4.4
"a RUN the door sequences": the work a Python metrics door does between its UNPACK and the family's program, moved
into core, Python-free). The generic C function call (core/function_call.mojo) reaches it through the route row of
core/function_rows_f1.mojo; the Python doors keep their own sequence until the Python pass, which switches them to
this entry (one body: the programs, the encoder and the refusal words below are the doors', called, never copied).

  METRICS_FN_LOG_LOSS (0)  log_loss: bindings/mcls_classify_door.mojo `_log_loss` (no sample_weight) and
                           `_log_loss_options` (with it), in their words and order: the numeric labels encoded by
                           THE core encoder (core/member_labels.mojo `member_labels_encode`, the Python door's numeric
                           path), `labels=` selected, the codes mapped over the host's workers, the door's program
                           (core/mcls_classify_run.mojo `mc_log_loss_stages`) run on the column's x_metrics program
                           entry (`metric_inputs_run`), its proba refusals.
  METRICS_FN_ROC_CURVE (1) roc_curve / det_curve: bindings/metrics_exp_curve_door.mojo `_curve_out`, `_roc_curve`,
  METRICS_FN_DET_CURVE (2) `_det_curve`: the labels encoded, the multiclass and pos_label rules
                           (bindings/metrics_exp_common_unpack.mojo `mx_pos_label`), the positive flags mapped over the
                           host's workers, the weights' refusals (core/metrics_reg_run.mojo `reg_check_weights`, the
                           door's `_reg_weights` body), the door's program (core/metrics_exp_curve_run.mojo
                           `curve_sized_run`). roc_curve's two UndefinedMetricWarnings are the result word's bits
                           (METRICS_FN_WARN_*); det_curve's refusals are raised after the run, as the door raises them.
  3 .. METRICS_FN_OPERATION_COUNT - 1
                           the 43 label metrics (lane P3-F1B FN-METRICS-REST): the classification metrics
                           (core/metrics_fn_cls.mojo: 3-7, 23-33), the clustering metrics (core/metrics_fn_cluster.mojo:
                           10-22, 40-45) and the score / probability metrics (core/metrics_fn_scores.mojo: 8, 9,
                           34-39), each its door's sequence over THE core label step (core/metrics_fn_labels.mojo:
                           integer and TEXT labels, the class union, labels= / pos_label= / average= / zero_division=).
                           Their request words are core/metrics_fn_request.mojo's (one name per slot); the result word
                           carries each op's warning bits (its schema row names their words).

Labels (ops 0-2): numeric labels (int32 / int64; a float label is refused in the doors' words, as `mx_list_labels`
refuses it). The classes are the encoder's (sorted by value), as the Python door's. Ops 3-45 take TEXT labels too.

THE REQUEST (all words borrowed until return; the generic call keeps the buffers; lane P3-F1B widened it to
core/metrics_fn_request.mojo's 24 / 24 / 4 words; ops 0-2 read the words below, unchanged):
  addresses (METRICS_FN_ADDRESSES):
    0 y_true: n labels of the dtype in ints 1 (MEMBER_I32 / MEMBER_I64; a float dtype is refused)
    1 the scores (curves: n float32) or the probabilities (log_loss: n x c float32, row-major)
    2 sample weights, n float32 (0: none)
    3 out 0: log_loss the loss (one binary64); curves fpr (n + 1 binary64)
    4 out 1: curves tpr (roc) / fnr (det) (n + 1 binary64)
    5 out 2: curves thresholds (n + 1 binary64)
    6 the curve's length out (one Int64 word)
    7 the x_metrics program entry: the address of a `NativeDescriptorCall` (the route row's companion)
    8 log_loss `labels`: binary64 values (0: None), their count in ints 7
    9 the curve's negative and positive totals out (two binary64)
  ints (METRICS_FN_INTS):
    0 n, 1 y_true's MEMBER dtype code, 2 pos_label (METRICS_FN_NONE: None), 3 the form (curves:
    drop_intermediate; log_loss: normalize), 4 flags (the column's METRICS_FN_FLAG_* range switches), 5 the
    columns of the scores / probabilities (1 for a vector), 6 7 8 9: out 0's capacity, the labels' count, out 1's
    and out 2's capacities
  floats (METRICS_FN_FLOATS): 0 1 reserved (0)
THE RESULT: roc_curve: METRICS_FN_WARN_NO_NEGATIVE | METRICS_FN_WARN_NO_POSITIVE (the door's two "... should be
meaningless" UndefinedMetricWarnings; an adapter raises them with those words); 0 otherwise.

CARE: once per call: the encoder's pass (the Python door's), one code table (classes long), one parallel pass over
the rows mapping codes (never a serial row loop), the door's program. Nothing per element beyond the door's work.
State: none (the entry keeps nothing between calls; two libraries in one process hold no shared copy of anything).
"""
from std.memory import bitcast
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.member_abi import MemberMatrix, MEMBER_F32, MEMBER_F64, MEMBER_I32, MEMBER_I64
from core.member_labels import MemberLabels, member_labels_encode
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.metrics_program_plan import MetricProgramPlan
from core.mcls_classify_run import mc_log_loss_stages, mc_proba_code
from core.metrics_exp_curve_run import curve_sized_run, CV_ROC, CV_DET, CV_RESULT_ZERO_CLASS
from core.metrics_reg_run import reg_check_weights
from core.metrics_fn_request import (
    METRICS_FN_ADDRESSES, METRICS_FN_INTS, METRICS_FN_FLOATS, METRICS_FN_FLAG_RANGES, METRICS_FN_FLAG_OUTPUT_RANGES,
    METRICS_FN_FLAG_STORE, FnWords, FnFloats, FN_ACCURACY, FN_CONFUSION, FN_PRECISION, FN_RECALL, FN_F1, FN_ROC_AUC,
    FN_PR_CURVE, FN_V_MEASURE, FN_BALANCED_ACCURACY, FN_ZERO_ONE, FN_AVERAGE_PRECISION, FN_HINGE, FN_AMI,
    FN_PAIR_CONFUSION,
)
from core.metrics_fn_cls import metrics_fn_cls
from core.metrics_fn_cluster import metrics_fn_cluster
from core.metrics_fn_scores import metrics_fn_scores

comptime METRICS_FN_ABI = "mojolearn.metrics.functions.v1"
comptime METRICS_FN_LOG_LOSS = 0
comptime METRICS_FN_ROC_CURVE = 1
comptime METRICS_FN_DET_CURVE = 2
comptime METRICS_FN_OPERATION_COUNT = 46
#: pos_label None (the schema's union packs None as this Int64; no label of a real target is it)
comptime METRICS_FN_NONE = -9223372036854775808
#: roc_curve's result bits (the door's UndefinedMetricWarnings)
comptime METRICS_FN_WARN_NO_NEGATIVE = 1
comptime METRICS_FN_WARN_NO_POSITIVE = 2
#: roc_curve's answer is Python's None (a zero-weight class): its outputs are empty (lane P3-F1B, F1 DOUBT 6)
comptime METRICS_FN_ROC_NONE = 4
#: The int32 indexing bound of the log-loss program (bindings/mcls_classify_door.mojo `MC_INT32_MAX`).
comptime _INT32_MAX = 2147483647

#: The operation list a later tool reads (code, public name, the float words' parameter).
comptime METRICS_FN_OPERATIONS = "0 log_loss -;1 roc_curve -;2 det_curve -;3 accuracy_score -;4 confusion_matrix -;5 precision_score -;6 recall_score -;7 f1_score -;8 roc_auc_score -;9 precision_recall_curve -;10 adjusted_rand_score -;11 completeness_score -;12 entropy -;13 fowlkes_mallows_score -;14 homogeneity_completeness_v_measure -;15 homogeneity_score -;16 kl_divergence -;17 mutual_info_score -;18 rand_score -;19 silhouette_samples -;20 silhouette_score -;21 trustworthiness -;22 v_measure_score -;23 balanced_accuracy_score -;24 class_likelihood_ratios -;25 classification_report -;26 cohen_kappa_score -;27 fbeta_score -;28 hamming_loss -;29 jaccard_score -;30 matthews_corrcoef -;31 multilabel_confusion_matrix -;32 precision_recall_fscore_support -;33 zero_one_loss -;34 average_precision_score -;35 top_k_accuracy_score -;36 brier_score_loss -;37 d2_brier_score -;38 d2_log_loss_score -;39 hinge_loss -;40 adjusted_mutual_info_score -;41 calinski_harabasz_score -;42 contingency_matrix -;43 davies_bouldin_score -;44 normalized_mutual_info_score -;45 pair_confusion_matrix -"

comptime _FLOAT_LABELS = " must contain only strings or only integers; floating labels, missing labels and mixed types are unsupported"
comptime _NO_POS = " and pos_label is not specified: either make y_true take value in {0, 1} or {-1, 1} or pass pos_label explicitly."


# ---- the labels (the doors' `mx_targets` / `mc_labels` on the numeric path)


def _encode(address: Int, dtype: Int, n: Int, name: String, mut codes: List[Int32]) raises -> MemberLabels:
    """The classes (sorted by value) and one int32 code per row of `n` labels at `address`, in the doors' words: a
    float label dtype is refused as `mx_list_labels` refuses floats, no label as an empty list."""
    if dtype == MEMBER_F32 or dtype == MEMBER_F64:
        raise Error("TypeError: " + name + _FLOAT_LABELS)
    if dtype != MEMBER_I32 and dtype != MEMBER_I64:
        raise Error("TypeError: " + name + " of dtype code " + String(dtype) + " is not accepted (int32 and int64 "
            + "labels are)")
    if n < 1:
        raise Error(name + " must contain at least one label")
    return member_labels_encode(MemberMatrix(address, n, 1, dtype), name, codes)


@always_inline
def _class(labels: MemberLabels, c: Int) -> Int64:
    return bitcast[DType.int64](labels.words[c])


def _classes_text(labels: MemberLabels) -> String:
    """The classes as Python prints the list (`str(classes)`: "[0, 2]"). Refusals only."""
    var text = String("[")
    for c in range(labels.count()):  # small-loop(the classes, refusal only)
        text += (", " if c > 0 else "") + String(_class(labels, c))
    return text + "]"


def _binary_set(labels: MemberLabels) -> Bool:
    """`classes in ([0], [1], [-1], [0, 1], [-1, 1])` (`mx_pos_label_ok`: integer labels)."""
    var k = labels.count()
    if k == 1:
        var v = _class(labels, 0)
        return v == 0 or v == 1 or v == -1
    if k == 2:
        return (_class(labels, 0) == 0 or _class(labels, 0) == -1) and _class(labels, 1) == 1
    return False


def _map_rows(mut codes: List[Int32], table: List[Int32]):
    """codes[r] = table[codes[r]] for every row, split over the host's workers (Care: never a serial row loop).
    Once per call."""
    var n = len(codes)
    var at = Int(codes.unsafe_ptr())
    var tab = Int(table.unsafe_ptr())
    var tasks = host_predict_task_count_work(n, n * 4)
    var chunk = host_predict_chunk(n, tasks)

    def _rows(t: Int) {imm at, imm tab, imm n, imm chunk}:
        var cs = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=at)
        var ts = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=tab)
        var lo = t * chunk
        var hi = min(lo + chunk, n)
        for r in range(lo, hi):  # native input marshaling: this task's codes
            cs[r] = ts[Int(cs[r])]

    if tasks <= 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    _ = len(codes)  # rewritten through `at` above
    _ = len(table)  # read through `tab` above


def _flag_table(labels: MemberLabels, pos: Int64) -> List[Int32]:
    """1 for the class equal to `pos`, else 0 (`mx_map_eq` / `mc_map_equal`): one word per class."""
    var table = List[Int32](capacity=max(labels.count(), 1))
    for c in range(labels.count()):  # small-loop(the classes, once per call)
        table.append(Int32(1) if _class(labels, c) == pos else Int32(0))
    return table^


def _route(a: MutPointer[Int, MutUntrackedOrigin], flags: Int) -> MetricRoute:
    var call = MutPointer[NativeDescriptorCall, MutUntrackedOrigin](unsafe_from_address=a[7])[0]
    return MetricRoute(call, (flags & METRICS_FN_FLAG_RANGES) != 0, (flags & METRICS_FN_FLAG_OUTPUT_RANGES) != 0,
                       (flags & METRICS_FN_FLAG_STORE) != 0)


# ---- log_loss


def _selected_labels(at: Int, count: Int) raises -> List[Int64]:
    """`mc_selected(labels, kind, observed)` of the lent `labels` (binary64 values): integer labels only (a float
    refused as `mc_label_list` refuses it), at least one, unique, in the given order."""
    var src = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=at)
    if count < 1:
        raise Error("labels must contain at least one label")
    var out = List[Int64](capacity=count)
    for i in range(count):  # small-loop(the caller's labels list, once per call)
        var v = src[i]
        # NaN, outside int64, then a fraction (the range test first: Int64() of a value outside it is not read)
        if not (v == v) or v >= 9.2233720368547758e18 or v < -9.2233720368547758e18 or v != Float64(Int64(v)):
            raise Error("TypeError: labels" + _FLOAT_LABELS)
        out.append(Int64(v))
    for i in range(count):  # small-loop(the caller's labels: uniqueness, a short list)
        for j in range(i):  # small-loop(the labels before it)
            if out[i] == out[j]:
                raise Error("labels must be unique")
    return out^


def _rank_of(labels: MemberLabels, order: List[Int64]) -> List[Int32]:
    """For each class, its index in `order` (-1: not there): `mc_map_order`'s table. Classes x labels compares,
    once per call (both short)."""
    var table = List[Int32](capacity=max(labels.count(), 1))
    for c in range(labels.count()):  # small-loop(the classes)
        var at = -1
        for j in range(len(order)):  # small-loop(the selected labels)
            if order[j] == _class(labels, c):
                at = j
                break
        table.append(Int32(at))
    return table^


def _log_loss(a: MutPointer[Int, MutUntrackedOrigin], q: MutPointer[Int, MutUntrackedOrigin]) raises:
    var n = q[0]
    var cols = q[5]
    var normalize = q[3] != 0
    var weighted = a[2] != 0
    if q[6] < 1 or not a[1]:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    var codes = List[Int32]()
    var labels = _encode(a[0], q[1], n, "y_true", codes)
    var binary = cols <= 1
    var k: Int
    var table: List[Int32]
    if not weighted:
        # bindings/mcls_classify_door.mojo `_log_loss`
        var selected = List[Int64]()
        if a[8] != 0:
            selected = _selected_labels(a[8], q[7])
        else:
            for c in range(labels.count()):  # small-loop(the classes: labels=None selects them, sorted)
                selected.append(_class(labels, c))
        if len(selected) < 2:
            raise Error("log_loss requires at least two labels; pass labels for one observed class")
        table = _rank_of(labels, selected)
        for c in range(len(table)):  # small-loop(the classes)
            if table[c] < 0:
                raise Error("y_true contains a label missing from labels")
        k = len(selected)
        if binary:
            if k != 2:
                raise Error("one-column probabilities require exactly two labels")
        elif cols < 2 or cols != k:
            raise Error("probability columns must match the label count (at least two)")
        if n > _INT32_MAX or n * cols > _INT32_MAX or (binary and 2 * n > _INT32_MAX):
            raise Error("log_loss exceeds the native Int32 indexing bound")
    else:
        # bindings/mcls_classify_door.mojo `_log_loss_options`
        if binary:
            if labels.count() > 2:
                raise Error("The type of the target inferred from y_true is multiclass but should be binary "
                            + "according to the shape of y_prob.")
            # `_pos_label(None, ...)`, its ValueError answered by the last class
            var pos = _class(labels, labels.count() - 1)
            if _binary_set(labels):
                pos = 1
            table = _flag_table(labels, pos)
            k = 2
        else:
            var classes = List[Int64]()
            if a[8] != 0:
                var given = _selected_labels(a[8], q[7])
                var rank = _rank_of(labels, given)
                for c in range(len(rank)):  # small-loop(the classes)
                    if rank[c] < 0:
                        raise Error("y_true contains values not belonging to the passed labels")
                # sorted, as `mc_sorted(classes)` (a short list: insertion order)
                for j in range(len(given)):  # small-loop(the selected labels)
                    var v = given[j]
                    var at = len(classes)
                    classes.append(v)
                    while at > 0 and classes[at - 1] > v:  # small-loop(insertion: the selected labels)
                        classes[at] = classes[at - 1]
                        at -= 1
                    classes[at] = v
            else:
                for c in range(labels.count()):  # small-loop(the classes, sorted by the encoder)
                    classes.append(_class(labels, c))
            k = cols
            if len(classes) != k:
                raise Error("y_true and y_proba contain different number of classes: " + String(len(classes))
                            + " vs " + String(k))
            table = _rank_of(labels, classes)
        reg_check_weights(a[2], n, "log_loss")
    _map_rows(codes, table)
    var plan = MetricProgramPlan()
    var got = mc_log_loss_stages(plan, n, k, binary, weighted, normalize)
    var addresses: List[Int] = [a[1], Int(codes.unsafe_ptr())]
    var sizes: List[Int] = [n if binary else n * k, n]
    if weighted:
        addresses.append(a[2])
        sizes.append(n)
    var arena = metric_inputs_run(_route(a, q[4]), plan, addresses, sizes)
    _ = len(codes)  # copied into the program's arena above
    var code = mc_proba_code(arena, got[0])
    if weighted:
        if code == 1:
            raise Error("mojolearn log_loss: y_proba must be finite")
        if code == 2:
            raise Error("mojolearn log_loss: y_proba must lie in [0, 1]")
        if code == 3:
            raise Error("mojolearn log_loss: y_proba rows must sum to one within sqrt(float32 eps)")
    else:
        if code == 1:
            raise Error("log_loss probabilities must be finite")
        if code == 2:
            raise Error("log_loss probabilities must lie in [0,1]")
        if code == 3:
            raise Error("log_loss probabilities rows must sum to one within sqrt(float32 eps)")
    MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[3])[] = arena.f64(got[1])


# ---- roc_curve / det_curve


def _curve(det: Bool, a: MutPointer[Int, MutUntrackedOrigin], q: MutPointer[Int, MutUntrackedOrigin]) raises -> Int:
    """`_curve_out` then `_roc_curve` / `_det_curve` (module note). The result word."""
    var caller = String("det_curve") if det else String("roc_curve")
    var n = q[0]
    if not a[1] or not a[3] or not a[4] or not a[5] or not a[6] or not a[9]:
        raise Error("RuntimeError: metrics function entry: the request layout differs")
    var codes = List[Int32]()
    var labels = _encode(a[0], q[1], n, "y_true", codes)
    var pos_none = q[2] == METRICS_FN_NONE
    if labels.count() > 2 and pos_none:
        raise Error("multiclass format is not supported")
    var pos = Int64(1)
    if pos_none:
        if not _binary_set(labels):
            raise Error("y_true takes value in " + _classes_text(labels) + _NO_POS)
    else:
        pos = Int64(q[2])
    if q[5] > 1:
        raise Error("mojolearn " + caller + ": y_score must be 1-D, got shape (" + String(n) + ", " + String(q[5])
            + ")")
    if a[2] != 0:
        reg_check_weights(a[2], n, caller)
    if n <= 0:
        raise Error("mojolearn metrics: an empty curve has no thresholds")
    if q[6] < n + 1 or q[8] < n + 1 or q[9] < n + 1:
        raise Error("RuntimeError: metrics function entry: a curve buffer is shorter than n + 1")
    _map_rows(codes, _flag_table(labels, pos))
    var outs: Array[Int, 6] = [a[3], a[4], a[5], 0, 0, 0]
    var count = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=a[6])
    count[] = 0
    var word = curve_sized_run(_route(a, q[4]), CV_DET if det else CV_ROC, a[1], Int(codes.unsafe_ptr()), a[2], n,
                               1 if q[3] != 0 else 0, List[Int](), a[9], a[6], Int(outs.unsafe_ptr()))
    _ = outs  # the request's addresses, alive past the call
    _ = len(codes)  # read through its address above
    var totals = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=a[9])
    if word == CV_RESULT_ZERO_CLASS:
        count[] = 0  # no curve (the door answers None for roc_curve)
    if det:
        if labels.count() != 2:
            raise Error("Only one class is present in y_true. Detection error tradeoff curve is not "
                        + "defined in that case.")
        if word == CV_RESULT_ZERO_CLASS:
            raise Error("ZeroDivisionError: float division by zero")
        return 0
    var warn = 0
    if totals[0] <= 0:
        warn |= METRICS_FN_WARN_NO_NEGATIVE
    if totals[1] <= 0:
        warn |= METRICS_FN_WARN_NO_POSITIVE
    if word == CV_RESULT_ZERO_CLASS:
        # lane P3-F1B (F1 DOUBT 6): Python answers None here; the three outputs are empty and this bit says so
        warn |= METRICS_FN_ROC_NONE
    return warn


def metrics_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if (na != METRICS_FN_ADDRESSES or np != METRICS_FN_INTS or nf != METRICS_FN_FLOATS
                or not aa or not pp or not ff or not result):
            raise Error("RuntimeError: metrics function entry: the request layout differs")
        if operation < 0 or operation >= METRICS_FN_OPERATION_COUNT:
            raise Error("RuntimeError: unknown metrics function " + String(operation))
        var a = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=aa)
        var q = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=pp)
        if q[0] < 0 or not a[7]:
            raise Error("RuntimeError: metrics function entry: the request layout differs")
        var word = 0
        var f = FnFloats(unsafe_from_address=ff)
        if operation == METRICS_FN_LOG_LOSS:
            _log_loss(a, q)
        elif operation == METRICS_FN_ROC_CURVE or operation == METRICS_FN_DET_CURVE:
            word = _curve(operation == METRICS_FN_DET_CURVE, a, q)
        elif (operation <= FN_F1 or (operation >= FN_BALANCED_ACCURACY and operation <= FN_ZERO_ONE)):
            # 3 .. 7 and 23 .. 33 (the classification label metrics)
            word = metrics_fn_cls(operation, a, q, f)
        elif operation == FN_ROC_AUC or operation == FN_PR_CURVE or (
                operation >= FN_AVERAGE_PRECISION and operation <= FN_HINGE):
            word = metrics_fn_scores(operation, a, q, f)
        else:
            # 10 .. 22 and 40 .. 45 (the clustering metrics)
            word = metrics_fn_cluster(operation, a, q, f)
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[] = word
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
