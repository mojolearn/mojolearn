# SPDX-License-Identifier: Apache-2.0
# The curve metrics of python/mojolearn/_expansion_metrics.py, one native
# call each: roc_curve, det_curve, auc, average_precision_score and
# top_k_accuracy_score.
#
# This owner is the Python `_curve_out`, `_fold_curves` / `_fold_stages`,
# `_FoldCurve`, `_ovr` / `_OvrTail` and the top-k program: the same refusals,
# then the same x_metrics PROGRAMS (arena layout, stage records, parameter
# words, order), run by the shared program runner; the fold words are turned
# into the score with the same binary64 operations in the same order. The
# micro-average precision no longer runs the one-vs-rest curve program
# whose results it never read. Same kernels: the bits do not move.
#
# auc, average_precision_score and top_k_accuracy_score are UNPACK -> entry
# -> PACK (lane typed-core-L8, wave 4c): the entry core/metrics_curve_entry.mojo
# builds and runs their programs (bindings/metrics_exp_curve_run.mojo
# `curve_request_run`). roc_curve, det_curve and ranking_report still run
# their program here (their outputs' lengths are known only after the run).
from bindings.metrics_keys_unpack import metrics_keys
from bindings.py_balanced import py_item
from bindings.operation_names_mexp import (
    MEXP_OPN_FAMILY_MEXP_CURVE_AUC,
    MEXP_OPN_FAMILY_MEXP_CURVE_AVERAGE_PRECISION,
    MEXP_OPN_FAMILY_MEXP_CURVE_DET,
    MEXP_OPN_FAMILY_MEXP_CURVE_RANKING_REPORT,
    MEXP_OPN_FAMILY_MEXP_CURVE_ROC,
    MEXP_OPN_FAMILY_MEXP_CURVE_TOP_K,
)
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family_f64
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_contains, py_get, py_type, py_setitem
from bindings.family_common_unpack import (
    FAMILY_F32P,
    FAMILY_F64P,
    FAMILY_I32P,
    family_str,
)
from bindings.family_common_pack import (
    family_array,
)
from bindings.classical_arrays_door import classical_address, classical_is_array, classical_dtype_str
from bindings.classical_validate_unpack import classical_view
from bindings.metrics_exp_common_run import mx_nan, mx_isnan
from bindings.metrics_program_pack import metric_sized_store, metric_prefix_array
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.metrics_program_door import MetricDoorProg, metric_entry_open
from bindings.metrics_exp_curve_run import (
    top_k_threshold, top_k_reads_scores,
    CV_AUC, CV_AP_BINARY, CV_AP_MICRO, CV_AP_OVR, CV_TOP_K, CV_RESULT_NOT_MONOTONIC, CV_RESULT_ZERO_DIVISION,
    CV_ROC, CV_DET, CV_REPORT, CV_RESULT_ZERO_CLASS, CV_REPORT_ONE_CLASS, CV_REPORT_ZERO_DIVISION,
    CV_REPORT_NO_POSITIVE,
)
from core.metrics_curve_entry import (
    metrics_curve_entry_v1, METRICS_CURVE_OP_ADMITTED, METRICS_CURVE_ADDRESSES, METRICS_CURVE_INTS,
    METRICS_CURVE_FLOATS, METRICS_CURVE_FLAG_RANGES, METRICS_CURVE_FLAG_OUTPUT_RANGES, METRICS_CURVE_FLAG_STORE,
    METRICS_CURVE_FLAG_CODES_ADMITTED, METRICS_CURVE_FLAG_VALUES_ADMITTED,
)
from core.entry_table import EntryRef
from bindings.arena_prog_native_door import metric_entry_run
from bindings.arena_prog_run import MetricArenaOwner
from bindings.metrics_exp_common_unpack import (
    MxLab, MxMat, mx_b, mx_len, mx_truthy, mx_is_bool, mx_is_str, mx_is_integral, mx_float, mx_zero_division,
    mx_warn, mx_undefined, mx_sorted, mx_list, mx_missing, mx_encode, mx_selected, mx_codes, mx_map_eq, mx_targets,
    mx_pos_label, mx_scores, mx_weights, mx_eq, mx_list_labels,
)
from bindings.metric_resident_source_door import metric_exact_ndarray
from bindings.metric_resident_labels_door import (
    MetricResidentLabels, metric_resident_labels, metric_pin_codes,
)
from bindings.metrics_exp_resident_labels_door import mx_resident_targets, mx_resident_codes, mx_resident_flags

comptime _CO_ROC = 0
comptime _CO_PR = 1
comptime _CO_DET = 2
# TOMBSTONE: _CO_EMPTY, _CO_ZERO_CLASS, _RANK_CURVE_SCORE (and the unused _RANK_AVERAGE, _ROW_TOPK) deleted
# 2026-12-04 by lane typed-core-L8 wave 4d; now CV_CO_* / CV_RANK_CURVE_SCORE in bindings/metrics_exp_curve_run.mojo.
comptime _ROC_ONE_CLASS = "Only one class is present in y_true. ROC AUC score is not defined in that case."


# ---------------------------------------------------------------- roc_curve / det_curve


def _curve_out(args: PythonObject, caller: String, kind: Int,
               context: PythonObject) raises -> Tuple[PythonObject, Float64, Float64, PythonObject]:
    """`_curve_out`; args = (y_true, y_score, pos_label, sample_weight,
    drop_intermediate, mode): (the three arrays or None, F, T, classes).
    UNPACK -> the curve entry (CV_ROC / CV_DET, lane typed-core-L8 wave 4d)
    -> PACK: the entry writes the three rows into stores at the bound n + 1
    and returns the length; each store is cut in place and wrapped (one copy
    of the rows, as the old door's arena -> Array copy)."""
    var pos_label = args[2]
    var drop = args[4]
    var dev = metric_resident_labels(args[0], args[5], caller, context)  # lane vdf-xm-wire3
    var true = mx_resident_targets(dev, args[0], caller, context)
    if mx_len(true.classes) > 2 and pos_label is None:
        raise Error("multiclass format is not supported")
    var pos = mx_pos_label(pos_label, true.kind, true.classes, caller, context)
    var n = true.n
    var s = mx_scores(args[1], n, caller, 1, "y_score", context)
    var w = mx_weights(args[3], n, caller, context)
    var flags = mx_resident_flags(dev, true, pos, context)
    if n <= 0:
        raise Error("mojolearn metrics: an empty curve has no thresholds")
    var prog = MetricDoorProg()
    # the inputs of `curve_sized_run` (S, POS, W) pinned in that order; the entry builds the program
    prog.pin_arg(s.a, args, 1)
    # this call's flags: never kept resident (lane vdf-xm-wire2), or the device flags read in place (vdf-xm-wire3)
    metric_pin_codes(prog, flags, args[0])
    if w is not None:
        prog.pin_arg(w, args, 3)
    var bound = n + 1
    var rows = Python.tuple(metric_sized_store(bound), metric_sized_store(bound), metric_sized_store(bound))
    var outs: Array[Int, 6] = [
        native_buffer_address(rows[0]), native_buffer_address(rows[1]), native_buffer_address(rows[2]), 0, 0, 0,
    ]
    var totals: Array[Float64, 2] = [0.0, 0.0]
    var counts: Array[Int, 2] = [0, 0]
    var word = 0
    try:
        word = _curve_run(CV_ROC if kind == _CO_ROC else CV_DET, prog, True, n, 1, 1 if mx_truthy(drop) else 0, 0,
                          False, Float32(0.0), args[5], context, 0, 0, Int(counts.unsafe_ptr()),
                          Int(totals.unsafe_ptr()), Int(outs.unsafe_ptr()))
    except error:
        dev.close()
        raise error
    dev.close()  # the device flags outlive the run above
    _ = outs  # the request's addresses, alive past the call
    var F = totals[0]
    var T = totals[1]
    if word == CV_RESULT_ZERO_CLASS:
        return (PythonObject(None), F, T, true.classes)
    var m = counts[0]
    var empty = metric_sized_store(0)
    var arrays = Python.tuple(metric_prefix_array(rows[0], bound, m, empty, context),
                              metric_prefix_array(rows[1], bound, m, empty, context),
                              metric_prefix_array(rows[2], bound, m - 1 if kind == _CO_PR else m, empty, context))
    return (arrays, F, T, true.classes)


# TOMBSTONE: _curve_out's door-built program (bin_curve / curve_out on MetricDoorProg, metric_door_run,
# metric_arena_array copies) deleted 2026-12-04 by lane typed-core-L8 wave 4d; code recoverable at 3845062d17.
# Now bindings/metrics_exp_curve_run.mojo `curve_sized_run` on core/metrics_curve_entry.mojo (CV_ROC, CV_DET).


def _roc_curve(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_score, pos_label, sample_weight, drop_intermediate, mode)."""
    var r = _curve_out(args, "roc_curve", _CO_ROC, context)
    if r[1] <= 0:
        mx_undefined("No negative samples in y_true, false positive value should be meaningless", context)
    if r[2] <= 0:
        mx_undefined("No positive samples in y_true, true positive value should be meaningless", context)
    return r[0]


def _det_curve(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_score, pos_label, sample_weight, drop_intermediate, mode)."""
    var r = _curve_out(args, "det_curve", _CO_DET, context)
    if mx_len(r[3]) != 2:
        raise Error("Only one class is present in y_true. Detection error tradeoff curve is not "
                    + "defined in that case.")
    if r[0] is None:
        mx_zero_division("float division by zero")
    return r[0]


# ---------------------------------------------------------------- the entry call


def _curve_run(program: Int, prog: MetricDoorProg, first: Bool, n: Int, k: Int, form: Int, topk: Int,
               normalize: Bool, threshold: Float32, mode: PythonObject, context: PythonObject,
               host0: Int, host1: Int, per_class: Int, value: Int, curves: Int = 0) raises -> Int:
    """UNPACK of the route and the pinned inputs (`metric_entry_open`, the
    reads `metric_door_run` made), one entry call with the GIL released, the
    slots released. `first`: the first input is pinned (top-k's unread
    scores are not); auc's program words come from `host0` / `host1` (no
    pins). The binary64 score at `value`; the entry's result word.
    `curves`: the sized curves' six output addresses (CV_ROC / CV_DET /
    CV_REPORT; 0: none); `per_class` carries their counts."""
    var pin = metric_entry_open(prog, mode, context)
    var call = pin.route.route.program
    # the encoders' flags and codes and the admitted values (mx_scores / mx_weights): no second scan
    var words = METRICS_CURVE_FLAG_CODES_ADMITTED | METRICS_CURVE_FLAG_VALUES_ADMITTED
    if pin.route.route.ranges:
        words |= METRICS_CURVE_FLAG_RANGES
    if pin.route.route.output_ranges:
        words |= METRICS_CURVE_FLAG_OUTPUT_RANGES
    if pin.route.route.store:
        words |= METRICS_CURVE_FLAG_STORE
    var pins = len(prog.pins)
    var any_slot = len(pin.inputs.slots) > 0
    var i1 = 1 if first else 0
    var has_1 = pins > i1
    var has_w = pins > i1 + 1
    var a0 = host0
    var a1 = host1
    var s0 = -1
    var s1 = -1
    if first and pins > 0:
        a0 = pin.inputs.addresses[0]
        s0 = pin.inputs.slots[0] if any_slot else -1
    if has_1:
        a1 = pin.inputs.addresses[i1]
        s1 = pin.inputs.slots[i1] if any_slot else -1
    var o = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=curves)
    var a: Array[Int, METRICS_CURVE_ADDRESSES] = [
        a0, a1, pin.inputs.addresses[i1 + 1] if has_w else 0, value, per_class, Int(MutPointer(to=call)),
        o[0] if curves else 0, o[1] if curves else 0, o[2] if curves else 0,
        o[3] if curves else 0, o[4] if curves else 0, o[5] if curves else 0,
    ]
    var q: Array[Int, METRICS_CURVE_INTS] = [
        n, k, form, topk, 1 if normalize else 0, words, s0, s1,
        pin.inputs.slots[i1 + 1] if any_slot and has_w else -1,
    ]
    var f: Array[Float64, METRICS_CURVE_FLOATS] = [Float64(threshold)]
    var word = metric_entry_run(pin.inputs, EntryRef(metrics_curve_entry_v1, 0), program + METRICS_CURVE_OP_ADMITTED,
                                Int(a.unsafe_ptr()), METRICS_CURVE_ADDRESSES, Int(q.unsafe_ptr()), METRICS_CURVE_INTS,
                                Int(f.unsafe_ptr()), METRICS_CURVE_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = call
    _ = pin^
    return word


def _curve_score(program: Int, prog: MetricDoorProg, first: Bool, n: Int, k: Int, form: Int, topk: Int,
                 normalize: Bool, threshold: Float32, mode: PythonObject, mut dev: MetricResidentLabels,
                 context: PythonObject) raises -> PythonObject:
    """`_curve_run` over device flags or codes (freed after the run, as
    before, and on a refusal); the fold's zero division in its Python words."""
    var score: Array[Float64, 1] = [0.0]
    var word = 0
    try:
        word = _curve_run(program, prog, first, n, k, form, topk, normalize, threshold, mode, context, 0, 0, 0,
                          Int(score.unsafe_ptr()))
    except error:
        dev.close()
        raise error
    dev.close()  # the device flags / codes outlive the run above
    if word == CV_RESULT_ZERO_DIVISION:
        mx_zero_division("float division by zero")
    var value = score[0]
    _ = score
    return PythonObject(value)


# ---------------------------------------------------------------- auc


def _auc_values(v: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """`_auc_f64(v)`, else `Array.from_list(flatten_mo(v), "<f8")`: the
    values as a C-order float64 Array. A flat list goes through
    `array('d')` (each number converted as float() does); a nested list, an
    integer buffer or a 2-D buffer is read in C order and cast to float64."""
    var b = mx_b()
    var it = native_loaded_module("itertools")
    var values = v
    var seq = Python.tuple(b.list, b.tuple)
    var is_buffer = classical_is_array(values, context) or _is_ndarray(values, context)
    if not is_buffer and not Bool(py=py_call(b.isinstance, values, seq)) and Bool(py=py_call(b.hasattr, values, PythonObject("tolist"))):
        values = py_call(values.tolist)
    if Bool(py=py_call(b.isinstance, values, seq)):
        var nested = Bool(py=py_call(b.any, py_call(b.map, b.isinstance, values, py_call(it.repeat, seq))))
        if not nested:
            var nk = metrics_keys()
            var store = py_call(py_item(context, nk[].k_array_type), PythonObject("d"), values)
            var n = mx_len(store)
            var out = family_array(Python.tuple(PythonObject(n)), "<f8", context)
            if n > 0:
                unsafe_memcpy(dest=FAMILY_F64P(unsafe_from_address=Int(py=classical_address(out))),
                       src=FAMILY_F64P(unsafe_from_address=Int(py=py_call(store.buffer_info)[0])), count=n)
                _ = out  # keep the Python object alive through the native call above
            return out
    var view = classical_view(values, context, name)
    var flat = admit_family_f64(view, name, context)
    _ = view^
    return flat


def _is_ndarray(v: PythonObject, context: PythonObject) raises -> Bool:
    var nk = metrics_keys()
    var nd = py_get(context, nk[].k_ndarray)
    return nd is not None and Bool(py=py_call(mx_b().isinstance, v, nd))


def _auc(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (x, y)."""
    var xa = _auc_values(args[0], "x", context)
    var ya = _auc_values(args[1], "y", context)
    var n = Int(py=xa.size)
    if n != Int(py=ya.size):
        raise Error("x and y must have the same length")
    if n < 2:
        raise Error("At least 2 points are needed to compute area under curve, but x.shape = (" + String(n) + ",)")
    var prog = MetricDoorProg()
    var pinned = metric_exact_ndarray(xa) and metric_exact_ndarray(ya)
    if pinned:
        # The caller's own float64 buffers (`_auc_values` returns a C-order
        # float64 ndarray as is), pinned as their 2n float32-typed words: inside
        # `resident()` the runner keeps them by identity (put once, read in
        # place; lane gd-resident-functions); outside a scope the same words
        # are copied into the arena, as `put_words` copied them (no per-call
        # host word list any more). A cast or list input stays program words.
        prog.pin_arg(py_call(xa.view, PythonObject("<f4")), args, 0)
        prog.pin_arg(py_call(ya.view, PythonObject("<f4")), args, 1)
    # else the entry copies the admitted values into program words (was `_f64_word_list` here)
    var score: Array[Float64, 1] = [0.0]
    var word = _curve_run(CV_AUC, prog, True, n, 0, 1 if pinned else 0, 0, False, Float32(0.0), PythonObject(None),
                          context, Int(py=classical_address(xa)), Int(py=classical_address(ya)), 0,
                          Int(score.unsafe_ptr()))
    _ = ya  # keep the Python object alive through the native call above
    _ = xa  # keep the Python object alive through the native call above
    if word == CV_RESULT_NOT_MONOTONIC:
        var nk = metrics_keys()
        var store = py_call(py_item(context, nk[].k_array_type), PythonObject("d"), py_call(py_item(context, nk[].k_native_bytes_type), 8 * n))
        unsafe_memcpy(dest=FAMILY_F64P(unsafe_from_address=Int(py=py_call(store.buffer_info)[0])),
               src=FAMILY_F64P(unsafe_from_address=Int(py=classical_address(xa))), count=n)
        _ = xa  # keep the Python object alive through the native call above
        raise Error("x is neither increasing nor decreasing : " + family_str(py_call(store.tolist)) + ".")
    var value = score[0]
    _ = score
    return PythonObject(value)


# TOMBSTONE: `_f64_word_list`, `_fold_ap` and the `metric_door_run` / `metric_plan_run` sites of auc,
# average_precision_score and top_k_accuracy_score (6 sites) deleted 2026-12-04 by lane typed-core-L8 (wave 4c):
# the entry core/metrics_curve_entry.mojo builds and runs the same programs (bindings/metrics_exp_curve_run.mojo
# `curve_request_run`); code recoverable at 354426d66b.


# ---------------------------------------------------------------- average_precision_score


def _ap_binary(true: MxLab, mut dev: MetricResidentLabels, args: PythonObject,
               context: PythonObject) raises -> PythonObject:
    """The binary average precision: one curve and its fold."""
    var caller = String("average_precision_score")
    var pos_label = args[2]
    var present = true.classes
    if mx_len(present) == 2 and not py_contains(present, pos_label):
        raise Error("pos_label=" + family_str(pos_label) + " is not a valid label. It should be one of "
                    + family_str(present))
    var n = true.n
    var s = mx_scores(args[1], n, caller, 1, "y_score", context)
    var w = mx_weights(args[3], n, caller, context)
    var flags = mx_resident_flags(dev, true, pos_label, context)
    var prog = MetricDoorProg()
    # the inputs of `ap_binary_stages` (S, POS, W) pinned in that order; the entry builds the program
    prog.pin_arg(s.a, args, 1)
    metric_pin_codes(prog, flags, args[0])
    if w is not None:
        prog.pin_arg(w, args, 3)
    return _curve_score(CV_AP_BINARY, prog, True, n, 1, 0, 0, False, Float32(0.0), args[4], dev, context)


def _average_precision(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_score, pos_label, sample_weight, mode, average)."""
    var caller = String("average_precision_score")
    var average = args[5]
    var averages = Python.tuple(PythonObject(None), PythonObject("micro"), PythonObject("macro"),
                                PythonObject("weighted"), PythonObject("samples"))
    if not py_contains(averages, average):
        raise Error("average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
    var dev = metric_resident_labels(args[0], args[4], caller, context)  # lane vdf-xm-wire3
    var true = mx_resident_targets(dev, args[0], caller, context)
    if mx_len(true.classes) <= 2:
        return _ap_binary(true, dev, args, context)
    if not mx_eq(args[2], PythonObject(1)):
        raise Error("Parameter pos_label is fixed to 1 for multiclass y_true. Do not set pos_label "
                    + "or set pos_label to 1.")
    var avg = String("none") if average is None else String(py=average)
    if avg == "samples":
        raise Error("NotImplementedError: mojolearn average_precision_score: average='samples' applies to "
                    + "multilabel targets, which are NOT IMPLEMENTED (metrics/NOT_IMPLEMENTED.tsv)")
    # `_ovr`: the class columns, the codes, the weights
    var n = true.n
    var s = mx_scores(args[1], n, caller, 2, "y_score", context)
    var k = s.cols
    var classes = true.classes
    if mx_len(classes) != k:
        raise Error("Number of classes in y_true not equal to the number of columns in 'y_score'")
    var w = mx_weights(args[3], n, caller, context)
    var codes = mx_resident_codes(dev, true, classes, context)
    var prog = MetricDoorProg()
    if avg == "micro":
        # `_micro_inputs` + `_curves(s.reshape((n*k,)), ...)`: the row-major
        # one-hot flags and the repeated weights, formed by stages
        # (lane mf-score8: ONE BODY, bindings/metrics_exp_curve_run.mojo
        # `ap_micro_stages`, which the search scorers' RUN calls too; its
        # pins in its input order)
        prog.pin_arg(s.a, args, 1)
        metric_pin_codes(prog, codes, args[0])
        if w is not None:
            prog.pin_arg(w, args, 3)
        return _curve_score(CV_AP_MICRO, prog, True, n, k, 0, 0, False, Float32(0.0), args[4], dev, context)
    # one-vs-rest (`ap_ovr_stages`, its inputs S, C, W pinned in that order):
    # the entry runs the program, an edge run's fold rule and its second program
    prog.pin_arg(s.a, args, 1)
    metric_pin_codes(prog, codes, args[0])
    if w is not None:
        prog.pin_arg(w, args, 3)
    var form = 0 if average is None else (2 if avg == "weighted" else 1)
    if average is not None:
        return _curve_score(CV_AP_OVR, prog, True, n, k, form, 0, False, Float32(0.0), args[4], dev, context)
    # average None: the k scores written in place (was copied out of the arena after the run)
    var per_class = family_array(Python.tuple(PythonObject(k)), "<f8", context)
    var unused: Array[Float64, 1] = [0.0]  # the score word the layout names (not written for average None)
    var word = 0
    try:
        word = _curve_run(CV_AP_OVR, prog, True, n, k, 0, 0, False, Float32(0.0), args[4], context, 0, 0,
                          Int(py=classical_address(per_class)), Int(unused.unsafe_ptr()))
    except error:
        dev.close()
        raise error
    dev.close()  # the device codes outlive the run above
    _ = unused
    if word == CV_RESULT_ZERO_DIVISION:
        mx_zero_division("float division by zero")
    return per_class^


# ---------------------------------------------------------------- top_k_accuracy_score


def _top_k(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_score, k, normalize, sample_weight, labels, mode)."""
    var caller = String("top_k_accuracy_score")
    var k_obj = args[2]
    var labels = args[5]
    if mx_is_bool(k_obj) or not mx_is_integral(k_obj, context) or Bool(py=k_obj < PythonObject(1)):
        raise Error("k must be a positive integer")
    var k = Int(py=py_call(mx_b().int, k_obj))
    var dev = metric_resident_labels(args[0], args[6], caller, context)  # lane vdf-xm-wire3
    var true = mx_resident_targets(dev, args[0], caller, context)
    var present = true.classes
    var n = true.n
    var s = mx_scores(args[1], n, caller, -1, "y_score", context)
    var classes = present if labels is None else mx_selected(labels, true.kind, present, context)
    var binary = mx_len(present) <= 2 and not (labels is not None and mx_len(classes) > 2)
    if labels is not None:
        if not mx_eq(classes, mx_sorted(classes)):
            raise Error("Parameter 'labels' must be ordered.")
        if mx_missing(present, classes):
            raise Error("'y_true' contains labels not in parameter 'labels'.")
    var n_score = s.cols if s.ndim == 2 else 2
    if binary and s.ndim == 2 and s.cols != 1:
        raise Error("`y_true` is binary while y_score is 2d with " + String(s.cols) + " classes. If `y_true` "
                    + "does not contain all the labels, `labels` must be provided.")
    var nc = mx_len(classes)
    if nc != n_score:
        raise Error("Number of classes in 'y_true' (" + String(nc) + ") not equal to the number of "
                    + "classes in 'y_score' (" + String(n_score) + ").")
    if k >= nc:
        mx_undefined("'k' (" + family_str(k_obj) + ") greater than or equal to 'n_classes' (" + String(nc)
                     + ") will result in a perfect score and is therefore meaningless.", context)
    var w = mx_weights(args[4], n, caller, context)
    var codes = mx_resident_codes(dev, true, classes, context)
    var prog = MetricDoorProg()
    # the typed builder (bindings/metrics_exp_curve_run.mojo `top_k_stages`,
    # lane mf-score5): its inputs (the scores when read, the codes, the
    # weights) pinned in that order
    var threshold = Float32(0.0)
    if binary and k == 1:
        threshold = top_k_threshold(Int(py=classical_address(s.a)), n)
        _ = s.a  # keep the Python object alive through the native read above
    var reads = top_k_reads_scores(binary, k)
    if reads:
        prog.pin_arg(s.a, args, 1)
    # this call's codes: never kept resident (lane vdf-xm-wire2), or the device codes in place (vdf-xm-wire3)
    metric_pin_codes(prog, codes, args[0])
    if w is not None:
        prog.pin_arg(w, args, 4)
    # the inputs of `top_k_stages` in its order; the entry builds the program
    return _curve_score(CV_TOP_K, prog, reads, n, s.cols, 1 if binary else 0, k, mx_truthy(args[3]), threshold,
                        args[6], dev, context)


def _ranking_report(args: PythonObject, context: PythonObject) raises -> PythonObject:
    # Keep both incumbent curve producers and their existing stage order.
    # Candidate switches remain in the shared kernels, with no new defaults.
    var b = mx_b()
    if py_type(args[5]) is not b.str or String(args[5]) != "identical":
        raise Error("ranking_report requires numeric_mode='identical'")
    from bindings.host_inference_scalars_door import host_inference_scalar
    host_inference_scalar(args[4], context, True)
    var include_curves = Bool(py=args[4])
    var dev = metric_resident_labels(args[0], args[5], "ranking_report", context)  # lane vdf-xm-wire3
    var true = mx_resident_targets(dev, args[0], "ranking_report", context)
    if mx_len(true.classes) > 2:
        raise Error("ranking_report currently requires binary targets")
    var pos = mx_pos_label(args[2], true.kind, true.classes, "ranking_report", context)
    var n = true.n
    if n <= 0:
        raise Error("mojolearn metrics: an empty curve has no thresholds")
    var scores = mx_scores(args[1], n, "ranking_report", 1, "y_score", context)
    var weights = mx_weights(args[3], n, "ranking_report", context)
    var flags = mx_resident_flags(dev, true, pos, context)
    var prog = MetricDoorProg()
    # the inputs of `curve_sized_run` (S, POS, W) pinned in that order; the entry builds the program
    prog.pin_arg(scores.a, args, 1)
    # this call's flags: never kept resident (lane vdf-xm-wire2), or the device flags in place (vdf-xm-wire3)
    metric_pin_codes(prog, flags, args[0])
    if weights is not None:
        prog.pin_arg(weights, args, 3)
    var bound = n + 1
    # the six curve rows at the bound n + 1 (wave 4d sized outputs), made only with the curves
    var rows = PythonObject(None)
    var outs: Array[Int, 6] = [0, 0, 0, 0, 0, 0]
    if include_curves:
        rows = Python.tuple(metric_sized_store(bound), metric_sized_store(bound), metric_sized_store(bound),
                            metric_sized_store(bound), metric_sized_store(bound), metric_sized_store(bound))
        for channel in range(6):  # small-loop(6: the two curves' fixed rows)
            outs[channel] = native_buffer_address(rows[channel])
    var values: Array[Float64, 2] = [0.0, 0.0]
    var counts: Array[Int, 2] = [0, 0]
    var word = 0
    try:
        word = _curve_run(CV_REPORT, prog, True, n, 1, 1 if include_curves else 0, 0, False, Float32(0.0), args[5],
                          context, 0, 0, Int(counts.unsafe_ptr()), Int(values.unsafe_ptr()),
                          Int(outs.unsafe_ptr()) if include_curves else 0)
    except error:
        dev.close()
        raise error
    dev.close()  # the device flags outlive the run above
    _ = outs  # the request's addresses, alive past the call
    if (word & CV_REPORT_ONE_CLASS) != 0:
        mx_undefined(String(_ROC_ONE_CLASS), context)
    if (word & CV_REPORT_ZERO_DIVISION) != 0:
        mx_zero_division("float division by zero")
    if (word & CV_REPORT_NO_POSITIVE) != 0:
        mx_warn("No positive class found in y_true, recall is set to one for all thresholds.", b.UserWarning, 2, context)
    var result = Python.dict()
    var nk = metrics_keys()
    py_setitem(result, nk[].k_roc_auc, PythonObject(values[0]))
    py_setitem(result, nk[].k_average_precision, PythonObject(values[1]))
    if include_curves:
        var empty = metric_sized_store(0)
        for kind in range(2):  # driver-loop: fixed ROC/PR result tuples
            var m = counts[kind]
            var arrays = Python.tuple(
                metric_prefix_array(rows[3 * kind], bound, m, empty, context),
                metric_prefix_array(rows[3 * kind + 1], bound, m, empty, context),
                metric_prefix_array(rows[3 * kind + 2], bound, m - 1 if kind == 1 else m, empty, context))
            py_setitem(result, "roc_curve" if kind == 0 else "precision_recall_curve", arrays)
    return result


# TOMBSTONE: _ranking_report's door-built program (two bin_curve / curve_fold / rank_epi / curve_out on
# MetricDoorProg, metric_door_run, metric_arena_array copies) deleted 2026-12-04 by lane typed-core-L8 wave 4d;
# code recoverable at 3845062d17. Now bindings/metrics_exp_curve_run.mojo `curve_sized_run` (CV_REPORT).


def metrics_exp_curve_operation(operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The curve metrics; each shell passes its arguments in the order its
    docstring's owner function names (see python/mojolearn/_expansion_metrics.py)."""
    if operation == MEXP_OPN_FAMILY_MEXP_CURVE_RANKING_REPORT:
        return _ranking_report(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CURVE_ROC:
        return _roc_curve(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CURVE_DET:
        return _det_curve(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CURVE_AUC:
        return _auc(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CURVE_AVERAGE_PRECISION:
        return _average_precision(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CURVE_TOP_K:
        return _top_k(args, context)
    raise Error("RuntimeError: unknown curve metric " + String(operation))
