# SPDX-License-Identifier: Apache-2.0
# roc_auc_score and precision_recall_curve of python/mojolearn/_metrics_impl.py,
# one native call each (lane mcb2-mcls).
#
# The binary unweighted full-AUC call and the default precision-recall curve
# keep their cuML-backed entries of the metrics binding (`roc_auc_score`,
# `precision_recall_curve`) with the same encoded labels, scores and
# parameter lists. The options run the x_metrics PROGRAMS of
# _expansion_metrics.py's `roc_auc_options` (the device curve fold
# `_fold_curves` / `_fold_stages`, the one-vs-rest tail `_OvrTail`, the
# micro average's onehot and rep_rows inputs, the one-vs-one programs of
# `_ovo_native`) and `precision_recall_curve_options` (`_curve_out`),
# rebuilt here with the same arena layout, the same stage records in the same
# order and the same declared outputs, run by the shared runner. The
# fold words become the score with the same handful of binary64 operations
# `_FoldCurve.auc` made, every product pinned (checks/numerics.mojo
# `pinned_mul_f64`: Python never fuses). Same kernels: the bits do not move.
from bindings.metrics_slot_door import mc_slot_inputs, mc_slots_step
from bindings.metric_resident_labels_door import (
    MetricResidentLabels, metric_resident_labels, metric_pin_codes, metric_put_codes,
)
from metrics.slot_ops import MS_ROC_AUC, MS_PR_CURVE
from bindings.operation_names_mcls import (
    MCLS_OPN_FAMILY_MCLS_PR_CURVE,
    MCLS_OPN_FAMILY_MCLS_ROC_AUC,
)
from std.memory import bitcast
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.arena_prog_run import MetricArenaOwner, metric_source_word
from bindings.classical_arrays_door import classical_address, classical_dtype_str
from bindings.family_common_unpack import (
    FAMILY_F32P,
    FAMILY_I32P,
    family_repr,
    family_str,
    family_shape_repr,
)
from bindings.family_common_pack import (
    family_call,
    family_array,
)
from bindings.mcls_common_run import MC_NONE, MC_INT32_MAX
from bindings.mcls_common_unpack import (
    McLabels, mc_b, mc_len, mc_bool, mc_eq, mc_ne, mc_in, mc_is_str, mc_is_bool, mc_is_real, mc_float, mc_int,
    mc_sorted, mc_set, mc_nan, mc_warn, mc_undefined, mc_entry, mc_shape_of, mc_rank, mc_dim, mc_labels,
    mc_map_order, mc_map_equal, mc_selected, mc_positive, mc_weights, mc_f32_lists,
)
from bindings.metrics_program_door import MetricDoorProg, metric_door_run, metric_route_open
from bindings.mcls_ranking_run import McAuc, RocMicro, mc_fold_auc_value, roc_ovr_micro_run_slot
from std.python._cpython import GILReleased
from bindings.metrics_program_pack import metric_arena_array, metric_sized_store_f32, metric_prefix_typed
from bindings.native_array_storage_door import native_array_unfilled
from bindings.native_buffer_address_unpack import native_buffer_address
from core.metrics_cluster_table import (
    CLUSTER_OP_ROC_AUC, CLUSTER_OP_PR_CURVE, cluster_load_run, cluster_loaded_run, cluster_free_run,
)
from bindings.mcls_ranking_run import (
    _CF_OUT, _CF_CHUNK, _OVO_WORDS, _RANK_ROW_SUM, _RANK_CURVE_SCORE, _RANK_AVERAGE, _RANK_OVO_MASK, _RANK_OVO_PAIR,
    _CO_PR, _CO_EMPTY, _CO_ZERO_CLASS, mc_fold_stages, mc_stage_average, mc_roc_binary_stages, mc_roc_ovr_stages,
    RocOvo, ROC_OVO_OK, ROC_OVO_ROWS, ROC_OVO_LABEL, roc_ovo_run_slot,
)
from bindings.mcls_classify_door import mc_targets, mc_pos_label, mc_binary_sets, _label_table_entry
from core.host_finite_scan import host_all_finite_f32
from checks.numerics import pinned_mul_f64


# Moved (not an experiment): `_ranking_entry` (the label table entry from `metrics_cluster_key`, once per call; lane
# typed-core-L8 wave 4f) is bindings/mcls_classify_door.mojo `_label_table_entry` since lane FW-MS wave 6 (the same
# three lines, one copy for the two doors).


comptime _ROC_ONE_CLASS = "Only one class is present in y_true. ROC AUC score is not defined in that case."
comptime _ROWS_MSG = "Target scores need to be probabilities for multiclass roc_auc, i.e. they should sum up to 1.0 over classes"


# ------------------------------------------------------------------ inputs


def _scores(y_score: PythonObject, n: Int, caller: String, ndim: Int, context: PythonObject) raises -> PythonObject:
    """`_expansion_metrics._scores(y_score, n, caller, ndim=ndim)`: finite
    float32 scores, C order (an (n, 1) column keeps its words)."""
    var name = String("y_score")
    var a = mc_f32_lists(y_score, name, context)
    # float64 is converted once by the shared admission cast below (Andrew, 2026-11-27).
    var typestr = classical_dtype_str(a, context)
    if typestr != "<f4" and typestr != "<f8":
        raise Error("TypeError: mojolearn " + caller + ": " + name + " must have dtype float32 or float64")
    var nd = Int(py=a.ndim)
    var column = nd == 2 and Int(py=a.shape[1]) == 1 and ndim == 1
    if nd != ndim and not column:
        raise Error("mojolearn " + caller + ": " + name + " must be " + String(ndim) + "-D, got shape "
                    + family_shape_repr(a))
    var rows = Int(py=a.shape[0])
    if rows != n:
        raise Error("mojolearn " + caller + ": " + name + " has " + String(rows) + " rows for " + String(n) + " samples")
    var out = admit_family(a, nd, name, context).array
    if not host_all_finite_f32(FAMILY_F32P(unsafe_from_address=Int(py=classical_address(out))), Int(py=out.size)):
        raise Error("mojolearn " + caller + ": " + name + " must be finite")
    _ = out  # keep the Python object alive through the native calls above
    return out


def _binary_scores(y_score: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    """`_binary_ranking_inputs`' score checks: 1-D finite float32 scores, n entries."""
    var scores = mc_f32_lists(y_score, "input", context)
    # float64 is converted once by the shared admission cast below (Andrew, 2026-11-27).
    var typestr = classical_dtype_str(scores, context)
    if typestr != "<f4" and typestr != "<f8":
        raise Error("TypeError: binary ranking scores must have dtype float32 or float64")
    if Int(py=scores.ndim) != 1 or Int(py=scores.shape[0]) != n:
        raise Error("binary ranking scores must be one-dimensional with the same length as y_true")
    var out = admit_family(scores, 1, "scores", context).array
    if not host_all_finite_f32(FAMILY_F32P(unsafe_from_address=Int(py=classical_address(out))), n):
        raise Error("binary ranking scores must be finite")
    _ = out  # keep the Python object alive through the native calls above
    if n > MC_INT32_MAX:
        raise Error("binary ranking metrics exceed the native Int32 indexing bound")
    return out


def _binary_labels(y_true: PythonObject, context: PythonObject) raises -> McLabels:
    """`_binary_ranking_inputs`' label checks."""
    var true = mc_labels(y_true, "y_true", context)
    if mc_len(true.classes) > 2:
        raise Error("binary ranking metrics support at most two observed classes")
    return true^


# ------------------------------------------------ resident y_true (lane vdf-xm-wire4)
# A y_true resident on the GPU metrics image inside `resident()` is encoded on
# the device (bindings/metric_resident_labels_door.mojo `metric_resident_labels`:
# MS_ENCODE, the classes back once); the door's flags / class order are applied
# there (MS_GATHER, O(k) host words) and the program or kernel entry reads the
# slot in place. Not live: the host route, unchanged.


def _resident_lab(dev: MetricResidentLabels) -> McLabels:
    """The encoded y_true of a live device encode: its kind, length and
    classes, no host codes."""
    return McLabels("integer", dev.n, dev.classes, PythonObject(None))


def _resident_binary(dev: MetricResidentLabels, y_true: PythonObject, context: PythonObject) raises -> McLabels:
    """`_binary_labels` of either side."""
    if not dev.live():
        return _binary_labels(y_true, context)
    if mc_len(dev.classes) > 2:
        raise Error("binary ranking metrics support at most two observed classes")
    return _resident_lab(dev)


def _resident_targets(dev: MetricResidentLabels, y_true: PythonObject, caller: String,
                      context: PythonObject) raises -> McLabels:
    """`mc_targets` of either side (a live vector is 1-D: the multilabel refusal cannot apply)."""
    if not dev.live():
        return mc_targets(y_true, caller, context)
    return _resident_lab(dev)


def _flags(mut dev: MetricResidentLabels, true: McLabels, value: PythonObject,
           context: PythonObject) raises -> Tuple[PythonObject, Int]:
    """`mc_map_equal(true, value)`: (host flags, -1) or (None, the device slot)."""
    if dev.live():
        return (PythonObject(None), dev.equal(value, context))
    return (mc_map_equal(true, value, context), Int(-1))


def _codes(mut dev: MetricResidentLabels, true: McLabels, order: PythonObject,
           context: PythonObject) raises -> Tuple[PythonObject, Int]:
    """`mc_map_order(true, order)`: (host codes, -1) or (None, the device slot)."""
    if dev.live():
        return (PythonObject(None), dev.order(order, context)[0])
    return (mc_map_order(true, order, context), Int(-1))


def _kernel_resident(mut dev: MetricResidentLabels, op: Int, flags_slot: Int, scores: PythonObject, ints: List[Int],
                     outs: List[Int], args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The kernel entry (`metric_slots`, inputs [flags, scores]) of a binary
    door whose flags are a device slot: the scores' resident copy when the
    scope keeps them (`slot_from`, argument 2), else uploaded once by the
    entry; the call's slots freed after it."""
    var s_slot = dev.state.slot_from(dev.binding, scores, args, 2, False)
    var addrs: List[Int] = [0, Int(py=classical_address(scores))]
    var slots: List[Int] = [flags_slot, s_slot]
    var got = mc_slots_step(dev.binding, op, addrs, slots, ints, List[Float64](), outs, dev.state)
    _ = scores  # read by address inside the step above
    dev.close()
    return got


# -------------------------------------------------------- the curve fold
# (the typed stages: bindings/mcls_ranking_run.mojo)


def mc_fold_auc(arena: MetricArenaOwner, off: Int, partial: Bool, max_fpr: Float64, context: PythonObject) raises -> PythonObject:
    """`_FoldCurve.auc(max_fpr)` from the fold's words (the typed body
    `mc_fold_auc_value`); a one-class fold warns and answers NaN."""
    var got = mc_fold_auc_value(arena, off, partial, max_fpr)
    if not got.defined:
        mc_undefined(_ROC_ONE_CLASS, context)
        return mc_nan()
    return PythonObject(got.value)


# ------------------------------------------------------------ roc_auc_score


def _roc_binary(true: McLabels, mut dev: MetricResidentLabels, args: PythonObject, max_fpr: PythonObject,
                context: PythonObject) raises -> PythonObject:
    """roc_auc_options' binary arm: one fold program."""
    var present = true.classes
    var average = args[3]
    var averages = Python.tuple(PythonObject(None), PythonObject("micro"), PythonObject("macro"),
                                PythonObject("samples"), PythonObject("weighted"))
    if not mc_in(average, averages):
        raise Error("average has to be one of (None, 'micro', 'macro', 'weighted', 'samples')")
    if mc_len(present) != 2:
        mc_undefined(_ROC_ONE_CLASS, context)
        return mc_nan()
    var n = true.n
    var s = _scores(args[2], n, "roc_auc_score", 1, context)
    var w = mc_weights(args[4], n, "roc_auc_score", context) if args[4] is not None else PythonObject(None)
    var flags = _flags(dev, true, present[1], context)
    var partial = max_fpr is not None and mc_float(max_fpr, context) != 1
    var mf = mc_float(max_fpr, context) if partial else 0.0
    # `_fold_curves(s, flags, w, n, 1, fold="auc", max_fpr=mf)`
    # the typed builder (bindings/mcls_ranking_run.mojo `mc_roc_binary_stages`):
    # inputs s, flags and (weighted) w, pinned in that order
    var prog = MetricDoorProg()
    var out = mc_roc_binary_stages(prog.plan, n, w is not None, partial, mf)
    prog.pin_arg(s, args, 2)
    # host flags: this call's temporary, never kept resident (lane vdf-xm-wire2); device flags: read in place
    metric_pin_codes(prog, flags, args[1])
    if w is not None:
        prog.pin_arg(w, args, 4)
    var arena = metric_door_run(prog, args[8], context)
    dev.close()  # the device flags outlive the run above
    _ = s^
    _ = flags^
    return mc_fold_auc(arena, out, partial, mf, context)


def _roc_ovr(true: McLabels, mut dev: MetricResidentLabels, s: PythonObject, k: Int, args: PythonObject,
             context: PythonObject) raises -> PythonObject:
    """`_ovr` with `_OvrTail("auc", True, average)`, then the micro
    average's own fold program."""
    var labels = args[7]
    var average = args[3]
    var present = true.classes
    var n = true.n
    var classes = present
    if labels is not None:
        classes = mc_selected(labels, true.kind, present, context)
        if mc_ne(classes, mc_sorted(classes)):
            raise Error("Parameter 'labels' must be ordered")
        if mc_len(family_call(mc_set(present).difference, classes)) > 0:
            raise Error("'y_true' contains labels not in parameter 'labels'")
    if mc_len(classes) != k:
        raise Error("Number of classes in y_true not equal to the number of columns in 'y_score'")
    var w = mc_weights(args[4], n, "roc_auc_score", context) if args[4] is not None else PythonObject(None)
    var codes = _codes(dev, true, classes, context)
    var micro = average is not None and String(average) == "micro"
    var weighted_avg = average is not None and String(average) == "weighted"
    if micro:
        # One program for the micro average (lane ne2-b-members, N080):
        # before, the one-vs-rest program (its onehot, k curve folds and the
        # ROW_SUM check) ran only for its ROW_SUM flag and a second program
        # uploaded the scores and codes again for the micro fold. Now the
        # micro program carries the same ROW_SUM stage after its fold (the
        # place it had in the one-vs-rest program, over the same untouched
        # scores), and the flag is read before the AUC as before: the same
        # refusal, the same fold over the same words, the same bits.
        # `_micro_inputs` and `_curves(s.reshape((n * k,)), flags, wm, n * k, 1, fold="auc")`
        # Lane bm-meta-3 (2026-11-23): UNPACK here (the route, the pinned
        # scores, codes and weights), RUN `roc_ovr_micro_run`
        # (bindings/mcls_ranking_run.mojo: the same program, typed, through
        # the one program runner `metric_inputs_run`), PACK the float.
        var pin = metric_route_open(args[8], context)
        var w_at = 0
        var w_words = -1
        if w is not None:
            w_at = Int(py=classical_address(w))
            w_words = Int(py=w.size)
        var got = RocMicro(False, McAuc(False, 0.0))
        # every Python read before the GIL is released (they ran without it: segfault in roc_auc_score micro;
        # nn-integrate, lane bm-meta-3's RUN)
        var s_at = Int(py=classical_address(s))
        var s_words = Int(py=s.size)
        var codes_slot = codes[1]
        var codes_at = 0 if codes_slot >= 0 else Int(py=classical_address(codes[0]))
        var codes_words = n if codes_slot >= 0 else Int(py=codes[0].size)
        try:
            with GILReleased(Python()):
                got = roc_ovr_micro_run_slot(pin.route, s_at, s_words, codes_at, codes_words, codes_slot, w_at, w_words,
                                             n, k)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = average
            _ = codes
            _ = pin
            _ = codes_slot
            raise released_error^
        _ = codes_slot
        dev.close()  # the device codes outlive the run above
        _ = s  # the RUN reads the pinned words
        _ = codes^
        _ = w
        _ = pin^
        if not got.rows_ok:
            raise Error(_ROWS_MSG)
        if not got.auc.defined:
            mc_undefined(_ROC_ONE_CLASS, context)
            return mc_nan()
        return PythonObject(got.auc.value)
    # `_fold_curves(s, _OneHot(codes, n, k, 0), w, n, k, stride=k, fold="auc", tail=tail)`: the typed
    # builder (bindings/mcls_ranking_run.mojo `mc_roc_ovr_stages`), inputs s, codes and (weighted) w
    var prog = MetricDoorProg()
    var slots = mc_roc_ovr_stages(prog.plan, n, k, w is not None, average is not None, weighted_avg)
    prog.pin_arg(s, args, 2)
    # host codes: this call's temporary, never kept resident (lane vdf-xm-wire2); device codes: read in place
    metric_pin_codes(prog, codes, args[1])
    if w is not None:
        prog.pin_arg(w, args, 4)
    var rows = slots.rows
    var sc = slots.sc
    var fl = slots.fl
    var res = slots.res
    var arena = metric_door_run(prog, args[8], context)
    dev.close()  # the device codes outlive the run above
    if arena.i32(rows) != 0:
        raise Error(_ROWS_MSG)
    _ = codes^
    # `_OvrTail.result`: one warning per class without both labels (an AUC
    # never takes the AP curve rule)
    for c in range(k):  # driver-loop: over the classes
        if arena.i32(fl + c) == 1:
            mc_undefined(_ROC_ONE_CLASS, context)
    if average is None:
        return metric_arena_array(arena, sc, 2 * k, Python.tuple(k), "<f8", context)
    return PythonObject(arena.f64(res))


def _roc_ovo(true: McLabels, mut dev: MetricResidentLabels, s: PythonObject, k: Int, args: PythonObject,
             context: PythonObject) raises -> PythonObject:
    """`_ovo_native`: per program the scores and codes go up once, OVO_MASK
    weights each pair's rows, two curve folds per pair, CURVE_SCORE,
    OVO_PAIR and AVERAGE; pairs past `_OVO_WORDS` go to further programs
    whose pair words meet in one AVERAGE program."""
    var labels = args[7]
    var present = true.classes
    var n = true.n
    var classes = present if labels is None else mc_selected(labels, true.kind, present, context)
    if mc_len(classes) != k:
        raise Error("Number of classes in y_true not equal to the number of columns in 'y_score'")
    var weighted_avg = String(args[3]) == "weighted"
    var codes = _codes(dev, true, classes, context)
    # UNPACK here (the route, the pinned scores and codes, every address read
    # with the GIL held), RUN `roc_ovo_run_slot` (bindings/mcls_ranking_run.mojo:
    # the same programs, typed, lane mf-metric4; device codes read in place,
    # lane vdf-xm-wire4), PACK the warnings and float.
    var pin = metric_route_open(args[8], context)
    var s_at = Int(py=classical_address(s))
    var codes_slot = codes[1]
    var codes_at = 0 if codes_slot >= 0 else Int(py=classical_address(codes[0]))
    var got = RocOvo(ROC_OVO_OK, 0, 0.0)
    try:
        with GILReleased(Python()):
            got = roc_ovo_run_slot(pin.route, s_at, codes_at, codes_slot, n, k, weighted_avg)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = codes
        _ = pin
        _ = codes_slot
        raise released_error^
    _ = codes_slot
    dev.close()  # the device codes outlive the run above
    _ = s  # the RUN reads the pinned words
    _ = codes^
    _ = pin^
    if got.status == ROC_OVO_ROWS:
        raise Error(_ROWS_MSG)
    if got.status == ROC_OVO_LABEL:
        raise Error("mojolearn roc_auc_score: a y_true label is not among the classes")
    for _ in range(got.undefined):  # driver-loop: over the one-class pair directions (one warning each)
        mc_undefined(_ROC_ONE_CLASS, context)
    return PythonObject(got.value)


def _roc_options(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`roc_auc_options`; args = (binding, y_true, y_score, average,
    sample_weight, max_fpr, multi_class, labels, numeric_mode)."""
    # p3-labels-metrics: y_score is read and (for a list) cast once here;
    # the multiclass loaders below take this array, not args[2] again.
    var score_view = mc_f32_lists(args[2], "y_score", context)
    var shape = score_view.shape
    var dev = metric_resident_labels(args[1], args[8], "roc_auc_score", context)  # lane vdf-xm-wire4
    var true = _resident_targets(dev, args[1], "roc_auc_score", context)
    var present = true.classes
    var multiclass = mc_len(present) > 2 or (mc_len(shape) == 2 and Int(py=shape[1]) > 2)
    var max_fpr = args[5]
    if max_fpr is not None:
        var ok = not mc_is_bool(max_fpr) and mc_is_real(max_fpr, context)
        if ok:
            var v = mc_float(max_fpr, context)
            ok = v > 0 and v <= 1
        if not ok:
            raise Error("Expected max_fpr in range (0, 1], got: " + family_repr(max_fpr))
    if not multiclass:
        return _roc_binary(true, dev, args, max_fpr, context)
    if max_fpr is not None and mc_float(max_fpr, context) != 1:
        raise Error("Partial AUC computation not available in multiclass setting, 'max_fpr' must be "
                    + "set to `None`, received `max_fpr=" + family_str(max_fpr) + "` instead")
    var multi_class = args[6]
    var ovr = mc_is_str(multi_class) and String(multi_class) == "ovr"
    var ovo = mc_is_str(multi_class) and String(multi_class) == "ovo"
    if not (ovr or ovo):
        raise Error("multi_class must be in ('ovo', 'ovr')")
    var average = args[3]
    var options: PythonObject
    if ovr:
        options = Python.tuple(PythonObject("micro"), PythonObject("macro"), PythonObject("weighted"), PythonObject(None))
    else:
        options = Python.tuple(PythonObject("macro"), PythonObject("weighted"), PythonObject(None))
    if not mc_in(average, options):
        raise Error("average must be one of " + family_str(options) + " for multiclass problems")
    if average is None and ovo:
        raise Error("NotImplementedError: average=None is not implemented for multi_class='ovo'.")
    if ovo and args[4] is not None:
        raise Error("sample_weight is not supported for multiclass one-vs-one ROC AUC, "
                    + "'sample_weight' must be None in this case.")
    var s = _scores(score_view, true.n, "roc_auc_score", 2, context)
    var k = Int(py=s.shape[1])
    if ovr:
        return _roc_ovr(true, dev, s, k, args, context)
    return _roc_ovo(true, dev, s, k, args, context)


def _roc_auc(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """roc_auc_score; args = (binding, y_true, y_score, average,
    sample_weight, max_fpr, multi_class, labels, numeric_mode)."""
    var max_fpr = args[5]
    var full = max_fpr is None
    if not full and not mc_is_bool(max_fpr) and mc_is_real(max_fpr, context):
        full = mc_eq(max_fpr, PythonObject(1))
    if (mc_ne(args[3], PythonObject("macro")) or mc_ne(args[6], PythonObject("raise")) or args[7] is not None
            or args[4] is not None or not full or mc_rank(mc_shape_of(args[2], context)) == 2):
        return _roc_options(args, context)
    var dev = metric_resident_labels(args[1], args[8], "roc_auc_score", context)  # lane vdf-xm-wire4
    var true = _resident_binary(dev, args[1], context)
    var scores = _binary_scores(args[2], true.n, context)
    var classes = true.classes
    if mc_len(classes) != 2:
        raise Error("roc_auc_score requires both positive and negative classes")
    if dev.live():
        # the flags mapped on the device; the kernel entry reads them (and resident scores) in place
        var roc_dev_ints: List[Int] = [true.n]
        var flags_slot = dev.equal(classes[1], context)
        return family_call(mc_b().float, _kernel_resident(dev, MS_ROC_AUC, flags_slot, scores, roc_dev_ints,
                                                          List[Int](), args, context))
    var encoded = mc_map_equal(true, classes[1], context)
    # A score vector resident in the active resident() scope is read in place
    # (lane vdf-xm-kernels); the labels' codes are this door's host encode.
    var roc_values: List[PythonObject] = [encoded, scores]
    var roc_ints: List[Int] = [true.n]
    var device = mc_slot_inputs(args[0], MS_ROC_AUC, roc_values, roc_ints, List[Float64](), List[Int](), args, UInt64(1),
                                 metric_source_word(1, 2), context)  # the encoded flags: a temporary (lane vdf-xm-wire2)
    if device:
        return family_call(mc_b().float, device.value())
    var result = family_array(Python.tuple(1), "<f4", context)
    # UNPACK -> CLUSTER_OP_ROC_AUC of the label table, GIL released (lane typed-core-L8 wave 4f; was the by-name
    # `roc_auc_score` export with a params list)
    var entry = _label_table_entry(args[0])
    var fa = Int(py=classical_address(encoded))
    var sa = Int(py=classical_address(scores))
    var ra = Int(py=classical_address(result))
    var count = true.n
    # lane XG-A, wave 7b: the flags and scores copied with the GIL held (CLUSTER_OP_LOAD, after the body's n check),
    # as the by-name export copied them; the AUC released on the copies; the copies freed on every path.
    var handle = cluster_load_run(entry, CLUSTER_OP_ROC_AUC, fa, sa, count, 0, 0, 0, 0)
    try:
        with GILReleased(Python()):
            _ = cluster_loaded_run(entry, handle, ra, 0, 0)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = result
        _ = encoded
        _ = scores
        cluster_free_run(entry, handle)
        raise error^
    cluster_free_run(entry, handle)
    _ = encoded  # keep the Python object alive through the native call above
    _ = scores  # keep the Python object alive through the native call above
    _ = result  # keep the Python object alive through the native call above
    var value = Float64(FAMILY_F32P(unsafe_from_address=Int(py=classical_address(result)))[0])
    _ = result  # keep the Python object alive through the native call above
    _ = encoded^
    _ = scores^
    var _keep_ret_result_r449 = PythonObject(value)
    _ = result  # keep the Python object alive through the native call above
    return _keep_ret_result_r449^


# ---------------------------------------------------- precision_recall_curve


def _pr_options(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """`precision_recall_curve_options` (`_curve_out(..., _CO_PR, drop)`);
    args = (binding, y_true, y_score, pos_label, sample_weight,
    drop_intermediate, numeric_mode)."""
    var caller = String("precision_recall_curve")
    var dev = metric_resident_labels(args[1], args[6], caller, context)  # lane vdf-xm-wire4
    var true = _resident_targets(dev, args[1], caller, context)
    var classes = true.classes
    var pos_label = args[3]
    if mc_len(classes) > 2 and pos_label is None:
        raise Error("multiclass format is not supported")
    var pos = mc_pos_label(pos_label, true.kind, classes, caller, context)
    var n = true.n
    var s = _scores(args[2], n, caller, 1, context)
    var w = mc_weights(args[4], n, caller, context) if args[4] is not None else PythonObject(None)
    var flags = _flags(dev, true, pos, context)
    var drop = mc_bool(args[5])
    var prog = MetricDoorProg()
    var s_off = prog.put_arg(s, args, 2)
    # host flags: this call's temporary, never kept resident (lane vdf-xm-wire2); device flags: read in place
    var p_off = metric_put_codes(prog, flags, args[1], n)
    var w_off = MC_NONE
    if w is not None:
        w_off = prog.put_arg(w, args, 4)
    var order = prog.scratch(n)
    var cnt = prog.scratch(1)
    var fps = prog.scratch(n)
    var tps = prog.scratch(n)
    var thr = prog.scratch(n)
    prog.stage("bin_curve", 1, [s_off, 1, p_off, w_off, n, order, fps, tps, thr, cnt, MC_NONE, 0, 0, 0])
    var head = prog.want(prog.alloc(6), 6)
    var out = prog.alloc(6 * (n + 1))
    for b in range(3):  # driver-loop: over the three output arrays
        _ = prog.want(out + 2 * b * (n + 1), 2 * (n + 1), head, 2)
    prog.stage("curve_out", 1, [_CO_PR, n, fps, tps, thr, cnt, 1 if drop else 0, out, head])
    var arena = metric_door_run(prog, args[6], context)
    dev.close()  # the device flags outlive the run above
    _ = s^
    _ = flags^
    var m = arena.i32(head)
    var status = arena.i32(head + 1)
    if status == _CO_EMPTY:
        raise Error("mojolearn metrics: an empty curve has no thresholds")
    var t_tot = arena.f64(head + 4)
    if t_tot == 0:
        mc_warn("No positive class found in y_true, recall is set to one for all thresholds.", mc_b().UserWarning, context)
    if status == _CO_ZERO_CLASS:
        return PythonObject(None)
    var precision = metric_arena_array(arena, out, 2 * m, Python.tuple(m), "<f8", context)
    var recall = metric_arena_array(arena, out + 2 * (n + 1), 2 * m, Python.tuple(m), "<f8", context)
    var thresholds = metric_arena_array(arena, out + 4 * (n + 1), 2 * (m - 1), Python.tuple(m - 1), "<f8", context)
    return Python.tuple(precision, recall, thresholds)


def _pr_curve(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """precision_recall_curve; args = (binding, y_true, y_score, pos_label,
    sample_weight, drop_intermediate, numeric_mode)."""
    var drop = args[5]
    if not mc_is_bool(drop):
        raise Error("drop_intermediate must be a bool")
    if mc_bool(drop) or args[4] is not None:
        return _pr_options(args, context)
    var dev = metric_resident_labels(args[1], args[6], "precision_recall_curve", context)  # lane vdf-xm-wire4
    var true = _resident_binary(dev, args[1], context)
    var n = true.n
    var scores = _binary_scores(args[2], n, context)
    var classes = true.classes
    var positive: PythonObject
    if args[3] is None:
        if true.kind != "integer" or not mc_in(classes, mc_binary_sets()):
            raise Error("pos_label must be specified for labels outside {0,1} or {-1,1}")
        positive = PythonObject(1)
    else:
        var pos = mc_positive(args[3], context)
        if true.kind != String(pos[1]):
            raise Error("pos_label must use the same type as y_true")
        positive = pos[0]
    # Sized outputs (lane typed-core-L8 wave 4f): float32 stores of the bounds, written once by the entry and cut in
    # place to their counts below (were zero-filled bound arrays copied into new exact arrays: two copies).
    var precision = metric_sized_store_f32(n + 1)
    var recall = metric_sized_store_f32(n + 1)
    var thresholds = metric_sized_store_f32(n)
    var curve_ints: List[Int] = [n]
    var curve_outs: List[Int] = [native_buffer_address(precision), native_buffer_address(recall),
                                 native_buffer_address(thresholds)]
    var encoded = PythonObject(None)
    var device = Optional[PythonObject]()
    if dev.live():
        # the flags mapped on the device; the kernel entry reads them (and resident scores) in place
        var flags_slot = dev.equal(positive, context)
        device = Optional[PythonObject](_kernel_resident(dev, MS_PR_CURVE, flags_slot, scores, curve_ints, curve_outs,
                                                         args, context))
    else:
        encoded = mc_map_equal(true, positive, context)
        var curve_values: List[PythonObject] = [encoded, scores]
        device = mc_slot_inputs(args[0], MS_PR_CURVE, curve_values, curve_ints, List[Float64](), curve_outs, args,
                                UInt64(1), metric_source_word(1, 2), context)  # the encoded flags: a temporary (lane vdf-xm-wire2)
    var size: Int
    if device:
        size = mc_int(device.value())
    else:
        # UNPACK -> CLUSTER_OP_PR_CURVE of the label table, GIL released (lane typed-core-L8 wave 4f; was the by-name
        # `precision_recall_curve` export with a params list)
        var entry = _label_table_entry(args[0])
        var fa = Int(py=classical_address(encoded))
        var sa = Int(py=classical_address(scores))
        var pa = native_buffer_address(precision)
        var ra = native_buffer_address(recall)
        var ta = native_buffer_address(thresholds)
        size = 0
        # lane XG-A, wave 7b: the flags and scores copied with the GIL held (CLUSTER_OP_LOAD, after the body's n
        # check), as the by-name export copied them; the curve released on the copies; the copies freed on every path.
        var handle = cluster_load_run(entry, CLUSTER_OP_PR_CURVE, fa, sa, n, 0, 0, 0, 0)
        try:
            with GILReleased(Python()):
                size = cluster_loaded_run(entry, handle, pa, ra, ta)
        except error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = thresholds
            _ = recall
            _ = precision
            _ = encoded
            _ = scores
            _ = positive
            cluster_free_run(entry, handle)
            raise error^
        cluster_free_run(entry, handle)
    _ = encoded  # keep the Python object alive through the native call above
    _ = recall  # keep the Python object alive through the native call above
    _ = precision  # keep the Python object alive through the native call above
    _ = scores  # keep the Python object alive through the native call above
    _ = thresholds  # keep the Python object alive through the native call above
    _ = encoded^
    _ = scores^
    if not (1 <= size and size <= n):
        raise Error("RuntimeError: precision_recall_curve returned an invalid threshold count")
    _ = thresholds  # keep the Python object alive through the native calls above
    _ = recall  # keep the Python object alive through the native calls above
    _ = precision  # keep the Python object alive through the native calls above
    if not mc_in(positive, classes):
        mc_warn("No positive class found in y_true; recall is set to one for all thresholds.", mc_b().UserWarning, context)
    # `precision[:size + 1].copy()`, `recall[:size + 1].copy()`, `thresholds[:size].copy()`: each store cut in place
    # to its count and wrapped (the entry's write is the only copy).
    var empty = native_array_unfilled("f", 0)
    var p_out = metric_prefix_typed(precision, n + 1, size + 1, 4, "<f4", empty, context)
    var r_out = metric_prefix_typed(recall, n + 1, size + 1, 4, "<f4", empty, context)
    var t_out = metric_prefix_typed(thresholds, n, size, 4, "<f4", empty, context)
    _ = empty^
    return Python.tuple(p_out, r_out, t_out)


def mcls_ranking_operation(operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    if operation == MCLS_OPN_FAMILY_MCLS_ROC_AUC:
        return _roc_auc(args, context)
    if operation == MCLS_OPN_FAMILY_MCLS_PR_CURVE:
        return _pr_curve(args, context)
    raise Error("RuntimeError: unknown family operation " + String(operation))
