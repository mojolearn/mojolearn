# SPDX-License-Identifier: Apache-2.0
# The classification metrics of python/mojolearn/_expansion_metrics.py, one
# native call each: multilabel_confusion_matrix,
# precision_recall_fscore_support, fbeta_score, jaccard_score,
# balanced_accuracy_score, matthews_corrcoef, cohen_kappa_score,
# hamming_loss, zero_one_loss, class_likelihood_ratios and
# classification_report.
#
# This door is UNPACK -> entry -> PACK (lane typed-core-L8, wave 4b): UNPACK
# is the refusals (wording and order), the classes, the chosen labels and the
# codes in their order (on the host, or mapped on the device for a resident
# side) and the route; the entry core/metrics_cls_entry.mojo builds and runs
# the same x_metrics PROGRAM (bindings/mcls_classify_run.mojo
# `cls_request_run`: the same stage records, order and parameter words) with
# the GIL released; PACK reads its result words into the warnings and the
# public values. classification_report is one program (the sums, the four
# set-wise epilogues and the support total). Same programs, same kernels.
from bindings.metrics_keys_unpack import metrics_keys
from bindings.py_balanced import py_item
from bindings.operation_names_mexp import (
    MEXP_OPN_FAMILY_MEXP_CLS_BALANCED_ACCURACY,
    MEXP_OPN_FAMILY_MEXP_CLS_FBETA,
    MEXP_OPN_FAMILY_MEXP_CLS_HAMMING,
    MEXP_OPN_FAMILY_MEXP_CLS_JACCARD,
    MEXP_OPN_FAMILY_MEXP_CLS_KAPPA,
    MEXP_OPN_FAMILY_MEXP_CLS_LIKELIHOOD_RATIOS,
    MEXP_OPN_FAMILY_MEXP_CLS_MATTHEWS,
    MEXP_OPN_FAMILY_MEXP_CLS_MLCM,
    MEXP_OPN_FAMILY_MEXP_CLS_PRFS,
    MEXP_OPN_FAMILY_MEXP_CLS_REPORT,
    MEXP_OPN_FAMILY_MEXP_CLS_ZERO_ONE,
)
from std.python import Python, PythonObject
from bindings.metrics_native_inputs_door import metric_flatten
from bindings.py_balanced import py_call, py_contains, py_setitem
from bindings.family_common_unpack import FAMILY_F32P, FAMILY_I32P, family_str, family_repr
from bindings.family_common_pack import family_array, family_call_kw
from bindings.classical_arrays_door import classical_address
from bindings.metrics_exp_common_run import mx_nan, mx_inf, mx_isnan, mx_isinf
from bindings.metrics_program_door import MetricDoorProg, metric_entry_open
from bindings.arena_prog_native_door import metric_entry_run
from core.entry_table import EntryRef
from std.memory import bitcast
from bindings.mcls_classify_run import (
    CLS_PRFS, CLS_JACCARD, CLS_BALANCED, CLS_MCC, CLS_MLCM, CLS_COUNT, CLS_KAPPA, CLS_CLR, CLS_REPORT,
)
from core.metrics_cls_entry import (
    metrics_cls_entry_v1, METRICS_CLS_OP_ADMITTED, METRICS_CLS_ADDRESSES, METRICS_CLS_INTS, METRICS_CLS_FLOATS,
    METRICS_CLS_HEAD_WORDS, METRICS_CLS_FLAG_RANGES, METRICS_CLS_FLAG_OUTPUT_RANGES, METRICS_CLS_FLAG_STORE,
    METRICS_CLS_FLAG_CODES_ADMITTED, METRICS_CLS_FLAG_VALUES_ADMITTED,
)
from bindings.metric_resident_labels_door import metric_resident_labels
from bindings.metrics_exp_resident_labels_door import MxDevPair, mx_resident_pair, mx_resident_pair_of, mx_resident_lab
from bindings.metrics_exp_common_unpack import (
    MxPair, mx_b, mx_len, mx_truthy, mx_eq, mx_is_bool, mx_is_str, mx_is_real, mx_float, mx_raise_obj,
    mx_zero_division, mx_warn, mx_undefined, mx_sorted, mx_set, mx_list, mx_label_order, mx_str_list,
    mx_selected, mx_list_labels, mx_union_sorted, mx_zero_division_value,
    mx_attr,
)

# cm_epi kinds (x_metrics/cm_epi.mojo, op 59)
# TOMBSTONE: the door's program builders (`MxSums`, `_sums`, `_wsum_sf64`, `_cm_stage`, `_prf_result`,
# `_support_array`, the report's total stage and the kappa / likelihood-ratio program calls) and its runs
# (`metric_door_run`) deleted 2026-12-04 by lane typed-core-L8 (wave 4b): the entry core/metrics_cls_entry.mojo
# builds and runs the same programs (bindings/mcls_classify_run.mojo `cls_request_run`: `mc_sums_stages`,
# `mc_epi_stage`, `mc_mcc_words`, `mc_count_tail`, `kappa_stages`, `clr_stages`, the same stage words);
# code recoverable at the lane's merge base f2ed0dbf1e.


struct _ClsHead(Copyable, Movable):
    """The entry's result head (METRICS_CLS_HEAD_WORDS raw arena words of the
    result slot, on the stack) and its typed reads (`MetricArenaOwner`'s)."""
    var words: Array[UInt32, METRICS_CLS_HEAD_WORDS]

    def __init__(out self):
        self.words = Array[UInt32, METRICS_CLS_HEAD_WORDS](fill=UInt32(0))

    def address(mut self) -> Int:
        return Int(self.words.unsafe_ptr())

    def i32(self, at: Int) -> Int:
        return Int(bitcast[DType.int32](self.words[at]))

    def i64(self, at: Int) -> Int:
        return Int(bitcast[DType.int64](UInt64(self.words[at]) | (UInt64(self.words[at + 1]) << 32)))

    def f64(self, at: Int) -> Float64:
        return bitcast[DType.float64](UInt64(self.words[at]) | (UInt64(self.words[at + 1]) << 32))


struct _ClsArrays(Movable):
    """PACK targets the entry writes in place (were the `metric_arena_array`
    copies made after the run): precision, recall, F (`<f8`) and support
    (`<f8` weighted, else `<i8`) of k labels, or none."""
    var p: PythonObject
    var r: PythonObject
    var f: PythonObject
    var support: PythonObject

    def __init__(out self):
        self.p = PythonObject(None)
        self.r = PythonObject(None)
        self.f = PythonObject(None)
        self.support = PythonObject(None)

    def __init__(out self, k: Int, weighted: Bool, context: PythonObject) raises:
        var shape = Python.tuple(PythonObject(k))
        self.p = family_array(shape, "<f8", context)
        self.r = family_array(shape, "<f8", context)
        self.f = family_array(shape, "<f8", context)
        self.support = family_array(shape, "<f8" if weighted else "<i8", context)


def _cls_at(array: PythonObject) raises -> Int:
    """An output array's data address, 0 for None."""
    if array is None:
        return 0
    return Int(py=classical_address(array))


def _cls_pins(mut d: MxDevPair, order: PythonObject, context: PythonObject) raises -> MetricDoorProg:
    """The program's buffer inputs in its builders' order, as `_sums` pinned
    them: the true and the predicted codes in `order` (a device side mapped
    and read in place, a host side this call's temporary), then the weights."""
    var prog = MetricDoorProg()
    d.pin(prog, 0, order, context)
    d.pin(prog, 1, order, context)
    if d.pair.w is not None:
        d.pin_weights(prog)
    return prog^


def _cls_run(program: Int, prog: MetricDoorProg, n: Int, labels: Int, k: Int, avg: Int, zd: Int, fmode: Int,
             b2: Float64, wm: Int, mode: PythonObject, context: PythonObject, mut head: _ClsHead,
             a0: Int, a1: Int, a2: Int, a3: Int) raises:
    """UNPACK of the route and the pinned inputs (`metric_entry_open`, the
    reads `metric_door_run` made), one entry call with the GIL released
    (`metric_entry_run`), the slots released. The answer is in `head` and
    the arrays at `a0`..`a3`."""
    var pin = metric_entry_open(prog, mode, context)
    var call = pin.route.route.program
    # the encoders' codes and the admitted weights (mx_weights): no second scan
    var words = METRICS_CLS_FLAG_CODES_ADMITTED | METRICS_CLS_FLAG_VALUES_ADMITTED
    if pin.route.route.ranges:
        words |= METRICS_CLS_FLAG_RANGES
    if pin.route.route.output_ranges:
        words |= METRICS_CLS_FLAG_OUTPUT_RANGES
    if pin.route.route.store:
        words |= METRICS_CLS_FLAG_STORE
    var has_w = len(prog.pins) == 3
    var any_slot = len(pin.inputs.slots) > 0
    var a: Array[Int, METRICS_CLS_ADDRESSES] = [
        pin.inputs.addresses[0], pin.inputs.addresses[1], pin.inputs.addresses[2] if has_w else 0, head.address(),
        Int(MutPointer(to=call)), a0, a1, a2, a3,
    ]
    var q: Array[Int, METRICS_CLS_INTS] = [
        n, labels, k, avg, zd, fmode, wm, words,
        pin.inputs.slots[0] if any_slot else -1, pin.inputs.slots[1] if any_slot else -1,
        pin.inputs.slots[2] if any_slot and has_w else -1,
    ]
    var f: Array[Float64, METRICS_CLS_FLOATS] = [b2]
    _ = metric_entry_run(pin.inputs, EntryRef(metrics_cls_entry_v1, 0), program + METRICS_CLS_OP_ADMITTED,
                         Int(a.unsafe_ptr()), METRICS_CLS_ADDRESSES, Int(q.unsafe_ptr()), METRICS_CLS_INTS,
                         Int(f.unsafe_ptr()), METRICS_CLS_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = call
    _ = pin^


def _epi_avg(average: PythonObject) raises -> Int:
    """`_epi_codes`' AVG: 0 per label, 1 micro, 3 weighted, 2 the plain mean."""
    if average is None:
        return 0
    if mx_is_str(average):
        var a = String(py=average)
        if a == "micro":
            return 1
        if a == "weighted":
            return 3
    return 2


def _epi_zd(zero_division: PythonObject, context: PythonObject) raises -> Int:
    var zv = mx_zero_division_value(zero_division, context)
    return 2 if mx_isnan(zv) else Int(zv)


def _set_wise_labels(pair: MxPair, average: PythonObject, labels: PythonObject, pos_label: PythonObject,
                     caller: String, context: PythonObject) raises -> PythonObject:
    """`_set_wise_labels`."""
    var averages = Python.tuple(PythonObject(None), PythonObject("micro"), PythonObject("macro"),
                                PythonObject("weighted"), PythonObject("samples"), PythonObject("binary"))
    if not py_contains(averages, average):
        raise Error("average has to be one of (None, 'micro', 'macro', 'weighted', 'samples', 'binary')")
    if mx_is_str(average) and String(py=average) == "samples":
        raise Error("NotImplementedError: mojolearn " + caller + ": average='samples' applies to multilabel "
                    + "targets, which are NOT IMPLEMENTED (metrics/NOT_IMPLEMENTED.tsv)")
    if mx_is_str(average) and String(py=average) == "binary":
        if mx_len(pair.present) > 2:
            raise Error("Target is multiclass but average='binary'. Please choose another "
                        + "average setting, one of [None, 'micro', 'macro', 'weighted'].")
        var listed = mx_list_labels(Python.list(pos_label), "pos_label", False, context)
        if listed[1] != pair.kind:
            raise Error("pos_label must use the same type as the targets")
        var value = listed[0][0]
        if not py_contains(pair.present, value) and mx_len(pair.present) >= 2:
            raise Error("pos_label=" + family_str(pos_label) + " is not a valid label. It should be one of "
                        + family_str(pair.present))
        return Python.list(value)
    if not py_contains(Python.tuple(PythonObject(None), PythonObject(1)), pos_label):
        mx_warn("Note that pos_label (set to " + family_repr(pos_label) + ") is ignored when average != 'binary' (got "
                + family_repr(average) + "). You may use labels=[pos_label] to specify a single positive class.",
                mx_b().UserWarning, 2, context)
    if labels is not None:
        return mx_selected(labels, pair.kind, pair.present, context)
    return mx_list(pair.present)


def _check_beta(beta: PythonObject, context: PythonObject) raises -> Float64:
    if mx_is_bool(beta) or not mx_is_real(beta, context) or not mx_truthy(beta >= PythonObject(0)):
        raise Error("beta should be >=0 in the F-beta score")
    return mx_float(beta, context)


def _fmode(fb: Float64) -> Int:
    return 0 if mx_isinf(fb) else (1 if fb == 0 else 2)


def _prf_warn(bad: Int, warn_for: PythonObject, zero_division: PythonObject, context: PythonObject) raises:
    if not mx_is_str(zero_division):
        return
    var bits: List[Int] = [1, 2, 4]
    var whats: List[String] = ["precision", "recall", "f-score"]
    var names: List[String] = ["Precision", "Recall", "F-score"]
    for i in range(3):  # small-loop(3: the three metric names): fixed
        if (bad & bits[i]) != 0 and py_contains(warn_for, PythonObject(whats[i])):
            mx_undefined(names[i] + " is ill-defined and being set to 0.0 in labels with no predicted/true "
                         + "samples. Use `zero_division` parameter to control this behavior.", context)


def _prf_pack(head: _ClsHead, at: Int, arrays: _ClsArrays, average: PythonObject) raises -> PythonObject:
    """The answer of one set-wise epilogue (head words at `at`): the per-label
    arrays, or the scalars."""
    if average is None:
        return Python.tuple(arrays.p, arrays.r, arrays.f, arrays.support)
    return Python.tuple(PythonObject(head.f64(at + 2)), PythonObject(head.f64(at + 4)),
                        PythonObject(head.f64(at + 6)), PythonObject(None))


def _prfs(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """precision_recall_fscore_support; args = (y_true, y_pred, beta, labels,
    pos_label, average, warn_for, sample_weight, zero_division, mode)."""
    var caller = String("precision_recall_fscore_support")
    var fb = _check_beta(args[2], context)
    _ = mx_zero_division_value(args[8], context)
    var d = mx_resident_pair(args[0], args[1], args[7], args[9], caller, args, 7, context)
    var average = args[5]
    var chosen = _set_wise_labels(d.pair, average, args[3], args[4], caller, context)
    var order = mx_label_order(chosen, d.pair.present)
    var k = mx_len(chosen)
    var prog = _cls_pins(d, order, context)
    var arrays = _ClsArrays()
    if average is None:
        arrays = _ClsArrays(k, d.pair.w is not None, context)
    var head = _ClsHead()
    _cls_run(CLS_PRFS, prog, d.pair.true.n, mx_len(order), k, _epi_avg(average), _epi_zd(args[8], context),
             _fmode(fb), fb * fb, 0, args[9], context, head, _cls_at(arrays.p), _cls_at(arrays.r),
             _cls_at(arrays.f), _cls_at(arrays.support))
    d.close()  # the device codes outlive the run above
    _prf_warn(head.i32(0), args[6], args[8], context)
    return _prf_pack(head, 0, arrays, average)


def _fbeta(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """fbeta_score: precision_recall_fscore_support's F with warn_for=("f-score",);
    args = (y_true, y_pred, beta, labels, pos_label, average, sample_weight, zero_division, mode)."""
    var full = Python.tuple(args[0], args[1], args[2], args[3], args[4], args[5],
                            Python.tuple(PythonObject("f-score")), args[6], args[7], args[8])
    return _prfs(full, context)[2]


def _jaccard(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, labels, pos_label, average, sample_weight, zero_division, mode)."""
    var caller = String("jaccard_score")
    _ = mx_zero_division_value(args[6], context)
    var d = mx_resident_pair(args[0], args[1], args[5], args[7], caller, args, 5, context)
    var average = args[4]
    var chosen = _set_wise_labels(d.pair, average, args[2], args[3], caller, context)
    var k = mx_len(chosen)
    var order = mx_label_order(chosen, d.pair.present)
    var prog = _cls_pins(d, order, context)
    var scores = PythonObject(None)
    if average is None:
        scores = family_array(Python.tuple(PythonObject(k)), "<f8", context)
    var head = _ClsHead()
    _cls_run(CLS_JACCARD, prog, d.pair.true.n, mx_len(order), k, _epi_avg(average), _epi_zd(args[6], context), 0,
             0.0, 0, args[7], context, head, _cls_at(scores), 0, 0, 0)
    d.close()  # the device codes outlive the run above
    if head.i32(0) != 0 and mx_is_str(args[6]):
        mx_undefined("Jaccard is ill-defined and being set to 0.0 in labels with no true or "
                     + "predicted samples. Use `zero_division` parameter to control this behavior.", context)
    if average is None:
        return scores
    return PythonObject(head.f64(2))


def _balanced_accuracy(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, sample_weight, adjusted, mode)."""
    var d = mx_resident_pair(args[0], args[1], args[2], args[4], "balanced_accuracy_score", args, 2, context)
    var present = d.pair.present
    var L = mx_len(present)
    var prog = _cls_pins(d, present, context)
    var head = _ClsHead()
    _cls_run(CLS_BALANCED, prog, d.pair.true.n, L, L, 0, 1 if mx_truthy(args[3]) else 0, 0, 0.0, 0, args[4],
             context, head, 0, 0, 0, 0)
    d.close()  # the device codes outlive the run above
    if head.i32(1) != L:
        mx_warn("y_pred contains classes not in y_true", mx_b().UserWarning, 2, context)
    return PythonObject(head.f64(2))


def _matthews(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, sample_weight, mode)."""
    var d = mx_resident_pair(args[0], args[1], args[2], args[3], "matthews_corrcoef", args, 2, context)
    var present = d.pair.present
    var L = mx_len(present)
    var prog = _cls_pins(d, present, context)
    var head = _ClsHead()
    _cls_run(CLS_MCC, prog, d.pair.true.n, L, L, 0, 0, 0, 0.0, 0, args[3], context, head, 0, 0, 0, 0)
    d.close()  # the device codes outlive the run above
    if head.i32(0) != 0:
        raise Error("math domain error")
    return PythonObject(head.f64(2))


def _mlcm(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, sample_weight, labels, samplewise, mode)."""
    if mx_truthy(args[4]):
        raise Error("NotImplementedError: mojolearn multilabel_confusion_matrix: samplewise=True applies to "
                    + "multilabel targets, which are NOT IMPLEMENTED")
    var d = mx_resident_pair(args[0], args[1], args[2], args[5], "multilabel_confusion_matrix", args, 2, context)
    var present = d.pair.present
    var chosen = mx_list(present) if args[3] is None else mx_selected(args[3], d.pair.kind, present, context)
    var k = mx_len(chosen)
    var order = mx_label_order(chosen, present)
    var prog = _cls_pins(d, order, context)
    var shape = Python.tuple(PythonObject(k), PythonObject(2), PythonObject(2))
    var matrix = family_array(shape, "<f8" if d.pair.w is not None else "<i8", context)
    var head = _ClsHead()
    _cls_run(CLS_MLCM, prog, d.pair.true.n, mx_len(order), k, 0, 0, 0, 0.0, 0, args[5], context, head,
             _cls_at(matrix), 0, 0, 0)
    d.close()  # the device codes outlive the run above
    return matrix


def _cm_count(args: PythonObject, caller: String, context: PythonObject) raises -> Tuple[_ClsHead, Bool]:
    """`_cm_count`; args = (y_true, y_pred, sample_weight, ...): the COUNT
    tail's 11 words and whether it is weighted."""
    var mode = args[mx_len(args) - 1]
    var d = mx_resident_pair(args[0], args[1], args[2], mode, caller, args, 2, context)
    var present = d.pair.present
    var L = mx_len(present)
    var weighted = d.pair.w is not None
    var prog = _cls_pins(d, present, context)
    var head = _ClsHead()
    _cls_run(CLS_COUNT, prog, d.pair.true.n, L, L, 0, 0, 0, 0.0, 0, mode, context, head, 0, 0, 0, 0)
    d.close()  # the device codes outlive the run above
    return (head^, weighted)


def _hamming(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, sample_weight, mode)."""
    var r = _cm_count(args, "hamming_loss", context)
    if r[0].i32(0) != 0:
        mx_zero_division("float division by zero")
    return PythonObject(r[0].f64(6))


def _zero_one(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, sample_weight, normalize, mode)."""
    if not mx_is_bool(args[3]):
        raise Error("normalize must be a bool")
    var r = _cm_count(args, "zero_one_loss", context)
    if mx_truthy(args[3]):
        if r[0].i32(0) != 0:
            mx_zero_division("float division by zero" if r[1] else "division by zero")
        return PythonObject(r[0].f64(6))
    if r[1]:
        return PythonObject(r[0].f64(4))
    return PythonObject(r[0].i32(10))


# ---------------------------------------------------------------- the confusion matrix


# Lane mf-score8: `MxConf` and `_confusion` went with their last callers (`_kappa`, `_likelihood_ratios`:
# bindings/mcls_classify_run.mojo `kappa_stages`, `clr_stages`).


def _kappa(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y1, y2, labels, weights, sample_weight, replace_undefined_by, mode)."""
    var weights = args[3]
    var wm: Int
    if weights is None:
        wm = 0
    elif mx_is_str(weights) and String(py=weights) == "linear":
        wm = 1
    elif mx_is_str(weights) and String(py=weights) == "quadratic":
        wm = 2
    else:
        raise Error("weights must be None, 'linear' or 'quadratic'")
    var d = mx_resident_pair(args[0], args[1], args[4], args[6], "cohen_kappa_score", args, 4, context)
    var chosen = mx_selected(args[2], d.pair.kind, d.pair.present, context)
    if mx_len(py_call(mx_set(chosen).intersection, d.pair.true.classes)) == 0:
        raise Error("At least one label in `labels` must be present in `y1` (even though "
                    + "`cohen_kappa_score` is otherwise agnostic to the order of `y1` and `y2`).")
    var k = mx_len(chosen)
    # kappa_stages' label cap, refused here before any input is opened (it
    # was raised while the program was built, before the run's uploads).
    if k > 4096:
        raise Error("mojolearn metrics: at most 4096 labels in a confusion matrix")
    # The program is bindings/mcls_classify_run.mojo `kappa_stages` (lane
    # mf-score8, ONE BODY with the search scorers), built and run by the entry
    # core/metrics_cls_entry.mojo; its pins in its input order (the true and
    # predicted codes in `chosen`'s order, then the weights). Host codes are
    # never kept resident (lane vdf-xm-wire2); a resident side is mapped on
    # the device and read in place (lane vdf-xm-wire4).
    var prog = _cls_pins(d, chosen, context)
    var head = _ClsHead()
    _cls_run(CLS_KAPPA, prog, d.pair.true.n, k, k, 0, 0, 0, 0.0, wm, args[6], context, head, 0, 0, 0, 0)
    d.close()  # the device codes outlive the run above
    var flags = head.i32(0)
    if flags & 1:
        mx_undefined("`y2` contains no labels that are present in both `y1` and `labels`.", context)
        return args[5]
    if flags & 2:
        mx_undefined("`y1`, `y2` and `labels` have only one label in common.", context)
        return args[5]
    return PythonObject(head.f64(2))


def _rub_ok(value: PythonObject, low: Float64, high: Float64, context: PythonObject) raises -> Bool:
    """`isinstance(v, Real)` and (low <= v <= high or v is NaN)."""
    if not mx_is_real(value, context):
        return False
    var v = mx_float(value, context)
    return (low <= v and v <= high) or mx_isnan(v)


def _likelihood_ratios(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_pred, labels, sample_weight, replace_undefined_by, mode)."""
    var b = mx_b()
    var d = mx_resident_pair(args[0], args[1], args[3], args[5], "class_likelihood_ratios", args, 3, context)
    var present = d.pair.present
    if mx_len(present) > 2:
        raise Error("class_likelihood_ratios only supports binary classification problems, "
                    + "got targets of type: multiclass")
    var rub = args[4]
    var is_dict = False
    if mx_is_real(rub, context) and not mx_is_bool(rub) and mx_float(rub, context) == 1.0:
        rub = Python.dict()
        py_setitem(rub, "LR+", PythonObject(1.0))
        py_setitem(rub, "LR-", PythonObject(1.0))
    if _is_dict(rub):
        is_dict = True
        var keys = mx_set(Python.list(PythonObject("LR+"), PythonObject("LR-")))
        var pos = py_call(rub.get, PythonObject("LR+"))
        var neg = py_call(rub.get, PythonObject("LR-"))
        if (not mx_eq(mx_set(rub), keys) or not _rub_ok(pos, 1.0, mx_inf(), context)
                or not _rub_ok(neg, 0.0, 1.0, context)):
            raise Error("The dictionary passed as `replace_undefined_by` needs to be in the form "
                        + "`{'LR+': `value_1`, 'LR-': `value_2`}`")
    elif not (_is_float(rub) and mx_isnan(mx_float(rub, context))):
        raise Error("replace_undefined_by must be np.nan, 1.0 or a dict")
    var chosen = mx_list(present) if args[2] is None else mx_selected(args[2], d.pair.kind, present, context)
    if mx_len(chosen) == 1:
        chosen = mx_label_order(chosen, present)
    var k = mx_len(chosen)
    if k > 4096:
        raise Error("mojolearn metrics: at most 4096 labels in a confusion matrix")
    if k != 2:
        raise Error("class_likelihood_ratios needs a 2 x 2 confusion matrix")
    # The program is bindings/mcls_classify_run.mojo `clr_stages` (lane
    # mf-score8, ONE BODY with the search scorers), built and run by the entry
    # core/metrics_cls_entry.mojo; its pins in its input order. Host codes are
    # never kept resident (lane vdf-xm-wire2); a resident side is mapped on
    # the device and read in place (lane vdf-xm-wire4).
    var prog = _cls_pins(d, chosen, context)
    var head = _ClsHead()
    _cls_run(CLS_CLR, prog, d.pair.true.n, k, k, 0, 0, 0, 0.0, 0, args[5], context, head, 0, 0, 0, 0)
    d.close()  # the device codes outlive the run above
    var flags = head.i32(0)
    # positive_likelihood_ratio / negative_likelihood_ratio (lane mf-score8,
    # python/mojolearn/_expansion_metrics.py): the scorers' metrics, one
    # ratio of the same call (args[6] picks it)
    var pick = Int(py=args[6]) if mx_len(args) > 6 else -1
    if flags & 1:
        mx_undefined("No samples of the positive class are present in `y_true`.", context)
        if pick >= 0:
            return PythonObject(mx_nan())
        return Python.tuple(PythonObject(mx_nan()), PythonObject(mx_nan()))
    var lr_pos = PythonObject(head.f64(2))
    var lr_neg = PythonObject(head.f64(4))
    if flags & 2:
        mx_undefined("`positive_likelihood_ratio` is ill-defined and set to `np.nan`.", context)
        lr_pos = rub[PythonObject("LR+")] if is_dict else rub
    if flags & 4:
        mx_undefined("`negative_likelihood_ratio` is ill-defined and set to `np.nan`.", context)
        lr_neg = rub[PythonObject("LR-")] if is_dict else rub
    if pick == 0:
        return py_call(b.float, lr_pos)
    if pick == 1:
        return py_call(b.float, lr_neg)
    return Python.tuple(py_call(b.float, lr_pos), py_call(b.float, lr_neg))


def _is_dict(value: PythonObject) raises -> Bool:
    return Bool(py=py_call(mx_b().isinstance, value, mx_b().dict))


def _is_float(value: PythonObject) raises -> Bool:
    return Bool(py=py_call(mx_b().isinstance, value, mx_b().float))


# ---------------------------------------------------------------- classification_report


def _report(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """classification_report; args = (y_true, y_pred, labels, target_names,
    sample_weight, digits, output_dict, zero_division, mode)."""
    var b = mx_b()
    var labels = args[2]
    var target_names = args[3]
    var digits = args[5]
    var zero_division = args[7]
    var mode = args[8]
    # a resident side is encoded on the device (lane vdf-xm-wire4): its
    # classes back once, its codes kept in a slot for the program below
    var dt = metric_resident_labels(args[0], mode, "classification_report", context)
    var t0 = mx_resident_lab(dt, args[0], "y_true", context)
    var dp = metric_resident_labels(args[1], mode, "classification_report", context)
    var p0 = mx_resident_lab(dp, args[1], "y_pred", context)
    var present = mx_union_sorted(t0.classes, p0.classes)
    var labels_given = labels is not None
    var chosen = metric_flatten(labels, context) if labels_given else present
    if target_names is not None:
        target_names = metric_flatten(target_names, context)
    var micro_is_accuracy = not labels_given or Bool(py=py_call(mx_set(chosen).issuperset, present))
    if target_names is not None and mx_len(target_names) != mx_len(chosen):
        raise Error("Number of classes, " + String(mx_len(chosen)) + ", does not match size of target_names, "
                    + String(mx_len(target_names)) + ". Try specifying the labels parameter")
    var names = mx_str_list(target_names) if target_names is not None else mx_str_list(chosen)
    var headers = Python.list(PythonObject("precision"), PythonObject("recall"), PythonObject("f1-score"),
                              PythonObject("support"))
    # precision_recall_fscore_support(labels=chosen, average=...) four
    # times over one encoded pair: one program, the four epilogues
    var caller = String("precision_recall_fscore_support")
    _ = mx_zero_division_value(zero_division, context)
    # p3-labels-metrics: the pair reuses t0 / p0 (they were encoded twice).
    var d = mx_resident_pair_of(dt^, dp^, t0.copy(), p0.copy(), args[0], args[1], args[4], caller, args, 4, context)
    var sel = _set_wise_labels(d.pair, PythonObject(None), chosen, PythonObject(1), caller, context)
    var order = mx_label_order(sel, d.pair.present)
    var k = mx_len(sel)
    var zd = _epi_zd(zero_division, context)
    # One program (bindings/mcls_classify_run.mojo `cls_request_run`
    # CLS_REPORT, built and run by the entry core/metrics_cls_entry.mojo): the
    # sums, the four set-wise epilogues (AVG 0..3) and the support total
    # (p3-labels-metrics: staged in this program over the support words).
    var prog = _cls_pins(d, order, context)
    var weighted = d.pair.w is not None
    var arrays = _ClsArrays(k, weighted, context)
    var head = _ClsHead()
    _cls_run(CLS_REPORT, prog, d.pair.true.n, mx_len(order), k, 0, zd, 2, 1.0, 0, mode, context, head,
             _cls_at(arrays.p), _cls_at(arrays.r), _cls_at(arrays.f), _cls_at(arrays.support))
    d.close()  # the device codes outlive the run above
    var all_for = Python.tuple(PythonObject("precision"), PythonObject("recall"), PythonObject("f-score"))
    _prf_warn(head.i32(0), all_for, zero_division, context)
    var per = _prf_pack(head, 0, arrays, PythonObject(None))
    var rows = mx_list(py_call(b.zip, names, metric_flatten(per[0], context), metric_flatten(per[1], context),
                               metric_flatten(per[2], context), metric_flatten(per[3], context)))
    var report = Python.dict()
    var n_rows = mx_len(rows)
    for i in range(n_rows):  # driver-loop: over the report's label rows
        var row = rows[i]
        py_setitem(report, row[0], py_call(b.dict, py_call(b.zip, headers,
                   Python.tuple(row[1], row[2], row[3], row[4]))))
    var total = PythonObject(head.f64(32)) if weighted else PythonObject(head.i64(32))
    if micro_is_accuracy:
        _prf_warn(head.i32(8), all_for, zero_division, context)
        var nk = metrics_keys()
        py_setitem(report, nk[].k_accuracy, PythonObject(head.f64(8 + 2)))
    var avg_names = Python.list()
    var avg_slots = List[Int]()
    if not micro_is_accuracy:
        _ = py_call(avg_names.append, PythonObject("micro avg"))
        avg_slots.append(1)
    _ = py_call(avg_names.append, PythonObject("macro avg"))
    avg_slots.append(2)
    _ = py_call(avg_names.append, PythonObject("weighted avg"))
    avg_slots.append(3)
    var avg_rows = Python.list()
    for i in range(len(avg_slots)):  # small-loop(3: the report's average rows): at most three
        var eo = 8 * avg_slots[i]
        _prf_warn(head.i32(eo), all_for, zero_division, context)
        var a = PythonObject(head.f64(eo + 2))
        var r = PythonObject(head.f64(eo + 4))
        var f = PythonObject(head.f64(eo + 6))
        py_setitem(report, avg_names[i], py_call(b.dict, py_call(b.zip, headers, Python.tuple(a, r, f, total))))
        _ = py_call(avg_rows.append, Python.tuple(avg_names[i], a, r, f, total))
    if mx_truthy(args[6]):
        return report
    var widths = mx_list(py_call(b.map, b.len, names)) + Python.list(PythonObject(12), digits)
    var width = py_call(b.max, widths)
    var head_fmt = PythonObject("{:>{width}s}  {:>9} {:>9} {:>9} {:>9}")
    var out = family_call_kw(mx_attr(head_fmt, "format"), _fmt_kw(width, PythonObject(None)), PythonObject(""), headers[0],
                             headers[1], headers[2], headers[3]) + PythonObject("\n\n")
    var row_fmt = PythonObject("{:>{width}s}  {:>9.{digits}f} {:>9.{digits}f} {:>9.{digits}f} {:>9}\n")
    for i in range(n_rows):  # driver-loop: over the report's label rows
        var row = rows[i]
        out = out + family_call_kw(mx_attr(row_fmt, "format"), _fmt_kw(width, digits), row[0], row[1], row[2], row[3], row[4])
    out = out + PythonObject("\n")
    if micro_is_accuracy:
        var nk = metrics_keys()
        var acc_fmt = PythonObject("{:>{width}s}  {:>9.{digits}} {:>9.{digits}} {:>9.{digits}f} {:>9}\n")
        out = out + family_call_kw(mx_attr(acc_fmt, "format"), _fmt_kw(width, digits), PythonObject("accuracy"), PythonObject(""),
                                   PythonObject(""), py_item(report, nk[].k_accuracy), total)
    for i in range(mx_len(avg_rows)):  # small-loop(3: the report's average rows): at most three
        var row = avg_rows[i]
        out = out + family_call_kw(mx_attr(row_fmt, "format"), _fmt_kw(width, digits), row[0], row[1], row[2], row[3], row[4])
    return out


def _fmt_kw(width: PythonObject, digits: PythonObject) raises -> PythonObject:
    var keywords = Python.dict()
    var nk = metrics_keys()
    py_setitem(keywords, nk[].k_width, width)
    if digits is not None:
        py_setitem(keywords, nk[].k_digits, digits)
    return keywords


def metrics_exp_cls_operation(operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The classification metrics; each shell passes its arguments in its
    signature's order (see python/mojolearn/_expansion_metrics.py)."""
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_PRFS:
        return _prfs(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_FBETA:
        return _fbeta(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_JACCARD:
        return _jaccard(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_BALANCED_ACCURACY:
        return _balanced_accuracy(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_MATTHEWS:
        return _matthews(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_MLCM:
        return _mlcm(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_HAMMING:
        return _hamming(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_ZERO_ONE:
        return _zero_one(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_KAPPA:
        return _kappa(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_LIKELIHOOD_RATIOS:
        return _likelihood_ratios(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_CLS_REPORT:
        return _report(args, context)
    raise Error("RuntimeError: unknown classification metric " + String(operation))
