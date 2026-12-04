# SPDX-License-Identifier: Apache-2.0
# The probability, hinge and ranking metrics of
# python/mojolearn/_expansion_metrics.py, one native call each:
# brier_score_loss, d2_log_loss_score, d2_brier_score, hinge_loss,
# dcg_score, ndcg_score, coverage_error,
# label_ranking_average_precision_score and label_ranking_loss.
#
# This owner is the Python `_proba` / `_put_proba`, `_row_fold` /
# `_row_mean`, `_relevance` / `_relevance_put` and `_dcg_table`: the same
# refusals, then the same x_metrics PROGRAM (arena layout, stage records,
# parameter words, order), run by the shared program runner, and the same
# flag checks after the run. Same kernels: the bits do not move.
#
# Every name is UNPACK -> entry -> PACK (lane typed-core-L8, wave 4c): the
# entry core/metrics_rank_entry.mojo builds and runs the same program and its
# post-run checks (bindings/metrics_exp_rank_run.mojo `rank_request_run`).
from bindings.operation_names_mexp import (
    MEXP_OPN_FAMILY_MEXP_RANK_BRIER,
    MEXP_OPN_FAMILY_MEXP_RANK_COVERAGE,
    MEXP_OPN_FAMILY_MEXP_RANK_D2_BRIER,
    MEXP_OPN_FAMILY_MEXP_RANK_D2_LOG_LOSS,
    MEXP_OPN_FAMILY_MEXP_RANK_DCG,
    MEXP_OPN_FAMILY_MEXP_RANK_HINGE,
    MEXP_OPN_FAMILY_MEXP_RANK_LOSS,
    MEXP_OPN_FAMILY_MEXP_RANK_LRAP,
    MEXP_OPN_FAMILY_MEXP_RANK_NDCG,
)
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.py_balanced import py_call, py_contains
from bindings.family_common_unpack import FAMILY_F32P, family_str
from bindings.classical_arrays_door import classical_address
from core.host_finite_scan import host_all_finite_f32
from bindings.metrics_exp_common_run import mx_nan
from bindings.metrics_exp_rank_run import (
    ProbaShape, RK_BRIER, RK_D2_LOG, RK_D2_BRIER, RK_HINGE, RK_DCG, RK_NDCG, RK_COVERAGE, RK_LRAP, RK_RANKLOSS,
)
from bindings.metrics_program_door import MetricDoorProg, metric_entry_open
from core.metrics_rank_entry import (
    metrics_rank_entry_v1, METRICS_RANK_OP_ADMITTED, METRICS_RANK_ADDRESSES, METRICS_RANK_INTS, METRICS_RANK_FLOATS,
    METRICS_RANK_FLAG_RANGES, METRICS_RANK_FLAG_OUTPUT_RANGES, METRICS_RANK_FLAG_STORE, METRICS_RANK_FLAG_CODES_ADMITTED,
    METRICS_RANK_FLAG_VALUES_ADMITTED,
)
from core.entry_table import EntryRef
from bindings.arena_prog_native_door import metric_entry_run
from bindings.metrics_exp_common_unpack import (
    MxLab, MxMat, mx_b, mx_len, mx_truthy, mx_is_str, mx_float, mx_zero_division, mx_undefined, mx_sorted, mx_list,
    mx_missing, mx_selected, mx_codes, mx_map_eq, mx_targets, mx_pos_label, mx_pos_label_ok, mx_scores, mx_weights,
    mx_f32_view, mx_shape_text,
)
from bindings.metric_resident_labels_door import MetricResidentLabels, metric_resident_labels
from bindings.metrics_exp_resident_labels_door import mx_resident_targets, mx_resident_codes

# TOMBSTONE: the Python-holding `_Proba` fields beside its shape, `_row_fold`, `_row_mean_stage`,
# `_proba_check` and the stage half of `_put_proba` / `_dcg_table` moved to the typed
# bindings/metrics_exp_rank_run.mojo 2026-11-12 by lane metric-programs-2; code recoverable at 4f5a5ae6d8.


def _pin_weights(mut prog: MetricDoorProg, w: PythonObject, args: PythonObject, w_arg: Int):
    """Pin the weights a typed fold declared as the plan's next input,
    admitted from `args[w_arg]` (a converted copy is never kept resident;
    lane vdf-xm-wire2)."""
    if w is not None:
        prog.pin_arg(w, args, w_arg)


# TOMBSTONE: `_row_mean`, `_dcg_table`'s table stage and every `metric_door_run` of this door (9 sites) deleted
# 2026-12-04 by lane typed-core-L8 (wave 4c): the entry core/metrics_rank_entry.mojo builds and runs the same
# programs (bindings/metrics_exp_rank_run.mojo `rank_request_run`); code recoverable at 354426d66b.


def _rank_run(program: Int, prog: MetricDoorProg, n: Int, k: Int, form: Int, option: Int, K: Int, base: Float64,
              mode: PythonObject, context: PythonObject) raises -> Float64:
    """UNPACK of the route and the pinned inputs (`metric_entry_open`, the
    reads `metric_door_run` made: the first input, the second unless hinge's
    zero codes, the weights when pinned), one entry call with the GIL
    released, the slots released. The score."""
    var pin = metric_entry_open(prog, mode, context)
    var call = pin.route.route.program
    # the encoders' codes and the admitted values (mx_scores / _relevance / mx_weights): no second scan
    var words = METRICS_RANK_FLAG_CODES_ADMITTED | METRICS_RANK_FLAG_VALUES_ADMITTED
    if pin.route.route.ranges:
        words |= METRICS_RANK_FLAG_RANGES
    if pin.route.route.output_ranges:
        words |= METRICS_RANK_FLAG_OUTPUT_RANGES
    if pin.route.route.store:
        words |= METRICS_RANK_FLAG_STORE
    var has_y = not (program == RK_HINGE and option != 0)
    var wi = 2 if has_y else 1
    var has_w = len(prog.pins) > wi
    var any_slot = len(pin.inputs.slots) > 0
    var score: Array[Float64, 1] = [0.0]
    var a: Array[Int, METRICS_RANK_ADDRESSES] = [
        pin.inputs.addresses[0], pin.inputs.addresses[1] if has_y else 0,
        pin.inputs.addresses[wi] if has_w else 0, Int(score.unsafe_ptr()), Int(MutPointer(to=call)),
    ]
    var q: Array[Int, METRICS_RANK_INTS] = [
        n, k, form, option, K, words,
        pin.inputs.slots[0] if any_slot else -1, pin.inputs.slots[1] if any_slot and has_y else -1,
        pin.inputs.slots[wi] if any_slot and has_w else -1,
    ]
    var f: Array[Float64, METRICS_RANK_FLOATS] = [base]
    _ = metric_entry_run(pin.inputs, EntryRef(metrics_rank_entry_v1, 0), program + METRICS_RANK_OP_ADMITTED,
                         Int(a.unsafe_ptr()), METRICS_RANK_ADDRESSES, Int(q.unsafe_ptr()), METRICS_RANK_INTS,
                         Int(f.unsafe_ptr()), METRICS_RANK_FLOATS)
    # The request words are addresses, not owners: keep them past the call.
    _ = a
    _ = q
    _ = f
    _ = call
    _ = pin^
    var value = score[0]
    _ = score
    return value


def _rank_dev_run(program: Int, prog: MetricDoorProg, n: Int, k: Int, form: Int, option: Int, mode: PythonObject,
                  mut dev: MetricResidentLabels, context: PythonObject) raises -> PythonObject:
    """`_rank_run` over device codes: the codes are freed after the run, and
    before a post-run refusal is raised (the old door freed them before its
    `proba_check`)."""
    var value = 0.0
    try:
        value = _rank_run(program, prog, n, k, form, option, 0, 0.0, mode, context)
    except error:
        dev.close()
        raise error
    dev.close()  # the device codes outlive the run above
    return PythonObject(value)


# ---------------------------------------------------------------- probabilities


struct _Proba(Movable):
    """`_proba`'s answer: the typed shape and the two arrays the program
    reads (the door's pins: the probabilities, then the codes). `slot`:
    the codes' device slot when y_true was encoded on the device (lane
    vdf-xm-wire3; `codes` is then None), else -1."""
    var codes: PythonObject
    var slot: Int
    var a: PythonObject
    var shape: ProbaShape

    def __init__(out self, codes: PythonObject, slot: Int, a: PythonObject, shape: ProbaShape):
        self.codes = codes
        self.slot = slot
        self.a = a
        self.shape = shape

    def pin_codes(self, mut prog: MetricDoorProg, owner: PythonObject):
        """The codes input of the program: the device slot read in place, or
        this call's host codes (a temporary, never kept resident)."""
        if self.slot >= 0:
            prog.pin_resident(owner, self.slot)
        else:
            prog.pin(self.codes, False)


def _proba(y_true: PythonObject, y_proba: PythonObject, labels: PythonObject, pos_label: PythonObject,
           caller: String, mut dev: MetricResidentLabels, context: PythonObject) raises -> _Proba:
    var true = mx_resident_targets(dev, y_true, caller, context)
    var present = true.classes
    var n = true.n
    var got = mx_f32_view(y_proba, "y_proba", context)
    var view = got[0]
    # float64 is converted once by the shared admission cast below (Andrew, 2026-11-27).
    if got[1] != "<f4" and got[1] != "<f8":
        raise Error("TypeError: mojolearn " + caller + ": y_proba must have dtype float32 or float64")
    var nd = Int(py=view.ndim)
    var rows = Int(py=view.shape[0]) if nd >= 1 else 0
    var binary = nd == 1 or (nd == 2 and Int(py=view.shape[1]) == 1)
    var codes = PythonObject(None)
    var slot = -1
    var k: Int
    if binary:
        if mx_len(present) > 2:
            raise Error("The type of the target inferred from y_true is multiclass but should be binary "
                        + "according to the shape of y_prob.")
        var pos: PythonObject
        if pos_label is None:
            if mx_pos_label_ok(true.kind, present):
                pos = PythonObject(1)
            else:
                pos = present[mx_len(present) - 1]
        else:
            pos = mx_pos_label(pos_label, true.kind, present, caller, context)
        if dev.live():
            slot = dev.equal(pos, context)
        else:
            codes = mx_map_eq(true, pos, context)
        k = 2
    else:
        var classes = present if labels is None else mx_selected(labels, true.kind, present, context)
        if labels is not None and mx_missing(present, classes):
            raise Error("y_true contains values not belonging to the passed labels")
        classes = mx_sorted(classes)
        k = Int(py=view.shape[1])
        if mx_len(classes) != k:
            raise Error("y_true and y_proba contain different number of classes: " + String(mx_len(classes))
                        + " vs " + String(k))
        var got = mx_resident_codes(dev, true, classes, context)
        codes = got[0]
        slot = got[1]
    if rows != n:
        raise Error("y_true and y_proba have different numbers of rows")
    # the rank and emptiness refusals and the cast in one admission (family_view deleted)
    var a = admit_family(view, -1, "y_proba", context).array
    return _Proba(codes, slot, a, ProbaShape(n, k, binary))


def _brier(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_proba, sample_weight, pos_label, labels, scale_by_half, mode)."""
    var caller = String("brier_score_loss")
    var dev = metric_resident_labels(args[0], args[6], caller, context)  # lane vdf-xm-wire3
    var p = _proba(args[0], args[1], args[4], args[3], caller, dev, context)
    var w = mx_weights(args[2], p.shape.n, caller, context)
    var sbh = args[5]
    var half: Bool
    if mx_is_str(sbh) and String(py=sbh) == "auto":
        half = p.shape.binary or p.shape.k < 3
    else:
        half = mx_truthy(sbh)
    var prog = MetricDoorProg()
    # the inputs of `brier_stages` (the probabilities, the codes, the
    # weights) pinned in that order; the entry builds the program
    prog.pin_arg(p.a, args, 1)
    p.pin_codes(prog, args[0])
    _pin_weights(prog, w, args, 2)
    return _rank_dev_run(RK_BRIER, prog, p.shape.n, p.shape.k, 1 if p.shape.binary else 0, 1 if half else 0,
                         args[6], dev, context)


def _d2_proba(args: PythonObject, caller: String, logloss: Bool, context: PythonObject) raises -> PythonObject:
    """d2_log_loss_score / d2_brier_score; args = (y_true, y_proba,
    sample_weight, labels, pos_label, mode)."""
    var dev = metric_resident_labels(args[0], args[5], caller, context)  # lane vdf-xm-wire3
    var p = _proba(args[0], args[1], args[3], args[4], caller, dev, context)
    if p.shape.n < 2:
        mx_undefined("D^2 score is not well-defined with less than two samples.", context)
        return PythonObject(mx_nan())
    var w = mx_weights(args[2], p.shape.n, caller, context)
    # the inputs of `d2_proba_stages` (the probabilities, the codes, the
    # weights) pinned in that order; the entry builds the program
    var prog = MetricDoorProg()
    prog.pin_arg(p.a, args, 1)
    p.pin_codes(prog, args[0])
    _pin_weights(prog, w, args, 2)
    return _rank_dev_run(RK_D2_LOG if logloss else RK_D2_BRIER, prog, p.shape.n, p.shape.k,
                         1 if p.shape.binary else 0, 0, args[5], dev, context)


def _hinge(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, pred_decision, labels, sample_weight, mode)."""
    var caller = String("hinge_loss")
    var labels = args[2]
    var dev = metric_resident_labels(args[0], args[4], caller, context)  # lane vdf-xm-wire3
    var true = mx_resident_targets(dev, args[0], caller, context)
    var n = true.n
    var uniq = true.classes if labels is None else mx_sorted(mx_selected(labels, true.kind, true.classes, context))
    var s = mx_scores(args[1], n, caller, -1, "pred_decision", context)
    var w = mx_weights(args[3], n, caller, context)
    var prog = MetricDoorProg()
    var nu = mx_len(uniq)
    if nu > 2:
        if s.ndim != 2:
            raise Error("The shape of pred_decision cannot be 1d array with a multiclass target.")
        if s.cols != nu:
            if labels is None:
                raise Error("Please include all labels in y_true or pass labels as third argument")
            raise Error("The shape of pred_decision is not consistent with the number of classes.")
        var codes = mx_resident_codes(dev, true, uniq, context)
        # the inputs of `hinge_stages` (the decision values, the codes, the
        # weights) pinned in that order; the entry builds the program
        prog.pin_arg(s.a, args, 1)
        if codes[1] >= 0:
            prog.pin_resident(args[0], codes[1])  # the device codes, read in place (lane vdf-xm-wire3)
        else:
            prog.pin(codes[0], False)
        _pin_weights(prog, w, args, 3)
        return _rank_dev_run(RK_HINGE, prog, n, s.cols, 1, 0, args[4], dev, context)
    if s.ndim == 2 and s.cols != 1:
        raise Error("pred_decision must be 1-D for a binary target")
    prog.pin_arg(s.a, args, 1)
    if nu == 2:
        if dev.live():
            prog.pin_resident(args[0], dev.equal(uniq[nu - 1], context))  # on the device (lane vdf-xm-wire3)
        else:
            prog.pin(mx_map_eq(true, uniq[nu - 1], context), False)
    # nu 1: all-zero codes, program-owned words (`hinge_stages(zero_codes)`)
    _pin_weights(prog, w, args, 3)
    return _rank_dev_run(RK_HINGE, prog, n, 1, 0, 1 if nu != 2 else 0, args[4], dev, context)


# ---------------------------------------------------------------- ranking


def _relevance(y_true: PythonObject, y_score: PythonObject, caller: String,
               context: PythonObject) raises -> Tuple[MxMat, MxMat]:
    """`_relevance`: y_true as a finite float32 (n, c) matrix and y_score."""
    var got = mx_f32_view(y_true, "y_true", context)
    var view = got[0]
    var nd = Int(py=view.ndim)
    if nd != 2:
        raise Error("mojolearn " + caller + ": y_true must be a 2-D (n_samples, n_labels) array")
    # the rank and emptiness refusals and the cast in one admission (family_view deleted)
    var y = admit_family(view, 2, "y_true", context).array
    var n = Int(py=view.shape[0])
    var c = Int(py=view.shape[1])
    if not host_all_finite_f32(FAMILY_F32P(unsafe_from_address=Int(py=classical_address(y))), n * c):
        raise Error("mojolearn " + caller + ": y_true must be finite")
    _ = y  # keep the Python object alive through the native calls above
    var s = mx_scores(y_score, n, caller, 2, "y_score", context)
    if s.cols != c:
        raise Error("y_true and y_score have different shape")
    return (MxMat(y, n, c, 2), s^)


def _dcg_base(log_base: PythonObject, context: PythonObject) raises -> Float64:
    """`_dcg_table`'s refusals: the log base the entry's table reads."""
    var b = mx_float(log_base, context)
    if not b > 0.0:
        raise Error("math domain error")
    if b == 1.0:
        mx_zero_division("float division by zero")
    return b


def _top_k_param(k: PythonObject) raises -> Int:
    return 0 if k is None else Int(py=py_call(mx_b().int, k))


def _dcg(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_score, k, log_base, sample_weight, ignore_ties, mode)."""
    var caller = String("dcg_score")
    var r = _relevance(args[0], args[1], caller, context)
    var n = r[0].rows
    var c = r[0].cols
    var w = mx_weights(args[4], n, caller, context)
    var base = _dcg_base(args[3], context)
    var ties = 1 if mx_truthy(args[5]) else 0
    var K = _top_k_param(args[2])
    var prog = MetricDoorProg()
    prog.pin_arg(r[1].a, args, 1)
    prog.pin_arg(r[0].a, args, 0)
    _pin_weights(prog, w, args, 4)
    return PythonObject(_rank_run(RK_DCG, prog, n, c, 0, ties, K, base, args[6], context))


def _ndcg(args: PythonObject, context: PythonObject) raises -> PythonObject:
    """args = (y_true, y_score, k, sample_weight, ignore_ties, mode)."""
    var caller = String("ndcg_score")
    var r = _relevance(args[0], args[1], caller, context)
    var n = r[0].rows
    var c = r[0].cols
    if c <= 1:
        raise Error("Computing NDCG is only meaningful when there is more than 1 document. Got "
                    + String(c) + " instead.")
    var w = mx_weights(args[3], n, caller, context)
    var K = _top_k_param(args[2])
    var ties = 1 if mx_truthy(args[4]) else 0
    var prog = MetricDoorProg()
    prog.pin_arg(r[1].a, args, 1)
    prog.pin_arg(r[0].a, args, 0)
    _pin_weights(prog, w, args, 3)
    # the negative-relevance refusal is the entry's, after the run, in its words
    return PythonObject(_rank_run(RK_NDCG, prog, n, c, 0, ties, K, 0.0, args[5], context))


def _label_ranking(args: PythonObject, program: Int, caller: String, context: PythonObject) raises -> PythonObject:
    """coverage_error / label_ranking_average_precision_score /
    label_ranking_loss; args = (y_true, y_score, sample_weight, mode)."""
    var r = _relevance(args[0], args[1], caller, context)
    var n = r[0].rows
    var c = r[0].cols
    var w = mx_weights(args[2], n, caller, context)
    var prog = MetricDoorProg()
    prog.pin_arg(r[1].a, args, 1)
    prog.pin_arg(r[0].a, args, 0)
    _pin_weights(prog, w, args, 2)
    # the indicator refusal is the entry's, after the run, in its words
    return PythonObject(_rank_run(program, prog, n, c, 0, 0, 0, 0.0, args[3], context))


def metrics_exp_rank_operation(operation: Int, args: PythonObject, context: PythonObject) raises -> PythonObject:
    """The probability, hinge and ranking metrics (argument orders: see
    python/mojolearn/_expansion_metrics.py)."""
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_BRIER:
        return _brier(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_D2_LOG_LOSS:
        return _d2_proba(args, "d2_log_loss_score", True, context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_D2_BRIER:
        return _d2_proba(args, "d2_brier_score", False, context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_HINGE:
        return _hinge(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_DCG:
        return _dcg(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_NDCG:
        return _ndcg(args, context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_COVERAGE:
        return _label_ranking(args, RK_COVERAGE, "coverage_error", context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_LRAP:
        return _label_ranking(args, RK_LRAP, "label_ranking_average_precision_score", context)
    if operation == MEXP_OPN_FAMILY_MEXP_RANK_LOSS:
        return _label_ranking(args, RK_RANKLOSS, "label_ranking_loss", context)
    raise Error("RuntimeError: unknown ranking metric " + String(operation))
