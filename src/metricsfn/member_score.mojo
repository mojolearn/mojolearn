# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SCORE THROUGH PREDICT AND A METRIC, IN CORE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C25;
lane AUDIT-READER: each metric is now THE PROGRAM THE PYTHON DOOR RUNS, so the C path's score has the door's bits on
the same column): the metric a Python `score` computes from its own `predict`, for an estimator whose member
publishes no MEMBER_OP_SCORE (core/member_host_door.mojo `_score_composed` runs PREDICT into a core buffer, then one
of these):

  member_score_accuracy(y_codes, pred_codes, n)   the fraction of equal class codes: an exact integer count over
                                                  n, so any fold gives the door's bits (a label the fit did not see
                                                  is code -1, which no prediction equals: scikit-learn's miss;
                                                  bindings/classical_labels_door.mojo:1826 `labels_score_from_codes`)
  member_score_r2_weighted(y, pred, rows, cols, w) "r2" and "r2_weighted": every regressor's R^2, one target or several
                                                  averaged uniformly, force_finite, float64 throughout (lane w974:
                                                  one target was a float32 number widened, its digits past the
                                                  seventh lost, several and "r2" took a float32 mean): two passes
                                                  over the rows, each summed by the one tree of
                                                  core/regression_sums.mojo. `wide`
                                                  reads float64 predictions, `each` scores every column of the
                                                  predictions against the one y (a boosted fit's stages)

VECTORS IN SLOTS (lane w1143): a negative y word names a slot, and then so do the predictions' and the weights' (0: none).

A score of a prediction that is in host memory is formed on the host of every column, in native float64 with
every product pinned: the same bits on every CPU. One that a search leaves on the device is scored there, by the same terms
and the same tree (metrics/impl/regression_errors.mojo `own_r2_score`, audit w1069a). The weighted accuracy runs the x_metrics program's host body
(x_metrics/descriptor_host.mojo `metrics_program_host_v1`).

Cost: one run per score call, never per row of a fit; the passes are split over the host's cores.
"""
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.labels_accuracy_plan import label_accuracy_plan
# the metric program entry (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build; once
# per score call)
from x_prep.seam_prep import seam_metrics_program_host
# lane w1143: y, the predictions and the weights in slots of the store (`_slots_value`)
from core.arena_prog_run import metric_slots_run
from core.entry_table import EntryRef, entry_ref_word
from core.fold_x_word import fold_x_slot
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from core.metric_codes import CLUSTER_OPERATION_COUNT
from core.metric_route import MetricKeptInputs
from metrics.mcls_multilabel_run import ml_count_run  # lane w1196: codes of several columns in slots
from metrics.metrics_cluster_table import cluster_slots_run
from metrics.slot_ops import MS_ACCURACY, MS_OWN_R2, MS_OWN_R2_W
from x_prep.seam_prep import seam_metrics_cluster_device, seam_metrics_program_device
from core.host_parallel import host_parallelize
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from checks.numerics import ftz
from core.d64_words import D64, dfrom_f32, dv, dw
from core.regression_sums import (
    SLAB_W, halved, host_fold_total, regression_weighed, score_quotient, score_squared, score_weight_check,
)
from std.math import nan

comptime _CHUNK = 4096
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def _slots_value(operation: Int, words: List[Int], sizes: List[Int]) raises -> Float64:
    """A score over vectors in slots of this library's store (lane w1143), each named by its word (core/fold_x_word.mojo):
    the device metrics' own entry (metrics/slot_entry_device.mojo MS_ACCURACY, MS_OWN_R2, MS_OWN_R2_W), whose bits are the
    host bodies' below. One float64 word home. Once per score call of a y in a slot (core/member_score_there.mojo)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error("RuntimeError: mojolearn core: a CPU library scores no vector in a device slot")
    else:
        var cluster = EntryRef(seam_metrics_cluster_device(),
                               entry_ref_word(MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR, CLUSTER_OPERATION_COUNT))
        var kept = MetricKeptInputs()
        for i in range(len(words)):  # small-loop(the inputs: two or three)
            kept.add(words[i], fold_x_slot(words[i]), List[Int32]())
        var values = List[Float64]()
        _ = cluster_slots_run(cluster, operation, kept, words, sizes, List[Float64](), List[Int](), values)
        return values[0]


def member_score_accuracy[CODE: DType = DType.int32](y_codes: Int, pred_codes: Int, n: Int) raises -> Float64:
    """The fraction of rows whose predicted code equals y's (module note): int32 words of y, and CODE words predicted. The
    count is an exact integer (fixed chunks of rows split over the host's cores, the partial counts added in chunk
    order), divided once in float64, as the door's count program divides it."""
    if n <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if y_codes < 0:
            return _slots_value(MS_ACCURACY, [y_codes, pred_codes], [n])
    var tasks = (n + _CHUNK - 1) // _CHUNK
    var counts = List[Int](length=tasks, fill=0)
    var hits = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var truth = _I32P(unsafe_from_address=y_codes)
    var codes = MutPointer[Scalar[CODE], MutUntrackedOrigin](unsafe_from_address=pred_codes)

    def task(worker: Int) {imm hits, imm truth, imm codes, imm n}:
        var begin = worker * _CHUNK
        var end = min(begin + _CHUNK, n)
        var count = 0
        for r in range(begin, end):
            if truth[unsafe_offset=r].cast[CODE]() == codes[unsafe_offset=r]:
                count += 1
        hits[unsafe_offset=worker] = count

    host_parallelize(task, tasks, 2 * n)
    var total = 0
    for worker in range(tasks):  # driver-loop: over the fixed chunks' partial counts
        total += counts[worker]
    _ = counts^
    return Float64(total) / Float64(n)


def member_score_accuracy_weighted(y_codes: Int, pred_codes: Int, n: Int, classes: Int,
                                   weights: Int, columns: Int = 1) raises -> Float64:
    """"accuracy" with sample_weight (lane PASS2-WIRE, afam2-g item 5): the door's `family_mcls_accuracy_fraction`
    weighted program (bindings/mcls_classify_door.mojo `mcls_accuracy_fraction`: `_Sums` and the COUNT tail), here as
    core/labels_accuracy_plan.mojo builds the same stages for the search scorers' weighted accuracy, on the x_metrics
    program image's host body. The weighted hit and total are the soft-binary64 sums of the WSUM leaf blocks and
    their fixed fold over ROWS (x_metrics/cm_epi.mojo `_wsum_leaf`, `_count`): they do not depend on the label set,
    so codes over the fit's `classes` (a y code outside them, a label the fit did not see, is code `classes`, which
    no prediction equals: scikit-learn's miss) give the door's bits. `weights`: n float32 words. A zero weight total
    raises as the door's division does. `columns` (lane w1196) above 1, of codes in slots alone: a row is right where every
    one of its codes is (the metrics' one accuracy of several labels, whose tail and weighted sums are this one's), by the
    weights, or, with 0 for them, each row once."""
    if n <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    var k = classes if classes > 0 else 0
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if y_codes < 0 and columns > 1:
            var kept = MetricKeptInputs()
            kept.add(y_codes, fold_x_slot(y_codes), List[Int32]())
            kept.add(pred_codes, fold_x_slot(pred_codes), List[Int32]())
            if weights != 0:
                kept.add(weights, fold_x_slot(weights), List[Int32]())
            var programs = MetricRoute(seam_metrics_program_device(), True, True, True)
            var said = ml_count_run(programs.with_kept(kept), True, y_codes, pred_codes, weights, n, columns, k + 1)
            _ = kept.active()  # read by the run above through its address
            return said.right_share
        if y_codes < 0:
            # (lane w1143: codes and weights in slots: the same plan on the device program; the caller said a label that the
            # fit did not see as the code `classes` already)
            var there = label_accuracy_plan(n, k + 1, True)
            var words: List[Int] = [y_codes, pred_codes, weights]
            var counts: List[Int] = [n, n, n]
            var slots: List[Int] = [fold_x_slot(y_codes), fold_x_slot(pred_codes), fold_x_slot(weights)]
            var said = metric_slots_run(MetricRoute(seam_metrics_program_device(), True, True, True), there.program, words,
                                        counts, slots)
            var share = said.f64(there.result_offset + 8)
            _ = there^
            return share
    var truth = List[Int32](unsafe_uninit_length=n)
    var dst = _I32P(unsafe_from_address=Int(truth.unsafe_ptr()))
    var src = _I32P(unsafe_from_address=y_codes)
    var tasks = (n + _CHUNK - 1) // _CHUNK

    def task(worker: Int) {imm dst, imm src, imm n, imm k}:
        var begin = worker * _CHUNK
        var end = min(begin + _CHUNK, n)
        for r in range(begin, end):
            var code = Int(src[unsafe_offset=r])
            dst[unsafe_offset=r] = Int32(code) if (code >= 0 and code < k) else Int32(k)

    host_parallelize(task, tasks, 2 * n)
    var plan = label_accuracy_plan(n, k + 1, True)
    var addresses: List[Int] = [Int(truth.unsafe_ptr()), pred_codes, weights]
    var sizes: List[Int] = [n, n, n]
    var route = MetricRoute(seam_metrics_program_host(), False, False)
    var arena = metric_inputs_run(route, plan.program, addresses, sizes)
    _ = len(truth)  # read by the run above through its address
    if arena.i32(plan.result_offset) != 0:
        raise Error("ZeroDivisionError: float division by zero")
    var value = arena.f64(plan.result_offset + 8)
    _ = plan^
    return value


def member_score_r2_weighted(y: Int, pred: Int, rows: Int, cols: Int, weights: Int, wide: Bool = False,
                             each: Int = 0) raises -> Float64:
    """R^2 (module note): `cols` float32 targets row-major and the predictions (float32, or float64 where
    `wide`), `weights` the float32 sample weights' address (0: none); the outputs' scores averaged uniformly.
    `each` (0: none): y is ONE target and every column of `pred` a whole prediction of it (the stages of a boosted
    fit); the score of each column is written there, float64 (y's mean and total are formed once), and 0 is answered."""
    if rows <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        if y < 0:  # (lane w1143: float32 targets, predictions and weights in slots, two rows at least)
            if weights != 0:
                return _slots_value(MS_OWN_R2_W, [y, pred, weights], [rows, cols])
            return _slots_value(MS_OWN_R2, [y, pred], [rows, cols])
    var values = List[Float64](length=max(cols, 1), fill=0.0)
    var values_at = each if each != 0 else Int(values.unsafe_ptr())
    var targets = 1 if each != 0 else cols
    if rows < 2:
        # one row has no variance to explain: scikit-learn's r2_score answers NaN, of finite numbers alone
        if wide:
            _r2_refuse[DType.float64](y, targets, pred, cols)
        else:
            _r2_refuse[DType.float32](y, targets, pred, cols)
        for j in range(cols):  # small-loop(the outputs of one score)
            _F64P(unsafe_from_address=values_at)[unsafe_offset=j] = nan[DType.float64]()
    elif wide:
        if weights != 0:
            _r2_columns[DType.float64, True](y, targets, pred, rows, cols, weights, values_at)
        else:
            _r2_columns[DType.float64, False](y, targets, pred, rows, cols, weights, values_at)
    elif weights != 0:
        _r2_columns[DType.float32, True](y, targets, pred, rows, cols, weights, values_at)
    else:
        _r2_columns[DType.float32, False](y, targets, pred, rows, cols, weights, values_at)
    if each != 0:
        return 0.0
    var total = 0.0
    for j in range(cols):  # small-loop(the outputs' scores, averaged uniformly)
        total += values[j]
    return total / Float64(max(cols, 1))


@always_inline
def _term[weighted: Bool](w: _F32P, r: Int, value: D64) -> Float64:
    """Row r's term, by its weight where `weighted`: a rounded product, never fused into the sum it goes to."""
    comptime if weighted:
        return dv(regression_weighed(value, w[unsafe_offset=r]))
    else:
        return dv(value)


@always_inline
def _prediction[pred_type: DType](pred: MutPointer[Scalar[pred_type], MutUntrackedOrigin], i: Int) -> D64:
    """The prediction at i in binary64: a float64 one as written, a float32 one as the device reads it."""
    comptime if pred_type == DType.float64:
        return dw(pred[unsafe_offset=i].cast[DType.float64]())
    else:
        return dfrom_f32(ftz(pred[unsafe_offset=i].cast[DType.float32]()))


def _r2_columns[pred_type: DType, weighted: Bool](y_at: Int, targets: Int, pred_at: Int, rows: Int, cols: Int,
                                                  weights_at: Int, values_at: Int) raises:
    """The R^2 of each of the `cols` columns of the predictions, float64 throughout: column j against column j of y, or
    against its one column (`targets` 1). Two passes over the rows: the weight total and y's means, then the residual and
    total sums of squares. The fold is the default metrics' own tree (core/regression_sums.mojo THE TREE: slabs of SLAB_W
    rows by halving, then their totals), a function of the number of rows alone: the bits of the device's form of this score
    (metrics/impl/regression_errors.mojo `own_r2_score`) and of every host however many cores share the slabs. A target with
    no variance scores 1 when its residual is 0, else 0."""
    var chunks = (rows + SLAB_W - 1) // SLAB_W
    var tasks = (rows + _CHUNK - 1) // _CHUNK  # (each whole slabs)
    comptime PER = _CHUNK // SLAB_W
    var width = targets + cols
    # by column, its slabs' totals: y's sums and the weight total, then y's totals and the residuals
    var parts = List[Float64](length=chunks * width, fill=0.0)
    var part = _F64P(unsafe_from_address=Int(parts.unsafe_ptr()))
    var y = _F32P(unsafe_from_address=y_at)
    var w = _F32P(unsafe_from_address=weights_at)  # read only where `weighted`

    def sums(task: Int) {imm part, imm chunks, imm y, imm w, imm targets, imm rows}:
        var slab = List[Float64](length=SLAB_W, fill=0.0)
        for c in range(task * PER, min((task + 1) * PER, chunks)):
            var begin = c * SLAB_W
            var held = min(SLAB_W, rows - begin)
            for k in range(targets):
                for t in range(held):
                    slab[t] = _term[weighted](w, begin + t, dfrom_f32(ftz(y[unsafe_offset=(begin + t) * targets + k])))
                for t in range(held, SLAB_W):
                    slab[t] = 0.0
                part[unsafe_offset=k * chunks + c] = halved(slab)
            comptime if weighted:
                for t in range(held):
                    slab[t] = dv(dfrom_f32(ftz(w[unsafe_offset=begin + t])))
                for t in range(held, SLAB_W):
                    slab[t] = 0.0
                part[unsafe_offset=targets * chunks + c] = halved(slab)

    host_parallelize(sums, tasks, 2 * rows * (targets + 1))
    var total_weight = Float64(rows)
    comptime if weighted:
        total_weight = host_fold_total(part.unsafe_offset(targets * chunks), chunks)
        score_weight_check(total_weight)
    var means = List[Float64](length=targets, fill=0.0)
    var mean = _F64P(unsafe_from_address=Int(means.unsafe_ptr()))
    for k in range(targets):  # small-loop(the targets of one score)
        mean[unsafe_offset=k] = host_fold_total(part.unsafe_offset(k * chunks), chunks) / total_weight
    var pred = MutPointer[Scalar[pred_type], MutUntrackedOrigin](unsafe_from_address=pred_at)

    def squares(task: Int) {imm part, imm chunks, imm y, imm w, imm mean, imm pred, imm targets, imm cols, imm rows}:
        var slab = List[Float64](length=SLAB_W, fill=0.0)
        for c in range(task * PER, min((task + 1) * PER, chunks)):
            var begin = c * SLAB_W
            var held = min(SLAB_W, rows - begin)
            for k in range(targets):
                var centre = dw(mean[unsafe_offset=k])
                for t in range(held):
                    slab[t] = _term[weighted](w, begin + t, score_squared(y[unsafe_offset=(begin + t) * targets + k], centre))
                for t in range(held, SLAB_W):
                    slab[t] = 0.0
                part[unsafe_offset=k * chunks + c] = halved(slab)
            for j in range(cols):
                var k = j if j < targets else 0
                for t in range(held):
                    var r = begin + t
                    slab[t] = _term[weighted](w, r, score_squared(y[unsafe_offset=r * targets + k],
                                                                  _prediction[pred_type](pred, r * cols + j)))
                for t in range(held, SLAB_W):
                    slab[t] = 0.0
                part[unsafe_offset=(targets + j) * chunks + c] = halved(slab)

    host_parallelize(squares, tasks, 4 * rows * width)
    var spreads = List[Float64](capacity=targets)
    for k in range(targets):  # small-loop(the targets of one score)
        spreads.append(host_fold_total(part.unsafe_offset(k * chunks), chunks))
    var values = _F64P(unsafe_from_address=values_at)
    var finite = True
    for j in range(cols):  # small-loop(the columns of one score)
        var total = spreads[j if j < targets else 0]
        var residual = host_fold_total(part.unsafe_offset((targets + j) * chunks), chunks)
        # a sum is finite only where every number that went into it is: the inputs need no scan of their own
        if residual - residual != 0.0 or total - total != 0.0:
            finite = False
        values[unsafe_offset=j] = score_quotient(residual, total)
    _ = len(parts)  # read through `part` and `mean` above
    _ = len(means)
    if not finite:
        # (finite float64 predictions whose squares overflow score minus infinity, as in NumPy)
        _r2_refuse[pred_type](y_at, rows * targets, pred_at, rows * cols)


def _r2_refuse[pred_type: DType](y_at: Int, y_count: Int, pred_at: Int, pred_count: Int) raises:
    """scikit-learn's refusal of a NaN or an infinity among the targets or the predictions, by the side that holds it. For a
    score of one row, and for one whose sums say that some number is not finite."""
    if not host_all_finite_f32(_F32P(unsafe_from_address=y_at), y_count):
        raise Error("ValueError: mojolearn score: y_true contains NaN or infinity")
    var whole: Bool
    comptime if pred_type == DType.float64:
        whole = host_all_finite_f64(_F64P(unsafe_from_address=pred_at), pred_count)
    else:
        whole = host_all_finite_f32(_F32P(unsafe_from_address=pred_at), pred_count)
    if not whole:
        raise Error("ValueError: mojolearn score: y_pred contains NaN or infinity")
