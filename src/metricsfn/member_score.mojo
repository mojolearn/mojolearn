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
                                                  over the rows, chunks of _CHUNK rows folded in chunk order. `wide`
                                                  reads float64 predictions, `each` scores every column of the
                                                  predictions against the one y (a boosted fit's stages)

A score reads a prediction that is in host memory, so it is formed on the host of every column, in native float64 with
every product pinned: the same bits on every CPU. The weighted accuracy runs the x_metrics program's host body
(x_metrics/descriptor_host.mojo `metrics_program_host_v1`).

Cost: one run per score call, never per row of a fit; the passes are split over the host's cores.
"""
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.labels_accuracy_plan import label_accuracy_plan
# the metric program entry (x_prep/seam_prep.mojo: inlined in the single library, the prep unit's in a split build; once
# per score call)
from x_prep.seam_prep import seam_metrics_program_host
from core.host_parallel import host_parallelize
from core.host_finite_scan import host_all_finite_f32, host_all_finite_f64
from checks.numerics import identical_mul64
from std.math import nan

comptime _CHUNK = 4096
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def member_score_accuracy(y_codes: Int, pred_codes: Int, n: Int) raises -> Float64:
    """The fraction of rows whose predicted code equals y's (module note): int32 words at the two addresses. The
    count is an exact integer (fixed chunks of rows split over the host's cores, the partial counts added in chunk
    order), divided once in float64, as the door's count program divides it."""
    if n <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    var tasks = (n + _CHUNK - 1) // _CHUNK
    var counts = List[Int](length=tasks, fill=0)
    var hits = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var truth = _I32P(unsafe_from_address=y_codes)
    var codes = _I32P(unsafe_from_address=pred_codes)

    def task(worker: Int) {imm hits, imm truth, imm codes, imm n}:
        var begin = worker * _CHUNK
        var end = min(begin + _CHUNK, n)
        var count = 0
        for r in range(begin, end):
            if truth[unsafe_offset=r] == codes[unsafe_offset=r]:
                count += 1
        hits[unsafe_offset=worker] = count

    host_parallelize(task, tasks, 2 * n)
    var total = 0
    for worker in range(tasks):  # driver-loop: over the fixed chunks' partial counts
        total += counts[worker]
    _ = counts^
    return Float64(total) / Float64(n)


def member_score_accuracy_weighted(y_codes: Int, pred_codes: Int, n: Int, classes: Int,
                                   weights: Int) raises -> Float64:
    """"accuracy" with sample_weight (lane PASS2-WIRE, afam2-g item 5): the door's `family_mcls_accuracy_fraction`
    weighted program (bindings/mcls_classify_door.mojo `mcls_accuracy_fraction`: `_Sums` and the COUNT tail), here as
    core/labels_accuracy_plan.mojo builds the same stages for the search scorers' weighted accuracy, on the x_metrics
    program image's host body. The weighted hit and total are the soft-binary64 sums of the WSUM leaf blocks and
    their fixed fold over ROWS (x_metrics/cm_epi.mojo `_wsum_leaf`, `_count`): they do not depend on the label set,
    so codes over the fit's `classes` (a y code outside them, a label the fit did not see, is code `classes`, which
    no prediction equals: scikit-learn's miss) give the door's bits. `weights`: n float32 words. A zero weight total
    raises as the door's division does."""
    if n <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    var k = classes if classes > 0 else 0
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
def _weighed[weighted: Bool](w: _F32P, r: Int, value: Float64) -> Float64:
    """Row r's term by its weight: a rounded product, never fused into the sum it goes to."""
    comptime if weighted:
        return identical_mul64(Float64(w[unsafe_offset=r]), value)
    else:
        return value


def _r2_columns[pred_type: DType, weighted: Bool](y_at: Int, targets: Int, pred_at: Int, rows: Int, cols: Int,
                                                  weights_at: Int, values_at: Int) raises:
    """The R^2 of each of the `cols` columns of the predictions, float64 throughout: column j against column j of y, or
    against its one column (`targets` 1). Two passes over the rows: the weight total and y's means, then the residual and
    total sums of squares. The fold is fixed: rows in order within chunks of _CHUNK, chunks in order, so the same bits on
    every host however many cores share the chunks. A target with no variance scores 1 when its residual is 0, else 0."""
    var tasks = (rows + _CHUNK - 1) // _CHUNK
    var width = targets + cols  # a chunk's words: y's sums and the weight total, then y's totals and the residuals
    var parts = List[Float64](length=tasks * width, fill=0.0)
    var part = _F64P(unsafe_from_address=Int(parts.unsafe_ptr()))
    var y = _F32P(unsafe_from_address=y_at)
    var w = _F32P(unsafe_from_address=weights_at)  # read only where `weighted`

    def sums(task: Int) {imm part, imm width, imm y, imm w, imm targets, imm rows}:
        var begin = task * _CHUNK
        var end = min(begin + _CHUNK, rows)
        var slot = task * width
        for k in range(targets):
            var total = 0.0
            for r in range(begin, end):
                total += _weighed[weighted](w, r, Float64(y[unsafe_offset=r * targets + k]))
            part[unsafe_offset=slot + k] = total
        var weight = 0.0
        comptime if weighted:
            for r in range(begin, end):
                weight += Float64(w[unsafe_offset=r])
        else:
            weight = Float64(end - begin)
        part[unsafe_offset=slot + targets] = weight

    host_parallelize(sums, tasks, 2 * rows * (targets + 1))
    var total_weight = 0.0
    for task in range(tasks):  # driver-loop: over the fixed chunks' partial sums
        total_weight += part[unsafe_offset=task * width + targets]
    if total_weight - total_weight != 0.0:
        raise Error("ValueError: weighted r2_score: the weights must be finite")
    if not total_weight > 0.0:
        raise Error("ValueError: weighted r2_score: the weights must have positive total")
    var means = List[Float64](length=targets, fill=0.0)
    var mean = _F64P(unsafe_from_address=Int(means.unsafe_ptr()))
    for k in range(targets):  # small-loop(the targets of one score)
        var total = 0.0
        for task in range(tasks):  # driver-loop: over the fixed chunks' partial sums
            total += part[unsafe_offset=task * width + k]
        mean[unsafe_offset=k] = total / total_weight
    var pred = MutPointer[Scalar[pred_type], MutUntrackedOrigin](unsafe_from_address=pred_at)

    def squares(task: Int) {imm part, imm width, imm y, imm w, imm mean, imm pred, imm targets, imm cols, imm rows}:
        var begin = task * _CHUNK
        var end = min(begin + _CHUNK, rows)
        var slot = task * width
        for k in range(targets):
            var centre = mean[unsafe_offset=k]
            var total = 0.0
            for r in range(begin, end):
                var d = Float64(y[unsafe_offset=r * targets + k]) - centre
                total += _weighed[weighted](w, r, identical_mul64(d, d))
            part[unsafe_offset=slot + k] = total
        for j in range(cols):
            var k = j if j < targets else 0
            var total = 0.0
            for r in range(begin, end):
                var e = Float64(y[unsafe_offset=r * targets + k]) - pred[unsafe_offset=r * cols + j].cast[DType.float64]()
                total += _weighed[weighted](w, r, identical_mul64(e, e))
            part[unsafe_offset=slot + targets + j] = total

    host_parallelize(squares, tasks, 4 * rows * width)
    var values = _F64P(unsafe_from_address=values_at)
    var finite = True
    for j in range(cols):  # small-loop(the columns of one score)
        var k = j if j < targets else 0
        var residual = 0.0
        var total = 0.0
        for task in range(tasks):  # driver-loop: over the fixed chunks' partial sums
            residual += part[unsafe_offset=task * width + targets + j]
            total += part[unsafe_offset=task * width + k]
        # a sum is finite only where every number that went into it is: the inputs need no scan of their own
        if residual - residual != 0.0 or total - total != 0.0:
            finite = False
        if total != 0.0:
            values[unsafe_offset=j] = 1.0 - residual / total
        else:
            values[unsafe_offset=j] = 1.0 if residual == 0.0 else 0.0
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
