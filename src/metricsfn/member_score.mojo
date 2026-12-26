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
  member_score_r2(y, pred, rows)                  "r2": SVR / GPR / SVGP's R^2: the `_Reg` / `_r2_sums_of` program
                                                  (core/linear_score_program.mojo LinearR2Layout, built by
                                                  core/gp_native_score.mojo `gpr_score_program`) on the x_metrics
                                                  program image, then the doors' constant-target rule
                                                  (`gp_r2_value`: 1.0 when SS_tot and SS_res are 0, 0.0 when only
                                                  SS_tot is): bindings/svc_common_door.mojo:29 `svc_r2_sums` +
                                                  bindings/svc_kernel_svr_pack.mojo:24 `svr_score_pack`,
                                                  bindings/gp_score_boundary_door.mojo:46 `gpr_score_result`
  member_score_r2_weighted(y, pred, rows, cols, w) "r2_weighted": KernelRidge's RegressorScoreMixin score
                                                  (bindings/kernel_methods_native_door.mojo:218 -> bindings/
                                                  mcls_cluster_door.mojo:645 `_r2`): one target, uniform average,
                                                  force_finite: the R^2 table's host bodies MR_R2 / MR_R2_WEIGHTED
                                                  (metrics/host/r2_entry_host.mojo `_r2_value` /
                                                  `_r2_weighted_value`, float32 answers widened as the door returns
                                                  them); several targets: REG_R2 of the x_metrics program, uniform
                                                  average, force_finite (core/metrics_reg_run.mojo
                                                  `reg_metric_options_run`, the door's `_reg_metric_finite`)

THE IMAGE: the x_metrics program and the R^2 table run on their HOST bodies here (x_metrics/descriptor_host.mojo
`metrics_program_host_v1`). A GPU library's Python door runs the same programs on its device image; the x_metrics
contract is the same bits on every column, so the host body gives the door's value (no fold order of our own).

Cost: one program run per score call (the door's own), never per row of a fit. The programs split their passes over
the host's cores themselves.
"""
from gaussian_process.gp_native_score import gpr_score_program, gp_r2_value
from core.arena_prog_run import MetricRoute, metric_inputs_run
from core.labels_accuracy_plan import label_accuracy_plan
from metrics.metrics_reg_run import reg_metric_options_run
from core.metric_codes import REG_R2, REG_MO_UNIFORM  # lane seams: moved there from metrics/metrics_reg_run.mojo
# the metric program entry and the whole R^2 values (x_prep/seam_prep.mojo: inlined in the single library, the prep
# unit's in a split build; once per score call)
from x_prep.seam_prep import seam_metrics_program_host, seam_metrics_r2_value, seam_metrics_r2_weighted_value
from core.host_parallel import host_parallelize

comptime _CHUNK = 4096
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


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
            if truth[r] == codes[r]:
                count += 1
        hits[worker] = count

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
            var code = Int(src[r])
            dst[r] = Int32(code) if (code >= 0 and code < k) else Int32(k)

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


def member_score_r2(y: Int, pred: Int, rows: Int) raises -> Float64:
    """"r2" (module note): one float32 target and its float32 predictions at the two addresses, `rows` each."""
    if rows <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    var scalar = List[Float32](length=1, fill=0.0)  # the program's scalar input word (gpr_score_program's)
    var program = gpr_score_program(y, pred, Int(scalar.unsafe_ptr()), rows)
    var sums = program.run(seam_metrics_program_host(), False)
    _ = len(scalar)  # copied into the program's arena above: named again past it
    _ = program
    return gp_r2_value(sums)


def member_score_r2_weighted(y: Int, pred: Int, rows: Int, cols: Int, weights: Int) raises -> Float64:
    """"r2_weighted" (module note): `cols` float32 targets row-major and the predictions, `weights` the float32
    sample weights' address (0: none)."""
    if rows <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    if cols <= 1:
        if weights != 0:
            return Float64(seam_metrics_r2_weighted_value(y, pred, weights, rows))
        return Float64(seam_metrics_r2_value(y, pred, rows))
    var route = MetricRoute(seam_metrics_program_host(), False, False)
    var per_output = List[Float64]()
    var warn = 0
    var nan = Float64(0.0)
    nan = nan / nan
    return reg_metric_options_run(route, REG_R2, y, pred, rows, cols, weights, REG_MO_UNIFORM, True, nan, False,
                                  String(""), per_output, warn)
