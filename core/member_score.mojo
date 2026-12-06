# SPDX-License-Identifier: Apache-2.0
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
from core.gp_native_score import gpr_score_program, gp_r2_value
from core.arena_prog_run import MetricRoute
from core.metrics_reg_run import reg_metric_options_run, REG_R2, REG_MO_UNIFORM
from x_metrics.descriptor_host import metrics_program_host_v1
from metrics.host.r2_entry_host import _r2_value, _r2_weighted_value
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

    host_parallelize(task, tasks)
    var total = 0
    for worker in range(tasks):  # driver-loop: over the fixed chunks' partial counts
        total += counts[worker]
    _ = counts^
    return Float64(total) / Float64(n)


def member_score_r2(y: Int, pred: Int, rows: Int) raises -> Float64:
    """"r2" (module note): one float32 target and its float32 predictions at the two addresses, `rows` each."""
    if rows <= 0:
        raise Error("ValueError: Found array with 0 sample(s) (shape=(0,)) while a minimum of 1 is required.")
    var scalar = List[Float32](length=1, fill=0.0)  # the program's scalar input word (gpr_score_program's)
    var program = gpr_score_program(y, pred, Int(scalar.unsafe_ptr()), rows)
    var sums = program.run(metrics_program_host_v1, False)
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
            return Float64(_r2_weighted_value(y, pred, weights, rows))
        return Float64(_r2_value(y, pred, rows))
    var route = MetricRoute(metrics_program_host_v1, False, False)
    var per_output = List[Float64]()
    var warn = 0
    var nan = Float64(0.0)
    nan = nan / nan
    return reg_metric_options_run(route, REG_R2, y, pred, rows, cols, weights, REG_MO_UNIFORM, True, nan, False,
                                  String(""), per_output, warn)
