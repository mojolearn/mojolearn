# SPDX-License-Identifier: Apache-2.0
"""SCORE THROUGH PREDICT AND A METRIC, IN CORE (lane SCHEMA-READER, 2026-12-06; docs/plans/SCHEMA_READER_SPEC.md C25):
the metric a Python `score` computes from its own `predict`, for an estimator whose member publishes no
MEMBER_OP_SCORE (core/member_host_door.mojo `member_host_apply` runs PREDICT into a core buffer, then one of these):

  member_score_accuracy(y_codes, pred_codes, n)   the fraction of equal class codes (a label the fit did not see is
                                                  code -1, which no prediction equals: scikit-learn's miss;
                                                  bindings/classical_labels_door.mojo `labels_score_from_codes`)
  member_score_r2(y, pred, rows, cols)            R^2 of float32 targets and predictions in float64: y's column mean
                                                  rounded to float32 (the doors' "y mean (Float32 column)"), SS_res
                                                  and SS_tot in binary64; a constant column scores 1.0 when predicted
                                                  exactly, else 0.0 (bindings/svc_kernel_svr_pack.mojo
                                                  `svr_score_pack`); several targets: their uniform average

The C call carries no sample weights, so "accuracy" and "r2_weighted" are the unweighted forms (scikit-learn's
sample_weight=None). FIXED FOLD ORDER: each sum is taken over fixed chunks of 4096 rows, the chunks split over the
host's cores (`host_parallelize`), and the chunk partials are added in chunk order, so the value does not depend on
the core count (bits change against the doors' x_metrics program, whose fold order differs: the C path's score is
its own column, identical across vendors). Accuracy counts integers: exact in any order.

Cost: one pass over y and the predictions per score call (the door's own pass), never per row of a fit.
"""
from core.host_parallel import host_parallelize

comptime _CHUNK = 4096
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _F64P = MutPointer[Float64, MutUntrackedOrigin]


def member_score_accuracy(y_codes: Int, pred_codes: Int, n: Int) raises -> Float64:
    """The fraction of rows whose predicted code equals y's (module note): int32 words at the two addresses."""
    if n <= 0:
        raise Error("ValueError: mojolearn core: a score needs at least one row")
    var tasks = (n + _CHUNK - 1) // _CHUNK
    var counts = List[Int64](length=tasks, fill=Int64(0))
    var yp = _I32P(unsafe_from_address=y_codes)
    var pp = _I32P(unsafe_from_address=pred_codes)
    var cp = rebind[MutPointer[Int64, MutUntrackedOrigin]](counts.unsafe_ptr())

    def _task(t: Int) {imm yp, imm pp, imm cp, imm n}:
        var lo = t * _CHUNK
        var hi = min(lo + _CHUNK, n)
        var hit = Int64(0)
        for i in range(lo, hi):  # native scoring: this chunk's rows
            if yp[i] == pp[i]:
                hit += 1
        cp.unsafe_store(t, hit)

    host_parallelize(_task, tasks)
    var total = Int64(0)
    for t in range(tasks):  # driver-loop: over the fixed chunks' partials
        total += counts[t]
    _ = counts^
    return Float64(Int(total)) / Float64(n)


def _column_sums(y: Int, pred: Int, rows: Int, cols: Int, col: Int, mean: Float64,
                 square_mode: Int) -> Float64:
    """Σ over rows of (y - pred)^2 (`square_mode` 0), (y - mean)^2 (1) or y (2) of column `col`, in float64, over
    fixed chunks added in chunk order (module note)."""
    var tasks = (rows + _CHUNK - 1) // _CHUNK
    var partials = List[Float64](length=tasks, fill=0.0)
    var yp = _F32P(unsafe_from_address=y)
    var pp = _F32P(unsafe_from_address=pred)
    var sp = rebind[_F64P](partials.unsafe_ptr())

    def _task(t: Int) {imm yp, imm pp, imm sp, imm rows, imm cols, imm col, imm mean, imm square_mode}:
        var lo = t * _CHUNK
        var hi = min(lo + _CHUNK, rows)
        var acc = 0.0
        for i in range(lo, hi):  # native scoring: this chunk's rows
            var v = Float64(yp[i * cols + col])
            if square_mode == 0:
                var d = v - Float64(pp[i * cols + col])
                acc += d * d
            elif square_mode == 1:
                var d = v - mean
                acc += d * d
            else:
                acc += v
        sp.unsafe_store(t, acc)

    host_parallelize(_task, tasks)
    var total = 0.0
    for t in range(tasks):  # driver-loop: over the fixed chunks' partials, in chunk order
        total += partials[t]
    _ = partials^
    return total


def member_score_r2(y: Int, pred: Int, rows: Int, cols: Int) raises -> Float64:
    """R^2 of float32 rows x cols targets and predictions (module note), the uniform average over the columns."""
    if rows <= 0 or cols <= 0:
        raise Error("ValueError: mojolearn core: a score needs at least one row")
    var total = 0.0
    for c in range(cols):  # driver-loop: over the targets (a handful)
        var mean = Float64(Float32(_column_sums(y, pred, rows, cols, c, 0.0, 2) / Float64(rows)))
        var ss_res = _column_sums(y, pred, rows, cols, c, mean, 0)
        var ss_tot = _column_sums(y, pred, rows, cols, c, mean, 1)
        if ss_tot == 0.0:
            total += 1.0 if ss_res == 0.0 else 0.0
        else:
            total += 1.0 - ss_res / ss_tot
    return total / Float64(cols)
