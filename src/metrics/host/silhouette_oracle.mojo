# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SILHOUETTE ON THE HOST (the CPU column), moved unchanged out of metrics/host/metrics_oracle.mojo: that file is a leaf
the UMAP host entry compiles too (through metrics/host/metrics_host_entries_impl.mojo and classification_oracle.mojo), and the
silhouette's metrics (metrics/silhouette_cells.mojo) are the metrics library's alone. The one caller is
metrics/mojolearn_metrics_host_run.mojo `silhouette_run`. The pinned folds, the label histogram and the Euclidean distance
stay there: this file imports them.

  `host_sil_op`            `sil_op`, `metrics/impl/stats/detail/silhouette_
                           score.mojo:88` (DEVIATION 656).
  `host_silhouette`        `silhouette_rows_kernel` and `silhouette_score_
                           launch`, `metrics/impl/stats/detail/batched/
                           silhouette_score.mojo:97, 187` (DEVIATION 654):
                           the refusals in their words, the label counts,
                           per row `a` and `b[c]` seeded as `fill_b_kernel`
                           seeds them, the per-cluster tree over `ftz(d /
                           denom)` with the chunk totals added ascending,
                           the positional min over `c` under a strict `<`,
                           `sil_op`, then the tree over the scores and
                           `ftz(total / n_rows)`. The same host model
                           `metrics/checks/silhouette_check.mojo::_oracle_
                           silhouette` gates the device against bit for bit.

THE NEGATIVE CONTROL (metrics/host/metrics_oracle.mojo's, `-D MOJOLEARN_HOST_SABOTAGE=1`): the shifted trees reach the
silhouette's `a`, `b` and mean, and row 0 is read shifted by `1 + |x|` in every feature of every distance it takes part in
(`host_sabotage_l2sqrt`), independent of the chunk, so `silhouette_samples` moves at every chunksize.
`host_l2sqrt_unexpanded` itself is unchanged (trustworthiness reads it)."""
from std.memory import bitcast
from checks.numerics import ftz, identical_mul_add, identical_sqrt
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from metrics.host.metrics_oracle import (
    CANONICAL_NAN_BITS, METRICS_ORACLE_HOST_SABOTAGE, host_histogram, host_l2sqrt_unexpanded, host_row_chain_sum,
    host_tree_sum,
)
from metrics.regression_sums import HostF32, METRIC_SUMS_FLOAT32, SUM_VALUES, host_regression_sum, regression_mean
from metrics.silhouette_cells import (
    SIL_OURS, sil_cell, sil_check_said, sil_check_shape, sil_has_kernel, sil_marks,
)
from neighbors.impl.distance.detail.distance_cells import (
    DPtr, PD_EUCLIDEAN, PD_METRIC_COUNT, PD_MINKOWSKI, PD_PRECOMPUTED,
)

#: `std::numeric_limits<float>::max()`, `batched/silhouette_score.mojo:88`.
comptime FLOAT32_MAX_BITS: UInt32 = 0x7F7FFFFF


# The value sabotage helpers. FOR THE SABOTAGE GATE ONLY: the one call site is inside
# `comptime if METRICS_ORACLE_HOST_SABOTAGE`, so a production build never reaches them.


def host_sabotage_shift(v: Float32) -> Float32:
    """`v + 1 + |v|`: never absorbed by rounding for a finite `v`, whatever
    its scale (a subnormal, a zero, a value of 1e4). Wrong on purpose."""
    var a = v if v >= Float32(0.0) else -v
    return ftz(ftz(v + Float32(1.0)) + a)


def host_sabotage_l2sqrt(
    x: List[Float32], i: Int, j: Int, n_cols: Int
) -> Float32:
    """`host_l2sqrt_unexpanded` with row 0 read through
    `host_sabotage_shift` in every feature. Wrong on purpose."""
    var acc = Float32(0.0)
    var bi = i * n_cols
    var bj = j * n_cols
    for f in range(n_cols):
        var xi = ftz(x[bi + f])
        var xj = ftz(x[bj + f])
        if i == 0:
            xi = host_sabotage_shift(xi)
        if j == 0:
            xj = host_sabotage_shift(xj)
        var diff = ftz(xi - xj)
        acc = ftz(identical_mul_add(diff, diff, acc))
    return ftz(identical_sqrt(acc))


# ===========================================================================
# silhouette (DEVIATIONS 654, 656)
# ===========================================================================


def host_sil_op(a: Float32, b: Float32) -> Float32:
    """`sil_op`, `silhouette_score.mojo:88`."""
    if (a == Float32(0.0) and b == Float32(0.0)) or a == b:
        return Float32(0.0)
    elif a == Float32(-1.0):
        return Float32(0.0)
    var s: Float32
    if a > b:
        s = ftz(ftz(b - a) / a)
    else:
        s = ftz(ftz(b - a) / b)
    if s != s:
        return Float32(0.0)
    return s


def _float32_max() -> Float32:
    return bitcast[DType.float32](FLOAT32_MAX_BITS)


def host_silhouette(
    x: List[Float32],
    y: List[Int32],
    n_rows: Int,
    n_cols: Int,
    n_labels: Int,
    chunk: Int,
    metric: Int,
    aux: Int,
    mut scores: List[Float32],
) raises -> Float64:
    """`_silhouette_of` the metric's word (metrics/silhouette_cells.mojo), chosen once per call; `aux` as
    `silhouette_score`'s of the device column."""
    if not sil_has_kernel(metric):
        raise Error("ValueError: silhouette_score: metric word " + String(metric) + " has no kernel")
    sil_check_shape(metric, n_rows, n_cols)
    var p = bitcast[DType.float32](UInt32(aux)) if metric == PD_MINKOWSKI else Float32(0.0)
    var mean = Float64(0.0)
    comptime for m in range(PD_PRECOMPUTED, PD_METRIC_COUNT):
        comptime if sil_has_kernel(m):
            if metric == m:
                mean = _silhouette_of[m](x, y, n_rows, n_cols, n_labels, chunk, aux != SIL_OURS, p, scores)
    return mean


def _silhouette_of[METRIC: Int](
    x: List[Float32],
    y: List[Int32],
    n_rows: Int,
    n_cols: Int,
    n_labels: Int,
    chunk: Int,
    judged: Bool,
    p: Float32,
    mut scores: List[Float32],
) raises -> Float64:
    """`silhouette_score_launch` and `silhouette_rows_kernel` (module
    docstring). `scores` is cleared and refilled with the `n_rows`
    per-sample coefficients; the return is their mean. `judged`: a
    precomputed matrix is the caller's (`sil_marks`)."""
    if not (n_labels >= 2 and n_labels <= n_rows - 1):
        raise Error(
            "ValueError: silhouette_score: silhouette Score not defined for the given"
            " number of labels (n_labels="
            + String(n_labels)
            + ", n_rows="
            + String(n_rows)
            + ")"
        )
    if n_cols <= 0:
        raise Error("ValueError: silhouette_score: n_cols must be positive")
    if chunk < 1:
        raise Error(
            "ValueError: silhouette_score: chunk (cuML chunksize) must be >= 1, got "
            + String(chunk)
        )
    # get_cluster_counts -> countLabels over [0, n_labels)
    var counts = host_histogram(y, n_rows, Int32(0), n_labels)
    scores.clear()
    for _ in range(n_rows):
        scores.append(Float32(0.0))
    var sp = scores.unsafe_ptr()
    # perf-host-grain: a score owns one row; the grain floor on the
    # all-pairs distance work
    var tasks = host_predict_task_count_work(n_rows, n_rows * n_rows * max(n_cols, 1))
    var row_chunk = host_predict_chunk(n_rows, tasks)

    var xp = rebind[DPtr](host_list_ptr(x))  # (x is borrowed past the join below)
    var broken = List[Int32](length=max(tasks, 1), fill=Int32(0))  # what each task's cells break (PD_PRECOMPUTED)
    var bp = broken.unsafe_ptr()

    def _rows(task: Int) {imm x, imm y, imm counts, imm sp, imm row_chunk, imm n_rows, imm n_cols, imm n_labels, imm xp,
                          imm bp, imm p}:
        # Scratch belongs to the task.  A score owns one row, and its distance
        # and pinned cluster folds keep exactly the serial statement order.
        var dist = List[Float32](length=n_rows, fill=Float32(0.0))
        var terms = List[Float32](length=n_rows, fill=Float32(0.0))
        var lo = task * row_chunk
        var hi = min(lo + row_chunk, n_rows)
        for i in range(lo, hi):
            var rc = Int(y[i])
            var singleton = Int(counts[rc]) == 1
            var a = Float32(0.0)
            var undefined = False
            var b = List[Float32](length=n_labels, fill=Float32(0.0))
            for c in range(n_labels):
                if c == rc or Int(counts[c]) == 0:
                    b[c] = Float32(0.0) if singleton else _float32_max()
            comptime if METRIC == PD_PRECOMPUTED:
                var marks = Int32(0)
                for j in range(n_rows):  # native data loop (the row's cells)
                    marks |= sil_marks(sil_cell[METRIC](xp, i, j, n_cols, p), j == i)
                bp.unsafe_store(task, bp.unsafe_load(task) | marks)
            if not singleton:
                for j in range(n_rows):
                    if j == i:
                        dist[j] = Float32(0.0)
                    else:
                        comptime if METRIC != PD_EUCLIDEAN:
                            dist[j] = sil_cell[METRIC](xp, i, j, n_cols, p)
                        elif METRICS_ORACLE_HOST_SABOTAGE:
                            # THE VALUE SABOTAGE ARM: row 0 read shifted.
                            dist[j] = host_sabotage_l2sqrt(x, i, j, n_cols)
                        else:
                            dist[j] = host_l2sqrt_unexpanded(x, i, j, n_cols)
                for c in range(n_labels):
                    var cc = Int(counts[c])
                    var denom = Float32(cc - 1) if c == rc else Float32(cc)
                    for j in range(n_rows):
                        if j != i and Int(y[j]) == c:
                            terms[j] = ftz(dist[j] / denom)
                        else:
                            terms[j] = Float32(0.0)
                    var s = host_row_chain_sum(terms, n_rows)
                    if c == rc:
                        a = ftz(a + ftz(s))
                    else:
                        b[c] = ftz(b[c] + ftz(s))
                        comptime if METRIC != PD_EUCLIDEAN:
                            if s != s:  # an undefined distance: the row's score is 0 (`host_sil_op` of a NaN)
                                undefined = True
                comptime if METRIC != PD_EUCLIDEAN:
                    if undefined:
                        a = bitcast[DType.float32](CANONICAL_NAN_BITS)
            var bmin = _float32_max()
            for c in range(n_labels):
                if b[c] < bmin:
                    bmin = b[c]
            sp.unsafe_store(i, host_sil_op(a, bmin))

    if tasks == 1:
        _rows(0)
    else:
        host_parallelize(_rows, tasks)
    comptime if METRIC == PD_PRECOMPUTED:
        if judged:
            var said = Int32(0)
            for t in range(len(broken)):  # small-loop(the tasks)
                said |= broken[t]
            sil_check_said(said)
    _ = len(broken)  # written through `bp` above
    comptime if METRIC_SUMS_FLOAT32:
        return Float64(ftz(host_tree_sum(scores, n_rows) / Float32(n_rows)))
    else:
        var rows = rebind[HostF32](host_list_ptr(scores))
        return regression_mean(host_regression_sum[SUM_VALUES, False, False](rows, rows, Float32(0.0), rows, n_rows),
                               Float64(n_rows), False)
