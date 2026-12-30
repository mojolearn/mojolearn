# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HDBSCAN's store_centers (lane w520-s3a, 2026-12-20): scikit-learn 1.9.1's `HDBSCAN._weighted_cluster_center`
(sklearn/cluster/_hdbscan/hdbscan.py:923-962), as ONE body per quantity, run by the device kernels and by the host
column alike:

  centroids_[c]  the weighted mean of cluster c's rows by probabilities_ (np.average(data, weights=strength))
                 (`centroid_cell`: one (cluster, feature) cell, its rows in row order)
  medoids_[c]    the row of cluster c minimizing sum_j d(row, x_j) p_j over the cluster's rows j
                 (`medoid_cost`: one row's weighted distance sum; `medoid_pick`: the first row of the cluster with the
                 smallest sum, as np.argmin)

The distance is the euclidean one of the one pairwise distance body (neighbors/impl/distance/detail/distance_cells.mojo
`sqeuclidean_rows` and its root, lane w530-t3; lane w530-t4 points this file at it directly, the wrapper
`sq_dist_rows` deleted), taken between the rows the fit read: X, or X moved into the space of its metric_params. Under a
metric with no euclidean form the costs come from its distance table (hdbscan/impl/detail/metric_table.mojo) by the same
fold. The pick is a row number, so medoids_ holds X's rows as given whatever the metric.

THE GPU PATH: one kernel per stage (`centroid_kernel` over the k x d cells, `medoid_cost_kernel` over the n rows,
`medoid_pick_kernel` over the k clusters, which also writes the picked row): no host step, no n x n matrix (each row's
sum is formed in its thread, memory O(n + k d)). THE HOST COLUMN: the same bodies over the same cells, split across
the host's cores (`host_parallelize`). Every sum is one float32 chain in row order with each product rounded
(identical_mul, ftz), so the CPU and every GPU give the same words.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from checks.numerics import ftz, identical_div, identical_mul, identical_sqrt
from core.host_parallel import host_parallelize
from neighbors.impl.distance.detail.distance_cells import sqeuclidean_rows  # the one distance body (lane w530-t4)
from core.fold_x_device import fold_x_fill
from hdbscan.hdbscan_metric import HDB_METRIC_EUCLIDEAN
from hdbscan.host.metric_table_host import metric_medoid_costs_host
from hdbscan.impl.detail.metric_table import metric_table_make, metric_table_medoid_costs
from hdbscan.impl.detail.tree_device import (
    TD_TPB, td_grid, td_upload_f32, td_upload_i32, td_download_f32, td_download_i32,
)

comptime F32P = MutPointer[Float32, MutAnyOrigin]
comptime I32P = MutPointer[Int32, MutAnyOrigin]
#: a row outside every cluster (noise) never wins a medoid
comptime _NO_COST = Float32.MAX


@always_inline
def centroid_cell(x: F32P, labels: I32P, probs: F32P, n: Int, d: Int, c: Int, f: Int) -> Float32:
    """Cluster c's weighted mean of feature f: sum p_i x_if / sum p_i over its rows, in row order."""
    var acc = Float32(0)
    var w = Float32(0)
    for i in range(n):  # the rows in order (one cell's chain)
        if Int(labels[unsafe_offset=i]) == c:
            var p = ftz(probs[unsafe_offset=i])
            acc = ftz(acc + ftz(identical_mul(p, ftz(x[unsafe_offset=i * d + f]))))
            w = ftz(w + p)
    return identical_div(acc, w)


@always_inline
def medoid_cost(x: F32P, labels: I32P, probs: F32P, n: Int, d: Int, i: Int) -> Float32:
    """Row i's sum over its cluster's rows j of d(x_i, x_j) p_j (scikit-learn's `dist_mat * strength` summed along
    the row); a noise row costs _NO_COST."""
    var c = Int(labels[unsafe_offset=i])
    if c < 0:
        return _NO_COST
    var s = Float32(0)
    for j in range(n):  # the cluster's rows in order (one row's chain)
        if Int(labels[unsafe_offset=j]) == c:
            var dist = identical_sqrt(sqeuclidean_rows(x, i * d, x, j * d, d))
            s = ftz(s + ftz(identical_mul(dist, ftz(probs[unsafe_offset=j]))))
    return s


@always_inline
def medoid_pick(cost: F32P, labels: I32P, n: Int, c: Int) -> Int:
    """The first row of cluster c with the smallest cost (np.argmin over the cluster's rows in order); -1 none."""
    var best = -1
    var low = _NO_COST
    for i in range(n):  # the rows in order
        if Int(labels[unsafe_offset=i]) == c and (best < 0 or cost[unsafe_offset=i] < low):
            best = i
            low = cost[unsafe_offset=i]
    return best


def centroid_kernel(x: F32P, labels: I32P, probs: F32P, dst: F32P, n: Int32, d: Int32, k: Int32):
    var cell = Int(block_idx.x * block_dim.x + thread_idx.x)
    if cell >= Int(k) * Int(d):
        return
    var c = cell // Int(d)
    var f = cell - c * Int(d)
    dst[unsafe_offset=cell] = centroid_cell(x, labels, probs, Int(n), Int(d), c, f)


def medoid_cost_kernel(x: F32P, labels: I32P, probs: F32P, cost: F32P, n: Int32, d: Int32):
    var i = Int(block_idx.x * block_dim.x + thread_idx.x)
    if i >= Int(n):
        return
    cost[unsafe_offset=i] = medoid_cost(x, labels, probs, Int(n), Int(d), i)


def medoid_pick_kernel(x: F32P, labels: I32P, cost: F32P, dst: F32P, n: Int32, d: Int32, k: Int32):
    var c = Int(block_idx.x * block_dim.x + thread_idx.x)
    if c >= Int(k):
        return
    var best = medoid_pick(cost, labels, Int(n), c)
    for f in range(Int(d)):  # the picked row's features
        dst[unsafe_offset=c * Int(d) + f] = x[unsafe_offset=best * Int(d) + f] if best >= 0 else Float32(0)


def hdbscan_centers_device(ctx: DeviceContext, x: Int, labels: List[Int32], probs: List[Float32], n: Int,
                           d: Int, k: Int, centroids: Int, medoids: Int, measured: Int = 0,
                           metric: Int = HDB_METRIC_EUCLIDEAN) raises:
    """THE GPU COLUMN: X, the labels and the probabilities uploaded once, each asked quantity's kernels, the k x d
    answers downloaded into the caller's float32 words (`centroids` / `medoids`, 0: not asked). Once per fit. `x`: the
    caller's rows (it was copied into a list first), or the word of a slot that holds them (lane w1132b).

    THE MEDOID'S METRIC. `measured` (0: X itself) the rows the distances are taken between, X moved into the metric's
    space, as the fit read them (a host address, or THE FOLD X WORD of a slot: core/fold_x_device.mojo); `metric` the
    fit's metric word. The costs are found over those rows and the pick is a ROW NUMBER, so the row given back is X's own,
    as given."""
    if k < 1:
        return
    var dx = ctx.enqueue_create_buffer[DType.float32](max(n * d, 1))
    fold_x_fill(ctx, dx, x, n * d)
    var dl = td_upload_i32(ctx, labels, n)  # (waits: a host X was read by then)
    var dp = td_upload_f32(ctx, probs, n)
    if centroids != 0:
        var out = ctx.enqueue_create_buffer[DType.float32](k * d)
        ctx.enqueue_function[centroid_kernel](
            dx.unsafe_ptr(), dl.unsafe_ptr(), dp.unsafe_ptr(), out.unsafe_ptr(), Int32(n), Int32(d), Int32(k),
            grid_dim=(td_grid(k * d), 1, 1), block_dim=(TD_TPB, 1, 1),
        )
        var host = td_download_f32(ctx, out, k * d)
        var dst = F32P(unsafe_from_address=centroids)
        for t in range(k * d):  # the k x d answer words into the caller's (one copy)
            dst[unsafe_offset=t] = host[t]
    if medoids != 0:
        var cost = ctx.enqueue_create_buffer[DType.float32](max(n, 1))
        var rows = dx.copy()
        if measured != 0:
            rows = ctx.enqueue_create_buffer[DType.float32](n * d)
            fold_x_fill(ctx, rows, measured, n * d)
        if metric != HDB_METRIC_EUCLIDEAN:
            var table = metric_table_make(ctx, rows, n, d, metric)
            metric_table_medoid_costs(ctx, table, dl, dp, cost)
            _ = table^
        else:
            ctx.enqueue_function[medoid_cost_kernel](
                rows.unsafe_ptr(), dl.unsafe_ptr(), dp.unsafe_ptr(), cost.unsafe_ptr(), Int32(n), Int32(d),
                grid_dim=(td_grid(n), 1, 1), block_dim=(TD_TPB, 1, 1),
            )
        var out = ctx.enqueue_create_buffer[DType.float32](k * d)
        ctx.enqueue_function[medoid_pick_kernel](
            dx.unsafe_ptr(), dl.unsafe_ptr(), cost.unsafe_ptr(), out.unsafe_ptr(), Int32(n), Int32(d), Int32(k),
            grid_dim=(td_grid(k), 1, 1), block_dim=(TD_TPB, 1, 1),
        )
        var host = td_download_f32(ctx, out, k * d)
        var dst = F32P(unsafe_from_address=medoids)
        for t in range(k * d):  # the k x d answer words into the caller's (one copy)
            dst[unsafe_offset=t] = host[t]
        _ = cost^
        _ = rows^
    _ = dx^  # the device copies live past the queued launches (AGENTS.md part 6)
    _ = dl^
    _ = dp^


def hdbscan_centers_host(x: Int, labels: Int, probs: Int, n: Int, d: Int, k: Int, centroids: Int,
                         medoids: Int, measured: Int = 0, metric: Int = HDB_METRIC_EUCLIDEAN) raises:
    """THE HOST COLUMN: the same bodies over the same cells, split across the host's cores. `x`, `labels`, `probs`
    host addresses; `centroids` / `medoids` the caller's k x d float32 words (0: not asked); `measured` and `metric` as
    the GPU column's (THE MEDOID'S METRIC). Once per fit."""
    if k < 1:
        return
    if centroids != 0:
        def _cell(t: Int) {imm x, imm labels, imm probs, imm n, imm d, imm centroids}:
            var c = t // d
            var f = t - c * d
            F32P(unsafe_from_address=centroids)[unsafe_offset=t] = centroid_cell(F32P(unsafe_from_address=x),
                I32P(unsafe_from_address=labels), F32P(unsafe_from_address=probs), n, d, c, f)

        host_parallelize(_cell, k * d, k * d * n)
    if medoids != 0:
        var cost = List[Float32](length=max(n, 1), fill=Float32(0))
        var rows = F32P(unsafe_from_address=measured if measured != 0 else x)
        var lp = I32P(unsafe_from_address=labels)
        var pp = F32P(unsafe_from_address=probs)
        if metric != HDB_METRIC_EUCLIDEAN:
            cost = metric_medoid_costs_host(rows, lp, pp, n, d, metric)
        else:

            def _row(i: Int) {imm rows, imm lp, imm pp, imm n, imm d, mut cost}:
                cost[i] = medoid_cost(rows, lp, pp, n, d, i)

            host_parallelize(_row, n, n * n * d)
        var cost_at = Int(cost.unsafe_ptr())

        def _pick(c: Int) {imm x, imm labels, imm n, imm d, imm cost_at, imm medoids}:
            var best = medoid_pick(F32P(unsafe_from_address=cost_at), I32P(unsafe_from_address=labels), n, c)
            var src = F32P(unsafe_from_address=x)
            var dst = F32P(unsafe_from_address=medoids)
            for f in range(d):  # the picked row's features
                dst[unsafe_offset=c * d + f] = src[unsafe_offset=best * d + f] if best >= 0 else Float32(0)

        host_parallelize(_pick, k, k * n)
        _ = len(cost)  # the costs live past the three passes
