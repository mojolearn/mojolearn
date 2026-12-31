# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""umap/pair_metrics.mojo's search on the CPU column: the queries divided among the host's cores."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_list_ptr, host_predict_chunk, host_predict_task_count_work
from umap.pair_metrics import (
    UM_FIRST, UM_IDX, UM_LAST, UM_NO_DISTANCE, UM_NO_ROW, um_check_values, um_row_search, um_values_count,
)
from neighbors.impl.distance.detail.distance_cells import DPtr


def host_umap_pair_knn(
    x: List[Float32], n: Int, q: List[Float32], nq: Int, d: Int, k: Int, metric: Int, values_at: Int,
    mut distances: List[Float32], mut indices: List[UInt32],
) raises:
    """`umap_pair_knn_device` into the caller's two lists of nq x k."""
    um_check_values(metric, d, values_at)
    for i in range(nq * k):  # native data loop (the empty places)
        distances[i] = UM_NO_DISTANCE
        indices[i] = UM_NO_ROW
    comptime for METRIC in range(UM_FIRST, UM_LAST + 1):
        if metric == METRIC:
            _host_search[METRIC](x, n, q, nq, d, k, values_at, distances, indices)


def _host_search[METRIC: Int](
    x: List[Float32], n: Int, q: List[Float32], nq: Int, d: Int, k: Int, values_at: Int, mut distances: List[Float32],
    mut indices: List[UInt32],
):
    var tasks = host_predict_task_count_work(nq, nq * n * max(max(um_values_count(METRIC, d), d), 1))
    var chunk = host_predict_chunk(nq, tasks)
    var xp = rebind[DPtr](host_list_ptr(x))
    var qp = rebind[DPtr](host_list_ptr(q))
    # (a metric that reads no numbers is handed the rows' address, which it does not read)
    var vp = DPtr(unsafe_from_address=values_at if values_at != 0 else Int(x.unsafe_ptr()))
    var dp = rebind[DPtr](distances.unsafe_ptr())
    var ip = rebind[UM_IDX](indices.unsafe_ptr())

    def task(t: Int) {imm xp, imm qp, imm vp, imm dp, imm ip, imm n, imm nq, imm d, imm k, imm chunk}:
        for i in range(t * chunk, min((t + 1) * chunk, nq)):
            um_row_search[METRIC](qp, i, xp, 0, n, d, k, vp, dp, ip)

    host_parallelize(task, tasks)
    _ = len(x)  # read through their addresses above
    _ = len(q)
    _ = len(distances)
    _ = len(indices)
