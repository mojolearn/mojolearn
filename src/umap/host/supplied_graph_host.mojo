# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP from a supplied neighbour graph on the CPU column (lane
sc-umap-graph-1, 2026-11-28): umap/supplied_graph.mojo's two entries with
the host builder and layout (umap/host/umap_oracle.mojo
`host_umap_fit_layout`, the fit's own body after its graph). The row body is
umap/supplied_graph_cells.mojo's, run per row in contiguous tasks across the
host's cores; each task folds its rows' refusal keys by the integer
minimum and the tasks' minima are folded in task order, so the key is the
device's `Atomic.min` fold."""
from x_ann.host.ann_host_cells import ann_span, ann_task_count, ann_tasks
from umap.params import UMAPParams
from umap.graph_out import UmapFitOut
from umap.host.sparse_graph_host import sparse_fuzzy_simplicial_graph
from umap.host.umap_oracle import host_umap_fit_layout
from umap.supplied_graph_cells import (
    SG_I64P, SG_I32P, SG_U32P, SG_F32P, SG_ROW_OK, SG_NO_KEY,
    umap_knn_csr_row, umap_knn_csr_key, umap_knn_csr_shape_check, umap_knn_csr_refusal,
    umap_supplied_graph_lists, umap_supplied_fit_checks,
    umap_conn_csr_row, umap_conn_csr_shape_check, umap_conn_csr_refusal,
)


def host_umap_fit_from_knn_csr(
    indptr: Int,
    indices: Int,
    data: Int,
    n_samples: Int,
    nnz: Int,
    params: UMAPParams,
    initial_given: List[Float32],
    target: List[Float32],
    target_kind: Int,
    target_dims: Int,
    target_n_neighbors: Int,
    target_weight: Float32,
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """UMAP_OP_FIT_KNN on the CPU column (module docstring)."""
    var n = n_samples
    umap_supplied_fit_checks(n, params, len(initial_given))
    var k = params.n_neighbors
    umap_knn_csr_shape_check(n, k, nnz)
    var distances = List[Float32](length=n * k, fill=Float32(0.0))
    var neighbours = List[UInt32](length=n * k, fill=UInt32(0))
    host_umap_knn_csr_lists(indptr, indices, data, n, nnz, k, distances, neighbours)
    var graph = sparse_fuzzy_simplicial_graph(
        neighbours, distances, n, k, params.set_op_mix_ratio, params.local_connectivity, params.disconnection,
    )
    return host_umap_fit_layout(graph^, n, params, len(initial_given) > 0, initial_given, target, target_kind,
                                target_dims, target_n_neighbors, target_weight, fit_out)


def host_umap_knn_csr_lists(
    indptr: Int,
    indices: Int,
    data: Int,
    n: Int,
    nnz: Int,
    k: Int,
    mut distances: List[Float32],
    mut neighbours: List[UInt32],
) raises:
    """The self-first n x k k-NN of a supplied distance CSR into the caller's two lists (n x k words each, the caller's
    shape checks made), its refusal raised: `host_umap_fit_from_knn_csr`'s own statements, moved here unchanged (lane
    w1008) so that the density-augmented fit (umap/host/densmap_host.mojo), which reads the k-NN after the graph,
    makes the same call."""
    var tasks = ann_task_count(n, k * k)
    var keys = List[Int32](length=tasks, fill=SG_NO_KEY)
    var ip = SG_I64P(unsafe_from_address=indptr)
    var cp = SG_I32P(unsafe_from_address=indices)
    var vp = SG_F32P(unsafe_from_address=data)
    var ni = SG_U32P(unsafe_from_address=Int(neighbours.unsafe_ptr()))
    var nd = SG_F32P(unsafe_from_address=Int(distances.unsafe_ptr()))
    var kp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(keys.unsafe_ptr()))

    def row_task(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        var low = SG_NO_KEY
        for r in range(span[0], span[1]):  # this task's rows (the kernel's thread per row; the one body)
            var code = umap_knn_csr_row(ip, cp, vp, ni, nd, r, n, k, nnz)
            if code != SG_ROW_OK:
                var key = umap_knn_csr_key(r, code)
                if key < low:
                    low = key
        kp.unsafe_store(t, low)

    ann_tasks(row_task, tasks)
    var key = SG_NO_KEY
    for t in range(tasks):  # driver-loop: over the row tasks' refusal minima
        if keys[t] < key:
            key = keys[t]
    _ = len(distances)  # the pointers above wrote these lists through the tasks
    _ = len(neighbours)
    umap_knn_csr_refusal(key, k)


def host_umap_fit_from_connectivities(
    indptr: Int,
    indices: Int,
    data: Int,
    n_samples: Int,
    nnz: Int,
    params: UMAPParams,
    initial_given: List[Float32],
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """UMAP_OP_FIT_CONN on the CPU column: the supplied fuzzy graph is the
    layout's graph; no target (the door refuses one)."""
    var n = n_samples
    umap_supplied_fit_checks(n, params, len(initial_given))
    # THE GRAPH'S REFUSALS BEFORE THE START (audit-8, 2026-11-28): the device's one launch, here per row in
    # contiguous tasks, the tasks' minima folded in task order (the device's `Atomic.min` key).
    umap_conn_csr_shape_check(n, nnz)
    var tasks = ann_task_count(n, nnz // n + 1)
    var keys = List[Int32](length=tasks, fill=SG_NO_KEY)
    var ip = SG_I64P(unsafe_from_address=indptr)
    var cp = SG_I32P(unsafe_from_address=indices)
    var vp = SG_F32P(unsafe_from_address=data)
    var kp = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(keys.unsafe_ptr()))

    def conn_task(t: Int) {imm}:
        var span = ann_span(t, tasks, n)
        var low = SG_NO_KEY
        for r in range(span[0], span[1]):  # this task's rows (the kernel's thread per row; the one body)
            var code = umap_conn_csr_row(ip, cp, vp, r, n, nnz)
            if code != SG_ROW_OK:
                var key = umap_knn_csr_key(r, code)
                if key < low:
                    low = key
        kp.unsafe_store(t, low)

    ann_tasks(conn_task, tasks)
    var key = SG_NO_KEY
    for t in range(tasks):  # driver-loop: over the row tasks' refusal minima
        if keys[t] < key:
            key = keys[t]
    umap_conn_csr_refusal(key)
    var graph = umap_supplied_graph_lists(n, params.n_neighbors, indptr, indices, data, nnz)
    return host_umap_fit_layout(graph^, n, params, len(initial_given) > 0, initial_given, List[Float32](), 0, 1,
                                0, Float32(0.5), fit_out)
