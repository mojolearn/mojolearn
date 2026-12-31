# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""UMAP from a supplied neighbour graph on the device (lane sc-umap-graph-1,
2026-11-28; the two entries and the shared row body are
umap/supplied_graph_cells.mojo's).

`umap_fit_from_knn_csr`: the distance CSR goes up once, one launch (one
thread per row, `umap_knn_csr_row`) writes the self-first n x k k-NN on the
device, one word comes home (the refusal fold), then the fuzzy simplicial
set is `sparse_fuzzy_simplicial_graph_device` over those buffers (the
self-first adapter already applied, so `canonicalize=False`) and the rest is
`_sparse_fit_layout`, the fit's own supervised intersection, start and
optimizer. `umap_fit_from_connectivities`: the supplied fuzzy graph enters
`_sparse_fit_layout` directly. Only these entries' callers reach this file.
"""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from umap.params import UMAPParams
from umap.graph_out import UmapFitOut
from umap.sparse_graph import SparseFuzzySimplicialGraph, sparse_fuzzy_simplicial_graph_device
from umap.sparse_estimator import _sparse_fit_layout
from umap.supplied_graph_cells import (
    SG_I64P, SG_I32P, SG_U32P, SG_F32P, SG_ROW_OK, SG_NO_KEY,
    umap_knn_csr_row, umap_knn_csr_key, umap_knn_csr_shape_check, umap_knn_csr_refusal,
    umap_supplied_graph_lists, umap_supplied_fit_checks,
    umap_conn_csr_row, umap_conn_csr_shape_check, umap_conn_csr_refusal,
)

comptime _SG_TPB = 256


def umap_knn_csr_kernel(indptr: SG_I64P, cols: SG_I32P, vals: SG_F32P, knn_i: SG_U32P, knn_d: SG_F32P,
                        err: SG_I32P, n_in: Int32, k_in: Int32, nnz_in: Int32):
    """One thread per row: `umap_knn_csr_row`, a refusal folded into
    `err[0]` by the integer minimum of its key."""
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n_in):
        return
    var code = umap_knn_csr_row(indptr, cols, vals, knn_i, knn_d, row, Int(n_in), Int(k_in), Int(nnz_in))
    if code != SG_ROW_OK:
        _ = Atomic.min(err, umap_knn_csr_key(row, code))


def umap_conn_csr_kernel(indptr: SG_I64P, cols: SG_I32P, vals: SG_F32P, err: SG_I32P, n_in: Int32, nnz_in: Int32):
    """One thread per row: `umap_conn_csr_row`, a refusal folded into
    `err[0]` by the integer minimum of its key (audit-8)."""
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(n_in):
        return
    var code = umap_conn_csr_row(indptr, cols, vals, row, Int(n_in), Int(nnz_in))
    if code != SG_ROW_OK:
        _ = Atomic.min(err, umap_knn_csr_key(row, code))


def umap_fit_from_knn_csr(
    ctx: DeviceContext,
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
    """UMAP_OP_FIT_KNN on the device (module docstring): the caller's CSR
    words at `indptr` (n + 1 int64), `indices` (nnz int32), `data` (nnz
    float32). The fit's refusals first, in `sparse_fit_transform`'s order."""
    var n = n_samples
    umap_supplied_fit_checks(n, params, len(initial_given))
    var k = params.n_neighbors
    umap_knn_csr_shape_check(n, k, nnz)
    var nk = n * k
    var d_idx = ctx.enqueue_create_buffer[DType.uint32](nk)
    var d_dist = ctx.enqueue_create_buffer[DType.float32](nk)
    var graph = umap_knn_csr_graph(ctx, indptr, indices, data, n, nnz, params, d_idx, d_dist)
    _ = d_idx^
    _ = d_dist^
    return _sparse_fit_layout(ctx, graph^, n, params, initial_given, target, target_kind, target_dims,
                              target_n_neighbors, target_weight, fit_out)


def umap_knn_csr_graph(
    ctx: DeviceContext,
    indptr: Int,
    indices: Int,
    data: Int,
    n_samples: Int,
    nnz: Int,
    params: UMAPParams,
    mut d_idx: DeviceBuffer[DType.uint32],
    mut d_dist: DeviceBuffer[DType.float32],
) raises -> SparseFuzzySimplicialGraph:
    """`umap_fit_from_knn_csr` from its CSR's upload to its fuzzy simplicial set (its own statements, moved here
    unchanged: lane w1008), with the self-first n x n_neighbors k-NN written into the CALLER's device buffers (`d_idx`,
    `d_dist`, n x n_neighbors words each), which the density-augmented layout reads after the graph
    (umap/densmap_fit.mojo). The caller made the fit's refusals (`umap_supplied_fit_checks`,
    `umap_knn_csr_shape_check`) before it sized those buffers."""
    var n = n_samples
    var k = params.n_neighbors
    var g_ptr = ctx.enqueue_create_buffer[DType.int64](n + 1)
    var g_col = ctx.enqueue_create_buffer[DType.int32](nnz)
    var g_val = ctx.enqueue_create_buffer[DType.float32](nnz)
    ctx.enqueue_copy(dst_buf=g_ptr, src_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=indptr))
    ctx.enqueue_copy(dst_buf=g_col, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=indices))
    ctx.enqueue_copy(dst_buf=g_val, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=data))
    var err = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(err, SG_NO_KEY)
    ctx.enqueue_function[umap_knn_csr_kernel](
        g_ptr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), g_col.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        g_val.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), d_idx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        d_dist.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), err.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        Int32(n), Int32(k), Int32(nnz),
        grid_dim=(n + _SG_TPB - 1) // _SG_TPB, block_dim=_SG_TPB,
    )
    var h_err = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=h_err, src_buf=err)
    ctx.synchronize()
    var key = h_err.unsafe_ptr().unsafe_load(0)
    _ = h_err^
    _ = err^
    _ = g_ptr^
    _ = g_col^
    _ = g_val^
    umap_knn_csr_refusal(key, k)
    return sparse_fuzzy_simplicial_graph_device(
        ctx, d_idx, d_dist, n, k, params.set_op_mix_ratio, params.local_connectivity, canonicalize=False,
        disconnection=params.disconnection,
    )


def umap_fit_from_connectivities(
    ctx: DeviceContext,
    indptr: Int,
    indices: Int,
    data: Int,
    n_samples: Int,
    nnz: Int,
    params: UMAPParams,
    initial_given: List[Float32],
    fit_out: UmapFitOut,
) raises -> List[Float32]:
    """UMAP_OP_FIT_CONN on the device (module docstring): the supplied
    fuzzy graph is the layout's graph; no target (the door refuses one)."""
    var n = n_samples
    umap_supplied_fit_checks(n, params, len(initial_given))
    # THE GRAPH'S REFUSALS BEFORE THE START (audit-8, 2026-11-28): the layout refused an asymmetric graph only
    # after the spectral start ran on it. One launch, one thread per row (`umap_conn_csr_row`), one word home.
    umap_conn_csr_shape_check(n, nnz)
    var c_ptr = ctx.enqueue_create_buffer[DType.int64](n + 1)
    var c_col = ctx.enqueue_create_buffer[DType.int32](nnz if nnz > 0 else 1)
    var c_val = ctx.enqueue_create_buffer[DType.float32](nnz if nnz > 0 else 1)
    ctx.enqueue_copy(dst_buf=c_ptr, src_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=indptr))
    if nnz > 0:
        ctx.enqueue_copy(dst_buf=c_col, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=indices))
        ctx.enqueue_copy(dst_buf=c_val, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=data))
    var c_err = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(c_err, SG_NO_KEY)
    ctx.enqueue_function[umap_conn_csr_kernel](
        c_ptr.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), c_col.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        c_val.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), c_err.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        Int32(n), Int32(nnz),
        grid_dim=(n + _SG_TPB - 1) // _SG_TPB, block_dim=_SG_TPB,
    )
    var h_err = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=h_err, src_buf=c_err)
    ctx.synchronize()
    var key = h_err.unsafe_ptr().unsafe_load(0)
    _ = h_err^
    _ = c_err^
    _ = c_ptr^
    _ = c_col^
    _ = c_val^
    umap_conn_csr_refusal(key)
    var graph = umap_supplied_graph_lists(n, params.n_neighbors, indptr, indices, data, nnz)
    return _sparse_fit_layout(ctx, graph^, n, params, initial_given, List[Float32](), 0, 1, 0, Float32(0.5),
                              fit_out)
