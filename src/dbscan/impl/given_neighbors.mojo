# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DBSCAN FROM NEIGHBOURS FOUND ELSEWHERE, the device column (lane w749b, 2026-12-23; AGENTS.md part 2 "A name runs
what it names"): the fit of algorithm='kd_tree' / 'ball_tree'. The eps-neighbourhoods of every row arrive as one CSR
(the int32 row starts and the int32 neighbour rows, each row's ascending, the row itself among them), found by the
tree of cluster/space_tree*.mojo through the one neighbour-search entry (cluster/neighbor_search.mojo
`neighbor_tree_radius`, on this library's column); what runs here is DBSCAN's remaining stages, the functions the
fused runner (dbscan/impl/runner.mojo `dbscan_fit`) calls after its own neighbourhood kernels:

    the degrees        one thread a row, starts[i + 1] - starts[i] (`given_degree_kernel`), or with sample_weight the
                       weighted degree of the row's CSR positions (`weighted_vertex_deg_csr`, the ball-cover arm's
                       kernel: the rows are in ascending order, its canonical order);
    the core mask      `core_points_compute` / `core_points_compute_weighted`;
    the components     `weak_cc_batched` over ONE batch of every row (a border label is then the minimum over the
                       final labels of its core neighbours: the runner's one-batch answer, no merge and no border
                       pass);
    the labels         `_dbscan_finish` (the identity trace, `make_monotonic`, scikit-learn's -1 for noise).

THE FUSED RUNNER IS NOT CHANGED AND NOT CALLED: 'brute', 'rbc' and 'auto' run `dbscan_fit` exactly as before. Nothing
here computes a distance; no host loop reads a row or an edge (the CSR goes up, the labels and the core mask come
down).

THE ONE-BATCH BOUND. The CSR is int32 (the stages' word), so a fit whose neighbourhoods hold more than 2^31 - 1
pairs is refused in words (the tree's radius query refuses the same count first). The fused runner meets that bound
by splitting its row batches; a split here would be a second driver of the same stages and is not written.

A kernel argument is a buffer's own pointer."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from dbscan.impl.adjgraph.algo import scan_blocks_needed
from dbscan.impl.corepoints.compute import core_points_compute, core_points_compute_weighted
from dbscan.impl.runner import _dbscan_finish
from dbscan.impl.sparse.detail.csr import DBSCAN_CC_FLAG_CELLS, weak_cc_batched
from dbscan.impl.vertexdeg.algo import weighted_vertex_deg_csr
from core.fold_x_device import fold_x_fill, fold_x_store_into  # lane w997: a CSR the search left in slots of the device

comptime GIVEN_TPB = 256


def given_degree_kernel(starts: MutPointer[Int32, MutAnyOrigin], vd: MutPointer[Int32, MutAnyOrigin], n: Int32):
    """Unit row: its neighbour count from the CSR row starts; the last unit writes the edge count after the rows
    (`vd[n]`, as the runner's neighbourhood kernels leave it)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n):
        vd.unsafe_store(i, starts.unsafe_load(i + 1) - starts.unsafe_load(i))
    elif i == Int(n):
        vd.unsafe_store(i, starts.unsafe_load(i))


def dbscan_fit_given(
    ctx: DeviceContext, starts_address: Int, cols_address: Int, n_rows: Int, n_features: Int, edges: Int, eps: Float64,
    min_pts: Int, max_iterations: Int, metric: Int, out_labels_address: Int, sample_weight_address: Int,
    out_core_address: Int,
) raises -> Int:
    """The module note's fit. `starts_address`: n_rows + 1 host int32 row starts; `cols_address`: `edges` host int32
    neighbour rows; or (lane w997) both NEGATIVE: THE FOLD X WORDS of the slots a device search left them in, which
    the caller owns and frees after this returns (the copies out of them are queued on `ctx` and done at the
    synchronize before the labels come down). `out_labels_address`: n_rows host int32 labels (scikit-learn's convention); `sample_weight_address`
    (0: none): n_rows host float32, or a slot's negative word; `out_core_address` (0: not wanted): n_rows host uint8, the core mask.
    `n_features`, `eps` and `metric` name the fit in the identity trace only. Returns the propagation passes."""
    if n_rows < 1:
        raise Error("No rows in the input array. DBSCAN cannot be fitted!")
    if edges < 0 or edges > 2147483647:
        raise Error("ValueError: mojolearn DBSCAN: the neighbourhoods hold " + String(edges) + " pairs, more than "
            + "the 2147483647 one int32 CSR holds; pass algorithm='auto', which splits the rows into batches")
    var cap = max_iterations
    if cap <= 0:
        cap = n_rows + 1  # DEVIATION 519: the fixed point, bounded by the path length (dbscan/estimator.mojo)
    var has_weights = sample_weight_address != 0
    var ex_scan = ctx.enqueue_create_buffer[DType.int32](n_rows + 1)
    var col_ind = ctx.enqueue_create_buffer[DType.int32](max(edges, 1))
    var vd = ctx.enqueue_create_buffer[DType.int32](n_rows + 1)
    var core = ctx.enqueue_create_buffer[DType.uint8](n_rows)
    var labels = ctx.enqueue_create_buffer[DType.int32](n_rows)
    var work_buffer = ctx.enqueue_create_buffer[DType.int32](n_rows)
    var block_sums = ctx.enqueue_create_buffer[DType.int32](scan_blocks_needed(n_rows) + 1)
    var d_flag = ctx.enqueue_create_buffer[DType.int32](DBSCAN_CC_FLAG_CELLS)
    var h_flag = ctx.enqueue_create_host_buffer[DType.int32](DBSCAN_CC_FLAG_CELLS)
    var weights = ctx.enqueue_create_buffer[DType.float32](n_rows if has_weights else 1)
    var wght_sum = ctx.enqueue_create_buffer[DType.float32](n_rows if has_weights else 1)
    # THE CSR AS THE TREE LEFT IT ON THE DEVICE (lane w997; OPEN_WORK E2 (1)): negative address words are THE FOLD X
    # WORDS of the two slots the search wrote (cluster/space_tree_device.mojo `space_tree_radius_device_handed`), read on
    # this image's context by one device copy each, into the int32 buffers through a float32 view of their words (a byte
    # copy: core/device_store.mojo): no download between the search and the labels, no launch, and no host address is
    # made a pointer. Host addresses (a caller that holds the CSR in host words) upload as before; one compare a fit
    # either way.
    if starts_address < 0:
        if edges > 0 and cols_address >= 0:
            raise Error("mojolearn: internal error (please report it): DBSCAN's fit from given neighbours takes both arrays of the CSR in slots, or both "
                + "at host addresses")
        fold_x_fill(ctx, ex_scan.create_sub_buffer[DType.float32](0, n_rows + 1), starts_address, n_rows + 1)
        if edges > 0:
            fold_x_fill(ctx, col_ind.create_sub_buffer[DType.float32](0, edges), cols_address, edges)
    else:
        ctx.enqueue_copy(dst_buf=ex_scan,
                         src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=starts_address))
        if edges > 0:
            ctx.enqueue_copy(dst_buf=col_ind,
                             src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=cols_address))
    ctx.enqueue_function[given_degree_kernel](
        ex_scan.unsafe_ptr(), vd.unsafe_ptr(), Int32(n_rows),
        grid_dim=((n_rows + 1 + GIVEN_TPB - 1) // GIVEN_TPB, 1, 1), block_dim=(GIVEN_TPB, 1, 1))
    if has_weights:
        # host words, or (audit w1011a) the slot a fold's weights were gathered into
        fold_x_fill(ctx, weights, sample_weight_address, n_rows)
        ctx.synchronize()
        weighted_vertex_deg_csr(ctx, wght_sum, ex_scan, col_ind, weights, n_rows)
        ctx.synchronize()
        core_points_compute_weighted(ctx, wght_sum, core, min_pts, 0, n_rows)
    else:
        ctx.synchronize()
        core_points_compute(ctx, vd, core, min_pts, 0, n_rows)
    ctx.synchronize()
    var passes = weak_cc_batched(ctx, labels, ex_scan, col_ind, core, d_flag, h_flag, n_rows, 0, n_rows, cap)
    _dbscan_finish(ctx, labels, core, work_buffer, block_sums, n_rows, n_features, eps, min_pts, 1, metric,
                   has_weights, False)
    if out_labels_address < 0:  # (lane w1144) the word of a hand-off slot of int32 words
        fold_x_store_into(ctx, out_labels_address, labels, n_rows)
    else:
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=out_labels_address),
                         src_buf=labels)
    if out_core_address != 0:
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=out_core_address),
                         src_buf=core)
    ctx.synchronize()
    _ = ex_scan^  # read by the launches through their addresses: named after the synchronize
    _ = col_ind^
    _ = vd^
    _ = core^
    _ = labels^
    _ = work_buffer^
    _ = block_sums^
    _ = d_flag^
    _ = h_flag^
    _ = weights^
    _ = wght_sum^
    return passes
