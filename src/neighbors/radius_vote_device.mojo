# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device column of the radius-neighbour vote (lane radius-est-1): one
thread per query row over the row bodies of neighbors/radius_vote.mojo (the
host column runs the same bodies), uploads of the CSR and the fit-time
tables once per call, one download of the answer. Compiled into the GPU base
binding only (neighbors/ops_entry_device.mojo); the CPU image never imports
this module, so it carries no GPU import.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from std.atomic import Atomic
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_i32
from neighbors.radius_vote import (
    RN_TPB, RnVoteRequest, rn_weights_row, rn_tally_row_i32, rn_vote_row, rn_regress_row, rn_weight_refuse,
)

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _I64P = MutPointer[Int64, MutAnyOrigin]
comptime _F32P = MutPointer[Float32, MutAnyOrigin]


# ------------------------------------------------------------------ device kernels


def rn_weights_kernel(starts: _I32P, ids: _I64P, dist: _F32P, w: _F32P, flag: _I32P, nq: Int32, skip_self: Int32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(nq):
        return
    var f = rn_weights_row(row, starts, ids, dist, w, Int(skip_self))
    if f != 0:
        flag.unsafe_store(0, f)


def rn_tally_kernel(starts: _I32P, ids: _I64P, codes: _I32P, codes_offset: Int64, w: _F32P, weighted: Int32,
                    skip_self: Int32, dst: _F32P, out_offset: Int64, n_classes: Int32, outlier_col: Int32,
                    counts: _I32P, write_counts: Int32, nq: Int32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(nq):
        return
    var kept = rn_tally_row_i32(row, starts, ids, codes, Int(codes_offset), w, Int(weighted), Int(skip_self), dst,
                                Int(out_offset), Int(n_classes), Int(outlier_col))
    if write_counts != 0:
        counts.unsafe_store(row, Int32(kept))


def rn_vote_kernel(proba: _F32P, out_offset: Int64, n_classes: Int32, uniq: _I32P, uniq_offset: Int32,
                   has_outlier: Int32, outlier_value: Int32, labels: _I32P, n_outputs: Int32, output: Int32,
                   nq: Int32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(nq):
        return
    rn_vote_row(row, proba, Int(out_offset), Int(n_classes), uniq, Int(uniq_offset), Int(has_outlier),
                outlier_value, labels, Int(n_outputs), Int(output))


def rn_regress_kernel(starts: _I32P, ids: _I64P, targets: _F32P, targets_offset: Int64, w: _F32P, weighted: Int32,
                      skip_self: Int32, dst: _F32P, n_outputs: Int32, output: Int32, counts: _I32P,
                      write_counts: Int32, nq: Int32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(nq):
        return
    var kept = rn_regress_row(row, starts, ids, targets, Int(targets_offset), w, Int(weighted), Int(skip_self), dst,
                              Int(n_outputs), Int(output))
    if write_counts != 0:
        counts.unsafe_store(row, Int32(kept))


def rn_code_counts_kernel(codes: _I32P, n: Int32, n_classes: Int32, counts: _I32P):
    """One thread a row: its class's count one higher (an integer sum: order-free). A code outside 0 .. n_classes - 1 is
    counted nowhere (the codes were made of the labels: `nb_code_counts_device`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    var c = codes[unsafe_offset=i]
    if c >= 0 and c < n_classes:
        _ = Atomic.fetch_add(counts.unsafe_offset(Int(c)), Int32(1))


# ------------------------------------------------------------------ device column


def nb_code_counts_device(ctx: DeviceContext, codes: Int, counts: Int, n: Int, n_classes: Int) raises:
    """NB_OP_CODE_COUNTS (lane w1090d): how many of the `n` int32 codes at `codes` (a host address or a hand-off slot's
    negative word) each class has, into the host int32 words `counts`: the histogram of neighbors/radius_vote.mojo
    `rn_most_frequent_code` where the codes lie. One launch, one download. Synchronized before it returns."""
    if n < 1 or n_classes < 1:
        raise Error("neighbors ops: code counts need rows and classes")
    var d_codes = ctx.enqueue_create_buffer[DType.int32](n)
    fold_x_fill_i32(ctx, d_codes, codes, n)
    var d_counts = ctx.enqueue_create_buffer[DType.int32](n_classes)
    ctx.enqueue_memset(d_counts, Int32(0))
    ctx.enqueue_function[rn_code_counts_kernel](
        d_codes.unsafe_ptr(), Int32(n), Int32(n_classes), d_counts.unsafe_ptr(), grid_dim=(_grid(n), 1, 1),
        block_dim=(RN_TPB, 1, 1))
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts), src_buf=d_counts)
    ctx.synchronize()
    _ = d_codes^
    _ = d_counts^


def _grid(nq: Int) -> Int:
    return (nq + RN_TPB - 1) // RN_TPB


def radius_vote_device(ctx: DeviceContext, req: RnVoteRequest, classify: Bool) raises:
    """The vote on the device: the CSR, the fit-time codes or targets and the
    small class tables uploaded once, the weights launch (weights
    'distance'), then per output (a driver loop over the model's outputs,
    a few at most) one tally and one vote launch (classifier) or one average
    launch (regressor) over every query row, and one download of the
    answer. Synchronized before it returns."""
    var nq = req.n_queries
    if nq <= 0:
        return
    var nnz = max(req.nnz, 1)
    var d_starts = ctx.enqueue_create_buffer[DType.int32](nq + 1)
    var d_ids = ctx.enqueue_create_buffer[DType.int64](nnz)
    var d_w = ctx.enqueue_create_buffer[DType.float32](nnz)
    var d_counts = ctx.enqueue_create_buffer[DType.int32](nq)
    var y_count = max(req.n_outputs * req.n_index, 1)
    ctx.enqueue_copy(dst_buf=d_starts, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=req.starts))
    if req.nnz > 0:
        ctx.enqueue_copy(dst_buf=d_ids, src_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=req.ids))
    if req.weighted and req.nnz > 0:
        var d_dist = ctx.enqueue_create_buffer[DType.float32](nnz)
        ctx.enqueue_copy(dst_buf=d_dist, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=req.dist))
        var d_flag = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(d_flag, Int32(0))
        ctx.enqueue_function[rn_weights_kernel](
            d_starts.unsafe_ptr(), d_ids.unsafe_ptr(), d_dist.unsafe_ptr(), d_w.unsafe_ptr(), d_flag.unsafe_ptr(),
            Int32(nq), Int32(1 if req.skip_self else 0), grid_dim=(_grid(nq), 1, 1), block_dim=(RN_TPB, 1, 1))
        var h_flag = List[Int32](length=1, fill=Int32(0))
        ctx.enqueue_copy(dst_ptr=h_flag.unsafe_ptr(), src_buf=d_flag)
        ctx.synchronize()
        var flag = Int(h_flag[0])
        _ = h_flag^
        _ = d_flag^
        _ = d_dist^
        rn_weight_refuse(flag)
    var weighted = Int32(1 if req.weighted else 0)
    var skip = Int32(1 if req.skip_self else 0)
    if classify:
        var total = 0
        for j in range(req.n_outputs):  # driver-loop: over the model's outputs (class counts)
            total += req.n_classes[j]
        var d_codes = ctx.enqueue_create_buffer[DType.int32](y_count)
        fold_x_fill_i32(ctx, d_codes, req.y, req.n_outputs * req.n_index)  # (host codes, or the state's slot of them)
        var d_proba = ctx.enqueue_create_buffer[DType.float32](max(nq * total, 1))
        var d_uniq = ctx.enqueue_create_buffer[DType.int32](max(total, 1))
        ctx.enqueue_copy(dst_buf=d_uniq, src_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=req.uniq))
        var d_labels = ctx.enqueue_create_buffer[DType.int32](nq * req.n_outputs)
        var outliers = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=req.outlier_values)
        var offset = 0
        var class_offset = 0
        for j in range(req.n_outputs):  # driver-loop: over the model's outputs, one launch pair each
            ctx.enqueue_function[rn_tally_kernel](
                d_starts.unsafe_ptr(), d_ids.unsafe_ptr(), d_codes.unsafe_ptr(), Int64(j * req.n_index),
                d_w.unsafe_ptr(), weighted, skip, d_proba.unsafe_ptr(), Int64(offset), Int32(req.n_classes[j]),
                Int32(req.outlier_cols[j]), d_counts.unsafe_ptr(), Int32(1 if j == 0 else 0), Int32(nq),
                grid_dim=(_grid(nq), 1, 1), block_dim=(RN_TPB, 1, 1))
            if not req.want_proba:
                ctx.enqueue_function[rn_vote_kernel](
                    d_proba.unsafe_ptr(), Int64(offset), Int32(req.n_classes[j]), d_uniq.unsafe_ptr(),
                    Int32(class_offset), Int32(1 if req.has_outlier else 0), outliers[unsafe_offset=j], d_labels.unsafe_ptr(),
                    Int32(req.n_outputs), Int32(j), Int32(nq), grid_dim=(_grid(nq), 1, 1), block_dim=(RN_TPB, 1, 1))
            offset += nq * req.n_classes[j]
            class_offset += req.n_classes[j]
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=req.counts), src_buf=d_counts)
        # the probabilities to the caller's address, or into the hand-off slot a negative one names (lane w1041;
        # core/member_abi.mojo MEMBER_DEVICE_DST_PREDICT); the one wait of the call
        if req.want_proba:
            fold_x_emit(ctx, d_proba, req.proba, nq * total)
        else:
            ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=req.labels),
                             src_buf=d_labels)
            ctx.synchronize()
        _ = d_codes^
        _ = d_proba^
        _ = d_uniq^
        _ = d_labels^
    else:
        var d_targets = ctx.enqueue_create_buffer[DType.float32](y_count)
        fold_x_fill(ctx, d_targets, req.y, req.n_outputs * req.n_index)  # (as the codes above)
        var d_out = ctx.enqueue_create_buffer[DType.float32](nq * req.n_outputs)
        for j in range(req.n_outputs):  # driver-loop: over the model's outputs, one launch each
            ctx.enqueue_function[rn_regress_kernel](
                d_starts.unsafe_ptr(), d_ids.unsafe_ptr(), d_targets.unsafe_ptr(), Int64(j * req.n_index),
                d_w.unsafe_ptr(), weighted, skip, d_out.unsafe_ptr(), Int32(req.n_outputs), Int32(j),
                d_counts.unsafe_ptr(), Int32(1 if j == 0 else 0), Int32(nq),
                grid_dim=(_grid(nq), 1, 1), block_dim=(RN_TPB, 1, 1))
        ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=req.counts), src_buf=d_counts)
        fold_x_emit(ctx, d_out, req.labels, nq * req.n_outputs)  # (as above; waits)
        _ = d_targets^
        _ = d_out^
    _ = d_starts^
    _ = d_ids^
    _ = d_w^
    _ = d_counts^


