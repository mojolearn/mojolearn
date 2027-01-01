# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of dbscan/given_distances.mojo: one thread a query over its row of distances, one launch a predict. The
distances and the labels' destination are host addresses or slots' words (core/fold_x_word.mojo)."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_i32
from dbscan.given_distances import GivenF32, GivenI32, nearest_core_label

comptime GIVEN_LABEL_TPB = 128


def label_given_kernel(distances: GivenF32, labels: GivenI32, dst: GivenI32, queries: Int64, m: Int64, eps: Float32):
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= Int(queries):
        return
    dst.unsafe_store(row, nearest_core_label(distances, labels, row, Int(m), eps))


def label_given_device(ctx: DeviceContext, distances: Int, labels: Int, dst: Int, queries: Int, m: Int, eps: Float64) raises:
    """`label_given_host` on the device. Waits."""
    var d_dist = ctx.enqueue_create_buffer[DType.float32](queries * m)
    var d_labels = ctx.enqueue_create_buffer[DType.int32](m)
    var d_answers = ctx.enqueue_create_buffer[DType.int32](queries)
    fold_x_fill(ctx, d_dist, distances, queries * m)
    fold_x_fill_i32(ctx, d_labels, labels, m)
    ctx.enqueue_function[label_given_kernel](
        d_dist.unsafe_ptr(), d_labels.unsafe_ptr(), d_answers.unsafe_ptr(), Int64(queries), Int64(m), Float32(eps),
        grid_dim=((queries + GIVEN_LABEL_TPB - 1) // GIVEN_LABEL_TPB, 1, 1), block_dim=(GIVEN_LABEL_TPB, 1, 1),
    )
    fold_x_emit(ctx, d_answers, dst, queries)  # (waits)
    _ = d_dist^
    _ = d_labels^
    _ = d_answers^
