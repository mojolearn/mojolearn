# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of ensemble/tree_class_weight.mojo: the class weight of each row a tree drew, from the class codes
of its draws in the order they were drawn. Three launches a tree of a fit that asks class_weight='balanced_subsample'
(the counts zeroed, the counts, the weights), nothing read back; no other fit comes here."""
from std.atomic import Atomic
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_zero import enqueue_fill
from ensemble.tree_class_weight import tree_class_weight

comptime TREE_WEIGHT_TPB = 256


def tree_class_counts_kernel(
    codes: MutPointer[Int32, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
    n_classes: Int32,
):
    """`counts[c]` the draws of class c and `counts[n_classes]` the classes drawn at least once: the one thread that
    finds a class's count at 0 counts the class (integer atomics: no order enters the result)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var before = Atomic.fetch_add(counts.unsafe_offset(Int(codes.unsafe_load(i))), Int32(1))
    if before == Int32(0):
        _ = Atomic.fetch_add(counts.unsafe_offset(Int(n_classes)), Int32(1))


def tree_drawn_weights_kernel(
    codes: MutPointer[Int32, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    n_classes: Int32,
):
    """`dst[i]` = the class weight of draw i (`tree_class_weight`, the one body)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, tree_class_weight(
            n_in, counts.unsafe_load(Int(n_classes)), counts.unsafe_load(Int(codes.unsafe_load(i)))
        ))


def launch_tree_drawn_weights(
    ctx: DeviceContext,
    codes: MutPointer[Int32, MutUntrackedOrigin],
    mut counts: DeviceBuffer[DType.int32],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    n_classes: Int,
) raises:
    """The weights of the `n` draws whose class codes (each below `n_classes`) are at `codes`, into `dst`. `counts`
    holds n_classes + 1 words and may serve every tree of a fit: the queue runs in order. No wait; the caller keeps
    the three buffers until its next one."""
    enqueue_fill(ctx, counts, Int32(0))
    ctx.enqueue_function[tree_class_counts_kernel](
        codes, counts.unsafe_ptr(), Int32(n), Int32(n_classes),
        grid_dim=ceildiv(n, TREE_WEIGHT_TPB), block_dim=TREE_WEIGHT_TPB,
    )
    ctx.enqueue_function[tree_drawn_weights_kernel](
        codes, counts.unsafe_ptr(), dst, Int32(n), Int32(n_classes),
        grid_dim=ceildiv(n, TREE_WEIGHT_TPB), block_dim=TREE_WEIGHT_TPB,
    )
