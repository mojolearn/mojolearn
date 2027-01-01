# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of ensemble/tree_class_weight.mojo: the class weight of each row a tree drew, from the class codes
of its draws in the order they were drawn. Three launches a tree of a fit that asks class_weight='balanced_subsample'
(the counts zeroed, the counts, the weights), nothing read back; no other fit comes here. Several outputs take five more
(`launch_tree_drawn_weights_multi`), nothing read back either."""
from std.atomic import Atomic
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_zero import enqueue_fill
from core.device_fold import FOLD_TOTAL_AT, launch_sum_f32_fixed
from ensemble.tree_class_weight import (
    TREE_POWER_BIAS, tree_class_weight, tree_draw_aligned, tree_draw_product, tree_draw_scaled,
)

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


def tree_output_counts_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    codes: MutPointer[Int32, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
    n_outputs: Int32,
    stride: Int32,
):
    """`tree_class_counts_kernel` of each output, a thread a draw and output: the draws of class c of output o at
    o * stride + c, the classes drawn of output o at n_outputs * stride + o."""
    var q = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var width = Int(n_outputs)
    if q >= Int(n_in) * width:
        return
    var i = q // width
    var o = q - i * width
    var c = Int(codes.unsafe_load(Int(rows.unsafe_load(i)) * width + o))
    var before = Atomic.fetch_add(counts.unsafe_offset(o * Int(stride) + c), Int32(1))
    if before == Int32(0):
        _ = Atomic.fetch_add(counts.unsafe_offset(width * Int(stride) + o), Int32(1))


def tree_draw_top_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    codes: MutPointer[Int32, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
    n_outputs: Int32,
    stride: Int32,
):
    """The largest power of two of the draws' products, plus TREE_POWER_BIAS, into the word behind the counts: an integer
    maximum, no order enters it."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var power = Int32(0)
    _ = tree_draw_product(codes, Int(rows.unsafe_load(i)), counts, n_in, Int(n_outputs), Int(stride), power)
    _ = Atomic.max(counts.unsafe_offset(Int(n_outputs) * (Int(stride) + 1)), power + Int32(TREE_POWER_BIAS))


def tree_draw_aligned_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    codes: MutPointer[Int32, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    n_outputs: Int32,
    stride: Int32,
):
    """`dst[i]` = the product of draw i against the largest power."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var power = Int32(0)
    var product = tree_draw_product(
        codes, Int(rows.unsafe_load(i)), counts, n_in, Int(n_outputs), Int(stride), power
    )
    var top = counts.unsafe_load(Int(n_outputs) * (Int(stride) + 1)) - Int32(TREE_POWER_BIAS)
    dst.unsafe_store(i, tree_draw_aligned(product, power, top))


def tree_draw_scaled_kernel(weights: MutPointer[Float32, MutAnyOrigin], total: MutPointer[Float32, MutAnyOrigin],
                            top: MutPointer[Int32, MutAnyOrigin], told: MutPointer[Float32, MutAnyOrigin], n_in: Int32):
    """The tree's weights brought to the sum n, `total[0]` their own; that sum and the power `top[0]` holds into `told`, the
    words `tree_weight_share` reads on the host (a power is exact in float32)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        weights.unsafe_store(i, tree_draw_scaled(weights.unsafe_load(i), n_in, total.unsafe_load(0)))
    if i == 0:
        told.unsafe_store(0, total.unsafe_load(0))
        told.unsafe_store(1, (top.unsafe_load(0) - Int32(TREE_POWER_BIAS)).cast[DType.float32]())


def tree_multi_count_words(n_outputs: Int, stride: Int) -> Int:
    """The words of `launch_tree_drawn_weights_multi`'s `counts`."""
    return n_outputs * (stride + 1) + 1


def launch_tree_drawn_weights_multi(
    ctx: DeviceContext,
    rows: MutPointer[Int32, MutUntrackedOrigin],
    codes: MutPointer[Int32, MutUntrackedOrigin],
    mut counts: DeviceBuffer[DType.int32],
    mut sums: DeviceBuffer[DType.float32],
    dst: MutPointer[Float32, MutUntrackedOrigin],
    told: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    n_outputs: Int,
    stride: Int,
) raises:
    """The weights of `n` draws over several outputs (ensemble/tree_class_weight.mojo) into `dst`: `rows[i]` the row of
    draw i in `codes`, rows x n_outputs, each code below `stride`. `counts` holds `tree_multi_count_words` words, `sums`
    FOLD_TOTAL_AT + 1; both may serve every tree of a fit: the queue runs in order. `told`, two words of the tree's own:
    the sum and the power of its products (`tree_weight_share`). No wait; the caller keeps the buffers until its next one."""
    enqueue_fill(ctx, counts, Int32(0))
    ctx.enqueue_function[tree_output_counts_kernel](
        rows, codes, counts.unsafe_ptr(), Int32(n), Int32(n_outputs), Int32(stride),
        grid_dim=ceildiv(n * n_outputs, TREE_WEIGHT_TPB), block_dim=TREE_WEIGHT_TPB,
    )
    ctx.enqueue_function[tree_draw_top_kernel](
        rows, codes, counts.unsafe_ptr(), Int32(n), Int32(n_outputs), Int32(stride),
        grid_dim=ceildiv(n, TREE_WEIGHT_TPB), block_dim=TREE_WEIGHT_TPB,
    )
    ctx.enqueue_function[tree_draw_aligned_kernel](
        rows, codes, counts.unsafe_ptr(), dst, Int32(n), Int32(n_outputs), Int32(stride),
        grid_dim=ceildiv(n, TREE_WEIGHT_TPB), block_dim=TREE_WEIGHT_TPB,
    )
    launch_sum_f32_fixed(ctx, sums, dst, n)
    ctx.enqueue_function[tree_draw_scaled_kernel](
        dst, sums.unsafe_ptr().unsafe_offset(FOLD_TOTAL_AT),
        counts.unsafe_ptr().unsafe_offset(n_outputs * (stride + 1)), told, Int32(n),
        grid_dim=ceildiv(n, TREE_WEIGHT_TPB), block_dim=TREE_WEIGHT_TPB,
    )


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
