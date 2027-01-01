# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device column of ensemble/tree_class_weight.mojo: the class weight of each row a tree drew, from the class codes
of its draws in the order they were drawn. Three launches a tree of a fit that asks class_weight='balanced_subsample'
(the counts zeroed, the counts, the weights), nothing read back; of several outputs, `weigh_tree_draws_outputs`. No other
fit comes here."""
from std.atomic import Atomic
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.abs_sum_blocked import device_abs_sum_blocked
from core.device_zero import enqueue_fill
from ensemble.tree_class_weight import tree_class_weight, tree_weight_factor
from xtrees.common.label_bounds_host import weighted_label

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


def tree_drawn_codes_kernel(
    rows: MutPointer[Int32, MutAnyOrigin],
    codes: MutPointer[Int32, MutAnyOrigin],
    dst: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
    outputs: Int32,
    output: Int32,
):
    """`dst[i]` = the class code at `output` of draw i's row, `codes` being rows x `outputs`."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, codes.unsafe_load(Int(rows.unsafe_load(i)) * Int(outputs) + Int(output)))


def tree_drawn_more_kernel(
    codes: MutPointer[Int32, MutAnyOrigin],
    counts: MutPointer[Int32, MutAnyOrigin],
    dst: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    n_classes: Int32,
):
    """`dst[i]` times the class weight of draw i at one more output (`weighted_label`, one product flushed)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, weighted_label(dst.unsafe_load(i), tree_class_weight(
            n_in, counts.unsafe_load(Int(n_classes)), counts.unsafe_load(Int(codes.unsafe_load(i)))
        )))


def tree_weights_times_kernel(dst: MutPointer[Float32, MutAnyOrigin], factor: Float32, n_in: Int32):
    """`dst[i]` times `factor` (`weighted_label`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, weighted_label(dst.unsafe_load(i), factor))


def weigh_tree_draws_outputs(
    ctx: DeviceContext,
    rows: MutPointer[Int32, MutUntrackedOrigin],
    codes: MutPointer[Int32, MutUntrackedOrigin],
    mut words: List[DeviceBuffer[DType.int32]],
    mut weights: DeviceBuffer[DType.float32],
    n: Int,
    outputs: Int,
    n_classes: Int,
) raises:
    """A tree of a fit of several outputs: the product over the outputs of the class weights of its `n` draws, whose rows
    are at `rows` and the rows' codes (rows x `outputs`, each below `n_classes`) at `codes`, into `weights`, multiplied to
    sum to `n` (`tree_weight_factor`). `words`: n_classes + 1 counts and n codes; they may serve every tree of a fit.
    Three launches and a zeroing an output, then the sum, which is read back: one wait a tree."""
    var grid = ceildiv(n, TREE_WEIGHT_TPB)
    # (two elements of one list in one launch: untracked pointers, not two mutable borrows of the list)
    var counts = words[0].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var of_draw = words[1].unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    for o in range(outputs):  # driver-loop: over the outputs
        ctx.enqueue_function[tree_drawn_codes_kernel](
            rows, codes, of_draw, Int32(n), Int32(outputs), Int32(o), grid_dim=grid, block_dim=TREE_WEIGHT_TPB,
        )
        enqueue_fill(ctx, words[0], Int32(0))
        ctx.enqueue_function[tree_class_counts_kernel](
            of_draw, counts, Int32(n), Int32(n_classes), grid_dim=grid, block_dim=TREE_WEIGHT_TPB,
        )
        if o == 0:
            ctx.enqueue_function[tree_drawn_weights_kernel](
                of_draw, counts, weights.unsafe_ptr(), Int32(n), Int32(n_classes),
                grid_dim=grid, block_dim=TREE_WEIGHT_TPB,
            )
        else:
            ctx.enqueue_function[tree_drawn_more_kernel](
                of_draw, counts, weights.unsafe_ptr(), Int32(n), Int32(n_classes),
                grid_dim=grid, block_dim=TREE_WEIGHT_TPB,
            )
    var factor = tree_weight_factor(n, device_abs_sum_blocked(ctx, weights, n))
    ctx.enqueue_function[tree_weights_times_kernel](
        weights.unsafe_ptr(), factor, Int32(n), grid_dim=grid, block_dim=TREE_WEIGHT_TPB,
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
