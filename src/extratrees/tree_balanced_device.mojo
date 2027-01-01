# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ExtraTreesClassifier(bootstrap=True, class_weight='balanced_subsample') on the device: every tree weighs its own draws
by the class weights counted over them (ensemble/tree_class_weight.mojo, of one output or several), times the sample
weights where the fit has some. The CPU column's is extratrees/host_estimator.mojo `fit_trees_balanced_host`.

THE TREES GROW TOGETHER, in the trainer's own launches: `DeviceDataset.d_weights` holds a plane of row weights a tree and a
kernel finds its node's plane from the node's place in `row_ids` (kernels/builder_kernels_impl.mojo `tree_weight_plane`).
A batch is as many trees as fit the trainer's own budget of rows (FOREST_ROW_SLOT_CAP), a plane counted as its rows. A
tree's weights are made by the launches a random forest's are (ensemble/tree_class_weight_device.mojo), queued tree after
tree without a wait. Each tree has its own fixed-point scale and least leaf weight, so a tree does not depend on the trees
grown beside it. Without sample weights a tree's weights sum to its draws, of several outputs too, and the trainer waits for
nothing; with them the trees' sums come home together, one wait a batch. A tree's draws are made twice, here to weigh them
and in the trainer to grow on them: the same launch of the same words.

Only a fit that asks the word comes here. No state."""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.device_fold import FOLD_TOTAL_AT, launch_sum_f32_fixed
from core.device_room import device_room
from core.fold_x_device import fold_x_fill
from ensemble.tree_class_weight import tree_weight_share
from ensemble.tree_class_weight_device import (
    launch_tree_drawn_weights, launch_tree_drawn_weights_multi, tree_multi_count_words,
)
from extratrees.checks.fixed_point import choose_scale
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    DeviceDataset, FOREST_ROW_SLOT_CAP, fill_row_slots, train_forest_classification_device,
)
from extratrees.impl.decisiontree.decisiontree import DecisionTreeParams
from extratrees.impl.decisiontree.flatnode import TreeMetaDataNode
from xtrees.common.label_bounds_host import weighted_label
from xtrees.common.weight_scan_device import device_scan_weights

comptime _TPB = 256


def _drawn_codes_kernel(
    codes: MutPointer[Int32, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin],
    dst: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
):
    """`dst[i]` = the class code of draw i's row."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, codes.unsafe_load(Int(rows.unsafe_load(i))))


def _drawn_product_kernel(
    sample: MutPointer[Float32, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin],
    weights: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
):
    """`weights[i]` times the sample weight of draw i's row: `weighted_label`, one product flushed."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        weights.unsafe_store(i, weighted_label(sample.unsafe_load(Int(rows.unsafe_load(i))), weights.unsafe_load(i)))


def _drawn_units_kernel(
    weights: MutPointer[Float32, MutAnyOrigin],
    rows: MutPointer[Int32, MutAnyOrigin],
    units: MutPointer[Int32, MutAnyOrigin],
    scales: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    draws: Int32,
    n_rows: Int32,
):
    """The fixed-point units of draw i's weight at its row of its tree's plane, at the tree's scale
    (`et_quantize_weights_kernel`'s truncation). A row drawn twice is written twice with one word; a row its tree did not
    draw is never read."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        var t = i // Int(draws)
        units.unsafe_store(
            t * Int(n_rows) + Int(rows.unsafe_load(i)), Int32(Int(weights.unsafe_load(i) * scales.unsafe_load(t)))
        )


def fit_trees_balanced_device[MISSING: Bool = False](
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    params: DecisionTreeParams,
    tree_ids: List[Int32],
    seed: UInt64,
    draws: Int32,
    weights_addr: Int,
    min_weight_fraction: Float64,
) raises -> List[TreeMetaDataNode[DType.float32]]:
    """The trees `tree_ids`, each on its own `draws` bootstrap rows weighed as the module note says. `params` holds the
    least leaf weight unfolded: it is read in weight units, tree by tree. `weights_addr`: the fit's float32 sample
    weights, host words or a slot's word, 0 for none."""
    var n = Int(draws)
    var n_rows = Int(dataset.n_rows)
    var n_classes = Int(dataset.n_classes)
    # a multi-output fit's labels are its rows x n_outputs codes, `stride` classes an output, read at the draws' rows
    var n_outputs = Int(dataset.n_outputs)
    var stride = Int(dataset.stride)
    var trees = len(tree_ids)
    # lane w1383: fewer where the device has less free (core/device_room.mojo); a tree holds its draws' rows, codes and
    # weights here, its two sets of row ids in the trainer, and its plane
    var at_once = max(1, min(trees, FOREST_ROW_SLOT_CAP // max(n, n_rows)))
    at_once = max(1, device_room(ctx, at_once, 20 * n + 4 * n_rows))
    var weighs = weights_addr != 0  # else a tree's weights sum to its draws
    var rows = ctx.enqueue_create_buffer[DType.int32](at_once * n)
    var codes = ctx.enqueue_create_buffer[DType.int32](at_once * n if n_outputs == 1 else 1)
    # (the counts and the fold of one tree serve every tree: the one queue runs in order)
    var counts = ctx.enqueue_create_buffer[DType.int32](
        tree_multi_count_words(n_outputs, stride) if n_outputs > 1 else n_classes + 1
    )
    var sums = ctx.enqueue_create_buffer[DType.float32](FOLD_TOTAL_AT + 1 if n_outputs > 1 or weighs else 1)
    # three words a tree: the two of `tree_weight_share`, of several outputs, and the sum of its weights, of sample weights
    var told = ctx.enqueue_create_buffer[DType.float32](3 * at_once)
    var h_told = ctx.enqueue_create_host_buffer[DType.float32](3 * at_once)
    var weights = ctx.enqueue_create_buffer[DType.float32](at_once * n)
    var scales = ctx.enqueue_create_buffer[DType.float32](at_once)
    var h_scales = ctx.enqueue_create_host_buffer[DType.float32](at_once)
    var h_least = ctx.enqueue_create_host_buffer[DType.int64](at_once)
    var sample = ctx.enqueue_create_buffer[DType.float32](n_rows if weights_addr != 0 else 1)
    if weights_addr != 0:
        fold_x_fill(ctx, sample, weights_addr, n_rows)
        var given = device_scan_weights(ctx, sample, n_rows)
        if given.bad:
            raise Error("sample weights must be finite and nonnegative")
        if not (given.total > 0.0):
            raise Error("sample weights must have positive total")
    dataset.d_weights = ctx.enqueue_create_buffer[DType.int32](at_once * n_rows)
    dataset.d_tree_least = ctx.enqueue_create_buffer[DType.int64](at_once)
    dataset.weighted = True
    dataset.weight_scale = 1.0
    dataset.min_weight_units = Int64(0)
    dataset.tree_slot_rows = draws
    var rows_at = rows.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var codes_at = codes.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var weights_at = weights.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var told_at = told.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var labels_at = dataset.d_labels.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
    var grown = List[TreeMetaDataNode[DType.float32]](capacity=trees)
    var first = 0
    while first < trees:  # driver-loop: over the batches of trees (module note)
        var g = min(at_once, trees - first)
        var total = g * n
        var grid = ceildiv(total, _TPB)
        fill_row_slots(ctx, rows, g, draws, dataset.n_rows, True, tree_ids, first, seed)
        if n_outputs == 1:
            ctx.enqueue_function[_drawn_codes_kernel](
                labels_at, rows_at, codes_at, Int32(total), grid_dim=grid, block_dim=_TPB,
            )
        for t in range(g):  # driver-loop: over the batch's trees, their class weights, no wait
            if n_outputs > 1:
                launch_tree_drawn_weights_multi(
                    ctx, rows_at.unsafe_offset(t * n), labels_at, counts, sums, weights_at.unsafe_offset(t * n),
                    told_at.unsafe_offset(3 * t), n, n_outputs, stride,
                )
            else:
                launch_tree_drawn_weights(
                    ctx, codes_at.unsafe_offset(t * n), counts, weights_at.unsafe_offset(t * n), n, n_classes,
                )
        if weights_addr != 0:
            ctx.enqueue_function[_drawn_product_kernel](
                sample.unsafe_ptr(), rows.unsafe_ptr(), weights.unsafe_ptr(), Int32(total), grid_dim=grid, block_dim=_TPB,
            )
            for t in range(g):  # driver-loop: over the batch's trees, the sum of each one's weights, no wait
                launch_sum_f32_fixed(ctx, sums, weights_at.unsafe_offset(t * n), n)
                ctx.enqueue_copy(
                    dst_buf=told.create_sub_buffer[DType.float32](3 * t + 2, 1),
                    src_buf=sums.create_sub_buffer[DType.float32](FOLD_TOTAL_AT, 1),
                )
        if weighs or n_outputs > 1:
            ctx.enqueue_copy(dst_ptr=h_told.unsafe_ptr(), src_buf=told)
        if weighs:
            ctx.synchronize()
        for t in range(g):  # driver-loop: over the batch's trees, a scale each
            var whole = Float64(n)
            if weighs:
                # the draws' weights are finite and nonnegative each (`given`): a sum that is not passed float32's range
                whole = Float64(h_told.unsafe_ptr().unsafe_load(3 * t + 2))
                if whole - whole != 0.0:
                    raise Error("sample weights must be finite and nonnegative")
                if not (whole > 0.0):
                    raise Error("sample weights must have positive total")
            # every draw is in the sum, as often as it was drawn, so the sum bounds every node's (no bootstrap's bound)
            var scale = choose_scale(whole, n)
            if scale < Float64(1.1754943508222875e-38) or scale > Float64(1.7014118346046923e38):
                raise Error("sample weights exceed the Float32 fixed-point scale range")
            # the ceiling of the least leaf weight in units, as `DeviceDataset.set_row_weights_device`'s
            var least = min_weight_fraction * whole * scale
            var need = Int64(Int(least))
            if Float64(Int(need)) < least:
                need += 1
            h_scales.unsafe_ptr().unsafe_store(t, Float32(scale))
            h_least.unsafe_ptr().unsafe_store(t, need)
        ctx.enqueue_copy(dst_buf=scales, src_ptr=h_scales.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=dataset.d_tree_least, src_ptr=h_least.unsafe_ptr())
        ctx.enqueue_function[_drawn_units_kernel](
            weights.unsafe_ptr(), rows.unsafe_ptr(), dataset.d_weights.unsafe_ptr(), scales.unsafe_ptr(), Int32(total),
            draws, dataset.n_rows, grid_dim=grid, block_dim=_TPB,
        )
        var batch = List[Int32](capacity=g)
        for t in range(g):  # small-loop(the batch's tree ids)
            batch.append(tree_ids[first + t])
        # the trainer drains the queue before it returns its trees, so the host words above are free again after it
        var made = train_forest_classification_device[MISSING](
            ctx, dataset, params, batch, seed, bootstrap=True, n_sampled_rows=draws,
        )
        for t in range(g):  # driver-loop: over the batch's trees
            made[t].weight_scale = h_scales.unsafe_ptr().unsafe_load(t)
            if n_outputs > 1:
                made[t].weight_share = tree_weight_share(
                    h_told.unsafe_ptr().unsafe_load(3 * t), Int32(Int(h_told.unsafe_ptr().unsafe_load(3 * t + 1))), n
                )
        grown.extend(made^)
        first += g
    ctx.synchronize()
    dataset.tree_slot_rows = Int32(0)
    dataset.first_plane = 0
    _ = rows^  # (read by the launches above through their addresses)
    _ = codes^
    _ = counts^
    _ = sums^
    _ = told^
    _ = h_told^
    _ = weights^
    _ = scales^
    _ = h_scales^
    _ = h_least^
    _ = sample^
    return grown^
