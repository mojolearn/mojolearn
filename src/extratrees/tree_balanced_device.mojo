# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ExtraTreesClassifier(bootstrap=True, class_weight='balanced_subsample') on the device: every tree weighs its own draws
by the class weights counted over them (ensemble/tree_class_weight.mojo), times the sample weights where the fit has some.
The CPU column's is extratrees/host_estimator.mojo `fit_trees_balanced_host`.

ONE TREE AFTER ANOTHER, each parallel over its rows and nodes. The forest trainer grows every tree in the same launches
because they share one plane of row weights; here each tree has its own, so each is grown by the trainer's one-tree call,
whose tree u is the forest's tree u (every draw is a function of the seed, the tree and the node). A tree's draws are made
twice, here to weigh them and in the trainer to grow on them: the same launch of the same words. Only a fit that asks the
word comes here. No state."""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.device_fold import FOLD_TOTAL_AT
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill
from ensemble.tree_class_weight_device import (
    launch_tree_drawn_weights, launch_tree_drawn_weights_multi, tree_multi_count_words,
)
from extratrees.checks.fixed_point import choose_scale
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    DeviceDataset, fill_row_slots, train_forest_classification_device,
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
    scale: Float32,
    n_in: Int32,
):
    """The fixed-point units of draw i's weight at its row (`et_quantize_weights_kernel`'s truncation). A row drawn twice
    is written twice with one word."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        units.unsafe_store(Int(rows.unsafe_load(i)), Int32(Int(weights.unsafe_load(i) * scale)))


def fit_trees_balanced_device[MISSING: Bool = False](
    ctx: DeviceContext,
    mut dataset: DeviceDataset,
    params: DecisionTreeParams,
    unweighted: DecisionTreeParams,
    tree_ids: List[Int32],
    seed: UInt64,
    draws: Int32,
    weights_addr: Int,
    min_weight_fraction: Float64,
) raises -> List[TreeMetaDataNode[DType.float32]]:
    """The trees `tree_ids`, each on its own `draws` bootstrap rows weighed as the module note says. `unweighted` is
    `params` with the least leaf weight folded to a row count: a tree whose weights are all 1 is grown by it.
    `weights_addr`: the fit's float32 sample weights, host words or a slot's word, 0 for none."""
    var n = Int(draws)
    var n_rows = Int(dataset.n_rows)
    var n_classes = Int(dataset.n_classes)
    var grid = ceildiv(n, _TPB)
    var rows = ctx.enqueue_create_buffer[DType.int32](n)
    var codes = ctx.enqueue_create_buffer[DType.int32](n)
    # a multi-output fit's labels are its rows x n_outputs codes, `stride` classes an output, read at the draws' rows
    var n_outputs = Int(dataset.n_outputs)
    var stride = Int(dataset.stride)
    var counts = ctx.enqueue_create_buffer[DType.int32](
        tree_multi_count_words(n_outputs, stride) if n_outputs > 1 else n_classes + 1
    )
    var sums = ctx.enqueue_create_buffer[DType.float32](FOLD_TOTAL_AT + 1 if n_outputs > 1 else 1)
    var weights = ctx.enqueue_create_buffer[DType.float32](n)
    var sample = ctx.enqueue_create_buffer[DType.float32](n_rows if weights_addr != 0 else 1)
    if weights_addr != 0:
        fold_x_fill(ctx, sample, weights_addr, n_rows)
        var given = device_scan_weights(ctx, sample, n_rows)
        if given.bad:
            raise Error("sample weights must be finite and nonnegative")
        if not (given.total > 0.0):
            raise Error("sample weights must have positive total")
    dataset.d_weights = ctx.enqueue_create_buffer[DType.int32](n_rows)
    enqueue_fill(ctx, dataset.d_weights, Int32(0))
    var grown = List[TreeMetaDataNode[DType.float32]](capacity=len(tree_ids))
    for u in range(len(tree_ids)):  # driver-loop: over the trees, a fit each (module note)
        var one: List[Int32] = [tree_ids[u]]
        fill_row_slots(ctx, rows, 1, draws, dataset.n_rows, True, one, 0, seed)
        if n_outputs > 1:
            launch_tree_drawn_weights_multi(
                ctx, rows.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                dataset.d_labels.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), counts, sums,
                weights.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n, n_outputs, stride,
            )
        else:
            ctx.enqueue_function[_drawn_codes_kernel](
                dataset.d_labels.unsafe_ptr(), rows.unsafe_ptr(), codes.unsafe_ptr(), draws, grid_dim=grid,
                block_dim=_TPB,
            )
            launch_tree_drawn_weights(
                ctx, codes.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), counts,
                weights.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), n, n_classes,
            )
        if weights_addr != 0:
            ctx.enqueue_function[_drawn_product_kernel](
                sample.unsafe_ptr(), rows.unsafe_ptr(), weights.unsafe_ptr(), draws, grid_dim=grid, block_dim=_TPB,
            )
        var scan = device_scan_weights(ctx, weights, n)
        if not (scan.total > 0.0):
            raise Error("sample weights must have positive total")
        dataset.weighted = not scan.all_unit
        dataset.weight_scale = 1.0
        dataset.min_weight_units = Int64(0)
        if dataset.weighted:
            # every draw is in the sum, as often as it was drawn, so the sum bounds every node's (no bootstrap's bound)
            var scale = choose_scale(scan.total, n)
            if scale < Float64(1.1754943508222875e-38) or scale > Float64(1.7014118346046923e38):
                raise Error("sample weights exceed the Float32 fixed-point scale range")
            dataset.weight_scale = scale
            ctx.enqueue_function[_drawn_units_kernel](
                weights.unsafe_ptr(), rows.unsafe_ptr(), dataset.d_weights.unsafe_ptr(), Float32(scale), draws,
                grid_dim=grid, block_dim=_TPB,
            )
            if min_weight_fraction > 0.0:
                # the ceiling of the least leaf weight in units, as `DeviceDataset.set_row_weights_device`'s
                var least = min_weight_fraction * scan.total * scale
                var need = Int64(Int(least))
                if Float64(Int(need)) < least:
                    need += 1
                dataset.min_weight_units = need
        var trees = train_forest_classification_device[MISSING](
            ctx, dataset, params if dataset.weighted else unweighted, one, seed, bootstrap=True, n_sampled_rows=draws,
        )
        grown.append(trees.pop())
    ctx.synchronize()
    _ = rows^  # (read by the launches above through their addresses)
    _ = codes^
    _ = counts^
    _ = sums^
    _ = weights^
    _ = sample^
    return grown^
