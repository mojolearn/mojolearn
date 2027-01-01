# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed model-array loops of the ExtraTrees host binding, moved word for word
from bindings/_mojolearn_trees_host.mojo."""
from core.host_parallel import host_parallelize
from ensemble.forest_export_binding_impl import (
    copy_forest_export_leaves, forest_export_target_moments, forest_export_tree_covers,
)
from ensemble.forest_importance_body import forest_export_gain
from extratrees.estimator import FitResult


def et_forest_lists(
    result: FitResult,
    mut offsets: List[Int64], mut colid: List[Int64], mut quesval: List[Float64],
    mut left_child: List[Int64], mut leaves: List[Float64],
):
    """The five model arrays `_forest_out` publishes, tree by tree."""
    var total = 0
    offsets.append(Int64(0))
    for t in range(len(result.forest.trees)):
        var n = result.forest.trees[t].num_nodes()
        total += n
        offsets.append(Int64(total))
        for i in range(n):
            var node = result.forest.trees[t].sparsetree[i]
            colid.append(Int64(Int(node.colid)))
            quesval.append(Float64(node.quesval))
            left_child.append(Int64(Int(node.left_child_id)))
        for i in range(len(result.forest.trees[t].vector_leaf)):
            leaves.append(Float64(result.forest.trees[t].vector_leaf[i]))


def _et_export_target_moments(
    model: FitResult,
    op: MutPointer[Int32, MutUntrackedOrigin],
    moments_addr: Int,
    nodes: Int,
) raises:
    """(lane w702) A MULTI-OUTPUT ExtraTrees regressor's node moments (`forest_export_target_moments`; a weighted
    leaf's second moment is per weight unit, `target_moment_term`) into the export's eighth array, tree by tree
    across the host's cores; `op` the export's node offsets, already written. Once per export of such a fit; every
    other export never calls it."""
    var targets = len(model.forest.trees[0].target_scales)
    var n_trees = len(model.forest.trees)
    for t in range(n_trees):  # driver-loop: over the fitted trees
        ref tree = model.forest.trees[t]
        if len(tree.target_scales) != targets or len(tree.leaf_moments) != 2 * targets * tree.num_nodes():
            raise Error("fitted ET leaf moments differ from export dimensions")

    def tree_task(t: Int) {imm model, imm op, imm moments_addr, imm targets}:
        ref tree = model.forest.trees[t]
        var base = Int(op[unsafe_offset=t])
        var words = Int(tree.leaf_moments.unsafe_ptr())
        var scales = Int(tree.target_scales.unsafe_ptr())
        var weighted = len(tree.leaf_units) > 0
        for i in range(tree.num_nodes()):  # small-loop(the tree's nodes)
            ref node = tree.sparsetree[i]
            forest_export_target_moments(moments_addr, base + i, Int(node.instance_count), node.left_child_id == -1,
                Int(tree.leaf_units[i]) if weighted else -1, tree.weight_scale, words + 16 * targets * i, scales,
                targets, weighted)

    host_parallelize(tree_task, n_trees, 16 * nodes * targets)  # (two float64 moments a node and target)


def et_export_into(
    model: FitResult,
    op: MutPointer[Int32, MutUntrackedOrigin],
    cp: MutPointer[Int32, MutUntrackedOrigin],
    tp: MutPointer[Float32, MutUntrackedOrigin],
    lp: MutPointer[Int32, MutUntrackedOrigin],
    leaves_addr: Int,
    outputs: Int,
    counts_addr: Int = 0,
    gains_addr: Int = 0,
    moments_addr: Int = 0,
    missing_addr: Int = 0,
) raises:
    """The retained forest into the caller's five validated arrays; `counts_addr` (nonzero: int32 per node) each
    node's training row count, the kept node's `instance_count` read in the same node loop (one store a node, no pass
    over the data). `missing_addr` (lane w1101b; nonzero: a byte per node, the export's ninth array): each tree's
    missing sides, written only by a fit whose X held a NaN (its trees hold `missing_left`): one length test a tree for
    every other export, nothing in the node loop."""
    from ensemble.forest_export_binding_impl import forest_export_node_moments  # (lane w520-s4a) tree_
    from ensemble.forest_export_binding_impl import forest_export_missing_sides  # (lane w1101b)
    from ensemble.forest_export_binding_impl import forest_export_weight_share  # (lane w1385)
    var total = 0
    op[unsafe_offset=0] = 0
    var with_counts = counts_addr != 0
    # (lane w702) a multi-output regressor's moments are per target, written after the node loop
    # (`_et_export_target_moments`): one test an export, nothing more in the loop
    var by_target = moments_addr != 0 and len(model.forest.trees) > 0 and len(
        model.forest.trees[0].target_scales) > 0
    var node_moments_addr = 0 if by_target else moments_addr
    for t in range(len(model.forest.trees)):
        ref tree = model.forest.trees[t]
        for i in range(tree.num_nodes()):
            ref node = tree.sparsetree[i]
            cp[unsafe_offset=total + i] = node.colid
            tp[unsafe_offset=total + i] = node.quesval
            lp[unsafe_offset=total + i] = node.left_child_id
            if with_counts:
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts_addr)[unsafe_offset=total + i] = node.instance_count
            if gains_addr != 0:
                # (lane w520-s4a) the split gain the importances read at their first read, in this node loop
                MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=gains_addr)[unsafe_offset=total + i] = (
                    UInt64(0) if node.left_child_id == -1 else forest_export_gain(Float32(node.best_metric_val), Int(node.instance_count)))
            if node_moments_addr != 0:
                # (lane w520-s4a) tree_'s node moments, in this node loop (no pass over the data); a weighted ET
                # leaf's second moment is per weight unit (`_leaf_single_body`)
                var held = len(tree.leaf_moments) > 0
                var weighted = len(tree.leaf_units) > 0
                forest_export_node_moments(node_moments_addr, total + i, Int(node.instance_count), node.left_child_id == -1,
                    Int(tree.leaf_units[i]) if weighted else -1, tree.weight_scale, held,
                    tree.leaf_moments[2 * i] if held else Int64(0), tree.leaf_moments[2 * i + 1] if held else Int64(0),
                    tree.label_scale, weighted)
        copy_forest_export_leaves(
            tree.vector_leaf, leaves_addr, total * outputs
        )
        if missing_addr != 0 and len(tree.missing_left) == tree.num_nodes():
            forest_export_missing_sides(missing_addr, total, tree.missing_left)  # one copy a tree
        total += tree.num_nodes()
        op[unsafe_offset=t + 1] = Int32(total)
        if node_moments_addr != 0 and tree.weight_share != 1.0:  # (lane w1385) one test a tree
            forest_export_weight_share(node_moments_addr, total - tree.num_nodes(), tree.num_nodes(), tree.weight_share)
    if by_target:
        _et_export_target_moments(model, op, moments_addr, total)
    # A fit with row weights (its trees hold `leaf_units`): each node's cover in the fit's fixed-point weight units in
    # place of its row count, the leaves' kept totals folded up each tree; one length test an export for every other
    # fit.
    if with_counts and len(model.forest.trees) > 0 and len(model.forest.trees[0].leaf_units) > 0:
        var base = 0
        for t in range(len(model.forest.trees)):  # driver-loop: over the fitted trees
            ref tree = model.forest.trees[t]
            if len(tree.leaf_units) != tree.num_nodes():
                raise Error("fitted ET leaf weight units differ from export dimensions")
            forest_export_tree_covers(Int(tree.leaf_units.unsafe_ptr()), tree.num_nodes(), lp, counts_addr, base)
            base += tree.num_nodes()
