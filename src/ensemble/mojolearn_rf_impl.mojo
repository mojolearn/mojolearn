# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed tree flattening moved word for word from bindings/_mojolearn_rf.mojo.
The shell turns the flat lists into Python objects."""
from ensemble.forest_export_binding_impl import copy_forest_export_leaves
from ensemble.decisiontree.decisiontree import TreeMetaDataNode


def rf_flatten_trees(
    trees: List[TreeMetaDataNode[DType.float32]],
    mut offsets: List[Int64], mut colid: List[Int64], mut quesval: List[Float64],
    mut left_child: List[Int64], mut leaves: List[Float64],
):
    """The retained same-fit diagnostic's five lists, tree by tree."""
    var total = 0
    offsets.append(Int64(0))
    for t in range(len(trees)):
        ref tree = trees[t]
        var n = len(tree.sparsetree)
        total += n
        offsets.append(Int64(total))
        for i in range(n):
            ref node = tree.sparsetree[i]
            colid.append(Int64(Int(node.ColumnId())))
            quesval.append(Float64(node.QueryValue()))
            left_child.append(Int64(Int(node.LeftChildId())))
        for i in range(len(tree.vector_leaf)):
            leaves.append(Float64(tree.vector_leaf[i]))


def rf_export_trees_into(
    trees: List[TreeMetaDataNode[DType.float32]],
    op: MutPointer[Int32, MutUntrackedOrigin],
    cp: MutPointer[Int32, MutUntrackedOrigin],
    tp: MutPointer[Float32, MutUntrackedOrigin],
    lp: MutPointer[Int32, MutUntrackedOrigin],
    leaves_addr: Int,
    outputs: Int,
    counts_addr: Int = 0,
    gains_addr: Int = 0,
    moments_addr: Int = 0,
) raises:
    """Writes the owned trees into the caller's validated export buffers; `counts_addr` (nonzero: an int32 per node)
    each node's training row count, the kept tree's `InstanceCount` read in the same node loop (one store a node, no
    pass over the data). A fit over a weighted objective (its trees hold `leaf_units`): each node's cover in the
    fit's fixed-point weight units in their place, the leaves' kept totals folded up each tree after the node loop
    (`forest_export_tree_covers`); one length test an export for every other fit."""
    from ensemble.forest_export_binding_impl import forest_export_tree_covers
    from ensemble.forest_importance_body import forest_export_gain  # (lane w520-s4a) the split gains
    from ensemble.forest_export_binding_impl import forest_export_node_moments  # (lane w520-s4a) tree_
    var total = 0
    op[0] = 0
    var with_counts = counts_addr != 0
    for t in range(len(trees)):
        ref tree = trees[t]
        for i in range(len(tree.sparsetree)):
            ref node = tree.sparsetree[i]
            cp[total + i] = Int32(node.ColumnId())
            tp[total + i] = node.QueryValue()
            lp[total + i] = Int32(node.LeftChildId())
            if with_counts:
                MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=counts_addr)[total + i] = Int32(
                    node.InstanceCount())
            if gains_addr != 0:
                # (lane w520-s4a) the split gain the importances read at their first read, in this node loop
                MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=gains_addr)[total + i] = (
                    UInt64(0) if node.LeftChildId() == -1 else forest_export_gain(node.BestMetric(), Int(node.InstanceCount())))
            if moments_addr != 0:
                # (lane w520-s4a) tree_'s node moments, in this node loop (no pass over the data)
                forest_export_node_moments(moments_addr, total + i, Int(node.InstanceCount()), node.LeftChildId() == -1,
                    Int(tree.leaf_units[i]) if len(tree.leaf_units) > 0 else -1, tree.weight_scale,
                    len(tree.leaf_moments) > 0, tree.leaf_moments[2 * i] if len(tree.leaf_moments) > 0 else Int64(0),
                    tree.leaf_moments[2 * i + 1] if len(tree.leaf_moments) > 0 else Int64(0), tree.label_scale)
        copy_forest_export_leaves(tree.vector_leaf, leaves_addr,
                                  total * outputs)
        total += len(tree.sparsetree)
        op[t + 1] = Int32(total)
    if with_counts and len(trees) > 0 and len(trees[0].leaf_units) > 0:
        var base = 0
        for t in range(len(trees)):  # driver-loop: over the fitted trees
            ref tree = trees[t]
            if len(tree.leaf_units) != len(tree.sparsetree):
                raise Error("fitted RF leaf weight units differ from export dimensions")
            forest_export_tree_covers(Int(tree.leaf_units.unsafe_ptr()), len(tree.leaf_units), lp, counts_addr, base)
            base += len(tree.sparsetree)
