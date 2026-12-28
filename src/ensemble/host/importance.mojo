# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""T15 host counterpart of requested native RF impurity importance: the host column's fit-time importance pass, its
node walk over the fitted `RfHostForest` and the arithmetic of ensemble/forest_importance_body.mojo (the one body
the device column's `compute_feature_importances_host` and the member's first read fold through too; lane w610a:
was this file's own copy of it)."""
from ensemble.host.rf_oracle import RfHostForest
from ensemble.forest_importance_body import (
    forest_export_gain, importance_forest_total, importance_forest_word, importance_node_add, importance_tree_close,
    importance_tree_reset,
)
from core.soft_f64 import sf64_to_f32


def rf_host_importance(forest: RfHostForest, features: Int, output_addr: Int, tree_addr: Int = 0) raises:
    """`tree_addr` nonzero (lane w4-core-owed): each tree's own normalized vector (the one the forest accumulates:
    the decision tree's feature_importances_) written there too, n_trees x features float32, zeros for a skipped
    tree; the device column's `compute_feature_importances_host` `per_tree`, the same arithmetic."""
    if features < 1 or output_addr == 0:
        raise Error("RF feature importance requires positive feature count and an output buffer")
    if len(forest.metrics) != forest.n_nodes() or len(forest.counts) != forest.n_nodes():
        raise Error("RuntimeError: mojolearn: the fitted forest holds no split gains for its feature importances")
    var per_tree = MutPointer[Float32,MutUntrackedOrigin](unsafe_from_address=tree_addr)
    if tree_addr != 0:
        for k in range(forest.n_trees * features):
            per_tree[unsafe_offset=k] = Float32(0)
    var accumulated = List[UInt64](length=features,fill=UInt64(0))
    var finite = List[UInt64](length=features,fill=UInt64(0))
    var infinite = List[UInt64](length=features,fill=UInt64(0))
    var share = List[UInt64](length=features,fill=UInt64(0))
    for t in range(forest.n_trees):  # driver-loop: over the fitted trees
        var lo = Int(forest.offsets[t])
        var hi = Int(forest.offsets[t+1])
        if lo == hi or forest.counts[lo] <= 0:
            continue
        importance_tree_reset(finite, infinite, features)
        var has_infinite = False
        for j in range(lo,hi):  # small-loop(the tree's nodes)
            if forest.left_child[j] == -1:
                continue
            var c = Int(forest.colid[j])
            if importance_node_add(finite, infinite, c, forest_export_gain(forest.metrics[j], Int(forest.counts[j]))):
                has_infinite = True
        if importance_tree_close(finite, infinite, has_infinite, features, accumulated, share) and tree_addr != 0:
            for c in range(features):  # small-loop(the features)
                per_tree[unsafe_offset=t * features + c] = sf64_to_f32(share[c])
    var total = importance_forest_total(accumulated, features)
    var output = MutPointer[Float32,MutUntrackedOrigin](unsafe_from_address=output_addr)
    for c in range(features):  # small-loop(the features)
        output[unsafe_offset=c] = sf64_to_f32(importance_forest_word(accumulated, c, total))
