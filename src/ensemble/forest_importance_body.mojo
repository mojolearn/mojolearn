# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IMPURITY IMPORTANCES FROM THE EXPORTED SPLIT GAINS (lane w520-s4a): the forest and tree members'
feature_importances_, computed at the first read from the arrays every fit already exports (ensemble/
forest_member_run.mojo `_lazy_importances`), so no fit pays for them: the export's node loop writes each split node's
`gain` (the soft binary64 bits of its best metric times its instance count, `forest_export_gain`, in the loop that
writes colid and the counts), and this body folds them per tree and over the forest.

THE ARITHMETIC is `compute_feature_importances_host` (ensemble/randomforest.mojo, `randomforest.cu:799-860`) and its
host twin `rf_host_importance` (ensemble/host/importance.mojo), statement for statement, over the exported arrays in
place of the fit's sparse trees: per tree a finite and an infinite accumulator (a node's positive finite contribution,
or a count of +inf contributions; any +inf in the tree makes the infinite one the tree's), the tree's vector
normalized to sum 1 and added to the forest's, a tree with no nodes or a non-positive root count skipped, the forest's
vector normalized (all zeros when its total is not positive). Soft binary64 throughout, so every column computes the
same words. GPU-free and allocation-light: one pass over the nodes, once per model (the member keeps the answer)."""
from core.soft_f64 import (
    SF64_INF, SF64_ONE, sf64_add, sf64_div, sf64_from_f32, sf64_from_int, sf64_gt, sf64_mul, sf64_to_f32,
)


@always_inline
def forest_export_gain(metric: Float32, instance_count: Int) -> UInt64:
    """A split node's contribution, `BestMetric() * InstanceCount()` as `compute_feature_importances_host` forms it
    (`:832`): the export writes it in its node loop, 0 for a leaf."""
    return sf64_mul(sf64_from_f32(metric), sf64_from_int(instance_count))


def forest_importances_from_gains(
    offsets: List[Int32], left: List[Int32], colid: List[Int32], counts: List[Int32], gains: List[UInt64],
    trees: Int, features: Int,
) raises -> List[Float32]:
    """The forest's normalized importances, one float32 per feature (the module note). `counts` gives each tree's root
    count for the skip rule; `gains` one word per node."""
    if features < 1 or len(offsets) != trees + 1:
        raise Error("RuntimeError: mojolearn: the importances need the fitted forest's offsets and a feature count")
    var nodes = Int(offsets[trees]) if trees >= 0 else 0
    if len(gains) != nodes or len(colid) != nodes or len(left) != nodes or len(counts) != nodes:
        raise Error("RuntimeError: mojolearn: the fitted forest holds no split gains for its importances")
    var accumulated = List[UInt64](length=features, fill=UInt64(0))
    var finite = List[UInt64](length=features, fill=UInt64(0))
    var infinite = List[UInt64](length=features, fill=UInt64(0))
    for t in range(trees):  # driver-loop: over the fitted trees
        var lo = Int(offsets[t])
        var hi = Int(offsets[t + 1])
        if lo == hi or counts[lo] <= 0:
            continue
        for c in range(features):  # small-loop(the features: the tree's accumulators zeroed)
            finite[c] = UInt64(0)
            infinite[c] = UInt64(0)
        var has_infinite = False
        for j in range(lo, hi):  # small-loop(the tree's nodes)
            if left[j] == -1:
                continue
            var c = Int(colid[j])
            if c < 0 or c >= features:
                raise Error("RuntimeError: mojolearn: a split node names column " + String(c) + " of "
                    + String(features))
            var contribution = gains[j]
            if contribution == SF64_INF:
                infinite[c] = sf64_add(infinite[c], SF64_ONE)
                has_infinite = True
            elif (contribution & SF64_INF) != SF64_INF and sf64_gt(contribution, UInt64(0)):
                finite[c] = sf64_add(finite[c], contribution)
        var total = UInt64(0)
        for c in range(features):  # small-loop(the features)
            total = sf64_add(total, infinite[c] if has_infinite else finite[c])
        if sf64_gt(total, UInt64(0)):
            for c in range(features):  # small-loop(the features)
                accumulated[c] = sf64_add(accumulated[c], sf64_div(infinite[c] if has_infinite else finite[c], total))
    var total = UInt64(0)
    for c in range(features):  # small-loop(the features)
        total = sf64_add(total, accumulated[c])
    var out = List[Float32](length=features, fill=Float32(0))
    if sf64_gt(total, UInt64(0)):
        for c in range(features):  # small-loop(the features)
            out[c] = sf64_to_f32(sf64_div(accumulated[c], total))
    return out^
