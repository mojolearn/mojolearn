# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE IMPURITY IMPORTANCES, ONE BODY (lane w520-s4a; one body for every column and caller since lane w610a): the
forest and tree members' feature_importances_, the fit-time importance pass of the host column (ensemble/host/
importance.mojo `rf_host_importance`) and of the device column (ensemble/randomforest.mojo
`compute_feature_importances_host`) all fold through the helpers below, so the arithmetic is written once and every
column computes the same words.

THE ARITHMETIC is `compute_feature_importances_host` (`randomforest.cu:799-860`): a split node's contribution is its
`gain` (`forest_export_gain`: the soft binary64 product of its best metric and its instance count); per tree a finite
and an infinite accumulator (a node's positive finite contribution, or a count of +inf contributions; any +inf in the
tree makes the infinite one the tree's: `importance_node_add`), the tree's vector normalized to sum 1 and added to the
forest's (`importance_tree_close`), a tree with no nodes or a non-positive root count skipped, the forest's vector
normalized, all zeros when its total is not positive (`importance_forest_word`). Soft binary64 throughout. This is
scikit-learn's definition (`_tree.pyx` `compute_feature_importances`: each split's weighted impurity decrease
`w_n imp_n - w_l imp_l - w_r imp_r`, summed per feature, normalized per tree, averaged over the forest and normalized),
since a node's best metric is its impurity decrease `imp_n - (w_l / w_n) imp_l - (w_r / w_n) imp_r` and the
contribution multiplies it back by the node's count.

THE MEMBER's feature_importances_ (`forest_importances_from_gains`) is computed at the first read from the arrays
every fit already exports (ensemble/forest_member_run.mojo `_lazy_importances`): the export's node loop writes each
split node's gain in the loop that writes colid and the counts; this body folds them. GPU-free and allocation-light:
one pass over the nodes, once per model (the member keeps the answer)."""
from std.memory import bitcast
from core.soft_f64 import (
    SF64_INF, SF64_ONE, sf64_add, sf64_div, sf64_from_f32, sf64_from_int, sf64_gt, sf64_mul, sf64_to_f32,
)


@always_inline
def forest_export_gain(metric: Float32, instance_count: Int) -> UInt64:
    """A split node's contribution, `BestMetric() * InstanceCount()` as `compute_feature_importances_host` forms it
    (`:832`): the export writes it in its node loop, 0 for a leaf; the fit-time passes form it in theirs."""
    return sf64_mul(sf64_from_f32(metric), sf64_from_int(instance_count))


@always_inline
def forest_export_gain_of[dtype: DType](metric: Scalar[dtype], instance_count: Int) -> UInt64:
    """`forest_export_gain` for a node whose metric is held as `dtype` (the device column's sparse tree nodes):
    a float32 metric exactly as the export forms it, a float64 one by its bits."""
    comptime if dtype == DType.float32:
        return forest_export_gain(Float32(metric), instance_count)
    else:
        return sf64_mul(bitcast[DType.uint64](Float64(metric)), sf64_from_int(instance_count))


@always_inline
def importance_node_add(mut finite: List[UInt64], mut infinite: List[UInt64], c: Int, contribution: UInt64) -> Bool:
    """One split node's contribution to its tree's accumulators (`randomforest.cu:820-837`): a +inf contribution
    counts one in `infinite` and returns True; a positive finite one is added to `finite`; anything else (zero,
    negative, NaN, -inf) adds nothing."""
    if contribution == SF64_INF:
        infinite[c] = sf64_add(infinite[c], SF64_ONE)
        return True
    if (contribution & SF64_INF) != SF64_INF and sf64_gt(contribution, UInt64(0)):
        finite[c] = sf64_add(finite[c], contribution)
    return False


@always_inline
def importance_tree_reset(mut finite: List[UInt64], mut infinite: List[UInt64], features: Int):
    """A tree's accumulators zeroed (`randomforest.cu:806-808`), reused across the trees: no allocation a tree."""
    for c in range(features):  # small-loop(the features)
        finite[c] = UInt64(0)
        infinite[c] = UInt64(0)


@always_inline
def importance_tree_close(
    finite: List[UInt64], infinite: List[UInt64], has_infinite: Bool, features: Int,
    mut accumulated: List[UInt64], mut share: List[UInt64],
) -> Bool:
    """The tree's chosen vector normalized to sum 1 into `share` and added to the forest's `accumulated`
    (`randomforest.cu:838-850`); False (nothing added, `share` untouched) when its total is not positive."""
    var total = UInt64(0)
    for c in range(features):  # small-loop(the features)
        total = sf64_add(total, infinite[c] if has_infinite else finite[c])
    if not sf64_gt(total, UInt64(0)):
        return False
    for c in range(features):  # small-loop(the features)
        share[c] = sf64_div(infinite[c] if has_infinite else finite[c], total)
        accumulated[c] = sf64_add(accumulated[c], share[c])
    return True


@always_inline
def importance_forest_total(accumulated: List[UInt64], features: Int) -> UInt64:
    """The forest accumulator's sum (`randomforest.cu:853-857`)."""
    var total = UInt64(0)
    for c in range(features):  # small-loop(the features)
        total = sf64_add(total, accumulated[c])
    return total


@always_inline
def importance_forest_word(accumulated: List[UInt64], c: Int, total: UInt64) -> UInt64:
    """Feature `c`'s normalized importance word, 0 when the forest's total is not positive (`:858-866`)."""
    return sf64_div(accumulated[c], total) if sf64_gt(total, UInt64(0)) else UInt64(0)


@always_inline
def importance_narrow[dtype: DType](word: UInt64) -> Scalar[dtype]:
    """A soft binary64 importance word as the caller's float type: float32 by the soft rounding every column uses
    (`sf64_to_f32`), float64 by its bits."""
    comptime if dtype == DType.float32:
        return Scalar[dtype](sf64_to_f32(word))
    else:
        return Scalar[dtype](bitcast[DType.float64](word))


def forest_importances_from_gains(
    offsets: List[Int32], left: List[Int32], colid: List[Int32], counts: List[Int32], gains: List[UInt64],
    trees: Int, features: Int, mut per_tree: List[Float32], per_tree_wanted: Bool,
) raises -> List[Float32]:
    """The forest's normalized importances, one float32 per feature (the module note). `counts` gives each tree's root
    count for the skip rule; `gains` one word per node. `per_tree` (lane w610a) is filled with each tree's own
    normalized vector, trees x features (the shares the forest's fold forms anyway; zeros for a skipped tree): a tree's
    feature_importances_, which `estimators_` hands its trees. Only when `per_tree_wanted` (an AdaBoost round's one
    tree asks for none: its forest vector is the tree's)."""
    var accumulated = List[UInt64](length=max(features, 0), fill=UInt64(0))
    return forest_importances_fold(offsets, left, colid, counts, gains, trees, features, per_tree, per_tree_wanted,
                                   accumulated)


def forest_importances_fold(
    offsets: List[Int32], left: List[Int32], colid: List[Int32], counts: List[Int32], gains: List[UInt64],
    trees: Int, features: Int, mut per_tree: List[Float32], per_tree_wanted: Bool, mut accumulated: List[UInt64],
) raises -> List[Float32]:
    """`forest_importances_from_gains` CONTINUED (lane w665a, the forests' warm start): `accumulated` (one soft binary64
    word a feature) enters holding the forest accumulator of the trees BEFORE these (zeros for a whole forest: what
    `forest_importances_from_gains` passes) and leaves holding it over these trees too, each tree's normalized vector
    added in tree order; the answer is that accumulator normalized. So a forest fitted in parts (its first trees folded
    once, the accumulator kept, the next trees folded onto it) gives the words one fold over every tree gives, the same
    adds in the same order. `per_tree` holds these trees' vectors only. One pass over these trees' nodes."""
    if features < 1 or len(offsets) != trees + 1:
        raise Error("RuntimeError: mojolearn: the importances need the fitted forest's offsets and a feature count")
    if len(accumulated) != features:
        raise Error("RuntimeError: mojolearn: the importance accumulator holds " + String(len(accumulated))
            + " words for " + String(features) + " features")
    var nodes = Int(offsets[trees]) if trees >= 0 else 0
    if len(gains) != nodes or len(colid) != nodes or len(left) != nodes or len(counts) != nodes:
        raise Error("RuntimeError: mojolearn: the fitted forest holds no split gains for its importances")
    var finite = List[UInt64](length=features, fill=UInt64(0))
    var infinite = List[UInt64](length=features, fill=UInt64(0))
    var share = List[UInt64](length=features, fill=UInt64(0))
    if per_tree_wanted:
        per_tree = List[Float32](length=trees * features, fill=Float32(0))
    for t in range(trees):  # driver-loop: over the fitted trees
        var lo = Int(offsets[t])
        var hi = Int(offsets[t + 1])
        if lo == hi or counts[lo] <= 0:
            continue
        importance_tree_reset(finite, infinite, features)
        var has_infinite = False
        for j in range(lo, hi):  # small-loop(the tree's nodes)
            if left[j] == -1:
                continue
            var c = Int(colid[j])
            if c < 0 or c >= features:
                raise Error("RuntimeError: mojolearn: a split node names column " + String(c) + " of "
                    + String(features))
            if importance_node_add(finite, infinite, c, gains[j]):
                has_infinite = True
        if importance_tree_close(finite, infinite, has_infinite, features, accumulated, share) and per_tree_wanted:
            for c in range(features):  # small-loop(the features)
                per_tree[t * features + c] = sf64_to_f32(share[c])
    var total = importance_forest_total(accumulated, features)
    var out = List[Float32](length=features, fill=Float32(0))
    for c in range(features):  # small-loop(the features)
        out[c] = sf64_to_f32(importance_forest_word(accumulated, c, total))
    return out^
