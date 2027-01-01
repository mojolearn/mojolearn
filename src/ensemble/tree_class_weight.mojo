# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CLASS WEIGHTS OF ONE TREE'S OWN ROWS: `class_weight='balanced_subsample'` of RandomForestClassifier and
ExtraTreesClassifier with a bootstrap. scikit-learn's rule (`_parallel_build_trees`): the 'balanced' weights
n / (k n_c), counted over the rows this tree drew (n of them, a row as often as it was drawn; k the classes among them;
n_c the draws of class c), weigh the tree's rows in its split scores and its leaves. The draws themselves are the ones the
fit makes without the word: uniform, or in proportion to a RandomForest's sample weights.

The one body of the host column and the device kernels (ensemble/tree_class_weight_device.mojo). Two correctly rounded
float32 operations over exact integers and no sum, so nothing can be contracted: the same word everywhere. A tree's
weights sum to n (each class's to n / k), which is why one fixed-point scale serves every tree of a forest.

A fit of several outputs multiplies the outputs' weights of a draw; that product does not sum to n. ExtraTrees then takes a
scale a tree; RandomForest multiplies a tree's weights by `tree_weight_factor`, so that they sum to n again: a tree's split
scores, leaves and least leaf weight are ratios of its weights, which one factor leaves as they were.

COST: only a fit that asks the word comes here. No state."""
from xtrees.common.label_bounds_host import weighted_label


@always_inline
def tree_class_weight(rows: Int32, present: Int32, count: Int32) -> Float32:
    """`rows / (present * count)`; 0 for a class the tree did not draw."""
    if count <= Int32(0):
        return Float32(0)
    return rows.cast[DType.float32]() / (present.cast[DType.float32]() * count.cast[DType.float32]())


def tree_weight_factor(n: Int, total: Float64) raises -> Float32:
    """What a tree's `n` weights of the blocked sum `total` are multiplied by to sum to `n`. Once a tree of a fit of
    several outputs, on the host of both columns."""
    if not (total > 0.0):
        raise Error("class weights must have positive total")
    return Float32(Float64(n) / total)


def tree_drawn_weights_host(
    row_ids: List[Int32], codes: List[Int32], n_classes: Int, outputs: Int = 1, output: Int = 0
) -> List[Float32]:
    """The class weight of each draw: `codes[row_ids[i]]`'s, over the draws `row_ids`; of `outputs` above 1, the codes rows
    x `outputs`, the weight at `output`. Once per tree and output, on the tree's own thread."""
    var n = len(row_ids)
    var counts = List[Int32](length=n_classes, fill=Int32(0))
    for i in range(n):  # native data loop (one tree's draws; the trees run in parallel)
        var c = Int(codes[Int(row_ids[i]) * outputs + output])
        counts[c] = counts[c] + Int32(1)
    var present = Int32(0)
    for c in range(n_classes):  # small-loop(the classes)
        if counts[c] > Int32(0):
            present += Int32(1)
    var weights = List[Float32](capacity=n)
    for i in range(n):  # native data loop (as above)
        weights.append(tree_class_weight(Int32(n), present, counts[Int(codes[Int(row_ids[i]) * outputs + output])]))
    return weights^


def tree_drawn_weights_outputs_host(
    row_ids: List[Int32], codes: List[Int32], n_classes: Int, outputs: Int
) -> List[Float32]:
    """`tree_drawn_weights_host` of every output, multiplied draw by draw, output 0 first (`weighted_label`, one product
    flushed: the device's word), as scikit-learn multiplies them. One output: its weights as they are."""
    var weights = tree_drawn_weights_host(row_ids, codes, n_classes, outputs, 0)
    for o in range(1, outputs):  # small-loop(the outputs)
        var more = tree_drawn_weights_host(row_ids, codes, n_classes, outputs, o)
        for i in range(len(weights)):  # native data loop (one tree's draws; the trees run in parallel)
            weights[i] = weighted_label(weights[i], more[i])
    return weights^
