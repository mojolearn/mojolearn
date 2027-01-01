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

SEVERAL OUTPUTS (lane w1289d): a draw's weight is the product of its weights in each output, each counted over the tree's
draws, as scikit-learn's compute_sample_weight multiplies them. The product of many outputs leaves float32's range, so it
is held as a number in [1, 2) and a power of two (`tree_draw_product`), and the tree's draws are written against the
largest power among them (`tree_draw_aligned`: a draw 2^126 times lighter weighs 0). The tree grows on weights times n over
their sum (core/device_fold.mojo's fixed order), which changes no split, no leaf share and no least leaf fraction, and the
one scale serves here too; tree_'s weighted_n_node_samples has the products' own sums (`tree_weight_share`).

COST: only a fit that asks the word comes here. No state."""
from std.memory import bitcast
from checks.numerics import ftz
from core.device_fold import host_sum_f32_fixed

#: what a power of two carries in the counts' last word, so that it is above 0 there
comptime TREE_POWER_BIAS = 1 << 20


@always_inline
def tree_class_weight(rows: Int32, present: Int32, count: Int32) -> Float32:
    """`rows / (present * count)`; 0 for a class the tree did not draw."""
    if count <= Int32(0):
        return Float32(0)
    return rows.cast[DType.float32]() / (present.cast[DType.float32]() * count.cast[DType.float32]())


@always_inline
def tree_draw_product(
    codes: MutPointer[Int32, MutAnyOrigin], row: Int, counts: MutPointer[Int32, MutAnyOrigin], rows: Int32,
    n_outputs: Int, stride: Int, mut power: Int32,
) -> Float32:
    """The product over the outputs, ascending, of the class weights of `row` (its codes at codes[row * n_outputs]): a
    number in [1, 2), and `power`, the power of two it is multiplied by. `counts`: the draws of class c of output o at
    o * stride + c, the classes drawn of output o at n_outputs * stride + o. The row is a drawn one: no count is 0."""
    var product = Float32(1)
    var raised = Int32(0)
    for o in range(n_outputs):  # small-loop(the outputs)
        var c = Int(codes.unsafe_load(row * n_outputs + o))
        product = product * tree_class_weight(
            rows, counts.unsafe_load(n_outputs * stride + o), counts.unsafe_load(o * stride + c)
        )
        var word = bitcast[DType.uint32](product)
        raised = raised + Int32(Int(word >> UInt32(23))) - Int32(127)
        product = bitcast[DType.float32]((word & UInt32(0x7FFFFF)) | UInt32(0x3F800000))
    power = raised
    return product


@always_inline
def tree_draw_aligned(product: Float32, power: Int32, top: Int32) -> Float32:
    """`product` times 2^(power - top), exact; 0 under 2^-125. `top`: the largest power of the tree's draws."""
    var below = top - power
    if below > Int32(125):
        return Float32(0)
    return product * bitcast[DType.float32](UInt32(Int(Int32(127) - below)) << UInt32(23))


@always_inline
def tree_draw_scaled(weight: Float32, rows: Int32, total: Float32) -> Float32:
    """The tree's weights brought to the sum `rows`, `total` their own."""
    return ftz(weight * (rows.cast[DType.float32]() / total))


def tree_weight_share(total: Float32, top: Int32, rows: Int) -> Float64:
    """What a weight the tree grew on is multiplied by to be scikit-learn's: the sum of its draws' products, `total` times
    2^`top`, over their number. Held between 1e-290 and 1e290, where a node's weight is still a float64. Host code of both
    columns, once a tree of several outputs."""
    var share = Float64(total) / Float64(rows)
    var left = Int(top)
    while left != 0:  # small-loop(a power of two by steps that float64 holds: one for a few hundred outputs)
        var step = max(-1000, min(1000, left))
        share = share * bitcast[DType.float64](UInt64(step + 1023) << 52)
        left -= step
    return max(1e-290, min(1e290, share))


def tree_drawn_weights_host(row_ids: List[Int32], codes: List[Int32], n_classes: Int) -> List[Float32]:
    """The class weight of each draw: `codes[row_ids[i]]`'s, over the draws `row_ids`. Once per tree, on the tree's own
    thread."""
    var n = len(row_ids)
    var counts = List[Int32](length=n_classes, fill=Int32(0))
    for i in range(n):  # native data loop (one tree's draws; the trees run in parallel)
        var c = Int(codes[Int(row_ids[i])])
        counts[c] = counts[c] + Int32(1)
    var present = Int32(0)
    for c in range(n_classes):  # small-loop(the classes)
        if counts[c] > Int32(0):
            present += Int32(1)
    var weights = List[Float32](capacity=n)
    for i in range(n):  # native data loop (as above)
        weights.append(tree_class_weight(Int32(n), present, counts[Int(codes[Int(row_ids[i])])]))
    return weights^


def tree_drawn_weights_multi_host(
    rows: List[Int32], codes_at: Int, n_outputs: Int, stride: Int, mut share: Float64
) -> List[Float32]:
    """The weight of each draw over several outputs (module note): `rows[i]` the row of draw i in the int32 codes at
    `codes_at`, rows x n_outputs, each below `stride`; `share`: the tree's `tree_weight_share`. Once per tree, on the
    tree's own thread; `launch_tree_drawn_weights_multi` restated."""
    var n = len(rows)
    var codes = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=codes_at)
    var planes = n_outputs * stride
    var held = List[Int32](length=planes + n_outputs, fill=Int32(0))
    for i in range(n):  # native data loop (one tree's draws; the trees run in parallel)
        for o in range(n_outputs):  # small-loop(the outputs)
            var at = o * stride + Int(codes.unsafe_load(Int(rows[i]) * n_outputs + o))
            if held[at] == Int32(0):
                held[planes + o] = held[planes + o] + Int32(1)
            held[at] = held[at] + Int32(1)
    var counts = MutPointer[Int32, MutAnyOrigin](unsafe_from_address=Int(held.unsafe_ptr()))
    var weights = List[Float32](length=n, fill=Float32(0))
    var powers = List[Int32](length=n, fill=Int32(0))
    var top = Int32(-TREE_POWER_BIAS)
    for i in range(n):  # native data loop (as above)
        var power = Int32(0)
        weights[i] = tree_draw_product(codes, Int(rows[i]), counts, Int32(n), n_outputs, stride, power)
        powers[i] = power
        if power > top:
            top = power
    _ = len(held)  # read through its address above
    for i in range(n):  # native data loop (as above)
        weights[i] = tree_draw_aligned(weights[i], powers[i], top)
    var total = host_sum_f32_fixed(weights, n)
    for i in range(n):  # native data loop (as above)
        weights[i] = tree_draw_scaled(weights[i], Int32(n), total)
    share = tree_weight_share(total, top, n)
    return weights^
