# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DEVICE KERNELS OF LIGHTGBM'S 'intermediate' AND 'advanced' MONOTONE
METHODS (lane w1074, 2026-12-28; audit w1074a). The rule and its arithmetic
are `leafwise_score_body.mojo`'s "LIGHTGBM'S INTERMEDIATE AND ADVANCED
METHODS" (one body with the host's `gbdt/host/gbdt_oracle_depthwise.mojo`);
which leaves a split touches and which entries bound a leaf is the host's
answer (`monotone_refresh_plan.mojo`), staged as the small lists these
kernels read.

Only a fit with monotone_constraints and one of the two methods launches any
of them: the driver's leaf-round instantiations
(`greedy_search_helper_depthwise.mojo`, NS_VARIANT_LEAF_ROUNDS and its
drawn-row form) take them in place of `constraint_prospect_kernel`,
`constraint_install_kernel` and `constraint_bin_bounds_kernel`, and
'advanced' takes its own score kernel.

THE LEAF RECORD is `compute_scores.mojo`'s (`PART_CONS_WORDS` words a leaf
id), read here as:
  [0] lower bound, [1] upper bound ('intermediate'; 'advanced' reads its
      bounds off the leaf's entries and leaves these two alone)
  [2] the gain factor on constrained features, [3] the allowed-set row
  [4] [5] the two values its sides take if it splits at its winner: the
      winning CELL's rows, then the rest (the low and the high side of an
      ordered column; the category and the rest of a one-hot column),
      written by a prospect kernel after the winner fold
  [6] the leaf's own value: the side's value its parent's split was scored
      with (the root has none and no bound)

THE NODE VALUES (`node_value`, one word a node of the tree): a leaf's value
again, under the number of the node the split made
(`monotone_refresh_plan.mojo` `TAdvancedPlan`: the split that makes leaf id
r makes the nodes 2 r - 1 and 2 r). A leaf id is reused by its left side, a
node number never is, so an entry of 'advanced' that names a leaf as it
stood reads the value it had.

ONE BATCHED PROGRAM A ROUND: a round splits one leaf, and its bounds reach
every leaf they touch in one launch over the host's list
(`refresh_update_kernel`), never a launch a leaf or a feature. 'advanced'
reads its bounds inside the score launch itself.
"""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from checks.numerics import ftz
from gbdt.options.catboost_options import SCORE_FUNCTION_COSINE
from gbdt.methods.greedy_subsets_searcher.kernel.compute_scores import (
    FLOAT32_MAX,
    LEAFWISE_SCORE_BLOCK_SIZE,
    PART_CONS_WORDS,
    _leafwise_argmax_write,
)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    advanced_entry_bound,
    advanced_entry_sides,
    constrained_candidate_gain_sided,
    constrained_child_masses,
    constrained_leaf_value,
    constrained_parent_score,
    intermediate_child_bounds,
    refresh_neighbour_bound,
    refresh_walker_bounds,
    soft_threshold_l1,
)
from gbdt.methods.greedy_subsets_searcher.monotone_refresh_plan import (
    ADVANCED_ENTRY_WORDS,
)

#: one split's install record: left id (the parent's), right id, the
#: children's gain factor (Float32 bits), their allowed-set row, the split
#: feature's sign (Int32 bits), and 1 where the feature is a one-hot column
#: (the winning cell's rows are then the RIGHT side)
comptime REFRESH_PAIR_WORDS = 6
#: one bound to move: the leaf, the split's left and right ids, the flags
#: (`leafwise_score_body` REFRESH_*), and the kernel's answer (1: it moved)
comptime REFRESH_UPDATE_WORDS = 5
comptime REFRESH_UNIT_BLOCK = 64


def refresh_prospect_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
](
    winner_records: MutPointer[UInt32, MutAnyOrigin],
    winner_words: Int32,
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    visit_count: Int32,
    bin_feature_count_in: Int32,
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    lambda_l2: Float32,
    reg_alpha: Float32,
    max_delta_step: Float32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
):
    """'intermediate': the two values each scored leaf's sides take if it
    splits at its winner, into words [4] (the cell's rows) and [5] (the
    rest). One thread per scored leaf, after `leaf_winner_fold_kernel`
    (record words: [0] feature, [3] status, 1 = defined, [4] the winning
    cell). The values are the scan's own statements on the winning cell's
    sums (`constraint_prospect_kernel`'s), under the leaf's bounds."""
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v >= Int(visit_count):
        return
    var wrec = v * Int(winner_words)
    if winner_records.unsafe_load(wrec + 3) != UInt32(1):
        return
    var part = Int(part_ids.unsafe_load(v))
    var cell = Int(winner_records.unsafe_load(wrec + 4))
    var bin_feature_count = Int(bin_feature_count_in)
    var rec = part * PART_CONS_WORDS
    var lower = bitcast[DType.float32](part_cons.unsafe_load(rec))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(rec + 1))

    var leaf_base = part * 2 * bin_feature_count
    var part_weight = part_stats.unsafe_load(part * 2)
    var part_stat = part_stats.unsafe_load(part * 2 + 1)
    var weight_left = max(histograms.unsafe_load(leaf_base + cell), Float32(0.0))
    var weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
    var sum_left = histograms.unsafe_load(leaf_base + bin_feature_count + cell)
    var sum_right = ftz(part_stat - sum_left)
    var value_left = constrained_leaf_value[score_function, normalize](
        soft_threshold_l1(sum_left, reg_alpha), weight_left, lambda_l2,
        max_delta_step, lower, upper,
    )
    var value_right = constrained_leaf_value[score_function, normalize](
        soft_threshold_l1(sum_right, reg_alpha), weight_right, lambda_l2,
        max_delta_step, lower, upper,
    )
    part_cons.unsafe_store(rec + 4, bitcast[DType.uint32](value_left))
    part_cons.unsafe_store(rec + 5, bitcast[DType.uint32](value_right))


def refresh_install_kernel[
    leaf_rows: Bool = False,
](
    pairs: MutPointer[UInt32, MutAnyOrigin],
    pair_count: Int32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    node_value: MutPointer[UInt32, MutAnyOrigin],
):
    """Give the two sides of each split their records (`constraint_install_
    kernel` for these two methods): each side's bounds are the parent's with
    the other side's value where the feature is constrained
    (`intermediate_child_bounds`), and its own value is its prospect word,
    written under its leaf id (word [6]) and under its node's number. The
    prospect words are the winning cell's rows and the rest: the left and the
    right side of an ordered column, the right and the left of a one-hot one
    (`leafwise_score_body.mojo`, rule 6), so the two are read in the order
    the record's last word says. One thread per split; the left side keeps
    the parent's id, so the parent's words are read before its record is
    rewritten. `leaf_rows`: each side's allowed-set row is its own id's (a
    fit that draws features per leaf)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(pair_count):
        return
    var p = i * REFRESH_PAIR_WORDS
    var left_id = pairs.unsafe_load(p)
    var right_id = pairs.unsafe_load(p + 1)
    var left = Int(left_id) * PART_CONS_WORDS
    var right = Int(right_id) * PART_CONS_WORDS
    var factor = pairs.unsafe_load(p + 2)
    var left_row = pairs.unsafe_load(p + 3)
    var right_row = left_row
    comptime if leaf_rows:
        left_row = left_id
        right_row = right_id
    var sign = bitcast[DType.int32](pairs.unsafe_load(p + 4))
    var lower = bitcast[DType.float32](part_cons.unsafe_load(left))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(left + 1))
    var value_left_bits = part_cons.unsafe_load(left + 4)
    var value_right_bits = part_cons.unsafe_load(left + 5)
    if pairs.unsafe_load(p + 5) != UInt32(0):
        value_left_bits = part_cons.unsafe_load(left + 5)
        value_right_bits = part_cons.unsafe_load(left + 4)
    var left_lower = lower
    var left_upper = upper
    var right_lower = lower
    var right_upper = upper
    intermediate_child_bounds(
        sign,
        bitcast[DType.float32](value_left_bits),
        bitcast[DType.float32](value_right_bits),
        lower, upper, left_lower, left_upper, right_lower, right_upper,
    )
    part_cons.unsafe_store(left, bitcast[DType.uint32](left_lower))
    part_cons.unsafe_store(left + 1, bitcast[DType.uint32](left_upper))
    part_cons.unsafe_store(left + 2, factor)
    part_cons.unsafe_store(left + 3, left_row)
    part_cons.unsafe_store(left + 6, value_left_bits)
    part_cons.unsafe_store(right, bitcast[DType.uint32](right_lower))
    part_cons.unsafe_store(right + 1, bitcast[DType.uint32](right_upper))
    part_cons.unsafe_store(right + 2, factor)
    part_cons.unsafe_store(right + 3, right_row)
    part_cons.unsafe_store(right + 6, value_right_bits)
    # the two nodes this split made: 2 r - 1 and 2 r for the right id r
    node_value.unsafe_store(2 * Int(right_id) - 1, value_left_bits)
    node_value.unsafe_store(2 * Int(right_id), value_right_bits)


def refresh_update_kernel(
    updates: MutPointer[UInt32, MutAnyOrigin],
    update_count: Int32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
):
    """'intermediate': the new leaves' values into the bounds of the leaves
    next to them (`refresh_neighbour_bound`), and whether each bound moved
    (word [4] of its record, which the driver reads in the wait the round
    already takes). One thread per listed leaf, after the install; a split
    lists a leaf once, and never one of its own two, so no two threads touch
    one record."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(update_count):
        return
    var u = i * REFRESH_UPDATE_WORDS
    var target = Int(updates.unsafe_load(u)) * PART_CONS_WORDS
    var left = Int(updates.unsafe_load(u + 1)) * PART_CONS_WORDS
    var right = Int(updates.unsafe_load(u + 2)) * PART_CONS_WORDS
    var flags = Int(updates.unsafe_load(u + 3))
    var lower = bitcast[DType.float32](part_cons.unsafe_load(target))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(target + 1))
    var moved = refresh_neighbour_bound(
        flags,
        bitcast[DType.float32](part_cons.unsafe_load(left + 6)),
        bitcast[DType.float32](part_cons.unsafe_load(right + 6)),
        lower, upper,
    )
    part_cons.unsafe_store(target, bitcast[DType.uint32](lower))
    part_cons.unsafe_store(target + 1, bitcast[DType.uint32](upper))
    var answer = UInt32(0)
    if moved:
        answer = UInt32(1)
    updates.unsafe_store(u + 4, answer)


def refresh_bin_bounds_kernel(
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    bin_leaf: MutPointer[UInt32, MutAnyOrigin],
    bin_count: Int32,
    bin_bounds: MutPointer[Float32, MutAnyOrigin],
):
    """'intermediate': the finished tree's bounds for the leaf walker, in the
    MODEL's bin order (`constraint_bin_bounds_kernel`'s layout): each leaf
    between the mid-points of its bounds and its own value
    (`refresh_walker_bounds`). One thread per bin."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b >= Int(bin_count):
        return
    var rec = Int(bin_leaf.unsafe_load(b)) * PART_CONS_WORDS
    var lower = bitcast[DType.float32](part_cons.unsafe_load(rec))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(rec + 1))
    var walk_lower = lower
    var walk_upper = upper
    refresh_walker_bounds(
        lower, upper, bitcast[DType.float32](part_cons.unsafe_load(rec + 6)),
        walk_lower, walk_upper,
    )
    bin_bounds.unsafe_store(2 * b, walk_lower)
    bin_bounds.unsafe_store(2 * b + 1, walk_upper)


# ===========================================================================
# 'advanced': the bounds of each side at each threshold, read off the scored
# leaf's entries inside the score launch. `rel_off[k] .. rel_off[k + 1]` are
# the entries of the launch's k-th leaf in `rel` (`ADVANCED_ENTRY_WORDS`
# words each: the node, `ordering x 2 + upper`, the tag plus one); `edges`
# holds two bytes a (node, feature): the first bin of the node's range and
# the last (255: open); `node_value` one word a node.
# ===========================================================================


def compute_optimal_splits_region_advanced_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    bf_bin: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    lambda_l2: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    out_score: MutPointer[Float32, MutAnyOrigin],
    out_bin: MutPointer[UInt32, MutAnyOrigin],
    min_child_hessian: Float32,
    reg_alpha: Float32,
    max_delta_step: Float32,
    feature_count_in: Int32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    feature_sign: MutPointer[Int32, MutAnyOrigin],
    allowed: MutPointer[UInt8, MutAnyOrigin],
    rel_off: MutPointer[UInt32, MutAnyOrigin],
    rel: MutPointer[UInt32, MutAnyOrigin],
    edges: MutPointer[UInt8, MutAnyOrigin],
    node_value: MutPointer[UInt32, MutAnyOrigin],
):
    """`compute_optimal_splits_region_constrained_kernel` under 'advanced':
    the same grid, tests and record layout, so the winner fold after it is
    unchanged. Per candidate, after the allowed set and the child-Hessian
    rejection: each side's bounds from the leaf's entries at this threshold
    (`advanced_entry_sides`), then the one candidate body, each side under
    its own pair. The leaf's own term is under the pair of all its entries,
    formed once per thread. Both grow policies launch this form: a round may
    score more leaves than Lossguide's two."""
    var slot = Int(block_idx.y)
    var this_part_id = Int(part_ids.unsafe_load(slot))
    var bin_feature_count = Int(bin_feature_count_in)
    var feature_count = Int(feature_count_in)
    var best_gain = -FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    var tid = Int(thread_idx.x)
    var leaf_base = this_part_id * 2 * bin_feature_count
    var rec = this_part_id * PART_CONS_WORDS
    var mono_factor = bitcast[DType.float32](part_cons.unsafe_load(rec + 2))
    var allowed_base = Int(part_cons.unsafe_load(rec + 3)) * feature_count
    var first = Int(rel_off.unsafe_load(slot))
    var last = Int(rel_off.unsafe_load(slot + 1))

    var lower = -FLOAT32_MAX
    var upper = FLOAT32_MAX
    var entry = first
    while entry < last:
        var own_node = Int(rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS))
        var own_word = rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS + 1)
        advanced_entry_bound(
            (own_word & UInt32(1)) != UInt32(0),
            bitcast[DType.float32](node_value.unsafe_load(own_node)),
            lower, upper,
        )
        entry += 1

    var part_weight = part_stats.unsafe_load(this_part_id * 2)
    var part_stat = part_stats.unsafe_load(this_part_id * 2 + 1)
    var score_b = Float32(0.0)
    var denum_sqr_b = Float32(1e-10)
    constrained_parent_score[score_function, normalize](
        part_stat, part_weight, lambda_l2, reg_alpha, max_delta_step, lower,
        upper, score_b, denum_sqr_b,
    )

    var step = LEAFWISE_SCORE_BLOCK_SIZE * Int(grid_dim.x)
    var bin_feature_id = Int(block_idx.x) * LEAFWISE_SCORE_BLOCK_SIZE + tid
    while bin_feature_id < bin_feature_count:
        var candidate = bin_feature_id
        bin_feature_id += step
        if bf_skip.unsafe_load(candidate) != 0:
            continue
        var feature_id = Int(bf_feature_id.unsafe_load(candidate))
        if allowed.unsafe_load(allowed_base + feature_id) == UInt8(0):
            continue
        var weight_left = Float32(0.0)
        var weight_right = Float32(0.0)
        if constrained_child_masses(
            histograms.unsafe_load(leaf_base + candidate), part_weight,
            min_child_hessian, weight_left, weight_right,
        ):
            continue
        var threshold = Int(bf_bin.unsafe_load(candidate))
        var left_lower = -FLOAT32_MAX
        var left_upper = FLOAT32_MAX
        var right_lower = -FLOAT32_MAX
        var right_upper = FLOAT32_MAX
        entry = first
        while entry < last:
            var node = Int(rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS))
            var word = rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS + 1)
            var tag = Int(rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS + 2))
            var edge = 2 * (node * feature_count + feature_id)
            advanced_entry_sides(
                (word & UInt32(1)) != UInt32(0),
                tag == 0 or tag == feature_id + 1,
                Int(word >> UInt32(1)) == feature_id,
                bitcast[DType.float32](node_value.unsafe_load(node)),
                Int(edges.unsafe_load(edge)),
                Int(edges.unsafe_load(edge + 1)),
                threshold,
                left_lower, left_upper, right_lower, right_upper,
            )
            entry += 1
        var rejected = False
        var gain = constrained_candidate_gain_sided[score_function, normalize](
            weight_left, weight_right,
            histograms.unsafe_load(leaf_base + bin_feature_count + candidate),
            part_stat, score_b, denum_sqr_b, lambda_l2, reg_alpha,
            max_delta_step, left_lower, left_upper, right_lower, right_upper,
            feature_sign.unsafe_load(feature_id), mono_factor, score_std_dev,
            global_seed, feature_id,
            feature_weights.unsafe_load(feature_id), rejected,
        )
        if rejected:
            continue
        if gain > best_gain:
            best_gain = gain
            best_bin = UInt32(candidate)

    _leafwise_argmax_write[LEAFWISE_SCORE_BLOCK_SIZE](
        best_gain,
        best_bin,
        bin_feature_count,
        Int(block_idx.x) + Int(block_idx.y) * Int(grid_dim.x),
        out_score,
        out_bin,
    )


def advanced_prospect_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
](
    winner_records: MutPointer[UInt32, MutAnyOrigin],
    winner_words: Int32,
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    visit_count: Int32,
    bin_feature_count_in: Int32,
    bf_bin: MutPointer[UInt32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    lambda_l2: Float32,
    reg_alpha: Float32,
    max_delta_step: Float32,
    feature_count_in: Int32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    rel_off: MutPointer[UInt32, MutAnyOrigin],
    rel: MutPointer[UInt32, MutAnyOrigin],
    edges: MutPointer[UInt8, MutAnyOrigin],
    node_value: MutPointer[UInt32, MutAnyOrigin],
):
    """'advanced': `refresh_prospect_kernel` with each side under its own
    bounds at the winning threshold, the scan's own statements. One thread
    per scored leaf, after the winner fold."""
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v >= Int(visit_count):
        return
    var wrec = v * Int(winner_words)
    if winner_records.unsafe_load(wrec + 3) != UInt32(1):
        return
    var part = Int(part_ids.unsafe_load(v))
    var feature_id = Int(winner_records.unsafe_load(wrec))
    var cell = Int(winner_records.unsafe_load(wrec + 4))
    var bin_feature_count = Int(bin_feature_count_in)
    var feature_count = Int(feature_count_in)
    var threshold = Int(bf_bin.unsafe_load(cell))
    var left_lower = -FLOAT32_MAX
    var left_upper = FLOAT32_MAX
    var right_lower = -FLOAT32_MAX
    var right_upper = FLOAT32_MAX
    var entry = Int(rel_off.unsafe_load(v))
    var last = Int(rel_off.unsafe_load(v + 1))
    while entry < last:
        var node = Int(rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS))
        var word = rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS + 1)
        var tag = Int(rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS + 2))
        var edge = 2 * (node * feature_count + feature_id)
        advanced_entry_sides(
            (word & UInt32(1)) != UInt32(0),
            tag == 0 or tag == feature_id + 1,
            Int(word >> UInt32(1)) == feature_id,
            bitcast[DType.float32](node_value.unsafe_load(node)),
            Int(edges.unsafe_load(edge)),
            Int(edges.unsafe_load(edge + 1)),
            threshold,
            left_lower, left_upper, right_lower, right_upper,
        )
        entry += 1

    var rec = part * PART_CONS_WORDS
    var leaf_base = part * 2 * bin_feature_count
    var part_weight = part_stats.unsafe_load(part * 2)
    var part_stat = part_stats.unsafe_load(part * 2 + 1)
    var weight_left = max(histograms.unsafe_load(leaf_base + cell), Float32(0.0))
    var weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
    var sum_left = histograms.unsafe_load(leaf_base + bin_feature_count + cell)
    var sum_right = ftz(part_stat - sum_left)
    var value_left = constrained_leaf_value[score_function, normalize](
        soft_threshold_l1(sum_left, reg_alpha), weight_left, lambda_l2,
        max_delta_step, left_lower, left_upper,
    )
    var value_right = constrained_leaf_value[score_function, normalize](
        soft_threshold_l1(sum_right, reg_alpha), weight_right, lambda_l2,
        max_delta_step, right_lower, right_upper,
    )
    part_cons.unsafe_store(rec + 4, bitcast[DType.uint32](value_left))
    part_cons.unsafe_store(rec + 5, bitcast[DType.uint32](value_right))


def advanced_bin_bounds_kernel(
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    bin_leaf: MutPointer[UInt32, MutAnyOrigin],
    bin_count: Int32,
    rel_off: MutPointer[UInt32, MutAnyOrigin],
    rel: MutPointer[UInt32, MutAnyOrigin],
    node_value: MutPointer[UInt32, MutAnyOrigin],
    bin_bounds: MutPointer[Float32, MutAnyOrigin],
):
    """'advanced': the finished tree's bounds for the leaf walker, in the
    MODEL's bin order: each leaf's pair off the values of the leaves the
    constraint orders it with (`rel_off` by LEAF ID here: every leaf's list,
    `TAdvancedPlan.final_pairs`), then the mid-points with its own value
    (`refresh_walker_bounds`). One thread per bin."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b >= Int(bin_count):
        return
    var leaf = Int(bin_leaf.unsafe_load(b))
    var lower = -FLOAT32_MAX
    var upper = FLOAT32_MAX
    var entry = Int(rel_off.unsafe_load(leaf))
    var last = Int(rel_off.unsafe_load(leaf + 1))
    while entry < last:
        var node = Int(rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS))
        var word = rel.unsafe_load(entry * ADVANCED_ENTRY_WORDS + 1)
        advanced_entry_bound(
            (word & UInt32(1)) != UInt32(0),
            bitcast[DType.float32](node_value.unsafe_load(node)),
            lower, upper,
        )
        entry += 1
    var walk_lower = lower
    var walk_upper = upper
    refresh_walker_bounds(
        lower, upper,
        bitcast[DType.float32](
            part_cons.unsafe_load(leaf * PART_CONS_WORDS + 6)
        ),
        walk_lower, walk_upper,
    )
    bin_bounds.unsafe_store(2 * b, walk_lower)
    bin_bounds.unsafe_store(2 * b + 1, walk_upper)
