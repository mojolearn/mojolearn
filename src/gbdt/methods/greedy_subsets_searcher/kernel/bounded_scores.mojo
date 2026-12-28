# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DEVICE KERNELS OF SCIKIT-LEARN'S BOUNDED SEARCH (audit w1056a, 2026-12-28): the search of a
HistGradientBoosting fit under constraints (`TSplitConstraints.rows_rule`), whose rule and arithmetic are
`leafwise_score_body.mojo`'s "SCIKIT-LEARN'S BOUNDED CALCER" (one body with the host's
`gbdt/host/gbdt_oracle_depthwise.mojo::_score_leaves_constrained`).

Three stat planes: the summed Hessian (or weight), the gradient, the rows. Three launches the driver
(`greedy_search_helper_depthwise.mojo`) makes in place of the constrained ones, and only for such a fit:

  rows_plane_kernel                    once per tree, behind the tree's scale: every row's word of plane 2;
  compute_optimal_split_bounded_kernel the Lossguide scan of one or two leaves, in the constrained kernel's grid and
                                       with its record layout, so the winner fold after it is unchanged;
  bounded_prospect_kernel              the bounds a scored leaf's children take (`constraint_prospect_kernel` over
                                       three planes and without the step limit and the L1 term)."""
from std.memory import bitcast
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from checks.numerics import ftz
from gbdt.options.catboost_options import SCORE_FUNCTION_L2
from gbdt.methods.greedy_subsets_searcher.kernel.compute_scores import (
    FLOAT32_MAX,
    LEAFWISE_SCORE_BLOCK_SIZE,
    PART_CONS_WORDS,
    _leafwise_argmax_write,
)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    bounded_candidate_gain,
    bounded_child_masses,
    bounded_parent_score,
    constrained_leaf_value,
    monotone_child_bounds,
    soft_threshold_l1,
)

#: the planes of a `rows_rule` fit: Hessian, gradient, rows
comptime BOUNDED_STATS = 3
comptime ROWS_PLANE_BLOCK = 256


def rows_plane_kernel(
    stats: MutPointer[Float32, MutAnyOrigin],
    n_rows_in: Int32,
    quantum: Float32,
    fixed_scale_ptr: MutPointer[Float32, MutAnyOrigin],
):
    """Plane 2 of `stats`: every row's word `quantum / scale` (both powers of
    two, so the quotient is exact). One thread per row. The partition may
    permute the planes: every word is the same."""
    var n_rows = Int(n_rows_in)
    var row = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if row >= n_rows:
        return
    stats.unsafe_store(
        2 * n_rows + row, quantum / fixed_scale_ptr.unsafe_load(0)
    )


def compute_optimal_split_bounded_kernel(
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    part_id_in: Int32,
    maybe_second_part_id_in: Int32,
    is_root: Int32,
    lambda_l2: Float32,
    out_score: MutPointer[Float32, MutAnyOrigin],
    out_bin: MutPointer[UInt32, MutAnyOrigin],
    rows_bound: Float32,
    fixed_scale_ptr: MutPointer[Float32, MutAnyOrigin],
    feature_count_in: Int32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    feature_sign: MutPointer[Int32, MutAnyOrigin],
    allowed: MutPointer[UInt8, MutAnyOrigin],
):
    """`compute_optimal_split_constrained_kernel` (LOSSGUIDE) by
    scikit-learn's rule. Per candidate, in this order: the feature is in the
    leaf's allowed set; each side holds its least rows and Hessian; the two
    bounded values are in the column's order; the gain. The leaf's own term is
    formed once per thread. `is_root`: the one leaf scored is the tree's root."""
    var this_part_id = Int(part_id_in)
    if Int(block_idx.y) != 0:
        this_part_id = Int(maybe_second_part_id_in)

    var bin_feature_count = Int(bin_feature_count_in)
    var best_gain = -FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    var tid = Int(thread_idx.x)
    var leaf_base = this_part_id * BOUNDED_STATS * bin_feature_count
    var rec = this_part_id * PART_CONS_WORDS
    var lower = bitcast[DType.float32](part_cons.unsafe_load(rec))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(rec + 1))
    var allowed_base = Int(part_cons.unsafe_load(rec + 3)) * Int(feature_count_in)
    var rows_scale = fixed_scale_ptr.unsafe_load(0)

    var part_weight = part_stats.unsafe_load(this_part_id * BOUNDED_STATS)
    var part_stat = part_stats.unsafe_load(this_part_id * BOUNDED_STATS + 1)
    var part_rows = part_stats.unsafe_load(this_part_id * BOUNDED_STATS + 2)
    var parent_score = bounded_parent_score(
        part_stat, part_weight, lambda_l2, lower, upper, is_root != Int32(0)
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
        if bounded_child_masses(
            histograms.unsafe_load(leaf_base + candidate), part_weight,
            histograms.unsafe_load(leaf_base + 2 * bin_feature_count + candidate),
            part_rows, rows_scale, rows_bound, weight_left, weight_right,
        ):
            continue
        var rejected = False
        var gain = bounded_candidate_gain(
            weight_left, weight_right,
            histograms.unsafe_load(leaf_base + bin_feature_count + candidate),
            part_stat, parent_score, lambda_l2, lower, upper,
            feature_sign.unsafe_load(feature_id), rejected,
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


def bounded_prospect_kernel(
    winner_records: MutPointer[UInt32, MutAnyOrigin],
    winner_words: Int32,
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    visit_count: Int32,
    bin_feature_count_in: Int32,
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    lambda_l2: Float32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    feature_sign: MutPointer[Int32, MutAnyOrigin],
):
    """`constraint_prospect_kernel` over three stat planes: the bounds each
    scored leaf's children take if it splits at its winner, from the winning
    cell's sums. One thread per scored leaf, after the winner fold (record
    words: [0] feature, [3] status, 1 = defined, [4] the winning cell)."""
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
    var rec = part * PART_CONS_WORDS
    var lower = bitcast[DType.float32](part_cons.unsafe_load(rec))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(rec + 1))

    var leaf_base = part * BOUNDED_STATS * bin_feature_count
    var part_weight = part_stats.unsafe_load(part * BOUNDED_STATS)
    var part_stat = part_stats.unsafe_load(part * BOUNDED_STATS + 1)
    var weight_left = max(histograms.unsafe_load(leaf_base + cell), Float32(0.0))
    var weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
    var sum_left = histograms.unsafe_load(leaf_base + bin_feature_count + cell)
    var sum_right = ftz(part_stat - sum_left)
    # (the threshold at 0 is the host's statement too: a sum of -0.0 gives
    # +0.0 on both columns, so a bound of zero has one sign)
    var value_left = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        soft_threshold_l1(sum_left, Float32(0.0)), weight_left, lambda_l2,
        Float32(0.0), lower, upper,
    )
    var value_right = constrained_leaf_value[SCORE_FUNCTION_L2, False](
        soft_threshold_l1(sum_right, Float32(0.0)), weight_right, lambda_l2,
        Float32(0.0), lower, upper,
    )
    var left_lower = lower
    var left_upper = upper
    var right_lower = lower
    var right_upper = upper
    monotone_child_bounds(
        feature_sign.unsafe_load(feature_id), value_left, value_right,
        lower, upper, left_lower, left_upper, right_lower, right_upper,
    )
    part_cons.unsafe_store(rec + 4, bitcast[DType.uint32](left_lower))
    part_cons.unsafe_store(rec + 5, bitcast[DType.uint32](left_upper))
    part_cons.unsafe_store(rec + 6, bitcast[DType.uint32](right_lower))
    part_cons.unsafe_store(rec + 7, bitcast[DType.uint32](right_upper))
