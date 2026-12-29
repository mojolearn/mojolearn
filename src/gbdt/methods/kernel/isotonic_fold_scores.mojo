# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device kernels of monotone constraints on SYMMETRIC trees in the fold
searcher (Ordered boosting and the pointwise searcher; lane w1089g). The
statements are `gbdt/methods/isotonic_fold_body.mojo`; the CPU column calls the
same bodies (`gbdt/host/gbdt_oracle_ordered.mojo` `_iso_fold_candidates`).

Only a fit with such constraints launches these; every other fit launches
`kernel/pointwise_scores.mojo` as it did. `iso_fold_optimal_kernel` keeps that
file's grid, candidate a thread, skip word, block argmin and records, so
everything behind the launch is the plain level's. A thread holds its line's
pools in its own run of `stack`, a device buffer sized by the launch."""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx

from gbdt.methods.greedy_subsets_searcher.isotonic_body import iso_order_leaf
from gbdt.methods.isotonic_fold_body import (
    ISO_FOLD_POOL_WORDS,
    iso_fold_candidate_sums,
    iso_fold_cost,
    iso_fold_gain,
    iso_fold_stored,
)
from gbdt.methods.kernel.pointwise_scores import _block_argmin_and_store

#: the threads of one block of `iso_fold_optimal_kernel`
comptime ISO_FOLD_BLOCK = 128
comptime ISO_FOLD_ORDER_BLOCK = 256
comptime ISO_FOLD_FLOAT32_MAX = Float32(3.4028234663852886e38)


def iso_fold_order_kernel(
    winners_ids: MutPointer[UInt32, MutAnyOrigin],
    depth_in: Int32,
    column_sign: MutPointer[Int32, MutAnyOrigin],
    n_columns_in: Int32,
    n_live_in: Int32,
    order: MutPointer[UInt32, MutAnyOrigin],
    meta: MutPointer[UInt32, MutAnyOrigin],
):
    """`iso_order_kernel` for this searcher's winner records, which name a
    level's winning COLUMN: `winners_ids[2 * d]` is level `d`'s (a word at or
    above `n_columns`: none). `order[k]` is the leaf at position `k`,
    `meta[0]` the length of a subtree's line. One thread a position."""
    var depth = Int(depth_in)
    var n_columns = Int(n_columns_in)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= Int(n_live_in):
        return
    var mono_mask = 0
    var neg_mask = 0
    var mono = 0
    for d in range(depth):  # the tree's levels so far (at most 16)
        var column = Int(winners_ids.unsafe_load(2 * d))
        var sign = Int32(0)
        if column < n_columns:
            sign = column_sign.unsafe_load(column)
        if sign != Int32(0):
            mono_mask = mono_mask | (1 << d)
            mono += 1
            if sign < Int32(0):
                neg_mask = neg_mask | (1 << d)
    order.unsafe_store(k, UInt32(iso_order_leaf(mono_mask, neg_mask, depth, mono, k)))
    if k == 0:
        meta.unsafe_store(0, UInt32(1 << mono))


def iso_fold_optimal_kernel[cosine: Bool, paired: Bool](
    bf: MutPointer[UInt32, MutAnyOrigin],
    bin_feature_count_in: Int32,
    column_weights: MutPointer[Float32, MutAnyOrigin],
    score_before: MutPointer[Float32, MutAnyOrigin],
    bin_sums: MutPointer[Float32, MutAnyOrigin],
    parts: MutPointer[Float32, MutAnyOrigin],
    order: MutPointer[UInt32, MutAnyOrigin],
    meta: MutPointer[UInt32, MutAnyOrigin],
    column_sign: MutPointer[Int32, MutAnyOrigin],
    p_count_in: Int32,
    fold_count_in: Int32,
    stripe_in: Int32,
    lambda_l2: Float32,
    score_std_dev_p: MutPointer[Float32, MutAnyOrigin],
    global_seed: UInt64,
    stack: MutPointer[Float32, MutAnyOrigin],
    stack_pools_in: Int32,
    result_blocks_in: Int32,
    result_ids: MutPointer[UInt32, MutAnyOrigin],
    result_scores: MutPointer[Float32, MutAnyOrigin],
):
    """`find_optimal_split_single_fold_kernel` (one fold) or
    `find_optimal_split_cosine_kernel` (`paired`) with each candidate's leaves
    folded through the projection. The launch may hold fewer blocks than the
    `result_blocks` records its reader folds (its scratch is bounded): the first
    thread writes the others as blocks that found nothing."""
    var score_std_dev = score_std_dev_p.unsafe_load(0)
    var bin_feature_count = Int(bin_feature_count_in)
    var before = score_before.unsafe_load(0)
    var tid = Int(thread_idx.x)
    var run = Int(meta.unsafe_load(0))
    if run < 1:
        run = 1
    var base = (Int(block_idx.x) * ISO_FOLD_BLOCK + tid) * Int(stack_pools_in) * ISO_FOLD_POOL_WORDS

    var best_score = ISO_FOLD_FLOAT32_MAX
    var best_gain = ISO_FOLD_FLOAT32_MAX
    var best_index = 0
    var b = Int(block_idx.x) * ISO_FOLD_BLOCK + tid
    while b < bin_feature_count:
        if bf.unsafe_load(3 * b + 2) == UInt32(0):
            var feature_id = Int(bf.unsafe_load(3 * b))
            var score = Float32(0.0)
            var denum_sqr = Float32(1e-20) if paired else Float32(1e-10)
            iso_fold_candidate_sums[cosine, paired](
                bin_sums, parts, bin_feature_count, b, order, Int(p_count_in),
                run, column_sign.unsafe_load(feature_id), Int(fold_count_in),
                Int(stripe_in), lambda_l2, stack, base, score, denum_sqr,
            )
            var weight = column_weights.unsafe_load(feature_id)
            var cost = iso_fold_cost[cosine, paired](
                score, denum_sqr, score_std_dev, global_seed, feature_id, weight
            )
            var gain = iso_fold_gain[paired](cost, weight, before)
            if gain < best_gain:
                best_score = iso_fold_stored[paired](cost, weight)
                best_gain = gain
                best_index = b
        b += ISO_FOLD_BLOCK * Int(grid_dim.x)

    _block_argmin_and_store[ISO_FOLD_BLOCK](
        tid, best_score, best_gain, best_index, bf, bin_feature_count,
        result_ids, result_scores,
    )
    if tid == 0 and Int(block_idx.x) == 0:
        for r in range(Int(grid_dim.x), Int(result_blocks_in)):  # the records no block of this launch writes (at most 31)
            result_ids.unsafe_store(2 * r, bf.unsafe_load(0))
            result_ids.unsafe_store(2 * r + 1, bf.unsafe_load(1))
            result_scores.unsafe_store(2 * r, ISO_FOLD_FLOAT32_MAX)
            result_scores.unsafe_store(2 * r + 1, ISO_FOLD_FLOAT32_MAX)
