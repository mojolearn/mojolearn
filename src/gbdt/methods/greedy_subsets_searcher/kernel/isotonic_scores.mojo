# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The device kernels of monotone constraints on SYMMETRIC trees (lane w1089d,
2026-12-28): a level's linear order of its leaves and the score of every
candidate under it. The rule and the statements are
`greedy_subsets_searcher/isotonic_body.mojo` (THE RULE); the CPU column calls
the same bodies (`gbdt/host/gbdt_oracle.mojo` `_iso_gains`).

Only a fit of symmetric trees with monotone_constraints launches these
(`greedy_search_helper.run_tree_layout_traced`'s `monotone` instantiation);
every other fit launches `compute_scores.compute_optimal_splits_kernel` as it
did.

`iso_order_kernel` runs once a level, one thread a leaf: the tree so far is
on the device only (the level winners the search has not read back), so the
order of its leaves is made there, from the winners and the sign of each
histogram cell's column. `iso_optimal_splits_kernel` is
`compute_optimal_splits_kernel` with the leaf fold replaced by the projected
one: the same grid, the same thread a candidate, the same block winner, the
same two output buffers, so everything after the launch is the plain level's.
Each thread holds its line's pools in its own run of `stack` (a device
buffer, sized by the launch: a kernel frame of that size would be reserved
for every thread on CUDA).
"""
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation

from checks.numerics import ftz
from gbdt.methods.greedy_subsets_searcher.isotonic_body import (
    ISO_POOL_WORDS,
    iso_candidate_sums,
    iso_finish_gain,
    iso_order_leaf,
    iso_shrunk,
)
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
)

#: the threads of one block of `iso_optimal_splits_kernel`; MUST equal
#: `compute_scores.SCORE_BLOCK_SIZE` (the launch and the winner reduce after
#: it are the plain level's)
comptime ISO_SCORE_BLOCK = 128
comptime ISO_ORDER_BLOCK = 256

comptime ISO_FLOAT32_MAX = Float32(3.4028234663852886e38)
#: the threads of one block of `iso_shrink_kernel`
comptime ISO_SHRINK_BLOCK = 256


def iso_shrink_kernel(
    values: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    scale: Float32,
):
    """The model shrink of a fit with monotone constraints on symmetric trees
    (`isotonic_body` rule 5) over one cursor: `values[i]` times `scale`, one
    thread an element, `iso_shrunk` the statement. Launched once an iteration
    after the first for each cursor of the fit, by such a fit only."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    values.unsafe_store(i, iso_shrunk(values.unsafe_load(i), scale))


def iso_order_kernel(
    winners_bf: MutPointer[UInt32, MutAnyOrigin],
    depth_in: Int32,
    bf_sign: MutPointer[Int32, MutAnyOrigin],
    bin_feature_count_in: Int32,
    n_live_in: Int32,
    order: MutPointer[UInt32, MutAnyOrigin],
    meta: MutPointer[UInt32, MutAnyOrigin],
):
    """The linear order of the `n_live = 1 << depth` leaves of the tree so
    far (`isotonic_body` rule 1): `order[k]` is the leaf at position `k`, and
    `meta[0]` the length of a subtree's line. Level `d`'s sign is the sign of
    its winner's cell, `bf_sign[winners_bf[d]]` (0 for a winner that names no
    cell). One thread a position; each reads the tree's `depth` winners (at
    most 16 words)."""
    var depth = Int(depth_in)
    var n_live = Int(n_live_in)
    var bin_feature_count = Int(bin_feature_count_in)
    var k = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if k >= n_live:
        return
    var mono_mask = 0
    var neg_mask = 0
    var mono = 0
    for d in range(depth):  # the tree's levels so far (at most 16)
        var bf = Int(winners_bf.unsafe_load(d))
        var sign = Int32(0)
        if bf < bin_feature_count:
            sign = bf_sign.unsafe_load(bf)
        if sign != Int32(0):
            mono_mask = mono_mask | (1 << d)
            mono += 1
            if sign < Int32(0):
                neg_mask = neg_mask | (1 << d)
    order.unsafe_store(k, UInt32(iso_order_leaf(mono_mask, neg_mask, depth, mono, k)))
    if k == 0:
        meta.unsafe_store(0, UInt32(1 << mono))


def iso_optimal_splits_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    stat_count_in: Int32,
    order: MutPointer[UInt32, MutAnyOrigin],
    meta: MutPointer[UInt32, MutAnyOrigin],
    bf_sign: MutPointer[Int32, MutAnyOrigin],
    p_count_in: Int32,
    lambda_l2: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    stack: MutPointer[Float32, MutAnyOrigin],
    stack_pools_in: Int32,
    out_score: MutPointer[Float32, MutAnyOrigin],
    out_bin: MutPointer[UInt32, MutAnyOrigin],
):
    """`compute_optimal_splits_kernel` for a fit with monotone constraints on
    symmetric trees: each candidate's leaves are folded through
    `iso_candidate_sums` (`isotonic_body` rule 3), one output after another
    (rule 6), in place of the plain two `AddLeaf`s a leaf and output. The
    grid, the candidate a thread takes, the skip bytes, the feature weights,
    the tail (`iso_finish_gain`), the block winner and its tie rule (the
    smaller cell) and the outputs are that kernel's. `stack` holds
    `stack_pools` pools a thread of the launch."""
    comptime cosine = (
        score_function == SCORE_FUNCTION_COSINE
        or score_function == SCORE_FUNCTION_NEWTON_COSINE
    )
    comptime assert (
        cosine
        or score_function == SCORE_FUNCTION_L2
        or score_function == SCORE_FUNCTION_NEWTON_L2
    ), (
        "score_function has no calcer here; only Cosine, NewtonCosine, L2"
        " and NewtonL2 are implemented"
    )

    var bin_feature_count = Int(bin_feature_count_in)
    var stat_count = Int(stat_count_in)
    var p_count = Int(p_count_in)
    var tid = Int(thread_idx.x)
    var run = Int(meta.unsafe_load(0))
    if run < 1:
        run = 1
    var base = (Int(block_idx.x) * ISO_SCORE_BLOCK + tid) * Int(stack_pools_in) * ISO_POOL_WORDS

    var best_gain = -ISO_FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    var offset = Int(block_idx.x) * ISO_SCORE_BLOCK
    while offset < bin_feature_count:
        var bin_feature_id = offset + tid
        if bin_feature_id >= bin_feature_count:
            break
        if bf_skip.unsafe_load(bin_feature_id) != 0:
            offset += ISO_SCORE_BLOCK * Int(grid_dim.x)
            continue

        var score = Float32(0.0)
        var denum_sqr = Float32(1e-10)
        for plane in range(1, stat_count):  # the outputs (one gradient plane each)
            iso_candidate_sums[cosine](
                histograms, part_stats, bin_feature_count, stat_count, plane,
                bin_feature_id, order, p_count, run,
                bf_sign.unsafe_load(bin_feature_id), lambda_l2,
                stack, base, score, denum_sqr,
            )
        var feature_id = Int(bf_feature_id.unsafe_load(bin_feature_id))
        var gain = iso_finish_gain[cosine](
            score, denum_sqr, score_std_dev, global_seed, feature_id,
            feature_weights.unsafe_load(feature_id),
        )

        if gain > best_gain:
            best_gain = gain
            best_bin = UInt32(bin_feature_id)

        offset += ISO_SCORE_BLOCK * Int(grid_dim.x)

    var s_score = stack_allocation[
        ISO_SCORE_BLOCK,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var s_bin = stack_allocation[
        ISO_SCORE_BLOCK,
        Scalar[DType.uint32],
        address_space = AddressSpace.SHARED,
    ]()
    s_score[unsafe_offset=tid] = best_gain
    s_bin[unsafe_offset=tid] = best_bin
    barrier()

    var stride = ISO_SCORE_BLOCK // 2
    while stride > 0:
        if tid < stride:
            var take = s_score[unsafe_offset=tid + stride] > s_score[unsafe_offset=tid]
            if s_score[unsafe_offset=tid + stride] == s_score[unsafe_offset=tid]:
                if s_bin[unsafe_offset=tid + stride] < s_bin[unsafe_offset=tid]:
                    take = True
            if take:
                s_score[unsafe_offset=tid] = s_score[unsafe_offset=tid + stride]
                s_bin[unsafe_offset=tid] = s_bin[unsafe_offset=tid + stride]
        barrier()
        stride //= 2

    if tid == 0:
        var index = s_bin[unsafe_offset=0]
        if index != UInt32(0xFFFFFFFF) and Int(index) < bin_feature_count:
            out_score.unsafe_store(Int(block_idx.x), ftz(s_score[unsafe_offset=0]))
            out_bin.unsafe_store(Int(block_idx.x), index)
        else:
            out_score.unsafe_store(Int(block_idx.x), ftz(-ISO_FLOAT32_MAX))
            out_bin.unsafe_store(Int(block_idx.x), UInt32(0xFFFFFFFF))
