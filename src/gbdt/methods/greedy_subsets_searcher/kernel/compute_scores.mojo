# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Score every candidate split of a level and pick the best. A kernel that re-derives the running prefix per candidate must walk bins in order, which forces the bin loop innermost, which pushes the leaf loop outward."""

from max.gpu import block_dim, block_idx, grid_dim, thread_idx
# Mojo 1.2.0 removed max.gpu.intrinsics.ldg. Every former ldg(ptr) is now
# ptr.unsafe_load[..., invariant=True](), the same invariant (non-coherent) load ldg emitted.
from std.math import sqrt
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation, bitcast

from gbdt.gpu_util.kernel.random_gen import advance_seed_k, next_normal_f
from gbdt.targets.kernel.pointwise_targets import pinned_block_sum
from checks.kernel_matrix import partition_chunks_sm_for
from checks.numerics import (
    GLOBAL_NUMERIC_MODE,
    NUMERIC_IDENTICAL,
    ftz,
    identical_mul_add,
)
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
)
# lane gbdt-cpu-rest-4-ns (2026-11-23): the child-Hessian test, the calcers'
# AddLeaf and the leafwise tail live in the GPU-free body the CPU
# non-symmetric driver calls too (one body per operation)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    add_leaf_score,
    child_hessian_below,
    constrained_candidate_gain,
    constrained_child_masses,
    constrained_leaf_value,
    constrained_parent_score,
    cosine_gain,
    leafwise_finish_gain,
    monotone_child_bounds,
    soft_threshold_l1,
)


comptime SCORE_BLOCK_SIZE = 128

comptime FLOAT32_MAX = Float32(3.4028234663852886e38)


def compute_optimal_splits_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    stat_count_in: Int32,
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    p_count_in: Int32,
    multiclass_optimization: Int32,
    lambda_l2: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    out_score: MutPointer[Float32, MutAnyOrigin],
    out_bin: MutPointer[UInt32, MutAnyOrigin],
):
    """`ComputeOptimalSplits`, with the block argmax that follows it."""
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

    var best_gain = -FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    var offset = Int(block_idx.x) * SCORE_BLOCK_SIZE
    while offset < bin_feature_count:
        var bin_feature_id = offset + tid
        if bin_feature_id >= bin_feature_count:
            break
        if bf_skip.unsafe_load(bin_feature_id) != 0:
            offset += SCORE_BLOCK_SIZE * Int(grid_dim.x)
            continue

        var score = Float32(0.0)
        var denum_sqr = Float32(1e-10)


        for i in range(p_count):
            var leaf_id = Int((part_ids.unsafe_offset(i)).unsafe_load[invariant=True]())
            var leaf_base = leaf_id * stat_count * bin_feature_count

            var weight_left = max(
                (histograms.unsafe_offset(leaf_base + bin_feature_id)).unsafe_load[invariant=True](),
                Float32(0.0),
            )
            var weight_right = ftz(
                max(
                    (part_stats.unsafe_offset(leaf_id * stat_count)).unsafe_load[invariant=True]() - weight_left,
                    Float32(0.0),
                )
            )

            var total_sum_left = Float32(0.0)
            var total_sum_part = Float32(0.0)

            for stat_id in range(1, stat_count):
                var stat_slot = (
                    leaf_base
                    + stat_id * bin_feature_count
                    + bin_feature_id
                )
                var sum_left = (histograms.unsafe_offset(stat_slot)).unsafe_load[invariant=True]()
                var part_stat = (
                    part_stats.unsafe_offset(leaf_id * stat_count + stat_id)
                ).unsafe_load[invariant=True]()
                var sum_right = ftz(part_stat - sum_left)

                add_leaf_score[score_function, normalize](
                    sum_left, weight_left, lambda_l2, score, denum_sqr
                )
                add_leaf_score[score_function, normalize](
                    sum_right, weight_right, lambda_l2, score, denum_sqr
                )
                total_sum_left = ftz(total_sum_left + sum_left)
                total_sum_part = ftz(total_sum_part + part_stat)

            if multiclass_optimization != Int32(0):
                var total_sum_right = ftz(total_sum_part - total_sum_left)
                add_leaf_score[score_function, normalize](
                    -total_sum_left, weight_left, lambda_l2,
                    score, denum_sqr,
                )
                add_leaf_score[score_function, normalize](
                    -total_sum_right, weight_right, lambda_l2,
                    score, denum_sqr,
                )

        var feature_id = Int(bf_feature_id.unsafe_load(bin_feature_id))

        var final_score = score
        var score_before = Float32(0.0)
        comptime if cosine:
            final_score = cosine_gain(score, denum_sqr)

            if score_std_dev != Float32(0.0):
                var seed = advance_seed_k(
                    global_seed + UInt64(feature_id), 4
                )
                var draw = next_normal_f(seed)
                var neg_draw = -draw[0]
                final_score = ftz(
                    identical_mul_add(
                        neg_draw, score_std_dev, final_score
                    )
                )
                score_before = ftz(
                    identical_mul_add(
                        neg_draw, score_std_dev, score_before
                    )
                )

        var gain = ftz(
            ftz(final_score - score_before)
            * (feature_weights.unsafe_offset(feature_id)).unsafe_load[invariant=True]()
        )

        if gain > best_gain:
            best_gain = gain
            best_bin = UInt32(bin_feature_id)

        offset += SCORE_BLOCK_SIZE * Int(grid_dim.x)

    var s_score = stack_allocation[
        SCORE_BLOCK_SIZE,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var s_bin = stack_allocation[
        SCORE_BLOCK_SIZE,
        Scalar[DType.uint32],
        address_space = AddressSpace.SHARED,
    ]()
    s_score[unsafe_offset=tid] = best_gain
    s_bin[unsafe_offset=tid] = best_bin
    barrier()

    var stride = SCORE_BLOCK_SIZE // 2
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
            out_score.unsafe_store(Int(block_idx.x), ftz(-FLOAT32_MAX))
            out_bin.unsafe_store(Int(block_idx.x), UInt32(0xFFFFFFFF))


comptime TARGET_VARIANCE_BLOCK = 512


def compute_target_variance_kernel(
    stats: MutPointer[Float32, MutAnyOrigin],
    size_in: Int32,
    stat_count_in: Int32,
    stat_line_size_in: Int32,
    is_multiclass: Int32,
    partials: MutPointer[Float32, MutAnyOrigin],
):
    """`ComputeTargetVarianceImpl` (`compute_scores.cu:226-283`). Metal has no fp64 and this repository does not accept a float atomic on the fit path (`deterministic_sum_lanes_kernel`'s docstring), so each block STORES three Float32 partials at its own slot and the fold is deterministic."""
    var size = Int(size_in)
    var stat_count = Int(stat_count_in)
    var stat_line_size = Int(stat_line_size_in)

    var i = TARGET_VARIANCE_BLOCK * Int(block_idx.x) + Int(thread_idx.x)

    var weighted_sum = Float32(0.0)
    var weighted_sum2 = Float32(0.0)
    var total_weight = Float32(0.0)

    while i < size:
        var w = stats.unsafe_load(i)
        if w > Float32(1e-15):
            var stat_sum = Float32(0.0)
            for stat_id in range(1, stat_count):
                var wt = stats.unsafe_load(i + stat_line_size * stat_id)
                weighted_sum = ftz(weighted_sum + wt)
                weighted_sum2 = ftz(
                    weighted_sum2 + ftz(ftz(wt * wt) / w)
                )
                stat_sum = ftz(stat_sum + wt)
            if is_multiclass != Int32(0):
                weighted_sum = ftz(weighted_sum + -stat_sum)
                weighted_sum2 = ftz(
                    weighted_sum2 + ftz(ftz(stat_sum * stat_sum) / w)
                )
            total_weight = ftz(total_weight + w)
        i += Int(grid_dim.x) * TARGET_VARIANCE_BLOCK

    var b_sum = pinned_block_sum[block_size=TARGET_VARIANCE_BLOCK](
        weighted_sum
    )
    var b_sum2 = pinned_block_sum[block_size=TARGET_VARIANCE_BLOCK](
        weighted_sum2
    )
    var b_weight = pinned_block_sum[block_size=TARGET_VARIANCE_BLOCK](
        total_weight
    )

    if thread_idx.x == 0:
        var slot = 3 * Int(block_idx.x)
        partials.unsafe_store(slot, ftz(b_sum))
        partials.unsafe_store(slot + 1, ftz(b_sum2))
        partials.unsafe_store(slot + 2, ftz(b_weight))


def target_variance_blocks(size: Int, sm_count: Int) -> Int:
    """`min(4 * TArchProps::SMCount(), CeilDivide(size, blockSize))` (`compute_scores.cu:291`). Inert at this implementation's default `random_strength = 0`; CatBoost's default is 1.0, so the row must hold before that default is wired."""
    comptime _identical = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
    var sm = partition_chunks_sm_for[_identical](sm_count)
    var by_data = (size + TARGET_VARIANCE_BLOCK - 1) // TARGET_VARIANCE_BLOCK
    var by_machine = 4 * sm
    if by_machine < 1:
        by_machine = 1
    if by_data < by_machine:
        return by_data if by_data > 0 else 1
    return by_machine




comptime LEAFWISE_SCORE_BLOCK_SIZE = 256


@always_inline
def _leafwise_scan_part[
    score_function: Int, normalize: Bool, block_size: Int,
    hessian_guard: Bool = False,
    # (lane w1089h) model_size_reg: `leafwise_finish_gain`'s word
    weigh_raw: Bool = False,
](
    this_part_id: Int,
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count: Int,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    stat_count: Int,
    multiclass_optimization: Int32,
    lambda_l2: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    mut best_gain: Float32,
    mut best_bin: UInt32,
    min_child_hessian: Float32 = -1.0,
):
    """One leaf's candidate scan -- `compute_scores.cu:406-472`, both copies.

    `hessian_guard` (comptime, chosen once per fit by the driver) compiles
    the child-Hessian rejection in. A fit without `min_child_hessian` runs
    the `False` instantiation: no test and no load per candidate, and
    `min_child_hessian` is not read."""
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

    var tid = Int(thread_idx.x)
    var leaf_base = this_part_id * stat_count * bin_feature_count

    var offset = Int(block_idx.x) * block_size
    while offset < bin_feature_count:
        var bin_feature_id = offset + tid
        if bin_feature_id >= bin_feature_count:
            break
        if bf_skip.unsafe_load(bin_feature_id) != 0:
            offset += block_size * Int(grid_dim.x)
            continue

        var score = Float32(0.0)
        var denum_sqr = Float32(1e-10)
        var score_b = Float32(0.0)
        var denum_sqr_b = Float32(1e-10)

        var part_weight = (part_stats.unsafe_offset(this_part_id * stat_count)).unsafe_load[invariant=True]()
        var weight_left = max(
            (histograms.unsafe_offset(leaf_base + bin_feature_id)).unsafe_load[invariant=True](), Float32(0.0)
        )
        var weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))

        # Plane0 is a weighted Hessian only on validated Newton callers.
        # Reject BEFORE scoring/argmax: the runner-up may remain legal.
        # Nonnegative Float32 bit patterns are ordered numerically. Compare
        # as integers so a subnormal threshold is not flushed by a device
        # floating comparison; clear signed zero on the clamped masses.
        comptime if hessian_guard:
            if min_child_hessian >= 0 and (
                child_hessian_below(weight_left, min_child_hessian)
                or child_hessian_below(weight_right, min_child_hessian)
            ):
                offset += block_size * Int(grid_dim.x)
                continue

        var to_zero_part_split = (
            weight_left < Float32(1e-20) or weight_right < Float32(1e-20)
        )

        var total_sum_left = Float32(0.0)
        var total_sum_part = Float32(0.0)

        for stat_id in range(1, stat_count):
            var stat_slot = (
                leaf_base + stat_id * bin_feature_count + bin_feature_id
            )
            var sum_left = (histograms.unsafe_offset(stat_slot)).unsafe_load[invariant=True]()
            var part_stat = (
                part_stats.unsafe_offset(this_part_id * stat_count + stat_id)
            ).unsafe_load[invariant=True]()
            total_sum_part = ftz(total_sum_part + part_stat)
            var sum_right = ftz(part_stat - sum_left)

            add_leaf_score[score_function, normalize, True](
                sum_left, weight_left, lambda_l2, score, denum_sqr
            )
            add_leaf_score[score_function, normalize, True](
                sum_right, weight_right, lambda_l2, score, denum_sqr
            )
            add_leaf_score[score_function, normalize, True](
                part_stat, part_weight, lambda_l2, score_b, denum_sqr_b
            )
            total_sum_left = ftz(total_sum_left + sum_left)

        if multiclass_optimization != Int32(0):
            var total_sum_right = ftz(total_sum_part - total_sum_left)
            add_leaf_score[score_function, normalize, True](
                -total_sum_left, weight_left, lambda_l2, score, denum_sqr
            )
            add_leaf_score[score_function, normalize, True](
                -total_sum_right, weight_right, lambda_l2, score, denum_sqr
            )
            add_leaf_score[score_function, normalize, True](
                -total_sum_part, part_weight, lambda_l2,
                score_b, denum_sqr_b,
            )

        var feature_id = Int(bf_feature_id.unsafe_load(bin_feature_id))

        var gain = leafwise_finish_gain[score_function, weigh_raw](
            score, denum_sqr, score_b, denum_sqr_b, to_zero_part_split,
            score_std_dev, global_seed, feature_id,
            (feature_weights.unsafe_offset(feature_id)).unsafe_load[invariant=True](),
        )

        if gain > best_gain:
            best_gain = gain
            best_bin = UInt32(bin_feature_id)

        offset += block_size * Int(grid_dim.x)


@always_inline
def _leafwise_argmax_write[
    block_size: Int
](
    best_gain: Float32,
    best_bin: UInt32,
    bin_feature_count: Int,
    out_slot: Int,
    out_score: MutPointer[Float32, MutAnyOrigin],
    out_bin: MutPointer[UInt32, MutAnyOrigin],
):
    """Their `ARGMAX()` macro (`compute_scores.cu:20-51`) for the leafwise kernels, with the same tie rule and the same poison record."""
    var tid = Int(thread_idx.x)
    var s_score = stack_allocation[
        block_size,
        Scalar[DType.float32],
        address_space = AddressSpace.SHARED,
    ]()
    var s_bin = stack_allocation[
        block_size,
        Scalar[DType.uint32],
        address_space = AddressSpace.SHARED,
    ]()
    s_score[unsafe_offset=tid] = best_gain
    s_bin[unsafe_offset=tid] = best_bin
    barrier()

    var stride = block_size // 2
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
            out_score.unsafe_store(out_slot, ftz(s_score[unsafe_offset=0]))
            out_bin.unsafe_store(out_slot, index)
        else:
            out_score.unsafe_store(out_slot, ftz(-FLOAT32_MAX))
            out_bin.unsafe_store(out_slot, UInt32(0xFFFFFFFF))


# (Sweep 2026-11-15: fused_root_scan_score_kernel, never launched (its C45 caller was deleted), removed.)


def compute_optimal_split_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
    hessian_guard: Bool = False,
    weigh_raw: Bool = False,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    stat_count_in: Int32,
    part_id_in: Int32,
    maybe_second_part_id_in: Int32,
    multiclass_optimization: Int32,
    lambda_l2: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    out_score: MutPointer[Float32, MutAnyOrigin],
    out_bin: MutPointer[UInt32, MutAnyOrigin],
    min_child_hessian: Float32 = -1.0,
):
    """`ComputeOptimalSplit` (`compute_scores.cu:393-475`) -- LOSSGUIDE."""
    var this_part_id = Int(part_id_in)
    if Int(block_idx.y) != 0:
        this_part_id = Int(maybe_second_part_id_in)

    var bin_feature_count = Int(bin_feature_count_in)
    var best_gain = -FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    _leafwise_scan_part[
        score_function, normalize, LEAFWISE_SCORE_BLOCK_SIZE, hessian_guard,
        weigh_raw,
    ](
        this_part_id,
        bf_skip,
        bin_feature_count,
        bf_feature_id,
        feature_weights,
        histograms,
        part_stats,
        Int(stat_count_in),
        multiclass_optimization,
        lambda_l2,
        score_std_dev,
        global_seed,
        best_gain,
        best_bin,
        min_child_hessian,
    )

    _leafwise_argmax_write[LEAFWISE_SCORE_BLOCK_SIZE](
        best_gain,
        best_bin,
        bin_feature_count,
        Int(block_idx.x) + Int(block_idx.y) * Int(grid_dim.x),
        out_score,
        out_bin,
    )


def compute_optimal_splits_region_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
    hessian_guard: Bool = False,
    weigh_raw: Bool = False,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    stat_count_in: Int32,
    part_ids: MutPointer[UInt32, MutAnyOrigin],
    multiclass_optimization: Int32,
    lambda_l2: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    out_score: MutPointer[Float32, MutAnyOrigin],
    out_bin: MutPointer[UInt32, MutAnyOrigin],
    min_child_hessian: Float32 = -1.0,
):
    """`ComputeOptimalSplitsRegion` (`compute_scores.cu:303-385`) -- DEPTHWISE."""
    var this_part_id = Int(part_ids.unsafe_load(Int(block_idx.y)))

    var bin_feature_count = Int(bin_feature_count_in)
    var best_gain = -FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    _leafwise_scan_part[
        score_function, normalize, LEAFWISE_SCORE_BLOCK_SIZE, hessian_guard,
        weigh_raw,
    ](
        this_part_id,
        bf_skip,
        bin_feature_count,
        bf_feature_id,
        feature_weights,
        histograms,
        part_stats,
        Int(stat_count_in),
        multiclass_optimization,
        lambda_l2,
        score_std_dev,
        global_seed,
        best_gain,
        best_bin,
        min_child_hessian,
    )

    _leafwise_argmax_write[LEAFWISE_SCORE_BLOCK_SIZE](
        best_gain,
        best_bin,
        bin_feature_count,
        Int(block_idx.x) + Int(block_idx.y) * Int(grid_dim.x),
        out_score,
        out_bin,
    )


# ===========================================================================
# THE CONSTRAINED LEAFWISE SCORE (lane gbdt-constraints-2, 2026-11-29)
# ===========================================================================
# monotone_constraints, interaction_constraints, reg_alpha, max_delta_step
# and min_child_hessian for the non-symmetric learner, single-output fits
# (stat count 2). SEPARATE kernels: the driver's constrained instantiation
# launches them only when a fit sets one of the four; every other fit
# launches the kernels above, whose code has no test, load or argument for
# any of this. The math is `leafwise_score_body`'s constrained calcer, the
# same statements the CPU column runs.
#
# One record of `PART_CONS_WORDS` UInt32 words per leaf id:
#   [0] lower bound of the leaf's value   (Float32 bits)
#   [1] upper bound                       (Float32 bits)
#   [2] gain factor on monotone features  (Float32 bits; `monotone_penalty`)
#   [3] row of the leaf's allowed-feature set in `allowed` (row 0: all)
#   [4..7] the bounds its children take if it is split at its winner:
#          left lower, left upper, right lower, right upper (Float32 bits),
#          written by `constraint_prospect_kernel` after the winner fold
# `constraint_install_kernel` moves [4..7] into the children's [0..1] when
# the driver splits the leaf. All of it stays on the device.
comptime PART_CONS_WORDS = 8
#: one split's install record: left id (the parent's), right id, the
#: children's gain factor (Float32 bits), the children's allowed-set row
comptime PAIR_CONS_WORDS = 4
comptime CONS_UNIT_BLOCK = 64


@always_inline
def _leafwise_scan_part_constrained[
    score_function: Int, normalize: Bool, block_size: Int,
    # (lane w1074) the leaf's own term under no bound: LightGBM's
    # 'intermediate' method (`leafwise_score_body.mojo`, THE LEAF'S OWN TERM).
    # The `False` instantiation is the scan every other fit launches
    free_parent: Bool = False,
](
    this_part_id: Int,
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count: Int,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    lambda_l2: Float32,
    score_std_dev: Float32,
    global_seed: UInt64,
    min_child_hessian: Float32,
    reg_alpha: Float32,
    max_delta_step: Float32,
    feature_count: Int,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    feature_sign: MutPointer[Int32, MutAnyOrigin],
    allowed: MutPointer[UInt8, MutAnyOrigin],
    mut best_gain: Float32,
    mut best_bin: UInt32,
):
    """`_leafwise_scan_part` at stat count 2 under the leaf's constraints.

    Per candidate, in this order: the feature must be in the leaf's
    allowed set; the child-Hessian rejection (as the guarded scan); the two
    child values under the leaf's bounds (the soft-thresholded sum over
    weight + l2, the step limit, then the bounds: XGBoost's `CalcWeight`
    order); the monotone order of the two on a constrained feature (a split
    that breaks it is forbidden; `feature_sign` holds sign WORDS, twice the
    sign on a one-hot column whose cell is the high side); the gain at
    those values from the RAW sums with the explicit L1 term (XGBoost
    v3.4's `CalcGainGivenWeight`, `add_leaf_gain_at_weight`); the shared
    tail; the leaf's gain factor on a constrained feature when the gain is
    positive (LightGBM's monotone penalty). The parent's value and score
    are per leaf and computed once per thread. The reference lines are in
    `leafwise_score_body.mojo`, rules 1 to 6.
    """
    var tid = Int(thread_idx.x)
    var leaf_base = this_part_id * 2 * bin_feature_count
    var rec = this_part_id * PART_CONS_WORDS
    var lower = bitcast[DType.float32](part_cons.unsafe_load(rec))
    var upper = bitcast[DType.float32](part_cons.unsafe_load(rec + 1))
    var mono_factor = bitcast[DType.float32](part_cons.unsafe_load(rec + 2))
    var allowed_base = Int(part_cons.unsafe_load(rec + 3)) * feature_count

    var part_weight = (part_stats.unsafe_offset(this_part_id * 2)).unsafe_load[invariant=True]()
    var part_stat = (part_stats.unsafe_offset(this_part_id * 2 + 1)).unsafe_load[invariant=True]()
    # the parent's term, once per thread (`constrained_parent_score`, the
    # one body the CPU column calls too)
    var score_b = Float32(0.0)
    var denum_sqr_b = Float32(1e-10)
    comptime if free_parent:
        constrained_parent_score[score_function, normalize](
            part_stat, part_weight, lambda_l2, reg_alpha, max_delta_step,
            -FLOAT32_MAX, FLOAT32_MAX, score_b, denum_sqr_b,
        )
    else:
        constrained_parent_score[score_function, normalize](
            part_stat, part_weight, lambda_l2, reg_alpha, max_delta_step, lower,
            upper, score_b, denum_sqr_b,
        )

    var offset = Int(block_idx.x) * block_size
    while offset < bin_feature_count:
        var bin_feature_id = offset + tid
        if bin_feature_id >= bin_feature_count:
            break
        if bf_skip.unsafe_load(bin_feature_id) != 0:
            offset += block_size * Int(grid_dim.x)
            continue
        var feature_id = Int(bf_feature_id.unsafe_load(bin_feature_id))
        if allowed.unsafe_load(allowed_base + feature_id) == UInt8(0):
            offset += block_size * Int(grid_dim.x)
            continue

        var weight_left = Float32(0.0)
        var weight_right = Float32(0.0)
        if constrained_child_masses(
            (histograms.unsafe_offset(leaf_base + bin_feature_id)).unsafe_load[invariant=True](),
            part_weight, min_child_hessian, weight_left, weight_right,
        ):
            offset += block_size * Int(grid_dim.x)
            continue

        var sum_left = (
            histograms.unsafe_offset(leaf_base + bin_feature_count + bin_feature_id)
        ).unsafe_load[invariant=True]()
        var sign = feature_sign.unsafe_load(feature_id)
        var rejected = False
        var gain = constrained_candidate_gain[score_function, normalize](
            weight_left, weight_right, sum_left, part_stat, score_b,
            denum_sqr_b, lambda_l2, reg_alpha, max_delta_step, lower, upper,
            sign, mono_factor, score_std_dev, global_seed, feature_id,
            (feature_weights.unsafe_offset(feature_id)).unsafe_load[invariant=True](),
            rejected,
        )
        if rejected:
            offset += block_size * Int(grid_dim.x)
            continue

        if gain > best_gain:
            best_gain = gain
            best_bin = UInt32(bin_feature_id)

        offset += block_size * Int(grid_dim.x)


def compute_optimal_split_constrained_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
    feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin],
    part_stats: MutPointer[Float32, MutAnyOrigin],
    part_id_in: Int32,
    maybe_second_part_id_in: Int32,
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
):
    """`compute_optimal_split_kernel` (LOSSGUIDE) under constraints."""
    var this_part_id = Int(part_id_in)
    if Int(block_idx.y) != 0:
        this_part_id = Int(maybe_second_part_id_in)

    var bin_feature_count = Int(bin_feature_count_in)
    var best_gain = -FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    _leafwise_scan_part_constrained[
        score_function, normalize, LEAFWISE_SCORE_BLOCK_SIZE
    ](
        this_part_id,
        bf_skip,
        bin_feature_count,
        bf_feature_id,
        feature_weights,
        histograms,
        part_stats,
        lambda_l2,
        score_std_dev,
        global_seed,
        min_child_hessian,
        reg_alpha,
        max_delta_step,
        Int(feature_count_in),
        part_cons,
        feature_sign,
        allowed,
        best_gain,
        best_bin,
    )

    _leafwise_argmax_write[LEAFWISE_SCORE_BLOCK_SIZE](
        best_gain,
        best_bin,
        bin_feature_count,
        Int(block_idx.x) + Int(block_idx.y) * Int(grid_dim.x),
        out_score,
        out_bin,
    )


def compute_optimal_splits_region_constrained_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
    # (lane w1074) 'intermediate': the leaf's own term under no bound; the
    # driver's extended instantiation launches `[.., False, True]` for such a
    # fit under either grow policy, and nothing else does
    free_parent: Bool = False,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin],
    bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin],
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
):
    """`compute_optimal_splits_region_kernel` (DEPTHWISE) under constraints."""
    var this_part_id = Int(part_ids.unsafe_load(Int(block_idx.y)))

    var bin_feature_count = Int(bin_feature_count_in)
    var best_gain = -FLOAT32_MAX
    var best_bin = UInt32(0xFFFFFFFF)

    _leafwise_scan_part_constrained[
        score_function, normalize, LEAFWISE_SCORE_BLOCK_SIZE, free_parent
    ](
        this_part_id,
        bf_skip,
        bin_feature_count,
        bf_feature_id,
        feature_weights,
        histograms,
        part_stats,
        lambda_l2,
        score_std_dev,
        global_seed,
        min_child_hessian,
        reg_alpha,
        max_delta_step,
        Int(feature_count_in),
        part_cons,
        feature_sign,
        allowed,
        best_gain,
        best_bin,
    )

    _leafwise_argmax_write[LEAFWISE_SCORE_BLOCK_SIZE](
        best_gain,
        best_bin,
        bin_feature_count,
        Int(block_idx.x) + Int(block_idx.y) * Int(grid_dim.x),
        out_score,
        out_bin,
    )


def constraint_prospect_kernel[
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
    feature_sign: MutPointer[Int32, MutAnyOrigin],
):
    """The bounds each scored leaf's children take if it splits at its
    winner. One thread per scored leaf, after `leaf_winner_fold_kernel`
    (record words: [0] feature, [3] status, 1 = defined, [4] the winning
    histogram cell). The two child values are the scan's own statements on
    the winning cell's sums, so the mid-point is the split's own. An
    undefined winner writes nothing: such a leaf is never split."""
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


def constraint_install_kernel[
    leaf_rows: Bool = False,
](
    pairs: MutPointer[UInt32, MutAnyOrigin],
    pair_count: Int32,
    part_cons: MutPointer[UInt32, MutAnyOrigin],
):
    """Give the two children of each split their records. One thread per
    split. The left child keeps the parent's id, so the parent's prospect
    words are read before its record is rewritten; ids of one round are
    distinct, so no two threads touch one record.

    `leaf_rows` (comptime, lane w1074): each child's allowed-set row is its
    own id's, where a fit draws features per leaf (rsm below 1); the launch
    of every other fit is the `False` instantiation, whose statements are the
    ones this kernel had (the two children share the pair's row)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(pair_count):
        return
    var left_id = pairs.unsafe_load(i * PAIR_CONS_WORDS)
    var right_id = pairs.unsafe_load(i * PAIR_CONS_WORDS + 1)
    var left = Int(left_id) * PART_CONS_WORDS
    var right = Int(right_id) * PART_CONS_WORDS
    var factor = pairs.unsafe_load(i * PAIR_CONS_WORDS + 2)
    var left_row = pairs.unsafe_load(i * PAIR_CONS_WORDS + 3)
    var right_row = left_row
    comptime if leaf_rows:
        left_row = left_id
        right_row = right_id
    var left_lower = part_cons.unsafe_load(left + 4)
    var left_upper = part_cons.unsafe_load(left + 5)
    var right_lower = part_cons.unsafe_load(left + 6)
    var right_upper = part_cons.unsafe_load(left + 7)
    part_cons.unsafe_store(left, left_lower)
    part_cons.unsafe_store(left + 1, left_upper)
    part_cons.unsafe_store(left + 2, factor)
    part_cons.unsafe_store(left + 3, left_row)
    part_cons.unsafe_store(right, right_lower)
    part_cons.unsafe_store(right + 1, right_upper)
    part_cons.unsafe_store(right + 2, factor)
    part_cons.unsafe_store(right + 3, right_row)


def constraint_bin_bounds_kernel(
    part_cons: MutPointer[UInt32, MutAnyOrigin],
    bin_leaf: MutPointer[UInt32, MutAnyOrigin],
    bin_count: Int32,
    bin_bounds: MutPointer[Float32, MutAnyOrigin],
):
    """The finished tree's value bounds in the MODEL's bin order (lane
    gbdt-constraints-3): `bin_bounds[2 * bin]` = lower, `[2 * bin + 1]` =
    upper of the leaf whose id is `bin_leaf[bin]`. One thread per bin; a
    move of words, no arithmetic. The leaf walker clamps every
    permutation's leaf values to these
    (`leaves_estimation/constrained_walk.mojo`)."""
    var b = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if b >= Int(bin_count):
        return
    var rec = Int(bin_leaf.unsafe_load(b)) * PART_CONS_WORDS
    bin_bounds.unsafe_store(
        2 * b, bitcast[DType.float32](part_cons.unsafe_load(rec))
    )
    bin_bounds.unsafe_store(
        2 * b + 1, bitcast[DType.float32](part_cons.unsafe_load(rec + 1))
    )


def fused_symmetric_scan_score_kernel[
    score_function: Int = SCORE_FUNCTION_COSINE,
    normalize: Bool = False,
](
    bf_skip: MutPointer[UInt8, MutAnyOrigin], bin_feature_count_in: Int32,
    bf_feature_id: MutPointer[UInt32, MutAnyOrigin], feature_weights: MutPointer[Float32, MutAnyOrigin],
    histograms: MutPointer[Float32, MutAnyOrigin], part_stats: MutPointer[Float32, MutAnyOrigin],
    stat_count_in: Int32, part_ids: MutPointer[UInt32, MutAnyOrigin], p_count_in: Int32,
    multiclass_optimization: Int32, lambda_l2: Float32, score_std_dev: Float32, global_seed: UInt64,
    out_score: MutPointer[Float32, MutAnyOrigin], out_bin: MutPointer[UInt32, MutAnyOrigin],
    feature_first: MutPointer[UInt32, MutAnyOrigin], feature_folds: MutPointer[UInt32, MutAnyOrigin],
    feature_one_hot: MutPointer[UInt8, MutAnyOrigin], feature_count: Int32,
    compute_ids: MutPointer[UInt32, MutAnyOrigin], compute_count: Int32,
    subtract_from: MutPointer[UInt32, MutAnyOrigin], subtract_what: MutPointer[UInt32, MutAnyOrigin], subtract_count: Int32,
):
    """C45 symmetric bounded prefix + sibling derivation + exact score/tie.

    Default OFF. NOT COMPILED — NOT TESTED — IDENTITY NOT VERIFIED — QUALITY NOT VERIFIED — NOT MEASURED.
    One physical score block owns the complete bounded level. Prefixes remain
    in the parent-cache histogram; only the intervening launch boundary goes.
    Every scalar prefix and subtraction is histogram_utils.mojo's statement;
    scoring, dither draws and tie reduction call the actual incumbent kernel.
    """
    var nf = Int(feature_count)
    var ns = Int(stat_count_in)
    var bins = Int(bin_feature_count_in)
    var tid = Int(thread_idx.x)
    var unit = tid
    while unit < Int(compute_count)*ns*nf:
        var feature = unit%nf
        var stat = (unit//nf)%ns
        var leaf = Int(compute_ids.unsafe_load(unit//(nf*ns)))
        var folds = Int(feature_folds.unsafe_load(feature))
        if feature_one_hot.unsafe_load(feature) == UInt8(0) and folds > 1:
            var base = (leaf*ns+stat)*bins+Int(feature_first.unsafe_load(feature))
            var running = Float32(0)
            for bin in range(folds):
                running = ftz(running+histograms.unsafe_load(base+bin))
                histograms.unsafe_store(base+bin, running)
        unit += SCORE_BLOCK_SIZE
    barrier()
    unit = tid
    while unit < Int(subtract_count)*ns*bins:
        var bin = unit%bins
        var stat = (unit//bins)%ns
        var pair = unit//(bins*ns)
        var dst = (Int(subtract_from.unsafe_load(pair))*ns+stat)*bins+bin
        var src = (Int(subtract_what.unsafe_load(pair))*ns+stat)*bins+bin
        var value = ftz(histograms.unsafe_load(dst)-histograms.unsafe_load(src))
        if stat == 0:
            value = max(value, Float32(0))
        histograms.unsafe_store(dst, value)
        unit += SCORE_BLOCK_SIZE
    barrier()
    compute_optimal_splits_kernel[score_function, normalize](bf_skip, bin_feature_count_in, bf_feature_id, feature_weights,
        histograms, part_stats, stat_count_in, part_ids, p_count_in, multiclass_optimization, lambda_l2, score_std_dev,
        global_seed, out_score, out_bin)
