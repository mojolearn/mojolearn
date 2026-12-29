# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""One complete CatBoost-compatible oblivious-tree level on the GPU. Kernel ordering is contractual: copy precedes subtract, and scan precedes scoring."""

from gbdt.options.catboost_options import infinite_score_message
from core.device_plan import DevicePlan, plan_for_single
from std.math import sqrt
from max.gpu import block_dim, block_idx, thread_idx
from std.memory import stack_allocation
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.atomic import Atomic

from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_zero import enqueue_fill
from gbdt.device_units import device_multiprocessor_count

from checks.fixed_point import choose_scale
from gbdt.methods.random_score_bodies import std_dev_of_sums
# TOMBSTONE: MOJOLEARN_TREES_T21_STREAMS (DELETE-ARM, replica stream sweep, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at efe2e38a94.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_T21_STREAMS.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
# The stream count is its default 1 below (one replica stream, the kernels' stream 0).
from gbdt.trees_hist_switches import HIST_SYM_FEATURE_PARALLEL
from gbdt.trees_small_switches import HIST_REP_SM, HIST_REP_SM_ON, HIST_REP_BPSM, HIST_REP_DEVICE, HIST_REP_DEVICE_X4
from gbdt.methods.greedy_subsets_searcher.kernel.hist_2_one_byte_8bit_wide import (
    hist2_8bit_wide_kernel,
    wide_columns_for,
)

from gbdt.gpu_lib.gpu_manager import TCudaManager
from gbdt.methods.kernel_add_model_value import (
    add_model_value_kernel,
)
from gbdt.models.oblivious_model import (
    BIN_SPLIT_TAKE_BIN,
    BIN_SPLIT_TAKE_GREATER,
    TBinarySplit,
)
from gbdt.models.tensor_ctr_value_table import (
    materialize_staged_tensor_cindex_device,
    persist_synchronized_mixed_path,
    stage_next_feature_freq_after_winner,
    TStagedTensorCandidate,
    TTensorCtrRegistry,
)
from gbdt.ctrs.ctr_binarization import TBinarizationOptions
from gbdt.methods.greedy_subsets_searcher.split_properties_helper import (
    HISTOGRAMS_CURRENT_PATH,
    HISTOGRAMS_PREVIOUS_PATH,
    HISTOGRAMS_ZEROES,
    LeafRecord,
    build_necessary_histograms,
    non_zero_leaves,
    zero_leaves,
)
from std.sys.compile import is_defined
from std.sys.info import size_of
from xtrees.common.device_liveness import (
    DEAD_DEVICE_CANARY_MAGIC,
    DEAD_DEVICE_POISON,
    write_canary_kernel,
)
from core.identity_trace import IdentityTrace
from gbdt.methods.greedy_subsets_searcher.depthwise_stage_times import (
    StageTimes,
)
from gbdt.gpu_data.gpu_structures import CFeature
from gbdt.methods.greedy_subsets_searcher.kernel.histogram_utils import (
    choose_scale_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.greedy_gate_walk import (
    greedy_gate_and_tail,
    root_partition_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.split_resolve import (
    RESOLVE_BLOCK_SIZE,
    resolve_and_pack_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_2_one_byte_8bit import (
    H8_BLOCK,
    hist2_8bit_gather_kernel,
    hist2_8bit_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.histogram_utils import (
    hist2_level_quantize_kernel,
    snap_gradients_to_scale_kernel,
    snap_plane_to_scale_kernel,
    snap_plane_to_scale_dev_kernel,
)
from checks.numerics import numeric_mode_name
from std.os import getenv
from core.multi_gpu import peer_clone
# Module cycle on purpose (Mojo resolves it, as gbdt.models.oblivious_model <->
# non_symmetric_tree already do): the dispatcher calls back into this file's
# one-device `launch_histograms_for_blocks`.
from gbdt.methods.pointwise_multi_gpu import gbdt_hist_dispatch

from gbdt.gpu_data.kernel.binarize import (
    WRITE_BLOCK_SIZE,
    write_compressed_index_kernel,
)
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_L2,
)
from gbdt.data.permutation import TRandom
from gbdt.methods.greedy_subsets_searcher.kernel.compute_scores import (
    FLOAT32_MAX,
    SCORE_BLOCK_SIZE,
    TARGET_VARIANCE_BLOCK,
    compute_optimal_splits_kernel,
    compute_target_variance_kernel,
    target_variance_blocks,
)
# lane w1089d: monotone constraints on symmetric trees (`run_tree_layout_traced`'s
# `monotone` instantiation alone launches these)
from gbdt.methods.greedy_subsets_searcher.isotonic_search import (
    IsotonicSearchBuffers,
)
from gbdt.methods.greedy_subsets_searcher.kernel.isotonic_scores import (
    ISO_ORDER_BLOCK,
    iso_optimal_splits_kernel,
    iso_order_kernel,
)
# lane w1089e: model_size_reg (`run_tree_layout_traced`'s `weighted`
# instantiation alone launches it)
from gbdt.methods.greedy_subsets_searcher.kernel.size_reg_weights import (
    SIZE_REG_BLOCK,
    size_level_weights_kernel,
)
from gbdt.targets.kernel.pointwise_targets import (
    deterministic_sum_lanes_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_binary import (
    binary_hist_gather_kernel,
    binary_hist_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.histogram_utils import (
    copy_histograms_kernel,
    fixed_to_float_kernel,
    scan_histograms_kernel,
    substract_histograms_kernel,
    substract_histograms_vec4_kernel,
    copy_histograms_vec4_kernel,
    write_reduces_from_fixed_kernel,
    write_reduces_histograms_kernel,
    zero_histogram_kernel,
    zero_histograms_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.point_hist_half_byte_template import (
    BLOCK_SIZE,
)
from gbdt.methods.leaves_estimation.leaves_estimation import (
    LEAF_BLOCK,
    compute_leaf_values_kernel,
)
from gbdt.gpu_data.grid_policy import (
    POLICY_BINARY,
    POLICY_HALF_BYTE,
    POLICY_ONE_BYTE,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_half_byte import (
    half_byte_hist_gather_kernel,
    half_byte_hist_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_one_byte import (
    ONE_BYTE_BLOCK_SIZE,
    one_byte_block_size,
    one_byte_hist_gather_kernel,
    one_byte_hist_kernel,
)
from gbdt.gpu_data.feature_blocks import PolicyBlock, blocks_for
from gbdt.gpu_data.compressed_index_builder import (
    CompressedIndexLayout,
    build_layout,
)
from gbdt.gpu_util.copy import (
    COPY_BLOCK,
    copy_f32_kernel,
    copy_u32_kernel,
)
from gbdt.gpu_util.partitions_reduce import (
    partition_stats_chunks,
    STATS_BLOCK,
    compute_partition_stats,
)
from checks.kernel_matrix import (
    COLUMN_APPLE,
    HIST_SMEM_SHARED2_I32,
    PINNED_PARTITION_CHUNKS_SM,
    TARGET_COLUMN,
    deterministic_flush_for,
    greedy_one_byte_fixed_for,
    partition_chunks_sm_for,
    ridx_only_splits_for,
)
from gbdt.gpu_util.kernel.partition_stats_gather import (
    compute_partition_stats_gather,
)
from gbdt.methods.greedy_subsets_searcher.kernel.split_points_ridx import (
    launch_reorder_index_only,
)
from checks.numerics import PIN_DETERMINISM
from checks.numerics import NUMERIC_IDENTICAL
from gbdt.methods.greedy_subsets_searcher.kernel.hist_one_byte import (
    BUILD_MODE as HIST_BUILD_MODE,
)
from gbdt.methods.greedy_subsets_searcher.kernel.split_points import (
    launch_reorder_in_leaves,
    split_points_grid_x,
    SPLIT_BLOCK_SIZE,
    gather_in_leaves_kernel,
    gather_index_in_leaves_kernel,
    split_and_make_sequence_kernel,
    update_partitions_after_split_kernel,
    update_partitions_and_plan_kernel,
)
from gbdt.methods.leaves_estimation.leaves_estimation import (
    LEAF_BLOCK,
    compute_leaf_values_kernel,
)
from gbdt.gpu_data.grid_policy import (
    POLICY_BINARY,
    POLICY_HALF_BYTE,
    POLICY_ONE_BYTE,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_half_byte import (
    half_byte_hist_gather_kernel,
    half_byte_hist_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_one_byte import (
    ONE_BYTE_BLOCK_SIZE,
    one_byte_block_size,
    one_byte_hist_gather_kernel,
    one_byte_hist_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_2_one_byte_base import (
    HIST2_SMEM_MODE,
    hist2_block_size,
    hist2_one_byte_gather_kernel,
    hist2_one_byte_kernel,
)
from gbdt.gpu_data.feature_blocks import PolicyBlock, blocks_for
from gbdt.gpu_data.compressed_index_builder import (
    CompressedIndexLayout,
    build_layout,
)
from gbdt.gpu_util.copy import (
    COPY_BLOCK,
    copy_f32_kernel,
    copy_u32_kernel,
)
from gbdt.gpu_util.partitions_reduce import (
    STATS_BLOCK,
    compute_partition_stats,
)
from gbdt.methods.greedy_subsets_searcher.kernel.split_points import (
    PARTITION_BLOCK,
    launch_stable_partition,
)
from gbdt.gpu_util.kernel.reorder_single_pass import (
    launch_stable_partition_routed,
)
from gbdt.gpu_util.kernel.reorder_one_bit import FAST_SORT_SIZE
from gbdt.gpu_util.partitions_reduce import partition_stats_finish_kernel
from gbdt.methods.greedy_subsets_searcher.kernel.split_points import (
    partition_place_kernel,
    partition_scan_chunks_kernel,
)
from gbdt.methods.greedy_subsets_searcher.kernel.fused_level import (
    FUSED_LEVEL_BLOCK,
    sym_copy_update_kernel,
    sym_resolve_split_count_kernel,
    sym_scan_sub_pstats_kernel,
)

# ================= DEVIATION 3110 (scheduling only) =================
# THE SYMMETRIC LEVEL IN FEWER LAUNCHES AND THE TREE IN ONE DRAIN (lane
# hr-gbdt-small, plan HOST_ROUTE_REMOVAL (git history)). A small pool was launch
# and sync bound on the GPU (Apple M4, 320 to 20,000 rows: 4 to 5 ms a Plain
# tree), which is what the deleted small-pool host route papered over. Per
# planned level the unfused schedule launches
#     hist (H) + scan + subtract + pstats partial + pstats finish + score
#     + resolve + flags + partition count + partition scan + place
#     + reorder (1 or 2) + parent copy + partition update  = H + 13 (14)
# and the fused one
#     hist (H) + [scan + subtract + pstats partial] + pstats finish + score
#     + [resolve + flags + partition count] + partition scan + place
#     + reorder (1 or 2) + [parent copy + partition update] = H + 8 (9)
# (depth 0 has no subtract: H + 12 -> H + 8). `kernel/fused_level.mojo`
# carries the argument that every fused kernel writes the unfused bytes.
# The tree's two drains (winners, then sizes) become one when the tree grows
# to full depth: the leaf tail is enqueued before the winner drain and only
# `AppendModels` (the cursor add) waits for the gates; a rare early stop
# takes the unfused tail after its rollback, exactly as before.
#
# DEFAULT ON. A partition the single-pass route would take
# (`max_live_rows > FAST_SORT_SIZE`) keeps the unfused split chain.
# ====================================================================
# TOMBSTONE: MOJOLEARN_GBDT_FUSED_LEVEL_OFF (DELETE-OLD-PATH, unfused level schedule, no A/B recorded, rule b) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 413f6bdc16.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_FUSED_LEVEL_OFF.patch; record in docs/TOMBSTONES.md.
# (Sweep 2026-11-15: the unread always-True SYM_FUSED_LEVEL alias was removed.)
# TOMBSTONE: MOJOLEARN_GBDT_FUSED_SCAN_OFF (old unfused-path bisect switch, no A/B recorded in four weeks) deleted 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_FUSED_SCAN_OFF.purge-trees.patch
# TOMBSTONE: MOJOLEARN_GBDT_FUSED_SPLIT_OFF (old unfused-path bisect switch, no A/B recorded in four weeks) deleted 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_FUSED_SPLIT_OFF.purge-trees.patch
# TOMBSTONE: MOJOLEARN_GBDT_FUSED_COPY_OFF (old unfused-path bisect switch, no A/B recorded in four weeks) deleted 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_FUSED_COPY_OFF.purge-trees.patch

#: lane fix-lossguide-fit (2026-11-15): the histogram scratch zero of
#: `launch_histograms_for_blocks` covers the block's own span
#: `max_leaves x stat_count x total_folds`, not the whole pool buffer.
#: VERDICT 2026-11-18 (A/B ab1, owed row lg-block-scratch-fill, NVIDIA L40S
#: host 37f71a6102af, driver 595.112.07, wheel d652a4b0a1, base and arm back
#: to back in one job, one run per arm, 30 cells, digests equal on all 30):
#: the B arm (`-D MOJOLEARN_TREES_BLOCK_SCRATCH_FILL_OFF`, the whole-buffer
#: zero) was 1.38x / 1.40x SLOWER on gbdt-lossguide istella fit (ours
#: 13.92 -> 19.24 s, ours-gain0 14.28 -> 20.02 s), gbdt-depthwise istella
#: prebinned fit 1.09x, every other cell within 0.92-1.06x except two
#: gbdt-symmetric istella infer cells at 0.77 / 0.78, which the define cannot
#: reach (it is read only in this fit-time histogram build; predict builds no
#: histogram): run-to-run state, not the arm. LOSER: the B arm is deleted.
#: Limits: NVIDIA only (AGENTS.md part 8); the year / covtype rows were not run.
# TOMBSTONE: MOJOLEARN_TREES_BLOCK_SCRATCH_FILL_OFF (DROPPED-slower: whole-buffer zero 1.38-1.40x on gbdt-lossguide istella fit, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fb15-ab-verdicts; code recoverable at c989eb9222.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_BLOCK_SCRATCH_FILL_OFF.patch; record in docs/TOMBSTONES.md.


def compute_target_std_dev(
    ctx: DeviceContext,
    mut stats: DeviceBuffer[DType.float32],
    size: Int,
    stat_count: Int,
    stat_line_size: Int,
    multiclass_optimization: Bool,
    sm_count: Int,
) raises -> Float64:
    """`ComputeTargetStdDev` (`greedy_search_helper.cpp:369-378`).

        using TKernel = NKernelHost::TComputeTargetVarianceKernel;
        auto l2Stats = TStripeBuffer<double>::Create(RepeatOnAllDevices(3));
        LaunchKernels<TKernel>(..., target.StatsToAggregate, l2Stats,
                               target.MultiLogitOptimization);
        auto l2StatsCpu = ReadReduce(l2Stats);
        //        double sum = l2StatsCpu[0];
        double sum2 = l2StatsCpu[1];
        double weight = l2StatsCpu[2];
        return sqrt(sum2 / (weight + 1e-100));

    **THE DENOMINATOR IS THE SUMMED WEIGHT, NOT THE ROW COUNT**, and the
    doc-parallel arm's `ComputeStdDev` divides the same numerator by the
    row count instead (`random_score_helper.h:14-15`). CatBoost's two arms
    therefore produce DIFFERENT noise magnitudes from the same target
    whenever the weights are not all 1 -- which under Newton, their default
    leaf estimation, is always. Both behaviors are kept; see the file
    docstring of `gbdt/methods/random_score_helper.mojo`.

    Lane 0 is their `sum`, computed by the kernel and commented out by
    their host. Read here and discarded for the same reason: the kernel
    writes it either way.
    """
    if size <= 0 or stat_count <= 1:
        return 0.0
    var n_blocks = target_variance_blocks(size, sm_count)
    var partials = ctx.enqueue_create_buffer[DType.float32](3 * n_blocks)
    var l2_stats = ctx.enqueue_create_buffer[DType.float32](3)
    ctx.enqueue_function[compute_target_variance_kernel](
        stats.unsafe_ptr(),
        Int32(size),
        Int32(stat_count),
        Int32(stat_line_size),
        Int32(1) if multiclass_optimization else Int32(0),
        partials.unsafe_ptr(),
        grid_dim=(n_blocks, 1, 1),
        block_dim=(TARGET_VARIANCE_BLOCK, 1, 1),
    )
    # their `FillBuffer(aggregatedStats, 0.0, 3, stream)` before the launch
    # (`compute_scores.cu:293`) has no counterpart: nothing is accumulated
    # into `l2_stats`, the deterministic fold WRITES all three slots.
    ctx.enqueue_function[deterministic_sum_lanes_kernel[3]](
        partials.unsafe_ptr(), Int32(n_blocks), l2_stats.unsafe_ptr(),
        grid_dim=1, block_dim=256,
    )
    var h = ctx.enqueue_create_host_buffer[DType.float32](3)
    ctx.enqueue_copy(dst_buf=h, src_buf=l2_stats)
    ctx.synchronize()
    # reading `h` HERE, after the synchronize, is what keeps the staging
    # buffer alive across the copy ([[mojo-buffer-freed-at-last-use]]); the
    # two device buffers are held to the same point below.
    var sum2 = Float64(h[1])
    var weight = Float64(h[2])
    _ = partials^
    _ = l2_stats^
    return std_dev_of_sums(sum2, weight)


@fieldwise_init
struct LevelResult(Copyable, Movable):
    """What one level produced, read back for checking."""

    var chosen_bin_feature: Int
    var score: Float32
    var left_size: Int
    var right_size: Int



# `TCFeature` is one struct in their kernels, not four parallel arrays, so the
# driver has to build an array of it. Mojo device buffers are DType-shaped, so
# the array is allocated as raw bytes and bitcast, which is what
# `size_of[CFeature]()` is for.
comptime CFEATURE_BYTES = size_of[CFeature]()

# ================= DEVIATION 1905 =================
# THE SYNCHRONIZE AUDIT. Every `ctx.synchronize()` in this file was
# classified -- serves a host read that still exists / serves staging
# lifetime (the step-33 race class) / serves nothing reachable -- and the
# full 24-site table is in this deviation's commit message. The training
# path (`run_tree_layout_traced`) was already at ONE drain per tree
# (DEVIATION 94); what the audit found dead were five drains that ordered
# nothing the queue did not already order and freed no staging: three in
# `run_tree`'s level loop, one after its leaf-values launch, and the
# rollback branch's drain in the traced driver. Those five compile out
# under FAST behind this comptime truth, the DEVIATION-1876 pattern:
# IDENTICAL keeps today's schedule byte-for-byte, drains included,
# because IDENTICAL's contract is the code path and the identity gate
# rebuilds it against main. Kept-but-mergeable drains (staging-lifetime
# holders in the check-tier probes `run_one_level` / `run_tree`) are
# DECLINED with the price stated in the ledger: merging them moves
# `_ = staging^` destruction points, the file's named recurring bug
# class, to save microseconds on paths no benchmark runs.
comptime IDENTICAL_DRAIN_SCHEDULE = HIST_BUILD_MODE == NUMERIC_IDENTICAL

# ================= DEVIATION 134f =================
# THE GREEDY POSITIVE CONTROL, REQUIRED-RED. Build with
#
#     -D MOJOLEARN_134_CONTROL=1
#
# and `TTreeWorkspace.__init__`'s fourteen holds-past-drain (the exact
# fix a4aee262 landed 2026-08-22) compile out, so every staging buffer's
# lifetime ends at its last `enqueue_copy` again -- the PRE-FIX ctor,
# recreated verbatim: thirteen intervening host allocations between the
# first stager's death and the drain, two exact size-and-type matches
# among the followers (the ranked greedy candidate for the
# 2/12 first-div-t2 sighting). A comptime define, not an env var, for
# the same reason `GLOBAL_NUMERIC_MODE` is one: destruction points are
# decided at compile time and no runtime branch can move them -- a
# runtime `if` around a `^` transfer extends the lifetime TO the branch
# and the sabotage silently stops sabotaging.
#
# SEMANTICS (the soak driver, checks/determinism_soak.mojo, went with
# b578ee5221; git history keeps it): RED under this control = the lifetime mechanism is
# CONFIRMED for the greedy arm, and DEVIATION 134 CLOSES once the
# un-sabotaged soak pair is quiet. QUIET under this control is NOT a
# pass -- it is a finding: the 134b load window (20-30 concurrent GPU
# processes), not the lifetime alone, was the missing ingredient, and
# 134 STAYS OPEN. Run it quiet-box first, then under the synthetic load
# recipe. This define must never reach a shipped
# build; nothing but the soak invocation passes it.
comptime SOAK_134_CONTROL = is_defined["MOJOLEARN_134_CONTROL"]()

# ====================================================
# DEVIATION 2040: cap FAST's histogram replication at the pinned count.
# **MEASURED 2026-09-03 AND IT MADE NO DIFFERENCE. THE HYPOTHESIS IS DEAD.**
#
# The reasoning was: `replication_for` below is a faithful implementation of CatBoost's
# grid sizing and the formula multiplies the machine's core count, an MI325X
# reports 304, so at the two levels that touch every row FAST asks for ~8x
# the replicas IDENTICAL's pinned 32 asks for. That would explain IDENTICAL
# beating FAST on the gbdt lane (0.731 on a 304-CU MI325X against 0.938 on a
# 132-SM H100 -- an effect that tracks core count).
#
# `tools/fast_replication_ab.sh` on an MI325X at 1,000,000 rows, two FAST
# builds alternated, three rounds: gbdt 1.001, rf 1.000, et 0.996, every row
# bits-equal. THE CAP IS INERT ON TIME. Reach is not in doubt -- the two
# binaries differ (8,672,456 vs 8,676,552 bytes, different md5) -- so the
# define compiled in and changed codegen and the timing did not move.
#
# WHAT THIS DOES AND DOES NOT SETTLE. It kills the replication factor as the
# explanation. It does NOT explain why IDENTICAL is faster on this lane, and
# TWO OTHER CANDIDATES FROM THE SAME AUDIT REMAIN UNTESTED, both of which
# this flag was deliberately scoped away from:
#   (1) `partition_stats_chunks` (gbdt/gpu_util/partitions_reduce.mojo:250)
#       reads the SAME pin and gives FAST 304 chunks against IDENTICAL's 32,
#       so phase 1 writes 9.5x more float partials and phase 2 reduces them.
#       This flag does not touch it, because that fold's shape decides which
#       rows form a rounded partial on the float histogram families.
#   (2) `reorder_single_pass_for` (checks/kernel_matrix.mojo:1789) routes
#       FAST-on-AMD into a decoupled-lookback partition kernel whose lookback
#       walk is SERIAL ON THREAD 0 with a global atomic ticket, while
#       IDENTICAL takes the three-launch stable partition. That file records
#       its own A/B as OWED and it has never been run on AMD.
#
# The flag stays, OFF, because a refuted hypothesis with a measurement behind
# it is worth more than an untested one, and because it is the control for
# whichever of (1) or (2) turns out to matter.
comptime FAST_REPLICATION_PIN_2040 = is_defined[
    "MOJOLEARN_2040_FAST_REPLICATION_PIN"
]()

# ================= DEVIATION BLOCK 2031 =================
# RIDX-ONLY SPLITS FOR THE SYMMETRIC DRIVER -- DEVIATION 1902's schedule,
# which the depthwise and lossguide drivers already run, transplanted to
# `run_tree_layout_traced`. Under the flag the stat planes stay
# STATIONARY in document order for the life of the fit and a split
# permutes only the 4 B/row index:
#
#   * `launch_histograms_for_blocks` takes `ridx_stats = True`, routing
#     every gather kernel's stat loads through `row_index` (the depth-0
#     DIRECT kernels are untouched in both arms -- the root's index is
#     the identity);
#   * `launch_reorder_in_leaves` (2*ceil(statCount/8)+2 launches at
#     stat_count 2 on the slow arm this driver always takes, plus
#     stat_count*4 B/row read AND written twice per level) becomes
#     `launch_reorder_index_only` (2 launches, index only);
#   * both `compute_partition_stats` calls become
#     `compute_partition_stats_gather` -- phase 1 fetches each stat
#     through the index, phase 2 and the chunk formula are the SHARED
#     kernels unchanged.
#
# THE BIT ARGUMENT IS DEVIATION 1902's, VERBATIM (split_points_ridx.mojo
# banner): a permutation of floats moves bytes and never re-rounds, and
# every reader enumerates the same rows in the same order through the
# index that the moved buffer would have presented positionally -- the
# value sequence entering every accumulation is identical, so the sums
# are identical to the bit. The ROUTING is still inherited from the
# `ridx_only_splits_for` matrix row: False under IDENTICAL on every
# column (IDENTICAL's contract is the code path, not just the bits --
# DEVIATION 1901), True on the four named GPU columns under FAST. So
# this candidate is FAST-TIER ONLY by routing, expected model-identical,
# and the A/B gate must confirm the fingerprint before any default flip.
#
# WHAT IT BUYS at 1M-2M rows: per level, 2 launches and
# ~2 * 2 * stat_count * 4 B/row of reorder traffic (the copy out and the
# gather back of both planes) are deleted; at depth 8 over 1M rows that
# is ~128 MB of traffic per tree that no longer moves. The hist gather
# arm reads the same bytes it read before -- the fetch moves from the
# reorder pass to the consumer.
#
# OFF BY DEFAULT: the define is absent from every shipped build. Arm B
# builds with `-D MOJOLEARN_2031_SYM_RIDX_SPLITS=1` (define deleted 2026-11-15). UNVERIFIED, RUN
# OWED -- A/B commands in archive/research/gbdt/UPSTREAM_SURVEY_2026-09.md and the PLAN
# appendix; the gates that must hold under the define are
# `check-fit-pointwise` (both searchers, one tree),
# `check-logloss-train` (the estimation arm reads the partition the
# split schedule produced -- A GATE MUST EXERCISE THE CHANGED ARM) and
# `searcher_parity_covtype_check` (mixed policies, the shape that
# catches numbering).
# ====================================================
comptime SYM_RIDX_MAX_FEATURES = 64
"""trees-apple2's old bound (arm B only, see `ridx_schedule_pays`): the
ridx schedule was taken only when the layout had at most this many features,
a cut placed between the two board widths it was measured at (16 and 220)."""

# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (DELETE-OLD-PATH, IDENTICAL master rollback, EXP:2438 DELETED; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at e2e7e7425f.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
comptime RIDX_FEATURE_CUT_OFF = is_defined[
    "MOJOLEARN_GBDT_RIDX_COST_RULE_OFF"
]()
"""lane/no-dim-idn (2026-10-04): `-D MOJOLEARN_GBDT_RIDX_COST_RULE_OFF`
restores the old 64-feature cut in the symmetric and the depthwise drivers
(A/B arm B). Bit-inert either way: both schedules give the same digests."""

# TOMBSTONE: MOJOLEARN_GBDT_RIDX_GATHER_COST (DELETE-ARM, gather cost sweep knob, no A/B recorded, rule a) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 5ee0e727f3.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_RIDX_GATHER_COST.patch; record in docs/TOMBSTONES.md.
comptime RIDX_GATHER_COST = 2
"""The cost of one gathered 4-byte stat load in units of one contiguous
4-byte load (`ridx_schedule_pays`). 2 is the smallest integer ratio at which
a gather costs more than a streamed load (a leaf's rows are visited in
ascending row order, so most gathers share a sector or line with a
neighbor); it is a hardware assumption, not fitted to a dataset."""


@always_inline
def ridx_schedule_pays(n_features: Int) -> Bool:
    """lane/no-dim-idn (2026-10-04): whether the ridx-only split schedule
    (DEVIATION 2031 symmetric, 1902 depthwise) moves fewer bytes per row per
    level than the stat-plane reorder it replaces, for ANY width. Replaces
    the fixed 64-feature cut (`SYM_RIDX_MAX_FEATURES`), which sat between
    the board widths 16 and 220.

    Per row per level, in units of one contiguous 4-byte load (r =
    RIDX_GATHER_COST for a gathered one):
      saved by ridx: the reorder's copy out (read + write) and gather back
                     (gathered read + write) of every stat plane:
                     stat_count * (r + 3);
      added by ridx: every 4-feature group's histogram pass gathers each
                     stat plane instead of streaming it:
                     groups * stat_count * (r - 1).
    ridx pays when groups * (r - 1) <= r + 3; stat_count cancels. r = 2:
    groups <= 5, i.e. up to 20 features. Covers neighboring widths smoothly
    (one more group can flip it, at any width), and the decision is
    bit-inert, so the edge only picks the faster same-order schedule."""
    comptime if RIDX_FEATURE_CUT_OFF:
        return n_features <= SYM_RIDX_MAX_FEATURES
    var groups = (n_features + 3) // 4
    var r = RIDX_GATHER_COST
    if r <= 1:
        return True
    return groups * (r - 1) <= r + 3

# TOMBSTONE: MOJOLEARN_2031_SYM_RIDX_SPLITS (DELETE-ARM, opt-in arm off Apple, no A/B recorded, rule a) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 931e7ca76a.
# Restore: git apply experiments/removed/MOJOLEARN_2031_SYM_RIDX_SPLITS.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_2031_SYM_RIDX_SPLITS_OFF (DELETE-OLD-PATH, Apple permuting reorder, no A/B recorded, rule b) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 931e7ca76a.
# Restore: git apply experiments/removed/MOJOLEARN_2031_SYM_RIDX_SPLITS_OFF.patch; record in docs/TOMBSTONES.md.
comptime SYM_RIDX_SPLITS_2031 = (
    TARGET_COLUMN == COLUMN_APPLE
    and ridx_only_splits_for[
        TARGET_COLUMN, HIST_BUILD_MODE == NUMERIC_IDENTICAL
    ]()
)
"""DEFAULT ON APPLE since trees-apple2 (2026-09-28), both modes (the
`ridx_only_splits_for` row admits Apple IDENTICAL since the same lane):
M4 Pro 1M rows FAST SymmetricTree taxi 919 -> 835 ms (0.909), the SAME
model digest (steward 1790608403999). Off on every other column."""

# ================= DEVIATION BLOCK 2580 =================
# QUANTIZE THE STATS ONCE PER LEVEL, NOT ONCE PER 4-FEATURE GROUP. Every
# one-byte hist_2 kernel (fused 8-bit and the 5/6/7-bit ladder) computed
# `hist2_dither(pos)` and two `hist2_quantize` calls per row INSIDE each
# group's walk: 55 quantizes per row per level at Istella-S's 220
# features, 4 at taxi's. `hist2_level_quantize_kernel` now writes the
# level's compute leaves into one Int32 plane of the stat plane's shape,
# one launch per level after the reorder, and the kernels read two Int32s
# per point. Same position, same dither key, same scale, so the histogram
# receives the same integer addends and no bit can move.
#
# Was opt-in (`-D MOJOLEARN_2580_LEVEL_QUANT=1`, deleted 2026-11-15). Reached the fused 8-bit
# kernel on both tiers (IDENTICAL's maxBins ladder sends 254-border blocks
# there; FAST's `greedy_one_byte_fixed_for` sends every width there) and
# the ladder under 2581. Off under DEVIATION 2031, whose stat reads go
# through row ids. Named checks, one per side:
# `checks/sym_arms_check.mojo` `check_2580_off` / `check_2580_on`.
# ====================================================
# TOMBSTONE: MOJOLEARN_2580_LEVEL_QUANT (DELETE-ARM, opt-in arm, no A/B recorded, rule a) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 7a9e6c5691.
# Restore: git apply experiments/removed/MOJOLEARN_2580_LEVEL_QUANT.patch; record in docs/TOMBSTONES.md.
# The level quantize kernel stays: `checks/sym_arms_check.mojo` instantiates both sides.

# ================= DEVIATION BLOCK 2581 =================
# PICK THE BIT WIDTH PER 4-FEATURE GROUP. CatBoost's
# `TComputeSplitPropsGroupsBuilder` picks 5, 6, 7 or 8 bits from each
# group's widest feature (`GetHistogramSpecialization`,
# `compute_by_blocks_helper.cpp`). Ours keyed the width on the WHOLE
# one-byte block's widest feature (IDENTICAL) or took 8 bits for every
# width (FAST, DEVIATION 1906), so a 30-fold group paid a 256-bin slice,
# its zeroing and its reduce. `OneByteWidthPlan` sorts a block's groups by
# width once per fit, and one launch per width present (at most three
# more per level) takes them, the column of each group read from a map
# after its features. Every width accumulates the same per-row Int32
# addends into the same accumulator cells, and integer sums do not
# depend on grouping, so no bit can move.
#
# DEFAULT ON UNDER IDENTICAL since 2026-09-11 (MI300X Hot Aisle, tools/
# flip_verdict.py FLIP geomean=0.995 taxi=1.006 istella=0.985 quality=ok);
# FAST keeps the block-widest ladder (its opt-in arm measured NO FLIP
# geomean=1.007 on the same box; both switches deleted 2026-11-15). What it reaches today: Istella-S's one-byte block is 32
# groups, 31 of them 8-bit and one short 7-bit group, so one group leaves the
# 8-bit route; taxi's two groups are both 8-bit and only change launcher.
# Named checks, one per side, both instantiated explicitly whatever the
# defines: `checks/sym_arms_check.mojo` `check_2581_off` / `check_2581_on`.
# `MOJOLEARN_GBDT_PATH=1` prints each fit's per-width group counts.
# ====================================================
from checks.numerics import GLOBAL_NUMERIC_MODE
from checks.numerics import NUMERIC_FAST

# TOMBSTONE: MOJOLEARN_LEGACY_NARROW_SYM_RIDX (DELETE-OLD-PATH, FAST 64-feature cap, EXP:1331 OWED, no A/B recorded, rule b) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at f0b3e68972.
# Restore: git apply experiments/removed/MOJOLEARN_LEGACY_NARROW_SYM_RIDX.patch; record in docs/TOMBSTONES.md.
comptime SYM_RIDX_GENERAL = GLOBAL_NUMERIC_MODE == NUMERIC_FAST
"""lane apple-fast-no-narrow-2 (2026-10-04): under FAST the DEVIATION 2031
ridx-only schedule takes every layout width. SYM_RIDX_MAX_FEATURES (64)
sat between taxi's 16 and istella's 220 features with only those two points
measured; removed as benchmark-tuned, replacement UNMEASURED. No kernel
needs it: the schedule is bit-inert at any width (DEVIATION 1902's
argument), so it is a speed choice only. IDENTICAL still
uses the board-shaped rule; generalize it on every vendor together
(same-bits rule), owed to the IDENTICAL program."""

# TOMBSTONE: MOJOLEARN_2581_GROUP_WIDTH (DELETE-ARM, FAST opt-in arm, NO FLIP on MI300X, rule a) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at a0d1816b17.
# Restore: git apply experiments/removed/MOJOLEARN_2581_GROUP_WIDTH.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_2581_GROUP_WIDTH_OFF (DELETE-OLD-PATH, IDENTICAL block-widest ladder, no A/B recorded for the old path, rule b) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at a0d1816b17.
# Restore: git apply experiments/removed/MOJOLEARN_2581_GROUP_WIDTH_OFF.patch; record in docs/TOMBSTONES.md.
comptime SYM_GROUP_WIDTH_2581 = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL

#: Threads per block of the level quantize launch; no shared memory.
comptime LEVEL_QUANT_BLOCK = 512


def make_split_features_buffers(
    ctx: DeviceContext, count: Int
) raises -> Tuple[DeviceBuffer[DType.uint8], HostBuffer[DType.uint8]]:
    """Their `splitFeaturesGpu` (`split_properties_helper.cpp:856`)."""
    var d = ctx.enqueue_create_buffer[DType.uint8](count * CFEATURE_BYTES)
    var h = ctx.enqueue_create_host_buffer[DType.uint8](
        count * CFEATURE_BYTES
    )
    return (d^, h^)


def run_one_level(
    ctx: DeviceContext,
    n_rows: Int,
    n_features: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut row_index: DeviceBuffer[DType.uint32],
    total_weight: Float32,
    total_gradient: Float32,
) raises -> LevelResult:
    """Depth 0: one leaf holding every row, split into two.

    Depth 0 is the honest place to start an end-to-end run because it needs
    no sibling subtraction (there is no sibling) and no `PreviousPath`
    bookkeeping, so it exercises the SEQUENCE without also exercising the
    level planner, which is checked separately.
    """
    var stat_count = 2  # [weight, gradient], their layout
    var n_leaves = 2  # the level's output

    # LAUNCH WIDTH. CatBoost sizes these grids as
    # `(leavesCount > 4 ? 2 : 4) * TArchProps::SMCount()`
    # (`split_points.cu:559`, `:388`, `:214`), i.e. dozens of blocks, and
    # every one of these kernels carries a grid-stride loop so the count is
    # free to choose. The driver originally passed grid_dim=(1,1,1) to all
    # three, which is correct and runs one threadgroup on the whole machine:
    # measured 0.989 ms for the index gather, which moves ONE UInt32 per row
    # and should be bandwidth-trivial. Same error the partition had.
    var wide = (n_rows + 255) // 256
    if wide > 256:
        wide = 256
    if wide < 1:
        wide = 1

    # --- partitions: one leaf, every row --------------------------------
    var p_off = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
    var p_sz = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
    var hp_off = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
    var hp_sz = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
    var h_off = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
    var h_sz = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
    var h_off2 = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
    var h_sz2 = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
    h_off.unsafe_ptr().unsafe_store(0, UInt32(0))
    h_off.unsafe_ptr().unsafe_store(1, UInt32(0))
    h_sz.unsafe_ptr().unsafe_store(0, UInt32(n_rows))
    h_sz.unsafe_ptr().unsafe_store(1, UInt32(0))
    for i in range(n_leaves):
        h_off2.unsafe_ptr().unsafe_store(i, h_off.unsafe_ptr().unsafe_load(i))
        h_sz2.unsafe_ptr().unsafe_store(i, h_sz.unsafe_ptr().unsafe_load(i))
    ctx.enqueue_copy(dst_buf=p_off, src_ptr=h_off.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=p_sz, src_ptr=h_sz.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=hp_off, src_ptr=h_off2.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=hp_sz, src_ptr=h_sz2.unsafe_ptr())

    var leaf0 = ctx.enqueue_create_buffer[DType.uint32](1)
    var h_leaf0 = ctx.enqueue_create_host_buffer[DType.uint32](1)
    h_leaf0.unsafe_ptr().unsafe_store(0, UInt32(0))
    ctx.enqueue_copy(dst_buf=leaf0, src_ptr=h_leaf0.unsafe_ptr())

    # --- feature descriptors: binary, one fold each ----------------------
    var folds = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var fold_off = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var grp_off = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var grp_sz = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var hfa = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    var hfb = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    var hfc = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    var hfd = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    for f in range(n_features):
        hfa.unsafe_ptr().unsafe_store(f, UInt32(1))
        hfb.unsafe_ptr().unsafe_store(f, UInt32(f))
        hfc.unsafe_ptr().unsafe_store(f, UInt32(0))
        hfd.unsafe_ptr().unsafe_store(f, UInt32(n_features))
    ctx.enqueue_copy(dst_buf=folds, src_ptr=hfa.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=fold_off, src_ptr=hfb.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=grp_off, src_ptr=hfc.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=grp_sz, src_ptr=hfd.unsafe_ptr())

    # `TBinarizedFeature::OneHotFeature`, which the scan tests before it
    # prefix-sums anything (`histogram_utils.cu:395`). These are plain binary
    # features, so none of them is one-hot.
    var one_hot = ctx.enqueue_create_buffer[DType.uint8](n_features)
    var hoh = ctx.enqueue_create_host_buffer[DType.uint8](n_features)
    for f in range(n_features):
        hoh.unsafe_ptr().unsafe_store(f, UInt8(0))
    ctx.enqueue_copy(dst_buf=one_hot, src_ptr=hoh.unsafe_ptr())

    # --- histogram buffer: [leaf][stat][binFeature] ----------------------
    var hist_cells = n_leaves * stat_count * n_features
    var hist = ctx.enqueue_create_buffer[DType.float32](hist_cells)
    # their `FillBuffer(subsets.Histograms, 0.0f)` in `CreateInitialSubsets`
    # (`split_properties_helper.cpp:1061`). The histogram kernels do not
    # write a cell whose accumulator is zero, so an unfilled allocation is
    # read back as whatever the driver handed us.
    enqueue_fill(ctx, hist, Float32(0.0))
    # run_one_level is depth 0 with one block per partition, so the
    # multi-block flush never fires; the scratch satisfies the signature.
    var acc_scratch = ctx.enqueue_create_buffer[DType.int32](hist_cells)
    var zero_ids = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
    var hz = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
    for i in range(n_leaves):
        hz.unsafe_ptr().unsafe_store(i, UInt32(i))
    ctx.enqueue_copy(dst_buf=zero_ids, src_ptr=hz.unsafe_ptr())
    ctx.synchronize()
    _ = hz^  # past the drain (step-33 race class)
    _ = hoh^  # past the drain (step-33 race class)
    _ = hfd^  # past the drain (step-33 race class)
    _ = hfc^  # past the drain (step-33 race class)
    _ = hfb^  # past the drain (step-33 race class)
    _ = hfa^  # past the drain (step-33 race class)
    _ = h_sz2^  # past the drain (step-33 race class)
    _ = h_sz^  # past the drain (step-33 race class)
    _ = h_off2^  # past the drain (step-33 race class)
    _ = h_off^  # past the drain (step-33 race class)
    _ = h_leaf0^  # past the drain (step-33 race class)

    # 1. ZERO -------------------------------------------------------------
    # `numBlocks.x = CeilDivide(binFeatureCount, blockSize)` with blockSize
    # 256 (`histogram_utils.cu:236-238`). Grid x of 1 clears only the first
    # 256 bin-features and leaves every one after that holding the previous
    # level's values, because `fixed_to_float_kernel` deliberately does not
    # write a cell whose accumulator is zero.
    ctx.enqueue_function[zero_histograms_kernel](
        zero_ids.unsafe_ptr(),
        Int32(n_features),
        hist.unsafe_ptr(),
        grid_dim=((n_features + 255) // 256, n_leaves, stat_count),
        block_dim=(256, 1, 1),
    )

    # 2. BUILD. grid z is the stat, so both planes come from one launch.
    # DEVIATION 95 turned the kernel's `fixed_scale` into a DEVICE pointer
    # and this probe-only entry kept passing the scalar -- found when
    # `pixi run probe` refused to build, the same every-known-check-
    # updated-end-to-end-command-not-run class as DEVIATION 95's own miss.
    # The VALUE stays this site's own 1.0; only where it lives changes.
    var scale_dev = ctx.enqueue_create_buffer[DType.float32](1)
    var h_scale = ctx.enqueue_create_host_buffer[DType.float32](1)
    h_scale.unsafe_ptr().unsafe_store(0, Float32(1.0))
    ctx.enqueue_copy(dst_buf=scale_dev, src_ptr=h_scale.unsafe_ptr())
    ctx.enqueue_function[binary_hist_kernel](
        folds.unsafe_ptr(),
        fold_off.unsafe_ptr(),
        grp_off.unsafe_ptr(),
        grp_sz.unsafe_ptr(),
        Int32(n_features),
        cindex.unsafe_ptr(),
        Int32(n_rows),
        Int32(0),
        stats.unsafe_ptr(),
        Int32(n_rows),
        p_off.unsafe_ptr(),
        p_sz.unsafe_ptr(),
        leaf0.unsafe_ptr(),
        hist.unsafe_ptr(),
        acc_scratch.unsafe_ptr(),
        scale_dev.unsafe_ptr(),
        Int32(n_leaves),
        Int32(stat_count),
        grid_dim=(1, 1, stat_count),
        block_dim=(BLOCK_SIZE, 1, 1),
    )

    # 3. SCAN. Binary features are one fold, so the scan is a no-op here and
    # is issued anyway: the sequence is what is being exercised, and leaving
    # a step out because this shape does not need it is how an ordering bug
    # hides until a wider feature appears.
    # Their `ids` argument: the leaves being scanned.
    var scan_ids = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
    var scan_ids_h = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
    for i in range(n_leaves):
        scan_ids_h.unsafe_ptr().unsafe_store(i, UInt32(i))
    ctx.enqueue_copy(dst_buf=scan_ids, src_ptr=scan_ids_h.unsafe_ptr())
    # `numBlocks.x = CeilDivide(fCount * 32, blockSize)`
    # (`histogram_utils.cu:442`), theirs at one WARP per feature. Ours is one
    # THREAD per feature, so the same rule is `ceil(fCount / blockSize)`. The
    # kernel guards with `feature_id >= feature_count` and has no grid-stride
    # loop, so grid x of 1 silently left every feature from 256 up unscanned.
    ctx.enqueue_function[scan_histograms_kernel](
        scan_ids.unsafe_ptr(),
        fold_off.unsafe_ptr(),
        folds.unsafe_ptr(),
        one_hot.unsafe_ptr(),
        Int32(n_features),
        Int32(n_features),
        hist.unsafe_ptr(),
        grid_dim=((n_features + 255) // 256, n_leaves, stat_count),
        block_dim=(256, 1, 1),
    )

    # 4. SCORE ------------------------------------------------------------
    var part_stats = ctx.enqueue_create_buffer[DType.float32](
        n_leaves * stat_count
    )
    var hps = ctx.enqueue_create_host_buffer[DType.float32](
        n_leaves * stat_count
    )
    hps.unsafe_ptr().unsafe_store(0, total_weight)
    hps.unsafe_ptr().unsafe_store(1, total_gradient)
    hps.unsafe_ptr().unsafe_store(2, Float32(0.0))
    hps.unsafe_ptr().unsafe_store(3, Float32(0.0))
    ctx.enqueue_copy(dst_buf=part_stats, src_ptr=hps.unsafe_ptr())

    var skip = ctx.enqueue_create_buffer[DType.uint8](n_features)
    var hsk = ctx.enqueue_create_host_buffer[DType.uint8](n_features)
    for f in range(n_features):
        hsk.unsafe_ptr().unsafe_store(f, UInt8(0))
    ctx.enqueue_copy(dst_buf=skip, src_ptr=hsk.unsafe_ptr())

    var out_score = ctx.enqueue_create_buffer[DType.float32](1)
    var out_bin = ctx.enqueue_create_buffer[DType.uint32](1)
    ctx.synchronize()
    # past the drain: the zero, histogram and scan launches read all of these (lane w697c)
    _ = zero_ids^
    _ = folds^
    _ = fold_off^
    _ = grp_off^
    _ = grp_sz^
    _ = one_hot^
    _ = acc_scratch^
    _ = scan_ids^
    _ = scan_ids_h^  # past the drain (step-33 race class)
    _ = hsk^  # past the drain (step-33 race class)
    _ = hps^  # past the drain: its copy above was still queued while `hsk` was filled
    # THE SCALE PAIR MUST OUTLIVE THE LAUNCH THAT READS IT, and until this
    # line neither did. `h_scale` was LAST USED at its `enqueue_copy` and
    # `scale_dev` at the `.unsafe_ptr()` handed to `binary_hist_kernel`, so
    # Mojo could free both there -- an ENQUEUE is not a RUN, and the very
    # next allocations (`scan_ids`, `part_stats`, `hps`) come straight off
    # the same pools. That is DEVIATION 134 exactly: the failure is a
    # garbage scale read intermittently, not a crash, so `check-level`
    # passing is not evidence against it. The drain above is the first
    # point at which the copy and the kernel have certainly run.
    _ = h_scale^
    _ = scale_dev^

    # their `TCBinFeature.FeatureId` and `binFeaturesWeights`
    # (`compute_scores.cu:136`). The weights are all 1.0 because
    # `UpdateFeatureWeights` fills 1.0 and returns early with no CTRs
    # (`update_feature_weights.cpp:14-22`) -- their value, not a stub.
    var bff = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var hbf = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    var ffw = ctx.enqueue_create_buffer[DType.float32](n_features)
    var hfw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    for f in range(n_features):
        hbf.unsafe_ptr().unsafe_store(f, UInt32(f))
    for f in range(n_features):
        hfw.unsafe_ptr().unsafe_store(f, Float32(1.0))
    ctx.enqueue_copy(dst_buf=bff, src_ptr=hbf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=ffw, src_ptr=hfw.unsafe_ptr())
    ctx.enqueue_function[
            compute_optimal_splits_kernel[SCORE_FUNCTION_COSINE]
        ](
        skip.unsafe_ptr(),
        Int32(n_features),
        bff.unsafe_ptr(), ffw.unsafe_ptr(),
        hist.unsafe_ptr(),
        part_stats.unsafe_ptr(),
        Int32(stat_count),
        leaf0.unsafe_ptr(),
        Int32(1),
        Int32(0),  # multiclassOptimization
        Float32(1.0),
        # `scoreStdDev` / `seed`: this probe entry point never asks for the
        # `random_strength` noise. `run_tree_layout` is the training path.
        Float32(0.0),
        UInt64(0),
        out_score.unsafe_ptr(),
        out_bin.unsafe_ptr(),
        grid_dim=(1, 1, 1),
        block_dim=(SCORE_BLOCK_SIZE, 1, 1),
    )
    ctx.synchronize()
    # past the drain: the score launch reads all of these (lane w697c)
    _ = skip^
    _ = bff^
    _ = ffw^
    _ = hist^
    _ = part_stats^
    _ = hfw^  # past the drain (step-33 race class)
    _ = hbf^  # past the drain (step-33 race class)

    var hos = ctx.enqueue_create_host_buffer[DType.float32](1)
    var hob = ctx.enqueue_create_host_buffer[DType.uint32](1)
    ctx.enqueue_copy(dst_ptr=hos.unsafe_ptr(), src_buf=out_score)
    ctx.enqueue_copy(dst_ptr=hob.unsafe_ptr(), src_buf=out_bin)
    ctx.synchronize()
    _ = out_score^  # past the drain: the queued downloads read both (lane w697c)
    _ = out_bin^
    # the scale buffer must outlive the hist launch's execution
    # ([[mojo-buffer-freed-at-last-use]])
    _ = scale_dev.unsafe_ptr()
    _ = h_scale.unsafe_ptr()
    var best = Int(hob.unsafe_ptr().unsafe_load(0))

    # 5. SPLIT FLAGS ------------------------------------------------------
    var built1 = make_split_features_buffers(ctx, 1)
    var sp_feats = built1[0]
    var sp_feats_h = built1[1]
    var sp_bin = ctx.enqueue_create_buffer[DType.uint32](1)
    var a = ctx.enqueue_create_host_buffer[DType.uint32](1)
    var b = ctx.enqueue_create_host_buffer[DType.uint32](1)
    var c = ctx.enqueue_create_host_buffer[DType.uint32](1)
    var d = ctx.enqueue_create_host_buffer[DType.uint8](1)
    var e = ctx.enqueue_create_host_buffer[DType.uint32](1)
    a.unsafe_ptr().unsafe_store(0, UInt32(0))
    b.unsafe_ptr().unsafe_store(0, UInt32(31 - best))  # binary shift
    c.unsafe_ptr().unsafe_store(0, UInt32(1))
    d.unsafe_ptr().unsafe_store(0, UInt8(0))
    e.unsafe_ptr().unsafe_store(0, UInt32(0))
    sp_feats_h.unsafe_ptr().unsafe_bitcast[CFeature]()[unsafe_offset=0] = (
        CFeature(
            offset=UInt32(0),
            mask=UInt32(1),
            shift=UInt32(31 - best),
            first_fold_index=UInt32(0),
            folds=UInt32(1),
            one_hot_feature=False,
        )
    )
    ctx.enqueue_copy(dst_buf=sp_feats, src_ptr=sp_feats_h.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=sp_bin, src_ptr=e.unsafe_ptr())

    var flags = ctx.enqueue_create_buffer[DType.uint8](n_rows)
    var seq = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    ctx.synchronize()
    _ = sp_feats_h^  # past the drain: the queued upload reads it (lane w697c)
    _ = e^  # past the drain (step-33 race class)

    ctx.enqueue_function[split_and_make_sequence_kernel](
        cindex.unsafe_ptr(),
        row_index.unsafe_ptr(),
        p_off.unsafe_ptr(),
        p_sz.unsafe_ptr(),
        leaf0.unsafe_ptr(),
        sp_feats.unsafe_ptr().unsafe_bitcast[CFeature](),
        sp_bin.unsafe_ptr(),
        flags.unsafe_ptr(),
        seq.unsafe_ptr(),
        grid_dim=(wide, 1, 1),
        block_dim=(SPLIT_BLOCK_SIZE, 1, 1),
    )

    # 6. STABLE PARTITION, three phases -----------------------------------
    var gmap = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var sflags = ctx.enqueue_create_buffer[DType.uint8](n_rows)
    var max_chunks = (n_rows + PARTITION_BLOCK - 1) // PARTITION_BLOCK
    var chunk_zeros = ctx.enqueue_create_buffer[DType.uint32](max_chunks)
    var chunk_offsets = ctx.enqueue_create_buffer[DType.uint32](max_chunks)
    var leaf_zeros = ctx.enqueue_create_buffer[DType.uint32](1)
    launch_stable_partition_routed[HIST_BUILD_MODE == NUMERIC_IDENTICAL](
        ctx,
        1,
        n_rows,
        leaf0,
        p_off,
        p_sz,
        flags,
        chunk_zeros,
        chunk_offsets,
        leaf_zeros,
        gmap,
        sflags,
    )

    # 7. GATHER the row index through the permutation ---------------------
    var new_index = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var new_stats = ctx.enqueue_create_buffer[DType.float32](
        stat_count * n_rows
    )
    ctx.enqueue_function[gather_index_in_leaves_kernel](
        leaf0.unsafe_ptr(),
        p_off.unsafe_ptr(),
        p_sz.unsafe_ptr(),
        row_index.unsafe_ptr(),
        gmap.unsafe_ptr(),
        new_index.unsafe_ptr(),
        grid_dim=(wide, 1, 1),
        block_dim=(256, 1, 1),
    )

    # 8. UPDATE PARTITIONS ------------------------------------------------
    var left = ctx.enqueue_create_buffer[DType.uint32](1)
    var right = ctx.enqueue_create_buffer[DType.uint32](1)
    var hl = ctx.enqueue_create_host_buffer[DType.uint32](1)
    var hr = ctx.enqueue_create_host_buffer[DType.uint32](1)
    hl.unsafe_ptr().unsafe_store(0, UInt32(0))
    hr.unsafe_ptr().unsafe_store(0, UInt32(1))
    ctx.enqueue_copy(dst_buf=left, src_ptr=hl.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=right, src_ptr=hr.unsafe_ptr())

    # `hp_off` / `hp_size` are their `partsCpu` and they are ORDINARY DEVICE
    # BUFFERS, which is a deviation and not a choice. Read the DEVIATION
    # BLOCK in `gbdt/gpu_util/gpu_data/partitions.mojo` before assuming
    # otherwise. The kernel writes them (`split_points.cu:372`, `:379`) and
    # nothing on the host can address them, so the leaf size still comes back
    # through the `enqueue_copy` below.
    ctx.enqueue_function[update_partitions_after_split_kernel](
        left.unsafe_ptr(),
        right.unsafe_ptr(),
        Int32(1),
        sflags.unsafe_ptr(),
        p_off.unsafe_ptr(),
        p_sz.unsafe_ptr(),
        hp_off.unsafe_ptr(),
        hp_sz.unsafe_ptr(),
        grid_dim=(wide, 1, 1),
        block_dim=(512, 1, 1),
    )

    # ONE partition read, which is their count. `RebuildLeavesSizes` reads
    # the parts once per `MakeSplit` (`split_properties_helper.cpp:803`,
    # reached at `:950`), and it is safe there because the read is stream
    # ordered behind the split kernel launched at `:920-934`.
    #
    # ORDERING HERE. Both the `left` / `right` uploads above and this copy
    # are enqueued on the same queue as the kernel between them, so the copy
    # cannot observe a `p_sz` the kernel has not written and the kernel
    # cannot observe an unwritten `left` / `right`. The single drain below is
    # what makes the copy's result readable on the host. The two
    # `ctx.synchronize()` calls that used to sit before and after the kernel
    # ordered nothing that the queue did not already order; they were three
    # drains per level where CatBoost has one.
    var osz = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
    ctx.enqueue_copy(dst_ptr=osz.unsafe_ptr(), src_buf=p_sz)
    ctx.synchronize()
    # past the drain: the split, partition update and gather launches read all of these (lane w697c)
    _ = sp_feats^
    _ = sp_bin^
    _ = seq^
    _ = left^
    _ = right^
    _ = hp_off^
    _ = hp_sz^
    # past the drain (step-33 race class); these two keeps used to sit before
    # the drain, which freed the staging while its upload was still queued.
    _ = hr^
    _ = hl^
    # past the drain too: the routed partition and the gather only queue (lane w697b)
    _ = leaf0^
    _ = p_off^
    _ = p_sz^
    _ = flags^
    _ = chunk_zeros^
    _ = chunk_offsets^
    _ = leaf_zeros^
    _ = gmap^
    _ = sflags^
    _ = new_index^

    return LevelResult(
        best,
        hos.unsafe_ptr().unsafe_load(0),
        Int(osz.unsafe_ptr().unsafe_load(0)),
        Int(osz.unsafe_ptr().unsafe_load(1)),
    )


def upload_scale(
    ctx: DeviceContext, value: Float32
) raises -> DeviceBuffer[DType.float32]:
    """One host-computed scale into a 1-float device buffer (DEVIATION
    95: the histogram kernels read the scale from device memory), for
    the checks and probes that derive their scale on the host. The
    settling drain inside makes the staging safe to drop. THE CALLER
    KEEPS THE RETURNED BUFFER ALIVE past its last enqueued kernel
    (`_ = keep^` at the end of the function): dropping the only handle
    before the launches would free the memory under them. A drain per
    call is check-tier cost; the training path never comes through
    here."""
    var d = ctx.enqueue_create_buffer[DType.float32](1)
    var h = ctx.enqueue_create_host_buffer[DType.float32](1)
    h.unsafe_ptr().unsafe_store(0, value)
    ctx.enqueue_copy(dst_buf=d, src_ptr=h.unsafe_ptr())
    ctx.synchronize()
    _ = h^  # past the drain (step-33 race class)
    return d^


# ---- lane cpu3-gbdt-a: per-leaf bookkeeping on the device -----------------
# The leaf-id lists, the uniform probe's split descriptors, the pairwise
# rollback merge and the leaf-size folds used to be host loops over the live
# leaves followed by an upload (or preceded by a readback). They are integer
# work, so moving them changes no bit on any vendor or in the host column.

#: Threads per block of the leaf-size fold. Its shared page is
#: `LEAF_REDUCE_BLOCK` words (1 KiB), far under every vendor's limit.
comptime LEAF_REDUCE_BLOCK = 256
comptime LEAF_REDUCE_SUM = Int32(0)
comptime LEAF_REDUCE_MAX = Int32(1)
#: Threads per block of the per-leaf fill kernels below.
comptime LEAF_FILL_BLOCK = 256


def leaf_iota_kernel(
    ids: MutPointer[UInt32, MutAnyOrigin],
    n_in: Int32,
    base_in: Int32,
):
    """`ids[i] = base + i` for `i < n`: a level's dense left ids (`base = 0`)
    or their `rightIds` (`base = leavesCount`)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        ids.unsafe_store(i, UInt32(Int(base_in) + i))


def uniform_probe_split_kernel(
    out_bin: MutPointer[UInt32, MutAnyOrigin],
    n_features_in: Int32,
    n_live_in: Int32,
    sp_feats: MutPointer[UInt8, MutAnyOrigin],
    sp_bins: MutPointer[UInt32, MutAnyOrigin],
):
    """`run_tree`'s step 4 on the device: the level's one winning binary
    feature (`out_bin[0]`, an out-of-range winner taken as feature 0 as the
    host did) packed into every live leaf's split descriptor."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_live_in):
        return
    var best = Int(out_bin.unsafe_load(0))
    if best > Int(n_features_in):
        best = 0
    var feats = sp_feats.unsafe_bitcast[CFeature]()
    feats[unsafe_offset=i] = CFeature(
        offset=UInt32(0),
        mask=UInt32(1),
        shift=UInt32(31 - best),
        first_fold_index=UInt32(0),
        folds=UInt32(1),
        one_hot_feature=False,
    )
    sp_bins.unsafe_store(i, UInt32(0))


def merge_leaf_sizes_kernel(
    sizes: MutPointer[UInt32, MutAnyOrigin],
    half_in: Int32,
):
    """One discarded level of the post-tree rollback: `sizes[i] +=
    sizes[half + i]` for `i < half` (the left child kept the parent's slot,
    so the pairwise merge restores the parent level's sizes exactly)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var half = Int(half_in)
    if i < half:
        sizes.unsafe_store(i, sizes.unsafe_load(i) + sizes.unsafe_load(half + i))


def leaf_size_reduce_kernel(
    sizes: MutPointer[UInt32, MutAnyOrigin],
    n_in: Int32,
    op: Int32,
    dst: MutPointer[UInt32, MutAnyOrigin],
    out_slot: Int32,
):
    """`sizes[0..n)` folded to ONE word at `dst[out_slot]`: the sum
    (`LEAF_REDUCE_SUM`, the root-coverage invariant) or the max
    (`LEAF_REDUCE_MAX`, the next level's launch bound). One thread per
    leaf over `ceil(n / LEAF_REDUCE_BLOCK)` blocks; each block folds its
    tile in shared memory and thread 0 merges it into the (pre-zeroed)
    word with an integer atomic. Integer add and max are order-free, so
    every vendor and every block schedule give the same word."""
    comptime assert LEAF_REDUCE_BLOCK * 4 <= 16384, "leaf fold shared page"
    var sh = stack_allocation[
        LEAF_REDUCE_BLOCK,
        Scalar[DType.uint32],
        address_space=AddressSpace.SHARED,
    ]()
    var tid = Int(thread_idx.x)
    var i = Int(block_idx.x) * LEAF_REDUCE_BLOCK + tid
    var want_max = op == LEAF_REDUCE_MAX
    var acc = UInt32(0)
    if i < Int(n_in):
        acc = sizes.unsafe_load(i)
    sh[unsafe_offset=tid] = acc
    barrier()
    var active = LEAF_REDUCE_BLOCK // 2
    while active > 0:
        if tid < active:
            var x = sh[unsafe_offset=tid]
            var y = sh[unsafe_offset=tid + active]
            if want_max:
                if y > x:
                    sh[unsafe_offset=tid] = y
            else:
                sh[unsafe_offset=tid] = x + y
        barrier()
        active = active // 2
    if tid == 0:
        var v = sh[unsafe_offset=0]
        if want_max:
            _ = Atomic.max(dst.unsafe_offset(Int(out_slot)), v)
        else:
            _ = Atomic.fetch_add(dst.unsafe_offset(Int(out_slot)), v)


def enqueue_leaf_iota(
    ctx: DeviceContext,
    mut ids: DeviceBuffer[DType.uint32],
    n: Int,
    base: Int,
) raises:
    """`ids[0..n) = base, base + 1, ...` on the device."""
    if n < 1:
        return
    ctx.enqueue_function[leaf_iota_kernel](
        ids.unsafe_ptr(), Int32(n), Int32(base),
        grid_dim=((n + LEAF_FILL_BLOCK - 1) // LEAF_FILL_BLOCK, 1, 1),
        block_dim=(LEAF_FILL_BLOCK, 1, 1),
    )


def enqueue_leaf_size_reduce(
    ctx: DeviceContext,
    mut sizes: DeviceBuffer[DType.uint32],
    n: Int,
    op: Int32,
    mut dst: DeviceBuffer[DType.uint32],
    out_slot: Int = 0,
) raises:
    """One-word fold of the first `n` leaf sizes; see the kernel. `dst` is
    zeroed first (the blocks merge into it atomically)."""
    enqueue_fill(ctx, dst, UInt32(0))
    var blocks = (n + LEAF_REDUCE_BLOCK - 1) // LEAF_REDUCE_BLOCK
    if blocks < 1:
        return
    ctx.enqueue_function[leaf_size_reduce_kernel](
        sizes.unsafe_ptr(), Int32(n), op, dst.unsafe_ptr(), Int32(out_slot),
        grid_dim=(blocks, 1, 1),
        block_dim=(LEAF_REDUCE_BLOCK, 1, 1),
    )


def run_tree(
    ctx: DeviceContext,
    n_rows: Int,
    n_features: Int,
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut row_index: DeviceBuffer[DType.uint32],
    weight_magnitude: Float32,
    gradient_magnitude: Float32,
    hist_replicas: Int = 0,  # 0 means ask the matrix
) raises -> List[Int]:
    """`FitImpl`'s loop: grow a whole oblivious tree, level by level.

    Reference: `structure_searcher_template.h:50-66` driving
    `greedy_search_helper.cpp`'s two steps. Under `SymmetricTree` one
    iteration is one LEVEL and every leaf of the level takes the SAME split
    (`greedy_search_helper.cpp:422-425`, `numScoreBlocks = 1`).

    Returns the leaf sizes at the final level, which is what a caller checks:
    they must sum to `n_rows` at every depth, since a split moves rows
    between leaves and creates none.

    **What this adds over `run_one_level` is the pair bookkeeping**: copy the
    parent into the sibling slot, build only the smaller child, derive the
    larger by subtraction. Those three kernels are individually verified and
    have never run in sequence, which is the point of this function.

    Buffers are allocated ONCE here and reused across levels, unlike
    `run_one_level`, which allocates per call and pays about 0.6 ms for it.
    The level loop below now allocates NOTHING. That sentence was already
    written when four buffers -- their `BinFeatures` and `FeatureWeights`
    plus the host staging for both -- were still being created and refilled
    inside it; `CreateInitialSubsets` builds those two once
    (`split_properties_helper.cpp:1063`, `:1075-1076`) and
    `structure_searcher_template.h:49` runs it once before the loop at
    `:55-65`, so they are hoisted to match.
    """
    var stat_count = 2
    var max_leaves = 1 << max_depth

    var wide = (n_rows + 255) // 256
    if wide > 256:
        wide = 256
    if wide < 1:
        wide = 1

    # --- persistent state, allocated once --------------------------------
    # These are the SETUP allocations and they stay as they are. CatBoost
    # allocates the same things at the same point: `CreateInitialSubsets`
    # (`split_properties_helper.cpp:1035-1080`) resets the partitions, the
    # partition stats, the histograms, the bin features and the feature
    # weights before a single level runs. What made theirs cheap was that
    # every `TCudaBuffer::Create` lands in `TStackLikeMemoryPool`
    # (`memory_provider_trait.h:14`), a slab carved into 256-byte-aligned
    # stack slices, so no allocation in a tree reaches the driver.
    #
    # We do not implementation that pool. Mojo's `DeviceContext` already is one: it
    # owns a "device memory pool" that a stream view shares
    # (`DeviceContext.select_stream`), it holds "cached memory buffers" until
    # the context is destroyed (`DeviceContext.__deinit__`), every allocation
    # goes through a memory manager (`MODULAR_DEBUG_DEVICE_ALLOCATOR`
    # poisons "every memory-manager allocation"), and that manager has a
    # defragmenting implementation by default on NVIDIA
    # (`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM`), which is their
    # `MemoryDefragmentation` under another name. See `gpu_lib/gpu_base.mojo`
    # and `archive/reference/VENDOR_LIBS.md`.
    #
    # So the work worth doing was not a second allocator underneath theirs.
    # It was getting the allocations OUT of the level loop, which is where
    # theirs are not.
    var p_off = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    var p_sz = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    var hp_off = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    var hp_sz = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    var h_off = ctx.enqueue_create_host_buffer[DType.uint32](max_leaves)
    var h_sz = ctx.enqueue_create_host_buffer[DType.uint32](max_leaves)
    for i in range(max_leaves):
        h_off.unsafe_ptr().unsafe_store(i, UInt32(0))
        h_sz.unsafe_ptr().unsafe_store(i, UInt32(0))
    h_sz.unsafe_ptr().unsafe_store(0, UInt32(n_rows))
    ctx.enqueue_copy(dst_buf=p_off, src_ptr=h_off.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=p_sz, src_ptr=h_sz.unsafe_ptr())

    var hist_cells = max_leaves * stat_count * n_features
    var hist = ctx.enqueue_create_buffer[DType.float32](hist_cells)
    # their `FillBuffer(subsets.Histograms, 0.0f)` in `CreateInitialSubsets`
    # (`split_properties_helper.cpp:1061`). `zero_histograms_kernel` clears
    # only the leaves a level rebuilds, and the histogram kernels skip a cell
    # whose accumulator is zero, so an unfilled allocation is never fully
    # overwritten.
    enqueue_fill(ctx, hist, Float32(0.0))

    # FIXED-POINT ACCUMULATOR for replicated blocks under
    # `NUMERIC_IDENTICAL`: partial histograms from blocks sharing a partition
    # sum as Int32 through an integer atomic and are converted back
    # afterwards. Integer addition is associative, so the histogram does not
    # depend on which block lands first. `NUMERIC_FAST` leaves this buffer at
    # zero and takes CatBoost's float `atomicAdd`.
    #
    # DEVIATION 1892: when the flush is NOT fixed point, this driver's
    # kernels never write the accumulator and `fixed_to_float_kernel`
    # would read `hist_cells` of guaranteed zeros per level (the same
    # dead work the fused bridge's docstring priced at ~7 ms/tree of pure
    # reading, no CatBoost counterpart). So the float arm allocates ONE
    # cell -- the kernels still take the pointer but their accumulator
    # branch is comptime-dead -- and skips the memset and the conversion
    # launch. `run_tree` launches only the BINARY family, which has no
    # `hist2` shared-memory arm, so the flush row alone decides; the
    # block drivers below add the `HIST_SMEM_SHARED2_I32` term
    # (`acc_i32_is_live`). The fixed-point arm is byte-for-byte unchanged.
    comptime _ACC_LIVE = deterministic_flush_for[
        TARGET_COLUMN, PIN_DETERMINISM
    ]()
    var acc_cells = hist_cells
    comptime if not _ACC_LIVE:
        acc_cells = 1
    var acc_i32 = ctx.enqueue_create_buffer[DType.int32](acc_cells)
    comptime if _ACC_LIVE:
        enqueue_fill(ctx, acc_i32, Int32(0))

    # The scale bounds every partial sum. A cell can hold at most the sum of
    # magnitudes of the plane it accumulates, and one scale serves both
    # planes, so the bound is the LARGER of the two. A leaf's rows are a
    # subset of all rows, so a scale derived from that cannot overflow at any
    # depth. `choose_scale` owns the derivation; see checks/fixed_point.mojo.
    #
    # THIS WAS INLINED AND IT DRIFTED. The copy that stood here fell back to
    # `mag = 1.0` when both magnitudes were zero, which is a SCALE of
    # 268,435,455 -- the largest scale the type admits, i.e. the one that
    # overflows soonest -- where `choose_scale` returns a scale of 1.0 for
    # the same input. Inlining a safety derivation is how the safe branch and
    # the unsafe branch swapped places.
    var mag = Float64(weight_magnitude)
    if mag < 0.0:
        mag = -mag
    var gmag = Float64(gradient_magnitude)
    if gmag < 0.0:
        gmag = -gmag
    if gmag > mag:
        mag = gmag
    # the kernels read the scale from device memory now (DEVIATION 95);
    # this checked path keeps the host derivation and uploads the value
    var scale_val = Float32(choose_scale(mag, n_rows))
    var scale_dev_local = ctx.enqueue_create_buffer[DType.float32](1)
    var h_scale_local = ctx.enqueue_create_host_buffer[DType.float32](1)
    h_scale_local.unsafe_ptr().unsafe_store(0, scale_val)
    ctx.enqueue_copy(dst_buf=scale_dev_local, src_ptr=h_scale_local.unsafe_ptr())
    var fixed_scale = scale_dev_local.unsafe_ptr()

    # REPLICATION: how many blocks share one partition. CatBoost sizes this
    # to fill the SMs (`hist_binary.cu:90-95`). A PARAMETER of this function,
    # defaulting to 1, because a configuration that cannot be varied inside
    # one process cannot be measured on this machine.
    #
    # **1 and 32 are INDISTINGUISHABLE at this shape.** Interleaved, five
    # repeats, depth 6 over 500,000 rows: median 25.755 ms at 1 replica
    # against 24.936 at 32, ranges overlapping.
    #
    # A 1.16x gap measured ACROSS RUNS said 32 was slower. It was noise:
    # this box has produced 59.7 and 44.8 ms for identical work an hour
    # apart. `checks/interleaved.mojo` exists for that reason and
    # overturned the claim the first time it ran.
    #
    # THAT SHAPE HAS NOW BEEN MEASURED and replication pays enormously
    # there: the one-byte kernel at 4 features by 256 folds, 1,024 cells, is
    # **8.56x faster with 16 blocks than with 1, ranges disjoint**. So the
    # factor is not a constant, it is a function of the OUTPUT size, and
    # Passing 0 here asks THEIR formula; a positive value overrides it so the
    # two can still be interleaved.
    # THEIR formula, `hist_binary.cu:95`, not a heuristic of ours.
    # `replicas_for` used to decide this from the histogram width alone and
    # is deleted; see `replication_for` for what it got wrong. Passing a
    # positive `hist_replicas` still overrides, so the arms stay interleavable.
    # THEIR formula (`hist_binary.cu:95`), and it is computed PER LAUNCH
    # because `numBlocks.y` is the leaf count and that changes every level.
    # `replicas_for` is deleted; it keyed on histogram width alone.
    var sm_count = device_multiprocessor_count(ctx)

    var part_stats = ctx.enqueue_create_buffer[DType.float32](
        max_leaves * stat_count
    )
    # SIZED BY THE MACHINE CHUNK COUNT, NOT THE DATA. The kernels index
    # `(leaf * n_stats + stat) * max_chunks + chunk` with `max_chunks =
    # partition_stats_chunks(sm_count, n_stats)` -- their machine-sized
    # grid -- and this buffer was still sized by `ceil(n_rows /
    # STATS_BLOCK)` from the data-sized era. Whenever the data count was
    # SMALLER (every fit under ~5k rows on this box), the deep-level
    # writes ran past the end: leaf 15, stat 1, chunk 9 lands at slot 319
    # of a 256-float buffer at depth 6 on 4096 rows. The scribble was
    # SELF-CONSISTENT (phase 2 reads the same out-of-bounds slots), so
    # the 4096-row oracle fixtures passed over it for days; it surfaced
    # as NaN leaf values only when the allocator placed something
    # volatile after the buffer (caught by the train-api check,
    # 2026-08-21). The larger of the two counts is always safe.
    var stat_chunks = (n_rows + STATS_BLOCK - 1) // STATS_BLOCK
    var machine_chunks = partition_stats_chunks(sm_count, stat_count)
    if machine_chunks > stat_chunks:
        stat_chunks = machine_chunks
    var stat_partials = ctx.enqueue_create_buffer[DType.float32](
        max_leaves * stat_count * stat_chunks
    )
    var flags = ctx.enqueue_create_buffer[DType.uint8](n_rows)
    var seq = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var gmap = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var sflags = ctx.enqueue_create_buffer[DType.uint8](n_rows)
    var new_index = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var new_stats = ctx.enqueue_create_buffer[DType.float32](
        stat_count * n_rows
    )

    var max_chunks = (n_rows + PARTITION_BLOCK - 1) // PARTITION_BLOCK
    var chunk_zeros = ctx.enqueue_create_buffer[DType.uint32](
        max_leaves * max_chunks
    )
    var chunk_offsets = ctx.enqueue_create_buffer[DType.uint32](
        max_leaves * max_chunks
    )
    var leaf_zeros = ctx.enqueue_create_buffer[DType.uint32](max_leaves)

    var ids_a = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    var ids_b = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    var ids_c = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    # lane cpu3-gbdt-a: the one-word leaf-size fold's device slot
    var hp_scalar = ctx.enqueue_create_buffer[DType.uint32](1)

    # feature descriptors, constant for the fit
    var folds = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var fold_off = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var grp_off = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var grp_sz = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var q = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    for f in range(n_features):
        q.unsafe_ptr().unsafe_store(f, UInt32(1))
    ctx.enqueue_copy(dst_buf=folds, src_ptr=q.unsafe_ptr())
    var q2 = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    for f in range(n_features):
        q2.unsafe_ptr().unsafe_store(f, UInt32(f))
    ctx.enqueue_copy(dst_buf=fold_off, src_ptr=q2.unsafe_ptr())
    var q3 = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    for f in range(n_features):
        q3.unsafe_ptr().unsafe_store(f, UInt32(0))
    ctx.enqueue_copy(dst_buf=grp_off, src_ptr=q3.unsafe_ptr())
    var q4 = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    for f in range(n_features):
        q4.unsafe_ptr().unsafe_store(f, UInt32(n_features))
    ctx.enqueue_copy(dst_buf=grp_sz, src_ptr=q4.unsafe_ptr())

    # `TBinarizedFeature::OneHotFeature`, tested by the scan before it
    # prefix-sums (`histogram_utils.cu:395`). This path is uniform binary,
    # so none of them is one-hot.
    var one_hot = ctx.enqueue_create_buffer[DType.uint8](n_features)
    var q5 = ctx.enqueue_create_host_buffer[DType.uint8](n_features)
    for f in range(n_features):
        q5.unsafe_ptr().unsafe_store(f, UInt8(0))
    ctx.enqueue_copy(dst_buf=one_hot, src_ptr=q5.unsafe_ptr())

    var skip = ctx.enqueue_create_buffer[DType.uint8](n_features)
    var hsk = ctx.enqueue_create_host_buffer[DType.uint8](n_features)
    for f in range(n_features):
        hsk.unsafe_ptr().unsafe_store(f, UInt8(0))
    ctx.enqueue_copy(dst_buf=skip, src_ptr=hsk.unsafe_ptr())

    # THEIR `BinFeatures` AND `FeatureWeights`, WHICH ARE PER-TREE, NOT
    # PER-LEVEL. `CreateInitialSubsets` sets both once
    # (`split_properties_helper.cpp:1063` takes `BinFeatures` as a const view
    # of the by-blocks helper's buffer, `:1075-1076` creates and writes
    # `FeatureWeights`), and `structure_searcher_template.h:49` calls it once
    # before the level loop at `:55-65`. `ComputeOptimalSplits` then only
    # READS `subsets->BinFeatures` and `subsets->FeatureWeights`, as the two
    # arguments at `greedy_search_helper.cpp:455-456`; it allocates nothing
    # shaped like them. The one thing it does touch them with is
    # `UpdateFeatureWeightsForBestSplits` at `:447`, which returns at
    # `update_feature_weights.cpp:20-22` the moment `GetCtrsCount() == 0`.
    # With no CTRs that call is a no-op and the weights are a per-tree
    # constant, which is why hoisting them changes no value.
    #
    # These four used to be created INSIDE the depth loop and refilled with
    # the same constants at every level: `bff[f] = f` and `ffw[f] = 1.0` do
    # not depend on `depth`. That cost four allocations and two host-to-device
    # copies per level for a value that never changed.
    #
    # `bff` is their `TCBinFeature.FeatureId` column (`compute_scores.cu:136`).
    # `ffw` is all 1.0 because `UpdateFeatureWeights` fills 1.0 and returns
    # early with no CTRs (`update_feature_weights.cpp:14-22`) -- their value,
    # not a stub.
    #
    # LIFETIME. `bff` and `ffw` are read by the score kernel at every level
    # and are never written again after the two copies below, so no level can
    # observe a stale or half-written value. `hbf` and `hfw` are the host
    # staging for those copies; they stay in scope for the whole function so
    # that the asynchronous `enqueue_copy` cannot outlive its source.
    # The `ctx.synchronize()` further down settles both before the loop.
    var bff = ctx.enqueue_create_buffer[DType.uint32](n_features)
    var hbf = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
    var ffw = ctx.enqueue_create_buffer[DType.float32](n_features)
    var hfw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
    for f in range(n_features):
        hbf.unsafe_ptr().unsafe_store(f, UInt32(f))
    for f in range(n_features):
        hfw.unsafe_ptr().unsafe_store(f, Float32(1.0))
    ctx.enqueue_copy(dst_buf=bff, src_ptr=hbf.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=ffw, src_ptr=hfw.unsafe_ptr())

    var out_score = ctx.enqueue_create_buffer[DType.float32](1)
    var out_bin = ctx.enqueue_create_buffer[DType.uint32](1)
    var hos = ctx.enqueue_create_host_buffer[DType.float32](1)

    # Their `MakeSplit` packs every ui32 it has to send into ONE buffer and
    # copies once (`split_properties_helper.cpp:886-905`):
    #
    #     const TSlice binsSlice      = TSlice(0, splitBins.size());
    #     const TSlice leftIdsSlice   = TSlice(binsSlice.Right, ...);
    #     const TSlice rightIdsSlice  = TSlice(leftIdsSlice.Right, ...);
    #     auto allUi32Data = TMirrorBuffer<ui32>::Create(...);
    #     allUi32DataCpu.Write(tmp);
    #     allUi32Data.Copy(allUi32DataCpu);
    #
    # Ours holds the four ui32 fields of the split descriptor the same way.
    # It used to be four separate buffers and four separate copies followed
    # by a drain. The one-hot flag stays its own buffer because it is UInt8,
    # which is also why theirs keeps `splitFeaturesGpu` separate from
    # `allUi32Data`.
    var built_f = make_split_features_buffers(ctx, max_leaves)
    var sp_feats = built_f[0]
    var sp5 = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
    ctx.synchronize()
    _ = hfw^  # past the drain (step-33 race class)
    _ = hbf^  # past the drain (step-33 race class)
    # These seven used to sit BEFORE this drain (above `bff`), so `hbf` / `hfw`
    # could be handed their pinned blocks while their uploads were queued.
    _ = q5^  # past the drain (step-33 race class)
    _ = q4^  # past the drain (step-33 race class)
    _ = q3^  # past the drain (step-33 race class)
    _ = q2^  # past the drain (step-33 race class)
    _ = q^  # past the drain (step-33 race class)
    _ = hsk^  # past the drain (step-33 race class)
    _ = h_off^  # past the drain (step-33 race class)

    # Leaf values land here; the caller reads them through `tree_leaf_value`.
    var h_leaf_values = ctx.enqueue_create_host_buffer[DType.float32](
        max_leaves
    )

    var n_live = 1  # leaves at the current level

    # THE LARGEST LIVE LEAF, tracked on the host so the grids that are sized
    # per leaf are sized for the level rather than for the dataset.
    #
    # Passing `n_rows` here sizes every per-leaf grid for the biggest leaf
    # that could ever exist, so at depth d there are 2^d leaves each with a
    # full dataset's worth of chunks and nearly all of them empty. The empty
    # work grows as 2^d while the real work stays flat, which showed up as
    # marginal cost per level RISING through depth 5 (+4.9, +9.9, +15.8,
    # +19.5 ms) when a constant per-level row count says it should be flat.
    var max_live_rows = n_rows

    for depth in range(max_depth):
        # ---- 1. histograms for this level's leaves ----------------------
        # Depth 0 has one leaf and no sibling, so it is a plain build. Below
        # that every leaf of the previous level became a pair, and only the
        # SMALLER of each pair is accumulated.
        enqueue_leaf_iota(ctx, ids_a, n_live, 0)
        comptime if IDENTICAL_DRAIN_SCHEDULE:
            ctx.synchronize()

        # `numBlocks.x = CeilDivide(binFeatureCount, blockSize)` with
        # blockSize 256 (`histogram_utils.cu:236-238`). Grid x of 1 cleared
        # only the first 256 bin-features; everything above kept the previous
        # level's values, because `fixed_to_float_kernel` does not write a
        # cell whose accumulator is zero.
        ctx.enqueue_function[zero_histograms_kernel](
            ids_a.unsafe_ptr(),
            Int32(n_features),
            hist.unsafe_ptr(),
            grid_dim=((n_features + 255) // 256, n_live, stat_count),
            block_dim=(256, 1, 1),
        )
        # DIRECT LOADS AT DEPTH 0, GATHER BELOW IT. The compressed index is
        # never permuted, so position names row only while the index is the
        # identity. Direct loads below depth 0 read unrelated rows' bins,
        # which looks like healthy plumbing and splits nothing.
        #
        # DEVIATION 1947 (2026-09-01): this checked path launches only the
        # BINARY family, and the refusal that stood here for 64-lane FAST
        # columns is GONE -- the accumulator's 32 is a LOGICAL partition of
        # thread indices, not a wave width. See
        # `greedy_sub_byte_excluded_for`, now False in every cell.
        if depth == 0:
            ctx.enqueue_function[binary_hist_kernel](
                folds.unsafe_ptr(), fold_off.unsafe_ptr(),
                grp_off.unsafe_ptr(), grp_sz.unsafe_ptr(),
                Int32(n_features), cindex.unsafe_ptr(), Int32(n_rows),
                Int32(0),
                stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids_a.unsafe_ptr(),
                hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(
                    hist_replicas if hist_replicas > 0 else replication_for(
                        1, n_live, stat_count, sm_count
                    ),
                    n_live,
                    stat_count,
                ),
                block_dim=(BLOCK_SIZE, 1, 1),
            )
        else:
            # `binary_hist_gather_kernel` gained the `ridx_stats`
            # parameter with DEVIATION 1902 and this call site was never
            # updated, so it could not resolve the overload and the file
            # stopped compiling for any importer that instantiates this
            # branch. `checks/level_bench.mojo` is one, and it has been
            # unbuildable since. The bindings do not reach this branch,
            # which is why the wheel builds and this does not. `False` is
            # the parameter's own default and there is no `ridx_stats` in
            # scope here, so it restores exactly the pre-1902 behaviour of
            # this path. The gather arm that DOES take a value spells it
            # `binary_hist_gather_kernel[ridx_stats]` at line 2248.
            ctx.enqueue_function[binary_hist_gather_kernel[False]](
                folds.unsafe_ptr(), fold_off.unsafe_ptr(),
                grp_off.unsafe_ptr(), grp_sz.unsafe_ptr(),
                Int32(n_features), cindex.unsafe_ptr(), Int32(n_rows),
                Int32(0),
                row_index.unsafe_ptr(),
                stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids_a.unsafe_ptr(),
                hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(
                    hist_replicas if hist_replicas > 0 else replication_for(
                        1, n_live, stat_count, sm_count, gather=True
                    ),
                    n_live,
                    stat_count,
                ),
                block_dim=(BLOCK_SIZE, 1, 1),
            )

        # Convert the replicated partials back to floats before the scan.
        # DEVIATION 1892: only when the fixed-point flush filled them --
        # the float arm's accumulator is one never-written cell, and this
        # launch would have read `hist_cells` zeros and stored nothing.
        comptime if _ACC_LIVE:
            ctx.enqueue_function[fixed_to_float_kernel](
                acc_i32.unsafe_ptr(),
                hist.unsafe_ptr(),
                Int32(hist_cells),
                fixed_scale,
                grid_dim=(hist_cells + 255) // 256,
                block_dim=256,
            )
        # `numBlocks.x = CeilDivide(fCount * 32, blockSize)`
        # (`histogram_utils.cu:442`), theirs at one WARP per feature. Ours is
        # one THREAD per feature, so the same rule is
        # `ceil(fCount / blockSize)`. The kernel guards with
        # `feature_id >= feature_count` and has no grid-stride loop, so grid
        # x of 1 left every feature from 256 up holding raw per-bin counts.
        ctx.enqueue_function[scan_histograms_kernel](
            ids_a.unsafe_ptr(),
            fold_off.unsafe_ptr(),
            folds.unsafe_ptr(),
            one_hot.unsafe_ptr(),
            Int32(n_features),
            Int32(n_features),
            hist.unsafe_ptr(),
            grid_dim=((n_features + 255) // 256, n_live, stat_count),
            block_dim=(256, 1, 1),
        )

        # ---- 2. per-leaf totals, ON DEVICE ------------------------------
        # `ComputePartitionStats`. The score kernel derives each leaf's right
        # side as `total - left`, so a leaf with no total scores degenerately
        # and the level re-picks the same feature. Hardcoding leaf 0's total
        # made depth 0 look correct and produced 64 leaves of which only 2
        # were non-empty at depth 6.
        compute_partition_stats(
            ctx, n_live, max_live_rows, stat_count, n_rows,
            ids_a, p_off, p_sz, stats, stat_partials, part_stats,
            sm_count=sm_count,
        )
        comptime if IDENTICAL_DRAIN_SCHEDULE:
            ctx.synchronize()

        # ---- 3. one split for the whole level ---------------------------
        # `bff` and `ffw` are their `subsets->BinFeatures` and
        # `subsets->FeatureWeights`, built once above this loop because that
        # is where `CreateInitialSubsets` builds them
        # (`split_properties_helper.cpp:1063`, `:1075-1076`).
        # `ComputeOptimalSplits` reads them and allocates neither
        # (`greedy_search_helper.cpp:455-456`). NOTHING in this loop is
        # allocated any more; every buffer the level touches was created
        # before it.
        ctx.enqueue_function[
            compute_optimal_splits_kernel[SCORE_FUNCTION_COSINE]
        ](
            skip.unsafe_ptr(),
            Int32(n_features),
            bff.unsafe_ptr(), ffw.unsafe_ptr(),
            hist.unsafe_ptr(),
            part_stats.unsafe_ptr(),
            Int32(stat_count),
            ids_a.unsafe_ptr(),
            Int32(n_live),
            Int32(0),  # multiclassOptimization
            Float32(1.0),
            # `scoreStdDev` / `seed`: this is the uniform-binary probe
            # path, which never asks for the `random_strength` noise.
            Float32(0.0),
            UInt64(0),
            out_score.unsafe_ptr(),
            out_bin.unsafe_ptr(),
            grid_dim=(1, 1, 1),
            block_dim=(SCORE_BLOCK_SIZE, 1, 1),
        )
        comptime if IDENTICAL_DRAIN_SCHEDULE:
            ctx.synchronize()

        # ---- 4. apply it to every leaf ----------------------------------
        # lane cpu3-gbdt-a: on the device, straight from `out_bin` -- no
        # winner readback, no host descriptor loop, no upload.
        ctx.enqueue_function[uniform_probe_split_kernel](
            out_bin.unsafe_ptr(), Int32(n_features), Int32(n_live),
            sp_feats.unsafe_ptr(), sp5.unsafe_ptr(),
            grid_dim=((n_live + LEAF_FILL_BLOCK - 1) // LEAF_FILL_BLOCK, 1, 1),
            block_dim=(LEAF_FILL_BLOCK, 1, 1),
        )

        ctx.enqueue_function[split_and_make_sequence_kernel](
            cindex.unsafe_ptr(),
            row_index.unsafe_ptr(),
            p_off.unsafe_ptr(),
            p_sz.unsafe_ptr(),
            ids_a.unsafe_ptr(),
            sp_feats.unsafe_ptr().unsafe_bitcast[CFeature](),
            sp5.unsafe_ptr(),
            flags.unsafe_ptr(),
            seq.unsafe_ptr(),
            grid_dim=(wide, n_live, 1),
            block_dim=(SPLIT_BLOCK_SIZE, 1, 1),
        )

        launch_stable_partition_routed[HIST_BUILD_MODE == NUMERIC_IDENTICAL](
            ctx, n_live, max_live_rows, ids_a, p_off, p_sz, flags,
            chunk_zeros, chunk_offsets, leaf_zeros, gmap, sflags,
        )

        # their `TSplitPointsKernel::Run` (`split_points.cpp:64-136`): one
        # branch on the largest splitting leaf, then either the shared-memory
        # fast path in ONE launch or `CopyInLeaves` then `GatherInLeaves` per
        # chunk of eight stat columns plus one more pair for the index. Every
        # launch is restricted to the leaf ranges, so rows outside a splitting
        # leaf are neither read nor written.
        _ = launch_reorder_in_leaves(
            ctx, n_live, wide, max_live_rows, stat_count, n_rows,
            ids_a, p_off, p_sz, stats, new_stats, row_index, new_index, gmap,
            sm_count=sm_count,
        )

        # ---- 5. one leaf becomes two ------------------------------------
        # THEIR NUMBERING (`split_properties_helper.cpp:860-861`):
        #
        #     const ui32 leftId = leavesToSplit[i];
        #     const ui32 rightId = static_cast<const ui32>(leavesCount + i);
        #
        # The left child KEEPS the parent's slot and the right child is
        # appended past the end of the level. That is why their partition
        # array never round trips: `UpdatePartitionsAfterSplitImpl` reads
        # `parts[leftLeaf]`, which still holds the parent, and writes both
        # children out of it (`split_points.cu:346-380`).
        #
        # This used to number the children 2i and 2i+1, which needs the
        # parent spread outward before the border search runs, and that
        # spread was a device-to-host read of BOTH partition planes, a host
        # loop, and a host-to-device write back, once per level.
        # `run_tree_layout` deleted it by taking their numbering; this takes
        # their numbering for the same reason. Nothing in this loop wants
        # children adjacent: every per-leaf kernel here is handed an id list
        # plus `p_off` / `p_sz` and never assumes an order over them.
        enqueue_leaf_iota(ctx, ids_b, n_live, 0)
        enqueue_leaf_iota(ctx, ids_c, n_live, n_live)

        # `hp_off` / `hp_size` are their `partsCpu`, and ours are ORDINARY
        # DEVICE BUFFERS that no host read reaches. That is a deviation and
        # not a choice, so read the DEVIATION BLOCK in
        # `gbdt/gpu_util/gpu_data/partitions.mojo` before assuming the
        # allocation could simply be moved. The kernel writes them where
        # theirs writes `partsCpu` (`split_points.cu:372`, `:379`).
        ctx.enqueue_function[update_partitions_after_split_kernel](
            ids_b.unsafe_ptr(),
            ids_c.unsafe_ptr(),
            Int32(n_live),
            sflags.unsafe_ptr(),
            p_off.unsafe_ptr(),
            p_sz.unsafe_ptr(),
            hp_off.unsafe_ptr(),
            hp_sz.unsafe_ptr(),
            grid_dim=(wide, n_live, 1),
            block_dim=(512, 1, 1),
        )

        n_live = n_live * 2

        # ONE partition read per level, which is their count.
        # `RebuildLeavesSizes` is `currentParts.Read(partsCpu)` over the
        # whole leaf range (`split_properties_helper.cpp:800-813`) and runs
        # once per `MakeSplit`, at `:950`. O(leaves) on the host, never
        # O(rows). See archive/reference/HOST_AND_DEVICE.md.
        #
        # ORDERING, and it is the part that a wrong answer would not
        # announce. The two id uploads, the kernel, and this copy are all
        # enqueued on one queue in that order, so the kernel cannot read an
        # id that has not landed and the copy cannot read a `p_sz` the kernel
        # has not written. The drain below is only what makes the copy
        # READABLE on the host. It is the sole drain this path needs; the
        # three that used to sit above it ordered nothing the queue did not
        # already order, and CatBoost has one.
        # lane cpu3-gbdt-a: the largest leaf is folded on the device and
        # only that ONE word comes home (the next level's launch bound).
        enqueue_leaf_size_reduce(
            ctx, p_sz, n_live, LEAF_REDUCE_MAX, hp_scalar, 0
        )
        ctx.enqueue_copy(dst_ptr=h_sz.unsafe_ptr(), src_buf=hp_scalar)
        ctx.synchronize()
        max_live_rows = Int(h_sz.unsafe_ptr().unsafe_load(0))
        if max_live_rows < 1:
            max_live_rows = 1

    # ---- leaf values, once the structure is final ----------------------
    # `compute_partition_stats` over the FINAL partitions, then the Newton
    # step. The stats kernel is reused rather than a second reduction
    # written: the layout it produces is exactly what the estimator reads.
    enqueue_leaf_iota(ctx, ids_a, n_live, 0)
    compute_partition_stats(
        ctx, n_live, max_live_rows, stat_count, n_rows,
        ids_a, p_off, p_sz, stats, stat_partials, part_stats,
        sm_count=sm_count,
    )
    var leaf_values = ctx.enqueue_create_buffer[DType.float32](max_leaves)
    ctx.enqueue_function[compute_leaf_values_kernel](
        part_stats.unsafe_ptr(),
        Int32(stat_count),
        Int32(n_live),
        Float32(1.0),
                leaf_values.unsafe_ptr(),
        grid_dim=(n_live + LEAF_BLOCK - 1) // LEAF_BLOCK,
        block_dim=LEAF_BLOCK,
    )
    comptime if IDENTICAL_DRAIN_SCHEDULE:
        ctx.synchronize()

    ctx.enqueue_copy(dst_ptr=h_sz.unsafe_ptr(), src_buf=p_sz)
    ctx.enqueue_copy(dst_ptr=h_leaf_values.unsafe_ptr(), src_buf=leaf_values)
    ctx.synchronize()
    _ = h_leaf_values^  # past the drain (step-33 race class)
    # past the drain too: compute_partition_stats only queues (lane w697b)
    _ = ids_a^
    _ = p_off^
    _ = p_sz^
    _ = stat_partials^
    _ = part_stats^
    _ = leaf_values^
    var out = List[Int]()
    for i in range(n_live):  # small-loop(n_live: final leaves, at most 2^max_depth): leaf sizes returned to the check caller
        out.append(Int(h_sz.unsafe_ptr().unsafe_load(i)))
    # keep the scale staging alive past every enqueued kernel
    _ = scale_dev_local^
    _ = h_scale_local^
    return out^


@fieldwise_init
struct DeviceBlock(Copyable, Movable):
    """One policy's descriptor arrays, uploaded once for the whole fit."""

    var policy: Int
    var n_features: Int
    var first_column: Int
    var total_folds: Int
    var max_folds: Int
    """Widest fold count in this block. The one-byte kernel's bit width must
    cover it and must not exceed it; see the dispatch note."""
    var folds: DeviceBuffer[DType.uint32]
    var fold_off: DeviceBuffer[DType.uint32]
    var grp_off: DeviceBuffer[DType.uint32]
    var grp_sz: DeviceBuffer[DType.uint32]
    var replication_groups: Int


def upload_blocks(
    ctx: DeviceContext, blocks: List[PolicyBlock]
) raises -> List[DeviceBlock]:
    """Upload every policy's descriptor arrays once.

    They are constant for the fit: the layout depends on fold counts, not on
    the tree. Re-uploading per level would be a copy per level for nothing.
    """
    var out = List[DeviceBlock]()
    var staging_holds = List[HostBuffer[DType.uint32]]()
    for b in range(len(blocks)):
        ref blk = blocks[b]
        var n = blk.count()
        var d_folds = ctx.enqueue_create_buffer[DType.uint32](n)
        var d_fo = ctx.enqueue_create_buffer[DType.uint32](n)
        var d_go = ctx.enqueue_create_buffer[DType.uint32](n)
        var d_gs = ctx.enqueue_create_buffer[DType.uint32](n)
        var h1 = ctx.enqueue_create_host_buffer[DType.uint32](n)
        var h2 = ctx.enqueue_create_host_buffer[DType.uint32](n)
        var h3 = ctx.enqueue_create_host_buffer[DType.uint32](n)
        var h4 = ctx.enqueue_create_host_buffer[DType.uint32](n)
        var total = 0
        var widest = 0
        for k in range(n):  # small-loop(n: block feature descriptors, once per layout): host layout metadata staged for upload
            h1.unsafe_ptr().unsafe_store(k, blk.folds[k])
            h2.unsafe_ptr().unsafe_store(k, blk.fold_offset[k])
            h3.unsafe_ptr().unsafe_store(k, blk.group_offset[k])
            h4.unsafe_ptr().unsafe_store(k, blk.group_size[k])
            total += Int(blk.folds[k])
            if Int(blk.folds[k]) > widest:
                widest = Int(blk.folds[k])
        ctx.enqueue_copy(dst_buf=d_folds, src_ptr=h1.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_fo, src_ptr=h2.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_go, src_ptr=h3.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d_gs, src_ptr=h4.unsafe_ptr())
        # per-iteration staging must outlive its queued copies: park each
        # buffer in the holder until the one drain below (step-33 race
        # class -- a plain scope exit here frees while copies from THIS
        # iteration are still queued)
        staging_holds.append(h1^)
        staging_holds.append(h2^)
        staging_holds.append(h3^)
        staging_holds.append(h4^)
        out.append(
            DeviceBlock(
                blk.policy, n, blk.first_column, total, widest,
                d_folds^, d_fo^, d_go^, d_gs^, feature_groups_for(blk.policy, n),
            )
        )
    ctx.synchronize()
    _ = staging_holds^
    return out^


def one_byte_width_index(max_folds: Int) -> Int:
    """CatBoost's `GetHistogramSpecialization` one-byte arm
    (`compute_by_blocks_helper.cpp`): 0, 1, 2, 3 for 5, 6, 7, 8 bits."""
    if max_folds <= 32:
        return 0
    if max_folds <= 64:
        return 1
    if max_folds <= 128:
        return 2
    return 3


@fieldwise_init
struct OneByteWidthPlan(Copyable, Movable):
    """DEVIATION 2581: one one-byte block's 4-feature groups, sorted by bit
    width. Per width `w`, the descriptor arrays hold `feat_count[w]`
    features from `feat_start[w]` (whole groups, a short last group padded
    with zero-fold features that no flush writes), and `folds` carries
    each group's column right after them, at `feat_start[w] +
    feat_count[w] + slot`. Fold offsets and group sizes are the PARENT
    block's, so every cell lands where the parent block's launch put it."""

    var parent_block: Int
    var feat_start: List[Int]
    var feat_count: List[Int]
    var group_max_folds: List[Int]
    var folds: DeviceBuffer[DType.uint32]
    var fold_off: DeviceBuffer[DType.uint32]
    var grp_off: DeviceBuffer[DType.uint32]
    var grp_sz: DeviceBuffer[DType.uint32]


def upload_width_plans(
    ctx: DeviceContext, blocks: List[PolicyBlock]
) raises -> List[OneByteWidthPlan]:
    """One `OneByteWidthPlan` per one-byte block, uploaded once per layout."""
    var out = List[OneByteWidthPlan]()
    for b in range(len(blocks)):
        ref blk = blocks[b]
        if blk.policy != POLICY_ONE_BYTE:
            continue
        var n = blk.count()
        var total = 0
        for k in range(n):  # small-loop(n: block feature fold counts, once per layout): width plan metadata, not data
            total += Int(blk.folds[k])
        var n_groups = (n + 3) // 4
        var gmax = List[Int]()
        var gw = List[Int]()
        var per = [0, 0, 0, 0]
        for g in range(n_groups):  # small-loop(n_groups: four-feature groups, once per layout): width plan metadata from fold counts
            var m = 0
            var end = 4 * g + 4
            if end > n:
                end = n
            for k in range(4 * g, end):  # small-loop(end: features of one group, at most 4): group widest fold count
                if Int(blk.folds[k]) > m:
                    m = Int(blk.folds[k])
            gmax.append(m)
            var w = one_byte_width_index(m)
            gw.append(w)
            per[w] += 1
        var starts = List[Int]()
        var counts = List[Int]()
        var cursor = 0
        for w in range(4):
            starts.append(cursor)
            counts.append(4 * per[w])
            cursor += 5 * per[w]
        var length = cursor
        if length < 1:
            length = 1
        var h1 = ctx.enqueue_create_host_buffer[DType.uint32](length)
        var h2 = ctx.enqueue_create_host_buffer[DType.uint32](length)
        var h3 = ctx.enqueue_create_host_buffer[DType.uint32](length)
        var h4 = ctx.enqueue_create_host_buffer[DType.uint32](length)
        for i in range(length):
            h1.unsafe_ptr().unsafe_store(i, UInt32(0))
            h2.unsafe_ptr().unsafe_store(i, UInt32(0))
            h3.unsafe_ptr().unsafe_store(i, UInt32(0))
            h4.unsafe_ptr().unsafe_store(i, UInt32(total))
        var slot = [0, 0, 0, 0]
        for g in range(n_groups):  # small-loop(n_groups: four-feature groups, once per layout): width plan descriptor staging only
            var w = gw[g]
            var s = starts[w]
            for j in range(4):
                var k = 4 * g + j
                var at = s + 4 * slot[w] + j
                if k < n:
                    h1.unsafe_ptr().unsafe_store(at, blk.folds[k])
                    h2.unsafe_ptr().unsafe_store(at, blk.fold_offset[k])
                    h3.unsafe_ptr().unsafe_store(at, blk.group_offset[k])
                    h4.unsafe_ptr().unsafe_store(at, blk.group_size[k])
            h1.unsafe_ptr().unsafe_store(s + counts[w] + slot[w], UInt32(g))
            slot[w] += 1
        var d1 = ctx.enqueue_create_buffer[DType.uint32](length)
        var d2 = ctx.enqueue_create_buffer[DType.uint32](length)
        var d3 = ctx.enqueue_create_buffer[DType.uint32](length)
        var d4 = ctx.enqueue_create_buffer[DType.uint32](length)
        ctx.enqueue_copy(dst_buf=d1, src_ptr=h1.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d2, src_ptr=h2.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d3, src_ptr=h3.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=d4, src_ptr=h4.unsafe_ptr())
        # the staging must outlive its queued copies (step-33 race class)
        ctx.synchronize()
        _ = h1^
        _ = h2^
        _ = h3^
        _ = h4^
        out.append(
            OneByteWidthPlan(
                b, starts^, counts^, gmax^, d1^, d2^, d3^, d4^,
            )
        )
    return out^


def sym_arms_path_line(blocks: List[PolicyBlock]) -> String:
    """RULE 8: the path a symmetric fit takes, for the benchmark log.
    Printed once per layout when `MOJOLEARN_GBDT_PATH=1`."""
    comptime fused_all = greedy_one_byte_fixed_for[
        TARGET_COLUMN, HIST_BUILD_MODE == NUMERIC_IDENTICAL
    ]()
    var line = String("GBDT-SYM-PATH mode=") + numeric_mode_name()
    line += String(" level_quant_2580=0")
    line += String(" group_width_2581=") + (
        String("1") if SYM_GROUP_WIDTH_2581 else String("0")
    )
    if SYM_GROUP_WIDTH_2581:
        line += String(" one_byte_route=per_group_width")
    elif fused_all:
        line += String(" one_byte_route=fused8_every_width")
    else:
        line += String(" one_byte_route=ladder_by_block_widest")
    for b in range(len(blocks)):  # small-loop(blocks: policy blocks, at most 3): path log line only
        ref blk = blocks[b]
        if blk.policy != POLICY_ONE_BYTE:
            continue
        var n = blk.count()
        var n_groups = (n + 3) // 4
        var per = [0, 0, 0, 0]
        var widest = String("")
        for g in range(n_groups):
            var m = 0
            var end = 4 * g + 4
            if end > n:
                end = n
            for k in range(4 * g, end):  # small-loop(end: features of one group, at most 4): group widest fold count
                if Int(blk.folds[k]) > m:
                    m = Int(blk.folds[k])
            per[one_byte_width_index(m)] += 1
            if g > 0:
                widest += String(",")
            widest += String(m)
        line += (
            String(" one_byte_features=") + String(n)
            + String(" groups=") + String(n_groups)
            + String(" w5=") + String(per[0])
            + String(" w6=") + String(per[1])
            + String(" w7=") + String(per[2])
            + String(" w8=") + String(per[3])
            + String(" group_max_folds=") + widest
        )
    return line^


def enqueue_level_quantize(
    ctx: DeviceContext,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    sm_count: Int,
    mut stats: DeviceBuffer[DType.float32],
    mut qstats: DeviceBuffer[DType.int32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
) raises:
    """DEVIATION 2580: the level's one quantize launch, over the SAME
    compute leaves (`ids`, `n_live`) the histogram launch reads next."""
    if n_live < 1:
        return
    var replicas = replication_for(1, n_live, 1, sm_count, gather=True)
    ctx.enqueue_function[hist2_level_quantize_kernel](
        p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
        stats.unsafe_ptr(), qstats.unsafe_ptr(),
        Int32(n_rows), Int32(stat_count), fixed_scale,
        grid_dim=(replicas, n_live, 1),
        block_dim=(LEVEL_QUANT_BLOCK, 1, 1),
    )


def enqueue_snap_gradients(
    ctx: DeviceContext,
    mut stats: DeviceBuffer[DType.float32],
    n_rows: Int,
    stat_count: Int,
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
) raises:
    """lane/sym-quality: `snap_gradients_to_scale_kernel` over the gradient
    planes (line `n_rows`), after the tree's scale is on the device and
    before its first histogram. Row-parallel, no reduction."""
    if n_rows < 1 or stat_count < 2:
        return
    ctx.enqueue_function[snap_gradients_to_scale_kernel](
        stats.unsafe_ptr(), Int32(n_rows), Int32(stat_count), fixed_scale,
        grid_dim=((n_rows + LEVEL_QUANT_BLOCK - 1) // LEVEL_QUANT_BLOCK, 1, 1),
        block_dim=(LEVEL_QUANT_BLOCK, 1, 1),
    )


def enqueue_snap_plane(
    ctx: DeviceContext,
    mut plane: DeviceBuffer[DType.float32],
    n: Int,
    fixed_scale: Float32,
) raises:
    """lane/sym-quality: the POINTWISE searcher's gradient plane onto the
    tree's fixed-point grid (`snap_plane_to_scale_kernel`), after its scale
    and before `fit_oblivious_tree_structure`. Gated on the SAME comptime
    truth as the greedy snap (`acc_i32_is_live`): where no histogram
    quantizes, nothing moves. Row-parallel, no reduction."""
    comptime if acc_i32_is_live[HIST2_SMEM_MODE]():
        if n < 1:
            return
        ctx.enqueue_function[snap_plane_to_scale_kernel](
            plane.unsafe_ptr(), Int32(n), fixed_scale,
            grid_dim=((n + LEVEL_QUANT_BLOCK - 1) // LEVEL_QUANT_BLOCK, 1, 1),
            block_dim=(LEVEL_QUANT_BLOCK, 1, 1),
        )


def enqueue_snap_plane_dev(
    ctx: DeviceContext,
    mut plane: DeviceBuffer[DType.float32],
    n: Int,
    scale_word: MutPointer[Float32, MutAnyOrigin],
) raises:
    """T5 drain (lane cpu3-gbdt-a): `enqueue_snap_plane` with the scale a
    device word (`snap_plane_to_scale_dev_kernel`); same gate, same
    geometry, same arithmetic."""
    comptime if acc_i32_is_live[HIST2_SMEM_MODE]():
        if n < 1:
            return
        ctx.enqueue_function[snap_plane_to_scale_dev_kernel](
            plane.unsafe_ptr(), Int32(n), scale_word,
            grid_dim=((n + LEVEL_QUANT_BLOCK - 1) // LEVEL_QUANT_BLOCK, 1, 1),
            block_dim=(LEVEL_QUANT_BLOCK, 1, 1),
        )


def launch_hist2_width_group[bits: Int, preq: Bool, col_map: Bool](
    ctx: DeviceContext,
    folds: MutPointer[UInt32, MutAnyOrigin],
    fold_off: MutPointer[UInt32, MutAnyOrigin],
    grp_off: MutPointer[UInt32, MutAnyOrigin],
    grp_sz: MutPointer[UInt32, MutAnyOrigin],
    n_features: Int,
    depth: Int,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    max_leaves: Int,
    sm_count: Int,
    line: Int,
    base: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    stats_ptr: MutPointer[Float32, MutAnyOrigin],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    mut block_hist: DeviceBuffer[DType.float32],
    mut acc_i32: DeviceBuffer[DType.int32],
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
) raises:
    """DEVIATIONS 2580 and 2581: one two-stat one-byte launch at `bits`
    over raw descriptor pointers. 8 bits is the fused kernel with
    `launch_hist2_8bit`'s grid; 5 to 7 is the ladder in the shared-Int32
    mode with `launch_hist2_one_byte`'s grid (one stat pair). Both write the
    same fixed-point accumulator the bridge reads."""
    if stat_count != 2:
        raise Error("the one-byte arms launcher is two-stat by construction")
    var groups = feature_groups_for(POLICY_ONE_BYTE, n_features)
    comptime if bits == 8:
        var replicas = replication_int32_for(
            groups, n_live, 1, sm_count, gather=(depth > 0)
        )
        comptime for replica_stream in range(1):
            if depth == 0:
                ctx.enqueue_function[hist2_8bit_kernel[preq, col_map, replica_stream, 1]](
                    folds, fold_off, grp_off, grp_sz,
                    Int32(n_features), cindex.unsafe_ptr(), Int32(line),
                    Int32(base), stats_ptr, Int32(n_rows),
                    p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                    block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                    Int32(max_leaves), Int32(stat_count),
                    grid_dim=(groups * replicas, n_live, 1),
                    block_dim=(H8_BLOCK, 1, 1),
                )
            else:
                ctx.enqueue_function[
                    hist2_8bit_gather_kernel[False, preq, col_map, replica_stream, 1]
                ](
                    folds, fold_off, grp_off, grp_sz,
                    Int32(n_features), cindex.unsafe_ptr(), Int32(line),
                    Int32(base), row_index.unsafe_ptr(),
                    stats_ptr, Int32(n_rows),
                    p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                    block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                    Int32(max_leaves), Int32(stat_count),
                    grid_dim=(groups * replicas, n_live, 1),
                    block_dim=(H8_BLOCK, 1, 1),
                )
    else:
        comptime BLOCK = hist2_block_size[HIST_SMEM_SHARED2_I32]()
        var replicas = replication_int32_for(groups, n_live, 1, sm_count)
        if depth == 0:
            ctx.enqueue_function[
                hist2_one_byte_kernel[
                    bits, False, HIST_SMEM_SHARED2_I32, preq, col_map
                ]
            ](
                folds, fold_off, grp_off, grp_sz,
                Int32(n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), stats_ptr, Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, 1),
                block_dim=(BLOCK, 1, 1),
            )
        else:
            ctx.enqueue_function[
                hist2_one_byte_gather_kernel[
                    bits, False, HIST_SMEM_SHARED2_I32, False, preq, col_map
                ]
            ](
                folds, fold_off, grp_off, grp_sz,
                Int32(n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), row_index.unsafe_ptr(),
                stats_ptr, Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, 1),
                block_dim=(BLOCK, 1, 1),
            )


def launch_one_byte_arms[level_quant: Bool, group_width: Bool, fused_all: Bool](
    ctx: DeviceContext,
    mut blk: DeviceBlock,
    block_index: Int,
    width_plans: List[OneByteWidthPlan],
    qstats: Optional[DeviceBuffer[DType.int32]],
    depth: Int,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    max_leaves: Int,
    sm_count: Int,
    line: Int,
    base: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    mut block_hist: DeviceBuffer[DType.float32],
    mut acc_i32: DeviceBuffer[DType.int32],
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
) raises:
    """A two-stat one-byte block on a fixed-point accumulator route, with
    DEVIATION 2580 and/or 2581 compiled in. Without 2581 it takes the
    tier's own route (`fused_all`: 8 bits for every width, else the maxBins
    ladder on the block's widest feature), so 2580 is timed alone."""
    var stats_ptr = rebind[MutPointer[Float32, MutAnyOrigin]](
        stats.unsafe_ptr()
    )
    comptime if level_quant:
        if not qstats.__bool__():
            raise Error(
                "the level-quantized histogram build is compiled in and no Int32 plane was passed"
            )
        # a var handle: `unsafe_ptr` takes a mutable receiver (core/gemm.mojo)
        var qplane = qstats.value()
        stats_ptr = rebind[MutPointer[Float32, MutAnyOrigin]](
            qplane.unsafe_ptr()
        )
    comptime if group_width:
        var pi = -1
        for i in range(len(width_plans)):  # small-loop(width_plans: one-byte blocks, at most 3): picks the launch plan
            if width_plans[i].parent_block == block_index:
                pi = i
        if pi < 0:
            raise Error(
                "the grouped one-byte histogram build is compiled in and one-byte block "
                + String(block_index) + " has no width plan"
            )
        ref plan = width_plans[pi]
        # var handles: `unsafe_ptr` takes a mutable receiver, and
        # `width_plans` is borrowed immutably
        var pb0 = plan.folds
        var pb1 = plan.fold_off
        var pb2 = plan.grp_off
        var pb3 = plan.grp_sz
        var f0 = rebind[MutPointer[UInt32, MutAnyOrigin]](pb0.unsafe_ptr())
        var f1 = rebind[MutPointer[UInt32, MutAnyOrigin]](pb1.unsafe_ptr())
        var f2 = rebind[MutPointer[UInt32, MutAnyOrigin]](pb2.unsafe_ptr())
        var f3 = rebind[MutPointer[UInt32, MutAnyOrigin]](pb3.unsafe_ptr())
        for wi in range(4):
            var n = plan.feat_count[wi]
            if n == 0:
                continue
            var s = plan.feat_start[wi]
            if wi == 0:
                launch_hist2_width_group[5, level_quant, True](
                    ctx, f0.unsafe_offset(s), f1.unsafe_offset(s), f2.unsafe_offset(s), f3.unsafe_offset(s), n, depth, n_live,
                    n_rows, stat_count, max_leaves, sm_count, line, base,
                    cindex, row_index, stats_ptr, p_off, p_sz, ids,
                    block_hist, acc_i32, fixed_scale,
                )
            elif wi == 1:
                launch_hist2_width_group[6, level_quant, True](
                    ctx, f0.unsafe_offset(s), f1.unsafe_offset(s), f2.unsafe_offset(s), f3.unsafe_offset(s), n, depth, n_live,
                    n_rows, stat_count, max_leaves, sm_count, line, base,
                    cindex, row_index, stats_ptr, p_off, p_sz, ids,
                    block_hist, acc_i32, fixed_scale,
                )
            elif wi == 2:
                launch_hist2_width_group[7, level_quant, True](
                    ctx, f0.unsafe_offset(s), f1.unsafe_offset(s), f2.unsafe_offset(s), f3.unsafe_offset(s), n, depth, n_live,
                    n_rows, stat_count, max_leaves, sm_count, line, base,
                    cindex, row_index, stats_ptr, p_off, p_sz, ids,
                    block_hist, acc_i32, fixed_scale,
                )
            else:
                launch_hist2_width_group[8, level_quant, True](
                    ctx, f0.unsafe_offset(s), f1.unsafe_offset(s), f2.unsafe_offset(s), f3.unsafe_offset(s), n, depth, n_live,
                    n_rows, stat_count, max_leaves, sm_count, line, base,
                    cindex, row_index, stats_ptr, p_off, p_sz, ids,
                    block_hist, acc_i32, fixed_scale,
                )
    else:
        var d0 = rebind[MutPointer[UInt32, MutAnyOrigin]](blk.folds.unsafe_ptr())
        var d1 = rebind[MutPointer[UInt32, MutAnyOrigin]](
            blk.fold_off.unsafe_ptr()
        )
        var d2 = rebind[MutPointer[UInt32, MutAnyOrigin]](
            blk.grp_off.unsafe_ptr()
        )
        var d3 = rebind[MutPointer[UInt32, MutAnyOrigin]](
            blk.grp_sz.unsafe_ptr()
        )
        var nf = Int(blk.n_features)
        var wi = 3
        comptime if not fused_all:
            wi = one_byte_width_index(Int(blk.max_folds))
        if wi == 0:
            launch_hist2_width_group[5, level_quant, False](
                ctx, d0, d1, d2, d3, nf, depth, n_live, n_rows, stat_count,
                max_leaves, sm_count, line, base, cindex, row_index,
                stats_ptr, p_off, p_sz, ids, block_hist, acc_i32, fixed_scale,
            )
        elif wi == 1:
            launch_hist2_width_group[6, level_quant, False](
                ctx, d0, d1, d2, d3, nf, depth, n_live, n_rows, stat_count,
                max_leaves, sm_count, line, base, cindex, row_index,
                stats_ptr, p_off, p_sz, ids, block_hist, acc_i32, fixed_scale,
            )
        elif wi == 2:
            launch_hist2_width_group[7, level_quant, False](
                ctx, d0, d1, d2, d3, nf, depth, n_live, n_rows, stat_count,
                max_leaves, sm_count, line, base, cindex, row_index,
                stats_ptr, p_off, p_sz, ids, block_hist, acc_i32, fixed_scale,
            )
        else:
            launch_hist2_width_group[8, level_quant, False](
                ctx, d0, d1, d2, d3, nf, depth, n_live, n_rows, stat_count,
                max_leaves, sm_count, line, base, cindex, row_index,
                stats_ptr, p_off, p_sz, ids, block_hist, acc_i32, fixed_scale,
            )


def launch_hist2_8bit[ridx_stats: Bool = False](
    ctx: DeviceContext,
    mut blk: DeviceBlock,
    depth: Int,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    max_leaves: Int,
    sm_count: Int,
    line: Int,
    base: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    mut block_hist: DeviceBuffer[DType.float32],
    mut acc_i32: DeviceBuffer[DType.int32],
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
) raises:
    """The fused two-stat 8-bit arm (DEVIATION BLOCK in
    `kernel/hist_2_one_byte_8bit.mojo`): one launch, grid z = 1, where
    the PASS design launches z = stat_count walks. Reached when the
    `hist_smem_mode_for` row is the shared-Int32 arm, and for every
    TWO-STAT one-byte width on a 64-lane column
    (`greedy_one_byte_fixed_for`, DEVIATION 1906); the 32-lane float
    columns dispatch `launch_one_byte[8]` exactly as CatBoost's ladder
    does. "EVERY one-byte width on a 64-lane column" stood here and is
    corrected (DEVIATION 1947): a multi-stat shape used to have nowhere
    else to go and raised, and now takes the ladder, which builds at any
    wave width. The guard below is what that correction rests on."""
    if stat_count != 2:
        raise Error("the fused 8-bit arm is two-stat by construction")
    var groups = feature_groups_for(POLICY_ONE_BYTE, Int(blk.n_features))
    var replicas = replication_int32_for(
        blk.replication_groups, n_live, 1, sm_count, gather=(depth > 0)
    )
    comptime for replica_stream in range(1):
        if depth == 0:
            # bound explicitly: the kernel carries DEVIATION 2580/2581's comptime
            # parameters, and an unbound name is a generic enqueue refuses
            ctx.enqueue_function[hist2_8bit_kernel[False, False, replica_stream, 1]](
                blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, 1),
                block_dim=(H8_BLOCK, 1, 1),
            )
        else:
            # `ridx_stats` (DEVIATION 1902): the gather arm's stat loads go
            # through the row index when the ridx-only split route is on.
            ctx.enqueue_function[
                hist2_8bit_gather_kernel[ridx_stats, False, False, replica_stream, 1]
            ](
                blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), row_index.unsafe_ptr(),
                stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, 1),
                block_dim=(H8_BLOCK, 1, 1),
            )


def launch_hist2_8bit_wide[ns: Int, fg: Int, ridx_stats: Bool = False](
    ctx: DeviceContext,
    mut blk: DeviceBlock,
    depth: Int,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    max_leaves: Int,
    sm_count: Int,
    line: Int,
    base: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    mut acc_i32: DeviceBuffer[DType.int32],
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
) raises:
    """Lane trees-hist-ideas (default off): the wide fixed-point 8-bit arm,
    `kernel/hist_2_one_byte_8bit_wide.mojo`. `ns` stat planes and `fg`
    compressed-index columns per block, one walk; grid z covers the planes
    in groups of `ns`. Writes the same `acc_i32` cells the fused and PASS
    arms write, with the same addends (see the kernel's BITS note).
    Replication: `replication_for` over the widened column groups and the
    z extent, the same formula every one-byte launcher uses.
    NOT COMPILED -- NOT TESTED -- NOT MEASURED."""
    var columns = (Int(blk.n_features) + 3) // 4
    var col_groups = (columns + fg - 1) // fg
    var gz = (stat_count + ns - 1) // ns
    var replicas = replication_int32_for(
        col_groups, n_live, gz, sm_count, gather=(depth > 0)
    )
    if depth == 0:
        ctx.enqueue_function[hist2_8bit_wide_kernel[ns, fg, False, False]](
            blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
            blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
            Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
            Int32(base), row_index.unsafe_ptr(), stats.unsafe_ptr(),
            Int32(n_rows), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
            ids.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
            Int32(max_leaves), Int32(stat_count),
            grid_dim=(col_groups * replicas, n_live, gz),
            block_dim=(H8_BLOCK, 1, 1),
        )
    else:
        ctx.enqueue_function[
            hist2_8bit_wide_kernel[ns, fg, True, ridx_stats]
        ](
            blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
            blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
            Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
            Int32(base), row_index.unsafe_ptr(), stats.unsafe_ptr(),
            Int32(n_rows), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
            ids.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
            Int32(max_leaves), Int32(stat_count),
            grid_dim=(col_groups * replicas, n_live, gz),
            block_dim=(H8_BLOCK, 1, 1),
        )


def launch_one_byte[
    bits: Int, smem_mode: Int = HIST2_SMEM_MODE, ridx_stats: Bool = False
](
    ctx: DeviceContext,
    mut blk: DeviceBlock,
    depth: Int,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    max_leaves: Int,
    sm_count: Int,
    line: Int,
    base: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    mut block_hist: DeviceBuffer[DType.float32],
    mut acc_i32: DeviceBuffer[DType.int32],
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
    grid_z_stats: Int = -1,
) raises:
    """One one-byte launch at a comptime bit width. Direct at depth 0,
    indexed below it.

    `grid_z_stats` is how many stat planes THIS LAUNCH covers, i.e. the
    `NumStats` argument of their `PASS(Bits, NumStats)` macro
    (`hist_one_byte.cu:283-304`). The default, `stat_count`, is their
    `PASS(8, numStats)` arm. `launch_hist2_one_byte` passes 1 for the
    odd-`numStats` prelude, their `PASS(Bits, 1)` inside `HIST2_PASS`
    (`hist_one_byte.cu:306-312`), which covers stat 0 alone while the
    kernel's `statCount` stride stays the full `stat_count`.

    OUR NAMES DO NOT MEAN THEIRS, AND THE MISMATCH IS A TRAP.

    CatBoost picks between two policies at
    `split_properties_helper.cpp:1337-1339`:

        loadPolicy = (Leaves.size() == 1 || GetStatCount() <= 2)
                        ? LoadByIndexBins : GatherBins;

    `LoadByIndexBins` reads each row's bins THROUGH `Target.Indices`, one
    indirection per load. `GatherBins` first materialises a reordered copy of
    the compressed index into `tempGatheredCompressedIndex` and then reads it
    contiguously.

    Our kernel called "gather" is the one that takes `indices`, so it is
    their **LoadByIndexBins**, not their GatherBins. We have NO
    implementation of GatherBins at all: nothing in this repository ever
    materialises a reordered compressed index, which is verifiable by
    grepping for a temp gathered index and finding none.

    That is CORRECT BY THEIR DISPATCH rather than by luck. The boosting path
    runs `stat_count = 2` (`doc_parallel_boosting.mojo:128`), so
    `GetStatCount() <= 2` is always true and CatBoost takes LoadByIndexBins
    at every depth, which is what we run at every depth below the root. The
    unimplemented policy is one their own dispatch never selects for our
    parameters.

    So do not "fix" this by implementing GatherBins, and do not read the word
    gather here as evidence that we took their gather path. The `depth == 0`
    shortcut IS ours: at the root the index is the identity, so the
    indirection is provably a no-op and the direct kernel is the same
    arithmetic with one load removed.

    THE FAILURE SHAPE THIS WAS CHECKED FOR, because a peer session found it
    four times in one round: a function of theirs implemented faithfully, while
    their dispatch would never send our parameters to it. It compiles, it
    passes, its citations are real, and it is the wrong kernel. Checked here
    on 2026-08-19 and clean. `SortByFlagsInLeaf` was checked the same way,
    `part.Size > FastSortSize()` at 500000 (`split_points.cu:737, :749`), and
    our leaves are far below it, so `SortWithoutCub` is their path too.
    """
    var gz = stat_count
    if grid_z_stats >= 0:
        gz = grid_z_stats
    if depth == 0:
        ctx.enqueue_function[one_byte_hist_kernel[bits, smem_mode]](
            blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
            blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
            Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
            Int32(base), stats.unsafe_ptr(), Int32(n_rows),
            p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
            block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
            Int32(max_leaves), Int32(stat_count),
            # REPLICATION IS BACK. The one-byte kernel now has the
            # fixed-point Int32 flush that `hist_binary.mojo` has, so
            # replicated blocks sum their partials through an integer atomic
            # instead of overwriting each other with a plain store.
            #
            # It ran at grid.x = 1 for exactly as long as that flush was
            # missing, which was one commit. See archive/plans/UNWIRED.md for the
            # measurement that forced it: 459 of 3168 cells wrong on
            # contiguous ids at 16 replicas.
            #
            # CatBoost replicates this kernel and sums the partials with
            # `atomicAdd(dst + fold, val)` when `blockCount > 1`
            # (`hist_one_byte.cu:255`, `AddToGlobalMemory`), which is what
            # `NUMERIC_FAST` does here. `NUMERIC_IDENTICAL` sends the same
            # flush through the Int32 accumulator instead, because integer
            # addition is associative and the result then does not depend on
            # which block lands first.
            grid_dim=(
                feature_groups_for(POLICY_ONE_BYTE, Int(blk.n_features))
                * replication_int32_for[smem_mode](
                    blk.replication_groups,
                    n_live, gz, sm_count,
                ),
                n_live,
                gz,
            ),
            block_dim=(one_byte_block_size[smem_mode](), 1, 1),
        )
    else:
        # `ridx_stats` (DEVIATION 1902): stat loads through the row index
        # on the ridx-only split route.
        ctx.enqueue_function[
            one_byte_hist_gather_kernel[bits, smem_mode, ridx_stats]
        ](
            blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
            blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
            Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
            Int32(base), row_index.unsafe_ptr(),
            stats.unsafe_ptr(), Int32(n_rows),
            p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
            block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
            Int32(max_leaves), Int32(stat_count),
            # REPLICATION IS BACK. The one-byte kernel now has the
            # fixed-point Int32 flush that `hist_binary.mojo` has, so
            # replicated blocks sum their partials through an integer atomic
            # instead of overwriting each other with a plain store.
            #
            # It ran at grid.x = 1 for exactly as long as that flush was
            # missing, which was one commit. See archive/plans/UNWIRED.md for the
            # measurement that forced it: 459 of 3168 cells wrong on
            # contiguous ids at 16 replicas.
            #
            # CatBoost replicates this kernel and sums the partials with
            # `atomicAdd(dst + fold, val)` when `blockCount > 1`
            # (`hist_one_byte.cu:255`, `AddToGlobalMemory`), which is what
            # `NUMERIC_FAST` does here. `NUMERIC_IDENTICAL` sends the same
            # flush through the Int32 accumulator instead, because integer
            # addition is associative and the result then does not depend on
            # which block lands first.
            grid_dim=(
                feature_groups_for(POLICY_ONE_BYTE, Int(blk.n_features))
                * replication_int32_for[smem_mode](
                    blk.replication_groups,
                    n_live, gz, sm_count, gather=True,
                ),
                n_live,
                gz,
            ),
            block_dim=(one_byte_block_size[smem_mode](), 1, 1),
        )



def launch_hist2_one_byte[
    bits: Int, smem_mode: Int = HIST2_SMEM_MODE, ridx_stats: Bool = False
](
    ctx: DeviceContext,
    mut blk: DeviceBlock,
    depth: Int,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    max_leaves: Int,
    sm_count: Int,
    line: Int,
    base: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    mut block_hist: DeviceBuffer[DType.float32],
    mut acc_i32: DeviceBuffer[DType.int32],
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
) raises:
    """Their `HIST2_PASS(Bits)` macro plus `ComputeHist2OneByteBits`
    (`hist_one_byte.cu:306-312` and `hist_2_one_byte_base.cuh:155-197`
    direct / `:245-284` gather, the multi-part overloads), as one launcher.

        if (numStats % 2 != 0) {
            PASS(Bits, 1)                                   // stat 0 alone
            ComputeHist2OneByteBits<Bits, true>(...);       // pairs, shifted
        } else {
            ComputeHist2OneByteBits<Bits, false>(...);      // pairs
        }

    Our boosting path runs `stat_count = 2`, so the even arm is what runs;
    the odd arm is implemented because the ladder is theirs, and the prelude goes
    through `launch_one_byte[bits]` with `grid_z_stats = 1`, which is their
    `PASS(Bits, 1)` at the same `bits`.

    THE GRID (`hist_2_one_byte_base.cuh:172-180` direct, `:259-267` gather):

        numBlocks.z = (numStats - IsOdd) / 2;               // STAT PAIRS
        numBlocks.y = partCount;
        numBlocks.x = (fCount + 3) / 4;
        numBlocks.x *= CeilDivide(maxActiveBlocks, x * y * z);

    Copied from THEIR file, not reused from the PASS family: `z` is the PAIR
    count, not the stat count, and BOTH multi-part overloads divide the
    plain `maxActiveBlocks` -- the gather arm does NOT get the PASS family's
    doubled target (`:267` against `hist_one_byte.cu:356`), so
    `replication_for` is called with `gather=False` on both arms here.
    """
    comptime BLOCK = hist2_block_size[smem_mode]()

    var is_odd = stat_count % 2
    if is_odd == 1:
        # `PASS(Bits, 1)`: the one-stat PASS-family kernel covers stat 0.
        launch_one_byte[bits, smem_mode, ridx_stats](
            ctx, blk, depth, n_live, n_rows, stat_count, max_leaves,
            sm_count, line, base, cindex, row_index, stats, p_off,
            p_sz, ids, block_hist, acc_i32, fixed_scale, grid_z_stats=1,
        )

    var pairs = (stat_count - is_odd) // 2
    if pairs == 0:
        return

    var groups = feature_groups_for(POLICY_ONE_BYTE, Int(blk.n_features))
    var replicas = replication_int32_for[smem_mode](blk.replication_groups, n_live, pairs, sm_count)

    if depth == 0:
        if is_odd == 1:
            ctx.enqueue_function[
                hist2_one_byte_kernel[bits, True, smem_mode, False, False]
            ](
                blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, pairs),
                block_dim=(BLOCK, 1, 1),
            )
        else:
            ctx.enqueue_function[
                hist2_one_byte_kernel[bits, False, smem_mode, False, False]
            ](
                blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, pairs),
                block_dim=(BLOCK, 1, 1),
            )
    else:
        if is_odd == 1:
            # `ridx_stats` (DEVIATION 1902) on both gather arms below.
            ctx.enqueue_function[
                hist2_one_byte_gather_kernel[
                    bits, True, smem_mode, ridx_stats, False, False
                ]
            ](
                blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), row_index.unsafe_ptr(),
                stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, pairs),
                block_dim=(BLOCK, 1, 1),
            )
        else:
            ctx.enqueue_function[
                hist2_one_byte_gather_kernel[
                    bits, False, smem_mode, ridx_stats, False, False
                ]
            ](
                blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line),
                Int32(base), row_index.unsafe_ptr(),
                stats.unsafe_ptr(), Int32(n_rows),
                p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                Int32(max_leaves), Int32(stat_count),
                grid_dim=(groups * replicas, n_live, pairs),
                block_dim=(BLOCK, 1, 1),
            )


def feature_groups_for(policy: Int, n_features: Int) -> Int:
    """`numBlocks.x = (fCount + 3) / 4` and its siblings.

    CatBoost's grid x carries TWO factors multiplied together
    (`hist_one_byte.cu:290-291`):

        numBlocks.x  = ceil(fCount / GroupSize);          // feature groups
        numBlocks.x *= CeilDivide(maxActiveBlocks, ...);  // row replication

    and the kernels invert it as
    `maxBlocksPerPart = gridDim.x / featureBlocks`.

    The implementation launched with grid x = REPLICAS ALONE, dropping the feature-group
    factor. With one group the two agree and everything works, which is every
    check this repository had. With two or more groups
    `maxBlocksPerPart` becomes `1 / 2 == 0` and the kernel divides by zero,
    and the histogram comes back EMPTY rather than partial.

    `GroupSize` is how many features share a `UInt32`, which is the policy's
    whole reason for existing: 32 binary, 8 half-byte, 4 one-byte. Kept in one
    place so it cannot drift from the kernels' own `feature_blocks`.
    """
    if policy == POLICY_BINARY:
        return (n_features + 31) // 32
    if policy == POLICY_HALF_BYTE:
        return (n_features + 7) // 8
    return (n_features + 3) // 4



def cell_grid_blocks(items: Int, block: Int) -> Int:
    """Grid x of a launch with one thread per histogram cell (or per group
    of cells): `ceil(items / block)`, at least one block. A layout whose
    features all have zero folds has no cells, and a grid of zero blocks is
    not a launch the device accepts; the kernels launched through here test
    their index against the cell count, so the one block does nothing."""
    var b = (items + block - 1) // block
    if b < 1:
        b = 1
    return b


def sym_argmax_blocks_for(hist_cells_per_leaf: Int) -> Int:
    """The symmetric score launch's grid (and the `out_score`/`out_bin`
    partials it writes): `min(64, ceil(cells / 256))`, at least 1, the
    reference sizing. The workspace allocation and the level loop both size
    through here so the partials always fit. (The FAST one-thread-per-bin-
    feature grid, `-D MOJOLEARN_YETI_TREE_SEARCH_SCORE_GRID`, was
    DROPPED-noise; lane/apple-fast-yetirank @ c7b35fd7c.)
    TOMBSTONE: MOJOLEARN_YETI_TREE_SEARCH_SCORE_GRID (DROPPED-noise: yetirank 5,304 -> 5,288 ms, -0.3%) deleted
    2026-10-03 by 99da8a08f; code recoverable at 99da8a08f^.
    Restore: git apply experiments/removed/MOJOLEARN_YETI_TREE_SEARCH_SCORE_GRID.patch; record in docs/TOMBSTONES.md."""
    var argmax_blocks = (hist_cells_per_leaf + 255) // 256
    if argmax_blocks > 64:
        argmax_blocks = 64
    if argmax_blocks < 1:
        argmax_blocks = 1
    return argmax_blocks



# TOMBSTONE: MOJOLEARN_TREES_C45_GBDT (DELETE-ARM, IDENTICAL fused symmetric scan+score, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at ca88825ff9.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_C45_GBDT.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.


def replication_for(
    groups: Int, n_live: Int, stat_count: Int, sm_count: Int,
    gather: Bool = False,
) -> Int:
    """`numBlocks.x *= CeilDivide(maxActiveBlocks, x * y * z)`.

    Reference: the grid sizing shared by all three histogram kernels
    (`hist_binary.cu:95`, `hist_half_byte.cu:81`, `hist_one_byte.cu:291`):

        blocksPerSm     = TArchProps::GetMajorVersion() > 3 ? 2 : 1;
        maxActiveBlocks = blocksPerSm * TArchProps::SMCount();
        numBlocks.x     = ceil(fCount / GroupSize);
        numBlocks.x    *= CeilDivide(maxActiveBlocks,
                                     numBlocks.x * numBlocks.y * numBlocks.z);

    **Replication exists to FILL THE MACHINE, and only that.** The other grid
    axes already supply blocks: `y` is the leaf count and `z` is the stat
    count. Replication makes up the shortfall between what they supply and
    what the device can run at once, so it collapses to 1 the moment there
    are enough leaves, which is every level below the first few.

    ================= WHAT THIS REPLACES =================
    `checks/kernel_matrix.replicas_for` was OURS, not theirs. It chose 16
    or 1 from the HISTOGRAM WIDTH, ignoring the leaf count, the stat count
    and the device entirely. At depth 6 that asks for 16 replicas on top of
    64 leaves times 2 stats times 25 groups, which is 3200 blocks already:
    sixteen times more blocks than the machine can hold, each doing a
    sixteenth of the rows, all contending on the same atomics.

    An invented heuristic in place of a formula that was sitting in their
    source is exactly what CONTRIBUTING.md forbids, and it survived
    because every measurement of it was taken on an empty histogram.
    ======================================================

    **AND UNDER `IDENTICAL` THE `sm_count` IS PINNED** (IDENTITY_PATHS
    row 7 class, DEVIATION 354; DEVIATIONS 252 and 353 are the
    std-dev-grid siblings). The replication factor looks like pure
    occupancy, and for the hist_2/one-byte families it is: they quantize
    PER ROW (`hist2_quantize`) and sum in Int32, so any partition of rows
    into blocks gives the same bits. The binary and half-byte families do
    NOT: their shared histograms accumulate in FLOAT and the
    deterministic flush quantizes the per-block PARTIAL
    (`Int32(val * fixed_scale)`, `hist_binary.mojo` /
    `hist_half_byte.mojo`), so `active_block_count` -- which is
    `min(f(p_size), maxBlocksPerPart)` with `maxBlocksPerPart` derived
    from THIS replication -- decides which rows form each rounded
    partial. A core count in that formula is a summation order
    (`numerics.mojo`'s opening warning), so `IDENTICAL` feeds it
    `kernel_matrix.partition_chunks_sm_for`'s pin (32 everywhere) and
    `FAST` keeps the device's count, CatBoost's behavior bit for bit.
    One pin for all three policies, because a pin only some policies
    read cannot be audited.

    `min_docs_per_block` inside those kernels multiplies in `BLOCK_SIZE`,
    and under IDENTICAL `kernel_matrix.block_size_for` caps it at the
    identity floor's 512 on every vendor (32 KB budget, 512 cap), so
    NVIDIA does not get 768 and the fold shape is vendor-blind there too.
    """
    var blocks_per_sm = 2
    # DEVIATION 354: pinned under IDENTICAL, device count under FAST.
    var sm = partition_chunks_sm_for[HIST_BUILD_MODE == NUMERIC_IDENTICAL](
        sm_count
    )
    var max_active_blocks = blocks_per_sm * sm
    # THE GATHER ARM DOUBLES THE TARGET. Their direct-load launches divide
    # `maxActiveBlocks` (`hist_one_byte.cu:291`) but every gather launch
    # divides `2 * maxActiveBlocks` (`hist_one_byte.cu:356`,
    # `hist_half_byte.cu` and `hist_binary.cu` gather arms alike): an
    # indirected row fetch stalls longer, so it gets twice the blocks to
    # hide behind. This implementation used the direct-load number for both arms.
    if gather:
        max_active_blocks = 2 * max_active_blocks
    var base = groups * n_live * stat_count
    if base < 1:
        base = 1
    var rep = (max_active_blocks + base - 1) // base
    if rep < 1:
        rep = 1
    # DEVIATION 2040. Cap FAST at what the pinned count would have asked
    # for. Bit-neutral on the Int32 histogram families (see the flag's
    # note); this function is reached by the float families too, so the
    # flag is scoped to the replication factor and NOT pushed down into
    # `partition_chunks_sm_for`, whose other three readers include a float
    # fold whose shape decides which rows form a rounded partial.
    comptime if FAST_REPLICATION_PIN_2040:
        comptime if HIST_BUILD_MODE != NUMERIC_IDENTICAL:
            var pinned_active = blocks_per_sm * PINNED_PARTITION_CHUNKS_SM
            if gather:
                pinned_active = 2 * pinned_active
            var cap = (pinned_active + base - 1) // base
            if cap < 1:
                cap = 1
            if rep > cap:
                rep = cap
    return rep


def replication_int32_for[smem_mode: Int = HIST_SMEM_SHARED2_I32](
    groups: Int, n_live: Int, stat_count: Int, sm_count: Int,
    gather: Bool = False,
) -> Int:
    """Lane trees-small: `replication_for` for the INT32 histogram families.

    With MOJOLEARN_TREES_HIST_REP_SM_OFF (or a float smem mode) this IS
    `replication_for`. Otherwise (the IDENTICAL default since
    lane/grid-flips-1, arm 0) the target becomes
    `HIST_REP_BPSM * sm` blocks (x2 on the gather arm), where `sm` is
    HIST_REP_SM, or the device's `sm_count` for the device arms (0: 2 blocks
    per SM, 1: 4 blocks per SM).
    Only callers whose addends are per-row Int32 (see
    `gbdt/trees_small_switches.mojo`) may call this; the pin stays in
    `replication_for` for the float families, where the SM count is a
    summation order. Bits: unchanged (Int32 associative sums; the
    accumulator is zero between levels, so the single-block store and the
    multi-block atomic leave the same cell). Host column unchanged.
    NOT COMPILED -- NOT TESTED -- NOT MEASURED."""
    comptime assert (
        HIST_REP_SM == HIST_REP_DEVICE or HIST_REP_SM == HIST_REP_DEVICE_X4
        or HIST_REP_SM == 32 or HIST_REP_SM == 64 or HIST_REP_SM == 128
    ), "MOJOLEARN_TREES_HIST_REP_SM legal set is {32, 64, 128, 0 = device x2 (default), 1 = device x4}"
    comptime if not HIST_REP_SM_ON or smem_mode != HIST_SMEM_SHARED2_I32:
        return replication_for(groups, n_live, stat_count, sm_count, gather)
    var sm = HIST_REP_SM
    if HIST_REP_SM == HIST_REP_DEVICE or HIST_REP_SM == HIST_REP_DEVICE_X4:
        sm = max(1, sm_count)
    var max_active_blocks = HIST_REP_BPSM * sm
    if gather:
        max_active_blocks = 2 * max_active_blocks
    var base = groups * n_live * stat_count
    if base < 1:
        base = 1
    var rep = (max_active_blocks + base - 1) // base
    if rep < 1:
        rep = 1
    return rep


def launch_histograms_for_blocks[
    hist2_smem_mode: Int = HIST2_SMEM_MODE, ridx_stats: Bool = False,
    level_quant: Bool = False, group_width: Bool = False,
](
    ctx: DeviceContext,
    mut blocks: List[DeviceBlock],
    depth: Int,
    n_live: Int,
    n_rows: Int,
    stat_count: Int,
    max_leaves: Int,
    sm_count: Int,
    fixed_scale: MutPointer[Float32, MutAnyOrigin],
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut ids: DeviceBuffer[DType.uint32],
    mut dense_ids: DeviceBuffer[DType.uint32],
    mut hist: DeviceBuffer[DType.float32],
    mut acc_i32: DeviceBuffer[DType.int32],
    mut block_hist: DeviceBuffer[DType.float32],
    hist_cells_per_leaf: Int,
    skip_bridge: Bool = False,
    # DEVIATION 2580: the level's Int32 plane, already written by
    # `enqueue_level_quantize` over these `ids`; read only with
    # `level_quant`. DEVIATION 2581: the fit's width plans; read only with
    # `group_width`. Both defaults leave every existing caller as it was.
    qstats: Optional[DeviceBuffer[DType.int32]] = None,
    width_plans: List[OneByteWidthPlan] = List[OneByteWidthPlan](),
    replicas_override: Int = 0,
    # lane trees-hist-ideas: True only from the SymmetricTree level paths
    # (`run_tree_layout_traced`, `TSynchronizedSymmetricLevelState`); read
    # only by MOJOLEARN_TREES_HIST_SYM_FEATURE_PARALLEL. Default keeps every
    # other caller (depthwise, lossguide, shards) on the incumbent.
    symmetric_policy: Bool = False,
) raises:
    """One histogram launch per policy present, dispatching on the block.

    This is `B` histogram kernels of the `3B + 12` census, and it is where
    the implementation stops assuming a uniform dataset. Direct loads at depth 0 where
    the index is the identity, gather below it, exactly as the binary path
    already does.

    `bins_line_size` is passed as the block's FIRST COLUMN stride so the
    kernel's `blockIdx.x / maxBlocksPerPart` column arithmetic lands inside
    this policy's contiguous columns.

    THEIR LOOP BODY, `split_properties_helper.cpp:1147-1240`, in order:
    reset the block mapping (`:1154`), `ZeroBuffer` the scratch (`:1157`),
    launch the histogram kernel, `ReduceScatter` (`:1219`), then
    `TWriteReducesHistogramsKernel` (`:1224`). Ours is the same order with
    two differences, both stated where they happen: `fixed_to_float_kernel`
    sits between the kernel and the writeback and has no counterpart of
    theirs, and `ReduceScatter` has no counterpart of ours.

    `n_live` and `ids` are their `leavesCount` and `*leavesGpu`
    (`split_properties_helper.cpp:1096` and `:1102`), which is
    `nonZeroComputeLeaves` and NOT every leaf of the level. `ids[blockIdx.y]`
    is the leaf whose partition the kernel reads; the scratch is written at
    the dense `blockIdx.y`. Callers must therefore pass the NON-EMPTY set and
    must not call at all when it is empty, which is their
    `if (leavesToCompute.size() == 0) { return; }` (`:1089-1091`).

    `dense_ids` is no longer read. It was the id list handed to the scratch's
    old indexed zero; the scratch now takes a whole-buffer zero, which needs
    no ids at all. The argument stays because the callers of this function
    live in `checks/` and their signatures are not this file's to change.

    `ridx_stats` (DEVIATION 1902): True routes every GATHER kernel's stat
    loads through `row_index` -- the ridx-only split schedule, where the
    stat planes stay stationary and only the row index is permuted
    (`kernel/split_points_ridx.mojo`). The depth-0 DIRECT kernels are
    untouched in both arms: the root is pre-split, the index is the
    identity and the contiguous doc-order read is already exact. Callers
    bind it to `ridx_only_splits_for[TARGET_COLUMN, identical]()`; the
    default keeps every existing call site byte for byte.
    """
    # ONE DEVICE ONLY. The multi-device branch that sat here (a read of the
    # thread plan's MOJOLEARN_GBDT_DEVICE_COUNT and a jump to
    # `launch_feature_shards`) moved to `gbdt_hist_dispatch` in
    # `gbdt/methods/pointwise_multi_gpu.mojo`, which calls this function
    # unchanged when `plan.single()` (the same "" / "1" test).
    # Where each block's slice begins in the flat histogram: the running
    # total of earlier blocks' bin counts.
    var block_first_bin = 0

    # ZERO THE BLOCK SCRATCH before every block. Their writeback is guarded
    # by `if (abs(val) > 1e-20f)`, so a cell whose value is zero is NEVER
    # WRITTEN and keeps whatever the buffer held. The float `atomicAdd`
    # branch needs the same thing for a harder reason: it ACCUMULATES into
    # the cell, so a stale cell is added to rather than overwritten.
    #
    # It also means the scratch cannot be shared between blocks without
    # clearing: block 2 would inherit block 1's cells wherever its own value
    # rounds to zero.

    for b in range(len(blocks)):
        ref blk = blocks[b]
        # The policy's column BASE, and the feature-block stride within it.
        var base = n_rows * blk.first_column
        var line = n_rows

        # grid x = FEATURE GROUPS times replication, their
        # `numBlocks.x = ceil(fCount / GroupSize); numBlocks.x *= ...`
        var groups = feature_groups_for(blk.policy, blk.n_features)
        var replicas = replication_for(
            groups, n_live, stat_count, sm_count, gather=(depth > 0)
        )
        # TOMBSTONE: MOJOLEARN_AFT_N02 (DELETE-EXPERIMENT, never-run Apple FAST programme card, rule g; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at d3416dee9e.
        # Restore: git apply experiments/removed/MOJOLEARN_AFT_N02.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
        if replicas_override > 0:
            replicas = replicas_override

        # Each block writes its own scratch, and writing straight into the
        # flat histogram is correct only when there is one block, because the
        # writeback strides by this block's `group_size` and the flat array
        # strides by the total.
        #
        # `BlockHistogramsMapping(blockId, histCount, statCount)` is
        # `blockSize.Size() * histCount * statCount`
        # (`compute_by_blocks_helper.h:74-78`), where `blockSize.Size()` is
        # this block's bin-feature count. Ours is the same product with
        # `max_leaves` in place of their `leavesCount`, because the kernels
        # are handed `max_leaves` as `leafCount` and that is what
        # `device_offset = group_offset * stat_count * leaf_count` strides
        # by. So this is exactly the span the kernels can touch.
        var block_cells = max_leaves * stat_count * blk.total_folds

        # `ZeroBuffer(blockHistograms, streamId)`
        # (`split_properties_helper.cpp:1157`), which is
        # `cudaMemsetAsync(ptr, 0, Buffer.Size() * sizeof(T))` (`:34-38`). A
        # WHOLE-BUFFER zero, sized by the block's own mapping, and it is
        # deliberate on their side: line 1155 is
        # `FillBuffer(blockHistograms, 0.0f, streamId)` COMMENTED OUT and
        # replaced by this one.
        #
        # This was `zero_histograms_kernel`, which is `ZeroHistogramsImpl`,
        # the kernel they point at the FINAL FLAT histogram and never at the
        # scratch. It happened to cover the same cells here, because
        # `blocks_for` gives every feature `group_offset = 0` and
        # `group_size = total_folds` (`gpu_data/feature_blocks.mojo`), which
        # is what CatBoost itself produces on ONE DEVICE, so `device_offset`
        # is zero and the scratch is plain `[leaf][stat][binInBlock]`. The
        # two agree today and stop agreeing the moment `group_offset` is
        # nonzero, which is the moment a second device exists. Their call is
        # the whole-buffer one; this is now their call.
        #
        # AND IT IS A MEMSET, NOT A KERNEL. Their `ZeroBuffer` is
        # `cudaMemsetAsync` (`split_properties_helper.cpp:34-38`); this implementation
        # launched a grid-stride kernel for it, which measured ~1.3 ms per
        # level against `ctx.enqueue_memset`'s 0.2 ms for the same 3.26M
        # cells (64 GB/s). The memset covers the WHOLE scratch rather than
        # `block_cells` of it; that is their whole-buffer semantic exactly,
        # and the cells past `block_cells` are ones no kernel writes and the
        # bridge never reads.
        comptime _flush_is_fixed_point = deterministic_flush_for[
            TARGET_COLUMN, PIN_DETERMINISM
        ]()
        # DEVIATION 1906: a 64-lane column's one-byte blocks run the fused
        # 8-bit fixed-point kernel even under FAST (`greedy_one_byte_fixed_for`),
        # so their cells land in the accumulator exactly as the shared-Int32
        # arm's do, and the bridge must read it. Comptime False on every
        # 32-lane column.
        comptime _one_byte_fixed = greedy_one_byte_fixed_for[
            TARGET_COLUMN, HIST_BUILD_MODE == NUMERIC_IDENTICAL
        ]()
        var run_fixed_bridge = _flush_is_fixed_point

        comptime if (
            (hist2_smem_mode == HIST_SMEM_SHARED2_I32 or _one_byte_fixed)
            and not _flush_is_fixed_point
        ):
            if blk.policy == POLICY_ONE_BYTE:
                # DEVIATION 1947, AND IT IS A CORRECTNESS PAIRING, NOT A
                # COMMENT. The bridge must be set for exactly the blocks the
                # dispatch below sends to a FIXED-POINT kernel. On the
                # shared-Int32 columns that is every one-byte block at any
                # stat count. On a 64-lane FAST column it is the TWO-STAT
                # ones only: the fused arm is two-stat by construction, and
                # since 1947 a multi-stat block no longer raises, it falls
                # through to the ladder, which on this column is CatBoost's
                # warp-private FLOAT design and writes the scratch. Setting
                # the bridge for it would read an accumulator nothing wrote
                # and skip the memset the float atomics need. Before 1947
                # that shape refused, so the distinction could not arise.
                comptime if hist2_smem_mode == HIST_SMEM_SHARED2_I32:
                    run_fixed_bridge = True
                else:
                    if stat_count == 2:
                        run_fixed_bridge = True

        # A ONE-BYTE block on the i32 arms never touches the scratch any
        # more: its writebacks put single-block cells in the accumulator
        # too, and the fused writeback below reads the accumulator alone.
        # So the whole-buffer zero is SKIPPED for exactly those blocks --
        # their ZeroBuffer exists to give the float atomics a zeroed
        # destination, and there are none here.
        var scratch_dead = (
            run_fixed_bridge and blk.policy == POLICY_ONE_BYTE
        )
        if not scratch_dead:
            # lane fix-lossguide-fit (2026-11-15): THE ZERO COVERS THIS
            # BLOCK'S SPAN, NOT THE POOL. `block_hist` is allocated once per
            # fit at (pool leaf slots) x stat_count x (WIDEST block's folds)
            # (`TTreeWorkspace.block_cells`), so the whole-buffer zero cost
            # every binary / half-byte block, at every histogram build, the
            # one-byte block's width times the pool's slots: per build
            # 4 x slots x stat_count x W_widest bytes for a block whose
            # kernels touch slots x stat_count x W_block cells
            # (`block_cells` above: the kernels stride by `max_leaves`, and
            # `group_offset + group_size <= total_folds`). Their
            # `ZeroBuffer` is a whole-buffer memset of a scratch SIZED BY
            # THE BLOCK'S OWN MAPPING (`split_properties_helper.cpp:1157`),
            # which is this span; the cells past it are never written and
            # never read (the bridge and the writeback read
            # `n_live x stat_count x total_folds <= block_cells`). Cost
            # reasoning, no shape test: the saving is
            # 4 x slots x stat_count x (W_widest - W_block) bytes per
            # non-widest block per build, any width; nothing grows. Bits:
            # none (every cell a kernel reads holds the same zero).
            # The whole-buffer zero (the B arm
            # `-D MOJOLEARN_TREES_BLOCK_SCRATCH_FILL_OFF`) lost its A/B
            # 2026-11-18 (1.38-1.40x on lossguide istella fit) and is gone.
            # TOMBSTONE: MOJOLEARN_TREES_BLOCK_SCRATCH_FILL_OFF (DROPPED-slower: whole-buffer zero 1.38-1.40x on gbdt-lossguide istella fit, NV L40S 2026-11-18) deleted 2026-11-18 by lane/fb15-ab-verdicts; code recoverable at c989eb9222.
            # Restore: git apply experiments/removed/MOJOLEARN_TREES_BLOCK_SCRATCH_FILL_OFF.patch; record in docs/TOMBSTONES.md.
            var fill_cells = block_cells
            if fill_cells > len(block_hist):
                fill_cells = len(block_hist)
            if fill_cells > 0:
                var scratch_span = block_hist.create_sub_buffer[
                    DType.float32
                ](0, fill_cells)
                enqueue_fill(ctx, scratch_span, Float32(0.0))

        if blk.policy == POLICY_BINARY:
            # ================= DEVIATION 1947 =================
            # THE REFUSAL THAT STOOD HERE IS RETRACTED (2026-09-01).
            # DEVIATION 1910 excluded the binary and half-byte families from
            # 64-lane FAST columns and raised at this dispatch by name,
            # because `point_hist_half_byte_template.slice_offset` was read
            # as "32-lane by construction". It is not: `512 * (tid // 32)`
            # and `tid & 24` partition THREAD INDICES, disjointly, at any
            # hardware width. The defect was one constant -- `SLICE_LANES`
            # read the HARDWARE row, so `REDUCE_WIDTH` became 1024 while the
            # layout literal stayed 512 and stage 1 folded half the
            # histogram into slots stage 2 never reads. It reads
            # `replication_lanes_for` now, the comptime assert holds by
            # construction, and low-cardinality features histogram on a
            # 64-wide wavefront.
            #
            # WHAT IS ELIGIBLE WAS NOT WHAT WAS VERIFIED. Sub-byte blocks
            # first executed on 64-wide hardware on the MI325X on 2026-09-11
            # (identity_break `ties`, taxi, Istella-S under IDENTICAL), and
            # the fit moved between repeats (on the MI300X the binary arm
            # instead gave one wrong answer every time): the head/tail peel
            # gave the block a non-uniform count of threadgroup barriers.
            # DEVIATION 2600 fixed the peel, measured with and without it on
            # the MI300X; `checks/gbdt_sub_byte_identity_check.py` is the
            # gate.
            # ==================================================
            if depth == 0:
                ctx.enqueue_function[binary_hist_kernel](
                    blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                    blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                    Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line), Int32(base),
                    stats.unsafe_ptr(), Int32(n_rows),
                    p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                    block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                    Int32(max_leaves), Int32(stat_count),
                    grid_dim=(groups * replicas, n_live, stat_count),
                    block_dim=(BLOCK_SIZE, 1, 1),
                )
            else:
                # `ridx_stats` (DEVIATION 1902) on the gather arm.
                ctx.enqueue_function[
                    binary_hist_gather_kernel[ridx_stats]
                ](
                    blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                    blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                    Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line), Int32(base),
                    row_index.unsafe_ptr(),
                    stats.unsafe_ptr(), Int32(n_rows),
                    p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                    block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                    Int32(max_leaves), Int32(stat_count),
                    grid_dim=(groups * replicas, n_live, stat_count),
                    block_dim=(BLOCK_SIZE, 1, 1),
                )
        elif blk.policy == POLICY_HALF_BYTE:
            # The half-byte kernels now carry the same fixed-point Int32
            # flush the binary ones do, so replicated blocks sum their
            # partials through an integer atomic instead of overwriting each
            # other. That is what makes `* replicas` legal here: their
            # `numBlocks.x = ceil(fCount / GroupSize)` times
            # `CeilDivide(maxActiveBlocks, ...)` (`hist_half_byte.cu:81`).
            #
            # AND IT IS LEGAL ONLY WITH A BOUNDED `fixed_scale`. The integer
            # flush is exact, not forgiving: `Int32(val * fixed_scale)` wraps
            # silently once `fixed_scale` is too large for the cell. Turning
            # replication on here is what first made this path reachable from
            # `doc_parallel_boosting.fit`, which was passing zero for both
            # magnitudes -- see the WHY THIS EXISTS block there. A kernel
            # that only ever ran unreplicated hides its caller's scale bug.
            #
            # ============ THE `* replicas` WAS REMOVED AND IS BACK ============
            # It was taken out with the finding "our fixed-point Int32
            # stand-in for that atomic is WRONG in this kernel", citing the
            # depth-0 weight histogram coming back as -1.5e-08, -3.0e-08,
            # -4.5e-08, -6.0e-08 where it should read 550, 1104, 1651, 2237.
            #
            # THOSE FOUR NUMBERS ARE NOT NOISE AND THEY ARE NOT THIS KERNEL.
            # They are, to every digit given, -4, -8, -12, -16 divided by
            # 268,435,455:
            #
            #     -4  / 268435455 = -1.4901e-08
            #     -8  / 268435455 = -2.9802e-08
            #     -12 / 268435455 = -4.4703e-08
            #     -16 / 268435455 = -5.9605e-08
            #
            # 268,435,455 is `fixed_scale` when `mag` is 1.0, which is what
            # the old scale derivation returned for the `0.0, 0.0` that
            # `fit` was passing. At that scale `val * fixed_scale` is about
            # 3.7e10 for a 137-row partial, the conversion saturates at
            # INT32_MAX, and the FOUR active blocks of a 8,192-row partition
            # sum to 4 * 2147483647 = 8589934588, which as Int32 is exactly
            # -4. The prefix scan then walks it out to -8, -12, -16.
            #
            # So the kernel added its four partials correctly; the SCALE it
            # was handed was the largest the type admits. With
            # `choose_scale` bounding it by the sum of magnitudes, the
            # full-dataset sum maps to at most 2^28 - 1 and a partial is a
            # subset of it, so this cannot recur by construction.
            #
            # Measured with the bound in place: boosting 0.61 mse, better
            # than the 0.66 that stood before any of this landed.
            # `checks/replicated_half_byte_check.mojo` is the standing
            # cover for this arm; it compares a REPLICATED half-byte
            # histogram against a host tally and sabotages the scale on
            # purpose so it fails rather than passes if it stops reaching
            # the flush.
            # ==================================================================
            # DEVIATION 1947: same retraction as the binary branch above --
            # this family shares the accumulator template, whose 32 is a
            # logical partition of thread indices and always was.
            if depth == 0:
                ctx.enqueue_function[half_byte_hist_kernel](
                    blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                    blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                    Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line), Int32(base),
                    stats.unsafe_ptr(), Int32(n_rows),
                    p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                    block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                    Int32(max_leaves), Int32(stat_count),
                    grid_dim=(groups * replicas, n_live, stat_count),
                    block_dim=(BLOCK_SIZE, 1, 1),
                )
            else:
                # `ridx_stats` (DEVIATION 1902) on the gather arm.
                ctx.enqueue_function[
                    half_byte_hist_gather_kernel[ridx_stats]
                ](
                    blk.folds.unsafe_ptr(), blk.fold_off.unsafe_ptr(),
                    blk.grp_off.unsafe_ptr(), blk.grp_sz.unsafe_ptr(),
                    Int32(blk.n_features), cindex.unsafe_ptr(), Int32(line), Int32(base),
                    row_index.unsafe_ptr(),
                    stats.unsafe_ptr(), Int32(n_rows),
                    p_off.unsafe_ptr(), p_sz.unsafe_ptr(), ids.unsafe_ptr(),
                    block_hist.unsafe_ptr(), acc_i32.unsafe_ptr(), fixed_scale,
                    Int32(max_leaves), Int32(stat_count),
                    grid_dim=(groups * replicas, n_live, stat_count),
                    block_dim=(BLOCK_SIZE, 1, 1),
                )
        else:
            # THEIR maxBins LADDER, `ComputeHistOneByte`
            # (`hist_one_byte.cu:314-328`):
            #
            #     maxBins <= 32   HIST2_PASS(5)
            #     maxBins <= 64   HIST2_PASS(6)
            #     maxBins <= 128  HIST2_PASS(7)
            #     maxBins <= 255  PASS(8, numStats)
            #
            # Everything up to 128 bins -- their own GPU default border
            # count included -- runs the FUSED TWO-STAT `TPointHist2OneByte`
            # family; only 129-255 runs the one-stat `TPointHistOneByte`
            # PASS family. This dispatch routed ALL one-byte shapes through
            # the PASS family until 2026-08-19, a wrong-kernel-family misimplementation
            # of exactly the shape CONTRIBUTING.md (Algorithms and references) names: the implemented
            # kernel was faithful and their dispatch never sends
            # `maxBins <= 128` to it. `checks/hist2_check.mojo` covers
            # both families on the same input and fingerprints WHICH family
            # this dispatch launched.
            #
            # `bits` must MATCH the block's fold count in either family: it
            # decides the slot arithmetic and the skip value, so a width
            # wider than the data changes where bins land. A byte-level
            # probe established that for the PASS family (64-fold block at
            # 8 bits: 2 of 4 features wrong).
            # ============ DEVIATION 1906, NARROWED BY 1947 ============
            # WHAT STOOD HERE: "ON A 64-LANE COLUMN UNDER FAST THE LADDER
            # DOES NOT EXIST", every kernel it names being 32-lane by
            # construction, instantiating any of them a compile error by
            # design, and a multi-stat shape therefore REFUSING at runtime.
            # RETRACTED 2026-09-01. The ladder's `1024 * (tid // 32)` and
            # `hist2_slice_offset` partition THREAD INDICES into disjoint
            # groups of 32; `Reduce`'s stage 1 folds at a literal 1024 that
            # never moved. What was coupled to the wave was the constant
            # those files read for the striping, and it now reads
            # `replication_lanes_for`, the logical row. The ladder builds and
            # runs on a 64-lane column, exactly as it has always done under
            # IDENTICAL.
            #
            # SO THE ROW IS A PREFERENCE, NOT A REFUSAL. A 64-lane column
            # still ROUTES two-stat one-byte work to the fused 8-bit kernel:
            # one walk over the cindex instead of `stat_count`, Int32
            # atomics into one shared histogram, and no turn-taking float
            # adds -- which off 32-wide hardware would each cost a
            # threadgroup barrier (`sub_byte_lane_sync_for`). That is the
            # same judgement `pointwise_one_byte_fixed_for` makes for Apple,
            # on the same evidence. The A/B against a 64-lane ladder is
            # RUNNABLE for the first time and is OWED.
            #
            # MULTI-STAT NO LONGER REFUSES. The fused arm is two-stat by
            # construction, so a MultiClass shape falls through to the
            # ladder below, whose per-width dispatch is the same one every
            # 32-lane column takes. The test is runtime because the fused
            # arm's precondition is a runtime `stat_count`, and the ladder
            # is instantiated on both sides of it.
            # =========================================================
            # DEVIATIONS 2580 / 2581: with either compiled in, a two-stat
            # block on a fixed-point accumulator route takes the arms
            # launcher; every other shape keeps the dispatch below.
            comptime _arms_route = (
                (level_quant or group_width)
                and (
                    hist2_smem_mode == HIST_SMEM_SHARED2_I32
                    or _one_byte_fixed
                )
                and not ridx_stats
            )
            var take_arms = False
            comptime if _arms_route:
                take_arms = run_fixed_bridge and stat_count == 2
            if take_arms:
                comptime if _arms_route:
                    launch_one_byte_arms[
                        level_quant, group_width, _one_byte_fixed
                    ](
                        ctx, blk, b, width_plans, qstats, depth, n_live,
                        n_rows, stat_count, max_leaves, sm_count, line, base,
                        cindex, row_index, stats, p_off, p_sz, ids,
                        block_hist, acc_i32, fixed_scale,
                    )
            elif _one_byte_fixed and stat_count == 2:
                launch_hist2_8bit[ridx_stats](
                    ctx, blk, depth, n_live, n_rows, stat_count,
                    max_leaves, sm_count, line, base, cindex,
                    row_index, stats, p_off, p_sz, ids,
                    block_hist, acc_i32, fixed_scale,
                )
            else:
                if blk.max_folds <= 32:
                    launch_hist2_one_byte[5, hist2_smem_mode, ridx_stats](
                        ctx, blk, depth, n_live, n_rows, stat_count, max_leaves,
                        sm_count, line, base, cindex, row_index, stats, p_off,
                        p_sz, ids, block_hist, acc_i32, fixed_scale,
                    )
                elif blk.max_folds <= 64:
                    launch_hist2_one_byte[6, hist2_smem_mode, ridx_stats](
                        ctx, blk, depth, n_live, n_rows, stat_count, max_leaves,
                        sm_count, line, base, cindex, row_index, stats, p_off,
                        p_sz, ids, block_hist, acc_i32, fixed_scale,
                    )
                elif blk.max_folds <= 128:
                    launch_hist2_one_byte[7, hist2_smem_mode, ridx_stats](
                        ctx, blk, depth, n_live, n_rows, stat_count, max_leaves,
                        sm_count, line, base, cindex, row_index, stats, p_off,
                        p_sz, ids, block_hist, acc_i32, fixed_scale,
                    )
                else:

                    comptime if hist2_smem_mode == HIST_SMEM_SHARED2_I32:
                        # lane trees-hist-ideas idea 4 (default off):
                        # SymmetricTree two-stat blocks may take FG cindex
                        # columns per block by `wide_columns_for`'s cost
                        # rule; FG = 1 is the fused arm below, unchanged.
                        var took_wide = False
                        comptime if HIST_SYM_FEATURE_PARALLEL:
                            if stat_count == 2 and symmetric_policy:
                                var sym_fg = wide_columns_for(
                                    (Int(blk.n_features) + 3) // 4,
                                    n_live, sm_count,
                                )
                                if sym_fg == 4:
                                    launch_hist2_8bit_wide[2, 4, ridx_stats](
                                        ctx, blk, depth, n_live, n_rows,
                                        stat_count, max_leaves, sm_count,
                                        line, base, cindex, row_index, stats,
                                        p_off, p_sz, ids, acc_i32, fixed_scale,
                                    )
                                    took_wide = True
                                elif sym_fg == 2:
                                    launch_hist2_8bit_wide[2, 2, ridx_stats](
                                        ctx, blk, depth, n_live, n_rows,
                                        stat_count, max_leaves, sm_count,
                                        line, base, cindex, row_index, stats,
                                        p_off, p_sz, ids, acc_i32, fixed_scale,
                                    )
                                    took_wide = True
                        if took_wide:
                            pass
                        elif stat_count == 2:
                            # the fused two-stat 8-bit arm: one walk over the
                            # cindex where PASS(8) makes stat_count of them
                            # (its DEVIATION BLOCK carries the shared-memory
                            # arithmetic their ladder's fallback exists to
                            # avoid)
                            launch_hist2_8bit[ridx_stats](
                                ctx, blk, depth, n_live, n_rows, stat_count,
                                max_leaves, sm_count, line, base, cindex,
                                row_index, stats, p_off, p_sz, ids,
                                block_hist, acc_i32, fixed_scale,
                            )
                        else:
                            # Tried 2026-10-08 (MOJOLEARN_TREES_HIST_MULTISTAT = 4 | 8, run ge123e6f9): MultiClass one-byte histograms, one cindex
                            # walk per 4 or 8 stat planes (launch_hist2_8bit_wide[NS, 1]); NV/AMD gbdt-multiclass istella 1.04x/1.41x (4), 0.99x/1.31x (8),
                            # taxi 1.07x/1.11x (4), 1.11x/1.14x (8) SLOWER; accuracy and mlogloss SAME -> deleted. Recoverable at main 42d1e42c6.
                            # MultiClass carries 1 + (K-1) stat planes and the
                            # fused arm is two-stat by construction. When it
                            # landed (8010b2f) every caller WAS two-stat;
                            # MultiClass arrived later in another lane, and the
                            # first 254-border multiclass fit hit the fused
                            # arm's guard instead of a histogram. Multi-stat
                            # shapes take the PASS route, whose shared-Int32
                            # arm walks stat pairs on the z axis exactly as
                            # their ladder does.
                            launch_one_byte[8, hist2_smem_mode, ridx_stats](
                                ctx, blk, depth, n_live, n_rows, stat_count,
                                max_leaves, sm_count, line, base, cindex,
                                row_index, stats, p_off, p_sz, ids,
                                block_hist, acc_i32, fixed_scale,
                            )
                    else:
                        launch_one_byte[8, hist2_smem_mode, ridx_stats](
                            ctx, blk, depth, n_live, n_rows, stat_count,
                            max_leaves, sm_count, line, base, cindex,
                            row_index, stats, p_off, p_sz, ids, block_hist,
                            acc_i32, fixed_scale,
                        )

        # THE BRIDGE. Scatter this block's slice into the flat histogram the
        # score kernel reads. `skip_bridge` leaves the result in the
        # per-block layout so a probe can read what the KERNEL wrote rather
        # than what the bridge moved, which is the only way to tell a bad
        # accumulation from a bad scatter. Without it every policy after the first lands
        # on the previous one's cells.
        if skip_bridge:
            block_first_bin += blk.total_folds
            continue

        # The fixed-point accumulator is the twin of `block_hist`, so it is
        # converted HERE, per block, before the bridge scatters the block
        # into the flat histogram. Converting it into the flat histogram
        # instead skips the bridge entirely, which is only correct when one
        # block spans everything.
        #
        # AND IT DOES NOT RUN AT ALL UNDER `NUMERIC_FAST`. The FAST build
        # flushes through CatBoost's float atomic and never writes
        # `acc_i32`, so this kernel would read 3.26M zeros and store
        # nothing -- measured at ~7 ms/tree of pure reading, with no
        # CatBoost counterpart (their words in its own docstring). The
        # branch is comptime, same truth the kernels' flush branches read,
        # so the IDENTICAL build keeps the conversion and the FAST build
        # never launches it.
        # The bridge is FUSED into the writeback below when it would have
        # run: `write_reduces_from_fixed_kernel` reads the accumulator
        # directly, converts with the identical expression, and zeroes it
        # -- one cell pass and one launch fewer per block per level, and
        # the float block scratch is not touched at all on this arm. See
        # its DEVIATION BLOCK for why the bits cannot move.

        # ============ THEIR `ReduceScatter` HAS NO COUNTERPART HERE ========
        # Between the histogram kernel and this writeback CatBoost runs
        #
        #     auto reducedMapping =
        #         ComputeByBlocksHelper.ReducedBlockHistogramsMapping(
        #             blockId, leavesCount, statsCount);
        #     ReduceScatter(blockHistograms, reducedMapping, false, streamId);
        #
        # (`split_properties_helper.cpp:1217-1221`). It is an INTER-DEVICE
        # all-reduce over a stripe mapping: each GPU built the histogram for
        # its own stripe of rows, and this sums the partials across GPUs and
        # scatters the result so each device owns a slice of bin-features.
        # `BlockHistogramsMapping` is the before-reduce shape and
        # `ReducedBlockHistogramsMapping` the after-reduce one
        # (`compute_by_blocks_helper.h:74-85`).
        #
        # Ours does nothing here, and that is theirs too on one device:
        #
        #     if (devCount == 1) { return *this; }
        #
        # (`cuda_lib/cuda_buffer_helpers/reduce_scatter.h:460-462`, inside
        # `TReducer::operator()`). This implementation is single device, so the call
        # would return immediately and the before-reduce and after-reduce
        # mappings are the same buffer. Multi-device is the point at which
        # this becomes a real gap, not a no-op, and it is where the implementation
        # would need `TReducer` from `gpu_lib`.
        # ==================================================================
        if scratch_dead:
            ctx.enqueue_function[write_reduces_from_fixed_kernel[False]](
                Int32(block_first_bin),
                Int32(blk.total_folds),
                ids.unsafe_ptr(),
                acc_i32.unsafe_ptr(),
                block_hist.unsafe_ptr(),
                fixed_scale,
                Int32(hist_cells_per_leaf),
                hist.unsafe_ptr(),
                grid_dim=(
                    (blk.total_folds + 127) // 128, n_live, stat_count
                ),
                block_dim=(128, 1, 1),
            )
        elif run_fixed_bridge:
            ctx.enqueue_function[write_reduces_from_fixed_kernel[True]](
                Int32(block_first_bin),
                Int32(blk.total_folds),
                ids.unsafe_ptr(),
                acc_i32.unsafe_ptr(),
                block_hist.unsafe_ptr(),
                fixed_scale,
                Int32(hist_cells_per_leaf),
                hist.unsafe_ptr(),
                grid_dim=(
                    (blk.total_folds + 127) // 128, n_live, stat_count
                ),
                block_dim=(128, 1, 1),
            )
        else:
            ctx.enqueue_function[write_reduces_histograms_kernel](
                Int32(block_first_bin),
                Int32(blk.total_folds),
                ids.unsafe_ptr(),
                block_hist.unsafe_ptr(),
                Int32(hist_cells_per_leaf),
                hist.unsafe_ptr(),
                grid_dim=(
                    (blk.total_folds + 127) // 128, n_live, stat_count
                ),
                block_dim=(128, 1, 1),
            )
        block_first_bin += blk.total_folds


@fieldwise_init
struct SplitChoice(Copyable, Movable):
    """A winning bin-feature, resolved back to (feature, bin).

    The score kernel returns an index into the FLAT histogram, which spans
    every policy. Turning that into a split needs the owning feature and the
    bin within it, which `first_fold_index` makes an O(features) host walk.
    CatBoost does the same resolution on the host (`ToSplit` in
    `greedy_search_helper.cpp`).
    """

    var bin_feature: Int
    var feature: Int
    var bin: Int


def resolve_split(
    layout: CompressedIndexLayout, bin_feature: Int
) raises -> SplitChoice:
    """Which feature owns this bin-feature, and which of its bins is it.

    O(features) on the host, which is the right side of the boundary: it
    scales with the TREE's feature count, never with rows. See
    archive/reference/HOST_AND_DEVICE.md.
    """
    for i in range(len(layout.features)):  # small-loop(features: layout feature descriptors): metadata lookup of the winning feature
        ref f = layout.features[i]
        if f.folds == 0:
            continue
        var lo = Int(f.first_fold_index)
        var hi = lo + Int(f.folds)
        if bin_feature >= lo and bin_feature < hi:
            return SplitChoice(bin_feature, i, bin_feature - lo)
    raise Error(
        "bin-feature "
        + String(bin_feature)
        + " belongs to no feature; the histogram and the layout disagree"
    )


def acc_i32_is_live[hist2_smem_mode: Int]() -> Bool:
    """DEVIATION 1892: whether ANY kernel of a block driver at this
    shared-memory mode can touch the fixed-point accumulator.

    ONE RULE, DELEGATED, for the same reason `deterministic_flush_for`
    delegates to `column_has_float_atomics`: two expressions of one rule
    is how a rule drifts. The accumulator is written exactly when

    * the FLUSH is fixed point (`deterministic_flush_for`: `IDENTICAL`
      everywhere, and `FAST` on a column without float atomics), OR
    * the `hist2` one-byte family runs the shared-Int32 slice
      (`HIST_SMEM_SHARED2_I32`), whose writebacks land single-block
      cells in the accumulator EVEN UNDER `FAST` -- the
      `run_fixed_bridge` arm at the histogram launcher, and the reason
      the gate cannot be a bare mode test, OR
    * a 64-lane column routes every one-byte width through the fused
      8-bit fixed-point kernel (`greedy_one_byte_fixed_for`,
      DEVIATION 1906), whose writebacks land in the accumulator the
      same way -- the third writer, same rule, same delegation.

    When this is False the buffer is allocated at ONE cell and never
    memset: every consumer either only forwards the pointer (the
    histogram kernels' accumulator branch is comptime-dead) or is itself
    gated on the same truth (the fused writeback's `run_fixed_bridge` /
    `scratch_dead` arms, `fixed_to_float_kernel` in `run_tree`). When it
    is True nothing changes byte for byte.
    """
    return (
        deterministic_flush_for[
            TARGET_COLUMN, PIN_DETERMINISM
        ]()
        or hist2_smem_mode == HIST_SMEM_SHARED2_I32
        or greedy_one_byte_fixed_for[
            TARGET_COLUMN, HIST_BUILD_MODE == NUMERIC_IDENTICAL
        ]()
    )


# DEVIATION 2710:
# the synchronized tensor driver's accumulator liveness. Both tensor entries
# (`run_sequential_two_level_feature_freq_tree`,
# `run_bounded_synchronized_tensor_tree`) constructed their
# `TSynchronizedSymmetricLevelState` with a literal `False`, so under
# `NUMERIC_IDENTICAL`, where the flush is fixed point everywhere and
# `acc_i32_is_live` is True, the workspace allocated the Int32 accumulator
# at ONE cell and never zeroed it while every histogram kernel wrote its
# `(leaf, stat, bin)` cells into it and `write_reduces_from_fixed_kernel`
# read them back. The level winner then depended on whatever the device
# allocator had placed after those four bytes, which is different on each
# vendor (identity_break `gbdt-feature-freq`, 2026-09-13: Apple, NVIDIA
# and AMD gave three answers on eight of nine fixtures while every other
# GBDT lane was IDENTICAL) and can move on one box under allocator
# pressure (the lone MOVED `base` cell on the M4). The rule is the
# baseline's own (`acc_i32_is_live`), delegated rather than restated; the
# define keeps the literal selectable for the A/B.
# TOMBSTONE: MOJOLEARN_2710_TENSOR_ACC_DEAD (the shipped literal False of a fixed defect; no runner builds it) deleted 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_2710_TENSOR_ACC_DEAD.purge-trees.patch


def tensor_acc_live_for[hist2_smem_mode: Int]() -> Bool:
    """DEVIATION 2710: the tensor driver's accumulator liveness, the
    baseline's rule."""
    return acc_i32_is_live[hist2_smem_mode]()


struct TTreeWorkspace(Movable):
    """The three large planes a tree grows in, owned by the FIT.

    ================= DEVIATION BLOCK =================
    CatBoost does not allocate per tree and neither should this. Their
    `TCudaManager` hands every buffer out of a per-device memory pool
    (`cuda_lib/memory_pool.h`), so `CreateInitialSubsets`
    (`split_properties_helper.cpp:1040-1080`) reuses the same device
    memory for tree 2 that tree 1 gave back. This implementation dropped the pool
    layer (`archive/reference/gbdt/`gbdt/NOT_IMPLEMENTED.tsv``) and called
    `enqueue_create_buffer` directly, which meant a fresh allocation of
    every plane for EVERY tree.

    MEASURED, 50k rows x 100 features x 254 borders, depth 6: the setup
    before the first level cost **4.69 ms of a 12.3 ms tree**, and
    allocating these three planes alone (2 x 13 MB plus the block
    scratch) was **1.9 ms** of it. The memsets that follow are 0.5 ms and
    are kept -- their `FillBuffer` in `CreateInitialSubsets` is real work,
    not allocation.

    This is a POOL OF ONE, which is all a single-device, single-stream
    implementation needs: `fit` holds the list across trees, and a tree reuses the
    planes when they are big enough and rebuilds them when they are not.
    An empty list means "no pool", which is what every existing caller
    passes and which restores the old allocate-per-call behaviour exactly.
    ===================================================
    """

    var hist: DeviceBuffer[DType.float32]
    var acc_i32: DeviceBuffer[DType.int32]
    var block_hist: DeviceBuffer[DType.float32]
    var hist_cells: Int
    var block_cells: Int
    # DEVIATION 1892: whether `acc_i32` was sized for real use
    # (`hist_cells`) or is the float arm's one-cell placeholder. Part of
    # the pool KEY: a pool built by a driver whose gate is off must not
    # be reused by one whose gate is on.
    var acc_live_key: Bool
    # ---- the rest of the per-tree setup, hoisted 2026-08-21 ----
    # Everything below is sized by the DATASET SHAPE and either holds
    # layout-derived constants (filled once here, kernels only read) or is
    # scratch every level rewrites before reading. Re-creating it per tree
    # was measured as a covtype-scale floor term: ~20 buffer creations,
    # fifteen constant uploads and one drain per tree, none of which
    # depends on the tree.
    var n_rows_key: Int
    var stat_count_key: Int
    var max_leaves_key: Int
    var n_features_key: Int
    var hist_cells_per_leaf_key: Int
    # ================= DEVIATION 2007a =================
    # NOT a pool key: the device's SM count, cached here because ONE
    # `ctx.get_attribute` costs 1.26 ms on this Metal device (measured,
    # 100 calls in 126 ms -- the threading note in
    # `gpu_util/partitions_reduce.mojo` and `kernel/split_points.mojo`
    # carry the same price). Their `TArchProps::SMCount()` is a CACHED
    # static read once at init; this implementation's drivers were re-querying it
    # ONCE PER TREE. `__init__` already made this exact query for chunk
    # sizing, so the field costs nothing new; a machine constant within a
    # process, so every reader gets the identical integer the per-tree
    # query returned. Bit-inert by construction. The workspace is bound
    # to the `ctx` it was built on (its buffers already are), which is
    # the same context every driver call hands back with the pool.
    # ====================================================
    var sm_count: Int
    var dblocks: List[DeviceBlock]
    var p_off: DeviceBuffer[DType.uint32]
    var p_sz: DeviceBuffer[DType.uint32]
    var hp_off: DeviceBuffer[DType.uint32]
    var hp_sz: DeviceBuffer[DType.uint32]
    var h_off: HostBuffer[DType.uint32]
    var h_sz: HostBuffer[DType.uint32]
    var part_stats: DeviceBuffer[DType.float32]
    var stat_partials: DeviceBuffer[DType.float32]
    var flags: DeviceBuffer[DType.uint8]
    var seq: DeviceBuffer[DType.uint32]
    var gmap: DeviceBuffer[DType.uint32]
    var sflags: DeviceBuffer[DType.uint8]
    var new_index: DeviceBuffer[DType.uint32]
    var new_stats: DeviceBuffer[DType.float32]
    var chunk_zeros: DeviceBuffer[DType.uint32]
    var chunk_offsets: DeviceBuffer[DType.uint32]
    var leaf_zeros: DeviceBuffer[DType.uint32]
    var ids_c: DeviceBuffer[DType.uint32]
    var zero_ids: DeviceBuffer[DType.uint32]
    var h_zero_ids: HostBuffer[DType.uint32]
    var dense_ids: DeviceBuffer[DType.uint32]
    var leaf_values: DeviceBuffer[DType.float32]
    var h_leaf_values: HostBuffer[DType.float32]
    var ids_compute: DeviceBuffer[DType.uint32]
    var h_ids_compute: HostBuffer[DType.uint32]
    var sub_from: DeviceBuffer[DType.uint32]
    var sub_what: DeviceBuffer[DType.uint32]
    var h_sub_from: HostBuffer[DType.uint32]
    var h_sub_what: HostBuffer[DType.uint32]
    var skip: DeviceBuffer[DType.uint8]
    var out_score: DeviceBuffer[DType.float32]
    var out_bin: DeviceBuffer[DType.uint32]
    var winners_score: DeviceBuffer[DType.float32]
    # DEVIATION 2002: `winners_bf`/`h_wbf` carry ONE EXTRA SLOT past the
    # `max_depth` winner records -- the dead-device canary word, written
    # by a one-thread kernel enqueued after the tree's last launch and
    # read back by the drain copy the winners already ride. See the leg-1
    # banner in `run_tree_layout_traced` and `xtrees/common/device_liveness.mojo`.
    var winners_bf: DeviceBuffer[DType.uint32]
    var h_wsc: HostBuffer[DType.float32]
    var h_wbf: HostBuffer[DType.uint32]
    # lane cpu3-gbdt-a: one word for the device leaf-size folds (the
    # root-coverage sum, the live-row count) and its host landing slot
    var cover_dev: DeviceBuffer[DType.uint32]
    var h_cover: HostBuffer[DType.uint32]
    # DEVIATION 2002: the per-tree canary nonce. Counts up once per
    # `run_tree_layout_traced` call on this pool, so a previous tree's
    # leftover canary word can never satisfy the current tree's check
    # when the device has stopped executing kernels.
    var canary_nonce: UInt32
    var sp_feats: DeviceBuffer[DType.uint8]
    var sp_feats_h: HostBuffer[DType.uint8]
    var sp_bins: DeviceBuffer[DType.uint32]
    var sp_bins_h: HostBuffer[DType.uint32]
    var flat_first: DeviceBuffer[DType.uint32]
    var flat_folds: DeviceBuffer[DType.uint32]
    var flat_one_hot: DeviceBuffer[DType.uint8]
    var bff: DeviceBuffer[DType.uint32]
    var ffw: DeviceBuffer[DType.float32]
    var bfr_off: DeviceBuffer[DType.uint32]
    var bfr_mask: DeviceBuffer[DType.uint32]
    var bfr_shift: DeviceBuffer[DType.uint32]
    var bfr_first: DeviceBuffer[DType.uint32]
    var bfr_folds: DeviceBuffer[DType.uint32]
    var bfr_oh: DeviceBuffer[DType.uint8]
    var bfr_bin: DeviceBuffer[DType.uint32]
    var scale_dev: DeviceBuffer[DType.float32]
    var h_scale: HostBuffer[DType.float32]
    # DEVIATION 2580: the level's Int32 stat plane (one cell unless the
    # arm is compiled in). DEVIATION 2581: the layout's width plans (empty
    # unless the arm is compiled in).
    var qstats: DeviceBuffer[DType.int32]
    var width_plans: List[OneByteWidthPlan]

    def __init__(
        out self,
        ctx: DeviceContext,
        layout: CompressedIndexLayout,
        blocks: List[PolicyBlock],
        n_rows: Int,
        stat_count: Int,
        max_depth: Int,
        # DEVIATION 1892: the caller's `acc_i32_is_live[...]()` verdict --
        # a comptime truth at every construction site, passed as a value
        # because the workspace itself has no shared-memory mode
        acc_live: Bool,
        # gbdt-per-node-regression (2026-11-14): the leaf slots the caller
        # addresses. 0 keeps the symmetric pool's `1 << max_depth`. The
        # Lossguide grower passes its leaf capacity: its slot ids never reach
        # past it, and at max_depth 16 the depth-sized pool was 65,536 slots
        # (128x the capacity of a 256-leaf fit) that the grower zeroed whole
        # every tree.
        leaf_slots: Int = 0,
    ) raises:
        var max_leaves = leaf_slots if leaf_slots > 0 else (1 << max_depth)
        var n_features = len(layout.features)
        var hist_cells_per_leaf = layout.hist_cells
        # NO ZERO-LENGTH PLANE (lane fx-gbdt-constcol, 2026-11-20). A layout
        # whose features all have zero folds has `hist_cells == 0`, and
        # every plane below sized by the cell count was a zero-length device
        # buffer. The level's no-winner fallback reads flat bin-feature 0 of
        # the seven `bfr_*` tables with 4-byte loads whatever the cell count
        # (`sym_resolve_split_count_kernel`, `resolve_and_pack_kernel`), so
        # on such a layout it loaded from the address of a zero-length
        # allocation: CUDA_ERROR_MISALIGNED_ADDRESS at the tree's drain
        # (nvc1-0007, one constant column). The capacity is the cell count,
        # at least one; `refresh_layout_metadata` writes the zero descriptor
        # into that one cell, which is what the host column's fallback reads
        # (`layout.features[0]` of a zero-fold feature). The cell COUNT the
        # kernels are given stays `hist_cells_per_leaf`, 0: nothing is
        # scanned, scored or copied for the spare cell.
        var cell_capacity = hist_cells_per_leaf
        if cell_capacity < 1:
            cell_capacity = 1
        var hist_cells = max_leaves * stat_count * cell_capacity
        var widest_block = 1
        for b in range(len(blocks)):  # small-loop(blocks: policy blocks, at most 3): workspace capacity from fold counts
            var tf = 0
            for k in range(blocks[b].count()):  # small-loop(count: block feature fold counts, once per layout): workspace capacity from metadata
                tf += Int(blocks[b].folds[k])
            if tf > widest_block:
                widest_block = tf
        var block_cells = max_leaves * stat_count * widest_block
        var argmax_blocks = sym_argmax_blocks_for(hist_cells_per_leaf)
        var sm_count = device_multiprocessor_count(ctx)
        var stat_chunks = (n_rows + STATS_BLOCK - 1) // STATS_BLOCK
        var machine_chunks = partition_stats_chunks(sm_count, stat_count)
        if machine_chunks > stat_chunks:
            stat_chunks = machine_chunks
        var max_chunks = (n_rows + PARTITION_BLOCK - 1) // PARTITION_BLOCK

        self.n_rows_key = n_rows
        self.stat_count_key = stat_count
        self.max_leaves_key = max_leaves
        self.n_features_key = n_features
        self.hist_cells_per_leaf_key = hist_cells_per_leaf
        # DEVIATION 2007a: the one query, kept for the fit's lifetime.
        self.sm_count = sm_count
        self.hist_cells = hist_cells
        self.block_cells = block_cells
        self.acc_live_key = acc_live
        self.hist = ctx.enqueue_create_buffer[DType.float32](hist_cells)
        # DEVIATION 1892: one placeholder cell when no kernel can touch it
        self.acc_i32 = ctx.enqueue_create_buffer[DType.int32](
            hist_cells if acc_live else 1
        )
        self.block_hist = ctx.enqueue_create_buffer[DType.float32](
            block_cells
        )
        self.p_off = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.p_sz = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.hp_off = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.hp_sz = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.h_off = ctx.enqueue_create_host_buffer[DType.uint32](max_leaves)
        self.h_sz = ctx.enqueue_create_host_buffer[DType.uint32](max_leaves)
        self.part_stats = ctx.enqueue_create_buffer[DType.float32](
            max_leaves * stat_count
        )
        self.stat_partials = ctx.enqueue_create_buffer[DType.float32](
            max_leaves * stat_count * stat_chunks
        )
        self.flags = ctx.enqueue_create_buffer[DType.uint8](n_rows)
        self.seq = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        self.gmap = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        self.sflags = ctx.enqueue_create_buffer[DType.uint8](n_rows)
        self.new_index = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        self.new_stats = ctx.enqueue_create_buffer[DType.float32](
            stat_count * n_rows
        )
        self.chunk_zeros = ctx.enqueue_create_buffer[DType.uint32](
            max_leaves * max_chunks
        )
        self.chunk_offsets = ctx.enqueue_create_buffer[DType.uint32](
            max_leaves * max_chunks
        )
        self.leaf_zeros = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.ids_c = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.zero_ids = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.h_zero_ids = ctx.enqueue_create_host_buffer[DType.uint32](
            max_leaves
        )
        self.dense_ids = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.leaf_values = ctx.enqueue_create_buffer[DType.float32](
            max_leaves
        )
        self.h_leaf_values = ctx.enqueue_create_host_buffer[DType.float32](
            max_leaves
        )
        self.ids_compute = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.h_ids_compute = ctx.enqueue_create_host_buffer[DType.uint32](
            max_leaves
        )
        self.sub_from = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.sub_what = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.h_sub_from = ctx.enqueue_create_host_buffer[DType.uint32](
            max_leaves
        )
        self.h_sub_what = ctx.enqueue_create_host_buffer[DType.uint32](
            max_leaves
        )
        self.skip = ctx.enqueue_create_buffer[DType.uint8](
            cell_capacity
        )
        self.out_score = ctx.enqueue_create_buffer[DType.float32](
            argmax_blocks
        )
        self.out_bin = ctx.enqueue_create_buffer[DType.uint32](argmax_blocks)
        self.winners_score = ctx.enqueue_create_buffer[DType.float32](
            max_depth
        )
        # DEVIATION 2002: `+ 1` is the canary slot (index `max_depth`),
        # see the field's comment. `winners_score`/`h_wsc` stay at
        # `max_depth`: one witness slot is enough, and it lives on the
        # buffer the gate walk consumes.
        self.winners_bf = ctx.enqueue_create_buffer[DType.uint32](
            max_depth + 1
        )
        self.h_wsc = ctx.enqueue_create_host_buffer[DType.float32](max_depth)
        self.h_wbf = ctx.enqueue_create_host_buffer[DType.uint32](
            max_depth + 1
        )
        self.cover_dev = ctx.enqueue_create_buffer[DType.uint32](1)
        self.h_cover = ctx.enqueue_create_host_buffer[DType.uint32](1)
        self.canary_nonce = UInt32(0)
        var built_f = make_split_features_buffers(ctx, max_leaves)
        self.sp_feats = built_f[0]
        self.sp_feats_h = built_f[1]
        self.sp_bins = ctx.enqueue_create_buffer[DType.uint32](max_leaves)
        self.sp_bins_h = ctx.enqueue_create_host_buffer[DType.uint32](
            max_leaves
        )
        self.flat_first = ctx.enqueue_create_buffer[DType.uint32](n_features)
        self.flat_folds = ctx.enqueue_create_buffer[DType.uint32](n_features)
        self.flat_one_hot = ctx.enqueue_create_buffer[DType.uint8](
            n_features
        )
        self.bff = ctx.enqueue_create_buffer[DType.uint32](
            cell_capacity
        )
        self.ffw = ctx.enqueue_create_buffer[DType.float32](n_features)
        self.bfr_off = ctx.enqueue_create_buffer[DType.uint32](
            cell_capacity
        )
        self.bfr_mask = ctx.enqueue_create_buffer[DType.uint32](
            cell_capacity
        )
        self.bfr_shift = ctx.enqueue_create_buffer[DType.uint32](
            cell_capacity
        )
        self.bfr_first = ctx.enqueue_create_buffer[DType.uint32](
            cell_capacity
        )
        self.bfr_folds = ctx.enqueue_create_buffer[DType.uint32](
            cell_capacity
        )
        self.bfr_oh = ctx.enqueue_create_buffer[DType.uint8](
            cell_capacity
        )
        self.bfr_bin = ctx.enqueue_create_buffer[DType.uint32](
            cell_capacity
        )
        self.scale_dev = ctx.enqueue_create_buffer[DType.float32](1)
        self.h_scale = ctx.enqueue_create_host_buffer[DType.float32](1)
        self.dblocks = List[DeviceBlock]()
        self.qstats = ctx.enqueue_create_buffer[DType.int32](
            1
        )
        self.width_plans = List[OneByteWidthPlan]()
        self.refresh_layout_metadata(ctx, layout, blocks)

    def refresh_sampled_layout(
        mut self, ctx: DeviceContext, layout: CompressedIndexLayout,
    ) raises -> Bool:
        """Reuse arenas only for exactly compatible sampled block shapes.

        Feature IDs and packed offsets may change; every derived metadata
        plane is rewritten below. Different histogram capacities or policy
        shapes retain the established constructor/rebuild path.
        """
        if len(layout.features) != self.n_features_key or layout.hist_cells != self.hist_cells_per_leaf_key:
            return False
        var blocks = blocks_for(layout,self.n_rows_key)
        if len(blocks) != len(self.dblocks):
            return False
        for b in range(len(blocks)):  # small-loop(blocks: policy blocks, at most 3): arena shape compatibility test only
            ref current = self.dblocks[b]
            ref desired = blocks[b]
            var total = 0
            var widest = 0
            for i in range(len(desired.folds)):  # small-loop(folds: block feature fold counts, once per layout): arena shape compatibility test only
                total += Int(desired.folds[i])
                widest = max(widest,Int(desired.folds[i]))
            if current.policy != desired.policy or current.n_features != desired.count() or current.total_folds != total or current.max_folds != widest:
                return False
        self.refresh_layout_metadata(ctx,layout,blocks)
        return True

    def refresh_layout_metadata(
        mut self, ctx: DeviceContext, layout: CompressedIndexLayout,
        blocks: List[PolicyBlock],
    ) raises:
        """Shared constructor/sampled-tree descriptor and constant fills.

        Large row/histogram arenas and the device-attribute query remain
        fit-owned when refresh_sampled_layout verifies compatible capacity.
        """
        var n_rows = self.n_rows_key
        var n_features = self.n_features_key
        var max_leaves = self.max_leaves_key
        var hist_cells_per_leaf = self.hist_cells_per_leaf_key
        # the constructor's capacity: one spare cell on a layout without
        # cells, holding the zero descriptor (see `__init__`)
        var cell_capacity = hist_cells_per_leaf
        if cell_capacity < 1:
            cell_capacity = 1
        self.dblocks = upload_blocks(ctx, blocks)
        comptime if SYM_GROUP_WIDTH_2581:
            self.width_plans = upload_width_plans(ctx, blocks)
        if getenv("MOJOLEARN_GBDT_PATH") == "1":
            print(sym_arms_path_line(blocks))

        # ---- constant fills: staged locally, settled by the one drain ----
        var h_dense = ctx.enqueue_create_host_buffer[DType.uint32](max_leaves)
        for i in range(max_leaves):
            h_dense.unsafe_ptr().unsafe_store(i, UInt32(i))
        ctx.enqueue_copy(dst_buf=self.dense_ids, src_ptr=h_dense.unsafe_ptr())
        # a second copy of the dense sequence: the blind level plan
        # (DEVIATION 94) passes an id list and the dense list to the same
        # call, and the exclusivity checker refuses one buffer twice
        ctx.enqueue_copy(
            dst_buf=self.ids_compute, src_ptr=h_dense.unsafe_ptr()
        )
        # ...and a third: the static plan (depth 0, or subtraction off)
        # needs an id list DISTINCT from `dense_ids` for the same reason
        ctx.enqueue_copy(dst_buf=self.zero_ids, src_ptr=h_dense.unsafe_ptr())
        var hsk = ctx.enqueue_create_host_buffer[DType.uint8](
            cell_capacity
        )
        for i in range(cell_capacity):
            hsk.unsafe_ptr().unsafe_store(i, UInt8(0))
        ctx.enqueue_copy(dst_buf=self.skip, src_ptr=hsk.unsafe_ptr())
        var hff = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
        var hfd = ctx.enqueue_create_host_buffer[DType.uint32](n_features)
        var hfoh = ctx.enqueue_create_host_buffer[DType.uint8](n_features)
        for i in range(n_features):
            hff.unsafe_ptr().unsafe_store(
                i, layout.features[i].first_fold_index
            )
            hfd.unsafe_ptr().unsafe_store(i, layout.features[i].folds)
            hfoh.unsafe_ptr().unsafe_store(
                i,
                UInt8(1) if layout.features[i].one_hot_feature else UInt8(0),
            )
        ctx.enqueue_copy(dst_buf=self.flat_first, src_ptr=hff.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.flat_folds, src_ptr=hfd.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.flat_one_hot, src_ptr=hfoh.unsafe_ptr())
        var hbf = ctx.enqueue_create_host_buffer[DType.uint32](
            cell_capacity
        )
        var hfw = ctx.enqueue_create_host_buffer[DType.float32](n_features)
        for f in range(n_features):
            ref lf = layout.features[f]
            for b in range(Int(lf.folds)):
                hbf.unsafe_ptr().unsafe_store(
                    Int(lf.first_fold_index) + b, UInt32(f)
                )
        for f in range(n_features):
            hfw.unsafe_ptr().unsafe_store(f, Float32(1.0))
        if hist_cells_per_leaf == 0:
            hbf.unsafe_ptr().unsafe_store(0, UInt32(0))
        ctx.enqueue_copy(dst_buf=self.bff, src_ptr=hbf.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.ffw, src_ptr=hfw.unsafe_ptr())
        var hbr1 = ctx.enqueue_create_host_buffer[DType.uint32](
            cell_capacity
        )
        var hbr2 = ctx.enqueue_create_host_buffer[DType.uint32](
            cell_capacity
        )
        var hbr3 = ctx.enqueue_create_host_buffer[DType.uint32](
            cell_capacity
        )
        var hbr4 = ctx.enqueue_create_host_buffer[DType.uint32](
            cell_capacity
        )
        var hbr5 = ctx.enqueue_create_host_buffer[DType.uint32](
            cell_capacity
        )
        var hbr6 = ctx.enqueue_create_host_buffer[DType.uint8](
            cell_capacity
        )
        var hbr7 = ctx.enqueue_create_host_buffer[DType.uint32](
            cell_capacity
        )
        for f in range(n_features):
            ref tf2 = layout.features[f]
            for b in range(Int(tf2.folds)):
                var bfx = Int(tf2.first_fold_index) + b
                hbr1.unsafe_ptr().unsafe_store(
                    bfx, tf2.offset * UInt32(n_rows)
                )
                hbr2.unsafe_ptr().unsafe_store(bfx, tf2.mask)
                hbr3.unsafe_ptr().unsafe_store(bfx, tf2.shift)
                hbr4.unsafe_ptr().unsafe_store(bfx, tf2.first_fold_index)
                hbr5.unsafe_ptr().unsafe_store(bfx, tf2.folds)
                hbr6.unsafe_ptr().unsafe_store(
                    bfx, UInt8(1) if tf2.one_hot_feature else UInt8(0)
                )
                hbr7.unsafe_ptr().unsafe_store(bfx, UInt32(b))
        if hist_cells_per_leaf == 0:
            # no feature owns a cell: the spare cell is the zero descriptor
            # (column 0, mask 0, shift 0, bin 0, ordered), so a level with
            # no candidate sends every row left without reading a feature
            hbr1.unsafe_ptr().unsafe_store(0, UInt32(0))
            hbr2.unsafe_ptr().unsafe_store(0, UInt32(0))
            hbr3.unsafe_ptr().unsafe_store(0, UInt32(0))
            hbr4.unsafe_ptr().unsafe_store(0, UInt32(0))
            hbr5.unsafe_ptr().unsafe_store(0, UInt32(0))
            hbr6.unsafe_ptr().unsafe_store(0, UInt8(0))
            hbr7.unsafe_ptr().unsafe_store(0, UInt32(0))
        ctx.enqueue_copy(dst_buf=self.bfr_off, src_ptr=hbr1.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.bfr_mask, src_ptr=hbr2.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.bfr_shift, src_ptr=hbr3.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.bfr_first, src_ptr=hbr4.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.bfr_folds, src_ptr=hbr5.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.bfr_oh, src_ptr=hbr6.unsafe_ptr())
        ctx.enqueue_copy(dst_buf=self.bfr_bin, src_ptr=hbr7.unsafe_ptr())
        ctx.synchronize()
        # past the drain, every staging buffer this ctor enqueued from:
        # their last uses were the enqueues above, which freed them under
        # queued copies (the step-33 race class -- freed host pages can
        # be reused before the queue drains, and the ctor allocates
        # between enqueue and drain).
        #
        # DEVIATION 134f: under `-D MOJOLEARN_134_CONTROL=1` these
        # fourteen holds COMPILE OUT and each stager's lifetime ends at
        # its enqueue again -- the pre-a4aee262 ctor, the greedy
        # positive control. REQUIRED-RED; the full banner is at the
        # comptime's definition.
        comptime if not SOAK_134_CONTROL:
            _ = h_dense^
            _ = hsk^
            _ = hff^
            _ = hfd^
            _ = hfoh^
            _ = hbf^
            _ = hfw^
            _ = hbr1^
            _ = hbr2^
            _ = hbr3^
            _ = hbr4^
            _ = hbr5^
            _ = hbr6^
            _ = hbr7^


def _sym_dd2(n: Int) -> String:
    """Two zero-padded digits, for depth components of trace tags."""
    if n < 10:
        return String("0") + String(n)
    return String(n)


def accept_symmetric_level_winner(
    layout: CompressedIndexLayout,
    best_score: Float32,
    best_bin_u: UInt32,
    hist_cells_per_leaf: Int,
    level: Int,
    live_leaves: Int,
    mut out_splits: List[TBinarySplit],
) raises -> Bool:
    """Apply the host-side gates for one resolved symmetric-tree winner.

    The ordinary driver invokes this after its single end-of-tree drain. A
    synchronized tensor driver can invoke the same primitive after each
    bounded level drain, keeping sentinel, improvement, and repeat handling
    identical without changing the baseline command schedule.
    """
    if best_bin_u == UInt32(0xFFFFFFFF) or Int(best_bin_u) >= (
        hist_cells_per_leaf
    ):
        raise Error(
            # the one text, both columns (lane gbdt-units-10)
            infinite_score_message(level, live_leaves)
        )
    var choice = resolve_split(layout, Int(best_bin_u))
    if not (best_score > Float32(0.0)):
        return False
    for i in range(len(out_splits)):  # small-loop(out_splits: accepted tree splits, at most max_depth): CatBoost repeat-split gate per level
        if (
            out_splits[i].feature_id == Int32(choice.feature)
            and out_splits[i].bin_idx == Int32(choice.bin)
        ):
            return False
    out_splits.append(TBinarySplit(
        Int32(choice.feature),
        Int32(choice.bin),
        Int32(
            BIN_SPLIT_TAKE_BIN
            if layout.features[choice.feature].one_hot_feature
            else BIN_SPLIT_TAKE_GREATER
        ),
    ))
    return True


def enqueue_symmetric_level_winner(
    ctx: DeviceContext,
    mut out_score: DeviceBuffer[DType.float32],
    mut out_bin: DeviceBuffer[DType.uint32],
    argmax_blocks: Int,
    mut bfr_off: DeviceBuffer[DType.uint32],
    mut bfr_mask: DeviceBuffer[DType.uint32],
    mut bfr_shift: DeviceBuffer[DType.uint32],
    mut bfr_first: DeviceBuffer[DType.uint32],
    mut bfr_folds: DeviceBuffer[DType.uint32],
    mut bfr_oh: DeviceBuffer[DType.uint8],
    mut bfr_bin: DeviceBuffer[DType.uint32],
    level: Int,
    live_leaves: Int,
    mut winners_score: DeviceBuffer[DType.float32],
    mut winners_bf: DeviceBuffer[DType.uint32],
    mut sp_feats: DeviceBuffer[DType.uint8],
    mut sp_bins: DeviceBuffer[DType.uint32],
    mut right_leaf_ids: DeviceBuffer[DType.uint32],
) raises:
    """Enqueue one level's device winner reduction and split packing.

    This deliberately owns neither a drain nor host acceptance. Keeping
    those boundaries separate lets the baseline queue every level exactly
    as before, while a tensor-only driver may drain after this launch and
    feed the result through `accept_symmetric_level_winner`.
    """
    ctx.enqueue_function[resolve_and_pack_kernel](
        out_score.unsafe_ptr(), out_bin.unsafe_ptr(),
        Int32(argmax_blocks),
        bfr_off.unsafe_ptr(), bfr_mask.unsafe_ptr(),
        bfr_shift.unsafe_ptr(), bfr_first.unsafe_ptr(),
        bfr_folds.unsafe_ptr(), bfr_oh.unsafe_ptr(),
        bfr_bin.unsafe_ptr(),
        Int32(level), Int32(live_leaves),
        winners_score.unsafe_ptr(), winners_bf.unsafe_ptr(),
        sp_feats.unsafe_ptr(), sp_bins.unsafe_ptr(),
        right_leaf_ids.unsafe_ptr(),
        grid_dim=(1, 1, 1),
        block_dim=(RESOLVE_BLOCK_SIZE, 1, 1),
    )


def enqueue_symmetric_split_flags(
    ctx: DeviceContext,
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut dense_ids: DeviceBuffer[DType.uint32],
    mut sp_feats: DeviceBuffer[DType.uint8],
    mut sp_bins: DeviceBuffer[DType.uint32],
    mut flags: DeviceBuffer[DType.uint8],
    mut seq: DeviceBuffer[DType.uint32],
    n_live: Int,
    sm_count: Int,
) raises:
    """Enqueue the first post-winner launch; owns no drain or accounting."""
    ctx.enqueue_function[split_and_make_sequence_kernel](
        cindex.unsafe_ptr(), row_index.unsafe_ptr(),
        p_off.unsafe_ptr(), p_sz.unsafe_ptr(), dense_ids.unsafe_ptr(),
        sp_feats.unsafe_ptr().unsafe_bitcast[CFeature](), sp_bins.unsafe_ptr(),
        flags.unsafe_ptr(), seq.unsafe_ptr(),
        grid_dim=(split_points_grid_x(n_live, sm_count), n_live, 1),
        block_dim=(SPLIT_BLOCK_SIZE, 1, 1),
    )


def enqueue_symmetric_parent_histogram_copy(
    ctx: DeviceContext,
    mut dense_ids: DeviceBuffer[DType.uint32],
    mut right_leaf_ids: DeviceBuffer[DType.uint32],
    stat_count: Int,
    hist_cells_per_leaf: Int,
    n_live: Int,
    mut hist: DeviceBuffer[DType.float32],
) raises:
    """Copy each parent histogram into its new right-child slot."""
    if (hist_cells_per_leaf * stat_count) % 4 == 0:
        ctx.enqueue_function[copy_histograms_vec4_kernel](
            dense_ids.unsafe_ptr(), right_leaf_ids.unsafe_ptr(),
            Int32(stat_count), Int32(hist_cells_per_leaf), hist.unsafe_ptr(),
            grid_dim=(
                cell_grid_blocks(hist_cells_per_leaf * stat_count // 4, 256),
                n_live, 1,
            ),
            block_dim=(256, 1, 1),
        )
    else:
        ctx.enqueue_function[copy_histograms_kernel](
            dense_ids.unsafe_ptr(), right_leaf_ids.unsafe_ptr(),
            Int32(stat_count), Int32(hist_cells_per_leaf), hist.unsafe_ptr(),
            grid_dim=(
                cell_grid_blocks(hist_cells_per_leaf * stat_count, 256),
                n_live, 1,
            ),
            block_dim=(256, 1, 1),
        )


def enqueue_symmetric_partition_update(
    ctx: DeviceContext,
    mut dense_ids: DeviceBuffer[DType.uint32],
    mut right_leaf_ids: DeviceBuffer[DType.uint32],
    n_live: Int,
    mut sorted_flags: DeviceBuffer[DType.uint8],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut hp_off: DeviceBuffer[DType.uint32],
    mut hp_sz: DeviceBuffer[DType.uint32],
    mut ids_compute: DeviceBuffer[DType.uint32],
    mut sub_from: DeviceBuffer[DType.uint32],
    mut sub_what: DeviceBuffer[DType.uint32],
    sm_count: Int,
) raises:
    """Update child partitions and prepare the next level's histogram plan."""
    ctx.enqueue_function[update_partitions_and_plan_kernel](
        dense_ids.unsafe_ptr(), right_leaf_ids.unsafe_ptr(), Int32(n_live),
        sorted_flags.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
        hp_off.unsafe_ptr(), hp_sz.unsafe_ptr(), ids_compute.unsafe_ptr(),
        sub_from.unsafe_ptr(), sub_what.unsafe_ptr(),
        grid_dim=(split_points_grid_x(n_live, sm_count), n_live, 1),
        block_dim=(512, 1, 1),
    )


def enqueue_fused_scan_sub_pstats(
    ctx: DeviceContext,
    use_ridx: Bool,
    subtract: Bool,
    level_ids: MutPointer[UInt32, MutAnyOrigin],
    mut sub_from: DeviceBuffer[DType.uint32],
    mut flat_first: DeviceBuffer[DType.uint32],
    mut flat_folds: DeviceBuffer[DType.uint32],
    mut flat_one_hot: DeviceBuffer[DType.uint8],
    n_features: Int,
    hist_cells_per_leaf: Int,
    mut hist: DeviceBuffer[DType.float32],
    n_compute: Int,
    n_live: Int,
    stat_count: Int,
    n_rows: Int,
    mut dense_ids: DeviceBuffer[DType.uint32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut stat_partials: DeviceBuffer[DType.float32],
    mut part_stats: DeviceBuffer[DType.float32],
    sm_count: Int,
) raises -> Int:
    """DEVIATION 3110: `scan_histograms_kernel`, `substract_histograms(_vec4)
    _kernel` (when `subtract`) and phase 1 of `compute_partition_stats(
    _gather)` as ONE launch, then its phase 2. The partial chunk count is
    `partition_stats_chunks`, the one formula both unfused launchers read,
    so the partials and their fold are the unfused ones. Returns the launch
    count."""
    var sm = sm_count
    if sm < 0:
        sm = device_multiprocessor_count(ctx)
    var max_chunks = partition_stats_chunks(sm, stat_count)
    var scan_blocks = (n_features + FUSED_LEVEL_BLOCK - 1) // FUSED_LEVEL_BLOCK
    var grid = (scan_blocks + max_chunks, n_live, stat_count)
    if subtract:
        if use_ridx:
            ctx.enqueue_function[sym_scan_sub_pstats_kernel[True, True]](
                level_ids, sub_from.unsafe_ptr(), flat_first.unsafe_ptr(),
                flat_folds.unsafe_ptr(), flat_one_hot.unsafe_ptr(),
                Int32(n_features), Int32(hist_cells_per_leaf),
                hist.unsafe_ptr(), Int32(scan_blocks), Int32(n_compute),
                dense_ids.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
                stats.unsafe_ptr(), row_index.unsafe_ptr(), Int32(n_rows),
                stat_partials.unsafe_ptr(), Int32(max_chunks),
                grid_dim=grid, block_dim=(FUSED_LEVEL_BLOCK, 1, 1),
            )
        else:
            ctx.enqueue_function[sym_scan_sub_pstats_kernel[True, False]](
                level_ids, sub_from.unsafe_ptr(), flat_first.unsafe_ptr(),
                flat_folds.unsafe_ptr(), flat_one_hot.unsafe_ptr(),
                Int32(n_features), Int32(hist_cells_per_leaf),
                hist.unsafe_ptr(), Int32(scan_blocks), Int32(n_compute),
                dense_ids.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
                stats.unsafe_ptr(), row_index.unsafe_ptr(), Int32(n_rows),
                stat_partials.unsafe_ptr(), Int32(max_chunks),
                grid_dim=grid, block_dim=(FUSED_LEVEL_BLOCK, 1, 1),
            )
    else:
        if use_ridx:
            ctx.enqueue_function[sym_scan_sub_pstats_kernel[False, True]](
                level_ids, sub_from.unsafe_ptr(), flat_first.unsafe_ptr(),
                flat_folds.unsafe_ptr(), flat_one_hot.unsafe_ptr(),
                Int32(n_features), Int32(hist_cells_per_leaf),
                hist.unsafe_ptr(), Int32(scan_blocks), Int32(n_compute),
                dense_ids.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
                stats.unsafe_ptr(), row_index.unsafe_ptr(), Int32(n_rows),
                stat_partials.unsafe_ptr(), Int32(max_chunks),
                grid_dim=grid, block_dim=(FUSED_LEVEL_BLOCK, 1, 1),
            )
        else:
            ctx.enqueue_function[sym_scan_sub_pstats_kernel[False, False]](
                level_ids, sub_from.unsafe_ptr(), flat_first.unsafe_ptr(),
                flat_folds.unsafe_ptr(), flat_one_hot.unsafe_ptr(),
                Int32(n_features), Int32(hist_cells_per_leaf),
                hist.unsafe_ptr(), Int32(scan_blocks), Int32(n_compute),
                dense_ids.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
                stats.unsafe_ptr(), row_index.unsafe_ptr(), Int32(n_rows),
                stat_partials.unsafe_ptr(), Int32(max_chunks),
                grid_dim=grid, block_dim=(FUSED_LEVEL_BLOCK, 1, 1),
            )
    ctx.enqueue_function[partition_stats_finish_kernel](
        dense_ids.unsafe_ptr(),
        stat_partials.unsafe_ptr(),
        part_stats.unsafe_ptr(),
        Int32(max_chunks),
        Int32(max_chunks),
        grid_dim=(1, n_live, stat_count),
        block_dim=(STATS_BLOCK, 1, 1),
    )
    return 2


def fused_split_chain_ok(max_live_rows: Int) -> Bool:
    """Whether DEVIATION 3110's fused split chain stands in for
    `launch_stable_partition_routed`: only where the router takes the
    three-phase path, which it always does at or under `FAST_SORT_SIZE`."""
    return max_live_rows <= FAST_SORT_SIZE


def enqueue_fused_resolve_split_partition(
    ctx: DeviceContext,
    mut out_score: DeviceBuffer[DType.float32],
    mut out_bin: DeviceBuffer[DType.uint32],
    argmax_blocks: Int,
    mut bfr_off: DeviceBuffer[DType.uint32],
    mut bfr_mask: DeviceBuffer[DType.uint32],
    mut bfr_shift: DeviceBuffer[DType.uint32],
    mut bfr_first: DeviceBuffer[DType.uint32],
    mut bfr_folds: DeviceBuffer[DType.uint32],
    mut bfr_oh: DeviceBuffer[DType.uint8],
    mut bfr_bin: DeviceBuffer[DType.uint32],
    level: Int,
    n_live: Int,
    mut winners_score: DeviceBuffer[DType.float32],
    mut winners_bf: DeviceBuffer[DType.uint32],
    mut sp_feats: DeviceBuffer[DType.uint8],
    mut sp_bins: DeviceBuffer[DType.uint32],
    mut ids_c: DeviceBuffer[DType.uint32],
    mut cindex: DeviceBuffer[DType.uint32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut dense_ids: DeviceBuffer[DType.uint32],
    mut flags: DeviceBuffer[DType.uint8],
    mut seq: DeviceBuffer[DType.uint32],
    max_live_rows: Int,
    mut chunk_zeros: DeviceBuffer[DType.uint32],
    mut chunk_offsets: DeviceBuffer[DType.uint32],
    mut leaf_zeros: DeviceBuffer[DType.uint32],
    mut gather_map: DeviceBuffer[DType.uint32],
    mut sorted_flags: DeviceBuffer[DType.uint8],
    sm_count: Int,
) raises -> Int:
    """DEVIATION 3110: `enqueue_symmetric_level_winner`,
    `enqueue_symmetric_split_flags` and phase 1 of `launch_stable_partition`
    as ONE launch on phase 1's grid, then phases 2 and 3 exactly as
    `launch_stable_partition` launches them (same `max_chunks`, same
    machine-sized chunk grid). Returns the launch count."""
    var max_chunks = (max_live_rows + PARTITION_BLOCK - 1) // PARTITION_BLOCK
    if max_chunks < 1:
        max_chunks = 1
    var chunk_grid = max_chunks
    if sm_count > 0:
        var target = split_points_grid_x(n_live, sm_count)
        if target < chunk_grid:
            chunk_grid = target
    ctx.enqueue_function[sym_resolve_split_count_kernel](
        out_score.unsafe_ptr(), out_bin.unsafe_ptr(), Int32(argmax_blocks),
        bfr_off.unsafe_ptr(), bfr_mask.unsafe_ptr(), bfr_shift.unsafe_ptr(),
        bfr_first.unsafe_ptr(), bfr_folds.unsafe_ptr(), bfr_oh.unsafe_ptr(),
        bfr_bin.unsafe_ptr(), Int32(level), Int32(n_live),
        winners_score.unsafe_ptr(), winners_bf.unsafe_ptr(),
        sp_feats.unsafe_ptr(), sp_bins.unsafe_ptr(), ids_c.unsafe_ptr(),
        cindex.unsafe_ptr(), row_index.unsafe_ptr(),
        p_off.unsafe_ptr(), p_sz.unsafe_ptr(), dense_ids.unsafe_ptr(),
        flags.unsafe_ptr(), seq.unsafe_ptr(),
        chunk_zeros.unsafe_ptr(), Int32(max_chunks),
        grid_dim=(chunk_grid, n_live, 1),
        block_dim=(PARTITION_BLOCK, 1, 1),
    )
    ctx.enqueue_function[partition_scan_chunks_kernel](
        dense_ids.unsafe_ptr(),
        p_sz.unsafe_ptr(),
        chunk_zeros.unsafe_ptr(),
        chunk_offsets.unsafe_ptr(),
        leaf_zeros.unsafe_ptr(),
        Int32(max_chunks),
        grid_dim=(1, n_live, 1),
        block_dim=(PARTITION_BLOCK, 1, 1),
    )
    ctx.enqueue_function[partition_place_kernel](
        dense_ids.unsafe_ptr(),
        p_off.unsafe_ptr(),
        p_sz.unsafe_ptr(),
        flags.unsafe_ptr(),
        chunk_offsets.unsafe_ptr(),
        leaf_zeros.unsafe_ptr(),
        gather_map.unsafe_ptr(),
        sorted_flags.unsafe_ptr(),
        Int32(max_chunks),
        grid_dim=(chunk_grid, n_live, 1),
        block_dim=(PARTITION_BLOCK, 1, 1),
    )
    return 3


def enqueue_fused_copy_update(
    ctx: DeviceContext,
    mut dense_ids: DeviceBuffer[DType.uint32],
    mut right_leaf_ids: DeviceBuffer[DType.uint32],
    stat_count: Int,
    hist_cells_per_leaf: Int,
    n_live: Int,
    mut hist: DeviceBuffer[DType.float32],
    mut sorted_flags: DeviceBuffer[DType.uint8],
    mut p_off: DeviceBuffer[DType.uint32],
    mut p_sz: DeviceBuffer[DType.uint32],
    mut hp_off: DeviceBuffer[DType.uint32],
    mut hp_sz: DeviceBuffer[DType.uint32],
    mut ids_compute: DeviceBuffer[DType.uint32],
    mut sub_from: DeviceBuffer[DType.uint32],
    mut sub_what: DeviceBuffer[DType.uint32],
    sm_count: Int,
) raises -> Int:
    """DEVIATION 3110: `enqueue_symmetric_parent_histogram_copy` and
    `enqueue_symmetric_partition_update` as ONE launch, the same width
    dispatch (4-wide when the slot is a multiple of 4 floats) and the
    update's machine-sized block count. Returns the launch count."""
    var total = hist_cells_per_leaf * stat_count
    var update_blocks = split_points_grid_x(n_live, sm_count)
    if total % 4 == 0:
        var copy_blocks = (total // 4 + FUSED_LEVEL_BLOCK - 1) // FUSED_LEVEL_BLOCK
        if copy_blocks < 1:
            copy_blocks = 1
        ctx.enqueue_function[sym_copy_update_kernel[True]](
            Int32(stat_count), Int32(hist_cells_per_leaf), hist.unsafe_ptr(),
            Int32(copy_blocks),
            dense_ids.unsafe_ptr(), right_leaf_ids.unsafe_ptr(),
            sorted_flags.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
            hp_off.unsafe_ptr(), hp_sz.unsafe_ptr(), ids_compute.unsafe_ptr(),
            sub_from.unsafe_ptr(), sub_what.unsafe_ptr(),
            grid_dim=(copy_blocks + update_blocks, n_live, 1),
            block_dim=(FUSED_LEVEL_BLOCK, 1, 1),
        )
    else:
        var copy_blocks = (total + FUSED_LEVEL_BLOCK - 1) // FUSED_LEVEL_BLOCK
        if copy_blocks < 1:
            copy_blocks = 1
        ctx.enqueue_function[sym_copy_update_kernel[False]](
            Int32(stat_count), Int32(hist_cells_per_leaf), hist.unsafe_ptr(),
            Int32(copy_blocks),
            dense_ids.unsafe_ptr(), right_leaf_ids.unsafe_ptr(),
            sorted_flags.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
            hp_off.unsafe_ptr(), hp_sz.unsafe_ptr(), ids_compute.unsafe_ptr(),
            sub_from.unsafe_ptr(), sub_what.unsafe_ptr(),
            grid_dim=(copy_blocks + update_blocks, n_live, 1),
            block_dim=(FUSED_LEVEL_BLOCK, 1, 1),
        )
    return 1


struct TSynchronizedSymmetricLevelState(Movable):
    """Persistent workspace and host winner boundary for tensor search.

    This state is used only by the opt-in synchronized driver. The baseline
    owns its existing `List[TTreeWorkspace]` and retains one drain per tree.
    """

    var layout: CompressedIndexLayout
    var workspace: List[TTreeWorkspace]
    var active_cindex: DeviceBuffer[DType.uint32]
    var n_rows: Int
    var stat_count: Int
    var max_depth: Int
    var level: Int
    var live_leaves: Int
    var last_pre_score_accounting: Int
    var cindex_changed_since_histogram: Bool
    var last_winner_score: Float32
    var last_winner_bin: UInt32
    # The fit's device plan, a value read once at the binding entry. The
    # constructor leaves one device (`plan_for_single()`); a production
    # driver hands its plan over with `set_device_plan` before the first
    # level. `enqueue_pre_score` passes it to `gbdt_hist_dispatch`.
    var device_plan: DevicePlan

    def __init__(
        out self,
        ctx: DeviceContext,
        var layout: CompressedIndexLayout,
        var blocks: List[PolicyBlock],
        var active_cindex: DeviceBuffer[DType.uint32],
        n_rows: Int,
        stat_count: Int,
        max_depth: Int,
        acc_live: Bool,
    ) raises:
        if max_depth < 1:
            raise Error("synchronized symmetric state needs positive depth")
        self.workspace = List[TTreeWorkspace]()
        self.workspace.append(TTreeWorkspace(
            ctx, layout.copy(), blocks^, n_rows, stat_count, max_depth,
            acc_live,
        ))
        self.layout = layout^
        self.active_cindex = active_cindex^
        self.n_rows = n_rows
        self.stat_count = stat_count
        self.max_depth = max_depth
        self.level = 0
        self.live_leaves = 1
        self.last_pre_score_accounting = 0
        self.cindex_changed_since_histogram = False
        self.last_winner_score = Float32(0.0)
        self.last_winner_bin = DEAD_DEVICE_POISON
        self.device_plan = plan_for_single()

    def set_device_plan(mut self, plan: DevicePlan):
        """Bind the fit's device plan (read once at the binding entry)."""
        self.device_plan = plan.copy()

    def initialize_tree(
        mut self,
        ctx: DeviceContext,
        weight_magnitude: Float32,
        gradient_magnitude: Float32,
    ) raises:
        """Initialize per-tree roots and scale without baseline ownership."""
        ref workspace = self.workspace[0]
        for i in range(workspace.max_leaves_key):
            workspace.h_off.unsafe_ptr().unsafe_store(i, UInt32(0))
            workspace.h_sz.unsafe_ptr().unsafe_store(i, UInt32(0))
        workspace.h_sz.unsafe_ptr().unsafe_store(0, UInt32(self.n_rows))
        ctx.enqueue_copy(
            dst_buf=workspace.p_off, src_ptr=workspace.h_off.unsafe_ptr()
        )
        ctx.enqueue_copy(
            dst_buf=workspace.p_sz, src_ptr=workspace.h_sz.unsafe_ptr()
        )
        if workspace.acc_live_key:
            enqueue_fill(ctx, workspace.acc_i32, Int32(0))
        var magnitude = Float64(weight_magnitude)
        if magnitude < 0.0:
            magnitude = -magnitude
        var gradient = Float64(gradient_magnitude)
        if gradient < 0.0:
            gradient = -gradient
        if gradient > magnitude:
            magnitude = gradient
        workspace.h_scale.unsafe_ptr().unsafe_store(
            0, Float32(choose_scale(magnitude, self.n_rows))
        )
        ctx.enqueue_copy(
            dst_buf=workspace.scale_dev,
            src_ptr=workspace.h_scale.unsafe_ptr(),
        )
        self.level = 0
        self.live_leaves = 1
        self.last_pre_score_accounting = 0
        self.cindex_changed_since_histogram = False
        self.last_winner_score = Float32(0.0)
        self.last_winner_bin = DEAD_DEVICE_POISON

    def replace_active_cindex(
        mut self,
        ctx: DeviceContext,
        var replacement: DeviceBuffer[DType.uint32],
    ) raises:
        """Install a regenerated pinned-layout tensor column between levels."""
        # Finish post-winner readers before releasing the old buffer handle.
        # This extra drain belongs only to the synchronized tensor path.
        ctx.synchronize()
        self.active_cindex = replacement^
        # Parent histograms belong to the prior column values. Subtraction is
        # valid again only after one full rebuild over the replacement.
        self.cindex_changed_since_histogram = True

    def drain_live_row_count(mut self, ctx: DeviceContext) raises -> Int:
        """Return the host-visible live partition cardinality for diagnostics."""
        ref workspace = self.workspace[0]
        # lane cpu3-gbdt-a: summed on the device; one word comes home
        enqueue_leaf_size_reduce(
            ctx, workspace.p_sz, self.live_leaves, LEAF_REDUCE_SUM,
            workspace.cover_dev, 0,
        )
        ctx.enqueue_copy(
            dst_ptr=workspace.h_cover.unsafe_ptr(), src_buf=workspace.cover_dev
        )
        ctx.synchronize()
        return Int(workspace.h_cover.unsafe_ptr().unsafe_load(0))

    def enqueue_winner_reduction(
        mut self, ctx: DeviceContext, argmax_blocks: Int
    ) raises:
        """Resolve the current level's already-computed score blocks."""
        if self.level >= self.max_depth:
            raise Error("synchronized symmetric tree is already complete")
        ref workspace = self.workspace[0]
        enqueue_symmetric_level_winner(
            ctx, workspace.out_score, workspace.out_bin, argmax_blocks,
            workspace.bfr_off, workspace.bfr_mask, workspace.bfr_shift,
            workspace.bfr_first, workspace.bfr_folds, workspace.bfr_oh,
            workspace.bfr_bin, self.level, self.live_leaves,
            workspace.winners_score, workspace.winners_bf,
            workspace.sp_feats, workspace.sp_bins, workspace.ids_c,
        )

    def enqueue_score(
        mut self,
        ctx: DeviceContext,
        argmax_blocks: Int,
        score_function: Int,
        multiclass_optimization: Bool,
        l2_leaf_reg: Float32,
        score_std_dev: Float32,
        level_seed: UInt64,
    ) raises:
        """Score current histograms into the persistent winner scratch."""
        ref workspace = self.workspace[0]
        if (
            score_function == SCORE_FUNCTION_L2
            or score_function == SCORE_FUNCTION_NEWTON_L2
        ):
            ctx.enqueue_function[
                compute_optimal_splits_kernel[SCORE_FUNCTION_L2]
            ](
                workspace.skip.unsafe_ptr(), Int32(self.layout.hist_cells),
                workspace.bff.unsafe_ptr(), workspace.ffw.unsafe_ptr(),
                workspace.hist.unsafe_ptr(), workspace.part_stats.unsafe_ptr(),
                Int32(self.stat_count), workspace.dense_ids.unsafe_ptr(),
                Int32(self.live_leaves),
                Int32(1) if multiclass_optimization else Int32(0),
                l2_leaf_reg, Float32(0.0), level_seed,
                workspace.out_score.unsafe_ptr(), workspace.out_bin.unsafe_ptr(),
                grid_dim=(argmax_blocks, 1, 1),
                block_dim=(SCORE_BLOCK_SIZE, 1, 1),
            )
        else:
            ctx.enqueue_function[
                compute_optimal_splits_kernel[SCORE_FUNCTION_COSINE]
            ](
                workspace.skip.unsafe_ptr(), Int32(self.layout.hist_cells),
                workspace.bff.unsafe_ptr(), workspace.ffw.unsafe_ptr(),
                workspace.hist.unsafe_ptr(), workspace.part_stats.unsafe_ptr(),
                Int32(self.stat_count), workspace.dense_ids.unsafe_ptr(),
                Int32(self.live_leaves),
                Int32(1) if multiclass_optimization else Int32(0),
                l2_leaf_reg, score_std_dev, level_seed,
                workspace.out_score.unsafe_ptr(), workspace.out_bin.unsafe_ptr(),
                grid_dim=(argmax_blocks, 1, 1),
                block_dim=(SCORE_BLOCK_SIZE, 1, 1),
            )

    def enqueue_score_projected(
        mut self,
        ctx: DeviceContext,
        mut iso: IsotonicSearchBuffers,
        argmax_blocks: Int,
        score_function: Int,
        l2_leaf_reg: Float32,
        score_std_dev: Float32,
        level_seed: UInt64,
    ) raises:
        """(lane w1089f) `enqueue_score` for a fit with monotone constraints
        on symmetric trees and feature combinations: the level's linear order
        from the winners so far, then each candidate's leaves folded through
        the projection (`run_tree_layout_traced`'s two launches of the
        `monotone` instantiation, over this state's buffers). The columns of
        a combination have no sign."""
        ref workspace = self.workspace[0]
        ctx.enqueue_function[iso_order_kernel](
            workspace.winners_bf.unsafe_ptr(), Int32(self.level),
            iso.d_cell_sign.unsafe_ptr(), Int32(self.layout.hist_cells),
            Int32(self.live_leaves),
            iso.d_order.unsafe_ptr(), iso.d_meta.unsafe_ptr(),
            grid_dim=((self.live_leaves + ISO_ORDER_BLOCK - 1) // ISO_ORDER_BLOCK, 1, 1),
            block_dim=(ISO_ORDER_BLOCK, 1, 1),
        )
        if (
            score_function == SCORE_FUNCTION_L2
            or score_function == SCORE_FUNCTION_NEWTON_L2
        ):
            ctx.enqueue_function[iso_optimal_splits_kernel[SCORE_FUNCTION_L2]](
                workspace.skip.unsafe_ptr(), Int32(self.layout.hist_cells),
                workspace.bff.unsafe_ptr(), workspace.ffw.unsafe_ptr(),
                workspace.hist.unsafe_ptr(), workspace.part_stats.unsafe_ptr(),
                iso.d_order.unsafe_ptr(), iso.d_meta.unsafe_ptr(),
                iso.d_cell_sign.unsafe_ptr(), Int32(self.live_leaves),
                l2_leaf_reg, Float32(0.0), level_seed,
                iso.d_stack.unsafe_ptr(), Int32(iso.stack_pools),
                workspace.out_score.unsafe_ptr(), workspace.out_bin.unsafe_ptr(),
                grid_dim=(argmax_blocks, 1, 1),
                block_dim=(SCORE_BLOCK_SIZE, 1, 1),
            )
        else:
            ctx.enqueue_function[iso_optimal_splits_kernel[SCORE_FUNCTION_COSINE]](
                workspace.skip.unsafe_ptr(), Int32(self.layout.hist_cells),
                workspace.bff.unsafe_ptr(), workspace.ffw.unsafe_ptr(),
                workspace.hist.unsafe_ptr(), workspace.part_stats.unsafe_ptr(),
                iso.d_order.unsafe_ptr(), iso.d_meta.unsafe_ptr(),
                iso.d_cell_sign.unsafe_ptr(), Int32(self.live_leaves),
                l2_leaf_reg, score_std_dev, level_seed,
                iso.d_stack.unsafe_ptr(), Int32(iso.stack_pools),
                workspace.out_score.unsafe_ptr(), workspace.out_bin.unsafe_ptr(),
                grid_dim=(argmax_blocks, 1, 1),
                block_dim=(SCORE_BLOCK_SIZE, 1, 1),
            )

    def enqueue_pre_score[hist2_smem_mode: Int = HIST2_SMEM_MODE](
        mut self,
        ctx: DeviceContext,
        mut row_index: DeviceBuffer[DType.uint32],
        mut stats: DeviceBuffer[DType.float32],
        use_subtraction: Bool,
        mut trace: IdentityTrace,
        mut times: StageTimes,
        tree_tag: String,
    ) raises -> Int:
        """Enqueue histogram, scan, subtraction, and partition statistics.

        Returns the same logical manager-accounting count used by the
        baseline: histogram group, scan, optional subtraction, and pstats.
        Trace checkpoints retain the baseline names and live-prefix bounds.
        """
        ref workspace = self.workspace[0]
        var n_live = self.live_leaves
        var half = n_live // 2
        var planned = (
            use_subtraction and self.level > 0
            and not self.cindex_changed_since_histogram
        )
        var n_compute = half if planned else n_live
        var fixed_scale = rebind[MutPointer[Float32, MutAnyOrigin]](
            workspace.scale_dev.unsafe_ptr()
        )
        times.begin(ctx)
        if planned:
            gbdt_hist_dispatch[
                hist2_smem_mode, SYM_RIDX_SPLITS_2031
            ](
                self.device_plan,
                ctx, workspace.dblocks, self.level, n_compute, self.n_rows,
                self.stat_count, workspace.max_leaves_key,
                workspace.sm_count, fixed_scale, self.active_cindex,
                row_index, stats, workspace.p_off, workspace.p_sz,
                workspace.ids_compute, workspace.dense_ids, workspace.hist,
                workspace.acc_i32, workspace.block_hist,
                self.layout.hist_cells,
                symmetric_policy=True,
            )
        else:
            gbdt_hist_dispatch[
                hist2_smem_mode, SYM_RIDX_SPLITS_2031
            ](
                self.device_plan,
                ctx, workspace.dblocks, self.level, n_compute, self.n_rows,
                self.stat_count, workspace.max_leaves_key,
                workspace.sm_count, fixed_scale, self.active_cindex,
                row_index, stats, workspace.p_off, workspace.p_sz,
                workspace.zero_ids, workspace.dense_ids, workspace.hist,
                workspace.acc_i32, workspace.block_hist,
                self.layout.hist_cells,
                symmetric_policy=True,
            )
        var level_ids = workspace.zero_ids.unsafe_ptr()
        if planned:
            level_ids = rebind[type_of(level_ids)](
                workspace.ids_compute.unsafe_ptr()
            )
        var accounting = 1
        ctx.enqueue_function[scan_histograms_kernel](
            level_ids,
            workspace.flat_first.unsafe_ptr(),
            workspace.flat_folds.unsafe_ptr(),
            workspace.flat_one_hot.unsafe_ptr(),
            Int32(len(self.layout.features)), Int32(self.layout.hist_cells),
            workspace.hist.unsafe_ptr(),
            grid_dim=(
                (len(self.layout.features) + 255) // 256,
                n_compute, self.stat_count,
            ),
            block_dim=(256, 1, 1),
        )
        accounting += 1
        if planned and half > 0:
            if self.layout.hist_cells % 4 == 0:
                ctx.enqueue_function[substract_histograms_vec4_kernel](
                    workspace.sub_from.unsafe_ptr(),
                    workspace.sub_what.unsafe_ptr(),
                    Int32(self.layout.hist_cells), workspace.hist.unsafe_ptr(),
                    grid_dim=(
                        cell_grid_blocks(self.layout.hist_cells // 4, 256),
                        half, self.stat_count,
                    ),
                    block_dim=(256, 1, 1),
                )
            else:
                ctx.enqueue_function[substract_histograms_kernel](
                    workspace.sub_from.unsafe_ptr(),
                    workspace.sub_what.unsafe_ptr(),
                    Int32(self.layout.hist_cells), workspace.hist.unsafe_ptr(),
                    grid_dim=(
                        cell_grid_blocks(self.layout.hist_cells, 256),
                        half, self.stat_count,
                    ),
                    block_dim=(256, 1, 1),
                )
            accounting += 1
        times.end(ctx, "sym.hist")
        if trace.enabled:
            trace.record_device(
                ctx,
                tree_tag + ".depth" + _sym_dd2(self.level) + ".hist",
                workspace.hist,
                count=n_live * self.stat_count * self.layout.hist_cells,
            )
        times.begin(ctx)
        comptime if SYM_RIDX_SPLITS_2031:
            compute_partition_stats_gather(
                ctx, n_live, self.n_rows, self.stat_count, self.n_rows,
                workspace.dense_ids, workspace.p_off, workspace.p_sz,
                stats, row_index, workspace.stat_partials,
                workspace.part_stats, sm_count=workspace.sm_count,
            )
        else:
            compute_partition_stats(
                ctx, n_live, self.n_rows, self.stat_count, self.n_rows,
                workspace.dense_ids, workspace.p_off, workspace.p_sz,
                stats, workspace.stat_partials, workspace.part_stats,
                sm_count=workspace.sm_count,
            )
        accounting += 1
        times.end(ctx, "sym.pstats")
        if trace.enabled:
            trace.record_device(
                ctx,
                tree_tag + ".depth" + _sym_dd2(self.level) + ".pstats",
                workspace.part_stats,
                count=n_live * self.stat_count,
            )
        self.last_pre_score_accounting = accounting
        self.cindex_changed_since_histogram = False
        return accounting

    def drain_winner(
        mut self, ctx: DeviceContext
    ) raises -> Tuple[Float32, UInt32]:
        """Drain exactly the current winner record into persistent landing buffers."""
        if self.level < 0 or self.level >= self.max_depth:
            raise Error("synchronized symmetric level is out of range")
        ref workspace = self.workspace[0]
        workspace.h_wbf.unsafe_ptr().unsafe_store(
            self.level, DEAD_DEVICE_POISON
        )
        ctx.enqueue_copy(
            dst_ptr=workspace.h_wsc.unsafe_ptr(),
            src_buf=workspace.winners_score,
        )
        ctx.enqueue_copy(
            dst_ptr=workspace.h_wbf.unsafe_ptr(),
            src_buf=workspace.winners_bf,
        )
        ctx.synchronize()
        var bin_feature = workspace.h_wbf.unsafe_ptr().unsafe_load(self.level)
        if bin_feature == DEAD_DEVICE_POISON:
            raise Error("synchronized symmetric winner copy did not complete")
        return (
            workspace.h_wsc.unsafe_ptr().unsafe_load(self.level),
            bin_feature,
        )

    def accept_current_winner(
        mut self,
        best_score: Float32,
        best_bin_feature: UInt32,
        mut out_splits: List[TBinarySplit],
    ) raises -> Bool:
        """Apply shared gates; post-winner enqueue advances ownership."""
        if not accept_symmetric_level_winner(
            self.layout, best_score, best_bin_feature,
            self.layout.hist_cells, self.level, self.live_leaves, out_splits,
        ):
            return False
        return True

    def drain_and_accept_current_winner(
        mut self,
        ctx: DeviceContext,
        mut out_splits: List[TBinarySplit],
    ) raises -> Bool:
        """Bounded synchronized boundary used between two tensor levels."""
        var winner = self.drain_winner(ctx)
        self.last_winner_score = winner[0]
        self.last_winner_bin = winner[1]
        return self.accept_current_winner(winner[0], winner[1], out_splits)

    def enqueue_post_winner(
        mut self,
        ctx: DeviceContext,
        mut row_index: DeviceBuffer[DType.uint32],
        mut stats: DeviceBuffer[DType.float32],
    ) raises -> Int:
        """Enqueue the extracted split/reorder/update group for this level.

        Returns the reorder launch count for a future manager/accounting
        wrapper. It deliberately performs no synchronization.
        """
        ref workspace = self.workspace[0]
        var n_live = self.live_leaves
        var sm_count = workspace.sm_count
        enqueue_symmetric_split_flags(
            ctx, self.active_cindex, row_index,
            workspace.p_off, workspace.p_sz, workspace.dense_ids,
            workspace.sp_feats, workspace.sp_bins,
            workspace.flags, workspace.seq, n_live, sm_count,
        )
        launch_stable_partition_routed[HIST_BUILD_MODE == NUMERIC_IDENTICAL](
            ctx, n_live, self.n_rows, workspace.dense_ids,
            workspace.p_off, workspace.p_sz, workspace.flags,
            workspace.chunk_zeros, workspace.chunk_offsets,
            workspace.leaf_zeros, workspace.gmap, workspace.sflags,
            sm_count=sm_count,
        )
        var reorder_launches = 0
        comptime if SYM_RIDX_SPLITS_2031:
            reorder_launches = launch_reorder_index_only(
                ctx, n_live, self.n_rows, workspace.dense_ids,
                workspace.p_off, workspace.p_sz, row_index,
                workspace.new_index, workspace.gmap, sm_count=sm_count,
            )
        else:
            var wide = (self.n_rows + 255) // 256
            if wide > 256:
                wide = 256
            if wide < 1:
                wide = 1
            reorder_launches = launch_reorder_in_leaves(
                ctx, n_live, wide, self.n_rows, self.stat_count, self.n_rows,
                workspace.dense_ids, workspace.p_off, workspace.p_sz,
                stats, workspace.new_stats, row_index, workspace.new_index,
                workspace.gmap, sm_count=sm_count,
            )
        enqueue_symmetric_parent_histogram_copy(
            ctx, workspace.dense_ids, workspace.ids_c, self.stat_count,
            self.layout.hist_cells, n_live, workspace.hist,
        )
        enqueue_symmetric_partition_update(
            ctx, workspace.dense_ids, workspace.ids_c, n_live,
            workspace.sflags, workspace.p_off, workspace.p_sz,
            workspace.hp_off, workspace.hp_sz, workspace.ids_compute,
            workspace.sub_from, workspace.sub_what, sm_count,
        )
        self.level += 1
        self.live_leaves *= 2
        return reorder_launches


def run_synchronized_symmetric_level[
    hist2_smem_mode: Int = HIST2_SMEM_MODE
](
    mut state: TSynchronizedSymmetricLevelState,
    ctx: DeviceContext,
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut out_splits: List[TBinarySplit],
    score_function: Int,
    multiclass_optimization: Bool,
    l2_leaf_reg: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    use_subtraction: Bool,
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
) raises -> Bool:
    """Run one bounded synchronized level over already-bound tensor columns.

    A caller may regenerate and replace the active pinned cindex after this
    returns. Baseline tree search does not call this entry.
    """
    if not search_synchronized_symmetric_level[hist2_smem_mode](
        state, ctx, row_index, stats, out_splits, score_function,
        multiclass_optimization, l2_leaf_reg, score_std_dev, level_seed,
        use_subtraction, trace, times, tree_tag,
    ):
        return False
    _ = state.enqueue_post_winner(ctx, row_index, stats)
    return True


def search_synchronized_symmetric_level[
    hist2_smem_mode: Int = HIST2_SMEM_MODE
](
    mut state: TSynchronizedSymmetricLevelState,
    ctx: DeviceContext,
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut out_splits: List[TBinarySplit],
    score_function: Int,
    multiclass_optimization: Bool,
    l2_leaf_reg: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    use_subtraction: Bool,
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
) raises -> Bool:
    """The search half of one synchronized level: histograms, scores, the
    winner, its one drain and the gates. On True the accepted split is the
    last entry of `out_splits` and NOTHING of the partition is enqueued yet:
    the caller may inspect (or refuse) the winner, then calls
    `state.enqueue_post_winner`. `run_synchronized_symmetric_level` is this
    followed by that call; the tree-CTR driver
    (`gbdt/methods/tree_ctr_search.mojo`) puts its own winner bookkeeping
    between the two."""
    _ = state.enqueue_pre_score[hist2_smem_mode](
        ctx, row_index, stats, use_subtraction, trace, times, tree_tag
    )
    var argmax_blocks = (state.layout.hist_cells + 255) // 256
    if argmax_blocks > 64:
        argmax_blocks = 64
    if argmax_blocks < 1:
        argmax_blocks = 1
    state.enqueue_score(
        ctx, argmax_blocks, score_function, multiclass_optimization,
        l2_leaf_reg, score_std_dev, level_seed,
    )
    state.enqueue_winner_reduction(ctx, argmax_blocks)
    return state.drain_and_accept_current_winner(ctx, out_splits)


def search_projected_symmetric_level[
    hist2_smem_mode: Int = HIST2_SMEM_MODE
](
    mut state: TSynchronizedSymmetricLevelState,
    ctx: DeviceContext,
    mut iso: IsotonicSearchBuffers,
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut out_splits: List[TBinarySplit],
    score_function: Int,
    l2_leaf_reg: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    use_subtraction: Bool,
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
) raises -> Bool:
    """(lane w1089f) `search_synchronized_symmetric_level` for a fit with
    monotone constraints: the same steps with the projected score
    (`enqueue_score_projected`), on a grid cut to its scratch. One output
    only (the fit's admission)."""
    if state.stat_count != 2:
        raise Error(
            "monotone_constraints on symmetric trees: the level search needs a"
            " loss of one dimension (an internal bookkeeping fault; please"
            " report it)"
        )
    _ = state.enqueue_pre_score[hist2_smem_mode](
        ctx, row_index, stats, use_subtraction, trace, times, tree_tag
    )
    var argmax_blocks = max(1, min(64, (state.layout.hist_cells + 255) // 256))
    argmax_blocks = min(argmax_blocks, iso.score_blocks)
    state.enqueue_score_projected(
        ctx, iso, argmax_blocks, score_function, l2_leaf_reg, score_std_dev,
        level_seed,
    )
    state.enqueue_winner_reduction(ctx, argmax_blocks)
    return state.drain_and_accept_current_winner(ctx, out_splits)


def new_synchronized_symmetric_state[
    hist2_smem_mode: Int = HIST2_SMEM_MODE
](
    device_plan: DevicePlan,
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    cindex: DeviceBuffer[DType.uint32],
    n_rows: Int,
    stat_count: Int,
    max_depth: Int,
) raises -> TSynchronizedSymmetricLevelState:
    """A level state over a pinned layout and a caller-owned compressed
    index (the handle is copied, not the words), bound to the fit's device
    plan. Built once per fit: the workspace inside it is the tree pool."""
    var blocks = blocks_for(layout, n_rows)
    var state = TSynchronizedSymmetricLevelState(
        ctx, layout.copy(), blocks^, cindex.copy(), n_rows, stat_count,
        max_depth, tensor_acc_live_for[hist2_smem_mode](),
    )
    state.set_device_plan(device_plan)
    return state^


def begin_synchronized_symmetric_tree[
    hist2_smem_mode: Int = HIST2_SMEM_MODE
](
    mut state: TSynchronizedSymmetricLevelState,
    ctx: DeviceContext,
    mut stats: DeviceBuffer[DType.float32],
    var mags_dev: Optional[DeviceBuffer[DType.float32]],
    random_strength: Float32,
    multiclass_optimization: Bool,
) raises -> Float32:
    """What `run_tree_layout_traced` does before its first level, for a tree
    grown level by level on `state`: the root partition, the fixed-point
    scale (derived on the device from `mags_dev` when the fit hands it, the
    same `choose_scale_kernel` launch), the gradient planes snapped onto
    that scale where a histogram quantizes, and the score noise's std dev
    (returned; 0 when `random_strength` is 0). Enqueued; no drain unless the
    std dev is asked for."""
    state.initialize_tree(ctx, Float32(0.0), Float32(0.0))
    var fixed_scale = rebind[MutPointer[Float32, MutAnyOrigin]](
        state.workspace[0].scale_dev.unsafe_ptr()
    )
    if mags_dev:
        # behind `initialize_tree`'s upload on the one in-order queue, so
        # the device-derived scale is the one the level kernels read
        ctx.enqueue_function[choose_scale_kernel](  # small-launch(n_rows: a scalar operand of the scale snap): one thread of control plane reading two magnitudes, no walk
            rebind[MutPointer[Float32, MutAnyOrigin]](
                mags_dev.value().unsafe_ptr()
            ),
            Int32(state.n_rows), fixed_scale,
            grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
        )
    comptime _SYNC_ACC_LIVE = tensor_acc_live_for[hist2_smem_mode]()
    comptime if _SYNC_ACC_LIVE:
        enqueue_snap_gradients(
            ctx, stats, state.n_rows, state.stat_count, fixed_scale
        )
    var score_std_dev = Float32(0.0)
    if random_strength != Float32(0.0):
        score_std_dev = Float32(
            Float64(random_strength)
            * compute_target_std_dev(
                ctx, stats, state.n_rows, state.stat_count, state.n_rows,
                multiclass_optimization, state.workspace[0].sm_count,
            )
        )
    return score_std_dev


def finish_synchronized_symmetric_tree(
    mut state: TSynchronizedSymmetricLevelState,
    ctx: DeviceContext,
    mut stats: DeviceBuffer[DType.float32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    apply_to_cursor: Bool,
    export_offsets: Bool,
    learning_rate: Float32,
    l2_leaf_reg: Float32,
    mut out_leaf_values: List[Float32],
    mut out_leaf_offsets: List[Int],
    mut trace: IdentityTrace,
    tree_tag: String,
) raises -> List[Int]:
    """The leaf tail of a tree grown level by level on `state`, the launches
    of `run_tree_layout_traced`'s unspeculated tail in its order: the final
    leaves' statistics, `compute_leaf_values_kernel`, the leaf values home
    and `add_model_value_kernel` on `cursor` (all four only when
    `apply_to_cursor`), the row-coverage sum, the leaf sizes and offsets,
    ONE drain. The gates ran per level, so there is no rollback here: the
    final leaves are `state.live_leaves` (one leaf for a tree no level of
    which was accepted). Returns the leaf sizes; fills `out_leaf_values`
    when `apply_to_cursor` and `out_leaf_offsets` when `export_offsets`
    (the device's offsets: the partitions sit in bit-reversed leaf order,
    see `run_tree_layout_traced`)."""
    ref workspace = state.workspace[0]
    var n_live = state.live_leaves
    var n_rows = state.n_rows
    var sm_count = workspace.sm_count
    if apply_to_cursor:
        comptime if SYM_RIDX_SPLITS_2031:
            compute_partition_stats_gather(
                ctx, n_live, n_rows, state.stat_count, n_rows,
                workspace.dense_ids, workspace.p_off, workspace.p_sz,
                stats, row_index, workspace.stat_partials,
                workspace.part_stats, sm_count=sm_count,
            )
        else:
            compute_partition_stats(
                ctx, n_live, n_rows, state.stat_count, n_rows,
                workspace.dense_ids, workspace.p_off, workspace.p_sz,
                stats, workspace.stat_partials, workspace.part_stats,
                sm_count=sm_count,
            )
        ctx.enqueue_function[compute_leaf_values_kernel](
            workspace.part_stats.unsafe_ptr(), Int32(state.stat_count),
            Int32(n_live), l2_leaf_reg, workspace.leaf_values.unsafe_ptr(),
            grid_dim=(n_live + LEAF_BLOCK - 1) // LEAF_BLOCK,
            block_dim=LEAF_BLOCK,
        )
        ctx.enqueue_copy(
            dst_ptr=workspace.h_leaf_values.unsafe_ptr(),
            src_buf=workspace.leaf_values,
        )
        ctx.enqueue_function[add_model_value_kernel](
            workspace.p_off.unsafe_ptr(), workspace.p_sz.unsafe_ptr(),
            row_index.unsafe_ptr(), workspace.leaf_values.unsafe_ptr(),
            learning_rate, cursor.unsafe_ptr(), Int32(1), Int32(0),
            grid_dim=(split_points_grid_x(n_live, sm_count), n_live, 1),
            block_dim=(256, 1, 1),
        )
    # DEVIATION 2002's root-coverage sum, as the fused tail takes it: the
    # poisoned host word changes only if the copy lands
    workspace.h_cover.unsafe_ptr().unsafe_store(0, DEAD_DEVICE_POISON)
    enqueue_leaf_size_reduce(
        ctx, workspace.p_sz, n_live, LEAF_REDUCE_SUM, workspace.cover_dev, 0
    )
    ctx.enqueue_copy(
        dst_ptr=workspace.h_cover.unsafe_ptr(), src_buf=workspace.cover_dev
    )
    ctx.enqueue_copy(dst_ptr=workspace.h_sz.unsafe_ptr(), src_buf=workspace.p_sz)
    if export_offsets:
        ctx.enqueue_copy(
            dst_ptr=workspace.h_off.unsafe_ptr(), src_buf=workspace.p_off
        )
    ctx.synchronize()
    var covered_rows = Int(workspace.h_cover.unsafe_ptr().unsafe_load(0))
    if covered_rows != n_rows:
        raise Error(
            "refusing to return this tree -- the final leaf"
            " partitions cover " + String(covered_rows) + " of "
            + String(n_rows) + " rows across " + String(n_live)
            + " leaves (level-synchronized driver). Either the device stopped"
            " delivering readbacks or rows were not conserved; the fit raises"
            " instead of returning a model whose leaves do not cover the data."
        )
    if apply_to_cursor:
        for i in range(n_live):  # small-loop(n_live: final leaves, at most 2^max_depth): model leaf values, copy only
            out_leaf_values.append(
                workspace.h_leaf_values.unsafe_ptr().unsafe_load(i)
            )
        trace.record_host(
            tree_tag + ".leaves", workspace.h_leaf_values.unsafe_ptr(), n_live
        )
    var sizes = List[Int]()
    for i in range(n_live):  # small-loop(n_live: final leaves, at most 2^max_depth): leaf sizes for the model, copy only
        sizes.append(Int(workspace.h_sz.unsafe_ptr().unsafe_load(i)))
    if export_offsets:
        out_leaf_offsets.clear()
        for i in range(n_live):  # small-loop(n_live: final leaves, at most 2^max_depth): leaf offsets for the estimator, copy only
            out_leaf_offsets.append(
                Int(workspace.h_off.unsafe_ptr().unsafe_load(i))
            )
    return sizes^


@fieldwise_init
struct TSynchronizedTensorTreeResult(Movable):
    """Fit-integration payload from an explicit bounded tensor-tree run."""

    var splits: List[TBinarySplit]
    var leaf_offsets: List[Int]
    var leaf_sizes: List[Int]
    var staged_by_level: List[TStagedTensorCandidate]
    var stable_borders: List[List[Float32]]
    var stable_fold_counts: List[Int]
    var registry: TTensorCtrRegistry


def run_sequential_two_level_feature_freq_tree[
    hist2_smem_mode: Int = HIST2_SMEM_MODE
](
    device_plan: DevicePlan,
    ctx: DeviceContext,
    initial: TStagedTensorCandidate,
    x_colmajor: List[Float32],
    base_quantized_cindex: List[UInt32],
    base_columns: List[List[UInt32]],
    base_fold_counts: List[Int],
    base_one_hot: List[Bool],
    n_rows: Int,
    n_raw_features: Int,
    stat_count: Int,
    grid: TBinarizationOptions,
    mut row_index: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    weight_magnitude: Float32,
    gradient_magnitude: Float32,
    score_function: Int,
    multiclass_optimization: Bool,
    l2_leaf_reg: Float32,
    score_std_dev: Float32,
    level_seed_base: UInt64,
    use_subtraction: Bool,
    first_tensor_model_column: Int,
    base_borders: List[List[Float32]],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
) raises -> TSynchronizedTensorTreeResult:
    """Grow two levels, materializing level two from the actual winner."""
    if first_tensor_model_column != len(base_borders) or (
        len(base_borders) != len(base_fold_counts)
    ):
        raise Error("sequential tensor tree stable model prefix mismatch")
    if first_tensor_model_column != n_raw_features or (
        len(base_columns) != n_raw_features
    ):
        raise Error("sequential tensor apply requires raw/model prefix parity")
    if initial.feature_id != len(base_columns):
        raise Error("initial tensor candidate is not the next search column")
    var initial_device = materialize_staged_tensor_cindex_device(ctx, initial)
    var layout = initial.compressed.layout.copy()
    var blocks = blocks_for(layout, n_rows)
    var state = TSynchronizedSymmetricLevelState(
        ctx, layout.copy(), blocks^, initial_device^,
        n_rows, stat_count, 2, tensor_acc_live_for[hist2_smem_mode](),
    )
    state.set_device_plan(device_plan)
    state.initialize_tree(ctx, weight_magnitude, gradient_magnitude)
    var splits = List[TBinarySplit]()
    if not run_synchronized_symmetric_level[hist2_smem_mode](
        state, ctx, row_index, stats, splits, score_function,
        multiclass_optimization, l2_leaf_reg, score_std_dev,
        level_seed_base, use_subtraction, trace, times, tree_tag,
    ):
        raise Error("sequential tensor tree rejected level-one winner")
    var next = stage_next_feature_freq_after_winner(
        initial, splits[0], x_colmajor, base_quantized_cindex,
        n_rows, n_raw_features, base_columns, base_fold_counts,
        base_one_hot, grid, grid.border_count,
    )
    if next.compressed.layout.hist_cells != layout.hist_cells:
        raise Error("generated level-two tensor changed pinned layout")
    var next_device = materialize_staged_tensor_cindex_device(ctx, next)
    state.replace_active_cindex(ctx, next_device^)
    if not run_synchronized_symmetric_level[hist2_smem_mode](
        state, ctx, row_index, stats, splits, score_function,
        multiclass_optimization, l2_leaf_reg, score_std_dev,
        level_seed_base + UInt64(1), use_subtraction,
        trace, times, tree_tag,
    ):
        raise Error("sequential tensor tree rejected level-two winner")

    var retained = List[TStagedTensorCandidate]()
    retained.append(initial.copy())
    retained.append(next^)
    var registry = TTensorCtrRegistry(first_tensor_model_column)
    var tensor_columns = persist_synchronized_mixed_path(
        splits, retained.copy(), registry
    )
    var stable_borders = base_borders.copy()
    var stable_folds = base_fold_counts.copy()
    for level in range(2):
        if tensor_columns[level] >= 0:
            stable_borders.append(retained[level].candidate.borders.copy())
            stable_folds.append(len(retained[level].candidate.borders))
    ref workspace = state.workspace[0]
    ctx.enqueue_copy(dst_ptr=workspace.h_off.unsafe_ptr(), src_buf=workspace.p_off)
    ctx.enqueue_copy(dst_ptr=workspace.h_sz.unsafe_ptr(), src_buf=workspace.p_sz)
    ctx.synchronize()
    var offsets = List[Int]()
    var sizes = List[Int]()
    for leaf in range(state.live_leaves):  # small-loop(live_leaves: final leaves, at most 2^depth): end-of-tree partition readback, copy only
        offsets.append(Int(workspace.h_off.unsafe_ptr().unsafe_load(leaf)))
        sizes.append(Int(workspace.h_sz.unsafe_ptr().unsafe_load(leaf)))
    return TSynchronizedTensorTreeResult(
        splits^, offsets^, sizes^, retained^, stable_borders^,
        stable_folds^, registry^,
    )

def run_tree_layout_traced[
    hist2_smem_mode: Int = HIST2_SMEM_MODE,
    # (lane w1074b) rsm below 1: each level's score launch reads its own row
    # of skip bytes off `level_rows` (the level's draw of features,
    # `level_draw_device.mojo`). The boosting loop takes the `True`
    # instantiation for a fit that draws; every other caller's is `False`,
    # whose statements are the ones this function had.
    level_draws: Bool = False,
    # (lane w1089d) monotone constraints on symmetric trees: each level's
    # candidates are scored with their leaf values projected onto the
    # constraint (`isotonic_body.mojo`, THE RULE): one order launch a level,
    # and `kernel/isotonic_scores.iso_optimal_splits_kernel` in place of the
    # plain score launch. The boosting loop takes the `True` instantiation
    # for such a fit; every other caller's is `False`, whose statements are
    # the ones this function had.
    monotone: Bool = False,
    # (lane w1089d, w1089e) CatBoost's model_size_reg: each level's column
    # weights (`gbdt/methods/model_size_reg.mojo`, THE LEVELS OF A TREE)
    # written into the pool's feature weights in front of the level's score
    # launch, which already reads them (`kernel/size_reg_weights.mojo`, one
    # launch a level). The boosting loop takes the `True` instantiation for
    # a fit that gives the parameter; every other caller's is `False`, whose
    # statements are the ones this function had.
    weighted: Bool = False,
](
    device_plan: DevicePlan,
    ctx: DeviceContext,
    n_rows: Int,
    fold_counts: List[Int],
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    weight_magnitude: Float32,
    gradient_magnitude: Float32,
    mut out_splits: List[TBinarySplit],
    mut out_leaf_values: List[Float32],
    mut out_leaf_offsets: List[Int],
    mut ws: List[TTreeWorkspace],
    mut trace: IdentityTrace,
    mut times: StageTimes,
    tree_tag: String,
    export_offsets: Bool = False,
    use_subtraction: Bool = True,
    apply_to_cursor: Bool = False,
    learning_rate: Float32 = Float32(0.3),
    l2_leaf_reg: Float32 = Float32(3.0),
    sync_budget: Int = -1,
    one_hot: List[Bool] = List[Bool](),
    score_function: Int = SCORE_FUNCTION_COSINE,
    approx_dim: Int = 1,
    multiclass_optimization: Bool = False,
    mags_dev: Optional[DeviceBuffer[DType.float32]] = None,
    # `Options.RandomStrength` AS THE SEARCHER SEES IT -- already
    # multiplied by the boosting loop's `CalcScoreModelLengthMult`
    # (`greedy_subsets_searcher.h:73-76`). Zero is CatBoost's off switch
    # and this implementation's default.
    random_strength: Float32 = Float32(0.0),
    # their `TGpuAwareRandom` for this tree; see DEVIATION 139 at its use.
    random_seed: UInt64 = UInt64(0),
    # Internal dynamic-CTR seam. All three are supplied together after a
    # staged tensor has extended the compressed-index layout. Empty/None is
    # every public caller today and preserves the old handles and layout.
    var dynamic_cindex: Optional[DeviceBuffer[DType.uint32]] = None,
    dynamic_fold_counts: List[Int] = List[Int](),
    dynamic_one_hot: List[Bool] = List[Bool](),
    # lane t3-gbdt-greedy-on-device-loop: tree op TREE_OP_GREEDY_SEARCH
    # (plan EXECUTOR_T1_TREE_OPS (git history) section 8). True: the level loop,
    # then the gates, the rollback and the coverage check ON THE DEVICE
    # (`greedy_gate_and_tail`) into `structure_out` / `words_out`; nothing
    # is read back and nothing drains; returns an empty list and leaves
    # `out_splits` / `out_leaf_values` / `out_leaf_offsets` untouched. With
    # `apply_to_cursor` the Simple leaves are computed into
    # `ws[0].leaf_values` (all `1 << max_depth` slots, the empty ones 0) and
    # the cursor is NOT touched: the caller's gated op adds them. Needs
    # `mags_dev` (or a float-flush build), `random_strength == 0` (the score
    # std dev is a host reduction) and the three buffers below.
    enqueue_only: Bool = False,
    var gate: Optional[DeviceBuffer[DType.int32]] = None,
    var bf_table: Optional[DeviceBuffer[DType.uint32]] = None,
    var structure_out: Optional[DeviceBuffer[DType.int32]] = None,
    var words_out: Optional[DeviceBuffer[DType.int64]] = None,
    # (lane w1074b) the `level_draws` instantiation's rows: this tree's skip
    # bytes, `hist_cells` of this call's layout a level
    # (`TLevelDrawWorkspace.level_rows`, staged before the call). Unread
    # otherwise.
    var level_rows: Optional[DeviceBuffer[DType.uint8]] = None,
    # (lane w1089d) the `monotone` instantiation's buffers: the fit's cell
    # signs (staged for this call's layout before the call) and the search's
    # scratch (`TIsotonicWorkspace.search`). Unread otherwise.
    var iso_search: Optional[IsotonicSearchBuffers] = None,
    # (lane w1089d, w1089e) the `weighted` instantiation's tables: this
    # tree's column weights, a row of this call's columns a level (the fit's
    # device table, which the caller copied its rows to before this call:
    # its host list stays alive past this call's drain), and the columns'
    # keys (`TModelSizeReg.level_weights`, `.column_key`). Unread otherwise.
    var size_levels: Optional[DeviceBuffer[DType.float32]] = None,
    var size_keys: Optional[DeviceBuffer[DType.int32]] = None,
) raises -> List[Int]:
    """`FitImpl` over a LAYOUT: mixed feature widths, one launch per policy.

    Same level sequence as `run_tree`, which stays as the verified uniform
    binary path. What differs is that the histogram comes from
    `launch_histograms_for_blocks` and the winning bin-feature is resolved
    through `resolve_split`, so a dataset may mix binary, half-byte and
    one-byte features.

    Returns the final leaf sizes, which must sum to `n_rows` at every depth.

    `weight_magnitude` and `gradient_magnitude` are `sum over all rows of
    abs(plane)`, ONE PER STAT PLANE, not the signed totals. They are the
    whole safety argument for the fixed-point flush `NUMERIC_IDENTICAL` puts
    in place of CatBoost's float atomic: every partial sum the device forms
    is over a SUBSET of the rows, so bounding the full-dataset sum of
    magnitudes bounds every Int32 slot at every depth. A signed total is NOT
    that bound -- gradients cancel, so it can be arbitrarily smaller than the
    largest cell -- and passing zero asks for the largest scale the type
    admits. See `checks/fixed_point.mojo`.
    """
    # DEVIATION 2031, trees-apple2: the ridx-only schedule only on NARROW
    # layouts. Its gathered stat loads cost more than the reorder they save
    # once a level walks many feature groups (M4 Pro IDENTICAL, steward
    # 1790609918603: taxi 16 features 1024 -> 941 ms, Istella 220 features
    # 2813 -> 2992 ms, the same digests). One decision per call, so a tree
    # never mixes the two schedules.
    # lane/no-dim-idn: the cut is now the byte rule `ridx_schedule_pays`
    # (old 64-feature cut under -D MOJOLEARN_GBDT_RIDX_COST_RULE_OFF).
    # FAST: any width (SYM_RIDX_GENERAL, lane apple-fast-no-narrow-2).
    var use_ridx = SYM_RIDX_SPLITS_2031 and (
        SYM_RIDX_GENERAL
        or ridx_schedule_pays(len(fold_counts) + len(dynamic_fold_counts))
    )
    # `statCount` is `1 + point.GetColumnCount()` -- their `StochasticDer`
    # sizes `StatsToAggregate` as one weight column plus one der column
    # per APPROX DIMENSION (`pointwise_target_impl.h:186-188`, and
    # `multiclass_targets.cpp:31-42` for the multi-dimensional case, where
    # it is `1 + NumClasses` minus one for MultiClass's pinned class).
    # Every single-dimensional loss is 2 and that is the default.
    var active_fold_counts = fold_counts.copy()
    var active_one_hot = one_hot.copy()
    var active_cindex = cindex.copy()
    if dynamic_cindex.__bool__():
        if len(dynamic_fold_counts) == 0:
            raise Error("dynamic cindex requires its extended fold counts")
        active_fold_counts = dynamic_fold_counts.copy()
        active_one_hot = dynamic_one_hot.copy()
        active_cindex = dynamic_cindex.value().copy()
    elif len(dynamic_fold_counts) != 0 or len(dynamic_one_hot) != 0:
        raise Error("dynamic search layout requires a dynamic cindex")

    var stat_count = 1 + approx_dim
    var max_leaves = 1 << max_depth

    var layout = build_layout(active_fold_counts, active_one_hot)
    var blocks = blocks_for(layout, n_rows)
    var hist_cells_per_leaf = layout.hist_cells

    # their `TArchProps::SMCount()`, read from the device rather than
    # guessed -- but read from the POOL below (DEVIATION 2007a), not
    # re-queried per tree: the query stood here and cost 1.26 ms/call on
    # Metal. `replication_for` turns it into their grid x factor.

    var wide = (n_rows + 255) // 256
    if wide > 256:
        wide = 256
    if wide < 1:
        wide = 1

    # ---- THE POOL, which since 2026-08-21 carries the WHOLE setup ----
    # (see TTreeWorkspace's deviation block). A key mismatch means a
    # different dataset shape reached this searcher; rebuild everything.
    # DEVIATION 1892: the accumulator's liveness is part of the key.
    comptime _ACC_LIVE = acc_i32_is_live[hist2_smem_mode]()
    if (
        len(ws) == 0
        or ws[0].n_rows_key != n_rows
        or ws[0].stat_count_key != stat_count
        or ws[0].max_leaves_key != max_leaves
        or ws[0].n_features_key != len(active_fold_counts)
        or ws[0].hist_cells_per_leaf_key != hist_cells_per_leaf
        or ws[0].acc_live_key != _ACC_LIVE
    ):
        ws.clear()
        ws.append(TTreeWorkspace(
            ctx, layout, blocks, n_rows, stat_count, max_depth,
            _ACC_LIVE,
        ))
    # DEVIATION 2002: the per-tree canary nonce, bumped HERE -- while
    # `ws[0]` is still unborrowed, before the `ref` bindings below pin
    # it -- and folded into this tree's expected canary word. The
    # canary launch and the check live at the tree's one drain.
    ws[0].canary_nonce += UInt32(1)
    var canary_expect = DEAD_DEVICE_CANARY_MAGIC ^ ws[0].canary_nonce
    # DEVIATION 2007a: the machine constant, off the pool. Same integer
    # the deleted per-tree `get_attribute` returned, minus its 1.26 ms.
    var sm_count = ws[0].sm_count
    ref hist = ws[0].hist
    ref block_hist = ws[0].block_hist
    ref acc_i32 = ws[0].acc_i32
    ref dblocks = ws[0].dblocks
    ref qstats = ws[0].qstats
    ref width_plans = ws[0].width_plans
    ref p_off = ws[0].p_off
    ref p_sz = ws[0].p_sz
    ref hp_off = ws[0].hp_off
    ref hp_sz = ws[0].hp_sz
    ref h_off = ws[0].h_off
    ref h_sz = ws[0].h_sz
    ref cover_dev = ws[0].cover_dev
    ref h_cover = ws[0].h_cover
    ref part_stats = ws[0].part_stats
    ref stat_partials = ws[0].stat_partials
    ref flags = ws[0].flags
    ref seq = ws[0].seq
    ref gmap = ws[0].gmap
    ref sflags = ws[0].sflags
    ref new_index = ws[0].new_index
    ref new_stats = ws[0].new_stats
    ref chunk_zeros = ws[0].chunk_zeros
    ref chunk_offsets = ws[0].chunk_offsets
    ref leaf_zeros = ws[0].leaf_zeros
    ref ids_c = ws[0].ids_c
    ref zero_ids = ws[0].zero_ids
    ref h_zero_ids = ws[0].h_zero_ids
    ref dense_ids = ws[0].dense_ids
    ref leaf_values = ws[0].leaf_values
    ref h_leaf_values = ws[0].h_leaf_values
    ref ids_compute = ws[0].ids_compute
    ref h_ids_compute = ws[0].h_ids_compute
    ref sub_from = ws[0].sub_from
    ref sub_what = ws[0].sub_what
    ref h_sub_from = ws[0].h_sub_from
    ref h_sub_what = ws[0].h_sub_what
    ref skip = ws[0].skip
    ref out_score = ws[0].out_score
    ref out_bin = ws[0].out_bin
    ref winners_score = ws[0].winners_score
    ref winners_bf = ws[0].winners_bf
    ref sp_feats = ws[0].sp_feats
    ref sp_feats_h = ws[0].sp_feats_h
    ref sp_bins = ws[0].sp_bins
    ref sp_bins_h = ws[0].sp_bins_h
    ref h_wsc = ws[0].h_wsc
    ref h_wbf = ws[0].h_wbf
    ref flat_first = ws[0].flat_first
    ref flat_folds = ws[0].flat_folds
    ref flat_one_hot = ws[0].flat_one_hot
    ref bff = ws[0].bff
    ref ffw = ws[0].ffw
    ref bfr_off = ws[0].bfr_off
    ref bfr_mask = ws[0].bfr_mask
    ref bfr_shift = ws[0].bfr_shift
    ref bfr_first = ws[0].bfr_first
    ref bfr_folds = ws[0].bfr_folds
    ref bfr_oh = ws[0].bfr_oh
    ref bfr_bin = ws[0].bfr_bin

    # `argmaxBlockCount = Min(CeilDivide(binFeatureCountPerDevice, 256),
    # 64)` (`greedy_search_helper.cpp:439`), still needed for the score
    # launches below; the buffers it sizes live in the pool.
    var argmax_blocks = sym_argmax_blocks_for(hist_cells_per_leaf)
    comptime if monotone:
        # (lane w1089d) the monotone score launch's blocks: the plain ones,
        # cut to its scratch (`isotonic_device.iso_score_blocks`); the winner
        # reduce after it reads as many. Once per tree.
        if not iso_search.__bool__() or stat_count != 2:
            raise Error(
                "monotone_constraints on symmetric trees: the search needs"
                " the fit's monotone buffers and a loss of one dimension (an"
                " internal bookkeeping fault; please report it)"
            )
        if enqueue_only:
            raise Error(
                "monotone_constraints on symmetric trees: such a fit runs the"
                " host loop's rounds (an internal bookkeeping fault; please"
                " report it)"
            )
        if iso_search.value().score_blocks < argmax_blocks:
            argmax_blocks = iso_search.value().score_blocks
    comptime if weighted:
        # (lane w1089d) model_size_reg: this tree's column weights into the
        # pool's, which every level's score launch reads (one copy a tree;
        # this call's one drain settles it before the caller writes its list
        # again)
        # (lane w1089e) the weights are a row a level (`gbdt/methods/
        # model_size_reg.mojo`, THE LEVELS OF A TREE): the caller copied the
        # tree's rows to the fit's device table before this call (this
        # call's one drain settles that copy before the caller writes its
        # list again), and each level's launch below writes the pool's
        # weights from its row and the tree's winners so far.
        if (
            enqueue_only or not size_levels.__bool__() or not size_keys.__bool__()
            or len(size_levels.value()) < max_depth * len(active_fold_counts)
            or len(size_keys.value()) < len(active_fold_counts)
        ):
            raise Error(
                "model_size_reg: the tree's column weights do not cover its"
                " layout, or the search returns undrained (an internal"
                " bookkeeping fault; please report it)"
            )

    if enqueue_only:
        comptime if level_draws:
            # (audit w1086ba) this arm returns with nothing drained, and the
            # drained arm's one drain ("sym.drain" below) is what settles the
            # copy of the tree's drawn rows before the next tree writes their
            # host words again. The pointwise searcher refuses the same pair
            raise Error(
                "rsm below 1: a fit that draws features a level runs the"
                " host loop's rounds (an internal bookkeeping fault; please"
                " report it)"
            )
        if random_strength != Float32(0.0):
            raise Error(
                "run_tree_layout_traced(enqueue_only=True): random_strength"
                " needs the score std dev, a host reduction"
                " (compute_target_std_dev); take the drained path"
            )
        if not (
            gate.__bool__() and bf_table.__bool__()
            and structure_out.__bool__() and words_out.__bool__()
        ):
            raise Error(
                "run_tree_layout_traced(enqueue_only=True) needs gate,"
                " bf_table, structure_out and words_out"
            )
        if trace.enabled:
            raise Error(
                "run_tree_layout_traced(enqueue_only=True): an identity trace"
                " records host copies per tree; take the drained path"
            )

    # ---- per-tree state, the only part the pool cannot carry over ----
    # their `CreateInitialSubsets`' root partition and `FillBuffer` zeroing,
    # on the device (lane t3-gbdt-greedy-on-device-loop: the host fill of
    # `h_off` / `h_sz` and its two uploads per tree are gone; same words, and
    # an enqueued-ahead round no longer shares a host staging buffer with
    # the round before it).
    ctx.enqueue_function[root_partition_kernel](
        p_off.unsafe_ptr(), p_sz.unsafe_ptr(), Int32(max_leaves), Int32(n_rows),
        grid_dim=((max_leaves + LEAF_FILL_BLOCK - 1) // LEAF_FILL_BLOCK, 1, 1),
        block_dim=(LEAF_FILL_BLOCK, 1, 1),
    )
    # ================= DEVIATION 2007b =================
    # The `hp_off`/`hp_sz` root seeds that stood here (two uploads per
    # tree) are DELETED: both buffers are WRITE-ONLY in this driver.
    # Their only other reference is `update_partitions_and_plan_kernel`'s
    # output arguments -- the `partsCpu` mirror the kernel stores and
    # nothing reads, because ours are ordinary device buffers instead of
    # pinned host memory (the forced deviation in
    # `gpu_util/gpu_data/partitions.mojo`'s block). The standing proof
    # the seed is not load-bearing: `checks/plan_fusion_check.mojo` seeds
    # this pair with POISON on purpose and compares every WRITTEN word
    # per cell against a host oracle -- the check's own design treats the
    # pre-kernel contents as meaningless.
    # ====================================================
    # ================= DEVIATION 2008b =================
    # The per-tree `enqueue_memset(hist, 0)` that stood next is DELETED,
    # the same argument class as 1892's `acc_i32` memset elision directly
    # below. No cell of `hist` is read before it is written: the level
    # loop's writeback kernels (`write_reduces_histograms_kernel`,
    # `write_reduces_from_fixed_kernel[True/False]`,
    # `kernel/histogram_utils.mojo`) STORE unconditionally over every
    # (compute leaf, stat, bin) cell -- DEVIATION 2008a's coverage
    # argument, spelled at the level loop -- so depth 0's only live slot
    # is fully overwritten before `scan_histograms_kernel` reads it, and
    # every deeper slot receives its parent from `copy_histograms_*` at
    # split time before anything reads it. The identity trace hashes only
    # the LIVE PREFIX at each depth (its rule 3), which is exactly the
    # written set, so the traced hashes cannot see the deleted zeros
    # either. `hist_cells` floats of zeroing per tree bought nothing.
    # ====================================================
    # DEVIATION 1892: the accumulator memset is dead work under a float
    # flush -- `NUMERIC_FAST` on a float-atomics column with the
    # warp-private `hist2` arm never writes OR reads `acc_i32` (the file's
    # own fused-bridge notes say so in as many words), so `hist_cells` of
    # Int32 zeroing per tree bought nothing. Gated on the same comptime
    # truth the bridge arms read; the fixed-point builds keep it
    # byte-for-byte.
    comptime if _ACC_LIVE:
        enqueue_fill(ctx, acc_i32, Int32(0))

    # See the note in `run_tree`: one scale serves both accumulated planes,
    # so the bound is the larger of the two sums of magnitudes, and
    # `choose_scale` owns the derivation rather than a fourth copy of it.
    # ================= DEVIATION 95 =================
    # THE SCALE IS DERIVED ON THE DEVICE when the caller hands the
    # magnitudes buffer: `choose_scale_kernel` reproduces the host
    # function bit-for-bit (both are the same exact integer search once
    # the snap is a power of two), and the kernels read the scale from
    # device memory -- so the boosting loop's per-tree magnitudes drain,
    # the LAST drain besides the tree's own, is gone. This whole
    # apparatus is OURS, not CatBoost's: their GPU histograms are float
    # atomicAdd, tagged non_deterministic, and need no scale at all. The
    # fixed-point accumulator is the price of the bitwise-determinism
    # thesis; this deviation makes that price one kernel launch instead
    # of a drain. Callers without a magnitudes buffer (the checks) keep
    # the host derivation and pay one async upload, no drain.
    # ================================================
    var fixed_scale = rebind[MutPointer[Float32, MutAnyOrigin]](
        ws[0].scale_dev.unsafe_ptr()
    )
    if mags_dev:
        ctx.enqueue_function[choose_scale_kernel](  # small-launch(n_rows: a scalar operand of the scale snap): one thread of control plane reading two magnitudes, no walk
            rebind[MutPointer[Float32, MutAnyOrigin]](
                mags_dev.value().unsafe_ptr()
            ),
            Int32(n_rows), fixed_scale,
            grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
        )
        # enqueued before `mgr` exists; the launch counter misses this
        # one launch, which is a diagnostic and not a budget
    else:
        var mag = Float64(weight_magnitude)
        if mag < 0.0:
            mag = -mag
        var gmag = Float64(gradient_magnitude)
        if gmag < 0.0:
            gmag = -gmag
        if gmag > mag:
            mag = gmag
        ws[0].h_scale.unsafe_ptr().unsafe_store(
            0, Float32(choose_scale(mag, n_rows))
        )
        ctx.enqueue_copy(
            dst_buf=ws[0].scale_dev, src_ptr=ws[0].h_scale.unsafe_ptr()
        )

    # lane/sym-quality: the gradient planes onto this tree's fixed-point
    # grid before the first histogram (`snap_gradients_to_scale_kernel`), so
    # the float partition totals and the quantized histograms sum the same
    # values and `right = total - left` carries no dither mismatch. Only
    # where a histogram quantizes at all (`_ACC_LIVE`); a float-flush build
    # sums floats on both sides.
    comptime if _ACC_LIVE:
        enqueue_snap_gradients(ctx, stats, n_rows, stat_count, fixed_scale)

    # ================================================================
    # Their `TGreedyTreeLikeStructureSearcher::FitImpl`
    # (`structure_searcher_template.h:41`):
    #
    #     TPointsSubsets subsets = searchHelper.CreateInitialSubsets(...);
    #     while (true) {
    #         searchHelper.ComputeOptimalSplits(&subsets);
    #         if (!searchHelper.SplitLeaves(&subsets, ...)) break;
    #     }
    #
    # Two phases per level. Theirs blocks the host exactly TWICE in them:
    # `bestProps.Read(propsCpu)` (`greedy_search_helper.cpp:517`) and the
    # leaf-size read in `RebuildLeavesSizes`
    # (`split_properties_helper.cpp:802`). This loop blocks NOT AT ALL:
    # the winner is resolved and packed on the device
    # (`kernel/split_resolve.mojo`, DEVIATION BLOCK), every level is
    # enqueued blind (DEVIATION 94 inside the loop), and the single drain
    # of the whole tree sits after the loop, where the gates walk the
    # winner records level by level.
    #
    # THE BUDGET IS NOT ARMED HERE, AND THAT IS DELIBERATE.
    #
    # `sync_budget` is OURS. CatBoost counts no drains and refuses none
    # (`gpu_single_worker.mojo`, DEVIATION BLOCK). It was written as a
    # debugging aid, because an older driver called `synchronize` nine times
    # per level and nobody could see the total.
    #
    # It was then left ARMED on this path at `2 * max_depth + 1`, which made
    # a counter into a RUNTIME FAILURE MODE OF THE LIBRARY. A fit could raise
    # "sync budget exceeded" for a reason that has nothing to do with the
    # caller's data, their parameters, or their device, and CatBoost cannot
    # fail that way because it does not count. Worse, the number is a
    # prediction about our own future code: any correct change that needs one
    # more drain turns into an exception at a call site that did nothing
    # wrong.
    #
    # A diagnostic belongs where assertions belong. The default is unbounded,
    # the counters stay because they cost nothing and are worth reading, and
    # the CHECKS pass the tight budget so the drain discipline is still
    # enforced against a fixture rather than against a user.
    # ================================================================
    var mgr = TCudaManager(ctx.copy(), sync_budget=sync_budget)

    # ============ `CreateInitialSubsets`' ScoreStdDev ==================
    # `greedy_search_helper.cpp:383-388`, verbatim:
    #
    #     if (Options.RandomStrength) {
    #         ScoreStdDev = Options.RandomStrength * ComputeTargetStdDev(target);
    #     } else {
    #         ScoreStdDev = 0;
    #     }
    #
    # ONCE PER TREE, before any level, and `Options.RandomStrength` has
    # ALREADY been multiplied by the boosting loop's model-length
    # multiplier (`greedy_subsets_searcher.h:73-76`,
    # `options.RandomStrength *= randomStrengthMult`). That is why this
    # parameter is `random_strength` and not `random_strength * mult`: the
    # caller does the multiply, exactly where their `CreateStructureSearcher`
    # does it.
    #
    # THE TARGET IS THE BOOTSTRAPPED ONE. Their `ComputeTarget` runs
    # `StochasticDer(bootstrapConfig, ...)` and the std dev is taken from
    # its output (`greedy_search_helper.cpp:381-385`), so a bootstrap that
    # scales the planes scales the noise with them. `stats` here is
    # post-bootstrap for the same reason.
    #
    # AND ON THIS ARM THE NOISE CANCELS -- see the block in
    # `kernel/compute_scores.mojo`. It is computed, launched and paid for
    # anyway, because that is their code; what it buys is that the day the
    # two calcers stop being seeded alike, this arm is already correct.
    var score_std_dev = Float32(0.0)
    if random_strength != Float32(0.0):
        score_std_dev = Float32(
            Float64(random_strength)
            * compute_target_std_dev(
                ctx,
                stats,
                n_rows,
                stat_count,
                n_rows,
                multiclass_optimization,
                sm_count,
            )
        )

    # their `TGreedySearchHelper::Random`, a `TGpuAwareRandom` shared by the
    # whole fit and drawn from ONCE PER `ComputeOptimalSplits` call, i.e.
    # per LEVEL (`greedy_search_helper.cpp:468`, `:489`, `:510`).
    # DEVIATION 139: theirs is one stream across every tree of the fit;
    # this one is re-seeded per tree from the caller's `random_seed`,
    # because `run_tree_layout` owns the level loop and the boosting loop
    # owns the trees. Per-level draws still differ, a fit is still
    # reproducible from its seed, and the noise cancels on this arm anyway.
    var level_rand = TRandom(random_seed)

    var n_live = 1
    # grid sizing bound: with no per-level size read (DEVIATION 94) the
    # largest live leaf is unknown until the tree is done, and `n_rows`
    # bounds it at every level; the kernels stride actual leaf ranges.
    var max_live_rows = n_rows

    for depth in range(max_depth):
        # `Random.NextUniformL()`, one draw per level, BEFORE the launch
        # and regardless of which calcer the score function selects.
        var level_seed = level_rand.next_uniform_l()
        # ============ ComputeOptimalSplits ============
        # their `greedy_search_helper.cpp:398`. Their `leavesToSplit` for a
        # symmetric tree is every live leaf, which is `dense_ids`.

        # their `SplitPropsHelper.BuildNecessaryHistograms(subsets)`
        # (`split_properties_helper.cpp:1283`).
        #
        # THE HALVING. A level does not build `2^depth` histograms. It builds
        # the SMALLER child of each pair and derives the larger as
        # `parent - smaller`, because the larger's slot already holds the
        # parent, put there by `copy_histograms_kernel` at split time (their
        # `CopyHistogram`, `split_points.cpp:326`).
        # ================= DEVIATION 94 =================
        # ONE DRAIN PER TREE, NOT PER LEVEL. Their host blocks every level
        # (`bestProps.Read` + `RebuildLeavesSizes`) because a CUDA
        # pinned-memory read costs ~5 us; this box's drain costs ~191 us
        # plus a queue-empty bubble, and at covtype scale those six waits
        # were the largest term of the tree. So every level is enqueued
        # BLIND -- no host read anywhere in this loop -- and the winners,
        # final sizes and gates are handled ONCE after it. What made the
        # per-level sizes load-bearing, and what replaces each use:
        #
        # * their smaller-child choice (`:1318`) picked which sibling to
        #   COMPUTE, the other derived by subtraction. That choice moved
        #   ON-DEVICE (`plan_level_kernel`, reading the `p_sz` the
        #   partition update just wrote) rather than becoming static:
        #   DEVIATION 136 measured that WHICH sibling is computed DOES
        #   change histogram bits (the fixed-point cells round through
        #   `Float32(Int(q))/fixed_scale` BEFORE the float32 subtraction),
        #   and their tie lands on the RIGHT child -- see
        #   `plan_level_kernel`'s docstring for the full correction.
        # * their `NonZeroLeaves`/`ZeroLeaves` split skipped empty
        #   leaves' builds and zeroed their slots. The compute slots were
        #   first zeroed UNCONDITIONALLY before the build; DEVIATION 2008a
        #   then retired that pass too, because the writeback kernels
        #   STORE every compute cell unconditionally and an empty leaf's
        #   zeros arrive through the zeroed block scratch (or the
        #   self-zeroed accumulator) they store from -- the empty-leaf
        #   logic is subsumed without sizes AND without a zero pass.
        # * grid sizing used the level's largest leaf; it now uses
        #   `n_rows`, a safe upper bound (kernels stride leaf ranges).
        # * the gates and the split record move to the post-loop walk,
        #   with a MULTI-level rollback on the rare stop (the same
        #   left-child-keeps-parent-offset argument as the old one-level
        #   rollback, applied k times).
        # `dense_ids` holds 0..max_leaves-1, so the left children ARE its
        # prefix and the right children ARE `dense_ids + half`: the whole
        # level plan costs no host fill and no upload.
        # ================================================================
        var half = n_live // 2
        var planned = use_subtraction and depth > 0
        var n_compute = n_live
        if planned:
            n_compute = half
            # their smaller-child choice (`:1318`) was `plan_level_kernel`
            # here, reading the `p_sz` the previous level's partition
            # update just wrote; DEVIATION 210 folds that store into the
            # update's border branch (`update_partitions_and_plan_kernel`),
            # so `ids_compute`/`sub_from`/`sub_what` already hold this
            # level's plan and the launch is gone.
        var level_ids = ids_compute.unsafe_ptr()
        if not planned:
            # the static plan: the dense prefix (`zero_ids` holds a copy
            # of the dense sequence; `ids_compute` holds the planner's
            # output from some earlier level and cannot be trusted here)
            level_ids = rebind[type_of(level_ids)](
                zero_ids.unsafe_ptr()
            )

        # ================= DEVIATION 2008a =================
        # `zero_histograms_kernel` over the compute slots stood here --
        # their `ZeroLeavesHistograms`, 1 launch per level, 6/tree at
        # depth 6 -- and is DELETED from THIS driver only: every cell it
        # zeroed is unconditionally overwritten before the next reader
        # (`scan_histograms_kernel` below).
        #
        # THE COVERAGE ARGUMENT. `hist` is only ever written from
        # `launch_histograms_for_blocks`' writeback kernels (the
        # histogram kernels themselves touch `block_hist`/`acc_i32`, never
        # `hist`). All three writeback arms
        # (`write_reduces_histograms_kernel`,
        # `write_reduces_from_fixed_kernel[True/False]`,
        # `kernel/histogram_utils.mojo:600-756`) end in an UNGUARDED
        # `dst_histogram.unsafe_store(dst, val)` for every thread with
        # `bin_feature_id < bin_features_in_block`, on a grid of exactly
        # (ceil(total_folds/128)*128, n_compute, stat_count) -- so each
        # block stores its full [block_first_bin, +total_folds) span for
        # every compute leaf and stat. The blocks partition the flat bins
        # exactly: `build_layout` sets `hist_cells = sum(folds)` and
        # `blocks_for` walks the same features in the same order
        # (`gpu_data/feature_blocks.mojo:41-66`,
        # `compressed_index_builder.mojo`), so the per-block spans tile
        # [0, hist_cells_per_leaf) with no gap. An EMPTY leaf's stores
        # are zeros, sourced from the per-block scratch memset (their
        # `ZeroBuffer`, above the kernel dispatch) on the float and
        # bridge arms.
        #
        # THE `scratch_dead` ARM, VERIFIED EXPLICITLY (POLICY_ONE_BYTE on
        # the i32 routes, which SKIPS the scratch memset): its writeback
        # is `write_reduces_from_fixed_kernel[False]`. Read the kernel:
        # `val` starts at 0.0; `q != 0` converts and self-zeroes the
        # accumulator cell; `q == 0` with `read_scratch == False` leaves
        # `val` at 0.0; and the store at the bottom runs in EITHER case
        # -- it sits outside the `q` branch. So no cell is left unwritten
        # where q == 0: the cell is written WITH ZERO. The q-is-zero case
        # is sound because `acc_i32` is all-zero between levels: the
        # per-tree memset at the tree top establishes it and every nonzero cell a
        # histogram kernel writes is visited and re-zeroed by this same
        # writeback (`:738`), whose grid covers every span the histogram
        # kernels can write.
        #
        # Derived slots never needed the zero: the right sibling's slot
        # holds the parent via `copy_histograms_*` and is subtracted in
        # place. `zero_histograms_kernel` itself STAYS -- `run_one_level`,
        # `run_tree`, the depthwise driver and the checks still call it.
        # Bit-inert: a store of X over 0 and a store of X over stale
        # bytes are the same X.
        # ====================================================
        times.begin(ctx)

        # DEVIATION 2031: `ridx_stats` routes the gather kernels' stat
        # loads through `row_index` when the flag holds; False is the
        # shipped byte-for-byte default.
        comptime if SYM_GROUP_WIDTH_2581:
            # DEVIATION 2581: the per-group-width histogram launch.
            if planned:
                if use_ridx:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, True,
                        False, SYM_GROUP_WIDTH_2581,
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz,
                        ids_compute, dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                        qstats=Optional(qstats.copy()), width_plans=width_plans,
                    )
                else:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, False,
                        False, SYM_GROUP_WIDTH_2581,
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz,
                        ids_compute, dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                        qstats=Optional(qstats.copy()), width_plans=width_plans,
                    )
            else:
                if use_ridx:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, True,
                        False, SYM_GROUP_WIDTH_2581,
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz, zero_ids,
                        dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                        qstats=Optional(qstats.copy()), width_plans=width_plans,
                    )
                else:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, False,
                        False, SYM_GROUP_WIDTH_2581,
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz, zero_ids,
                        dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                        qstats=Optional(qstats.copy()), width_plans=width_plans,
                    )
        else:
            if planned:
                if use_ridx:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, True
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz, ids_compute,
                        dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                    )
                else:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, False
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz, ids_compute,
                        dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                    )
            else:
                if use_ridx:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, True
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz, zero_ids,
                        dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                    )
                else:
                    gbdt_hist_dispatch[
                        hist2_smem_mode, False
                    ](
                        device_plan,
                        ctx, dblocks, depth, n_compute, n_rows, stat_count,
                        max_leaves, sm_count, fixed_scale,
                        active_cindex, row_index, stats, p_off, p_sz, zero_ids,
                        dense_ids,
                        hist, acc_i32, block_hist, hist_cells_per_leaf,
                        symmetric_policy=True,
                    )
        mgr.stream_kernel()

        # TOMBSTONE: MOJOLEARN_TREES_C45_GBDT (DELETE-ARM, IDENTICAL fused symmetric scan+score, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at ca88825ff9.
        # Restore: git apply experiments/removed/MOJOLEARN_TREES_C45_GBDT.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
        # TOMBSTONE: MOJOLEARN_GBDT_FUSED_SCAN_OFF (the unfused scan + subtract + pstats branch) deleted 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_FUSED_SCAN_OFF.purge-trees.patch
        # DEVIATION 3110: scan (+ subtract) and pstats phase 1 in one
        # launch, then phase 2; the same bytes as the branch below.
        var fused_launches = enqueue_fused_scan_sub_pstats(
            ctx, use_ridx, planned and half > 0,
            rebind[MutPointer[UInt32, MutAnyOrigin]](level_ids), sub_from,
            flat_first, flat_folds, flat_one_hot,
            len(active_fold_counts), hist_cells_per_leaf, hist,
            n_compute, n_live, stat_count, n_rows,
            dense_ids, p_off, p_sz, stats, row_index,
            stat_partials, part_stats, sm_count,
        )
        for _ in range(fused_launches):
            mgr.stream_kernel()
        times.end(ctx, "sym.hist")
        if trace.enabled:
            trace.record_device(
                ctx,
                tree_tag + ".depth" + _sym_dd2(depth) + ".hist",
                hist,
                count=n_live * stat_count * hist_cells_per_leaf,
            )

        # ---- identity checkpoint: the level's per-leaf totals ---------
        # `part_stats` is the REDUCED `[leaf][stat]` result the score
        # kernel reads -- the logical buffer, never the machine-sized
        # `stat_partials` scratch (identity_trace rule 3 names exactly
        # that buffer as the wrong one).
        if trace.enabled:
            trace.record_device(
                ctx,
                tree_tag + ".depth" + _sym_dd2(depth) + ".pstats",
                part_stats,
                count=n_live * stat_count,
            )
        times.begin(ctx)

        # `bff` and `ffw` are their `subsets->BinFeatures` and
        # `subsets->FeatureWeights`, built once above this loop because that
        # is where `CreateInitialSubsets` builds them
        # (`split_properties_helper.cpp:1063`, `:1075-1076`).
        # `ComputeOptimalSplits` reads them as its two arguments at
        # `greedy_search_helper.cpp:455-456` and allocates neither. NOTHING
        # in this loop is allocated any more.
        # `switch (scoreFunction)` (`compute_scores.cu:201-219`): their
        # runtime option selects the calcer; ours selects the comptime
        # kernel arm. Cosine is their GPU default and pairs with
        # NewtonCosine onto one calcer, L2 with NewtonL2 onto the other,
        # exactly as the kernel's docstring lays out.
        comptime if weighted:
            # (lane w1089e) model_size_reg: this level's weights into the
            # pool's, which the score launch below reads: the level's staged
            # row, 1 where an earlier level of this tree split on the
            # statistic (`kernel/size_reg_weights.mojo`; the winners so far
            # are on the device only). One launch a level, no copy and no
            # wait; chosen at compile time.
            ref sz_levels = size_levels.value()
            ref sz_keys = size_keys.value()
            var sz_columns = len(active_fold_counts)
            ctx.enqueue_function[size_level_weights_kernel](
                winners_bf.unsafe_ptr(), Int32(depth),
                bff.unsafe_ptr(), Int32(hist_cells_per_leaf),
                sz_keys.unsafe_ptr(),
                sz_levels.unsafe_ptr().unsafe_offset(depth * sz_columns),
                Int32(sz_columns),
                ffw.unsafe_ptr(),
                grid_dim=((sz_columns + SIZE_REG_BLOCK - 1) // SIZE_REG_BLOCK, 1, 1),
                block_dim=(SIZE_REG_BLOCK, 1, 1),
            )
            mgr.stream_kernel()
            # the tables are read by the launch just queued: named past it
            _ = sz_levels.unsafe_ptr()
            _ = sz_keys.unsafe_ptr()
        comptime if monotone:
            # (lane w1089d) monotone constraints on symmetric trees: the
            # level's linear order of its leaves from the winners so far
            # (they are on the device only), then the launch below with each
            # candidate's leaves folded through the projection
            # (`kernel/isotonic_scores.mojo`). The grid's blocks are
            # `argmax_blocks`, cut above to the launch's scratch; the records
            # are the plain launch's, so everything after it is unchanged.
            # Two launches a level, no copy and no wait.
            ref iso = iso_search.value()
            ctx.enqueue_function[iso_order_kernel](
                winners_bf.unsafe_ptr(), Int32(depth),
                iso.d_cell_sign.unsafe_ptr(), Int32(hist_cells_per_leaf),
                Int32(n_live),
                iso.d_order.unsafe_ptr(), iso.d_meta.unsafe_ptr(),
                grid_dim=((n_live + ISO_ORDER_BLOCK - 1) // ISO_ORDER_BLOCK, 1, 1),
                block_dim=(ISO_ORDER_BLOCK, 1, 1),
            )
            mgr.stream_kernel()
            # the level's skip bytes: the pool's all-zero row, or (rsm below
            # 1) this level's own row of the tree's drawn rows
            var iso_skip = rebind[MutPointer[UInt8, MutAnyOrigin]](skip.unsafe_ptr())
            comptime if level_draws:
                ref iso_rows = level_rows.value()
                iso_skip = rebind[MutPointer[UInt8, MutAnyOrigin]](
                    iso_rows.unsafe_ptr().unsafe_offset(depth * hist_cells_per_leaf)
                )
            if (
                score_function == SCORE_FUNCTION_L2
                or score_function == SCORE_FUNCTION_NEWTON_L2
            ):
                ctx.enqueue_function[
                    iso_optimal_splits_kernel[SCORE_FUNCTION_L2]
                ](
                    iso_skip, Int32(hist_cells_per_leaf),
                    bff.unsafe_ptr(), ffw.unsafe_ptr(),
                    hist.unsafe_ptr(), part_stats.unsafe_ptr(),
                    iso.d_order.unsafe_ptr(), iso.d_meta.unsafe_ptr(),
                    iso.d_cell_sign.unsafe_ptr(),
                    Int32(n_live),
                    l2_leaf_reg,
                    Float32(0.0),
                    level_seed,
                    iso.d_stack.unsafe_ptr(), Int32(iso.stack_pools),
                    out_score.unsafe_ptr(), out_bin.unsafe_ptr(),
                    grid_dim=(argmax_blocks, 1, 1),
                    block_dim=(SCORE_BLOCK_SIZE, 1, 1),
                )
            else:
                ctx.enqueue_function[
                    iso_optimal_splits_kernel[SCORE_FUNCTION_COSINE]
                ](
                    iso_skip, Int32(hist_cells_per_leaf),
                    bff.unsafe_ptr(), ffw.unsafe_ptr(),
                    hist.unsafe_ptr(), part_stats.unsafe_ptr(),
                    iso.d_order.unsafe_ptr(), iso.d_meta.unsafe_ptr(),
                    iso.d_cell_sign.unsafe_ptr(),
                    Int32(n_live),
                    l2_leaf_reg,
                    score_std_dev,
                    level_seed,
                    iso.d_stack.unsafe_ptr(), Int32(iso.stack_pools),
                    out_score.unsafe_ptr(), out_bin.unsafe_ptr(),
                    grid_dim=(argmax_blocks, 1, 1),
                    block_dim=(SCORE_BLOCK_SIZE, 1, 1),
                )
            # the buffers are read by the launches just queued: named past them
            _ = iso.d_stack.unsafe_ptr()
            comptime if level_draws:
                _ = level_rows.value().unsafe_ptr()
        elif level_draws:
            # (lane w1074b) rsm below 1: the launches below with this
            # level's own row of skip bytes in the pool's all-zero one (the
            # features the level did not draw have no candidate; the row was
            # staged before the tree, `TLevelDrawWorkspace.stage_tree`). The
            # same kernel, grid and records, so everything after the launch
            # is unchanged; an offset a level, no launch, copy or wait.
            ref lv_rows = level_rows.value()
            if (
                score_function == SCORE_FUNCTION_L2
                or score_function == SCORE_FUNCTION_NEWTON_L2
            ):
                ctx.enqueue_function[
                    compute_optimal_splits_kernel[SCORE_FUNCTION_L2]
                ](
                    lv_rows.unsafe_ptr().unsafe_offset(depth * hist_cells_per_leaf),
                    Int32(hist_cells_per_leaf),
                    bff.unsafe_ptr(), ffw.unsafe_ptr(),
                    hist.unsafe_ptr(),
                    part_stats.unsafe_ptr(), Int32(stat_count), dense_ids.unsafe_ptr(),
                    Int32(n_live),
                    Int32(1) if multiclass_optimization else Int32(0),
                    l2_leaf_reg,
                    Float32(0.0),
                    level_seed,
                    out_score.unsafe_ptr(), out_bin.unsafe_ptr(),
                    grid_dim=(argmax_blocks, 1, 1),
                    block_dim=(SCORE_BLOCK_SIZE, 1, 1),
                )
            else:
                ctx.enqueue_function[
                    compute_optimal_splits_kernel[SCORE_FUNCTION_COSINE]
                ](
                    lv_rows.unsafe_ptr().unsafe_offset(depth * hist_cells_per_leaf),
                    Int32(hist_cells_per_leaf),
                    bff.unsafe_ptr(), ffw.unsafe_ptr(),
                    hist.unsafe_ptr(),
                    part_stats.unsafe_ptr(), Int32(stat_count), dense_ids.unsafe_ptr(),
                    Int32(n_live),
                    Int32(1) if multiclass_optimization else Int32(0),
                    l2_leaf_reg,
                    score_std_dev,
                    level_seed,
                    out_score.unsafe_ptr(), out_bin.unsafe_ptr(),
                    grid_dim=(argmax_blocks, 1, 1),
                    block_dim=(SCORE_BLOCK_SIZE, 1, 1),
                )
            # the rows are read by the launch just queued: named past it
            _ = lv_rows.unsafe_ptr()
        else:
            if (
                score_function == SCORE_FUNCTION_L2
                or score_function == SCORE_FUNCTION_NEWTON_L2
            ):
                ctx.enqueue_function[
                    compute_optimal_splits_kernel[SCORE_FUNCTION_L2]
                ](
                    skip.unsafe_ptr(), Int32(hist_cells_per_leaf),
                    bff.unsafe_ptr(), ffw.unsafe_ptr(),
                    hist.unsafe_ptr(),
                    part_stats.unsafe_ptr(), Int32(stat_count), dense_ids.unsafe_ptr(),
                    Int32(n_live),
                    Int32(1) if multiclass_optimization else Int32(0),
                    l2_leaf_reg,
                    # `ScoreStdDev, Random.NextUniformL()` -- the last two
                    # arguments of every `ComputeOptimalSplits*` launch
                    # (`greedy_search_helper.cpp:466-468`). The L2 calcer has
                    # NO noise term at all (`score_calcers.cuh:40-69`), so the
                    # constant zero here is their asymmetry and not a gap; the
                    # seed is still handed over so both arms consume the same
                    # stream.
                    Float32(0.0),
                    level_seed,
                    out_score.unsafe_ptr(), out_bin.unsafe_ptr(),
                    grid_dim=(argmax_blocks, 1, 1),
                    block_dim=(SCORE_BLOCK_SIZE, 1, 1),
                )
            else:
                ctx.enqueue_function[
                    compute_optimal_splits_kernel[SCORE_FUNCTION_COSINE]
                ](
                    skip.unsafe_ptr(), Int32(hist_cells_per_leaf),
                    bff.unsafe_ptr(), ffw.unsafe_ptr(),
                    hist.unsafe_ptr(),
                    part_stats.unsafe_ptr(), Int32(stat_count), dense_ids.unsafe_ptr(),
                    Int32(n_live),
                    Int32(1) if multiclass_optimization else Int32(0),
                    l2_leaf_reg,
                    # `ScoreStdDev, Random.NextUniformL()`
                    # (`greedy_search_helper.cpp:466-468`). Cosine is the only
                    # calcer of the five that reads them
                    # (`score_calcers.cuh:159-167`).
                    score_std_dev,
                    level_seed,
                    out_score.unsafe_ptr(), out_bin.unsafe_ptr(),
                    grid_dim=(argmax_blocks, 1, 1),
                    block_dim=(SCORE_BLOCK_SIZE, 1, 1),
                )
        mgr.stream_kernel()
        times.end(ctx, "sym.score")

        # THE WINNER IS RESOLVED ON THE DEVICE and the split descriptors
        # are packed there too, so the split chain below is enqueued
        # WITHOUT a host read: their `bestProps.Read` + host block-winner
        # reduce (`greedy_search_helper.cpp:517-529`) + `MakeSplit`'s pack
        # and upload (`split_properties_helper.cpp:872-905`) become one
        # kernel, and this level's ONLY blocking read is the combined
        # drain below. DEVIATION BLOCK in `kernel/split_resolve.mojo`:
        # same sequential reduce order, same tie rule (higher score, tie
        # to the smaller bin-feature), same descriptors; the gates their
        # host applies BEFORE splitting are applied by ours AFTER the
        # drain, with a one-level rollback on the rare stop.
        if fused_split_chain_ok(max_live_rows):
            # DEVIATION 3110: resolve + pack + flags + partition phase 1 in
            # one launch, then partition phases 2 and 3.
            times.begin(ctx)
            var split_launches = enqueue_fused_resolve_split_partition(
                ctx, out_score, out_bin, argmax_blocks,
                bfr_off, bfr_mask, bfr_shift, bfr_first, bfr_folds,
                bfr_oh, bfr_bin, depth, n_live,
                winners_score, winners_bf, sp_feats, sp_bins, ids_c,
                active_cindex, row_index, p_off, p_sz, dense_ids,
                flags, seq, max_live_rows,
                chunk_zeros, chunk_offsets, leaf_zeros, gmap, sflags,
                sm_count,
            )
            for _ in range(split_launches):
                mgr.stream_kernel()
            times.end(ctx, "sym.split.partition")
        else:
            times.begin(ctx)
            enqueue_symmetric_level_winner(
                ctx, out_score, out_bin, argmax_blocks,
                bfr_off, bfr_mask, bfr_shift, bfr_first, bfr_folds,
                bfr_oh, bfr_bin, depth, n_live,
                winners_score, winners_bf, sp_feats, sp_bins, ids_c,
            )
            mgr.stream_kernel()
            times.end(ctx, "sym.winner")

            times.begin(ctx)
            # `numBlocks.x = (leavesCount > 4 ? 2 : 4) * TArchProps::SMCount()`
            # (`split_points.cu:563`): MACHINE-sized, like every strided grid in
            # their file; `wide` was data-sized and is not what their grid x
            # means.
            enqueue_symmetric_split_flags(
                ctx, active_cindex, row_index, p_off, p_sz, dense_ids,
                sp_feats, sp_bins, flags, seq, n_live, sm_count,
            )
            mgr.stream_kernel()
            times.end(ctx, "sym.split.flags")
            times.begin(ctx)

            launch_stable_partition_routed[HIST_BUILD_MODE == NUMERIC_IDENTICAL](
                ctx, n_live, max_live_rows, dense_ids, p_off, p_sz, flags,
                chunk_zeros, chunk_offsets, leaf_zeros, gmap, sflags,
                sm_count=sm_count,
            )
            mgr.stream_kernel()
            times.end(ctx, "sym.split.partition")
        times.begin(ctx)

        # their `TSplitPointsKernel::Run` (`split_points.cpp:64-136`), the
        # whole if/else in one call because it is one function of theirs.
        #
        # It branches on the largest leaf being split. At or under 1024 rows
        # every leaf is staged in shared memory and permuted in place, ONE
        # launch for the index and every stat column together
        # (`split_points.cpp:113-135`, grid width `1 + statCount` at
        # `split_points.cu:105`). Above it, `CopyInLeaves` then
        # `GatherInLeaves` per chunk of eight stat columns, then one more pair
        # for the index (`split_points.cpp:66-111`). Both arms touch only
        # `[part.Offset, part.Offset + part.Size)`, so rows outside a
        # splitting leaf are neither read nor written.
        #
        # This replaces a gather into a second full plane followed by a copy
        # of the ENTIRE `stat_count * n_rows` buffer: two defects at once. It
        # moved the whole array every level regardless of how much was
        # actually splitting, and the scratch was never initialised, so any
        # row not covered by a live leaf was copied back as garbage. That
        # survived only because this implementation splits every leaf unconditionally
        # and CatBoost does not (`greedy_search_helper.cpp:691-694`).
        #
        # The launch count is data dependent -- 1 on the fast path,
        # `2 * ceil(stat_count / 8) + 2` on the slow one -- so it comes back
        # from the call rather than being written out here. A hardcoded 4 was
        # counting two launches the fast path never issues.
        # DEVIATION 2031: under the flag only the 4 B/row index moves --
        # `launch_reorder_index_only` is `launch_reorder_in_leaves` with
        # the stat columns deleted (split_points_ridx.mojo), 2 launches on
        # the slow arm this driver's `max_live_rows = n_rows` always
        # selects, and `new_stats` goes untouched.
        var reorder_launches = 0

        if use_ridx:
            reorder_launches = launch_reorder_index_only(
                ctx, n_live, max_live_rows, dense_ids, p_off, p_sz,
                row_index, new_index, gmap, sm_count=sm_count,
            )
        else:
            reorder_launches = launch_reorder_in_leaves(
                ctx, n_live, wide, max_live_rows, stat_count, n_rows,
                dense_ids, p_off, p_sz, stats, new_stats, row_index,
                new_index, gmap,
                sm_count=sm_count,
            )
        for _ in range(reorder_launches):
            mgr.stream_kernel()
        times.end(ctx, "sym.split.reorder")
        times.begin(ctx)

        # TOMBSTONE: MOJOLEARN_GBDT_FUSED_COPY_OFF (the unfused parent copy + partition update branch) deleted 2026-12-03 by lane/purge-trees; code recoverable at c5085ac112.
        # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_FUSED_COPY_OFF.purge-trees.patch
        # DEVIATION 3110: the parent copy and the partition update (with
        # next level's plan) in one launch; disjoint buffers.
        var cu_launches = enqueue_fused_copy_update(
            ctx, dense_ids, ids_c, stat_count, hist_cells_per_leaf,
            n_live, hist, sflags, p_off, p_sz, hp_off, hp_sz,
            ids_compute, sub_from, sub_what, sm_count,
        )
        for _ in range(cu_launches):
            mgr.stream_kernel()
        times.end(ctx, "sym.split")

        n_live = n_live * 2

    # ---- TREE_OP_GREEDY_SEARCH's tail (lane t3-gbdt-greedy-on-device-loop)
    # The gates, the multi-level rollback and DEVIATION 2002's coverage
    # invariant on the device, into the structure record and the partition
    # words; no drain, no host walk. DEVIATION 2002's canary (leg 1) is not
    # launched on this arm: it is a witness for the drain below, and this arm
    # has none (the device loop's register read is the round's only read;
    # a dead device leaves the loop's poisoned words, `LoopRegisters`).
    if enqueue_only:
        var g = gate.value().copy()
        var table = bf_table.value().copy()
        var st = structure_out.value().copy()
        var wd = words_out.value().copy()
        greedy_gate_and_tail(
            ctx, g, winners_score, winners_bf, table, hist_cells_per_leaf,
            max_depth, n_rows, p_off, p_sz, cover_dev, st, wd,
        )
        if apply_to_cursor:
            # the Simple leaves over every slot (the empty ones hold no rows
            # and come out 0); per-leaf folds, so the kept leaves' bits are
            # the drained arm's (`compute_partition_stats`' grid y is the
            # slot, nothing crosses slots)
            if use_ridx:
                compute_partition_stats_gather(
                    ctx, max_leaves, max_live_rows, stat_count, n_rows,
                    dense_ids, p_off, p_sz, stats, row_index,
                    stat_partials, part_stats,
                    sm_count=sm_count,
                )
            else:
                compute_partition_stats(
                    ctx, max_leaves, max_live_rows, stat_count, n_rows,
                    dense_ids, p_off, p_sz, stats, stat_partials, part_stats,
                    sm_count=sm_count,
                )
            ctx.enqueue_function[compute_leaf_values_kernel](
                part_stats.unsafe_ptr(), Int32(stat_count), Int32(max_leaves),
                l2_leaf_reg, leaf_values.unsafe_ptr(),
                grid_dim=(max_leaves + LEAF_BLOCK - 1) // LEAF_BLOCK,
                block_dim=LEAF_BLOCK,
            )
        return List[Int]()

    # ================= DEVIATION 2002, LEG 1 =================
    # THE PER-TREE DEAD-DEVICE CANARY. The 134 loaded window measured a
    # regime (Metal context death at box saturation) where NOTHING in
    # this function raises: kernels stop executing, drain copies stop
    # delivering, and the tree comes home as a coherent-shaped EMPTY
    # model (0 splits, mse -0.0). So the tree carries its own witness:
    # a one-thread kernel, enqueued HERE -- behind every launch of the
    # tree on the one in-order queue -- writes `MAGIC ^ nonce` into the
    # canary slot of `winners_bf` (index `max_depth`, past the winner
    # records), the host poisons the landing word before the drain
    # copies below, and the check after the drain accepts nothing but
    # the expectation. A live device cannot fail it (queue order:
    # canary launch, then the copy, then the drain the host returned
    # from); a dead one cannot pass it (poison back = the copy never
    # ran; anything else = the kernels never ran -- the nonce keeps a
    # previous tree's leftover magic from vouching). NO added drain, no
    # added copy: the word rides the winners' existing d2h. The model
    # is never consulted, so legitimately degenerate fits (constant
    # labels, no admissible split) stay green by construction.
    #
    # THE FAULT ARM (`xtrees/common/device_liveness.mojo`):
    # gbdt/sabotage/w1084b_tree_canary_unwritten.patch takes this launch
    # away, faking the signature on a live device; the fit MUST fail with
    # the DEVIATION 2002 error below, at the first tree.
    # =========================================================
    ctx.enqueue_function[write_canary_kernel](
        winners_bf.unsafe_ptr(),
        Int32(max_depth),
        canary_expect,
        grid_dim=(1, 1, 1),
        block_dim=(1, 1, 1),
    )
    mgr.stream_kernel()

    # ---- THE ONE DRAIN OF THE TREE (DEVIATION 94) --------------------
    # Their per-level `bestProps.Read` and `RebuildLeavesSizes` reads,
    # folded into one: the winner records hold every level, the partition
    # sizes hold the final leaves, and both ride home behind everything
    # the loop enqueued.
    times.begin(ctx)
    # DEVIATION 2002: poison the canary's landing word and every winner
    # slot BEFORE their copy is enqueued (host writes after the enqueue
    # would race the DMA). The winner-slot poison is the second, cheaper
    # witness: the gate walk below consumes exactly these words, so a
    # drain that failed to deliver them must not be walked.
    for i in range(max_depth + 1):
        h_wbf.unsafe_ptr().unsafe_store(i, DEAD_DEVICE_POISON)
    # DEVIATION 3110: SPECULATE THAT THE TREE GROWS TO FULL DEPTH, which is
    # every tree whose gates all pass. The leaf tail that needs no gate (the
    # final level's stats, the leaf values, their readback) and the offsets
    # export are enqueued BEFORE the drain, so a full tree drains once
    # instead of two or three times; only `AppendModels` (the cursor add)
    # waits for the gates, enqueued after them with no drain of its own.
    # The kernels and their inputs are the unspeculated tail's: the
    # structure is final when the loop ends, and a full tree changes no
    # partition after it. A rare early stop clears `spec_tail` and takes the
    # unspeculated tail after its rollback, recomputing every value the
    # speculation wrote.
    #
    # THE DRAIN IS `ctx.synchronize()`, NOT `mgr.wait_complete()`, on this
    # arm. DEVIATION 2009 (below) read a stale `h_off` because the manager
    # drains only streams a recorded launch marked active, and that arm had
    # recorded none since the previous drain; a full-queue synchronize
    # covers every copy enqueued before it whatever the manager recorded.
    # The manager is per call, so the activity it still records dies here.
    #
    # WHAT ELSE DEPENDS ON THIS DRAIN (audit w1086ba): under `level_draws` it
    # settles the caller's queued copy of the tree's drawn rows
    # (`TLevelDrawWorkspace.stage_tree`), whose host words the next tree
    # writes again. It stays a full-queue synchronize for that copy too: the
    # manager records no copy.
    var spec_tail = True
    if spec_tail and apply_to_cursor:
        if use_ridx:
            compute_partition_stats_gather(
                ctx, n_live, max_live_rows, stat_count, n_rows,
                dense_ids, p_off, p_sz, stats, row_index,
                stat_partials, part_stats,
                sm_count=sm_count,
            )
        else:
            compute_partition_stats(
                ctx, n_live, max_live_rows, stat_count, n_rows,
                dense_ids, p_off, p_sz, stats, stat_partials, part_stats,
                sm_count=sm_count,
            )
        mgr.stream_kernel()
        ctx.enqueue_function[compute_leaf_values_kernel](
            part_stats.unsafe_ptr(), Int32(stat_count), Int32(n_live),
            l2_leaf_reg, leaf_values.unsafe_ptr(),
            grid_dim=(n_live + LEAF_BLOCK - 1) // LEAF_BLOCK,
            block_dim=LEAF_BLOCK,
        )
        mgr.stream_kernel()
        ctx.enqueue_copy(
            dst_ptr=h_leaf_values.unsafe_ptr(), src_buf=leaf_values
        )
    if spec_tail and export_offsets:
        ctx.enqueue_copy(dst_ptr=h_off.unsafe_ptr(), src_buf=p_off)
    ctx.enqueue_copy(dst_ptr=h_sz.unsafe_ptr(), src_buf=p_sz)
    # lane cpu3-gbdt-a: DEVIATION 2002's root-coverage sum, folded on the
    # device; the poisoned host word only changes if the copy lands.
    h_cover.unsafe_ptr().unsafe_store(0, DEAD_DEVICE_POISON)
    enqueue_leaf_size_reduce(
        ctx, p_sz, n_live, LEAF_REDUCE_SUM, cover_dev, 0
    )
    ctx.enqueue_copy(dst_ptr=h_cover.unsafe_ptr(), src_buf=cover_dev)
    ctx.enqueue_copy(dst_ptr=h_wsc.unsafe_ptr(), src_buf=winners_score)
    ctx.enqueue_copy(dst_ptr=h_wbf.unsafe_ptr(), src_buf=winners_bf)
    if spec_tail:
        ctx.synchronize()
    else:
        mgr.wait_complete()
    times.end(ctx, "sym.drain")

    # ---- DEVIATION 2002: the end-of-fit validation, before anything
    # trusts the drain. Checked FIRST -- before the identity trace
    # records the winner words and before the gate walk consumes them --
    # so a dead device raises instead of exporting garbage anywhere.
    var canary_read = h_wbf.unsafe_ptr().unsafe_load(max_depth)
    if canary_read != canary_expect:
        raise Error(
            "refusing to return this tree -- the device"
            " did not execute the fit's command stream (per-tree canary"
            " read back " + String(canary_read) + " where "
            + String(canary_expect) + " was required; the poison value "
            + String(DEAD_DEVICE_POISON) + " means the drain copy never"
            " ran, anything else means the kernels never ran). This is"
            " the dead/saturated-device signature (Metal context death"
            " under load): fits in this state return coherent-shaped"
            " but EMPTY models (0 splits, mse -0.0) with no error, so"
            " the fit raises instead. The process's GPU context is not"
            " trustworthy; restart the process on a quieter box."
        )
    for i in range(max_depth):  # small-loop(max_depth: tree levels): dead-device poison check per winner
        if h_wbf.unsafe_ptr().unsafe_load(i) == DEAD_DEVICE_POISON:
            raise Error(
                "refusing to return this tree -- the"
                " one drain of the tree delivered no winner record for"
                " level " + String(i) + " (the host-side poison"
                " survived the copy). Dead/saturated-device signature;"
                " the fit raises instead of walking garbage winner"
                " records into a model."
            )

    # ---- identity checkpoint: the tree's winner records --------------
    # Every level's score and packed bin-feature id, exactly as the one
    # drain brought them home; hashed from the HOST copies, so this adds
    # no device traffic of its own.
    trace.record_host(
        tree_tag + ".winners.scores", h_wsc.unsafe_ptr(), max_depth
    )
    trace.record_host(
        tree_tag + ".winners.bf", h_wbf.unsafe_ptr(), max_depth
    )

    # ============ THE GATES, POST-TREE ================================
    # Their host applies these BEFORE each split
    # (`greedy_search_helper.cpp:535-539` the sentinel ENSURE, `:360-364`
    # the `Score < 0` gate -- ours is `best_score > 0`, the sign flipped
    # as everywhere in this implementation -- and
    # `oblivious_tree_doc_parallel_structure_searcher.cpp:134` the
    # repeat-split stop). The walk applies them in LEVEL ORDER, so the
    # first stop at level k discards levels k.. exactly as their loop
    # would never have grown them, and the model is unchanged. The
    # rollback is the old one-level argument applied (max_depth - k)
    # times: the left child kept the parent's offset at every level, so
    # slot i < 2^k still holds level-k leaf i's offset, pairwise-merging
    # the final sizes (max_depth - k) times restores level-k sizes
    # exactly, and the reorders permuted rows only within ancestor
    # ranges, so every leaf sum the tail computes is unchanged.
    var grown = 0
    for depth2 in range(max_depth):  # small-loop(max_depth: tree levels): CatBoost per-level accept gates
        var best_score = h_wsc.unsafe_ptr().unsafe_load(depth2)
        var best_bin_u = h_wbf.unsafe_ptr().unsafe_load(depth2)
        if not accept_symmetric_level_winner(
            layout, best_score, best_bin_u, hist_cells_per_leaf,
            depth2, 1 << depth2, out_splits,
        ):
            break
        grown += 1

    if grown < max_depth:
        # the speculative tail (DEVIATION 3110) assumed a full tree
        spec_tail = False
        # merge the final sizes pairwise once per discarded level -- lane
        # cpu3-gbdt-a: on the device, in `p_sz` itself (one launch per
        # discarded level, in queue order), so nothing goes up from the
        # host; `spec_tail` is now False, so the tail's `h_sz` read below
        # brings the merged sizes home.
        var live = n_live
        for _ in range(max_depth - grown):
            var h2 = live // 2
            if h2 > 0:
                ctx.enqueue_function[merge_leaf_sizes_kernel](
                    p_sz.unsafe_ptr(), Int32(h2),
                    grid_dim=((h2 + LEAF_FILL_BLOCK - 1) // LEAF_FILL_BLOCK, 1, 1),
                    block_dim=(LEAF_FILL_BLOCK, 1, 1),
                )
            live = h2
        comptime if IDENTICAL_DRAIN_SCHEDULE:
            ctx.synchronize()
        n_live = live

    # ================================================================
    # their `estimator.Estimate(...)` then `AppendModels(...)`
    # (`doc_parallel_boosting.h:371` and `:391`).
    #
    # Their boosting loop runs these AFTER the structure search returns, in
    # that order, and so does this. The structure is final at this point;
    # nothing below changes which rows are in which leaf.
    # ================================================================
    if apply_to_cursor and spec_tail:
        # DEVIATION 3110: the leaf values are already home; `AppendModels`
        # alone, now that the gates have passed.
        times.begin(ctx)
        ctx.enqueue_function[add_model_value_kernel](
            p_off.unsafe_ptr(), p_sz.unsafe_ptr(), row_index.unsafe_ptr(),
            leaf_values.unsafe_ptr(), learning_rate, cursor.unsafe_ptr(),
            Int32(1), Int32(0),
            grid_dim=(split_points_grid_x(n_live, sm_count), n_live, 1),
            block_dim=(256, 1, 1),
        )
        mgr.stream_kernel()
        times.end(ctx, "sym.leaves")
    elif apply_to_cursor:
        # The final level's stats were never computed: the loop computes them
        # BEFORE each split, and the last split has no level after it.
        # `ids_a` still holds the LAST level's ids, and `n_live` has doubled
        # since. Refill it for the final leaf count.
        times.begin(ctx)
        # DEVIATION 2031: the tail's refill goes through the same gather
        # arm as the level loop's -- one schedule per build.
        if use_ridx:
            compute_partition_stats_gather(
                ctx, n_live, max_live_rows, stat_count, n_rows,
                dense_ids, p_off, p_sz, stats, row_index,
                stat_partials, part_stats,
                sm_count=sm_count,
            )
        else:
            compute_partition_stats(
                ctx, n_live, max_live_rows, stat_count, n_rows,
                dense_ids, p_off, p_sz, stats, stat_partials, part_stats,
                sm_count=sm_count,
            )
        mgr.stream_kernel()

        ctx.enqueue_function[compute_leaf_values_kernel](
            part_stats.unsafe_ptr(), Int32(stat_count), Int32(n_live),
            l2_leaf_reg, leaf_values.unsafe_ptr(),
            grid_dim=(n_live + LEAF_BLOCK - 1) // LEAF_BLOCK,
            block_dim=LEAF_BLOCK,
        )
        mgr.stream_kernel()

        # their `AppendModels`, with `Rescale(step)` folded into the kernel.
        ctx.enqueue_copy(
            dst_ptr=h_leaf_values.unsafe_ptr(), src_buf=leaf_values
        )

        # MACHINE-SIZED x (the kernel strides; DEVIATION 210b's repair
        # applied to this once-per-tree launch): `wide` was data-sized
        # and paid every leaf the same block count.
        ctx.enqueue_function[add_model_value_kernel](
            p_off.unsafe_ptr(), p_sz.unsafe_ptr(), row_index.unsafe_ptr(),
            leaf_values.unsafe_ptr(), learning_rate, cursor.unsafe_ptr(),
            Int32(1), Int32(0),
            grid_dim=(split_points_grid_x(n_live, sm_count), n_live, 1),
            block_dim=(256, 1, 1),
        )
        mgr.stream_kernel()
        times.end(ctx, "sym.leaves")

    # ============ DEVIATION 2009: NEGATIVE, REVERTED ============
    # The attempt: enqueue the `p_off` d2h into pool-owned `h_off`
    # BEFORE this `wait_complete`, so the offsets ride the same drain
    # as the sizes and the export tail's own `ctx.synchronize()` -- a
    # third full drain per tree on every `need_estimation` fit -- dies.
    # In-order-queue reasoning said both copies become readable at the
    # one drain. THE BENCH SAID OTHERWISE, 2026-09-01:
    # `check-logloss-train` failed ALL FIVE claims at the wired form
    # (logloss 0.6928 -> 0.6908 over ten iterations vs 0.538 -> 0.416
    # healthy; replay diverged from its own fit) and passed again the
    # moment the copy moved back after the drain. The old banner's
    # warning was measured fact, not caution: `mgr.wait_complete` does
    # NOT cover every copy enqueued before the call on this device, so
    # the host read stale `h_off` -- the root-seed ZEROS -- and the
    # estimator trained every leaf at offset 0. The RMSE identity card
    # was green throughout, because `export_offsets` is the estimation
    # arm's branch: A GATE MUST EXERCISE THE CHANGED ARM. The one piece
    # that survives: the offsets copy lands in `h_off` (its own buffer,
    # own sync) instead of reusing `h_sz`, so the two host reads cannot
    # race each other. Drain count is back to the pre-2009 three.
    # ============================================================
    if not spec_tail:
        # lane cpu3-gbdt-a: the coverage sum again, over the final (possibly
        # rolled-back) sizes, riding the same wait as the sizes read
        h_cover.unsafe_ptr().unsafe_store(0, DEAD_DEVICE_POISON)
        enqueue_leaf_size_reduce(
            ctx, p_sz, n_live, LEAF_REDUCE_SUM, cover_dev, 0
        )
        ctx.enqueue_copy(dst_ptr=h_cover.unsafe_ptr(), src_buf=cover_dev)
        ctx.enqueue_copy(dst_ptr=h_sz.unsafe_ptr(), src_buf=p_sz)
        mgr.wait_complete()
    # ---- DEVIATION 2002: the root-coverage invariant, the model-shape
    # half of the validation. The root partition was seeded to cover
    # `n_rows` and every split MOVES rows between leaves and creates
    # none, so on a live device the final sizes sum to `n_rows` exactly
    # -- at every depth, through the rollback merge, on legitimately
    # degenerate data (empty leaves are size 0, a stump is one leaf of
    # `n_rows`). A sum that disagrees is either the dead-device readback
    # (the 134-window incident's empty models) or a real row-conservation
    # bug, and BOTH must raise rather than ship a model whose leaves do
    # not cover the data. NOT poisoned like the winners: between the
    # first drain and here the host may legitimately rewrite `h_sz` (the
    # rollback merge) and re-upload it, so a poison would race that
    # upload's DMA read; the sum is the invariant instead.
    # lane cpu3-gbdt-a: the sum is the device fold's one word (enqueued
    # with the tree drain, or after the rollback merge); a copy that never
    # landed leaves the poison, which no row count equals.
    var covered_rows = Int(h_cover.unsafe_ptr().unsafe_load(0))
    if covered_rows != n_rows:
        raise Error(
            "refusing to return this tree -- the fit"
            " produced an empty or non-covering model: the final leaf"
            " partitions cover " + String(covered_rows) + " of "
            + String(n_rows) + " rows across " + String(n_live)
            + " leaves. On a live device splits conserve rows, so this"
            " is either the dead/saturated-device signature (readbacks"
            " no longer delivered) or a row-conservation defect; either"
            " way the model is not trustworthy and the fit raises"
            " instead of returning it."
        )
    if apply_to_cursor:
        # their `result[i].AddWeakModel(model)`, the half that keeps the tree
        # rather than only its effect on the cursor.
        for i in range(n_live):  # small-loop(n_live: final leaves, at most 2^max_depth): model leaf values, copy only
            out_leaf_values.append(h_leaf_values.unsafe_ptr().unsafe_load(i))
        # ---- identity checkpoint: this tree's leaf values ------------
        # The Simple-method leaves (the searcher's own Newton step),
        # recorded AFTER the drain that made the host copy readable. The
        # estimation path's leaves are recorded by the walker's traced
        # overload instead (`descent_helpers.mojo`).
        trace.record_host(
            tree_tag + ".leaves", h_leaf_values.unsafe_ptr(), n_live
        )
    var out = List[Int]()
    for i in range(n_live):  # small-loop(n_live: final leaves, at most 2^max_depth): leaf sizes for the model, copy only
        out.append(Int(h_sz.unsafe_ptr().unsafe_load(i)))

    # THE OFFSETS GO OUT WITH THE SIZES, and they are the DEVICE's, not a
    # prefix sum. The level gather splits each parent's segment IN PLACE,
    # so the final partitions sit in memory in BIT-REVERSED leaf order:
    # partition half+i's rows live inside its parent's old span, not after
    # partition half+i-1's. A caller that prefix-sums the sizes builds
    # segments for the WRONG leaves -- the Logloss estimator did exactly
    # that and trained a cursor its own model could not replay
    # (logloss_train_check claim 2, 2026-08-20). An earlier tail read the
    # offsets AFTER the sizes, REUSING `h_sz`, and paid its own
    # `ctx.synchronize()` to keep the two reads apart -- an offsets copy
    # slid in front of the sizes read once handed the caller p_off twice
    # (caught by the same check's coverage going 34x over the row count).
    # DEVIATION 2009 retired that drain: the copy went into `h_off`,
    # enqueued before the tree's `wait_complete` above, so it is readable
    # here with no further sync and the two host buffers cannot race.
    # Guarded because it costs one d2h copy per tree, which the RMSE arm
    # has no reason to pay: its cursor update happened above.
    if export_offsets:
        # The pre-2009 form (copy after the drain, its own sync) --
        # DEVIATION 2009's revert; `h_off` destination kept so the
        # offsets and sizes reads use distinct host buffers.
        if not spec_tail:
            ctx.enqueue_copy(dst_ptr=h_off.unsafe_ptr(), src_buf=p_off)
            ctx.synchronize()
        out_leaf_offsets.clear()
        for i in range(n_live):  # small-loop(n_live: final leaves, at most 2^max_depth): leaf offsets for the estimator, copy only
            out_leaf_offsets.append(Int(h_off.unsafe_ptr().unsafe_load(i)))
    return out^


def run_tree_layout[
    hist2_smem_mode: Int = HIST2_SMEM_MODE
](
    ctx: DeviceContext,
    n_rows: Int,
    fold_counts: List[Int],
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut stats: DeviceBuffer[DType.float32],
    mut row_index: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    weight_magnitude: Float32,
    gradient_magnitude: Float32,
    mut out_splits: List[TBinarySplit],
    mut out_leaf_values: List[Float32],
    mut out_leaf_offsets: List[Int],
    mut ws: List[TTreeWorkspace],
    export_offsets: Bool = False,
    use_subtraction: Bool = True,
    apply_to_cursor: Bool = False,
    learning_rate: Float32 = Float32(0.3),
    l2_leaf_reg: Float32 = Float32(3.0),
    sync_budget: Int = -1,
    one_hot: List[Bool] = List[Bool](),
    score_function: Int = SCORE_FUNCTION_COSINE,
    approx_dim: Int = 1,
    multiclass_optimization: Bool = False,
    mags_dev: Optional[DeviceBuffer[DType.float32]] = None,
    random_strength: Float32 = Float32(0.0),
    random_seed: UInt64 = UInt64(0),
    var dynamic_cindex: Optional[DeviceBuffer[DType.uint32]] = None,
    dynamic_fold_counts: List[Int] = List[Int](),
    dynamic_one_hot: List[Bool] = List[Bool](),
) raises -> List[Int]:
    """The un-instrumented entry: the exact pre-instrumentation signature,
    forwarding to `run_tree_layout_traced` with BOTH instruments off.

    The `StageTimes` is FORCE-DISABLED rather than env-constructed on
    purpose: an env-enabled timer here would pay a drain per stage per
    level for a table nobody reports (the fit-level table lives with the
    boosting loop, which calls the traced entry directly). Same for the
    trace: a per-tree `IdentityTrace()` would restart `seq` at 0 in a
    shared trace file and break the format's monotonic-seq contract.
    """
    var no_trace = IdentityTrace.disabled()
    var no_times = StageTimes()
    no_times.enabled = False
    # A check-only entry: one device by definition (no fit driver calls it).
    return run_tree_layout_traced[hist2_smem_mode](
        plan_for_single(),
        ctx, n_rows, fold_counts, max_depth,
        cindex, stats, row_index, cursor,
        weight_magnitude, gradient_magnitude,
        out_splits, out_leaf_values, out_leaf_offsets, ws,
        no_trace, no_times, String("tree"),
        export_offsets=export_offsets,
        use_subtraction=use_subtraction,
        apply_to_cursor=apply_to_cursor,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        sync_budget=sync_budget,
        one_hot=one_hot,
        score_function=score_function,
        approx_dim=approx_dim,
        multiclass_optimization=multiclass_optimization,
        mags_dev=mags_dev,
        random_strength=random_strength,
        random_seed=random_seed,
        dynamic_cindex=dynamic_cindex^,
        dynamic_fold_counts=dynamic_fold_counts,
        dynamic_one_hot=dynamic_one_hot,
    )
