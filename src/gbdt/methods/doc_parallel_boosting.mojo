# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CatBoost-compatible boosting loop: derive gradients from the current cursor, fit a tree, estimate leaves, and update predictions."""

from gbdt.options.catboost_options import infinite_score_message
from gbdt.options.child_hessian import child_hessian_threshold, check_child_hessian_objective
from std.math import fma
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_fill
from gbdt.device_units import device_multiprocessor_count
from std.math import isfinite
from std.sys.compile import is_defined
# TOMBSTONE: MOJOLEARN_TREES_CTR_SORTFREE_SUMS (DELETE-ARM, IDENTICAL sort-free CTR leaf sums, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 8cc12e71fe.
# Restore: git apply experiments/removed/MOJOLEARN_TREES_CTR_SORTFREE_SUMS.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from gbdt.methods.kernel_add_model_value import (
    add_model_value_gated_kernel,
    add_model_value_kernel,
)
from gbdt.metrics.optimal_const_device import (
    class_starts_device,
    device_weighted_l2,
    optimum_const_approx_device,
    target_starts_device,
)

from gbdt.gpu_lib.gpu_manager import TCudaManager
from gbdt.gpu_util.kernel.transform import (
    launch_gather_planes_with_mask_f32,
    launch_gather_with_mask_f32,
)
from xtrees.common.device_liveness import (
    DEAD_DEVICE_POISON,
)
from core.device_plan import DevicePlan, plan_for_single
from core.identity_trace import IdentityTrace
from gbdt.methods.greedy_subsets_searcher.depthwise_stage_times import (
    StageTimes,
)
from gbdt.methods.leaves_estimation.descent_helpers import (
    _move,
    _update_move_direction,
)
from gbdt.methods.leaves_estimation.apple_fast_est import (
    EST_APPLE_ANY,
    AppleEstScratch,
    apple_est_ensure,
    apple_est_handles,
    apple_fast_estimate_and_apply,
)
from gbdt.gpu_util.arena import BufferArena
from gbdt.methods.leaves_estimation.pointwise_oracle import (
    BinOptimizedOracle,
    ORACLE_SCRATCH_POOLED,
    OracleDeviceScratch,
    OracleHostScratch,
    _oracle_dims,
    make_oracle_device_scratch_in,
    make_oracle_device_scratch_sharing_rows_in,
    OracleScratchPool,
    make_bin_optimized_oracle,
    merge_stage_times,
)
from gbdt.methods.leaves_estimation.step_estimator import (
    BACKTRACKING_ANY_IMPROVEMENT,
    StepEstimator,
    create_step_estimator,
)
from checks.fixed_point import choose_scale
from gbdt.methods.random_score_helper import (
    compute_score_std_dev,
    compute_score_std_dev_planes,
)
from gbdt.methods.random_score_bodies import score_model_length_mult
from gbdt.methods.oblivious_tree_doc_parallel_structure_searcher import (
    PointwiseTreeWorkspace,
    dims_search_folds,
    dims_stat_planes,
    fit_oblivious_tree_structure,
    fit_oblivious_tree_structure_traced,
    fit_oblivious_tree_structure_traced_drawn,
    fit_oblivious_tree_structure_levels_monotone,
    fit_oblivious_tree_structure_levels_sized,
    split_stat_planes,
)
# TOMBSTONE: MOJOLEARN_SYM_BUF_ARENA (NEUTRAL: rab7-symbufarena 1000-taxi -0.2%; F12 M3 B/A 0.93..1.01 mixed) (the pointwise symmetric
# arm's pool of one)
# deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at 0f457a0c03.
# Restore: git apply experiments/removed/MOJOLEARN_SYM_BUF_ARENA.patch
from gbdt.methods.sym_iter_fast import sym_objective_is_pointwise
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper import (
    SYM_RIDX_SPLITS_2031,
    run_sequential_two_level_feature_freq_tree,
    enqueue_snap_plane,
    run_tree_layout,
    run_tree_layout_traced,
    sym_argmax_blocks_for,
    TSynchronizedTensorTreeResult,
    TTreeWorkspace,
)
from gbdt.methods.greedy_subsets_searcher.level_draw_device import (
    TCombinationLevelDraw,
    TLevelDrawWorkspace,
)
# lane w1089d: monotone constraints on symmetric trees (`fit_with_test`'s
# `monotone` instantiation alone builds and reads these)
from gbdt.methods.greedy_subsets_searcher.isotonic_body import (
    iso_model_shrink,
)
from gbdt.methods.greedy_subsets_searcher.isotonic_device import (
    TIsotonicWorkspace,
)
from gbdt.methods.greedy_subsets_searcher.kernel.isotonic_scores import (
    ISO_SHRINK_BLOCK,
    iso_shrink_kernel,
)
from gbdt.methods.leaves_estimation.isotonic_walk import (
    IsotonicLeafOrder,
    isotonic_walk_estimate,
)
# lane w1089d: CatBoost's model_size_reg (`fit_with_test`'s `size_reg`
# instantiation alone reads it)
from gbdt.methods.model_size_reg import TModelSizeReg, TSizedLeaves, no_model_size_reg
from gbdt.methods.isotonic_fold_search import TIsoFoldSearch  # lane w1089g: the pointwise searcher's
from gbdt.methods.size_reg_search import TSizedSearch  # lane w1089g: the pointwise searcher's
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import tree_left_out
from gbdt.models.tensor_ctr_value_table import TStagedTensorCandidate, TTensorCtrRegistry
from gbdt.ctrs.ctr_binarization import TBinarizationOptions
# ---- the NON-SYMMETRIC arm (DEVIATION 259): CatBoost's
# `TGreedyTreeLikeStructureSearcher<TNonSymmetricTree>`, the searcher their
# `pointwise_non_symmetric.cpp:7-29` registers for every single-target
# pointwise loss under `EGrowPolicy::Depthwise` and `Lossguide`
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper_depthwise import (
    IDN_NS_SCALE_DEVICE,
    NS_INHERIT_PARTITION,
    TDepthwiseWorkspace,
    fit_non_symmetric_tree,  # lane w1089h: the NS_VARIANT_SIZED call
    fit_non_symmetric_tree_selected,
)
from gbdt.options.split_constraints_admission import (
    check_split_constraints_fit,
    split_constraints_rows_rule,
)
from gbdt.methods.leaves_estimation.constrained_walk import (
    LeafValueConstraints,
    constrained_walk_estimate,
)
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    NS_VARIANT_SIZED,
    NS_VARIANT_SIZED_DRAWN,
    ns_variant_for,
    TSplitConstraints,
    TTreeStructureSearcherOptions,
)
from gbdt.models.non_symmetric_tree import TNonSymmetricTree
from gbdt.models.add_non_symmetric_tree_doc_parallel import (
    IDN_NS_PREDICT_PACKED,
    add_non_symmetric_tree_to_cursor,
    add_non_symmetric_trees_packed,
    compute_non_symmetric_bins_for_model,
)
from gbdt.options.catboost_options import querywise_pointwise_leaf_check
from gbdt.options.catboost_options import pointwise_policy_check
from gbdt.options.catboost_options import (
    GROW_DEPTHWISE,
    GROW_LOSSGUIDE,
    GROW_SYMMETRIC,
    grow_policy_name,
)
from gbdt.models.oblivious_model import (
    BIN_SPLIT_TAKE_BIN,
    TAdditiveModel,
    TBinarySplit,
    TObliviousTreeModel,
    TObliviousTreeStructure,
)
from gbdt.gpu_data.compressed_index_builder import (
    CompressedIndexLayout,
    build_layout,
)
from gbdt.methods.leaves_estimation.leaves_estimation import (
    IDN_GBDT_MC_ONE_STEP_DEVICE,
    IDN_GBDT_SYM_EST_DEFER_DRAIN,
    MC_ONE_STEP_MAX_CLASSES,
    multiclass_one_step_kernel,
    newton_one_step_kernel,
    weight_keep_mask_kernel,
)
from gbdt.methods.leaves_estimation.device_walker import (
    WALK_FOLD_BLOCK,
    WalkBuffers,
    count_nonzero_u32_kernel,
    LEAF_STATUS_HOST_TAIL,
    PlainWalk,
    WalkPasses,
    device_walk_begin_passes,
    device_walk_ctl_step,
    device_walk_enqueue_bounded,
    device_walk_ctl_updated,
    device_walk_enqueue_line_search_passes,
    device_walk_enqueue_speculative_passes,
    device_walk_estimate,
    device_walk_flag,
    device_walk_supported,
    MultiWalkBuffers,
    device_multi_walk_estimate,
    device_multi_walk_not_pd,
    device_multi_walk_supported,
    enqueue_copy_values,
    enqueue_zero_average,
    weight_keep_mask_strided_kernel,
)
from std.memory import bitcast, unsafe_memcpy
from max.gpu import block_dim, block_idx, thread_idx
from gbdt.methods.cursor_rescale import rescaled_leaf
from core.soft_f64 import sf64_div, sf64_from_f32, sf64_from_int, sf64_neg, sf64_to_f32
from gbdt.targets.heldout_loss_bits import heldout_loss_bits
from gbdt.targets.pfound_metric import PFoundMetric
from gbdt.methods.kernel.two_level_leaves import (
    TL_BLOCK,
    TL_GRID,
    TL_PREP_LANES,
    two_level_leaf_partials_kernel,
    two_level_leaf_values_kernel,
    two_level_prep_kernel,
)
# TOMBSTONE: MOJOLEARN_SYM_CTR_PERM_BATCH (DROPPED-noise) deleted 2026-10-04 by f4ac2ee28; code recoverable at f4ac2ee28^.
# Restore: git apply experiments/removed/MOJOLEARN_SYM_CTR_PERM_BATCH.patch; record in docs/TOMBSTONES.md.
from gbdt.models.kernel.add_bin_values import (
    IDN_PREDICT_FOUR,
    compute_bins_and_add_kernel,
    launch_oblivious_apply_four,
)
from gbdt.models.kernel.stage_capture import stage_capture_kernel
from checks.kernel_matrix import (
    TARGET_COLUMN,
    deterministic_flush_for,
    greedy_one_byte_fixed_for,
)
from gbdt.options.catboost_options import SCORE_FUNCTION_COSINE
from checks.numerics import PIN_DETERMINISM
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
# lane fast-2-trees (2026-12-02): `fast` NVIDIA/AMD default (fast-only gate; False in identical)
from gbdt.fast_pass_switches import FAST_CTR_PERM_BATCH
# lane t2-trees-on-executor: the boosting round as one step of the executor's
# bounded device loop (`SymDeviceRounds`, `fit_sym_rounds_on_device`)
from core.bounded_loop import LoopTimers
from core.bounded_loop_device import (
    LoopRegisters,
    LoopStep,
    bounded_device_loop,
    loop_lap,
)
from core.step_gate import STEP_DONE, step_fail_joins_loop
from gbdt.gpu_util.kernel.transform import launch_split_planes_f32
from gbdt.methods.greedy_subsets_searcher.kernel.histogram_utils import (
    choose_scale_kernel,
)
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper import (
    enqueue_snap_plane_dev,
)
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper import (
    TSynchronizedSymmetricLevelState,
)
from gbdt.methods.tree_ctr_search import TreeCtrFit, run_tree_ctr_tree
from gbdt.methods.greedy_subsets_searcher.kernel.greedy_gate_walk import (
    GREEDY_STATUS_COVERAGE,
    GREEDY_STATUS_NO_FEATURE,
    greedy_bin_feature_table,
)
from gbdt.methods.kernel.tree_gate_walk import (
    TREE_STRUCT_DEPTH,
    TREE_STRUCT_SPLITS,
    TREE_STRUCT_SPLIT_WORDS,
    TREE_STRUCT_STATUS,
    TreeRecords,
    tree_op_apply,
    tree_op_leaf_bins,
    tree_op_tree_records,
    tree_structure_words,
)
from gbdt.methods.leaves_estimation.doc_parallel_leaves_estimator import (
    PARTITION_STATUS_OUT_OF_RANGE,
    PARTITION_STATUS_SIZE_SUM,
    tree_op_partition,
)
from gbdt.overfitting_detector.od_device import (
    OD_DEVICE_WORDS,
    OD_W_BEST_ITERATION,
    OdDeviceState,
    od_op_init,
    od_op_step,
)

#: lane/apple-fast-trees-depthwise (2026-10-02, family `trees-ctr`),
#: FAST + Apple DEFAULT ON (2026-10-02; the `_OFF` rollback was deleted
#: 2026-11-15, the old `-D MOJOLEARN_GBDT_CTR_PERM_BATCH=1` is harmless). M3 A/B tdw-cat-permbatch-tc (gbdt-categorical taxicat, n=2):
#: 36,772 -> 35,780 ms (-2.7%, both B runs below both A), auc .6309 -> .6311.
#: CAUSE: with CTR-bearing categorical features the fit keeps
#: `permutation_count` (4) column sets, and the non-symmetric per-tree loop
#: below (`for p in range(perm_count)`) runs each permutation's leaf
#: estimation ONE AFTER THE OTHER through `_estimate_and_apply`: per
#: permutation a partition drain, every Newton evaluation's drain
#: (`leaf_estimation_iterations` rounds plus line search) and the tail
#: drain. gbdt-categorical taxi (Logloss, 4 permutations, ~500 trees) pays
#: 4x that per tree. EFFECT: the four tasks run the lock-step walk
#: `ordered_boosting.mojo` already runs (`_estimate_prepare`,
#: `estimate_advance`, `_estimate_complete`): one partitioner per
#: permutation enqueued back to back behind ONE drain, one drain per walker
#: round for all four, one closing drain per tree. Each task runs the same
#: kernels on the same inputs in the same order as its serial run, so the
#: leaf values are the serial loop's; only the drains are shared. Taken
#: only when `estimate_can_batch` holds (single-dim pointwise loss, Newton
#: or Gradient) and the device partitioner is on; IDENTICAL compiles the
#: serial loop unchanged.
#: lane/fam-gbdt (2026-10-04), IDN_CTR_PERM_BATCH: the same batched walk
#: under IDENTICAL on every vendor, default on. No arithmetic moves: each
#: permutation's task launches the kernels of its serial run on the same
#: inputs in the same order (the paragraph above), and only the drains are
#: shared, so the bits are the serial loop's on every column and the host
#: column is untouched.
# TOMBSTONE: MOJOLEARN_IDN_ALL_OFF (DELETE-OLD-PATH, IDENTICAL master rollback, EXP:2438 DELETED; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at e2e7e7425f.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_ALL_OFF.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_GBDT_CTR_PERM_BATCH_OFF (DELETE-OLD-PATH, IDENTICAL serial permutation loop, no A/B recorded, rule b) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 4fc6907fab.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_GBDT_CTR_PERM_BATCH_OFF.patch; record in docs/TOMBSTONES.md.
comptime IDN_CTR_PERM_BATCH = (
    GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
)
comptime CTR_PERM_BATCH = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST
    and TARGET_HAS_APPLE_GPU
) or IDN_CTR_PERM_BATCH or FAST_CTR_PERM_BATCH  # fast NVIDIA/AMD default (fast_pass_switches.mojo); False in identical
# TOMBSTONE: MOJOLEARN_GBDT_CTR_PERM_BATCH_OFF (DELETE-OLD-PATH, rule d: promoted on Apple M3 FAST only (EXP:108 KEPT 57ddea946); NVIDIA/AMD A/B owed if FAST ever reopens there) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 9adf63d224.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_CTR_PERM_BATCH_OFF.patch; record in docs/TOMBSTONES.md.
# TOMBSTONE: MOJOLEARN_IDN_CTR_PERM_GRID (noise) deleted 2026-10-11 by d092b6e2d; code recoverable at d092b6e2d^.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_CTR_PERM_GRID.patch
from gbdt.gpu_util.kernel.fill import launch_make_sequence
from gbdt.gpu_util.kernel.bootstrap import (
    bootstrap_grid_blocks,
    create_bootstrap_seeds,
    BOOTSTRAP_KEEP_DRAWS,
    BOOTSTRAP_KERNEL_BAYESIAN,
    BOOTSTRAP_KERNEL_BERNOULLI,
    BOOTSTRAP_KERNEL_POISSON,
    launch_bootstrap,
    launch_bootstrap_skip,
    tree_op_bootstrap,
    tree_op_seed_snapshot,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_one_byte import (
    BUILD_MODE as HIST_BUILD_MODE,
)
from gbdt.methods.greedy_subsets_searcher.kernel.hist_2_one_byte_base import (
    HIST2_SMEM_IS_I32,
    HIST2_SMEM_MODE,
)
from gbdt.data.permutation import TRandom
from gbdt.gpu_data.feature_sampling import check_feature_fraction, sample_tree_folds, FeatureProjectionWorkspace
from gbdt.methods.leaves_estimation.doc_parallel_leaves_estimator import (
    DEVICE_LEAF_PARTITION,
    DeviceLeafPartitioner,
    LeafPartition,
    compute_bins_for_model,
    enqueue_partition_words_u32_from,
    partition_from_bins,
)
from ensemble.instruments import StageTimes as HostStageTimes
from gbdt.overfitting_detector.overfitting_detector import (
    OD_NONE,
    OD_WILCOXON,
    OverfittingDetector,
    make_overfitting_detector,
)
from gbdt.options.overfitting_detector_options import (
    OD_DEFAULT_STOP_PVALUE,
    OD_DEFAULT_WAIT_ITERATIONS,
)

from gbdt.metrics.percentile_body import leaf_is_solved
from gbdt.options.catboost_options import (
    LEAF_ESTIMATION_GRADIENT,
    LEAF_ESTIMATION_NEWTON,
    LEAF_ESTIMATION_SIMPLE,
    is_second_order_score_function,
)
from gbdt.targets.kernel.multilogit import (
    launch_multilogit_value_and_der_search,
    launch_multi_rmse_value_and_der,
    launch_one_vs_all_value_and_der,
    multilogit_blocks,
)
from gbdt.targets.ranking_options import OBJECTIVE_QUERY_SOFTMAX, is_lightgbm_ranking, uses_grouped_rank_workspace, ranking_loss, ranking_seed
from gbdt.targets.lightgbm_ranking import LR_CUTOFF
from gbdt.targets.kernel.ranking_fit import DeviceRankingFit, DeviceRankingMetric
from gbdt.data.group_layout import GroupLayout, device_group_layout
from gbdt.targets.kernel.pointwise_targets import (
    MSE_BLOCK_SIZE,
    OBJECTIVE_MULTICLASS,
    OBJECTIVE_MULTICLASS_OVA,
    OBJECTIVE_MULTIRMSE,
    OBJECTIVE_PAIR_LOGIT,
    OBJECTIVE_QUERY_RMSE,
    OBJECTIVE_YETI_RANK,
    OBJECTIVE_RMSE,
    deterministic_sum_lanes_kernel,
    launch_approximate,
)
from gbdt.targets.kernel.pair_logit import (
    PairwiseTargetBuffers,
    launch_pair_logit_with,
    _launch_pair_logit_group_layout,
    make_pairwise_group_buffers,
    make_pairwise_target_buffers,
    pair_blocks,
)
from gbdt.targets.kernel.pair_logit_group import PAIRLOGIT_EST_REUSE, PAIRLOGIT_GROUP_FUSED
from gbdt.targets.kernel.yeti_rank import (
    YETI_EST_REUSE_SEARCH,
    YetiRankTargetBuffers,
    launch_yeti_rank_with,
    launch_yeti_rank_zero_value,
    make_yeti_rank_target_buffers,
)
from gbdt.targets.kernel.query_rmse import (
    QuerywiseTargetBuffers,
    launch_query_rmse_with,
    make_querywise_target_buffers,
)
from gbdt.gpu_data.kernel.query_helper import launch_inverse_permutation
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop




# TOMBSTONE: MOJOLEARN_GBDT_EVAL_FUSED (NEUTRAL: rab7-gbdtevalfused istella -0.3%) (the deferred held-out loss slots and the packed per-tree apply) deleted 2026-11-15 by
# lane/expdel-05-trees; code recoverable at 70801eb24c.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_EVAL_FUSED.patch


@fieldwise_init
struct TestArm(Movable):
    """Their `testCursor` and the detector that reads it.

    `AppendModels(dataSet, iterationModels, ..., learnCursors, testCursor)`
    (`doc_parallel_boosting.h:391-396`) applies each new weak model to the
    TEST cursor as well as the learn one, and their training loop feeds the
    resulting error to `DetectOverfitting`
    (`overfitting_detector.h:25-34`). This struct is that pair.

    `n_rows == 0` means NO TEST SET, and every buffer here is then unread
    -- the same contract `n_weights == 0` has for the weight column. A
    detector built without a test set is inert by construction
    (`overfitting_detector.cpp:122-124`), so the two agree.

    THE TEST ROWS MUST BE QUANTIZED AGAINST THE MODEL'S OWN BORDERS.
    `gbdt/train.mojo` does that, because it is the only place that owns
    them; handing this struct a `cindex` built against different borders
    would score every split against the wrong bins and nothing would
    assert.
    """

    var n_rows: Int
    var cindex: DeviceBuffer[DType.uint32]
    var targets: DeviceBuffer[DType.float32]
    var weights: DeviceBuffer[DType.float32]
    var cursor: DeviceBuffer[DType.float32]
    var stats: DeviceBuffer[DType.float32]
    var fv_part: DeviceBuffer[DType.float32]
    var fv: DeviceBuffer[DType.float32]
    var h_fv: HostBuffer[DType.float32]
    var mag_dummy: DeviceBuffer[DType.float32]
    #: the per-tree apply's packed records, one tree at a time
    var d_off: DeviceBuffer[DType.uint32]
    var d_shift: DeviceBuffer[DType.uint32]
    var d_mask: DeviceBuffer[DType.uint32]
    var d_bin: DeviceBuffer[DType.uint32]
    var d_eq: DeviceBuffer[DType.uint8]
    var d_vals: DeviceBuffer[DType.float32]
    var h_off: HostBuffer[DType.uint32]
    var h_shift: HostBuffer[DType.uint32]
    var h_mask: HostBuffer[DType.uint32]
    var h_bin: HostBuffer[DType.uint32]
    var h_eq: HostBuffer[DType.uint8]
    var h_vals: HostBuffer[DType.float32]
    var query: Optional[QuerywiseTargetBuffers]
    var pairs: Optional[PairwiseTargetBuffers]
    var loss_weight: Float64
    var rank_metric: Optional[DeviceRankingMetric]
    var eval_at: Int
    #: `weights` holds the held-out rows' own weights and `loss_weight` their sum (else unit weight and the row count)
    var weighted: Bool
    #: (lane w1068) not 0: `rank_metric` is PFound over that many positions (-1: all), and `weights` holds the rows'
    #: subgroup codes when `weighted` (gbdt/targets/pfound_metric.mojo)
    var pfound_top: Int
    var pfound_decay: Float32


def make_test_arm(
    ctx: DeviceContext,
    n_rows: Int,
    var cindex: DeviceBuffer[DType.uint32],
    var targets: DeviceBuffer[DType.float32],
    approx_dim: Int,
    stat_count: Int,
    max_depth: Int,
    objective: Int = -1,
    group_sizes: List[UInt32] = List[UInt32](),
    eval_at: Int = LR_CUTOFF,
    row_weights: List[Float32] = List[Float32](),
    weight_sum: Float64 = 0.0,
    pfound: Optional[PFoundMetric] = None,
    row_weights_word: Int = 0,
) raises -> TestArm:
    """Size the held-out arm. `n_rows == 0` still allocates one word per
    buffer, because a struct field cannot be absent and the contract is
    that nothing reads them. `row_weights` (empty: unit weight): one weight
    a held-out row, `weight_sum` their sum; the pointwise and the
    multiclass losses read them. `pfound` (lane w1068): the metric of a
    ranking fit's held-out queries in place of its loss's own.
    `row_weights_word` (lane w1179): below 0, the slot that holds the row
    weights (THE FOLD X WORD; `row_weights` is then empty)."""
    var n = n_rows if n_rows > 0 else 1
    var blocks = (n + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    if multilogit_blocks(n) > blocks:
        blocks = multilogit_blocks(n)
    var max_leaves = 1 << max_depth
    var w = ctx.enqueue_create_buffer[DType.float32](n)
    var weighted = n_rows > 0 and len(row_weights) == n_rows
    var loss_weight = Float64(n)
    if weighted:
        loss_weight = weight_sum
        ctx.enqueue_copy(dst_buf=w, src_ptr=row_weights.unsafe_ptr())
        ctx.synchronize()  # the copy reads the caller's list; once per fit with held-out weights
    elif n_rows > 0 and row_weights_word < 0:
        weighted = True
        loss_weight = weight_sum
        fold_x_fill(ctx, w, row_weights_word, n)
    var pfound_top = 0
    var pfound_decay = Float32(0.0)
    if n_rows > 0 and Bool(pfound):
        ref metric = pfound.value()
        pfound_top = metric.top
        pfound_decay = metric.decay
        if len(metric.codes) == n_rows:
            weighted = True
            ctx.enqueue_copy(dst_buf=w, src_ptr=metric.codes.unsafe_ptr())
            ctx.synchronize()  # the copy reads the caller's list; once per fit with held-out subgroups
        elif len(metric.codes) > 0:
            raise Error("eval_metric: one subgroup is needed for each held-out row")
    if not weighted:
        enqueue_fill(ctx, w, Float32(1.0))
    var query = Optional[QuerywiseTargetBuffers]()
    var pairs = Optional[PairwiseTargetBuffers]()
    var rank_metric = Optional[DeviceRankingMetric]()
    if n_rows > 0 and objective == OBJECTIVE_QUERY_SOFTMAX:
        raise Error("QuerySoftMax does not support eval_set")
    if n_rows > 0 and (is_lightgbm_ranking(objective) or pfound_top != 0):
        if len(group_sizes) == 0:
            raise Error("grouped validation needs one held-out query id per eval row")
        if eval_at <= 0:
            raise Error("eval_at must be a positive integer")
        var layout = device_group_layout[True](
            ctx, group_sizes, n, "eval_group_id: group ", "eval_group_id: the group sizes cover ",
        )
        rank_metric = Optional(DeviceRankingMetric(ctx, layout^, n))
    if n_rows > 0 and pfound_top == 0 and (
        objective == OBJECTIVE_QUERY_RMSE or objective == OBJECTIVE_PAIR_LOGIT or objective == OBJECTIVE_YETI_RANK
    ):
        if len(group_sizes) == 0:
            raise Error("grouped validation needs one held-out query id per eval row")
        if objective == OBJECTIVE_QUERY_RMSE:
            query = Optional(make_querywise_target_buffers(ctx, group_sizes, n, targets, w, False))
        else:
            # YetiRank's training gradients have no scalar loss. Its held-out
            # metric is PairLogit over unequal grades within each test query.
            pairs = Optional(make_pairwise_group_buffers[True](ctx, group_sizes, n, targets, w))
            blocks = max(blocks, len(group_sizes))
            loss_weight = pairs.value().pairs_total_weight
    var fv_n = 1
    var h_fv_n = blocks
    var vals_n = max_leaves * approx_dim
    return TestArm(
        n_rows,
        cindex^, targets^, w^,
        ctx.enqueue_create_buffer[DType.float32](approx_dim * n),
        ctx.enqueue_create_buffer[DType.float32](stat_count * n),
        ctx.enqueue_create_buffer[DType.float32](blocks),
        ctx.enqueue_create_buffer[DType.float32](fv_n),
        ctx.enqueue_create_host_buffer[DType.float32](h_fv_n),
        ctx.enqueue_create_buffer[DType.float32](2),
        ctx.enqueue_create_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_buffer[DType.uint8](max_depth),
        ctx.enqueue_create_buffer[DType.float32](vals_n),
        ctx.enqueue_create_host_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_host_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_host_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_host_buffer[DType.uint32](max_depth),
        ctx.enqueue_create_host_buffer[DType.uint8](max_depth),
        ctx.enqueue_create_host_buffer[DType.float32](vals_n),
        query^, pairs^, loss_weight, rank_metric^, eval_at, weighted,
        pfound_top, pfound_decay,
    )


def _apply_last_tree_to_test(
    ctx: DeviceContext,
    model: TAdditiveModel,
    layout: CompressedIndexLayout,
    mut test: TestArm,
    approx_dim: Int,
    learning_rate: Float32,
) raises:
    """One tree onto the held-out cursor, their `AddObliviousTree`.

    The LAST weak model only. `predict` packs the whole ensemble because
    it is called once; this runs per iteration, so it packs one tree --
    `depth` level records and `2^depth * dim` values -- and launches once.

    THE LEAF VALUES ALREADY CARRY THE LEARNING RATE. `fit` stores
    `leaf_values[i] * learning_rate` on the weak model (their
    `Rescale(step)` folded in), so this passes 1.0 and must NOT reapply
    it. Reapplying would make the held-out curve fall at a different rate
    from the learn curve, and the detector would stop on the wrong shape.
    """
    var t = model.size() - 1
    if t < 0:
        return
    var n = test.n_rows
    if not model.is_oblivious():
        # their `AppendModels` through `TAddModelDocParallel<
        # TNonSymmetricTree>` (`add_non_symmetric_tree_doc_parallel.cpp:
        # 182-206`): bins off the model, then `AddBinModelValues`. The
        # stored values already carry the rate, as above.
        add_non_symmetric_tree_to_cursor(
            ctx, layout, model.non_symmetric_models[t], test.cindex, n,
            test.cursor,
        )
        return
    ref weak = model.weak_models[t]
    var depth = weak.structure.get_depth()
    if depth == 0:
        return

    # TOMBSTONE: MOJOLEARN_GBDT_EVAL_FUSED (NEUTRAL) packed one-upload apply deleted 2026-11-15 by lane/expdel-05-trees;
    # code recoverable at 70801eb24c.
    # Restore: git apply experiments/removed/MOJOLEARN_GBDT_EVAL_FUSED.patch
    for level in range(depth):  # small-loop(depth: tree levels, at most 16): per-level apply launch arguments
        ref cf = layout.features[
            Int(weak.structure.splits[level].feature_id)
        ]
        test.h_off.unsafe_ptr().unsafe_store(
            level, cf.offset * UInt32(n)
        )
        test.h_shift.unsafe_ptr().unsafe_store(level, cf.shift)
        test.h_mask.unsafe_ptr().unsafe_store(level, cf.mask)
        test.h_bin.unsafe_ptr().unsafe_store(
            level, UInt32(Int(weak.structure.splits[level].bin_idx))
        )
        var take_bin = (
            Int(weak.structure.splits[level].split_type)
            == BIN_SPLIT_TAKE_BIN
        )
        test.h_eq.unsafe_ptr().unsafe_store(
            level, UInt8(1) if take_bin else UInt8(0)
        )
    var n_values = (1 << depth) * approx_dim
    # driver-loop: over the last tree's leaf values (leaves x approx_dim)
    for i in range(n_values):
        var v = Float32(0.0)
        if i < len(weak.leaf_values):
            v = weak.leaf_values[i]
        test.h_vals.unsafe_ptr().unsafe_store(i, v)

    ctx.enqueue_copy(dst_buf=test.d_off, src_ptr=test.h_off.unsafe_ptr())
    ctx.enqueue_copy(
        dst_buf=test.d_shift, src_ptr=test.h_shift.unsafe_ptr()
    )
    ctx.enqueue_copy(dst_buf=test.d_mask, src_ptr=test.h_mask.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=test.d_bin, src_ptr=test.h_bin.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=test.d_eq, src_ptr=test.h_eq.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=test.d_vals, src_ptr=test.h_vals.unsafe_ptr())

    var wide = (n + 255) // 256
    if wide > 1024:
        wide = 1024
    ctx.enqueue_function[compute_bins_and_add_kernel](
        test.cindex.unsafe_ptr(),
        test.d_off.unsafe_ptr(),
        test.d_shift.unsafe_ptr(),
        test.d_mask.unsafe_ptr(),
        test.d_bin.unsafe_ptr(),
        test.d_eq.unsafe_ptr(),
        Int32(depth),
        test.d_vals.unsafe_ptr(),
        Int32(n),
        test.cursor.unsafe_ptr(),
        Int32(approx_dim),
        Int32(n),
        # 1.0: the rate is already inside the stored leaf values
        grid_dim=(wide, approx_dim, 1),
        block_dim=(256, 1, 1),
    )


def _test_loss(
    ctx: DeviceContext,
    mut test: TestArm,
    objective: Int,
    num_classes: Int,
    alpha: Float32,
    logloss_border: Float32,
    approx_dim: Int,
) raises -> Float64:
    """The held-out loss, through the SAME target kernel the learn loss
    uses, so the two curves are the same quantity.

    Their `functionValue` with the sign flipped and divided by the row
    count, exactly as the learn loss is (by the summed weights when the
    held-out rows carry their own) -- which is what makes the detector's
    comparison meaningful.
    """
    # lane t1-tree-builder-ops: `_test_loss_enqueue`'s launches at slot 0
    # (they were a verbatim copy here), then the one readback.
    _test_loss_enqueue(
        ctx, test, objective, num_classes, alpha, logloss_border, approx_dim, 0,
    )
    ctx.enqueue_copy(dst_ptr=test.h_fv.unsafe_ptr(), src_buf=test.fv)
    ctx.synchronize()
    var value = Float64(test.h_fv.unsafe_ptr().unsafe_load(0))
    if test.rank_metric:  # NDCG of the LightGBM objectives, or PFound (lane w1068)
        return 1.0 - value
    return -value / test.loss_weight


def _test_loss_enqueue(
    ctx: DeviceContext,
    mut test: TestArm,
    objective: Int,
    num_classes: Int,
    alpha: Float32,
    logloss_border: Float32,
    approx_dim: Int,
    slot: Int,
) raises:
    """`_test_loss`'s launches with the folded sum left on the device in
    `test.fv[slot]`; no readback, no drain. Same kernels, same fold, so the
    same loss values."""
    var n = test.n_rows
    var blocks = (n + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    if objective == OBJECTIVE_MULTICLASS:
        blocks = multilogit_blocks(n)
        launch_multilogit_value_and_der_search(
            ctx, num_classes, n, test.targets, test.weights, test.weighted,
            test.cursor, n, test.cindex, False,
            test.fv_part, True, test.stats, n, test.mag_dummy, False,
        )
    elif objective == OBJECTIVE_MULTICLASS_OVA:
        blocks = multilogit_blocks(n)
        launch_one_vs_all_value_and_der[True](
            ctx, num_classes, n, test.targets, test.weights, test.weighted,
            test.cursor, n, test.cindex, False,
            test.fv_part, True, test.stats, n, test.mag_dummy, False,
        )
    elif objective == OBJECTIVE_MULTIRMSE:
        # (lane w1089b) minus the summed weighted squared error over the
        # target dimensions, whose quotient by the summed weights is the
        # square of CatBoost's MultiRMSE (its metric takes the root of the
        # same quotient, never divided by the dimension)
        blocks = multilogit_blocks(n)
        launch_multi_rmse_value_and_der[True](
            ctx, num_classes, n, test.targets, n, test.weights, test.weighted,
            test.cursor, n, test.cindex, False,
            test.fv_part, True, test.stats, n, test.mag_dummy, False,
        )
    elif test.rank_metric:
        var result = test.fv.create_sub_buffer[DType.float32](slot, 1)
        test.rank_metric.value().metric(ctx, test.targets, test.cursor, n, result, objective, test.weights,
                                        test.weighted, test.eval_at, test.pfound_top, test.pfound_decay)
        return
    elif test.query:
        launch_query_rmse_with[False](
            ctx, test.query.value(), test.cursor, False,
            test.stats, test.fv_part, True, test.mag_dummy, False,
        )
    elif test.pairs:
        blocks = -test.pairs.value().n_pairs
        _launch_pair_logit_group_layout[False, False](
            ctx, test.pairs.value(), test.cursor, False,
            test.stats, test.fv_part, True, test.mag_dummy, False,
        )
    else:
        launch_approximate[False](
            ctx, objective, test.targets, test.weights, Int32(n),
            test.cursor, Int32(1) if test.weighted else Int32(0), alpha, logloss_border,
            test.stats, test.fv_part, Int32(1),
            test.mag_dummy, Int32(0), blocks,
        )
    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
        test.fv_part.unsafe_ptr(), Int32(blocks),
        test.fv.unsafe_ptr().unsafe_offset(slot),
        grid_dim=1, block_dim=256,
    )


def _test_loss_div_kernel(
    fv: MutPointer[Float32, MutAnyOrigin],
    pending_in: Int32,
    denominator_bits: UInt64,
    ranking: Int32,
    losses: MutPointer[UInt64, MutAnyOrigin],
):
    """One thread a pending slot: `_test_loss`'s host expression in
    soft-float64 (gbdt/targets/heldout_loss_bits.mojo: `1 - NDCG` for the
    LightGBM ranking objectives, else `-double(fv[j]) / test_weight`),
    written as double bit patterns."""
    var j = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if j < Int(pending_in):
        losses.unsafe_store(j, heldout_loss_bits(fv.unsafe_load(j), denominator_bits, ranking != 0))


# TOMBSTONE: MOJOLEARN_GBDT_EVAL_FUSED (NEUTRAL) `_test_loss_flush` deleted 2026-11-15 by lane/expdel-05-trees; code
# recoverable at 70801eb24c.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_EVAL_FUSED.patch


def _heldout_loss_bits_gated_kernel(
    gate: MutPointer[Int32, MutAnyOrigin],
    fv: MutPointer[Float32, MutAnyOrigin],
    denominator_bits: UInt64,
    ranking: Int32,
    losses: MutPointer[UInt64, MutAnyOrigin],
):
    """`_test_loss_div_kernel` for one slot, behind the executor gate."""
    if gate.unsafe_load(0) != Int32(0):
        return
    _test_loss_div_kernel(fv, Int32(1), denominator_bits, ranking, losses)


def tree_op_heldout_loss(
    ctx: DeviceContext,
    mut gate: DeviceBuffer[DType.int32],
    mut test: TestArm,
    objective: Int,
    num_classes: Int,
    alpha: Float32,
    logloss_border: Float32,
    approx_dim: Int,
    mut losses: DeviceBuffer[DType.uint64],
    it: Int,
) raises:
    """Tree op TREE_OP_HELDOUT_LOSS (gbdt/tree_ops.mojo, lane
    t1-tree-builder-ops): the held-out loss of round `it` (1-based) as a
    program value. `_test_loss`'s launches (same target kernel, same fold
    into `test.fv[0]`), then `1 - NDCG` (ranking) or `-double(fv) / test_weight` in soft float64
    (`_test_loss_div_kernel`: the bits of `_test_loss`'s host expression)
    stored as `losses[it - 1]`, a binary64 bit pattern. The store is behind
    the gate, so the history past the stopping round is never written;
    `od_op_step` reads the word as the detector's input. Enqueue only."""
    if it < 1 or it > len(losses):
        raise Error("tree_op_heldout_loss: round " + String(it) + " outside the loss history")
    _test_loss_enqueue(
        ctx, test, objective, num_classes, alpha, logloss_border, approx_dim, 0,
    )
    ctx.enqueue_function[_heldout_loss_bits_gated_kernel](  # small-launch(one word): the round's loss
        gate.unsafe_ptr(), test.fv.unsafe_ptr(), bitcast[DType.uint64](test.loss_weight),
        Int32(1 if Bool(test.rank_metric) else 0), losses.unsafe_ptr().unsafe_offset(it - 1),
        grid_dim=(1, 1, 1), block_dim=(64, 1, 1),
    )


@fieldwise_init
struct FitResult(Movable):
    """What a fit reports beyond the model itself.

    `fit` returns only `learn_losses`, which is what its nine existing
    call sites expect; `fit_with_test` returns this.
    """

    var learn_losses: List[Float64]
    #: empty when there is no held-out set
    var test_losses: List[Float64]
    #: the index of the lowest TEST loss, or of the lowest learn loss when
    #: there is no test set. Their `TLearnProgress`'s best-iteration
    #: bookkeeping, kept in the detector here because it is the only
    #: object that already knows when a new best arrived.
    var best_iteration: Int
    #: True when the detector fired before `n_estimators` was reached
    var stopped_early: Bool
    #: the fit's tree-CTR state, handed back (the list `fit_with_test` was
    #: given: empty, or the one entry whose `assemble` builds the model's
    #: tree-CTR section)
    var tree_ctr: List[TreeCtrFit]
    #: the boosting loop's executed rounds and its time (the estimator's
    #: `fit_loop_`, core/fit_loop_clock.mojo; lane ab-loop-mode)
    var fit_loop: FitLoop
    #: (audit w1068a) the notice words a scorer's metric left while it decided
    #: when the fit stops (gbdt/stage_scorer.mojo `fit_notices`); empty here
    var notices: List[Float64]


@fieldwise_init
struct WarmStart(Movable):
    """The model a warm fit continues (lane w707, scikit-learn's
    `warm_start=True` of the boosting classes): its trees on the fit's own
    grid (`gbdt/train.mojo` takes the kept model's borders as the grid), how
    many stages they are, and the held-out losses of those stages the
    stopping rule has already read (empty: it starts afresh)."""

    var kept: TAdditiveModel
    var stages: Int
    var test_losses: List[Float64]


def seed_cursor(
    ctx: DeviceContext, mut cursor: DeviceBuffer[DType.float32],
    bias: Float64, bias_rest: List[Float64], n_rows: Int, approx_dim: Int,
    start: Int = 0,
) raises:
    """A cursor of `approx_dim` planes of `n_rows` at a model's starting
    point: `bias` in every plane, or (lane w707b) column d's own where the
    columns start apart (`TAdditiveModel.bias_rest`). Enqueue only; once per
    fit, held-out set or predict. A model of one output column fills once.

    `start` (lane w1072; 0: none): each row's own starting score, float32
    planes of this layout, for a model that starts from another estimator's
    predictions (gbdt/gbdt_member.mojo THE START), whose own starting point
    is 0: a host address the caller keeps alive until its next drain, or a
    hand-off slot's negative word. One device copy in the fill's place."""
    if start != 0:
        if bias != 0.0 or len(bias_rest) != 0 or len(cursor) < approx_dim * n_rows:
            raise Error("a model that starts from an estimator has no starting point of its own")
        if n_rows > 0:
            var planes = cursor.create_sub_buffer[DType.float32](0, approx_dim * n_rows)
            fold_x_fill(ctx, planes, start, approx_dim * n_rows)
        return
    if len(bias_rest) == 0:
        enqueue_fill(ctx, cursor, Float32(bias))
        return
    if len(bias_rest) != approx_dim - 1 or len(cursor) < approx_dim * n_rows:
        raise Error(
            "the model has " + String(len(bias_rest) + 1) + " starting points"
            + " for " + String(approx_dim) + " output columns"
        )
    for d in range(approx_dim):  # driver-loop: over the output columns
        var plane = cursor.create_sub_buffer[DType.float32](d * n_rows, n_rows)
        enqueue_fill(ctx, plane, Float32(bias if d == 0 else bias_rest[d - 1]))


def warm_test_cursor(
    ctx: DeviceContext, warm: WarmStart, fold_counts: List[Int],
    one_hot: List[Bool], mut test: TestArm, start: Int = 0,
) raises:
    """The held-out cursor of a warm fit: the kept model's raw prediction of
    the held-out rows (`start`: `seed_cursor`'s). Once per warm fit with a
    held-out set."""
    predict(
        warm.kept, ctx, test.n_rows, fold_counts, test.cindex, test.cursor,
        one_hot, start,
    )


@fieldwise_init
struct TTwoLevelTensorFitResult(Movable):
    """One-tree opt-in fit result with complete tensor model metadata."""

    var model: TAdditiveModel
    var borders: List[List[Float32]]
    var fold_counts: List[Int]
    var one_hot: List[Bool]
    var registry: TTensorCtrRegistry
    var leaf_sizes: List[Int]


def two_level_weighted_leaf_value_host(
    y: List[Float32], sample_weight: List[Float32],
    row_order: HostBuffer[DType.uint32], begin: Int, size: Int,
    learning_rate: Float32, l2_leaf_reg: Float32,
) raises -> Float32:
    """Estimate one validated partition; zero-mass occupied leaves return zero.

    A host reference only (lane cpu3-gbdt-a): the fit estimates its leaves
    on the device (`two_level_leaf_values_kernel`, a fixed lane fold); this
    sequential form stays for `checks/tree_ctr_slice_check.mojo`'s
    zero-mass statements."""
    var total = Float32(0.0)
    var total_weight = Float32(0.0)
    for i in range(size):
        var row = Int(row_order.unsafe_ptr().unsafe_load(begin + i))
        var weight = Float32(1.0) if len(sample_weight) == 0 else sample_weight[row]
        total = fma(weight, y[row], total)  # the default build's fused op (lane/pinned-mul-contract-free)
        total_weight += weight
    return (
        learning_rate * total / (total_weight + l2_leaf_reg)
        if total_weight > Float32(0.0) else Float32(0.0)
    )


def fit_two_level_feature_freq_tree(
    ctx: DeviceContext,
    initial: TStagedTensorCandidate,
    x_colmajor: List[Float32],
    y: List[Float32],
    sample_weight: List[Float32],
    base_quantized_cindex: List[UInt32],
    base_columns: List[List[UInt32]],
    base_fold_counts: List[Int],
    base_one_hot: List[Bool],
    base_borders: List[List[Float32]],
    n_rows: Int,
    n_raw_features: Int,
    grid: TBinarizationOptions,
    learning_rate: Float32 = Float32(0.03),
    l2_leaf_reg: Float32 = Float32(3.0),
    random_seed: UInt64 = UInt64(0),
    # The fit's device plan, read once at the binding entry.
    device_plan: DevicePlan = plan_for_single(),
    # (lane w1179) the targets and the weights on the device (`n_rows` words
    # each); `y` and `sample_weight` are then empty and not read
    y_there: Optional[DeviceBuffer[DType.float32]] = None,
    w_there: Optional[DeviceBuffer[DType.float32]] = None,
) raises -> TTwoLevelTensorFitResult:
    """Fit the supported two-level, one-tree RMSE tensor arm.

    This entry is intentionally separate from ordinary `fit_with_test` so
    its fixed depth, single target, and one-tree contract are
    impossible to select accidentally. An `initial` that holds the fit's
    rows on the device (`TFeatureFreqThere`, lane w1179) needs none of
    `x_colmajor`, `base_quantized_cindex` and `base_columns`.
    """
    if n_rows < 1 or (not y_there and len(y) != n_rows):
        raise Error("two-level tensor fit target shape mismatch")
    if len(sample_weight) != 0 and len(sample_weight) != n_rows:
        raise Error("two-level tensor fit weight shape mismatch")
    if not initial.there and len(x_colmajor) != n_rows * n_raw_features:
        raise Error("two-level tensor fit raw shape mismatch")
    if len(base_one_hot) != 0 and len(base_one_hot) != n_raw_features:
        raise Error("two-level tensor fit one-hot shape mismatch")
    # lane cpu3-gbdt-a: the stat planes, the weight checks and the two
    # magnitudes on the device (`two_level_prep_kernel`, then the fixed
    # lane fold); the host reads back four scalars (two sums, two flag
    # counts), never the rows. The inputs are uploaded once.
    var rows = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var stats = ctx.enqueue_create_buffer[DType.float32](2 * n_rows)
    var d_y: DeviceBuffer[DType.float32]
    if y_there:
        d_y = y_there.value().copy()
    else:
        d_y = ctx.enqueue_create_buffer[DType.float32](n_rows)
        ctx.enqueue_copy(dst_buf=d_y, src_ptr=y.unsafe_ptr())
    var has_w = Bool(w_there) or len(sample_weight) != 0
    var d_w: DeviceBuffer[DType.float32]
    if w_there:
        d_w = w_there.value().copy()
    else:
        d_w = ctx.enqueue_create_buffer[DType.float32](n_rows if has_w else 1)
        if has_w:
            ctx.enqueue_copy(dst_buf=d_w, src_ptr=sample_weight.unsafe_ptr())
    var prep_part = ctx.enqueue_create_buffer[DType.float32](
        TL_GRID * TL_PREP_LANES
    )
    ctx.enqueue_function[two_level_prep_kernel](
        d_y.unsafe_ptr(), d_w.unsafe_ptr(), Int32(1) if has_w else Int32(0),
        Int32(n_rows), rows.unsafe_ptr(), stats.unsafe_ptr(),
        prep_part.unsafe_ptr(),
        grid_dim=(TL_GRID, 1, 1), block_dim=(TL_BLOCK, 1, 1),
    )
    var prep_sums = ctx.enqueue_create_buffer[DType.float32](TL_PREP_LANES)
    ctx.enqueue_function[deterministic_sum_lanes_kernel[TL_PREP_LANES]](
        prep_part.unsafe_ptr(), Int32(TL_GRID), prep_sums.unsafe_ptr(),
        grid_dim=1, block_dim=256,
    )
    var h_prep = ctx.enqueue_create_host_buffer[DType.float32](TL_PREP_LANES)
    ctx.enqueue_copy(dst_buf=h_prep, src_buf=prep_sums)
    ctx.synchronize()
    var weight_mag = h_prep[0]
    var grad_mag = h_prep[1]
    if h_prep[2] != Float32(0.0):
        raise Error("two-level tensor fit weight is invalid")
    if h_prep[3] != Float32(0.0):
        raise Error("two-level tensor fit weighted target is not finite")
    _ = h_prep^
    _ = prep_part^
    _ = prep_sums^
    # THE WEIGHTED L2 (lane w3f2-gbdtw, 2026-11-24): `ScaleL2Reg(l2,
    # sumAllWeights, allDocCount)`, once per fit, before the split scores
    # and the leaves read it; the host twin
    # (`gbdt_fit_two_level_feature_freq_run`) scales by the same fold.
    # Unweighted, `l2_leaf_reg` exactly.
    var l2_reg = l2_leaf_reg
    if has_w:
        l2_reg = device_weighted_l2(ctx, l2_leaf_reg, d_w, n_rows)
    _ = d_y^
    _ = d_w^
    if not isfinite(weight_mag) or not isfinite(grad_mag):
        raise Error("two-level tensor fit weighted statistics overflow")
    if not (weight_mag > Float32(0.0)):
        raise Error("two-level tensor fit weights sum to zero")
    var trace = IdentityTrace.disabled()
    var times = StageTimes()
    times.enabled = False
    var tree = run_sequential_two_level_feature_freq_tree(
        device_plan, ctx, initial, x_colmajor, base_quantized_cindex,
        base_columns, base_fold_counts, base_one_hot,
        n_rows, n_raw_features, 2, grid, rows, stats,
        weight_mag, grad_mag, SCORE_FUNCTION_COSINE, False,
        l2_reg, Float32(0.0), random_seed, True,
        n_raw_features, base_borders, trace, times, "tensor_fit",
    )
    # lane cpu3-gbdt-a: the leaves on the device over the final row order
    # (`two_level_leaf_partials_kernel`, `two_level_leaf_values_kernel`);
    # the leaf table is the tree's launch arguments (two words a leaf) and
    # only the leaf values come back, once, for the model.
    var n_leaves = len(tree.leaf_sizes)
    var h_tab = ctx.enqueue_create_host_buffer[DType.uint32](2 * n_leaves)
    for leaf in range(n_leaves):  # small-loop(n_leaves: the depth-two tree's four leaves): launch table of offsets and sizes
        h_tab.unsafe_ptr().unsafe_store(2 * leaf, UInt32(tree.leaf_offsets[leaf]))
        h_tab.unsafe_ptr().unsafe_store(2 * leaf + 1, UInt32(tree.leaf_sizes[leaf]))
    var d_tab = ctx.enqueue_create_buffer[DType.uint32](2 * n_leaves)
    ctx.enqueue_copy(dst_buf=d_tab, src_ptr=h_tab.unsafe_ptr())
    var leaf_part = ctx.enqueue_create_buffer[DType.float32](
        n_leaves * TL_GRID * 2
    )
    ctx.enqueue_function[two_level_leaf_partials_kernel](
        rows.unsafe_ptr(), stats.unsafe_ptr(), Int32(n_rows),
        d_tab.unsafe_ptr(), leaf_part.unsafe_ptr(),
        # where the split schedule left the stat planes: in place beside
        # the row ids under the index-only schedule, moved with them under
        # the permuting reorder (`two_level_leaf_partials_kernel`)
        Int32(1) if SYM_RIDX_SPLITS_2031 else Int32(0),
        grid_dim=(TL_GRID, n_leaves, 1), block_dim=(TL_BLOCK, 1, 1),
    )
    var d_leaves = ctx.enqueue_create_buffer[DType.float32](n_leaves)
    ctx.enqueue_function[two_level_leaf_values_kernel](
        leaf_part.unsafe_ptr(), learning_rate, l2_reg,
        d_leaves.unsafe_ptr(),
        grid_dim=(n_leaves, 1, 1), block_dim=(TL_GRID, 1, 1),
    )
    var h_leaves = ctx.enqueue_create_host_buffer[DType.float32](n_leaves)
    ctx.enqueue_copy(dst_buf=h_leaves, src_buf=d_leaves)
    ctx.synchronize()
    # past the drain [[mojo-buffer-freed-at-last-use]]: every buffer a
    # queued launch or copy read is held to here
    _ = h_tab^
    _ = d_tab^
    _ = leaf_part^
    _ = d_leaves^
    _ = rows^
    _ = stats^
    var structure = TObliviousTreeStructure()
    structure.splits = tree.splits.copy()
    var weak = TObliviousTreeModel(structure^)
    weak.dim = 1
    weak.leaf_values = List[Float32](length=n_leaves, fill=Float32(0.0))
    unsafe_memcpy(
        dest=weak.leaf_values.unsafe_ptr(), src=h_leaves.unsafe_ptr(),
        count=n_leaves,
    )
    _ = h_leaves^
    var model = TAdditiveModel()
    model.add_weak_model(weak^)
    var output_one_hot = base_one_hot.copy()
    while len(output_one_hot) < len(tree.stable_fold_counts):
        output_one_hot.append(False)
    return TTwoLevelTensorFitResult(
        model^, tree.stable_borders.copy(), tree.stable_fold_counts.copy(),
        output_one_hot^, tree.registry.copy(), tree.leaf_sizes.copy(),
    )



def _tree_tag(iteration: Int) -> String:
    """`treeNNN` prefix for identity-trace tags, zero-padded to sort in
    fit order."""
    var s = String(iteration)
    while s.byte_length() < 3:
        s = String("0") + s
    return String("tree") + s


struct TEstimationWorkspace(Movable):
    """The leaf-estimation stage's per-shape buffers, owned by the FIT.

    ================= DEVIATION 1890 =================
    CatBoost does not allocate the estimator's gathers per tree and
    neither should this: their `TCudaManager` hands every estimator
    buffer out of the per-device memory pool (`cuda_lib/memory_pool.h`),
    so tree 2's `TDocParallelLeavesEstimator` reuses tree 1's device
    memory. This implementation called `enqueue_create_buffer` inside
    `_estimate_and_apply` -- THREE fresh `n_rows`-sized buffers (target,
    weights, `approx_dim * n_rows` of cursor), the two partition-offset
    buffers plus their host staging, and the estimate's device/host pair,
    for EVERY estimation task, and Logloss runs one task per permutation
    per tree. Same repair as `TTreeWorkspace`'s (its DEVIATION BLOCK is
    the precedent, POOL OF ONE and all): the fit holds the list across
    trees, keyed by the dataset shape, and a shape change rebuilds it.

    `n_leaves_cap` is a CAPACITY, not an exact key: a non-symmetric tree
    that stopped early has fewer leaves, and every consumer walks exactly
    `n_leaves` entries (grid y, `bin_count` loops), so a wider buffer is
    bit-inert. Growing reallocates; shrinking reuses.

    THE LIFETIME RULE RIDES ALONG [[mojo-buffer-freed-at-last-use]]: the
    workspace OWNS these buffers across trees, so nothing in
    `_estimate_and_apply` dies under a queued copy any more -- the
    staging halves (`h_po`/`h_ps`/`h_est`) are rewritten by the NEXT call
    only after this call's tail drain, which is what makes the reuse
    race-free (see DEVIATION 1891 at that drain).
    ==================================================
    """

    var n_rows_key: Int
    var approx_dim_key: Int
    #: the gathered target's plane count: 1, or the target dimension for
    #: MultiRMSE, whose target is dim-major planes like the cursor
    var target_planes_key: Int
    var n_leaves_cap: Int
    var g_target: DeviceBuffer[DType.float32]
    var g_weights: DeviceBuffer[DType.float32]
    var g_cursor: DeviceBuffer[DType.float32]
    var d_p_off: DeviceBuffer[DType.uint32]
    var d_p_sz: DeviceBuffer[DType.uint32]
    var h_po: HostBuffer[DType.uint32]
    var h_ps: HostBuffer[DType.uint32]
    var d_est: DeviceBuffer[DType.float32]
    var h_est: HostBuffer[DType.float32]
    #: DEVIATION 3041: the oracle's own device buffers, under their own
    #: exact keys (`pointwise_oracle.OracleScratchPool`)
    var oracle_scratch: OracleScratchPool
    #: the batched path's (`_estimate_prepare`) oracle buffers, carved from
    #: the fit's arena and kept for the fit, one entry per exact key (a tree
    #: that stops early has fewer leaves); empty on every workspace the
    #: one-call path builds
    var arena_scratch: List[OracleDeviceScratch]
    var arena_host: List[OracleHostScratch]
    #: lane fix-g1-gbdt (`IDN_GBDT_MC_ONE_STEP_DEVICE`): the MultiClass
    #: one-step's device stashes, kept for the fit like the buffers above.
    #: `mc_grad` holds `n_leaves * approx_dim` reduced der floats, `mc_hess`
    #: the `k (k + 1) / 2` reduced Hessian columns per leaf
    #: (`k = approx_dim + 1`), `mc_not_pd` one fallback flag per leaf and
    #: `h_mc_not_pd` its host copy. One element each on the arena workspace,
    #: which never takes this path (`mc_hess_len` / `mc_grad_len` gate it).
    var mc_grad: DeviceBuffer[DType.float32]
    var mc_hess: DeviceBuffer[DType.float32]
    var mc_not_pd: DeviceBuffer[DType.uint32]
    var h_mc_not_pd: HostBuffer[DType.uint32]
    var mc_grad_len: Int
    var mc_hess_len: Int
    #: lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): at most one
    #: estimation task whose tail drain was deferred to the next tree's
    #: search drain (`finish_deferred_estimation` settles it). Empty
    #: otherwise.
    var pending: List[PendingEstimationTail]
    #: lane cpu4-gbdt: the device leaf walk's state (`device_walker.mojo`)
    #: for up to `n_leaves_cap` leaves, kept for the fit like the buffers
    #: above, and a one-word device count (DEVIATION 74's fallback flags)
    #: with its host word
    var walk: WalkBuffers
    var d_count: DeviceBuffer[DType.uint32]
    var h_count: HostBuffer[DType.uint32]
    #: lane gbdt-host-loops-12: the multi-dimensional device walk's state
    #: (`device_walker.MultiWalkBuffers`) for up to `n_leaves_cap` leaves of
    #: up to `approx_dim + 1` components (MultiClass's pinned plane)
    var mwalk: MultiWalkBuffers
    #: lane/apple-fast-sym-est: the FAST + Apple estimation task's buffers
    #: (`apple_fast_est.AppleEstScratch`), pool of one; empty in every
    #: build without one of its defines
    var apple_est: List[AppleEstScratch]

    def __init__(
        out self,
        ctx: DeviceContext,
        mut arena: BufferArena,
        n_rows: Int,
        n_leaves: Int,
    ) raises:
        """The same buffers at `approx_dim` 1, carved from `arena`
        (`gbdt/gpu_util/arena.mojo`) for the batched path."""
        self.n_rows_key = n_rows
        self.approx_dim_key = 1
        self.target_planes_key = 1
        self.n_leaves_cap = n_leaves
        self.g_target = arena.device[DType.float32](ctx, n_rows)
        self.g_weights = arena.device[DType.float32](ctx, n_rows)
        self.g_cursor = arena.device[DType.float32](ctx, n_rows)
        self.d_p_off = arena.device[DType.uint32](ctx, n_leaves)
        self.d_p_sz = arena.device[DType.uint32](ctx, n_leaves)
        self.h_po = arena.host_buffer[DType.uint32](ctx, n_leaves)
        self.h_ps = arena.host_buffer[DType.uint32](ctx, n_leaves)
        self.d_est = arena.device[DType.float32](ctx, n_leaves)
        self.h_est = arena.host_buffer[DType.float32](ctx, n_leaves)
        self.oracle_scratch = OracleScratchPool()
        self.arena_scratch = List[OracleDeviceScratch]()
        self.arena_host = List[OracleHostScratch]()
        self.mc_grad = arena.device[DType.float32](ctx, 1)
        self.mc_hess = arena.device[DType.float32](ctx, 1)
        self.mc_not_pd = arena.device[DType.uint32](ctx, 1)
        self.h_mc_not_pd = arena.host_buffer[DType.uint32](ctx, 1)
        self.mc_grad_len = 0
        self.mc_hess_len = 0
        self.pending = List[PendingEstimationTail]()
        self.walk = WalkBuffers(ctx, arena, n_leaves)
        self.d_count = arena.device[DType.uint32](ctx, 1)
        self.h_count = arena.host_buffer[DType.uint32](ctx, 1)
        # the batched path is single-dimensional: a one-leaf placeholder
        # (`device_multi_walk_supported` refuses any task it cannot hold)
        self.mwalk = MultiWalkBuffers(ctx, 1, 1)
        self.apple_est = List[AppleEstScratch]()

    def __init__(
        out self,
        ctx: DeviceContext,
        n_rows: Int,
        approx_dim: Int,
        n_leaves: Int,
        target_planes: Int = 1,
    ) raises:
        self.n_rows_key = n_rows
        self.approx_dim_key = approx_dim
        self.target_planes_key = target_planes
        self.n_leaves_cap = n_leaves
        self.g_target = ctx.enqueue_create_buffer[DType.float32](
            target_planes * n_rows
        )
        self.g_weights = ctx.enqueue_create_buffer[DType.float32](n_rows)
        self.g_cursor = ctx.enqueue_create_buffer[DType.float32](
            approx_dim * n_rows
        )
        self.d_p_off = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
        self.d_p_sz = ctx.enqueue_create_buffer[DType.uint32](n_leaves)
        self.h_po = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
        self.h_ps = ctx.enqueue_create_host_buffer[DType.uint32](n_leaves)
        self.d_est = ctx.enqueue_create_buffer[DType.float32](
            n_leaves * approx_dim
        )
        self.h_est = ctx.enqueue_create_host_buffer[DType.float32](
            n_leaves * approx_dim
        )
        self.oracle_scratch = OracleScratchPool()
        self.arena_scratch = List[OracleDeviceScratch]()
        self.arena_host = List[OracleHostScratch]()
        # lane fix-g1-gbdt: sized only where the MultiClass one-step can run
        # (approx_dim > 1); one element otherwise
        var mc_grad_len = 0
        var mc_hess_len = 0
        comptime if IDN_GBDT_MC_ONE_STEP_DEVICE:
            if approx_dim > 1:
                var mc_k = approx_dim + 1
                mc_grad_len = n_leaves * approx_dim
                mc_hess_len = n_leaves * ((mc_k * (mc_k + 1)) // 2)
        var mc_flag_len = 1
        if mc_hess_len > 0 and n_leaves > 1:
            mc_flag_len = n_leaves
        self.mc_grad = ctx.enqueue_create_buffer[DType.float32](
            mc_grad_len if mc_grad_len > 0 else 1
        )
        self.mc_hess = ctx.enqueue_create_buffer[DType.float32](
            mc_hess_len if mc_hess_len > 0 else 1
        )
        self.mc_not_pd = ctx.enqueue_create_buffer[DType.uint32](mc_flag_len)
        self.h_mc_not_pd = ctx.enqueue_create_host_buffer[DType.uint32](
            mc_flag_len
        )
        self.mc_grad_len = mc_grad_len
        self.mc_hess_len = mc_hess_len
        self.pending = List[PendingEstimationTail]()
        self.walk = WalkBuffers(ctx, n_leaves)
        self.d_count = ctx.enqueue_create_buffer[DType.uint32](1)
        self.h_count = ctx.enqueue_create_host_buffer[DType.uint32](1)
        # a two-class MultiClass oracle is `approx_dim == 1` with two
        # components, so the walk is sized at `approx_dim + 1` always (leaf
        # sized; a one-leaf placeholder where no tree has leaves)
        self.mwalk = MultiWalkBuffers(ctx, n_leaves, approx_dim + 1)
        self.apple_est = List[AppleEstScratch]()


struct PendingEstimationTail(Movable):
    """lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): what a one-step
    device estimation task (F5's `newton_one_step_kernel` or the MultiClass
    `multiclass_one_step_kernel`) must keep alive past the drain it no longer
    takes itself: the oracle (its buffers are operands of queued launches and
    copies, the step-33 race class) and the weighted fit's host mask (the
    source of a queued copy). The leaf values sit in the workspace's `h_est`
    (and the MultiClass fallback flags in `h_mc_not_pd`) once the queue
    drains."""

    var oracle: BinOptimizedOracle
    var h_mask: HostBuffer[DType.float32]
    #: how many floats of `h_est` are the task's leaf values
    var n_values: Int
    var n_leaves: Int
    #: True on the MultiClass path: DEVIATION 74's counter reads the flags
    var count_not_pd: Bool
    var leaf_tag: String

    def __init__(
        out self,
        var oracle: BinOptimizedOracle,
        var h_mask: HostBuffer[DType.float32],
        n_values: Int,
        n_leaves: Int,
        count_not_pd: Bool,
        leaf_tag: String,
    ):
        self.oracle = oracle^
        self.h_mask = h_mask^
        self.n_values = n_values
        self.n_leaves = n_leaves
        self.count_not_pd = count_not_pd
        self.leaf_tag = leaf_tag.copy()


def _append_deferred_oblivious_tree(
    mut model: TAdditiveModel,
    splits: List[TBinarySplit],
    leaf_values: List[Float32],
    approx_dim: Int,
    learning_rate: Float32,
) raises:
    """lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): the boosting
    loop's oblivious `AddWeakModel` for a tree whose leaf values arrived
    through `finish_deferred_estimation`; the same statements as the loop's
    own append (DEVIATION 256's host rescale included)."""
    var structure = TObliviousTreeStructure()
    # driver-loop: over the tree splits (depth)
    for i in range(len(splits)):
        structure.splits.append(splits[i])
    var weak = TObliviousTreeModel(structure^)
    weak.dim = approx_dim
    # driver-loop: over the leaf values (leaves x approx_dim)
    for i in range(len(leaf_values)):
        weak.leaf_values.append(rescaled_leaf(leaf_values[i], learning_rate))
    model.add_weak_model(weak^)


def _settle_deferred_tree(
    ctx: DeviceContext,
    mut est_ws: List[TEstimationWorkspace],
    mut model: TAdditiveModel,
    mut deferred_splits: List[TBinarySplit],
    mut has_deferred_tree: Bool,
    approx_dim: Int,
    learning_rate: Float32,
    mut not_pd_total: Int,
    mut trace: IdentityTrace,
    mut stage_times: StageTimes,
) raises:
    """lane fix-g1-gbdt: settle the pending tree (if any) and append it."""
    if not has_deferred_tree:
        return
    var prev_values = List[Float32]()
    if not finish_deferred_estimation(
        ctx, est_ws, prev_values, not_pd_total, trace, stage_times
    ):
        raise Error(
            "IDN_GBDT_SYM_EST_DEFER_DRAIN: a tree was deferred but its"
            " estimation task is not pending"
        )
    if len(prev_values) != (1 << len(deferred_splits)) * approx_dim:
        raise Error(
            "the deferred estimator returned " + String(len(prev_values))
            + " leaf values for a depth-" + String(len(deferred_splits))
            + " tree x " + String(approx_dim) + " dims"
        )
    _append_deferred_oblivious_tree(
        model, deferred_splits, prev_values, approx_dim, learning_rate
    )
    deferred_splits.clear()
    has_deferred_tree = False


def finish_deferred_estimation(
    ctx: DeviceContext,
    mut est_ws: List[TEstimationWorkspace],
    mut leaf_values: List[Float32],
    mut not_pd_total: Int,
    mut trace: IdentityTrace,
    mut stage_times: StageTimes,
) raises -> Bool:
    """lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): settle the
    estimation task whose tail drain was deferred, and hand back its leaf
    values. Returns False (and touches nothing) when none is pending.

    The caller calls this right after the NEXT tree's search returned, so
    that search's drain already ran every queued op of the task (one
    in-order queue); the `synchronize` here finds the queue idle and only
    makes the host reads below independent of which drain kind the search
    took. Then the values, DEVIATION 74's counter and the trace record the
    task's own tail would have produced, and the oracle and mask die past
    the drain."""
    if len(est_ws) == 0 or len(est_ws[0].pending) == 0:
        return False
    ctx.synchronize()
    var tail = est_ws[0].pending.pop()
    if tail.count_not_pd:
        # the per-leaf fallback flags counted on the device (one word)
        not_pd_total += Int(est_ws[0].h_count.unsafe_ptr().unsafe_load(0))
    # one bulk copy of the read-back leaf values (no element loop)
    leaf_values.clear()
    if tail.n_values > 0:
        leaf_values.resize(unsafe_uninit_length=tail.n_values)
        unsafe_memcpy(
            dest=leaf_values.unsafe_ptr(),
            src=est_ws[0].h_est.unsafe_ptr(),
            count=tail.n_values,
        )
    merge_stage_times(stage_times, tail.oracle.times)
    trace.record_list_f32(tail.leaf_tag, leaf_values)
    _ = tail^  # past the drain (step-33 race class, device side)
    return True


# ===========================================================================
# Tree op TREE_OP_LEAF_ESTIMATE (lane t1b-tree-leaf-and-node-ops, 2026-11-09;
# plan EXECUTOR_T1_TREE_OPS (git history) section 2 and 5): `_estimate_and_apply`'s
# single-dimensional device walk for ONE (partition, cursor) as an
# enqueue-only op. What it removes from the round, against the call above:
#   - the host pack of `leaf_offsets` / `sizes` and the two uploads
#     (`h_po` / `h_ps`): the partition op's scanned words become `d_p_off` /
#     `d_p_sz` on the device (`enqueue_partition_words_u32`);
#   - the walk's drain after its first `iterations` line-search evaluations
#     and its host read of the control word: the steps and the accept/stop
#     decisions run in `walker_accept_kernel`, the stop's outcome is a
#     status word (`device_walk_enqueue_bounded`);
#   - the leaves' copy home (`h_est`) and the task's tail drain: the leaves
#     stay in `leaf_out` (the model's values) and `leaf_scaled` (times the
#     learning rate, TREE_OP_APPLY's input).
# The kernels, their order and their inputs are `_estimate_and_apply`'s
# device walk with two differences, both bit-inert: the oracle is told every
# leaf may hold all `n_rows` rows (its two grid bounds, `row_bound` of the
# weight fold and the shift-add width, are occupancy only: the full grid
# gives the same bits, `compute_partition_stats`' docstring), and the rows of
# each leaf are the partition op's order (ascending row id, the order
# `partition_from_bins` gives every Depthwise / Lossguide task already).
# ===========================================================================


def _leaf_out_gated_kernel(
    gate: MutPointer[Int32, MutAnyOrigin],
    est: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    learning_rate: Float32,
    leaf_out: MutPointer[Float32, MutAnyOrigin],
    scaled: MutPointer[Float32, MutAnyOrigin],
):
    """While the gate is open, one thread per leaf: `leaf_out[i] = est[i]` (the
    model's leaf) and `scaled[i] = est[i] * learning_rate` as the correctly
    rounded float product (`scaled_copy_kernel`'s statement, the model's
    rescale). Past the stop both stay as the stopping round left them."""
    if gate.unsafe_load(0) != Int32(0):
        return
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n_in):
        return
    var v = est.unsafe_load(i)
    leaf_out.unsafe_store(i, v)
    scaled.unsafe_store(i, rescaled_leaf(v, learning_rate))


struct LeafEstimateOpState(Movable):
    """The op's buffers for one fit, made once before the loop: the
    estimation workspace (gathers, `d_p_off` / `d_p_sz`, the walk, the
    oracle's pooled device scratch) and the oracle's host staging, sized for
    `n_leaves` (pass `1 << max_depth`) leaves of a single-dimensional
    cursor. `sm` is the multiprocessor count, read once here (one
    `get_attribute` costs ~1.3 ms on Metal)."""

    var est_ws: List[TEstimationWorkspace]
    var host: List[OracleHostScratch]
    var n_rows: Int
    var n_leaves: Int
    var sm: Int
    #: False until the first op filled the pooled `d_leaves` with
    #: `[0, n_leaves)` (`make_bin_optimized_oracle`'s `leaves_ready`)
    var leaves_ready: Bool
    #: every leaf's row bound handed to the oracle (all `n_rows`)
    var size_bound: List[Int]

    def __init__(out self, ctx: DeviceContext, n_rows: Int, n_leaves: Int, sm_count: Int = -1) raises:
        if n_rows <= 0 or n_leaves <= 0:
            raise Error("LeafEstimateOpState: n_rows and n_leaves must be positive")
        self.n_rows = n_rows
        self.n_leaves = n_leaves
        var sm = sm_count
        if sm < 0:
            sm = device_multiprocessor_count(ctx)
        self.sm = sm
        self.est_ws = List[TEstimationWorkspace]()
        self.est_ws.append(TEstimationWorkspace(ctx, n_rows, 1, n_leaves, 1))
        var fv_blocks = (n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
        self.host = List[OracleHostScratch]()
        self.host.append(
            OracleHostScratch(
                n_leaves, 1, 1, fv_blocks,
                ctx.enqueue_create_host_buffer[DType.uint32](n_leaves),
                ctx.enqueue_create_host_buffer[DType.float32](n_leaves),
                ctx.enqueue_create_host_buffer[DType.float32](fv_blocks),
                ctx.enqueue_create_host_buffer[DType.float32](2 * n_leaves),
                ctx.enqueue_create_host_buffer[DType.float32](n_leaves),
                ctx.enqueue_create_host_buffer[DType.float32](2 * n_leaves),
            )
        )
        self.leaves_ready = False
        self.size_bound = List[Int](length=n_leaves, fill=n_rows)


def tree_op_leaf_estimate_supported(
    objective: Int, leaf_estimation_method: Int, approx_dim: Int
) -> Bool:
    """The tasks TREE_OP_LEAF_ESTIMATE restates: a single-dimensional
    pointwise loss (no QueryRMSE / PairLogit / YetiRank grouping, no
    multiclass family) under Newton or Gradient, weighted or not, any
    iteration count. Every other task keeps `_estimate_and_apply`."""
    return (
        approx_dim == 1
        and sym_objective_is_pointwise(objective)
        and (
            leaf_estimation_method == LEAF_ESTIMATION_NEWTON
            or leaf_estimation_method == LEAF_ESTIMATION_GRADIENT
        )
    )


def tree_op_leaf_estimate(
    ctx: DeviceContext,
    mut gate: DeviceBuffer[DType.int32],
    mut state: LeafEstimateOpState,
    var row_order: DeviceBuffer[DType.uint32],
    var part_words: DeviceBuffer[DType.int64],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    mut cursor: DeviceBuffer[DType.float32],
    objective: Int,
    alpha: Float32,
    estimator_alpha: Float32,
    logloss_border: Float32,
    l2_leaf_reg: Float32,
    leaf_estimation_method: Int,
    num_classes: Int,
    iters: Int,
    learning_rate: Float32,
    mut leaf_out: DeviceBuffer[DType.float32],
    mut leaf_scaled: DeviceBuffer[DType.float32],
    mut status: DeviceBuffer[DType.int32],
) raises:
    """Tree op TREE_OP_LEAF_ESTIMATE (gbdt/tree_ops.mojo): one tree's leaves
    estimated on the device from the partition TREE_OP_PARTITION left in
    its partitioner (`row_order` a handle onto `parts.vals`, `part_words`
    onto `parts.d_part`: offsets / sizes; handles so a caller keeping the
    partitioner and this state in one struct passes no two `mut` views of
    it) at `cursor`, the walk's Newton (or Gradient) steps and their stop
    included. Enqueue only: nothing is read back and nothing drains.

    Writes `leaf_out[0, n_leaves)` (the model's leaves) and
    `leaf_scaled[0, n_leaves)` (times `learning_rate`, TREE_OP_APPLY's
    `leaf_values`), both behind the gate; the walk's buffers are round-local.
    `cursor` is only read (the oracle walks its own gathered copy): the
    round's cursor add is TREE_OP_APPLY's.

    The status. `status[0]` is LEAF_STATUS_HOST_TAIL when the first `iters`
    line-search evaluations accepted nothing, the walker's never-accepted
    tail (`descent_helpers.cpp:179`, up to 100 halvings, one drain each).
    Join the loop with `step_fail_joins_loop(ctx, words, status, it)` right
    after the op: TREE_OP_APPLY and every carried op after it are then
    gated off, so the cursors, the loss history and the detector are as
    round `it - 1` left them; the driver restores the bootstrap seeds from
    TREE_OP_SEED_SNAPSHOT, runs round `it` on the host-driven path
    (`_estimate_and_apply`, which owns the tail) and restarts the device
    loop at `it + 1`. Same bits as the host-driven fit either way.

    Refuses (on the host, before enqueueing) a task outside
    `tree_op_leaf_estimate_supported` or larger than `state`."""
    if not tree_op_leaf_estimate_supported(objective, leaf_estimation_method, 1):
        raise Error(
            "tree_op_leaf_estimate: objective " + String(objective) + " / method "
            + String(leaf_estimation_method) + " is not a single-dimensional pointwise Newton or Gradient walk"
        )
    var n_rows = state.n_rows
    var n_leaves = state.n_leaves
    if len(row_order) < n_rows or len(part_words) < 2 * n_leaves + 2:
        raise Error("tree_op_leaf_estimate: the partitioner is smaller than the op state")
    if len(leaf_out) < n_leaves or len(leaf_scaled) < n_leaves:
        raise Error("tree_op_leaf_estimate: leaf_out / leaf_scaled hold fewer than " + String(n_leaves) + " leaves")
    if iters < 1:
        raise Error("tree_op_leaf_estimate: leaf_estimation_iterations must be positive")
    var sm = state.sm
    var leaves_ready = state.leaves_ready
    var size_bound = state.size_bound.copy()
    var host_ws = Optional(state.host[0].handles())
    var oracle_ws = state.est_ws[0].oracle_scratch.take(
        ctx, n_rows, n_leaves, objective, num_classes, sm, 0,
    )
    # handle views onto the workspace (the same device memory; the pool keeps
    # it alive past this call), so no call takes two `mut` fields of one value
    var g_target = state.est_ws[0].g_target.copy()
    var g_weights = state.est_ws[0].g_weights.copy()
    var g_cursor = state.est_ws[0].g_cursor.copy()
    var d_p_off = state.est_ws[0].d_p_off.copy()
    var d_p_sz = state.est_ws[0].d_p_sz.copy()
    var walk = state.est_ws[0].walk.handles()
    # the partition's offsets and sizes, on the device (the host pack and
    # its two uploads in `_estimate_and_apply`)
    enqueue_partition_words_u32_from(ctx, part_words, n_leaves, d_p_off, d_p_sz)
    # target, weights and cursor into the partition's row order
    launch_gather_with_mask_f32(ctx, g_target, targets, row_order, n_rows, UInt32(0xFFFFFFFF))
    if has_weights:
        launch_gather_with_mask_f32(ctx, g_weights, weights, row_order, n_rows, UInt32(0xFFFFFFFF))
    launch_gather_planes_with_mask_f32(ctx, g_cursor, cursor, row_order, n_rows, UInt32(0xFFFFFFFF), 1, n_rows)
    var oracle = make_bin_optimized_oracle(
        ctx, n_rows, n_leaves, size_bound,
        g_target.copy(), g_weights.copy(), g_cursor.copy(),
        d_p_off.copy(), d_p_sz.copy(),
        has_weights,
        objective,
        alpha,
        estimator_alpha,
        logloss_border,
        Float64(l2_leaf_reg),
        sm,
        leaf_estimation_method,
        num_classes,
        None,
        None,
        None,
        UInt64(0),
        oracle_ws^,
        # the weighted fold stays in `d_part_stats` for the walk to stash
        defer_weights=has_weights,
        host_scratch=host_ws^,
        leaves_ready=leaves_ready,
        weights_on_device=has_weights,
    )
    if not device_walk_supported(oracle, BACKTRACKING_ANY_IMPROVEMENT, n_leaves, walk.cap):
        raise Error("tree_op_leaf_estimate: the oracle is not a single-dimensional device walk")
    device_walk_enqueue_bounded(ctx, oracle, walk, iters, gate, status)
    var est = walk.result()
    var blocks = (n_leaves + 255) // 256
    ctx.enqueue_function[_leaf_out_gated_kernel](
        gate.unsafe_ptr(), est.unsafe_ptr(), Int32(n_leaves), learning_rate,
        leaf_out.unsafe_ptr(), leaf_scaled.unsafe_ptr(),
        grid_dim=(blocks, 1, 1), block_dim=(256, 1, 1),
    )
    # Every buffer the queued launches read is a handle onto the fit's pool
    # (`state`), so the oracle and the walk handles may die here, before the
    # launches run: the memory lives in `state` (DEVIATION 3041 / 1890).
    _ = walk^
    _ = oracle^
    state.leaves_ready = True


def _estimate_and_apply[
    # (lane w1089d) monotone constraints on symmetric trees: the task's walk
    # is projected onto the constraint (`isotonic_walk_estimate`, the `iso`
    # argument). `fit_with_test[..., True]` alone takes this instantiation;
    # every other caller's is `False`, whose statements are the ones this
    # function had.
    iso_walk: Bool = False,
](
    ctx: DeviceContext,
    n_rows: Int,
    approx_dim: Int,
    n_leaves: Int,
    sizes: List[Int],
    leaf_offsets: List[Int],
    mut row_index: DeviceBuffer[DType.uint32],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    mut cursor: DeviceBuffer[DType.float32],
    objective: Int,
    alpha: Float32,
    estimator_alpha: Float32,
    logloss_border: Float32,
    l2_leaf_reg: Float32,
    est_sm: Int,
    leaf_estimation_method: Int,
    num_classes: Int,
    iters: Int,
    learning_rate: Float32,
    mut leaf_values: List[Float32],
    mut not_pd_total: Int,
    mut trace: IdentityTrace,
    mut stage_times: StageTimes,
    leaf_tag: String,
    # DEVIATION 1890: the fit-owned estimation workspace (pool of one)
    mut est_ws: List[TEstimationWorkspace],
    # the QueryRMSE grouping and scratch (handle views onto the fit's own
    # buffers); None for every pointwise and multiclass loss
    var query: Optional[QuerywiseTargetBuffers] = None,
    # the PairLogit pairs and scratch (handle views); None otherwise
    var pairs: Optional[PairwiseTargetBuffers] = None,
    # the YetiRank task table and scratch (handle views); None otherwise
    var yeti: Optional[YetiRankTargetBuffers] = None,
    # the seed of this task's YetiRank evaluation stream (one draw of the
    # fit's YetiRank stream per tree); read only with `yeti`
    yeti_seed: UInt64 = UInt64(0),
    # lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): when a one-step
    # device path runs, skip its tail drain and leave the task pending in
    # `est_ws[0].pending` (`leaf_values` comes back EMPTY; the caller gets
    # them from `finish_deferred_estimation` after its next drain). Every
    # other path ignores it and drains as before.
    defer_tail: Bool = False,
    var rank_derivatives: Optional[DeviceBuffer[DType.float32]] = None,
    # lane gbdt-constraints-4: the fit's split constraints for this task (the
    # leaves' value bounds, the step limit, the L1 threshold); None for
    # every fit without them. A task that carries them takes the
    # single-dimensional device walk under them (`constrained_walk_estimate`)
    # and no other arm: not the FAST Apple task, which has no constrained
    # form, and never the multi-output or Exact arms (admission refused
    # those fits; reaching them raises).
    var cons: Optional[LeafValueConstraints] = None,
    # (lane w1089d) the tree's linear order and the walk's scratch, read by
    # the `iso_walk` instantiation alone (`isotonic_walk.mojo`); None for
    # every other task
    var iso: Optional[IsotonicLeafOrder] = None,
    # (lane w1089f) whether the tree's search call ran on these very `yeti`
    # buffers at this cursor, which the FAST Apple estimate reads back
    # (`YETI_EST_REUSE_SEARCH`); False for the Ordered fit, whose tasks hold
    # buffers no search call wrote. Read by that build alone.
    yeti_searched: Bool = True,
    # TOMBSTONE: MOJOLEARN_SYM_DERIV_FUSED (DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1 (the
    # `tail_drain` argument); code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_SYM_DERIV_FUSED.patch.
    # TOMBSTONE: MOJOLEARN_EST_SHRINK_FUSED (DROPPED-inconclusive) deleted 2026-10-09 on lane/owed-deletions-D1 (the
    # `derivs_hook` argument); code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_EST_SHRINK_FUSED.patch.
) raises:
    """One estimation task: their `TDocParallelLeavesEstimator::Estimate`
    plus the `AppendModels` that follows it, for ONE (dataset, cursor).
    `row_index`, `leaf_offsets` and `sizes` are the partition -- rows
    grouped by leaf. Which partition depends on which permutation this task
    is for: the one the tree was grown on inherits the searcher's, and
    every other one gets `partition_from_bins`. Nothing else in here
    differs between permutations, which is why this is one function called
    `permutation_count` times rather than two paths.

    `leaf_values` is OVERWRITTEN with the estimate, and the caller keeps
    only the estimation permutation's -- that is the ensemble their `Run()`
    exports (`doc_parallel_boosting.h:526-528`).
    """
    var not_pd_blocks = 0
    # lane fix-g1-gbdt: a deferred task must be settled first (its staging
    # and oracle scratch are what this task is about to reuse)
    if len(est_ws) > 0 and len(est_ws[0].pending) > 0:
        raise Error(
            "_estimate_and_apply: the previous task's deferred tail was never"
            " settled (finish_deferred_estimation); the call order broke"
        )
    # their `weak->NeedEstimation()` arm (`doc_parallel_boosting.h:
    # 371-385`): the searcher's leaf values are DISCARDED, the
    # estimator recomputes them at the cursor, and only then does
    # the rescaled model touch the cursor. `row_index` left the
    # searcher bin-sorted, so target/weights/cursor gather straight
    # into the oracle's order (their factory sorts; we inherit).
    #
    # DEVIATION 1890: the buffers come from the fit's pool of one, not
    # from per-tree `enqueue_create_buffer` (see `TEstimationWorkspace`'s
    # block). Reuse is safe because every consumer of the previous task's
    # contents drained at that task's tail (DEVIATION 1891), and the
    # gathers below overwrite every cell this task reads.
    stage_times.begin(ctx)
    # MultiRMSE's target is `approx_dim` dim-major planes (their
    # `targets + idx + dim * targetAlignSize`, `multilogit.cu:514`); every
    # other loss carries one target per row
    var target_planes = 1
    if objective == OBJECTIVE_MULTIRMSE:
        target_planes = approx_dim
    if (
        len(est_ws) == 0
        or est_ws[0].n_rows_key != n_rows
        or est_ws[0].approx_dim_key != approx_dim
        or est_ws[0].target_planes_key != target_planes
        or est_ws[0].n_leaves_cap < n_leaves
    ):
        est_ws.clear()
        est_ws.append(
            TEstimationWorkspace(
                ctx, n_rows, approx_dim, n_leaves, target_planes
            )
        )
    # lane/apple-fast-sym-est: the FAST + Apple task (`apple_fast_est.mojo`)
    # for a single-dim pointwise Newton / Gradient walk; every other build
    # and every other task takes the path below unchanged
    # ((lane w1089d) a task of the `iso_walk` instantiation takes the walk
    # below, which projects; the FAST Apple task has no such pass)
    comptime if EST_APPLE_ANY and not iso_walk:
        if apple_est_handles(
            objective, leaf_estimation_method, approx_dim, iters,
            query.__bool__() or pairs.__bool__() or yeti.__bool__() or rank_derivatives.__bool__()
            or cons.__bool__(),
        ):
            var a_sm = est_sm
            if a_sm < 0:
                a_sm = device_multiprocessor_count(ctx)
            apple_est_ensure(ctx, est_ws[0].apple_est, n_rows, n_leaves, a_sm)
            var a_s = est_ws[0].apple_est[0].handles()
            var a_gt = est_ws[0].g_target.copy()
            var a_gw = est_ws[0].g_weights.copy()
            var a_gc = est_ws[0].g_cursor.copy()
            var a_po = est_ws[0].d_p_off.copy()
            var a_ps = est_ws[0].d_p_sz.copy()
            var a_hpo = est_ws[0].h_po.copy()
            var a_hps = est_ws[0].h_ps.copy()
            stage_times.end(ctx, "est.stage_in")
            apple_fast_estimate_and_apply(
                ctx, n_rows, n_leaves, sizes, leaf_offsets,
                row_index, targets, weights, has_weights, cursor,
                objective, alpha, logloss_border, l2_leaf_reg, a_sm,
                leaf_estimation_method, iters, learning_rate,
                leaf_values, trace, stage_times, leaf_tag,
                a_gt, a_gw, a_gc, a_po, a_ps, a_hpo, a_hps, a_s,
            )
            return
    # DEVIATION 3041: the oracle's device buffers from the fit's pool (keyed
    # exactly; see `OracleScratchPool`), taken as handle views BEFORE the
    # workspace refs below are borrowed
    var oracle_ws = Optional[OracleDeviceScratch]()
    comptime if ORACLE_SCRATCH_POOLED:
        var pair_blocks = 0
        if pairs.__bool__():
            pair_blocks = pairs.value().blocks()
        oracle_ws = est_ws[0].oracle_scratch.take(
            ctx, n_rows, n_leaves, objective, num_classes, est_sm, pair_blocks,
        )
    ref g_target = est_ws[0].g_target
    ref g_weights = est_ws[0].g_weights
    ref g_cursor = est_ws[0].g_cursor
    ref d_p_off = est_ws[0].d_p_off
    ref d_p_sz = est_ws[0].d_p_sz
    ref h_po = est_ws[0].h_po
    ref h_ps = est_ws[0].h_ps
    ref d_est = est_ws[0].d_est
    ref h_est = est_ws[0].h_est
    if target_planes > 1:
        # MultiRMSE: EVERY target plane into bin order, as the cursor below
        launch_gather_planes_with_mask_f32(
            ctx, g_target, targets, row_index, n_rows,
            UInt32(0xFFFFFFFF), target_planes, n_rows,
        )
    else:
        launch_gather_with_mask_f32(
            ctx, g_target, targets, row_index, n_rows,
            UInt32(0xFFFFFFFF),
        )
    if has_weights:
        launch_gather_with_mask_f32(
            ctx, g_weights, weights, row_index, n_rows,
            UInt32(0xFFFFFFFF),
        )
    # EVERY PLANE. The oracle owns a COPY of the cursor that it
    # shifts (`AddBinModelValues` inside `MoveTo`), so this cannot
    # be a gather-on-read view; for MultiClass that copy is
    # `numClasses - 1` planes wide.
    launch_gather_planes_with_mask_f32(
        ctx, g_cursor, cursor, row_index, n_rows,
        UInt32(0xFFFFFFFF), approx_dim, n_rows,
    )
    # ================= DEVIATION 1891 =================
    # A `ctx.synchronize()` stood here and it settled NOTHING a later op
    # needs: every enqueue above it (the pool's creates on a rebuild, the
    # three gathers) is stream-ordered before every device op below, and
    # writing a host buffer straight after `enqueue_create_host_buffer`
    # is this repo's settled practice (`TTreeWorkspace.__init__`'s
    # constant fills, `make_bin_optimized_oracle`'s `h_leaves`). The host
    # writes below reuse `h_po`/`h_ps` across tasks, and THAT hazard is
    # held to the tail drain: the previous task's `enqueue_copy` of these
    # buffers became a RUN at its own tail `ctx.synchronize()`, which
    # returned before this call began. Removed 2026-08-26; one full
    # device drain per estimation task, and Logloss at 10 walker
    # iterations ran ~34 full-n_rows passes between drains 1 and 2, so
    # the drain was pure serialization. Bit-inert: a drain reorders
    # nothing on one stream.
    # ==================================================
    # THE DEVICE'S OWN OFFSETS: the final partitions sit in memory
    # in bit-reversed leaf order, so a prefix sum of the sizes is
    # the WRONG segmentation (see run_tree_layout's tail).
    for i in range(n_leaves):
        h_po.unsafe_ptr().unsafe_store(
            i, UInt32(leaf_offsets[i])
        )
        h_ps.unsafe_ptr().unsafe_store(i, UInt32(sizes[i]))
    ctx.enqueue_copy(dst_buf=d_p_off, src_ptr=h_po.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_p_sz, src_ptr=h_ps.unsafe_ptr())
    # THE BUFFERS MUST OUTLIVE THE COPY -- and now they structurally do.
    # When `h_po`/`h_ps` were locals, their last use was the two
    # `enqueue_copy`s above, so Mojo could free them there -- and the very
    # next host allocation was `h_leaves` inside
    # `make_bin_optimized_oracle`, SAME POOL, SAME DTYPE, SAME LENGTH,
    # filled `[i] = i` immediately. That was DEVIATION 134's pointwise
    # half (measured: 8 of 12 splits reproduced, first divergence at tree
    # 8), [[mojo-buffer-freed-at-last-use]], same defect as DEVIATION
    # 125a, and it was held to a mid-function sync. DEVIATION 1890 closes
    # it at the OWNERSHIP level instead: the workspace owns the staging
    # across trees, so no copy in this function ever outlives its source.

    # The oracle receives HANDLE COPIES (`DeviceBuffer.copy()` copies the
    # handle, not the bytes -- see the `cursors` note in `fit_with_test`),
    # so the workspace keeps the memory alive across trees while the
    # oracle's handles die with it at this task's tail drain.
    if query.__bool__():
        # `InversePermutation(Indices, InverseIndices)`
        # (`permutation_der_calcer.h:176-183`): `row_index` is this tree's
        # bin order, position -> row, so the inverse maps each row to the
        # position the oracle's gathered cursor holds it at.
        launch_inverse_permutation(ctx, row_index, query.value().inverse, n_rows)
    if pairs.__bool__():
        # the same inverse bin order, for the pairwise der calcer
        launch_inverse_permutation(ctx, row_index, pairs.value().inverse, n_rows)
    if yeti.__bool__():
        # the same inverse bin order, for the YetiRank der calcer
        launch_inverse_permutation(ctx, row_index, yeti.value().query.inverse, n_rows)
    stage_times.end(ctx, "est.stage_in")
    stage_times.begin(ctx)
    # TOMBSTONE: MOJOLEARN_SYM_BUF_ARENA (NEUTRAL: rab7-symbufarena 1000-taxi -0.2%; F12 M3 B/A 0.93..1.01 mixed) pooled oracle host staging
    # deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at 0f457a0c03.
    # Restore: git apply experiments/removed/MOJOLEARN_SYM_BUF_ARENA.patch
    var oracle = make_bin_optimized_oracle(
        ctx, n_rows, n_leaves, sizes,
        g_target.copy(), g_weights.copy(), g_cursor.copy(),
        d_p_off.copy(), d_p_sz.copy(),
        has_weights,
        objective,
        alpha,
        estimator_alpha,
        logloss_border,
        Float64(l2_leaf_reg),
        est_sm,
        leaf_estimation_method,
        num_classes,
        query^,
        pairs^,
        yeti^,
        yeti_seed,
        oracle_ws^,
    )
    comptime if YETI_EST_REUSE_SEARCH:
        if not yeti_searched:
            oracle.yeti_at_search_point = False
    if rank_derivatives.__bool__():
        # One Newton update uses the original derivative at this tree's
        # starting point. Gather once before the walk; the regularizer
        # still sees the actual sample weights in the separate weight plane.
        launch_gather_planes_with_mask_f32(
            ctx, oracle.d_eval_stats, rank_derivatives.value(), row_index, n_rows,
            UInt32(0xFFFFFFFF), 2, n_rows,
        )
        launch_yeti_rank_zero_value(ctx, oracle.d_fv, (n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE)
    stage_times.end(ctx, "est.make_oracle")
    # `TDocParallelLeavesEstimator::Estimate`
    # (`doc_parallel_leaves_estimator.cpp:9-16`): Exact REPLACES
    # the walker, it does not configure it.
    #
    #     if (LeavesEstimationMethod == Exact) {
    #         point = derCalcer->EstimateExact();
    #     } else {
    #         TNewtonLikeWalker walker(*derCalcer, iterations,
    #                                  backtrackingType);
    #         point = walker.Estimate(startPoint);
    #     }
    # DEVIATION 74's counter: how many leaves took their silent
    # gradient fallback because Cholesky found the Hessian not
    # positive definite. Accumulated across the whole fit and
    # reported once, because the number that matters is whether
    # it is ever nonzero.
    # lane cpu4-gbdt: THE WALK ON THE DEVICE. Every single-dimensional walk
    # (pointwise losses, QueryRMSE, PairLogit, YetiRank; Newton or Gradient;
    # any iteration count; weighted or not) runs `device_walker.mojo`: the
    # walker's state and statements in kernels, one accept word read per
    # line-search evaluation, MakeZeroAverage on the device, and the leaves
    # handed to the cursor add without a host round trip. It replaces both
    # the host walker on this route and lane fam2-gbdt F5's one-step arm
    # (the removed `IDN_EST_ONE_STEP_DEVICE`, whose weighted fit filled its keep mask on
    # the host): the one-step walk is the same statements as
    # `newton_one_step_kernel`, so the same bits.
    if not leaf_is_solved(leaf_estimation_method) and approx_dim == 1 and device_walk_supported(
        oracle, BACKTRACKING_ANY_IMPROVEMENT, n_leaves, est_ws[0].walk.cap
    ):
        oracle.times.enabled = stage_times.enabled
        var walk = est_ws[0].walk.handles()
        comptime if iso_walk:
            # (lane w1089d) the same walk, each moved point projected onto
            # the monotone constraint along the tree's linear order; the
            # launches are `device_walker`'s own with two passes more
            if not iso.__bool__() or cons.__bool__():
                raise Error(
                    "_estimate_and_apply: a task of a fit with monotone"
                    " constraints on symmetric trees takes the tree's linear"
                    " order and no other constraint (an internal bookkeeping"
                    " fault; please report it)"
                )
            var held_order = iso.take()
            isotonic_walk_estimate(ctx, oracle, walk, iters, held_order)
        else:
            # (first compile check, 2026-12-30) the run-time test sits inside
            # the compile-time else: an `elif` of a `comptime if` is itself
            # compile-time and may not read `cons`
            if cons.__bool__():
                # the same walk under the task's constraints: one test per
                # estimation task; the launches are `device_walker`'s own
                var held = cons.take()
                constrained_walk_estimate(ctx, oracle, walk, iters, held)
            else:
                device_walk_estimate(ctx, oracle, walk, iters)
        stage_times.begin(ctx)
        var est_buf = walk.result()
        if objective == OBJECTIVE_PAIR_LOGIT or objective == OBJECTIVE_YETI_RANK:
            # `LeavesEstimationConfig.MakeZeroAverage`
            # (`doc_parallel_leaves_estimator.cpp:25-37`, `NeedZeroAverage`)
            enqueue_zero_average(ctx, walk, est_buf, n_leaves)
        enqueue_copy_values(ctx, est_buf, n_leaves, d_est)
        var walk_gx = 2 * oracle.sm_count
        if walk_gx < 1:
            walk_gx = 1
        ctx.enqueue_function[add_model_value_kernel](
            oracle.d_p_off.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            row_index.unsafe_ptr(),
            d_est.unsafe_ptr(),
            learning_rate,
            cursor.unsafe_ptr(),
            Int32(1), Int32(n_rows),
            grid_dim=(walk_gx, n_leaves, 1),
            block_dim=(256, 1, 1),
        )
        # the fitted leaves for the host model (item 3 of lane cpu4-gbdt,
        # the device-resident model, is not done: the boosting loop still
        # keeps its ensemble on the host)
        ctx.enqueue_copy(dst_ptr=h_est.unsafe_ptr(), src_buf=d_est)
        comptime if IDN_GBDT_SYM_EST_DEFER_DRAIN:
            if defer_tail:
                # lane fix-g1-gbdt: no drain here; the next tree's search
                # drain settles this task (`finish_deferred_estimation`)
                stage_times.end(ctx, "est.tail_apply")
                leaf_values.clear()
                var walk_mask = ctx.enqueue_create_host_buffer[DType.float32](1)
                est_ws[0].pending.append(
                    PendingEstimationTail(
                        oracle^, walk_mask^, n_leaves, n_leaves, False, leaf_tag
                    )
                )
                return
        # the task's one settle point (DEVIATION 1891's holds)
        ctx.synchronize()
        # one bulk copy of the read-back leaf values (no element loop)
        leaf_values.clear()
        if n_leaves > 0:
            leaf_values.resize(unsafe_uninit_length=n_leaves)
            unsafe_memcpy(
                dest=leaf_values.unsafe_ptr(),
                src=h_est.unsafe_ptr(),
                count=n_leaves,
            )
        merge_stage_times(stage_times, oracle.times)
        trace.record_list_f32(leaf_tag, leaf_values)
        stage_times.end(ctx, "est.tail_apply")
        _ = walk^
        _ = oracle^  # past the drain (step-33 race class, device side)
        return
    comptime if iso_walk:
        raise Error(
            "_estimate_and_apply: no projected walk for objective "
            + String(objective) + " over " + String(n_leaves)
            + " leaves (admission should have refused this fit)"
        )
    if cons.__bool__():
        raise Error(
            "_estimate_and_apply: no constrained walk for objective "
            + String(objective) + " over " + String(n_leaves)
            + " leaves (admission should have refused this fit)"
        )
    # lane fix-g1-gbdt (`IDN_GBDT_MC_ONE_STEP_DEVICE`): the one-step
    # MultiClass Newton estimation (blocked Hessian) finishes on the device:
    # the evaluation and every Hessian row are enqueued and stashed, one
    # kernel solves each leaf's system in soft-float64, the cursor add reads
    # its output and the task drains ONCE (the host walker drained after the
    # gradient, after the Hessian rows and at the tail). Same bits as the
    # host walker; the host column is untouched.
    var mc_one_step_device = False
    comptime if IDN_GBDT_MC_ONE_STEP_DEVICE:
        var mc_k = oracle.single_bin_dim
        mc_one_step_device = (
            iters == 1
            and leaf_estimation_method == LEAF_ESTIMATION_NEWTON
            and objective == OBJECTIVE_MULTICLASS
            and oracle.objective == OBJECTIVE_MULTICLASS
            and mc_k >= 2
            and mc_k <= MC_ONE_STEP_MAX_CLASSES
            and oracle.cursor_dim == approx_dim
            and mc_k == approx_dim + 1
            and oracle.hessian_block_size() == mc_k
            # THE STASH STRIDE INVARIANT (lane bugfix-f, 2026-12-02), checked
            # here once per tree and nowhere else: every writer of the
            # one-step Hessian stash (`enqueue_multiclass_one_step_inputs`'s
            # row loop and `mc_hessian_tri_fast.mc_tri_to_rows_kernel`) puts
            # row `r` at `oracle.bin_count * r (r + 1) / 2`, and
            # `multiclass_one_step_kernel` reads it at `n_leaves * r (r + 1)
            # / 2` (and sizes its grid, `leaf_sizes` and `d_est` by
            # `n_leaves`). The two are one stride only because this gate
            # refuses a task where they differ; such a task keeps the host
            # walker, the same arithmetic, so no column's bits depend on it.
            and oracle.bin_count == n_leaves
            # a weighted fit needs the constructor's per-leaf weight sums
            # already on the host (not the deferred-weights oracle)
            and not oracle.h_weight_stats.__bool__()
            and len(oracle.weights_cpu) == n_leaves
            and est_ws[0].mc_grad_len >= n_leaves * approx_dim
            and est_ws[0].mc_hess_len >= n_leaves * ((mc_k * (mc_k + 1)) // 2)
        )
    if mc_one_step_device:
        oracle.times.enabled = stage_times.enabled
        if has_weights:
            # weighted fit: `Regularize`'s per-leaf decision (1.0 keep, 0.0
            # zero) at each leaf's first slot of `d_est`, formed on the
            # device from the constructor's weight fold, still in
            # `d_part_stats` (lane cpu4-gbdt; the host filled it from
            # `weights_cpu`)
            ctx.enqueue_function[weight_keep_mask_strided_kernel](
                oracle.d_part_stats.unsafe_ptr(),
                bitcast[DType.uint64](oracle.min_leaf_weight),
                Int32(n_leaves),
                Int32(approx_dim),
                d_est.unsafe_ptr(),
                grid_dim=((n_leaves + 255) // 256, 1, 1),
                block_dim=(256, 1, 1),
            )
        # the walker's own first call, `MoveTo(start)` at the zero point in
        # the walker's gauge (`SingleBinDim()` components per leaf)
        var mc_start = List[Float32](
            length=n_leaves * oracle.single_bin_dim, fill=Float32(0.0)
        )
        oracle.move_to(mc_start)
        # handle copies (the workspace keeps the memory for the fit)
        var mc_grad = est_ws[0].mc_grad.copy()
        var mc_hess = est_ws[0].mc_hess.copy()
        var mc_not_pd = est_ws[0].mc_not_pd.copy()
        oracle.enqueue_multiclass_one_step_inputs(mc_grad, mc_hess)
        stage_times.begin(ctx)
        # the deferred tail's keep-alive slot (the mask is formed on the
        # device above)
        var h_mc_mask = ctx.enqueue_create_host_buffer[DType.float32](1)
        ctx.enqueue_function[multiclass_one_step_kernel](
            mc_grad.unsafe_ptr(),
            mc_hess.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            bitcast[DType.uint64](oracle.lambda_reg),
            bitcast[DType.uint64](oracle.min_leaf_weight),
            Int32(n_leaves),
            Int32(approx_dim),
            d_est.unsafe_ptr(),
            mc_not_pd.unsafe_ptr(),
            Int32(1) if has_weights else Int32(0),
            grid_dim=((n_leaves + 63) // 64, 1, 1),
            block_dim=(64, 1, 1),
        )
        var mc_gx = 2 * oracle.sm_count
        if mc_gx < 1:
            mc_gx = 1
        ctx.enqueue_function[add_model_value_kernel](
            oracle.d_p_off.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            row_index.unsafe_ptr(),
            d_est.unsafe_ptr(),
            learning_rate,
            cursor.unsafe_ptr(),
            Int32(approx_dim), Int32(n_rows),
            grid_dim=(mc_gx, n_leaves, approx_dim),
            block_dim=(256, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=h_est.unsafe_ptr(), src_buf=d_est)
        # DEVIATION 74's counter: the per-leaf fallback flags counted on the
        # device, one word home
        ctx.enqueue_function[count_nonzero_u32_kernel](
            mc_not_pd.unsafe_ptr(),
            Int32(n_leaves),
            est_ws[0].d_count.unsafe_ptr(),
            grid_dim=(1, 1, 1),
            block_dim=(WALK_FOLD_BLOCK, 1, 1),
        )
        ctx.enqueue_copy(
            dst_ptr=est_ws[0].h_count.unsafe_ptr(), src_buf=est_ws[0].d_count
        )
        comptime if IDN_GBDT_SYM_EST_DEFER_DRAIN:
            if defer_tail:
                # lane fix-g1-gbdt: no drain here; the next tree's search
                # drain settles this task (`finish_deferred_estimation`).
                # The stash handles are views of workspace memory.
                stage_times.end(ctx, "est.tail_apply")
                leaf_values.clear()
                _ = mc_grad^
                _ = mc_hess^
                _ = mc_not_pd^
                est_ws[0].pending.append(
                    PendingEstimationTail(
                        oracle^, h_mc_mask^, n_leaves * approx_dim, n_leaves,
                        True, leaf_tag,
                    )
                )
                return
        # the task's one settle point (DEVIATION 1891's holds, as the
        # ordinary tail below)
        ctx.synchronize()
        # DEVIATION 74's counter, counted on the device
        not_pd_blocks += Int(est_ws[0].h_count.unsafe_ptr().unsafe_load(0))
        not_pd_total += not_pd_blocks
        # one bulk copy of the read-back leaf values (no element loop)
        leaf_values.clear()
        if n_leaves * approx_dim > 0:
            leaf_values.resize(unsafe_uninit_length=n_leaves * approx_dim)
            unsafe_memcpy(
                dest=leaf_values.unsafe_ptr(),
                src=h_est.unsafe_ptr(),
                count=n_leaves * approx_dim,
            )
        merge_stage_times(stage_times, oracle.times)
        trace.record_list_f32(leaf_tag, leaf_values)
        stage_times.end(ctx, "est.tail_apply")
        _ = h_mc_mask^  # past the drain (step-33 race class)
        _ = mc_grad^
        _ = mc_hess^
        _ = mc_not_pd^
        _ = oracle^  # past the drain (step-33 race class, device side)
        return
    # lane gbdt-host-loops-12: THE MULTI-DIMENSIONAL WALK ON THE DEVICE.
    # Every multiclass-family walk the one-step kernel above does not take
    # (MultiClass above `MC_ONE_STEP_MAX_CLASSES` or at more than one
    # iteration, or under Gradient, or with deferred weights, or in FAST;
    # MultiClassOneVsAll; MultiRMSE) runs `device_walker.
    # device_multi_walk_estimate`: the walker's state and statements in
    # kernels, one accept word per line-search evaluation, the leaves handed
    # to the cursor add without a host round trip. It replaces
    # `descent_helpers.newton_like_walker_estimate`, the host walk, on every
    # GPU route; the oracle's multi-dimensional host readbacks are deleted.
    if not leaf_is_solved(leaf_estimation_method) and (
        oracle.single_bin_dim > 1 or oracle.cursor_dim > 1
    ):
        if not device_multi_walk_supported(oracle, n_leaves, est_ws[0].mwalk):
            raise Error(
                "_estimate_and_apply: no device walk for objective "
                + String(objective) + " with " + String(oracle.single_bin_dim)
                + " leaf components over " + String(n_leaves) + " leaves"
            )
        oracle.times.enabled = stage_times.enabled
        var mwalk = est_ws[0].mwalk.handles()
        device_multi_walk_estimate(ctx, oracle, mwalk, iters)
        stage_times.begin(ctx)
        var mw_len = n_leaves * approx_dim
        enqueue_copy_values(ctx, mwalk.d_res, mw_len, d_est)
        var mw_gx = 2 * oracle.sm_count
        if mw_gx < 1:
            mw_gx = 1
        ctx.enqueue_function[add_model_value_kernel](
            oracle.d_p_off.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            row_index.unsafe_ptr(),
            d_est.unsafe_ptr(),
            learning_rate,
            cursor.unsafe_ptr(),
            Int32(approx_dim), Int32(n_rows),
            grid_dim=(mw_gx, n_leaves, approx_dim),
            block_dim=(256, 1, 1),
        )
        ctx.enqueue_copy(dst_ptr=h_est.unsafe_ptr(), src_buf=d_est)
        # the task's one settle point (DEVIATION 1891's holds)
        ctx.synchronize()
        # DEVIATION 74's counter, counted on the device
        not_pd_blocks += device_multi_walk_not_pd(mwalk)
        not_pd_total += not_pd_blocks
        # one bulk copy of the read-back leaf values (no element loop)
        leaf_values.clear()
        if mw_len > 0:
            leaf_values.resize(unsafe_uninit_length=mw_len)
            unsafe_memcpy(
                dest=leaf_values.unsafe_ptr(),
                src=h_est.unsafe_ptr(),
                count=mw_len,
            )
        merge_stage_times(stage_times, oracle.times)
        trace.record_list_f32(leaf_tag, leaf_values)
        stage_times.end(ctx, "est.tail_apply")
        _ = mwalk^
        _ = oracle^  # past the drain (step-33 race class, device side)
        return
    if not leaf_is_solved(leaf_estimation_method):
        # every single-dimensional walk is `device_walk_estimate`'s above and
        # every multi-dimensional one `device_multi_walk_estimate`'s: no GPU
        # fit walks on the host
        raise Error(
            "_estimate_and_apply: a walk reached no device walker (objective "
            + String(objective) + ", " + String(n_leaves) + " leaves)"
        )
    var estimated = oracle.estimate_exact()
    trace.record_list_f32(leaf_tag, estimated)
    not_pd_total += not_pd_blocks
    # `LeavesEstimationConfig.MakeZeroAverage`
    # (`doc_parallel_leaves_estimator.cpp:25-37`), on for PairLogit through
    # `NeedZeroAverage` (`train_template.h:29-40`; the other three losses it
    # names are not implemented). After the walker and before
    # `UpdateLeaves`, every leaf moves by minus the unweighted mean of the
    # estimate over all `BinCount()` leaves, empty ones included, summed in
    # double in leaf order; `float += double` rounds once, as
    # `Float32(Float64 + Float64)` does. A shift of every leaf moves every
    # row by the same amount, so no pairwise loss or ranking metric sees it;
    # the raw predictions do.
    #
    # lane cpu4-gbdt: PairLogit and YetiRank are single-dimensional and walk
    # on the device, which applies the shift there (`enqueue_zero_average`);
    # they never reach this host walk.
    if objective == OBJECTIVE_PAIR_LOGIT or objective == OBJECTIVE_YETI_RANK:
        raise Error(
            "_estimate_and_apply: a ranking target reached the host walker"
            " (the device walk restates MakeZeroAverage)"
        )
    leaf_values.clear()
    # driver-loop: over the leaf values (leaves x approx_dim)
    for i in range(len(estimated)):
        leaf_values.append(estimated[i])

    # `AppendModels` for this arm: the ESTIMATED leaves, rescaled,
    # onto the real cursor through the same kernel the RMSE arm
    # uses inside `run_tree_layout`.
    # `estimated` arrives in the CURSOR's gauge -- the walker
    # applied `MakeEstimationResult` on its way out
    # (`descent_helpers.cpp:153`, `:204`) -- so it is
    # `n_leaves * approx_dim` and is BIN-MAJOR, which is the layout
    # `add_model_value_kernel`'s z axis reads.
    var est_len = n_leaves * approx_dim
    if len(estimated) != est_len:
        raise Error(
            "the estimator returned " + String(len(estimated))
            + " leaf values for " + String(n_leaves) + " leaves x "
            + String(approx_dim) + " dims"
        )
    stage_times.begin(ctx)
    for i in range(est_len):
        h_est.unsafe_ptr().unsafe_store(i, estimated[i])
    ctx.enqueue_copy(dst_buf=d_est, src_ptr=h_est.unsafe_ptr())
    # MACHINE-SIZED x (the kernel strides): the widest-leaf grid priced
    # every leaf at the largest leaf's block count -- on a skewed depth-8
    # tree, tens of millions of empty threads per launch. Same repair as
    # DEVIATION 210b in `kernel_add_model_value.mojo`; the launch runs
    # once per tree, so the fix here is the grid, not the kernel.
    var amv_gx = 2 * oracle.sm_count
    if amv_gx < 1:
        amv_gx = 1
    ctx.enqueue_function[add_model_value_kernel](
        oracle.d_p_off.unsafe_ptr(),
        oracle.d_p_sz.unsafe_ptr(),
        row_index.unsafe_ptr(),
        d_est.unsafe_ptr(),
        learning_rate,
        cursor.unsafe_ptr(),
        Int32(approx_dim), Int32(n_rows),
        grid_dim=(amv_gx, n_leaves, approx_dim),
        block_dim=(256, 1, 1),
    )
    # THE ONE SETTLE POINT of the task (DEVIATION 1891). This drain is
    # KEPT, and it now carries every hold the removed drains carried:
    # (a) the workspace staging (`h_po`/`h_ps`/`h_est`) may be host-
    #     rewritten by the NEXT task only because their copies became
    #     runs here;
    # (b) the oracle dies PAST it, pinned by the explicit discard below.
    #     Its last implicit use is the launch above, and dying there
    #     would free its exclusive buffers (`d_bins`, `d_shift`, the
    #     Exact path's trailing `move_to` operands) under queued work --
    #     the step-33 race class, device side.
    ctx.synchronize()
    stage_times.end(ctx, "est.tail_apply")
    _ = oracle^  # past the drain (step-33 race class, device side)


struct PendingEstimation[P: WalkPasses & Movable & Deinitable](Movable):
    """One estimation task of `_estimate_and_apply` as a RESUMABLE WALK.

    `P` is the walk's two launches (`device_walker.WalkPasses`): `PlainWalk`
    for every fit without split constraints, `LeafValueConstraints` for a
    constrained one (lane devices-gaps-b, 2026-11-29: a constrained fit with
    CTR permutations walks its permutations in lock step like any other,
    one drain per round for all of them, instead of one task at a time with
    its own drains). Static dispatch: the plain walk's code is the launches
    it made before, with no test per evaluation.

    lane cpu4-gbdt: the walk runs ON THE DEVICE (`device_walker.mojo`): the
    walker's points, direction and value live in the fit's `WalkBuffers`
    (handles here), and this struct keeps only the walker's loop counters
    between two of its evaluations. Every line-search evaluation is enqueued
    by `_estimate_prepare` or `estimate_advance` with its one-word accept
    flag, and read by the next `estimate_advance` after the caller's drain;
    so several tasks walk in lock step, one drain per round for all of them.
    When the walk finishes its estimate is copied into the task workspace's
    `d_est` (`device_done`), which `_estimate_complete` (or the Ordered
    fit's device arm) applies on the device.
    """

    var oracle: BinOptimizedOracle
    var n_rows: Int
    var n_leaves: Int
    var iterations: Int
    #: 1: a line-search evaluation is in flight; 2: the walk is finished;
    #: 3: the walk's first `iterations` evaluations are in flight at the
    #: device's step (GBDT_WALK_DEV_STEP), the control word coming home
    var phase: Int
    var iteration: Int
    var updated: Bool
    var step: Float64
    #: handles onto the task workspace's walk state and `d_est`
    var walk: WalkBuffers
    var d_est: DeviceBuffer[DType.float32]
    #: the leaves are in `d_est` (always, once `phase == 2`)
    var device_done: Bool
    #: the walk's two launches (`PlainWalk`, or the task's constraints)
    var passes: Self.P

    def __init__(
        out self,
        var oracle: BinOptimizedOracle,
        n_rows: Int,
        n_leaves: Int,
        iterations: Int,
        var walk: WalkBuffers,
        var d_est: DeviceBuffer[DType.float32],
        var passes: Self.P,
    ):
        self.oracle = oracle^
        self.n_rows = n_rows
        self.n_leaves = n_leaves
        self.iterations = iterations
        self.phase = 1
        self.iteration = 0
        self.updated = False
        self.step = 1.0
        self.walk = walk^
        self.d_est = d_est^
        self.device_done = False
        self.passes = passes^


def _walk_finish[P: WalkPasses & Movable & Deinitable](
    mut p: PendingEstimation[P],
) raises:
    """The walk's return, `MakeEstimationResult(cur_point)` (the identity
    here), copied into the task's `d_est` on the device."""
    var ctx = p.oracle.ctx
    var est = p.walk.result()
    var dst = p.d_est.copy()
    enqueue_copy_values(ctx, est, p.n_leaves, dst)
    p.phase = 2
    p.device_done = True


def _walk_line_search_or_finish[P: WalkPasses & Movable & Deinitable](
    mut p: PendingEstimation[P],
) raises -> Bool:
    """The walker's inner `while` test: enqueue the next line-search
    evaluation (True), or -- the inner loop ending with no accepted step,
    which breaks the outer loop -- finish the walk (False)."""
    if p.iteration < p.iterations or (
        (not p.updated) and p.iteration < 100
    ):
        var ctx = p.oracle.ctx
        var step = p.step
        device_walk_enqueue_line_search_passes(
            ctx, p.oracle, p.walk, step, p.passes
        )
        p.phase = 1
        return True
    _walk_finish(p)
    return False


def _walk_outer_or_finish[P: WalkPasses & Movable & Deinitable](
    mut p: PendingEstimation[P],
) raises -> Bool:
    """The walker's outer `while iteration < iterations` test and a round's
    start (`step = 1`), or finish the walk at the current point."""
    if p.iteration < p.iterations:
        p.step = 1.0
        return _walk_line_search_or_finish(p)
    _walk_finish(p)
    return False


def estimate_advance[P: WalkPasses & Movable & Deinitable](
    mut p: PendingEstimation[P],
) raises -> Bool:
    """Read the accept word of the line-search evaluation in flight (the
    caller has drained since it was enqueued) and run the walk's counters
    to its next evaluation: True when one is enqueued, False when the walk
    has finished (the leaves are in `d_est`). The statements, and their
    order, are `descent_helpers.newton_like_walker_estimate`'s with
    `BACKTRACKING_ANY_IMPROVEMENT`, `_estimate_and_apply`'s choice; the
    acceptance itself (and the new direction) ran on the device."""
    if p.phase == 3:
        # GBDT_WALK_DEV_STEP: the first `iterations` evaluations ran; the
        # host walker's counters are where they would be after them
        p.iteration = p.iterations
        if device_walk_ctl_updated(p.walk):
            p.updated = True
            _walk_finish(p)
            return False
        p.updated = False
        p.step = device_walk_ctl_step(p.walk)
        return _walk_line_search_or_finish(p)
    if p.phase != 1:
        return False
    if device_walk_flag(p.walk):
        p.iteration += 1
        p.updated = True
        return _walk_outer_or_finish(p)
    p.iteration += 1
    p.step /= 2
    return _walk_line_search_or_finish(p)


def estimate_can_batch(
    objective: Int, leaf_estimation_method: Int, iters: Int
) -> Bool:
    """Whether `_estimate_prepare`/`_estimate_complete` restate
    `_estimate_and_apply` for this task: a single-dimensional pointwise loss
    (no MultiClass family, no ranking target), the Newton or Gradient walker
    at any iteration count -- a walk whose only drains are its evaluations'
    readbacks (`estimate_advance`). Everything else keeps the one-call
    path."""
    if iters < 1:
        return False
    if not (
        leaf_estimation_method == LEAF_ESTIMATION_NEWTON
        or leaf_estimation_method == LEAF_ESTIMATION_GRADIENT
    ):
        return False
    if (
        objective == OBJECTIVE_MULTICLASS
        or objective == OBJECTIVE_MULTICLASS_OVA
        or objective == OBJECTIVE_MULTIRMSE
        or objective == OBJECTIVE_PAIR_LOGIT
        or objective == OBJECTIVE_YETI_RANK
        or objective == OBJECTIVE_QUERY_RMSE
    ):
        return False
    return True


def estimate_workspace(
    ctx: DeviceContext,
    mut est_ws: List[TEstimationWorkspace],
    mut arena: BufferArena,
    n_rows: Int,
    n_leaves: Int,
) raises:
    """The batched path's workspace for a task of `n_rows` and `n_leaves`
    (`_estimate_prepare`'s key check), built from `arena` on a miss, so a
    caller can stage the gathered target, weights and cursor into it
    before `_estimate_prepare(staged=True)`."""
    if (
        len(est_ws) == 0
        or est_ws[0].n_rows_key != n_rows
        or est_ws[0].approx_dim_key != 1
        or est_ws[0].n_leaves_cap < n_leaves
    ):
        est_ws.clear()
        est_ws.append(TEstimationWorkspace(ctx, arena, n_rows, n_leaves))


def _estimate_prepare[
    P: WalkPasses & Movable & Deinitable,
    # (lane w1165) a grouped loss's task: the prefix's grouping, pairs, task
    # table or gathered derivatives (the four arguments below), as
    # `_estimate_and_apply` takes them. The Ordered fit over query groups
    # alone takes this instantiation; the `False` one reads none of them.
    grouped: Bool = False,
](
    ctx: DeviceContext,
    n_rows: Int,
    n_leaves: Int,
    sizes: List[Int],
    leaf_offsets: List[Int],
    mut row_index: DeviceBuffer[DType.uint32],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    mut cursor: DeviceBuffer[DType.float32],
    objective: Int,
    alpha: Float32,
    estimator_alpha: Float32,
    logloss_border: Float32,
    l2_leaf_reg: Float32,
    est_sm: Int,
    leaf_estimation_method: Int,
    mut est_ws: List[TEstimationWorkspace],
    mut arena: BufferArena,
    mut stage_times: StageTimes,
    # the walk's two launches: `PlainWalk()` for every fit without split
    # constraints, the task's `LeafValueConstraints` for a constrained one
    # (lane devices-gaps-b); kept in the returned task for its evaluations
    var passes: P,
    staged: Bool = False,
    iterations: Int = 1,
    one_step_device: Bool = False,
    var natural_bins: Optional[DeviceBuffer[DType.uint32]] = None,
    var bk_partials: Optional[DeviceBuffer[DType.float32]] = None,
    leaves_cap: Int = 0,
    # (lane w1165) the `grouped` instantiation's: one of the four, and the
    # seed of the task's YetiRank stream. Each task in flight holds its own
    # `inverse` (an evaluation reads it after the caller's drain); the rest of
    # a grouping's scratch is written and read inside one evaluation's
    # launches, so tasks on one queue may share it.
    var query: Optional[QuerywiseTargetBuffers] = None,
    var pairs: Optional[PairwiseTargetBuffers] = None,
    var yeti: Optional[YetiRankTargetBuffers] = None,
    yeti_seed: UInt64 = UInt64(0),
    var rank_derivatives: Optional[DeviceBuffer[DType.float32]] = None,
) raises -> PendingEstimation[P]:
    """`_estimate_and_apply` for an `estimate_can_batch` task (approx_dim 1,
    no grouping; `grouped`: one with a grouping, whose `MakeZeroAverage` is
    the caller's, on the task's `d_est` once the walk has finished), up to its
    walker's evaluation readback, WITHOUT the drain
    that settles it: the same workspace and oracle-scratch pools, the same
    gathers and partition uploads, the same oracle (its weight fold
    deferred, `make_bin_optimized_oracle(defer_weights=True)`), the walker's
    first `MoveTo` and its evaluation, enqueued in the same order. Several
    tasks prepared back to back therefore run the same kernels on the same
    inputs as the same tasks run one at a time, behind one drain instead of
    three each.

    `est_ws` must be THIS task's workspace list and no other in-flight
    task's: the staging (`h_po`/`h_ps`/`h_est`) and the oracle scratch are
    rewritten by a task that reuses it, and nothing here drains.

    THE BUFFERS COME FROM `arena` (`gbdt/gpu_util/arena.mojo`): the
    workspace, and the oracle's device and host scratch (DEVIATION 3041's
    `OracleDeviceScratch` and its host twin), each kept in the task's
    workspace for the fit under its exact key. A batch holds every task's
    buffers at once, and on Metal every live allocation is bound to every
    launch; carved from a few parents they cost what one buffer does. The
    oracle reads the same cells either way: every cell it reads it writes
    first (DEVIATION 3041's contract, which the identity lanes hold)."""
    comptime if grouped:
        if iterations < 1 or not (
            leaf_estimation_method == LEAF_ESTIMATION_NEWTON
            or leaf_estimation_method == LEAF_ESTIMATION_GRADIENT
        ):
            raise Error(
                "_estimate_prepare: a grouped loss's task walks by Newton or"
                " Gradient steps (admission should have refused this fit)"
            )
    else:
        if not estimate_can_batch(objective, leaf_estimation_method, iterations):
            raise Error("_estimate_prepare: this task needs _estimate_and_apply")
    stage_times.begin(ctx)
    if staged:
        # the caller gathered straight into THIS workspace
        # (`estimate_workspace`); a rebuild here would drop it
        if len(est_ws) == 0 or est_ws[0].n_rows_key != n_rows:
            raise Error("_estimate_prepare(staged=True) needs the staged workspace")
    # ======== lane gbdt-categorical-oom: THE ARENA NEVER FREES ========
    # Everything below is carved from `arena`, which only grows (a new
    # parent is at least twice everything handed out so far) and is never
    # reset for the fit. Two misses used to re-carve n_rows-sized memory:
    #   (1) `estimate_workspace` rebuilt the workspace (g_target, g_weights,
    #       g_cursor: 12 B a row) every time a tree had more leaves than the
    #       capacity so far, dropping its scratch list with it;
    #   (2) every new leaf count carved a WHOLE oracle scratch, row half
    #       included (d_identity 4 + d_bins 4 + d_eval_stats 8 + d_multi_der
    #       4 = 20 B a row).
    # A non-symmetric (Depthwise/Lossguide) fit with CTR columns runs this
    # once per permutation per tree (default 4 permutations), and its trees
    # take many distinct leaf counts. PEAK BEFORE, per row:
    #   perms x (20 x K + 12 x G) bytes, K distinct leaf counts and G
    #   capacity growths per permutation, then up to 2x for the arena's
    #   doubling parent: at 4 permutations and K ~ 100 that is ~8 KB a row,
    #   tens of GB on a few million rows (the 48 GB L40S refused such a fit
    #   with CUDA_ERROR_OUT_OF_MEMORY at warm-up; a 256 GB MI325X fit it).
    # PEAK AFTER, per row: perms x (12 + 20) = 128 B at 4 permutations (x2
    # doubling slack), plus per (permutation, leaf count) one bin half of
    # O(leaves x SM chunks) floats, KiB to a few hundred KiB, independent
    # of the row count. The two repairs:
    #   (1) the caller passes `leaves_cap`, the policy's leaf bound, so the
    #       workspace is built once at that capacity. `n_leaves_cap` is a
    #       capacity (TEstimationWorkspace's DEVIATION 1890 note: every
    #       consumer walks exactly `n_leaves` entries, a wider buffer is
    #       bit-inert, which is also what a shrinking tree already used);
    #   (2) a new leaf count carves only the bin half and shares the row
    #       half of the first entry, as `OracleScratchPool` already does on
    #       the one-call path (DEVIATION 3041: every row cell is written
    #       before it is read inside the task).
    # No rule reads a data shape: the capacity is the max_leaves option and
    # the sharing is by key. Bits: unchanged on every column (same kernels,
    # same launches, same sizes for every whole-buffer copy endpoint, same
    # fold order); the host column has no arena and is untouched.
    # NOT COMPILED -- NOT TESTED -- NOT MEASURED.
    # ===================================================================
    var ws_leaves = n_leaves
    if leaves_cap > ws_leaves:
        ws_leaves = leaves_cap
    estimate_workspace(ctx, est_ws, arena, n_rows, ws_leaves)
    var dims = _oracle_dims(objective, 0)
    var fv_blocks = (n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    comptime if grouped:
        if pairs.__bool__():
            fv_blocks = pairs.value().blocks()
    var sm = est_sm
    if sm < 0:
        sm = device_multiprocessor_count(ctx)
    var ds = -1
    for i in range(len(est_ws[0].arena_scratch)):  # small-loop(arena_scratch: pooled scratch keys, a few shapes): cache lookup by shape only
        if est_ws[0].arena_scratch[i].matches(
            n_rows, n_leaves, dims[0], dims[1], fv_blocks, sm
        ):
            ds = i
    var fresh_scratch = ds < 0
    if ds < 0:
        # lane gbdt-categorical-oom (2): share the row half of the first
        # entry with the same row key; carve the whole scratch only when
        # there is none (see the peak note above)
        var share = -1
        for i in range(len(est_ws[0].arena_scratch)):  # small-loop(arena_scratch: pooled scratch keys, one per leaf count): row-key lookup, no data
            if share < 0 and est_ws[0].arena_scratch[i].row_matches(
                n_rows, dims[1], fv_blocks
            ):
                share = i
        if share >= 0:
            est_ws[0].arena_scratch.append(
                make_oracle_device_scratch_sharing_rows_in(
                    ctx, arena, est_ws[0].arena_scratch[share], n_leaves,
                    dims[0], sm,
                )
            )
        else:
            est_ws[0].arena_scratch.append(
                make_oracle_device_scratch_in(
                    ctx, arena, n_rows, n_leaves, dims[0], dims[1],
                    fv_blocks, sm,
                )
            )
        ds = len(est_ws[0].arena_scratch) - 1
    var hsi = -1
    for i in range(len(est_ws[0].arena_host)):  # small-loop(arena_host: pooled host scratch keys, a few shapes): cache lookup by shape only
        if est_ws[0].arena_host[i].matches(
            n_leaves, dims[0], dims[1], fv_blocks
        ):
            hsi = i
    if hsi < 0:
        est_ws[0].arena_host.append(
            OracleHostScratch(
                ctx, arena, n_leaves, dims[0], dims[1], fv_blocks
            )
        )
        hsi = len(est_ws[0].arena_host) - 1
    if fresh_scratch:
        # the scratch's `d_leaves` is `[0, n_leaves)` for the fit, written
        # ONCE here (the factory's own refill is skipped, `leaves_ready`);
        # the staging is the scratch's own, never rewritten, so the upload
        # reads the same values whenever it runs
        ref h_leaves = est_ws[0].arena_host[hsi].h_leaves
        for i in range(n_leaves):
            h_leaves.unsafe_ptr().unsafe_store(i, UInt32(i))
        ctx.enqueue_copy(
            dst_buf=est_ws[0].arena_scratch[ds].d_leaves,
            src_ptr=h_leaves.unsafe_ptr(),
        )
    var oracle_ws = Optional(est_ws[0].arena_scratch[ds].handles())
    var oracle_hs = Optional(est_ws[0].arena_host[hsi].handles())
    ref g_target = est_ws[0].g_target
    ref g_weights = est_ws[0].g_weights
    ref g_cursor = est_ws[0].g_cursor
    ref d_p_off = est_ws[0].d_p_off
    ref d_p_sz = est_ws[0].d_p_sz
    ref h_po = est_ws[0].h_po
    ref h_ps = est_ws[0].h_ps
    # TOMBSTONE: MOJOLEARN_TREES_CTR_SORTFREE_SUMS (DELETE-ARM, IDENTICAL sort-free CTR leaf sums, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 8cc12e71fe.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_CTR_SORTFREE_SUMS.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
    if not staged:
        launch_gather_with_mask_f32(
            ctx, g_target, targets, row_index, n_rows,
            UInt32(0xFFFFFFFF),
        )
        if has_weights:
            launch_gather_with_mask_f32(
                ctx, g_weights, weights, row_index, n_rows,
                UInt32(0xFFFFFFFF),
            )
        launch_gather_planes_with_mask_f32(
            ctx, g_cursor, cursor, row_index, n_rows,
            UInt32(0xFFFFFFFF), 1, n_rows,
        )
    for i in range(n_leaves):
        h_po.unsafe_ptr().unsafe_store(i, UInt32(leaf_offsets[i]))
        h_ps.unsafe_ptr().unsafe_store(i, UInt32(sizes[i]))
    ctx.enqueue_copy(dst_buf=d_p_off, src_ptr=h_po.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_p_sz, src_ptr=h_ps.unsafe_ptr())
    comptime if grouped:
        # each row's position in this tree's bin order, for the grouped der
        # calcers (`_estimate_and_apply`'s three launches)
        if query.__bool__():
            launch_inverse_permutation(ctx, row_index, query.value().inverse, n_rows)
        if pairs.__bool__():
            launch_inverse_permutation(ctx, row_index, pairs.value().inverse, n_rows)
        if yeti.__bool__():
            launch_inverse_permutation(ctx, row_index, yeti.value().query.inverse, n_rows)
    stage_times.end(ctx, "est.stage_in")
    stage_times.begin(ctx)
    var o_target = g_target.copy()
    var o_weights = g_weights.copy()
    var oracle = make_bin_optimized_oracle(
        ctx, n_rows, n_leaves, sizes,
        o_target^, o_weights^, g_cursor.copy(),
        d_p_off.copy(), d_p_sz.copy(),
        has_weights,
        objective,
        alpha,
        estimator_alpha,
        logloss_border,
        Float64(l2_leaf_reg),
        est_sm,
        leaf_estimation_method,
        0,
        query=query^,
        pairs=pairs^,
        yeti=yeti^,
        yeti_seed=yeti_seed,
        scratch=oracle_ws^,
        defer_weights=True,
        host_scratch=oracle_hs^,
        leaves_ready=True,
        weights_on_device=True,
        natural_bins=natural_bins^,
        bk_partials=bk_partials^,
    )
    comptime if grouped:
        comptime if YETI_EST_REUSE_SEARCH:
            # no search call ran on an Ordered task's YetiRank buffers
            if oracle.yeti.__bool__():
                oracle.yeti_at_search_point = False
        comptime if PAIRLOGIT_EST_REUSE:
            # (lane w1179) nor on an Ordered task's generated pairs: a fold's
            # derivatives run on its quality prefix's own buffers
            if oracle.pairs.__bool__():
                oracle.yeti_at_search_point = False
        if rank_derivatives.__bool__():
            # `_estimate_and_apply`'s one Newton step over given derivatives:
            # gathered once, before the walk; no value is folded
            launch_gather_planes_with_mask_f32(
                ctx, oracle.d_eval_stats, rank_derivatives.value(), row_index, n_rows,
                UInt32(0xFFFFFFFF), 2, n_rows,
            )
            launch_yeti_rank_zero_value(ctx, oracle.d_fv, fv_blocks)
    stage_times.end(ctx, "est.make_oracle")
    # `TNewtonLikeWalker::Estimate` (`descent_helpers.newton_like_walker_
    # estimate`) ON THE DEVICE (lane cpu4-gbdt, `device_walker.mojo`): the
    # start `MoveTo`, its evaluation and the first direction, ENQUEUED; a
    # one-iteration walk also takes its full step and is finished (the
    # leaves go to `d_est`, no readback, no walk drain, no upload). Any other
    # walk enqueues its first line-search evaluation and its accept word,
    # which `estimate_advance` reads after the caller's drain. The weighted
    # regularizer reads the constructor's weight fold, still in
    # `d_part_stats` here (stream order). `one_step_device` (lane ml-gbdt
    # T4's `newton_one_step_kernel` arm) is subsumed: the device walk's one
    # step is the same statements.
    oracle.times.enabled = stage_times.enabled
    if not device_walk_supported(
        oracle, BACKTRACKING_ANY_IMPROVEMENT, n_leaves, est_ws[0].walk.cap
    ):
        raise Error("_estimate_prepare: the device walk does not cover this task")
    var walk = est_ws[0].walk.handles()
    var d_est = est_ws[0].d_est.copy()
    var finished = device_walk_begin_passes(
        ctx, oracle, walk, iterations, passes
    )
    var pending = PendingEstimation[P](
        oracle^, n_rows, n_leaves, iterations, walk^, d_est^, passes^
    )
    if finished:
        _walk_finish(pending)
        return pending^
    # the walk's first `iterations` evaluations, enqueued at the device's
    # step (the device step is the only form since GBDT_WALK_DEV_STEP_OFF was
    # deleted); the caller's next drain settles all of them (`estimate_advance`, phase 3)
    device_walk_enqueue_speculative_passes(
        ctx, pending.oracle, pending.walk, iterations, True, pending.passes
    )
    pending.phase = 3
    return pending^


def _estimate_complete[P: WalkPasses & Movable & Deinitable](
    ctx: DeviceContext,
    mut pending: PendingEstimation[P],
    mut row_index: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    learning_rate: Float32,
    mut leaf_values: List[Float32],
    mut not_pd_total: Int,
    mut trace: IdentityTrace,
    mut stage_times: StageTimes,
    leaf_tag: String,
    mut est_ws: List[TEstimationWorkspace],
    append_to_cursor: Bool = True,
    var natural_bins: Optional[DeviceBuffer[DType.uint32]] = None,
) raises:
    """The rest of a `_estimate_prepare` task once its walk has finished
    (`estimate_advance` returned False): the walker's trace record, then
    `_estimate_and_apply`'s `AppendModels` onto `cursor` from the task's
    `d_est`, ENQUEUED, and the leaves' copy into the workspace's `h_est`.

    lane cpu4-gbdt: the leaves are on the device (`device_done`), so
    `leaf_values` comes back EMPTY; the caller reads the task's leaves from
    `est_ws[0].h_est` after its next drain (`walk_leaf_values`). The caller
    drains before it reuses `est_ws` or lets `pending` die (the oracle's
    buffers are read by the launch below)."""
    if pending.phase != 2 or not pending.device_done:
        raise Error("_estimate_complete before the walk finished")
    ref oracle = pending.oracle
    merge_stage_times(stage_times, oracle.times)
    var n_leaves = pending.n_leaves
    ref d_est = est_ws[0].d_est
    trace.record_device(ctx, leaf_tag, d_est, n_leaves)
    leaf_values.clear()
    # TOMBSTONE: MOJOLEARN_TREES_CTR_SORTFREE_SUMS (DELETE-ARM, IDENTICAL sort-free CTR leaf sums, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 8cc12e71fe.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_CTR_SORTFREE_SUMS.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
    if append_to_cursor:
        var amv_gx = 2 * oracle.sm_count
        if amv_gx < 1:
            amv_gx = 1
        ctx.enqueue_function[add_model_value_kernel](
            oracle.d_p_off.unsafe_ptr(),
            oracle.d_p_sz.unsafe_ptr(),
            row_index.unsafe_ptr(),
            d_est.unsafe_ptr(),
            learning_rate,
            cursor.unsafe_ptr(),
            Int32(1), Int32(pending.n_rows),
            grid_dim=(amv_gx, n_leaves, 1),
            block_dim=(256, 1, 1),
        )
    ctx.enqueue_copy(dst_ptr=est_ws[0].h_est.unsafe_ptr(), src_buf=d_est)


def walk_leaf_values(
    mut est_ws: List[TEstimationWorkspace], n_leaves: Int
) -> List[Float32]:
    """A finished device walk's leaves, from the `h_est` copy
    `_estimate_complete` enqueued, after the caller's drain: the host model's
    download (the boosting loop keeps its ensemble on the host; lane
    cpu4-gbdt's device-resident model item is not done)."""
    var out = List[Float32](unsafe_uninit_length=n_leaves)
    unsafe_memcpy(
        dest=out.unsafe_ptr(),
        src=est_ws[0].h_est.unsafe_ptr(),
        count=n_leaves,
    )
    return out^


def _perm_batch_walk_and_complete[P: WalkPasses & Movable & Deinitable](
    ctx: DeviceContext,
    mut pend: List[PendingEstimation[P]],
    mut parts: List[LeafPartition],
    mut cursors: List[DeviceBuffer[DType.float32]],
    learning_rate: Float32,
    mut not_pd_total: Int,
    mut trace: IdentityTrace,
    mut stage_times: StageTimes,
    tree_tag: String,
    mut perm_est_ws: List[List[TEstimationWorkspace]],
) raises:
    """The CTR permutation batch's walks after `_estimate_prepare`: advanced
    in lock step behind one drain per round, then completed in order
    (enqueued; the caller's closing drain settles them and keeps `pend` and
    `parts` alive past it). One body for the plain and the constrained walk
    (`P`), so a constrained fit pays the plain fit's drains, not one task's
    drains per permutation (lane devices-gaps-b)."""
    var perm_count = len(pend)
    var walking = True
    while walking:  # driver-loop: over the walk rounds, one drain for every permutation's evaluation
        ctx.synchronize()
        walking = False
        for p in range(perm_count):  # small-loop(perm_count: learn permutations, a handful): walker orchestration per permutation task
            if pend[p].phase != 2:
                if estimate_advance(pend[p]):
                    walking = True
    for p in range(perm_count):  # small-loop(perm_count: learn permutations, a handful): one completion launch set per permutation task
        var pv_b = List[Float32]()
        _estimate_complete(
            ctx, pend[p], parts[p].row_index, cursors[p],
            learning_rate, pv_b, not_pd_total, trace,
            stage_times,
            tree_tag + ".perm" + String(p) + ".leaves.estimated",
            perm_est_ws[p],
        )



def _launch_querywise_pointwise_target(
    ctx: DeviceContext,
    objective: Int,
    second_order: Bool,
    mut query: Optional[QuerywiseTargetBuffers],
    mut pairs: Optional[PairwiseTargetBuffers],
    mut yeti: Optional[YetiRankTargetBuffers],
    mut cursor: DeviceBuffer[DType.float32],
    yeti_seed: UInt64,
    mut stats: DeviceBuffer[DType.float32],
    mut value_partials: DeviceBuffer[DType.float32],
    mut magnitude_partials: DeviceBuffer[DType.float32],
    compute_magnitudes: Bool,
) raises:
    # FAIRNESS FIX (2026-10-13 audit): the doc-parallel searcher's
    # ComputeWeakTarget calls GradientAtZero for Cosine/L2 and NewtonAtZero
    # for Newton scores (CatBoost 1.2.10, oblivious_tree_doc_parallel_
    # structure_searcher.cpp:179-185). Querywise StochasticDer, used by the
    # OTHER searcher, reverses that flag. Do not dispatch through it here.
    # The two planes are [weight-or-Hessian, weighted gradient], in original
    # document order. Query/explicit-pair state stays fit-owned and is also
    # passed to the grouped leaf estimator after the structure is grown.
    if objective == OBJECTIVE_QUERY_RMSE and query.__bool__():
        # QueryRMSE's Hessian equals its row weight in either score mode.
        launch_query_rmse_with[False](
            ctx, query.value(), cursor, False, stats, value_partials, True,
            magnitude_partials, compute_magnitudes,
        )
    elif objective == OBJECTIVE_PAIR_LOGIT and pairs.__bool__():
        if second_order:
            launch_pair_logit_with[False, True](
                ctx, pairs.value(), cursor, False, stats, value_partials,
                True, magnitude_partials, compute_magnitudes,
            )
        else:
            launch_pair_logit_with[False, False](
                ctx, pairs.value(), cursor, False, stats, value_partials,
                True, magnitude_partials, compute_magnitudes,
            )
    elif objective == OBJECTIVE_YETI_RANK and yeti.__bool__():
        # YetiRank GradientAt delegates to NewtonAt. Its sampled pair
        # weights occupy plane zero for every score function; one seed is
        # consumed for this derivative call, not once per plane.
        launch_yeti_rank_with[False](
            ctx, yeti.value(), cursor, False, yeti_seed, stats,
            value_partials, True, magnitude_partials, compute_magnitudes,
        )
    else:
        raise Error("the pointwise querywise target is missing its grouped state")


# ===========================================================================
# lane t2-trees-on-executor (2026-11-09): THE BOOSTING ROUND ON THE EXECUTOR.
# plan EXECUTOR_T1_TREE_OPS (git history) section 3. The pointwise SymmetricTree
# round (`use_pointwise_searcher`, the doc-parallel searcher) is one
# `LoopStep` of `autograd/program_loop_device.mojo`'s `bounded_device_loop`
# over the tree ops of `gbdt/tree_ops.mojo`: gradients, seed snapshot,
# bootstrap, the device scale, TREE_OP_SEARCH, TREE_OP_TREE_RECORDS,
# TREE_OP_LEAF_BINS, TREE_OP_PARTITION, TREE_OP_LEAF_ESTIMATE, TREE_OP_APPLY
# (learn), then TREE_OP_TREE_RECORDS / TREE_OP_APPLY (held-out),
# TREE_OP_HELDOUT_LOSS and TREE_OP_OD_STEP as the criterion. Rounds are
# enqueued `check_every` at a time with one register read per chunk; the
# structure records, the leaf values, the learn and held-out loss histories
# and the detector's best iteration come home once, after the loop.
#
# What this removes from every round of such a fit (the host loop's pointwise
# arm, which still serves the fits this path refuses): the scale drain
# (`mags` read), the searcher's structure drain (`pw.drain`), the host
# packing and five uploads of the split records (`compute_bins_for_model`),
# the partition drain (`partition_from_bins`), the estimator's host pack +
# two uploads of the partition bounds, its walk drains, its tail drain and
# `h_est` copy, the held-out apply's host packing and six uploads
# (`_apply_last_tree_to_test`), the held-out loss drain (`_test_loss`) and the
# host `detector.add_error` / `is_need_stop`: about 5 + iterations drains and
# 11 uploads per round become one register read per chunk.
#
# Bits. One algorithm on every vendor and on the host column (this path runs
# on any DeviceContext): (1) the leaf sums run in the partition op's order
# (ascending row id per leaf) instead of the searcher's partition order, and
# (2) the learn cursor takes `cursor + round(leaf * rate)` (TREE_OP_APPLY,
# the held-out cursor's and predict's add) instead of `fma(leaf, rate,
# cursor)` (`add_model_value_kernel`'s IDENTICAL contraction). The fma note
# of EXECUTOR_T1_TREE_OPS.md section 4 is checked: the two are NOT the same
# float operation, so the change is taken on every column together. The
# pointwise-searcher symmetric GBDT identity lanes move.
# (fb11, 2026-11-17: `add_model_value_kernel` and its host oracles now take the same
# `cursor + round(leaf * rate)`, gbdt/methods/cursor_rescale.mojo, so the greedy rounds agree.)
#
# Refused here and kept on the host loop (owed, each needs its own op): the
# grouped losses (QueryRMSE, PairLogit, YetiRank), the multiclass family and
# MultiRMSE, the Exact and Simple methods (TREE_OP_LEAF_ESTIMATE has no op for
# them), more than one permutation (CTR estimation permutations), feature
# sampling (`feature_fraction < 1`: the projection drains), `random_strength
# != 0` (the score std dev is a host reduction), an identity trace (per-round
# host records), a multi-device plan (the shards take the scale as a launch
# value), Depthwise / Lossguide, and the FAST + Apple build (no leaf-op arm there: its own
# estimator `apple_fast_est` stays).
#
# Measured (A/B nvc-ab-20261124T070727Z-69dac2, NVIDIA L40S, wheel 4519097d380a):
# the host loop for these fits was no faster (gbdt-symmetric, -1000 full, 12
# cells, old / device 0.99..1.01), so its switch went; the host loop's pointwise
# arm stays for the refused fits. AMD not measured (NVIDIA-only campaign).
# TOMBSTONE: MOJOLEARN_GBDT_DEVICE_ROUNDS_OFF (old path no faster: NV L40S 12 cells, median 1.00, 0.99..1.01) deleted 2026-11-24 by lane/ab-outcome-1; code recoverable at d81b6ba708.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_DEVICE_ROUNDS_OFF.ab-outcome-1.patch
# ===========================================================================
comptime GBDT_DEVICE_ROUNDS_BUILD = not EST_APPLE_ANY

#: Rounds enqueued between two register reads. COST RULE, not a shape: a
#: round is the searcher's ~15-25 + 6 x depth launches plus ~25 more, i.e.
#: milliseconds, and a register read is one drain (~0.1-0.3 ms). Rounds
#: enqueued past the stop recompute round-local scratch for nothing, so a
#: chunk of C costs at most C - 1 wasted rounds once per stop against n / C
#: drains. With an active detector (a stop is expected) C = 16 keeps the waste
#: under 16 rounds and cuts the drains 16x; without one the loop only stops on
#: a failure or a host-tail round (rare: the walk accepted none of its first
#: `leaf_estimation_iterations` steps), so C = 128. Both under the 1024 bound
#: of the fused FAST eval (EXECUTOR_T1_TREE_OPS.md section 3).
# ===========================================================================
# lane t3-gbdt-greedy-on-device-loop (2026-11-09): THE GREEDY ARM. The
# default SymmetricTree searcher (`run_tree_layout_traced`, CatBoost's
# `TGreedySubsetsSearcher`) runs the same round step (`SymDeviceRounds` with
# `use_greedy`), through TREE_OP_GREEDY_SEARCH: the level loop was already
# blind (DEVIATION 94); its one drain per tree, the host gate walk, the
# rollback merge and the coverage check now run on the device
# (`kernel/greedy_gate_walk.mojo`). The round then estimates on the
# SEARCHER'S partition (as the host loop does): the Simple leaves
# (`need_estimation` False: Simple, and RMSE + Newton at one iteration,
# DEVIATION 64) are the searcher's `compute_leaf_values_kernel` over every
# slot, the walked leaves are TREE_OP_LEAF_ESTIMATE over the searcher's
# partition words; the learn cursor add is `add_model_value_kernel`'s body
# behind the gate (TREE_OP_SEARCHER_APPLY), the held-out apply, loss and
# detector are the pointwise arm's ops.
#
# Bits: the greedy symmetric GBDT lanes keep today's bits (the same
# kernels on the same partition in the same order: the walk's two
# bit-inert differences, section 4 of EXECUTOR_T1_TREE_OPS.md, and leaf
# slots past the kept depth that hold no rows). What a round no longer does
# per tree: the drain, the canary (DEVIATION 2002 leg 1 is a witness for
# that drain), the host gate walk, the offsets drain of the estimation arm,
# the estimator's host pack, its two uploads, its walk drains and tail
# drain, the held-out host packing and six uploads, the held-out loss drain
# and the host detector.
#
# Measured (A/B nvc-ab-20261124T070727Z-69dac2, NVIDIA L40S, wheel 4519097d380a):
# the host loop for the greedy fits was no faster (gbdt-symmetric, -1000 full,
# 12 cells, old / device 0.99..1.04), so its switch went: the greedy fits take
# the device rounds wherever `GBDT_DEVICE_ROUNDS_BUILD` does. AMD not measured.
# TOMBSTONE: MOJOLEARN_GBDT_GREEDY_DEVICE_ROUNDS_OFF (old path no faster: NV L40S 12 cells, median 1.00, 0.99..1.04) deleted 2026-11-24 by lane/ab-outcome-1; code recoverable at d81b6ba708.
# Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_GBDT_GREEDY_DEVICE_ROUNDS_OFF.ab-outcome-1.patch
# ===========================================================================

comptime GBDT_ROUNDS_CHUNK_STOPPING = 16
comptime GBDT_ROUNDS_CHUNK_FREE = 128


def _rounds_copy_i32_kernel(
    src: MutPointer[Int32, MutAnyOrigin],
    n_in: Int32,
    dst: MutPointer[Int32, MutAnyOrigin],
):
    """`dst[i] = src[i]`, one word per thread (the round's structure record
    into its slot of the fit's structure slab). Integer copy."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, src.unsafe_load(i))


def _rounds_copy_f32_kernel(
    src: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    dst: MutPointer[Float32, MutAnyOrigin],
):
    """`dst[i] = src[i]`, one word per thread (the host-tail round's scratch
    cursor). Bit copy."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, src.unsafe_load(i))


def _rounds_copy_u64_kernel(
    src: MutPointer[UInt64, MutAnyOrigin],
    n_in: Int32,
    dst: MutPointer[UInt64, MutAnyOrigin],
):
    """`dst[i] = src[i]`, one word per thread (TREE_OP_SEED_SNAPSHOT's
    snapshot back into the bootstrap seeds before a host-tail round).
    Integer copy."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i < Int(n_in):
        dst.unsafe_store(i, src.unsafe_load(i))


def _rounds_blocks(n: Int) -> Int:
    """Blocks of 256 threads covering `n` words, one word per thread."""
    var blocks = (n + 255) // 256
    return blocks if blocks > 0 else 1


def _tree_feat_table(
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    one_hot: List[Bool],
    n_rows: Int,
) raises -> DeviceBuffer[DType.uint32]:
    """The 4-words-per-feature table `(offset * n_rows, mask, shift,
    one_hot)` TREE_OP_TREE_RECORDS reads, for a compressed index of
    `n_rows` rows (built as the searcher pool's `d_feat_table` is; one for
    the learn index, one for the held-out index). Once per fit."""
    var nf = len(layout.features)
    var table = List[UInt32]()
    var have_oh = len(one_hot) == nf
    for f in range(nf):  # small-loop(nf: feature layout entries, once per fit): the apply records feature table, model structure
        table.append(UInt32(Int(layout.features[f].offset) * n_rows))
        table.append(UInt32(layout.features[f].mask))
        table.append(UInt32(layout.features[f].shift))
        table.append(UInt32(1) if (have_oh and one_hot[f]) else UInt32(0))
    if nf == 0:
        for _ in range(4):  # small-loop(4: one empty table row): a valid buffer for a featureless layout
            table.append(UInt32(0))
    var d = ctx.enqueue_create_buffer[DType.uint32](len(table))
    ctx.enqueue_copy(dst_buf=d, src_ptr=table.unsafe_ptr())
    ctx.synchronize()
    _ = table^  # past the drain
    return d^


def sym_device_rounds_eligible(
    use_pointwise_searcher: Bool,
    non_symmetric: Bool,
    perm_count: Int,
    sampled_features: Bool,
    random_strength: Float32,
    trace_enabled: Bool,
    objective: Int,
    leaf_estimation_method: Int,
    approx_dim: Int,
    multi_device: Bool,
    n_estimators: Int,
    need_estimation: Bool,
    tree_ctrs: Bool,
) -> Bool:
    """True when the fit's rounds run as one device loop
    (`fit_sym_rounds_on_device`); the refusals are listed in the blocks
    above. A build switch and the fit's options, not a shape: no row,
    feature or round count decides it. The pointwise searcher needs a loss
    TREE_OP_LEAF_ESTIMATE covers; the greedy searcher (lane t3) a
    single-dimensional pointwise loss whose leaves are the searcher's own
    (`need_estimation` False) or TREE_OP_LEAF_ESTIMATE's."""
    comptime if not GBDT_DEVICE_ROUNDS_BUILD:
        return False
    var common = (
        not non_symmetric
        and perm_count == 1
        and not sampled_features
        and random_strength == Float32(0.0)
        and not trace_enabled
        and not multi_device
        and n_estimators > 0
        # Feature combinations (a TreeCtrFit) search through the host
        # loop's level driver (`run_tree_ctr_tree`), which the device
        # rounds do not run: a FeatureFreq-only combination fit has one
        # permutation, took the device rounds and grew trees with no
        # persist record ("a tree without its persist record",
        # tree_ctr_fit_device_check on the L40S, 9e49098bca; lane sr-gbdt)
        and not tree_ctrs
    )
    if not common:
        return False
    if use_pointwise_searcher:
        return tree_op_leaf_estimate_supported(objective, leaf_estimation_method, approx_dim)
    return (
        approx_dim == 1
        and sym_objective_is_pointwise(objective)
        and (
            not need_estimation
            or tree_op_leaf_estimate_supported(objective, leaf_estimation_method, approx_dim)
        )
    )


@fieldwise_init
struct SymDeviceRounds(LoopStep, Movable):
    """One SymmetricTree boosting round as a step of the executor's bounded
    loop (the blocks above): the pointwise searcher's round, or with
    `use_greedy` the greedy searcher's (lane t3). The buffers are handle copies
    of the fit's (`DeviceBuffer.copy()` shares the memory) or buffers owned
    for the loop's span; every call below passes at most one `mut` field of
    `self`, the rest as local handles."""

    var n_rows: Int
    var max_depth: Int
    #: `1 << max_depth`: every round's partition, walk and leaf slot width
    var n_leaves: Int
    #: `tree_structure_words(max_depth)`
    var struct_words: Int
    var objective: Int
    var alpha: Float32
    var estimator_alpha: Float32
    var logloss_border: Float32
    var l2_leaf_reg: Float32
    var method: Int
    var num_classes: Int
    var iters: Int
    var learning_rate: Float32
    var has_weights: Bool
    var second_order: Bool
    var mse_blocks: Int
    var score_function: Int
    var sm: Int
    var boot_kind: Int
    var boot_param: Float32
    var bootstrap_on: Bool
    var stat_count: Int
    #: the build quantizes (`_needs_magnitudes`): the scale is a device word
    var needs_mags: Bool
    var has_test: Bool
    var targets: DeviceBuffer[DType.float32]
    var weights: DeviceBuffer[DType.float32]
    var cursor: DeviceBuffer[DType.float32]
    var stats: DeviceBuffer[DType.float32]
    var fv_part: DeviceBuffer[DType.float32]
    var mag_part: DeviceBuffer[DType.float32]
    var mags: DeviceBuffer[DType.float32]
    var boot_mag_part: DeviceBuffer[DType.float32]
    var boot_seeds: DeviceBuffer[DType.uint64]
    var seed_snapshot: DeviceBuffer[DType.uint64]
    var cindex: DeviceBuffer[DType.uint32]
    var layout: CompressedIndexLayout
    var one_hot: List[Bool]
    var device_plan: DevicePlan
    #: the per-tree seed the host loop drew from `noise_rand`, one per round
    var tree_seeds: List[UInt64]
    #: the weak target's two planes (`split_stat_planes`, into fixed buffers)
    var w_plane: DeviceBuffer[DType.float32]
    var t_plane: DeviceBuffer[DType.float32]
    #: `(score std dev 0, fixed-point scale)`, the searcher's `std_scale_word`
    var std_scale: DeviceBuffer[DType.float32]
    var pw_pool: List[PointwiseTreeWorkspace]
    var parts: DeviceLeafPartitioner
    var p_status: DeviceBuffer[DType.int32]
    var l_status: DeviceBuffer[DType.int32]
    var leaf_state: LeafEstimateOpState
    #: every round's unscaled leaves, `n_leaves` per round
    var leaf_slab: DeviceBuffer[DType.float32]
    #: the round's leaves times the rate (TREE_OP_APPLY's values)
    var leaf_scaled: DeviceBuffer[DType.float32]
    #: every round's structure record, `struct_words` per round
    var struct_slab: DeviceBuffer[DType.int32]
    var feat_learn: DeviceBuffer[DType.uint32]
    var feat_test: DeviceBuffer[DType.uint32]
    var records_learn: TreeRecords
    var records_test: TreeRecords
    var test: Optional[TestArm]
    #: held-out loss per round, binary64 bit patterns (TREE_OP_HELDOUT_LOSS)
    var losses_hist: DeviceBuffer[DType.uint64]
    #: learn `functionValue` per round, read before the round's tree
    var fv_hist: DeviceBuffer[DType.float32]
    var od: OdDeviceState
    #: the host-tail round's estimator pool and scratch cursor
    var est_ws: List[TEstimationWorkspace]
    var cursor_scratch: DeviceBuffer[DType.float32]
    var not_pd_total: Int
    # ---- lane t3-gbdt-greedy-on-device-loop: the greedy searcher's arm ----
    #: the round searches with `run_tree_layout_traced(enqueue_only=True)`
    #: and estimates on the searcher's partition (the block above)
    var use_greedy: Bool
    #: the leaves are the searcher's own Newton step (`need_estimation`
    #: False); otherwise TREE_OP_LEAF_ESTIMATE walks them
    var simple_leaves: Bool
    var use_subtraction: Bool
    var fold_counts: List[Int]
    #: the searcher's row order (`launch_make_sequence` each round)
    var row_index: DeviceBuffer[DType.uint32]
    #: the searcher's pool of one (built on round 1's call)
    var tree_ws: List[TTreeWorkspace]
    #: `greedy_bin_feature_table` of the searcher layout, once per fit
    var bf_table: DeviceBuffer[DType.uint32]
    #: the round's structure record (TREE_OP_GREEDY_SEARCH's output)
    var g_structure: DeviceBuffer[DType.int32]
    #: the searcher's final partition as `DeviceLeafPartitioner.d_part` words
    var g_words: DeviceBuffer[DType.int64]

    def _structure(self) raises -> DeviceBuffer[DType.int32]:
        """The round's structure record: the greedy op's, or the pointwise
        searcher pool's."""
        if self.use_greedy:
            return self.g_structure.copy()
        return self.pw_pool[0].d_structure.copy()

    def _part_rows(self) raises -> DeviceBuffer[DType.uint32]:
        """The rows of the round's partition, leaf by leaf: the greedy
        searcher's row order, or TREE_OP_PARTITION's."""
        if self.use_greedy:
            return self.row_index.copy()
        return self.parts.vals.copy()

    def _part_words(self) raises -> DeviceBuffer[DType.int64]:
        """The round's partition words (offsets, sizes, total, flag)."""
        if self.use_greedy:
            return self.g_words.copy()
        return self.parts.d_part.copy()

    def _search_greedy(mut self, ctx: DeviceContext, mut gate: DeviceBuffer[DType.int32], it: Int) raises:
        """Round `it`'s TREE_OP_GREEDY_SEARCH, as the host loop's greedy
        arm calls the searcher (the row index restarts each tree, their
        `MakeSequence`; the scale from `mags` on the device, DEVIATION 95),
        with the gates, rollback, coverage check and (Simple) leaves on the
        device; then its refusals joined to the loop and the record into the
        round's slab slot. Round-local scratch only, behind the gate's
        status words."""
        var n = self.n_rows
        var stats = self.stats.copy()
        var row_index = self.row_index.copy()
        var cursor = self.cursor.copy()
        var cindex = self.cindex.copy()
        launch_make_sequence(ctx, UInt32(0), row_index, n)
        var mags_opt = Optional[DeviceBuffer[DType.float32]]()
        if self.needs_mags:
            mags_opt = Optional(self.mags.copy())
        var no_trace = IdentityTrace.disabled()
        var no_times = StageTimes()
        no_times.enabled = False
        var splits = List[TBinarySplit]()
        var leaf_values = List[Float32]()
        var leaf_offsets = List[Int]()
        var plan = self.device_plan.copy()
        var folds = self.fold_counts.copy()
        var one_hot = self.one_hot.copy()
        var max_depth = self.max_depth
        var use_subtraction = self.use_subtraction
        var simple = self.simple_leaves
        var rate = self.learning_rate
        var l2 = self.l2_leaf_reg
        var score_function = self.score_function
        var tree_seed = self.tree_seeds[it - 1]
        var gate_h = gate.copy()
        var table = self.bf_table.copy()
        var structure = self.g_structure.copy()
        var words = self.g_words.copy()
        _ = run_tree_layout_traced(
            plan, ctx, n, folds, max_depth,
            cindex, stats, row_index, cursor,
            Float32(0.0), Float32(0.0),
            splits, leaf_values, leaf_offsets, self.tree_ws,
            no_trace, no_times, _tree_tag(it - 1),
            export_offsets=False,
            use_subtraction=use_subtraction,
            apply_to_cursor=simple,
            learning_rate=rate,
            l2_leaf_reg=l2,
            one_hot=one_hot^,
            score_function=score_function,
            approx_dim=1,
            mags_dev=mags_opt^,
            multiclass_optimization=False,
            random_strength=Float32(0.0),
            random_seed=tree_seed,
            enqueue_only=True,
            gate=Optional(gate_h^),
            bf_table=Optional(table^),
            structure_out=Optional(structure.copy()),
            words_out=Optional(words^),
        )
        step_fail_joins_loop(ctx, gate, structure, it)
        var sw = self.struct_words
        ctx.enqueue_function[_rounds_copy_i32_kernel](  # small-launch(struct_words: the round's structure record): model structure
            structure.unsafe_ptr(), Int32(sw),
            self.struct_slab.unsafe_ptr().unsafe_offset((it - 1) * sw),
            grid_dim=(_rounds_blocks(sw), 1, 1), block_dim=(256, 1, 1),
        )

    def _front(mut self, ctx: DeviceContext, mut gate: DeviceBuffer[DType.int32], it: Int) raises:
        """Round `it` up to and including TREE_OP_PARTITION: the gradient
        pass (the learn loss of the cursor as it stands into
        `fv_hist[it - 1]`), the seed snapshot and the bootstrap, the
        fixed-point scale on the device, the planes, the search, the learn
        records, the leaf bins and the partition, with the structure and
        partition refusals joined to the loop. The gradient pass, the planes
        and the search write round-local scratch only (ungated, contract of
        EXECUTOR_T1_TREE_OPS.md section 1); the snapshot, the bootstrap and
        every carried op are gated."""
        var n = self.n_rows
        var targets = self.targets.copy()
        var weights = self.weights.copy()
        var cursor = self.cursor.copy()
        var stats = self.stats.copy()
        var fv_part = self.fv_part.copy()
        var mag_part = self.mag_part.copy()
        var mags = self.mags.copy()
        var mags_in = self.needs_mags and not self.bootstrap_on
        # the host loop's `launch_approximate` arms (second-order planes or not)
        if self.second_order:
            launch_approximate[False, True](
                ctx, self.objective, targets, weights, Int32(n), cursor,
                Int32(1) if self.has_weights else Int32(0),
                self.alpha, self.logloss_border,
                stats, fv_part, Int32(1),
                mag_part, Int32(1) if mags_in else Int32(0),
                self.mse_blocks,
            )
        else:
            launch_approximate[False](
                ctx, self.objective, targets, weights, Int32(n), cursor,
                Int32(1) if self.has_weights else Int32(0),
                self.alpha, self.logloss_border,
                stats, fv_part, Int32(1),
                mag_part, Int32(1) if mags_in else Int32(0),
                self.mse_blocks,
            )
        # the round's learn loss into its history slot (a round past the stop
        # writes a slot nobody reads; a restart rewrites it)
        ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
            fv_part.unsafe_ptr(), Int32(self.mse_blocks),
            self.fv_hist.unsafe_ptr().unsafe_offset(it - 1),
            grid_dim=1, block_dim=256,
        )
        if mags_in:
            ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
                mag_part.unsafe_ptr(), Int32(self.mse_blocks), mags.unsafe_ptr(),
                grid_dim=1, block_dim=256,
            )
        if self.bootstrap_on:
            var seeds = self.boot_seeds.copy()
            var snapshot = self.seed_snapshot.copy()
            var boot_mag_part = self.boot_mag_part.copy()
            tree_op_seed_snapshot(ctx, gate, seeds, snapshot)
            tree_op_bootstrap(
                ctx, gate, self.boot_kind, seeds, stats, n, self.boot_param,
                boot_mag_part, self.needs_mags, self.stat_count,
            )
            if self.needs_mags:
                ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
                    boot_mag_part.unsafe_ptr(), Int32(bootstrap_grid_blocks(n)),
                    mags.unsafe_ptr(),
                    grid_dim=1, block_dim=256,
                )
        if self.use_greedy:
            self._search_greedy(ctx, gate, it)
            return
        var w_plane = self.w_plane.copy()
        var t_plane = self.t_plane.copy()
        launch_split_planes_f32(ctx, w_plane, t_plane, stats, n, n)
        var std_words = List[DeviceBuffer[DType.float32]]()
        if self.needs_mags:
            # `choose_scale` on the device (bit for bit, `choose_scale_kernel`)
            # into word 1 of the searcher's `std_scale_word`; word 0 (the
            # score std dev) stays 0 (`random_strength == 0` here). Replaces
            # the host loop's magnitudes drain.
            var std_scale = self.std_scale.copy()
            var scale_word = rebind[MutPointer[Float32, MutAnyOrigin]](
                std_scale.unsafe_ptr().unsafe_offset(1)
            )
            ctx.enqueue_function[choose_scale_kernel](  # small-launch(n: a scalar operand of the scale): one thread of control plane reading two magnitudes, no walk
                mags.unsafe_ptr(), Int32(n), scale_word,
                grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
            )
            enqueue_snap_plane_dev(ctx, t_plane, n, scale_word)
            std_words.append(std_scale^)
        var no_trace = IdentityTrace.disabled()
        var no_times = StageTimes()
        no_times.enabled = False
        var cindex = self.cindex.copy()
        var layout = self.layout.copy()
        var one_hot = self.one_hot.copy()
        var plan = self.device_plan.copy()
        var gate_h = gate.copy()
        # scalars as locals: each call below passes one `mut` field of `self`
        # and nothing else of `self`
        var max_depth = self.max_depth
        var sm = self.sm
        var score_function = self.score_function
        var l2 = self.l2_leaf_reg
        var tree_seed = self.tree_seeds[it - 1]
        var n_leaves = self.n_leaves
        # TREE_OP_SEARCH: the level loop and the gate walk, nothing drained.
        # The pool of one is built on round 1's call (its one setup drain,
        # once per fit; every later round reuses it).
        _ = fit_oblivious_tree_structure_traced(
            ctx, layout, n, max_depth, cindex,
            w_plane.copy(), t_plane.copy(),
            sm, Float32(1.0), score_function,
            self.pw_pool,
            no_trace, no_times, _tree_tag(it - 1),
            l2,
            score_std_dev=Float32(0.0),
            seed=tree_seed,
            one_hot=one_hot^,
            std_scale_word=std_words^,
            device_plan=plan^,
            enqueue_only=True,
            gate=Optional(gate_h^),
        )
        var structure = self.pw_pool[0].d_structure.copy()
        step_fail_joins_loop(ctx, gate, structure, it)
        var sw = self.struct_words
        ctx.enqueue_function[_rounds_copy_i32_kernel](  # small-launch(struct_words: the round's structure record): model structure
            structure.unsafe_ptr(), Int32(sw),
            self.struct_slab.unsafe_ptr().unsafe_offset((it - 1) * sw),
            grid_dim=(_rounds_blocks(sw), 1, 1), block_dim=(256, 1, 1),
        )
        var feat_learn = self.feat_learn.copy()
        tree_op_tree_records(ctx, gate, structure, feat_learn, self.records_learn)
        var bins = self.parts.bins.copy()
        tree_op_leaf_bins(ctx, gate, structure, self.records_learn, cindex, n, bins)
        var p_status = self.p_status.copy()
        tree_op_partition(ctx, gate, self.parts, n, n_leaves, p_status)
        step_fail_joins_loop(ctx, gate, p_status, it)

    def _leaf_device(mut self, ctx: DeviceContext, mut gate: DeviceBuffer[DType.int32], it: Int) raises:
        """TREE_OP_LEAF_ESTIMATE into round `it`'s leaf slot and the scaled
        leaves, its host-tail status joined to the loop."""
        var nl = self.n_leaves
        var leaf_out = self.leaf_slab.create_sub_buffer[DType.float32]((it - 1) * nl, nl)
        var leaf_scaled = self.leaf_scaled.copy()
        if self.use_greedy and self.simple_leaves:
            # the greedy searcher's Simple leaves (its `leaf_values`, every
            # slot) into the round's slot and the scaled leaves, behind the
            # gate: the drained arm's `h_leaf_values` and the model's
            # rescale, the same words
            var est = self.tree_ws[0].leaf_values.copy()
            ctx.enqueue_function[_leaf_out_gated_kernel](
                gate.unsafe_ptr(), est.unsafe_ptr(), Int32(nl), self.learning_rate,
                leaf_out.unsafe_ptr(), leaf_scaled.unsafe_ptr(),
                grid_dim=((nl + 255) // 256, 1, 1), block_dim=(256, 1, 1),
            )
            return
        var l_status = self.l_status.copy()
        var targets = self.targets.copy()
        var weights = self.weights.copy()
        var cursor = self.cursor.copy()
        var rows = self._part_rows()
        var words = self._part_words()
        var has_weights = self.has_weights
        var objective = self.objective
        var alpha = self.alpha
        var estimator_alpha = self.estimator_alpha
        var logloss_border = self.logloss_border
        var l2 = self.l2_leaf_reg
        var method = self.method
        var num_classes = self.num_classes
        var iters = self.iters
        var rate = self.learning_rate
        tree_op_leaf_estimate(
            ctx, gate, self.leaf_state, rows^, words^,
            targets, weights, has_weights, cursor,
            objective, alpha, estimator_alpha,
            logloss_border, l2, method,
            num_classes, iters, rate,
            leaf_out, leaf_scaled, l_status,
        )
        step_fail_joins_loop(ctx, gate, l_status, it)

    def _back(mut self, ctx: DeviceContext, mut gate: DeviceBuffer[DType.int32], it: Int) raises:
        """The round after its leaves: TREE_OP_APPLY on the learn cursor, then
        (with a held-out set) the held-out records and apply,
        TREE_OP_HELDOUT_LOSS and TREE_OP_OD_STEP, the criterion."""
        var structure = self._structure()
        var cindex = self.cindex.copy()
        var cursor = self.cursor.copy()
        var leaf_scaled = self.leaf_scaled.copy()
        var n = self.n_rows
        if self.use_greedy:
            # TREE_OP_SEARCHER_APPLY: the host loop's learn cursor add on the
            # searcher's partition (`add_model_value_kernel`, the unscaled
            # leaves and the rate in the kernel), behind the gate; slots past
            # the kept leaves hold no rows
            var nl = self.n_leaves
            var p_off = self.tree_ws[0].p_off.copy()
            var p_sz = self.tree_ws[0].p_sz.copy()
            var rows = self.row_index.copy()
            var leaf = self.leaf_slab.create_sub_buffer[DType.float32]((it - 1) * nl, nl)
            var gx = 2 * self.sm
            if gx < 1:
                gx = 1
            ctx.enqueue_function[add_model_value_gated_kernel](
                gate.unsafe_ptr(), p_off.unsafe_ptr(), p_sz.unsafe_ptr(),
                rows.unsafe_ptr(), leaf.unsafe_ptr(), self.learning_rate,
                cursor.unsafe_ptr(), Int32(1), Int32(0),
                grid_dim=(gx, nl, 1), block_dim=(256, 1, 1),
            )
        else:
            tree_op_apply(
                ctx, gate, structure, self.records_learn, cindex, leaf_scaled,
                n, cursor, 1, 0, root_adds=True,
            )
        if not self.has_test:
            return
        var feat_test = self.feat_test.copy()
        tree_op_tree_records(ctx, gate, structure, feat_test, self.records_test)
        var t_cindex = self.test.value().cindex.copy()
        var t_cursor = self.test.value().cursor.copy()
        var t_rows = self.test.value().n_rows
        tree_op_apply(
            ctx, gate, structure, self.records_test, t_cindex, leaf_scaled,
            t_rows, t_cursor, 1, t_rows,
        )
        var losses = self.losses_hist.copy()
        var objective = self.objective
        var num_classes = self.num_classes
        var alpha = self.alpha
        var logloss_border = self.logloss_border
        tree_op_heldout_loss(
            ctx, gate, self.test.value(), objective, num_classes,
            alpha, logloss_border, 1, losses, it,
        )
        od_op_step(ctx, gate, self.od, losses, it)

    def enqueue_step(
        mut self, ctx: DeviceContext, mut registers: LoopRegisters, it: Int, mut timers: LoopTimers,
    ) raises:
        self._front(ctx, registers.words, it)
        self._leaf_device(ctx, registers.words, it)
        self._back(ctx, registers.words, it)
        loop_lap(ctx, timers, String("tree_round"))

    def raise_failure(mut self, ctx: DeviceContext, code: Int) raises:
        """After a loop stopped on a failure word: read the structure record
        and the partition words once and raise by name (the searcher's and
        `DeviceLeafPartitioner`'s messages)."""
        var sw = self.struct_words
        var nl = self.n_leaves
        var h_struct = ctx.enqueue_create_host_buffer[DType.int32](sw)
        var h_part = ctx.enqueue_create_host_buffer[DType.int64](2 * nl + 2)
        var structure = self._structure()
        var words = self._part_words()
        ctx.enqueue_copy(dst_buf=h_struct, src_buf=structure)
        ctx.enqueue_copy(dst_buf=h_part, src_buf=words)
        ctx.synchronize()
        var status = Int(h_struct.unsafe_ptr().unsafe_load(TREE_STRUCT_STATUS))
        if self.use_greedy and status > 0:
            # the greedy walk's codes (`kernel/greedy_gate_walk.mojo`), raised
            # with the drained arm's messages
            if status == GREEDY_STATUS_COVERAGE:
                raise Error(
                    "refusing to return this tree -- the fit"
                    " produced an empty or non-covering model: the final leaf"
                    " partitions cover "
                    + String(Int(h_part.unsafe_ptr().unsafe_load(2 * nl)))
                    + " of " + String(self.n_rows) + " rows. On a live device"
                    " splits conserve rows, so this is either the"
                    " dead/saturated-device signature or a row-conservation"
                    " defect; the fit raises instead of returning it."
                )
            if status > GREEDY_STATUS_NO_FEATURE:
                raise Error(
                    "the winning bin-feature of level "
                    + String(status - GREEDY_STATUS_NO_FEATURE - 1)
                    + " belongs to no feature; the histogram and the layout"
                    " disagree"
                )
            raise Error(
                # the one text, both columns (lane gbdt-units-10)
                infinite_score_message(status - 1, 1 << (status - 1))
            )
        if status > 0:
            raise Error(
                "best split is undefined at depth "
                + String(status - 1)
                + ": every candidate scored non-finite. Theirs raises the"
                " same way (`:122`)."
            )
        if code == PARTITION_STATUS_OUT_OF_RANGE:
            raise Error(
                "DeviceLeafPartitioner: a row fell in a leaf at or above " + String(nl)
            )
        if code == PARTITION_STATUS_SIZE_SUM:
            raise Error(
                "DeviceLeafPartitioner: leaf sizes sum to "
                + String(Int(h_part.unsafe_ptr().unsafe_load(2 * nl)))
                + " for " + String(self.n_rows) + " rows"
            )
        raise Error("boosting rounds: tree op failure code " + String(code))

    def run_host_tail_round(mut self, ctx: DeviceContext, it: Int) raises -> Bool:
        """Round `it` with the host-driven estimator: the walk of the device
        loop's round `it` accepted none of its first `iters` evaluations, so
        `_estimate_and_apply` (whose walk owns the never-accepted tail) gives
        its leaves. Every other op is the loop's, on a fresh register block;
        the estimator's own cursor add goes to a scratch copy and the learn
        cursor takes TREE_OP_APPLY's add, so every round of the fit updates
        the cursor with one arithmetic. The caller restored the seeds first.
        Returns True when the detector stops the fit at this round."""
        var regs = LoopRegisters(ctx)
        regs.reset(ctx)
        self._front(ctx, regs.words, it)
        var sw = self.struct_words
        var nl = self.n_leaves
        var h_struct = ctx.enqueue_create_host_buffer[DType.int32](sw)
        var h_part = ctx.enqueue_create_host_buffer[DType.int64](2 * nl + 2)
        var h_leaf = ctx.enqueue_create_host_buffer[DType.float32](nl)
        var h_scaled = ctx.enqueue_create_host_buffer[DType.float32](nl)
        var structure = self._structure()
        var words = self._part_words()
        ctx.enqueue_copy(dst_buf=h_struct, src_buf=structure)
        ctx.enqueue_copy(dst_buf=h_part, src_buf=words)
        regs.read(ctx)
        var code = regs.failure()
        if code != 0:
            self.raise_failure(ctx, code)
        var depth = Int(h_struct.unsafe_ptr().unsafe_load(TREE_STRUCT_DEPTH))
        var tree_leaves = 1 << depth
        var hp = h_part.unsafe_ptr()
        var offsets = List[Int]()
        var sizes = List[Int]()
        for leaf in range(tree_leaves):  # small-loop(tree_leaves: the tree's leaves, model structure): the partition bounds the host estimator takes
            offsets.append(Int(hp.unsafe_load(leaf)))
            sizes.append(Int(hp.unsafe_load(nl + leaf)))
        var cursor = self.cursor.copy()
        var scratch = self.cursor_scratch.copy()
        ctx.enqueue_function[_rounds_copy_f32_kernel](
            cursor.unsafe_ptr(), Int32(self.n_rows), scratch.unsafe_ptr(),
            grid_dim=(_rounds_blocks(self.n_rows), 1, 1), block_dim=(256, 1, 1),
        )
        var rows = self._part_rows()
        var targets = self.targets.copy()
        var weights = self.weights.copy()
        var values = List[Float32]()
        var not_pd = 0
        var no_trace = IdentityTrace.disabled()
        var no_times = StageTimes()
        no_times.enabled = False
        var n_rows = self.n_rows
        var has_weights = self.has_weights
        var objective = self.objective
        var alpha = self.alpha
        var estimator_alpha = self.estimator_alpha
        var logloss_border = self.logloss_border
        var l2 = self.l2_leaf_reg
        var sm = self.sm
        var method = self.method
        var num_classes = self.num_classes
        var iters = self.iters
        var rate = self.learning_rate
        _estimate_and_apply(
            ctx, n_rows, 1, tree_leaves, sizes, offsets, rows,
            targets, weights, has_weights, scratch,
            objective, alpha, estimator_alpha,
            logloss_border, l2, sm, method,
            num_classes, iters, rate,
            values, not_pd, no_trace, no_times,
            _tree_tag(it - 1) + ".leaves.estimated",
            self.est_ws,
        )
        self.not_pd_total += not_pd
        var lp = h_leaf.unsafe_ptr()
        var sp = h_scaled.unsafe_ptr()
        for i in range(nl):  # small-loop(n_leaves: the tree's leaves, model structure): the host estimate into the round's leaf slot
            var v = Float32(0.0)
            if i < len(values):
                v = values[i]
            lp.unsafe_store(i, v)
            # the model's rescale (`weak.leaf_values` = leaf x rate), one
            # correctly rounded float product: `_leaf_out_gated_kernel`'s
            sp.unsafe_store(i, rescaled_leaf(v, self.learning_rate))
        var leaf_out = self.leaf_slab.create_sub_buffer[DType.float32]((it - 1) * nl, nl)
        var leaf_scaled = self.leaf_scaled.copy()
        ctx.enqueue_copy(dst_buf=leaf_out, src_buf=h_leaf)
        ctx.enqueue_copy(dst_buf=leaf_scaled, src_buf=h_scaled)
        self._back(ctx, regs.words, it)
        regs.read(ctx)
        _ = h_leaf^  # past the drain
        _ = h_scaled^
        _ = h_struct^
        _ = h_part^
        return regs.word(STEP_DONE) != 0


def fit_sym_rounds_on_device(
    ctx: DeviceContext,
    mut model: TAdditiveModel,
    mut test: Optional[TestArm],
    mut detector: OverfittingDetector,
    mut losses: List[Float64],
    mut test_losses: List[Float64],
    mut not_pd_total: Int,
    n_rows: Int,
    n_estimators: Int,
    max_depth: Int,
    layout: CompressedIndexLayout,
    one_hot: List[Bool],
    mut cindex: DeviceBuffer[DType.uint32],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    mut cursor: DeviceBuffer[DType.float32],
    mut stats: DeviceBuffer[DType.float32],
    mut fv_part: DeviceBuffer[DType.float32],
    mut mag_part: DeviceBuffer[DType.float32],
    mut mags: DeviceBuffer[DType.float32],
    mut boot_mag_part: DeviceBuffer[DType.float32],
    mut boot_seeds: DeviceBuffer[DType.uint64],
    objective: Int,
    alpha: Float32,
    estimator_alpha: Float32,
    logloss_border: Float32,
    l2_leaf_reg: Float32,
    leaf_estimation_method: Int,
    num_classes: Int,
    leaf_estimation_iterations: Int,
    learning_rate: Float32,
    second_order: Bool,
    mse_blocks: Int,
    score_function: Int,
    sm: Int,
    boot_kind: Int,
    boot_param: Float32,
    bootstrap_on: Bool,
    stat_count: Int,
    needs_mags: Bool,
    loss_norm: Float64,
    device_plan: DevicePlan,
    var tree_seeds: List[UInt64],
    use_greedy: Bool,
    simple_leaves: Bool,
    use_subtraction: Bool,
    fold_counts: List[Int],
    mut row_index: DeviceBuffer[DType.uint32],
) raises -> Bool:
    """The rounds of a `sym_device_rounds_eligible` fit as one executor loop
    (the block above), then the model, the learn losses in the host loop's
    shape, the held-out losses and the detector's best iteration from one
    download. Returns True when the detector stopped the fit early.

    The host-tail rerun (EXECUTOR_T1_TREE_OPS.md section 3): when round `s`
    stops the loop with LEAF_STATUS_HOST_TAIL, every carried op of round `s`
    after the leaf op and every op of the later rounds was gated off, so the
    cursors, the histories and the detector are round `s - 1`'s; the seeds
    come back from the snapshot, round `s` runs with the host estimator
    (`SymDeviceRounds.run_host_tail_round`) and the loop restarts at `s + 1`.
    """
    var nl = 1 << max_depth
    var sw = tree_structure_words(max_depth)
    var has_test = test.__bool__() and test.value().n_rows > 0
    var t_rows = test.value().n_rows if has_test else 1
    var seed_snapshot = ctx.enqueue_create_buffer[DType.uint64](len(boot_seeds))
    var std_scale = ctx.enqueue_create_buffer[DType.float32](2)
    enqueue_fill(ctx, std_scale, Float32(0.0))
    var od = OdDeviceState(ctx, n_estimators if detector.rule == OD_WILCOXON and has_test else 0)
    if has_test:
        od_op_init(ctx, od, detector)
    var p_status = ctx.enqueue_create_buffer[DType.int32](1)
    var l_status = ctx.enqueue_create_buffer[DType.int32](1)
    enqueue_fill(ctx, p_status, Int32(0))
    enqueue_fill(ctx, l_status, Int32(0))
    var arm = Optional[TestArm]()
    if test:
        arm = Optional(test.take())
    # lane t3: the buffers only one arm reads are allocated at one word (or
    # one row) for the other arm: the pointwise planes, partitioner and
    # learn records for the greedy arm; the greedy table, record and words
    # for the pointwise arm; the walk's state when the leaves are Simple.
    var arm_rows = 1 if use_greedy else n_rows
    var walk_rows = 1 if (use_greedy and simple_leaves) else n_rows
    var walk_leaves = 1 if (use_greedy and simple_leaves) else nl
    var bf_table: DeviceBuffer[DType.uint32]
    if use_greedy:
        bf_table = greedy_bin_feature_table(ctx, layout)
    else:
        bf_table = ctx.enqueue_create_buffer[DType.uint32](3)
    var g_structure = ctx.enqueue_create_buffer[DType.int32](sw)
    enqueue_fill(ctx, g_structure, Int32(0))
    var g_words = ctx.enqueue_create_buffer[DType.int64](2 * nl + 2 if use_greedy else 2)
    var step = SymDeviceRounds(
        n_rows, max_depth, nl, sw, objective, alpha, estimator_alpha,
        logloss_border, l2_leaf_reg, leaf_estimation_method, num_classes,
        leaf_estimation_iterations, learning_rate, has_weights, second_order,
        mse_blocks, score_function, sm if sm > 0 else 1, boot_kind, boot_param,
        bootstrap_on, stat_count, needs_mags, has_test,
        targets.copy(), weights.copy(), cursor.copy(), stats.copy(),
        fv_part.copy(), mag_part.copy(), mags.copy(), boot_mag_part.copy(),
        boot_seeds.copy(), seed_snapshot^, cindex.copy(),
        layout.copy(), one_hot.copy(), device_plan.copy(), tree_seeds^,
        ctx.enqueue_create_buffer[DType.float32](arm_rows),
        ctx.enqueue_create_buffer[DType.float32](arm_rows),
        std_scale^,
        List[PointwiseTreeWorkspace](),
        DeviceLeafPartitioner(ctx, arm_rows, nl),
        p_status^, l_status^,
        LeafEstimateOpState(ctx, walk_rows, walk_leaves, sm),
        ctx.enqueue_create_buffer[DType.float32](n_estimators * nl),
        ctx.enqueue_create_buffer[DType.float32](nl),
        ctx.enqueue_create_buffer[DType.int32](n_estimators * sw),
        _tree_feat_table(ctx, layout, one_hot, n_rows),
        _tree_feat_table(ctx, layout, one_hot, t_rows),
        TreeRecords(ctx, max_depth),
        TreeRecords(ctx, max_depth),
        arm^,
        ctx.enqueue_create_buffer[DType.uint64](n_estimators),
        ctx.enqueue_create_buffer[DType.float32](n_estimators),
        od^,
        List[TEstimationWorkspace](),
        ctx.enqueue_create_buffer[DType.float32](n_rows),
        0,
        use_greedy,
        simple_leaves,
        use_subtraction,
        fold_counts.copy(),
        row_index.copy(),
        List[TTreeWorkspace](),
        bf_table^,
        g_structure^,
        g_words^,
    )
    var chunk = GBDT_ROUNDS_CHUNK_STOPPING if (has_test and detector.is_active()) else GBDT_ROUNDS_CHUNK_FREE
    var registers = LoopRegisters(ctx)
    var timers = LoopTimers(String("gbdt.rounds"))
    var rounds = n_estimators
    var stopped = False
    var first = 1
    while first <= n_estimators:  # driver-loop: over host-tail restarts of the round loop (each restart starts past a rerun round)
        var outcome = bounded_device_loop(ctx, step, registers, first, n_estimators, chunk, timers)
        if not outcome.converged:
            break
        var s = outcome.stop_iteration
        var code = registers.failure()
        if code == Int(LEAF_STATUS_HOST_TAIL):
            if bootstrap_on:
                var snap = step.seed_snapshot.copy()
                var seeds = step.boot_seeds.copy()
                ctx.enqueue_function[_rounds_copy_u64_kernel](
                    snap.unsafe_ptr(), Int32(len(seeds)), seeds.unsafe_ptr(),
                    grid_dim=(_rounds_blocks(len(seeds)), 1, 1), block_dim=(256, 1, 1),
                )
            if step.run_host_tail_round(ctx, s):
                rounds = s
                stopped = True
                break
            first = s + 1
            continue
        if code != 0:
            step.raise_failure(ctx, code)
        # the detector's stop: round `s`'s tree is kept, as the host `break`
        rounds = s
        stopped = True
        break
    timers.report()

    # ---- the one download: structures, leaves, histories, best iteration ----
    var h_struct = ctx.enqueue_create_host_buffer[DType.int32](rounds * sw)
    var h_leaf = ctx.enqueue_create_host_buffer[DType.float32](rounds * nl)
    var h_fv = ctx.enqueue_create_host_buffer[DType.float32](rounds)
    var h_losses = ctx.enqueue_create_host_buffer[DType.uint64](rounds)
    var h_od = ctx.enqueue_create_host_buffer[DType.uint64](OD_DEVICE_WORDS)
    ctx.enqueue_copy(dst_buf=h_struct, src_buf=step.struct_slab.create_sub_buffer[DType.int32](0, rounds * sw))
    ctx.enqueue_copy(dst_buf=h_leaf, src_buf=step.leaf_slab.create_sub_buffer[DType.float32](0, rounds * nl))
    ctx.enqueue_copy(dst_buf=h_fv, src_buf=step.fv_hist.create_sub_buffer[DType.float32](0, rounds))
    if has_test:
        ctx.enqueue_copy(dst_buf=h_losses, src_buf=step.losses_hist.create_sub_buffer[DType.uint64](0, rounds))
        ctx.enqueue_copy(dst_buf=h_od, src_buf=step.od.words)
    ctx.synchronize()
    not_pd_total += step.not_pd_total

    var hs = h_struct.unsafe_ptr()
    var hl = h_leaf.unsafe_ptr()
    for r in range(rounds):  # small-loop(rounds: the committed trees, model structure): the one download of the fit becomes the host model
        var base = r * sw
        var depth = Int(hs.unsafe_load(base + TREE_STRUCT_DEPTH))
        var structure = TObliviousTreeStructure()
        for k in range(depth):  # small-loop(depth: tree levels, at most 16): the structure record becomes the split list
            var at = base + TREE_STRUCT_SPLITS + TREE_STRUCT_SPLIT_WORDS * k
            structure.splits.append(
                TBinarySplit(hs.unsafe_load(at), hs.unsafe_load(at + 1), hs.unsafe_load(at + 2))
            )
        var weak = TObliviousTreeModel(structure^)
        weak.dim = 1
        # DEVIATION 256's host rescale, as the host loop stores it
        for i in range(1 << depth):  # small-loop(depth: tree levels, the tree has 1 << depth leaves): the stored leaf values of the host model
            weak.leaf_values.append(rescaled_leaf(hl.unsafe_load(r * nl + i), learning_rate))
        model.add_weak_model(weak^)

    # the host loop's learn losses: round i (0-based) contributes the loss
    # before its tree when at least one tree precedes it, and the stopping
    # round contributes none (its `break` comes first); the final loss is the
    # caller's one pass after the rounds
    var last_i = rounds - 2 if stopped else rounds - 1
    var hf = h_fv.unsafe_ptr()
    for i in range(1, last_i + 1):  # small-loop(last_i: the committed trees, one loss word each): the fit result loss history
        losses.append(-Float64(hf.unsafe_load(i)) / loss_norm)
    if has_test:
        var hb = h_losses.unsafe_ptr()
        for r in range(rounds):  # small-loop(rounds: the committed trees, one loss word each): the fit result held-out history
            test_losses.append(bitcast[DType.float64](hb.unsafe_load(r)))
        detector.best_iteration = Int(h_od.unsafe_ptr().unsafe_load(OD_W_BEST_ITERATION))
    if step.test:
        test = Optional(step.test.take())
    _ = h_struct^  # past the drain
    _ = h_leaf^
    _ = h_fv^
    _ = h_losses^
    _ = h_od^
    return stopped


def _size_reg_stage_tree[draws: Bool](
    ctx: DeviceContext,
    mut size_state: List[TModelSizeReg],
    mut level_draw: List[TLevelDrawWorkspace],
    folds: List[Int],
    max_depth: Int,
    mut rows_on_device: DeviceBuffer[DType.float32],
) raises:
    """(lane w1089e) The next tree of a fit with model_size_reg
    (`gbdt/methods/model_size_reg.mojo`, THE LEVELS OF A TREE): its weights
    laid a row a level over the columns with borders in the layout it is
    searched on (`folds`), each level's most counted over what the level
    draws (`draws`: the fit's level draw, already staged for this tree, drawn
    again a level: the draw is a function of the fit's seed, the tree and
    the level), then one copy to the fit's device table. The tree's search
    drains the queue before it returns, so the copy has landed before the
    rows are laid again. Host integers and table reads over levels x
    columns; once per tree, by such a fit only."""
    if len(size_state) != 1:
        raise Error(
            "model_size_reg: the fit holds no state for its trees (an"
            " internal bookkeeping fault; please report it)"
        )
    size_state[0].begin_tree(max_depth)
    var every_column = List[UInt8]()
    for level in range(max_depth):  # driver-loop: over the tree's levels (one row each)
        comptime if draws:
            level_draw[0].draw.draw_level(level)
            size_state[0].stage_level(level, folds, level_draw[0].draw.row)
        else:
            size_state[0].stage_level(level, folds, every_column)
    if max_depth * size_state[0].n_columns > 0:
        ctx.enqueue_copy(
            dst_buf=rows_on_device,
            src_ptr=size_state[0].level_weights.unsafe_ptr(),
        )


def fit_with_test[
    # (lane w1074b; a compile-time word since lane w1074c) CatBoost's rsm
    # below 1 on SYMMETRIC trees: one draw of features a level
    # (`greedy_subsets_searcher/split_feature_draw.mojo`, THE RULE). `train`
    # takes the `True` instantiation for such a fit, once; every statement it
    # adds is under `comptime if level_draws`, so the `False` one, which
    # every other caller and every other fit runs, is the loop as it was: no
    # word and no test of the draw in its trees. (A fit of Depthwise or
    # Lossguide trees draws per leaf in its own instantiation of the
    # non-symmetric search and runs the `False` loop.)
    level_draws: Bool = False,
    # (lane w1089d) monotone constraints on SYMMETRIC trees, CatBoost's rule
    # (`greedy_subsets_searcher/isotonic_body.mojo`, THE RULE): every
    # candidate of a level is scored with its leaf values projected onto the
    # constraint, and every leaf estimate is projected the same way. `train`
    # takes the `True` instantiation for such a fit, once; every statement it
    # adds is under `comptime if monotone`, so the `False` one is the loop as
    # it was.
    monotone: Bool = False,
    # (lane w1089d) CatBoost's model_size_reg (`gbdt/methods/
    # model_size_reg.mojo`, THE RULE): each tree's levels score a category
    # statistic no tree has used at its weight, and a grown tree marks the
    # ones it split on. `train` takes the `True` instantiation for a fit that
    # gives the parameter and holds such statistics, once; every statement it
    # adds is under `comptime if size_reg`, so the `False` one is the loop as
    # it was.
    size_reg: Bool = False,
](
    mut model: TAdditiveModel,
    ctx: DeviceContext,
    n_rows: Int,
    fold_counts: List[Int],
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    n_estimators: Int,
    mut trace: IdentityTrace,
    learning_rate: Float32 = Float32(0.03),
    l2_leaf_reg: Float32 = Float32(3.0),
    use_subtraction: Bool = True,
    bootstrap_bayesian: Bool = False,
    bagging_temperature: Float32 = Float32(1.0),
    bootstrap_type: Int = -1,
    bootstrap_param: Float32 = Float32(1.0),
    random_seed: UInt64 = UInt64(0),
    one_hot: List[Bool] = List[Bool](),
    score_function: Int = SCORE_FUNCTION_COSINE,
    objective: Int = OBJECTIVE_RMSE,
    num_classes: Int = 0,
    logloss_border: Float32 = Float32(0.5),
    leaf_estimation_iterations: Int = 1,
    leaf_estimation_method: Int = LEAF_ESTIMATION_NEWTON,
    alpha: Float32 = Float32(0.0),
    estimator_alpha: Float32 = Float32(0.5),
    boost_from_average: Bool = False,
    # THE HELD-OUT ARM IS OPTIONAL AND EVERY EXISTING CALLER IS
    # UNCHANGED. `fit` has nine call sites across checks, benches and
    # `train`, one of which belongs to another session, so these are
    # additive with defaults rather than a new required argument.
    var test: Optional[TestArm] = None,
    # THE OTHER PERMUTATIONS' COMPRESSED INDICES, in permutation order and
    # INCLUDING the estimation one, which must be `cindex` itself. Empty
    # means one permutation, which is what every caller but `train` passes
    # and what CatBoost itself uses without a CTR-bearing categorical
    # feature (`cuda/train_lib/train.cpp:99-108`).
    var perm_cindexes: List[DeviceBuffer[DType.uint32]] = List[
        DeviceBuffer[DType.uint32]
    ](),
    est_permutation: Int = -1,
    # `TObliviousTreeLearnerOptions::RandomStrength`
    # (`oblivious_tree_options.cpp:17`). **THEIR DEFAULT IS 1.0 AND THIS
    # ONE IS 0.0**; see `CatBoostOptions.random_strength` for why the
    # default did not move with the implementation.
    #
    # It reaches BOTH searchers and does something on only one of them:
    # the doc-parallel arm's noise survives into the gain
    # (`kernel/pointwise_scores.cu:396-402`), the greedy arm's cancels
    # against its own before-calcer (`compute_scores.cu:84-134`). That is
    # CatBoost's behaviour, not a gap here.
    random_strength: Float32 = Float32(0.0),
    # WHICH STRUCTURE SEARCHER GROWS THE TREE. False is
    # `TGreedySubsetsSearcher`, which is what this repository has always
    # run and what CatBoost runs for MULTICLASS symmetric trees. True is
    # `TDocParallelObliviousTreeSearcher`, which is what CatBoost runs for
    # SINGLE-TARGET symmetric trees at `boosting_type=Plain`
    # -- the arm every matched benchmark pins CatBoost
    # to.
    #
    # Additive with a default, like `test` above and for the same reason:
    # `fit` has nine call sites and one belongs to another session.
    #
    # DEFAULT IS FALSE, and that is not timidity. The two searchers pick
    # IDENTICAL splits (`pixi run check-pointwise-vs-greedy`), so this is
    # not a correctness switch. The arm's old per-tree overheads are
    # falling -- the host round trip in `split_stat_planes` became a
    # device launch, DEVIATION 143 pools its per-tree construction --
    # but the arm still trails the greedy searcher at the measured
    # shapes, and flipping the default is a MEASUREMENT's job in a
    # settled window: bit-identity plus a speed win, or it stays False.
    use_pointwise_searcher: Bool = False,
    od_type: Int = OD_NONE,
    od_pvalue: Float64 = OD_DEFAULT_STOP_PVALUE,
    od_wait: Int = OD_DEFAULT_WAIT_ITERATIONS,
    # ============================ DEVIATION 259 ============================
    # `grow_policy`, `max_leaves`, `min_data_in_leaf` -- their
    # `TObliviousTreeLearnerOptions::{GrowPolicy, MaxLeaves, MinDataInLeaf}`
    # (`oblivious_tree_options.cpp:23-25`). Additive with defaults, like
    # every argument after `trace`, so the nine `fit` call sites and every
    # oracle fixture run the code they ran before, to the bit.
    #
    # SymmetricTree (the default) is the loop this file has always been.
    # Depthwise and Lossguide grow `TNonSymmetricTree` through
    # `fit_non_symmetric_tree` -- ONE searcher for both, as theirs is one
    # `TGreedySearchHelper` with `switch (Options.Policy)` -- and then take
    # their `NeedEstimation` arm UNCONDITIONALLY: `ComputeBins` off the
    # model (`doc_parallel_leaves_estimator.cpp:48`), the estimator, and
    # `AddBinModelValues` for the apply. DEVIATION 64's RMSE shortcut is
    # the GREEDY OBLIVIOUS arm's (its leaf is applied inside
    # `run_tree_layout`); this arm has no such in-searcher apply and runs
    # the estimator exactly as the pointwise arm does, so for RMSE the
    # numbers are the same Newton step from zero by DEVIATION 64's own
    # derivation.
    #
    # THE MODEL IS A `TNonSymmetricTree` PER WEAK MODEL. Their trainer
    # returns `TAdditiveModel<TNonSymmetricTree>` for these policies
    # (`train.cpp:436-455`); here the same `model` carries them in
    # `non_symmetric_models`, and `predict` / the held-out apply / the
    # model text dispatch on the shape.
    #
    # `max_leaves` is READ ONLY UNDER LOSSGUIDE (`catboost_options.cpp:
    # 993-1001` pins every other policy to `1 << depth`, which is what the
    # -1 resolves to); `min_data_in_leaf` is `MinLeafSize`, live under the
    # non-symmetric policies only (`greedy_search_helper.cpp:685` guards
    # the size test with `Policy != SymmetricTree`). The CALLER refuses
    # the pairs CatBoost refuses; this function takes resolved numbers.
    # =======================================================================
    grow_policy: Int = GROW_SYMMETRIC,
    max_leaves: Int = -1,
    min_data_in_leaf: Int = 1,
    min_split_gain: Float64 = -1,
    min_child_hessian: Float64 = -1.0,
    feature_fraction: Float64 = 1.0,
    # the pool's grouping as query sizes in row order, read by
    # `objective=OBJECTIVE_QUERY_RMSE` only (`gbdt/train.mojo::train` resolves
    # it, `TWithoutQueriesGrouping` included)
    group_sizes: List[UInt32] = List[UInt32](),
    # the PairLogit pairs in the device order, winner row, loser row and
    # weight per pair (`gbdt/train.mojo::train` generates or checks them);
    # read by `objective=OBJECTIVE_PAIR_LOGIT` only
    pair_winners: List[UInt32] = List[UInt32](),
    pair_losers: List[UInt32] = List[UInt32](),
    pair_weights: List[Float32] = List[Float32](),
    # The fit's device plan, read once at the binding entry and passed to
    # every tree searcher (`gbdt_hist_dispatch` / the scores calcer own the
    # one-vs-many choice; one device runs the unchanged launches).
    device_plan: DevicePlan = plan_for_single(),
    # SPLIT CONSTRAINTS (lane gbdt-constraints-2): monotone and interaction
    # constraints, the L1 leaf penalty and the leaf step limit of the
    # non-symmetric learner. Empty for every fit without them; one entry
    # sends each tree through the constrained instantiation of the searcher.
    split_constraints: List[TSplitConstraints] = List[TSplitConstraints](),
    # TREE CTRS (feature combinations). Empty for every fit without them,
    # which then runs the code it ran before, launch for launch. One entry
    # (`gbdt/train.mojo::train` builds it over a layout that carries the
    # persist and candidate slots) sends each oblivious tree through
    # `run_tree_ctr_tree`, the level-synchronized driver, and the entry
    # comes back in `FitResult.tree_ctr` holding what the trees chose.
    var tree_ctr: List[TreeCtrFit] = List[TreeCtrFit](),
    var ranking_layout: Optional[GroupLayout] = None,
    # WARM START (lane w707): the kept model whose stages this fit continues
    # (`WarmStart`), on this fit's grid, one permutation. The cursors start at
    # its raw predictions and every random stream where its stages left it,
    # so the trees grown here are the ones a single fit to the whole stage
    # count grows after them. Nothing of it is read inside the loop.
    var warm: Optional[WarmStart] = None,
    # (lane w1089b) the input feature every column comes from, for the draw
    # of a tree's features (`feature_fraction` below 1;
    # `split_feature_draw.mojo`, THE ONCE-A-TREE DRAW OVER CATEGORICAL
    # FEATURES); empty: a column is a feature
    feature_source: List[Int] = List[Int](),
    # (lane w1089d) the fit's model_size_reg state, one entry, for the
    # `size_reg` instantiation (`gbdt/methods/model_size_reg.mojo`); empty
    # and unread for every other fit
    var size_state: List[TModelSizeReg] = List[TModelSizeReg](),
) raises -> FitResult:
    """Their `Fit` (`doc_parallel_boosting.h:302`), one permutation.

    `objective` selects the loss and `alpha` is the one float its kernel
    takes; `leaf_estimation_method` and `leaf_estimation_iterations` come
    from `set_leaves_estimation_default`, which is where CatBoost decides
    them per loss (`catboost_options.cpp:273-360`). THE CALLER RESOLVES
    THEM -- this function does not re-derive a default, because a default
    derived in two places drifts in one of them.

    Every loss but one runs their `NeedEstimation` arm
    (`doc_parallel_boosting.h:371-385`): structure only from the searcher,
    then `TDocParallelLeavesEstimator` -- oracle over the bin-sorted rows,
    the walker, then the rescaled model applied to the cursor.

    DEVIATION 64: RMSE AT NEWTON-1 SKIPS THE ESTIMATOR. Their
    `NeedEstimation()` is `LeavesEstimationMethod != Simple`
    (`greedy_subsets_searcher.h:67-69`), which is TRUE for RMSE, so theirs
    runs the estimator and overwrites the searcher's leaf. This implementation does
    not, because for RMSE alone the two answers are the same number:
    the searcher writes `stats / (w + L2Reg)`
    (`greedy_search_helper.cpp:646-647`) and one Newton step from zero
    writes `Gradient / (Hessian + 1e-20)` with `Hessian = w + L2Reg`,
    since `TRmseTarget::Der2` returns `1.0f` and the kernel stores
    `weight * Der2` -- they agree to every representable digit. The skip
    is conditioned on BOTH the objective AND `Newton` at ONE iteration,
    so a caller who asks RMSE for Gradient leaves, or for more than one
    iteration, gets the estimator like everyone else.

    UNDER BOOTSTRAP THE ESTIMATOR SEES THE PLAIN WEIGHTS: their
    `AddEstimationTask` takes `learnTarget`, not the bootstrapped weak
    target (`doc_parallel_boosting.h:377-383`) -- sampling shapes the
    STRUCTURE only.

    `learning_rate` is their `Config.LearningRate`, whose default is **0.03**
    (`boosting_options.cpp:10`). It stood at 0.3 here, a tenfold larger step
    than stock CatBoost, which is a different model for every caller that did
    not pass one. See `CatBoostOptions.learning_rate` for the data-dependent
    retune (`options_helper.cpp:269-288`) that is deliberately not implemented.

    Returns the loss per row after each iteration: their `functionValue`
    (`pointwise_targets.cu:271`, `:363` for the cross-entropy arm) with the
    sign flipped and divided by the row count, because everything
    downstream of theirs maximizes and a caller here wants a number that
    falls. It is computed IN THE SAME LAUNCH as the gradients, as theirs
    is, and folded from per-block partials in one fixed order; the host
    loop this replaced cost about 5 ms/tree at 800k rows.

    The loss is returned rather than printed because the thing worth
    asserting is that it DECREASES, and an assertion needs the numbers.
    """
    # `GetDim()` (`multiclass_targets.h:129-133`): `numClasses - 1` for
    # MultiClass, 1 for everything else. The cursor carries this many
    # planes and the stats carry one more -- their `statCount` is
    # `1 + point.GetColumnCount()` (`pointwise_target_impl.h:186`).
    check_feature_fraction(feature_fraction)
    if len(tree_ctr) > 1:
        raise Error("a fit takes at most one tree-CTR state")
    if len(tree_ctr) == 1:
        # the level-synchronized driver grows oblivious trees with the
        # greedy searcher over a layout pinned for the whole fit
        if grow_policy != GROW_SYMMETRIC:
            raise Error(
                "max_ctr_complexity above 1 (feature combinations) is"
                " implemented for grow_policy='SymmetricTree'; got "
                + grow_policy_name(grow_policy)
            )
        if use_pointwise_searcher:
            raise Error(
                "max_ctr_complexity above 1 (feature combinations) is grown"
                " by the greedy searcher; use_pointwise_searcher does not"
                " mint combinations"
            )
        comptime if not level_draws:
            if feature_fraction < 1:
                # (lane w1089b) the layout is pinned, so the columns a tree
                # left out are masked at each of its levels, by the
                # instantiation that draws at each level
                raise Error(
                    "fit_with_test: feature_fraction below 1 with feature"
                    " combinations runs the instantiation that draws features"
                    " a level (an internal bookkeeping fault; please report"
                    " it)"
                )
        # ((lane w1074c) with rsm below 1 the level-synchronized driver draws
        # at each level, among that level's candidates, combinations
        # included: `run_tree_ctr_tree[True]`; the refusal of the pair stood
        # here)
    #: a tree under `feature_fraction` below 1 searches its own projected
    #: layout, but for a fit with feature combinations, whose layout is pinned
    var ff_projects = feature_fraction < 1 and len(tree_ctr) == 0
    var approx_dim = 1
    if objective == OBJECTIVE_MULTICLASS:
        if num_classes < 2:
            raise Error(
                "MultiClass needs num_classes >= 2, got "
                + String(num_classes)
            )
        approx_dim = num_classes - 1
    elif objective == OBJECTIVE_MULTICLASS_OVA:
        # `GetDim()` is `NumClasses` -- no pinned class
        if num_classes < 2:
            raise Error(
                "MultiClassOneVsAll needs num_classes >= 2, got "
                + String(num_classes)
            )
        approx_dim = num_classes
    elif objective == OBJECTIVE_MULTIRMSE:
        # `GetDim()` is `NumClasses`, which MultiRMSE sets to the target
        # dimension (`multiclass_targets.h:155-156`); `num_classes` carries
        # that dimension here, and `targets` holds that many dim-major
        # planes of `n_rows`. Their `CB_ENSURE(NumClasses > 1, "Only one
        # class found, can't learn multiclass objective")` (`:167`).
        if num_classes < 2:
            raise Error(
                "Only one class found, can't learn multiclass objective"
                " (MultiRMSE needs a target dimension >= 2); got " + String(num_classes)
            )
        approx_dim = num_classes
        if leaf_is_solved(leaf_estimation_method):
            raise Error(
                "Exact leaves estimation is one-dimensional;"
                " MultiRMSE does not reach it"
            )
        # lane gbdt-pw-multiclass (2026-11-23): MultiRMSE on the pointwise
        # searcher is trained through the multi-output search below (every
        # target dimension on the fold axis, no pinned class); the
        # single-target refusal that stood here is gone.
        # (lane w1089b) So is the held-out set's: its targets are the same
        # dim-major planes, read by the loss's own launch
        # (`_test_loss_enqueue`)
    # lane gbdt-pw-multiclass (2026-11-23): MultiClass, MultiClassOneVsAll
    # and MultiRMSE on the pointwise searcher are TRAINED, not refused. The refusal that
    # stood here (lane gbdt-cpu-rest-4-pwl) named the defect: this fit
    # handed the doc-parallel searcher `split_stat_planes`' planes 0 and 1
    # only, so the tree was searched on the FIRST class's gradient alone.
    # The searcher now takes every approx dimension on its fold axis
    # (`dims_stat_planes`, `dims_search_folds`) and scores the
    # per-dimension sum (`find_optimal_split_dims`), plus MultiClass's
    # pinned class, below in the round. Bits change for these fits on
    # every column (they were wrong before).
    var pw_dims = 0
    if use_pointwise_searcher and (
        objective == OBJECTIVE_MULTICLASS
        or objective == OBJECTIVE_MULTICLASS_OVA
        or objective == OBJECTIVE_MULTIRMSE
    ):
        pw_dims = approx_dim
    var pw_dim_folds = dims_search_folds(n_rows, pw_dims)
    var stat_count = 1 + approx_dim

    _ = child_hessian_threshold(min_child_hessian, grow_policy, score_function)
    # (audit w1056a) a HistGradientBoosting fit under constraints: the searcher
    # is scikit-learn's bounded one, whose `stats` holds the rows as a plane
    # more (written by the searcher, `kernel/bounded_scores.mojo`)
    var rows_rule = split_constraints_rows_rule(split_constraints)
    check_child_hessian_objective(min_child_hessian, objective, score_function, rows_rule)
    if not isfinite(min_split_gain) or (min_split_gain < 0 and min_split_gain != -1):
        raise Error("min_split_gain must be -1 (disabled) or finite nonnegative")
    if min_split_gain >= 0 and grow_policy == GROW_SYMMETRIC:
        raise Error("min_split_gain requires Depthwise or Lossguide")
    # ---- the non-symmetric policies' own refusals (DEVIATION 259) ----
    var non_symmetric = grow_policy != GROW_SYMMETRIC
    # resolved ONCE per fit: which instantiation of the non-symmetric
    # searcher grows this fit's trees (`fit_non_symmetric_tree_selected`)
    # (lane w707c) `min_data_in_leaf` above 1 counts the rows a Bernoulli or
    # Poisson draw left in the tree, as CatBoost's filtered partition does
    # (`kernel/drawn_rows.mojo`; at 1 a leaf of one drawn row has nothing to
    # gain from a split). Such a fit's `stats` holds the draws as one plane
    # more, and its searcher is the variant that reads them
    var draws_counted = (
        non_symmetric and min_data_in_leaf > 1
        and (
            bootstrap_type == BOOTSTRAP_KERNEL_BERNOULLI
            or bootstrap_type == BOOTSTRAP_KERNEL_POISSON
        )
    )
    var ns_variant = ns_variant_for(
        min_child_hessian, len(split_constraints) > 0, draws_counted,
        # (lane w1074, audit w1074a) rsm below 1 or monotone_constraints_method
        # 'intermediate' / 'advanced': the extended instantiation; once per fit
        len(split_constraints) > 0 and split_constraints[0].extended(),
    )
    # lane gbdt-constraints-3: whether the leaf walker runs its constrained
    # form (clamp to the leaf's bounds and the step limit, the L1
    # threshold); resolved once per fit, read once per estimation task
    var leaf_constrained = len(split_constraints) > 0
    var leaf_cons_alpha = Float32(0.0)
    var leaf_cons_delta = Float32(0.0)
    comptime if monotone:
        # (lane w1089d) monotone constraints on symmetric trees: `train`
        # admitted the fit (`TSplitConstraints.check_symmetric_fit`), and its
        # leaves are projected by the walk's own passes
        # (`leaves_estimation/isotonic_walk.mojo`), not held to per-leaf
        # bounds: the admission and the walk of the Depthwise and Lossguide
        # learner below are not this fit's
        leaf_constrained = False
        if (
            non_symmetric
            # ((lane w1089h) MultiRMSE alone of the losses of several outputs,
            # with the greedy searcher: `isotonic_body` rule 6)
            or (approx_dim != 1 and (objective != OBJECTIVE_MULTIRMSE or use_pointwise_searcher))
            or len(split_constraints) != 1
            or not split_constraints[0].symmetric_monotone()
            or len(split_constraints[0].monotone) != len(fold_counts)
        ):
            raise Error(
                "fit_with_test: the instantiation of monotone constraints on"
                " symmetric trees was taken for another fit (an internal"
                " bookkeeping fault; please report it)"
            )
    if leaf_constrained:
        if len(split_constraints) != 1:
            raise Error("split_constraints holds the fit's one TSplitConstraints")
        check_split_constraints_fit(
            split_constraints[0], len(fold_counts), grow_policy,
            score_function, objective, approx_dim, leaf_estimation_method,
            leaf_estimation_iterations,
        )
        leaf_cons_alpha = split_constraints[0].reg_alpha
        leaf_cons_delta = split_constraints[0].max_delta_step
        if split_constraints[0].draw_only():
            # (lane w1074) rsm below 1 alone: the search draws features per
            # leaf and nothing bounds a leaf's value, so the leaves are this
            # loss's own estimate, on every loss the policy grows
            leaf_constrained = False
        if rows_rule:
            if draws_counted:
                raise Error("the bounded search of HistGradientBoosting runs without a bootstrap")
            # a loss of solved leaves takes its percentiles whatever the
            # bounds, as scikit-learn's `_update_leaves_values`
            leaf_constrained = not leaf_is_solved(leaf_estimation_method)
    if non_symmetric:
        if grow_policy != GROW_DEPTHWISE and grow_policy != GROW_LOSSGUIDE:
            raise Error(
                "grow_policy " + String(grow_policy) + " is not"
                " SymmetricTree, Depthwise or Lossguide; Region is not"
                " implemented"
            )
        if use_pointwise_searcher:
            # `TDocParallelObliviousTreeSearcher` grows OBLIVIOUS trees and
            # nothing else: their non-symmetric trainers are
            # `TGpuTrainer<TPointwiseTargetsImpl, TNonSymmetricTree>`
            # through `train_template_pointwise_greedy_subsets_searcher.h`
            # (`pointwise_non_symmetric.cpp:5`), never the doc-parallel
            # oblivious searcher. Refused by name rather than silently
            # growing a symmetric tree under a non-symmetric name, through
            # the one body both columns call
            pointwise_policy_check(use_pointwise_searcher, grow_policy)
        if (
            objective == OBJECTIVE_MULTICLASS
            or objective == OBJECTIVE_MULTICLASS_OVA
            or objective == OBJECTIVE_MULTIRMSE
        ):
            # MultiRMSE is registered beside them, the same way
            # (`multiclass.cpp:13`).
            #
            # their GPU trainer registry has NO (MultiClass, Depthwise) or
            # (MultiClass, Lossguide) entry -- `multiclass.cpp:5-14`
            # registers the multiclass targets at the default grow policy
            # only -- so `TGpuTrainerFactory::Has` fails with "optimization
            # scheme is not supported for GPU learning" (`train.cpp:279`).
            raise Error(
                "Error: optimization scheme is not supported for GPU learning"
                " Loss=MultiClass;OptimizationScheme="
                + grow_policy_name(grow_policy)
                + "; pass grow_policy='SymmetricTree'"
            )
    # `catboost_options.cpp:993-1001`: every policy but Lossguide pins
    # MaxLeaves to `1 << MaxDepth`; -1 here is their IsDefault() arm
    var ns_max_leaves = max_leaves
    if grow_policy != GROW_LOSSGUIDE:
        if max_leaves >= 0 and max_leaves != (1 << max_depth):
            raise Error(
                "max_leaves option works only with lossguide tree growing;"
                " for "
                + grow_policy_name(grow_policy)
                + " it is 1 << depth == " + String(1 << max_depth)
                + ", got " + String(max_leaves)
            )
        ns_max_leaves = 1 << max_depth
    elif ns_max_leaves < 0:
        # their constructed default, `MaxLeaves("max_leaves", 31)`
        # (`oblivious_tree_options.cpp:24`), which only Lossguide keeps
        ns_max_leaves = 31
    if non_symmetric and ns_max_leaves < 2:
        raise Error(
            "max_leaves must be at least 2 under "
            + grow_policy_name(grow_policy) + ", got "
            + String(ns_max_leaves)
        )
    if non_symmetric and min_data_in_leaf < 0:
        raise Error(
            "min_data_in_leaf must be non-negative, got "
            + String(min_data_in_leaf)
        )

    # their `cursor`: the running prediction for every row. With
    # `boost_from_average` false, `cursors->StartingPoint` is unset and
    # `CreateCursors` writes `TVector<float> start(sampleCount, 0.0)`
    # (`doc_parallel_boosting.h:180-186`); with it TRUE (IMPLEMENTED
    # 2026-08-22), `StartingPoint = NCB::CalcOptimumConstApprox(loss,
    # target, weights)` (`:174-182`) and every cursor plane is written
    # with `const float value = (*cursors->StartingPoint)[dim]` -- the
    # double narrowed to float32 exactly once, here as there. The same
    # value goes on the model as its bias
    # (`modelToExport.SetBias(cursors->StartingPoint)`, `:434`).
    var starting_approx = Float64(0.0)
    if boost_from_average:
        if objective == OBJECTIVE_MULTIRMSE:
            # THEIR LIST HAS MultiRMSE (`catboost_options.cpp:705-709`) and
            # their `CalcOptimumConstApprox` gives it a per-dimension start
            # (`optimal_const_for_loss.h:230-239`): each target plane's
            # weighted mean. (lane w1089: served; the model holds one start
            # a column since lane w707b, `TAdditiveModel.bias_rest`)
            model.set_starts(
                target_starts_device(
                    ctx, targets, weights, has_weights, n_rows, approx_dim
                )
            )
            starting_approx = model.bias
        elif objective == OBJECTIVE_MULTICLASS:
            # (lane w707b) the log of each class's share, one starting
            # point an output column: scikit-learn's prior start. CatBoost's
            # list has no MultiClass
            model.set_starts(
                class_starts_device(
                    ctx, targets, weights, has_weights, n_rows, num_classes
                )
            )
            starting_approx = model.bias
        elif approx_dim != 1:
            raise Error(
                "boost_from_average starts MultiClass and the losses of one"
                " output here"
            )
        else:
            # on the device: the targets and weights stay put, every row sum
            # is a fixed-order grid fold (gbdt/metrics/optimal_const_device.
            # mojo, cpu-gpu-cleanup t-gbdt; was a download and a host loop)
            starting_approx = optimum_const_approx_device(
                ctx, objective, targets, weights, has_weights, n_rows,
                Float64(estimator_alpha), leaf_estimation_method,
            )
            # their `modelToExport.SetBias` (`:434`), set here so an early
            # stop or a raise mid-fit cannot produce a seeded-cursor model
            # that forgot to say so.
            model.bias = starting_approx
    # columns 1, 2, ... of a MultiClass start; empty for every other fit
    var start_rest = model.bias_rest.copy()
    var cursor = ctx.enqueue_create_buffer[DType.float32](
        approx_dim * n_rows
    )
    # every plane, not only the first
    seed_cursor(ctx, cursor, starting_approx, start_rest, n_rows, approx_dim)
    if warm:
        # lane w707: the kept model's bias and trees, on the device
        if len(perm_cindexes) > 1 or len(tree_ctr) > 0 or random_strength != Float32(0.0):
            raise Error(
                "a warm start continues a fit of numeric columns at one"
                " permutation without random_strength"
            )
        model.bias = warm.value().kept.bias
        model.bias_rest = warm.value().kept.bias_rest.copy()
        predict(
            warm.value().kept, ctx, n_rows, fold_counts, cindex, cursor,
            one_hot,
        )

    # ---- the permutations -------------------------------------------
    #
    # `cursors->Cursors.resize(PermutationsCount())`
    # (`doc_parallel_boosting.h:141`), all written to the same starting
    # value (`:180-186`). `cursor` above IS the estimation permutation's
    # and keeps its own variable, so a one-permutation fit runs the code
    # it ran before this block existed, to the bit.
    var perm_count = len(perm_cindexes)
    if perm_count == 0:
        perm_count = 1
    var est_p = est_permutation
    if est_p == -1:
        est_p = perm_count - 1
    if est_p < 0 or est_p >= perm_count:
        raise Error(
            "est_permutation " + String(est_p) + " is outside the "
            + String(perm_count) + " permutations given"
        )
    #: one cursor per permutation, in permutation order.
    #: `cursors[est_p]` IS `cursor` -- `DeviceBuffer.copy()` copies the
    #: handle, not the bytes, so the two names are the same memory and a
    #: write through either is seen by both. That is what keeps the
    #: one-permutation path identical: it allocates one cursor, memsets it
    #: once, and every kernel below writes the same buffer it always did.
    var cursors = List[DeviceBuffer[DType.float32]]()
    for p in range(perm_count):
        if p == est_p:
            cursors.append(cursor.copy())
        else:
            var c = ctx.enqueue_create_buffer[DType.float32](
                approx_dim * n_rows
            )
            # `cursors->Cursors[i]`, ALL written to the same starting
            # value (`doc_parallel_boosting.h:180-186`)
            seed_cursor(ctx, c, starting_approx, start_rest, n_rows, approx_dim)
            cursors.append(c^)

    # tree CTRs: every permutation's index as a handle, in permutation
    # order, and the level state the trees share (empty lists otherwise)
    var tree_cindexes = List[DeviceBuffer[DType.uint32]]()
    var tree_states = List[TSynchronizedSymmetricLevelState]()
    if len(tree_ctr) == 1:
        # driver-loop: over the permutations
        for p in range(perm_count):
            if p == est_p or len(perm_cindexes) == 0:
                tree_cindexes.append(cindex.copy())
            else:
                tree_cindexes.append(perm_cindexes[p].copy())

    # their der/der2 buffers, in the two-plane layout the histogram kernels
    # already read. See the DEVIATION BLOCK in `pointwise_targets.mojo`.
    var stats = ctx.enqueue_create_buffer[DType.float32](
        (stat_count + 1 if draws_counted or rows_rule else stat_count) * n_rows
    )

    # growth permutes this, so it is reseeded to the identity every
    # iteration exactly as their per-iteration dataset view is -- ON THE
    # DEVICE, their `MakeSequence` (`fill.cu:47`). This used to upload a
    # host-built identity, 3.2 MB of H2D per tree at 800k rows.
    var row_index = ctx.enqueue_create_buffer[DType.uint32](n_rows)

    # their `functionValue`: ONE float, accumulated by `pointwise_target_kernel`'s block
    # reduce + atomicAdd (`pointwise_targets.cu:309-317`). This replaces a
    # HOST loop over every row per iteration (~5 ms/tree at 800k), which
    # the reference never does.
    var fv = ctx.enqueue_create_buffer[DType.float32](1)
    var h_fv = ctx.enqueue_create_host_buffer[DType.float32](1)
    # per-block partials for `pointwise_target_kernel`'s reduces, folded in one fixed
    # order by `deterministic_sum_lanes_kernel`: the float-atomic combine
    # they use made same-seed fits differ in the last bits of
    # `fixed_scale` (bootstrap_check caught it, 2026-08-21)
    var mse_blocks = (n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    # MultiClass launches at `multilogit_blocks`, which is the same 256
    # threads x 1 element shape today; sized from the max so the partials
    # buffers stay right if either constant ever moves.
    var part_blocks = mse_blocks
    if multilogit_blocks(n_rows) > part_blocks:
        part_blocks = multilogit_blocks(n_rows)
    # PairLogit's value partials are per 256 PAIRS (`pair_logit.mojo`)
    if objective == OBJECTIVE_PAIR_LOGIT and pair_blocks(len(pair_winners)) > part_blocks:
        part_blocks = pair_blocks(len(pair_winners))
    comptime if PAIRLOGIT_GROUP_FUSED:
        # the group layout (`pair_logit_group.mojo`): one value partial and
        # two magnitudes per GROUP
        if objective == OBJECTIVE_PAIR_LOGIT and len(group_sizes) > part_blocks:
            part_blocks = len(group_sizes)
    var fv_part = ctx.enqueue_create_buffer[DType.float32](part_blocks)
    var mag_part = ctx.enqueue_create_buffer[DType.float32](
        2 * part_blocks
    )

    # ---- the QUERYWISE target (QueryRMSE) ----
    # `TQuerywiseTargetsImpl` (`targets/querywise_targets_impl.h`) over the
    # doc-parallel grouping (`gpu_data/samples_grouping_gpu.h`). This
    # implementation carries it on either SymmetricTree searcher at one
    # permutation with no held-out set; every other arm refuses it by name.
    var is_querywise = objective == OBJECTIVE_QUERY_RMSE
    var query_buffers = Optional[QuerywiseTargetBuffers]()
    if is_querywise:
        if non_symmetric or perm_count > 1:
            raise Error(
                "QueryRMSE is implemented for a SymmetricTree"
                " searcher at one permutation; this fit asked"
                " for another arm"
            )
        query_buffers = Optional(
            make_querywise_target_buffers(
                ctx, group_sizes, n_rows, targets, weights, has_weights
            )
        )
    # ---- the PAIRWISE-DERIVATIVE querywise target (PairLogit) ----
    # `TQuerywiseTargetsImpl`'s `InitPairLogit` arm over the pairs
    # (`gbdt/targets/kernel/pair_logit.mojo`), on the same arm as QueryRMSE.
    # The caller already replaced `weights` with the per-row pair weights.
    var is_pair_logit = objective == OBJECTIVE_PAIR_LOGIT
    var pair_buffers = Optional[PairwiseTargetBuffers]()
    var loss_norm = Float64(n_rows)
    if is_pair_logit:
        if non_symmetric or perm_count > 1:
            raise Error(
                "PairLogit is implemented for a SymmetricTree"
                " searcher at one permutation; this fit asked"
                " for another arm"
            )
        comptime if PAIRLOGIT_GROUP_FUSED:
            if len(pair_winners) == 0:
                # generated pairs: the group layout, enumerated on the device
                # from the grades, no pair list (`pair_logit_group.mojo`);
                # `train` left the sample weights in `weights` for it
                pair_buffers = Optional(
                    make_pairwise_group_buffers(
                        ctx, group_sizes, n_rows, targets, weights
                    )
                )
            else:
                pair_buffers = Optional(
                    make_pairwise_target_buffers(
                        ctx, pair_winners, pair_losers, pair_weights, n_rows
                    )
                )
        else:
            pair_buffers = Optional(
                make_pairwise_target_buffers(
                    ctx, pair_winners, pair_losers, pair_weights, n_rows
                )
            )
        # `ComputeStats`' PairLogit weight (`querywise_targets_impl.h:98-101`)
        loss_norm = pair_buffers.value().pairs_total_weight
    # ---- the SAMPLED-PERMUTATION querywise target (YetiRank) ----
    # `TQuerywiseTargetsImpl`'s `InitYetiRank` arm
    # (`gbdt/targets/kernel/yeti_rank.mojo`), on the same arm as QueryRMSE,
    # at the reference's loss defaults (permutations 10, decay 0.85,
    # `loss_description.cpp:181-193`).
    var rank = Optional[DeviceRankingFit]()
    if uses_grouped_rank_workspace(objective):
        if objective == OBJECTIVE_QUERY_SOFTMAX and (non_symmetric or (test.__bool__() and test.value().n_rows > 0)):
            raise Error("QuerySoftMax requires a numeric SymmetricTree without eval_set")
        if perm_count > 1:
            raise Error("grouped ranking requires one query-preserving permutation")
        if not ranking_layout.__bool__():
            # Native callers can enter fit_with_test directly.
            ranking_layout = Optional(device_group_layout[True](
                ctx, group_sizes, n_rows, "group_id: group ", "group_id: the group sizes cover ",
            ))
        rank = Optional(DeviceRankingFit(ctx, ranking_layout.take(), n_rows))
    var is_yeti_rank = objective == OBJECTIVE_YETI_RANK
    var yeti_buffers = Optional[YetiRankTargetBuffers]()
    # ================= DEVIATION: the YetiRank draw stream =================
    # The reference draws each derivative call's seed with
    # `GetRandom().NextUniformL()` from the one `TGpuAwareRandom` the whole fit
    # shares with the base iteration seed and the searcher's score seeds
    # (`querywise_targets_impl.h:213-229`). This implementation already keeps
    # those streams apart (DEVIATION 139), so YetiRank gets a stream of its
    # own, `TRandom(random_seed ^ "YETIRANK")`: per tree, one draw for the
    # search pass, then one that seeds the tree's estimation stream (one draw
    # per evaluation, `pointwise_oracle.mojo`). The host fit
    # (`gbdt/host/gbdt_oracle_losses.mojo`) draws in the same order. The GPU
    # reference's bits cannot be reproduced; both columns here agree.
    # ======================================================================
    var yeti_rand = TRandom(random_seed ^ UInt64(0x5945544952414E4B))
    if is_yeti_rank:
        if non_symmetric or perm_count > 1:
            raise Error(
                "YetiRank is implemented for a SymmetricTree"
                " searcher at one permutation; this fit asked"
                " for another arm"
            )
        yeti_buffers = Optional(
            make_yeti_rank_target_buffers(
                ctx, group_sizes, n_rows, targets, weights, has_weights,
                10, Float32(0.85),
            )
        )
    # The pointwise searcher here returns a structure, then the native
    # grouped oracle estimates its leaves. CatBoost Simple instead retains
    # the BOOTSTRAPPED search-stat leaves; routing it through the oracle
    # would silently change the algorithm. Keep that new combination
    # explicitly unavailable until those search leaves are carried through.
    querywise_pointwise_leaf_check(
        use_pointwise_searcher, is_querywise or is_pair_logit or is_yeti_rank or rank.__bool__(), leaf_estimation_method
    )
    if not (is_querywise or is_pair_logit or is_yeti_rank or rank.__bool__()) and (
        len(group_sizes) > 0 or len(pair_winners) > 0
    ):
        raise Error(
            "fit_with_test: group_sizes and pairs are read by the QueryRMSE,"
            " PairLogit and YetiRank objectives only, got objective "
            + String(objective)
        )

    # THE FIXED-POINT BOUND, for every build whose histogram quantizes: the
    # IDENTICAL flush, and the Apple column's `HIST_SMEM_SHARED2_I32`
    # shared-memory accumulation, which quantizes at `fixed_scale` even
    # under FAST (`hist_smem_mode_for` in `checks/kernel_matrix.mojo`).
    # The scale must be bounded by `sum over all rows of abs(plane)`, and
    # the two plane magnitudes are computed ON THE DEVICE by `pointwise_target_kernel`'s
    # magnitude reduce -- the same block-reduce-plus-one-atomicAdd shape as
    # its `functionValue` -- into TWO scalars read back below. This replaces
    # a full-stats readback (6.4 MB at 800k rows) plus a `2 * n_rows` host
    # loop per tree. A build that quantizes nothing (NVIDIA and 32-lane AMD
    # FAST, whose hist_2 arm keeps CatBoost's warp-private float design)
    # skips the launch flag, the copy and the sync at comptime. A 64-lane
    # column's FAST build quantizes: its one-byte blocks route through the
    # fused 8-bit fixed-point kernel (`greedy_one_byte_fixed_for`,
    # DEVIATION 1906), so it needs the bound exactly as the Apple column
    # does -- an unbounded scale here is the WHY THIS EXISTS failure below.
    comptime _flush_fixed = deterministic_flush_for[
        TARGET_COLUMN, PIN_DETERMINISM
    ]()
    comptime _one_byte_fixed = greedy_one_byte_fixed_for[
        TARGET_COLUMN, HIST_BUILD_MODE == NUMERIC_IDENTICAL
    ]()
    comptime _needs_magnitudes = (
        _flush_fixed or HIST2_SMEM_IS_I32 or _one_byte_fixed
    )
    var mags = ctx.enqueue_create_buffer[DType.float32](2)

    # their `TGpuAwareRandom::GetGpuSeeds`: the per-thread RNG state of
    # the whole fit, created once and advanced in place by every draw
    # (`gbdt/gpu_util/kernel/bootstrap.mojo`). One dummy word when
    # bootstrap is off.
    # `bootstrap_type` is the real switch; `bootstrap_bayesian` predates
    # it and stays as the shorthand every existing caller and check
    # passes. `-1` means "take the bool", so no caller changes meaning.
    var boot_kind = bootstrap_type
    var boot_param = bootstrap_param
    if boot_kind < 0:
        boot_kind = (
            BOOTSTRAP_KERNEL_BAYESIAN if bootstrap_bayesian else -1
        )
        boot_param = bagging_temperature
    var bootstrap_on = boot_kind >= 0
    # Querywise targets form full-query gradients before this row bootstrap.
    # CatBoost's greedy searcher uses the same samples mapping and multiplies
    # both planes in querywise_targets_impl.h::StochasticDer (162-188).

    var boot_seeds: DeviceBuffer[DType.uint64]
    if bootstrap_on:
        boot_seeds = create_bootstrap_seeds(ctx, random_seed)
        if warm:
            if boot_kind != BOOTSTRAP_KERNEL_BERNOULLI:
                raise Error("a warm start continues the Bernoulli bootstrap only")
            launch_bootstrap_skip(ctx, boot_seeds, n_rows, warm.value().stages)
        if draws_counted:
            boot_kind += BOOTSTRAP_KEEP_DRAWS  # the same draws, kept a row
    else:
        boot_seeds = ctx.enqueue_create_buffer[DType.uint64](1)
    var boot_mag_part = ctx.enqueue_create_buffer[DType.float32](
        2 * bootstrap_grid_blocks(n_rows)
    )

    # ONE device query for the estimator's reduces: `get_attribute` costs
    # 1.26 ms on this Metal device and their `SMCount()` is a cached static.
    # their `weak->NeedEstimation()` (`greedy_subsets_searcher.h:67-69`)
    # is `LeavesEstimationMethod != Simple`; DEVIATION 64 in the docstring
    # is the one subtraction from it, and it is conditioned on the
    # iteration count as well as on the objective.
    var need_estimation = leaf_estimation_method != LEAF_ESTIMATION_SIMPLE
    if (
        objective == OBJECTIVE_RMSE
        and leaf_estimation_method == LEAF_ESTIMATION_NEWTON
        and leaf_estimation_iterations == 1
    ):
        need_estimation = False
        # ...AND ONLY AT ONE PERMUTATION. DEVIATION 64 rests on the
        # searcher's leaf being the same number a Newton step from zero
        # gives, which it is -- for the rows the searcher partitioned. The
        # other permutations partition the same tree differently, so their
        # leaves are different numbers and there is nothing to reuse.
        if perm_count > 1:
            need_estimation = True
    comptime if monotone:
        # (lane w1089d) the searcher's own leaves are not projected onto the
        # constraint: every tree's leaves come from the walk
        if leaf_estimation_method == LEAF_ESTIMATION_SIMPLE or leaf_is_solved(leaf_estimation_method):
            raise Error(
                "monotone_constraints with grow_policy SymmetricTree require"
                " leaf_estimation_method Newton or Gradient"
            )
        need_estimation = True
    var est_sm = -1
    # `use_pointwise_searcher` ALSO needs it, and that is DEVIATION 64
    # meeting DEVIATION 104. Item 64 skips estimation for RMSE + Newton at
    # one iteration and one permutation, because the GREEDY searcher's leaf
    # already IS the Newton step. `TDocParallelObliviousTreeSearcher`
    # returns the STRUCTURE ONLY -- theirs calls a separate
    # `ReadAndEstimateLeaves` -- so the pointwise arm has no leaf to reuse
    # and must run the estimator whatever item 64 says. Leaving `est_sm` at
    # -1 hands the estimator's reduce an invalid block count.
    # ...and the NON-SYMMETRIC arm too, for the same reason as the pointwise
    # one: `fit_non_symmetric_tree` returns the searcher's own leaf values
    # but never applies them, so the estimator runs on every tree whatever
    # DEVIATION 64 says (the numbers coincide for RMSE by its derivation).
    if need_estimation or use_pointwise_searcher or non_symmetric:
        est_sm = device_multiprocessor_count(ctx)
    # the `random_strength` reduces are machine-sized like every strided
    # grid of theirs, and neither of the two conditions above implies the
    # option is set.
    var noise_sm = est_sm
    if random_strength != Float32(0.0) and noise_sm <= 0:
        noise_sm = device_multiprocessor_count(ctx)
    # their `TGpuAwareRandom` for the fit, the one both searchers draw
    # their per-level `GlobalSeed` from (`oblivious_tree_doc_parallel_
    # structure_searcher.cpp:15`, `greedy_search_helper.h:15`). One draw
    # per TREE here; see DEVIATION 139.
    var noise_rand = TRandom(random_seed)

    var losses = List[Float64]()
    var test_losses = List[Float64]()
    # `CreateOverfittingDetector(options, maxIsOptimal, hasTest)`
    # (`overfitting_detector.cpp:205-207`). EVERY loss this implementation trains is
    # MINIMIZED, so `maxIsOptimal` is False; a detector built without a
    # test set is inert whatever was asked (`:122-124`).
    var has_test = test.__bool__() and test.value().n_rows > 0
    if has_test:
        # their `CreateCursors` seeds the TEST cursor with the same
        # `StartingPoint` (the CB_ENSURE at `:174-182` names
        # TestDataProvider precisely because the seed reaches it)
        ref t_arm = test.value()
        # Device allocations are uninitialized. Without average boosting the
        # starting point is zero, not the previous occupant of this buffer.
        seed_cursor(
            ctx, t_arm.cursor, starting_approx, start_rest, t_arm.n_rows,
            approx_dim,
        )
        if warm:
            warm_test_cursor(ctx, warm.value(), fold_counts, one_hot, test.value())
    var detector = make_overfitting_detector(
        od_type, False, od_pvalue, od_wait, has_test
    )
    if warm:
        detector.replay_kept(warm.value().test_losses)
        for _ in range(warm.value().stages):  # driver-loop: over the kept trees' searcher seeds (one serial RNG draw each)
            _ = noise_rand.next_uniform_l()
    if od_type != OD_NONE and not has_test:
        raise Error(
            "od_type is set but there is no held-out set. Stopping on the"
            " learn loss would stop on a curve that falls almost by"
            " construction. Pass an eval set or od_type=None."
        )
    # lane w1068: HistGradientBoosting scores its starting point too, before
    # the first tree (scikit-learn's `_check_early_stopping_loss` ahead of its
    # loop): a cold fit's two curves begin with it. `kept_from`: the tree
    # count a stage's gradient pass must exceed for its loss to be kept, 1
    # for every other fit (the starting point's is dropped)
    var kept_from = 1
    if detector.scores_start() and not warm:
        kept_from = 0
        var start_loss = _test_loss(
            ctx, test.value(), objective, num_classes, alpha, logloss_border,
            approx_dim,
        )
        test_losses.append(start_loss)
        detector.add_start(start_loss)
    var stopped_early = False
    # the SAME layout the searcher uses; the test rows were quantized
    # against the same borders, so the same feature offsets apply
    var layout_for_test = build_layout(fold_counts, one_hot)
    var not_pd_blocks = 0
    var not_pd_total = 0
    # their `TVector<TResultModel>* result`, the ensemble being built

    # THE POOL OF ONE, see `TTreeWorkspace`: the tree planes are the FIT's,

    # not the tree's, so growing tree 2 allocates nothing.

    var ws = List[TTreeWorkspace]()
    # the pointwise arm's pool of one (DEVIATION 143), same span: the FIT's
    var pw_pool = List[PointwiseTreeWorkspace]()
    # the non-symmetric arm's per-leaf pool (`TDepthwiseWorkspace`), same
    # span; `fit_non_symmetric_tree` re-keys it on the shape and reuses it
    var dws = List[TDepthwiseWorkspace]()
    # (lane w1074b) rsm below 1 on SYMMETRIC trees: one draw of features a
    # level, which the level's score launch reads as its skip bytes
    # (`greedy_subsets_searcher/level_draw_device.mojo`). Built once, by such
    # a fit only. (lane w1074c) `level_draws` is this function's compile-time
    # parameter: `train` picks the instantiation once per fit, so the trees
    # of every other fit test nothing of it (a local Bool, read once per
    # tree, stood here). One test a fit keeps the two in step.
    var level_draw = List[TLevelDrawWorkspace]()
    var level_fit = (
        not non_symmetric and len(split_constraints) == 1
        and split_constraints[0].draws()
    )
    # the draw's share and seed: rsm's, or every feature where a fit with
    # feature combinations is here for its trees' own draw
    # (`feature_fraction`, lane w1089b)
    var level_rsm = 1.0
    var level_seed = UInt64(0)
    if level_fit:
        level_rsm = split_constraints[0].rsm
        level_seed = split_constraints[0].draw_seed
    elif feature_fraction < 1 and len(tree_ctr) == 1:
        level_fit = True
    comptime if level_draws:
        if not level_fit:
            raise Error(
                "fit_with_test: the instantiation that draws features a"
                " level was taken for a fit of other trees or without rsm"
                " below 1 (an internal bookkeeping fault; please report it)"
            )
        if len(tree_ctr) == 1:
            # (lane w1074c) feature combinations: the level-synchronized
            # driver draws at each level, among that level's candidates
            # (`TCombinationLevelDraw`, over the fit's pinned layout)
            if len(tree_ctr[0].level_draw) == 0:
                var combination_draw = TCombinationLevelDraw(
                    tree_ctr[0].layout, level_rsm, level_seed,
                )
                tree_ctr[0].level_draw.append(combination_draw^)
        elif not use_pointwise_searcher:
            # the greedy searcher's rows; the pointwise searcher holds its
            # levels' tables in its own score calcer
            # (`pointwise_scores_calcer.mojo` `stage_level_draws`)
            level_draw.append(
                TLevelDrawWorkspace(
                    ctx, len(fold_counts), level_rsm, level_seed, max_depth,
                    layout_for_test.hist_cells,
                )
            )
    else:
        if level_fit:
            raise Error(
                "fit_with_test: a fit of symmetric trees with rsm below 1"
                " runs the instantiation that draws features a level (an"
                " internal bookkeeping fault; please report it)"
            )
    # (lane w1089d) monotone constraints on symmetric trees: the fit's cell
    # signs, the search's scratch and the estimate's
    # (`greedy_subsets_searcher/isotonic_device.mojo`). Built once, by such a
    # fit only; an empty list for every other.
    var iso_fit = List[TIsotonicWorkspace]()
    # (lane w1089e) CatBoost's model shrink of such a fit (`isotonic_body`
    # rule 5): the factor, resolved once per fit; 1 and unread for every other
    var iso_shrink = Float64(1.0)
    comptime if monotone:
        iso_shrink = iso_model_shrink(learning_rate)
        iso_fit.append(
            TIsotonicWorkspace(
                ctx, split_constraints[0].monotone, max_depth,
                layout_for_test.hist_cells,
                # ((lane w1089g) the pointwise searcher scores through its own
                # scratch, `pw_iso` below: one block of this one's)
                1 if use_pointwise_searcher
                else sym_argmax_blocks_for(layout_for_test.hist_cells),
            )
        )
    # the ESTIMATOR's pool (DEVIATION 1890), same span: every
    # `_estimate_and_apply` task of every permutation of every tree reuses
    # one set of gather/staging buffers, keyed by (n_rows, approx_dim) with
    # a leaf-count capacity
    var est_ws = List[TEstimationWorkspace]()
    # TOMBSTONE: MOJOLEARN_SYM_DERIV_FUSED (DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1 (the
    # prefetch carry); code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_SYM_DERIV_FUSED.patch.
    # DEVIATION 2551: the non-symmetric estimator's device partition, the
    # FIT's pool of one (empty and never touched on the default side)
    var leaf_parts = List[DeviceLeafPartitioner]()
    # CTR_PERM_BATCH: one partitioner and one estimation workspace per
    # permutation (every task's buffers live at once), and the arena the
    # batched path carves them from. Empty when the arm is compiled out.
    var perm_leaf_parts = List[DeviceLeafPartitioner]()
    # TOMBSTONE: MOJOLEARN_TREES_CTR_SORTFREE_SUMS (DELETE-ARM, IDENTICAL sort-free CTR leaf sums, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 8cc12e71fe.
    # Restore: git apply experiments/removed/MOJOLEARN_TREES_CTR_SORTFREE_SUMS.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
    var perm_est_ws = List[List[TEstimationWorkspace]]()
    var perm_arena = BufferArena()
    # FAST Depthwise and Lossguide fits otherwise download and counting-sort
    # every row, then upload the same stable row order once per
    # tree/permutation. The existing device partitioner produces identical
    # integer partitions and is already the IDENTICAL default. Symmetric
    # routing is unchanged (its learn permutation keeps the searcher's own
    # partition).
    # (cpu-gpu-cleanup t-gbdt: the host-partition A/B define is gone;
    # `partition_from_bins` itself now partitions on the device, so the
    # flag only picks the fit's pooled partitioner over a per-call one.)
    var device_leaf_partition = DEVICE_LEAF_PARTITION or (
        HIST_BUILD_MODE == NUMERIC_FAST
        and (grow_policy == GROW_DEPTHWISE or grow_policy == GROW_LOSSGUIDE)
    )

    # `secondDerAsWeights = IsSecondOrderScoreFunction(scoreFunction)`.
    # BOTH their searchers key the stat planes' content on it -- the greedy
    # arm through `ComputeTarget` -> `StochasticDer`
    # (`greedy_search_helper.cpp:286-296`), the doc-parallel arm through
    # `NewtonAtZero` vs `GradientAtZero`
    # (`oblivious_tree_doc_parallel_structure_searcher.cpp:195-207`) -- and
    # both arms here read the ONE stats buffer the launch below fills, so
    # this is the one place the flag applies.
    var second_order = is_second_order_score_function(score_function)
    if second_order and (
        objective == OBJECTIVE_MULTICLASS
        or objective == OBJECTIVE_MULTICLASS_OVA
        or objective == OBJECTIVE_MULTIRMSE
    ):
        # their `CB_ENSURE(!secondDerAsWeights, ...)`
        # (`multiclass_targets.cpp:27`), raised at fit entry rather than
        # inside the first tree's der launch -- same first observable
        # effect, no half-grown tree.
        raise Error(
            "MultiClass loss doesn't support second derivatives in tree"
            " structure search currently; pass score_function='Cosine'"
            " or 'L2'"
        )

    # one stage clock per fit -- env read ONCE (MOJOLEARN_STAGE_TIMES=1);
    # the identity trace arrives from the caller so border records and
    # tree records share one seq space.
    var stage_times = StageTimes()

    # Independent portable stream; does not consume bootstrap/noise RNG draws.
    var feature_random = Optional[TRandom]()
    var feature_projection = Optional[FeatureProjectionWorkspace]()
    if feature_fraction < 1:
        feature_random = TRandom(random_seed ^ UInt64(0x4645415455524553))
        if ff_projects:
            feature_projection = FeatureProjectionWorkspace(ctx,n_rows,layout_for_test)
        if warm:
            for _ in range(warm.value().stages):  # driver-loop: over the kept trees' feature samples (one serial RNG chain)
                _ = sample_tree_folds(fold_counts, feature_fraction, feature_random.value(), feature_source)
    # DEVIATION 2552: host stamps over the boosting loop, the sites the
    # DEVIATION 2510 tables left unstamped (MOJOLEARN_STAGE_TIMES=1 only,
    # `stop_host`, NO drain added). Queued device work is charged to the
    # stage that next drains, so read a row as "host time until this
    # stage's own drain returned". Disjoint stages; `other` is the rest.
    var loop_times = HostStageTimes()
    var t_loop = loop_times.start()
    # lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): the structure of the
    # tree whose estimation tail is still queued (settled after the next
    # tree's search, or after the loop)
    var deferred_splits = List[TBinarySplit]()
    var has_deferred_tree = False
    # TOMBSTONE: MOJOLEARN_EST_SHRINK_FUSED (DROPPED-inconclusive) deleted 2026-10-09 on lane/owed-deletions-D1 (the
    # fused next-tree derivative pass); code recoverable at b639a2bd2. Restore: git apply experiments/removed/MOJOLEARN_EST_SHRINK_FUSED.patch.
    # lane t2-trees-on-executor: a `sym_device_rounds_eligible` fit runs every
    # round as one executor loop (`fit_sym_rounds_on_device`, the block above
    # it) and the host loop below runs zero iterations; every other fit takes
    # the host loop as before.
    var device_rounds = sym_device_rounds_eligible(
        use_pointwise_searcher, non_symmetric, perm_count,
        feature_fraction < 1, random_strength, trace.enabled, objective,
        leaf_estimation_method, approx_dim, not device_plan.single(),
        n_estimators, need_estimation, len(tree_ctr) == 1,
    # a scikit-learn stopping rule is the host detector's only (lane w520-s4a), and so is one a warm fit replayed
    ) and not detector.is_sklearn() and detector.seen == 0
    comptime if level_draws:
        # (lane w1074b) a fit that draws features a level stages each tree's
        # rows from the host, as a sampled layout is: the host loop's
        device_rounds = False
    # (lane w1089e) the device tables of a fit with model_size_reg, one entry
    # each, built by the `size_reg` instantiation below; empty for every
    # other fit
    var size_dev_levels = List[DeviceBuffer[DType.float32]]()
    var size_dev_keys = List[DeviceBuffer[DType.int32]]()
    # (lane w1089g) the pointwise searcher's, one entry of such a fit
    var pw_sized = List[TSizedSearch]()
    comptime if monotone:
        # (lane w1089d) a fit with monotone constraints on symmetric trees
        # stages each tree's cell signs and leaf order from the host: the
        # host loop's
        device_rounds = False
    comptime if size_reg:
        # (lane w1089d) a fit with model_size_reg stages each tree's column
        # weights from the host and marks the grown tree's splits there: the
        # host loop's. What the instantiation does not carry was refused by
        # the fit's admission (`TSplitConstraints.check_sized_fit`).
        device_rounds = False
        if (
            len(size_state) != 1
            # ((lane w1089h) a leafwise fit comes with nothing of the other
            # split constraints)
            or (non_symmetric and (len(split_constraints) != 0 or monotone or level_draws or approx_dim != 1))
            or (use_pointwise_searcher and pw_dims > 0)
            or size_state[0].n_columns != len(fold_counts)
        ):
            raise Error(
                "fit_with_test: the instantiation of model_size_reg was taken"
                " for another fit (an internal bookkeeping fault; please"
                " report it)"
            )
        if non_symmetric:
            # (lane w1089h) Depthwise and Lossguide: each tree's search holds
            # a copy of the state and stages a row a round (`TSizedLeaves`)
            size_state[0].raise_leafwise(fold_counts)
        elif use_pointwise_searcher:
            # (lane w1089g) the pointwise searcher weighs its levels itself
            # (`gbdt/methods/size_reg_search.mojo`) and marks its trees'
            # splits; it mints no feature combinations
            pw_sized.append(TSizedSearch(ctx, size_state.pop(), max_depth, True))
        elif len(tree_ctr) == 1:
            # (lane w1089f) feature combinations: the level-synchronized
            # driver holds each level's winner on the host and lays its own
            # rows (`run_tree_ctr_tree[.., True]`): the state lives with the
            # fit's combinations and the two tables below are not made
            tree_ctr[0].take_size_state(ctx, size_state.pop())
        else:
            # (lane w1089e) the fit's two device tables (`gbdt/methods/
            # model_size_reg.mojo`, THE LEVELS OF A TREE): the columns' keys,
            # copied once here (the loop's first drain settles the copy; the
            # host words are the state's, kept for the fit), and the rows of
            # the tree being grown, which each tree's search copies
            size_dev_levels.append(
                ctx.enqueue_create_buffer[DType.float32](
                    max(1, max_depth * len(fold_counts))
                )
            )
            size_dev_keys.append(
                ctx.enqueue_create_buffer[DType.int32](max(1, len(fold_counts)))
            )
            if len(fold_counts) > 0:
                var size_keys_target = size_dev_keys[0].copy()
                ctx.enqueue_copy(
                    dst_buf=size_keys_target,
                    src_ptr=size_state[0].column_key.unsafe_ptr(),
                )
    # (lane w1089g) monotone constraints with the pointwise searcher: its
    # signs and scratch, and the unit weights its one instantiation reads when
    # the fit gives no model_size_reg. Empty for every other fit
    var pw_iso = List[TIsoFoldSearch]()
    comptime if monotone:
        if use_pointwise_searcher:
            pw_iso.append(TIsoFoldSearch(ctx, split_constraints[0].monotone, max_depth))
            if len(pw_sized) == 0:
                pw_sized.append(
                    TSizedSearch(ctx, no_model_size_reg(len(fold_counts)), max_depth, True)
                )
    # `fit_loop_` (lane ab-loop-mode, core/fit_loop_clock.mojo): the trees
    # the model held before the first round, and the clock read once
    # immediately before the first round's first launch (after the seeds,
    # plan and allocation). Nothing is read inside the loop; one drain after
    # the last tree's last launch ends it (below).
    var fit_loop_trees_before = model.size()
    var fit_loop_t0 = 0
    if device_rounds:
        # the host loop's one `noise_rand` draw per tree, in tree order (a
        # serial RNG chain: each draw is the previous state's successor)
        var tree_seeds = List[UInt64]()
        for _ in range(n_estimators):  # driver-loop: over the trees' searcher seeds (one serial RNG draw each)
            tree_seeds.append(noise_rand.next_uniform_l())
        var needs_mags = False
        comptime if _needs_magnitudes:
            needs_mags = True
        # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
        # clock, outside the loop, so the loop region holds loop work only
        ctx.synchronize()
        fit_loop_t0 = fit_loop_start()
        stopped_early = fit_sym_rounds_on_device(
            ctx, model, test, detector, losses, test_losses, not_pd_total,
            n_rows, n_estimators, max_depth, layout_for_test, one_hot,
            cindex, targets, weights, has_weights, cursor, stats, fv_part,
            mag_part, mags, boot_mag_part, boot_seeds,
            objective, alpha, estimator_alpha, logloss_border, l2_leaf_reg,
            leaf_estimation_method, num_classes, leaf_estimation_iterations,
            learning_rate, second_order, mse_blocks, score_function,
            est_sm, boot_kind, boot_param, bootstrap_on, stat_count,
            needs_mags, loss_norm, device_plan, tree_seeds^,
            not use_pointwise_searcher, not need_estimation, use_subtraction,
            fold_counts, row_index,
        )
    else:
        # lane alm-left: the queued setup (uploads, fills) drained ONCE before the
        # clock, outside the loop, so the loop region holds loop work only
        ctx.synchronize()
        fit_loop_t0 = fit_loop_start()
    # lane loop-calls: the 2-word magnitude readback buffer is allocated once per fit
    # (first use) and reused by every tree's drain; before, a pinned host buffer per tree.
    var mags_host = Optional[HostBuffer[DType.float32]]()
    for iteration in range(0 if device_rounds else n_estimators):
        var t_grad = loop_times.start()
        comptime if monotone:
            # (lane w1089e) CatBoost's model shrink of a fit with monotone
            # constraints (`isotonic_body` rule 5): before every iteration
            # after the first the whole model so far is multiplied by the
            # fit's factor: every permutation's cursor and the held-out one
            # here (one launch each, queued behind the last tree's apply; no
            # wait), the stored leaves and the bias once, by `train`, when it
            # knows the trees the model keeps (`iso_shrink_scales`). Chosen at
            # compile time: the iterations of every other fit run no test of
            # it.
            if iteration > 0:
                var shrink_by = Float32(iso_shrink)
                for p in range(perm_count):  # driver-loop: over the permutations (one cursor each)
                    var shrunk_cursor = cursors[p].copy()
                    ctx.enqueue_function[iso_shrink_kernel](
                        shrunk_cursor.unsafe_ptr(), Int32(approx_dim * n_rows), shrink_by,
                        grid_dim=((approx_dim * n_rows + ISO_SHRINK_BLOCK - 1) // ISO_SHRINK_BLOCK, 1, 1),
                        block_dim=(ISO_SHRINK_BLOCK, 1, 1),
                    )
                if has_test:
                    var shrunk_test = test.value().cursor.copy()
                    var shrunk_test_words = approx_dim * test.value().n_rows
                    ctx.enqueue_function[iso_shrink_kernel](
                        shrunk_test.unsafe_ptr(), Int32(shrunk_test_words), shrink_by,
                        grid_dim=((shrunk_test_words + ISO_SHRINK_BLOCK - 1) // ISO_SHRINK_BLOCK, 1, 1),
                        block_dim=(ISO_SHRINK_BLOCK, 1, 1),
                    )
        # ---- which permutation the STRUCTURE is searched on ----------
        #
        # `TRandom rand(iteration + BaseIterationSeed); rand.Advance(10);`
        # (`doc_parallel_boosting.h:343-345`) and the draw (`:349-351`):
        #
        #     learnPermutationCount = estimationPermutation
        #                             ? permutationCount - 1 : 1
        #     learnPermutationId = learnPermutationCount > 1
        #         ? rand.NextUniformL() % (learnPermutationCount - 1) : 0
        #
        # **THE MODULUS IS `learnPermutationCount - 1`, NOT
        # `learnPermutationCount`**, so at their default of four
        # permutations the structure comes from permutation 0 or 1 and
        # permutation 2 is never searched on. That reads like an
        # off-by-one in the reference and it is kept rather than
        # corrected, because a fit that searched on a permutation the reference
        # never searches on would not be answering the same question. It is
        # the same expression in their feature-parallel
        # learner (`dynamic_boosting.h:286-289`), which is evidence it is
        # deliberate or at least old.
        var learn_perm_count = perm_count - 1 if est_p != 0 else 1
        var learn_p = est_p
        if learn_perm_count > 1:
            var rnd = TRandom(UInt64(iteration) + random_seed)
            rnd.advance(10)
            learn_p = Int(
                rnd.next_uniform_l() % UInt64(learn_perm_count - 1)
            )
        # the learn permutation's (index, cursor) pair, as HANDLES onto the
        # real buffers -- `copy()` on a `DeviceBuffer` copies the handle,
        # so the searcher writes the permutation's own cursor.
        var lc = (
            cindex.copy() if learn_p == est_p
            else perm_cindexes[learn_p].copy()
        )
        var tree_folds = List[Int]()
        var tree_layout = Optional[CompressedIndexLayout]()
        var tree_cindex = lc.copy()
        if feature_fraction < 1:
            tree_folds = sample_tree_folds(
                fold_counts, feature_fraction, feature_random.value(),
                feature_source,
            )
            comptime if level_draws:
                if not ff_projects:
                    # the columns this tree left out are no candidates of its
                    # levels (`run_tree_ctr_tree[True]` draws among the rest)
                    tree_ctr[0].level_draw[0].draw.leave_out(
                        tree_left_out(fold_counts, tree_folds, feature_source)
                    )
        if ff_projects:
            tree_layout = build_layout(tree_folds, one_hot)
            tree_cindex = feature_projection.value().project(
                ctx, lc, layout_for_test, tree_layout.value(),
            )
            # Projection drains prior tree readers before it rewrites staging.
            # Refresh metadata while retaining compatible large arenas. The
            # depthwise pool already refreshes bin-feature tables each tree and
            # checks its capacities itself; pointwise caching stays conservative.
            var reused_workspace = False
            if len(ws) > 0:
                reused_workspace = ws[0].refresh_sampled_layout(
                    ctx, tree_layout.value(),
                )
                if not reused_workspace:
                    ws.clear()
            trace.record_scalar_f32(
                _tree_tag(iteration) + ".feature_workspace_reused",
                Float32(1) if reused_workspace else Float32(0),
            )
            pw_pool.clear()
            if trace.enabled:
                var selected_ids = List[Int32]()
                for f in range(len(tree_folds)):
                    if tree_folds[f] > 0:
                        selected_ids.append(Int32(f))
                trace.record_list_i32(
                    _tree_tag(iteration) + ".sampled_features", selected_ids,
                )
        var lcur = cursors[learn_p].copy()
        # `TTargetAtPointTrait::Create(learnTarget, cursor)` (`:353`).
        # The gradients are taken AT THE CURRENT PREDICTIONS, which is the
        # whole of what makes this boosting.
        # their `functionValue` is accumulated in the SAME launch as the
        # gradients, so the value this iteration reads is the loss of the
        # cursor as it stands -- i.e. after the PREVIOUS tree.
        var mags_in_mse = _needs_magnitudes and not bootstrap_on
        # under bootstrap the magnitudes must bound the BOOTSTRAPPED
        # planes (a Bayesian weight reaches ~46 at the tail), so the
        # bootstrap kernel computes them AFTER its multiply instead
        if objective == OBJECTIVE_MULTICLASS:
            # `TMultiClassificationTargets::StochasticDer`
            # (`multiclass_targets.cpp:22-45`): column 0 the weights,
            # columns 1.. the ders, one per FREE class.
            # TOMBSTONE: MOJOLEARN_MC_CLASS_BATCH_DERIV (DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1
            # (the register-softmax arm here); code recoverable at b639a2bd2.
            # Restore: git apply experiments/removed/MOJOLEARN_MC_CLASS_BATCH_DERIV.patch.
            launch_multilogit_value_and_der_search(
                ctx, num_classes, n_rows, targets, weights, has_weights,
                lcur, n_rows, row_index, False,
                fv_part, True,
                stats, n_rows,
                mag_part, mags_in_mse,
            )
        elif objective == OBJECTIVE_MULTICLASS_OVA:
            # the same `StochasticDer`, its `MultiClassOneVsAll` arm
            # (`:46-49`), where `statCount` keeps the full
            # `1 + NumClasses` because there is no pinned class to drop.
            launch_one_vs_all_value_and_der[True](
                ctx, num_classes, n_rows, targets, weights, has_weights,
                lcur, n_rows, row_index, False,
                fv_part, True,
                stats, n_rows,
                mag_part, mags_in_mse,
            )
        elif objective == OBJECTIVE_MULTIRMSE:
            # the same `StochasticDer`, its `MultiRMSE` arm (`:61-68`):
            # column 0 the weights, columns 1.. `diff * weight` per target
            # dimension, the target read as `num_classes` dim-major planes
            launch_multi_rmse_value_and_der[True](
                ctx, num_classes, n_rows, targets, n_rows,
                weights, has_weights,
                lcur, n_rows, row_index, False,
                fv_part, True,
                stats, n_rows,
                mag_part, mags_in_mse,
            )
        elif rank.__bool__():
            rank.value().search(ctx, objective, targets, lcur, weights, has_weights, n_rows,
                                ranking_seed(random_seed), iteration, second_order, stats,
                                fv_part, mag_part, mags_in_mse)
        elif use_pointwise_searcher and (is_querywise or is_pair_logit or is_yeti_rank):
            # Complete grouped derivatives before bootstrap. The existing
            # pointwise noise reduction below intentionally sees these
            # unbootstrapped planes, as CatBoost ComputeWeakTarget does.
            var search_yeti_seed = UInt64(0)
            if is_yeti_rank:
                search_yeti_seed = yeti_rand.next_uniform_l()
            _launch_querywise_pointwise_target(
                ctx, objective, second_order, query_buffers, pair_buffers,
                yeti_buffers, lcur, search_yeti_seed, stats, fv_part,
                mag_part, mags_in_mse,
            )
        elif is_querywise:
            # `TQuerywiseTargetsImpl::StochasticDer`
            # (`querywise_targets_impl.h:161-181`): whichever of `GradientAt`
            # and `NewtonAt` the score function picks, plane 0 is the row
            # weight for QueryRMSE and plane 1 is `weight * direction`, the
            # point read in row order (no indices).
            launch_query_rmse_with[False](
                ctx, query_buffers.value(), lcur, False,
                stats, fv_part, True, mag_part, mags_in_mse,
            )
        elif is_pair_logit:
            # the search planes of `pair_logit.mojo`, whose weight plane
            # follows `secondDerAsWeights`' meaning (the DEVIATION block there)
            if second_order:
                launch_pair_logit_with[False, True](
                    ctx, pair_buffers.value(), lcur, False,
                    stats, fv_part, True, mag_part, mags_in_mse,
                )
            else:
                launch_pair_logit_with[False, False](
                    ctx, pair_buffers.value(), lcur, False,
                    stats, fv_part, True, mag_part, mags_in_mse,
                )
        elif is_yeti_rank:
            # `GradientAt` calls `NewtonAt` for YetiRank
            # (`querywise_targets_impl.h:131-134`), so both score arms read the
            # pair weights in plane 0; the call's seed is this tree's first
            # draw of the YetiRank stream (the DEVIATION at `yeti_rand`)
            launch_yeti_rank_with[False](
                ctx, yeti_buffers.value(), lcur, False,
                yeti_rand.next_uniform_l(),
                stats, fv_part, True, mag_part, mags_in_mse,
            )
        elif second_order:
            # `secondDerAsWeights=true`: plane 0 becomes `weight * der2`
            # (`pointwise_target_impl.h:193-201`); plane 1 stays
            # `weight * der`. Runtime flag to comptime arm, the same shape
            # as the objective dispatch one call down.
            launch_approximate[False, True](
                ctx, objective, targets, weights, Int32(n_rows), lcur,
                Int32(1) if has_weights else Int32(0),
                alpha, logloss_border,
                stats, fv_part, Int32(1),
                mag_part, Int32(1) if mags_in_mse else Int32(0),
                mse_blocks,
            )
        else:
            launch_approximate[False](
                ctx, objective, targets, weights, Int32(n_rows), lcur,
                Int32(1) if has_weights else Int32(0),
                alpha, logloss_border,
                stats, fv_part, Int32(1),
                mag_part, Int32(1) if mags_in_mse else Int32(0),
                mse_blocks,
            )
        var fv_blocks = mse_blocks
        if objective == OBJECTIVE_MULTICLASS:
            fv_blocks = multilogit_blocks(n_rows)
        var mag_blocks = fv_blocks
        if rank.__bool__():
            fv_blocks = 1
        if is_pair_logit:
            fv_blocks = pair_buffers.value().blocks()
            comptime if PAIRLOGIT_GROUP_FUSED:
                # the group layout's magnitudes are per group too
                if pair_buffers.value().n_pairs < 0:
                    mag_blocks = fv_blocks
        # TOMBSTONE: MOJOLEARN_YR_TASK_FUSED (NEUTRAL: rab7-yrtaskfused yetirank 3386.79 -> 3394.43 ms, +0.2%) per-task magnitude partials
        # deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at 41f0634a67.
        # Restore: git apply experiments/removed/MOJOLEARN_YR_TASK_FUSED.patch
        ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
            fv_part.unsafe_ptr(), Int32(fv_blocks), fv.unsafe_ptr(),
            grid_dim=1, block_dim=256,
        )
        if mags_in_mse:
            ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
                mag_part.unsafe_ptr(), Int32(mag_blocks),
                mags.unsafe_ptr(),
                grid_dim=1, block_dim=256,
            )
        # ================ THE `random_strength` MAGNITUDE ==============
        # `auto mult = CalcScoreModelLengthMult(objectCount,
        #                                       iteration * step);`
        # (`doc_parallel_boosting.h:358-359`), where `step` is the learning
        # rate. It is handed to `CreateStructureSearcher(mult, ...)` and
        # from there either multiplies the greedy searcher's option
        # (`greedy_subsets_searcher.h:73-76`) or becomes the doc-parallel
        # searcher's `ModelLengthMultiplier` (`oblivious_tree_doc_parallel_
        # structure_searcher.h:25,31`).
        var noise_mult = Float64(0.0)
        if random_strength != Float32(0.0):
            # the one body (gbdt/methods/random_score_bodies.mojo), which the
            # host owners call too
            noise_mult = score_model_length_mult(
                Float64(n_rows), iteration, learning_rate
            )
        var tree_seed = noise_rand.next_uniform_l()

        # `ComputeWeakTarget` computes the doc-parallel arm's std dev
        # BETWEEN the gradient and the bootstrap
        # (`oblivious_tree_doc_parallel_structure_searcher.cpp:200-218`),
        # so it is taken from the UNBOOTSTRAPPED planes. The greedy arm's
        # is taken from the bootstrapped ones instead
        # (`greedy_search_helper.cpp:381-385`) and is computed inside
        # `run_tree_layout`. That ordering difference is CatBoost's, and it
        # is a second reason the two arms' noise magnitudes differ; see
        # `gbdt/methods/random_score_helper.mojo` for the first two.
        var pointwise_score_std_dev = Float32(0.0)
        if pw_dims > 0 and random_strength != Float32(0.0):
            # every approx dimension's gradient, the object count
            # (`compute_score_std_dev_planes`), from the same unbootstrapped
            # planes; the CPU column's `_pointwise_target_std_dev` over its
            # `_dims_planes`
            var sd_planes = dims_stat_planes(ctx, stats, n_rows, pw_dims)
            var sd_w = sd_planes[0].copy()
            var sd_t = sd_planes[1].copy()
            pointwise_score_std_dev = Float32(
                compute_score_std_dev_planes(
                    ctx,
                    noise_mult,
                    Float64(random_strength),
                    sd_w,
                    sd_t,
                    pw_dims * n_rows,
                    n_rows,
                    noise_sm if noise_sm > 0 else 1,
                )
            )
            _ = sd_planes^  # past the reduce's drain
        elif use_pointwise_searcher and random_strength != Float32(0.0):
            pointwise_score_std_dev = Float32(
                compute_score_std_dev(
                    ctx,
                    noise_mult,
                    Float64(random_strength),
                    stats,
                    n_rows,
                    n_rows,
                    noise_sm if noise_sm > 0 else 1,
                )
            )

        if bootstrap_on:
            # their `BootstrapAndFilter`: one draw per row multiplies
            # BOTH planes. Bayesian never zeroes a weight, so their
            # filter branch cannot fire for it; Bernoulli and Poisson do
            # zero weights and this implementation still does not filter, which is
            # DEVIATION 69 in `bootstrap.mojo` -- same model, more rows
            # streamed than theirs.
            var compute_mags = False

            comptime if _needs_magnitudes:
                compute_mags = True
            launch_bootstrap(
                ctx, boot_kind, boot_seeds, stats, n_rows, boot_param,
                boot_mag_part, compute_mags, stat_count,
            )
            if compute_mags:
                ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
                    boot_mag_part.unsafe_ptr(),
                    Int32(bootstrap_grid_blocks(n_rows)),
                    mags.unsafe_ptr(),
                    grid_dim=1, block_dim=256,
                )
        # stream-ordered behind the kernel; READ after `run_tree_layout`,
        # whose first drain settles it, so it costs no synchronize here.
        ctx.enqueue_copy(dst_ptr=h_fv.unsafe_ptr(), src_buf=fv)

        # growth reorders rows in place, so the index restarts each tree.
        # their `MakeSequence` (`fill.cu:47`), device-side.
        launch_make_sequence(ctx, UInt32(0), row_index, n_rows)

        # `sum over all rows of abs(...)`, per plane, which is what
        # `choose_scale` is specified against. Plane 0 is the WEIGHT plane
        # and plane 1 is `der`, laid out `stats[s * n_rows + i]` by
        # `pointwise_target_kernel`, which is their `StatsToAggregate` column order
        # (`pointwise_target_impl.h:188-192`). Plane 0 is the sample weight
        # under Cosine/L2 and `weight * der2` under NewtonCosine/NewtonL2
        # (`second_order` above); the two coincide for RMSE, whose Der2 is
        # 1.0. Either way the kernel's magnitudes bound the plane AS
        # STORED; see `pointwise_targets.mojo`.
        #
        # ===================== WHY THIS EXISTS =====================
        # This call passed `0.0, 0.0` for both. Zero is not "unknown", it is
        # the input for which the scale derivation returns its LARGEST value,
        # 2^28 - 1 -- so `Int32(val * scale)` overflowed on any histogram
        # cell holding more than about eight rows' worth of weight.
        #
        # It was invisible for as long as no replicated kernel reached the
        # Int32 flush on this path: the half-byte kernel took the plain store
        # on both branches, and `boosting_check` is 16 half-byte features and
        # nothing else. The moment `launch_histograms_for_blocks` began
        # launching half-byte with `groups * replicas`, the top two levels of
        # every tree started scoring a wrapped-around histogram. The tree
        # still learns, because the leaf VALUES come from
        # `compute_partition_stats` and never touch the accumulator; only the
        # SPLITS go bad. That is exactly a model that stays monotone, still
        # beats the mean, and is several times worse than it should be.
        #
        # The `HIST_SMEM_SHARED2_I32` matrix row widened who depends on this:
        # the Apple column's hist_2 kernels quantize IN SHARED MEMORY at
        # `fixed_scale` even under `NUMERIC_FAST`, so an unbounded scale now
        # breaks the shipped Apple build, not just the IDENTICAL opt-in.
        # `_needs_magnitudes` above is that union.
        #
        # CONTRACT AUDIT, 2026-08-19, updated for the device reduction.
        # Every caller of `choose_scale` on the tree path against
        # `checks/fixed_point.mojo`'s stated precondition, "sum over all
        # rows of abs(value) for the plane being accumulated":
        #
        #   this file                      sum of |stats| reduced ON DEVICE
        #                                  by `pointwise_target_kernel` from the exact
        #                                  planes it wrote, both planes, per
        #                                  iteration -- SOUND
        #   checks/level_check.mojo     abs-accumulates a signed generator
        #                                  at :210-218 and :344-352 -- SOUND
        #   checks/level_bench.mojo     same, three sites -- SOUND
        #   probe_main.check_fixed_point   sums |rows| directly -- SOUND
        #
        # The permutation growth applies to the stats plane does not move the
        # bound: a gather is a bijection on rows, so the sum of magnitudes is
        # invariant, and the sibling subtraction cannot exceed the parent's
        # bound either. The three reserved headroom bits cover the rest,
        # including the one place the bound is not exact: the device reduce
        # accumulates in Float32 through block sums and a float atomic, so
        # the total can round DOWN by a few parts in 1e6 relative -- a scale
        # at most that much too large. `SCALE_HEADROOM_BITS = 3` is a factor
        # of eight against it, five orders of magnitude of slack.
        #
        # THE TIER IS A BUILD DEFINE (checks/numerics.mojo:9-16) AND AN IDENTICAL GBDT BUILD SHIPS -- the
        # runtime `determinism` option is validated but wired to nothing,
        # and a comment here used to claim it pinned the integer flush,
        # which was false (caught 2026-08-21 in a review of why the
        # nondeterministic mirror was not the default: it already was).
        # This block still governs the shipped APPLE configuration because
        # Metal's threadgroup atomics are integer-only, so the hist_2
        # shared stage quantizes at `fixed_scale` even under FAST
        # (`HIST2_SMEM_IS_I32`), and `_needs_magnitudes` is that union.
        # ===========================================================
        # DEVIATION 95: the scale is derived on the device inside
        # `run_tree_layout` from the magnitudes buffer, so the per-tree
        # drain that used to read two floats back is gone -- the tree's
        # own drain is now the loop's only one.
        loop_times.stop_host("iter_gradients_enqueue", t_grad)
        var mags_opt = Optional[DeviceBuffer[DType.float32]]()

        comptime if _needs_magnitudes:
            mags_opt = Optional(mags.copy())

        # `optimizer.Fit(...)` then `Estimate` then `Rescale` then
        # `AppendModels`, all four inside `run_tree_layout`, in their order.
        var splits = List[TBinarySplit]()
        var leaf_values = List[Float32]()
        var leaf_offsets = List[Int]()
        var sizes = List[Int]()
        # the non-symmetric arm's tree, empty on the oblivious arms
        var ns_trees = List[TNonSymmetricTree]()
        # lane/apple-fast-sym-iter, per-tree state (constant False / a
        # handle onto `row_index` under every build without the defines):
        # `sym_rows`: the estimator's row order. (`sym_fuse` / `sym_fv_now`
        # and `sym_leaf_device`: the deleted MOJOLEARN_SYM_DERIV_FUSED and
        # MOJOLEARN_SYM_LEAF_FROM_STATS, 2026-10-09.)
        var sym_rows = row_index.copy()

        if non_symmetric:
            # ---- CatBoost's NON-SYMMETRIC learner (DEVIATION 259) -------
            # `TGreedyTreeLikeStructureSearcher<TNonSymmetricTree>::FitImpl`
            # through the merged Depthwise/Lossguide driver, then their
            # estimation loop over every permutation, exactly as the
            # pointwise arm below: the searcher's partition is NOT reused,
            # the bins are recomputed from the MODEL on each permutation's
            # compressed index (`task.Model->ComputeBins(*task.DataSet,
            # &bins)`, `doc_parallel_leaves_estimator.cpp:48`), grouped by
            # `partition_from_bins`, estimated, and applied. That is also
            # what re-indexes the leaves: the searcher hands back values
            # in LEAF-ID order and the model's bins are VISIT order
            # (`model_builder.mojo`), and the estimator writes the values
            # in the model's own bin order, which is the order the apply
            # kernels read.
            var opts = TTreeStructureSearcherOptions()
            opts.policy = grow_policy
            opts.max_depth = max_depth
            opts.max_leaves = ns_max_leaves
            opts.l2_reg = l2_leaf_reg
            opts.score_function = score_function
            opts.min_leaf_size = Float64(min_data_in_leaf)
            opts.min_split_gain = min_split_gain
            opts.min_child_hessian = min_child_hessian
            # `options.RandomStrength *= randomStrengthMult`
            # (`greedy_subsets_searcher.h:76`), the same multiply the
            # greedy oblivious arm receives below
            opts.random_strength = Float32(
                noise_mult * Float64(random_strength)
            )
            # THE FIXED-POINT MAGNITUDES, read back like the pointwise arm's
            # scale: the non-symmetric driver derives `choose_scale` on the
            # host from the two plane magnitudes (DEVIATION 95's device
            # derivation is wired to `run_tree_layout` only). One drain per
            # tree to read two floats, under the builds that quantize;
            # PRICED, same bill as the pointwise arm, and the same fix
            # applies when someone measures it.
            var wmag = Float32(0.0)
            var gmag = Float32(0.0)
            var t_mags = loop_times.start()
            # lane/fam-gbdt (IDN_NS_SCALE_DEVICE): the driver derives the
            # scale on the device from `mags` (as `run_tree_layout` does,
            # DEVIATION 95), so this per-tree drain is not taken.
            var ns_mags_opt = Optional[DeviceBuffer[DType.float32]]()

            comptime if _needs_magnitudes and IDN_NS_SCALE_DEVICE:
                ns_mags_opt = Optional(mags.copy())

            comptime if _needs_magnitudes and not IDN_NS_SCALE_DEVICE:
                if not mags_host:
                    mags_host = Optional(ctx.enqueue_create_host_buffer[DType.float32](2))
                ctx.enqueue_copy(dst_buf=mags_host.value(), src_buf=mags)
                ctx.synchronize()
                wmag = mags_host.value()[0]
                gmag = mags_host.value()[1]
            loop_times.stop_host("iter_mags_drain", t_mags)
            # ====================== DEVIATION 260 ======================
            # THE hist_2 ACCUMULATION MODE IS THE KERNEL MATRIX'S
            # `HIST2_SMEM_MODE` ROW, the same one the oblivious
            # `run_tree_layout` defaults to: shared-Int32 on Apple and under
            # IDENTICAL, CatBoost's warp-private float on NVIDIA/AMD FAST.
            # The lane's own gates (`check-depthwise`, `check-lossguide`,
            # the E2 growth cards) drive `fit_non_symmetric_tree` at mode 0
            # (warp-private float), so this is the first caller to run the
            # non-symmetric driver on the Int32 arms, and it is recorded
            # because the first measurement said the arm was BROKEN here
            # and that reading was wrong. One Depthwise tree, 20,000 rows
            # x 24 features, three runs each, 2026-08-23 on this M4:
            #
            #   borders   mode 0 (loss)        HIST2_SMEM_MODE, before 261
            #   15        38.508 deterministic 38.508 deterministic
            #   64        38.323 deterministic 41.898 deterministic
            #   128       38.299 deterministic 43.30 / 43.30 / 43.32
            #
            # The divergence began at depth 4 and was a HOST RACE in the
            # non-symmetric driver (DEVIATION 261, one staging pair reused
            # for three id lists per level) that the float arms happened to
            # land on the right side of; after 261 the two modes agree BIT
            # FOR BIT on this fixture (0x8cedc2e5a5fc1ae5 at depth 6, 128
            # borders, FAST; IDENTICAL deterministic at 38.299009), exactly
            # as the oblivious driver's two modes do. `checks/
            # grow_policy_check.mojo` claim 7 is the run-to-run control at
            # this shape. The matrix row stands; an inline mode 0 here would
            # have been a vendor/arm fork hiding a race.
            # ============================================================
            var t_search = loop_times.start()
            var tree: TNonSymmetricTree
            comptime if size_reg:
                # (lane w1089h) model_size_reg: the call of the `else` in the
                # instantiation that weighs its rounds, handed the tree's own
                # marks and weights (`TSizedLeaves`: host words over the
                # fit's columns), then the tree's splits marked for the trees
                # after it. Chosen at compile time: the trees of every other
                # fit run the `else`
                var tree_sizes = Optional(
                    TSizedLeaves(
                        size_state[0], fold_counts,
                        grow_policy == GROW_DEPTHWISE, iteration == 0,
                    )
                )
                if draws_counted:
                    # (lane w1089i) min_data_in_leaf counts the drawn rows
                    tree = fit_non_symmetric_tree[HIST2_SMEM_MODE, NS_VARIANT_SIZED_DRAWN](
                        ctx, n_rows, fold_counts, opts,
                        tree_cindex, stats, row_index,
                        wmag, gmag,
                        ws, dws, trace,
                        one_hot=one_hot,
                        approx_dim=approx_dim,
                        multiclass_optimization=False,
                        random_seed=tree_seed,
                        tag_prefix=_tree_tag(iteration) + ".",
                        mags_dev=ns_mags_opt^,
                        device_plan=device_plan,
                        sized=tree_sizes^,
                    )
                else:
                    tree = fit_non_symmetric_tree[HIST2_SMEM_MODE, NS_VARIANT_SIZED](
                        ctx, n_rows, fold_counts, opts,
                        tree_cindex, stats, row_index,
                        wmag, gmag,
                        ws, dws, trace,
                        one_hot=one_hot,
                        approx_dim=approx_dim,
                        multiclass_optimization=False,
                        random_seed=tree_seed,
                        tag_prefix=_tree_tag(iteration) + ".",
                        mags_dev=ns_mags_opt^,
                        device_plan=device_plan,
                        sized=tree_sizes^,
                    )
                var leaf_columns = List[Int](capacity=len(tree.model_structure.nodes))
                for i in range(len(tree.model_structure.nodes)):  # driver-loop: over the grown tree's splits
                    leaf_columns.append(Int(tree.model_structure.nodes[i].feature_id))
                _ = size_state[0].mark_columns(leaf_columns)
            else:
                tree = fit_non_symmetric_tree_selected[HIST2_SMEM_MODE](
                    ns_variant,
                    ctx, n_rows, tree_folds if feature_fraction < 1 else fold_counts, opts,
                    tree_cindex, stats, row_index,
                    wmag, gmag,
                    ws, dws, trace,
                    one_hot=one_hot,
                    approx_dim=approx_dim,
                    # MultiClass was refused above under these policies (it was
                    # compared here once a tree)
                    multiclass_optimization=False,
                    random_seed=tree_seed,
                    tag_prefix=_tree_tag(iteration) + ".",
                    mags_dev=ns_mags_opt^,
                    device_plan=device_plan,
                    cons_spec=split_constraints,
                )
            loop_times.stop_host("iter_tree_search", t_search)
            var n_bins = tree.bin_count()
            # (Sweep 2026-11-15: the folded T26 bounded-leaf branch was removed here.)
            if device_leaf_partition:
                # DEVIATION 2551: the pool of one, keyed on the row count,
                # with a leaf capacity of the policy's own bound
                if (
                    len(leaf_parts) == 0
                    or leaf_parts[0].n_rows_cap != n_rows
                    or leaf_parts[0].n_leaves_cap < n_bins
                ):
                    leaf_parts.clear()
                    leaf_parts.append(
                        DeviceLeafPartitioner(
                            ctx,
                            n_rows,
                            ns_max_leaves if ns_max_leaves > n_bins else n_bins,
                        )
                    )
            var perm_batched = False
            comptime if CTR_PERM_BATCH:
                if (
                    perm_count > 1
                    and device_leaf_partition
                    and approx_dim == 1
                    and estimate_can_batch(
                        objective, leaf_estimation_method,
                        leaf_estimation_iterations,
                    )
                    # lane devices-gaps-b (2026-11-29): a constrained fit
                    # batches too; its tasks carry their constraints
                    # (`PendingEstimation[LeafValueConstraints]`). It used to
                    # walk each permutation in turn, ~3 drains per
                    # permutation per tree.
                ):
                    perm_batched = True
                    var cap = ns_max_leaves if ns_max_leaves > n_bins else n_bins
                    if (
                        len(perm_leaf_parts) != perm_count
                        or perm_leaf_parts[0].n_rows_cap != n_rows
                        or perm_leaf_parts[0].n_leaves_cap < n_bins
                    ):
                        perm_leaf_parts.clear()
                        for _ in range(perm_count):
                            perm_leaf_parts.append(
                                DeviceLeafPartitioner(ctx, n_rows, cap)
                            )
                    while len(perm_est_ws) < perm_count:
                        perm_est_ws.append(List[TEstimationWorkspace]())
                    # bins for the model and the partition of every
                    # permutation, enqueued back to back
                    var t_bins_b = loop_times.start()
                    # (Sweep 2026-11-15: the folded T18 learn-permutation inheritance was removed here.)
                    # TOMBSTONE: MOJOLEARN_TREES_CTR_SORTFREE_SUMS (DELETE-ARM, IDENTICAL sort-free CTR leaf sums, no A/B recorded, rule a; non-owner) deleted 2026-11-15 by lane/expdel2-42-trees; code recoverable at 8cc12e71fe.
                    # Restore: git apply experiments/removed/MOJOLEARN_TREES_CTR_SORTFREE_SUMS.expdel2-42-trees.patch; record in docs/TOMBSTONES.md.
                    # TOMBSTONE: MOJOLEARN_IDN_CTR_PERM_GRID (noise) deleted 2026-10-11 by d092b6e2d; code recoverable at d092b6e2d^.
                    # Restore: git apply experiments/removed/MOJOLEARN_IDN_CTR_PERM_GRID.patch
                    for p in range(perm_count):
                        ref lp = perm_leaf_parts[p]
                        if p == learn_p:
                            compute_non_symmetric_bins_for_model(
                                ctx, layout_for_test, tree.model_structure,
                                lc, n_rows, lp.bins,
                            )
                        else:
                            compute_non_symmetric_bins_for_model(
                                ctx, layout_for_test, tree.model_structure,
                                perm_cindexes[p], n_rows, lp.bins,
                            )
                        lp.partition_enqueue(ctx, n_rows, n_bins)
                    loop_times.stop_host("iter_bins_for_model", t_bins_b)
                    var t_part_b = loop_times.start()
                    # ONE drain settles every permutation's leaf bounds
                    ctx.synchronize()
                    var parts = List[LeafPartition]()
                    for p in range(perm_count):
                        parts.append(
                            perm_leaf_parts[p].partition_collect(
                                ctx, n_rows, n_bins
                            )
                        )
                    loop_times.stop_host("iter_partition", t_part_b)
                    var t_est_b = loop_times.start()
                    # the walks: prepared back to back, advanced in lock
                    # step behind one drain per round, completed in order
                    # (`_perm_batch_walk_and_complete`); the walk's launches
                    # are chosen once per tree on the flag the fit resolved
                    if leaf_constrained:
                        if len(dws) != 1 or len(dws[0].cons) != 1:
                            raise Error(
                                "constrained fit: the searcher left no"
                                " constraint workspace"
                            )
                        var pend_c = List[
                            PendingEstimation[LeafValueConstraints]
                        ]()
                        for p in range(perm_count):  # small-loop(perm_count: learn permutations, a handful): one walk set-up per permutation task
                            # this tree's value bounds in the model's bin
                            # order (one handle; every permutation's leaves
                            # are the same bins), the step limit, the L1
                            # threshold: what the per-permutation task took
                            var task_cons = LeafValueConstraints(
                                dws[0].cons[0].d_bin_bounds.copy(),
                                dws[0].cons[0].signed,
                                leaf_cons_alpha,
                                leaf_cons_delta,
                            )
                            pend_c.append(
                                _estimate_prepare(
                                    ctx, n_rows, n_bins,
                                    parts[p].sizes, parts[p].offsets,
                                    parts[p].row_index, targets, weights,
                                    has_weights, cursors[p],
                                    objective, alpha, estimator_alpha,
                                    logloss_border, l2_leaf_reg, est_sm,
                                    leaf_estimation_method,
                                    perm_est_ws[p], perm_arena, stage_times,
                                    task_cons^,
                                    iterations=leaf_estimation_iterations,
                                    leaves_cap=cap,
                                )
                            )
                        _perm_batch_walk_and_complete(
                            ctx, pend_c, parts, cursors, learning_rate,
                            not_pd_total, trace, stage_times,
                            _tree_tag(iteration), perm_est_ws,
                        )
                        # the batch's closing drain: one per tree
                        ctx.synchronize()
                        leaf_values = walk_leaf_values(
                            perm_est_ws[est_p], n_bins
                        )
                        _ = pend_c^  # past the drain (step-33 race class)
                    else:
                        var pend = List[PendingEstimation[PlainWalk]]()
                        for p in range(perm_count):
                            pend.append(
                                _estimate_prepare(
                                    ctx, n_rows, n_bins,
                                    parts[p].sizes, parts[p].offsets,
                                    parts[p].row_index, targets, weights,
                                    has_weights, cursors[p],
                                    objective, alpha, estimator_alpha,
                                    logloss_border, l2_leaf_reg, est_sm,
                                    leaf_estimation_method,
                                    perm_est_ws[p], perm_arena, stage_times,
                                    PlainWalk(),
                                    iterations=leaf_estimation_iterations,
                                    # lane gbdt-categorical-oom (1): the
                                    # policy's leaf bound, the same capacity
                                    # the partitioners above take
                                    leaves_cap=cap,
                                )
                            )
                        _perm_batch_walk_and_complete(
                            ctx, pend, parts, cursors, learning_rate,
                            not_pd_total, trace, stage_times,
                            _tree_tag(iteration), perm_est_ws,
                        )
                        # the batch's closing drain: one per tree
                        ctx.synchronize()
                        # the estimation permutation's leaves for the host
                        # model (one memcpy of the `h_est` copy the
                        # completion queued)
                        leaf_values = walk_leaf_values(
                            perm_est_ws[est_p], n_bins
                        )
                        _ = pend^  # past the drain (step-33 race class)
                    _ = parts^  # past the drain (step-33 race class)
                    loop_times.stop_host("iter_estimate_apply", t_est_b)
            for p in range(0 if perm_batched else perm_count):
                var pv = List[Float32]()
                var t_bins = loop_times.start()
                var part: LeafPartition
                # NS_INHERIT_PARTITION (trees-apple3): the permutation the
                # tree was grown on inherits the searcher's partition
                var inherit = False
                comptime if NS_INHERIT_PARTITION:
                    inherit = (
                        perm_count == 1
                        and p == learn_p
                        and len(dws) == 1
                        and dws[0].final_ready
                        and len(dws[0].final_sizes) == n_bins
                    )
                if inherit:
                    part = LeafPartition(
                        row_index.copy(),
                        dws[0].final_offsets.copy(),
                        dws[0].final_sizes.copy(),
                    )
                    loop_times.stop_host("iter_bins_for_model", t_bins)
                elif device_leaf_partition:
                    ref lp = leaf_parts[0]
                    if p == learn_p:
                        compute_non_symmetric_bins_for_model(
                            ctx, layout_for_test, tree.model_structure, lc,
                            n_rows, lp.bins,
                        )
                    else:
                        compute_non_symmetric_bins_for_model(
                            ctx, layout_for_test, tree.model_structure,
                            perm_cindexes[p], n_rows, lp.bins,
                        )
                    loop_times.stop_host("iter_bins_for_model", t_bins)
                    var t_part = loop_times.start()
                    part = lp.partition(ctx, n_rows, n_bins)
                    loop_times.stop_host("iter_partition", t_part)
                else:
                    var d_bins = ctx.enqueue_create_buffer[DType.uint32](
                        n_rows
                    )
                    if p == learn_p:
                        compute_non_symmetric_bins_for_model(
                            ctx, layout_for_test, tree.model_structure, lc,
                            n_rows, d_bins,
                        )
                    else:
                        compute_non_symmetric_bins_for_model(
                            ctx, layout_for_test, tree.model_structure,
                            perm_cindexes[p], n_rows, d_bins,
                        )
                    loop_times.stop_host("iter_bins_for_model", t_bins)
                    var t_part = loop_times.start()
                    part = partition_from_bins(ctx, d_bins, n_rows, n_bins)
                    loop_times.stop_host("iter_partition", t_part)
                var t_est = loop_times.start()
                # lanes gbdt-constraints-3 and -4: a constrained fit's task
                # carries this tree's value bounds in the model's bin order
                # (the searcher staged them, `stage_bin_bounds`), the step
                # limit and the L1 threshold; the one estimation task below
                # walks under them. One branch per estimation task on a flag
                # the fit resolved once.
                var leaf_cons = Optional[LeafValueConstraints]()
                if leaf_constrained:
                    if len(dws) != 1 or len(dws[0].cons) != 1:
                        raise Error(
                            "constrained fit: the searcher left no"
                            " constraint workspace"
                        )
                    leaf_cons = Optional(
                        LeafValueConstraints(
                            dws[0].cons[0].d_bin_bounds.copy(),
                            dws[0].cons[0].signed,
                            leaf_cons_alpha,
                            leaf_cons_delta,
                        )
                    )
                var rank_est = Optional[DeviceBuffer[DType.float32]]()
                if rank:
                    rank_est = Optional(rank.value().raw.copy())
                _estimate_and_apply(
                    ctx, n_rows, approx_dim, len(part.sizes),
                    part.sizes, part.offsets,
                    part.row_index, targets, weights, has_weights,
                    cursors[p],
                    objective, alpha, estimator_alpha, logloss_border,
                    l2_leaf_reg, est_sm, leaf_estimation_method,
                    num_classes, leaf_estimation_iterations,
                    learning_rate,
                    pv, not_pd_total,
                    trace, stage_times,
                    _tree_tag(iteration) + ".perm" + String(p)
                    + ".leaves.estimated",
                    est_ws, rank_derivatives=rank_est^, cons=leaf_cons^,
                )
                loop_times.stop_host("iter_estimate_apply", t_est)
                if p == est_p:
                    leaf_values.clear()
                    # driver-loop: over the leaf values (leaves x approx_dim)
                    for i in range(len(pv)):
                        leaf_values.append(pv[i])
            # their `UpdateLeaves(std::move(point))` (`doc_parallel_leaves_
            # estimator.cpp:39`), then `Rescale(step)` folded in as the
            # oblivious arm folds it (DEVIATION 256 applies unchanged)
            if len(leaf_values) != n_bins * approx_dim:
                raise Error(
                    "the estimator returned " + String(len(leaf_values))
                    + " values for a non-symmetric tree of " + String(n_bins)
                    + " bins x " + String(approx_dim)
                )
            tree.leaf_values.clear()
            # driver-loop: over the leaf values (leaves x approx_dim)
            for i in range(len(leaf_values)):
                tree.leaf_values.append(rescaled_leaf(leaf_values[i], learning_rate))
            tree.dim = approx_dim
            ns_trees.append(tree^)
        elif use_pointwise_searcher:
            # ---- CatBoost's SINGLE-TARGET symmetric learner -----------
            # `TDocParallelObliviousTreeSearcher::FitImpl` returns the
            # STRUCTURE only (DEVIATION 104). The partition it grew is not
            # reused: the leaves are re-derived from the structure through
            # `compute_bins_for_model` + `partition_from_bins`, which is
            # the SAME path the non-estimation permutations below already
            # take. That is deliberate -- it means the pointwise arm shares
            # every line of leaf estimation with the greedy arm, so a
            # difference between the two arms can only come from the
            # structure.
            # ===================== THE FIXED-POINT SCALE ==============
            # The 8-bit accumulator holds Int32 fixed point (DEVIATION 93,
            # Metal has no threadgroup float atomics), so it needs the same
            # scale the greedy path derives: `choose_scale` over the LARGER
            # of the two planes' sums of magnitudes.
            #
            # This passed a hardcoded 1.0 and the symptom is the one
            # DEVIATION 95's block warns about in as many words -- "the tree
            # still learns, because the leaf VALUES come from
            # `compute_partition_stats` and never touch the accumulator;
            # only the SPLITS go bad". It reproduced CatBoost 48/48 at 15
            # and 100 borders and 7/48 at 254, because 254 borders is the
            # only fixture that reaches the 8-bit kernel at all.
            #
            # PRICED: this drains once per tree to read two floats, which
            # the greedy path stopped doing in DEVIATION 95 by deriving the
            # scale on the device. It cannot do the same yet because
            # `compute_hist2` takes `fixed_scale` as a HOST scalar
            # (`pointwise_kernels.mojo:1318`); making it a device pointer is
            # the fix and is not attempted here.
            # TOMBSTONE: MOJOLEARN_SYM_BUF_ARENA (NEUTRAL: rab7-symbufarena 1000-taxi -0.2%; F12 M3 B/A 0.93..1.01 mixed) (pooled planes, h_mags scale)
            # deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at 0f457a0c03.
            # Restore: git apply experiments/removed/MOJOLEARN_SYM_BUF_ARENA.patch
            var scale = Float32(1.0)
            comptime if _needs_magnitudes:
                if not mags_host:
                    mags_host = Optional(ctx.enqueue_create_host_buffer[DType.float32](2))
                ctx.enqueue_copy(dst_buf=mags_host.value(), src_buf=mags)
                ctx.synchronize()
                _ = boot_mag_part^  # past the drain (step-33 race class, device side)
                _ = mags^  # past the drain (step-33 race class, device side)
                var m0 = Float64(mags_host.value()[0])
                if m0 < 0.0:
                    m0 = -m0
                var m1 = Float64(mags_host.value()[1])
                if m1 < 0.0:
                    m1 = -m1
                scale = Float32(
                    choose_scale(m1 if m1 > m0 else m0, n_rows)
                )

            if pw_dims > 0:
                # lane gbdt-pw-multiclass (2026-11-23): the multi-output
                # weak target, every approx dimension on the searcher's
                # fold axis (dimension d's rows are fold 2 d), the
                # bootstrapped planes; every gradient plane snapped onto
                # the tree's grid (the plane index of the `dims * n_rows`
                # positions keys the dither, as the CPU column's
                # `_snap_plane`); one histogram launch and one score launch
                # per level carry every dimension
                var d_planes = dims_stat_planes(ctx, stats, n_rows, pw_dims)
                comptime if _needs_magnitudes:
                    var dg_plane = d_planes[1].copy()
                    enqueue_snap_plane(ctx, dg_plane, pw_dims * n_rows, scale)
                comptime if level_draws:
                    # (lane w1074b) rsm below 1: the search of the `else`
                    # below in its instantiation that draws features a
                    # level; this is the fit's tree `iteration`
                    splits = fit_oblivious_tree_structure_traced_drawn(
                        ctx,
                        tree_layout.value().copy() if feature_fraction < 1 else layout_for_test.copy(),
                        n_rows, max_depth, tree_cindex,
                        d_planes[0], d_planes[1],
                        est_sm if est_sm > 0 else 1,
                        scale,
                        score_function,
                        pw_pool,
                        trace, stage_times, _tree_tag(iteration),
                        l2_leaf_reg,
                        score_std_dev=pointwise_score_std_dev,
                        seed=tree_seed,
                        one_hot=one_hot,
                        folds=pw_dim_folds,
                        permutation_id=0,
                        device_plan=device_plan,
                        dim_count=pw_dims,
                        pinned_class=objective == OBJECTIVE_MULTICLASS,
                        level_rsm=split_constraints[0].rsm,
                        draw_seed=split_constraints[0].draw_seed,
                        draw_tree=iteration,
                    )
                else:
                    splits = fit_oblivious_tree_structure_traced(
                        ctx,
                        tree_layout.value().copy() if feature_fraction < 1 else layout_for_test.copy(),
                        n_rows, max_depth, tree_cindex,
                        d_planes[0], d_planes[1],
                        est_sm if est_sm > 0 else 1,
                        scale,
                        score_function,
                        pw_pool,
                        trace, stage_times, _tree_tag(iteration),
                        l2_leaf_reg,
                        score_std_dev=pointwise_score_std_dev,
                        seed=tree_seed,
                        one_hot=one_hot,
                        folds=pw_dim_folds,
                        permutation_id=0,
                        device_plan=device_plan,
                        dim_count=pw_dims,
                        pinned_class=objective == OBJECTIVE_MULTICLASS,
                    )
            else:
                var planes = split_stat_planes(ctx, stats, n_rows)
                # lane/sym-quality: the gradient plane onto the tree's grid, as
                # the greedy arm's `run_tree_layout` does (`enqueue_snap_plane`);
                # only where the scale above is a real one
                comptime if _needs_magnitudes:
                    var g_plane = planes[1].copy()
                    enqueue_snap_plane(ctx, g_plane, n_rows, scale)
                comptime if monotone:
                    # (lane w1089g) monotone constraints: every candidate of
                    # the searches below under the projection; the leaves and
                    # the model shrink are this loop's own, as every monotone
                    # fit's
                    var mo_no_ctr = List[TreeCtrFit]()
                    var mo_no_idx = List[DeviceBuffer[DType.uint32]]()
                    splits = fit_oblivious_tree_structure_levels_monotone(
                        ctx,
                        tree_layout.value().copy() if feature_fraction < 1 else layout_for_test.copy(),
                        n_rows, max_depth, tree_cindex,
                        planes[0], planes[1],
                        est_sm if est_sm > 0 else 1,
                        scale,
                        score_function,
                        pw_pool,
                        trace, stage_times, _tree_tag(iteration),
                        mo_no_ctr, 0, mo_no_idx, pw_sized, pw_iso,
                        l2_leaf_reg, pointwise_score_std_dev, tree_seed, one_hot,
                        device_plan=device_plan,
                        level_rsm=split_constraints[0].rsm,
                        draw_seed=split_constraints[0].draw_seed,
                        draw_tree=iteration,
                    )
                elif size_reg:
                    # (lane w1089g) model_size_reg: the searches below at each
                    # level's column weights, with or without the level draws
                    var sz_no_ctr = List[TreeCtrFit]()
                    var sz_no_idx = List[DeviceBuffer[DType.uint32]]()
                    splits = fit_oblivious_tree_structure_levels_sized[level_draws](
                        ctx,
                        tree_layout.value().copy() if feature_fraction < 1 else layout_for_test.copy(),
                        n_rows, max_depth, tree_cindex,
                        planes[0], planes[1],
                        est_sm if est_sm > 0 else 1,
                        scale,
                        score_function,
                        pw_pool,
                        trace, stage_times, _tree_tag(iteration),
                        sz_no_ctr, 0, sz_no_idx, pw_sized,
                        l2_leaf_reg, pointwise_score_std_dev, tree_seed, one_hot,
                        device_plan=device_plan,
                        level_rsm=split_constraints[0].rsm,
                        draw_seed=split_constraints[0].draw_seed,
                        draw_tree=iteration,
                    )
                elif level_draws:
                    # (lane w1074b) the one-output search of the `else`
                    # below in its instantiation that draws features a level
                    splits = fit_oblivious_tree_structure_traced_drawn(
                        ctx,
                        tree_layout.value().copy() if feature_fraction < 1 else layout_for_test.copy(),
                        n_rows, max_depth, tree_cindex,
                        planes[0], planes[1],
                        est_sm if est_sm > 0 else 1,
                        scale,
                        score_function,
                        pw_pool,
                        trace, stage_times, _tree_tag(iteration),
                        l2_leaf_reg,
                        score_std_dev=pointwise_score_std_dev,
                        seed=tree_seed,
                        one_hot=one_hot,
                        device_plan=device_plan,
                        level_rsm=split_constraints[0].rsm,
                        draw_seed=split_constraints[0].draw_seed,
                        draw_tree=iteration,
                    )
                else:
                    splits = fit_oblivious_tree_structure_traced(
                        ctx,
                        tree_layout.value().copy() if feature_fraction < 1 else layout_for_test.copy(),
                        n_rows, max_depth, tree_cindex,
                        planes[0], planes[1],
                        est_sm if est_sm > 0 else 1,
                        scale,
                        score_function,
                        pw_pool,
                        trace, stage_times, _tree_tag(iteration),
                        l2_leaf_reg,
                        score_std_dev=pointwise_score_std_dev,
                        seed=tree_seed,
                        one_hot=one_hot,
                        device_plan=device_plan,
                    )
            # TOMBSTONE: MOJOLEARN_SYM_REUSE_PARTITION (DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1 (a
            # full-depth tree's final subsets as the partition); code recoverable at b639a2bd2.
            # Restore: git apply experiments/removed/MOJOLEARN_SYM_REUSE_PARTITION.patch.
            # TOMBSTONE: MOJOLEARN_SYM_BUF_ARENA (NEUTRAL: rab7-symbufarena 1000-taxi -0.2%; F12 M3 B/A 0.93..1.01 mixed) pooled partitioner
            # deleted 2026-11-15 by lane/expdel-05-trees; code recoverable at 0f457a0c03.
            # Restore: git apply experiments/removed/MOJOLEARN_SYM_BUF_ARENA.patch
            var d_bins = ctx.enqueue_create_buffer[DType.uint32](n_rows)
            compute_bins_for_model(
                ctx, layout_for_test, splits, len(splits), lc, n_rows,
                d_bins,
            )
            var part = partition_from_bins(
                ctx, d_bins, n_rows, 1 << len(splits)
            )
            sizes = part.sizes.copy()
            leaf_offsets = part.offsets.copy()
            row_index = part.row_index.copy()
            sym_rows = row_index.copy()
            # TOMBSTONE: MOJOLEARN_SYM_LEAF_FROM_STATS (DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1 (one
            # Newton step from the searcher's statistics); code recoverable at b639a2bd2.
            # Restore: git apply experiments/removed/MOJOLEARN_SYM_LEAF_FROM_STATS.patch.
            if not need_estimation:
                # the greedy arm estimates and applies INSIDE
                # `run_tree_layout` when the method is Simple; this arm has
                # to do it explicitly, through the same estimator.
                _estimate_and_apply(
                    ctx, n_rows, approx_dim, len(sizes), sizes,
                    leaf_offsets, sym_rows, targets, weights, has_weights,
                    lcur, objective, alpha, estimator_alpha,
                    logloss_border, l2_leaf_reg, est_sm,
                    leaf_estimation_method, num_classes,
                    leaf_estimation_iterations, learning_rate,
                    leaf_values, not_pd_total,
                    trace, stage_times,
                    _tree_tag(iteration) + ".leaves.estimated",
                    est_ws,
                )
        elif len(tree_ctr) == 1:
            # ---- TREE CTRS: the level-synchronized driver --------------
            # One drain per level (the next level's candidate combinations
            # depend on this level's split), the fused path's score and
            # leaf kernels, and `run_tree_layout_traced`'s contract: the
            # splits, the Simple leaves applied to the learn cursor when
            # nothing estimates, the leaf sizes and (for the estimators)
            # the device's leaf offsets. A split on a chosen combination
            # names its persist slot, which every permutation's index and
            # the test index hold by the time this returns, so the
            # estimation loop and the held-out apply below read it like any
            # other column. Every fit without tree CTRs takes the fused
            # call in the `else` below, unchanged.
            var t_sym = loop_times.start()
            comptime if monotone:
                # (lane w1089f) monotone constraints on symmetric trees: the
                # driver of the `else` below in its instantiation that scores
                # each level under the projection, with the draws and the
                # weights of the fit's own instantiation (its arguments are
                # that call's, with the buffers). The cell signs of the one
                # pinned layout are staged by the fit's first tree and stand
                iso_fit[0].stage_tree(ctx, layout_for_test, True)
                try:
                    sizes = run_tree_ctr_tree[level_draws, size_reg, True](
                        tree_ctr[0], tree_states, device_plan, ctx, learn_p,
                        tree_cindexes, approx_dim, stats, row_index, lcur,
                        splits, leaf_values, leaf_offsets,
                        trace, stage_times, _tree_tag(iteration),
                        need_estimation,
                        use_subtraction, not need_estimation,
                        learning_rate, l2_leaf_reg,
                        score_function,
                        False,
                        mags_opt^,
                        Float32(noise_mult * Float64(random_strength)),
                        tree_seed,
                        Optional(iso_fit[0].search()),
                    )
                except error:
                    # ON A RAISE the queue is drained while this frame still
                    # owns the staged host words, then the same error passes
                    try:
                        ctx.synchronize()
                    except:
                        pass
                    _ = len(tree_ctr) + len(tree_states) + len(iso_fit)
                    raise error^
            elif level_draws:
                # (lane w1074c) rsm below 1: the driver of the `else` below
                # in its instantiation that draws at each level, among that
                # level's candidates (its arguments are that call's)
                try:
                    # ((lane w1089f) and with model_size_reg, at each level's
                    # weights: a compile-time word of the fit)
                    sizes = run_tree_ctr_tree[True, size_reg](
                        tree_ctr[0], tree_states, device_plan, ctx, learn_p,
                        tree_cindexes, approx_dim, stats, row_index, lcur,
                        splits, leaf_values, leaf_offsets,
                        trace, stage_times, _tree_tag(iteration),
                        need_estimation,
                        use_subtraction, not need_estimation,
                        learning_rate, l2_leaf_reg,
                        score_function,
                        objective == OBJECTIVE_MULTICLASS,
                        mags_opt^,
                        Float32(noise_mult * Float64(random_strength)),
                        tree_seed,
                    )
                except error:
                    # (audit w1086ba) the `else` below's handler, for the
                    # level's skip bytes the tree-CTR state owns
                    try:
                        ctx.synchronize()
                    except:
                        pass
                    _ = len(tree_ctr) + len(tree_states)
                    raise error^
            elif size_reg:
                # (lane w1089f) model_size_reg: the driver of the `else`
                # below in its instantiation that lays each level's weights
                # (its arguments are that call's)
                try:
                    sizes = run_tree_ctr_tree[False, True](
                        tree_ctr[0], tree_states, device_plan, ctx, learn_p,
                        tree_cindexes, approx_dim, stats, row_index, lcur,
                        splits, leaf_values, leaf_offsets,
                        trace, stage_times, _tree_tag(iteration),
                        need_estimation,
                        use_subtraction, not need_estimation,
                        learning_rate, l2_leaf_reg,
                        score_function,
                        objective == OBJECTIVE_MULTICLASS,
                        mags_opt^,
                        Float32(noise_mult * Float64(random_strength)),
                        tree_seed,
                    )
                except error:
                    # ON A RAISE the queue is drained while this frame still
                    # owns the level's weights, then the same error passes
                    try:
                        ctx.synchronize()
                    except:
                        pass
                    _ = len(tree_ctr) + len(tree_states)
                    raise error^
            else:
                sizes = run_tree_ctr_tree(
                    tree_ctr[0], tree_states, device_plan, ctx, learn_p,
                    tree_cindexes, approx_dim, stats, row_index, lcur,
                    splits, leaf_values, leaf_offsets,
                    trace, stage_times, _tree_tag(iteration),
                    need_estimation,
                    use_subtraction, not need_estimation,
                    learning_rate, l2_leaf_reg,
                    score_function,
                    objective == OBJECTIVE_MULTICLASS,
                    mags_opt^,
                    Float32(noise_mult * Float64(random_strength)),
                    tree_seed,
                )
            loop_times.stop_host("iter_tree_search", t_sym)
        else:
            var t_sym = loop_times.start()
            comptime if monotone:
                # (lane w1089d) monotone constraints on symmetric trees: the
                # sign of every cell of this tree's layout staged (one copy,
                # at the tree's start; the search's one drain settles it;
                # the fit's own layout once, by its first tree),
                # and with rsm below 1 the tree's drawn rows as the branch
                # below stages them; then the search of the `else` below in
                # its `monotone` instantiation, whose levels score every
                # candidate under the projection (`isotonic_body.mojo`). The
                # arguments are that call's, with the buffers. Chosen at
                # compile time: the trees of every other fit run no test of it.
                var iso_rows: Optional[DeviceBuffer[DType.uint8]] = None
                comptime if level_draws:
                    if tree_layout.__bool__():
                        level_draw[0].stage_tree(ctx, tree_layout.value())
                    else:
                        level_draw[0].stage_tree(ctx, layout_for_test)
                    iso_rows = Optional(level_draw[0].level_rows.copy())
                if tree_layout.__bool__():
                    iso_fit[0].stage_tree(ctx, tree_layout.value(), False)
                else:
                    iso_fit[0].stage_tree(ctx, layout_for_test, True)
                # (lane w1089e) with model_size_reg: the tree's weights, a
                # row a level, and the search in its `weighted` instantiation
                # too (None and unread otherwise: a compile-time word)
                var iso_size_levels: Optional[DeviceBuffer[DType.float32]] = None
                var iso_size_keys: Optional[DeviceBuffer[DType.int32]] = None
                comptime if size_reg:
                    _size_reg_stage_tree[level_draws](
                        ctx, size_state, level_draw,
                        tree_folds if feature_fraction < 1 else fold_counts,
                        max_depth, size_dev_levels[0],
                    )
                    iso_size_levels = Optional(size_dev_levels[0].copy())
                    iso_size_keys = Optional(size_dev_keys[0].copy())
                try:
                    sizes = run_tree_layout_traced[HIST2_SMEM_MODE, level_draws, True, size_reg](
                        device_plan,
                        ctx, n_rows, tree_folds if feature_fraction < 1 else fold_counts, max_depth,
                        tree_cindex, stats, row_index, lcur,
                        Float32(0.0), Float32(0.0),
                        splits, leaf_values, leaf_offsets, ws,
                        trace, stage_times, _tree_tag(iteration),
                        need_estimation,
                        use_subtraction, not need_estimation,
                        learning_rate, l2_leaf_reg,
                        one_hot=one_hot,
                        score_function=score_function,
                        approx_dim=approx_dim,
                        mags_dev=mags_opt^,
                        multiclass_optimization=False,
                        random_strength=Float32(
                            noise_mult * Float64(random_strength)
                        ),
                        random_seed=tree_seed,
                        level_rows=iso_rows^,
                        iso_search=Optional(iso_fit[0].search()),
                        size_levels=iso_size_levels^,
                        size_keys=iso_size_keys^,
                    )
                except error:
                    # ON A RAISE the queue is drained while this frame still
                    # owns the staged host words (named past the drain), then
                    # the same error passes, as the branch below does
                    try:
                        ctx.synchronize()
                    except:
                        pass
                    _ = len(level_draw) + len(ws) + len(iso_fit) + len(size_state)
                    raise error^
            elif level_draws:
                # (lane w1074b) rsm below 1: this tree's levels drawn and
                # staged (one copy, at the tree's start; the search's one
                # drain settles it), then the search of the `else` below in its `level_draws`
                # instantiation, whose score launches read each level's row.
                # The arguments are that call's, with the rows. (lane w1074c)
                # Chosen at compile time: the trees of a fit that does not
                # draw run the `else` and no test of the draw.
                if feature_fraction < 1:
                    level_draw[0].stage_tree(ctx, tree_layout.value())
                else:
                    level_draw[0].stage_tree(ctx, layout_for_test)
                try:
                    comptime if size_reg:
                        # (lane w1089e) with model_size_reg: the tree's
                        # weights, a row a level, each level's most counted
                        # over what the level drew, and the call below in its
                        # `weighted` instantiation too, with the fit's two
                        # tables. A compile-time word: a fit that draws
                        # without model_size_reg runs the `else`, the call it
                        # always made.
                        _size_reg_stage_tree[True](
                            ctx, size_state, level_draw,
                            tree_folds if feature_fraction < 1 else fold_counts,
                            max_depth, size_dev_levels[0],
                        )
                        sizes = run_tree_layout_traced[HIST2_SMEM_MODE, True, False, True](
                            device_plan,
                            ctx, n_rows, tree_folds if feature_fraction < 1 else fold_counts, max_depth,
                            tree_cindex, stats, row_index, lcur,
                            Float32(0.0), Float32(0.0),
                            splits, leaf_values, leaf_offsets, ws,
                            trace, stage_times, _tree_tag(iteration),
                            need_estimation,
                            use_subtraction, not need_estimation,
                            learning_rate, l2_leaf_reg,
                            one_hot=one_hot,
                            score_function=score_function,
                            approx_dim=approx_dim,
                            mags_dev=mags_opt^,
                            multiclass_optimization=objective
                            == OBJECTIVE_MULTICLASS,
                            random_strength=Float32(
                                noise_mult * Float64(random_strength)
                            ),
                            random_seed=tree_seed,
                            level_rows=Optional(level_draw[0].level_rows.copy()),
                            size_levels=Optional(size_dev_levels[0].copy()),
                            size_keys=Optional(size_dev_keys[0].copy()),
                        )
                    else:
                        sizes = run_tree_layout_traced[HIST2_SMEM_MODE, True](
                            device_plan,
                            ctx, n_rows, tree_folds if feature_fraction < 1 else fold_counts, max_depth,
                            tree_cindex, stats, row_index, lcur,
                            Float32(0.0), Float32(0.0),
                            splits, leaf_values, leaf_offsets, ws,
                            trace, stage_times, _tree_tag(iteration),
                            need_estimation,
                            use_subtraction, not need_estimation,
                            learning_rate, l2_leaf_reg,
                            one_hot=one_hot,
                            score_function=score_function,
                            approx_dim=approx_dim,
                            mags_dev=mags_opt^,
                            multiclass_optimization=objective
                            == OBJECTIVE_MULTICLASS,
                            random_strength=Float32(
                                noise_mult * Float64(random_strength)
                            ),
                            random_seed=tree_seed,
                            level_rows=Optional(level_draw[0].level_rows.copy()),
                        )
                except error:
                    # (audit w1086ba) ON A RAISE the queue is drained while
                    # this frame still owns the drawn rows' host words (named
                    # past the drain: a raise would free them first), then the
                    # same error passes (the form of seqmc/pf_device.mojo's
                    # uploads). A search that completes runs nothing of it
                    try:
                        ctx.synchronize()
                    except:
                        pass
                    _ = len(level_draw) + len(ws)
                    raise error^
            elif size_reg:
                # (lane w1089d, w1089e) model_size_reg: this tree's weights
                # laid a row a level and copied (one copy a tree; the
                # search's one drain settles it), then the search of the
                # `else` below in its `weighted` instantiation, whose levels
                # write the pool's weights in front of their score launches.
                # The arguments are that call's, with the fit's two tables.
                # Chosen at compile time: the trees of every other fit run no
                # test of it.
                _size_reg_stage_tree[False](
                    ctx, size_state, level_draw,
                    tree_folds if feature_fraction < 1 else fold_counts,
                    max_depth, size_dev_levels[0],
                )
                try:
                    sizes = run_tree_layout_traced[HIST2_SMEM_MODE, False, False, True](
                        device_plan,
                        ctx, n_rows, tree_folds if feature_fraction < 1 else fold_counts, max_depth,
                        tree_cindex, stats, row_index, lcur,
                        Float32(0.0), Float32(0.0),
                        splits, leaf_values, leaf_offsets, ws,
                        trace, stage_times, _tree_tag(iteration),
                        need_estimation,
                        use_subtraction, not need_estimation,
                        learning_rate, l2_leaf_reg,
                        one_hot=one_hot,
                        score_function=score_function,
                        approx_dim=approx_dim,
                        mags_dev=mags_opt^,
                        multiclass_optimization=objective
                        == OBJECTIVE_MULTICLASS,
                        random_strength=Float32(
                            noise_mult * Float64(random_strength)
                        ),
                        random_seed=tree_seed,
                        size_levels=Optional(size_dev_levels[0].copy()),
                        size_keys=Optional(size_dev_keys[0].copy()),
                    )
                except error:
                    # ON A RAISE the queue is drained while this frame still
                    # owns the weights' host words, then the same error passes
                    try:
                        ctx.synchronize()
                    except:
                        pass
                    _ = len(size_state) + len(ws)
                    raise error^
            else:
                sizes = run_tree_layout_traced(
                    device_plan,
                    ctx, n_rows, tree_folds if feature_fraction < 1 else fold_counts, max_depth,
                    tree_cindex, stats, row_index, lcur,
                    Float32(0.0), Float32(0.0),
                    splits, leaf_values, leaf_offsets, ws,
                    trace, stage_times, _tree_tag(iteration),
                    need_estimation,
                    use_subtraction, not need_estimation,
                    learning_rate, l2_leaf_reg,
                    one_hot=one_hot,
                    score_function=score_function,
                    approx_dim=approx_dim,
                    mags_dev=mags_opt^,
                    # `MultiLogitOptimization` is set ONLY for MultiClass
                    # (`multiclass_targets.cpp:32-35`); OneVsAll has no pinned
                    # class, so its histogram carries every plane and the
                    # score needs no extra leaf contribution.
                    multiclass_optimization=objective
                    == OBJECTIVE_MULTICLASS,
                    # `options.RandomStrength *= randomStrengthMult`
                    # (`greedy_subsets_searcher.h:76`). The multiply happens
                    # HERE, in the boosting loop, exactly as their
                    # `CreateStructureSearcher` does it -- the searcher
                    # receives one number and never sees `mult`.
                    random_strength=Float32(
                        noise_mult * Float64(random_strength)
                    ),
                    random_seed=tree_seed,
                )
            comptime if size_reg:
                # (lane w1089d) model_size_reg: the grown tree's splits
                # marked for the trees after it (host integers over the
                # tree's levels, the levels its gates kept)
                var size_columns = List[Int](capacity=len(splits))
                for i in range(len(splits)):  # driver-loop: over the grown tree's levels
                    size_columns.append(Int(splits[i].feature_id))
                _ = size_state[0].mark_columns(size_columns)
            loop_times.stop_host("iter_tree_search", t_sym)

        # lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): the search
        # above drained the queue, so the previous tree's deferred
        # estimation is complete; take its values and append its model
        # before this tree's estimation reuses the staging.
        comptime if IDN_GBDT_SYM_EST_DEFER_DRAIN:
            _settle_deferred_tree(
                ctx, est_ws, model, deferred_splits, has_deferred_tree,
                approx_dim, learning_rate, not_pd_total, trace, stage_times,
            )
        var t_sym_est = loop_times.start()
        if need_estimation and not non_symmetric:
            # ---- their estimation loop (`doc_parallel_boosting.h:
            # 371-385`): ONE TASK PER PERMUTATION, each on its own dataset
            # and its own cursor, all estimating the SAME structure.
            #
            #     for (permutation = 0; permutation < permutationCount; ++permutation) {
            #         estimator.AddEstimationTask(*(learnTarget[permutation]),
            #                                     dataSet.GetDataSetForPermutation(permutation),
            #                                     (*learnCursors)[permutation],
            #                                     &iterationModels[permutation]);
            #     }
            #
            # The permutation the tree was GROWN on inherits the searcher's
            # partition; the others compute their own, because a row's leaf
            # depends on that permutation's CTR columns and the searcher
            # never looked at them.
            var sym_defer_est = False
            comptime if IDN_GBDT_SYM_EST_DEFER_DRAIN:
                # (`not monotone`: a compile-time word)
                sym_defer_est = (not monotone) and perm_count == 1 and not has_test
            comptime if monotone:
                # (lane w1089d) the grown tree's linear order, staged once
                # for the tree's estimation tasks (one copy; each task's own
                # drain settles it before the next tree stages again)
                if approx_dim == 1:
                    iso_fit[0].stage_leaf_order(ctx, splits)
            for p in range(perm_count):
                var pv = List[Float32]()
                comptime if monotone:
                    # (lane w1089d) the tasks of the branches below, each
                    # walk projected onto the constraint
                    # (`_estimate_and_apply[True]`). (lane w1089h) The leaves
                    # of a loss of several outputs are not projected
                    # (`isotonic_body` rule 6): its tasks are the plain ones
                    # below
                    var iso_task = approx_dim == 1
                    if iso_task and p == learn_p:
                        # (lane w1089f) the grouped losses' buffers, as the
                        # plain task below takes them
                        var iso_query = Optional[QuerywiseTargetBuffers]()
                        if is_querywise:
                            iso_query = Optional(query_buffers.value().handles())
                        var iso_pairs = Optional[PairwiseTargetBuffers]()
                        if is_pair_logit:
                            iso_pairs = Optional(pair_buffers.value().handles())
                        var iso_yeti = Optional[YetiRankTargetBuffers]()
                        var iso_yeti_seed = UInt64(0)
                        if is_yeti_rank:
                            iso_yeti = Optional(yeti_buffers.value().handles())
                            iso_yeti_seed = yeti_rand.next_uniform_l()
                        var iso_rank = Optional[DeviceBuffer[DType.float32]]()
                        if rank.__bool__():
                            iso_rank = Optional(rank.value().raw.copy())
                        _estimate_and_apply[True](
                            ctx, n_rows, approx_dim, len(sizes), sizes,
                            leaf_offsets,
                            sym_rows, targets, weights, has_weights,
                            cursors[p],
                            objective, alpha, estimator_alpha, logloss_border,
                            l2_leaf_reg, est_sm, leaf_estimation_method,
                            num_classes, leaf_estimation_iterations,
                            learning_rate,
                            pv, not_pd_total,
                            trace, stage_times,
                            _tree_tag(iteration) + ".perm" + String(p)
                            + ".leaves.estimated",
                            est_ws,
                            iso_query^,
                            iso_pairs^,
                            iso_yeti^,
                            iso_yeti_seed,
                            rank_derivatives=iso_rank^,
                            iso=Optional(iso_fit[0].leaf_order()),
                        )
                    elif iso_task:
                        var iso_bins = ctx.enqueue_create_buffer[DType.uint32](
                            n_rows
                        )
                        compute_bins_for_model(
                            ctx, layout_for_test, splits, len(splits),
                            perm_cindexes[p], n_rows, iso_bins,
                        )
                        var iso_part = partition_from_bins(
                            ctx, iso_bins, n_rows, len(sizes)
                        )
                        _estimate_and_apply[True](
                            ctx, n_rows, approx_dim, len(iso_part.sizes),
                            iso_part.sizes, iso_part.offsets,
                            iso_part.row_index, targets, weights, has_weights,
                            cursors[p],
                            objective, alpha, estimator_alpha, logloss_border,
                            l2_leaf_reg, est_sm, leaf_estimation_method,
                            num_classes, leaf_estimation_iterations,
                            learning_rate,
                            pv, not_pd_total,
                            trace, stage_times,
                            _tree_tag(iteration) + ".perm" + String(p)
                            + ".leaves.estimated",
                            est_ws,
                            iso=Optional(iso_fit[0].leaf_order()),
                        )
                    if iso_task:
                        if p == est_p:
                            leaf_values.clear()
                            # driver-loop: over the leaf values (leaves x approx_dim)
                            for i in range(len(pv)):
                                leaf_values.append(pv[i])
                        continue
                if p == learn_p:
                    var q_est = Optional[QuerywiseTargetBuffers]()
                    if is_querywise:
                        q_est = Optional(query_buffers.value().handles())
                    var p_est = Optional[PairwiseTargetBuffers]()
                    if is_pair_logit:
                        p_est = Optional(pair_buffers.value().handles())
                    var y_est = Optional[YetiRankTargetBuffers]()
                    var y_seed = UInt64(0)
                    if is_yeti_rank:
                        y_est = Optional(yeti_buffers.value().handles())
                        # this tree's second draw: the estimation stream's seed
                        y_seed = yeti_rand.next_uniform_l()
                    var rank_est = Optional[DeviceBuffer[DType.float32]]()
                    if rank.__bool__():
                        rank_est = Optional(rank.value().raw.copy())
                    _estimate_and_apply(
                        ctx, n_rows, approx_dim, len(sizes), sizes,
                        leaf_offsets,
                        sym_rows, targets, weights, has_weights,
                        cursors[p],
                        objective, alpha, estimator_alpha, logloss_border,
                        l2_leaf_reg, est_sm, leaf_estimation_method,
                        num_classes, leaf_estimation_iterations,
                        learning_rate,
                        pv, not_pd_total,
                        trace, stage_times,
                        _tree_tag(iteration) + ".perm" + String(p)
                        + ".leaves.estimated",
                        est_ws,
                        q_est^,
                        p_est^,
                        y_est^,
                        y_seed,
                        # lane fix-g1-gbdt: one task per tree and no eval
                        # set, so nothing below needs the values this tree
                        defer_tail=sym_defer_est, rank_derivatives=rank_est^,
                    )
                else:
                    var d_bins = ctx.enqueue_create_buffer[DType.uint32](
                        n_rows
                    )
                    # DEPTH IS `len(splits)`, NOT `max_depth`: a tree that
                    # stopped growing early has fewer splits, and
                    # `len(sizes)` is `1 << len(splits)` either way.
                    compute_bins_for_model(
                        ctx, layout_for_test, splits, len(splits),
                        perm_cindexes[p], n_rows, d_bins,
                    )
                    var part = partition_from_bins(
                        ctx, d_bins, n_rows, len(sizes)
                    )
                    _estimate_and_apply(
                        ctx, n_rows, approx_dim, len(part.sizes),
                        part.sizes, part.offsets,
                        part.row_index, targets, weights, has_weights,
                        cursors[p],
                        objective, alpha, estimator_alpha, logloss_border,
                        l2_leaf_reg, est_sm, leaf_estimation_method,
                        num_classes, leaf_estimation_iterations,
                        learning_rate,
                        pv, not_pd_total,
                        trace, stage_times,
                        _tree_tag(iteration) + ".perm" + String(p)
                        + ".leaves.estimated",
                        est_ws,
                    )
                # the EXPORTED ensemble is the estimation permutation's
                # (`doc_parallel_boosting.h:526-528`); the others exist to
                # carry their own cursors forward and their weak models are
                # never read, so they are not accumulated.
                if p == est_p:
                    leaf_values.clear()
                    # driver-loop: over the leaf values (leaves x approx_dim)
                    for i in range(len(pv)):
                        leaf_values.append(pv[i])
        # TOMBSTONE: MOJOLEARN_SYM_DERIV_FUSED and MOJOLEARN_SYM_LEAF_FROM_STATS (both DROPPED-noise) deleted 2026-10-09 on lane/owed-deletions-D1 (the
        # tree's fused tail: the next gradient pass and the stats-leaf readback); code recoverable at b639a2bd2.
        # Restore: git apply experiments/removed/MOJOLEARN_SYM_DERIV_FUSED.patch / MOJOLEARN_SYM_LEAF_FROM_STATS.patch.
        loop_times.stop_host("iter_symmetric_estimate", t_sym_est)
        _ = len(sizes)

        var t_append = loop_times.start()
        # their `result[i].AddWeakModel(iterationModels[i])` (`:398`).
        # `Rescale(step)` is folded into `add_model_value_kernel`, so the
        # stored values are UNSCALED and the rate is applied on the way out.
        if non_symmetric:
            # the `TAdditiveModel<TNonSymmetricTree>` instantiation; the
            # rate was folded into the tree's values above
            model.add_non_symmetric_model(ns_trees.pop())
        else:
            # lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): a tree whose
            # estimation tail is still queued is appended by
            # `_settle_deferred_tree` once its values are home
            var deferred_now = False
            comptime if IDN_GBDT_SYM_EST_DEFER_DRAIN:
                if len(est_ws) > 0 and len(est_ws[0].pending) > 0:
                    deferred_now = True
                    deferred_splits = splits.copy()
                    has_deferred_tree = True
            if not deferred_now:
                var structure = TObliviousTreeStructure()
                # driver-loop: over the tree splits (depth)
                for i in range(len(splits)):
                    structure.splits.append(splits[i])
                var weak = TObliviousTreeModel(structure^)
                # their `Dim` / `OutputDim()` (`oblivious_model.h:130-133`): the
                # number of approxes a leaf carries. `MakeEstimationResult` already
                # projected the walker's `numClasses`-wide point down to this, so
                # a MultiClass leaf holds `numClasses - 1` values and the model's
                # dimension matches the CURSOR's, not the walker's.
                weak.dim = approx_dim
                # DEVIATION 256, justified UNPINNED: IDENTITY_PATHS row 9 names
                # the LEAF RESCALE, and this multiply is it -- the device half
                # was already closed as the cursor-update fma
                # (`add_model_value_kernel`, `39a0d88`), and what remains is one
                # correctly-rounded HOST Float32 multiply with no chain to
                # contract and no device flush policy in play, so its bits are
                # the same on every host.
                # driver-loop: over the leaf values (leaves x approx_dim)
                for i in range(len(leaf_values)):
                    weak.leaf_values.append(rescaled_leaf(leaf_values[i], learning_rate))
                model.add_weak_model(weak^)
        loop_times.stop_host("iter_model_append", t_append)

        # ---- their `AppendModels(..., learnCursors, testCursor)` -----
        # (`doc_parallel_boosting.h:391-396`): the SAME weak model goes on
        # to the held-out cursor. One tree at a time, through the
        # ROW-WISE apply, because the partition-wise one only knows rows
        # the tree was grown on.
        # TOMBSTONE: MOJOLEARN_GBDT_EVAL_FUSED (NEUTRAL) deferred held-out loss deleted 2026-11-15 by
        # lane/expdel-05-trees; code recoverable at 70801eb24c.
        # Restore: git apply experiments/removed/MOJOLEARN_GBDT_EVAL_FUSED.patch
        if has_test:
            _apply_last_tree_to_test(
                ctx, model, layout_for_test, test.value(), approx_dim,
                learning_rate,
            )
            var t_loss = _test_loss(
                ctx, test.value(), objective, num_classes, alpha,
                logloss_border, approx_dim,
            )
            test_losses.append(t_loss)
            # `DetectOverfitting(testError, detector, ...)`
            # (`overfitting_detector.h:25-34`)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                stopped_early = True
                if detector.is_sklearn() and model.size() > kept_from:
                    # lane w707: a scikit-learn class's train_score_ holds
                    # one loss per kept stage; the break left out the loss
                    # of the stage before the last (CatBoost's own order)
                    losses.append(
                        -Float64(h_fv.unsafe_ptr().unsafe_load(0)) / loss_norm
                    )
                break

        # the device `functionValue` read alongside this iteration's
        # gradients: the loss AFTER THE PREVIOUS TREE (their accumulation
        # is `-w * (val - relev)^2`, `pointwise_targets.cu:311`, so the
        # positive loss is its negation). Iteration 0's value is the
        # baseline and is not a tree's loss, so it is dropped (but for
        # HistGradientBoosting's score list: `kept_from`), and the
        # LAST tree's loss comes from one extra gradient pass below.
        if len(losses) < n_estimators:
            var v = Float64(h_fv.unsafe_ptr().unsafe_load(0))
            # `size()` counts either shape (the non-symmetric ensemble's
            # trees are in `non_symmetric_models`)
            var trees_so_far = model.size()
            if has_deferred_tree:
                # lane fix-g1-gbdt: this tree's model is appended later
                trees_so_far += 1
            if trees_so_far > kept_from:
                losses.append(ranking_loss(objective, v) if rank.__bool__() else -v / loss_norm)

    # lane fix-g1-gbdt (`IDN_GBDT_SYM_EST_DEFER_DRAIN`): the last tree's
    # deferred estimation
    comptime if IDN_GBDT_SYM_EST_DEFER_DRAIN:
        _settle_deferred_tree(
            ctx, est_ws, model, deferred_splits, has_deferred_tree,
            approx_dim, learning_rate, not_pd_total, trace, stage_times,
        )
    # `fit_loop_`: ONE drain after the last tree's last launch (the final
    # loss pass below is not part of the loop), then the clock. The rounds
    # executed are the trees this fit added (one per round; a multi-
    # dimensional loss's tree carries every class).
    ctx.synchronize()
    _ = len(perm_cindexes)  # past the drain: the last tree's queued launches read all four (lane w697c)
    _ = len(cursors)
    _ = len(tree_cindexes)
    _ = len(boot_seeds)
    _ = len(level_draw)  # the drawn rows' host words: every tree's queued copy of them is drained by its search
    _ = len(iso_fit)  # (lane w1089d) the monotone fit's staged cell signs and leaf order, past the drain above
    _ = len(size_state) + len(size_dev_levels) + len(size_dev_keys) + len(pw_sized) + len(pw_iso)  # (lane w1089e) the model_size_reg fit's keys and rows, host and device, past the drain above
    var fit_loop = fit_loop_stop(fit_loop_t0, model.size() - fit_loop_trees_before)
    loop_times.stop_host("fit_total", t_loop)
    loop_times.report()

    # the final tree's loss: one more `functionValue` pass over the settled
    # cursor, through the SAME per-block-partials + fixed-order fold as the
    # loop's pass -- this launch still handed the 1-float `fv` where the
    # kernel now stores per-block partials, which under-read the loss by
    # ~n_blocks and wrote past the buffer (caught by the predict repro:
    # replay 36.52 vs a claimed 8.91 final loss, ratio ~= the block count).
    var final_blocks = mse_blocks
    if objective == OBJECTIVE_MULTIRMSE:
        final_blocks = multilogit_blocks(n_rows)
        launch_multi_rmse_value_and_der[True](
            ctx, num_classes, n_rows, targets, n_rows,
            weights, has_weights,
            cursor, n_rows, row_index, False,
            fv_part, True,
            stats, n_rows,
            mag_part, False,
        )
    elif objective == OBJECTIVE_MULTICLASS_OVA:
        final_blocks = multilogit_blocks(n_rows)
        launch_one_vs_all_value_and_der[True](
            ctx, num_classes, n_rows, targets, weights, has_weights,
            cursor, n_rows, row_index, False,
            fv_part, True,
            stats, n_rows,
            mag_part, False,
        )
    elif objective == OBJECTIVE_MULTICLASS:
        final_blocks = multilogit_blocks(n_rows)
        launch_multilogit_value_and_der_search(
            ctx, num_classes, n_rows, targets, weights, has_weights,
            cursor, n_rows, row_index, False,
            fv_part, True,
            stats, n_rows,
            mag_part, False,
        )
    elif is_querywise:
        launch_query_rmse_with[False](
            ctx, query_buffers.value(), cursor, False,
            stats, fv_part, True, mag_part, False,
        )
    elif is_pair_logit:
        final_blocks = pair_buffers.value().blocks()
        launch_pair_logit_with[False, False](
            ctx, pair_buffers.value(), cursor, False,
            stats, fv_part, True, mag_part, False,
        )
    elif rank.__bool__():
        rank.value().metric_state.metric(ctx, targets, cursor, n_rows, fv_part, objective, weights, has_weights)
        final_blocks = 1
    elif is_yeti_rank:
        # YetiRank has no function value (`FillBuffer(FunctionValue, 0)`,
        # `kernel.h:421-423`): the final learn loss is 0 and no draw is taken
        launch_yeti_rank_zero_value(ctx, fv_part, mse_blocks)
    else:
        launch_approximate[False](
            ctx, objective, targets, weights, Int32(n_rows), cursor,
            Int32(1) if has_weights else Int32(0),
            alpha, logloss_border,
            stats, fv_part, Int32(1),
            mag_part, Int32(0),
            mse_blocks,
        )
    ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
        fv_part.unsafe_ptr(), Int32(final_blocks), fv.unsafe_ptr(),
        grid_dim=1, block_dim=256,
    )
    # ================= DEVIATION 2002, LEG 2 =================
    # THE POISONED FINAL-LOSS WORD, the whole-fit backstop across every
    # grow policy this loop drives. The 134 loaded window measured fits
    # returning with `mse -0.0` because a dead Metal context silently
    # stopped delivering readbacks: `h_fv` kept its stale +0.0 and
    # `-0.0 / n` became the reported train loss. The host plants a
    # poison BIT PATTERN in the word before the copy is enqueued; on a
    # live device the drain overwrites it with the accumulated
    # `functionValue`, and the exact poison bits surviving means the
    # loss was NEVER DELIVERED -- so the fit raises rather than record
    # a loss it never computed. Bit-compared, not value-compared, so a
    # legitimate loss of ANY value (including a constant-target fit's
    # exact -0.0) passes: only non-delivery fails, which cannot happen
    # on a live in-order queue with the synchronize below.
    # gbdt/sabotage/w1084b_final_loss_undelivered.patch takes the copy
    # away to fake exactly that signature.
    # =========================================================
    h_fv.unsafe_ptr().unsafe_bitcast[UInt32]().unsafe_store(
        0, DEAD_DEVICE_POISON
    )
    ctx.enqueue_copy(dst_ptr=h_fv.unsafe_ptr(), src_buf=fv)
    ctx.synchronize()
    _ = fv_part^  # past the drain (step-33 race class, device side)
    _ = fv^  # past the drain (step-33 race class, device side)
    # past the drain too: the final loss launch only queues, and reads or writes all four (lane w697b)
    _ = len(cursor)
    _ = len(row_index)
    _ = len(stats)
    _ = len(mag_part)
    if (
        h_fv.unsafe_ptr().unsafe_bitcast[UInt32]().unsafe_load(0)
        == DEAD_DEVICE_POISON
    ):
        raise Error(
            "refusing to return this fit -- the final"
            " train loss was never delivered (the host-side poison"
            " survived the drain). This is the dead/saturated-device"
            " signature (Metal context death under load): fits in this"
            " state return empty models and a stale mse of -0.0 with no"
            " error, so the fit raises instead. The process's GPU"
            " context is not trustworthy; restart the process on a"
            " quieter box."
        )
    var final_value = Float64(h_fv.unsafe_ptr().unsafe_load(0))
    losses.append(ranking_loss(objective, final_value) if rank.__bool__() else -final_value / loss_norm)
    # DEVIATION 74, MEASURED RATHER THAN ARGUED. A nonzero count means
    # some leaf's Hessian was not positive definite, Cholesky stopped, and
    # that leaf took a gradient step instead of a Newton one -- silently,
    # because their `CB_ENSURE(info >= 0)` passes on exactly that. Printed
    # rather than raised, because the behaviour is THEIRS and the point is
    # to know whether it happens at all.
    if not_pd_total != 0:
        print(
            "  [deviation 74] Cholesky found a non-positive-definite"
            " Hessian in", not_pd_total,
            "leaf-blocks over this fit; those leaves took their gradient"
            " fallback, as CatBoost's own dposv does",
        )

    stage_times.report(
        grow_policy_name(grow_policy) + " fit (doc-parallel boosting)"
    )

    _ = tree_states^  # the level state's buffers before the context's
    return FitResult(
        losses^, test_losses^, detector.best_iteration, stopped_early,
        tree_ctr^, fit_loop^, List[Float64](),
    )


def model_approx_dim(model: TAdditiveModel) raises -> Int:
    """`OutputDim()` of the ensemble (`oblivious_model.h:130-133`).

    Every weak model in one ensemble has the same `Dim`; disagreement is a
    corrupted model rather than a case to handle, so it raises. An empty
    ensemble is one-dimensional, which is what a zero-tree predict returns.
    """
    if model.size() == 0:
        return 1
    if not model.is_oblivious():
        # `TNonSymmetricTree::OutputDim()` (`non_symmetric_tree.h:179-182`),
        # the same one-dim-per-ensemble rule
        var nd = model.non_symmetric_models[0].dim
        for t in range(1, model.size()):
            if model.non_symmetric_models[t].dim != nd:
                raise Error(
                    "non-symmetric tree " + String(t) + " has dim "
                    + String(model.non_symmetric_models[t].dim)
                    + " but tree 0 has " + String(nd)
                )
        if nd < 1:
            raise Error("model dim is " + String(nd))
        return nd
    var d = model.weak_models[0].dim
    for t in range(1, model.size()):
        if model.weak_models[t].dim != d:
            raise Error(
                "tree " + String(t) + " has dim "
                + String(model.weak_models[t].dim)
                + " but tree 0 has " + String(d)
            )
    if d < 1:
        raise Error("model dim is " + String(d))
    return d


#: THE PREDICT'S CAPTURE (lane w520-s4a; gbdt/models/kernel/stage_capture.mojo): 0 none (the ordinary predict),
#: PREDICT_CAPTURE_STAGED the cursor after each tree (stage k: the first k trees' sum, the bias included),
#: PREDICT_CAPTURE_PER_TREE each tree's own value alone (the cursor zeroed before each tree, no bias).
comptime PREDICT_CAPTURE_STAGED = 1
comptime PREDICT_CAPTURE_PER_TREE = 2
#: (lane w707) a model of ONE TREE PER CLASS PER STAGE (gbdt/methods/stage_boosting.mojo): the cursor after each stage's
#: last tree, `n_stages` stages of model.size() / n_stages non-symmetric trees
comptime PREDICT_CAPTURE_CLASS_STAGES = 3


def predict(
    model: TAdditiveModel,
    ctx: DeviceContext,
    n_rows: Int,
    fold_counts: List[Int],
    mut cindex: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    one_hot: List[Bool] = List[Bool](),
    start: Int = 0,
) raises:
    """`_predict_body` with no capture: the ordinary predict (every caller before lane w520-s4a). `start`:
    `seed_cursor`'s."""
    # (`stage` is not read with no capture; a view of cursor under another origin, since cursor is also passed mut)
    _predict_body[0](
        model, ctx, n_rows, fold_counts, cindex, cursor, cursor.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), 0,
        one_hot, start,
    )


def predict_capture[capture: Int](
    model: TAdditiveModel,
    ctx: DeviceContext,
    n_rows: Int,
    fold_counts: List[Int],
    mut cindex: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    mut stage: DeviceBuffer[DType.float32],
    n_stages: Int,
    one_hot: List[Bool] = List[Bool](),
    start: Int = 0,
) raises:
    """The predict with its cursor captured into `stage` (approx_dim x n_rows x n_stages words, the layout of
    gbdt/models/kernel/stage_capture.mojo) after every tree (`PREDICT_CAPTURE_*`): the trees are launched one at a
    time (the same kernels and the same adds in the same order, so the cursor's bits are the ordinary predict's), one
    capture launch after each. A staged capture of a model of fewer trees than `n_stages` repeats its last stage. Only
    a caller of the staged methods or apply runs it."""
    comptime assert capture == PREDICT_CAPTURE_STAGED or capture == PREDICT_CAPTURE_PER_TREE or (
        capture == PREDICT_CAPTURE_CLASS_STAGES), "a capture kind"
    if n_stages < 1:
        raise Error("predict_capture: n_stages must be positive, got " + String(n_stages))
    if capture == PREDICT_CAPTURE_CLASS_STAGES and (model.is_oblivious() or model.size() % n_stages != 0):
        raise Error("predict_capture: a class-stage capture reads whole stages of non-symmetric trees, got "
            + String(model.size()) + " trees for " + String(n_stages) + " stages")
    if capture == PREDICT_CAPTURE_PER_TREE and n_stages != model.size():
        raise Error("predict_capture: a per-tree capture holds one stage per tree (" + String(model.size())
            + "), got " + String(n_stages))
    # (lane w693) tree t's cursor goes to stage t: fewer stages than trees wrote past `stage` (a whole-model link sent
    # as one stage did; it is the ordinary predict now, train.mojo `predict_capture_linked_into`)
    if capture == PREDICT_CAPTURE_STAGED and n_stages < model.size():
        raise Error("predict_capture: a staged capture holds at least one stage per tree (" + String(model.size())
            + "), got " + String(n_stages))
    # (w570: the stage pointer under the parameter's origin, as `predict` hands its own above)
    _predict_body[capture](
        model, ctx, n_rows, fold_counts, cindex, cursor, stage.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n_stages,
        one_hot, start,
    )
    _ = stage.unsafe_ptr()  # the captures were written through the pointer above, before the body's drain


def _capture_stages(
    ctx: DeviceContext,
    mut cursor: DeviceBuffer[DType.float32],
    stage: MutPointer[Float32, MutAnyOrigin],
    n_rows: Int,
    approx_dim: Int,
    n_stages: Int,
    first: Int,
    count: Int,
) raises:
    """One capture launch: stages `first` .. `first + count - 1` take the cursor (stage_capture.mojo). Enqueue only."""
    if count < 1 or n_rows < 1:
        return
    var blocks = min((n_rows + 255) // 256, 1024)
    ctx.enqueue_function[stage_capture_kernel](
        cursor.unsafe_ptr(), stage, Int32(n_rows), Int32(approx_dim), Int32(n_stages), Int32(first), Int32(count),
        grid_dim=(blocks, 1, 1), block_dim=(256, 1, 1),
    )


def _predict_body[capture: Int](
    model: TAdditiveModel,
    ctx: DeviceContext,
    n_rows: Int,
    fold_counts: List[Int],
    mut cindex: DeviceBuffer[DType.uint32],
    mut cursor: DeviceBuffer[DType.float32],
    stage: MutPointer[Float32, MutAnyOrigin],
    n_stages: Int,
    one_hot: List[Bool],
    start: Int,
) raises:
    """Apply a stored ensemble by EVALUATING every tree (`capture` 0; `predict_capture` for the others: `stage` and
    `n_stages` are read only then).

    Their `TAdditiveModel` prediction: sum over weak models. The learning
    rate is already in the stored leaf values (`Rescale(step)`), so nothing
    here reapplies it.

    This is the path that works on rows the model was never grown on, which
    the partition-based `add_model_value_kernel` cannot do. On the learn set
    the two must agree exactly, and `boosting_check` asserts that.

    THE ENSEMBLE IS PACKED ONCE. This used to create eight buffers, fill
    them and `ctx.synchronize()` PER TREE, which at ~191 us per drain plus
    the allocations made the host loop cost as much as the kernels: our
    artifact, not theirs -- their evaluator holds the whole model resident
    and their `AddObliviousTreeImpl` launches back to back on one stream.
    Now the per-level split records of every tree and every tree's leaf
    values go up in five copies total, the launches are enqueued back to
    back exactly as their stream takes them, and the ONE drain at the end
    is what makes `cursor` readable."""
    var layout = build_layout(fold_counts, one_hot)
    var approx_dim = model_approx_dim(model)

    # the model's bias IS the cursor's starting value
    # (`modelToExport.SetBias(cursors->StartingPoint)`,
    # `doc_parallel_boosting.h:434`): a fit under `boost_from_average`
    # grew every tree against a cursor seeded there, so an apply that
    # started at zero would return the residual, not the target.
    seed_cursor(ctx, cursor, model.bias, model.bias_rest, n_rows, approx_dim, start)

    if not model.is_oblivious():
        # THE NON-SYMMETRIC SHAPE (DEVIATION 259): their
        # `TAddModelDocParallel<TNonSymmetricTree>`, one tree at a time --
        # bins off the model, `AddBinModelValues` onto the cursor
        # (`add_non_symmetric_tree_doc_parallel.cpp:182-206`). Each tree
        # drains once (its bins buffer is per tree); that is a fixed
        # per-tree cost on a path that runs once per predict, stated
        # rather than hidden, and the packed-once form the oblivious arm
        # below takes is the fix if anyone measures a need.
        # lane/fam-gbdt (IDN_NS_PREDICT_PACKED): the ensemble packed once,
        # the same kernels back to back, one drain
        # TOMBSTONE: MOJOLEARN_GBDT_NS_PREDICT_BITVEC (DELETE-ARM, opt-in arm, never tested or measured, rule a) deleted 2026-11-15 by lane/expdel2-44-trees; code recoverable at 4cdd684efa.
        # Restore: git apply experiments/removed/MOJOLEARN_GBDT_NS_PREDICT_BITVEC.patch; record in docs/TOMBSTONES.md.
        # (Sweep 2026-11-15: its folded False read and gbdt/models/ns_bitvector_predict.mojo removed.)
        comptime if capture == PREDICT_CAPTURE_CLASS_STAGES:
            # (lane w707) one tree per class per stage: the same adds, the cursor captured after each stage's last tree
            var per_stage = model.size() // n_stages
            for t in range(model.size()):  # driver-loop: over the trees of the model
                add_non_symmetric_tree_to_cursor(
                    ctx, layout, model.non_symmetric_models[t], cindex, n_rows, cursor,
                )
                if (t + 1) % per_stage == 0:
                    _capture_stages(ctx, cursor, stage, n_rows, approx_dim, n_stages, t // per_stage, 1)
            ctx.synchronize()
            return
        comptime if capture != 0:
            # a capture (lane w520-s4a): the trees one at a time (the packed form's same kernels and adds, its own
            # comment says so), the cursor captured after each
            for t in range(model.size()):  # driver-loop: over the trees of the model
                comptime if capture == PREDICT_CAPTURE_PER_TREE:
                    enqueue_fill(ctx, cursor, Float32(0.0))
                add_non_symmetric_tree_to_cursor(
                    ctx, layout, model.non_symmetric_models[t], cindex,
                    n_rows, cursor,
                )
                _capture_stages(ctx, cursor, stage, n_rows, approx_dim, n_stages, t, 1)
            comptime if capture == PREDICT_CAPTURE_STAGED:
                _capture_stages(ctx, cursor, stage, n_rows, approx_dim, n_stages, model.size(),
                                n_stages - model.size())
            ctx.synchronize()
            return
        comptime if IDN_NS_PREDICT_PACKED:
            add_non_symmetric_trees_packed(
                ctx, layout, model.non_symmetric_models, cindex, n_rows,
                cursor,
            )
        else:
            for t in range(model.size()):
                add_non_symmetric_tree_to_cursor(
                    ctx, layout, model.non_symmetric_models[t], cindex,
                    n_rows, cursor,
                )
            ctx.synchronize()
        return

    # pack every tree's per-level records and leaf values, flat.
    # `total_leaves` counts VALUES, so it carries the approx dimension.
    var total_levels = 0
    var total_leaves = 0
    for t in range(model.size()):  # small-loop(model: one entry per tree): sums tree depths to size the apply buffers
        total_levels += model.weak_models[t].structure.get_depth()
        total_leaves += (
            (1 << model.weak_models[t].structure.get_depth()) * approx_dim
        )
    if model.size() == 0:
        comptime if capture == PREDICT_CAPTURE_STAGED:
            _capture_stages(ctx, cursor, stage, n_rows, approx_dim, n_stages, 0, n_stages)  # every stage: the bias
        ctx.synchronize()
        return

    # Constant trees have one leaf and no split records. Keep a valid
    # placeholder origin for the kernel's unused split pointers when the
    # entire ensemble is constant. Positive-depth packing stays unchanged.
    var split_capacity = max(total_levels, 1)
    var d_off = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
    var d_shift = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
    var d_mask = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
    var d_bin = ctx.enqueue_create_buffer[DType.uint32](split_capacity)
    var d_eq = ctx.enqueue_create_buffer[DType.uint8](split_capacity)
    var d_vals = ctx.enqueue_create_buffer[DType.float32](total_leaves)
    var h_off = ctx.enqueue_create_host_buffer[DType.uint32](split_capacity)
    var h_shift = ctx.enqueue_create_host_buffer[DType.uint32](split_capacity)
    var h_mask = ctx.enqueue_create_host_buffer[DType.uint32](split_capacity)
    var h_bin = ctx.enqueue_create_host_buffer[DType.uint32](split_capacity)
    var h_eq = ctx.enqueue_create_host_buffer[DType.uint8](split_capacity)
    var h_vals = ctx.enqueue_create_host_buffer[DType.float32](total_leaves)
    if total_levels == 0:
        h_off.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_shift.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_mask.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_bin.unsafe_ptr().unsafe_store(0, UInt32(0))
        h_eq.unsafe_ptr().unsafe_store(0, UInt8(0))

    var lvl = 0
    var leaf = 0
    # driver-loop: over the trees of the model
    for t in range(model.size()):
        ref weak = model.weak_models[t]
        var depth = weak.structure.get_depth()
        # driver-loop: over the tree depth (split records)
        for level in range(depth):
            ref cf = layout.features[
                Int(weak.structure.splits[level].feature_id)
            ]
            h_off.unsafe_ptr().unsafe_store(
                lvl, cf.offset * UInt32(n_rows)
            )
            h_shift.unsafe_ptr().unsafe_store(lvl, cf.shift)
            h_mask.unsafe_ptr().unsafe_store(lvl, cf.mask)
            h_bin.unsafe_ptr().unsafe_store(
                lvl, UInt32(Int(weak.structure.splits[level].bin_idx))
            )
            # THE PREDICATE COMES OFF THE MODEL, and the layout only
            # confirms it. Their `TAddModelDocParallel::AddTask` switches
            # on `split.SplitType` and asserts the dataset agrees --
            # `if (split.SplitType == EBinSplitType::TakeBin)
            #  CB_ENSURE(dataSet.IsOneHot(split.FeatureId)); else
            #  CB_ENSURE(!dataSet.IsOneHot(...))`
            # (`add_oblivious_tree_model_doc_parallel.cpp:139-144`). This
            # used to read the layout alone, which is fine while the layout
            # that grew the tree is still in hand and not fine for a model
            # read back from a file: the file, not the caller's fold
            # counts, has to say what the predicate is.
            var take_bin = (
                Int(weak.structure.splits[level].split_type)
                == BIN_SPLIT_TAKE_BIN
            )
            if take_bin != cf.one_hot_feature:
                raise Error(
                    "tree " + String(t) + " level " + String(level)
                    + " is a "
                    + String("TakeBin" if take_bin else "TakeGreater")
                    + " split on feature "
                    + String(Int(weak.structure.splits[level].feature_id))
                    + ", which the layout says is "
                    + String("one-hot" if cf.one_hot_feature else "ordered")
                )
            h_eq.unsafe_ptr().unsafe_store(
                lvl, UInt8(1) if take_bin else UInt8(0)
            )
            lvl += 1
        var n_values = (1 << depth) * approx_dim
        # driver-loop: over the tree's leaf values (leaves x approx_dim)
        for i in range(n_values):
            var v = Float32(0.0)
            if i < len(weak.leaf_values):
                v = weak.leaf_values[i]
            h_vals.unsafe_ptr().unsafe_store(leaf + i, v)
        leaf += n_values
    ctx.enqueue_copy(dst_buf=d_off, src_ptr=h_off.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_shift, src_ptr=h_shift.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_mask, src_ptr=h_mask.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_bin, src_ptr=h_bin.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_eq, src_ptr=h_eq.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=d_vals, src_ptr=h_vals.unsafe_ptr())

    # `AddObliviousTreeImpl` per tree, back to back on one stream, their
    # own launch shape (`add_model_value.cu`); no drain between trees.
    var wide = (n_rows + 255) // 256
    if wide > 1024:
        wide = 1024
    # lane/fam2-gbdt F3 / F4: the same per-row ordered adds in fewer
    # launches (`gbdt/models/kernel/add_bin_values.mojo`)
    var grouped = False
    comptime if IDN_PREDICT_FOUR and capture == 0:  # a capture launches one tree at a time (lane w520-s4a)
        var tree_depths = List[Int](capacity=model.size())
        for t in range(model.size()):  # small-loop(model: one entry per tree): collects tree depths for the apply dispatch
            tree_depths.append(model.weak_models[t].structure.get_depth())
        launch_oblivious_apply_four(
            ctx, cindex, d_off, d_shift, d_mask, d_bin, d_eq, d_vals,
            tree_depths, n_rows, cursor, approx_dim,
        )
        grouped = True
    if not grouped:
        lvl = 0
        leaf = 0
        for t in range(model.size()):
            comptime if capture == PREDICT_CAPTURE_PER_TREE:
                enqueue_fill(ctx, cursor, Float32(0.0))  # each tree's own value (lane w520-s4a)
            ref weak = model.weak_models[t]
            var depth = weak.structure.get_depth()
            # With depth zero the existing kernel's level loop is empty and
            # leaf remains zero: apply the constant, including inside a mixed
            # ensemble. Use offset zero for unused pointers to avoid a trailing
            # constant forming a one-past-end split pointer.
            var split_offset = lvl if depth > 0 else 0
            ctx.enqueue_function[compute_bins_and_add_kernel](
                cindex.unsafe_ptr(),
                d_off.unsafe_ptr().unsafe_offset(split_offset),
                d_shift.unsafe_ptr().unsafe_offset(split_offset),
                d_mask.unsafe_ptr().unsafe_offset(split_offset),
                d_bin.unsafe_ptr().unsafe_offset(split_offset),
                d_eq.unsafe_ptr().unsafe_offset(split_offset),
                Int32(depth),
                d_vals.unsafe_ptr().unsafe_offset(leaf),
                Int32(n_rows),
                cursor.unsafe_ptr(),
                Int32(approx_dim),
                Int32(n_rows),
                grid_dim=(wide, approx_dim, 1),
                block_dim=(256, 1, 1),
            )
            lvl += depth
            leaf += (1 << depth) * approx_dim
            comptime if capture != 0:
                _capture_stages(ctx, cursor, stage, n_rows, approx_dim, n_stages, t, 1)
        comptime if capture == PREDICT_CAPTURE_STAGED:
            _capture_stages(ctx, cursor, stage, n_rows, approx_dim, n_stages, model.size(), n_stages - model.size())
    ctx.synchronize()
    _ = d_vals^  # past the drain (step-33 race class, device side)
    _ = d_eq^  # past the drain (step-33 race class, device side)
    _ = d_bin^  # past the drain (step-33 race class, device side)
    _ = d_mask^  # past the drain (step-33 race class, device side)
    _ = d_shift^  # past the drain (step-33 race class, device side)
    _ = d_off^  # past the drain (step-33 race class, device side)
    # past the drain: the six pack buffers' last uses were their
    # enqueues, which freed them under queued copies -- and THIS is the
    # AUC path, so the step-33 race class here corrupts the metric even
    # when the fit was clean
    _ = h_off^
    _ = h_shift^
    _ = h_mask^
    _ = h_bin^
    _ = h_eq^
    _ = h_vals^

def fit(
    mut model: TAdditiveModel,
    ctx: DeviceContext,
    n_rows: Int,
    fold_counts: List[Int],
    max_depth: Int,
    mut cindex: DeviceBuffer[DType.uint32],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    has_weights: Bool,
    n_estimators: Int,
    learning_rate: Float32 = Float32(0.03),
    l2_leaf_reg: Float32 = Float32(3.0),
    use_subtraction: Bool = True,
    bootstrap_bayesian: Bool = False,
    bagging_temperature: Float32 = Float32(1.0),
    bootstrap_type: Int = -1,
    bootstrap_param: Float32 = Float32(1.0),
    random_seed: UInt64 = UInt64(0),
    one_hot: List[Bool] = List[Bool](),
    score_function: Int = SCORE_FUNCTION_COSINE,
    objective: Int = OBJECTIVE_RMSE,
    num_classes: Int = 0,
    logloss_border: Float32 = Float32(0.5),
    leaf_estimation_iterations: Int = 1,
    leaf_estimation_method: Int = LEAF_ESTIMATION_NEWTON,
    alpha: Float32 = Float32(0.0),
    estimator_alpha: Float32 = Float32(0.5),
    # forwarded; see `fit_with_test` for what it selects and why the
    # default is False
    use_pointwise_searcher: Bool = False,
    # forwarded; `oblivious_tree_options.cpp:17`
    random_strength: Float32 = Float32(0.0),
    # forwarded; resolved by the caller (see `fit_with_test`'s docstring
    # on this parameter)
    boost_from_average: Bool = False,
    feature_fraction: Float64 = 1.0,
) raises -> List[Float64]:
    """`fit_with_test` with no held-out set and no detector.

    THIS WRAPPER EXISTS SO NINE CALL SITES DID NOT HAVE TO CHANGE when the
    test arm landed -- checks, benches, and another session's interleaved
    harness. Its signature and return are exactly what they were.
    """
    var trace = IdentityTrace()
    var r = fit_with_test(
        feature_fraction=feature_fraction,
        model=model,
        ctx=ctx,
        trace=trace,
        n_rows=n_rows,
        fold_counts=fold_counts,
        max_depth=max_depth,
        cindex=cindex,
        targets=targets,
        weights=weights,
        has_weights=has_weights,
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        use_subtraction=use_subtraction,
        bootstrap_bayesian=bootstrap_bayesian,
        bagging_temperature=bagging_temperature,
        bootstrap_type=bootstrap_type,
        bootstrap_param=bootstrap_param,
        random_seed=random_seed,
        one_hot=one_hot,
        score_function=score_function,
        objective=objective,
        num_classes=num_classes,
        logloss_border=logloss_border,
        leaf_estimation_iterations=leaf_estimation_iterations,
        leaf_estimation_method=leaf_estimation_method,
        alpha=alpha,
        estimator_alpha=estimator_alpha,
        use_pointwise_searcher=use_pointwise_searcher,
        random_strength=random_strength,
        boost_from_average=boost_from_average,
    )
    var out = r.learn_losses.copy()
    return out^
