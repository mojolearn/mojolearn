# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GradientBoosting fit on the host for the NON-SYMMETRIC grow policies,
a second spelling of the device trainer on the gbdt-depthwise and
gbdt-lossguide lanes (workstream E batch 3, 2026-09-14).

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu`, a `DeviceContext` or a
module that defines a kernel. It builds on `gbdt/host/gbdt_oracle.mojo` (the
gbdt-symmetric oracle: the grid, the binarize, the Logloss search pass, the
histogram blocks, the partition stats, the Cosine calcer, the Newton leaf
estimator and the float tokens), on `gbdt/host/gbdt_oracle_lossguide.mojo`
(the Lossguide selection, the L2 calcer and the NewtonL2 search planes), and
on host code the device fit ITSELF runs, imported unchanged:
`checks/fixed_point.mojo::choose_scale` (the non-symmetric driver derives
the fixed-point scale on the host, `greedy_search_helper_depthwise.mojo:
1075-1095`) and `greedy_subsets_searcher/split_properties_helper.mojo`
(`build_necessary_histograms`, `non_zero_leaves`; that file imports nothing).

ONE DRIVER FOR BOTH POLICIES, as on the device
(`greedy_search_helper_depthwise.mojo:725-2552`, `fit_non_symmetric_tree`,
one function with four policy branches). THE CONFIGURATIONS THIS COVERS are
the lanes' (the old tools/identity_break.py at 838ad63a2e): `gbdt-depthwise` is 20 trees, depth 6,
Depthwise, Logloss, Cosine; `gbdt-lossguide` is 20 trees, max_leaves 32,
Lossguide, Logloss, NewtonL2 (the policy's default score function), depth 6.
Since 2026-09-15 (lane/cpu-training-gbdt-losses) also
`gbdt-lossguide-newtoncosine`: 20 trees, max_leaves 32, Lossguide, Logloss,
NewtonCosine (the Cosine calcer over the NewtonL2 planes),
`min_child_hessian` 1 (`child_hessian_below` by bits, a rejected leaf made
terminal), `min_split_gain` 0.01, `min_data_in_leaf` 8, `feature_fraction`
0.5 (`sample_tree_folds` over its own TRandom stream, the index repacked per
tree), `random_strength` 1 (the per-tree `CalcScoreModelLengthMult`, the
per-tree seed, `compute_target_std_dev` and the per-launch level seed with
the per-feature normal draw on both scores), the Bernoulli bootstrap at 0.7
and Gradient leaves at three iterations (`gbdt_oracle_losses.mojo`).
Since lane gbdt-cpu-rest-4-ns (2026-11-23) both policies run every score
function the device's leafwise kernels have (Cosine, NewtonCosine, L2,
NewtonL2, through `leafwise_score_body.mojo`, the kernels' own statements),
`min_split_gain`, `min_child_hessian` and `min_data_in_leaf` under Depthwise
as under Lossguide, Gradient / Newton leaves at any iteration count, every
bootstrap and `boost_from_average` on Logloss and CrossEntropy; what the
device refuses the binding refuses in the device's words
(gbdt/mojolearn_gbdt_host_run.mojo).

CATEGORICAL COLUMNS (lane gbdt-cpu-rest-4-cat-ns, 2026-11-23):
`gbdt_ctr_host_fit_non_symmetric` builds the columns with the symmetric
categorical fit's prelude (gbdt/host/gbdt_oracle_ctr.mojo, one compressed
index per permutation) and runs `_ns_fit_core` over them: the learn
permutation's search, every permutation's estimation on its own index and
cursor, TakeBin (`==`) splits on a one-hot column in the split chain, the
bins walk (the device kernel's own body, gbdt/models/
non_symmetric_walk_body.mojo) and the model text.

WHAT IS MIRRORED, IN THE ORDER THE FIT REACHES IT (IDENTICAL build defaults:
DEVIATION 1902 ridx-only splits OFF, 2661 group width OFF, 1901 incremental
partition stats ON, 1903 and 1904 FAST-only, 2551 device leaf partition ON)

  1. The grid, the binarize and the per-tree search pass: the symmetric
     oracle's, unchanged (`doc_parallel_boosting.mojo:1531-1565`), with the
     NewtonL2 planes for Lossguide.
  2. The scale: `choose_scale(max(|w|, |g|), n_rows)` on the host over the
     two folded magnitudes (`doc_parallel_boosting.mojo:1760-1772`,
     `greedy_search_helper_depthwise.mojo:1075-1095`).
  3. `fit_non_symmetric_tree` (`greedy_search_helper_depthwise.mojo:
     1061-2501`), per iteration:
       - `CreateInitialSubsets` (`:1057-1100`): one root leaf over every row,
         zeroed histograms.
       - `BuildNecessaryHistograms` (`:1249-1269`, imported): the zero pass
         over every compute slot (`:1372-1416`, the IDENTICAL arm), the
         histograms of the non-empty compute leaves through the SAME
         launcher the symmetric oracle restates with `depth = iteration - 1`
         and `n_live = len(non_zero)` (`:1418-1479`; without 2661 the
         one-byte blocks take the block-widest ladder, whose Int32 sums of
         the dithered quantizer are the width arms' sums), the scan over the
         built set (`:1481-1505`), the subtraction over the pairs
         (`:1507-1556`), and the `CurrentPath` reset (`:1558-1572`).
       - `SelectLeavesToVisit` (`:549-570`), then the partition stats over
         every leaf (`:1617-1652`; the 1901 cache recomputes only dirty
         leaves and a clean leaf's range, rows and fold are unchanged, so a
         full recompute is the same bits).
       - The score (`:1665-1803`): `compute_optimal_splits_region_kernel`
         for Depthwise, `compute_optimal_split_kernel` for Lossguide, both
         the leafwise scan of `kernel/compute_scores.mojo:346-500` (the
         clamped weights, the zero-part split scored 0.0, the `score_before`
         of the parent, the gain times feature weight 1.0) and the 256-thread
         argmax of `:504-550` (largest gain, ties to the smaller bin, a
         result at or below -FLOAT32_MAX never taken), one record per
         `argmax_blocks` score block.
       - The host reduce (`:1853-1904`): per visited leaf, the blocks in
         order through `best_split_properties_less` (`gbdt/methods/helpers.
         mojo:114-162`: gain, then feature as ui32, then bin) on the NEGATED
         kernel gain, the `ToSplit` clamp (`:229-264`).
       - `SelectLeavesToSplit` (`:2034-2045`): Depthwise `gain < 0`
         (`:573-621`), Lossguide the argmin (the lossguide file).
       - `MakeSplit` (`:2058-2346`): left keeps the id and offset, right is
         `leavesCount + i`; each split leaf's rows, zeros then ones, in
         order, with both stat planes (`split_and_make_sequence_kernel`,
         `launch_stable_partition_routed`, `launch_reorder_in_leaves`, the
         symmetric oracle's restatement of the same kernels); the parent
         histogram copied into the right slot (`:2299-2329`);
         `update_partitions_after_split_kernel` (`kernel/split_points.mojo:
         156-248`); `SplitLeaf` (`:624-654`) with the `CurrentPath` to
         `PreviousPath` transition; `RebuildLeavesSizes` (`:2352-2357`);
         `MarkTerminal` over both children (`:2401-2412`, `IsTerminalLeaf`
         at `:504-527`, the `<=` size test).
       - `ShouldTerminate` (`:530-546`) and the end-of-tree partition stats,
         whose weight plane is the model's leaf weights (`:2418-2461`).
  4. `BuildTreeLikeModel<TNonSymmetricTree>` (`greedy_subsets_searcher/
     model_builder.mojo:138-347`): the paths folded into a node arena in
     leaf-id order, flattened pre-order, subtree LEAF counts written back,
     leaves numbered left to right.
  5. The estimation (`doc_parallel_boosting.mojo:1832-1904`): the bins off
     the MODEL (`compute_non_symmetric_decision_tree_bins_kernel`, the walk
     `core/gbdt_host_predict.mojo:323-347` restates), the stable grouping
     of `DeviceLeafPartitioner.partition` / `partition_from_bins`
     (`leaves_estimation/doc_parallel_leaves_estimator.mojo:196-259`,
     `:338-398`: rows ascending within a leaf), then the symmetric oracle's
     Newton estimator and fused cursor update, and the rescale folded into
     the stored leaves.
  6. The learn losses (`doc_parallel_boosting.mojo:2158-2169`) and the model
     text's non-symmetric shape (`gbdt/models/model_text.mojo:535-600`:
     `ntree`, `node`, `leaf`, and `weight` records with 64-bit tokens,
     since the searcher's leaf weights ride on the tree).

THE FAULT ARM is the symmetric oracle's: gbdt/sabotage/w1084b_host_leaf_lambda_cpu.patch
adds 1.0 to the Newton walker's Hessian regularizer inside `_estimate_leaves`,
which both policies call for every tree, so every leaf value, every cursor
and therefore every later tree's structure and every prediction move.

The restatement is a prediction until measured. The four-column diff of
the core verify (core/schema/verify_lanes*.json; old tools/identity_break.py at 838ad63a2e) on the two lanes is the measurement.
"""
from std.math import exp, fma, log, sqrt
from std.memory import bitcast

from core.host_parallel import host_parallelize
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.host_predict_threads import HostF32Ptr, HostU32Ptr, host_predict_chunk
from checks.fixed_point import choose_scale
from checks.numerics import ftz, identical_mul_add, identical_sqrt
from gbdt.methods.random_score_bodies import score_model_length_mult
from gbdt.data.permutation import TRandom
from gbdt.gpu_data.compressed_index_builder import (
    CompressedIndexLayout,
    build_layout,
)
from gbdt.gpu_data.feature_blocks import PolicyBlock, blocks_for
from gbdt.gpu_data.grid_policy import (
    POLICY_BINARY,
    POLICY_HALF_BYTE,
    POLICY_ONE_BYTE,
)
from gbdt.host.gbdt_oracle import (
    rescale_apply_leaves_host,
    _identity_rows,
    _scan_histograms,
    _gbdt_units,
    _split_leaves,
    GbdtIntPtr,
    GbdtI32Ptr,
    _subtract_histograms,
    _partition_stats_level,
    GBDT_PARTITION_CHUNKS,
    _bootstrap_pass,
    _snap_gradients,
    _target_std_dev,
    gbdt_bootstrap_seeds,
    GBDT_BOOT_BERNOULLI,
    GBDT_BOOT_POISSON,
    GBDT_FLOAT32_MAX,
    GBDT_MSE_BLOCK,
    GbdtHostGrid,
    GbdtHostParams,
    _binarize_columns,
    _deterministic_sum_lanes,
    _estimate_leaves,
    _estimate_leaves_constrained,
    _binary_block_n,
    _half_byte_block_n,
    _logloss_search_pass,
    _logloss_value,
    _nan_token,
    _one_byte_block_n,
    gbdt_f32_token,
    gbdt_f64_token,
    gbdt_host_grid,
)
from gbdt.gpu_util.kernel.random_gen import advance_seed_k, next_normal_f
# the device's leafwise score statements (lane gbdt-cpu-rest-4-ns)
from gbdt.methods.greedy_subsets_searcher.leafwise_score_body import (
    add_leaf_score,
    advanced_entry_bound,
    advanced_entry_sides,
    bounded_candidate_gain,
    bounded_child_masses,
    bounded_parent_score,
    child_hessian_below,
    constrained_candidate_gain,
    constrained_candidate_gain_sided,
    constrained_child_masses,
    constrained_leaf_value,
    constrained_parent_score,
    intermediate_child_bounds,
    leafwise_finish_gain,
    monotone_child_bounds,
    monotone_gain_factor,
    monotone_sign_word,
    REFRESH_UPDATE_MAX,
    refresh_neighbour_bound,
    refresh_walker_bounds,
    rows_plane_bound,
    rows_plane_quantum,
    soft_threshold_l1,
)
# lane w1074: LightGBM's 'intermediate' and 'advanced' monotone methods (which
# leaves a split touches) and CatBoost's rsm (a leaf's drawn features): the
# host bodies the device driver stages
from gbdt.methods.greedy_subsets_searcher.monotone_refresh_plan import (
    ADVANCED_ENTRY_WORDS,
    TAdvancedPlan,
    TMonotonePlan,
)
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import TSplitDraw
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    NS_VARIANT_CONSTRAINED,
    NS_VARIANT_DRAWN,
    NS_VARIANT_DRAWN_CONSTRAINED,
    NS_VARIANT_DRAWN_EXTENDED,
    NS_VARIANT_EXTENDED,
    NS_VARIANT_HESSIAN_GUARD,
    NS_VARIANT_PLAIN,
    NS_VARIANT_SIZED,
    NS_VARIANT_SIZED_DRAWN,
    ns_variant_for,
    TAllowedRows,
    TSplitConstraints,
)
from gbdt.methods.model_size_reg import TModelSizeReg, TSizedLeaves  # lane w1089h: model_size_reg on a leafwise tree
from gbdt.metrics.percentile_body import leaf_is_solved
from gbdt.options.split_constraints_text import split_constraints_on_columns
from gbdt.options.catboost_options import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
)
from gbdt.models.non_symmetric_walk_body import (
    NS_NODE_KIND_SET,
    NS_SET_WORDS,
    ns_node_goes_right,
    ns_set_goes_right,
    ns_set_word_index,
    ns_walk_step,
)
# the category-set split's one body (lane w1070)
from gbdt.methods.greedy_subsets_searcher.set_split_body import (
    SET_CODES,
    SET_WORDS,
    set_beats_ordered,
    set_candidate_gain,
    set_candidate_holds,
    set_category_enters,
    set_category_key,
    set_left_count,
    set_missing_code,
    set_right_count,
    set_route_unseen,
    set_sorts_before,
    set_spare_code,
    set_spare_sum,
    set_support_bound,
    set_support_factor,
)
from gbdt.host.gbdt_oracle import _split_leaves_sets
# the categorical prelude and header the symmetric CTR fit uses (lane
# gbdt-cpu-rest-4-cat-ns, 2026-11-23)
from gbdt.host.gbdt_oracle_ctr import (
    gbdt_ctr_host_header_text,
    gbdt_ctr_host_prelude,
)
from gbdt.host.gbdt_oracle_tree_ctr import GbdtTreeCtrHost
from gbdt.models.combination_map import TCombinationCtrs
from gbdt.models.ctr_value_table import TCtrValueTable
from gbdt.options.catboost_options import GROW_REGION, grow_policy_name, grows_leaf_by_leaf
from gbdt.host.gbdt_oracle_warm import GbdtHostWarm, gbdt_host_skip_bootstrap, gbdt_host_skip_trees  # lane w707
from gbdt.host.gbdt_oracle_eval import (
    GbdtHostEval,
    gbdt_eval_add_tree,
    gbdt_eval_detector,
    gbdt_eval_shrink_point,
    gbdt_host_train_shape,
)
# the per-tree feature sample and the projected index, shared with the
# symmetric loop (moved to gbdt_oracle.mojo, lane gbdt-cpu-rest)
from gbdt.host.gbdt_oracle import _ns_project_index, _sample_tree_folds
from gbdt.host.ranking_fit import HostRankingFit
from gbdt.targets.ranking_options import DEFAULT_NDCG_CUTOFF, OBJECTIVE_QUERY_SOFTMAX, is_lightgbm_ranking, ranking_seed
from gbdt.host.gbdt_oracle_losses import (
    GroupedTestLoss,
    GBDT_LEAF_GRADIENT,
    GBDT_LEAF_NEWTON,
    GBDT_OBJ_CROSSENTROPY,
    GBDT_OBJ_GAMMA,
    GBDT_OBJ_LOGLOSS,
    GBDT_OBJ_MAE,
    GBDT_OBJ_PAIR_LOGIT,
    GBDT_OBJ_POISSON,
    GBDT_OBJ_QUANTILE,
    GBDT_OBJ_QUERY_RMSE,
    GBDT_OBJ_RMSE,
    GBDT_OBJ_YETI_RANK,
    GbdtHostLoss,
    _estimate_leaves_for_loss,
    _estimate_leaves_for_loss_constrained,
    _loss_search_pass,
    _loss_value,
)
from gbdt.host.gbdt_oracle_lossguide import (
    logloss_search_pass_newton,
    lossguide_select_leaves_to_split,
    region_select_leaves_to_split,
)
from gbdt.methods.greedy_subsets_searcher.split_properties_helper import (
    HISTOGRAMS_CURRENT_PATH,
    HISTOGRAMS_PREVIOUS_PATH,
    HISTOGRAMS_ZEROES,
    LeafRecord,
    build_necessary_histograms,
    non_zero_leaves,
)


#: `GROW_DEPTHWISE` / `GROW_LOSSGUIDE` (`gbdt/options/catboost_options.mojo:
#: 80-81`), the codes the wrapper sends in slot 31.
comptime GBDT_HOST_GROW_DEPTHWISE = 1
comptime GBDT_HOST_GROW_LOSSGUIDE = 2
#: `SCORE_FUNCTION_COSINE` / `SCORE_FUNCTION_NEWTON_L2`
#: (`catboost_options.mojo:130-131`).
comptime GBDT_HOST_SCORE_COSINE_NS = 1
comptime GBDT_HOST_SCORE_NEWTON_L2 = 2
comptime GBDT_HOST_SCORE_NEWTON_COSINE = 3
#: `LEAFWISE_SCORE_BLOCK_SIZE` (`kernel/compute_scores.mojo:342`).
comptime GBDT_LEAFWISE_BLOCK = 256
#: `ESplitValue` (`gbdt/methods/helpers.mojo:110-111`).
comptime GBDT_SPLIT_ZERO = 0
comptime GBDT_SPLIT_ONE = 1


@fieldwise_init
struct GbdtHostTreeParams(ImplicitlyCopyable, Movable):
    """The symmetric oracle's parameters plus what the non-symmetric fit
    reads (`doc_parallel_boosting.mojo:1738-1745`): the policy, the resolved
    `ns_max_leaves` (`:1093-1107`), `min_data_in_leaf` as the searcher's
    `min_leaf_size`, and the score function code."""

    var base: GbdtHostParams
    var policy: Int
    var max_leaves: Int
    var min_leaf_size: Float64
    var score_function: Int
    #: `child_hessian_threshold` (`gbdt/options/child_hessian.mojo:8-25`),
    #: -1 disabled
    var min_child_hessian: Float32
    #: `min_split_gain`, -1 disabled
    var min_split_gain: Float64
    #: the user's `random_strength` (the fit multiplies it per tree)
    var random_strength: Float32
    var feature_fraction: Float64
    #: the leaf estimator and the bootstrap (`gbdt_oracle_losses.mojo`)
    var loss: GbdtHostLoss


@fieldwise_init
struct GbdtHostNsModel(Movable):
    """`TrainedModel` for a non-symmetric, one-dimensional, float-only
    ensemble, flat: tree `t`'s nodes are `node_*[tree_node_offsets[t] ..
    tree_node_offsets[t + 1])`, its `nodes + 1` leaves
    `leaf_values[tree_leaf_offsets[t] ..]` and `leaf_weights` the same span."""

    var fold_counts: List[Int]
    var borders: List[List[Float32]]
    var nan_treatment: List[Int]
    var tree_node_offsets: List[Int]
    var node_feature: List[Int]
    var node_bin: List[Int]
    var node_left: List[Int]
    var node_right: List[Int]
    var tree_leaf_offsets: List[Int]
    var leaf_values: List[Float32]
    var leaf_weights: List[Float64]
    var losses: List[Float64]
    #: the held-out arm's report (empty, 0, False without an eval set)
    var test_losses: List[Float64]
    var best_iteration: Int
    var stopped_early: Bool
    #: the boosting loop's executed rounds and its time: the estimator's
    #: `fit_loop_` (core/fit_loop_clock.mojo; lane ab-loop-mode)
    var fit_loop: FitLoop
    #: (audit w1068a) the notice words a scorer's metric left while it decided
    #: when the fit stops (gbdt/stage_scorer.mojo `fit_notices`)
    var notices: List[Float64]
    #: (lane w1070) the category sets of a fit with scikit-learn's
    #: categorical_features: tree `t` holds the sets `tree_set_offsets[t] ..
    #: tree_set_offsets[t + 1])`, `NS_SET_WORDS` words each in `set_words`, and
    #: a node on a one-hot column holds its set's index within its tree in
    #: `node_bin`. Both empty for every other model.
    var tree_set_offsets: List[Int]
    var set_words: List[UInt32]

    def n_trees(self) -> Int:
        return len(self.tree_node_offsets) - 1


@fieldwise_init
struct _NsLeaf(Copyable, Movable):
    """`TLeaf` (`points_subsets.mojo:351-402`) with its `TBestSplitProperties`
    (`:285-317`, defaults feature -1, bin 0, gain `Float32.MAX`, undefined)
    and its `TLeafPath` (`gbdt/data/leaf_path.mojo`) flattened. A split's
    type is its feature's: TakeBin on a one-hot column, TakeGreater
    otherwise (the layout's `one_hot_feature`, as the device's `MakeSplit`
    reads it; lane gbdt-cpu-rest-4-cat-ns, 2026-11-23)."""

    var size: Int
    var histograms_type: Int
    var best_feature: Int32
    var best_bin: Int32
    var best_gain: Float32
    var best_defined: Bool
    var is_terminal: Bool
    var path_features: List[Int]
    var path_bins: List[Int]
    var path_directions: List[Int]

    def depth(self) -> Int:
        return len(self.path_features)

    def reset_best(mut self):
        self.best_feature = Int32(-1)
        self.best_bin = Int32(0)
        self.best_gain = Float32.MAX
        self.best_defined = False


def _fresh_leaf(size: Int) -> _NsLeaf:
    return _NsLeaf(
        size, HISTOGRAMS_ZEROES, Int32(-1), Int32(0), Float32.MAX, False,
        False, List[Int](), List[Int](), List[Int](),
    )


@fieldwise_init
struct _NsTree(Movable):
    """One `TNonSymmetricTree` without its values: the pre-order nodes (bin,
    feature, LEAF-COUNT subtrees) and the leaf weights in bin order.
    `set_words` (lane w1070): the tree's category sets in the order of its
    nodes, `NS_SET_WORDS` words each (a set node's `node_bin` is its set's
    index); empty for a tree without one."""

    var node_feature: List[Int]
    var node_bin: List[Int]
    var node_left: List[Int]
    var node_right: List[Int]
    var leaf_weights: List[Float64]
    var set_words: List[UInt32]


# ===========================================================================
# THE SCORE: the leafwise scan and argmax (`kernel/compute_scores.mojo`)
# ===========================================================================


def _leafwise_gain[
    hessian_guard: Bool,
    # (lane w1089h) model_size_reg: `leafwise_finish_gain`'s word
    weigh_raw: Bool = False,
](
    hist: HostF32Ptr,
    hist_cells: Int,
    part_stats: HostF32Ptr,
    leaf: Int,
    bin_feature_id: Int,
    lambda_l2: Float32,
    cosine: Bool,
    min_child_hessian: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    feature_id: Int,
    mut rejected: Bool,
    # (lane w1089h) the column's weight; handed over by the `weigh_raw`
    # instantiation only, 1.0 in every other fit
    feature_weight: Float32 = 1.0,
) -> Float32:
    """One candidate of `_leafwise_scan_part` (`compute_scores.mojo:396-494`)
    at stat count 2, no multiclass, feature weight 1.0: the child-Hessian
    rejection (`rejected`, the candidate is not scored), the calcer over
    (left, right) and over the parent, the Cosine normalization, the noise
    draw per feature (`advance_seed_k(seed + feature, 4)`, one normal, the
    pinned mul-add on both scores), the zero-part rule, the gain. `hist`
    and `part_stats` are the level's storage by pointer (a task of
    `_score_leaves` calls this)."""
    # lane gbdt-cpu-rest-4-ns (2026-11-23): the bits test, the calcers and
    # the tail are the kernel's own statements (leafwise_score_body.mojo,
    # which `_leafwise_scan_part` calls), at the pinned arm and feature
    # weight 1.0; the four calcers arrive as a run-time Bool
    var score = Float32(0.0)
    var denum_sqr = Float32(1e-10)
    var score_b = Float32(0.0)
    var denum_sqr_b = Float32(1e-10)
    var leaf_base = leaf * 2 * hist_cells
    var part_weight = part_stats[unsafe_offset=leaf * 2]
    var weight_left = max(hist[unsafe_offset=leaf_base + bin_feature_id], Float32(0.0))
    var weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
    rejected = False
    # (lane gbdt-constraints-2: compiled in for a fit that sets
    # min_child_hessian only, as the device's `hessian_guard` scan)
    comptime if hessian_guard:
        if min_child_hessian >= Float32(0.0) and (
            child_hessian_below(weight_left, min_child_hessian)
            or child_hessian_below(weight_right, min_child_hessian)
        ):
            rejected = True
            return Float32(0.0)
    var to_zero_part_split = (
        weight_left < Float32(1e-20) or weight_right < Float32(1e-20)
    )
    var sum_left = hist[unsafe_offset=leaf_base + hist_cells + bin_feature_id]
    var part_stat = part_stats[unsafe_offset=leaf * 2 + 1]
    var sum_right = ftz(part_stat - sum_left)
    if cosine:
        add_leaf_score[SCORE_FUNCTION_COSINE, False, True](sum_left, weight_left, lambda_l2, score, denum_sqr)
        add_leaf_score[SCORE_FUNCTION_COSINE, False, True](sum_right, weight_right, lambda_l2, score, denum_sqr)
        add_leaf_score[SCORE_FUNCTION_COSINE, False, True](part_stat, part_weight, lambda_l2, score_b, denum_sqr_b)
        return leafwise_finish_gain[SCORE_FUNCTION_COSINE, weigh_raw](
            score, denum_sqr, score_b, denum_sqr_b, to_zero_part_split,
            score_std_dev, level_seed, feature_id, feature_weight,
        )
    add_leaf_score[SCORE_FUNCTION_L2, False, True](sum_left, weight_left, lambda_l2, score, denum_sqr)
    add_leaf_score[SCORE_FUNCTION_L2, False, True](sum_right, weight_right, lambda_l2, score, denum_sqr)
    add_leaf_score[SCORE_FUNCTION_L2, False, True](part_stat, part_weight, lambda_l2, score_b, denum_sqr_b)
    return leafwise_finish_gain[SCORE_FUNCTION_L2, weigh_raw](
        score, denum_sqr, score_b, denum_sqr_b, to_zero_part_split,
        score_std_dev, level_seed, feature_id, feature_weight,
    )


def _best_split_less(
    g1: Float32, f1: Int32, b1: Int32, g2: Float32, f2: Int32, b2: Int32
) -> Bool:
    """`best_split_properties_less` (`gbdt/methods/helpers.mojo:149-162`):
    gain, then feature as ui32, then bin as ui32, strict."""
    if g1 < g2:
        return True
    elif g1 == g2:
        var u1 = UInt32(f1)
        var u2 = UInt32(f2)
        if u1 < u2:
            return True
        elif u1 == u2:
            return UInt32(b1) < UInt32(b2)
        return False
    return False


def _score_leaves[
    hessian_guard: Bool,
    # (lane w1089h) model_size_reg: each candidate at its column's weight,
    # read through `weights` by this instantiation only
    weigh_raw: Bool = False,
](
    hist: List[Float32],
    hist_cells: Int,
    part_stats: List[Float32],
    visit: List[Int],
    lambda_l2: Float32,
    cosine: Bool,
    min_child_hessian: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    argmax_blocks: Int,
    bf_feature: List[Int],
    bf_bin: List[Int],
    layout: CompressedIndexLayout,
    mut leaves: List[_NsLeaf],
    # one word a column, of a list the caller names after this call; None for
    # every fit but one with model_size_reg
    weights: Optional[HostF32Ptr] = None,
):
    """The score kernel's records for every visited leaf, then the host
    reduce of each.

    DEVICE, per leaf and score block `bx` (`compute_scores.mojo:382-500`,
    `:504-550`): thread `t` walks bins `bx * 256 + t + k * 256 *
    argmax_blocks` ascending under a strict `>` from -FLOAT32_MAX, and the
    256-thread tree keeps the larger gain, a tie to the smaller bin. So
    block `bx` holds the smallest bin of largest gain among the bins whose
    `bin // 256` is `bx` modulo `argmax_blocks`, stored `ftz`, or the poison
    record when no gain exceeded -FLOAT32_MAX.

    HOST (`greedy_search_helper_depthwise.mojo:1854-1903`): blocks in order,
    poison skipped, `TBestSplitProperties(feature, clamp(bin), -gain, -gain)`
    folded through `best_split_properties_less` from the default record; the
    fold REPLACES the leaf's record, defined or not.

    THE SPLIT (lane gbdt-host-par): the unit is one device block, a (leaf,
    score block) pair: it walks its own bins ascending (the 256-bin runs
    `q` with `q % argmax_blocks == bx`, the bins the one pass over every
    bin kept for this block, in the same order) and owns its record. Every
    candidate is its own sums and its own noise draw. Units go round robin
    to `_gbdt_units` tasks over `leaves x candidates` gains; the host
    reduce runs after the join, leaves and blocks in order."""
    var n_visit = len(visit)
    var items = n_visit * argmax_blocks
    if items <= 0:
        return
    var blk_gain = List[Float32](length=items, fill=-GBDT_FLOAT32_MAX)
    var blk_bin = List[Int](length=items, fill=-1)
    var units = _gbdt_units(items, 16 * n_visit * hist_cells)
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())
    var part_p = rebind[HostF32Ptr](part_stats.unsafe_ptr())
    var visit_p = rebind[GbdtIntPtr](visit.unsafe_ptr())
    var feat_p = rebind[GbdtIntPtr](bf_feature.unsafe_ptr())
    var gain_p = rebind[HostF32Ptr](blk_gain.unsafe_ptr())
    var bin_p = rebind[GbdtIntPtr](blk_bin.unsafe_ptr())
    var weight_p = hist_p  # (unread but under `weigh_raw`)
    comptime if weigh_raw:
        weight_p = weights.value()

    def score_blocks(unit: Int) {imm units, imm items, imm argmax_blocks, imm hist_cells, imm lambda_l2, imm cosine, imm min_child_hessian, imm score_std_dev, imm level_seed, imm hist_p, imm part_p, imm visit_p, imm feat_p, imm gain_p, imm bin_p, imm weight_p}:
        var item = unit
        while item < items:
            var leaf = visit_p[unsafe_offset=item // argmax_blocks]
            var bx = item % argmax_blocks
            var best_gain = -GBDT_FLOAT32_MAX
            var best_bin = -1
            var run = bx * GBDT_LEAFWISE_BLOCK
            while run < hist_cells:
                for bf in range(run, min(hist_cells, run + GBDT_LEAFWISE_BLOCK)):
                    var rejected = False
                    var gain: Float32
                    comptime if weigh_raw:
                        gain = _leafwise_gain[hessian_guard, True](
                            hist_p, hist_cells, part_p, leaf, bf, lambda_l2, cosine,
                            min_child_hessian, score_std_dev, level_seed, feat_p[unsafe_offset=bf],
                            rejected, weight_p[unsafe_offset=feat_p[unsafe_offset=bf]],
                        )
                    else:
                        gain = _leafwise_gain[hessian_guard](
                            hist_p, hist_cells, part_p, leaf, bf, lambda_l2, cosine,
                            min_child_hessian, score_std_dev, level_seed, feat_p[unsafe_offset=bf],
                            rejected,
                        )
                    if rejected:
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_bin = bf
                run += argmax_blocks * GBDT_LEAFWISE_BLOCK
            gain_p[unsafe_offset=item] = best_gain
            bin_p[unsafe_offset=item] = best_bin
            item += units

    host_parallelize(score_blocks, units)
    for v in range(n_visit):  # driver-loop: over the visited leaves (the host reduce)
        _reduce_leaf_blocks(
            blk_gain, blk_bin, v * argmax_blocks, argmax_blocks, bf_feature,
            bf_bin, layout, leaves[visit[v]],
        )


# ===========================================================================
# THE CONSTRAINED SCORE (lane gbdt-constraints-2, 2026-11-29): the CPU twin
# of `kernel/compute_scores.mojo`'s constrained kernels. Same bodies
# (`leafwise_score_body`'s constrained calcer), same order of tests per
# candidate, same records. Only a fit with a `TSplitConstraints` that sets
# monotone / interaction constraints, reg_alpha or max_delta_step runs it.
# ===========================================================================


struct _NsConstraintState(Movable):
    """One tree's per-leaf constraint records on the host: the device's
    `part_cons` words as lists, leaf-id indexed, and the allowed rows."""

    var lower: List[Float32]
    var upper: List[Float32]
    var factor: List[Float32]
    var prospect: List[Float32]
    """4 per leaf: the bounds its children take if it splits at its
    winner (left lower, left upper, right lower, right upper)."""
    var sign: List[Int32]
    """Per column, the sign WORD the score reads (`monotone_sign_word`:
    twice the sign on a one-hot column)."""
    var rows: TAllowedRows
    var bin_lower: List[Float32]
    """The finished tree's bounds in the model's bin order (monotone fits;
    written at the end of each tree, read by the leaf walk)."""
    var bin_upper: List[Float32]
    # (lane w1074) rsm below 1: the fit's draw (one entry; empty for every
    # other fit) and each leaf's allowed flags, `max_leaves x n_features`,
    # leaf-id indexed: its drawn features under its interaction row (the
    # device's `TConstraintWorkspace.fill_leaf_draw`, the same statements)
    var draw: List[TSplitDraw]
    var leaf_allowed: List[UInt8]
    # (lane w1074) monotone_constraints_method 'intermediate' / 'advanced'
    # (`refresh`; `advanced` the second): then `prospect[4 leaf]` and
    # `[4 leaf + 1]` are the two VALUES the leaf's sides take at its winner,
    # `value[leaf]` the leaf's own (the device's record words [4], [5], [6]),
    # `plan` the leaves a split touches, `moved[k]` whether the k-th of them
    # is scored again, and under 'advanced' `adv[0]` the leaves' ranges and
    # related leaves. `plain_sign` / `one_hot`: one a feature, the plans' words
    var refresh: Bool
    var advanced: Bool
    var value: List[Float32]
    #: 'advanced': a leaf's value again under its node's number (the device's
    #: `node_value`: the split that makes leaf id r makes nodes 2 r - 1, 2 r)
    var node_value: List[Float32]
    var plan: TMonotonePlan
    var adv: List[TAdvancedPlan]
    var moved: List[Bool]
    var plain_sign: List[Int32]
    var one_hot: List[Bool]

    def __init__(
        out self,
        max_leaves: Int,
        n_features: Int,
        spec: TSplitConstraints,
        layout: CompressedIndexLayout,
    ) raises:
        self.lower = List[Float32](length=max_leaves, fill=-GBDT_FLOAT32_MAX)
        self.upper = List[Float32](length=max_leaves, fill=GBDT_FLOAT32_MAX)
        self.factor = List[Float32](length=max_leaves, fill=Float32(1.0))
        self.factor[0] = monotone_gain_factor(spec.monotone_penalty, 0)
        self.prospect = List[Float32](length=4 * max_leaves, fill=Float32(0.0))
        self.sign = List[Int32](length=n_features, fill=Int32(0))
        for f in range(len(spec.monotone)):  # driver-loop: over features (sign words, once per fit)
            if f < n_features:
                self.sign[f] = monotone_sign_word(
                    spec.monotone[f],
                    f < len(layout.features)
                    and layout.features[f].one_hot_feature,
                )
        var groups = spec.group_count()
        self.rows = TAllowedRows(
            n_features, max_leaves if groups > 0 else 1, groups
        )
        self.bin_lower = List[Float32]()
        self.bin_upper = List[Float32]()
        self.draw = List[TSplitDraw]()
        self.leaf_allowed = List[UInt8]()
        if spec.draws():
            self.draw.append(TSplitDraw(n_features, spec.rsm, spec.draw_seed))
            self.leaf_allowed = List[UInt8](length=max_leaves * n_features, fill=UInt8(1))
        self.refresh = spec.refreshes()
        self.advanced = self.refresh and spec.monotone_method == 2
        self.value = List[Float32]()
        self.node_value = List[Float32]()
        self.adv = List[TAdvancedPlan]()
        self.moved = List[Bool]()
        var plain_sign = List[Int32](length=n_features, fill=Int32(0))
        var hot = List[Bool](length=n_features, fill=False)
        if self.refresh:
            # the device's `TRefreshWorkspace.__init__`, its words. ((lane
            # w1074c) A sign on a one-hot column never reaches here: the
            # caller refuses it for every method given by name before it
            # builds this state, `TSplitConstraints.check_method_one_hot`;
            # this constructor's own raise stood here.)
            self.value = List[Float32](length=max_leaves, fill=Float32(0.0))
            for f in range(n_features):  # driver-loop: over features (signs, once per fit)
                if f < len(layout.features) and layout.features[f].one_hot_feature:
                    hot[f] = True
                if f < len(spec.monotone) and spec.monotone[f] != Int32(0):
                    plain_sign[f] = spec.monotone[f]
            if self.advanced:
                self.adv.append(TAdvancedPlan(n_features, plain_sign, hot))
                self.node_value = List[Float32](length=2 * max_leaves, fill=Float32(0.0))
        self.plan = TMonotonePlan(plain_sign, hot)
        self.plain_sign = plain_sign^
        self.one_hot = hot^

    def refresh_split(
        mut self, left: Int, right: Int, feature: Int, bin: Int, factor: Float32
    ) raises:
        """(lane w1074) The one split of a round under 'intermediate' or
        'advanced', the device's `TRefreshWorkspace.split` applied: the two
        sides' records (`refresh_install_kernel`: each side's bounds are the
        leaf's with the other side's value where the feature is constrained,
        its own value its prospect word), the plan's answer, then under
        'intermediate' the new values into the bounds of the leaves next to
        them (`refresh_update_kernel`) and whether each moved, under
        'advanced' the two sides' ranges and related leaves."""
        # the prospect words are the winning cell's rows and the rest: the
        # left and the right side of an ordered column, the right and the
        # left of a one-hot one (the device's install, its record's last word)
        var value_left = self.prospect[4 * left]
        var value_right = self.prospect[4 * left + 1]
        if self.one_hot[feature]:
            value_left = self.prospect[4 * left + 1]
            value_right = self.prospect[4 * left]
        var feature_sign = self.plain_sign[feature]
        var left_lower = self.lower[left]
        var left_upper = self.upper[left]
        var right_lower = self.lower[left]
        var right_upper = self.upper[left]
        intermediate_child_bounds(
            feature_sign, value_left, value_right, self.lower[left], self.upper[left],
            left_lower, left_upper, right_lower, right_upper,
        )
        self.lower[left] = left_lower
        self.upper[left] = left_upper
        self.factor[left] = factor
        self.value[left] = value_left
        self.lower[right] = right_lower
        self.upper[right] = right_upper
        self.factor[right] = factor
        self.value[right] = value_right
        self.plan.split(left, feature, bin)
        self.moved.clear()
        var n = len(self.plan.target_leaf)
        if self.advanced:
            self.node_value[2 * right - 1] = value_left
            self.node_value[2 * right] = value_right
            self.adv[0].split(left, feature, bin)
            for k in range(n):  # driver-loop: over the leaves the split reaches (the bounded side's entries found again; each is scored again)
                self.adv[0].refresh(
                    self.plan.target_leaf[k],
                    (self.plan.target_flags[k] & REFRESH_UPDATE_MAX) != 0,
                )
                self.moved.append(True)
            return
        for k in range(n):  # driver-loop: over the leaves next to the split (their bounds)
            var target = self.plan.target_leaf[k]
            var lower = self.lower[target]
            var upper = self.upper[target]
            var bound_moved = refresh_neighbour_bound(
                self.plan.target_flags[k], value_left, value_right, lower, upper,
            )
            self.lower[target] = lower
            self.upper[target] = upper
            self.moved.append(bound_moved)

    def walker_bounds(self, leaf: Int, mut walk_lower: Float32, mut walk_upper: Float32):
        """(lane w1074) One leaf's bounds for the leaf walk under
        'intermediate' or 'advanced' (the device's `refresh_bin_bounds_kernel`
        / `advanced_bin_bounds_kernel`): the mid-points of its bounds and its
        own value; under 'advanced' the bounds are the values of the leaves
        the constraint orders it with (`TAdvancedPlan.final_pairs`, which the
        caller ran once for the tree)."""
        var lower = self.lower[leaf]
        var upper = self.upper[leaf]
        if self.advanced:
            lower = -GBDT_FLOAT32_MAX
            upper = GBDT_FLOAT32_MAX
            var e = 0
            while e < len(self.adv[0].entries[leaf]):  # driver-loop: over one leaf's entries
                advanced_entry_bound(
                    (self.adv[0].entries[leaf][e + 1] & 1) != 0,
                    self.node_value[self.adv[0].entries[leaf][e]], lower, upper,
                )
                e += ADVANCED_ENTRY_WORDS
        refresh_walker_bounds(lower, upper, self.value[leaf], walk_lower, walk_upper)

    def begin_tree(mut self, spec: TSplitConstraints):
        """Back to the root-only state (every leaf unbounded, the root's
        gain factor, row 0); the prospect words are written before read."""
        for leaf in range(len(self.lower)):  # driver-loop: over leaf slots (default records, once per tree)
            self.lower[leaf] = -GBDT_FLOAT32_MAX
            self.upper[leaf] = GBDT_FLOAT32_MAX
            self.factor[leaf] = Float32(1.0)
        self.factor[0] = monotone_gain_factor(spec.monotone_penalty, 0)
        self.rows.begin_tree()

    def begin_refresh(mut self):
        """(lane w1074) The plans of 'intermediate' / 'advanced' back to one
        leaf. Once per tree, by the extended instantiation of such a fit (the
        plans are built at one leaf, so a fit's first tree may call it too)."""
        self.plan.begin_tree()
        if self.advanced:
            self.adv[0].begin_tree()

    def begin_draw(mut self, layout: CompressedIndexLayout):
        """(lane w1074, rsm below 1) The fit's next tree and its fold counts,
        one a feature (the eligible features are those with borders), then
        the root's own draw. Once per tree, of a fit that draws."""
        var nf = self.rows.n_features
        var folds = List[Int](capacity=nf)
        for f in range(nf):  # driver-loop: over features (the tree's fold counts)
            folds.append(Int(layout.features[f].folds) if f < len(layout.features) else 0)
        self.draw[0].begin_tree(folds)
        self.fill_leaf_draw(0, 0)

    def fill_leaf_draw(mut self, depth: Int, leaf: Int):
        """(lane w1074, rsm below 1) One leaf's allowed flags: its drawn
        features under its interaction row (the device's
        `TConstraintWorkspace.fill_leaf_draw`). Once per new leaf."""
        var nf = self.rows.n_features
        self.draw[0].draw(depth, leaf)
        var grouped = self.rows.n_groups > 0
        var group_base = self.rows.row_of(leaf) * nf
        for f in range(nf):  # driver-loop: over features (one new leaf's allowed flags)
            var flag = UInt8(0)
            if f < len(self.draw[0].folds):
                flag = self.draw[0].row[f]
            if grouped and self.rows.allowed[group_base + f] == UInt8(0):
                flag = UInt8(0)
            self.leaf_allowed[leaf * nf + f] = flag


def _leafwise_gain_constrained(
    hist: HostF32Ptr,
    hist_cells: Int,
    part_stats: HostF32Ptr,
    leaf: Int,
    bin_feature_id: Int,
    lambda_l2: Float32,
    cosine: Bool,
    min_child_hessian: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    feature_id: Int,
    reg_alpha: Float32,
    max_delta_step: Float32,
    lower: Float32,
    upper: Float32,
    mono_factor: Float32,
    sign: Int32,
    score_b: Float32,
    denum_sqr_b: Float32,
    mut rejected: Bool,
) -> Float32:
    """One candidate of `_leafwise_scan_part_constrained`, after its
    allowed-set test (the caller's): `leafwise_score_body`'s
    `constrained_child_masses` then `constrained_candidate_gain`, the bodies
    the device kernel calls (lane devices-gaps-b: this was a second copy of
    their statements). `score_b` / `denum_sqr_b` are the leaf's parent term
    (`_constrained_parent_host`, once per (leaf, block) task). Feature
    weight 1.0."""
    var leaf_base = leaf * 2 * hist_cells
    var part_weight = part_stats[unsafe_offset=leaf * 2]
    var part_stat = part_stats[unsafe_offset=leaf * 2 + 1]
    var weight_left = Float32(0.0)
    var weight_right = Float32(0.0)
    if constrained_child_masses(
        hist[unsafe_offset=leaf_base + bin_feature_id], part_weight, min_child_hessian,
        weight_left, weight_right,
    ):
        rejected = True
        return Float32(0.0)
    var sum_left = hist[unsafe_offset=leaf_base + hist_cells + bin_feature_id]
    if cosine:
        return constrained_candidate_gain[SCORE_FUNCTION_COSINE, False](
            weight_left, weight_right, sum_left, part_stat, score_b,
            denum_sqr_b, lambda_l2, reg_alpha, max_delta_step, lower, upper,
            sign, mono_factor, score_std_dev, level_seed, feature_id,
            Float32(1.0), rejected,
        )
    return constrained_candidate_gain[SCORE_FUNCTION_L2, False](
        weight_left, weight_right, sum_left, part_stat, score_b,
        denum_sqr_b, lambda_l2, reg_alpha, max_delta_step, lower, upper,
        sign, mono_factor, score_std_dev, level_seed, feature_id,
        Float32(1.0), rejected,
    )


def _leafwise_gain_bounded(
    hist: HostF32Ptr,
    hist_cells: Int,
    part_stats: HostF32Ptr,
    leaf: Int,
    bin_feature_id: Int,
    lambda_l2: Float32,
    rows_scale: Float32,
    rows_bound: Float32,
    lower: Float32,
    upper: Float32,
    sign: Int32,
    parent_score: Float32,
    mut rejected: Bool,
) -> Float32:
    """One candidate of `compute_optimal_split_bounded_kernel`, after its
    allowed-set test (the caller's): `leafwise_score_body`'s
    `bounded_child_masses` then `bounded_candidate_gain`, the bodies the
    device kernel calls (audit w1056a)."""
    var leaf_base = leaf * 3 * hist_cells
    var weight_left = Float32(0.0)
    var weight_right = Float32(0.0)
    if bounded_child_masses(
        hist[unsafe_offset=leaf_base + bin_feature_id], part_stats[unsafe_offset=leaf * 3],
        hist[unsafe_offset=leaf_base + 2 * hist_cells + bin_feature_id], part_stats[unsafe_offset=leaf * 3 + 2],
        rows_scale, rows_bound, weight_left, weight_right,
    ):
        rejected = True
        return Float32(0.0)
    return bounded_candidate_gain(
        weight_left, weight_right, hist[unsafe_offset=leaf_base + hist_cells + bin_feature_id],
        part_stats[unsafe_offset=leaf * 3 + 1], parent_score, lambda_l2, lower, upper, sign, rejected,
    )


def _constrained_parent_host(
    part_stats: HostF32Ptr,
    leaf: Int,
    lambda_l2: Float32,
    cosine: Bool,
    reg_alpha: Float32,
    max_delta_step: Float32,
    lower: Float32,
    upper: Float32,
    mut score_b: Float32,
    mut denum_sqr_b: Float32,
):
    """The leaf's parent term for `_leafwise_gain_constrained`
    (`leafwise_score_body.constrained_parent_score`, the device's body)."""
    var part_weight = part_stats[unsafe_offset=leaf * 2]
    var part_stat = part_stats[unsafe_offset=leaf * 2 + 1]
    if cosine:
        constrained_parent_score[SCORE_FUNCTION_COSINE, False](
            part_stat, part_weight, lambda_l2, reg_alpha, max_delta_step,
            lower, upper, score_b, denum_sqr_b,
        )
    else:
        constrained_parent_score[SCORE_FUNCTION_L2, False](
            part_stat, part_weight, lambda_l2, reg_alpha, max_delta_step,
            lower, upper, score_b, denum_sqr_b,
        )


@always_inline
def _set_cell_host[spare: Bool](hist: HostF32Ptr, plane_first: Int, c: Int, cells: Int, spare_sum: Float32) -> Float32:
    """Code `c`'s sum in one plane of a set column (the device's
    `kernel/set_scores.mojo::_set_cell`): its cell, or, in the `spare`
    instantiation, `spare_sum` for the code past the cells."""
    comptime if spare:
        if c >= cells:
            return spare_sum
    return hist[unsafe_offset=plane_first + c]


def _set_scan_host[spare: Bool](
    hist: HostF32Ptr,
    leaf_base: Int,
    hist_cells: Int,
    first: Int,
    cells: Int,
    part_weight: Float32,
    part_stat: Float32,
    part_rows: Float32,
    rows_scale: Float32,
    rows_bound: Float32,
    support_bound: Float32,
    parent_score: Float32,
    lambda_l2: Float32,
    lower: Float32,
    upper: Float32,
    missing_word: Int32,
    unseen_code: Int,
    words: HostU32Ptr,
) -> Float32:
    """(lane w1070) The category-set scan of ONE (leaf, set column), the CPU
    twin of the device's `set_scan_kernel` and `set_winner_merge_kernel`
    (`kernel/set_scores.mojo`) through the same bodies
    (`set_split_body.mojo`, where the rule is written down): the gain of the
    column's best candidate in this leaf, or -GBDT_FLOAT32_MAX for none, and
    the winning set's `SET_WORDS` words into `words` (zeros for none), the
    unseen category's bit and a missing category's with them.

    `hist` is the level's three planes (Hessian, S, rows), `leaf_base` the
    leaf's first word, `first` / `cells` the column's cells (one a code).
    THE ORDER OF EVERY FLOAT OPERATION IS THE DEVICE'S: a category's place is
    its count of the categories that sort before it (the device's threads
    rank by counting); a candidate's three sums are folded in the order of
    the places it takes (the device thread of candidate `i` folds places
    0 .. i, or m - 1 down to m - 1 - j, from zero).

    Called once per (visited leaf, set column) by a task of
    `_score_leaves_constrained`: at most two leaves a Lossguide round. Three
    lists of at most `SET_CODES` words are its own (model structure: a
    column's categories), freed on return.

    `spare` (compile time, audit w1070a; the caller takes this instantiation
    only for a column with a spare code, `set_split_body.set_spare_code`: 255
    categories and a missing value): the code past the column's cells is one
    more category, its three sums the leaf's less the cells', the cells
    folded from zero in ascending code order as the device's thread folds
    them. The other instantiation is the scan as it was."""
    var best_gain = -GBDT_FLOAT32_MAX
    for w in range(SET_WORDS):  # small-loop(the eight words of one set)
        words[unsafe_offset=w] = UInt32(0)
    var cells_n = min(cells, SET_CODES)
    var n = cells_n
    var spare_weight = Float32(0.0)
    var spare_stat = Float32(0.0)
    var spare_rows = Float32(0.0)
    comptime if spare:
        for j in range(cells_n):  # small-loop(one column's cells, once per scan of a column with a spare code)
            spare_weight = ftz(spare_weight + hist[unsafe_offset=leaf_base + first + j])
            spare_stat = ftz(spare_stat + hist[unsafe_offset=leaf_base + hist_cells + first + j])
            spare_rows = ftz(spare_rows + hist[unsafe_offset=leaf_base + 2 * hist_cells + first + j])
        spare_weight = set_spare_sum(part_weight, spare_weight)
        spare_stat = set_spare_sum(part_stat, spare_stat)
        spare_rows = set_spare_sum(part_rows, spare_rows)
        n = cells_n + 1
    if n < 2:
        return best_gain
    var factor = set_support_factor(part_rows, rows_scale, part_weight)
    var keys = List[Float32](length=n, fill=Float32(0.0))
    var entered = List[Bool](length=n, fill=False)
    var m = 0
    for c in range(n):  # small-loop(one column's categories): which enter, and their keys
        var h = _set_cell_host[spare](hist, leaf_base + first, c, cells_n, spare_weight)
        if set_category_enters(h, factor, support_bound):
            entered[c] = True
            keys[c] = set_category_key(
                _set_cell_host[spare](hist, leaf_base + hist_cells + first, c, cells_n, spare_stat), h
            )
            m += 1
    if m < 2:
        return best_gain
    var order = List[Int](length=m, fill=0)
    for c in range(n):  # small-loop(one column's categories): each one's place, by counting
        if not entered[c]:
            continue
        var place = 0
        for j in range(n):  # small-loop(one column's categories)
            if entered[j] and set_sorts_before(keys[j], j, keys[c], c):
                place += 1
        order[place] = c
    var prefixes = set_left_count(m)
    var suffixes = set_right_count(m)
    var best_candidate = -1
    var best_rows = Float32(0.0)
    for direction in range(2):  # small-loop(prefixes, then suffixes)
        var weight_left = Float32(0.0)
        var sum_left = Float32(0.0)
        var rows_left = Float32(0.0)
        for i in range(prefixes if direction == 0 else suffixes):  # small-loop(at most half a column's categories)
            var c = order[i] if direction == 0 else order[m - 1 - i]
            weight_left = ftz(weight_left + _set_cell_host[spare](hist, leaf_base + first, c, cells_n, spare_weight))
            sum_left = ftz(
                sum_left + _set_cell_host[spare](hist, leaf_base + hist_cells + first, c, cells_n, spare_stat)
            )
            rows_left = ftz(
                rows_left + _set_cell_host[spare](hist, leaf_base + 2 * hist_cells + first, c, cells_n, spare_rows)
            )
            var rejected = False
            var gain = set_candidate_gain(
                weight_left, rows_left, sum_left, part_weight, part_stat, part_rows, rows_scale, rows_bound,
                parent_score, lambda_l2, lower, upper, rejected,
            )
            if rejected:
                continue
            if gain > best_gain:
                best_gain = gain
                best_candidate = i if direction == 0 else prefixes + i
                best_rows = rows_left
    if best_candidate < 0:
        return -GBDT_FLOAT32_MAX
    var missing = set_missing_code(missing_word)
    var missing_in_set = False
    for place in range(m):  # small-loop(the categories of the node's order): the winning set's bits
        if set_candidate_holds(best_candidate, m, place):
            var c = order[place]
            words[unsafe_offset=c >> 5] = words[unsafe_offset=c >> 5] | (UInt32(1) << UInt32(c & 31))
            if c == missing:
                missing_in_set = True
    var left_more = best_rows > ftz(part_rows - best_rows)
    if set_route_unseen(missing_word, missing_in_set, left_more) and unseen_code < SET_CODES:
        words[unsafe_offset=unseen_code >> 5] = words[unsafe_offset=unseen_code >> 5] | (
            UInt32(1) << UInt32(unseen_code & 31)
        )
    if missing_word < Int32(-1) and left_more and missing >= 0 and missing < SET_CODES:
        # the missing category has a code and no training row: it goes where an unseen one goes
        words[unsafe_offset=missing >> 5] = words[unsafe_offset=missing >> 5] | (UInt32(1) << UInt32(missing & 31))
    return ftz(best_gain)


def _score_leaves_constrained[
    rows_rule: Bool,
    # (audit w1074a) the fit's `TSplitConstraints.extended()`: each leaf's own
    # draw of features and the two values of 'intermediate' are read by that
    # instantiation only
    extended: Bool = False,
    # (lane w1074b; a compile-time word since lane w1074c) the leaf's own
    # term under no bound: the method was given by one of LightGBM's words
    # (`TSplitConstraints.own_term_free`; `leafwise_score_body.mojo`, THE
    # LEAF'S OWN TERM), the device's `free_parent` instantiation of its scan.
    # The caller's extended instantiation takes `[False, True, True]` for
    # such a fit; every other call's is `False`, whose statements are the
    # ones this function had.
    free_parent: Bool = False,
](
    hist: List[Float32],
    hist_cells: Int,
    part_stats: List[Float32],
    visit: List[Int],
    lambda_l2: Float32,
    cosine: Bool,
    min_child_hessian: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    argmax_blocks: Int,
    bf_feature: List[Int],
    bf_bin: List[Int],
    layout: CompressedIndexLayout,
    reg_alpha: Float32,
    max_delta_step: Float32,
    rows_scale: Float32,
    rows_bound: Float32,
    mut cons: _NsConstraintState,
    mut leaves: List[_NsLeaf],
    spec: TSplitConstraints,
    support_bound: Float32,
    # (lane w1070; audit w1070a) the fit's set plane, `SET_WORDS` words a
    # leaf slot: the set of each leaf whose winner is a set column (the
    # device's `TSetSplitWorkspace.h_leaf_sets`). Empty, and untouched, for a
    # fit without set columns; it was a list in every leaf, copied with it
    mut leaf_sets: List[UInt32],
):
    """`_score_leaves` with the constrained candidate (same units, same
    block walk, same reduce), then the device's
    `constraint_prospect_kernel`: for each visited leaf with a defined
    winner, the bounds its children take, from the winning cell's sums.

    `rows_rule` (audit w1056a): scikit-learn's bounded search in its place
    (`kernel/bounded_scores.mojo`'s two kernels): three planes, the rows the
    third (`rows_scale` the tree's fixed-point multiplier, `rows_bound` the
    least grid units a side holds; both unread otherwise)."""
    comptime planes = 3 if rows_rule else 2
    var is_root = len(leaves) == 1
    var n_visit = len(visit)
    var items = n_visit * argmax_blocks
    if items <= 0:
        return
    var n_features = cons.rows.n_features
    var blk_gain = List[Float32](length=items, fill=-GBDT_FLOAT32_MAX)
    var blk_bin = List[Int](length=items, fill=-1)
    # each visited leaf's allowed-feature flags, laid out per visit before
    # the tasks start (the tasks read plain Int words)
    var visit_allowed = List[Int](length=n_visit * n_features, fill=1)
    # ((lane w1074c) `leaf_draw` and `free_parent` stood here, two locals every
    # instantiation declared and tested: the first is read under `comptime if
    # extended`, the second is the compile-time parameter, so the `else`
    # below is the statement this function had)
    comptime if extended:
        if len(cons.draw) == 1:
            # (lane w1074) rsm below 1: each leaf's own flags, its draw under
            # its interaction row (`_NsConstraintState.fill_leaf_draw`)
            for v in range(n_visit):  # driver-loop: over the visited leaves (their allowed flags)
                var leaf_base = visit[v] * n_features
                for ft in range(n_features):  # driver-loop: over features (one visited leaf's allowed set)
                    visit_allowed[v * n_features + ft] = Int(
                        cons.leaf_allowed[leaf_base + ft]
                    )
        elif cons.rows.n_groups > 0:
            for v in range(n_visit):  # driver-loop: over the visited leaves (their allowed rows)
                var group_base = cons.rows.row_of(visit[v]) * n_features
                for ft in range(n_features):  # driver-loop: over features (one visited leaf's allowed set)
                    visit_allowed[v * n_features + ft] = Int(
                        cons.rows.allowed[group_base + ft]
                    )
    else:
        if cons.rows.n_groups > 0:
            for v in range(n_visit):  # driver-loop: over the visited leaves (their allowed rows)
                var row_base = cons.rows.row_of(visit[v]) * n_features
                for ft in range(n_features):  # driver-loop: over features (one visited leaf's allowed set)
                    visit_allowed[v * n_features + ft] = Int(
                        cons.rows.allowed[row_base + ft]
                    )
    # (lane w1070) a fit with category-set columns: each visited leaf's
    # allowed flag of each set column is kept for the set scan below, and the
    # column is then closed to the ordered scan (its cells are one category
    # each, not prefixes). Nothing for a fit without set columns but the
    # length test, once per scored round.
    var n_sets = 0
    var set_allowed = List[Int]()
    comptime if rows_rule:
        n_sets = len(spec.set_feature)
        if n_sets > 0:
            set_allowed = List[Int](length=n_visit * n_sets, fill=0)
            for v in range(n_visit):  # driver-loop: over the visited leaves (their set columns)
                for k in range(n_sets):  # small-loop(the fit's category-set columns)
                    var at = v * n_features + spec.set_feature[k]
                    set_allowed[v * n_sets + k] = visit_allowed[at]
                    visit_allowed[at] = 0
    var units = _gbdt_units(items, 16 * n_visit * hist_cells)
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())
    var part_p = rebind[HostF32Ptr](part_stats.unsafe_ptr())
    var visit_p = rebind[GbdtIntPtr](visit.unsafe_ptr())
    var allowed_p = rebind[GbdtIntPtr](visit_allowed.unsafe_ptr())
    var feat_p = rebind[GbdtIntPtr](bf_feature.unsafe_ptr())
    var gain_p = rebind[HostF32Ptr](blk_gain.unsafe_ptr())
    var bin_p = rebind[GbdtIntPtr](blk_bin.unsafe_ptr())
    var lower_p = rebind[HostF32Ptr](cons.lower.unsafe_ptr())
    var upper_p = rebind[HostF32Ptr](cons.upper.unsafe_ptr())
    var factor_p = rebind[HostF32Ptr](cons.factor.unsafe_ptr())
    var sign_p = rebind[GbdtI32Ptr](cons.sign.unsafe_ptr())

    def score_blocks(unit: Int) {imm units, imm items, imm argmax_blocks, imm hist_cells, imm lambda_l2, imm cosine, imm min_child_hessian, imm score_std_dev, imm level_seed, imm hist_p, imm part_p, imm visit_p, imm feat_p, imm gain_p, imm bin_p, imm lower_p, imm upper_p, imm factor_p, imm sign_p, imm allowed_p, imm n_features, imm reg_alpha, imm max_delta_step, imm rows_scale, imm rows_bound, imm is_root}:
        var item = unit
        while item < items:
            var leaf = visit_p[unsafe_offset=item // argmax_blocks]
            var allowed_base = (item // argmax_blocks) * n_features
            var bx = item % argmax_blocks
            var best_gain = -GBDT_FLOAT32_MAX
            var best_bin = -1
            # the parent's term once per (leaf, block) task, as the device
            # forms it once per thread (it was recomputed per candidate)
            var score_b = Float32(0.0)
            var denum_sqr_b = Float32(1e-10)
            comptime if rows_rule:
                score_b = bounded_parent_score(
                    part_p[unsafe_offset=leaf * planes + 1], part_p[unsafe_offset=leaf * planes], lambda_l2,
                    lower_p[unsafe_offset=leaf], upper_p[unsafe_offset=leaf], is_root,
                )
            else:
                # (lane w1074) the leaf's own term under no bound for a
                # method given by name (`leafwise_score_body.mojo`, THE
                # LEAF'S OWN TERM): the device's `free_parent` instantiation
                # of its scan, a compile-time choice here too (lane w1074c);
                # the `else` is the call every other fit made
                comptime if free_parent:
                    _constrained_parent_host(
                        part_p, leaf, lambda_l2, cosine, reg_alpha, max_delta_step,
                        -GBDT_FLOAT32_MAX, GBDT_FLOAT32_MAX, score_b, denum_sqr_b,
                    )
                else:
                    _constrained_parent_host(
                        part_p, leaf, lambda_l2, cosine, reg_alpha, max_delta_step,
                        lower_p[unsafe_offset=leaf], upper_p[unsafe_offset=leaf], score_b, denum_sqr_b,
                    )
            var run = bx * GBDT_LEAFWISE_BLOCK
            while run < hist_cells:
                for bf in range(run, min(hist_cells, run + GBDT_LEAFWISE_BLOCK)):
                    var feature = feat_p[unsafe_offset=bf]
                    if allowed_p[unsafe_offset=allowed_base + feature] == 0:
                        continue
                    var rejected = False
                    var gain = Float32(0.0)
                    comptime if rows_rule:
                        gain = _leafwise_gain_bounded(
                            hist_p, hist_cells, part_p, leaf, bf, lambda_l2, rows_scale, rows_bound,
                            lower_p[unsafe_offset=leaf], upper_p[unsafe_offset=leaf],
                            sign_p[unsafe_offset=feature], score_b, rejected,
                        )
                    else:
                        gain = _leafwise_gain_constrained(
                            hist_p, hist_cells, part_p, leaf, bf, lambda_l2, cosine,
                            min_child_hessian, score_std_dev, level_seed, feature,
                            reg_alpha, max_delta_step, lower_p[unsafe_offset=leaf], upper_p[unsafe_offset=leaf],
                            factor_p[unsafe_offset=leaf], sign_p[unsafe_offset=feature], score_b, denum_sqr_b,
                            rejected,
                        )
                    if rejected:
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_bin = bf
                run += argmax_blocks * GBDT_LEAFWISE_BLOCK
            gain_p[unsafe_offset=item] = best_gain
            bin_p[unsafe_offset=item] = best_bin
            item += units

    host_parallelize(score_blocks, units)
    # past the join: the tasks read it by pointer (a local is freed at its
    # last named use)
    _ = visit_allowed^
    # (lane w1070) THE CATEGORY-SET SCAN, the device's `set_scan_kernel`: one
    # unit a (visited leaf, set column), each its own gain and its own eight
    # words, across the host's workers; then, in the reduce below, each leaf's
    # best set column against its best ordered split (`set_beats_ordered`).
    var set_gain = List[Float32]()
    var set_word = List[UInt32]()
    comptime if rows_rule:
        if n_sets > 0:
            var set_items = n_visit * n_sets
            set_gain = List[Float32](length=set_items, fill=-GBDT_FLOAT32_MAX)
            set_word = List[UInt32](length=set_items * SET_WORDS, fill=UInt32(0))
            var set_first = List[Int](capacity=n_sets)
            var set_cells = List[Int](capacity=n_sets)
            for k in range(n_sets):  # small-loop(the fit's category-set columns)
                set_first.append(Int(layout.features[spec.set_feature[k]].first_fold_index))
                set_cells.append(Int(layout.features[spec.set_feature[k]].folds))
            var set_units = _gbdt_units(set_items, set_items * SET_CODES * SET_CODES)
            var sg_p = rebind[HostF32Ptr](set_gain.unsafe_ptr())
            var sw_p = rebind[HostU32Ptr](set_word.unsafe_ptr())
            var sa_p = rebind[GbdtIntPtr](set_allowed.unsafe_ptr())
            var sf_p = rebind[GbdtIntPtr](set_first.unsafe_ptr())
            var sc_p = rebind[GbdtIntPtr](set_cells.unsafe_ptr())
            var count_p = rebind[GbdtIntPtr](spec.set_count.unsafe_ptr())
            var missing_p = rebind[GbdtI32Ptr](spec.set_missing.unsafe_ptr())

            def scan_sets(unit: Int) {imm set_units, imm set_items, imm n_sets, imm hist_cells, imm lambda_l2, imm rows_scale, imm rows_bound, imm support_bound, imm is_root, imm hist_p, imm part_p, imm visit_p, imm lower_p, imm upper_p, imm sg_p, imm sw_p, imm sa_p, imm sf_p, imm sc_p, imm count_p, imm missing_p}:
                var item = unit
                while item < set_items:
                    var k = item % n_sets
                    if sa_p[unsafe_offset=item] != 0:
                        var leaf = visit_p[unsafe_offset=item // n_sets]
                        var parent_score = bounded_parent_score(
                            part_p[unsafe_offset=leaf * 3 + 1], part_p[unsafe_offset=leaf * 3], lambda_l2,
                            lower_p[unsafe_offset=leaf], upper_p[unsafe_offset=leaf], is_root,
                        )
                        # (audit w1070a) the scan's instantiation is the
                        # column's: one test a (leaf, column) scan
                        if set_spare_code(
                            missing_p[unsafe_offset=k], count_p[unsafe_offset=k], sc_p[unsafe_offset=k]
                        ) >= 0:
                            sg_p[unsafe_offset=item] = _set_scan_host[True](
                                hist_p, leaf * 3 * hist_cells, hist_cells, sf_p[unsafe_offset=k],
                                sc_p[unsafe_offset=k], part_p[unsafe_offset=leaf * 3],
                                part_p[unsafe_offset=leaf * 3 + 1], part_p[unsafe_offset=leaf * 3 + 2], rows_scale,
                                rows_bound, support_bound, parent_score, lambda_l2, lower_p[unsafe_offset=leaf],
                                upper_p[unsafe_offset=leaf], missing_p[unsafe_offset=k], count_p[unsafe_offset=k],
                                sw_p.unsafe_offset(item * SET_WORDS),
                            )
                        else:
                            sg_p[unsafe_offset=item] = _set_scan_host[False](
                                hist_p, leaf * 3 * hist_cells, hist_cells, sf_p[unsafe_offset=k],
                                sc_p[unsafe_offset=k], part_p[unsafe_offset=leaf * 3],
                                part_p[unsafe_offset=leaf * 3 + 1], part_p[unsafe_offset=leaf * 3 + 2], rows_scale,
                                rows_bound, support_bound, parent_score, lambda_l2, lower_p[unsafe_offset=leaf],
                                upper_p[unsafe_offset=leaf], missing_p[unsafe_offset=k], count_p[unsafe_offset=k],
                                sw_p.unsafe_offset(item * SET_WORDS),
                            )
                    item += set_units

            host_parallelize(scan_sets, set_units)
            # past the join: the tasks read them by pointer
            _ = len(set_allowed)
            _ = len(set_first)
            _ = len(set_cells)
            _ = len(set_gain)
            _ = len(set_word)
            _ = len(spec.set_count)
            _ = len(spec.set_missing)
    for v in range(n_visit):  # driver-loop: over the visited leaves (the host reduce, then the prospect)
        var leaf = visit[v]
        var cell = _reduce_leaf_blocks_core[True](
            blk_gain, blk_bin, v * argmax_blocks, argmax_blocks, bf_feature,
            bf_bin, layout, leaves[leaf],
        )
        comptime if rows_rule:
            if n_sets > 0:
                # the leaf's best set column (the lower column on a tie), then
                # against its ordered winner; the device's
                # `set_winner_merge_kernel`. A set split bounds neither child
                # (no monotone sign on a categorical feature): both take the
                # leaf's own bounds
                var best_k = -1
                var best_set_gain = -GBDT_FLOAT32_MAX
                for k in range(n_sets):  # small-loop(the fit's category-set columns)
                    if set_gain[v * n_sets + k] > best_set_gain:
                        best_set_gain = set_gain[v * n_sets + k]
                        best_k = k
                if best_k >= 0 and set_beats_ordered(
                    best_set_gain, leaves[leaf].best_defined, -leaves[leaf].best_gain
                ):
                    # a leaf whose winner is a set column (the ordered scan
                    # is closed on one, so a winner on a one-hot column of
                    # this fit is always a set split): its set into its slot
                    # of the fit's set plane, which the split reads
                    leaves[leaf].best_feature = Int32(spec.set_feature[best_k])
                    leaves[leaf].best_bin = Int32(0)
                    leaves[leaf].best_gain = -best_set_gain
                    leaves[leaf].best_defined = True
                    for w in range(SET_WORDS):  # small-loop(the eight words of one set)
                        leaf_sets[leaf * SET_WORDS + w] = set_word[(v * n_sets + best_k) * SET_WORDS + w]
                    cons.prospect[4 * leaf] = cons.lower[leaf]
                    cons.prospect[4 * leaf + 1] = cons.upper[leaf]
                    cons.prospect[4 * leaf + 2] = cons.lower[leaf]
                    cons.prospect[4 * leaf + 3] = cons.upper[leaf]
                    continue
        if cell < 0:
            continue
        var leaf_base = leaf * planes * hist_cells
        var part_weight = part_stats[leaf * planes]
        var part_stat = part_stats[leaf * planes + 1]
        var weight_left = max(hist[leaf_base + cell], Float32(0.0))
        var weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
        var sum_left = hist[leaf_base + hist_cells + cell]
        var sum_right = ftz(part_stat - sum_left)
        var value_left = Float32(0.0)
        var value_right = Float32(0.0)
        if cosine:
            value_left = constrained_leaf_value[SCORE_FUNCTION_COSINE, False](
                soft_threshold_l1(sum_left, reg_alpha), weight_left, lambda_l2,
                max_delta_step, cons.lower[leaf], cons.upper[leaf],
            )
            value_right = constrained_leaf_value[SCORE_FUNCTION_COSINE, False](
                soft_threshold_l1(sum_right, reg_alpha), weight_right,
                lambda_l2, max_delta_step, cons.lower[leaf], cons.upper[leaf],
            )
        else:
            value_left = constrained_leaf_value[SCORE_FUNCTION_L2, False](
                soft_threshold_l1(sum_left, reg_alpha), weight_left, lambda_l2,
                max_delta_step, cons.lower[leaf], cons.upper[leaf],
            )
            value_right = constrained_leaf_value[SCORE_FUNCTION_L2, False](
                soft_threshold_l1(sum_right, reg_alpha), weight_right,
                lambda_l2, max_delta_step, cons.lower[leaf], cons.upper[leaf],
            )
        comptime if extended:
            if cons.refresh:
                # (lane w1074) 'intermediate': the two sides' VALUES at the
                # winner (the cell's rows, then the rest), the device's
                # `refresh_prospect_kernel`; the split's install reads them
                cons.prospect[4 * leaf] = value_left
                cons.prospect[4 * leaf + 1] = value_right
                continue
        var left_lower = cons.lower[leaf]
        var left_upper = cons.upper[leaf]
        var right_lower = cons.lower[leaf]
        var right_upper = cons.upper[leaf]
        monotone_child_bounds(
            cons.sign[bf_feature[cell]], value_left, value_right,
            cons.lower[leaf], cons.upper[leaf],
            left_lower, left_upper, right_lower, right_upper,
        )
        cons.prospect[4 * leaf] = left_lower
        cons.prospect[4 * leaf + 1] = left_upper
        cons.prospect[4 * leaf + 2] = right_lower
        cons.prospect[4 * leaf + 3] = right_upper


def _score_leaves_advanced(
    hist: List[Float32],
    hist_cells: Int,
    part_stats: List[Float32],
    visit: List[Int],
    lambda_l2: Float32,
    cosine: Bool,
    min_child_hessian: Float32,
    score_std_dev: Float32,
    level_seed: UInt64,
    argmax_blocks: Int,
    bf_feature: List[Int],
    bf_bin: List[Int],
    layout: CompressedIndexLayout,
    reg_alpha: Float32,
    max_delta_step: Float32,
    mut cons: _NsConstraintState,
    mut leaves: List[_NsLeaf],
):
    """`_score_leaves_constrained` under LightGBM's 'advanced' method (lane
    w1074): the device's `compute_optimal_splits_region_advanced_kernel` and
    `advanced_prospect_kernel`, the same units, block walk and reduce. A
    candidate's two sides are each under the bounds of the leaf's related
    leaves that are next to that side at the candidate's threshold
    (`leafwise_score_body.advanced_entry_sides`), and the leaf's own term
    under the pair of all of them; then, for each visited leaf with a winner,
    the two values its sides take there (`cons.prospect[4 leaf]`, `[4 leaf +
    1]`). The related leaves' values are read as they stand at the round's
    start, as the device's launch reads them."""
    var n_visit = len(visit)
    var items = n_visit * argmax_blocks
    if items <= 0:
        return
    var n_features = cons.rows.n_features
    var blk_gain = List[Float32](length=items, fill=-GBDT_FLOAT32_MAX)
    var blk_bin = List[Int](length=items, fill=-1)
    var visit_allowed = List[Int](length=n_visit * n_features, fill=1)
    if len(cons.draw) == 1:
        for v in range(n_visit):  # driver-loop: over the visited leaves (their allowed flags)
            var flag_base = visit[v] * n_features
            for ft in range(n_features):  # driver-loop: over features (one visited leaf's allowed set)
                visit_allowed[v * n_features + ft] = Int(cons.leaf_allowed[flag_base + ft])
    elif cons.rows.n_groups > 0:
        for v in range(n_visit):  # driver-loop: over the visited leaves (their allowed rows)
            var row_base = cons.rows.row_of(visit[v]) * n_features
            for ft in range(n_features):  # driver-loop: over features (one visited leaf's allowed set)
                visit_allowed[v * n_features + ft] = Int(cons.rows.allowed[row_base + ft])
    # each visited leaf's entries, laid out per visit before the tasks start
    # (the device's `TRefreshWorkspace.stage_visit`), each with its node's
    # value; `rel_leaf` holds the entry's NODE, `rel_tag` its tag plus one
    var rel_off = List[Int](capacity=n_visit + 1)
    var rel_leaf = List[Int]()
    var rel_word = List[Int]()
    var rel_tag = List[Int]()
    var rel_value = List[Float32]()
    for v in range(n_visit):  # driver-loop: over the visited leaves (their entries)
        rel_off.append(len(rel_leaf))
        var v_leaf = visit[v]
        var e = 0
        while e < len(cons.adv[0].entries[v_leaf]):  # driver-loop: over one leaf's entries
            rel_leaf.append(cons.adv[0].entries[v_leaf][e])
            rel_word.append(cons.adv[0].entries[v_leaf][e + 1])
            rel_tag.append(cons.adv[0].entries[v_leaf][e + 2])
            rel_value.append(cons.node_value[cons.adv[0].entries[v_leaf][e]])
            e += ADVANCED_ENTRY_WORDS
    rel_off.append(len(rel_leaf))
    var units = _gbdt_units(items, 16 * n_visit * hist_cells)
    var hist_p = rebind[HostF32Ptr](hist.unsafe_ptr())
    var part_p = rebind[HostF32Ptr](part_stats.unsafe_ptr())
    var visit_p = rebind[GbdtIntPtr](visit.unsafe_ptr())
    var allowed_p = rebind[GbdtIntPtr](visit_allowed.unsafe_ptr())
    var feat_p = rebind[GbdtIntPtr](bf_feature.unsafe_ptr())
    var thr_p = rebind[GbdtIntPtr](bf_bin.unsafe_ptr())
    var gain_p = rebind[HostF32Ptr](blk_gain.unsafe_ptr())
    var bin_p = rebind[GbdtIntPtr](blk_bin.unsafe_ptr())
    var factor_p = rebind[HostF32Ptr](cons.factor.unsafe_ptr())
    var sign_p = rebind[GbdtI32Ptr](cons.sign.unsafe_ptr())
    var off_p = rebind[GbdtIntPtr](rel_off.unsafe_ptr())
    var other_p = rebind[GbdtIntPtr](rel_leaf.unsafe_ptr())
    var word_p = rebind[GbdtIntPtr](rel_word.unsafe_ptr())
    var value_p = rebind[HostF32Ptr](rel_value.unsafe_ptr())
    var tag_p = rebind[GbdtIntPtr](rel_tag.unsafe_ptr())
    var low_p = rebind[GbdtIntPtr](cons.adv[0].low_edge.unsafe_ptr())
    var high_p = rebind[GbdtIntPtr](cons.adv[0].high_edge.unsafe_ptr())

    def score_blocks(unit: Int) {imm units, imm items, imm argmax_blocks, imm hist_cells, imm lambda_l2, imm cosine, imm min_child_hessian, imm score_std_dev, imm level_seed, imm hist_p, imm part_p, imm visit_p, imm feat_p, imm thr_p, imm gain_p, imm bin_p, imm factor_p, imm sign_p, imm allowed_p, imm n_features, imm reg_alpha, imm max_delta_step, imm off_p, imm other_p, imm word_p, imm value_p, imm tag_p, imm low_p, imm high_p}:
        var item = unit
        while item < items:
            var slot = item // argmax_blocks
            var leaf = visit_p[unsafe_offset=slot]
            var allowed_base = slot * n_features
            var bx = item % argmax_blocks
            var best_gain = -GBDT_FLOAT32_MAX
            var best_bin = -1
            var first = off_p[unsafe_offset=slot]
            var last = off_p[unsafe_offset=slot + 1]
            # the leaf's own term under no bound (`leafwise_score_body.mojo`,
            # THE LEAF'S OWN TERM), as the device's kernel forms it
            var score_b = Float32(0.0)
            var denum_sqr_b = Float32(1e-10)
            _constrained_parent_host(
                part_p, leaf, lambda_l2, cosine, reg_alpha, max_delta_step, -GBDT_FLOAT32_MAX, GBDT_FLOAT32_MAX,
                score_b, denum_sqr_b,
            )
            var leaf_base = leaf * 2 * hist_cells
            var part_weight = part_p[unsafe_offset=leaf * 2]
            var part_stat = part_p[unsafe_offset=leaf * 2 + 1]
            var run = bx * GBDT_LEAFWISE_BLOCK
            while run < hist_cells:
                for bf in range(run, min(hist_cells, run + GBDT_LEAFWISE_BLOCK)):
                    var feature = feat_p[unsafe_offset=bf]
                    if allowed_p[unsafe_offset=allowed_base + feature] == 0:
                        continue
                    var weight_left = Float32(0.0)
                    var weight_right = Float32(0.0)
                    if constrained_child_masses(
                        hist_p[unsafe_offset=leaf_base + bf], part_weight, min_child_hessian, weight_left, weight_right,
                    ):
                        continue
                    var threshold = thr_p[unsafe_offset=bf]
                    var left_lower = -GBDT_FLOAT32_MAX
                    var left_upper = GBDT_FLOAT32_MAX
                    var right_lower = -GBDT_FLOAT32_MAX
                    var right_upper = GBDT_FLOAT32_MAX
                    for entry in range(first, last):
                        var word = word_p[unsafe_offset=entry]
                        var tag = tag_p[unsafe_offset=entry]
                        var edge = other_p[unsafe_offset=entry] * n_features + feature
                        advanced_entry_sides(
                            (word & 1) != 0, tag == 0 or tag == feature + 1, (word >> 1) == feature,
                            value_p[unsafe_offset=entry],
                            low_p[unsafe_offset=edge], high_p[unsafe_offset=edge], threshold,
                            left_lower, left_upper, right_lower, right_upper,
                        )
                    var rejected = False
                    var gain = Float32(0.0)
                    var sum_left = hist_p[unsafe_offset=leaf_base + hist_cells + bf]
                    if cosine:
                        gain = constrained_candidate_gain_sided[SCORE_FUNCTION_COSINE, False](
                            weight_left, weight_right, sum_left, part_stat, score_b, denum_sqr_b, lambda_l2,
                            reg_alpha, max_delta_step, left_lower, left_upper, right_lower, right_upper,
                            sign_p[unsafe_offset=feature], factor_p[unsafe_offset=leaf], score_std_dev, level_seed,
                            feature, Float32(1.0), rejected,
                        )
                    else:
                        gain = constrained_candidate_gain_sided[SCORE_FUNCTION_L2, False](
                            weight_left, weight_right, sum_left, part_stat, score_b, denum_sqr_b, lambda_l2,
                            reg_alpha, max_delta_step, left_lower, left_upper, right_lower, right_upper,
                            sign_p[unsafe_offset=feature], factor_p[unsafe_offset=leaf], score_std_dev, level_seed,
                            feature, Float32(1.0), rejected,
                        )
                    if rejected:
                        continue
                    if gain > best_gain:
                        best_gain = gain
                        best_bin = bf
                run += argmax_blocks * GBDT_LEAFWISE_BLOCK
            gain_p[unsafe_offset=item] = best_gain
            bin_p[unsafe_offset=item] = best_bin
            item += units

    host_parallelize(score_blocks, units)
    # past the join: the tasks read them by pointer (a local is freed at its
    # last named use)
    _ = visit_allowed^
    for v in range(n_visit):  # driver-loop: over the visited leaves (the host reduce, then the prospect)
        var leaf = visit[v]
        var cell = _reduce_leaf_blocks_core[True](
            blk_gain, blk_bin, v * argmax_blocks, argmax_blocks, bf_feature, bf_bin, layout, leaves[leaf],
        )
        if cell < 0:
            continue
        var feature = bf_feature[cell]
        var threshold = bf_bin[cell]
        var left_lower = -GBDT_FLOAT32_MAX
        var left_upper = GBDT_FLOAT32_MAX
        var right_lower = -GBDT_FLOAT32_MAX
        var right_upper = GBDT_FLOAT32_MAX
        for entry in range(rel_off[v], rel_off[v + 1]):  # driver-loop: over the leaf's related leaves (the winner's bounds)
            var edge = rel_leaf[entry] * n_features + feature
            advanced_entry_sides(
                (rel_word[entry] & 1) != 0, rel_tag[entry] == 0 or rel_tag[entry] == feature + 1,
                (rel_word[entry] >> 1) == feature, rel_value[entry],
                cons.adv[0].low_edge[edge], cons.adv[0].high_edge[edge], threshold,
                left_lower, left_upper, right_lower, right_upper,
            )
        var leaf_base = leaf * 2 * hist_cells
        var part_weight = part_stats[leaf * 2]
        var part_stat = part_stats[leaf * 2 + 1]
        var weight_left = max(hist[leaf_base + cell], Float32(0.0))
        var weight_right = ftz(max(part_weight - weight_left, Float32(0.0)))
        var sum_left = hist[leaf_base + hist_cells + cell]
        var sum_right = ftz(part_stat - sum_left)
        if cosine:
            cons.prospect[4 * leaf] = constrained_leaf_value[SCORE_FUNCTION_COSINE, False](
                soft_threshold_l1(sum_left, reg_alpha), weight_left, lambda_l2, max_delta_step, left_lower, left_upper,
            )
            cons.prospect[4 * leaf + 1] = constrained_leaf_value[SCORE_FUNCTION_COSINE, False](
                soft_threshold_l1(sum_right, reg_alpha), weight_right, lambda_l2, max_delta_step, right_lower,
                right_upper,
            )
        else:
            cons.prospect[4 * leaf] = constrained_leaf_value[SCORE_FUNCTION_L2, False](
                soft_threshold_l1(sum_left, reg_alpha), weight_left, lambda_l2, max_delta_step, left_lower, left_upper,
            )
            cons.prospect[4 * leaf + 1] = constrained_leaf_value[SCORE_FUNCTION_L2, False](
                soft_threshold_l1(sum_right, reg_alpha), weight_right, lambda_l2, max_delta_step, right_lower,
                right_upper,
            )
    # (kept alive past the join and the prospect)
    _ = rel_off^
    _ = rel_leaf^
    _ = rel_word^
    _ = rel_tag^
    _ = rel_value^


def _reduce_leaf_blocks(
    blk_gain: List[Float32],
    blk_bin: List[Int],
    first: Int,
    argmax_blocks: Int,
    bf_feature: List[Int],
    bf_bin: List[Int],
    layout: CompressedIndexLayout,
    mut output: _NsLeaf,
):
    """The host reduce of one leaf's score-block records (the fold is
    `_reduce_leaf_blocks_core`'s; this entry does not keep the cell)."""
    _ = _reduce_leaf_blocks_core[False](
        blk_gain, blk_bin, first, argmax_blocks, bf_feature, bf_bin, layout,
        output,
    )


@always_inline
def _reduce_leaf_blocks_core[
    want_cell: Bool
](
    blk_gain: List[Float32],
    blk_bin: List[Int],
    first: Int,
    argmax_blocks: Int,
    bf_feature: List[Int],
    bf_bin: List[Int],
    layout: CompressedIndexLayout,
    mut output: _NsLeaf,
) -> Int:
    """The host reduce of one leaf's score-block records
    (`blk_gain[first + bx]`, `blk_bin[first + bx]`; a bin of -1 is the
    poison record), blocks in order (`_score_leaves`). Returns the
    winning record's histogram cell when `want_cell` (the device fold's
    record word 4), else -1 with no bookkeeping."""
    var cell = -1
    output.reset_best()
    for bx in range(argmax_blocks):
        if blk_bin[first + bx] < 0:
            continue
        var our_gain = ftz(blk_gain[first + bx])
        var feature = bf_feature[blk_bin[first + bx]]
        var bin = bf_bin[blk_bin[first + bx]]
        # `TBinFeatureTable.to_split`'s clamp (`:252-257`): a one-hot bin
        # to `folds`, a float bin to `folds - 1`
        var max_bin = Int(layout.features[feature].folds) - 1
        if layout.features[feature].one_hot_feature:
            max_bin = Int(layout.features[feature].folds)
        if bin > max_bin:
            bin = max_bin
        var cand_gain = -our_gain
        # `if (blockProps[i] < bestSplits[scoreBlockId])`, the incumbent
        # starting as the default record (`reset_best` above holds exactly
        # its fields: gain Float32.MAX, feature (ui32)-1, bin 0)
        if _best_split_less(
            cand_gain, Int32(feature), Int32(bin),
            output.best_gain, output.best_feature, output.best_bin,
        ):
            output.best_feature = Int32(feature)
            output.best_bin = Int32(bin)
            output.best_gain = cand_gain
            output.best_defined = True
            comptime if want_cell:
                cell = blk_bin[first + bx]
    return cell


# ===========================================================================
# THE DRIVER: `fit_non_symmetric_tree`
# ===========================================================================


def _is_terminal_leaf(
    leaf: _NsLeaf, min_leaf_size: Float64, max_depth: Int
) -> Bool:
    """`is_terminal_leaf` (`greedy_search_helper_depthwise.mojo:504-527`),
    non-symmetric arm: `size <= min_leaf_size` or `depth >= max_depth`."""
    if Float64(leaf.size) <= min_leaf_size:
        return True
    return leaf.depth() >= max_depth


def _leaf_drawn_rows[through_index: Bool](
    plane: List[Float32], row_index: List[Int], n_rows: Int, p_off: List[Int], p_sz: List[Int], n_live: Int,
) -> List[Int]:
    """`drawn_rows_kernel` (kernel/drawn_rows.mojo; lane w707b) on the host: how many rows of each live leaf have a
    nonzero word in `plane`: the weight plane `stats[0 .. n_rows)` in the partition's order (`row_index` unread), or
    with `through_index` the tree's draws in row order. The positions split over the host workers, each with its own
    counts, added after (integers)."""
    var units = max(_gbdt_units(n_rows, n_rows), 1)
    var chunk = host_predict_chunk(n_rows, units)
    var parts = List[Int](length=units * n_live, fill=0)
    var sp = Pointer(to=plane)
    var rp = Pointer(to=row_index)
    var op = Pointer(to=p_off)
    var zp = Pointer(to=p_sz)
    var cp = Pointer(to=parts)

    def count(unit: Int) {imm sp, imm rp, imm op, imm zp, imm cp, imm chunk, imm n_rows, imm n_live}:
        var lo = unit * chunk
        var hi = min(lo + chunk, n_rows)
        for leaf in range(n_live):  # driver-loop: over the live leaves
            var first = op[][leaf]
            var mine = 0
            for pos in range(max(first, lo), min(first + zp[][leaf], hi)):  # native data loop (one task's rows)
                var at = pos
                comptime if through_index:
                    at = rp[][pos]
                if sp[][at] != Float32(0.0):
                    mine += 1
            cp[][unit * n_live + leaf] = mine

    host_parallelize(count, units)
    var drawn = List[Int](length=n_live, fill=0)
    for unit in range(units):  # small-loop(the tasks' counts)
        for leaf in range(n_live):  # small-loop(the live leaves)
            drawn[leaf] += parts[unit * n_live + leaf]
    return drawn^


def _fill_rows_plane(mut stats: List[Float32], n_rows: Int, unit: Float32):
    """`rows_plane_kernel` on the host (audit w1056a): plane 2 of `stats`,
    every row's one word, the rows split over the host workers. Once per tree
    of a `rows_rule` fit, whose `stats` holds three planes."""
    var units = max(_gbdt_units(n_rows, n_rows), 1)
    var chunk = host_predict_chunk(n_rows, units)
    var plane = Pointer(to=stats)

    def rows(task: Int) {imm plane, imm chunk, imm n_rows, imm unit}:
        for row in range(task * chunk, min(n_rows, (task + 1) * chunk)):  # native data loop (one task's rows)
            plane[][2 * n_rows + row] = unit

    host_parallelize(rows, units)


def _grow_non_symmetric_tree[
    ns_variant: Int
](
    n_rows: Int,
    n_features: Int,
    layout: CompressedIndexLayout,
    blocks: List[PolicyBlock],
    cindex: List[UInt32],
    mut stats: List[Float32],
    fixed_scale: Float32,
    bf_feature: List[Int],
    bf_bin: List[Int],
    params: GbdtHostTreeParams,
    random_strength: Float32,
    tree_seed: UInt64,
    cons_spec: List[TSplitConstraints],
    mut cons_state: List[_NsConstraintState],
    draws: List[Float32],
    # (lane w1089h) read by the two NS_VARIANT_SIZED* instantiations only: the
    # tree's model_size_reg marks and weights; None for every other fit (the
    # device's parameter of the same name)
    var sized: Optional[TSizedLeaves] = None,
) raises -> _NsTree:
    """`fit_non_symmetric_tree` (see the module docstring, stage 3). `stats`
    arrives in document order and leaves permuted by the splits, as the
    device plane does; the caller rewrites it before the next tree. `draws`:
    read by the NS_VARIANT_DRAWN* instantiations only, the tree's draws in
    row order (the device's plane behind the searcher's own), or empty where
    the weight plane is what they count."""
    # Region is Lossguide's tree with another next leaf (lane w1289d): the
    # selection reads `region`, everything else `lossguide`
    var region = params.policy == GROW_REGION
    var lossguide = grows_leaf_by_leaf(params.policy)
    var cosine = (
        params.score_function == GBDT_HOST_SCORE_COSINE_NS
        or params.score_function == GBDT_HOST_SCORE_NEWTON_COSINE
    )
    # `level_rand = TRandom(random_seed)` (`:1152`) and `CreateInitialSubsets`'
    # ScoreStdDev (`:1179-1187`): the strength times `compute_target_std_dev`
    # over the (bootstrapped) planes in document order
    var level_rand = TRandom(tree_seed)
    var score_std_dev = Float32(0.0)
    if random_strength != Float32(0.0):
        score_std_dev = Float32(
            Float64(random_strength) * _target_std_dev(stats, n_rows)
        )
    var max_leaves = params.max_leaves
    var max_depth = params.base.max_depth
    var lambda_l2 = params.base.l2_leaf_reg
    var hist_cells = layout.hist_cells

    # `argmaxBlockCount = Min(CeilDivide(binFeatureCount, 256), 64)` (`:853`)
    var argmax_blocks = (hist_cells + 255) // 256
    if argmax_blocks > 64:
        argmax_blocks = 64
    if argmax_blocks < 1:
        argmax_blocks = 1

    # ---- CreateInitialSubsets (`:1057-1100`) ----
    var row_index = List[Int](length=n_rows, fill=0)
    _identity_rows(row_index, n_rows)
    var p_off = List[Int](length=max_leaves, fill=0)
    var p_sz = List[Int](length=max_leaves, fill=0)
    p_sz[0] = n_rows
    # the search planes: the weight (or Hessian) and the gradient; three for a
    # HistGradientBoosting fit under constraints, whose rows are the third
    # (audit w1056a; the device's `stat_count`, kernel/bounded_scores.mojo)
    var rows_rule = len(cons_spec) == 1 and cons_spec[0].rows_rule
    var planes = 3 if rows_rule else 2
    var rows_bound = Float32(0.0)
    # (lane w1070) a fit with category-set columns: the least support of a
    # category in the rows plane's units, and the tree's sets in the order of
    # its splits (`SET_WORDS` words each; a set node's path bin is its index
    # here until the tree is built). Empty and unread for every other fit.
    var support_bound = Float32(0.0)
    var tree_sets = List[UInt32]()
    var has_sets = False
    # the set of each leaf whose winner is a set column, `SET_WORDS` words a
    # leaf slot (`_score_leaves_constrained` writes it, the split reads it);
    # allocated once per tree of a fit with set columns, empty otherwise
    var leaf_sets = List[UInt32]()
    if rows_rule:
        if not lossguide or cosine:
            raise Error(
                "_grow_non_symmetric_tree: the bounded search of"
                " HistGradientBoosting is Lossguide's, under an L2 score"
            )
        var quantum = rows_plane_quantum(n_rows)
        rows_bound = rows_plane_bound(params.min_child_hessian, quantum)
        support_bound = set_support_bound(quantum)
        has_sets = cons_spec[0].has_sets()
        if has_sets:
            leaf_sets = List[UInt32](length=max_leaves * SET_WORDS, fill=UInt32(0))
        _fill_rows_plane(stats, n_rows, quantum / fixed_scale)
    var hist = List[Float32](length=max_leaves * planes * hist_cells, fill=Float32(0.0))
    var part_stats = List[Float32](length=planes * max_leaves, fill=Float32(0.0))
    var leaves = List[_NsLeaf]()
    leaves.append(_fresh_leaf(n_rows))
    var parent_of = List[Int]()
    parent_of.append(0)
    # lanes gbdt-constraints-2 and -3: the instantiation (`ns_variant`,
    # `structure_searcher_options.mojo`; `_ns_fit_core` picks it once per
    # fit), as the device driver's: NS_VARIANT_PLAIN compiles none of the
    # code below, NS_VARIANT_HESSIAN_GUARD the child-Hessian rejection and
    # its terminal flags, NS_VARIANT_CONSTRAINED the constrained score and
    # the per-leaf records. The scalars are read by the last one only.
    # NS_VARIANT_DRAWN and NS_VARIANT_DRAWN_CONSTRAINED (lanes w707b, w707c):
    # those two with `min_leaf_size` counting a leaf's drawn rows
    # NS_VARIANT_EXTENDED and NS_VARIANT_DRAWN_EXTENDED (lane w1074, audit
    # w1074a): the constrained ones for a fit that draws features per leaf
    # (rsm below 1) or runs LightGBM's 'intermediate' / 'advanced' monotone
    # methods (one leaf a round, the leaves a split bounds scored again);
    # every statement those ask for is under `cons_extended`, a compile-time
    # False in the five other instantiations
    comptime count_drawn = (
        ns_variant == NS_VARIANT_DRAWN
        or ns_variant == NS_VARIANT_DRAWN_CONSTRAINED
        or ns_variant == NS_VARIANT_DRAWN_EXTENDED
        or ns_variant == NS_VARIANT_SIZED_DRAWN
    )
    comptime hessian_guard = (
        ns_variant == NS_VARIANT_HESSIAN_GUARD
        or ns_variant == NS_VARIANT_DRAWN
        or ns_variant == NS_VARIANT_SIZED
        or ns_variant == NS_VARIANT_SIZED_DRAWN
    )
    # NS_VARIANT_SIZED (lane w1089h): CatBoost's model_size_reg, one leaf a
    # round, its two sides at the statistics' weights of that moment
    # (`gbdt/methods/model_size_reg.mojo`, THE LEAFWISE TREES), read off `sized`;
    # NS_VARIANT_SIZED_DRAWN (lane w1089i): that with the drawn-row count
    comptime sized_leaves = (
        ns_variant == NS_VARIANT_SIZED or ns_variant == NS_VARIANT_SIZED_DRAWN
    )
    comptime if sized_leaves:
        if not sized or sized.value().state.n_columns != n_features or len(cons_spec) != 0:
            raise Error(
                "model_size_reg: the leafwise search holds no weights for its"
                " columns (an internal bookkeeping fault; please report it)"
            )
    comptime cons_extended = (
        ns_variant == NS_VARIANT_EXTENDED
        or ns_variant == NS_VARIANT_DRAWN_EXTENDED
    )
    comptime cons_full = (
        ns_variant == NS_VARIANT_CONSTRAINED
        or ns_variant == NS_VARIANT_DRAWN_CONSTRAINED
        or cons_extended
    )
    var cons_shaping = False
    var cons_alpha = Float32(0.0)
    var cons_delta = Float32(0.0)
    var cons_penalty = Float32(0.0)
    # ((lane w1074c) `ext_refresh` and `ext_advanced` stood here, two locals
    # every instantiation declared and only the extended ones assigned: what
    # they held is read off `cons_state[0]` under `comptime if cons_extended`
    # at each place below, so the five other instantiations hold no word and
    # no test of it)
    comptime if cons_full:
        if len(cons_spec) != 1:
            raise Error(
                "_grow_non_symmetric_tree: the constrained instantiation"
                " needs the fit's one TSplitConstraints"
            )
        cons_alpha = cons_spec[0].reg_alpha
        cons_delta = cons_spec[0].max_delta_step
        cons_penalty = cons_spec[0].monotone_penalty
        cons_shaping = cons_spec[0].shapes_tree()
        if len(cons_state) == 0:
            comptime if cons_extended:
                # (lane w1074c) a monotone method given by name is
                # LightGBM's, which takes no sign on a categorical feature:
                # refused in its words (the device driver's call), once per
                # fit
                var hot_flags = List[Bool](capacity=n_features)
                for f in range(n_features):  # driver-loop: over features (the layout's one-hot flags, once per fit)
                    hot_flags.append(
                        f < len(layout.features)
                        and layout.features[f].one_hot_feature
                    )
                cons_spec[0].check_method_one_hot(hot_flags)
            cons_state.append(
                _NsConstraintState(
                    max_leaves, n_features, cons_spec[0], layout
                )
            )
        else:
            cons_state[0].begin_tree(cons_spec[0])
        comptime if cons_extended:
            if cons_state[0].refresh:
                # (lane w1074) the plans back to one leaf
                cons_state[0].begin_refresh()
            if len(cons_state[0].draw) == 1:
                # (lane w1074) a leaf's own draw is per-leaf state too; the
                # tree's fold counts and the root's own draw
                cons_shaping = True
                cons_state[0].begin_draw(layout)

    var max_iterations = max_depth + 2
    if lossguide:
        max_iterations = max_leaves + 1
    comptime if cons_extended:
        if cons_state[0].refresh:
            # (lane w1074) one leaf a round under either policy
            max_iterations = max_leaves + 1
    comptime if sized_leaves:
        max_iterations = max_leaves + 1  # one leaf a round under either policy
    var iteration = 0
    var leaf_weights_by_id = List[Float64]()
    while True:
        iteration += 1
        if iteration > max_iterations:
            raise Error(
                String("lossguide" if lossguide else "depthwise")
                + " growth loop did not terminate in "
                + String(max_iterations) + " iterations; leaves="
                + String(len(leaves))
            )

        # ---- BuildNecessaryHistograms (`:1249-1572`) ----
        var records = List[LeafRecord]()
        for i in range(len(leaves)):
            records.append(
                LeafRecord(
                    UInt32(leaves[i].size), leaves[i].histograms_type,
                    parent_of[i], leaves[i].is_terminal,
                )
            )
        var plan = build_necessary_histograms(records)
        var non_zero = non_zero_leaves(records, plan.compute_ids)

        # the IDENTICAL zero pass over every compute slot (`:1384-1416`)
        for i in range(len(plan.compute_ids)):
            var slot = Int(plan.compute_ids[i])
            for c in range(planes * hist_cells):
                hist[slot * planes * hist_cells + c] = Float32(0.0)

        if len(non_zero) > 0:
            var compute = List[Int]()
            for i in range(len(non_zero)):
                compute.append(Int(non_zero[i]))
            var depth_arg = iteration - 1
            var block_first_bin = 0
            for b in range(len(blocks)):
                ref blk = blocks[b]
                var total = 0
                for k in range(blk.count()):
                    total += Int(blk.folds[k])
                if blk.policy == POLICY_BINARY:
                    _binary_block_n(
                        blk, block_first_bin, hist_cells, planes, compute, depth_arg,
                        p_off, p_sz, row_index, stats, cindex, n_rows,
                        fixed_scale, hist,
                    )
                elif blk.policy == POLICY_HALF_BYTE:
                    _half_byte_block_n(
                        blk, block_first_bin, hist_cells, planes, compute, depth_arg,
                        p_off, p_sz, row_index, stats, cindex, n_rows,
                        fixed_scale, hist,
                    )
                elif blk.policy == POLICY_ONE_BYTE:
                    _one_byte_block_n(
                        blk, block_first_bin, hist_cells, planes, compute, p_off, p_sz,
                        row_index, stats, cindex, layout, n_rows, fixed_scale,
                        hist,
                    )
                block_first_bin += total
            # the device scan kernel's body over the built set (`_scan_histograms`, `:1485-1500`)
            _scan_histograms(hist, hist_cells, planes, compute, layout, n_features)

        # the device subtraction kernel's body over the pairs (`_subtract_histograms`, `:1507-1556`)
        # (a pair's larger sibling is written by that pair alone, and no
        # pair reads a slot another pair writes: the pairs are independent)
        var pair_from = List[Int](capacity=len(plan.subtract_from))
        var pair_what = List[Int](capacity=len(plan.subtract_from))
        for j in range(len(plan.subtract_from)):
            pair_from.append(Int(plan.subtract_from[j]))
            pair_what.append(Int(plan.subtract_what[j]))
        _subtract_histograms(
            hist, hist_cells, pair_from, pair_what, len(pair_from), planes
        )

        # `allUpdatedLeaves` (`:1562-1566`)
        var updated = plan.updated_ids()
        for i in range(len(updated)):
            var id = Int(updated[i])
            leaves[id].histograms_type = HISTOGRAMS_CURRENT_PATH
            leaves[id].reset_best()

        # ---- SelectLeavesToVisit (`:549-570`) ----
        var visit = List[Int]()
        for i in range(len(leaves)):
            if not leaves[i].is_terminal and not leaves[i].best_defined:
                visit.append(i)
        if len(visit) > 0:
            # the partition stats, every leaf (`:1617-1652`)
            var level_stats = _partition_stats_level(
                stats, n_rows, planes, GBDT_PARTITION_CHUNKS, p_off, p_sz,
                len(leaves),
            )
            for i in range(planes * len(leaves)):
                part_stats[i] = level_stats[i]
            comptime if cons_extended:
                # ((lane w1074) 'intermediate' and 'advanced' score again the
                # leaves a split bounded, beside its two new ones)
                if lossguide and len(visit) > 2 and not cons_state[0].refresh:
                    raise Error(
                        "mojolearn: internal error in the Lossguide search: it scored "
                        + String(len(visit))
                        + " leaves at once, at most 2 are allowed; please report it"
                    )
            else:
                if lossguide and len(visit) > 2:
                    raise Error(
                        "mojolearn: internal error in the Lossguide search: it scored "
                        + String(len(visit))
                        + " leaves at once, at most 2 are allowed; please report it"
                    )
            # `Random.NextUniformL()`, one draw per launch (`:1656`)
            var level_seed = level_rand.next_uniform_l()
            var noise = score_std_dev if cosine else Float32(0.0)
            # a rejected leaf cannot become eligible later in this tree
            # (`:2001-2004`): the terminal flags, in the two instantiations
            # that can reject a candidate
            comptime if cons_full:
                if rows_rule:
                    _score_leaves_constrained[True](
                        hist, hist_cells, part_stats, visit, lambda_l2, cosine,
                        params.min_child_hessian, noise, level_seed,
                        argmax_blocks, bf_feature, bf_bin, layout,
                        cons_alpha, cons_delta, fixed_scale, rows_bound,
                        cons_state[0], leaves, cons_spec[0], support_bound,
                        leaf_sets,
                    )
                else:
                    comptime if cons_extended:
                        if cons_state[0].advanced:
                            # (lane w1074) each side of a candidate under the
                            # bounds of its leaf's entries at its threshold
                            _score_leaves_advanced(
                                hist, hist_cells, part_stats, visit, lambda_l2, cosine,
                                params.min_child_hessian, noise, level_seed,
                                argmax_blocks, bf_feature, bf_bin, layout,
                                cons_alpha, cons_delta, cons_state[0], leaves,
                            )
                        elif cons_spec[0].own_term_free():
                            # (lane w1074b; w1074c: 'basic' given by name
                            # too) the method is LightGBM's: the leaf's own
                            # term under no bound, the `free_parent`
                            # instantiation; one test a scored round
                            _score_leaves_constrained[False, True, True](
                                hist, hist_cells, part_stats, visit, lambda_l2, cosine,
                                params.min_child_hessian, noise, level_seed,
                                argmax_blocks, bf_feature, bf_bin, layout,
                                cons_alpha, cons_delta, fixed_scale, rows_bound,
                                cons_state[0], leaves, cons_spec[0], support_bound,
                                leaf_sets,
                            )
                        else:
                            # (a fit that draws features per leaf and names
                            # no method)
                            _score_leaves_constrained[False, True](
                                hist, hist_cells, part_stats, visit, lambda_l2, cosine,
                                params.min_child_hessian, noise, level_seed,
                                argmax_blocks, bf_feature, bf_bin, layout,
                                cons_alpha, cons_delta, fixed_scale, rows_bound,
                                cons_state[0], leaves, cons_spec[0], support_bound,
                                leaf_sets,
                            )
                    else:
                        _score_leaves_constrained[False](
                            hist, hist_cells, part_stats, visit, lambda_l2, cosine,
                            params.min_child_hessian, noise, level_seed,
                            argmax_blocks, bf_feature, bf_bin, layout,
                            cons_alpha, cons_delta, fixed_scale, rows_bound,
                            cons_state[0], leaves, cons_spec[0], support_bound,
                            leaf_sets,
                        )
                if params.min_child_hessian >= Float32(0.0) or cons_shaping:
                    for i in range(len(visit)):  # driver-loop: over the visited leaves (terminal flags for rejected leaves)
                        if not leaves[visit[i]].best_defined:
                            leaves[visit[i]].is_terminal = True
            else:
                comptime if sized_leaves:
                    # (lane w1089h) the round's column weights (the device's
                    # copy into the pool's)
                    sized.value().stage_weights(len(leaves) == 1)
                    _score_leaves[hessian_guard, True](
                        hist, hist_cells, part_stats, visit, lambda_l2, cosine,
                        params.min_child_hessian, noise, level_seed,
                        argmax_blocks, bf_feature, bf_bin, layout, leaves,
                        Optional(rebind[HostF32Ptr](sized.value().state.level_weights.unsafe_ptr())),
                    )
                    _ = sized.value().most  # the weights outlive the join
                else:
                    _score_leaves[hessian_guard](
                        hist, hist_cells, part_stats, visit, lambda_l2, cosine,
                        params.min_child_hessian, noise, level_seed,
                        argmax_blocks, bf_feature, bf_bin, layout, leaves,
                    )
                comptime if hessian_guard:
                    for i in range(len(visit)):  # driver-loop: over the visited leaves (terminal flags for rejected leaves)
                        if not leaves[visit[i]].best_defined:
                            leaves[visit[i]].is_terminal = True
                comptime if sized_leaves:
                    if not lossguide:
                        # Depthwise: what the leaves just scored chose is used
                        # for every leaf scored after them
                        for i in range(len(visit)):  # driver-loop: over the visited leaves (the marks of their splits)
                            ref chosen = leaves[visit[i]]
                            if chosen.best_defined and chosen.best_gain < Float32(0.0) and (
                                Float64(-chosen.best_gain) > params.min_split_gain
                            ):
                                sized.value().mark(Int(chosen.best_feature))

        # ---- SelectLeavesToSplit (`:2034-2045`) ----
        var to_split = List[Int]()
        if lossguide:
            var defined = List[Bool]()
            var gains = List[Float32]()
            for i in range(len(leaves)):
                defined.append(leaves[i].best_defined)
                gains.append(leaves[i].best_gain)
            if region:
                var depths = List[Int]()
                for i in range(len(leaves)):  # driver-loop: over one tree's leaves (their depths)
                    depths.append(leaves[i].depth())
                to_split = region_select_leaves_to_split(defined, gains, depths)
            else:
                to_split = lossguide_select_leaves_to_split(defined, gains)
        else:
            for i in range(len(leaves)):
                if leaves[i].best_defined and leaves[i].best_gain < Float32(0.0):
                    to_split.append(i)
        # the opt-in split-gain threshold (`:2050-2056`)
        if params.min_split_gain >= 0.0:
            var accepted = List[Int]()
            for k in range(len(to_split)):
                if Float64(-leaves[to_split[k]].best_gain) > params.min_split_gain:
                    accepted.append(to_split[k])
            to_split = accepted^
        # (lane w1074) 'intermediate' and 'advanced': one leaf a round, the
        # one of the best gain among the chosen, the least id on a tie:
        # LightGBM's leaf-wise order (the device driver's statement and
        # reason; the stored gain is the negated improvement)
        comptime if cons_extended:
            if cons_state[0].refresh and len(to_split) > 1:
                var r_pick = to_split[0]
                for k in range(1, len(to_split)):  # driver-loop: over the leaves chosen this round (the best gain)
                    if leaves[to_split[k]].best_gain < leaves[r_pick].best_gain:
                        r_pick = to_split[k]
                var r_one = List[Int]()
                r_one.append(r_pick)
                to_split = r_one^
        comptime if sized_leaves:
            comptime if count_drawn:
                # (lane w1089i) CatBoost's CPU trainer splits no root of fewer
                # drawn rows than min_data_in_leaf either (the device driver's
                # statement)
                if iteration == 1:
                    var root_drawn: List[Int]
                    if len(draws) > 0:
                        root_drawn = _leaf_drawn_rows[True](draws, row_index, n_rows, p_off, p_sz, 1)
                    else:
                        root_drawn = _leaf_drawn_rows[False](stats, row_index, n_rows, p_off, p_sz, 1)
                    if Float64(root_drawn[0]) <= params.min_leaf_size:
                        to_split = List[Int]()
            if not lossguide:
                # (lane w1089h) Depthwise with model_size_reg: ONE leaf a
                # round, the levels in order and each from the left, of the
                # leaves accepted above (the device driver's statements)
                var improving = List[Bool](length=len(leaves), fill=False)
                for k in range(len(to_split)):  # driver-loop: over the improving leaves (their flags)
                    improving[to_split[k]] = True
                to_split = List[Int]()
                var next_leaf = sized.value().next_leaf(improving)
                if next_leaf >= 0:
                    to_split.append(next_leaf)

        if len(to_split) > 0:
            # ---- MakeSplit's multi-leaf arm (`:2058-2346`) ----
            var leaves_count = len(leaves)
            # the split chain over every parent's range, zeros then ones
            # (TakeGreater, or TakeBin's `==` on a one-hot column: the
            # device's `split_type` off the layout's `one_hot_feature`),
            # the device histogram copy (the parent into the right slot; no arithmetic) and
            # `update_partitions_after_split_kernel`: `_split_leaves`, the
            # leaves' pieces across the cores
            var right_ids = List[Int](capacity=len(to_split))
            var l_word_base = List[Int](capacity=len(to_split))
            var l_field = List[UInt32](capacity=len(to_split))
            var l_value = List[UInt32](capacity=len(to_split))
            var l_one_hot = List[Int](length=len(to_split), fill=0)
            for i in range(len(to_split)):  # driver-loop: over the leaves to split (one descriptor each)
                var left_id = to_split[i]
                if not leaves[left_id].best_defined:
                    raise Error("Best split is undefined for leaf " + String(left_id))
                ref sfeat = layout.features[Int(leaves[left_id].best_feature)]
                right_ids.append(leaves_count + i)
                l_word_base.append(Int(sfeat.offset) * n_rows)
                l_field.append(UInt32(sfeat.mask << sfeat.shift))
                l_value.append(UInt32(Int(leaves[left_id].best_bin)) << sfeat.shift)
                l_one_hot[i] = 1 if sfeat.one_hot_feature else 0
            comptime if cons_full:
                if has_sets:
                    # (lane w1070) a fit with category-set columns: a leaf
                    # split on one sends the rows whose code is in its set
                    # left (the walkers' own predicate, `ns_set_goes_right`);
                    # one test a round for a constrained fit without them
                    var l_shift = List[UInt32](capacity=len(to_split))
                    var l_sets = List[UInt32](length=len(to_split) * SET_WORDS, fill=UInt32(0))
                    for i in range(len(to_split)):  # driver-loop: over the leaves to split (their sets)
                        var set_leaf = to_split[i]
                        l_shift.append(layout.features[Int(leaves[set_leaf].best_feature)].shift)
                        if l_one_hot[i] != 0:
                            # (a split on a one-hot column of this fit is a
                            # set split: `TSplitConstraints.check_sets`)
                            l_one_hot[i] = NS_NODE_KIND_SET
                            for w in range(SET_WORDS):  # small-loop(the eight words of one set)
                                l_sets[i * SET_WORDS + w] = leaf_sets[set_leaf * SET_WORDS + w]
                    _split_leaves_sets(
                        cindex, n_rows, hist_cells, planes, to_split, right_ids,
                        l_word_base, l_field, l_value, l_one_hot, l_shift, l_sets,
                        row_index, stats, p_off, p_sz, hist,
                    )
                else:
                    _split_leaves(
                        cindex, n_rows, hist_cells, planes, to_split, right_ids,
                        l_word_base, l_field, l_value, l_one_hot, row_index, stats,
                        p_off, p_sz, hist,
                    )
            else:
                _split_leaves(
                    cindex, n_rows, hist_cells, planes, to_split, right_ids,
                    l_word_base, l_field, l_value, l_one_hot, row_index, stats,
                    p_off, p_sz, hist,
                )
            for i in range(len(to_split)):  # driver-loop: over the leaves to split (`SplitLeaf`)
                var left_id = to_split[i]
                var split_f = Int(leaves[left_id].best_feature)
                var split_b = Int(leaves[left_id].best_bin)
                comptime if cons_full:
                    if has_sets and layout.features[split_f].one_hot_feature:
                        # a set node's bin is its set's index in the tree
                        split_b = len(tree_sets) // SET_WORDS
                        for w in range(SET_WORDS):  # small-loop(the eight words of one set)
                            tree_sets.append(leaf_sets[left_id * SET_WORDS + w])
                comptime if sized_leaves:
                    # (lane w1089h) Lossguide marks a split when it is taken;
                    # Depthwise puts its two sides behind their level
                    if lossguide:
                        sized.value().mark(split_f)
                    else:
                        sized.value().add_sides(left_id, leaves_count + i)
                # `SplitLeaf` over the parent snapshot, both children
                var parent = leaves[left_id].copy()
                var child_type = HISTOGRAMS_ZEROES
                if parent.histograms_type == HISTOGRAMS_CURRENT_PATH:
                    child_type = HISTOGRAMS_PREVIOUS_PATH
                var left = _fresh_leaf(0)
                left.histograms_type = child_type
                left.path_features = parent.path_features.copy()
                left.path_bins = parent.path_bins.copy()
                left.path_directions = parent.path_directions.copy()
                var right = left.copy()
                left.path_features.append(split_f)
                left.path_bins.append(split_b)
                left.path_directions.append(GBDT_SPLIT_ZERO)
                right.path_features.append(split_f)
                right.path_bins.append(split_b)
                right.path_directions.append(GBDT_SPLIT_ONE)
                leaves[left_id] = left^
                leaves.append(right^)
                parent_of[left_id] = left_id
                parent_of.append(left_id)
                comptime if cons_full:
                    if cons_shaping:
                        # the device's install record, applied: the
                        # children take the parent's prospect bounds, their
                        # depth's gain factor and their shared allowed row
                        var c_right = leaves_count + i
                        var c_factor = monotone_gain_factor(
                            cons_penalty, parent.depth() + 1
                        )
                        _ = cons_state[0].rows.child_row(
                            left_id, split_f, cons_spec[0]
                        )
                        comptime if cons_extended:
                            if len(cons_state[0].draw) == 1:
                                # (lane w1074) each side's own draw, under its
                                # interaction row
                                cons_state[0].fill_leaf_draw(parent.depth() + 1, left_id)
                                cons_state[0].fill_leaf_draw(parent.depth() + 1, c_right)
                        comptime if cons_extended:
                            if cons_state[0].refresh:
                                # (lane w1074) the round's one split under
                                # 'intermediate' / 'advanced'
                                cons_state[0].refresh_split(
                                    left_id, c_right, split_f, split_b, c_factor
                                )
                            else:
                                # (the `else` below, for a fit that draws or
                                # names 'basic')
                                var e_ll = cons_state[0].prospect[4 * left_id]
                                var e_lu = cons_state[0].prospect[4 * left_id + 1]
                                var e_rl = cons_state[0].prospect[4 * left_id + 2]
                                var e_ru = cons_state[0].prospect[4 * left_id + 3]
                                cons_state[0].lower[left_id] = e_ll
                                cons_state[0].upper[left_id] = e_lu
                                cons_state[0].factor[left_id] = c_factor
                                cons_state[0].lower[c_right] = e_rl
                                cons_state[0].upper[c_right] = e_ru
                                cons_state[0].factor[c_right] = c_factor
                        else:
                            var c_ll = cons_state[0].prospect[4 * left_id]
                            var c_lu = cons_state[0].prospect[4 * left_id + 1]
                            var c_rl = cons_state[0].prospect[4 * left_id + 2]
                            var c_ru = cons_state[0].prospect[4 * left_id + 3]
                            cons_state[0].lower[left_id] = c_ll
                            cons_state[0].upper[left_id] = c_lu
                            cons_state[0].factor[left_id] = c_factor
                            cons_state[0].lower[c_right] = c_rl
                            cons_state[0].upper[c_right] = c_ru
                            cons_state[0].factor[c_right] = c_factor
            # `RebuildLeavesSizes` (`:2352-2357`)
            for i in range(len(leaves)):
                leaves[i].size = p_sz[i]
            # `MarkTerminal(leftIds)`, `MarkTerminal(rightIds)` (`:2404-2412`)
            for i in range(len(to_split)):
                var left_id = to_split[i]
                var right_id = leaves_count + i
                leaves[left_id].is_terminal = _is_terminal_leaf(
                    leaves[left_id], params.min_leaf_size, max_depth
                )
                leaves[right_id].is_terminal = _is_terminal_leaf(
                    leaves[right_id], params.min_leaf_size, max_depth
                )
            comptime if count_drawn:
                var drawn: List[Int]
                if len(draws) > 0:
                    drawn = _leaf_drawn_rows[True](draws, row_index, n_rows, p_off, p_sz, len(leaves))
                else:
                    drawn = _leaf_drawn_rows[False](stats, row_index, n_rows, p_off, p_sz, len(leaves))
                for i in range(len(to_split)):  # driver-loop: over the new leaves (terminal flags)
                    if Float64(drawn[to_split[i]]) <= params.min_leaf_size:
                        leaves[to_split[i]].is_terminal = True
                    if Float64(drawn[leaves_count + i]) <= params.min_leaf_size:
                        leaves[leaves_count + i].is_terminal = True
            comptime if cons_extended:
                if cons_state[0].refresh:
                    # (lane w1074) the leaves the split bounded are scored
                    # again next round: those whose bound moved
                    # ('intermediate'), every one ('advanced'); a terminal
                    # leaf keeps its bound and is not scored
                    for k in range(len(cons_state[0].plan.target_leaf)):  # driver-loop: over the leaves next to the round's split (winners to forget)
                        var t_leaf = cons_state[0].plan.target_leaf[k]
                        if not leaves[t_leaf].is_terminal and cons_state[0].moved[k]:
                            leaves[t_leaf].reset_best()
        else:
            for i in range(len(leaves)):
                leaves[i].is_terminal = True

        # ---- ShouldTerminate (`:530-546`) and the leaf weights ----
        var terminate = len(leaves) >= max_leaves
        if not terminate:
            terminate = True
            for i in range(len(leaves)):
                if not leaves[i].is_terminal:
                    terminate = False
                    break
        if terminate:
            # the leaves' weight sums, the launches across the cores
            var leaf_weight_sums = _partition_stats_level(
                stats, n_rows, 1, GBDT_PARTITION_CHUNKS, p_off, p_sz,
                len(leaves),
            )
            for i in range(len(leaves)):
                leaf_weights_by_id.append(Float64(leaf_weight_sums[i]))
            break

    comptime if cons_full:
        if cons_spec[0].has_monotone():
            # lane gbdt-constraints-3: the leaves' value bounds in the
            # MODEL's bin order, for the leaf walk of every permutation (the
            # device's `stage_bin_bounds`): the builder run once more with
            # each leaf's id as its weight, so `leaf_weights[bin]` is the id
            var id_weights = List[Float64]()
            for i in range(len(leaves)):  # driver-loop: over the leaves (each leaf's id)
                id_weights.append(Float64(i))
            var id_tree = _build_flat_tree(leaves, id_weights)
            cons_state[0].bin_lower.clear()
            cons_state[0].bin_upper.clear()
            comptime if cons_extended:
                if cons_state[0].advanced:
                    # (audit w1074a) the search is over: every leaf's entries
                    # become the tree's ordered pairs, which the mid-points
                    # below read (the device's `TRefreshWorkspace.bin_bounds`)
                    cons_state[0].adv[0].final_pairs()
            for b in range(len(id_tree.leaf_weights)):  # driver-loop: over the model's bins (their bounds)
                var id_leaf = Int(id_tree.leaf_weights[b])
                comptime if cons_extended:
                    if cons_state[0].refresh:
                        # (lane w1074) 'intermediate' / 'advanced': the
                        # mid-points of the leaf's bounds and its own value
                        # (`leafwise_score_body.refresh_walker_bounds`)
                        var walk_lower = -GBDT_FLOAT32_MAX
                        var walk_upper = GBDT_FLOAT32_MAX
                        cons_state[0].walker_bounds(id_leaf, walk_lower, walk_upper)
                        cons_state[0].bin_lower.append(walk_lower)
                        cons_state[0].bin_upper.append(walk_upper)
                    else:
                        cons_state[0].bin_lower.append(cons_state[0].lower[id_leaf])
                        cons_state[0].bin_upper.append(cons_state[0].upper[id_leaf])
                else:
                    cons_state[0].bin_lower.append(cons_state[0].lower[id_leaf])
                    cons_state[0].bin_upper.append(cons_state[0].upper[id_leaf])
        if has_sets:
            # (lane w1070) the tree's sets in the order of its nodes
            var set_tree = _build_flat_tree(leaves, leaf_weights_by_id)
            _ns_tree_take_sets(set_tree, cons_spec[0], tree_sets)
            return set_tree^
    return _build_flat_tree(leaves, leaf_weights_by_id)


def _grow_selected_tree[count_drawn: Bool](
    ns_variant: Int,
    n_rows: Int,
    n_features: Int,
    layout: CompressedIndexLayout,
    blocks: List[PolicyBlock],
    cindex: List[UInt32],
    mut stats: List[Float32],
    fixed_scale: Float32,
    bf_feature: List[Int],
    bf_bin: List[Int],
    params: GbdtHostTreeParams,
    random_strength: Float32,
    tree_seed: UInt64,
    cons_spec: List[TSplitConstraints],
    mut cons_state: List[_NsConstraintState],
    draws: List[Float32],
) raises -> _NsTree:
    """One tree under the instantiation the fit resolved once
    (`ns_variant_for`), `fit_non_symmetric_tree_selected` on the host: one
    compare a tree for a plain fit, two for the others. `count_drawn` is the
    driver's own instantiation, so no other fit tests for the drawn-row
    variants. The two extended instantiations (audit w1074a) are tested
    after the ones the other fits reach: one more compare a tree for a
    constrained fit (the old fall-through of each half), none for the rest."""
    comptime if count_drawn:
        if ns_variant == NS_VARIANT_DRAWN:
            return _grow_non_symmetric_tree[NS_VARIANT_DRAWN](
                n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin, params,
                random_strength, tree_seed, cons_spec, cons_state, draws,
            )
        if ns_variant == NS_VARIANT_DRAWN_CONSTRAINED:
            return _grow_non_symmetric_tree[NS_VARIANT_DRAWN_CONSTRAINED](
                n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin, params,
                random_strength, tree_seed, cons_spec, cons_state, draws,
            )
        return _grow_non_symmetric_tree[NS_VARIANT_DRAWN_EXTENDED](
            n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin, params,
            random_strength, tree_seed, cons_spec, cons_state, draws,
        )
    else:
        if ns_variant == NS_VARIANT_PLAIN:
            return _grow_non_symmetric_tree[NS_VARIANT_PLAIN](
                n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin, params,
                random_strength, tree_seed, cons_spec, cons_state, draws,
            )
        if ns_variant == NS_VARIANT_HESSIAN_GUARD:
            return _grow_non_symmetric_tree[NS_VARIANT_HESSIAN_GUARD](
                n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin, params,
                random_strength, tree_seed, cons_spec, cons_state, draws,
            )
        if ns_variant == NS_VARIANT_CONSTRAINED:
            return _grow_non_symmetric_tree[NS_VARIANT_CONSTRAINED](
                n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin, params,
                random_strength, tree_seed, cons_spec, cons_state, draws,
            )
        return _grow_non_symmetric_tree[NS_VARIANT_EXTENDED](
            n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin, params,
            random_strength, tree_seed, cons_spec, cons_state, draws,
        )


def _tree_draws(kind: Int, seeds: List[UInt64], n_rows: Int, param: Float32) raises -> List[Float32]:
    """The draws `_bootstrap_pass` is about to multiply the tree's planes by, in row order (the device kernel's kept
    plane, `BOOTSTRAP_KEEP_DRAWS`; lane w707c): that pass over one plane of ones, on a copy of the seeds. Once a tree,
    of a fit whose min_data_in_leaf counts the drawn rows only."""
    var own_seeds = seeds.copy()
    var draws = List[Float32](length=n_rows, fill=Float32(1.0))
    _ = _bootstrap_pass(kind, own_seeds, draws, n_rows, param, 1)
    return draws^


# ===========================================================================
# THE MODEL BUILDER (`greedy_subsets_searcher/model_builder.mojo`)
# ===========================================================================


@fieldwise_init
struct _Arena(Movable):
    """`TFlatTreeBuilder`'s node arena (`model_builder.mojo:59-107`): a child
    is an index, -1 their `nullptr`."""

    var is_terminal: List[Bool]
    var feature: List[Int]
    var bin: List[Int]
    var leaf_id: List[Int]
    var left: List[Int]
    var right: List[Int]
    var root: Int

    def child(self, parent: Int, is_right: Bool) -> Int:
        if parent < 0:
            return self.root
        if is_right:
            return self.right[parent]
        return self.left[parent]

    def set_child(mut self, parent: Int, is_right: Bool, child: Int):
        if parent < 0:
            self.root = child
        elif is_right:
            self.right[parent] = child
        else:
            self.left[parent] = child

    def push(mut self, terminal: Bool, feature: Int, bin: Int, leaf: Int) -> Int:
        self.is_terminal.append(terminal)
        self.feature.append(feature)
        self.bin.append(bin)
        self.leaf_id.append(leaf)
        self.left.append(-1)
        self.right.append(-1)
        return len(self.is_terminal) - 1


def _visit(
    arena: _Arena,
    cursor: Int,
    mut out_feature: List[Int],
    mut out_bin: List[Int],
    mut out_left: List[Int],
    mut out_right: List[Int],
    mut out_leaf_order: List[Int],
) raises -> Int:
    """`TFlatTreeBuilder._visit` (`model_builder.mojo:251-296`): the node is
    pushed BEFORE either recursion, both subtree leaf counts written back
    after; a terminal node appends its leaf in visit order. (Lane w1089b) A
    stack of the open nodes in place of the recursion, the device builder's
    own statements: a tree's depth has no bound."""
    var open = List[Int]()
    var slot = List[Int]()
    var left_leaves = List[Int]()
    var at = cursor
    var leaves = 0
    var down = True
    while True:
        if down:
            if at < 0:
                raise Error("Tree is empty (cursor is nullptr)")
            if arena.is_terminal[at]:
                out_leaf_order.append(arena.leaf_id[at])
                leaves = 1
                down = False
                continue
            out_feature.append(arena.feature[at])
            out_bin.append(arena.bin[at])
            out_left.append(0)
            out_right.append(0)
            open.append(at)
            slot.append(len(out_feature) - 1)
            left_leaves.append(-1)
            at = arena.left[at]
            continue
        var top = len(open) - 1
        if top < 0:
            return leaves
        if left_leaves[top] < 0:
            left_leaves[top] = leaves
            at = arena.right[open[top]]
            down = True
            continue
        out_left[slot[top]] = left_leaves[top]
        out_right[slot[top]] = leaves
        leaves += left_leaves[top]
        _ = open.pop()
        _ = slot.pop()
        _ = left_leaves.pop()


def _build_flat_tree(
    leaves: List[_NsLeaf], weights_by_id: List[Float64]
) raises -> _NsTree:
    """`build_non_symmetric_tree` (`model_builder.mojo:299-347`) with the
    `Exception` duplicate policy: `add` per leaf in leaf-id order
    (`:153-231`), then the pre-order flatten. The weights follow the leaves
    into visit order."""
    if len(leaves) == 0:
        raise Error("Error: empty region")
    var arena = _Arena(
        List[Bool](), List[Int](), List[Int](), List[Int](), List[Int](),
        List[Int](), -1,
    )
    for leaf in range(len(leaves)):
        var parent = -1
        var is_right = False
        for i in range(leaves[leaf].depth()):
            var f = leaves[leaf].path_features[i]
            var b = leaves[leaf].path_bins[i]
            var cursor = arena.child(parent, is_right)
            if cursor < 0:
                cursor = arena.push(False, f, b, -1)
                arena.set_child(parent, is_right, cursor)
            elif arena.is_terminal[cursor] or arena.feature[cursor] != f or arena.bin[cursor] != b:
                raise Error("Error: path is not from current tree.")
            parent = cursor
            is_right = leaves[leaf].path_directions[i] == GBDT_SPLIT_ONE
        var end = arena.child(parent, is_right)
        if end >= 0:
            raise Error("Can't add terminal leaf twice")
        var node = arena.push(True, 0, 0, leaf)
        arena.set_child(parent, is_right, node)
    var nf = List[Int]()
    var nb = List[Int]()
    var nl = List[Int]()
    var nr = List[Int]()
    var order = List[Int]()
    _ = _visit(arena, arena.root, nf, nb, nl, nr, order)
    var weights = List[Float64]()
    for i in range(len(order)):
        weights.append(weights_by_id[order[i]])
    return _NsTree(nf^, nb^, nl^, nr^, weights^, List[UInt32]())


def _ns_tree_take_sets(mut tree: _NsTree, spec: TSplitConstraints, split_sets: List[UInt32]) raises:
    """(lane w1070) The category sets of a grown tree into the order of its
    nodes: `split_sets` holds them in the order of the splits (`SET_WORDS`
    words each), and each node on a set column holds its set's index there in
    `node_bin`; the node then holds its index in `tree.set_words`, 0, 1, ...
    along the pre-order, the numbering the model text reads
    (gbdt/models/model_text.mojo, a `take_set` record). Once per tree of a
    fit with set columns; model structure only."""
    for i in range(len(tree.node_feature)):  # small-loop(the nodes of one tree)
        if spec.set_at(tree.node_feature[i]) < 0:
            continue
        var first = tree.node_bin[i] * SET_WORDS
        if first < 0 or first + SET_WORDS > len(split_sets):
            raise Error(
                "non-symmetric node " + String(i) + " names category set "
                + String(tree.node_bin[i]) + " of " + String(len(split_sets) // SET_WORDS)
            )
        tree.node_bin[i] = len(tree.set_words) // SET_WORDS
        for w in range(SET_WORDS):  # small-loop(the eight words of one set)
            tree.set_words.append(split_sets[first + w])


def _ns_bins_range(
    lo: Int,
    hi: Int,
    cindex: HostU32Ptr,
    node_word: GbdtIntPtr,
    node_shift: HostU32Ptr,
    node_mask: HostU32Ptr,
    node_take_bin: GbdtIntPtr,
    node_bin: GbdtIntPtr,
    node_left: GbdtIntPtr,
    node_right: GbdtIntPtr,
    bins: GbdtIntPtr,
):
    """`_non_symmetric_bins` for the rows `[lo, hi)`: one walk a row, each
    node through the device kernel's own body
    (gbdt/models/non_symmetric_walk_body.mojo: `==` on a TakeBin node, `>`
    on a TakeGreater one; lane gbdt-cpu-rest-4-cat-ns, 2026-11-23). The
    signature and the task of every tree without a category-set node, as
    they were before lane w1070 (audit w1070a: that lane gave every task a
    set pointer no such tree reads); the walk is `_ns_bins_walk[False]`,
    inlined here, which reads no kind and no set word (`cindex` stands in
    for the set pointer it never loads)."""
    _ns_bins_walk[False](
        lo, hi, cindex, node_word, node_shift, node_mask, node_take_bin,
        node_bin, node_left, node_right, bins, cindex,
    )


def _ns_bins_range_sets(
    lo: Int,
    hi: Int,
    cindex: HostU32Ptr,
    node_word: GbdtIntPtr,
    node_shift: HostU32Ptr,
    node_mask: HostU32Ptr,
    node_take_bin: GbdtIntPtr,
    node_bin: GbdtIntPtr,
    node_left: GbdtIntPtr,
    node_right: GbdtIntPtr,
    bins: GbdtIntPtr,
    node_sets: HostU32Ptr,
):
    """(lane w1070) `_ns_bins_range` for a tree that holds category-set nodes
    (`node_take_bin` `NS_NODE_KIND_SET`, `node_bin` the set's index in
    `node_sets`): `_ns_bins_walk[True]`. Called only for such a tree."""
    _ns_bins_walk[True](
        lo, hi, cindex, node_word, node_shift, node_mask, node_take_bin,
        node_bin, node_left, node_right, bins, node_sets,
    )


@always_inline
def _ns_bins_walk[sets: Bool](
    lo: Int,
    hi: Int,
    cindex: HostU32Ptr,
    node_word: GbdtIntPtr,
    node_shift: HostU32Ptr,
    node_mask: HostU32Ptr,
    node_take_bin: GbdtIntPtr,
    node_bin: GbdtIntPtr,
    node_left: GbdtIntPtr,
    node_right: GbdtIntPtr,
    bins: GbdtIntPtr,
    node_sets: HostU32Ptr,
):
    """The one walk of `_ns_bins_range` and `_ns_bins_range_sets`, inlined
    into each: `sets` chooses at compile time whether a node's kind is read
    (`node_sets` is loaded only then)."""
    for r in range(lo, hi):
        var bin = 0
        var node = 0
        var stop = False
        while not stop:
            var feature_val = (cindex[unsafe_offset=node_word[unsafe_offset=node] + r] >> node_shift[unsafe_offset=node]) & node_mask[unsafe_offset=node]
            var split = False
            comptime if sets:
                if node_take_bin[unsafe_offset=node] == NS_NODE_KIND_SET:
                    split = ns_set_goes_right(
                        feature_val,
                        node_sets[unsafe_offset=ns_set_word_index(feature_val, node_bin[unsafe_offset=node])],
                    )
                else:
                    split = ns_node_goes_right(
                        feature_val, UInt32(node_bin[unsafe_offset=node]), node_take_bin[unsafe_offset=node] != 0
                    )
            else:
                split = ns_node_goes_right(
                    feature_val, UInt32(node_bin[unsafe_offset=node]), node_take_bin[unsafe_offset=node] != 0
                )
            stop = ns_walk_step(split, node_left[unsafe_offset=node], node_right[unsafe_offset=node], bin, node)
        bins[unsafe_offset=r] = bin


def _non_symmetric_bins(
    tree: _NsTree,
    layout: CompressedIndexLayout,
    cindex: List[UInt32],
    n_rows: Int,
) raises -> List[Int]:
    """`compute_non_symmetric_decision_tree_bins_kernel` over the training
    index (`add_non_symmetric_tree_doc_parallel.mojo:63-188`,
    `add_bin_values.mojo:277-320`; the walk `core/gbdt_host_predict.mojo:
    323-347` restates): shift then mask, `>` against the node's bin (`==`
    on a one-hot column's TakeBin node, the device's `node_one_hot` plane
    off the layout's `one_hot_feature`), a right turn adds the left
    subtree's leaf count. No nodes: every row in bin 0.

    One device thread a row: the rows run in `_gbdt_units` contiguous
    ranges; each node's word offset, shift, mask and split type are read
    off the layout once per tree (they were lookups per row and node)."""
    var n_nodes = len(tree.node_feature)
    var bins = List[Int](length=n_rows, fill=0)
    if n_nodes == 0:
        return bins^
    var node_word = List[Int](length=n_nodes, fill=0)
    var node_shift = List[UInt32](length=n_nodes, fill=UInt32(0))
    var node_mask = List[UInt32](length=n_nodes, fill=UInt32(0))
    var node_take_bin = List[Int](length=n_nodes, fill=0)
    for i in range(n_nodes):  # driver-loop: over the tree's nodes
        ref cf = layout.features[tree.node_feature[i]]
        node_word[i] = Int(cf.offset) * n_rows
        node_shift[i] = cf.shift
        node_mask[i] = cf.mask
        node_take_bin[i] = 1 if cf.one_hot_feature else 0
    var units = _gbdt_units(n_rows, 8 * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var cindex_p = rebind[HostU32Ptr](cindex.unsafe_ptr())
    var word_p = rebind[GbdtIntPtr](node_word.unsafe_ptr())
    var shift_p = rebind[HostU32Ptr](node_shift.unsafe_ptr())
    var mask_p = rebind[HostU32Ptr](node_mask.unsafe_ptr())
    var take_p = rebind[GbdtIntPtr](node_take_bin.unsafe_ptr())
    var bin_p = rebind[GbdtIntPtr](tree.node_bin.unsafe_ptr())
    var left_p = rebind[GbdtIntPtr](tree.node_left.unsafe_ptr())
    var right_p = rebind[GbdtIntPtr](tree.node_right.unsafe_ptr())
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())
    # (lane w1070) a tree with category-set nodes walks with its set words
    # (every one-hot column of such a fit is a set column); one length test a
    # tree for every other, whose task is the one it was
    if len(tree.set_words) > 0:
        var sets_p = rebind[HostU32Ptr](tree.set_words.unsafe_ptr())
        for i in range(n_nodes):  # driver-loop: over the tree's nodes (a set node's kind)
            if node_take_bin[i] != 0:
                node_take_bin[i] = NS_NODE_KIND_SET

        def set_rows(unit: Int) {imm chunk, imm n_rows, imm cindex_p, imm word_p, imm shift_p, imm mask_p, imm take_p, imm bin_p, imm left_p, imm right_p, imm bins_p, imm sets_p}:
            _ns_bins_range_sets(
                unit * chunk, min(n_rows, (unit + 1) * chunk), cindex_p, word_p,
                shift_p, mask_p, take_p, bin_p, left_p, right_p, bins_p, sets_p,
            )

        host_parallelize(set_rows, units)
    else:

        def rows(unit: Int) {imm chunk, imm n_rows, imm cindex_p, imm word_p, imm shift_p, imm mask_p, imm take_p, imm bin_p, imm left_p, imm right_p, imm bins_p}:
            _ns_bins_range(
                unit * chunk, min(n_rows, (unit + 1) * chunk), cindex_p, word_p,
                shift_p, mask_p, take_p, bin_p, left_p, right_p, bins_p,
            )

        host_parallelize(rows, units)
    _ = len(tree.set_words)
    _ = len(cindex)
    _ = len(node_word)
    _ = len(node_shift)
    _ = len(node_mask)
    _ = len(node_take_bin)
    _ = len(tree.node_bin)
    _ = len(tree.node_left)
    _ = len(tree.node_right)
    _ = len(bins)
    return bins^


def _ns_count_range(
    lo: Int, hi: Int, bins: GbdtIntPtr, n_bins: Int, counts: GbdtIntPtr,
    base: Int,
) -> Int:
    """Counts the rows `[lo, hi)` per leaf into `counts[base + leaf]`;
    returns the first row whose leaf is outside `[0, n_bins)`, or -1."""
    var bad = -1
    for r in range(lo, hi):
        var b = bins[unsafe_offset=r]
        if b < 0 or b >= n_bins:
            if bad < 0:
                bad = r
        else:
            counts[unsafe_offset=base + b] = counts[unsafe_offset=base + b] + 1
    return bad


def _ns_partition(
    bins: List[Int],
    n_rows: Int,
    n_bins: Int,
    mut sizes: List[Int],
    mut offsets: List[Int],
    mut row_index: List[Int],
) raises:
    """`partition_from_bins`: the STABLE counting sort of the rows by their
    leaf, rows ascending within a leaf (integers only), and its refusal of
    a row outside the tree's leaves (the FIRST such row in row order: the
    tasks' ranges ascend, so the first task that saw one names it).

    The unit is a row range: task `c` counts its rows per leaf; the leaf
    offsets and each (leaf, task) start are one running sum (serial by
    nature: a prefix sum over `leaves x tasks` counts); then task `c`
    places its rows from its own starts. A task holds one count per leaf,
    so the task count is also bounded by `rows / leaves`."""
    var units = _gbdt_units(n_rows, 4 * n_rows)
    units = max(1, min(units, n_rows // max(n_bins, 1)))
    var chunk = host_predict_chunk(n_rows, units)
    var starts = List[Int](length=units * n_bins, fill=0)
    var bad = List[Int](length=units, fill=-1)
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())
    var starts_p = rebind[GbdtIntPtr](starts.unsafe_ptr())
    var bad_p = rebind[GbdtIntPtr](bad.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())

    def count(unit: Int) {imm chunk, imm n_rows, imm n_bins, imm bins_p, imm starts_p, imm bad_p}:
        bad_p[unsafe_offset=unit] = _ns_count_range(
            min(n_rows, unit * chunk), min(n_rows, (unit + 1) * chunk), bins_p,
            n_bins, starts_p, unit * n_bins,
        )

    host_parallelize(count, units)
    for u in range(units):  # driver-loop: over the tasks, the first refusal in row order
        if bad[u] >= 0:
            raise Error(
                "partition_from_bins: row " + String(bad[u]) + " fell in leaf "
                + String(bins[bad[u]]) + " of " + String(n_bins)
            )
    var running = 0
    for leaf in range(n_bins):  # driver-loop: over (leaf, task), the running sum
        offsets[leaf] = running
        for u in range(units):
            var c = starts[u * n_bins + leaf]
            starts[u * n_bins + leaf] = running
            running += c
        sizes[leaf] = running - offsets[leaf]

    def place(unit: Int) {imm chunk, imm n_rows, imm n_bins, imm bins_p, imm starts_p, imm row_p}:
        var base = unit * n_bins
        for r in range(min(n_rows, unit * chunk), min(n_rows, (unit + 1) * chunk)):
            var at = starts_p[unsafe_offset=base + bins_p[unsafe_offset=r]]
            row_p[unsafe_offset=at] = r
            starts_p[unsafe_offset=base + bins_p[unsafe_offset=r]] = at + 1

    host_parallelize(place, units)
    _ = len(bins)
    _ = len(starts)
    _ = len(bad)
    _ = len(row_index)


# ===========================================================================
# THE FIT
# ===========================================================================


def gbdt_host_fit_non_symmetric(
    x_colmajor: List[Float32],
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    params: GbdtHostTreeParams,
    eval: GbdtHostEval,
    start: Float64 = 0.0,
    weights: List[Float32] = List[Float32](),
    group_sizes: List[Int] = List[Int](),
    eval_group_sizes: List[Int] = List[Int](),
    eval_at: Int = DEFAULT_NDCG_CUTOFF,
    split_constraints: List[TSplitConstraints] = List[TSplitConstraints](),
    # lane w707: empty, or the kept model of a warm fit (its grid, its scores)
    warm: List[GbdtHostWarm] = List[GbdtHostWarm](),
) raises -> GbdtHostNsModel:
    """`train` then `fit_with_test`'s non-symmetric arm on the covered
    configuration (see the module docstring), numeric columns: the grid,
    the layout (no one-hot column), the ONE compressed index and the
    held-out index, then `_ns_fit_core` over one permutation.

    `params.loss.objective` is Logloss or RMSE. RMSE's search planes are the
    unit weight and `t - p` under every score function (its Der2 is 1.0, so
    the Newton planes are the same numbers), its leaves come from the
    estimator as every non-symmetric fit's do
    (`doc_parallel_boosting.mojo:1507-1511`), and `start` is the resolved
    `boost_from_average` constant the cursor is filled with; the caller
    writes it as the model's bias.

    `weights` (empty: unit) are the row weights, read by the search passes,
    both leaf estimators and the learn loss. `eval` is the HELD-OUT arm
    (lane gbdt-gaps, 2026-11-23; the symmetric fit's, gbdt/host/
    gbdt_oracle_eval.mojo): the held-out rows binned on the learn grid, the
    test cursor at `start`, each tree added through its bins off the model
    (`add_non_symmetric_tree_to_cursor`, every tree, the stored values),
    the held-out loss at unit weight through the learn loss's kernel, the
    detector's break before the learn point, and `ShrinkToBestIteration`.

    Lane gbdt-cpu-rest-4-cat-ns (2026-11-23) split the boosting loop into
    `_ns_fit_core`, which the categorical entry
    (`gbdt_ctr_host_fit_non_symmetric`) calls too; at one permutation and no
    one-hot column its statements are this function's, so the numeric
    bytes do not move."""
    gbdt_host_train_shape(n_rows, n_features, len(x_colmajor), len(y))
    var base = params.base
    var grid: GbdtHostGrid
    if len(warm) == 1:
        grid = warm[0].grid()
    else:
        grid = gbdt_host_grid(
            x_colmajor, n_rows, n_features, base.border_count,
            base.border_build_max_samples, base.random_seed, base.nan_mode,
            base.border_type,
        )
    var one_hot = List[Bool](length=n_features, fill=False)
    var layout = build_layout(grid.fold_counts, one_hot)
    var cindexes = List[List[UInt32]]()
    cindexes.append(_binarize_columns(x_colmajor, n_rows, n_features, grid, layout))
    var test_cindex = List[UInt32]()
    if eval.n_rows > 0:
        test_cindex = _binarize_columns(eval.x_colmajor, eval.n_rows, n_features, grid, layout)
    # (numeric columns are the input features one for one, so the fit's
    # split constraints, given over input features, apply as they are)
    return _ns_fit_core(
        cindexes, 0, y, n_rows, n_features, grid, layout, one_hot, params,
        eval, test_cindex, start, weights, group_sizes, eval_group_sizes, eval_at,
        split_constraints, warm,
    )


def _ns_fit_core(
    cindexes: List[List[UInt32]],
    est_p: Int,
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    grid: GbdtHostGrid,
    layout: CompressedIndexLayout,
    one_hot: List[Bool],
    params: GbdtHostTreeParams,
    eval: GbdtHostEval,
    test_cindex: List[UInt32],
    start: Float64,
    weights: List[Float32],
    group_sizes: List[Int] = List[Int](),
    eval_group_sizes: List[Int] = List[Int](),
    eval_at: Int = DEFAULT_NDCG_CUTOFF,
    split_constraints: List[TSplitConstraints] = List[TSplitConstraints](),
    warm: List[GbdtHostWarm] = List[GbdtHostWarm](),
    # (lane w1089h) the state of a fit that gives model_size_reg and holds
    # category statistics; None for every other
    var size_state: Optional[TModelSizeReg] = None,
) raises -> GbdtHostNsModel:
    """`_ns_fit_loop` in the form the fit asks, one test a fit (lane w707c):
    `min_data_in_leaf` above 1 under a Bernoulli or Poisson bootstrap counts
    the rows the tree's draw kept, as CatBoost's filtered partition does
    (gbdt/methods/doc_parallel_boosting.mojo `draws_counted`, the same
    rule)."""
    if len(split_constraints) == 1 and split_constraints[0].sized:
        # (lane w1089h) model_size_reg, admitted with nothing else of the spec
        # (`TSplitConstraints.check_sized_fit`): with it gone the fit takes
        # the search that weighs its rounds or, without a category statistic,
        # the plain one, and its own leaves, as `train` hands them over
        var unconstrained = List[TSplitConstraints]()
        var counted = params.min_leaf_size > 1.0 and (
            params.loss.bootstrap_kind == GBDT_BOOT_BERNOULLI or params.loss.bootstrap_kind == GBDT_BOOT_POISSON
        )
        if size_state:
            if counted:
                return _ns_fit_loop[True, True](
                    cindexes, est_p, y, n_rows, n_features, grid, layout, one_hot, params, eval, test_cindex, start,
                    weights, group_sizes, eval_group_sizes, eval_at, unconstrained, warm, size_state^,
                )
            return _ns_fit_loop[False, True](
                cindexes, est_p, y, n_rows, n_features, grid, layout, one_hot, params, eval, test_cindex, start,
                weights, group_sizes, eval_group_sizes, eval_at, unconstrained, warm, size_state^,
            )
        if counted:
            return _ns_fit_loop[True](
                cindexes, est_p, y, n_rows, n_features, grid, layout, one_hot, params, eval, test_cindex, start,
                weights, group_sizes, eval_group_sizes, eval_at, unconstrained, warm,
            )
        return _ns_fit_loop[False](
            cindexes, est_p, y, n_rows, n_features, grid, layout, one_hot, params, eval, test_cindex, start, weights,
            group_sizes, eval_group_sizes, eval_at, unconstrained, warm,
        )
    if params.min_leaf_size > 1.0 and (
        params.loss.bootstrap_kind == GBDT_BOOT_BERNOULLI or params.loss.bootstrap_kind == GBDT_BOOT_POISSON
    ):
        return _ns_fit_loop[True](
            cindexes, est_p, y, n_rows, n_features, grid, layout, one_hot, params, eval, test_cindex, start, weights,
            group_sizes, eval_group_sizes, eval_at, split_constraints, warm,
        )
    return _ns_fit_loop[False](
        cindexes, est_p, y, n_rows, n_features, grid, layout, one_hot, params, eval, test_cindex, start, weights,
        group_sizes, eval_group_sizes, eval_at, split_constraints, warm,
    )


def _ns_test_loss(
    loss: GbdtHostLoss, is_logloss: Bool, border: Float32, eval: GbdtHostEval, scores: List[Float32], n_eval: Int,
) -> Float64:
    """`_test_loss` of a pointwise loss: the held-out rows' loss at `scores`, over their summed weights (or their
    count). The boosting loop's after each tree, and the starting point's before it (lane w1068)."""
    var total: Float32
    if is_logloss:
        total = _logloss_value(eval.y, scores, n_eval, border, eval.weights)
    else:
        total = _loss_value(loss, eval.y, scores, n_eval, eval.weights)
    return -Float64(total) / eval.loss_weight


def _ns_fit_loop[
    count_drawn: Bool,
    # (lane w1089h) CatBoost's model_size_reg: each tree grown in the
    # NS_VARIANT_SIZED instantiation, its splits marked for the trees after it
    # (the device's `fit_with_test[.., .., True]`)
    size_reg: Bool = False,
](
    cindexes: List[List[UInt32]],
    est_p: Int,
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    grid: GbdtHostGrid,
    layout: CompressedIndexLayout,
    one_hot: List[Bool],
    params: GbdtHostTreeParams,
    eval: GbdtHostEval,
    test_cindex: List[UInt32],
    start: Float64,
    weights: List[Float32],
    group_sizes: List[Int],
    eval_group_sizes: List[Int],
    eval_at: Int,
    split_constraints: List[TSplitConstraints],
    warm: List[GbdtHostWarm],
    var size_state: Optional[TModelSizeReg] = None,
) raises -> GbdtHostNsModel:
    """`fit_with_test`'s non-symmetric boosting loop over ONE compressed
    index PER PERMUTATION (`cindexes[p]`, all binned on `grid` and `layout`;
    `n_features` is the layout's column count, `one_hot` its one-hot flags),
    `est_p` the estimation permutation whose leaves the model exports, and
    `test_cindex` the held-out index (read when `eval.n_rows` is above 0).

    THE PERMUTATIONS, the device's non-symmetric statements
    (`doc_parallel_boosting.mojo`, the learn permutation at `:4603`, the
    per-permutation estimation at `:5070-5240`): one cursor per
    permutation, all at `start`; each tree's structure is searched on the
    LEARN permutation (`TRandom(iteration + seed)`, `Advance(10)`,
    `% (learnPermutationCount - 1)`, their modulus kept) over that
    permutation's cursor and index; then EVERY permutation, in order, takes
    its bins off the model on its own index (`compute_non_symmetric_bins_
    for_model`), the stable grouping (`partition_from_bins`), its leaves on
    its own cursor and the `round(leaf * rate)` add. The exported values and
    the held-out cursor's are the estimation permutation's; the in-loop
    learn loss is the learn cursor's, the final one the estimation
    cursor's. One permutation is `learn_p == est_p == 0` on every tree: the
    loop this was before the permutations reached it, statement for
    statement.

    The per-tree feature sample (`feature_fraction` below 1) projects the
    learn permutation's index; the estimation reads the whole ones.

    `count_drawn`: `_ns_fit_core`'s."""
    if params.base.max_depth < 0:
        raise Error("max_depth must not be negative")
    if params.policy != GBDT_HOST_GROW_DEPTHWISE and not grows_leaf_by_leaf(params.policy):
        raise Error("gbdt_host_fit_non_symmetric is Depthwise, Lossguide or Region")
    if params.max_leaves < 2:
        raise Error("max_leaves must be at least 2, got " + String(params.max_leaves))
    var perm_count = len(cindexes)
    if perm_count < 1:
        raise Error("gbdt host: no compressed index")
    if est_p < 0 or est_p >= perm_count:
        raise Error(
            "est_permutation " + String(est_p) + " is outside the "
            + String(perm_count) + " permutations given"
        )
    if len(one_hot) != n_features:
        raise Error("one_hot flags must be one per column")
    var newton = (
        params.score_function == GBDT_HOST_SCORE_NEWTON_L2
        or params.score_function == GBDT_HOST_SCORE_NEWTON_COSINE
    )
    # lane gbdt-cpu-rest-4-ns (2026-11-23): L2 too, the device's four
    # leafwise calcers under both policies (`structure_searcher_options.
    # check`'s words for the rest)
    if not newton and params.score_function != GBDT_HOST_SCORE_COSINE_NS and params.score_function != SCORE_FUNCTION_L2:
        raise Error(
            "score_function=" + String(params.score_function)
            + " is not a score of the greedy searcher (Cosine, NewtonCosine, L2"
            " and NewtonL2 are); the pointwise searcher computes SolarL2,"
            " LOOL2 and SatL2"
        )
    var is_logloss = params.loss.objective == GBDT_OBJ_LOGLOSS
    # lane gbdt-cpu-rest (2026-11-23): every pointwise loss of
    # gbdt_oracle_losses.mojo rides the RMSE arm's generic passes
    # (`_loss_search_pass`, `_estimate_leaves_for_loss` with Exact,
    # `_loss_value`), as the device's `TPointwiseTargetsImpl` on
    # `TNonSymmetricTree` (`pointwise_non_symmetric.cpp:5-29`); the grouped
    # CatBoost losses use their dedicated symmetric estimators
    var objective = params.loss.objective
    if objective == OBJECTIVE_QUERY_SOFTMAX:
        raise Error("QuerySoftMax requires grow_policy='SymmetricTree'")
    if objective < 0 or objective == GBDT_OBJ_QUERY_RMSE or objective == GBDT_OBJ_PAIR_LOGIT or objective == GBDT_OBJ_YETI_RANK:
        raise Error("the non-symmetric host fit restates Logloss and the pointwise losses only")
    var base = params.base
    # (lane w1089b) categorical columns are drawn too, a feature's columns
    # together (`GbdtHostGrid.source`); a dropped column has no fold in the
    # tree's layout, so no scan reads it. The refusals stood here
    var ff_on = params.feature_fraction < 1.0

    var blocks = blocks_for(layout, n_rows)
    var hist_cells = layout.hist_cells
    var bf_feature = List[Int](length=hist_cells, fill=0)
    var bf_bin = List[Int](length=hist_cells, fill=0)
    for f in range(n_features):
        ref lf = layout.features[f]
        for b in range(Int(lf.folds)):
            bf_feature[Int(lf.first_fold_index) + b] = f
            bf_bin[Int(lf.first_fold_index) + b] = b

    var lr = base.learning_rate
    var border = base.logloss_border
    # one cursor per permutation, all at the starting value
    # (`doc_parallel_boosting.mojo`, `cursors` filled with `start_value`)
    var cursors = List[List[Float32]]()
    for _ in range(perm_count):  # driver-loop: over the permutations (one cursor each)
        cursors.append(List[Float32](length=n_rows, fill=Float32(start)))
    # (audit w1056a) a HistGradientBoosting fit under constraints: the rows
    # are a plane more, which the tree's search writes
    var rows_rule = len(split_constraints) == 1 and split_constraints[0].rows_rule
    var stats = List[Float32](length=(3 if rows_rule else 2) * n_rows, fill=Float32(0.0))
    var mse_blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var fv_part = List[Float32](length=mse_blocks, fill=Float32(0.0))
    var mag_part = List[Float32](length=2 * mse_blocks, fill=Float32(0.0))

    var bootstrap_on = params.loss.bootstrap_kind >= 0
    var seeds = List[UInt64]()
    if bootstrap_on:
        seeds = gbdt_bootstrap_seeds(base.random_seed)
    # `noise_rand = TRandom(random_seed)` (`doc_parallel_boosting.mojo:
    # 1339`), one draw per tree; the feature stream (`:1418-1421`)
    var noise_rand = TRandom(base.random_seed)
    var feature_random = TRandom(base.random_seed ^ UInt64(0x4645415455524553))
    # the Newton walker the four covered Logloss lanes were measured on
    var plain_newton = (
        is_logloss and params.loss.method == GBDT_LEAF_NEWTON
        and not bootstrap_on
    )
    # row weights reach every arm (lane gbdt-gaps, 2026-11-23): the search
    # passes and both estimators read them, as the device's one `weights`
    # column does
    if len(weights) > 0 and len(weights) != n_rows:
        raise Error("weights size mismatch")

    # the held-out arm (`fit_with_test`'s test cursor, `CreateCursors`' seed)
    var rank = Optional[HostRankingFit]()
    var rank_test = Optional[GroupedTestLoss]()
    if is_lightgbm_ranking(objective):
        if perm_count != 1:
            raise Error("grouped ranking requires one query-preserving permutation")
        rank = Optional(HostRankingFit(group_sizes, y))
        if eval.n_rows > 0:
            rank_test = Optional(GroupedTestLoss(objective, eval_group_sizes, eval.y, eval_at, eval.pfound))
    var has_test = eval.n_rows > 0
    var n_eval = eval.n_rows if has_test else 1
    var test_cursor = List[Float32](length=n_eval, fill=Float32(start))
    var detector = gbdt_eval_detector(eval)
    var test_losses = List[Float64]()
    var stopped_early = False
    if len(warm) == 1:
        # lane w707, `fit_with_test`'s warm start: the scores and the random
        # streams where the kept stages left them
        if perm_count != 1 or params.random_strength != Float32(0.0):
            raise Error(
                "a warm start continues a fit of numeric columns at one"
                " permutation without random_strength"
            )
        cursors[0] = warm[0].start.copy()
        if has_test:
            test_cursor = warm[0].test_start.copy()
        if bootstrap_on:
            if params.loss.bootstrap_kind != GBDT_BOOT_BERNOULLI:
                raise Error("a warm start continues the Bernoulli bootstrap only")
            gbdt_host_skip_bootstrap(seeds, n_rows, warm[0].stages)
        gbdt_host_skip_trees(
            noise_rand, feature_random, grid.fold_counts,
            params.feature_fraction, warm[0].stages,
        )
        detector.replay_kept(warm[0].test_losses)
    # lane w1068: the starting point's score of a HistGradientBoosting fit
    # (`fit_with_test`'s statements; `kept_from` its tree count)
    var kept_from = 1
    if detector.scores_start() and len(warm) == 0:
        kept_from = 0
        var start_loss = _ns_test_loss(params.loss, is_logloss, border, eval, test_cursor, n_eval)
        test_losses.append(start_loss)
        detector.add_start(start_loss)

    var losses = List[Float64]()
    var tree_node_offsets = List[Int]()
    tree_node_offsets.append(0)
    var node_feature = List[Int]()
    var node_bin = List[Int]()
    var node_left = List[Int]()
    var node_right = List[Int]()
    var tree_leaf_offsets = List[Int]()
    tree_leaf_offsets.append(0)
    var model_leaves = List[Float32]()
    var model_weights = List[Float64]()
    # (lane w1070) the trees' category sets, kept only by a fit with set
    # columns (`GbdtHostNsModel.tree_set_offsets`)
    var keeps_sets = len(split_constraints) == 1 and split_constraints[0].has_sets()
    var tree_set_offsets = List[Int]()
    var model_sets = List[UInt32]()
    if keeps_sets:
        tree_set_offsets.append(0)

    # `fit_loop_` (lane ab-loop-mode): the host clock read once before the
    # first round and once after the last (nothing inside the loop); the
    # rounds executed are the trees the loop added.
    var fit_loop_t0 = fit_loop_start()
    # lane gbdt-constraints-2: resolved once per fit, which instantiation of
    # `_grow_non_symmetric_tree` grows the trees, and the constrained one's
    # per-leaf records (built by its first tree, reset by each later one)
    var ns_variant = ns_variant_for(
        Float64(params.min_child_hessian), len(split_constraints) > 0,
        count_drawn,
        # (lane w1074, audit w1074a) the extended instantiation; once per fit
        len(split_constraints) > 0 and split_constraints[0].extended(),
    )
    var draws = List[Float32]()  # each tree's, of a `count_drawn` fit only
    var cons_state = List[_NsConstraintState]()
    # lane gbdt-constraints-3: the constrained leaf walk's scalars and the
    # fits it is refused for, the device fit's rules
    # (`gbdt/options/split_constraints_admission.mojo`) in this column's
    # option values; resolved once per fit
    var leaf_constrained = len(split_constraints) > 0
    var leaf_cons_alpha = Float32(0.0)
    var leaf_cons_delta = Float32(0.0)
    var leaf_cons_signed = False
    if leaf_constrained:
        if len(split_constraints) != 1:
            raise Error("split_constraints holds the fit's one TSplitConstraints")
        # (lane w1070) the category-set columns against this fit's layout
        split_constraints[0].check_sets(one_hot)
        # the admission's ONE body (`TSplitConstraints.check_fit`), on this
        # column's facts. This driver is the non-symmetric one with one
        # output; both iteration counts of this column are the request's
        # leaf_estimation_iterations and both must be 1 for reg_alpha.
        if rows_rule:
            # `check_split_constraints_fit`'s facts for these fits
            split_constraints[0].check_rows_fit(
                n_features,
                params.policy == GBDT_HOST_GROW_LOSSGUIDE,
                params.score_function == GBDT_HOST_SCORE_NEWTON_L2
                and params.loss.method == GBDT_LEAF_NEWTON
                and (
                    objective == GBDT_OBJ_RMSE
                    or objective == GBDT_OBJ_LOGLOSS
                    or objective == GBDT_OBJ_POISSON
                    or objective == GBDT_OBJ_GAMMA
                ),
                params.score_function == SCORE_FUNCTION_L2
                and leaf_is_solved(params.loss.method)
                and (objective == GBDT_OBJ_MAE or objective == GBDT_OBJ_QUANTILE),
            )
            if bootstrap_on:
                raise Error("the bounded search of HistGradientBoosting runs without a bootstrap")
            # a loss of solved leaves takes its percentiles whatever the
            # bounds, as scikit-learn's `_update_leaves_values`
            leaf_constrained = not leaf_is_solved(params.loss.method)
        else:
            split_constraints[0].check_fit(
                n_features,
                True,
                objective == GBDT_OBJ_RMSE
                or objective == GBDT_OBJ_LOGLOSS
                or objective == GBDT_OBJ_CROSSENTROPY,
                params.loss.method == GBDT_LEAF_NEWTON,
                params.loss.method == GBDT_LEAF_GRADIENT,
                newton,
                base.leaf_estimation_iterations == 1
                and params.loss.iterations == 1,
            )
        leaf_cons_signed = split_constraints[0].has_monotone()
        leaf_cons_alpha = split_constraints[0].reg_alpha
        leaf_cons_delta = split_constraints[0].max_delta_step
        if split_constraints[0].draw_only():
            # (lane w1074) rsm below 1 alone: the search draws features per
            # leaf and nothing bounds a leaf's value, so the leaves are this
            # loss's own estimate (the device fit's statement)
            leaf_constrained = False
    comptime if size_reg:
        if not size_state:
            raise Error(
                "_ns_fit_loop: the instantiation of model_size_reg needs the"
                " fit's state (an internal bookkeeping fault; please report it)"
            )
        size_state.value().raise_leafwise(grid.fold_counts)
    for iteration in range(base.n_estimators):
        # ---- which permutation the STRUCTURE is searched on
        # (`doc_parallel_boosting.mojo:4585-4607`), their modulus kept ----
        var learn_perm_count = perm_count - 1 if est_p != 0 else 1
        var learn_p = est_p
        if learn_perm_count > 1:
            var rnd = TRandom(UInt64(iteration) + base.random_seed)
            rnd.advance(10)
            learn_p = Int(rnd.next_uniform_l() % UInt64(learn_perm_count - 1))

        # ---- the gradients, the learn loss and the magnitudes, on the
        # learn permutation's cursor ----
        if rank:
            rank.value().search(objective, y, cursors[learn_p], weights, ranking_seed(base.random_seed),
                                iteration, newton, stats, fv_part, mag_part)
        elif not is_logloss:
            # `secondDerAsWeights` (`doc_parallel_boosting.mojo`'s
            # `launch_approximate[False, True]`): the Newton scores search
            # on the weighted second derivative for every pointwise loss
            # (lane gbdt-cpu-rest-4-ns, 2026-11-23: this pass ran the
            # first-order planes under NewtonL2 / NewtonCosine; RMSE's
            # der2 is 1, so its planes do not move)
            _loss_search_pass(params.loss, y, cursors[learn_p], n_rows, stats, fv_part, mag_part, weights, second_order=newton)
        elif newton:
            logloss_search_pass_newton(y, cursors[learn_p], n_rows, border, stats, fv_part, mag_part, weights)
        else:
            _logloss_search_pass(y, cursors[learn_p], n_rows, border, stats, fv_part, mag_part, weights)
        var fv = _deterministic_sum_lanes(fv_part, 1, mse_blocks)[0]
        var mags = _deterministic_sum_lanes(mag_part, 2, mse_blocks)
        # `calc_score_model_length_mult` (`random_score_helper.mojo:
        # 219-243`) and the per-tree seed, drawn every tree
        var noise_mult = Float64(0.0)
        if params.random_strength != Float32(0.0):
            # the device's one body (gbdt/methods/random_score_bodies.mojo;
            # this was a host libm restatement, lane gbdt-cpu-rest-2)
            noise_mult = score_model_length_mult(
                Float64(n_rows), iteration, base.learning_rate
            )
        var tree_seed = noise_rand.next_uniform_l()
        comptime if count_drawn:
            draws = _tree_draws(params.loss.bootstrap_kind, seeds, n_rows, params.loss.bootstrap_param)
        if bootstrap_on:
            var bm = _bootstrap_pass(
                params.loss.bootstrap_kind, seeds, stats, n_rows,
                params.loss.bootstrap_param,
            )
            mags[0] = bm[0]
            mags[1] = bm[1]
        # the host scale (`greedy_search_helper_depthwise.mojo:1079-1089`)
        var mag = Float64(mags[0])
        if mag < 0.0:
            mag = -mag
        var gmag = Float64(mags[1])
        if gmag < 0.0:
            gmag = -gmag
        if gmag > mag:
            mag = gmag
        var fixed_scale = Float32(choose_scale(mag, n_rows))
        # lane/sym-quality: `fit_non_symmetric_tree` snaps the gradient plane
        # right after its scale, before the score std dev and the root
        # histogram (`greedy_search_helper_depthwise.mojo`)
        _snap_gradients(stats, n_rows, 2, fixed_scale)
        var tree_strength = Float32(noise_mult * Float64(params.random_strength))

        # ---- the tree, on the learn permutation's index: through the
        # per-tree feature sample (`doc_parallel_boosting.mojo:1462-1480`,
        # `gbdt/gpu_data/feature_sampling.mojo:31-54`) and the projected
        # index when the fraction is below 1, on the fit's own layout and
        # index otherwise (lane gbdt-cpu-rest-4-cat-ns: the layout, blocks,
        # tables and the whole index were copied every tree for this) ----
        var tree: _NsTree
        if ff_on:
            var tree_folds = _sample_tree_folds(
                grid.fold_counts, params.feature_fraction, feature_random, grid.source
            )
            var t_layout = build_layout(tree_folds, one_hot)
            var t_blocks = blocks_for(t_layout, n_rows)
            var t_cindex = _ns_project_index(
                cindexes[learn_p], layout, t_layout, tree_folds, n_rows,
                n_features,
            )
            var t_bf_feature = List[Int](length=t_layout.hist_cells, fill=0)
            var t_bf_bin = List[Int](length=t_layout.hist_cells, fill=0)
            for f in range(n_features):  # driver-loop: over the features and their borders (the layout)
                ref lf = t_layout.features[f]
                for b in range(Int(lf.folds)):
                    t_bf_feature[Int(lf.first_fold_index) + b] = f
                    t_bf_bin[Int(lf.first_fold_index) + b] = b
            tree = _grow_selected_tree[count_drawn](
                ns_variant, n_rows, n_features, t_layout, t_blocks, t_cindex,
                stats, fixed_scale, t_bf_feature, t_bf_bin, params,
                tree_strength, tree_seed, split_constraints, cons_state, draws,
            )
        else:
            comptime if size_reg:
                # (lane w1089h) model_size_reg (feature_fraction is 1: the
                # fit's admission)
                tree = _grow_non_symmetric_tree[
                    NS_VARIANT_SIZED_DRAWN if count_drawn else NS_VARIANT_SIZED
                ](
                    n_rows, n_features, layout, blocks,
                    cindexes[learn_p], stats, fixed_scale, bf_feature, bf_bin,
                    params, tree_strength, tree_seed, split_constraints,
                    cons_state, draws,
                    Optional(
                        TSizedLeaves(
                            size_state.value(), grid.fold_counts,
                            params.policy == GBDT_HOST_GROW_DEPTHWISE, iteration == 0,
                        )
                    ),
                )
                _ = size_state.value().mark_columns(tree.node_feature)
            else:
                tree = _grow_selected_tree[count_drawn](
                    ns_variant, n_rows, n_features, layout, blocks,
                    cindexes[learn_p], stats, fixed_scale, bf_feature, bf_bin,
                    params, tree_strength, tree_seed, split_constraints,
                    cons_state, draws,
                )
        var n_bins = len(tree.node_feature) + 1

        # ---- the estimation task, ONE PER PERMUTATION, in order: the bins
        # off the model on the permutation's own index, the stable
        # grouping, its leaves on its own cursor, and the add ----
        var est_scaled = List[Float32]()
        for p in range(perm_count):  # driver-loop: over the permutations (each estimates the one structure)
            var bins = _non_symmetric_bins(tree, layout, cindexes[p], n_rows)
            var estimated: List[Float32]
            # (Sweep 2026-11-15: the folded T26 host leaf branch was removed here.)
            var sizes = List[Int](length=n_bins, fill=0)
            var offsets = List[Int](length=n_bins, fill=0)
            var row_index = List[Int](length=n_rows, fill=0)
            _ns_partition(bins, n_rows, n_bins, sizes, offsets, row_index)
            if leaf_constrained:
                # lanes gbdt-constraints-3 and -4: the walk under the fit's
                # constraints (the device's `_estimate_and_apply` with its
                # `cons`): the constrained instantiation of the walker this
                # loss's unconstrained fit uses; one branch per estimation
                # task on a flag the fit resolved once
                if plain_newton:
                    estimated = _estimate_leaves_constrained(
                        y, cursors[p], row_index, offsets, sizes, n_rows,
                        border, base.l2_leaf_reg,
                        base.leaf_estimation_iterations, weights,
                        leaf_cons_alpha, leaf_cons_delta, leaf_cons_signed,
                        cons_state[0].bin_lower, cons_state[0].bin_upper,
                    )
                else:
                    estimated = _estimate_leaves_for_loss_constrained(
                        params.loss, y, cursors[p], row_index, offsets, sizes,
                        n_rows, base.l2_leaf_reg, weights,
                        leaf_cons_alpha, leaf_cons_delta, leaf_cons_signed,
                        cons_state[0].bin_lower, cons_state[0].bin_upper,
                    )
            elif plain_newton:
                estimated = _estimate_leaves(
                    y, cursors[p], row_index, offsets, sizes, n_rows, border,
                    base.l2_leaf_reg, base.leaf_estimation_iterations, weights,
                )
            else:
                estimated = _estimate_leaves_for_loss(
                    params.loss, y, cursors[p], row_index, offsets, sizes,
                    n_rows, base.l2_leaf_reg, weights=weights, rank=rank,
                )
            if len(estimated) != n_bins:
                raise Error(
                    "the estimator returned " + String(len(estimated))
                    + " values for a non-symmetric tree of " + String(n_bins) + " bins"
                )
            var scaled = rescale_apply_leaves_host(
                cursors[p], estimated, lr, row_index, offsets, sizes, n_bins
            )
            # the EXPORTED ensemble is the estimation permutation's
            if p == est_p:
                est_scaled = scaled.copy()

        # ---- `AppendModels` ----
        for i in range(len(tree.node_feature)):
            node_feature.append(tree.node_feature[i])
            node_bin.append(tree.node_bin[i])
            node_left.append(tree.node_left[i])
            node_right.append(tree.node_right[i])
        tree_node_offsets.append(len(node_feature))
        for i in range(n_bins):
            model_leaves.append(est_scaled[i])
            model_weights.append(tree.leaf_weights[i])
        tree_leaf_offsets.append(len(model_leaves))
        if keeps_sets:
            for i in range(len(tree.set_words)):  # small-loop(one tree's set words)
                model_sets.append(tree.set_words[i])
            tree_set_offsets.append(len(model_sets) // NS_SET_WORDS)

        # ---- `AppendModels(..., testCursor)`: the same tree onto the
        # held-out cursor (bins off the model, the stored values), its loss
        # and the detector, whose break comes before the learn point
        # (`doc_parallel_boosting.mojo`, `_apply_last_tree_to_test`) ----
        if has_test:
            var test_bins = _non_symmetric_bins(tree, layout, test_cindex, n_eval)
            gbdt_eval_add_tree(test_cursor, test_bins, est_scaled)
            var t_loss: Float64
            if rank_test:
                t_loss = rank_test.value().value(eval.y, test_cursor)
            else:
                t_loss = _ns_test_loss(params.loss, is_logloss, border, eval, test_cursor, n_eval)
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                stopped_early = True
                if detector.is_sklearn() and iteration + 1 > kept_from:
                    # lane w707: one loss per kept stage for a scikit-learn
                    # class (`fit_with_test`'s statement)
                    losses.append(-Float64(fv) / Float64(n_rows))
                break

        # the learn loss read alongside this iteration's gradients
        if len(losses) < base.n_estimators:
            if iteration + 1 > kept_from:
                losses.append(1.0 - Float64(fv) if rank.__bool__() else -Float64(fv) / Float64(n_rows))
    var fit_loop = fit_loop_stop(fit_loop_t0, len(tree_node_offsets) - 1)

    # the final tree's loss, the ESTIMATION permutation's cursor
    # (`doc_parallel_boosting.mojo:3001-3052`; the only cursor at one
    # permutation)
    if rank:
        losses.append(1.0 - Float64(rank.value().workspace.ndcg(y, cursors[est_p])))
    elif is_logloss:
        losses.append(-Float64(_logloss_value(y, cursors[est_p], n_rows, border, weights)) / Float64(n_rows))
    else:
        losses.append(-Float64(_loss_value(params.loss, y, cursors[est_p], n_rows, weights)) / Float64(n_rows))
    # ---- `ShrinkToBestIteration`: whole trees off the flat model ----
    var shrink_to = gbdt_eval_shrink_point(
        test_losses, eval.want_best_model, eval.best_model_min_trees
    )
    var n_trees = len(tree_node_offsets) - 1
    if 0 < shrink_to and shrink_to < n_trees:
        while len(tree_node_offsets) - 1 > shrink_to:
            _ = tree_node_offsets.pop()
            _ = tree_leaf_offsets.pop()
        var nodes_kept = tree_node_offsets[len(tree_node_offsets) - 1]
        var leaves_kept = tree_leaf_offsets[len(tree_leaf_offsets) - 1]
        node_feature.resize(nodes_kept, 0)
        node_bin.resize(nodes_kept, 0)
        node_left.resize(nodes_kept, 0)
        node_right.resize(nodes_kept, 0)
        model_leaves.resize(leaves_kept, Float32(0.0))
        model_weights.resize(leaves_kept, Float64(0.0))
        if keeps_sets:
            while len(tree_set_offsets) - 1 > shrink_to:  # small-loop(the trees cut off)
                _ = tree_set_offsets.pop()
            model_sets.resize(tree_set_offsets[len(tree_set_offsets) - 1] * NS_SET_WORDS, UInt32(0))
    return GbdtHostNsModel(
        grid.fold_counts.copy(), grid.borders.copy(), grid.nan_treatment.copy(),
        tree_node_offsets^, node_feature^, node_bin^, node_left^, node_right^,
        tree_leaf_offsets^, model_leaves^, model_weights^, losses^,
        test_losses^, detector.best_iteration, stopped_early, fit_loop^,
        List[Float64](), tree_set_offsets^, model_sets^,
    )


# ===========================================================================
# THE MODEL TEXT (`gbdt/models/model_text.mojo:374-670`, non-symmetric shape)
# ===========================================================================


def gbdt_host_ns_model_text(
    m: GbdtHostNsModel, dim: Int = 1, set_columns: List[Int] = List[Int]()
) raises -> String:
    """`model_text` for a float-only non-symmetric one-dimensional model with
    zero bias: the header comment and the four header records, one `feature`
    record per column (the categorical text's header, gbdt/host/
    gbdt_oracle_ctr.mojo::gbdt_ctr_host_header_text, with no table and no
    one-hot column: the same bytes this function wrote itself until lane
    gbdt-cpu-rest-4-cat-ns), then `_ns_tree_records` (`model_text.mojo:
    535-600`, the searcher's weights ride on `TNonSymmetricTree`).
    `set_columns` (lane w1070): the category-set columns of a stage fit with
    scikit-learn's categorical_features (gbdt/host/gbdt_oracle_stages.mojo),
    written as one-hot features whose nodes are `take_set` records; empty for
    every other model."""
    var n_features = len(m.fold_counts)
    var one_hot = List[Bool](length=n_features, fill=False)
    for k in range(len(set_columns)):  # small-loop(the fit's category-set columns, once per model text)
        one_hot[set_columns[k]] = True
    var out = gbdt_ctr_host_header_text(
        m.fold_counts, m.borders, m.nan_treatment, m.n_trees(), len(m.losses),
        one_hot, List[TCtrValueTable](), 0, TCombinationCtrs(),
    )
    out += _ns_tree_records(m, one_hot, dim)
    return out^


def _ns_tree_records(m: GbdtHostNsModel, one_hot: List[Bool], dim: Int = 1) raises -> String:
    """The non-symmetric trees of `dim` values a leaf (1, or the class
    scores of a model of one tree per class per stage, lane w707; one weight
    a leaf either way) and the losses (`model_text.mojo`, the
    NON-SYMMETRIC shape): per tree `ntree`, its pre-order `node` records (a
    node on a one-hot column carries the device's trailing `split_type
    take_bin`, its `split_types` off the layout's `one_hot_feature`),
    `leaf` records in bin order and `weight` records with 64-bit tokens,
    then the `loss` records. The numeric and the categorical texts share
    it (lane gbdt-cpu-rest-4-cat-ns, 2026-11-23)."""
    var out = String("")
    for t in range(m.n_trees()):
        var lo = m.tree_node_offsets[t]
        var n_nodes = m.tree_node_offsets[t + 1] - lo
        var n_bins = n_nodes + 1
        var leaf_lo = m.tree_leaf_offsets[t]
        if m.tree_leaf_offsets[t + 1] - leaf_lo != n_bins * dim:
            raise Error(
                "non-symmetric tree " + String(t) + " has " + String(n_bins)
                + " bins, dim " + String(dim) + " and "
                + String(m.tree_leaf_offsets[t + 1] - leaf_lo) + " leaf values"
            )
        out += (
            String("ntree ") + String(t) + " nodes " + String(n_nodes)
            + " dim " + String(dim) + " weights " + String(1) + "\n"
        )
        for i in range(n_nodes):
            var line = (
                String("node ") + String(t) + " " + String(i) + " "
                + String(m.node_feature[lo + i]) + " " + String(m.node_bin[lo + i])
                + " " + String(m.node_left[lo + i]) + " "
                + String(m.node_right[lo + i])
            )
            if one_hot[m.node_feature[lo + i]]:
                if len(m.tree_set_offsets) > 0:
                    # (lane w1070) a category-set node (every one-hot column
                    # of a fit with set columns is one): its set's index in
                    # the tree and the set's eight words on the record itself
                    var first = (m.tree_set_offsets[t] + m.node_bin[lo + i]) * NS_SET_WORDS
                    if first < 0 or first + NS_SET_WORDS > m.tree_set_offsets[t + 1] * NS_SET_WORDS:
                        raise Error(
                            "non-symmetric tree " + String(t) + " node " + String(i)
                            + " names category set " + String(m.node_bin[lo + i]) + " of "
                            + String(m.tree_set_offsets[t + 1] - m.tree_set_offsets[t])
                        )
                    line += " split_type take_set"
                    for w in range(NS_SET_WORDS):  # small-loop(the eight words of one set)
                        line += " " + String(Int(m.set_words[first + w]))
                else:
                    line += " split_type take_bin"
            out += line + "\n"
        for i in range(n_bins * dim):
            out += (
                String("leaf ") + String(t) + " " + String(i) + " "
                + gbdt_f32_token(m.leaf_values[leaf_lo + i]) + "\n"
            )
        for i in range(n_bins):
            out += (
                String("weight ") + String(t) + " " + String(i) + " "
                + gbdt_f64_token(m.leaf_weights[leaf_lo // dim + i]) + "\n"
            )
    for i in range(len(m.losses)):
        out += String("loss ") + String(i) + " " + gbdt_f64_token(m.losses[i]) + "\n"
    return out^


# ===========================================================================
# CATEGORICAL COLUMNS (lane gbdt-cpu-rest-4-cat-ns, 2026-11-23)
# ===========================================================================


struct GbdtCtrHostNsFit(Movable):
    """A non-symmetric fit over categorical columns and what its model text
    needs beside the ensemble."""

    var model: GbdtHostNsModel
    var one_hot: List[Bool]
    var tables: List[TCtrValueTable]
    var ctr_column_count: Int

    def __init__(
        out self,
        var model: GbdtHostNsModel,
        var one_hot: List[Bool],
        var tables: List[TCtrValueTable],
        ctr_column_count: Int,
    ):
        self.model = model^
        self.one_hot = one_hot^
        self.tables = tables^
        self.ctr_column_count = ctr_column_count


def gbdt_ctr_host_fit_non_symmetric(
    x_colmajor: List[Float32],
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    params: GbdtHostTreeParams,
    flags: List[UInt32],
    permutation_count: Int,
    ctr_estimation_permutation_id: Int,
    eval: GbdtHostEval,
    max_ctr_complexity: Int,
    start: Float64,
    weights: List[Float32],
    group_sizes: List[Int] = List[Int](),
    eval_group_sizes: List[Int] = List[Int](),
    eval_at: Int = DEFAULT_NDCG_CUTOFF,
    split_constraints: List[TSplitConstraints] = List[TSplitConstraints](),
    # (audit w1070a) empty, or the kept model of a WARM fit with category-set
    # columns (scikit-learn's warm_start with categorical_features): its
    # borders are the fit's grid (`gbdt_ctr_host_prelude`'s `kept_grid`) and
    # its scores the cursors' start (`_ns_fit_core`), as the numeric entry's
    warm: List[GbdtHostWarm] = List[GbdtHostWarm](),
) raises -> GbdtCtrHostNsFit:
    """`train` with `cat_features` / `one_hot_features` columns, then
    `fit_with_test`'s non-symmetric arm, Plain boosting: the columns, grids,
    layout (its one-hot flags), one compressed index per permutation, the
    held-out index and the CTR tables are `gbdt_ctr_host_prelude`'s (the
    symmetric categorical fit's own, `order_block` 1), and the boosting
    loop is `_ns_fit_core` over them (the learn permutation's search, every
    permutation's estimation, the estimation permutation's leaves).

    `flags` are one per input feature (bit 0 categorical, bit 1 one-hot).
    `weights` (row order, empty: unit) reach the loop exactly as on the
    numeric fit; the CTR tables do not read them (the device builds every
    CTR over trivial weights). `start` is the resolved starting constant
    every cursor takes; the caller writes it as the model's `bias`.

    FEATURE COMBINATIONS. `max_ctr_complexity` above 1 with a CTR column
    builds tree-CTR state, and `fit_with_test` refuses it outside
    SymmetricTree (`doc_parallel_boosting.mojo:3915`); this raises the same
    sentence at the same point, after the columns are built. Without a CTR
    column no state is built and the fit trains, as on the device."""
    if eval.n_rows < 0:
        raise Error("eval_set row count must not be negative")
    eval.check_shape(n_features)
    var grid = GbdtHostGrid(List[List[Float32]](), List[Int](), List[Int]())
    var cindexes = List[List[UInt32]]()
    var test_cindex = List[UInt32]()
    var one_hot = List[Bool]()
    var tables = List[TCtrValueTable]()
    var tree_state = List[GbdtTreeCtrHost]()
    # (lane w1070) a fit with category-set columns: each one's category count,
    # for its grid (one test a fit without them)
    var set_counts = List[Int]()
    if len(split_constraints) == 1 and split_constraints[0].has_sets():
        set_counts = List[Int](length=n_features, fill=0)
        for k in range(len(split_constraints[0].set_feature)):  # small-loop(the fit's category-set columns)
            set_counts[split_constraints[0].set_feature[k]] = split_constraints[0].set_count[k]
    var kept_grid = List[GbdtHostGrid]()
    if len(warm) == 1:
        if len(set_counts) == 0:
            raise Error("a warm start continues a model of numeric columns only")
        kept_grid.append(warm[0].grid())
    var shape = gbdt_ctr_host_prelude(
        x_colmajor, y, n_rows, n_features, params.base, flags,
        permutation_count, ctr_estimation_permutation_id, 1, eval.x_colmajor,
        eval.n_rows, max_ctr_complexity, grid, cindexes, test_cindex, one_hot,
        tables, tree_state, kept_grid, query_sizes=group_sizes, set_counts=set_counts,
    )
    if len(tree_state) != 0:
        # `fit_with_test`'s words (`doc_parallel_boosting.mojo:3915`)
        raise Error(
            "max_ctr_complexity above 1 (feature combinations) is"
            " implemented for grow_policy='SymmetricTree'; got "
            + grow_policy_name(params.policy)
        )
    # The split constraints over the learner's columns, as the device fit
    # maps them (`gbdt/train.mojo`, the same body). Built only by a fit that
    # carries constraints.
    var fit_constraints = List[TSplitConstraints]()
    if len(split_constraints) > 0:
        fit_constraints.append(
            split_constraints_on_columns(
                split_constraints[0], shape.column_src, n_features,
                shape.ctr_column, shape.ctr_feature,
            )
        )
    # (lane w1089h) the fit's model_size_reg state over its columns, for a fit
    # that gives the parameter and holds category statistics (`train`'s)
    var size_state = Optional[TModelSizeReg]()
    if len(fit_constraints) == 1 and fit_constraints[0].sized and len(shape.ctr_column) > 0:
        size_state = Optional(
            TModelSizeReg(
                fit_constraints[0].size_reg, shape.n_columns, shape.ctr_column,
                shape.ctr_feature, shape.ctr_kind, shape.ctr_unique,
            )
        )
    var model = _ns_fit_core(
        cindexes, shape.est_perm, y, n_rows, shape.n_columns, grid,
        shape.layout, one_hot, params, eval, test_cindex, start, weights,
        group_sizes, eval_group_sizes, eval_at, fit_constraints, warm,
        size_state^,
    )
    return GbdtCtrHostNsFit(model^, one_hot^, tables^, shape.ctr_column_count)


def gbdt_ctr_host_ns_model_text(r: GbdtCtrHostNsFit) raises -> String:
    """`model_text` (`gbdt/models/model_text.mojo`) for a non-symmetric
    one-dimensional model with CTR and one-hot columns and zero bias: the
    categorical header (`gbdt_ctr_host_header_text`: `ctr_columns`, the
    `feature` records with their kinds, the `ctr_table` records), then the
    trees with `split_type take_bin` on a one-hot node (`_ns_tree_records`).
    The caller adds a seeded fit's `bias` (`gbdt_text_with_bias`)."""
    var out = gbdt_ctr_host_header_text(
        r.model.fold_counts, r.model.borders, r.model.nan_treatment,
        r.model.n_trees(), len(r.model.losses), r.one_hot, r.tables,
        r.ctr_column_count, TCombinationCtrs(),
    )
    out += _ns_tree_records(r.model, r.one_hot)
    return out^
