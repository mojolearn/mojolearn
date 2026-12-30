# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ORDERED BOOSTING OVER QUERY GROUPS (lane w1089d, 2026-12-28):
`boosting_type='Ordered'` with a ranking loss. The loss is QueryRMSE, or
(lane w1089e, the `pairwise` instantiation) PairLogit: where the steps below
read a prefix's grouping, the PairLogit fit reads the prefix's pairs, the
pairs of its groups, whole (the caller's by `gbdt/data/ordered_group_plan.mojo`
`ordered_group_pairs`; generated ones, lane w1179, enumerated from the
prefix's grades with no list, `_prefix_pair_groups`; a pair lies inside one group and a prefix holds whole
groups, so no pair crosses a fold boundary): `launch_pair_logit_with` over
them for a fold's derivatives and for the learn loss, and the Plain fit's
PairLogit estimator (`_estimate_and_apply` with the pairs) for the leaves. Or
(lane w1089f, the `softmax` instantiation) QuerySoftMax: a row's direction and
curvature read its own group alone, so a prefix's are the Plain fit's grouped
workspace (`gbdt/targets/kernel/ranking_fit.mojo` `DeviceRankingFit`) over the
prefix's groups, one workspace a prefix; a leaf task computes them at its fold's
cursor and takes the Plain fit's one Newton step over them. Or (the
`yeti` instantiation) YetiRank: a task table a prefix, since a task holds
whole groups, and the loss's one draw stream (the Plain fit's DEVIATION, THE
YetiRank DRAW STREAM), drawn once a fold's derivatives and once a leaf task,
in that order on every column.

CatBoost's GPU Ordered fit (`catboost/cuda/methods/dynamic_boosting.h`) runs
over a grouped pool with its permutations moving whole groups and its folds
ending at group ends (`CreateFolds`, `:189-223`, every boundary through
`NextQueryOffsetForLine`). `gbdt/methods/ordered_boosting.mojo::fit_ordered`
restates that fit for a pool without groups, where every permutation has the
same fold boundaries, and refused the grouped losses by name. This module is
the same fit over the plan of `gbdt/data/ordered_group_plan.mojo` (THE RULE
there), in which each permutation has its own boundaries:

  1. the learn permutation the structure is searched on, and the tree's
     noise seed: `fit_ordered`'s two draws of the fit's host stream.
  2. per fold of that permutation, the grouped loss's derivatives at the fold
     cursor over the fold's prefix of the permutation's rows, which holds
     whole groups (`launch_approximate_query_rmse` over the prefix: the
     permutation's targets and weights in its own order, its groups' offsets
     and sizes, the first `groups` of them); the two planes laid fold after
     fold (`_ord_scatter_planes_kernel`).
  3. the score noise's std dev from the unbootstrapped quality slices
     (`_ord_std_terms_kernel`, one fixed-order fold), the bootstrap on the
     quality slices, the two magnitudes (`_ord_abs_planes_kernel`, one
     fixed-order fold) and the histogram scale. The std dev and the scale are
     formed on the host from the three folded sums (`std_dev_of_sums`,
     `choose_scale`), the expressions the host column evaluates: one drain a
     tree here, where `fit_ordered` keeps them on the device.
  4. the fold-based structure search, `fit_ordered`'s own
     (`fit_oblivious_tree_structure_levels`), over the drawn permutation's
     folds; one searcher pool a learn permutation (their layouts differ).
  5. each permutation's partition of its positions by the tree's leaf
     (`_PermPartition`, `fit_ordered`'s), then per (learn permutation, fold)
     the grouped loss's leaf estimate on the fold's estimate prefix at the
     fold's cursor (`fit_ordered`'s task with the prefix's grouping), the
     model rescaled and added over `[0, quality right)`; and the estimation
     permutation's estimate over every row, which is the tree the model keeps.
     The last learn permutation is never searched on, and nothing reads its
     cursors but its own tasks: they are skipped, as `fit_ordered`'s are.
  6. the learn loss, the grouped loss at the estimation cursor in the
     estimation permutation's order; with a held-out set, the Plain grouped
     fit's test cursor, loss and detector.

Numeric, one-hot and (lane w1089g) categorical features: the statistics of a
categorical feature that read the target follow the fit's own group
permutations, so the fit holds one compressed index a permutation (as
`fit_ordered`'s `perm_cindexes`): a tree is searched on the index of the
permutation it draws, a fold model's leaves are read off its permutation's
index and the model's off the estimation permutation's. A fit without such a
column holds one index and one plane of leaves, as it did. Feature
combinations are refused by the caller (`gbdt/train.mojo`).

The host column is `gbdt/host/gbdt_oracle_ordered_grouped.mojo`, statement for
statement. Every reduction a decision reads is a fixed-order device fold, as
`fit_ordered`'s.

Parallel plan: every step is a device launch over all positions of the
drawn permutation's folds, all rows of a prefix or all candidates of a level;
the loops here are driver loops over the model's structure (trees,
permutations, folds), as `fit_ordered`'s. A tree's leaf tasks are in flight
together and walk in lock step (lane w1165; `fit_ordered`'s THE BATCHED
ESTIMATION): one drain a walk round for all of them, and the learn loss's.
What a task reads after such a drain is its own (its workspace, its slot, its
grouping's inverse bin order); the rest of the grouped loss's scratch is
written and read inside one evaluation's launches, in the queue's order.
"""

from max.gpu.host import DeviceBuffer, DeviceContext

from checks.fixed_point import choose_scale
from checks.numerics import identical_mul64
from core.device_plan import DevicePlan, plan_for_single
from core.device_zero import enqueue_fill
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.identity_trace import IdentityTrace
from gbdt.data.group_layout import device_group_layout
from gbdt.data.ordered_group_plan import (
    OrderedGroupPairs,
    ordered_group_pairs,
    ordered_group_plan,
)
from gbdt.data.ordered_plan import (
    ORDERED_BOOTSTRAP_SALT,
    ORDERED_STREAM_SALT,
    ordered_model_length_mult,
)
from gbdt.data.permutation import TRandom
from gbdt.gpu_data.compressed_index_builder import CompressedIndexLayout
from gbdt.gpu_data.feature_sampling import sample_tree_folds
from gbdt.gpu_lib.slice import TSlice
from gbdt.gpu_util.arena import BufferArena
from gbdt.gpu_util.kernel.bootstrap import (
    bootstrap_grid_blocks,
    create_bootstrap_seeds,
    launch_bootstrap,
)
from gbdt.methods.doc_parallel_boosting import (
    TEstimationWorkspace,
    TestArm,
    _apply_last_tree_to_test,
    _test_loss,
)
from gbdt.methods.dynamic_boosting_folds import TFold
from gbdt.methods.greedy_subsets_searcher.depthwise_stage_times import StageTimes
from gbdt.methods.greedy_subsets_searcher.greedy_search_helper import enqueue_snap_plane
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import tree_left_out
from gbdt.methods.leaves_estimation.doc_parallel_leaves_estimator import (
    compute_bins_for_model,
)
from gbdt.methods.oblivious_tree_doc_parallel_structure_searcher import (
    PointwiseTreeWorkspace,
    fit_oblivious_tree_structure_levels,
    fit_oblivious_tree_structure_levels_drawn,
)
from gbdt.methods.ordered_boosting import (
    ORDERED_BLOCK,
    ORDERED_PART_CELLS,
    OrderedBoostingOptions,
    OrderedFitOutput,
    _OrderedPasses,
    _OrderedPending,
    _OrderedSlot,
    _PermPartition,
    _fold_tag,
    _grid,
    _ord_abs_planes_kernel,
    _ord_bootstrap_apply_kernel,
    _ord_gather_kernel,
    _ord_scatter_planes_kernel,
    _ord_std_terms_kernel,
    _ordered_device_leaves,
    _ordered_estimate_complete,
    _ordered_estimate_prepare,
    _walk_in_lock_step,
)
from gbdt.methods.kernel.pointwise_scores import (
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_NEWTON_COSINE,
)
from gbdt.methods.random_score_bodies import std_dev_of_sums
from gbdt.methods.tree_ctr_search import TreeCtrFit
from gbdt.models.oblivious_model import (
    TAdditiveModel,
    TBinarySplit,
    TObliviousTreeModel,
    TObliviousTreeStructure,
)
from gbdt.overfitting_detector.overfitting_detector import make_overfitting_detector
from gbdt.targets.kernel.pair_logit import (
    PairwiseTargetBuffers,
    launch_pair_logit_with,
    make_pairwise_group_buffers,
    make_pairwise_target_buffers,
)
from gbdt.targets.kernel.pointwise_targets import (
    MSE_BLOCK_SIZE,
    OBJECTIVE_PAIR_LOGIT,
    OBJECTIVE_QUERY_RMSE,
    OBJECTIVE_YETI_RANK,
    deterministic_sum_lanes_kernel,
)
from gbdt.targets.kernel.query_rmse import (
    QuerywiseTargetBuffers,
    launch_approximate_query_rmse,
)
from gbdt.targets.kernel.ranking_fit import DeviceRankingFit
from gbdt.targets.kernel.yeti_rank import (
    YetiRankTargetBuffers,
    launch_yeti_rank_with,
    make_yeti_rank_target_buffers,
)
from gbdt.targets.ranking_options import OBJECTIVE_QUERY_SOFTMAX, ranking_loss
from gbdt.trees_identical_switches import ORD_SKIP_UNSEARCHED_PERM


def _prefix_pairs(
    ctx: DeviceContext, laid: OrderedGroupPairs, count: Int, rows: Int
) raises -> Optional[PairwiseTargetBuffers]:
    """(lane w1089e) The pairwise buffers of one prefix of a permutation: its
    first `rows` positions, which hold whole groups, and the first `count`
    pairs of the permutation's laid list, the pairs of those groups
    (`ordered_group_pairs`). None for a prefix whose groups hold no pair:
    its PairLogit derivatives are 0. Once per fit a prefix."""
    if count < 1 or rows < 1:
        return Optional[PairwiseTargetBuffers]()
    return Optional(
        make_pairwise_target_buffers(
            ctx, laid.head_winners(count), laid.head_losers(count),
            laid.head_weights(count), rows,
        )
    )


def _order_weights(
    ctx: DeviceContext,
    mut weights: DeviceBuffer[DType.float32],
    mut permutation: DeviceBuffer[DType.uint32],
    mut dst: DeviceBuffer[DType.float32],
    n_rows: Int,
) raises:
    """`weights` per original row in the order of `permutation`, queued."""
    ctx.enqueue_function[_ord_gather_kernel](
        weights.unsafe_ptr(), permutation.unsafe_ptr(), dst.unsafe_ptr(),
        Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
        block_dim=(ORDERED_BLOCK, 1, 1),
    )


def _prefix_pair_groups(
    ctx: DeviceContext,
    sizes: List[UInt32],
    groups: Int,
    rows: Int,
    mut targets: DeviceBuffer[DType.float32],
    mut sample_weights: DeviceBuffer[DType.float32],
    whole: Bool = False,
) raises -> Optional[PairwiseTargetBuffers]:
    """(lane w1179) `_prefix_pairs` of GENERATED pairs: every pair of unequal
    grades inside the prefix's first `groups` groups (`sizes`, in the
    permutation's order), which hold its first `rows` positions, enumerated on
    the device from the grades as the Plain fit's (`make_pairwise_group_buffers`,
    the group layout): no pair list. `targets` and `sample_weights` are the
    permutation's, in its own order. `whole`: every row, with the pool's
    refusals. None for a prefix whose groups hold no pair. Once per fit a
    prefix."""
    if groups < 1 or rows < 1:
        return Optional[PairwiseTargetBuffers]()
    var head = List[UInt32](capacity=groups)
    for g in range(groups):  # driver-loop: over one prefix's groups, once per fit
        head.append(sizes[g])
    # (the setup writes the per-row pair weights over the weights it reads)
    var own = ctx.enqueue_create_buffer[DType.float32](rows)
    ctx.enqueue_copy(dst_buf=own, src_buf=sample_weights.create_sub_buffer[DType.float32](0, rows))
    var made = make_pairwise_group_buffers(ctx, head, rows, targets, own, whole)  # (waits)
    _ = own^
    if not (made.pairs_total_weight > 0.0):
        return Optional[PairwiseTargetBuffers]()
    return Optional(made^)


def _prefix_ranking(
    ctx: DeviceContext, sizes: List[UInt32], groups: Int, rows: Int
) raises -> DeviceRankingFit:
    """(lane w1089f) The grouped ranking workspace of one prefix of a
    permutation: its first `groups` groups (`sizes`, in the permutation's
    order), which hold its first `rows` positions. Once per fit a prefix."""
    var head = List[UInt32](capacity=groups)
    for g in range(groups):  # driver-loop: over one prefix's groups, once per fit
        head.append(sizes[g])
    var layout = device_group_layout[True](
        ctx, head, rows, "group_id: group ", "group_id: the group sizes cover ",
    )
    _ = len(head)  # (`device_group_layout` drained)
    return DeviceRankingFit(ctx, layout^, rows)


def _prefix_yeti(
    ctx: DeviceContext,
    sizes: List[UInt32],
    groups: Int,
    rows: Int,
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
) raises -> YetiRankTargetBuffers:
    """(lane w1089f) YetiRank's buffers of one prefix of a permutation: its
    first `groups` groups (`sizes`, in the permutation's order), which hold
    its first `rows` positions of `targets` and `weights` (the permutation's
    own order), at the reference's 10 permutations and decay 0.85, as the
    Plain fit's. Once per fit a prefix."""
    var head = List[UInt32](capacity=groups)
    for g in range(groups):  # driver-loop: over one prefix's groups, once per fit
        head.append(sizes[g])
    return make_yeti_rank_target_buffers(
        ctx, head, rows, targets, weights, True, 10, Float32(0.85)
    )


def _ordered_grouped_prepare[
    # (lane w1089e) PairLogit: the estimator takes the prefix's pairs
    # (`pair_est`) in place of the prefix's grouping. The `False` ones are
    # the QueryRMSE task.
    pairwise: Bool = False,
    # (lane w1089f) QuerySoftMax: the estimator takes the two planes the
    # prefix's workspace (`rank_est[0]`) writes at the fold's cursor
    softmax: Bool = False,
    # (lane w1089f) YetiRank: the estimator takes the prefix's task table
    # (`yeti_est`) and the task's seed
    yeti: Bool = False,
](
    ctx: DeviceContext,
    estimate_size: Int,
    apply_size: Int,
    groups: Int,
    n_leaves: Int,
    # the permutation's targets and weights, in its own order
    mut y: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    mut permutation: DeviceBuffer[DType.uint32],
    mut part: _PermPartition,
    mut slot: _OrderedSlot,
    mut cursor: DeviceBuffer[DType.float32],
    opts: OrderedBoostingOptions,
    sm_count: Int,
    mut est_ws: List[TEstimationWorkspace],
    mut arena: BufferArena,
    mut est_times: StageTimes,
    mut walker_times: StageTimes,
    # the permutation's grouping (its groups' offsets and sizes, of which the
    # task reads the first `groups`), the grouped loss's scratch, and the
    # task's own `inverse` (the `QueryRMSE` instantiation's; one word and
    # unread otherwise)
    q_offsets: DeviceBuffer[DType.uint32],
    q_sizes: DeviceBuffer[DType.uint32],
    mse_der: DeviceBuffer[DType.float32],
    query_means: DeviceBuffer[DType.float32],
    qids: DeviceBuffer[DType.uint32],
    inverse: DeviceBuffer[DType.uint32],
    no_indices: DeviceBuffer[DType.uint32],
    # (lane w1089f) the `softmax` instantiation's workspace of the prefix, one
    # entry; empty and unread otherwise
    mut rank_est: List[DeviceRankingFit],
    # (lane w1089e) the `pairwise` instantiation's pairs of the prefix
    # (handle views of the fit's buffers for it); None and unread otherwise
    var pair_est: Optional[PairwiseTargetBuffers] = None,
    # (lane w1089f) the `yeti` instantiation's buffers of the prefix (handle
    # views) and the seed of the task's evaluation stream; unread otherwise
    var yeti_est: Optional[YetiRankTargetBuffers] = None,
    yeti_seed: UInt64 = UInt64(0),
) raises -> _OrderedPending[False]:
    """`ordered_boosting.mojo::_ordered_estimate_prepare` for a grouped loss:
    the estimate on the permutation's positions `[0, estimate_size)`, which
    hold its first `groups` groups whole, at the cursor, nothing drained. The
    estimator is the grouped loss's, over the prefix's grouping: the
    permutation's targets and weights are in the order its groups' offsets
    count, so their first `estimate_size` are what the Plain grouped fit
    hands it as its row order."""
    if estimate_size < 1 or estimate_size > apply_size:
        raise Error("ordered estimation requires 0 < prefix <= cursor size")
    var query = Optional[QuerywiseTargetBuffers]()
    var rank_planes = Optional[DeviceBuffer[DType.float32]]()
    comptime if pairwise:
        # (lane w1089e) PairLogit: the prefix's pairs, as positions of the
        # prefix (the weights are the fit's per-row pair weights, which a
        # prefix of whole groups reads whole)
        if not pair_est.__bool__():
            raise Error(
                "ordered estimation: a PairLogit task was handed no pairs (an"
                " internal bookkeeping fault; please report it)"
            )
    elif softmax:
        # (lane w1089f) QuerySoftMax at the fold's cursor, over the prefix's
        # groups; then the Plain fit's one Newton step over the two planes
        if len(rank_est) != 1:
            raise Error(
                "ordered estimation: a QuerySoftMax task was handed no"
                " workspace (an internal bookkeeping fault; please report it)"
            )
        rank_est[0].derivatives(ctx, opts.objective, y, cursor, weights, True, estimate_size)
        rank_planes = Optional(rank_est[0].raw.copy())
    elif yeti:
        # (lane w1089f) YetiRank over the prefix's groups: its buffers hold
        # the permutation's targets and weights
        if not yeti_est.__bool__():
            raise Error(
                "ordered estimation: a YetiRank task was handed no task table"
                " (an internal bookkeeping fault; please report it)"
            )
    else:
        # the prefix's grouping: handle views of the permutation's targets,
        # weights and group layout, of the fit's scratch and of the task's
        # inverse
        query = Optional(
            QuerywiseTargetBuffers(
                groups, estimate_size, y.copy(), weights.copy(), True,
                q_offsets.copy(), q_sizes.copy(), mse_der.copy(),
                query_means.copy(), qids.copy(), inverse.copy(), no_indices.copy(),
            )
        )
    return _ordered_estimate_prepare[True](
        ctx, estimate_size, apply_size, n_leaves, y, weights, permutation, part,
        slot, cursor, opts, sm_count, est_ws, arena, est_times, walker_times,
        _OrderedPasses[False](),
        query=query^, pairs=pair_est^, yeti=yeti_est^, yeti_seed=yeti_seed,
        rank_derivatives=rank_planes^,
    )


def fit_ordered_grouped[
    # CatBoost's rsm below 1 (and feature_fraction below 1): every tree's
    # structure search in its instantiation that draws features a level, as
    # `fit_ordered`'s. The `False` one passes its trees' searches no word of
    # the draw.
    level_draws: Bool = False,
    # (lane w1089e) PairLogit: every prefix's derivatives and leaf estimates
    # read the prefix's pairs (`ordered_group_pairs`, the three pair lists)
    # in place of its grouping. The `False` one is the QueryRMSE fit as it
    # was.
    pairwise: Bool = False,
    # (lane w1089f) QuerySoftMax: every prefix's derivatives and leaf
    # estimates are a grouped ranking workspace's over the prefix's groups.
    # The `False` ones are the two fits as they were.
    softmax: Bool = False,
    # (lane w1089f) YetiRank: a task table a prefix, and the loss's one draw
    # stream (the Plain fit's): one draw a fold's derivatives, then one a
    # leaf task, which seeds the task's evaluations.
    yeti: Bool = False,
](
    ctx: DeviceContext,
    layout: CompressedIndexLayout,
    # (lane w1089g) the fit's compressed indexes: one for every permutation,
    # or one a permutation, in the plan's order, when the fit's category
    # statistics follow the permutations (the model's leaves are the last
    # one's, the estimation permutation's)
    cindexes: List[DeviceBuffer[DType.uint32]],
    mut targets: DeviceBuffer[DType.float32],
    mut weights: DeviceBuffer[DType.float32],
    n_rows: Int,
    n_estimators: Int,
    max_depth: Int,
    sm_count: Int,
    one_hot: List[Bool],
    opts: OrderedBoostingOptions,
    # the pool's query groups in row order (positive, covering `n_rows`)
    group_sizes: List[Int],
    mut model: TAdditiveModel,
    mut trace: IdentityTrace,
    mut test: TestArm,
    od_type: Int,
    od_pvalue: Float64,
    od_wait: Int,
    device_plan: DevicePlan = plan_for_single(),
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = 0,
    feature_fraction: Float64 = 1.0,
    feature_source: List[Int] = List[Int](),
    # (lane w1089e) the pool's pairs as ORIGINAL rows, in the fit's own pair
    # order, and their weights; read by the `pairwise` instantiation only
    pair_winners: List[UInt32] = List[UInt32](),
    pair_losers: List[UInt32] = List[UInt32](),
    pair_weights: List[Float32] = List[Float32](),
    # (lane w1179) GENERATED pairs: the pool's sample weights per ORIGINAL row,
    # one buffer, and the three lists above empty (`_prefix_pair_groups`);
    # empty: the lists hold the pairs. The `pairwise` instantiation only
    pair_sample_weights: List[DeviceBuffer[DType.float32]] = List[DeviceBuffer[DType.float32]](),
) raises -> OrderedFitOutput:
    """Train `n_estimators` oblivious trees by Ordered boosting over the
    query groups `group_sizes` (the module note) into `model`. `targets` and
    `weights` are per ORIGINAL row (weights all ones without sample
    weights; PairLogit: the per-row pair weights `train` folded). The learn
    loss after each tree is `-functionValue / rows` at the estimation cursor
    (PairLogit: over the pairs' total weight, as the Plain fit's)."""
    comptime if pairwise:
        if opts.objective != OBJECTIVE_PAIR_LOGIT or (len(pair_winners) == 0) != (len(pair_sample_weights) == 1):
            raise Error(
                "fit_ordered_grouped: the pairwise Ordered fit was taken for"
                " another loss, or without pairs (an internal bookkeeping"
                " fault; please report it)"
            )
    elif softmax:
        if opts.objective != OBJECTIVE_QUERY_SOFTMAX or test.n_rows > 0:
            raise Error(
                "fit_ordered_grouped: the QuerySoftMax Ordered fit was taken"
                " for another loss, or with held-out rows (an internal"
                " bookkeeping fault; please report it)"
            )
    elif yeti:
        if opts.objective != OBJECTIVE_YETI_RANK:
            raise Error(
                "fit_ordered_grouped: the YetiRank Ordered fit was taken for"
                " another loss (an internal bookkeeping fault; please report"
                " it)"
            )
    else:
        if opts.objective != OBJECTIVE_QUERY_RMSE:
            raise Error(
                "fit_ordered_grouped: the Ordered fit over query groups was taken"
                " for another loss (an internal bookkeeping fault; please report"
                " it)"
            )
    if n_estimators < 1 or max_depth < 1 or max_depth > 16:
        raise Error("ordered boosting needs iterations >= 1 and depth 1..16")
    if not (
        opts.score_function == SCORE_FUNCTION_COSINE
        or opts.score_function == SCORE_FUNCTION_NEWTON_COSINE
    ):
        raise Error(
            "Score function can't be used with ordered boosting;"
            " pass score_function='Cosine' or 'NewtonCosine'"
        )
    if not (opts.fold_len_multiplier > 1.0):
        raise Error("fold len multiplier should be greater than 1")

    # ---- the plan: the group permutations and each one's folds ----
    var plan = ordered_group_plan(
        group_sizes, n_rows, opts.permutation_count, opts.random_seed,
        opts.fold_len_multiplier, opts.min_fold_size,
    )
    var perm_count = len(plan.perms)
    var est_p = perm_count - 1
    var learn_count = est_p if est_p > 0 else 1
    # the learn permutation the trees never search on (`learn_p` below draws
    # among the ones before it): its tasks and its partition are skipped, by
    # `fit_ordered`'s rule; -1: none (one learn permutation, or a traced fit,
    # which keeps every task's records)
    var skip_p = -1
    comptime if ORD_SKIP_UNSEARCHED_PERM:
        if learn_count > 1 and not trace.enabled:
            skip_p = learn_count - 1
    var n_groups = len(group_sizes)
    var arena = BufferArena()

    # ---- each permutation on the device: its rows, its targets and weights
    # in its own order, its groups' offsets and sizes ----
    var dperms = List[DeviceBuffer[DType.uint32]]()
    var dys = List[DeviceBuffer[DType.float32]]()
    var dws = List[DeviceBuffer[DType.float32]]()
    var q_off = List[DeviceBuffer[DType.uint32]]()
    var q_sz = List[DeviceBuffer[DType.uint32]]()
    for p in range(perm_count):  # driver-loop: over the permutations, once per fit
        var d = ctx.enqueue_create_buffer[DType.uint32](n_rows)
        ctx.enqueue_copy(dst_buf=d, src_ptr=plan.perms[p].unsafe_ptr())
        var dy = arena.device[DType.float32](ctx, n_rows)
        var dw = arena.device[DType.float32](ctx, n_rows)
        ctx.enqueue_function[_ord_gather_kernel](
            targets.unsafe_ptr(), d.unsafe_ptr(), dy.unsafe_ptr(),
            Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )
        ctx.enqueue_function[_ord_gather_kernel](
            weights.unsafe_ptr(), d.unsafe_ptr(), dw.unsafe_ptr(),
            Int32(n_rows), grid_dim=(_grid(n_rows), 1, 1),
            block_dim=(ORDERED_BLOCK, 1, 1),
        )
        var group_layout = device_group_layout(
            ctx, plan.sizes_u32[p], n_rows, "group_id: group ",
            "group_id: the group sizes cover ",
        )
        q_off.append(group_layout.offsets.copy())
        q_sz.append(group_layout.sizes.copy())
        _ = group_layout^
        dperms.append(d^)
        dys.append(dy^)
        dws.append(dw^)
    # (`device_group_layout` drained: the order uploads above became runs)
    _ = len(plan.perms)

    # ---- (lane w1089e) PairLogit: each prefix's pairs on the device. Per
    # learn permutation and fold, the pairs of `[0, quality right)` (the
    # fold's derivatives) and of `[0, estimate right)` (its leaf estimate);
    # and the estimation permutation's, every pair (the model's estimate and
    # the learn loss). Built by the `pairwise` instantiation only, once per
    # fit; empty lists otherwise, never read. ----
    var qe_pairs = List[List[Optional[PairwiseTargetBuffers]]]()
    var est_pairs = List[List[Optional[PairwiseTargetBuffers]]]()
    var full_pairs = List[Optional[PairwiseTargetBuffers]]()
    var pair_norm = Float64(n_rows)
    var pair_fv_blocks = 1
    var second_order = opts.score_function == SCORE_FUNCTION_NEWTON_COSINE
    comptime if pairwise:
        var generated = len(pair_sample_weights) == 1
        if generated:
            # each permutation's sample weights in its own order, then its
            # prefixes' groups; the estimation permutation's first, whole
            var raw = pair_sample_weights[0].copy()
            var in_order = ctx.enqueue_create_buffer[DType.float32](n_rows)
            _order_weights(ctx, raw, dperms[est_p], in_order, n_rows)
            full_pairs.append(
                _prefix_pair_groups(
                    ctx, plan.sizes_u32[est_p], n_groups, n_rows, dys[est_p], in_order, True
                )
            )
            for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
                _order_weights(ctx, raw, dperms[lp], in_order, n_rows)
                var qe_row = List[Optional[PairwiseTargetBuffers]]()
                var est_row = List[Optional[PairwiseTargetBuffers]]()
                for f in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
                    qe_row.append(
                        _prefix_pair_groups(
                            ctx, plan.sizes_u32[lp], plan.group_bounds[lp][2 * f + 1],
                            plan.bounds[lp][2 * f + 1], dys[lp], in_order,
                        )
                    )
                    est_row.append(
                        _prefix_pair_groups(
                            ctx, plan.sizes_u32[lp], plan.group_bounds[lp][2 * f],
                            plan.bounds[lp][2 * f], dys[lp], in_order,
                        )
                    )
                qe_pairs.append(qe_row^)
                est_pairs.append(est_row^)
            ctx.synchronize()
            _ = raw^
            _ = in_order^
        for lp in range(0 if generated else learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
            var laid = ordered_group_pairs(
                plan, lp, n_rows, pair_winners, pair_losers, pair_weights
            )
            var qe_row = List[Optional[PairwiseTargetBuffers]]()
            var est_row = List[Optional[PairwiseTargetBuffers]]()
            for f in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
                qe_row.append(
                    _prefix_pairs(
                        ctx, laid, laid.below[plan.group_bounds[lp][2 * f + 1]],
                        plan.bounds[lp][2 * f + 1],
                    )
                )
                est_row.append(
                    _prefix_pairs(
                        ctx, laid, laid.below[plan.group_bounds[lp][2 * f]],
                        plan.bounds[lp][2 * f],
                    )
                )
            qe_pairs.append(qe_row^)
            est_pairs.append(est_row^)
        if not generated:
            var laid_est = ordered_group_pairs(
                plan, est_p, n_rows, pair_winners, pair_losers, pair_weights
            )
            full_pairs.append(
                _prefix_pairs(ctx, laid_est, len(laid_est.winners), n_rows)
            )
        if full_pairs[0].__bool__():
            pair_norm = full_pairs[0].value().pairs_total_weight
            pair_fv_blocks = full_pairs[0].value().blocks()

    # ---- each learn permutation's fold layout: its folds, their offsets in
    # the laid planes, the quality mask, the cursors, the two planes ----
    var pfolds = List[List[TFold]]()
    var offsets_of = List[List[Int]]()
    var total_of = List[Int]()
    var quality_of = List[Int]()
    var quality = List[DeviceBuffer[DType.uint32]]()
    var cursors = List[List[DeviceBuffer[DType.float32]]]()
    var planes_w = List[DeviceBuffer[DType.float32]]()
    var planes_g = List[DeviceBuffer[DType.float32]]()
    var pools = List[List[PointwiseTreeWorkspace]]()
    var max_total = 1
    var max_folds = 1
    for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
        ref bounds = plan.bounds[lp]
        var n_folds = len(bounds) // 2
        var folds = List[TFold]()
        var offsets = List[Int]()
        var total = 0
        var quality_count = 0
        for f in range(n_folds):
            folds.append(
                TFold(TSlice(0, bounds[2 * f]), TSlice(bounds[2 * f], bounds[2 * f + 1]))
            )
            offsets.append(total)
            total += bounds[2 * f + 1]
            quality_count += bounds[2 * f + 1] - bounds[2 * f]
        var mask = ctx.enqueue_create_buffer[DType.uint32](total)
        var per = List[DeviceBuffer[DType.float32]]()
        for f in range(n_folds):
            var left = bounds[2 * f]
            var right = bounds[2 * f + 1]
            if left > 0:
                var learn_part = mask.create_sub_buffer[DType.uint32](offsets[f], left)
                enqueue_fill(ctx, learn_part, UInt32(0))
            if right > left:
                var quality_part = mask.create_sub_buffer[DType.uint32](
                    offsets[f] + left, right - left
                )
                enqueue_fill(ctx, quality_part, UInt32(1))
            var c = arena.device[DType.float32](ctx, right)
            enqueue_fill(ctx, c, opts.start_value)
            per.append(c^)
        if total > max_total:
            max_total = total
        if n_folds > max_folds:
            max_folds = n_folds
        planes_w.append(ctx.enqueue_create_buffer[DType.float32](total))
        planes_g.append(ctx.enqueue_create_buffer[DType.float32](total))
        pools.append(List[PointwiseTreeWorkspace]())
        pfolds.append(folds^)
        offsets_of.append(offsets^)
        total_of.append(total)
        quality_of.append(quality_count)
        quality.append(mask^)
        cursors.append(per^)
    var est_cursor = ctx.enqueue_create_buffer[DType.float32](n_rows)
    enqueue_fill(ctx, est_cursor, opts.start_value)

    # ---- the grouped loss's scratch, the fold derivatives' two planes and
    # block partials, the noise terms, the draws, the magnitudes: one set for
    # the fit (every cell a launch reads it writes first, and the fit's queue
    # orders one launch's reads before the next one's writes) ----
    var mse_der = ctx.enqueue_create_buffer[DType.float32](n_rows)
    var query_means = ctx.enqueue_create_buffer[DType.float32](n_groups)
    var qids = ctx.enqueue_create_buffer[DType.uint32](n_rows)
    var no_indices = ctx.enqueue_create_buffer[DType.uint32](1)
    var fv_blocks = (n_rows + MSE_BLOCK_SIZE - 1) // MSE_BLOCK_SIZE
    var der_stats = ctx.enqueue_create_buffer[DType.float32](2 * n_rows)
    var der_part = ctx.enqueue_create_buffer[DType.float32](fv_blocks)
    # (lane w1089e) the PairLogit loss's value partials, one a block of the
    # estimation permutation's pairs (one word for every other fit)
    var pair_part = ctx.enqueue_create_buffer[DType.float32](pair_fv_blocks)
    var dummy_mag = ctx.enqueue_create_buffer[DType.float32](2 * fv_blocks)
    var terms = ctx.enqueue_create_buffer[DType.float32](max_total)
    var draws = ctx.enqueue_create_buffer[DType.float32](max_total)
    var absv = ctx.enqueue_create_buffer[DType.float32](2 * max_total)
    #: three words: the noise sum, then the two magnitudes
    var d_sums = ctx.enqueue_create_buffer[DType.float32](3)
    var h_sums = ctx.enqueue_create_host_buffer[DType.float32](3)
    var bootstrap_on = opts.bootstrap_kind >= 0
    var boot_seeds: DeviceBuffer[DType.uint64]
    if bootstrap_on:
        boot_seeds = create_bootstrap_seeds(
            ctx, opts.random_seed ^ ORDERED_BOOTSTRAP_SALT
        )
    else:
        boot_seeds = ctx.enqueue_create_buffer[DType.uint64](1)
    var boot_mags = ctx.enqueue_create_buffer[DType.float32](
        2 * bootstrap_grid_blocks(max_total)
    )
    # every row's leaf, one plane an index (lane w1089g), and which index a
    # permutation reads: its own, or the one there is
    var n_indexes = len(cindexes)
    if n_indexes != 1 and n_indexes != perm_count:
        raise Error(
            "fit_ordered_grouped: " + String(n_indexes) + " compressed indexes"
            " for " + String(perm_count) + " permutations (an internal"
            " bookkeeping fault; please report it)"
        )
    var bins_of = List[DeviceBuffer[DType.uint32]]()
    for _ in range(n_indexes):  # small-loop(the fit's indexes, a handful): one plane each, once per fit
        bins_of.append(ctx.enqueue_create_buffer[DType.uint32](n_rows))
    var index_of = List[Int]()
    for p in range(perm_count):  # small-loop(perm_count: permutations, a handful)
        index_of.append(p if n_indexes > 1 else 0)
    # one estimation workspace, one partition staging and (QueryRMSE) one
    # inverse bin order a task: slot `lp * max_folds + f` serves the fold `f`
    # task of learn permutation `lp`, the last the estimation task. A slot
    # that no task takes holds one cell
    var est_pools = List[List[TEstimationWorkspace]]()
    var slots = List[_OrderedSlot]()
    var inverses = List[DeviceBuffer[DType.uint32]]()
    var est_slot = learn_count * max_folds
    comptime own_inverse = not (pairwise or softmax or yeti)
    for s in range(est_slot + 1):  # small-loop(the tasks of a tree): their buffers, once per fit
        var lp = s // max_folds
        var f = s - lp * max_folds
        var held = s == est_slot or (lp != skip_p and 2 * f < len(plan.bounds[lp]))
        var task_rows = 1
        if s == est_slot:
            task_rows = n_rows
        elif held:
            task_rows = plan.bounds[lp][2 * f]
        est_pools.append(List[TEstimationWorkspace]())
        slots.append(_OrderedSlot(ctx, arena, task_rows, 1 << max_depth if held else 1))
        inverses.append(
            arena.device[DType.uint32](ctx, task_rows if own_inverse else 1)
        )
    # ---- (lane w1089f) QuerySoftMax: a workspace a prefix. `rank_qe[slot]`
    # is the fold's quality prefix (its derivatives), `rank_est[slot]` the
    # task's estimate prefix, slots as `est_pools`'s: one entry each in the
    # `softmax` instantiation, once per fit; empty otherwise, never read. ----
    var rank_qe = List[List[DeviceRankingFit]]()
    var rank_est = List[List[DeviceRankingFit]]()
    for _ in range(learn_count * max_folds + 1):  # small-loop(the tasks of a tree): empty lists per task
        rank_qe.append(List[DeviceRankingFit]())
        rank_est.append(List[DeviceRankingFit]())
    comptime if softmax:
        for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
            for f in range(len(plan.bounds[lp]) // 2):
                rank_est[lp * max_folds + f].append(
                    _prefix_ranking(
                        ctx, plan.sizes_u32[lp], plan.group_bounds[lp][2 * f],
                        plan.bounds[lp][2 * f],
                    )
                )
                rank_qe[lp * max_folds + f].append(
                    _prefix_ranking(
                        ctx, plan.sizes_u32[lp], plan.group_bounds[lp][2 * f + 1],
                        plan.bounds[lp][2 * f + 1],
                    )
                )
        rank_est[est_slot].append(
            _prefix_ranking(ctx, plan.sizes_u32[est_p], n_groups, n_rows)
        )
    # ---- (lane w1089f) YetiRank: the same slots, a task table and its
    # scratch a prefix, over the permutation's targets and weights; and the
    # loss's draw stream. Empty and never drawn otherwise. ----
    var yeti_qe = List[List[YetiRankTargetBuffers]]()
    var yeti_est = List[List[YetiRankTargetBuffers]]()
    var yeti_rand = TRandom(opts.random_seed ^ UInt64(0x5945544952414E4B))
    comptime if yeti:
        for _ in range(learn_count * max_folds + 1):  # small-loop(the tasks of a tree): empty lists per task
            yeti_qe.append(List[YetiRankTargetBuffers]())
            yeti_est.append(List[YetiRankTargetBuffers]())
        for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
            for f in range(len(plan.bounds[lp]) // 2):
                yeti_est[lp * max_folds + f].append(
                    _prefix_yeti(
                        ctx, plan.sizes_u32[lp], plan.group_bounds[lp][2 * f],
                        plan.bounds[lp][2 * f], dys[lp], dws[lp],
                    )
                )
                yeti_qe[lp * max_folds + f].append(
                    _prefix_yeti(
                        ctx, plan.sizes_u32[lp], plan.group_bounds[lp][2 * f + 1],
                        plan.bounds[lp][2 * f + 1], dys[lp], dws[lp],
                    )
                )
        yeti_est[est_slot].append(
            _prefix_yeti(
                ctx, plan.sizes_u32[est_p], n_groups, n_rows, dys[est_p], dws[est_p]
            )
        )
    # the tasks' partitions, one per permutation a task reads
    var parts = List[_PermPartition]()
    for p in range(perm_count):  # driver-loop: over the permutations, once per fit
        var task_bounds = List[Int]()
        if p < learn_count:
            for f in range(len(plan.bounds[p]) // 2):  # small-loop(the fold plan, a handful)
                task_bounds.append(plan.bounds[p][2 * f])
        if p == est_p:
            task_bounds.append(n_rows)
        parts.append(_PermPartition(ctx, arena, task_bounds^, 1 << max_depth))
    var part_counts = arena.device[DType.uint32](ctx, ORDERED_PART_CELLS)
    var part_prefix = arena.device[DType.uint32](ctx, ORDERED_PART_CELLS)
    var losses = List[Float64]()
    var fv = ctx.enqueue_create_buffer[DType.float32](1)
    var h_fv = ctx.enqueue_create_host_buffer[DType.float32](1)
    var loss_stats = ctx.enqueue_create_buffer[DType.float32](2 * n_rows)
    var has_test = test.n_rows > 0
    if has_test:
        enqueue_fill(ctx, test.cursor, opts.start_value)
    var detector = make_overfitting_detector(
        od_type, False, od_pvalue, od_wait, has_test
    )
    var test_losses = List[Float64]()
    var stopped_early = False
    ctx.synchronize()
    var times = StageTimes()
    var est_times = StageTimes()
    var walker_times = StageTimes()
    var rng = TRandom(opts.random_seed ^ ORDERED_STREAM_SALT)
    # `feature_fraction` below 1: the once-a-tree draw's own stream (the
    # Plain loop's) over the layout's fold counts, as `fit_ordered`'s
    var feature_random = TRandom(opts.random_seed ^ UInt64(0x4645415455524553))
    var layout_folds = List[Int]()
    comptime if level_draws:
        if feature_fraction < 1:
            for f in range(len(layout.features)):  # small-loop(features: the layout's fold counts, once per fit)
                layout_folds.append(Int(layout.features[f].folds))
    else:
        if feature_fraction < 1:
            raise Error(
                "fit_ordered_grouped: feature_fraction below 1 runs the"
                " instantiation that draws features a level (an internal"
                " bookkeeping fault; please report it)"
            )
    var no_tree_ctr = List[TreeCtrFit]()
    var no_tree_idx = List[DeviceBuffer[DType.uint32]]()
    var fit_loop_t0 = fit_loop_start()
    var traced = trace.enabled  # (`_fold_tag`: a fit without a trace builds no name a fold)
    for iteration in range(n_estimators):
        var tag = String("ordered.") + String(iteration)
        # 1. the learn permutation the structure is searched on
        var learn_p = 0
        if learn_count > 1:
            learn_p = Int(rng.next_uniform_l() % UInt64(learn_count - 1))
        var tree_seed = rng.next_uniform_l()
        var total = total_of[learn_p]
        var n_folds = len(pfolds[learn_p])

        # 2. the fold derivatives of the drawn permutation, laid fold after
        # fold (one launch group a fold; the queue runs a fold's four
        # launches before the next fold rewrites the scratch)
        times.begin(ctx)
        var sw = planes_w[learn_p].copy()
        var sg = planes_g[learn_p].copy()
        for f in range(n_folds):  # driver-loop: over the drawn permutation's folds, a launch group each
            var r = plan.bounds[learn_p][2 * f + 1]
            comptime if pairwise:
                # (lane w1089e) PairLogit over the prefix's pairs: the two
                # search planes at stride `r`, the weight plane by the score
                # function as the Plain fit's (`launch_pair_logit_with`); a
                # prefix of no pair has derivatives 0
                if qe_pairs[learn_p][f].__bool__():
                    if second_order:
                        launch_pair_logit_with[False, True](
                            ctx, qe_pairs[learn_p][f].value(), cursors[learn_p][f],
                            False, der_stats, der_part, False, dummy_mag, False,
                        )
                    else:
                        launch_pair_logit_with[False, False](
                            ctx, qe_pairs[learn_p][f].value(), cursors[learn_p][f],
                            False, der_stats, der_part, False, dummy_mag, False,
                        )
                else:
                    var no_pair_planes = der_stats.create_sub_buffer[DType.float32](0, 2 * r)
                    enqueue_fill(ctx, no_pair_planes, Float32(0.0))
            elif softmax:
                # (lane w1089f) QuerySoftMax over the prefix's groups, the
                # weight plane by the score function as the Plain fit's
                rank_qe[learn_p * max_folds + f][0].fold_planes(
                    ctx, opts.objective, dys[learn_p], cursors[learn_p][f],
                    dws[learn_p], True, r, second_order, der_stats, dummy_mag,
                )
            elif yeti:
                # (lane w1089f) YetiRank over the prefix's groups, one draw
                # of its stream a fold; plane 0 is the pair weights whatever
                # the score function, as the Plain fit's
                launch_yeti_rank_with[False](
                    ctx, yeti_qe[learn_p * max_folds + f][0], cursors[learn_p][f],
                    False, yeti_rand.next_uniform_l(),
                    der_stats, der_part, False, dummy_mag, False,
                )
            else:
                launch_approximate_query_rmse[False](
                    ctx, dys[learn_p], dws[learn_p], True, cursors[learn_p][f],
                    no_indices, False, r, q_off[learn_p], q_sz[learn_p],
                    plan.group_bounds[learn_p][2 * f + 1], mse_der, query_means,
                    qids, der_stats, der_part, False, dummy_mag, False,
                )
            ctx.enqueue_function[_ord_scatter_planes_kernel](
                der_stats.unsafe_ptr(), sw.unsafe_ptr(), sg.unsafe_ptr(),
                Int32(r), Int32(offsets_of[learn_p][f]), grid_dim=(_grid(r), 1, 1),
                block_dim=(ORDERED_BLOCK, 1, 1),
            )
        times.end(ctx, "ord.derivatives")

        # 3. the score noise's sum from the unbootstrapped quality slices,
        # the bootstrap, the two magnitudes; one drain for the three words
        times.begin(ctx)
        var noisy = opts.random_strength != Float32(0.0)
        if noisy:
            ctx.enqueue_function[_ord_std_terms_kernel](
                sw.unsafe_ptr(), sg.unsafe_ptr(), quality[learn_p].unsafe_ptr(),
                terms.unsafe_ptr(), Int32(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
            )
            ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                terms.unsafe_ptr(), Int32(total), d_sums.unsafe_ptr(),
                grid_dim=1, block_dim=256,
            )
        if bootstrap_on:
            enqueue_fill(ctx, draws, Float32(1.0))
            launch_bootstrap(
                ctx, opts.bootstrap_kind, boot_seeds, draws, total,
                opts.bootstrap_param, boot_mags, False, 1,
            )
            ctx.enqueue_function[_ord_bootstrap_apply_kernel](
                sw.unsafe_ptr(), sg.unsafe_ptr(), draws.unsafe_ptr(),
                quality[learn_p].unsafe_ptr(), Int32(total),
                grid_dim=(_grid(total), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
            )
        ctx.enqueue_function[_ord_abs_planes_kernel](
            sw.unsafe_ptr(), sg.unsafe_ptr(), absv.unsafe_ptr(), Int32(total),
            grid_dim=(_grid(total), 1, 1), block_dim=(ORDERED_BLOCK, 1, 1),
        )
        ctx.enqueue_function[deterministic_sum_lanes_kernel[2]](
            absv.unsafe_ptr(), Int32(total), d_sums.unsafe_ptr().unsafe_offset(1),
            grid_dim=1, block_dim=256,
        )
        ctx.enqueue_copy(dst_buf=h_sums, src_buf=d_sums)
        ctx.synchronize()
        var score_std = Float32(0.0)
        if noisy:
            var mult = ordered_model_length_mult(
                n_rows, identical_mul64(Float64(iteration), Float64(opts.learning_rate))
            )
            score_std = Float32(
                mult
                * std_dev_of_sums(Float64(h_sums[0]), Float64(quality_of[learn_p]))
                * Float64(opts.random_strength)
            )
        var m0 = Float64(h_sums[1])
        var m1 = Float64(h_sums[2])
        var scale = Float32(choose_scale(m1 if m1 > m0 else m0, total))
        trace.record_scalar_f32(tag + ".scale", scale)
        trace.record_scalar_f32(tag + ".score_std", score_std)
        # the gradient plane onto the tree's grid before the search
        enqueue_snap_plane(ctx, sg, total, scale)
        times.end(ctx, "ord.scale")

        # 4. the structure, on the drawn permutation's folds
        times.begin(ctx)
        var search_idx = cindexes[index_of[learn_p]].copy()
        var splits: List[TBinarySplit]
        comptime if level_draws:
            var tree_left = List[Bool]()
            if feature_fraction < 1:
                var tree_folds = sample_tree_folds(
                    layout_folds, feature_fraction, feature_random, feature_source
                )
                tree_left = tree_left_out(layout_folds, tree_folds, feature_source)
            splits = fit_oblivious_tree_structure_levels_drawn(
                ctx, layout, n_rows, max_depth, search_idx, sw^, sg^, sm_count,
                scale, opts.score_function, pools[learn_p], trace, times,
                tag + ".structure", no_tree_ctr, 0, no_tree_idx,
                opts.l2_leaf_reg,
                score_std_dev=score_std, seed=tree_seed, one_hot=one_hot,
                folds=pfolds[learn_p], permutation=plan.perms[learn_p],
                permutation_id=learn_p,
                device_plan=device_plan,
                level_rsm=level_rsm, draw_seed=draw_seed, draw_tree=iteration,
                tree_left=tree_left,
            )
        else:
            splits = fit_oblivious_tree_structure_levels(
                ctx, layout, n_rows, max_depth, search_idx, sw^, sg^, sm_count,
                scale, opts.score_function, pools[learn_p], trace, times,
                tag + ".structure", no_tree_ctr, 0, no_tree_idx,
                opts.l2_leaf_reg,
                score_std_dev=score_std, seed=tree_seed, one_hot=one_hot,
                folds=pfolds[learn_p], permutation=plan.perms[learn_p],
                permutation_id=learn_p,
                device_plan=device_plan,
            )
        times.end(ctx, "ord.structure")

        # 5. every row's leaf, each permutation's partition by it (one drain
        # for all of them), then the fold models and the estimation model
        times.begin(ctx)
        for q in range(n_indexes):  # driver-loop: over the fit's indexes (one, or one a permutation)
            if n_indexes > 1 and q == skip_p:
                continue
            if len(splits) == 0:
                enqueue_fill(ctx, bins_of[q], UInt32(0))
            else:
                var leaf_idx = cindexes[q].copy()
                compute_bins_for_model(
                    ctx, layout, splits, len(splits), leaf_idx, n_rows, bins_of[q]
                )
        var n_leaves = 1 << len(splits)
        for p in range(perm_count):  # driver-loop: over the permutations
            if p == skip_p:
                continue
            parts[p].enqueue_sort(
                ctx, bins_of[index_of[p]], dperms[p], n_leaves, part_counts, part_prefix
            )
        ctx.synchronize()
        for p in range(perm_count):  # small-loop(perm_count: permutations, a handful): settle orchestration per permutation
            if p != skip_p:
                parts[p].settle(n_leaves)
        times.end(ctx, "ord.bins")
        # every task of the tree up to its walk's first readback, the walks
        # in lock step, then the applies in task order; the learn loss's drain
        # closes them all (`pend` is held past it)
        times.begin(ctx)
        var pend = List[_OrderedPending[False]]()
        #: a slot's entry in `pend`; -1: no task
        var pend_of = List[Int](length=est_slot + 1, fill=-1)
        for lp in range(learn_count):  # driver-loop: over the (learn permutation, fold) tasks
            for f in range(len(pfolds[lp])):
                var slot = lp * max_folds + f
                var task_pairs = Optional[PairwiseTargetBuffers]()
                var task_yeti = Optional[YetiRankTargetBuffers]()
                var task_seed = UInt64(0)
                comptime if yeti:
                    # a skipped task's draw is taken all the same: the stream
                    # is the one the host column draws
                    task_seed = yeti_rand.next_uniform_l()
                if lp == skip_p:
                    continue
                comptime if pairwise:
                    # (lane w1089e) the task over the estimate prefix's
                    # pairs; a prefix of no pair estimates 0 on every leaf
                    # and moves no cursor: no task
                    if not est_pairs[lp][f].__bool__():
                        continue
                    task_pairs = Optional(est_pairs[lp][f].value().handles())
                elif yeti:
                    task_yeti = Optional(yeti_est[slot][0].handles())
                pend_of[slot] = len(pend)
                pend.append(
                    _ordered_grouped_prepare[pairwise, softmax, yeti](
                        ctx, plan.bounds[lp][2 * f], plan.bounds[lp][2 * f + 1],
                        plan.group_bounds[lp][2 * f], n_leaves, dys[lp], dws[lp],
                        dperms[lp], parts[lp], slots[slot], cursors[lp][f], opts,
                        sm_count, est_pools[slot], arena, est_times, walker_times,
                        q_off[lp], q_sz[lp], mse_der, query_means, qids,
                        inverses[slot], no_indices, rank_est[slot],
                        pair_est=task_pairs^, yeti_est=task_yeti^,
                        yeti_seed=task_seed,
                    )
                )
        var full_task = True
        var full_task_pairs = Optional[PairwiseTargetBuffers]()
        var full_task_yeti = Optional[YetiRankTargetBuffers]()
        var full_task_seed = UInt64(0)
        comptime if pairwise:
            full_task = full_pairs[0].__bool__()
            if full_task:
                full_task_pairs = Optional(full_pairs[0].value().handles())
        elif yeti:
            full_task_yeti = Optional(yeti_est[est_slot][0].handles())
            full_task_seed = yeti_rand.next_uniform_l()
        if full_task:
            pend_of[est_slot] = len(pend)
            pend.append(
                _ordered_grouped_prepare[pairwise, softmax, yeti](
                    ctx, n_rows, n_rows, n_groups, n_leaves, dys[est_p], dws[est_p],
                    dperms[est_p], parts[est_p], slots[est_slot], est_cursor, opts,
                    sm_count, est_pools[est_slot], arena, est_times, walker_times,
                    q_off[est_p], q_sz[est_p], mse_der, query_means, qids,
                    inverses[est_slot], no_indices, rank_est[est_slot],
                    pair_est=full_task_pairs^, yeti_est=full_task_yeti^,
                    yeti_seed=full_task_seed,
                )
            )
        _walk_in_lock_step(ctx, pend)
        # (PairLogit and YetiRank: the leaves' mean taken out first, the Plain
        # fit's `MakeZeroAverage`)
        for lp in range(learn_count):  # driver-loop: over the (learn permutation, fold) tasks
            for f in range(len(pfolds[lp])):
                var slot = lp * max_folds + f
                if pend_of[slot] < 0:
                    continue
                _ordered_estimate_complete[pairwise or yeti](
                    ctx, pend[pend_of[slot]], n_leaves, dperms[lp],
                    bins_of[index_of[lp]], cursors[lp][f], opts, est_pools[slot],
                    trace, _fold_tag(traced, tag, lp, f), est_times,
                    want_leaves=False,
                )
        if full_task:
            _ordered_estimate_complete[pairwise or yeti](
                ctx, pend[pend_of[est_slot]], n_leaves, dperms[est_p],
                bins_of[index_of[est_p]], est_cursor, opts, est_pools[est_slot],
                trace, tag + ".estimation", est_times,
            )
        times.end(ctx, "ord.estimates")

        # 6. the learn loss at the estimation cursor, in the estimation
        # permutation's order; its drain is the tasks' closing one
        times.begin(ctx)
        comptime if pairwise:
            # (lane w1089e) the Plain fit's PairLogit loss: the pairs' value
            # partials folded in fixed order, over the pairs' total weight
            if full_pairs[0].__bool__():
                launch_pair_logit_with[False, False](
                    ctx, full_pairs[0].value(), est_cursor, False,
                    loss_stats, pair_part, True, dummy_mag, False,
                )
                ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                    pair_part.unsafe_ptr(), Int32(pair_fv_blocks), fv.unsafe_ptr(),
                    grid_dim=1, block_dim=256,
                )
                ctx.enqueue_copy(dst_buf=h_fv, src_buf=fv)
                ctx.synchronize()
                losses.append(-Float64(h_fv[0]) / pair_norm)
            else:
                # (no pair in the pool, so none in a prefix: no task to close)
                losses.append(Float64(0.0))
        elif softmax:
            # (lane w1089f) the Plain fit's QuerySoftMax loss, over the
            # estimation permutation's groups
            rank_est[est_slot][0].metric_state.metric(
                ctx, dys[est_p], est_cursor, n_rows, fv, opts.objective, dws[est_p], True
            )
            ctx.enqueue_copy(dst_buf=h_fv, src_buf=fv)
            ctx.synchronize()
            losses.append(ranking_loss(opts.objective, Float64(h_fv[0])))
        elif yeti:
            # YetiRank's value is 0 whatever the cursor (the Plain fit's): no
            # launch; the drain is the tasks'
            ctx.synchronize()
            losses.append(-Float64(Float32(0.0)) / Float64(n_rows))
        else:
            launch_approximate_query_rmse[False](
                ctx, dys[est_p], dws[est_p], True, est_cursor, no_indices, False,
                n_rows, q_off[est_p], q_sz[est_p], n_groups, mse_der, query_means,
                qids, loss_stats, der_part, True, dummy_mag, False,
            )
            ctx.enqueue_function[deterministic_sum_lanes_kernel[1]](
                der_part.unsafe_ptr(), Int32(fv_blocks), fv.unsafe_ptr(),
                grid_dim=1, block_dim=256,
            )
            ctx.enqueue_copy(dst_buf=h_fv, src_buf=fv)
            ctx.synchronize()
            losses.append(-Float64(h_fv[0]) / Float64(n_rows))
        # the tree the model keeps: the estimation task's leaves, already
        # `leaf * learning_rate` (rescaled on the device); 0 without a task
        var structure = TObliviousTreeStructure()
        structure.splits = splits^
        var weak = TObliviousTreeModel(structure^)
        if full_task:
            weak.leaf_values = _ordered_device_leaves(est_pools[est_slot], n_leaves)
        else:
            weak.leaf_values = List[Float32](length=n_leaves, fill=Float32(0.0))
        model.add_weak_model(weak^)
        _ = pend^
        trace.record_device(ctx, tag + ".estimation_cursor", est_cursor)
        times.end(ctx, "ord.learn_loss")
        # the held-out cursor, its loss, the detector
        if has_test:
            _apply_last_tree_to_test(
                ctx, model, layout, test, 1, opts.learning_rate
            )
            var t_loss = _test_loss(
                ctx, test, opts.objective, 0, opts.kernel_alpha,
                opts.logloss_border, 1,
            )
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                stopped_early = True
                break
    ctx.synchronize()
    var fit_loop = fit_loop_stop(fit_loop_t0, len(losses))
    times.report("ordered boosting over query groups")
    est_times.report("ordered estimation tasks")
    walker_times.report("ordered estimate_and_apply internals")
    # every buffer a queued launch read, held past the last tree's drain
    _ = dperms^
    _ = dys^
    _ = dws^
    _ = q_off^
    _ = q_sz^
    _ = quality^
    _ = cursors^
    _ = planes_w^
    _ = planes_g^
    _ = pools^
    _ = est_cursor^
    _ = mse_der^
    _ = query_means^
    _ = qids^
    _ = inverses^
    _ = no_indices^
    _ = der_stats^
    _ = der_part^
    _ = pair_part^
    _ = qe_pairs^
    _ = est_pairs^
    _ = full_pairs^
    _ = rank_qe^
    _ = rank_est^
    _ = yeti_qe^
    _ = yeti_est^
    _ = dummy_mag^
    _ = terms^
    _ = draws^
    _ = absv^
    _ = d_sums^
    _ = h_sums^
    _ = boot_seeds^
    _ = boot_mags^
    _ = bins_of^
    _ = len(cindexes)
    _ = slots^
    _ = est_pools^
    _ = parts^
    _ = part_counts^
    _ = part_prefix^
    _ = fv^
    _ = h_fv^
    _ = loss_stats^
    _ = arena^
    var best = 0
    if has_test:
        best = detector.best_iteration
    else:
        for i in range(1, len(losses)):  # small-loop(losses: one value per tree, already read): the best-iteration argmin
            if losses[i] < losses[best]:
                best = i
    return OrderedFitOutput(losses^, test_losses^, best, stopped_early, fit_loop^)
