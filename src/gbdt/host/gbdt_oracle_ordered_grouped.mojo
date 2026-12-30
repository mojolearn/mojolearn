# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""ORDERED BOOSTING OVER QUERY GROUPS ON THE HOST (lane w1089d, 2026-12-28):
`gbdt/methods/ordered_grouped.mojo::fit_ordered_grouped` restated for the CPU
column, statement for statement, as `gbdt_oracle_ordered.mojo` restates the
ungrouped Ordered fit. The loss is QueryRMSE, or (lane w1089e, the fit's
`pairwise` instantiation) PairLogit: a prefix's derivatives and leaf estimates
read the prefix's pairs (`gbdt/data/ordered_group_plan.mojo`
`ordered_group_pairs`, the caller's; `_prefix_pair_groups_host`, generated
ones: the pairs of the prefix's groups, whole) where
QueryRMSE's read its grouping. Or (lane w1089f, the `softmax` instantiation)
QuerySoftMax: a grouped ranking workspace a prefix (`HostRankingFit`), over the
prefix's groups. Or (lane w1089f, the `yeti` instantiation) YetiRank: a task
table a prefix, and one draw of the loss's stream a fold's derivatives and a
leaf task, in the device's order.

HOST ONLY. Nothing here imports `max.gpu`, a `DeviceContext` or a module that
defines a kernel.

THE FIT is the ungrouped Ordered fit's eight steps (`gbdt_ordered_host_fit`)
over the plan of `gbdt/data/ordered_group_plan.mojo` (THE RULE there: the
permutations move whole groups, and each permutation's folds end at group
ends, so the permutations have different fold boundaries when the groups have
different sizes):

  * every permutation has its own fold layout (boundaries, offsets, total),
    and a tree is searched over the layout of the permutation it draws;
  * a fold's derivatives are the grouped loss's over the fold's prefix of the
    permutation's rows, which holds whole groups (`query_rmse_search_pass`
    over the prefix: the row's weight, and `w * (residual - its group's
    weighted mean residual)` at the fold cursor);
  * a (learn permutation, fold) leaf task and the estimation task run the
    grouped loss's own leaf estimator over the task's prefix and its groups
    (`_estimate_leaves_for_loss` with the prefix's group sizes);
  * the score noise's sum, the bootstrap, the magnitudes and the histogram
    scale are the ungrouped fit's statements over the drawn permutation's
    layout, folded by `_deterministic_sum_lanes` (the device's
    `deterministic_sum_lanes_kernel`), and the std dev and the scale are the
    host expressions (`std_dev_of_sums`, `choose_scale`) on both columns;
  * the learn loss is the grouped loss at the estimation cursor in the
    estimation permutation's order; the held-out loss the Plain grouped
    fit's (`GroupedTestLoss`).

Numeric, one-hot and (lane w1089g) categorical features, the last with one
compressed index a permutation (`gbdt_ctr_host_prelude` over the plan's own
group permutations), as the device fit's; feature combinations are refused by
the caller (`mojolearn_gbdt_host_run.mojo`).
"""

from checks.fixed_point import choose_scale
from checks.numerics import identical_mul64
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_predict_chunk
from gbdt.data.ordered_group_plan import (
    OrderedGroupPairs,
    ordered_group_pairs,
    ordered_group_plan,
)
from gbdt.data.pairs import IDN_PAIRLOGIT_GROUP, PairList, generate_pairs, order_pairs_by_winner
from gbdt.host.gbdt_oracle_pair import (
    HostPairs,
    host_pair_groups,
    host_pairs,
    pair_logit_search_pass,
    pair_logit_value,
)
from gbdt.data.ordered_plan import (
    ORDERED_BOOTSTRAP_SALT,
    ORDERED_STREAM_SALT,
    ordered_model_length_mult,
)
from gbdt.data.permutation import TRandom
from gbdt.gpu_data.compressed_index_builder import build_layout
from gbdt.gpu_data.feature_blocks import blocks_for
from gbdt.host.gbdt_oracle import (
    GBDT_MSE_BLOCK,
    GbdtHostGrid,
    GbdtHostModel,
    GbdtHostParams,
    GbdtIntPtr,
    _binarize_columns,
    _deterministic_sum_lanes,
    _gather_rows,
    _gbdt_units,
    _sample_tree_folds,
    _snap_plane,
    gbdt_bootstrap_seeds,
    gbdt_host_grid,
    gbdt_host_model_text,
)
from gbdt.host.gbdt_oracle_ctr import (
    gbdt_ctr_host_model_text_of,
    gbdt_ctr_host_prelude,
)
from gbdt.host.gbdt_oracle_losses import (
    GBDT_OBJ_PAIR_LOGIT,
    GBDT_OBJ_QUERY_RMSE,
    GBDT_OBJ_YETI_RANK,
    GbdtHostLoss,
    GroupedTestLoss,
    _estimate_leaves_for_loss,
    _zero_average_host,
)
from gbdt.host.gbdt_oracle_yeti import yeti_rank_search_pass
from gbdt.data.yeti_rank_tasks import YetiRankTasks, yeti_rank_tasks
from gbdt.host.gbdt_oracle_ordered import (
    GbdtOrderedHostEval,
    GbdtOrderedHostFit,
    GbdtOrderedHostOptions,
    _OrdSplit,
    _PwHelper,
    _add_tree_values,
    _int_log2_floor_ceil,
    _ord_apply_leaves,
    _ord_boot_abs,
    _ord_counting_sort,
    _ord_noise_terms,
    _ord_prefix_gather,
    _ord_widen_perm,
    _ordered_bootstrap_draws,
    _ordered_leaf_bins,
    _ordered_tree_structure_levels,
    _ordered_tree_structure_levels_drawn,
)
from gbdt.host.gbdt_oracle_query import query_rmse_search_pass, query_rmse_value
from gbdt.host.gbdt_oracle_rmse import gbdt_text_with_bias
from gbdt.host.gbdt_oracle_tree_ctr import GbdtTreeCtrHost, _u32_ptr
from gbdt.host.ranking_fit import HostRankingFit, check_host_rank_targets
from gbdt.targets.ranking_options import OBJECTIVE_QUERY_SOFTMAX, ranking_loss
from gbdt.methods.cursor_rescale import rescaled_leaf
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import tree_left_out
from gbdt.methods.random_score_bodies import std_dev_of_sums
from gbdt.models.combination_map import TCombinationCtrs
from gbdt.models.ctr_value_table import TCtrValueTable
from gbdt.overfitting_detector.overfitting_detector import make_overfitting_detector

def _grouped_scatter_planes(
    stats: List[Float32],
    size: Int,
    offset: Int,
    permutation: List[Int],
    mut sw: List[Float32],
    mut sg: List[Float32],
    mut doc_ids: List[Int],
):
    """`_ord_scatter_planes_kernel` and the fold's row ids: position `i` of
    the fold's prefix files its row and the two planes the grouped loss wrote
    at stride `size` (`stats[i]` the weight, `stats[size + i]` the weighted
    derivative). One device thread a position, the positions in
    `_gbdt_units` contiguous ranges."""
    var units = _gbdt_units(size, 4 * size)
    var chunk = host_predict_chunk(size, units)
    var stats_p = rebind[HostF32Ptr](stats.unsafe_ptr())
    var perm_p = rebind[GbdtIntPtr](permutation.unsafe_ptr())
    var sw_p = rebind[HostF32Ptr](sw.unsafe_ptr())
    var sg_p = rebind[HostF32Ptr](sg.unsafe_ptr())
    var doc_p = rebind[GbdtIntPtr](doc_ids.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm size, imm offset, imm stats_p, imm perm_p, imm sw_p, imm sg_p, imm doc_p}:
        for i in range(unit * chunk, min(size, (unit + 1) * chunk)):
            doc_p[unsafe_offset=offset + i] = perm_p[unsafe_offset=i]
            sw_p[unsafe_offset=offset + i] = stats_p[unsafe_offset=i]
            sg_p[unsafe_offset=offset + i] = stats_p[unsafe_offset=size + i]

    host_parallelize(rows, units)
    _ = len(stats)
    _ = len(permutation)
    _ = len(sw)
    _ = len(sg)
    _ = len(doc_ids)


def _prefix_pairs_host(
    laid: OrderedGroupPairs, count: Int, rows: Int
) raises -> Optional[HostPairs]:
    """(lane w1089e) `ordered_grouped.mojo::_prefix_pairs`: the pairs of one
    prefix of a permutation (its first `rows` positions and the first `count`
    pairs of the permutation's laid list), None for a prefix whose groups
    hold no pair. Once per fit a prefix."""
    if count < 1 or rows < 1:
        return Optional[HostPairs]()
    return Optional(
        host_pairs(
            laid.head_winners(count), laid.head_losers(count),
            laid.head_weights(count), rows,
        )
    )


def _prefix_pair_groups_host(
    sizes: List[UInt32], groups: Int, rows: Int, targets: List[Float32], weights: List[Float32], whole: Bool = False
) raises -> Optional[HostPairs]:
    """(lane w1179) `ordered_grouped.mojo::_prefix_pair_groups`: the GENERATED
    pairs of one prefix's groups on the group layout (`host_pair_groups`), from
    the permutation's targets and sample weights (empty: unit) in its own
    order; None for a prefix whose groups hold no pair. Once per fit a
    prefix."""
    if groups < 1 or rows < 1:
        return Optional[HostPairs]()
    var head = List[UInt32](capacity=groups)
    for g in range(groups):  # driver-loop: over one prefix's groups, once per fit
        head.append(sizes[g])
    var made = host_pair_groups(head, targets, weights, rows, whole)
    if not (made.total_weight() > 0.0):
        return Optional[HostPairs]()
    return Optional(made^)


def _prefix_yeti_tasks(
    sizes: List[UInt32], groups: Int, rows: Int
) raises -> Optional[YetiRankTasks]:
    """(lane w1089f) YetiRank's task table of one prefix of a permutation: its
    first `groups` groups (`sizes`, in the permutation's order), which hold
    its first `rows` positions. Once per fit a prefix."""
    var head = List[UInt32](capacity=groups)
    for g in range(groups):  # driver-loop: over one prefix's groups, once per fit
        head.append(sizes[g])
    return Optional(yeti_rank_tasks(head, rows))


@no_inline
def _ordered_grouped_task_host[
    # (lane w1089f) QuerySoftMax: the prefix's workspace (`rank`) writes the
    # two planes at the gathered cursor, which the estimator takes (the device
    # task's `softmax`). The `False` one reads no word of it
    softmax: Bool = False,
    # (lane w1089g) PairLogit and YetiRank: the leaves' mean is taken out
    # (`MakeZeroAverage`), which the device's task does for these two losses
    # (`_ordered_estimate_complete`'s `zero_mean`). The fit's own
    # instantiation says so: a QueryRMSE task asks nothing
    zero_mean: Bool = False,
](
    loss: GbdtHostLoss,
    estimate_size: Int,
    apply_size: Int,
    n_leaves: Int,
    y: List[Float32],
    permutation: List[Int],
    bins: List[Int],
    mut cursor: List[Float32],
    rate: Float32,
    l2: Float32,
    weights: List[Float32],
    group_sizes: List[Int],
    mut rank: Optional[HostRankingFit],
    # (lane w1089e) PairLogit: the prefix's pairs, as positions of the prefix
    # (the device task's `pair_est`); None for QueryRMSE
    pairs: Optional[HostPairs] = None,
    # (lane w1089f) YetiRank: the prefix's task table and the seed of the
    # task's evaluation stream (the device task's `yeti_est`, `yeti_seed`)
    yeti_tasks: Optional[YetiRankTasks] = None,
    yeti_seed: UInt64 = UInt64(0),
) raises -> List[Float32]:
    """One estimation task of `gbdt/methods/ordered_grouped.mojo`
    (`_ordered_grouped_prepare` to `_ordered_estimate_complete`):
    `gbdt_oracle_ordered.mojo::_ordered_task_host`'s statements (the prefix
    gather in permutation order, the stable counting sort, the estimator at
    the cursor, the apply over `[0, apply_size)`) with the grouped loss's
    estimator over the prefix's groups (`group_sizes`: the groups of the
    first `estimate_size` rows of the permutation, in its order)."""
    if estimate_size < 1 or estimate_size > apply_size:
        raise Error("ordered estimation requires 0 < prefix <= cursor size")
    var gy = List[Float32](length=estimate_size, fill=Float32(0.0))
    var has_w = len(weights) > 0
    var gw = List[Float32]()
    if has_w:
        gw = List[Float32](length=estimate_size, fill=Float32(0.0))
    var gc = List[Float32](length=estimate_size, fill=Float32(0.0))
    var gb = List[Int](length=estimate_size, fill=0)
    _ord_prefix_gather(y, weights, has_w, permutation, bins, cursor, estimate_size, gy, gw, gc, gb)
    var sizes = List[Int](length=n_leaves, fill=0)
    var offsets = List[Int](length=n_leaves, fill=0)
    var row_index = List[Int](length=estimate_size, fill=0)
    _ord_counting_sort(gb, estimate_size, n_leaves, sizes, offsets, row_index)
    var leaves: List[Float32]
    comptime if softmax:
        rank.value().derivatives(loss.objective, gy, gc, gw)
        leaves = _estimate_leaves_for_loss(
            loss, gy, gc, row_index, offsets, sizes, estimate_size, l2,
            group_sizes, weights=gw, rank=rank,
        )
    else:
        leaves = _estimate_leaves_for_loss(
            loss, gy, gc, row_index, offsets, sizes, estimate_size, l2,
            group_sizes, pairs, yeti_tasks, yeti_seed, gw,
        )
        comptime if zero_mean:
            _zero_average_host(leaves)
    _ord_apply_leaves(leaves, bins, permutation, rate, apply_size, cursor)
    _ = len(weights)
    return leaves^


def gbdt_ordered_grouped_host_fit[
    # rsm below 1 (and feature_fraction below 1): every tree's structure
    # search in its instantiation that draws features a level, as
    # `gbdt_ordered_host_fit`'s. The `False` one passes its trees' searches
    # no word of the draw.
    level_draws: Bool = False,
    # (lane w1089e) PairLogit: the device fit's `pairwise` instantiation
    # (`fit_ordered_grouped`), statement for statement. The `False` one is
    # the QueryRMSE fit as it was.
    pairwise: Bool = False,
    # (lane w1089f) QuerySoftMax: the device fit's `softmax` instantiation,
    # statement for statement
    softmax: Bool = False,
    # (lane w1089f) YetiRank: the device fit's `yeti` instantiation,
    # statement for statement
    yeti: Bool = False,
](
    x_colmajor: List[Float32],
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    params: GbdtHostParams,
    loss: GbdtHostLoss,
    opts: GbdtOrderedHostOptions,
    eval: GbdtOrderedHostEval,
    flags: List[UInt32],
    weights: List[Float32],
    group_sizes: List[Int],
    eval_group_sizes: List[Int],
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = UInt64(0),
    feature_fraction: Float64 = 1.0,
    # (lane w1089e) the caller's pairs as original rows (empty: generated
    # from the groups and grades, as `train` does); read by the `pairwise`
    # instantiation only
    pair_winners: List[UInt32] = List[UInt32](),
    pair_losers: List[UInt32] = List[UInt32](),
    pair_weights: List[Float32] = List[Float32](),
) raises -> GbdtOrderedHostFit:
    """Train `params.n_estimators` trees by Ordered boosting over the query
    groups `group_sizes` (the module note) and return what
    `gbdt_ordered_host_fit` returns. `eval.n_rows == 0` is no held-out set;
    with one, `eval_group_sizes` are its queries."""
    var has_w = len(weights) > 0
    if has_w and len(weights) != n_rows:
        raise Error(
            "ordered boosting: " + String(len(weights)) + " row weights for "
            + String(n_rows) + " rows"
        )
    comptime if pairwise:
        if loss.objective != GBDT_OBJ_PAIR_LOGIT:
            raise Error(
                "gbdt_ordered_grouped_host_fit: the pairwise Ordered fit was"
                " taken for another loss (an internal bookkeeping fault;"
                " please report it)"
            )
    elif softmax:
        if loss.objective != OBJECTIVE_QUERY_SOFTMAX or eval.n_rows > 0:
            raise Error(
                "gbdt_ordered_grouped_host_fit: the QuerySoftMax Ordered fit"
                " was taken for another loss, or with held-out rows (an"
                " internal bookkeeping fault; please report it)"
            )
        # the pool's targets and weights, checked whole (`train`'s refusals)
        check_host_rank_targets[True](y, weights)
    elif yeti:
        if loss.objective != GBDT_OBJ_YETI_RANK:
            raise Error(
                "gbdt_ordered_grouped_host_fit: the YetiRank Ordered fit was"
                " taken for another loss (an internal bookkeeping fault;"
                " please report it)"
            )
    else:
        if loss.objective != GBDT_OBJ_QUERY_RMSE:
            raise Error(
                "gbdt_ordered_grouped_host_fit: the Ordered fit over query groups"
                " was taken for another loss (an internal bookkeeping fault;"
                " please report it)"
            )
    var max_depth = params.max_depth
    if params.n_estimators < 1 or max_depth < 1 or max_depth > 16:
        raise Error("ordered boosting needs iterations >= 1 and depth 1..16")
    var n = n_rows
    # ---- the plan: the group permutations and each one's folds ----
    var plan = ordered_group_plan(
        group_sizes, n, opts.permutation_count, params.random_seed,
        opts.fold_len_multiplier, opts.min_fold_size,
    )
    var perm_count = len(plan.perms)
    var est_p = perm_count - 1
    var learn_count = est_p if est_p > 0 else 1
    # the permutations a tree may be searched on: the draw never names the last
    # learn permutation of several, so nothing reads its fold cursors and its
    # tasks are not run (the device fit's rule)
    var searched_count = learn_count - 1 if learn_count > 1 else 1

    # ---- the grid, the layout, the binarize, the helpers
    # (`gbdt_ordered_host_fit`'s step 1; one compressed index) ----
    var cat_on = len(flags) != 0
    var n_cols = n_features
    var grid = GbdtHostGrid(List[List[Float32]](), List[Int](), List[Int]())
    var pidx = List[List[UInt32]]()
    var test_cindex = List[UInt32]()
    var cat_one_hot = List[Bool]()
    var cat_tables = List[TCtrValueTable]()
    var cat_tree_state = List[GbdtTreeCtrHost]()
    var ctr_columns = 0
    if cat_on:
        # (lane w1089g) the statistics over the plan's own group permutations,
        # one compressed index each (one for all of them without a statistic
        # that reads the target); the estimation permutation is the last
        var shape = gbdt_ctr_host_prelude(
            x_colmajor, y, n_rows, n_features, params, flags,
            opts.permutation_count, -1, 1,
            eval.x_colmajor, eval.n_rows, 1, grid, pidx,
            test_cindex, cat_one_hot, cat_tables, cat_tree_state, List[GbdtHostGrid](),
            group_sizes, grouped_permutations=True,
        )
        n_cols = shape.n_columns
        ctr_columns = shape.ctr_column_count
    else:
        grid = gbdt_host_grid(
            x_colmajor, n_rows, n_features, params.border_count,
            params.border_build_max_samples, params.random_seed,
            params.nan_mode, params.border_type,
        )
    var layout = build_layout(grid.fold_counts, cat_one_hot)
    if not cat_on:
        pidx.append(
            _binarize_columns(x_colmajor, n_rows, n_features, grid, layout)
        )
    # which index a permutation reads: its own, or the one there is (the device
    # fit's `index_of`)
    var n_indexes = len(pidx)
    if n_indexes != 1 and n_indexes != perm_count:
        raise Error(
            "gbdt_ordered_grouped_host_fit: " + String(n_indexes) + " compressed"
            " indexes for " + String(perm_count) + " permutations (an internal"
            " bookkeeping fault; please report it)"
        )
    var index_of = List[Int]()
    for p in range(perm_count):  # small-loop(perm_count: permutations, a handful)
        index_of.append(p if n_indexes > 1 else 0)
    var blocks = blocks_for(layout, n_rows)
    var helpers = List[_PwHelper]()
    for b in range(len(blocks)):  # driver-loop: over the policy blocks of the layout
        ref blk = blocks[b]
        var gids = List[Int]()
        var offs = List[Int]()
        var firsts = List[Int]()
        var folds = List[Int]()
        var hist_line = 0
        for k in range(blk.count()):  # driver-loop: over one block's features
            var f = blk.feature_ids[k]
            gids.append(f)
            offs.append(Int(layout.features[f].offset) * n_rows)
            firsts.append(Int(blk.fold_offset[k]))
            folds.append(Int(blk.folds[k]))
            hist_line += Int(blk.folds[k])
        helpers.append(_PwHelper(
            blk.policy, gids^, offs^, firsts^, folds^, hist_line, List[Float32](),
            List[Int](), List[Bool](),
        ))
    var feat_offset = List[Int](length=n_cols, fill=0)
    var feat_shift = List[UInt32](length=n_cols, fill=UInt32(0))
    var feat_mask = List[UInt32](length=n_cols, fill=UInt32(0))
    for f in range(n_cols):  # driver-loop: over the layout's features
        feat_offset[f] = Int(layout.features[f].offset) * n_rows
        feat_shift[f] = layout.features[f].shift
        feat_mask[f] = layout.features[f].mask

    # ---- each permutation's rows, targets and weights in its order, and
    # each learn permutation's fold layout ----
    var perms = List[List[Int]]()
    var py = List[List[Float32]]()
    var pw = List[List[Float32]]()
    for p in range(perm_count):  # driver-loop: over the permutations, each one's positions across the tasks
        var one = List[Int](length=n, fill=0)
        _ord_widen_perm(plan.perms[p], one)
        var one_y = List[Float32](length=n, fill=Float32(0.0))
        _gather_rows(y, one, n, one_y)
        var one_w = List[Float32]()
        if has_w:
            one_w = List[Float32](length=n, fill=Float32(0.0))
            _gather_rows(weights, one, n, one_w)
        perms.append(one^)
        py.append(one_y^)
        pw.append(one_w^)
    #: per learn permutation: the fold offsets, the laid total, the searcher's
    #: part bounds, the quality positions, and the groups' sizes of each fold
    #: boundary's prefix (`prefix_sizes[lp][k]`, `k` an index of its bounds)
    var offsets_of = List[List[Int]]()
    var total_of = List[Int]()
    var part_bounds_of = List[List[Int]]()
    var quality_of = List[Int]()
    var prefix_sizes = List[List[List[Int]]]()
    var cursors = List[List[List[Float32]]]()
    for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
        ref bounds = plan.bounds[lp]
        var n_folds = len(bounds) // 2
        if _int_log2_floor_ceil(2 * n_folds) + max_depth >= 32:
            raise Error("1 << (FoldBits + maxDepth) does not fit a ui32 bin")
        var offsets = List[Int]()
        var part_bounds = List[Int]()
        part_bounds.append(0)
        var total = 0
        var quality_count = 0
        var per = List[List[Float32]]()
        var sizes_at = List[List[Int]]()
        for f in range(n_folds):
            var est_right = bounds[2 * f]
            var qe_right = bounds[2 * f + 1]
            offsets.append(total)
            total += qe_right
            if qe_right > est_right:
                quality_count += qe_right - est_right
            part_bounds.append(part_bounds[len(part_bounds) - 1] + est_right)
            part_bounds.append(part_bounds[len(part_bounds) - 1] + (qe_right - est_right))
            per.append(List[Float32](length=qe_right, fill=Float32(0.0)))
        for k in range(len(bounds)):
            var groups = plan.group_bounds[lp][k]
            var head = List[Int](capacity=groups)
            for g in range(groups):  # driver-loop: over the groups of one boundary's prefix (a copy of their sizes)
                head.append(plan.sizes[lp][g])
            sizes_at.append(head^)
        offsets_of.append(offsets^)
        total_of.append(total)
        part_bounds_of.append(part_bounds^)
        quality_of.append(quality_count)
        prefix_sizes.append(sizes_at^)
        cursors.append(per^)
    var est_cursor = List[Float32](length=n, fill=Float32(0.0))

    # ---- (lane w1089e) PairLogit: each prefix's pairs, the device fit's
    # three sets (`fit_ordered_grouped`): per learn permutation and fold the
    # pairs of `[0, quality right)` and of `[0, estimate right)`, and the
    # estimation permutation's, every pair. The pool's pairs are generated
    # from the groups and grades unless the caller gave them, and put in the
    # fit's own order, as `train` does (`gbdt/data/pairs.mojo`). Built by the
    # `pairwise` instantiation only, once per fit; empty lists otherwise. ----
    var qe_pairs = List[List[Optional[HostPairs]]]()
    var est_pairs = List[List[Optional[HostPairs]]]()
    var full_pairs = List[Optional[HostPairs]]()
    var pair_norm = Float64(n)
    comptime if pairwise:
        var sizes_u32 = List[UInt32](capacity=len(group_sizes))
        for g in range(len(group_sizes)):  # driver-loop: over the groups (their sizes as the pair generator's words, once per fit)
            sizes_u32.append(UInt32(group_sizes[g]))
        # (lane w1179) generated pairs under the device's group layout
        # (`IDN_PAIRLOGIT_GROUP`): each prefix's groups from its own grades,
        # no pair list; the pool's refusals first, in its own group order
        var generated = IDN_PAIRLOGIT_GROUP and len(pair_winners) == 0
        if generated:
            _ = host_pair_groups(sizes_u32, y, weights, n)
            full_pairs.append(
                _prefix_pair_groups_host(plan.sizes_u32[est_p], len(sizes_u32), n, py[est_p], pw[est_p], True)
            )
            for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
                var qe_row = List[Optional[HostPairs]]()
                var est_row = List[Optional[HostPairs]]()
                for f in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
                    qe_row.append(
                        _prefix_pair_groups_host(
                            plan.sizes_u32[lp], plan.group_bounds[lp][2 * f + 1],
                            plan.bounds[lp][2 * f + 1], py[lp], pw[lp],
                        )
                    )
                    est_row.append(
                        _prefix_pair_groups_host(
                            plan.sizes_u32[lp], plan.group_bounds[lp][2 * f],
                            plan.bounds[lp][2 * f], py[lp], pw[lp],
                        )
                    )
                qe_pairs.append(qe_row^)
                est_pairs.append(est_row^)
        var pool_pairs = PairList(List[UInt32](), List[UInt32](), List[Float32]())
        if generated:
            pass
        elif len(pair_winners) > 0:
            pool_pairs = order_pairs_by_winner(
                PairList(pair_winners.copy(), pair_losers.copy(), pair_weights.copy()),
                sizes_u32, n,
            )
        else:
            pool_pairs = order_pairs_by_winner(
                generate_pairs(sizes_u32, y, weights), sizes_u32, n
            )
        for lp in range(0 if generated else learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
            var laid = ordered_group_pairs(
                plan, lp, n, pool_pairs.winners, pool_pairs.losers, pool_pairs.weights
            )
            var qe_row = List[Optional[HostPairs]]()
            var est_row = List[Optional[HostPairs]]()
            for f in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
                qe_row.append(
                    _prefix_pairs_host(
                        laid, laid.below[plan.group_bounds[lp][2 * f + 1]],
                        plan.bounds[lp][2 * f + 1],
                    )
                )
                est_row.append(
                    _prefix_pairs_host(
                        laid, laid.below[plan.group_bounds[lp][2 * f]],
                        plan.bounds[lp][2 * f],
                    )
                )
            qe_pairs.append(qe_row^)
            est_pairs.append(est_row^)
        if not generated:
            var laid_est = ordered_group_pairs(
                plan, est_p, n, pool_pairs.winners, pool_pairs.losers, pool_pairs.weights
            )
            full_pairs.append(_prefix_pairs_host(laid_est, len(laid_est.winners), n))
        if full_pairs[0].__bool__():
            pair_norm = full_pairs[0].value().total_weight()

    # ---- (lane w1089f) QuerySoftMax: a workspace a prefix, the device fit's
    # two lists: `rank_qe[lp][f]` the fold's quality prefix, `rank_est[lp][f]`
    # its estimate prefix, and `rank_full[0]` every row of the estimation
    # permutation. None in every other instantiation (one slot a task, never
    # read). ----
    var rank_qe = List[List[Optional[HostRankingFit]]]()
    var rank_est = List[List[Optional[HostRankingFit]]]()
    var rank_full = List[Optional[HostRankingFit]]()
    #: the quality prefixes' targets and weights (the workspace and YetiRank's
    #: tables take one a prefix row; empty weights: unit), once per fit
    var rank_y = List[List[List[Float32]]]()
    var rank_w = List[List[List[Float32]]]()
    # YetiRank's task tables, the same three sets, and its one draw stream
    # (the Plain fit's: `gbdt_oracle_losses.mojo`); None and never drawn in
    # every other instantiation
    var yeti_qe = List[List[Optional[YetiRankTasks]]]()
    var yeti_est = List[List[Optional[YetiRankTasks]]]()
    var yeti_full = List[Optional[YetiRankTasks]]()
    var yeti_rand = TRandom(params.random_seed ^ UInt64(0x5945544952414E4B))
    comptime if yeti:
        for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
            var yeti_qe_row = List[Optional[YetiRankTasks]]()
            var yeti_est_row = List[Optional[YetiRankTasks]]()
            for f in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
                yeti_qe_row.append(
                    _prefix_yeti_tasks(
                        plan.sizes_u32[lp], plan.group_bounds[lp][2 * f + 1],
                        plan.bounds[lp][2 * f + 1],
                    )
                )
                yeti_est_row.append(
                    _prefix_yeti_tasks(
                        plan.sizes_u32[lp], plan.group_bounds[lp][2 * f],
                        plan.bounds[lp][2 * f],
                    )
                )
            yeti_qe.append(yeti_qe_row^)
            yeti_est.append(yeti_est_row^)
        yeti_full.append(
            _prefix_yeti_tasks(plan.sizes_u32[est_p], len(plan.sizes_u32[est_p]), n)
        )
    for lp in range(learn_count):  # driver-loop: over the learn permutations and their folds, once per fit
        var rank_qe_row = List[Optional[HostRankingFit]]()
        var rank_est_row = List[Optional[HostRankingFit]]()
        comptime if softmax or yeti:
            var rank_y_row = List[List[Float32]]()
            var rank_w_row = List[List[Float32]]()
            for f in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
                var rows = plan.bounds[lp][2 * f + 1]
                var head_y = List[Float32](length=rows, fill=Float32(0.0))
                _gather_rows(y, perms[lp], rows, head_y)
                var head_w = List[Float32]()
                if has_w:
                    head_w = List[Float32](length=rows, fill=Float32(0.0))
                    _gather_rows(weights, perms[lp], rows, head_w)
                rank_y_row.append(head_y^)
                rank_w_row.append(head_w^)
            rank_y.append(rank_y_row^)
            rank_w.append(rank_w_row^)
        for f in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
            comptime if softmax:
                rank_qe_row.append(
                    Optional(HostRankingFit(prefix_sizes[lp][2 * f + 1], plan.bounds[lp][2 * f + 1]))
                )
                rank_est_row.append(
                    Optional(HostRankingFit(prefix_sizes[lp][2 * f], plan.bounds[lp][2 * f]))
                )
            else:
                rank_qe_row.append(Optional[HostRankingFit]())
                rank_est_row.append(Optional[HostRankingFit]())
        rank_qe.append(rank_qe_row^)
        rank_est.append(rank_est_row^)
    comptime if softmax:
        rank_full.append(Optional(HostRankingFit(plan.sizes[est_p], n)))
    else:
        rank_full.append(Optional[HostRankingFit]())

    var bootstrap_on = opts.bootstrap_kind >= 0
    var seeds = List[UInt64]()
    if bootstrap_on:
        seeds = gbdt_bootstrap_seeds(params.random_seed ^ ORDERED_BOOTSTRAP_SALT)
    # ---- the held-out rows, their cursor, their loss, the detector ----
    var has_test = eval.n_rows > 0
    var n_eval = eval.n_rows if has_test else 1
    if has_test and not cat_on:
        test_cindex = _binarize_columns(eval.x_colmajor, n_eval, n_features, grid, layout)
    var test_feat_offset = List[Int](length=n_cols, fill=0)
    for f in range(n_cols):  # driver-loop: over the layout's features
        test_feat_offset[f] = Int(layout.features[f].offset) * n_eval
    var test_bins = List[Int](length=n_eval, fill=0)
    var test_cursor = List[Float32](length=n_eval, fill=Float32(0.0))
    var test_loss = List[GroupedTestLoss]()
    if has_test:
        # (lane w1089h) under eval_metric='PFound' that metric, as the device's
        # held-out arm (`make_test_arm`)
        test_loss.append(GroupedTestLoss(loss.objective, eval_group_sizes, eval.y, pfound=eval.pfound))
    var detector = make_overfitting_detector(
        eval.od_type, False, eval.od_pvalue, eval.od_wait, has_test
    )
    var test_losses = List[Float64]()
    var stopped_early = False
    var rng = TRandom(params.random_seed ^ ORDERED_STREAM_SALT)
    var lr = params.learning_rate
    var l2 = params.l2_leaf_reg

    var tree_split_offsets = List[Int]()
    tree_split_offsets.append(0)
    var split_features = List[Int]()
    var split_bins = List[Int]()
    var tree_leaf_offsets = List[Int]()
    tree_leaf_offsets.append(0)
    var model_leaves = List[Float32]()
    var losses = List[Float64]()
    var feature_random = TRandom(params.random_seed ^ UInt64(0x4645415455524553))
    comptime if not level_draws:
        if feature_fraction < 1.0:
            raise Error(
                "gbdt_ordered_grouped_host_fit: feature_fraction below 1 runs"
                " the instantiation that draws features a level (an internal"
                " bookkeeping fault; please report it)"
            )
    var fit_loop_t0 = fit_loop_start()
    for iteration in range(params.n_estimators):
        var learn_p = 0
        if learn_count > 1:
            learn_p = Int(rng.next_uniform_l() % UInt64(learn_count - 1))
        var tree_seed = rng.next_uniform_l()
        ref bounds = plan.bounds[learn_p]
        ref offsets = offsets_of[learn_p]
        var n_folds = len(bounds) // 2
        var fold_count = 2 * n_folds
        var fold_bits = _int_log2_floor_ceil(fold_count)
        var total = total_of[learn_p]
        # ---- the fold planes: the grouped loss over each fold's prefix ----
        var sw = List[Float32](length=total, fill=Float32(0.0))
        var sg = List[Float32](length=total, fill=Float32(0.0))
        var doc_ids = List[Int](length=total, fill=0)
        for f in range(n_folds):  # driver-loop: over the folds, each prefix's rows and groups across the tasks
            var size = bounds[2 * f + 1]
            var stats = List[Float32](length=2 * size, fill=Float32(0.0))
            var f_blocks = (size + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
            var f_fv = List[Float32](length=f_blocks, fill=Float32(0.0))
            var f_mag = List[Float32](length=2 * f_blocks, fill=Float32(0.0))
            comptime if pairwise:
                # (lane w1089e) PairLogit over the prefix's pairs (the
                # device's `launch_pair_logit_with`, the weight plane by the
                # score function); a prefix of no pair leaves the planes 0
                if qe_pairs[learn_p][f].__bool__():
                    var p_fv = List[Float32](
                        length=qe_pairs[learn_p][f].value().blocks(), fill=Float32(0.0)
                    )
                    # (the group layout writes two magnitudes a group, more
                    # of them than the prefix's blocks of rows; none is read)
                    var p_mag = List[Float32](length=2 * max(f_blocks, len(p_fv)), fill=Float32(0.0))
                    pair_logit_search_pass(
                        qe_pairs[learn_p][f].value(), cursors[learn_p][f], size,
                        stats, p_fv, p_mag, opts.score_function_newton,
                    )
            elif softmax:
                # (lane w1089f) QuerySoftMax over the prefix's groups, the
                # weight plane by the score function
                rank_qe[learn_p][f].value().fold_planes(
                    loss.objective, rank_y[learn_p][f], cursors[learn_p][f],
                    rank_w[learn_p][f], opts.score_function_newton, stats,
                )
            elif yeti:
                # (lane w1089f) YetiRank over the prefix's groups, one draw
                # of its stream a fold
                yeti_rank_search_pass(
                    rank_y[learn_p][f], rank_w[learn_p][f], has_w,
                    cursors[learn_p][f], prefix_sizes[learn_p][2 * f + 1],
                    yeti_qe[learn_p][f].value(), yeti_rand.next_uniform_l(),
                    10, Float32(0.85), size, stats, f_fv, f_mag,
                )
            else:
                query_rmse_search_pass(
                    py[learn_p], cursors[learn_p][f], prefix_sizes[learn_p][2 * f + 1],
                    size, stats, f_fv, f_mag, pw[learn_p],
                )
            _grouped_scatter_planes(
                stats, size, offsets[f], perms[learn_p], sw, sg, doc_ids
            )
        # ---- the score noise ----
        var score_std = Float32(0.0)
        if opts.random_strength != Float32(0.0):
            var terms = _ord_noise_terms(sw, sg, bounds, offsets, n_folds, total)
            var s2 = _deterministic_sum_lanes(terms, 1, total)[0]
            var mult = ordered_model_length_mult(
                n, identical_mul64(Float64(iteration), Float64(lr))
            )
            score_std = Float32(
                mult * std_dev_of_sums(Float64(s2), Float64(quality_of[learn_p]))
                * Float64(opts.random_strength)
            )
        # ---- the bootstrap, quality slices only, then the scale ----
        var draws = List[Float32]()
        if bootstrap_on:
            draws = _ordered_bootstrap_draws(
                opts.bootstrap_kind, seeds, total, opts.bootstrap_param
            )
        var absv = _ord_boot_abs(
            sw, sg, draws, bootstrap_on, bounds, offsets, n_folds, total
        )
        var mags = _deterministic_sum_lanes(absv, 2, total)
        var m0 = Float64(mags[0])
        var m1 = Float64(mags[1])
        var scale = Float32(choose_scale(m1 if m1 > m0 else m0, total))
        _snap_plane(sg, total, scale)
        # ---- the structure, over the drawn permutation's folds ----
        var splits: List[_OrdSplit]
        comptime if level_draws:
            var tree_left = List[Bool]()
            if feature_fraction < 1.0:
                var tree_folds = _sample_tree_folds(
                    grid.fold_counts, feature_fraction, feature_random, grid.source
                )
                tree_left = tree_left_out(grid.fold_counts, tree_folds, grid.source)
            splits = _ordered_tree_structure_levels_drawn(
                _u32_ptr(pidx[index_of[learn_p]]), helpers, max_depth, sw, sg,
                doc_ids, part_bounds_of[learn_p],
                fold_count, fold_bits, scale, l2, feat_offset, feat_shift,
                feat_mask, cat_one_hot, cat_tree_state, 0, pidx,
                test_cindex, False, score_std, tree_seed,
                level_rsm=level_rsm, draw_seed=draw_seed, draw_tree=iteration,
                tree_left=tree_left,
            )
        else:
            splits = _ordered_tree_structure_levels(
                _u32_ptr(pidx[index_of[learn_p]]), helpers, max_depth, sw, sg,
                doc_ids, part_bounds_of[learn_p],
                fold_count, fold_bits, scale, l2, feat_offset, feat_shift,
                feat_mask, cat_one_hot, cat_tree_state, 0, pidx,
                test_cindex, False, score_std, tree_seed,
            )
        # every row's leaf, one plane an index
        var bins_of = List[List[Int]]()
        for q in range(n_indexes):  # driver-loop: over the fit's indexes (one, or one a permutation), each one's rows across the tasks
            var bins = List[Int](length=n, fill=0)
            _ordered_leaf_bins(
                pidx[q], splits, feat_offset, feat_shift, feat_mask,
                cat_one_hot, n, bins,
            )
            bins_of.append(bins^)
        var n_leaves = 1 << len(splits)
        # ---- the leaves: every (learn permutation, fold) task, then the
        # estimation permutation's (the model's) ----
        for lp in range(searched_count):  # driver-loop: over the (learn permutation, fold) tasks; each task splits its positions inside
            ref lp_bounds = plan.bounds[lp]
            for f in range(len(lp_bounds) // 2):
                comptime if pairwise:
                    # (lane w1089e) the task over the estimate prefix's
                    # pairs; a prefix of no pair estimates 0 on every leaf
                    # and moves no cursor: no task (the device's rule)
                    if est_pairs[lp][f].__bool__():
                        _ = _ordered_grouped_task_host[False, True](
                            loss, lp_bounds[2 * f], lp_bounds[2 * f + 1], n_leaves, y,
                            perms[lp], bins_of[index_of[lp]], cursors[lp][f], lr, l2, weights,
                            prefix_sizes[lp][2 * f], rank_est[lp][f], est_pairs[lp][f],
                        )
                elif yeti:
                    # (lane w1089f) one draw of the stream seeds the task's
                    # evaluations
                    _ = _ordered_grouped_task_host[False, True](
                        loss, lp_bounds[2 * f], lp_bounds[2 * f + 1], n_leaves, y,
                        perms[lp], bins_of[index_of[lp]], cursors[lp][f], lr, l2, weights,
                        prefix_sizes[lp][2 * f], rank_est[lp][f], None,
                        yeti_est[lp][f], yeti_rand.next_uniform_l(),
                    )
                else:
                    _ = _ordered_grouped_task_host[softmax](
                        loss, lp_bounds[2 * f], lp_bounds[2 * f + 1], n_leaves, y,
                        perms[lp], bins_of[index_of[lp]], cursors[lp][f], lr, l2, weights,
                        prefix_sizes[lp][2 * f], rank_est[lp][f],
                    )
        comptime if yeti:
            # the unsearched permutation's tasks took a draw each: the stream
            # stands where it stood
            for lp in range(searched_count, learn_count):  # small-loop(at most one permutation)
                for _ in range(len(plan.bounds[lp]) // 2):  # small-loop(the fold plan, a handful)
                    _ = yeti_rand.next_uniform_l()
        var leaves: List[Float32]
        comptime if pairwise:
            if full_pairs[0].__bool__():
                leaves = _ordered_grouped_task_host[False, True](
                    loss, n, n, n_leaves, y, perms[est_p], bins_of[index_of[est_p]], est_cursor, lr, l2,
                    weights, plan.sizes[est_p], rank_full[0], full_pairs[0],
                )
            else:
                leaves = List[Float32](length=n_leaves, fill=Float32(0.0))
        elif yeti:
            leaves = _ordered_grouped_task_host[False, True](
                loss, n, n, n_leaves, y, perms[est_p], bins_of[index_of[est_p]], est_cursor, lr, l2,
                weights, plan.sizes[est_p], rank_full[0], None, yeti_full[0],
                yeti_rand.next_uniform_l(),
            )
        else:
            leaves = _ordered_grouped_task_host[softmax](
                loss, n, n, n_leaves, y, perms[est_p], bins_of[index_of[est_p]], est_cursor, lr, l2,
                weights, plan.sizes[est_p], rank_full[0],
            )
        for level in range(len(splits)):  # driver-loop: over the tree's levels
            split_features.append(splits[level].feature)
            split_bins.append(splits[level].bin)
        tree_split_offsets.append(len(split_features))
        for leaf in range(n_leaves):  # driver-loop: over the leaves
            model_leaves.append(rescaled_leaf(leaves[leaf], lr))
        tree_leaf_offsets.append(len(model_leaves))
        # ---- the learn loss at the estimation cursor, in the estimation
        # permutation's order ----
        comptime if pairwise:
            # (lane w1089e) the Plain fit's PairLogit loss: the pairs' value
            # partials folded in fixed order, over the pairs' total weight
            if full_pairs[0].__bool__():
                var p_parts = pair_logit_value(full_pairs[0].value(), est_cursor)
                losses.append(
                    -Float64(_deterministic_sum_lanes(p_parts, 1, len(p_parts))[0]) / pair_norm
                )
            else:
                losses.append(Float64(0.0))
        elif softmax:
            # (lane w1089f) the Plain fit's QuerySoftMax loss, over the
            # estimation permutation's groups
            losses.append(
                ranking_loss(
                    loss.objective,
                    Float64(rank_full[0].value().workspace.training_metric(
                        loss.objective, py[est_p], est_cursor, pw[est_p]
                    )),
                )
            )
        elif yeti:
            # YetiRank's value is 0 whatever the cursor (the Plain fit's)
            losses.append(-Float64(Float32(0.0)) / Float64(n))
        else:
            var q_fv = query_rmse_value(py[est_p], est_cursor, plan.sizes[est_p], n, pw[est_p])
            losses.append(
                -Float64(_deterministic_sum_lanes(q_fv, 1, len(q_fv))[0]) / Float64(n)
            )
        # ---- the held-out cursor, its loss, the detector ----
        if has_test:
            if len(splits) > 0:
                _ordered_leaf_bins(
                    test_cindex, splits, test_feat_offset, feat_shift,
                    feat_mask, cat_one_hot, n_eval, test_bins,
                )
                var tree_values = List[Float32](capacity=n_leaves)
                for leaf in range(n_leaves):  # driver-loop: over the leaves
                    tree_values.append(rescaled_leaf(leaves[leaf], lr))
                _add_tree_values(test_cursor, test_bins, tree_values)
            var t_loss = test_loss[0].value(eval.y, test_cursor)
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                stopped_early = True
                break
    var fit_loop = fit_loop_stop(fit_loop_t0, len(tree_split_offsets) - 1)

    var best = 0
    if has_test:
        best = detector.best_iteration
    else:
        for i in range(1, len(losses)):  # small-loop(losses: one value per tree): the best-iteration argmin
            if losses[i] < losses[best]:
                best = i
    # ---- `use_best_model`: `ShrinkToBestIteration` ----
    if eval.want_best_model == 1 and len(test_losses) > 0:
        var min_trees_best = -1
        var min_trees_err = Float64(0.0)
        for i in range(len(test_losses)):  # small-loop(test_losses: one value per tree)
            if i + 1 < eval.best_model_min_trees:
                continue
            if min_trees_best < 0 or test_losses[i] < min_trees_err:
                min_trees_err = test_losses[i]
                min_trees_best = i
        var best_iter = min_trees_best + 1
        var n_trees = len(tree_split_offsets) - 1
        if 0 < best_iter and best_iter < n_trees:
            while len(tree_split_offsets) - 1 > best_iter:
                _ = tree_split_offsets.pop()
                _ = tree_leaf_offsets.pop()
            split_features.resize(tree_split_offsets[len(tree_split_offsets) - 1], 0)
            split_bins.resize(tree_split_offsets[len(tree_split_offsets) - 1], 0)
            model_leaves.resize(tree_leaf_offsets[len(tree_leaf_offsets) - 1], Float32(0.0))
    var model = GbdtHostModel(
        grid.fold_counts.copy(), grid.borders.copy(), grid.nan_treatment.copy(),
        tree_split_offsets^, split_features^, split_bins^, tree_leaf_offsets^,
        model_leaves^, losses.copy(), best, stopped_early,
    )
    var base_text = String("")
    if cat_on:
        base_text = gbdt_ctr_host_model_text_of(
            model, cat_one_hot, cat_tables, ctr_columns, TCombinationCtrs(),
        )
    else:
        base_text = gbdt_host_model_text(model)
    var text = gbdt_text_with_bias(base_text, len(model.losses), Float64(0.0))
    _ = len(cat_tree_state)
    _ = len(weights)
    _ = len(perms)
    _ = len(py)
    _ = len(pw)
    return GbdtOrderedHostFit(text^, losses^, test_losses^, best, stopped_early, fit_loop^)
