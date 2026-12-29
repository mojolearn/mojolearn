# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The GradientBoosting fit on the host for the multi-output losses,
MultiClass and MultiClassOneVsAll, on symmetric trees
(lane/cpu-training-gbdt-losses, 2026-09-15): the gbdt-multiclass and
gbdt-onevsall lanes of the old tools/identity_break.py at 838ad63a2e; and MultiRMSE
(lane/algos-trees, 2026-09-27), the trees-gbdt-multirmse lane: the target is
`dim` dim-major planes, the der kernel is `multi_rmse_val_and_first_der_
kernel`, and the Hessian is MultiClass's BLOCKED arm with
`multi_rmse_second_der_kernel`'s rows (zeros left of the diagonal, the
weight on it), solved by the same per-leaf Cholesky.

HOST ONLY. Nothing here imports `max.gpu`, `std.gpu`, a `DeviceContext` or a
module that defines a kernel. The imports are the `checks/numerics` seams,
the GPU-free host modules the symmetric oracle already reuses, CatBoost's
dense Cholesky solve (`gbdt/lapack/linear_system.mojo`, which the device
walker runs on the host too) and the symmetric oracle itself.

THE CONFIGURATIONS THIS COVERS, by name. `gbdt-multiclass`: 20 depth-6
trees, MultiClass on the three-class target with class weights
[1, 2, 0.5]. `gbdt-onevsall`: 20 depth-6 trees, MultiClassOneVsAll on the
same target. The public stochastic defaults are also supported: Bayesian,
Bernoulli and Poisson bootstrap scale every derivative plane; the score
noise variance reconstructs MultiClass's pinned derivative plane. Leaves are
the device's multi-dimensional walk (`device_walker.mojo::
device_multi_walk_estimate`): Newton or Gradient at any iteration count,
the defaults `set_leaves_estimation_default`'s (lane gbdt-cpu-rest-4-tail,
2026-11-23; one Newton step before).

WHAT IS MIRRORED, IN THE ORDER THE FIT REACHES IT (IDENTICAL build defaults)

  1. `train`'s class count and class weights (`gbdt/train.mojo:1512-1552`):
     the weight plane `class_weights[class]`, `has_weights` when given.
  2. The grid, the layout and the binarize: the symmetric oracle's.
  3. Per tree, the search pass: `multilogit_val_and_first_der_kernel
     [1, search=True]` for MultiClass and `one_vs_all_val_and_first_der_
     kernel[1, True]` for OneVsAll (`gbdt/targets/kernel/multilogit.mojo`):
     plane 0 the weight, planes 1.. the class ders, the score partials, and
     the magnitudes (`sum |w|`, `sum max_k |der_k|`, DEVIATION 79) through
     the 256-lane halving tree and the two-lane fold.
  4. `run_tree_layout_traced` at `stat_count = 1 + dim` (a TWIN of the loop
     in `gbdt_oracle.mojo::gbdt_host_fit`, every plane): the one-byte
     blocks' per-row dithered Int32 sums per plane (the pair kernels and
     the odd prelude alike, `greedy_search_helper.mojo:2388-2520`), the
     half-byte blocks with `replication_for` over `stat_count`, the scan
     and the subtraction per plane, `compute_partition_stats` at
     `(64 + stat_count - 1) // stat_count` chunks, and
     `compute_optimal_splits_kernel[COSINE]` with the per-class loop and,
     for MultiClass, the multiclass optimization terms
     (`kernel/compute_scores.mojo:89-266`).
  5. The estimation (`doc_parallel_boosting.mojo:622-850`,
     `pointwise_oracle.mojo`): the gathers, `WeightsCpu` (the leaf sizes,
     or the one-stat partition reduce of the weights), the value and der
     planes at the pinned cursor, the MultiClass gradient reconstruction,
     the blocked lower-triangular Hessian row by row with lambda on the
     diagonal and the per-leaf Cholesky (or the OneVsAll diagonal Hessian),
     `RegularizeImpl`, `MakeEstimationResult`'s gauge fix, and
     `add_model_value_kernel`'s plane-major cursor update through
     `identical_mul_add`.
  6. The rescale on append, the learn losses and the model text with
     `dim` leaves per bin.

THE POINTWISE SEARCHER (lane gbdt-pw-multiclass, 2026-11-23; the
gbdt-pointwise-multiclass lane): with `use_pointwise_searcher` step 4 is the
device's doc-parallel arm instead: the score-noise deviation from the
unbootstrapped planes over every approx dimension, the planes laid out with
dimension d on the searcher's fold 2 d (`_dims_planes`, `_dims_fold_shape`),
the gradient planes snapped, `_ordered_tree_structure(dim_count=dim)` (the
per-dimension score summed, MultiClass's pinned class added, one body with
the device's `find_optimal_split_dims_kernel`), and every permutation's
partition re-derived from the structure (`_partition_for_model`).

THE FAULT ARM. gbdt/sabotage/w1084b_host_leaf_lambda_cpu.patch adds 1.0 to lambda, so every leaf moves.

The restatement is a prediction until measured. The four-column diff of
the core verify (core/schema/verify_lanes*.json; old tools/identity_break.py at 838ad63a2e) on the two lanes is the measurement.
"""
from gbdt.options.catboost_options import infinite_score_message
from std.math import exp, fma, isfinite, log
from gbdt.data.permutation import TRandom
from gbdt.data.class_weight_body import class_weight_slot, class_weighted
from gbdt.options.catboost_options import (
    LEAF_ESTIMATION_GRADIENT,
    LEAF_ESTIMATION_NEWTON,
    SCORE_FUNCTION_COSINE,
    SCORE_FUNCTION_L2,
    SCORE_FUNCTION_NEWTON_COSINE,
    SCORE_FUNCTION_NEWTON_L2,
)

from checks.numerics import (
    ftz,
    identical_exp,
    identical_log,
    identical_mul_add,
)
from core.host_parallel import host_parallelize
from core.fit_loop_clock import FitLoop, fit_loop_start, fit_loop_stop
from core.host_predict_threads import HostF32Ptr, host_predict_chunk
from gbdt.methods.random_score_bodies import score_model_length_mult
from gbdt.methods.greedy_subsets_searcher.split_feature_draw import TSplitDraw, tree_left_out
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
    GBDT_FLOAT32_MAX,
    GBDT_MSE_BLOCK,
    GBDT_PINNED_SM,
    GBDT_SENTINEL,
    GBDT_STATS_BLOCK,
    GbdtHostParams,
    _bootstrap_pass,
    _snap_gradients,
    _target_std_dev,
    gbdt_bootstrap_seeds,
    _binarize_columns,
    _choose_scale_from_magnitudes,
    _deterministic_sum_lanes,
    _binary_block_n,
    _half_byte_block_n,
    _one_byte_block_n,
    _halving_fold,
    _pinned_partition_stats,
    GbdtIntPtr,
    _gain_winner,
    _gbdt_units,
    _partition_stats_level,
    _scan_histograms,
    _split_level,
    _subtract_histograms,
    gbdt_f32_token,
    gbdt_f64_token,
    gbdt_host_grid,
    _nan_token,
    _ns_project_index,
    _sample_tree_folds,
    # moved to gbdt_oracle (lane gbdt-cpu-rest-4-cat, 2026-11-23): the
    # tree-CTR level driver scores at `stat_count` planes with them too
    _cosine_gain_n,
    _cosine_gains_n,
    _stat_chunks,
    # the categorical arm (lane gbdt-cpu-rest-4-cat, 2026-11-23)
    GbdtHostGrid,
    GbdtHostModel,
    _partition_for_model,
    _tree_ctr_levels_host,
    # monotone constraints on symmetric trees (lane w1089h)
    _iso_cell_signs,
    _iso_gains,
    _iso_shrink_rows,
)
from gbdt.methods.greedy_subsets_searcher.isotonic_body import (
    iso_level_masks,
    iso_linear_order,
    iso_model_shrink,
    iso_shrink_scales,
    iso_shrunk_leaf,
)
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import TSplitConstraints
from gbdt.options.split_constraints_text import split_constraints_on_columns
from gbdt.host.gbdt_oracle_ctr import (
    _ctr_copy_into,
    gbdt_ctr_host_model_text_of,
    gbdt_ctr_host_prelude,
    gbdt_ctr_host_tail,
)
from gbdt.host.gbdt_oracle_tree_ctr import GbdtTreeCtrHost
from gbdt.models.combination_map import TCombinationCtrs
from gbdt.models.ctr_value_table import TCtrValueTable
from gbdt.host.gbdt_oracle_eval import (
    GbdtHostEval,
    GbdtHostEvalFit,
    gbdt_eval_add_tree,
    gbdt_eval_detector,
    gbdt_eval_shrink_point,
    gbdt_eval_test_bins,
)
from gbdt.lapack.linear_system import gauge_order, solve_linear_system_cholesky
from std.memory import bitcast
from gbdt.metrics.sample_quantile import host_weighted_l2
from gbdt.host.gbdt_oracle import GBDT_BOOT_BERNOULLI, _snap_plane
from gbdt.host.gbdt_oracle_warm import (  # lane w707
    GbdtHostWarm, gbdt_host_skip_bootstrap, gbdt_host_skip_trees, gbdt_start_planes,
)
from gbdt.metrics.optimal_const_for_loss import calc_class_starts, calc_target_starts
from gbdt.host.gbdt_oracle_ordered import (
    _OrdSplit,
    _PwHelper,
    _ordered_tree_structure,
    _ordered_tree_structure_drawn,
)
from gbdt.host.gbdt_oracle_pointwise_rank import (
    _pointwise_target_std_dev,
    _pw_feature_words,
    _pw_helpers,
    _pw_sample_tree,
)


#: `OBJECTIVE_MULTICLASS`, `OBJECTIVE_MULTICLASS_OVA`, `OBJECTIVE_MULTIRMSE`
#: (`pointwise_targets.mojo`).
comptime GBDT_OBJ_MULTICLASS = 12
comptime GBDT_OBJ_MULTICLASS_OVA = 13
comptime GBDT_OBJ_MULTIRMSE = 17


@fieldwise_init
struct GbdtHostMultiModel(Movable):
    """A one-shape oblivious float-only ensemble with `dim` values per leaf
    (bin-major, `[leaf * dim + d]`)."""

    var fold_counts: List[Int]
    var borders: List[List[Float32]]
    var nan_treatment: List[Int]
    var tree_split_offsets: List[Int]
    var split_features: List[Int]
    var split_bins: List[Int]
    var tree_leaf_offsets: List[Int]
    var leaf_values: List[Float32]
    var losses: List[Float64]
    var dim: Int

    def n_trees(self) -> Int:
        return len(self.tree_split_offsets) - 1


@fieldwise_init
struct GbdtHostMultiFit(Movable):
    """`gbdt_multi_host_fit`'s pair: the ensemble and what its HELD-OUT arm
    reports (`GbdtHostEvalFit`), as `GbdtHostFitWithEval` for one output;
    and, for a categorical fit (lane gbdt-cpu-rest-4-cat, 2026-11-23), what
    its model text needs beside the ensemble (`GbdtCtrHostFit`'s parts:
    empty, 0 and none for a numeric fit)."""

    var model: GbdtHostMultiModel
    var eval: GbdtHostEvalFit
    var one_hot: List[Bool]
    var tables: List[TCtrValueTable]
    var ctr_column_count: Int
    var combination_ctrs: TCombinationCtrs
    #: the boosting loop's executed rounds (one tree of `dim` values per
    #: round) and its time: the estimator's `fit_loop_`
    #: (core/fit_loop_clock.mojo; lane ab-loop-mode)
    var fit_loop: FitLoop
    #: (lane w707b) each output column's starting point; empty: all at 0
    var starts: List[Float64]


# ===========================================================================
# THE TARGET KERNELS (`gbdt/targets/kernel/multilogit.mojo`)
# ===========================================================================


def _clip_prob(p: Float32) -> Float32:
    """`clip_prob` (`multilogit.mojo`): `[1e-7, 1 - 1e-7]`."""
    return max(min(p, Float32(1.0) - Float32(1e-7)), Float32(1e-7))


def _multi_pass(
    objective: Int,
    num_classes: Int,
    targets: List[Float32],
    weights: List[Float32],
    has_weights: Bool,
    cursor: List[Float32],
    n_rows: Int,
    search: Bool,
    compute_mags: Bool,
    mut der: List[Float32],
    mut fv_partials: List[Float32],
    mut mag_partials: List[Float32],
):
    """One launch of the value-and-der kernel over rows in `cursor`'s order
    (no load indices): `search` writes plane 0 the weight and the classes at
    planes 1.. (their `StatsToAggregate`), else the classes at planes 0..;
    one score partial per 256-thread block, and under `compute_mags` the two
    magnitude partials."""
    var eff = num_classes - 1
    var dim = eff if objective == GBDT_OBJ_MULTICLASS else num_classes
    var plane_base = 1 if search else 0
    var blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    # THE SPLIT (lane gbdt-host-par), the unit of `_logloss_search_pass`:
    # one 256-thread device block owns its rows' planes and its partials,
    # and its halving trees are the kernel's (a thread's class loops run in
    # the kernel's order inside it). Blocks go round robin to `_gbdt_units`
    # tasks; a task holds three block slabs, every lane rewritten per block.
    var units = _gbdt_units(blocks, 16 * num_classes * n_rows)
    var targets_p = rebind[HostF32Ptr](targets.unsafe_ptr())
    # an empty `weights` is never read (`has_weights` guards it)
    var weights_p = rebind[HostF32Ptr](weights.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    var der_p = rebind[HostF32Ptr](der.unsafe_ptr())
    var fv_p = rebind[HostF32Ptr](fv_partials.unsafe_ptr())
    # without `compute_mags` the magnitude partials are never written
    var mag_p = rebind[HostF32Ptr](mag_partials.unsafe_ptr())

    def score_blocks(unit: Int) {imm units, imm blocks, imm n_rows, imm objective, imm num_classes, imm eff, imm plane_base, imm has_weights, imm search, imm compute_mags, imm targets_p, imm weights_p, imm cursor_p, imm der_p, imm fv_p, imm mag_p}:
        var s_score = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var s_w = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var s_g = List[Float32](length=GBDT_MSE_BLOCK, fill=Float32(0.0))
        var b = unit
        while b < blocks:
            for t in range(GBDT_MSE_BLOCK):
                var idx = b * GBDT_MSE_BLOCK + t
                var in_range = idx < n_rows
                var weight = Float32(1.0)
                if has_weights and in_range:
                    weight = weights_p[unsafe_offset=idx]
                var tmp_score = Float32(0.0)
                var mag_der = Float32(0.0)
                var mag_weight = Float32(0.0)
                if objective == GBDT_OBJ_MULTICLASS:
                    var target_class = 0
                    if in_range:
                        target_class = Int(targets_p[unsafe_offset=idx])
                    var mx = Float32(0.0)
                    if in_range:
                        for k in range(eff):
                            var v = cursor_p[unsafe_offset=k * n_rows + idx]
                            if v > mx:
                                mx = v
                    var tmp = Float32(0.0)
                    if in_range and target_class < eff:
                        tmp = cursor_p[unsafe_offset=target_class * n_rows + idx]
                    var class_approx = tmp - mx
                    var se = Float32(0.0)
                    if in_range:
                        for k in range(eff):
                            se += identical_exp(cursor_p[unsafe_offset=k * n_rows + idx] - mx)
                    se += identical_exp(Float32(0.0) - mx)
                    if in_range:
                        if search:
                            der_p[unsafe_offset=idx] = weight
                        var max_abs_der = Float32(0.0)
                        for k in range(eff):
                            var pk = identical_exp(cursor_p[unsafe_offset=k * n_rows + idx] - mx) / se
                            var indicator = Float32(1.0) if target_class == k else Float32(0.0)
                            var d = weight * (indicator - pk)
                            der_p[unsafe_offset=(plane_base + k) * n_rows + idx] = d
                            var ad = abs(d)
                            if ad > max_abs_der:
                                max_abs_der = ad
                        mag_der += max_abs_der
                        mag_weight += abs(weight)
                    var log_denum = identical_log(se)
                    if in_range:
                        # one rounding, as the default (contract=fast) build fused it
                        tmp_score = identical_mul_add(weight, class_approx - log_denum, tmp_score)
                elif objective == GBDT_OBJ_MULTIRMSE:
                    # `multi_rmse_val_and_first_der_kernel[1, search]`: the
                    # target is `num_classes` dim-major planes; dimension
                    # OUTSIDE, the one element inside; the score is the negated
                    # per-thread `fma` accumulation
                    if search and in_range:
                        der_p[unsafe_offset=idx] = weight
                        mag_weight += abs(weight)
                    var max_abs = Float32(0.0)
                    var sum_dim_errors = Float32(0.0)
                    for d in range(num_classes):
                        if in_range:
                            var target = targets_p[unsafe_offset=d * n_rows + idx]
                            var approx = cursor_p[unsafe_offset=d * n_rows + idx]
                            var diff = target - approx
                            sum_dim_errors = fma(diff * diff, weight, sum_dim_errors)
                            var dd = diff * weight
                            der_p[unsafe_offset=(plane_base + d) * n_rows + idx] = dd
                            var ad = abs(dd)
                            if ad > max_abs:
                                max_abs = ad
                    mag_der += max_abs
                    tmp_score = -sum_dim_errors
                else:
                    var target_class = 0
                    if in_range:
                        target_class = Int(targets_p[unsafe_offset=idx])
                    if search and in_range:
                        der_p[unsafe_offset=idx] = weight
                        mag_weight += abs(weight)
                    var max_abs = Float32(0.0)
                    for clazz in range(num_classes):
                        var val = Float32(0.0)
                        if in_range:
                            val = cursor_p[unsafe_offset=clazz * n_rows + idx]
                        var exp_val = identical_exp(val)
                        var p = _clip_prob(exp_val / (Float32(1.0) + exp_val))
                        var c = Float32(1.0) if target_class == clazz else Float32(0.0)
                        var direction = c - p
                        if in_range:
                            var d = weight * direction
                            der_p[unsafe_offset=(plane_base + clazz) * n_rows + idx] = d
                            var ad = abs(d)
                            if ad > max_abs:
                                max_abs = ad
                        var log_term = val
                        if isfinite(exp_val):
                            log_term = identical_log(Float32(1.0) + exp_val)
                        if in_range:
                            tmp_score += weight * (c * val - log_term) / Float32(num_classes)
                    mag_der += max_abs
                s_score[t] = tmp_score
                s_w[t] = mag_weight
                s_g[t] = mag_der
            fv_p[unsafe_offset=b] = _halving_fold(s_score)
            if compute_mags:
                mag_p[unsafe_offset=2 * b] = _halving_fold(s_w)
                mag_p[unsafe_offset=2 * b + 1] = _halving_fold(s_g)
            b += units

    host_parallelize(score_blocks, units)
    _ = len(targets)
    _ = len(weights)
    _ = len(cursor)
    _ = len(der)
    _ = len(fv_partials)
    _ = len(mag_partials)
    _ = dim


# ===========================================================================
# THE HISTOGRAMS AT `stat_count` PLANES
# ===========================================================================


# ===========================================================================
# THE ESTIMATION (`pointwise_oracle.mojo`, `descent_helpers.mojo`)
# ===========================================================================


def _multi_evaluate(
    objective: Int,
    num_classes: Int,
    g_target: List[Float32],
    g_weights: List[Float32],
    has_weights: Bool,
    g_cursor: List[Float32],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    mut value: Float64,
) -> List[Float64]:
    """`enqueue_multi_dim_evaluation` + the walk's gradient and value
    (`device_walker.mojo`): the value-and-der launch at the oracle's cursor,
    the `(leaf, dim)` der sums (`compute_partition_stats` at `cursor_dim`
    planes), the value partials folded in `deterministic_sum_lanes_kernel
    [1]`'s order (`walker_fold_decide_kernel`), and the `SingleBinDim()`-wide
    gradient, MultiClass's pinned component `-(0 + der[0] + der[1] + ...)`
    in dim order. Returns `n_leaves * num_classes` doubles, bin-major."""
    var n_leaves = len(sizes)
    var is_mc = objective == GBDT_OBJ_MULTICLASS
    var cursor_dim = num_classes - 1 if is_mc else num_classes
    var sbd = num_classes
    var der = List[Float32](length=sbd * n_rows, fill=Float32(0.0))
    var blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var fv_part = List[Float32](length=blocks, fill=Float32(0.0))
    var mag_dummy = List[Float32](length=2, fill=Float32(0.0))
    _multi_pass(
        objective, num_classes, g_target, g_weights, has_weights, g_cursor,
        n_rows, False, False, der, fv_part, mag_dummy,
    )
    value = Float64(_deterministic_sum_lanes(fv_part, 1, blocks)[0])
    # the (leaf, dim) sums: `compute_partition_stats` at `cursor_dim` planes
    # (`_stat_chunks`), the launches across the cores
    var der_sums = _partition_stats_level(
        der, n_rows, cursor_dim, _stat_chunks(cursor_dim), offsets, sizes, n_leaves
    )
    var gradient = List[Float64](length=n_leaves * sbd, fill=Float64(0.0))
    for bin in range(n_leaves):  # driver-loop: over (leaf, dim)
        var total = Float64(0.0)
        for d in range(cursor_dim):
            var val = Float64(der_sums[bin * cursor_dim + d])
            gradient[bin * sbd + d] = val
            total += val
        if is_mc:
            gradient[bin * sbd + cursor_dim] = -total
    return gradient^


def _multi_direction(
    objective: Int,
    num_classes: Int,
    method: Int,
    g_weights: List[Float32],
    has_weights: Bool,
    g_cursor: List[Float32],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    gradient: List[Float64],
    weights_cpu: List[Float64],
    lambda_reg: Float64,
) raises -> List[Float32]:
    """`_multi_accept`'s direction at the oracle's cursor
    (`device_walker.mojo`): NEWTON blocked (MultiClass, MultiRMSE:
    `write_second_derivatives` row by row, `+ lambda` on the diagonal, the
    per-leaf Cholesky, a non-positive pivot leaving the gradient, DEVIATION
    74) or diagonal (OneVsAll: `double(der2) + lambda`); GRADIENT diagonal
    for every loss (`double(WeightsCpu[leaf]) + lambda` for every one of the
    `SingleBinDim()` components, `multi_walker_diag_direction_kernel`);
    `dir = hess > 0 ? float(g / (hess + double(1e-20f))) : 0` on the
    diagonal arms."""
    var n_leaves = len(sizes)
    var is_mc = objective == GBDT_OBJ_MULTICLASS
    var is_mrmse = objective == GBDT_OBJ_MULTIRMSE
    var cursor_dim = num_classes - 1 if is_mc else num_classes
    var sbd = num_classes
    comptime EPS_1E20F = Float64(Float32(1e-20))
    var direction = List[Float32](length=n_leaves * sbd, fill=Float32(0.0))
    var gw_p = rebind[HostF32Ptr](g_weights.unsafe_ptr())
    var gc_p = rebind[HostF32Ptr](g_cursor.unsafe_ptr())
    if method == LEAF_ESTIMATION_GRADIENT:
        # `HessianBlockSize()` is 1 off Newton: the leaf weight is every
        # component's Hessian
        for bin in range(n_leaves):  # driver-loop: over (leaf, component)
            var h = weights_cpu[bin] + lambda_reg
            for d in range(sbd):
                if h > 0:
                    direction[bin * sbd + d] = Float32(gradient[bin * sbd + d] / (h + EPS_1E20F))
                else:
                    direction[bin * sbd + d] = Float32(0.0)
        return direction^
    if is_mc or is_mrmse:
        # MultiRMSE is BLOCKED too: `GetHessianType()` names only OneVsAll
        # Diagonal (`multiclass_targets.h:118-123`)
        var hbs = sbd
        var matrix_size = hbs * hbs
        var second_der = List[Float64](length=matrix_size * n_leaves, fill=Float64(0.0))
        for row in range(hbs):
            var column_count = row + 1
            var der2 = List[Float32](length=sbd * n_rows, fill=Float32(0.0))
            var eff = num_classes - 1
            # THE SPLIT (lane gbdt-host-par): one Hessian row is one device
            # launch, a thread a data row writing its own `row + 1` plane
            # elements (the class loops in the kernel's order inside it);
            # the data rows run in `_gbdt_units` contiguous ranges
            var h_units = _gbdt_units(n_rows, 24 * num_classes * n_rows)
            var h_chunk = host_predict_chunk(n_rows, h_units)
            var der2_p = rebind[HostF32Ptr](der2.unsafe_ptr())

            def second_rows(unit: Int) {imm h_chunk, imm n_rows, imm row, imm eff, imm is_mrmse, imm has_weights, imm gw_p, imm gc_p, imm der2_p}:
                for idx in range(unit * h_chunk, min(n_rows, (unit + 1) * h_chunk)):
                    if is_mrmse:
                        # `multi_rmse_second_der_kernel`: zeros left of the
                        # diagonal, the weight on it
                        for k in range(row):
                            der2_p[unsafe_offset=k * n_rows + idx] = Float32(0.0)
                        der2_p[unsafe_offset=row * n_rows + idx] = (
                            gw_p[unsafe_offset=idx] if has_weights else Float32(1.0)
                        )
                        continue
                    var mx = Float32(0.0)
                    for k in range(eff):
                        var v = gc_p[unsafe_offset=k * n_rows + idx]
                        if v > mx:
                            mx = v
                    var se = Float32(0.0)
                    for k in range(eff):
                        se += identical_exp(gc_p[unsafe_offset=k * n_rows + idx] - mx)
                    se += identical_exp(Float32(0.0) - mx)
                    var weight = gw_p[unsafe_offset=idx] if has_weights else Float32(1.0)
                    var p_row: Float32
                    if row < eff:
                        p_row = identical_exp(gc_p[unsafe_offset=row * n_rows + idx] - mx) / se
                    else:
                        p_row = identical_exp(-mx) / se
                    for k in range(row):
                        var pk = identical_exp(gc_p[unsafe_offset=k * n_rows + idx] - mx) / se
                        der2_p[unsafe_offset=k * n_rows + idx] = -weight * pk * p_row
                    der2_p[unsafe_offset=row * n_rows + idx] = weight * (Float32(1.0) - p_row) * p_row

            host_parallelize(second_rows, h_units)
            # the (leaf, column) sums at `column_count` planes, the launches
            # across the cores
            var row_sums = _partition_stats_level(
                der2, n_rows, column_count, _stat_chunks(column_count),
                offsets, sizes, n_leaves,
            )
            for bin in range(n_leaves):  # driver-loop: over (leaf, column)
                var base = bin * matrix_size
                for col in range(column_count):
                    var val = Float64(row_sums[bin * column_count + col])
                    if col == row:
                        second_der[base + row * hbs + row] = val + lambda_reg
                    else:
                        second_der[base + row * hbs + col] = val
                        second_der[base + col * hbs + row] = val
        # KEPT SERIAL: one `hbs x hbs` Cholesky solve per leaf. The solver
        # raises (a task of a host split cannot), and a tree's leaves times
        # `hbs^3` is below one task's work at any class count the planes
        # above can hold.
        var order = gauge_order(hbs, is_mc, bitcast[DType.uint64](lambda_reg))
        for block_id in range(n_leaves):  # driver-loop: over the leaves
            var sigma = List[Float64]()
            for i in range(hbs * hbs):
                sigma.append(second_der[block_id * hbs * hbs + i])
            var solution = List[Float64]()
            for i in range(hbs):
                solution.append(gradient[block_id * hbs + i])
            _ = solve_linear_system_cholesky(sigma, solution, order)
            for i in range(hbs):
                direction[block_id * hbs + i] = Float32(solution[i])
        _ = len(g_cursor)
        _ = len(g_weights)
        return direction^
    var der2 = List[Float32](length=cursor_dim * n_rows, fill=Float32(0.0))
    # THE SPLIT (lane gbdt-host-par): one statement per (class, row),
    # the rows in `_gbdt_units` contiguous ranges
    var d_units = _gbdt_units(n_rows, 16 * num_classes * n_rows)
    var d_chunk = host_predict_chunk(n_rows, d_units)
    var der2_p = rebind[HostF32Ptr](der2.unsafe_ptr())

    def diagonal_rows(unit: Int) {imm d_chunk, imm n_rows, imm num_classes, imm has_weights, imm gw_p, imm gc_p, imm der2_p}:
        for clazz in range(num_classes):
            for idx in range(unit * d_chunk, min(n_rows, (unit + 1) * d_chunk)):
                var weight = gw_p[unsafe_offset=idx] if has_weights else Float32(1.0)
                var val = gc_p[unsafe_offset=clazz * n_rows + idx]
                var exp_val = identical_exp(val)
                var p = _clip_prob(exp_val / (Float32(1.0) + exp_val))
                der2_p[unsafe_offset=clazz * n_rows + idx] = weight * p * (Float32(1.0) - p)

    host_parallelize(diagonal_rows, d_units)
    _ = len(g_cursor)
    _ = len(g_weights)
    var diag_sums = _partition_stats_level(
        der2, n_rows, cursor_dim, _stat_chunks(cursor_dim), offsets, sizes, n_leaves
    )
    for bin in range(n_leaves):  # driver-loop: over (leaf, dim)
        for d in range(cursor_dim):
            var h = Float64(diag_sums[bin * cursor_dim + d]) + lambda_reg
            var g = gradient[bin * sbd + d]
            if h > 0:
                direction[bin * sbd + d] = Float32(g / (h + EPS_1E20F))
            else:
                direction[bin * sbd + d] = Float32(0.0)
    return direction^


def _multi_step(
    cur: List[Float32],
    direction: List[Float32],
    step: Float64,
    weights_cpu: List[Float64],
    sbd: Int,
) -> List[Float32]:
    """`multi_walker_move_kernel`'s move and regularize: `next[i] =
    float(fma(step, double(dir[i]), double(cur[i])))` over the leaf's
    `SingleBinDim()` components, every component +0.0 on a leaf whose
    weight is under MinLeafWeight 1e-20."""
    var n_leaves = len(weights_cpu)
    var moved = List[Float32](length=n_leaves * sbd, fill=Float32(0.0))
    for bin in range(n_leaves):  # driver-loop: over (leaf, component)
        if weights_cpu[bin] < 1e-20:
            continue
        for d in range(sbd):
            var i = bin * sbd + d
            # one rounding, the kernel's correctly rounded fma
            moved[i] = Float32(fma(step, Float64(direction[i]), Float64(cur[i])))
    return moved^


def _multi_project(
    point: List[Float32], n_leaves: Int, cursor_dim: Int, sbd: Int, pinned: Bool
) -> List[Float32]:
    """`make_estimation_result` (`multi_walker_project_kernel`): the
    walker's point to the cursor's gauge, MultiClass's float difference
    `p[d] - p[pinned]`, every other loss a copy."""
    var out = List[Float32](length=n_leaves * cursor_dim, fill=Float32(0.0))
    for bin in range(n_leaves):  # driver-loop: over (leaf, dim)
        for d in range(cursor_dim):
            var v = point[bin * sbd + d]
            if pinned:
                v = v - point[bin * sbd + cursor_dim]
            out[bin * cursor_dim + d] = v
    return out^


def _multi_move_to(
    point: List[Float32],
    mut oracle_point: List[Float32],
    bins: List[Int],
    mut g_cursor: List[Float32],
    n_rows: Int,
    cursor_dim: Int,
    sbd: Int,
    pinned: Bool,
):
    """`MoveTo` (`multi_walker_move_kernel`'s apply arm, then
    `add_bin_model_value_kernel`): `np = MakeEstimationResult(point)`,
    `shift = np - CurrentPoint` (float), `CurrentPoint = np`, and every
    position's cursor planes `+= shift[bin * cursor_dim + d]`, one
    statement per (position, plane), the positions in `_gbdt_units`
    contiguous ranges."""
    var n_leaves = len(oracle_point) // cursor_dim if cursor_dim > 0 else 0
    var np = _multi_project(point, n_leaves, cursor_dim, sbd, pinned)
    var shift = List[Float32](length=n_leaves * cursor_dim, fill=Float32(0.0))
    for i in range(n_leaves * cursor_dim):  # driver-loop: over (leaf, dim)
        shift[i] = np[i] - oracle_point[i]
        oracle_point[i] = np[i]
    var units = _gbdt_units(n_rows, 2 * cursor_dim * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())
    var gc_p = rebind[HostF32Ptr](g_cursor.unsafe_ptr())
    var shift_p = rebind[HostF32Ptr](shift.unsafe_ptr())

    def add_rows(unit: Int) {imm chunk, imm n_rows, imm cursor_dim, imm bins_p, imm gc_p, imm shift_p}:
        for pos in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            for d in range(cursor_dim):
                gc_p[unsafe_offset=d * n_rows + pos] = gc_p[unsafe_offset=d * n_rows + pos] + shift_p[unsafe_offset=bins_p[unsafe_offset=pos] * cursor_dim + d]

    host_parallelize(add_rows, units)
    _ = len(bins)
    _ = len(g_cursor)
    _ = len(shift)


def _estimate_multi(
    objective: Int,
    num_classes: Int,
    targets: List[Float32],
    weights: List[Float32],
    has_weights: Bool,
    cursor: List[Float32],
    row_index: List[Int],
    offsets: List[Int],
    sizes: List[Int],
    n_rows: Int,
    l2_leaf_reg: Float32,
    method: Int,
    iterations: Int,
) raises -> List[Float32]:
    """`_estimate_and_apply`'s estimate for the multiclass family:
    `device_walker.mojo::device_multi_walk_estimate` (`TNewtonLikeWalker::
    Estimate` with AnyImprovement, `descent_helpers.cpp:128-204`) under
    Newton or Gradient at any iteration count (lane gbdt-cpu-rest-4-tail,
    2026-11-23; it restated one Newton step before). The gathers,
    `WeightsCpu`, `MoveTo(0)`, the start evaluation (always taken) and its
    direction; at one iteration one full step, regularize and project, no
    re-evaluation; else the line search: move, `MoveTo`, evaluate, accept
    when `value <= next_value` (then the direction at the new point and
    step 1), else halve the step, at least `iterations` evaluations and up
    to 100 while none was accepted. Returns `n_leaves * cursor_dim`
    values, bin-major, in the cursor's gauge."""
    var n_leaves = len(sizes)
    var is_mc = objective == GBDT_OBJ_MULTICLASS
    var is_mrmse = objective == GBDT_OBJ_MULTIRMSE
    var cursor_dim = num_classes - 1 if is_mc else num_classes
    var sbd = num_classes
    # MultiRMSE's target is `num_classes` dim-major planes, gathered plane
    # by plane like the cursor (`launch_gather_planes_with_mask_f32`)
    var target_planes = num_classes if is_mrmse else 1
    var g_target = List[Float32](length=target_planes * n_rows, fill=Float32(0.0))
    var g_weights = List[Float32](length=n_rows, fill=Float32(0.0))
    var g_cursor = List[Float32](length=cursor_dim * n_rows, fill=Float32(0.0))
    # `move_to(zeros)`: the shift is 0.0 per (bin, dim), added per row
    var bins = List[Int](length=n_rows, fill=0)
    var shift = List[Float32](length=n_leaves * cursor_dim, fill=Float32(0.0))
    # THE SPLIT (lane gbdt-host-par): the gathers, the bins and the shift
    # are one statement per (position, plane), a device thread a position:
    # a task owns a run of positions (a leaf's range clipped to it)
    var g_units = _gbdt_units(n_rows, (2 + target_planes + 3 * cursor_dim) * n_rows)
    var g_chunk = host_predict_chunk(n_rows, g_units)
    var targets_p = rebind[HostF32Ptr](targets.unsafe_ptr())
    # an empty `weights` is never read (`has_weights` guards it)
    var weights_p = rebind[HostF32Ptr](weights.unsafe_ptr())
    var cursor_p = rebind[HostF32Ptr](cursor.unsafe_ptr())
    var row_p = rebind[GbdtIntPtr](row_index.unsafe_ptr())
    var off_p = rebind[GbdtIntPtr](offsets.unsafe_ptr())
    var sz_p = rebind[GbdtIntPtr](sizes.unsafe_ptr())
    var gt_p = rebind[HostF32Ptr](g_target.unsafe_ptr())
    var gw_p = rebind[HostF32Ptr](g_weights.unsafe_ptr())
    var gc_p = rebind[HostF32Ptr](g_cursor.unsafe_ptr())
    var bins_p = rebind[GbdtIntPtr](bins.unsafe_ptr())
    var shift_p = rebind[HostF32Ptr](shift.unsafe_ptr())

    def gather(unit: Int) {imm g_chunk, imm n_rows, imm n_leaves, imm target_planes, imm cursor_dim, imm has_weights, imm targets_p, imm weights_p, imm cursor_p, imm row_p, imm off_p, imm sz_p, imm gt_p, imm gw_p, imm gc_p, imm bins_p, imm shift_p}:
        var lo = unit * g_chunk
        var hi = min(lo + g_chunk, n_rows)
        for pos in range(lo, hi):
            var row = row_p[unsafe_offset=pos]
            for t in range(target_planes):
                gt_p[unsafe_offset=t * n_rows + pos] = targets_p[unsafe_offset=t * n_rows + row]
            if has_weights:
                gw_p[unsafe_offset=pos] = weights_p[unsafe_offset=row]
            for k in range(cursor_dim):
                gc_p[unsafe_offset=k * n_rows + pos] = cursor_p[unsafe_offset=k * n_rows + row]
        for leaf in range(n_leaves):
            for pos in range(max(off_p[unsafe_offset=leaf], lo), min(off_p[unsafe_offset=leaf] + sz_p[unsafe_offset=leaf], hi)):
                bins_p[unsafe_offset=pos] = leaf
        for pos in range(lo, hi):
            for d in range(cursor_dim):
                gc_p[unsafe_offset=d * n_rows + pos] = gc_p[unsafe_offset=d * n_rows + pos] + shift_p[unsafe_offset=bins_p[unsafe_offset=pos] * cursor_dim + d]

    host_parallelize(gather, g_units)
    _ = len(targets)
    _ = len(weights)
    _ = len(cursor)
    _ = len(row_index)
    _ = len(offsets)
    _ = len(sizes)
    _ = len(g_target)
    _ = len(g_weights)
    _ = len(g_cursor)
    _ = len(bins)
    _ = len(shift)
    var weights_cpu = List[Float64]()
    if has_weights:
        # `compute_partition_stats` of the gathered weights at ONE stat (64
        # chunks), the leaves' launches across the cores
        var weight_sums = List[Float32](length=n_leaves, fill=Float32(0.0))
        _pinned_partition_stats(
            g_weights, offsets, sizes, 2 * GBDT_PINNED_SM, weight_sums
        )
        for leaf in range(n_leaves):  # driver-loop: over the leaves
            weights_cpu.append(Float64(weight_sums[leaf]))
    else:
        for leaf in range(n_leaves):  # driver-loop: over the leaves
            weights_cpu.append(Float64(sizes[leaf]))
    var lambda_reg = Float64(l2_leaf_reg)

    # the oracle's `CurrentPoint` (the cursor's gauge) and the walker's
    # point (`SingleBinDim()` components), both at zero after `MoveTo(0)`
    var oracle_point = List[Float32](length=n_leaves * cursor_dim, fill=Float32(0.0))
    var cur = List[Float32](length=n_leaves * sbd, fill=Float32(0.0))
    var cur_value = Float64(0.0)
    var gradient = _multi_evaluate(
        objective, num_classes, g_target, g_weights, has_weights, g_cursor,
        offsets, sizes, n_rows, cur_value,
    )
    var direction = _multi_direction(
        objective, num_classes, method, g_weights, has_weights, g_cursor,
        offsets, sizes, n_rows, gradient, weights_cpu, lambda_reg,
    )
    if iterations == 1:
        # `:151-156`: one full step, regularize, no re-evaluation
        var point = _multi_step(cur, direction, Float64(1.0), weights_cpu, sbd)
        return _multi_project(point, n_leaves, cursor_dim, sbd, is_mc)
    var updated = False
    var iteration = 0
    while iteration < iterations:
        var step = Float64(1.0)
        var accepted = False
        while iteration < iterations or ((not updated) and iteration < 100):
            var next_point = _multi_step(cur, direction, step, weights_cpu, sbd)
            _multi_move_to(
                next_point, oracle_point, bins, g_cursor, n_rows, cursor_dim,
                sbd, is_mc,
            )
            var next_value = Float64(0.0)
            var next_grad = _multi_evaluate(
                objective, num_classes, g_target, g_weights, has_weights,
                g_cursor, offsets, sizes, n_rows, next_value,
            )
            if cur_value <= next_value:
                cur = next_point^
                cur_value = next_value
                direction = _multi_direction(
                    objective, num_classes, method, g_weights, has_weights,
                    g_cursor, offsets, sizes, n_rows, next_grad, weights_cpu,
                    lambda_reg,
                )
                iteration += 1
                updated = True
                accepted = True
                break
            iteration += 1
            step /= 2
        if not accepted:
            break
    return _multi_project(cur, n_leaves, cursor_dim, sbd, is_mc)



# ===========================================================================
# THE FIT
# ===========================================================================


def _class_weight_rows(
    y: List[Float32], class_weights: List[Float32], n_rows: Int,
    mut weights: List[Float32],
):
    """The weight plane of a class-weighted fit, `class_weight_fold_kernel`
    (`gbdt/data/target_prep.mojo`): `weights[r] = weights[r] *
    class_weights[label]` over the sample weight (1.0 without one), the
    labels admitted by the caller (dense integer codes below the class
    count). One statement per row, the rows in `_gbdt_units` contiguous
    ranges."""
    var units = _gbdt_units(n_rows, 2 * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var y_p = rebind[HostF32Ptr](y.unsafe_ptr())
    var cw_p = rebind[HostF32Ptr](class_weights.unsafe_ptr())
    var w_p = rebind[HostF32Ptr](weights.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm y_p, imm cw_p, imm w_p}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            # the device kernel's two statements, one body
            # (`gbdt/data/class_weight_body.mojo`)
            w_p[unsafe_offset=r] = class_weighted(w_p[unsafe_offset=r], cw_p[unsafe_offset=class_weight_slot(y_p[unsafe_offset=r], True)])

    host_parallelize(rows, units)
    _ = len(y)
    _ = len(class_weights)
    _ = len(weights)


def _dims_fold_shape(
    n_rows: Int, dims: Int, mut doc_ids: List[Int], mut part_bounds: List[Int]
) -> Int:
    """The device's `dims_search_folds` layout on the host (lane
    gbdt-pw-multiclass, 2026-11-23): `dims` folds of every row with an
    empty quality slice, so `2 * dims` partitions (learn d over positions
    `[d * n_rows, (d + 1) * n_rows)`, test d empty), the doc ids `0..n_rows`
    once per dimension (`MakeDocIndices`), and the fold bits
    `ceil(log2(2 * dims))` (`plan_fold_layout`). Returns the fold bits."""
    doc_ids = List[Int](length=dims * n_rows, fill=0)
    var doc_p = rebind[GbdtIntPtr](doc_ids.unsafe_ptr())
    var total = dims * n_rows
    var units = _gbdt_units(total, total)
    var chunk = host_predict_chunk(total, units)

    def ids(unit: Int) {imm chunk, imm total, imm n_rows, imm doc_p}:
        for k in range(unit * chunk, min(total, (unit + 1) * chunk)):
            doc_p[unsafe_offset=k] = k % n_rows

    host_parallelize(ids, units)
    _ = len(doc_ids)
    part_bounds = List[Int]()
    part_bounds.append(0)
    for d in range(dims):  # driver-loop: over the approx dimensions (two parts each)
        part_bounds.append((d + 1) * n_rows)
        part_bounds.append((d + 1) * n_rows)
    var bits = 0
    while (1 << bits) < 2 * dims:
        bits += 1
    return bits


def _dims_planes(
    stats: List[Float32], n_rows: Int, dims: Int, mut planes: List[Float32]
):
    """`dims_planes_kernel` on the host: `planes[k] = stats[k % n_rows]`
    (the weight plane once per dimension) and `planes[dims * n_rows + k] =
    stats[n_rows + k]` (gradient planes 1..dims end to end), for every
    position `k < dims * n_rows`, in `_gbdt_units` contiguous ranges."""
    var total = dims * n_rows
    var units = _gbdt_units(total, 2 * total)
    var chunk = host_predict_chunk(total, units)
    var src = rebind[HostF32Ptr](stats.unsafe_ptr())
    var dst = rebind[HostF32Ptr](planes.unsafe_ptr())

    def move_rows(unit: Int) {imm chunk, imm total, imm n_rows, imm src, imm dst}:
        for k in range(unit * chunk, min(total, (unit + 1) * chunk)):
            dst[unsafe_offset=k] = src[unsafe_offset=k % n_rows]
            dst[unsafe_offset=total + k] = src[unsafe_offset=n_rows + k]

    host_parallelize(move_rows, units)
    _ = len(stats)
    _ = len(planes)


def gbdt_class_count(y: List[Float32], n_rows: Int) raises -> Int:
    """The class count of a MultiClass or MultiClassOneVsAll fit's dense class
    codes, and the refusal of the FIRST row that is not one. One pass, the
    rows split over the host workers (each keeps its largest code and its
    first bad row; the ranges ascend, so the first worker with one names it)."""
    var units = _gbdt_units(n_rows, n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var largest = List[Int](length=units, fill=-1)
    var bad = List[Int](length=units, fill=-1)
    var y_p = rebind[HostF32Ptr](y.unsafe_ptr())
    var largest_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(largest.unsafe_ptr()))
    var bad_p = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(bad.unsafe_ptr()))

    def scan(unit: Int) {imm chunk, imm n_rows, imm y_p, imm largest_p, imm bad_p}:
        var mx = -1
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            var v = y_p[unsafe_offset=r]
            var code = Int(v)
            if v < Float32(0.0) or Float32(code) != v:
                bad_p[unsafe_offset=unit] = r
                break
            mx = max(mx, code)
        largest_p[unsafe_offset=unit] = mx

    host_parallelize(scan, units)
    var mx = -1
    for u in range(units):  # small-loop(the workers' answers)
        if bad[u] >= 0:
            raise Error(
                "MultiClass label at row " + String(bad[u])
                + (" is negative" if y[bad[u]] < Float32(0.0) else " is not an integer")
                + "; labels are dense class codes 0..k-1"
            )
        mx = max(mx, largest[u])
    _ = len(largest)  # written through their addresses above
    _ = len(bad)
    _ = len(y)
    if mx < 1:
        raise Error(
            "the multiclass family needs at least two classes; the labels"
            " reach only " + String(mx + 1)
        )
    return mx + 1


def gbdt_multi_host_fit[
    # (lane w1074b) rsm below 1: `gbdt_oracle.mojo::gbdt_host_boost`'s
    # instantiation of the same name (each level's draw of features; the
    # cells of the others taken out of the level's winner, or, under the
    # pointwise searcher, out of its candidates). The `False` one is the
    # loop as it was.
    level_draws: Bool = False,
    # (lane w1089h) monotone constraints on MultiRMSE's symmetric trees
    # (`greedy_subsets_searcher/isotonic_body.mojo` rule 6): every level's
    # candidates scored under the projection, one output at a time, the
    # leaves their own, the model shrunk before every tree after the first;
    # the device's `fit_with_test[.., True]`. The `False` one is the loop as
    # it was.
    monotone: Bool = False,
](
    x_colmajor: List[Float32],
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    params: GbdtHostParams,
    objective: Int,
    class_weights: List[Float32],
    # the held-out pool (`GbdtHostEval.none()` for none; lane
    # gbdt-cpu-rest-2, 2026-11-23)
    eval: GbdtHostEval,
    bootstrap_kind: Int = -1,
    bootstrap_param: Float32 = Float32(1.0),
    random_strength: Float32 = Float32(0.0),
    # MultiRMSE's target dimension; `y` then holds that many dim-major planes
    target_dim: Int = 1,
    # the sample weights in row order, empty for none (lane gbdt-cpu-rest,
    # 2026-11-23): the device's one `weights` column, which the class
    # weights multiply (`train`'s product, data_providers.cpp:168)
    sample_weights: List[Float32] = List[Float32](),
    # the per-tree feature sample (lane gbdt-cpu-rest-2, 2026-11-23)
    feature_fraction: Float64 = 1.0,
    # the split score (lane gbdt-cpu-rest-4-sym, 2026-11-23): Cosine or L2;
    # the second-order scores are refused on both columns in `fit_with_test`'s
    # words (their `CB_ENSURE(!secondDerAsWeights)`)
    score_function: Int = SCORE_FUNCTION_COSINE,
    # the categorical arm (lane gbdt-cpu-rest-4-cat, 2026-11-23): one flag
    # per input feature (bit 0 categorical, bit 1 one-hot; empty: numeric)
    # and `train`'s CTR options
    flags: List[UInt32] = List[UInt32](),
    permutation_count: Int = -1,
    ctr_estimation_permutation_id: Int = -1,
    max_ctr_complexity: Int = 1,
    # the leaf walker (lane gbdt-cpu-rest-4-tail, 2026-11-23): Newton or
    # Gradient at the count `set_leaves_estimation_default` resolves
    # (Newton 1 on all three; Gradient 10 on MultiClass / OneVsAll, 1 on
    # MultiRMSE), the device's `device_multi_walk_estimate`
    leaf_method: Int = LEAF_ESTIMATION_NEWTON,
    leaf_iterations: Int = 1,
    # the structure searcher (lane gbdt-pw-multiclass, 2026-11-23): False the
    # greedy subsets searcher; True the doc-parallel (pointwise) searcher on
    # MultiClass, MultiClassOneVsAll and MultiRMSE, every approx dimension's score
    # summed (`_ordered_tree_structure(dim_count=...)`), the device's
    # pointwise arm statement for statement
    use_pointwise_searcher: Bool = False,
    # lane w707: empty, or the kept model of a warm fit (its grid, its scores)
    warm: List[GbdtHostWarm] = List[GbdtHostWarm](),
    # lane w707b: MultiClass starts at the log of each class's share
    # (`calc_class_starts`; boost_from_average=True), else at 0; a warm fit
    # at its kept model's scores whatever it says. (lane w1089) MultiRMSE
    # starts each target dimension at its mean (`calc_target_starts`)
    from_shares: Bool = False,
    # (lane w1074b) CatBoost's rsm and the seed that keys its draws; read by
    # the `level_draws` instantiation only
    level_rsm: Float64 = 1.0,
    draw_seed: UInt64 = UInt64(0),
    # (lane w1089h) the fit's one spec, over the caller's features; read by
    # the `monotone` instantiation only
    split_constraints: List[TSplitConstraints] = List[TSplitConstraints](),
) raises -> GbdtHostMultiFit:
    """`train` then `fit_with_test` on the covered configurations.

    CATEGORICAL COLUMNS (`flags` not empty; lane gbdt-cpu-rest-4-cat,
    2026-11-23): the columns, grids, tables and one compressed index per
    permutation are `gbdt_oracle_ctr.mojo::gbdt_ctr_host_prelude`'s, as
    `train` builds them for the device's `fit_with_test`; the loop then
    runs `gbdt_host_boost`'s permutation statements at `dim` values per
    leaf (the learn permutation off `TRandom(iteration + seed)`, one cursor
    per permutation, every permutation estimating the tree on its own
    partition, the model the estimation permutation's leaves), the
    tree-CTR levels at `stat_count` planes (`_tree_ctr_levels_host`) when
    `max_ctr_complexity` is above 1, and `gbdt_ctr_host_tail` for the
    model's combination columns. A numeric fit is one permutation and no
    combinations: the statements it always ran.

    `eval` is the HELD-OUT arm (lane gbdt-cpu-rest-2), the statements of
    `gbdt_oracle.mojo::gbdt_host_boost` at `dim` values per leaf: the test
    rows binarized against the fit's grid, the test cursor `dim` planes of
    `n_eval` from zero (`CreateCursors`; no boost from average here), the
    last tree's `2^depth * dim` stored values added `[d * n + row] +=
    [leaf * dim + d]` (`compute_bins_and_add_kernel` at the cursor stride),
    the held-out loss through the SAME value-and-der launch the learn loss
    uses at unit weight (`_test_loss_enqueue`), the detector and
    `ShrinkToBestIteration`. MultiRMSE's held-out targets are `target_dim`
    dim-major planes, as `y`.

    `feature_fraction` below 1 is the device's per-tree feature sample
    through `_sample_tree_folds` and `_ns_project_index`, as
    `gbdt_host_boost` runs it."""
    if len(sample_weights) != 0 and len(sample_weights) != n_rows:
        raise Error("sample_weight size mismatch")
    if score_function == SCORE_FUNCTION_NEWTON_L2 or score_function == SCORE_FUNCTION_NEWTON_COSINE:
        # `fit_with_test`'s words (`doc_parallel_boosting.mojo`)
        raise Error(
            "MultiClass loss doesn't support second derivatives in tree"
            " structure search currently; pass score_function='Cosine'"
            " or 'L2'"
        )
    if score_function != SCORE_FUNCTION_COSINE and score_function != SCORE_FUNCTION_L2:
        raise Error(
            "score_function has no calcer here; only Cosine, NewtonCosine, L2"
            " and NewtonL2 are implemented"
        )
    if n_rows < 1 or n_features < 1:
        raise Error("train requires at least one row and one feature")
    if len(x_colmajor) != n_rows * n_features:
        raise Error("x_colmajor size mismatch")
    var is_mrmse = objective == GBDT_OBJ_MULTIRMSE
    if target_dim != 1 and not is_mrmse:
        raise Error("a multi-dimensional target is read only by MultiRMSE")
    if len(y) != n_rows * target_dim:
        raise Error("y size mismatch")
    if is_mrmse and target_dim < 2:
        # `CB_ENSURE(NumClasses > 1, ...)` (`multiclass_targets.h:167`)
        raise Error(
            "Only one class found, can't learn multiclass objective"
            " (MultiRMSE needs a target dimension >= 2)"
        )
    if is_mrmse and len(class_weights) > 0:
        raise Error("class_weights do not apply to loss_function='MultiRMSE'")
    # `NumClasses = GetTargetDimension()` (`multiclass_targets.h:155-156`)
    var num_classes = target_dim if is_mrmse else gbdt_class_count(y, n_rows)
    var has_class_weights = len(class_weights) > 0
    if has_class_weights and len(class_weights) != num_classes:
        raise Error(
            "class_weights takes " + String(num_classes)
            + " entries, got " + String(len(class_weights))
        )
    var has_weights = has_class_weights or len(sample_weights) > 0
    var weights: List[Float32]
    if len(sample_weights) > 0:
        weights = sample_weights.copy()
    else:
        weights = List[Float32](length=n_rows, fill=Float32(1.0))
    if has_class_weights:
        _class_weight_rows(y, class_weights, n_rows, weights)
    # THE WEIGHTED L2 (lane w3f2-gbdtw, 2026-11-24): `train`'s
    # `device_weighted_l2` over the same column (sample times class weight),
    # once per fit; unweighted, `params.l2_leaf_reg` exactly
    var l2_reg = params.l2_leaf_reg
    if has_weights:
        l2_reg = host_weighted_l2(l2_reg, weights, n_rows)
    var is_mc = objective == GBDT_OBJ_MULTICLASS
    var dim = num_classes - 1 if is_mc else num_classes
    var stat_count = 1 + dim
    var starts = List[Float64]()
    if from_shares and is_mc and len(warm) == 0:
        starts = calc_class_starts(y, weights, has_weights, num_classes)
    elif from_shares and is_mrmse and len(warm) == 0:
        # (lane w1089) each target dimension's own weighted mean
        starts = calc_target_starts(y, weights, has_weights, n_rows, target_dim)

    # ---- the HELD-OUT arm (gbdt/host/gbdt_oracle_eval.mojo) ----
    ref ev = eval
    var has_test = ev.n_rows > 0
    if has_test:
        if len(ev.x_colmajor) != ev.n_rows * n_features:
            raise Error("eval_set x_colmajor size mismatch")
        # (lane w1089b) MultiRMSE's held-out targets are `target_dim` planes
        if len(ev.y) != ev.n_rows * target_dim:
            raise Error("eval_set y size mismatch")
    var n_eval = ev.n_rows if has_test else 1

    # ---- the columns, the grid, the layout and one compressed index per
    # permutation. A numeric fit: the float grid over the input, ONE index
    # (the loop below is then statement for statement the one this function
    # held before the categorical arm). A CATEGORICAL fit (lane
    # gbdt-cpu-rest-4-cat, 2026-11-23): `train`'s column loop through the
    # one host spelling every categorical fit shares
    # (`gbdt_oracle_ctr.mojo::gbdt_ctr_host_prelude`: the one-hot and CTR
    # columns, the per-permutation CTR columns, the tables, the tree-CTR
    # slots at `max_ctr_complexity` above 1, the held-out index off the
    # final tables), as the device's `train` builds them before the same
    # `fit_with_test` ----
    var cat_arm = len(flags) != 0
    var grid = GbdtHostGrid(List[List[Float32]](), List[Int](), List[Int]())
    var cindexes = List[List[UInt32]]()
    var test_cindex = List[UInt32]()
    var one_hot = List[Bool]()
    var tables = List[TCtrValueTable]()
    var tree_ctr = List[GbdtTreeCtrHost]()
    var est_p = 0
    var n_base_columns = n_features
    var ctr_column_count = 0
    var layout: CompressedIndexLayout
    # (lane w1089h) the monotone signs over the fit's columns, built by the
    # `monotone` instantiation only (an empty list otherwise, never read)
    var mono_signs = List[Int32]()
    comptime if monotone:
        if len(split_constraints) != 1 or not is_mrmse or use_pointwise_searcher:
            raise Error(
                "gbdt_multi_host_fit: the instantiation of monotone"
                " constraints on symmetric trees was taken for another fit"
                " (an internal bookkeeping fault; please report it)"
            )
        # a numeric fit's columns are the caller's features
        mono_signs = split_constraints[0].monotone.copy()
    if cat_arm:
        # the CTR target plane: one target per row, for MultiRMSE the last
        # dimension's, as CatBoost's category statistics read it (`train`,
        # lane w1089b)
        var y_ctr = List[Float32](length=n_rows, fill=Float32(0.0))
        _ctr_copy_into(y, (target_dim - 1) * n_rows, n_rows, y_ctr, 0)
        var shape = gbdt_ctr_host_prelude(
            x_colmajor, y_ctr, n_rows, n_features, params, flags,
            permutation_count, ctr_estimation_permutation_id, 1,
            ev.x_colmajor, ev.n_rows if has_test else 0, max_ctr_complexity,
            grid, cindexes, test_cindex, one_hot, tables, tree_ctr, List[GbdtHostGrid](),
        )
        est_p = shape.est_perm
        n_base_columns = shape.n_base_columns
        ctr_column_count = shape.ctr_column_count
        layout = shape.layout.copy()
        comptime if monotone:
            # (lane w1089h) the signs moved to the fit's columns and admitted
            # over them, `gbdt_ctr_host_fit`'s statements
            var moved = split_constraints_on_columns(
                split_constraints[0], shape.column_src, n_features,
                shape.ctr_column, shape.ctr_feature,
            )
            moved.check_symmetric_fit(
                shape.n_columns, one_hot, True, False,
                leaf_method == LEAF_ESTIMATION_NEWTON or leaf_method == LEAF_ESTIMATION_GRADIENT,
                False, True,
            )
            mono_signs = moved.monotone.copy()
    else:
        if len(warm) == 1:
            grid = warm[0].grid()
        else:
            grid = gbdt_host_grid(
                x_colmajor, n_rows, n_features, params.border_count,
                params.border_build_max_samples, params.random_seed, params.nan_mode,
                params.border_type,
            )
        one_hot = List[Bool](length=n_features, fill=False)
        layout = build_layout(grid.fold_counts, one_hot)
        cindexes.append(
            _binarize_columns(x_colmajor, n_rows, n_features, grid, layout)
        )
        if has_test:
            test_cindex = _binarize_columns(
                ev.x_colmajor, ev.n_rows, n_features, grid, layout
            )
    #: the layout's columns: the input features on a numeric fit; the
    #: model's base columns and the tree-CTR slots on a categorical one
    var n_cols = len(grid.fold_counts)
    var perm_count = len(cindexes)
    var tree_on = len(tree_ctr) == 1
    if tree_on and use_pointwise_searcher:
        # `fit_with_test`'s words (gbdt/methods/doc_parallel_boosting.mojo)
        raise Error(
            "max_ctr_complexity above 1 (feature combinations) is grown"
            " by the greedy searcher; use_pointwise_searcher does not"
            " mint combinations"
        )
    var blocks = blocks_for(layout, n_rows)
    var hist_cells = layout.hist_cells
    var bf_feature = List[Int](length=hist_cells, fill=0)
    var bf_bin = List[Int](length=hist_cells, fill=0)
    for f in range(n_cols):  # driver-loop: over the layout's columns and their borders
        ref lf = layout.features[f]
        for b in range(Int(lf.folds)):
            bf_feature[Int(lf.first_fold_index) + b] = f
            bf_bin[Int(lf.first_fold_index) + b] = b

    var test_cursor = gbdt_start_planes(starts, dim, n_eval)
    var test_stats = List[Float32](length=stat_count * n_eval, fill=Float32(0.0))
    var test_blocks = (n_eval + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var test_fv_part = List[Float32](length=test_blocks, fill=Float32(0.0))
    var test_mag_part = List[Float32](length=2 * test_blocks, fill=Float32(0.0))
    var detector = gbdt_eval_detector(ev)
    var test_losses = List[Float64]()
    var stopped_early = False
    var feat_offset = List[UInt32](length=n_cols, fill=UInt32(0))
    var feat_mask = List[UInt32](length=n_cols, fill=UInt32(0))
    var feat_shift = List[UInt32](length=n_cols, fill=UInt32(0))
    var feat_one_hot = List[Bool](length=n_cols, fill=False)
    for f in range(n_cols):  # driver-loop: over the features (one record each)
        feat_offset[f] = layout.features[f].offset
        feat_mask[f] = layout.features[f].mask
        feat_shift[f] = layout.features[f].shift
        feat_one_hot[f] = layout.features[f].one_hot_feature

    # ---- the per-tree feature sample's state (`gbdt_host_boost`'s) ----
    var ff_on = feature_fraction < 1.0
    var s_layout = layout.copy()
    var s_blocks = blocks.copy()
    var s_hist_cells = hist_cells
    var s_bf_feature = bf_feature.copy()
    var s_bf_bin = bf_bin.copy()
    var full_cindex = List[UInt32]()
    # (lane w1089b) the pinned layout of a fit with feature combinations:
    # `gbdt_host_boost`'s statements
    var ff_masks = ff_on and tree_on
    comptime if not level_draws:
        if ff_masks:
            raise Error(
                "gbdt_multi_host_fit: feature_fraction below 1 with feature"
                " combinations runs the instantiation that draws features a"
                " level (an internal bookkeeping fault; please report it)"
            )
    var feature_random = TRandom(params.random_seed ^ UInt64(0x4645415455524553))
    # (lane w1074b) the fit's level draw over the search's columns: built by
    # the `level_draws` instantiation only (an empty list otherwise)
    var level_draw = List[TSplitDraw]()
    var level_folds = List[Int]()
    comptime if level_draws:
        if tree_on:
            # (lane w1074c) feature combinations: the draw is the level
            # loop's, held in the fit's tree-CTR state
            # (`gbdt_oracle.mojo` `_tree_ctr_levels_host[True]`, which begins
            # its trees itself); the refusal of the pair stood here
            if len(tree_ctr[0].level_draw) == 0:
                tree_ctr[0].level_draw.append(
                    TSplitDraw(n_cols, level_rsm, draw_seed)
                )
        else:
            level_draw.append(TSplitDraw(n_cols, level_rsm, draw_seed))

    var max_depth = params.max_depth
    var max_leaves = 1 << max_depth
    var lr = params.learning_rate

    # one cursor per permutation, all from zero (`CreateCursors`,
    # `doc_parallel_boosting.mojo`); one on a numeric fit
    var cursors = List[List[Float32]]()
    for _ in range(perm_count):  # driver-loop: over the permutations
        cursors.append(gbdt_start_planes(starts, dim, n_rows))
    var stats = List[Float32](length=stat_count * n_rows, fill=Float32(0.0))
    var mse_blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var fv_part = List[Float32](length=mse_blocks, fill=Float32(0.0))
    var mag_part = List[Float32](length=2 * mse_blocks, fill=Float32(0.0))

    var losses = List[Float64]()
    var tree_split_offsets = List[Int]()
    tree_split_offsets.append(0)
    var split_features = List[Int]()
    var split_bins = List[Int]()
    var tree_leaf_offsets = List[Int]()
    tree_leaf_offsets.append(0)
    var model_leaves = List[Float32]()

    var boot_seeds = List[UInt64]()
    if bootstrap_kind >= 0:
        boot_seeds = gbdt_bootstrap_seeds(params.random_seed)
    var noise_rand = TRandom(params.random_seed)
    if len(warm) == 1:
        # lane w707, `fit_with_test`'s warm start: the scores and the random
        # streams where the kept stages left them
        if cat_arm or random_strength != Float32(0.0):
            raise Error(
                "a warm start continues a fit of numeric columns at one"
                " permutation without random_strength"
            )
        cursors[0] = warm[0].start.copy()
        if has_test:
            test_cursor = warm[0].test_start.copy()
        if bootstrap_kind >= 0:
            if bootstrap_kind != GBDT_BOOT_BERNOULLI:
                raise Error("a warm start continues the Bernoulli bootstrap only")
            gbdt_host_skip_bootstrap(boot_seeds, n_rows, warm[0].stages)
        gbdt_host_skip_trees(
            noise_rand, feature_random, grid.fold_counts, feature_fraction,
            warm[0].stages,
        )
        detector.replay_kept(warm[0].test_losses)

    # ---- the doc-parallel searcher's state (lane gbdt-pw-multiclass):
    # the dimensions' fold layout (`_dims_fold_shape`, the device's
    # `dims_search_folds`), the planes, the policy helpers and the feature
    # words of the fit's layout (the tree's on a sampled tree) ----
    var pw_dims = dim if use_pointwise_searcher else 0
    var pw_doc_ids = List[Int]()
    var pw_part_bounds = List[Int]()
    var pw_fold_bits = 0
    var pw_planes = List[Float32]()
    var pw_helpers = List[_PwHelper]()
    var pw_offset = List[Int]()
    var pw_shift = List[UInt32]()
    var pw_mask = List[UInt32]()
    var pw_one_hot = List[Bool]()
    var pw_tree_cindex = List[UInt32]()
    var pw_s_offset = List[Int]()
    var pw_s_shift = List[UInt32]()
    var pw_s_mask = List[UInt32]()
    if pw_dims > 0:
        pw_fold_bits = _dims_fold_shape(n_rows, pw_dims, pw_doc_ids, pw_part_bounds)
        pw_planes = List[Float32](length=2 * pw_dims * n_rows, fill=Float32(0.0))
        pw_helpers = _pw_helpers(layout, n_rows)
        _pw_feature_words(layout, n_rows, n_cols, pw_offset, pw_shift, pw_mask)
        var any_one_hot = False
        for f in range(n_cols):  # driver-loop: over the layout's columns
            if feat_one_hot[f]:
                any_one_hot = True
        if any_one_hot:
            pw_one_hot = feat_one_hot.copy()

    # `fit_loop_` (lane ab-loop-mode): the host clock read once before the
    # first round and once after the last (nothing inside the loop); the
    # rounds executed are the trees the loop added.
    # (lane w1089h) CatBoost's model shrink and the tree's signs; read by the
    # `monotone` instantiation only (`gbdt_host_boost`'s statements)
    var iso_shrink = Float64(1.0)
    var iso_cells = List[Int32]()
    var iso_signs = List[Int32]()
    comptime if monotone:
        iso_shrink = iso_model_shrink(lr)
    var fit_loop_t0 = fit_loop_start()
    for iteration in range(params.n_estimators):
        comptime if monotone:
            # before every iteration after the first every running prediction
            # times the fit's factor (rule 5); the stored leaves and the
            # starts once, after the loop
            if iteration > 0:
                var shrink_by = Float32(iso_shrink)
                for p in range(perm_count):  # driver-loop: over the permutations (one cursor each)
                    _iso_shrink_rows(cursors[p], shrink_by)
                if has_test:
                    _iso_shrink_rows(test_cursor, shrink_by)
        # ---- which permutation the STRUCTURE is searched on
        # (`doc_parallel_boosting.mojo`, `gbdt_host_boost`'s statements);
        # 0 on a one-permutation fit ----
        var learn_perm_count = perm_count - 1 if est_p != 0 else 1
        var learn_p = est_p
        if learn_perm_count > 1:
            var rnd = TRandom(UInt64(iteration) + params.random_seed)
            rnd.advance(10)
            learn_p = Int(rnd.next_uniform_l() % UInt64(learn_perm_count - 1))
        _multi_pass(
            objective, num_classes, y, weights, has_weights, cursors[learn_p],
            n_rows, True, True, stats, fv_part, mag_part,
        )
        var fv = _deterministic_sum_lanes(fv_part, 1, mse_blocks)[0]
        var mags = _deterministic_sum_lanes(mag_part, 2, mse_blocks)
        var noise_mult = Float64(0.0)
        if random_strength != Float32(0.0):
            # the device's one body (gbdt/methods/random_score_bodies.mojo;
            # this was a host libm restatement, lane gbdt-cpu-rest-2)
            noise_mult = score_model_length_mult(
                Float64(n_rows), iteration, params.learning_rate
            )
        var tree_seed = noise_rand.next_uniform_l()
        # the doc-parallel arm's score-noise deviation, from the
        # UNBOOTSTRAPPED planes (`ComputeWeakTarget`'s order): every approx
        # dimension, divided by the object count
        # (`compute_score_std_dev_planes`)
        var pw_std_dev = Float32(0.0)
        if pw_dims > 0 and noise_mult * Float64(random_strength) != 0.0:
            _dims_planes(stats, n_rows, pw_dims, pw_planes)
            pw_std_dev = Float32(
                noise_mult
                * _pointwise_target_std_dev(pw_planes, pw_dims * n_rows, n_rows)
                * Float64(random_strength)
            )
        if bootstrap_kind >= 0:
            var bm = _bootstrap_pass(bootstrap_kind, boot_seeds, stats, n_rows, bootstrap_param, stat_count)
            mags[0] = bm[0]
            mags[1] = bm[1]
        var fixed_scale = _choose_scale_from_magnitudes(mags[0], mags[1], n_rows)
        # the tree's structure and partition, from either searcher
        var row_index = List[Int]()
        var n_live = 1
        var tree_features = List[Int]()
        var tree_bins = List[Int]()
        var grown = 0
        var sizes = List[Int]()
        var offsets = List[Int]()
        if pw_dims > 0:
            # ---- the doc-parallel searcher on a multi-output loss (lane
            # gbdt-pw-multiclass, 2026-11-23; `doc_parallel_boosting.mojo`'s
            # pointwise arm at `pw_dims`): the bootstrapped planes, every
            # approx dimension on the fold axis (`_dims_planes`), every
            # gradient plane snapped onto the tree's grid, the single-task
            # search with the per-dimension score summed (and MultiClass's
            # pinned class), on the learn permutation's index or the tree's
            # feature sample. The partition is re-derived from the
            # structure below, on every permutation, as the device does ----
            _dims_planes(stats, n_rows, pw_dims, pw_planes)
            _snap_plane(pw_planes, pw_dims * n_rows, fixed_scale, pw_dims * n_rows)
            var pw_splits: List[_OrdSplit]
            if ff_on:
                _pw_sample_tree(
                    cindexes[learn_p], layout, grid, feat_one_hot, feature_fraction,
                    feature_random, n_rows, n_cols, pw_tree_cindex, pw_helpers,
                    pw_s_offset, pw_s_shift, pw_s_mask,
                )
                # ((lane w1074b) the search is this fit's: under rsm below 1
                # the one that draws features a level. (lane w1074c) Two
                # functions, chosen at compile time: the `else` is the call
                # this loop always made.)
                comptime if level_draws:
                    pw_splits = _ordered_tree_structure_drawn(
                        pw_tree_cindex, pw_helpers, max_depth, pw_planes,
                        pw_planes, pw_doc_ids, pw_part_bounds, 2 * pw_dims,
                        pw_fold_bits, fixed_scale, l2_reg,
                        pw_s_offset, pw_s_shift, pw_s_mask, pw_one_hot, False,
                        pw_std_dev, tree_seed, False, sw_off=0,
                        sg_off=pw_dims * n_rows, dim_count=pw_dims,
                        pinned_class=is_mc,
                        dims_cosine=score_function == SCORE_FUNCTION_COSINE,
                        level_rsm=level_rsm, draw_seed=draw_seed, draw_tree=iteration,
                    )
                else:
                    pw_splits = _ordered_tree_structure(
                        pw_tree_cindex, pw_helpers, max_depth, pw_planes,
                        pw_planes, pw_doc_ids, pw_part_bounds, 2 * pw_dims,
                        pw_fold_bits, fixed_scale, l2_reg,
                        pw_s_offset, pw_s_shift, pw_s_mask, pw_one_hot, False,
                        pw_std_dev, tree_seed, False, sw_off=0,
                        sg_off=pw_dims * n_rows, dim_count=pw_dims,
                        pinned_class=is_mc,
                        dims_cosine=score_function == SCORE_FUNCTION_COSINE,
                    )
            else:
                comptime if level_draws:
                    pw_splits = _ordered_tree_structure_drawn(
                        cindexes[learn_p], pw_helpers, max_depth, pw_planes,
                        pw_planes, pw_doc_ids, pw_part_bounds, 2 * pw_dims,
                        pw_fold_bits, fixed_scale, l2_reg,
                        pw_offset, pw_shift, pw_mask, pw_one_hot, False,
                        pw_std_dev, tree_seed, False, sw_off=0,
                        sg_off=pw_dims * n_rows, dim_count=pw_dims,
                        pinned_class=is_mc,
                        dims_cosine=score_function == SCORE_FUNCTION_COSINE,
                        level_rsm=level_rsm, draw_seed=draw_seed, draw_tree=iteration,
                    )
                else:
                    pw_splits = _ordered_tree_structure(
                        cindexes[learn_p], pw_helpers, max_depth, pw_planes,
                        pw_planes, pw_doc_ids, pw_part_bounds, 2 * pw_dims,
                        pw_fold_bits, fixed_scale, l2_reg,
                        pw_offset, pw_shift, pw_mask, pw_one_hot, False,
                        pw_std_dev, tree_seed, False, sw_off=0,
                        sg_off=pw_dims * n_rows, dim_count=pw_dims,
                        pinned_class=is_mc,
                        dims_cosine=score_function == SCORE_FUNCTION_COSINE,
                    )
            for level in range(len(pw_splits)):  # driver-loop: over the tree's levels
                tree_features.append(pw_splits[level].feature)
                tree_bins.append(pw_splits[level].bin)
            grown = len(pw_splits)
        else:
            _snap_gradients(stats, n_rows, stat_count, fixed_scale)  # lane/sym-quality
            var score_std_dev = Float32(0.0)
            if random_strength != Float32(0.0):
                score_std_dev = Float32(Float64(Float32(noise_mult * Float64(random_strength))) * _target_std_dev(stats, n_rows, stat_count, is_mc))
            var level_rand = TRandom(tree_seed)

            # ---- the per-tree feature sample (`feature_fraction < 1`) ----
            var tree_folds = List[Int]()
            if ff_on:
                tree_folds = _sample_tree_folds(
                    grid.fold_counts, feature_fraction, feature_random, grid.source
                )
            comptime if level_draws:
                if ff_masks:
                    tree_ctr[0].level_draw[0].leave_out(
                        tree_left_out(grid.fold_counts, tree_folds, grid.source)
                    )
            if ff_on and not ff_masks:
                s_layout = build_layout(tree_folds, feat_one_hot)
                s_blocks = blocks_for(s_layout, n_rows)
                full_cindex = _ns_project_index(
                    cindexes[learn_p], layout, s_layout, tree_folds, n_rows, n_cols
                )
                swap(full_cindex, cindexes[learn_p])
                s_hist_cells = s_layout.hist_cells
                s_bf_feature = List[Int](length=s_hist_cells, fill=0)
                s_bf_bin = List[Int](length=s_hist_cells, fill=0)
                for f in range(n_cols):  # driver-loop: over the features and their borders (the tree layout)
                    ref lf = s_layout.features[f]
                    for b in range(Int(lf.folds)):
                        s_bf_feature[Int(lf.first_fold_index) + b] = f
                        s_bf_bin[Int(lf.first_fold_index) + b] = b
            comptime if level_draws:
                if not tree_on:
                    # the draw's next tree over the layout this tree is
                    # searched on; with feature combinations the level loop
                    # begins it
                    level_folds.clear()
                    for f in range(n_cols):  # driver-loop: over the search's columns (the tree layout's fold counts)
                        level_folds.append(Int(s_layout.features[f].folds))
                    level_draw[0].begin_tree(level_folds)
            comptime if monotone:
                # (lane w1089h) this tree's cell signs over the layout it is
                # searched on, and its levels' signs so far (none)
                iso_cells = _iso_cell_signs(s_layout, mono_signs)
                iso_signs.clear()

            # ---- `run_tree_layout_traced` at `stat_count` planes (TWIN of the
            # loop in `gbdt_oracle.mojo::gbdt_host_fit`) ----
            row_index = List[Int](length=n_rows, fill=0)
            _identity_rows(row_index, n_rows)
            var p_off = List[Int](length=max_leaves, fill=0)
            var p_sz = List[Int](length=max_leaves, fill=0)
            p_sz[0] = n_rows
            var hist = List[Float32](
                length=max_leaves * stat_count * s_hist_cells, fill=Float32(0.0)
            )
            var ids_compute = List[Int](length=max_leaves, fill=0)
            var sub_from = List[Int](length=max_leaves, fill=0)
            var sub_what = List[Int](length=max_leaves, fill=0)
            var winners_score = List[Float32]()
            var winners_bf = List[UInt32]()
            n_live = 1
            # TREE CTRS: the level-synchronized levels at `stat_count` planes
            # (`run_tree_ctr_tree` at `1 + approx_dim`), which leave the
            # tree's splits in `tc_features` / `tc_bins` and the partition in
            # `row_index`, `stats`, `p_off`, `p_sz`; the fused loop below then
            # runs no level (`gbdt_host_boost`'s statements)
            var tc_features = List[Int]()
            var tc_bins = List[Int]()
            if tree_on:
                # ((lane w1074c) the level loop's instantiation is this
                # fit's: under rsm below 1 each level draws among its
                # candidates)
                n_live = _tree_ctr_levels_host[level_draws, False, monotone](
                    tree_ctr[0], cindexes, test_cindex, learn_p, s_layout, s_blocks,
                    s_bf_feature, s_bf_bin, n_rows, n_cols, max_depth,
                    l2_reg, score_std_dev, fixed_scale, level_rand,
                    row_index, stats, p_off, p_sz, tc_features, tc_bins,
                    score_function=score_function, stat_count=stat_count,
                    multiclass_optimization=is_mc, cell_signs=iso_cells,
                )
            ref cindex = cindexes[learn_p]
            for depth in range(0 if tree_on else max_depth):
                var level_seed = level_rand.next_uniform_l()
                var half = n_live // 2
                var planned = depth > 0
                var compute = List[Int]()
                if planned:
                    for j in range(half):
                        compute.append(ids_compute[j])
                else:
                    for j in range(n_live):
                        compute.append(j)

                var block_first_bin = 0
                for b in range(len(s_blocks)):
                    ref blk = s_blocks[b]
                    var total = 0
                    for k in range(blk.count()):
                        total += Int(blk.folds[k])
                    if blk.policy == POLICY_BINARY:
                        _binary_block_n(
                            blk, block_first_bin, s_hist_cells, stat_count, compute,
                            depth, p_off, p_sz, row_index, stats, cindex, n_rows,
                            fixed_scale, hist,
                        )
                    elif blk.policy == POLICY_HALF_BYTE:
                        _half_byte_block_n(
                            blk, block_first_bin, s_hist_cells, stat_count, compute,
                            depth, p_off, p_sz, row_index, stats, cindex, n_rows,
                            fixed_scale, hist,
                        )
                    elif blk.policy == POLICY_ONE_BYTE:
                        _one_byte_block_n(
                            blk, block_first_bin, s_hist_cells, stat_count, compute,
                            p_off, p_sz, row_index, stats, cindex, s_layout, n_rows,
                            fixed_scale, hist,
                        )
                    block_first_bin += total

                # the device scan kernel's body over the computed leaves, every plane
                _scan_histograms(hist, s_hist_cells, stat_count, compute, s_layout, n_cols)

                # the device subtraction kernel's body: the larger sibling, in place
                if planned and half > 0:
                    _subtract_histograms(hist, s_hist_cells, sub_from, sub_what, half, stat_count)

                # `compute_partition_stats` over the live leaves, at the chunk
                # count of `stat_count` planes (`_stat_chunks`)
                var part_stats = _partition_stats_level(
                    stats, n_rows, stat_count,
                    _stat_chunks(stat_count),
                    p_off, p_sz, n_live,
                )

                # the score and the device winner
                var gains: List[Float32]
                comptime if monotone:
                    # (lane w1089h) every candidate under the projection, in
                    # the linear order of the tree so far, one output at a
                    # time (`iso_optimal_splits_kernel`)
                    var iso_order = iso_linear_order(iso_signs)
                    gains = _iso_gains(
                        score_function, hist, s_hist_cells, part_stats, n_live,
                        l2_reg, score_std_dev, level_seed, s_bf_feature,
                        iso_order, 1 << iso_level_masks(iso_signs)[2], iso_cells,
                        stat_count,
                    )
                else:
                    gains = _cosine_gains_n(
                        hist, s_hist_cells, stat_count, part_stats, n_live,
                        l2_reg, is_mc, score_std_dev, level_seed, s_bf_feature,
                        score_function == SCORE_FUNCTION_L2,
                    )
                comptime if level_draws:
                    level_draw[0].draw_level(depth)
                    level_draw[0].mask_level_gains(
                        s_bf_feature, gains, s_hist_cells, -GBDT_FLOAT32_MAX
                    )
                var best_bin = _gain_winner(gains, s_hist_cells)
                var best_gain = -GBDT_FLOAT32_MAX
                if best_bin != GBDT_SENTINEL:
                    best_gain = gains[Int(best_bin)]
                if best_bin != GBDT_SENTINEL:
                    winners_score.append(ftz(best_gain))
                else:
                    winners_score.append(ftz(-GBDT_FLOAT32_MAX))
                winners_bf.append(best_bin)
                comptime if monotone:
                    # (lane w1089h) the level's sign: its winner's cell's (0
                    # for a winner that names no cell)
                    var level_sign = Int32(0)
                    if best_bin != GBDT_SENTINEL:
                        level_sign = iso_cells[Int(best_bin)]
                    iso_signs.append(level_sign)
                var bf_split = 0
                if best_bin != GBDT_SENTINEL:
                    bf_split = Int(best_bin)

                var split_f = s_bf_feature[bf_split] if s_hist_cells > 0 else 0
                var split_b = s_bf_bin[bf_split] if s_hist_cells > 0 else 0
                ref sfeat = s_layout.features[split_f]
                # the split chain, every live leaf, every plane
                _split_level(
                    cindex, Int(sfeat.offset) * n_rows, sfeat.mask << sfeat.shift,
                    UInt32(split_b) << sfeat.shift, sfeat.one_hot_feature, n_rows,
                    n_live, s_hist_cells, row_index, stats, p_off, p_sz, hist,
                    ids_compute, sub_from, sub_what, stat_count,
                )
                n_live = n_live * 2

            if ff_on and not ff_masks:
                # the whole index back: every permutation's estimation reads
                # its own
                swap(full_cindex, cindexes[learn_p])
            tree_features = List[Int]()
            tree_bins = List[Int]()
            grown = 0
            if tree_on:
                # accepted level by level, each gate applied before the next
                # level was searched: nothing was speculated, nothing rolls back
                for i in range(len(tc_features)):  # driver-loop: over the tree's levels
                    tree_features.append(tc_features[i])
                    tree_bins.append(tc_bins[i])
                grown = len(tc_features)
            for d in range(0 if tree_on else max_depth):
                var best_score = winners_score[d]
                var best_bin_u = winners_bf[d]
                if best_bin_u == GBDT_SENTINEL or Int(best_bin_u) >= s_hist_cells:
                    raise Error(
                        # the one text, both columns (lane gbdt-units-10)
                        infinite_score_message(d, 1 << d)
                    )
                var cf_ = s_bf_feature[Int(best_bin_u)]
                var cb_ = s_bf_bin[Int(best_bin_u)]
                if not (best_score > Float32(0.0)):
                    break
                var repeated = False
                for i in range(len(tree_features)):
                    if tree_features[i] == cf_ and tree_bins[i] == cb_:
                        repeated = True
                if repeated:
                    break
                tree_features.append(cf_)
                tree_bins.append(cb_)
                grown += 1
            if grown < max_depth and not tree_on:
                var live = n_live
                for _ in range(max_depth - grown):
                    var h2 = live // 2
                    for i in range(h2):
                        p_sz[i] = p_sz[i] + p_sz[h2 + i]
                    live = h2
                n_live = live
            sizes = List[Int]()
            offsets = List[Int]()
            var covered_rows = 0
            for i in range(n_live):
                sizes.append(p_sz[i])
                offsets.append(p_off[i])
                covered_rows += p_sz[i]
            if covered_rows != n_rows:
                raise Error(
                    "gbdt host: the final leaf partitions cover "
                    + String(covered_rows) + " of " + String(n_rows) + " rows"
                )

        # ---- the estimation task, ONE PER PERMUTATION (`gbdt_host_boost`'s
        # statements, `doc_parallel_boosting.mojo`): the learn permutation
        # over the searcher's partition, the others over the partition off
        # the model on their own index; every cursor takes its own
        # `round(leaf * rate)`, the model the estimation permutation's.
        # `add_model_value_kernel`: `[leaf * dim + d]` into `[d * n + row]` ----
        var scaled = List[Float32]()
        for p in range(perm_count):  # driver-loop: over the permutations
            var p_scaled: List[Float32]
            if p == learn_p and pw_dims == 0:
                var estimated = _estimate_multi(
                    objective, num_classes, y, weights, has_weights, cursors[p],
                    row_index, offsets, sizes, n_rows, l2_reg,
                    leaf_method, leaf_iterations,
                )
                p_scaled = rescale_apply_leaves_host(
                    cursors[p], estimated, lr, row_index, offsets, sizes,
                    n_live, dim, n_rows,
                )
            else:
                var part = _partition_for_model(
                    cindexes[p], layout, tree_features, tree_bins, grown, n_rows
                )
                var estimated = _estimate_multi(
                    objective, num_classes, y, weights, has_weights, cursors[p],
                    part.row_index, part.offsets, part.sizes, n_rows,
                    l2_reg, leaf_method, leaf_iterations,
                )
                p_scaled = rescale_apply_leaves_host(
                    cursors[p], estimated, lr, part.row_index, part.offsets,
                    part.sizes, len(part.sizes), dim, n_rows,
                )
            if p == est_p:
                scaled = p_scaled.copy()
        for i in range(grown):
            split_features.append(tree_features[i])
            split_bins.append(tree_bins[i])
        tree_split_offsets.append(len(split_features))
        for i in range(len(scaled)):
            model_leaves.append(scaled[i])
        tree_leaf_offsets.append(len(model_leaves))

        # ---- `AppendModels(..., testCursor)` and the detector ----
        if has_test:
            if grown > 0:
                var test_bins = gbdt_eval_test_bins(
                    test_cindex, n_eval, tree_features, tree_bins,
                    feat_offset, feat_mask, feat_shift, feat_one_hot,
                )
                gbdt_eval_add_tree(test_cursor, test_bins, scaled, dim)
            # `_test_loss_enqueue`: the learn loss's own launch, the held-out
            # rows at their weights (unit when none)
            _multi_pass(
                objective, num_classes, ev.y, ev.weights, len(ev.weights) > 0, test_cursor,
                n_eval, True, False, test_stats, test_fv_part, test_mag_part,
            )
            var t_fv = _deterministic_sum_lanes(test_fv_part, 1, test_blocks)[0]
            var t_loss = -Float64(t_fv) / ev.loss_weight
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                # their break is BEFORE the learn loss append
                stopped_early = True
                if detector.is_sklearn() and iteration > 0:
                    # lane w707: one loss per kept stage for a scikit-learn
                    # class (`fit_with_test`'s statement)
                    losses.append(-Float64(fv) / Float64(n_rows))
                break

        if len(losses) < params.n_estimators:
            var v = Float64(fv)
            if iteration + 1 > 1:
                losses.append(-v / Float64(n_rows))
    var fit_loop = fit_loop_stop(fit_loop_t0, len(tree_split_offsets) - 1)

    # the ESTIMATION permutation's cursor (the only one on a numeric fit)
    _multi_pass(
        objective, num_classes, y, weights, has_weights, cursors[est_p], n_rows,
        True, False, stats, fv_part, mag_part,
    )
    var final_fv = _deterministic_sum_lanes(fv_part, 1, mse_blocks)[0]
    losses.append(-Float64(final_fv) / Float64(n_rows))
    # ---- `ShrinkToBestIteration` (`gbdt/train.mojo:2241-2254`) ----
    var shrink_to = gbdt_eval_shrink_point(
        test_losses, ev.want_best_model, ev.best_model_min_trees
    )
    var n_trees = len(tree_split_offsets) - 1
    if 0 < shrink_to and shrink_to < n_trees:
        while len(tree_split_offsets) - 1 > shrink_to:
            _ = tree_split_offsets.pop()
            _ = tree_leaf_offsets.pop()
        split_features.resize(
            tree_split_offsets[len(tree_split_offsets) - 1], 0
        )
        split_bins.resize(tree_split_offsets[len(tree_split_offsets) - 1], 0)
        model_leaves.resize(
            tree_leaf_offsets[len(tree_leaf_offsets) - 1], Float32(0.0)
        )
    comptime if monotone:
        # (lane w1089h) the model shrink of the stored leaves and of every
        # output's start, over the trees the model keeps (`train`'s
        # `_iso_shrink_model`)
        var iso_scales = iso_shrink_scales(len(tree_leaf_offsets) - 1, iso_shrink)
        for t in range(len(tree_leaf_offsets) - 1):  # driver-loop: over the model's trees
            for i in range(tree_leaf_offsets[t], tree_leaf_offsets[t + 1]):  # driver-loop: over one tree's leaves
                model_leaves[i] = iso_shrunk_leaf(model_leaves[i], iso_scales[t])
        for d in range(len(starts)):  # driver-loop: over the outputs
            starts[d] = starts[d] * iso_scales[0]
    # TREE CTRS: the model's columns (`gbdt_ctr_host_tail`, the CTR
    # Logloss / RMSE fit's statements); a numeric fit and one without
    # combinations keep the grid's columns
    var cols = gbdt_ctr_host_tail(
        tree_ctr, tree_split_offsets, split_features, grid.fold_counts,
        grid.borders, grid.nan_treatment, one_hot, n_base_columns,
    )
    var model = GbdtHostMultiModel(
        cols.fold_counts.copy(), cols.borders.copy(), cols.nan_treatment.copy(),
        tree_split_offsets^, cols.split_features.copy(), split_bins^,
        tree_leaf_offsets^, model_leaves^, losses^, dim,
    )
    return GbdtHostMultiFit(
        model^,
        GbdtHostEvalFit(test_losses^, detector.best_iteration, stopped_early),
        cols.one_hot.copy(), tables^, ctr_column_count,
        cols.combination_ctrs.copy(), fit_loop^, starts^,
    )


def gbdt_multi_host_model_text_ctr(r: GbdtHostMultiFit) raises -> String:
    """`model_text` for a categorical multiclass fit (lane
    gbdt-cpu-rest-4-cat, 2026-11-23): the CTR fits' one writer
    (`gbdt_oracle_ctr.mojo::gbdt_ctr_host_model_text_of`: the `ctr_columns`
    header, `type ctr` / `type cat` feature records, the CTR and
    combination tables, `split_type take_bin` on a one-hot split) at `dim`
    values per leaf."""
    var m = GbdtHostModel(
        r.model.fold_counts.copy(), r.model.borders.copy(),
        r.model.nan_treatment.copy(), r.model.tree_split_offsets.copy(),
        r.model.split_features.copy(), r.model.split_bins.copy(),
        r.model.tree_leaf_offsets.copy(), r.model.leaf_values.copy(),
        r.model.losses.copy(), r.eval.best_iteration, r.eval.stopped_early,
    )
    return gbdt_ctr_host_model_text_of(
        m, r.one_hot, r.tables, r.ctr_column_count, r.combination_ctrs,
        r.model.dim,
    )


def gbdt_multi_host_model_text(m: GbdtHostMultiModel) raises -> String:
    """`gbdt_oracle.mojo::gbdt_host_model_text` with `dim` values per leaf
    (`model_text.mojo:601-670`)."""
    var n_features = len(m.fold_counts)
    var out = String("")
    out += "# mojolearn model. One record per line, keyword first.\n"
    out += "# Every float is <decimal>/<IEEE-754 bits in hex>; the BITS are\n"
    out += "# what is loaded, because this toolchain's decimal formatter\n"
    out += "# loses one ULP on ~0.46% of float32 values (measured).\n"
    out += "# Format and CTR seam: gbdt/models/model_text.mojo.\n"
    out += String("format ") + String("mojolearn-model") + " " + String(2) + "\n"
    out += (
        String("features ") + String(n_features) + " "
        + String(n_features) + "\n"
    )
    out += String("trees ") + String(m.n_trees()) + "\n"
    out += String("losses ") + String(len(m.losses)) + "\n"
    for f in range(n_features):
        var line = (
            String("feature ") + String(f) + " folds "
            + String(m.fold_counts[f]) + " one_hot " + String(0)
            + " type " + String("float")
            + " nan " + _nan_token(m.nan_treatment[f])
            + " borders " + String(len(m.borders[f]))
        )
        for b in range(len(m.borders[f])):
            line += " " + gbdt_f32_token(m.borders[f][b])
        out += line + "\n"
    for t in range(m.n_trees()):
        var lo = m.tree_split_offsets[t]
        var depth = m.tree_split_offsets[t + 1] - lo
        var leaf_lo = m.tree_leaf_offsets[t]
        var n_values = (1 << depth) * m.dim
        if m.tree_leaf_offsets[t + 1] - leaf_lo != n_values:
            raise Error(
                "tree " + String(t) + " has depth " + String(depth)
                + ", dim " + String(m.dim) + " and "
                + String(m.tree_leaf_offsets[t + 1] - leaf_lo)
                + " leaf values, not " + String(n_values)
            )
        out += (
            String("tree ") + String(t) + " depth " + String(depth)
            + " dim " + String(m.dim) + " weights " + String(0) + "\n"
        )
        for level in range(depth):
            out += (
                String("split ") + String(t) + " " + String(level) + " "
                + String(m.split_features[lo + level]) + " "
                + String(m.split_bins[lo + level]) + "\n"
            )
        for i in range(n_values):
            out += (
                String("leaf ") + String(t) + " " + String(i) + " "
                + gbdt_f32_token(m.leaf_values[leaf_lo + i]) + "\n"
            )
    for i in range(len(m.losses)):
        out += String("loss ") + String(i) + " " + gbdt_f64_token(m.losses[i]) + "\n"
    return out^
