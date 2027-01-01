# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The ExtraTrees HOST estimator entries: the independent host references
the checks hold the device to (`*_reference`) and the CPU-only install's
fits (`*_host_exact`, what `bindings/_mojolearn_trees_host.mojo` runs).

Moved out of `extratrees/estimator.mojo` (cpu-gpu-cleanup t-forest) because
that module is the GPU binding's and a GPU install must not import the host
trainers (`extratrees/impl/randomforest/host_forest.mojo`). Nothing here
changed: the plans are the same `classifier_plan` / `regressor_plan` both GPU
arms call, so every refusal is theirs.
"""

from extratrees.estimator import (
    ExtraTreesConfig,
    FitPlan,
    FitResult,
    classifier_plan,
    depth_cap_bound,
    regressor_plan,
)
from core.device_fold import host_sum_f32_fixed
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from ensemble.tree_class_weight import (  # class_weight='balanced_subsample'
    tree_drawn_weights_host, tree_drawn_weights_multi_host,
)
from extratrees.impl.decisiontree.flatnode import TreeMetaDataNode
from extratrees.impl.randomforest.randomforest import (
    Forest, bootstrap_draws, class_ids_for_host, resolve_n_sampled_rows, row_sample_for_host,
)
from extratrees.checks.fixed_point import choose_scale_drawn, quantize
from xtrees.common.label_bounds_host import MagnitudeBounds, host_label_bounds, weighted_label
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    weighted_label_scale_ratio,
    ET_MULTI_MAX_ACC,
    label_scale_exponent,
    quantize_label_word,
)
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from extratrees.impl.randomforest.host_forest import (
    fit_classification,
    fit_forest_exact,
    fit_regression,
)
from ensemble.forest_multi_output import multi_output_codes_first_bad


def fit_extra_trees_classifier_reference(
    x_col_major: List[Float32],
    labels: List[Float32],
    n_rows: Int32,
    n_features: Int32,
    n_classes: Int32,
    config: ExtraTreesConfig,
) raises -> FitResult:
    """Host reference for independent checks; public fit is GPU-only."""
    var plan = classifier_plan(config, n_rows, n_features)
    var forest = fit_classification(
        x_col_major,
        labels,
        n_rows,
        n_features,
        n_classes,
        plan.params,
        plan.n_trees,
        config.random_state,
        plan.bootstrap,
        plan.n_sampled_rows,
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


def fit_extra_trees_regressor_reference(
    x_col_major: List[Float32],
    y: List[Float32],
    n_rows: Int32,
    n_features: Int32,
    config: ExtraTreesConfig,
) raises -> FitResult:
    """Host reference for independent checks; public fit is GPU-only."""
    var plan = regressor_plan(config, n_rows, n_features)
    var forest = fit_regression(
        x_col_major,
        y,
        n_rows,
        n_features,
        plan.params,
        plan.n_trees,
        config.random_state,
        plan.bootstrap,
        plan.n_sampled_rows,
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


@fieldwise_init
struct HostRowWeights(Movable):
    """lane sk-kernels: the host column's `DeviceDataset.set_row_weights`."""

    var weighted: Bool
    var q: List[Int32]
    var min_weight_units: Int64
    var scale: Float64
    """lane sk-final: the power of two `q` is quantized at (1.0 unweighted)."""


def host_quantize_row_weights(
    weights: List[Float32], n_rows: Int, min_weight_fraction: Float64, draws: Int, one_tree: Bool = False,
    known_total: Float64 = 0.0,
) raises -> HostRowWeights:
    """`one_tree`: the weights are one tree's own draws (`fit_trees_balanced_host`): all 1.0 is weighted too, and
    `known_total` above 0 is their total without a sum.

    `DeviceDataset.set_row_weights` on the host: the same refusals in
    the same words, the same blocked binary64 total
    (`host_abs_sum_blocked`, `device_scan_weights`' order), all 1.0 an
    unweighted fit, the same power-of-two scale and `Int32(w * scale)`
    truncation, the same `min_weight_units`. `draws`: the rows a tree's
    bootstrap draws, 0 without one (`choose_scale_drawn`)."""
    if len(weights) != n_rows:
        raise Error("sample weights must be n_rows long")
    var all_unit = True
    for i in range(n_rows):
        var v = weights[i]
        if not (v >= Float32(0) and v <= Float32(3.4028234663852886e38)):
            raise Error("sample weights must be finite and nonnegative")
        if v != Float32(1):
            all_unit = False
    var bounds = MagnitudeBounds(known_total, 0.0)
    if not (known_total > 0.0):
        bounds = host_label_bounds(Int(weights.unsafe_ptr()), n_rows, draws > 0)
    var total = bounds.total
    if not (total > 0.0):
        raise Error("sample weights must have positive total")
    if all_unit and not one_tree:
        return HostRowWeights(False, List[Int32](), Int64(0), Float64(1.0))
    var scale = choose_scale_drawn(total, n_rows, draws, bounds.largest)
    if scale < Float64(1.1754943508222875e-38) or scale > Float64(1.7014118346046923e38):
        raise Error("sample weights exceed the Float32 fixed-point scale range")
    var fscale = Float32(scale)
    var q = List[Int32](capacity=n_rows)
    for i in range(n_rows):
        q.append(Int32(Int(weights[i] * fscale)))
    var mwu = Int64(0)
    if min_weight_fraction > 0.0:
        var units = min_weight_fraction * total * scale
        mwu = Int64(Int(units))
        if Float64(Int(mwu)) < units:
            mwu += 1
    return HostRowWeights(True, q^, mwu, scale)


def fit_trees_balanced_host(
    x_col_major: List[Float32], labels: List[Float32], class_ids: List[Int32], n_rows: Int32, n_features: Int32,
    n_classes: Int32, plan: FitPlan, config: ExtraTreesConfig, tree_start: Int, weights: List[Float32],
    n_outputs: Int = 1, stride: Int = 0,
) raises -> Forest:
    """The trees of a classifier fit with class_weight='balanced_subsample' and a bootstrap on the host column
    (extratrees/tree_balanced_device.mojo `fit_trees_balanced_device` restated): tree u's draws, their class weights
    counted over them (ensemble/tree_class_weight.mojo) times their sample weights (`weights`, empty: none), quantized at
    that tree's own scale, then the one-tree fit of `fit_forest_exact`, whose tree u is the forest's. The trees run in
    parallel over the host workers; each of their fits is one task. `n_outputs` above 1: `class_ids` holds the rows x
    n_outputs codes, `stride` classes an output, and `n_classes` is their product."""
    var n = Int(plan.n_trees)
    var draws = Int(resolve_n_sampled_rows(n_rows, True, plan.n_sampled_rows))
    var slots = List[Optional[TreeMetaDataNode[DType.float32]]](capacity=n)
    for _ in range(n):  # small-loop(the trees' slots)
        slots.append(None)
    var tasks = host_predict_task_count_work(n, 16 * n * draws * Int(n_features))
    var chunk = host_predict_chunk(n, tasks)
    var failed = List[Bool](length=tasks, fill=False)
    var messages = List[String](length=tasks, fill=String(""))

    def trees(task: Int) {mut slots, mut failed, mut messages, imm x_col_major, imm labels, imm class_ids, imm n_rows, imm n_features, imm n_classes, imm plan, imm config, imm tree_start, imm weights, imm chunk, imm n, imm draws, imm n_outputs, imm stride}:
        try:
            for u in range(task * chunk, min((task + 1) * chunk, n)):  # driver-loop: over this task's trees
                var drawn = row_sample_for_host(
                    n_rows, True, Int32(draws), config.random_state, Int32(tree_start + u)
                )
                var w: List[Float32]
                var share = 1.0
                if n_outputs > 1:
                    w = tree_drawn_weights_multi_host(drawn, Int(class_ids.unsafe_ptr()), n_outputs, stride, share)
                else:
                    w = tree_drawn_weights_host(drawn, class_ids, Int(n_classes))
                var known = Float64(draws)  # without sample weights a tree's weights sum to its draws
                if len(weights) > 0:
                    for i in range(draws):  # native data loop (one tree's draws; the trees run in parallel)
                        w[i] = weighted_label(weights[Int(drawn[i])], w[i])
                    known = Float64(host_sum_f32_fixed(w, draws))
                    if known - known != 0.0:
                        raise Error("sample weights must be finite and nonnegative")
                var own = host_quantize_row_weights(w, draws, config.min_weight_fraction_leaf, 0, True, known)
                var row_w = List[Int32](length=Int(n_rows), fill=Int32(0))
                for i in range(draws):  # native data loop (as above)
                    row_w[Int(drawn[i])] = own.q[i]
                var one = fit_forest_exact(
                    x_col_major, labels, class_ids, n_rows, n_features, n_classes,
                    plan.params, Int32(1), config.random_state, True, Float32(1.0),
                    True, Int32(draws), tree_start + u, row_w^, own.min_weight_units, n_outputs, stride,
                    weight_scale=Float32(own.scale),
                    missing=config.x_missing, mono_addr=config.monotonic,
                )
                var grown = one.trees.pop()
                grown.weight_share = share
                slots[u] = grown^
        except problem:
            failed[task] = True
            messages[task] = String(problem)

    var loop_start = fit_loop_start()
    host_parallelize(trees, tasks)
    var forest = Forest(n_classes)
    forest.fit_loop = fit_loop_stop(loop_start, n)
    for k in range(tasks):  # small-loop(the tasks: the first failing trees' words, as a serial walk's)
        if failed[k]:
            raise Error(messages[k])
    _ = len(class_ids)  # (a multi-output fit's codes were read through their address above)
    for u in range(n):  # driver-loop: over the trees, in their order
        forest.trees.append(slots[u].take())
    forest.n_trees = plan.n_trees
    return forest^


def fit_extra_trees_classifier_host_exact(
    x_col_major: List[Float32],
    labels: List[Float32],
    n_rows: Int32,
    n_features: Int32,
    n_classes: Int32,
    config: ExtraTreesConfig,
    tree_start: Int = 0,
    weights: List[Float32] = List[Float32](),
) raises -> FitResult:
    """THE CPU COLUMN'S CLASSIFIER FIT (the CPU training lane, phase 1,
    et-clf, 2026-09-14): `fit_extra_trees_classifier_device` restated on
    the host, over `fit_forest_exact` (the block comment above
    `train_tree_exact` in `batched_levelalgo/builder.mojo`). The plan is
    `classifier_plan`, the same resolver both GPU arms call, so every
    refusal is theirs; the label plane is `class_ids_for_host`, the device's
    cast with its range refusal. Takes no DeviceContext; what
    the core verify's CPU column (tools/ops/core_verify_column.sh) holds to the three GPU
    columns.

    lane sk-kernels: `weights` (empty: none) is the per-row weight
    (`host_quantize_row_weights`); all 1.0 fits unweighted with
    `min_weight_fraction_leaf` folded into `min_samples_leaf`."""
    if config.tree_balanced:  # class_weight='balanced_subsample' with a bootstrap; one test a fit
        if len(weights) > 0:
            # the sample weights' refusals over every row, as the device's scan of them
            _ = host_quantize_row_weights(weights, Int(n_rows), 0.0, 0)
        var each = classifier_plan(config, n_rows, n_features, fold_min_weight=False)
        var ids = class_ids_for_host(labels, n_rows, n_classes)
        var grown = fit_trees_balanced_host(
            x_col_major, labels, ids, n_rows, n_features, n_classes, each, config, tree_start, weights,
        )
        var capped = depth_cap_bound(grown, each)
        return FitResult(grown^, each, capped)
    var rw = HostRowWeights(False, List[Int32](), Int64(0), Float64(1.0))
    if len(weights) > 0:
        rw = host_quantize_row_weights(
            weights, Int(n_rows), config.min_weight_fraction_leaf,
            bootstrap_draws(n_rows, config.bootstrap, Int32(config.max_samples)),
        )
    var plan = classifier_plan(
        config, n_rows, n_features, fold_min_weight=not rw.weighted
    )
    var class_ids = class_ids_for_host(labels, n_rows, n_classes)
    var forest = fit_forest_exact(
        x_col_major,
        labels,
        class_ids,
        n_rows,
        n_features,
        n_classes,
        plan.params,
        plan.n_trees,
        config.random_state,
        True,
        Float32(1.0),
        plan.bootstrap,
        plan.n_sampled_rows,
        tree_start,
        rw.q.copy(),
        rw.min_weight_units,
        weight_scale=Float32(rw.scale) if rw.weighted else Float32(0),  # (lane w520-s4a) tree_'s weighted counts
        missing=config.x_missing,  # (lane w1101b) X holds a NaN: the trees' missing-value form
        mono_addr=config.monotonic,  # lane w707
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


def fit_extra_trees_classifier_host_multi(
    x_col_major: List[Float32],
    codes: List[Int32],
    n_rows: Int32,
    n_features: Int32,
    n_outputs: Int32,
    stride: Int32,
    config: ExtraTreesConfig,
    tree_start: Int = 0,
    weights: List[Float32] = List[Float32](),
) raises -> FitResult:
    """lane trees-multi2: the CPU column of a MULTI-OUTPUT ExtraTreesClassifier, `fit_extra_trees_classifier_host_exact`
    with the label plane the `n_rows` x `n_outputs` int32 codes (row-major, each in [0, `stride`), checked here as
    `upload_dataset_codes_multi` checks them) and the leaf width `n_outputs * stride`; `fit_forest_exact` with
    `n_out` / `stride` grows each tree through the builder's MULTI host arms (the device's MULTI passes restated)."""
    var n_acc = Int(n_outputs) * Int(stride)
    if n_outputs < 2 or stride < 1 or len(codes) != Int(n_rows) * Int(n_outputs):
        raise Error("a multi-output ExtraTrees fit needs two or more outputs, a class stride and rows x outputs codes")
    # audit trees-multi2 C: the range check split over the host workers (fit admission, once per fit; the smallest
    # bad word, as the device's class_codes_check_kernel reports it)
    var i = multi_output_codes_first_bad(Int(codes.unsafe_ptr()), Int(n_rows), Int(n_outputs), Int(stride))
    if i < len(codes):
        raise Error(
            "class code " + String(codes[i]) + " at row " + String(i // Int(n_outputs)) + ", output "
            + String(i % Int(n_outputs)) + " is outside [0, " + String(stride) + "). The device score kernel "
            + "would index its shared accumulator out of bounds; refused by name."
        )
    if config.tree_balanced:  # class_weight='balanced_subsample' with a bootstrap, as the one-output fit above
        if len(weights) > 0:
            _ = host_quantize_row_weights(weights, Int(n_rows), 0.0, 0)
        var each = classifier_plan(config, n_rows, n_features, fold_min_weight=False)
        var grown = fit_trees_balanced_host(
            x_col_major, List[Float32](length=Int(n_rows), fill=Float32(0.0)), codes, n_rows, n_features, Int32(n_acc),
            each, config, tree_start, weights, Int(n_outputs), Int(stride),
        )
        var capped = depth_cap_bound(grown, each)
        return FitResult(grown^, each, capped)
    var rw = HostRowWeights(False, List[Int32](), Int64(0), Float64(1.0))
    if len(weights) > 0:
        rw = host_quantize_row_weights(
            weights, Int(n_rows), config.min_weight_fraction_leaf,
            bootstrap_draws(n_rows, config.bootstrap, Int32(config.max_samples)),
        )
    var plan = classifier_plan(
        config, n_rows, n_features, fold_min_weight=not rw.weighted
    )
    var labels = List[Float32](length=Int(n_rows), fill=Float32(0.0))
    var forest = fit_forest_exact(
        x_col_major,
        labels,
        codes,
        n_rows,
        n_features,
        Int32(n_acc),
        plan.params,
        plan.n_trees,
        config.random_state,
        True,
        Float32(1.0),
        plan.bootstrap,
        plan.n_sampled_rows,
        tree_start,
        rw.q.copy(),
        rw.min_weight_units,
        Int(n_outputs),
        Int(stride),
        weight_scale=Float32(rw.scale) if rw.weighted else Float32(0),  # (lane w520-s4a) tree_'s weighted counts
        missing=config.x_missing,  # (lane w1101b) X holds a NaN: the trees' missing-value form
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


def fit_extra_trees_regressor_host_exact(
    x_col_major: List[Float32],
    y: List[Float32],
    n_rows: Int32,
    n_features: Int32,
    config: ExtraTreesConfig,
    tree_start: Int = 0,
    weights: List[Float32] = List[Float32](),
) raises -> FitResult:
    """THE CPU COLUMN'S REGRESSOR FIT (et-reg, 2026-09-14):
    `fit_extra_trees_regressor_device` restated on the host. The labels
    are QUANTIZED by `quantize_labels_host` exactly as the device arm quantizes
    them (DEVIATION 135), the search is the device's exact `Int64` MSE key
    over those integers (DEVIATION 189) and the leaves are means of the
    quantized labels rescaled by `Float32(1 / scale)` as `leaf_kernel`
    computes them (DEVIATION 179), so the leaf VALUES are the device's,
    where `fit_extra_trees_regressor_reference` returns Float64 means that
    differ from the device by up to one quantization step and cannot be
    the CPU column. Takes no DeviceContext.

    lane sk-final: `weights` (empty: none) is the per-row weight,
    `upload_dataset_labels_quantized_weighted` restated: the weights through
    `host_quantize_row_weights` (all 1.0 fits unweighted with
    `min_weight_fraction_leaf` folded into `min_samples_leaf`), the labels
    the search reads are `ftz(w * y)` quantized as `quantize_labels_host`
    quantizes y, and the leaf scale is `weighted_label_scale_ratio`."""
    var draws = bootstrap_draws(n_rows, config.bootstrap, Int32(config.max_samples))
    var rw = HostRowWeights(False, List[Int32](), Int64(0), Float64(1.0))
    if len(weights) > 0:
        rw = host_quantize_row_weights(weights, Int(n_rows), config.min_weight_fraction_leaf, draws)
    var plan = regressor_plan(
        config, n_rows, n_features, fold_min_weight=not rw.weighted
    )
    var ql: Tuple[List[Int32], Float64]
    var leaf_scale: Float64
    if rw.weighted:
        var z = List[Float32](capacity=Int(n_rows))
        for i in range(Int(n_rows)):
            z.append(weighted_label(weights[i], y[i]))  # the device kernel's body
        ql = quantize_labels_host(z, n_rows, draws)
        leaf_scale = weighted_label_scale_ratio(ql[1], rw.scale)
    else:
        ql = quantize_labels_host(y, n_rows, draws)
        leaf_scale = ql[1]
    var forest = fit_forest_exact(
        x_col_major,
        y,
        ql[0],
        n_rows,
        n_features,
        Int32(1),
        plan.params,
        plan.n_trees,
        config.random_state,
        False,
        Float32(1.0 / leaf_scale),
        plan.bootstrap,
        plan.n_sampled_rows,
        tree_start,
        rw.q.copy(),
        rw.min_weight_units,
        weight_scale=Float32(rw.scale) if rw.weighted else Float32(0),  # (lane w520-s4a) tree_'s weighted counts
        missing=config.x_missing,  # (lane w1101b) X holds a NaN: the trees' missing-value form
        mono_addr=config.monotonic,  # lane w707
    )
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


def fit_extra_trees_regressor_host_multi(
    x_col_major: List[Float32],
    y: List[Float32],
    n_rows: Int32,
    n_features: Int32,
    n_targets: Int32,
    config: ExtraTreesConfig,
    tree_start: Int = 0,
    weights: List[Float32] = List[Float32](),
) raises -> FitResult:
    """audit trees-multi2: the CPU column of a MULTI-OUTPUT ExtraTreesRegressor (`y` the `n_rows` x `n_targets`
    float32 targets, row-major), `fit_extra_trees_regressor_device_multi` restated: the weights through
    `host_quantize_row_weights`; each target's labels (`weighted_label(w, y)` weighted, else y) at its own scale,
    `choose_scale` over that target's blocked magnitude sum (`host_abs_sum_blocked`, the device sum's order) and
    `quantize_label_word` (the device kernel's body); the scales word for word as `upload_dataset_targets_multi`
    writes `d_tscales`; then `fit_forest_exact` with `n_out` = targets, whose host arms restate the device's MULTI
    regression passes (`node_feature_score_host`, `_exact_candidate`'s `multi_reg_gain_per_split`,
    `set_leaf_predictions_exact_host`). The zero-weight drop is the caller's, as for one target."""
    var t = Int(n_targets)
    var n = Int(n_rows)
    if t < 2 or len(y) != n * t:
        raise Error("a multi-output ExtraTrees regressor fit needs two or more targets and rows x targets values")
    if t > ET_MULTI_MAX_ACC:
        raise Error(
            "the ExtraTrees builder holds at most " + String(ET_MULTI_MAX_ACC) + " target sums a cell; the fit has "
            + String(t) + " targets"
        )
    var draws = bootstrap_draws(n_rows, config.bootstrap, Int32(config.max_samples))
    var rw = HostRowWeights(False, List[Int32](), Int64(0), Float64(1.0))
    if len(weights) > 0:
        rw = host_quantize_row_weights(weights, n, config.min_weight_fraction_leaf, draws)
    var plan = regressor_plan(config, n_rows, n_features, fold_min_weight=not rw.weighted)
    var labels_q = List[Int32](length=max(n * t, 1), fill=Int32(0))
    var scales = List[Float32](length=2 * t, fill=Float32(0))
    _quantize_targets_host(y, weights, rw.weighted, rw.scale, n, t, draws, labels_q, scales)
    var forest = fit_forest_exact(
        x_col_major,
        y,
        labels_q,
        n_rows,
        n_features,
        n_targets,
        plan.params,
        plan.n_trees,
        config.random_state,
        False,
        Float32(1.0),
        plan.bootstrap,
        plan.n_sampled_rows,
        tree_start,
        rw.q.copy(),
        rw.min_weight_units,
        t,
        1,
        Int(scales.unsafe_ptr()),
        weight_scale=Float32(rw.scale) if rw.weighted else Float32(0),  # (lane w520-s4a) tree_'s weighted counts
        missing=config.x_missing,  # (lane w1101b) X holds a NaN: the trees' missing-value form
    )
    _ = len(scales)  # read through its address by every tree above
    var bound = depth_cap_bound(forest, plan)
    return FitResult(forest^, plan, bound)


def _quantize_targets_host(
    y: List[Float32],
    weights: List[Float32],
    weighted: Bool,
    weight_scale: Float64,
    n: Int,
    t: Int,
    draws: Int,
    mut labels_q: List[Int32],
    mut scales: List[Float32],
) raises:
    """`upload_dataset_targets_multi`'s labels and scales on the host (audit trees-multi2): each target's column of
    `z` (weighted `weighted_label(w, y)`, else y) split over the host workers by rows; per target (a driver loop,
    a few per fit) its blocked magnitude sum, scale and the leaf scale; then every word quantized with
    `quantize_label_word`, split over the host workers by rows. `draws`: the rows a tree's bootstrap draws, 0 without
    one (`choose_scale_drawn`)."""
    var z = List[Float32](length=max(n * t, 1), fill=Float32(0))
    var zp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(z.unsafe_ptr()))
    var yp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(y.unsafe_ptr()))
    var wp = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(weights.unsafe_ptr()))
    var tasks = host_predict_task_count_work(n, n * t)
    var chunk = host_predict_chunk(n, tasks)

    def column_task(unit: Int) {imm zp, imm yp, imm wp, imm weighted, imm chunk, imm n, imm t}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            for o in range(t):  # native data loop (one row's targets)
                var v = yp[unsafe_offset=i * t + o]
                if weighted:
                    v = weighted_label(wp[unsafe_offset=i], v)
                zp[unsafe_offset=o * n + i] = v

    host_parallelize(column_task, tasks)
    var exps = List[Int](length=t, fill=0)
    for o in range(t):  # driver-loop: over targets (each target's scale from its column's blocked sum)
        var bounds = host_label_bounds(Int(z.unsafe_ptr()) + o * n * 4, n, draws > 0)
        var s = choose_scale_drawn(bounds.total, n, draws, bounds.largest)
        exps[o] = label_scale_exponent(s)
        scales[o] = Float32(1.0 / s)
        var leaf_scale = s
        if weighted:
            leaf_scale = weighted_label_scale_ratio(s, weight_scale)
        scales[t + o] = Float32(1.0 / leaf_scale)
    var qp = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(labels_q.unsafe_ptr()))
    var ep = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(exps.unsafe_ptr()))

    def quantize_task(unit: Int) {imm zp, imm qp, imm ep, imm chunk, imm n, imm t}:
        for i in range(unit * chunk, min((unit + 1) * chunk, n)):  # native data loop (one host task's rows)
            for o in range(t):  # native data loop (one row's targets)
                qp[unsafe_offset=i * t + o] = quantize_label_word(zp[unsafe_offset=o * n + i], ep[unsafe_offset=o])

    host_parallelize(quantize_task, tasks)
    _ = len(z)  # read through `zp` by the tasks above
    _ = len(exps)  # read through `ep` by the tasks above


def quantize_labels_host(
    y: List[Float32], n_rows: Int32, draws: Int = 0
) raises -> Tuple[List[Int32], Float64]:
    """The label vector in deviation 135's fixed point, and its scale.

    `choose_scale` takes the sum of magnitudes over the WHOLE label vector,
    because any node's rows are a subset of it (135's bound; a bootstrap
    repeats rows, so with `draws` it is `choose_scale_drawn`'s bound on the
    drawn total). The same derivation
    `device_regression_check` uses. cpu3-trees: this is the HOST COLUMN
    (CPU fits, checks, benches); the GPU fit quantizes on the device
    (`upload_dataset_labels_quantized`) to the same Int32s and scale.

    `draws`: the rows a tree's bootstrap draws, 0 without one. A fit with
    row weights hands `w * y` as `y`.
    """
    # cpu3-trees: the blocked fixed-order sum (`core/abs_sum_blocked`), the
    # same word the device fit (`upload_dataset_labels_quantized`) reads back
    if len(y) < Int(n_rows):
        raise Error("quantize_labels_host: y is shorter than n_rows")
    var bounds = host_label_bounds(Int(y.unsafe_ptr()), Int(n_rows), draws > 0)
    var scale = choose_scale_drawn(bounds.total, Int(n_rows), draws, bounds.largest)
    _ = label_scale_exponent(scale)  # the device fit's range refusal, in its words
    var q = List[Int32]()
    for r in range(Int(n_rows)):
        q.append(Int32(quantize(Float64(y[r]), scale)))
    return (q^, scale)
