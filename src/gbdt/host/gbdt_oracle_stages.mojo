# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE STAGE DRIVER ON THE HOST (lane w707): gbdt/methods/stage_boosting.mojo `fit_stage_trees` restated over the host
column's own passes, statement for statement: `ccp_alpha` pruning each tree before its leaves, the split bound per unit
of the tree's own weight, and one tree per class per stage. The bodies both columns call are
gbdt/methods/stage_tree_body.mojo's; the gradients, the draw, the tree, the leaf sums and the leaves are the host fits'
(gbdt_oracle.mojo, gbdt_oracle_depthwise.mojo, gbdt_oracle_losses.mojo, gbdt_oracle_multiclass.mojo). Rows run on the
host workers inside each pass; the loops here are over stages, classes and one tree's structure. HOST ONLY."""
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.host_parallel import host_parallelize
from core.hostptr import read_f32
from core.host_predict_threads import HostF32Ptr, host_predict_chunk
from checks.fixed_point import choose_scale
from gbdt.data.permutation import TRandom
from gbdt.data.quantization import warm_sets_grid_check  # audit w1070a: a warm fit's category-set columns
from gbdt.gpu_data.compressed_index_builder import build_layout
from gbdt.gpu_data.feature_blocks import blocks_for
from gbdt.host.gbdt_oracle import (
    GBDT_BOOT_BERNOULLI,
    GBDT_MSE_BLOCK,
    GBDT_PARTITION_CHUNKS,
    GbdtHostGrid,
    _binarize_columns,
    _bootstrap_pass,
    _deterministic_sum_lanes,
    _estimate_leaves,
    _estimate_leaves_constrained,
    _gather_rows,
    _gbdt_units,
    _logloss_search_pass,
    _logloss_value,
    _ns_project_index,
    _partition_stats_level,
    _sample_tree_folds,
    _snap_gradients,
    gbdt_bootstrap_seeds,
    gbdt_host_grid,
    gbdt_host_one_hot_grid,
    rescale_apply_leaves_host,
)
from gbdt.host.gbdt_oracle_lossguide import logloss_search_pass_newton
from gbdt.metrics.percentile_body import leaf_is_solved
from gbdt.options.catboost_options import SCORE_FUNCTION_L2
from gbdt.host.gbdt_oracle_depthwise import (
    GBDT_HOST_GROW_LOSSGUIDE,
    GBDT_HOST_SCORE_NEWTON_L2,
    GbdtHostNsModel,
    GbdtHostTreeParams,
    _NsConstraintState,
    _NsTree,
    _grow_selected_tree,
    _leaf_drawn_rows,
    _non_symmetric_bins,
    _ns_partition,
)
from gbdt.host.gbdt_oracle_eval import GbdtHostEval, gbdt_eval_add_tree, gbdt_eval_detector
from gbdt.metrics.sample_quantile import calc_sample_quantile
from gbdt.host.stage_score_host import stage_score_host  # (lane w1068) a scorer in place of the loss
from gbdt.stage_scorer import StageScorer, stage_scorer_route
from gbdt.host.gbdt_oracle_losses import (
    GbdtHostLoss,
    GBDT_LEAF_GRADIENT,
    GBDT_LEAF_NEWTON,
    GBDT_OBJ_GAMMA,
    GBDT_OBJ_HUBER,
    GBDT_OBJ_LOGLOSS,
    GBDT_OBJ_MAE,
    GBDT_OBJ_POISSON,
    GBDT_OBJ_QUANTILE,
    GBDT_OBJ_RMSE,
    _estimate_leaves_for_loss,
    _estimate_leaves_for_loss_constrained,
    _loss_search_pass,
    _loss_value,
)
from gbdt.host.gbdt_oracle_warm import (
    GbdtHostWarm, gbdt_host_skip_bootstrap, gbdt_host_skip_trees, gbdt_start_planes,
)
from gbdt.methods.greedy_subsets_searcher.structure_searcher_options import (
    TSplitConstraints,
    ns_variant_for,
)
from gbdt.options.child_hessian import child_hessian_threshold
from gbdt.methods.stage_tree_body import (
    STAGE_OWN_CLASS_BORDER,
    stage_abs_residual,
    stage_bag_losses,
    stage_child_bound,
    stage_class_leaves,
    stage_class_margin,
    stage_class_rate,
    stage_class_target,
    stage_constraints_check,
    stage_huber_leaf,
    stage_own_margin,
    stage_prune,
    stage_split_bound,
)
from gbdt.options.stage_options import GBDT_NO_SPLIT_GAIN, GbdtStageOptions


def _class_targets(codes: List[Float32], n_rows: Int, k: Int) -> List[Float32]:
    """Class k's 0 / 1 targets, `stage_targets_kernel`'s plane k; the rows split over the host workers."""
    var plane = List[Float32](length=n_rows, fill=Float32(0.0))
    var units = _gbdt_units(n_rows, n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var src = rebind[HostF32Ptr](codes.unsafe_ptr())
    var dst = rebind[HostF32Ptr](plane.unsafe_ptr())

    def rows(unit: Int) {imm chunk, imm n_rows, imm k, imm src, imm dst}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            dst[unsafe_offset=r] = stage_class_target(src[unsafe_offset=r], k)

    host_parallelize(rows, units)
    _ = len(codes)
    _ = len(plane)
    return plane^


def _class_margins[own: Bool](
    scores: List[Float32], codes: List[Float32], n_rows: Int, classes: Int, k: Int, mut plane: List[Float32],
):
    """Class k's margins at the stage's start, `stage_margins_kernel`'s plane k; with `own` (lane w1067) each row's
    margin of its own class `codes[r]`, `stage_own_margins_kernel`'s words (`k` unread), which the loss reads. The
    rows split over the host workers; the form is chosen at compile time, nothing in the row loop."""
    var units = _gbdt_units(n_rows, 40 * classes * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var src = rebind[HostF32Ptr](scores.unsafe_ptr()).unsafe_origin_cast[MutAnyOrigin]()
    var dst = rebind[HostF32Ptr](plane.unsafe_ptr())
    var cp = Pointer(to=codes)

    def rows(unit: Int) {imm chunk, imm n_rows, imm classes, imm k, imm src, imm dst, imm cp}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            comptime if own:
                dst[unsafe_offset=r] = stage_own_margin(src, n_rows, r, classes, cp[][r])
            else:
                dst[unsafe_offset=r] = stage_class_margin(src, n_rows, r, classes, k)

    host_parallelize(rows, units)
    _ = len(scores)
    _ = len(plane)
    _ = len(codes)


def _add_class_tree(mut scores: List[Float32], n_rows: Int, k: Int, bins: List[Int], values: List[Float32]):
    """(lane w1067) Class k's tree onto class k's scores, plane k of `scores` (n_rows a plane): `scores[k n + r] +=
    values[bins[r]]`, the stored value of the row's leaf, one add a row: the device driver's one-column
    `add_non_symmetric_tree_to_cursor` over the plane. The rows in contiguous ranges across the tasks. The value is
    read through a pointer and added as it is: no product for a compiler to contract with the add."""
    var units = _gbdt_units(n_rows, 3 * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var sp = Pointer(to=scores)
    var bp = Pointer(to=bins)
    var vp = Pointer(to=values)

    def rows(unit: Int) {imm chunk, imm n_rows, imm k, imm sp, imm bp, imm vp}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            sp[][k * n_rows + r] = sp[][k * n_rows + r] + vp[][bp[][r]]

    host_parallelize(rows, units)


def _first_plane(stats: List[Float32], n_rows: Int, mut dst: List[Float32]):
    """(audit w1086b) Plane 0 of the search planes, `n_rows` words, into `dst` (as long): the device driver's copy of
    the drawn weights. The rows in contiguous ranges across the tasks. Once a stage of a fit with subsample < 1."""
    var units = _gbdt_units(n_rows, n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var sp = Pointer(to=stats)
    var dp = Pointer(to=dst)

    def rows(unit: Int) {imm chunk, imm n_rows, imm sp, imm dp}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            dp[][r] = sp[][r]

    host_parallelize(rows, units)


def _abs_residuals(targets: List[Float32], scores: List[Float32], n_rows: Int, mut dst: List[Float32]):
    """(lane w1049) `stage_abs_residual_kernel`: every row's absolute residual into `dst` (the fit's own words), the
    rows in contiguous ranges across the tasks. Called by a Huber fit's stages only."""
    var units = _gbdt_units(n_rows, 8 * n_rows)
    var chunk = host_predict_chunk(n_rows, units)
    var tp = Pointer(to=targets)
    var sp = Pointer(to=scores)
    var op = Pointer(to=dst)

    def rows(unit: Int) {imm chunk, imm n_rows, imm tp, imm sp, imm op}:
        for r in range(unit * chunk, min(n_rows, (unit + 1) * chunk)):
            op[][r] = stage_abs_residual(tp[][r], sp[][r])

    host_parallelize(rows, units)


def _held_out_loss(
    class_trees: Bool, is_logloss: Bool, classes: Int, loss: GbdtHostLoss, border: Float32, eval: GbdtHostEval,
    scores: List[Float32], n_eval: Int, mut own: List[Float32],
) -> Float64:
    """`_test_loss` and `_class_test_loss`: the held-out rows' loss at `scores`, over their summed weights (or their
    count). `own`: the rows' own-class margins of a fit of one tree per class. Once a stage, and once before the first
    where the stopping rule reads the start."""
    var total: Float32
    if class_trees:
        _class_margins[True](scores, eval.y, n_eval, classes, 0, own)
        total = _logloss_value(eval.y, own, n_eval, Float32(STAGE_OWN_CLASS_BORDER), eval.weights)
    elif is_logloss:
        total = _logloss_value(eval.y, scores, n_eval, border, eval.weights)
    else:
        total = _loss_value(loss, eval.y, scores, n_eval, eval.weights)
    return -Float64(total) / eval.loss_weight


def gbdt_host_fit_stages[count_drawn: Bool, scored: Bool = False](
    x_colmajor: List[Float32],
    y: List[Float32],
    n_rows: Int,
    n_features: Int,
    params: GbdtHostTreeParams,
    options: GbdtStageOptions,
    num_classes: Int,
    eval: GbdtHostEval,
    starts: List[Float64],
    weights: List[Float32],
    warm: List[GbdtHostWarm],
    split_constraints: List[TSplitConstraints],
) raises -> GbdtHostNsModel:
    """`fit_stage_trees`: the model's new trees, of `num_classes` values a leaf with `options.class_trees` (lane w1067:
    one score column a class, none held at 0; then `y` holds class codes and `params.loss` is the Logloss of one class
    against the rest), else of one. `starts`: the
    starting point, one for all the model's columns or one a column (`gbdt_start_planes`). `count_drawn` is
    `options.drawn_rows`, the caller's one test a fit, as the device driver's; `scored` `options.scored()`, the same."""
    if options.drawn_rows != count_drawn or options.scored() != scored:
        raise Error("the stage driver counts the drawn rows, and scores, in instantiations of their own")
    if n_rows < 1 or n_features < 1:
        raise Error("train requires at least one row and one feature")
    if len(x_colmajor) != n_rows * n_features:
        raise Error("x_colmajor size mismatch")
    if len(y) != n_rows:
        raise Error("y size mismatch")
    if len(weights) > 0 and len(weights) != n_rows:
        raise Error("weights size mismatch")
    var bootstrap_on = params.loss.bootstrap_kind >= 0
    if bootstrap_on and params.loss.bootstrap_kind != GBDT_BOOT_BERNOULLI:
        raise Error("the stage driver draws the Bernoulli bootstrap only")
    var base = params.base
    var classes = num_classes if options.class_trees else 1
    var dim = num_classes if options.class_trees else 1
    var rate = base.learning_rate
    if options.class_trees:
        rate = stage_class_rate(base.learning_rate, classes, options.whole_step)
    var is_logloss = params.loss.objective == GBDT_OBJ_LOGLOSS
    var plain_newton = is_logloss and params.loss.method == GBDT_LEAF_NEWTON and not bootstrap_on
    var border = base.logloss_border
    var least = Float64(params.min_child_hessian)
    var ns_variant = ns_variant_for(
        max(least, 0.0) if options.leaf_fraction > 0.0 else least, len(split_constraints) > 0, count_drawn,
    )
    var no_draws = List[Float32]()  # the count reads the weight plane: a row's weight times its draw
    # (lane w1049) scikit-learn's Huber stage (`GbdtStageOptions.huber_level`'s note), over an absolute-error fit: the
    # device driver's statements (gbdt/methods/stage_boosting.mojo). `grad_loss` is the loss the tree's gradient and
    # the curves read: the fit's own, or the Huber loss at each stage's threshold
    var huber = options.huber_level > 0.0
    if huber and (options.class_trees or params.loss.objective != GBDT_OBJ_MAE):
        raise Error("the Huber stage runs over an absolute-error fit of one output")
    var grad_loss = params.loss
    if huber:
        grad_loss.objective = GBDT_OBJ_HUBER
        grad_loss.method = GBDT_LEAF_GRADIENT
        grad_loss.iterations = 1
    # the weights a tree's leaves are estimated over, and the stage's loss is read over: the rows' own, or with
    # subsample < 1 the tree's own sample's (the device driver's `bag_rows`; the weight plane comes first in the
    # search's two, and only it is read), for every loss (lane w1067; the loss: audit w1067a, scikit-learn's
    # train_score_). `bag`: each stage's summed drawn weights, which its loss is divided by
    var drawn = weights.copy()
    if bootstrap_on and len(drawn) != n_rows:
        drawn = List[Float32](length=n_rows, fill=Float32(0.0))
    var abs_res = List[Float32](length=n_rows if huber else 1, fill=Float32(0.0))
    var bag = List[Float64]()
    # (audit w1067a) the gradient's pass gives the loss of the stage before; with subsample < 1 its term reads that
    # stage's drawn weights (`bag_loss`, the device kernels'). A Huber stage's (that stage's threshold) and a fit of one
    # tree per class (the module note) read theirs in a pass of its own
    var grad_gives_loss = not huber and not options.class_trees
    var bag_loss = bootstrap_on and grad_gives_loss
    var loss_rows = Float64(1.0) if bootstrap_on else Float64(n_rows)  # what a stage's summed loss is divided by as it is read
    stage_constraints_check(split_constraints, n_features, scored)
    # (audit w1068a) HistGradientBoosting's bounded search beside a scorer: the device driver's statements, on this
    # column's facts (gbdt/host/gbdt_oracle_depthwise.mojo `_ns_fit_loop`). Read by the `scored` form only
    var stat_planes = 2
    var hessian_plane = False
    var leaf_bounded = False
    comptime if scored:
        # (lane w1070: not one tree per class, whose bounded search is a categorical fit's over first-order planes,
        # below; the check here is of a fit of one output)
        if len(split_constraints) == 1 and split_constraints[0].rows_rule and not options.class_trees:
            var newton = params.score_function == GBDT_HOST_SCORE_NEWTON_L2
            split_constraints[0].check_rows_fit(
                n_features,
                params.policy == GBDT_HOST_GROW_LOSSGUIDE,
                not options.class_trees
                and newton
                and params.loss.method == GBDT_LEAF_NEWTON
                and (
                    params.loss.objective == GBDT_OBJ_RMSE
                    or params.loss.objective == GBDT_OBJ_LOGLOSS
                    or params.loss.objective == GBDT_OBJ_POISSON
                    or params.loss.objective == GBDT_OBJ_GAMMA
                ),
                not options.class_trees
                and params.score_function == SCORE_FUNCTION_L2
                and leaf_is_solved(params.loss.method)
                and (params.loss.objective == GBDT_OBJ_MAE or params.loss.objective == GBDT_OBJ_QUANTILE),
            )
            if bootstrap_on:
                raise Error("the bounded search of HistGradientBoosting runs without a bootstrap")
            stat_planes = 3
            hessian_plane = newton
            leaf_bounded = not leaf_is_solved(params.loss.method)

    # ---- the grid and the indices ----
    var grid: GbdtHostGrid
    if len(warm) == 1:
        grid = warm[0].grid()
    else:
        grid = gbdt_host_grid(
            x_colmajor, n_rows, n_features, base.border_count, base.border_build_max_samples, base.random_seed,
            base.nan_mode, base.border_type,
        )
    var one_hot = List[Bool](length=n_features, fill=False)
    # (lane w1070) a fit with category-set columns (HistGradientBoostingClassifier's categorical_features with more than
    # two classes): each is held one bin a category, its grid one border a category; scikit-learn's bounded search
    # (`rows_rule`) grows its trees, over a third plane of rows. One length test a fit for every other
    var rows_rule = len(split_constraints) == 1 and split_constraints[0].rows_rule
    if len(split_constraints) == 1 and split_constraints[0].has_sets():
        var hot_in = List[Bool](length=n_features, fill=False)
        var set_counts = List[Int](length=n_features, fill=0)
        for k in range(len(split_constraints[0].set_feature)):  # small-loop(the fit's category-set columns)
            hot_in[split_constraints[0].set_feature[k]] = True
            set_counts[split_constraints[0].set_feature[k]] = split_constraints[0].set_count[k]
        if len(warm) == 1:
            # (audit w1070a; it was refused) a WARM fit's grid is the kept model's, its set columns' too: the member
            # codes this fit's rows with the kept map, so each one's categories are the kept grid's
            # (`warm_sets_grid_check`, the one statement of both columns' three drivers)
            warm_sets_grid_check(grid.fold_counts, hot_in, set_counts)
            one_hot = hot_in.copy()
        else:
            one_hot = gbdt_host_one_hot_grid(grid, x_colmajor, n_rows, n_features, hot_in, set_counts)
    if len(split_constraints) == 1:
        split_constraints[0].check_sets(one_hot)
    var layout = build_layout(grid.fold_counts, one_hot)
    var blocks = blocks_for(layout, n_rows)
    var cindex = _binarize_columns(x_colmajor, n_rows, n_features, grid, layout)
    var has_test = eval.n_rows > 0
    var n_eval = eval.n_rows if has_test else 1
    var test_cindex = List[UInt32]()
    if has_test:
        test_cindex = _binarize_columns(eval.x_colmajor, eval.n_rows, n_features, grid, layout)
    var bf_feature = List[Int](length=layout.hist_cells, fill=0)
    var bf_bin = List[Int](length=layout.hist_cells, fill=0)
    for f in range(n_features):  # driver-loop: over the features and their borders (the layout)
        ref lf = layout.features[f]
        for b in range(Int(lf.folds)):
            bf_feature[Int(lf.first_fold_index) + b] = f
            bf_bin[Int(lf.first_fold_index) + b] = b

    # ---- the scores, the streams and the held-out arm, where the kept stages left them ----
    var scores = gbdt_start_planes(starts, dim, n_rows)
    var test_scores = gbdt_start_planes(starts, dim, n_eval)
    var seeds = List[UInt64]()
    if bootstrap_on:
        seeds = gbdt_bootstrap_seeds(base.random_seed)
    var noise_rand = TRandom(base.random_seed)
    var feature_random = TRandom(base.random_seed ^ UInt64(0x4645415455524553))
    var detector = gbdt_eval_detector(eval)
    if options.start != 0:
        # (lane w1072) each row at its own starting score, another estimator's (`seed_cursor`'s words)
        if options.start < 0 or (has_test and options.start_held <= 0):
            raise Error("a fit that starts from an estimator needs its predictions of the held-out rows too")
        if len(warm) == 0:
            scores = read_f32(options.start, dim * n_rows)
            if has_test:
                test_scores = read_f32(options.start_held, dim * n_eval)
    if len(warm) == 1:
        scores = warm[0].start.copy()
        if has_test:
            test_scores = warm[0].test_start.copy()
        if bootstrap_on:
            gbdt_host_skip_bootstrap(seeds, n_rows, warm[0].stages)
        gbdt_host_skip_trees(
            noise_rand, feature_random, grid.fold_counts, params.feature_fraction, warm[0].stages * classes,
        )
        detector.replay_kept(warm[0].test_losses)

    # each tree's targets and the scores its gradient is taken at: the class planes, or the fit's own
    var targets = List[List[Float32]]()
    var points = List[List[Float32]]()
    if options.class_trees:
        for k in range(classes):  # driver-loop: over the classes (one plane each)
            targets.append(_class_targets(y, n_rows, k))
            points.append(List[Float32](length=n_rows, fill=Float32(0.0)))
    else:
        targets.append(y.copy())
        points.append(scores.copy())
    # (lane w1070) one tree per class of a categorical fit: the bounded search over the class's first-order planes (the
    # weight and the gradient, as every class tree is searched), the rows the third; its leaves are not bounded (a
    # categorical feature takes no monotone sign). The `scored` form above set the planes for a fit of one output
    if rows_rule and stat_planes == 2:
        stat_planes = 3
    var stats = List[Float32](length=stat_planes * n_rows, fill=Float32(0.0))
    var mse_blocks = (n_rows + GBDT_MSE_BLOCK - 1) // GBDT_MSE_BLOCK
    var fv_part = List[Float32](length=mse_blocks, fill=Float32(0.0))
    var mag_part = List[Float32](length=2 * mse_blocks, fill=Float32(0.0))
    # (lane w1067) each row's own-class margin, which the loss reads (the device driver's `own` and `test_own`)
    var own = List[Float32](length=n_rows if options.class_trees else 1, fill=Float32(0.0))
    var test_own = List[Float32](length=n_eval if options.class_trees and has_test else 1, fill=Float32(0.0))

    var cons_state = List[_NsConstraintState]()  # the constrained search's per-leaf records, made by its first tree
    var tree_node_offsets: List[Int] = [0]
    var node_feature = List[Int]()
    var node_bin = List[Int]()
    var node_left = List[Int]()
    var node_right = List[Int]()
    var tree_leaf_offsets: List[Int] = [0]
    var model_leaves = List[Float32]()
    var model_weights = List[Float64]()
    # (lane w1070) the trees' category sets, kept only by a fit with set columns
    var keeps_sets = len(split_constraints) == 1 and split_constraints[0].has_sets()
    var tree_set_offsets = List[Int]()
    var model_sets = List[UInt32]()
    if keeps_sets:
        tree_set_offsets.append(0)
    var losses = List[Float64]()
    var test_losses = List[Float64]()
    var stopped_early = False
    var stages_run = 0
    # (lane w1068) the starting point's score of a HistGradientBoosting fit, before the first tree, and the scorer that
    # stands in the loss's place: the device driver's statements
    var starts_scored = detector.scores_start() and len(warm) == 0
    var first_loss = 0 if starts_scored else 1
    var scorers = List[StageScorer]()
    # whether the held-out scores are read, so each tree is added to them: not where a scorer reads the training rows
    # alone (the device driver's note)
    var held_moves = has_test
    comptime if scored:
        held_moves = options.score_held
        scorers.append(StageScorer(options, stage_scorer_route[True](), n_rows, eval.n_rows, base.random_seed))
        scorers[0].open()
        if starts_scored:
            losses.append(-stage_score_host(scorers[0], False, scores, n_rows, dim))
            var t_start = losses[0]
            if options.score_held:
                t_start = -stage_score_host(scorers[0], True, test_scores, n_eval, dim)
            test_losses.append(t_start)
            detector.add_start(t_start)
    else:
        if starts_scored:
            var t_start = _held_out_loss(
                options.class_trees, is_logloss, classes, grad_loss, border, eval, test_scores, n_eval, test_own,
            )
            test_losses.append(t_start)
            detector.add_start(t_start)
    var fit_loop_t0 = fit_loop_start()
    for stage in range(base.n_estimators):
        var fv = Float32(0.0)
        var stage_seeds = List[UInt64]()
        if options.class_trees:
            # the stage's loss (the last stage's): the Logloss value of each row's own-class margin at target 1, the
            # device driver's statements (none under a scorer, whose value stands in the loss's place; audit w1068a),
            # over the rows the last stage drew (audit w1067a: `drawn` still holds them); none before the first stage
            # whose loss the list keeps
            comptime if not scored:
                if stage >= first_loss:
                    _class_margins[True](scores, y, n_rows, classes, 0, own)
                    fv = _logloss_value(y, own, n_rows, Float32(STAGE_OWN_CLASS_BORDER), drawn)
            for k in range(classes):  # driver-loop: over the classes (each a parallel pass over the rows)
                _class_margins[False](scores, y, n_rows, classes, k, points[k])
            if bootstrap_on:
                stage_seeds = seeds.copy()
        for k in range(classes):  # driver-loop: over the stage's class trees
            if huber:
                if stage > 0:
                    # the stage before's loss at ITS threshold and over ITS drawn rows, as scikit-learn's train_score_
                    # reads it (`drawn` still holds them)
                    fv = _loss_value(grad_loss, targets[k], points[k], n_rows, drawn)
                # this stage's threshold: the level's lower percentile of EVERY row's absolute residual, no tie step
                # (`percentile_lower_device`, the device driver's note)
                _abs_residuals(targets[k], points[k], n_rows, abs_res)
                grad_loss.kernel_alpha = Float32(calc_sample_quantile(
                    abs_res, weights, options.huber_level, len(weights) > 0,
                ))
            comptime if scored:
                # (audit w1068a) the first plane is the Hessian for the bounded search of a Newton score; no loss is
                # read under a scorer
                if hessian_plane and is_logloss:
                    logloss_search_pass_newton(
                        targets[k], points[k], n_rows, border, stats, fv_part, mag_part, weights,
                    )
                elif is_logloss:
                    _logloss_search_pass(targets[k], points[k], n_rows, border, stats, fv_part, mag_part, weights)
                else:
                    _loss_search_pass(
                        grad_loss, targets[k], points[k], n_rows, stats, fv_part, mag_part, weights,
                        second_order=hessian_plane,
                    )
            else:
                if bag_loss and stage >= first_loss:
                    # (audit w1067a) this stage's gradient over every row, the loss of the stage before over the rows IT
                    # drew, in the one pass (`drawn` still holds them)
                    if is_logloss:
                        _logloss_search_pass[True](
                            targets[k], points[k], n_rows, border, stats, fv_part, mag_part, weights,
                            loss_weights=drawn,
                        )
                    else:
                        _loss_search_pass[True](
                            grad_loss, targets[k], points[k], n_rows, stats, fv_part, mag_part, weights,
                            loss_weights=drawn,
                        )
                elif is_logloss:
                    _logloss_search_pass(targets[k], points[k], n_rows, border, stats, fv_part, mag_part, weights)
                else:
                    _loss_search_pass(grad_loss, targets[k], points[k], n_rows, stats, fv_part, mag_part, weights)
                if grad_gives_loss:
                    fv = _deterministic_sum_lanes(fv_part, 1, mse_blocks)[0]
            var mags = _deterministic_sum_lanes(mag_part, 2, mse_blocks)
            if bootstrap_on:
                if k > 0:
                    seeds = stage_seeds.copy()
                var bm = _bootstrap_pass(
                    params.loss.bootstrap_kind, seeds, stats, n_rows, params.loss.bootstrap_param,
                )
                mags[0] = bm[0]
                mags[1] = bm[1]
                if k == 0:
                    bag.append(Float64(bm[0]))  # (audit w1067a) one draw a stage
                    # every loss's leaf weights (lane w1067); one copy a stage: its class trees share the draw (audit
                    # w1086b: every plane was copied into a new list a tree)
                    _first_plane(stats, n_rows, drawn)
            var tree_params = params
            if options.bag_gain:
                tree_params.min_split_gain = stage_split_bound(params.min_split_gain, mags[0])
            if options.leaf_fraction > 0.0:
                tree_params.min_child_hessian = child_hessian_threshold(
                    stage_child_bound(Float64(params.min_child_hessian), options.leaf_fraction, mags[0]), params.policy,
                    params.score_function,
                )
            comptime if count_drawn:
                var root_offset: List[Int] = [0]
                var root_size: List[Int] = [n_rows]
                var in_order = List[Int]()  # the plane is in row order here: the index is not read
                if Float64(
                    _leaf_drawn_rows[False](stats, in_order, n_rows, root_offset, root_size, 1)[0]
                ) <= params.min_leaf_size:
                    tree_params.min_split_gain = GBDT_NO_SPLIT_GAIN  # the root itself holds too few rows
            var plain = List[Float32]()
            if options.ccp_alpha > 0.0:
                plain = stats.copy()  # the search permutes and snaps its planes; the leaf sums read these

            # ---- the tree's structure ----
            var mag = max(abs(Float64(mags[0])), abs(Float64(mags[1])))
            var fixed_scale = Float32(choose_scale(mag, n_rows))
            _snap_gradients(stats, n_rows, 2, fixed_scale)
            var tree_seed = noise_rand.next_uniform_l()
            var tree: _NsTree
            if params.feature_fraction < 1.0:
                var tree_folds = _sample_tree_folds(grid.fold_counts, params.feature_fraction, feature_random)
                var t_layout = build_layout(tree_folds, one_hot)
                var t_blocks = blocks_for(t_layout, n_rows)
                var t_cindex = _ns_project_index(cindex, layout, t_layout, tree_folds, n_rows, n_features)
                var t_bf_feature = List[Int](length=t_layout.hist_cells, fill=0)
                var t_bf_bin = List[Int](length=t_layout.hist_cells, fill=0)
                for f in range(n_features):  # driver-loop: over the features and their borders (the tree's layout)
                    ref lf = t_layout.features[f]
                    for b in range(Int(lf.folds)):
                        t_bf_feature[Int(lf.first_fold_index) + b] = f
                        t_bf_bin[Int(lf.first_fold_index) + b] = b
                tree = _grow_selected_tree[count_drawn](
                    ns_variant, n_rows, n_features, t_layout, t_blocks, t_cindex, stats, fixed_scale, t_bf_feature,
                    t_bf_bin, tree_params, Float32(0.0), tree_seed, split_constraints, cons_state, no_draws,
                )
            else:
                tree = _grow_selected_tree[count_drawn](
                    ns_variant, n_rows, n_features, layout, blocks, cindex, stats, fixed_scale, bf_feature, bf_bin,
                    tree_params, Float32(0.0), tree_seed, split_constraints, cons_state, no_draws,
                )

            # ---- its rows by leaf, and the pruning ----
            var n_bins = len(tree.node_feature) + 1
            var bins = _non_symmetric_bins(tree, layout, cindex, n_rows)
            var sizes = List[Int](length=n_bins, fill=0)
            var offsets = List[Int](length=n_bins, fill=0)
            var row_index = List[Int](length=n_rows, fill=0)
            _ns_partition(bins, n_rows, n_bins, sizes, offsets, row_index)
            if options.ccp_alpha > 0.0 and n_bins > 1:
                var gathered = List[Float32](length=2 * n_rows, fill=Float32(0.0))
                _gather_rows(plain, row_index, n_rows, gathered, 2)
                var sums = _partition_stats_level(gathered, n_rows, 2, GBDT_PARTITION_CHUNKS, offsets, sizes, n_bins)
                if stage_prune(
                    tree.node_feature, tree.node_bin, tree.node_left, tree.node_right, tree.leaf_weights, sums,
                    options.ccp_alpha,
                ):
                    n_bins = len(tree.node_feature) + 1
                    bins = _non_symmetric_bins(tree, layout, cindex, n_rows)
                    sizes = List[Int](length=n_bins, fill=0)
                    offsets = List[Int](length=n_bins, fill=0)
                    _ns_partition(bins, n_rows, n_bins, sizes, offsets, row_index)

            # ---- its leaves, and the scores ----
            var estimated: List[Float32]
            if huber:
                # the leaf's median of its residuals, moved onto a copy of the scores at rate 1, then the weighted mean
                # of the residuals about it clipped at the threshold (one Gradient step, no regularization)
                var moved = points[k].copy()
                var medians = _estimate_leaves_for_loss(
                    params.loss, targets[k], moved, row_index, offsets, sizes, n_rows, base.l2_leaf_reg,
                    weights=drawn,
                )
                _ = rescale_apply_leaves_host(moved, medians, Float32(1.0), row_index, offsets, sizes, n_bins)
                var clipped = _estimate_leaves_for_loss(
                    grad_loss, targets[k], moved, row_index, offsets, sizes, n_rows, Float32(0.0), weights=drawn,
                )
                if len(medians) != len(clipped):
                    raise Error("the Huber stage's two estimates hold " + String(len(medians)) + " and "
                        + String(len(clipped)) + " leaves")
                estimated = List[Float32](capacity=len(medians))
                for i in range(len(medians)):  # driver-loop: over the tree's leaf values
                    estimated.append(stage_huber_leaf(medians[i], clipped[i]))
            elif leaf_bounded:  # (a constant False but in the `scored` form)
                # the leaves held to this tree's value bounds in the model's bin order, which the search left
                if len(cons_state) != 1:
                    raise Error("constrained fit: the searcher left no constraint workspace")
                if plain_newton:
                    estimated = _estimate_leaves_constrained(
                        targets[k], points[k], row_index, offsets, sizes, n_rows, border, base.l2_leaf_reg,
                        base.leaf_estimation_iterations, weights, Float32(0.0), Float32(0.0),
                        split_constraints[0].has_monotone(), cons_state[0].bin_lower, cons_state[0].bin_upper,
                    )
                else:
                    estimated = _estimate_leaves_for_loss_constrained(
                        params.loss, targets[k], points[k], row_index, offsets, sizes, n_rows, base.l2_leaf_reg,
                        weights, Float32(0.0), Float32(0.0), split_constraints[0].has_monotone(),
                        cons_state[0].bin_lower, cons_state[0].bin_upper,
                    )
            elif plain_newton:
                estimated = _estimate_leaves(
                    targets[k], points[k], row_index, offsets, sizes, n_rows, border, base.l2_leaf_reg,
                    base.leaf_estimation_iterations, weights,
                )
            else:
                # `drawn`: the rows' weights, or (lane w1067) with subsample < 1 the tree's own sample's (a row outside
                # the draw weighs 0), as scikit-learn's `_update_terminal_regions` masks them; every row of the leaf
                # then takes its value
                estimated = _estimate_leaves_for_loss(
                    params.loss, targets[k], points[k], row_index, offsets, sizes, n_rows, base.l2_leaf_reg,
                    weights=drawn,
                )
            if len(estimated) != n_bins:
                raise Error("the estimator returned " + String(len(estimated)) + " values for a stage tree of "
                    + String(n_bins) + " leaves")
            var values = rescale_apply_leaves_host(points[k], estimated, rate, row_index, offsets, sizes, n_bins)
            if options.class_trees:
                # (lane w1067) class k's tree onto class k's scores and no other's (the device driver's one-plane add),
                # then the model's form: `classes` columns a leaf, the others 0
                _add_class_tree(scores, n_rows, k, bins, values)
                if held_moves:
                    var held_bins = _non_symmetric_bins(tree, layout, test_cindex, n_eval)
                    _add_class_tree(test_scores, n_eval, k, held_bins, values)
                values = stage_class_leaves(values, classes, k)
            elif held_moves:
                var test_bins = _non_symmetric_bins(tree, layout, test_cindex, n_eval)
                gbdt_eval_add_tree(test_scores, test_bins, values, dim)

            # ---- the model ----
            for i in range(len(tree.node_feature)):  # driver-loop: over the tree's nodes
                node_feature.append(tree.node_feature[i])
                node_bin.append(tree.node_bin[i])
                node_left.append(tree.node_left[i])
                node_right.append(tree.node_right[i])
            tree_node_offsets.append(len(node_feature))
            for i in range(len(values)):  # driver-loop: over the tree's leaf values
                model_leaves.append(values[i])
            for i in range(n_bins):  # driver-loop: over the tree's leaves
                model_weights.append(tree.leaf_weights[i])
            tree_leaf_offsets.append(len(model_leaves))
            if keeps_sets:
                for i in range(len(tree.set_words)):  # small-loop(one tree's set words)
                    model_sets.append(tree.set_words[i])
                tree_set_offsets.append(len(model_sets) // 8)  # (8: `NS_SET_WORDS`, the words of one set)
        stages_run += 1
        comptime if scored:
            # (lane w1068) the scorer over the training rows after this stage
            if options.class_trees:
                losses.append(-stage_score_host(scorers[0], False, scores, n_rows, dim))
            else:
                losses.append(-stage_score_host(scorers[0], False, points[0], n_rows, dim))
        else:
            if stage >= first_loss:
                losses.append(-Float64(fv) / loss_rows)
        if has_test:
            var t_loss: Float64
            comptime if scored:
                if options.score_held:
                    t_loss = -stage_score_host(scorers[0], True, test_scores, n_eval, dim)
                else:
                    t_loss = losses[len(losses) - 1]  # validation_fraction=None: the training rows' score decides
            else:
                t_loss = _held_out_loss(
                    options.class_trees, is_logloss, classes, grad_loss, border, eval, test_scores, n_eval, test_own,
                )
            test_losses.append(t_loss)
            detector.add_error(t_loss)
            if detector.is_need_stop():
                stopped_early = True
                break
    var fit_loop = fit_loop_stop(fit_loop_t0, stages_run)

    # ---- the last stage's loss (a scorer's last value is in the list already) ----
    comptime if not scored:
        var last: Float32
        if options.class_trees:
            _class_margins[True](scores, y, n_rows, classes, 0, own)
            last = _logloss_value(y, own, n_rows, Float32(STAGE_OWN_CLASS_BORDER), drawn)
        elif is_logloss:
            last = _logloss_value(y, points[0], n_rows, border, drawn)
        else:
            last = _loss_value(grad_loss, y, points[0], n_rows, drawn)
        losses.append(-Float64(last) / loss_rows)
        if bootstrap_on:
            losses = stage_bag_losses(losses, bag)  # each stage's over its own drawn weight (audit w1067a)
    var notices = List[Float64]()
    comptime if scored:
        notices = scorers[0].fit_notices()
    return GbdtHostNsModel(
        grid.fold_counts.copy(), grid.borders.copy(), grid.nan_treatment.copy(), tree_node_offsets^, node_feature^,
        node_bin^, node_left^, node_right^, tree_leaf_offsets^, model_leaves^, model_weights^, losses^, test_losses^,
        detector.best_iteration, stopped_early, fit_loop^, notices^, tree_set_offsets^, model_sets^,
    )
