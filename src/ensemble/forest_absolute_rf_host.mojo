# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""criterion='absolute_error' ON THE RANDOM-FOREST LAYOUT, THE CPU COLUMN: RandomForestRegressor and the best-splitter
DecisionTreeRegressor. The host image's regressor fit (ensemble/mojolearn_rf_host_run.mojo `RfHostForestImage.fit`)
hands such a request here; every other criterion's fit is untouched.

WHAT IS THE LAYOUT'S OWN and is taken from it unchanged, so an absolute-error forest sees the data the other criteria
see: the candidate thresholds (the forest's quantile bins of the flushed X, ensemble/host/rf_oracle.mojo
`host_compute_quantiles`; for an X with a NaN its missing-aware form, whose last bin a column is the missing rows'), each tree's rows (`host_sampled_rows`: the bootstrap, the weighted bootstrap, or every row;
the fit's out-of-bag pass regenerates the same draws), the weights' checks and their role (they steer a bootstrap's
draws, or weigh the criterion of a fit without one, whose rows of weight 0 leave the fit). The split search and the
growth are the absolute-error grower's (ensemble/forest_absolute_host.mojo).

Also here: the request's reading for both columns (`forest_absolute_rf_params`), once a fit."""
from checks.numerics import ftz
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.hostptr import f32_ptr, read_f32, read_i32
from ensemble.best_first import max_leaf_nodes_refusal
from ensemble.forest_absolute_body import AF
from ensemble.forest_absolute_export import forest_absolute_keep
from ensemble.forest_absolute_host import AbsHostFit, abs_list_words, abs_put_rows, _scan
from ensemble.forest_absolute_plan import AbsParams
from ensemble.forest_fit_request import ForestFitArgs, fit_loop_put
from ensemble.host.rf_oracle import (
    RfHostQuantiles, host_compute_quantiles, host_sampled_rows, host_weight_qcdf, n_sampled_rows_host,
)
from ensemble.host_layout import has_nan_f32_threaded
from ensemble.mojolearn_rf_host_impl import rf_host_col_major, rf_host_weights_from
from core.host_finite_scan import host_any_inf_f32
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL

def forest_absolute_rf_params(args: ForestFitArgs) raises -> AbsParams:
    """The RF layout's request as the grower's parameters (the slots of ensemble/mojolearn_rf_run.mojo
    N_RF_FIT_PARAMS). `sampled` and `weighted` are the caller's to set (they depend on the weights); `bmax` is the bin
    count, at most the rows (the forest's silent clamp); any n_bins is served (a row's bin is a whole word), and
    max_leaves is the layout's leaf budget."""
    var who = String("rf_regressor_fit: ")
    if len(args) < 16 or len(args) > 18:
        raise Error(who + "params must hold 16 values (17 with min_weight_fraction_leaf, 18 with max_leaf_nodes), got "
            + String(len(args)))
    if args.i(2) != 0:
        raise Error(who + "n_classes (slot 2) must be 0")
    var n_rows = args.i(0)
    var n_cols = args.i(1)
    if n_rows < 1 or n_cols < 1:
        raise Error(who + "n_rows and n_cols must be >= 1")
    if args.oob != 0 or args.score != 0:
        raise Error("NotImplementedError: " + who + "criterion='absolute_error' forms no out-of-bag estimate inside "
            + "the fit; the forest's pass after the fit forms it")
    if args.i(3) < 1 or args.tree_start < 0:
        raise Error(who + "invalid tree count or first tree")
    if args.i(4) < 0:
        raise Error("Invalid max depth " + String(args.i(4)))
    var max_leaves = args.i(5)
    if not (max_leaves == -1 or max_leaves > 0):
        raise Error("Invalid max leaves " + String(max_leaves))  # the layout's words (ensemble/host/rf_oracle.mojo)
    if args.i(8) < 1:
        raise Error("Invalid value for min_samples_leaf " + String(args.i(8)) + ". Should be >= 1.")
    if args.i(9) < 2:
        raise Error("Invalid value for min_samples_split: " + String(args.i(9)) + ". Should be >= 2.")
    var fraction = args.f(6)
    if not (fraction > 0.0 and fraction <= 1.0):
        raise Error("max_features value " + String(fraction) + " outside permitted (0, 1] range")
    var examined = Int(Float32(n_cols) * Float32(fraction))  # the forest's rule (`n_sampled_cols_for`), float32
    examined = max(1, min(examined, n_cols))
    var bins = args.i(7)
    if bins < 1:
        raise Error("Invalid max_n_bins " + String(bins))
    if bins > n_rows:
        bins = n_rows
    var weight_fraction = args.f(16) if len(args) > 16 else 0.0
    if not (weight_fraction >= 0.0 and weight_fraction <= 0.5):
        raise Error("The 'min_weight_fraction_leaf' parameter must be a float in the range [0.0, 0.5]. Got "
            + String(weight_fraction) + " instead.")
    var leaf_nodes = args.i(17) if len(args) > 17 else -1
    if leaf_nodes != -1 and leaf_nodes < 2:
        raise Error(max_leaf_nodes_refusal(leaf_nodes))
    if leaf_nodes != -1 and max_leaves != -1:
        # both limits: best-first to the smaller (the other criteria's rule, `_bestfirst_budget_left`: "the tighter
        # binds"); max_leaves alone is the level-order budget (ensemble/forest_absolute_plan.mojo `take_splits`)
        leaf_nodes = min(leaf_nodes, max_leaves)
        max_leaves = -1
    return AbsParams(
        n_rows=n_rows, n_cols=n_cols, n_out=max(args.outputs, 1), trees=args.i(3), tree_start=args.tree_start,
        sampled=n_rows, max_depth=args.i(4), min_split=args.i(9), min_leaf=args.i(8),
        min_weight_fraction=weight_fraction, max_features=examined, min_impurity_decrease=args.f(10),
        max_leaf_nodes=leaf_nodes, max_leaves=max_leaves, seed=UInt64(args.i(13)), random=False, bmax=bins,
        weighted=False, missing=False)


def forest_absolute_rf_missing(args: ForestFitArgs, mut params: AbsParams) raises:
    """(lane w1101) The parameters of a fit whose X holds a NaN, both columns': one bin of every column is the missing
    rows', so the bins are at most the rows and one more, and at least two. (A row's bin is a whole word here: no
    256-bin limit.)"""
    params.missing = True
    params.bmax = max(2, min(args.i(7), params.n_rows + 1))


def forest_absolute_constraints(args: ForestFitArgs, n_cols: Int, n_out: Int) raises -> List[Int32]:
    """The request's monotonic_cst words (XF_W_MONOTONIC), empty for none; several outputs take none (the forest
    member refuses them in scikit-learn's words before any fit)."""
    if args.monotonic == 0:
        return List[Int32]()
    if n_out > 1:
        raise Error("ValueError: Monotonicity constraints are not supported with multiple outputs.")
    return read_i32(args.monotonic, n_cols)


def forest_absolute_rf_host(args: ForestFitArgs, row_major: Bool) raises -> Int:
    """One absolute-error fit of the RF layout on the host; its export handle (ensemble/forest_absolute_export.mojo)."""
    var params = forest_absolute_rf_params(args)
    var n_rows = params.n_rows
    var n_cols = params.n_cols
    var n_out = params.n_out
    var trees = params.trees
    var tree_start = params.tree_start
    var seed = params.seed
    var bootstrap = args.i(11) != 0
    if has_nan_f32_threaded(f32_ptr(args.x), n_rows * n_cols):
        # (lane w1101) a NaN is a missing value (was refused here); an infinity beside it is refused as the device's
        if host_any_inf_f32(f32_ptr(args.x), n_rows * n_cols):
            raise Error(RF_NONFINITE_REFUSAL)
        forest_absolute_rf_missing(args, params)
    var missing = params.missing
    var bins = params.bmax
    var weights = List[Float32]()
    if args.weights != 0:
        weights = rf_host_weights_from(f32_ptr(args.weights), n_rows, String("sample"))
    var steered = len(weights) > 0 and bootstrap
    params.weighted = len(weights) > 0 and not bootstrap
    # the column-major X, flushed in place as every forest fit flushes it, then the forest's bins
    var x = rf_host_col_major(read_f32(args.x, n_rows * n_cols), n_rows, n_cols, row_major)
    var cells = n_rows * n_cols
    var xw = abs_list_words[DType.float32](x)
    var flush_tasks = host_predict_task_count_work(cells, cells)
    var flush_chunk = host_predict_chunk(cells, flush_tasks)

    def flush(task: Int) {imm xw, imm flush_chunk, imm cells}:
        for i in range(task * flush_chunk, min((task + 1) * flush_chunk, cells)):  # native data loop (one task's cells)
            xw.store(i, ftz(xw.load(i)))

    host_parallelize(flush, flush_tasks, cells)
    var q: RfHostQuantiles
    if missing:
        q = host_compute_quantiles[True](x, n_rows, n_cols, bins, seed)
    else:
        q = host_compute_quantiles(x, n_rows, n_cols, bins, seed)
    # the forest's binned matrix as it is (a word a cell: any n_bins), taken out of the quantile result: no copy
    var codes = List[Int32]()
    swap(codes, q.bins)
    # the rows of a tree: the draw's count, or (weights in the criterion) the rows of positive weight
    var sampled = n_sampled_rows_host(bootstrap, Float32(args.f(12)), n_rows)
    if sampled <= 0:
        raise Error("max_samples " + String(args.f(12)) + " x n_rows " + String(n_rows) + " rounds to "
            + String(sampled) + " sampled rows; a tree needs at least one")
    var kept = List[Int32]()
    var qcdf = List[UInt64]()
    if steered:
        qcdf = host_weight_qcdf(weights, n_rows)
    if params.weighted:
        # the rows of positive weight, in order (the forest's `copy_if`), across the host's cores (audit w1048a: it
        # was one chain over the rows): a flag a row, the flags' exclusive scan, each kept row to its place
        var flags_held = List[Int32](length=n_rows + 1, fill=Int32(0))
        var places_held = List[Int32](length=n_rows + 1, fill=Int32(0))
        var fw = abs_list_words[DType.int32](flags_held)
        var pw = abs_list_words[DType.int32](places_held)
        var ww = abs_list_words[DType.float32](weights)
        var row_tasks = host_predict_task_count_work(n_rows, n_rows)
        var row_chunk = host_predict_chunk(n_rows, row_tasks)

        def flag(task: Int) {imm ww, imm fw, imm row_chunk, imm n_rows}:
            for i in range(task * row_chunk, min((task + 1) * row_chunk, n_rows)):  # native data loop (one task's rows)
                fw.store(i, Int32(1) if ww.load(i) != Float32(0.0) else Int32(0))

        host_parallelize(flag, row_tasks, n_rows)
        _scan(fw, pw, n_rows + 1)
        sampled = min(sampled, Int(places_held[n_rows]))
        kept = List[Int32](length=sampled, fill=Int32(0))
        var kw = abs_list_words[DType.int32](kept)

        def keep(task: Int) {imm fw, imm pw, imm kw, imm row_chunk, imm n_rows, imm sampled}:
            for i in range(task * row_chunk, min((task + 1) * row_chunk, n_rows)):  # native data loop (one task's rows)
                var at = Int(pw.load(i))
                if fw.load(i) != Int32(0) and at < sampled:
                    kw.store(at, Int32(i))

        host_parallelize(keep, row_tasks, n_rows)
        _ = len(flags_held)  # the splits above read and wrote these through their words
        _ = len(places_held)
    params.sampled = sampled
    var w_words = AF(f32_ptr(args.weights if params.weighted else args.y))
    var fit = AbsHostFit(params^, AF(f32_ptr(args.y)), w_words, codes^, List[Float32](length=1, fill=Float32(0)),
                         q.n_bins.copy(), q.values.copy(), bins, forest_absolute_constraints(args, n_cols, n_out))
    var loop_start = fit_loop_start()
    var done = 0
    while done < trees:  # driver-loop: over the groups of trees
        var group = min(fit.group_trees(), trees - done)
        fit.begin_group(done, group)
        var drawn = fit.drawn_words()
        var first = tree_start + done
        var messages = List[String](length=group, fill=String(""))

        def draw(t: Int) {mut messages, imm drawn, imm first, imm seed, imm bootstrap, imm steered, imm n_rows, imm sampled,
                          imm kept, imm qcdf}:
            # one tree a task: its own part of the draws and its own message (the forest's trees draw side by side too)
            try:
                if len(kept) > 0:
                    abs_put_rows(drawn, sampled, t, kept)
                elif steered:
                    abs_put_rows(drawn, sampled, t, host_sampled_rows(seed, first + t, True, n_rows, sampled, weight_qcdf=qcdf))
                else:
                    abs_put_rows(drawn, sampled, t, host_sampled_rows(seed, first + t, bootstrap, n_rows, sampled))
            except problem:
                messages[t] = String(problem)

        host_parallelize(draw, group, 64 * group * sampled)
        for t in range(group):  # small-loop(the group's trees: the first one refused)
            if messages[t].byte_length() > 0:
                raise Error(messages[t])
        fit.grow_group()
        done += group
    fit_loop_put(args.loop, fit_loop_stop(loop_start, trees))
    var forest = fit.finish()
    forest.meta = [Int64(trees), Int64(n_out), Int64(0)]
    _ = len(weights)
    return forest_absolute_keep(forest^, args, n_cols)
