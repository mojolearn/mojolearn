# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""criterion='absolute_error' ON THE EXTRA-TREES LAYOUT, THE CPU COLUMN: ExtraTreesRegressor, ExtraTreeRegressor and
the random-splitter DecisionTreeRegressor. The host image's regressor fit (extratrees/mojolearn_et_host_run.mojo
`EtHostForest.fit`) hands such a request here; every other criterion's fit is untouched.

THE RANDOM SPLITTER FOR THIS CRITERION (ours, in scikit-learn's meaning): a node examines max_features columns in its
own hashed order; each gets ONE threshold, drawn uniformly between the least and the greatest value the column takes
on the node's rows (a column that takes one value there is no split); the split of the smallest summed absolute
deviations is taken (ties: the lowest column); a node with no split among them examines the next max_features columns,
until one is found or the columns are exhausted. The search and the growth are the absolute-error grower's
(ensemble/forest_absolute_host.mojo, forest_absolute_body.mojo).

A NaN IN X IS A MISSING VALUE (lane w1101c; scikit-learn 1.9.1's random splitter, as the layout's other criteria
follow it: extratrees/impl/decisiontree/batched_levelalgo/missing_draw.mojo): a column's threshold is drawn between
the least and the greatest NUMBER it takes on the node's rows, the node's missing rows of that column all go to one
drawn side, and the node stores that side (the child with more rows when it held no missing row in the split's
column). The words: forest_absolute_body.mojo, MISSING VALUES UNDER A DRAWN THRESHOLD. An infinity is refused.

WHAT IS THE LAYOUT'S OWN and is taken from it unchanged: each tree's rows (`row_sample_for_host`: the bootstrap's
draw, or every row; the fit's out-of-bag pass regenerates the same draws), max_features' resolution, and the weights'
role (they weigh the criterion, with or without a bootstrap).

Also here: the request's reading for both columns (`et_absolute_params`), once a fit."""
from checks.numerics import ftz
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from core.hostptr import f32_ptr, read_f32
from ensemble.best_first import max_leaf_nodes_refusal
from ensemble.forest_absolute_body import AF
from ensemble.forest_absolute_export import forest_absolute_keep
from ensemble.forest_absolute_host import AbsHostFit, abs_list_words, abs_put_rows
from ensemble.forest_absolute_plan import AbsParams
from ensemble.forest_absolute_rf_host import forest_absolute_constraints
from ensemble.forest_fit_request import ForestFitArgs, fit_loop_put
from ensemble.host_layout import has_nan_f32_threaded
from ensemble.mojolearn_rf_host_impl import rf_host_col_major
from core.host_finite_scan import host_any_inf_f32
from ensemble.nan_refusal import RF_NONFINITE_REFUSAL
from extratrees.estimator import resolve_max_features
from extratrees.impl.randomforest.randomforest import resolve_n_sampled_rows, row_sample_for_host

#: the slots of the ExtraTrees layout's request (extratrees/mojolearn_trees_run.mojo N_FIT_PARAMS)
comptime ET_ABS_SLOTS = 22


def et_absolute_params(args: ForestFitArgs) raises -> AbsParams:
    """The ExtraTrees layout's request as the grower's parameters. The weights, when given, weigh the criterion."""
    var who = String("et_regressor_fit: ")
    if len(args) != ET_ABS_SLOTS:
        raise Error(who + "params must hold " + String(ET_ABS_SLOTS) + " values, got " + String(len(args)))
    if args.i(2) != 0:
        raise Error(who + "n_classes (slot 2) must be 0")
    var n_rows = args.i(0)
    var n_cols = args.i(1)
    if n_rows < 1 or n_cols < 1:
        raise Error(who + "n_rows and n_features must be >= 1")
    if args.oob != 0 or args.score != 0:
        raise Error("NotImplementedError: " + who + "criterion='absolute_error' forms no out-of-bag estimate inside "
            + "the fit; the forest's pass after the fit forms it")
    if args.i(3) < 1 or args.tree_start < 0:
        raise Error(who + "invalid tree count or first tree")
    if args.i(5) < 2:
        raise Error("Invalid value for min_samples_split: " + String(args.i(5)) + ". Should be >= 2.")
    if args.i(6) < 1:
        raise Error("Invalid value for min_samples_leaf " + String(args.i(6)) + ". Should be >= 1.")
    var weight_fraction = args.f(7)
    if not (weight_fraction >= 0.0 and weight_fraction <= 0.5):
        raise Error("The 'min_weight_fraction_leaf' parameter must be a float in the range [0.0, 0.5]. Got "
            + String(weight_fraction) + " instead.")
    var leaf_nodes = args.i(19)
    if leaf_nodes != -1 and leaf_nodes < 2:
        raise Error(max_leaf_nodes_refusal(leaf_nodes))
    var sampled = Int(resolve_n_sampled_rows(Int32(n_rows), args.i(11) != 0, Int32(args.i(18))))
    return AbsParams(
        n_rows=n_rows, n_cols=n_cols, n_out=max(args.outputs, 1), trees=args.i(3), tree_start=args.tree_start,
        sampled=sampled, max_depth=args.i(4) if args.i(4) >= 0 else -1, min_split=args.i(5), min_leaf=args.i(6),
        min_weight_fraction=weight_fraction, max_features=resolve_max_features(args.i(8), args.f(9), n_cols),
        min_impurity_decrease=args.f(10), max_leaf_nodes=leaf_nodes, max_leaves=-1, seed=UInt64(args.i(13)),
        random=True, bmax=2, weighted=args.weights != 0, missing=False)


def et_absolute_missing(mut params: AbsParams):
    """(lane w1101c) The parameters of a fit whose X holds a NaN, both columns': a row's code under a drawn threshold
    is then one of three (at most the threshold, above it, missing), so a column has three bins
    (ensemble/forest_absolute_body.mojo, MISSING VALUES UNDER A DRAWN THRESHOLD). Once a fit."""
    params.missing = True
    params.bmax = 3


def et_absolute_meta(params: AbsParams) -> List[Int64]:
    """The six metadata words the ExtraTrees export reports: [trees, outputs, depth cap bound, max depth, the columns
    a node examines, the rows a tree draws] (extratrees/mojolearn_et_host_run.mojo `et_legacy_meta`). No depth cap
    binds this grower."""
    var meta: List[Int64] = [Int64(params.trees), Int64(params.n_out), Int64(0), Int64(params.max_depth),
        Int64(params.max_features), Int64(params.sampled)]
    return meta^


def et_absolute_host(args: ForestFitArgs, row_major: Bool) raises -> Int:
    """One absolute-error fit of the ExtraTrees layout on the host; its export handle
    (ensemble/forest_absolute_export.mojo)."""
    var params = et_absolute_params(args)
    var meta = et_absolute_meta(params)
    var n_rows = params.n_rows
    var n_cols = params.n_cols
    var n_out = params.n_out
    var trees = params.trees
    var tree_start = params.tree_start
    var seed = params.seed
    var bootstrap = args.i(11) != 0
    var draws = Int32(args.i(18))
    var sampled = params.sampled
    if has_nan_f32_threaded(f32_ptr(args.x), n_rows * n_cols):
        # (lane w1101c) a NaN is a missing value (was refused here: RF_NAN_REFUSAL); an infinity beside it is refused
        # as the device's. The one scan this fit made; the second runs for an X with a NaN alone.
        if host_any_inf_f32(f32_ptr(args.x), n_rows * n_cols):
            raise Error(RF_NONFINITE_REFUSAL)
        et_absolute_missing(params)
    # the column-major X, flushed in place (the value a threshold is drawn from is the value the walk compares)
    var x = rf_host_col_major(read_f32(args.x, n_rows * n_cols), n_rows, n_cols, row_major)
    var cells = n_rows * n_cols
    var xw = abs_list_words[DType.float32](x)
    var flush_tasks = host_predict_task_count_work(cells, cells)
    var flush_chunk = host_predict_chunk(cells, flush_tasks)

    def flush(task: Int) {imm xw, imm flush_chunk, imm cells}:
        for i in range(task * flush_chunk, min((task + 1) * flush_chunk, cells)):  # native data loop (one task's cells)
            xw.store(i, ftz(xw.load(i)))

    host_parallelize(flush, flush_tasks, cells)
    var w_words = AF(f32_ptr(args.weights if params.weighted else args.y))
    var fit = AbsHostFit(params^, AF(f32_ptr(args.y)), w_words, List[Int32](length=1, fill=Int32(0)), x^,
                         List[Int32](length=1, fill=Int32(2)), List[Float32](), 1,
                         forest_absolute_constraints(args, n_cols, n_out))
    var loop_start = fit_loop_start()
    var done = 0
    while done < trees:  # driver-loop: over the groups of trees
        var group = min(fit.group_trees(), trees - done)
        fit.begin_group(done, group)
        var drawn = fit.drawn_words()
        var first = tree_start + done
        var messages = List[String](length=group, fill=String(""))

        def draw(t: Int) {mut messages, imm drawn, imm first, imm seed, imm bootstrap, imm draws, imm n_rows, imm sampled}:
            # one tree a task: its own part of the draws and its own message
            try:
                abs_put_rows(drawn, sampled, t, row_sample_for_host(Int32(n_rows), bootstrap, draws, seed, Int32(first + t)))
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
    forest.meta = meta^
    return forest_absolute_keep(forest^, args, n_cols)
