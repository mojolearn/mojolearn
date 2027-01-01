# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XF_FIT_MEMBERS of the ExtraTrees image (lane w1443): the fits of several ExtraTrees or random-splitter DecisionTree
members (ensemble/forest_members_types.mojo `ForestMembers`; core/abi/abi_members.mojo): a search's candidates and folds.

EVERY MEMBER'S TREES ARE ITS LONE FIT'S (extratrees/mojolearn_trees_run.mojo `_et_classifier_fit_run` /
`_et_regressor_fit_run`, extratrees/impl/randomforest/randomforest.mojo `fit_classification_device` /
`fit_regression_device_f32`). A lone fit already grows its trees in ONE merged frontier (DEVIATION 211): a launch spans
them, each node carrying its tree's id, each tree's rows in a slot of its own; a tree is a function of (the seed, its id,
its settings, the dataset) alone.

WHAT IS MADE ONCE, per FOLD GROUP: the rows on the device, and the dataset the trainer reads (the plane, its finite test,
its class ids); a regressor's once a distinct bootstrap size, which its label scale reads.

SETS: members of a group that agree on everything a launch reads (the seed, the bootstrap and its size, max_features,
min_samples_leaf, min_impurity_decrease, the criterion) and grow depth-wise are ONE call of the trainer: their trees are
more trees of the same launches, each tree's queue reading its own max_depth and min_samples_split (`SET`, builder.mojo
`train_forest_classification_device`). A member alone in its set, or grown best first, is the trainer's call of its lone
fit over the group's dataset.

WHICH MEMBERS: fits without row weights, out-of-bag words, class weights, constraints, a tree range or several outputs.
Answered FOREST_MEMBER_ALONE, with nothing of it to be read: every other; every member of a group whose rows hold a NaN or
are refused; a member whose settings the fit refuses (its lone fit says so).

NOT SERVED (the image does not answer XF_CAP_MEMBERS): `fast` builds. The entry answers 1 under an identity trace, whose
stages are named by a fit's groups.

THE ROOM (core/device_room.mojo): one dataset is on the device at a time, as in a lone fit, and the trainer asks how many
trees one group of its launches holds (`et_group_cap`): no tree depends on the grouping.

LIFETIMES: the store's taken rows and a slot's copied labels are held to the end of their group's last call, which waits.
State: none but the export registry's."""
from max.gpu.host import DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.identity_trace import IdentityTrace
from core.neural_context import process_ctx
from ensemble.forest_fit_request import ForestFitArgs, fit_loop_put
from ensemble.forest_members_types import FOREST_MEMBER_FITTED, ForestMembers, forest_members_at
from extratrees.config_request import et_config_from
from extratrees.estimator import ExtraTreesConfig, FitPlan, FitResult, classifier_plan, depth_cap_bound, regressor_plan
from extratrees.impl.decisiontree.batched_levelalgo.builder import (
    DeviceDataset, train_forest_classification_device, train_forest_regression_device, upload_dataset_codes_i32,
    upload_dataset_labels_quantized,
)
from extratrees.impl.decisiontree.decisiontree import DecisionTreeParams
from extratrees.impl.decisiontree.flatnode import TreeMetaDataNode
from extratrees.impl.randomforest.randomforest import Forest, bootstrap_draws, error_checking, resolve_n_sampled_rows
from extratrees.mojolearn_trees_run import (
    ET_STORE, N_FIT_PARAMS, _DEVCTX_SLOT, _copy_f32, et_lent_words, et_retain_handle, et_store_take, et_store_take_column,
)

comptime _Request = MutPointer[ForestMembers, MutUntrackedOrigin]

#: The image serves the request (the module note, NOT SERVED)
comptime ET_MEMBERS_SERVED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL


struct _Plan(Movable):
    """One member's settings as its lone fit resolves them."""
    var member: Int
    var seed: UInt64
    var plan: FitPlan
    var sampled: Int32  # the rows a tree draws (`resolve_n_sampled_rows`)
    var draws: Int  # a regressor's label scale reads it (`bootstrap_draws`)
    var done: Bool

    def __init__(out self, args: ForestFitArgs, member: Int, classifier: Bool) raises:
        """The refusals and the plan of the lone fit's entry for a fit without weights."""
        if len(args) != N_FIT_PARAMS or args.f(20) != Float64(1):
            raise Error("forest members: a request's parameter slots")
        var n = Int32(args.i(0))
        var d = Int32(args.i(1))
        var config = et_config_from(args, ExtraTreesConfig() if classifier else ExtraTreesConfig().for_regression())
        self.member = member
        self.seed = config.random_state
        self.plan = classifier_plan(config, n, d) if classifier else regressor_plan(config, n, d)
        error_checking(n, d, self.plan.n_trees)
        self.sampled = resolve_n_sampled_rows(n, self.plan.bootstrap, self.plan.n_sampled_rows)
        self.draws = bootstrap_draws(n, self.plan.bootstrap, self.plan.n_sampled_rows)
        self.done = False

    def joins(self, other: Self) -> Bool:
        """The two members' trees may stand in the same launches (the module note, SETS). A dozen compares."""
        ref a = self.plan.params
        ref b = other.plan.params
        return (self.seed == other.seed and self.plan.bootstrap == other.plan.bootstrap and self.sampled == other.sampled
            and a.max_leaf_nodes == -1 and b.max_leaf_nodes == -1 and a.max_leaves == -1 and b.max_leaves == -1
            and a.max_features == b.max_features and a.min_samples_leaf == b.min_samples_leaf
            and a.min_impurity_decrease == b.min_impurity_decrease and a.split_criterion == b.split_criterion
            and a.max_batch_size == b.max_batch_size)


def _served(request: _Request, m: Int) -> Bool:
    """Whether member `m` is fitted here (the module note, WHICH MEMBERS). A dozen compares."""
    return (request[].args[m].weights == 0 and request[].args[m].oob == 0 and request[].args[m].score == 0
        and request[].args[m].tree_start == 0 and request[].args[m].outputs <= 1 and request[].args[m].monotonic == 0
        and not request[].args[m].tree_importance and not request[].args[m].tree_balanced
        and not request[].args[m].x_missing and not request[].args[m].rows.given()
        and request[].args[m].y_codes == request[].classifier)


def _set_grown(ctx: DeviceContext, request: _Request, mut dataset: DeviceDataset, scale: Float64, mut plans: List[_Plan],
               lead: Int, mut shaped: Float32) raises:
    """The set of `plans[lead]` grown by one call of the trainer, each member's forest kept in the export registry.
    `shaped`: the max_features the dataset's row-major copy and codes were made or refused for (-1: none yet). Whether a
    fit reads them is decided by its own max_features (`DeviceDataset.ensure_row_major`), and a regressor's thresholds are
    drawn on the codes where it does, so a set of another max_features decides anew, as its lone fits do."""
    var members = List[Int]()
    var tree_ids = List[Int32]()
    var own = List[DecisionTreeParams]()
    for p in range(lead, len(plans)):  # driver-loop: over the group's members not yet grown
        if plans[p].done or (p != lead and not plans[lead].joins(plans[p])):
            continue
        plans[p].done = True
        members.append(p)
        for t in range(Int(plans[p].plan.n_trees)):  # small-loop(the member's trees: an id and its settings each)
            tree_ids.append(Int32(t))
            own.append(plans[p].plan.params)
    request[].queued = max(request[].queued, len(members))
    var params = plans[lead].plan.params
    var bootstrap = plans[lead].plan.bootstrap
    var sampled = plans[lead].sampled
    var seed = plans[lead].seed
    ctx.synchronize()
    if shaped != params.max_features:
        dataset.has_rm = False
        dataset.has_bins = False
        shaped = params.max_features
    var started = fit_loop_start()
    var trees: List[TreeMetaDataNode[DType.float32]]
    if request[].classifier:
        if len(members) > 1:
            trees = train_forest_classification_device[False, True](
                ctx, dataset, params, tree_ids, seed, bootstrap=bootstrap, n_sampled_rows=sampled, own_params=own)
        else:
            trees = train_forest_classification_device(
                ctx, dataset, params, tree_ids, seed, bootstrap=bootstrap, n_sampled_rows=sampled)
    elif len(members) > 1:
        trees = train_forest_regression_device[False, True](
            ctx, dataset, scale, params, tree_ids, seed, bootstrap=bootstrap, n_sampled_rows=sampled, own_params=own)
    else:
        trees = train_forest_regression_device(
            ctx, dataset, scale, params, tree_ids, seed, bootstrap=bootstrap, n_sampled_rows=sampled)
    request[].waits += 1
    for q in range(len(members) - 1, -1, -1):  # driver-loop: over the set's members, the last first (their trees taken off
        # the end of the trainer's list)
        var p = members[q]
        var count = Int(plans[p].plan.n_trees)
        var back = List[TreeMetaDataNode[DType.float32]](capacity=count)
        for _ in range(count):  # small-loop(the member's trees: moved)
            back.append(trees.pop())
        var forest = Forest(Int32(max(request[].args[plans[p].member].i(2), 1)))
        for _ in range(count):  # small-loop(the member's trees: moved, in their order)
            forest.trees.append(back.pop())
        forest.n_trees = plans[p].plan.n_trees
        forest.fit_loop = fit_loop_stop(started, count)
        var member = plans[p].member
        try:
            var bound = depth_cap_bound(forest, plans[p].plan)
            fit_loop_put(request[].args[member].loop, forest.fit_loop)
            request[].handles[member] = et_retain_handle(FitResult(forest^, plans[p].plan, bound))
            request[].status[member] = FOREST_MEMBER_FITTED
        except:
            pass  # (FOREST_MEMBER_ALONE)


def _grown(ctx: DeviceContext, request: _Request, mut plans: List[_Plan], x: Int, x_dev: Int, y: Int, y_dev: Int) raises:
    """A fold group's members over its rows: `x` host words or a hand-off slot's word (row-major), or `x_dev` the device
    address of the store's taken rows; `y` host words, or `y_dev` the targets' device address."""
    var first = plans[0].member
    var n = Int32(request[].args[first].i(0))
    var d = Int32(request[].args[first].i(1))
    var none = List[Float32]()
    if request[].classifier:
        var dataset = upload_dataset_codes_i32(
            ctx, none, y, n, d, Int32(request[].args[first].i(2)), x_addr=x, x_row_major=x_dev == 0, x_dev_rows=x_dev,
            codes_dev=y_dev)
        if dataset.x_nan:
            return  # (the missing-value trainer's: each member's lone fit)
        var shaped = Float32(-1.0)
        for p in range(len(plans)):  # driver-loop: over the group's members (each set once, by its first)
            if not plans[p].done:
                _set_grown(ctx, request, dataset, Float64(1.0), plans, p, shaped)
        return
    var targets = List[Float32]() if y_dev != 0 else _copy_f32(y, Int(n))
    for s in range(len(plans)):  # driver-loop: over the group's members (each bootstrap size once, by its first)
        if plans[s].done:
            continue
        var scale = Float64(1.0)
        var dataset = upload_dataset_labels_quantized(
            ctx, none, targets, n, d, scale, x_addr=x, x_row_major=x_dev == 0, x_dev_rows=x_dev, y_dev=y_dev,
            draws=plans[s].draws)
        if dataset.x_nan:
            return
        var shaped = Float32(-1.0)
        for p in range(s, len(plans)):  # driver-loop: over the members of that size (each set once, by its first)
            if not plans[p].done and plans[p].draws == plans[s].draws:
                _set_grown(ctx, request, dataset, scale, plans, p, shaped)


def _group(ctx: DeviceContext, request: _Request, f: Int) raises:
    """Fold group `f`: its members' plans, its rows where the trainer reads them, its sets."""
    var first = request[].fold_first[f]
    var plans = List[_Plan]()
    for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (their settings)
        if not _served(request, m):
            continue
        try:
            plans.append(_Plan(request[].args[m], m, request[].classifier))
        except:
            pass  # (refused: its lone fit says so)
    if len(plans) == 0:
        return
    var n = request[].args[first].i(0)
    var d = request[].args[first].i(1)
    var x = request[].args[first].x
    var y = request[].args[first].y
    if not request[].fold_rows[f]:
        var lent = et_lent_words[DType.int32](ctx, y, n)  # (a slot's words, codes or targets, as they are)
        _grown(ctx, request, plans, x, 0, 0 if y < 0 else y, Int(lent.unsafe_ptr()) if y < 0 else 0)
        ctx.synchronize()
        _ = lent^  # the fits above read it
        return
    var store = ET_STORE.get_or_create_ptr()
    var taken = et_store_take(ctx, request[].args[first].session, x, n, d)
    var y_taken = -1
    try:
        var raw = store[]._held(taken, n * d)
        var y_at = 0
        if y < 0:
            y_taken = et_store_take_column(ctx, y, x, n)
            y_at = Int(store[]._held(y_taken, n).unsafe_ptr())
        _grown(ctx, request, plans, 0, Int(raw.unsafe_ptr()), 0 if y < 0 else y, y_at)
        ctx.synchronize()
        _ = raw^  # the fits above read the taken rows
    finally:
        store[].free(ctx, taken)
        if y_taken >= 0:
            store[].free(ctx, y_taken)


def et_fit_members_device(address: Int) raises -> Int:
    """The entry (the module note): 0 with every member's status written; 1, with nothing written, where the request is
    not served. A group whose rows are refused, or a step of it, leaves its members not yet answered to their lone fits."""
    comptime if not ET_MEMBERS_SERVED:
        return 1
    var trace = IdentityTrace()
    if trace.enabled:
        return 1
    var request = forest_members_at(address)
    var ctx = process_ctx[_DEVCTX_SLOT]()
    for f in range(len(request[].fold_first)):  # driver-loop: over the fold groups (one on the device at a time)
        try:
            _group(ctx, request, f)
        except:
            ctx.synchronize()  # (what is queued ends before the next group's rows; the members' lone fits say why)
    _ = ctx^
    return 0
