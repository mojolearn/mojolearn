# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""XF_FIT_MEMBERS on a device (lane w1443): the fits of several RandomForest or best-splitter DecisionTree members
(ensemble/forest_members_types.mojo `ForestMembers`; core/abi/abi_members.mojo): a search's candidates and folds, grown as
more trees of the same rounds.

EVERY MEMBER'S TREES ARE ITS LONE FIT'S (ensemble/mojolearn_rf_run.mojo `_rf_classifier_fit_forest` /
`_rf_regressor_fit_forest`, ensemble/randomforest.mojo `_fit_forest_prepared_body`). A lone fit already grows its trees
together: `n_streams` of them in flight, each suspended where it waits for its splits, ONE wait a cycle for all
(DEVIATION 117). Here the cycle's wait serves every member's trees in flight.

WHAT IS MADE ONCE, per FOLD GROUP: the rows as the column-major plane, their NaN test, their flush, the targets; and the
quantile table with the binned rows once a distinct (bin count, seed): they are a function of the rows and of those two
alone. Nothing writes them after.

A MEMBER IS A MACHINE (`_Grow`): the lone fit's sampler, its builders (one a tree in flight, as many as the lone fit's),
its splits staging and its forest. A tree's rows are a hash of (the member's seed, the tree's number) and a node's columns
of (seed, tree, node): no draw is a stream that another tree or member advances. A member's launches read its group's words
and its own. So its trees are its lone fit's, bit for bit, whatever the set and however many trees are in flight.

WHICH MEMBERS: fits without row weights, out-of-bag words, class weights, constraints, a tree range, several outputs or the
trees' own rows. Answered FOREST_MEMBER_ALONE, with nothing of it to be read: every other; every member of a group whose
rows hold a NaN (the missing-aware builder's fit); a member whose settings the fit refuses (its lone fit
says so).

NOT SERVED (the image does not answer XF_CAP_MEMBERS): `fast` builds, whose quantile route is its own, and Apple: a
member's launches there are guarded by no witness, and Metal drops what stands behind a cut command buffer, so a queue as
long as a set's could lose a tree's launch with nothing to say so. The entry answers 1 under an identity trace or a stage
table.

THE ROOM (core/device_room.mojo): the groups go in queues that the device's free memory holds (one at least), each run to
its end before the next. A member reads its group's words and its own, so the queue moves no word.

LIFETIMES: a buffer a launch reads is in `groups` or `grown` before the launch is enqueued, and those lists are released
after a wait, whether the queue ran to its end or a step of it was refused. State: none but the export registry's."""
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext
from std.sys.info import size_of

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.device_room import device_room
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.fold_x_device import fold_x_fill
from core.neural_context import process_ctx
from core.rf_notices import rf_notice, RF_NOTICE_MAX_SAMPLES_IGNORED
from ensemble.decisiontree.batched_levelalgo.bins import BinScales
from ensemble.decisiontree.batched_levelalgo.builder import (
    TPB_DEFAULT, Builder, SplitStaging, TreeState, flush_splits_downloads, max_blocks_dimx_for, max_nodes,
    n_sampled_cols_for, workspace_layout,
)
from ensemble.decisiontree.batched_levelalgo.dataset import DatasetView
from ensemble.decisiontree.batched_levelalgo.kernels.builder_kernels_impl import launch_bin_dataset
from ensemble.decisiontree.batched_levelalgo.objectives import ObjectiveLike
from ensemble.decisiontree.batched_levelalgo.quantiles import Quantiles, compute_quantiles
from ensemble.decisiontree.decisiontree import TreeMetaDataNode
from ensemble.device_layout import device_has_nan_f32, upload_forest_x
from ensemble.flatnode import SparseTreeNode
from ensemble.forest_fit_request import ForestFitArgs, fit_loop_put, xf_importance_put
from ensemble.forest_members_types import FOREST_MEMBER_FITTED, ForestMembers, forest_members_at
from ensemble.instruments import FitInstruments
from ensemble.launch_clock import log_launch_ctx
from ensemble.mojolearn_rf_run import (
    CLT, DT, RLT, ClsObj, RegObj, RFExportTrees, _DEVCTX_SLOT, _check_criterion, _cls_criteria, _reg_criteria,
    _retain_rf_handle, _rf_fold_min_weight_count, _rf_min_weight_fraction, _rf_params_from, _rf_params_len_ok,
    rf_device_label_scale, rf_store_rows_x, rf_store_rows_y, rf_tree_rows,
)
from ensemble.randomforest import (
    FUSED_BOOTSTRAP_GATHER, LABELS_SAMPLED_ORDER, ROWS_SORTED_MIN_COLS, ForestPrep, RF_params, RandomForestMetaData,
    RowSampler, compute_feature_importances_host, ftz_features_kernel, launch_bootstrap_rows_labels, n_sampled_rows_for,
)

comptime _Request = MutPointer[ForestMembers, MutUntrackedOrigin]
comptime _F32P = MutPointer[Float32, MutUntrackedOrigin]

#: The image serves the request (the module note, NOT SERVED)
comptime FOREST_MEMBERS_SERVED = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL and not TARGET_HAS_APPLE_GPU


struct _Group(Movable):
    """One fold group's rows, targets and tables, kept to its queue's last wait."""
    var n: Int
    var d: Int
    var x: DeviceBuffer[DT]  # column-major
    #: a word a row: float32 targets, or a classifier's int32 codes as their bits
    var y: DeviceBuffer[DT]
    var ones: DeviceBuffer[DT]  # (the sample weights' place in a tree's view: never read, its fits have none)
    var preps: List[ForestPrep]
    var seeds: List[UInt64]  # per table: the seed it was sampled with

    def __init__(out self, ctx: DeviceContext, request: _Request, f: Int) raises:
        """The statements of the lone fit's entry for the rows and the targets (host words, a hand-off slot, or rows of the
        store). Raises for rows that hold a NaN: the group's members are fitted alone. Its waits."""
        var first = request[].fold_first[f]
        var n = request[].args[first].i(0)
        var d = request[].args[first].i(1)
        var x = request[].args[first].x
        var y = request[].args[first].y
        self.n = n
        self.d = d
        if request[].fold_rows[f]:
            self.x = rf_store_rows_x(ctx, request[].args[first].session, x, n, d)
        else:
            self.x = upload_forest_x(ctx, _F32P(unsafe_from_address=x), n, d, True)
        self.y = ctx.enqueue_create_buffer[DT](n)
        self.ones = ctx.enqueue_create_buffer[DT](1)
        self.preps = List[ForestPrep]()
        self.seeds = List[UInt64]()
        if device_has_nan_f32(ctx, self.x, n * d):
            raise Error("the rows hold a missing value")  # (never shown: each member's lone fit)
        if y < 0 and request[].fold_rows[f]:
            rf_store_rows_y[DT](ctx, y, x, n, self.y)
        else:
            fold_x_fill(ctx, self.y, y, n)
            ctx.synchronize()  # (host words are the caller's)
        log_launch_ctx(ctx, "ftz_features")
        ctx.enqueue_function[ftz_features_kernel](
            self.x.unsafe_ptr(), Int64(n * d), grid_dim=ceildiv(n * d, 256), block_dim=256,
        )

    def table(mut self, ctx: DeviceContext, bins: Int, seed: UInt64) raises -> Int:
        """The place of the quantile table and the binned rows of (`bins`, `seed`): found, or made by the lone fit's
        statements."""
        for p in range(len(self.preps)):  # driver-loop: over the group's tables (the distinct bin counts and seeds)
            if self.preps[p].max_n_bins == bins and self.seeds[p] == seed:
                return p
        var use_bins = bins <= 256
        var qr = compute_quantiles(ctx, self.x, bins, self.n, self.d, 4, seed, False)
        var binned = ctx.enqueue_create_buffer[DType.uint8](self.n * self.d if use_bins else 1)
        self.preps.append(ForestPrep(qr^, binned^, bins, self.n, self.d, use_bins, False))
        self.seeds.append(seed)
        var at = len(self.preps) - 1
        if use_bins:
            var edges = self.preps[at].qr.view()
            launch_bin_dataset(
                ctx, self.x.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), self.preps[at].d_bins,
                edges.quantiles_array, edges.n_bins_array, bins, self.n, self.d, 1, self.n, False,
            )
        return at


struct _Settled(Movable):
    """A member's settings as the lone fit settles them before its first launch."""
    var params: RF_params
    var scales: BinScales
    var outputs: Int
    var sampled: Int
    var notices: Int

    def __init__(out self, ctx: DeviceContext, args: ForestFitArgs, classifier: Bool, mut group: _Group) raises:
        """The statements of `_rf_classifier_fit_forest` / `_rf_regressor_fit_forest` and the head of
        `_fit_forest_prepared_body` for a fit without weights. Raises what they refuse. One wait for a regressor (the
        label scale's)."""
        if not _rf_params_len_ok(args):
            raise Error("forest members: a request's parameter slots")
        self.outputs = args.i(2) if classifier else 1
        if classifier and self.outputs < 2:
            raise Error("rf_classifier_fit: n_classes must be >= 2")
        _check_criterion("rf_fit_members", args.criterion, _cls_criteria() if classifier else _reg_criteria())
        self.params = _rf_params_from(args, args.criterion)
        self.scales = BinScales(1.0, 1.0)
        if not classifier:
            var none = ctx.enqueue_create_buffer[DT](1)
            self.scales = BinScales(
                Float32(rf_device_label_scale(ctx, group.y, none, group.n, rf_tree_rows(self.params, group.n))), Float32(1.0))
            _ = none^
        _rf_fold_min_weight_count(self.params, _rf_min_weight_fraction(args), group.n)
        self.params.validity_check()
        self.params.check()
        self.notices = 0
        if self.params.tree_params.max_n_bins > Int32(group.n):
            self.params.tree_params.max_n_bins = Int32(group.n)
        if not self.params.bootstrap and self.params.max_samples != Float32(1.0):
            rf_notice(self.notices, RF_NOTICE_MAX_SAMPLES_IGNORED, False)
            self.params.max_samples = Float32(1.0)
        self.sampled = n_sampled_rows_for(self.params.bootstrap, self.params.max_samples, group.n)
        if self.sampled <= 0:
            raise Error("max_samples rounds to no row")


struct _Grow[O: ObjectiveLike](Movable):
    """One member's fit in flight: `_fit_forest_prepared_body`'s sampler, builders, staging and states."""
    comptime Tree = Builder[Self.O, LABELS_SAMPLED_ORDER, False, False]
    var member: Int
    var n: Int
    var d: Int
    var outputs: Int
    var params: RF_params
    var trees: Int
    var next_tree: Int
    var active: Int  # its trees in flight
    var sampler: RowSampler
    var builders: List[Self.Tree]
    var staging: SplitStaging
    var states: List[TreeState[Self.O]]
    var slot_tree: List[Int]  # per state: its tree's number, -1 once the slot is done
    var forest: RandomForestMetaData[Self.O.DataT, Self.O.LabelT]
    # the group's words (handles of buffers that the group's list holds too)
    var x: DeviceBuffer[DT]
    var y: DeviceBuffer[DT]
    var ones: DeviceBuffer[DT]
    var bins: DeviceBuffer[DType.uint8]
    var edges: DeviceBuffer[DT]
    var counts: DeviceBuffer[DType.int32]
    var use_bins: Bool

    def __init__(out self, ctx: DeviceContext, member: Int, settled: _Settled, group: _Group, table: Int) raises:
        """The member's workspaces, by the lone fit's sizes (the constructors' own waits)."""
        var k = min(Int(settled.params.n_streams), Int(settled.params.n_trees))
        if k < 1:
            k = 1
        self.member = member
        self.n = group.n
        self.d = group.d
        self.outputs = settled.outputs
        self.params = settled.params
        self.trees = Int(settled.params.n_trees)
        self.next_tree = 0
        self.active = 0
        self.sampler = RowSampler(ctx, settled.params.bootstrap, settled.params.seed, group.n, settled.sampled, False, 0,
                                  n_slots=k, sort_rows=group.d >= ROWS_SORTED_MIN_COLS)
        self.builders = List[Self.Tree](capacity=k)
        for _ in range(k):  # small-loop(the trees in flight: one workspace each)
            self.builders.append(Self.Tree(ctx, settled.params.tree_params, Int32(0), settled.params.seed, settled.sampled,
                                           group.d, Int32(settled.outputs), settled.scales))
        self.staging = SplitStaging(ctx, k, self.builders[0].splits_capacity_bytes())
        self.states = List[TreeState[Self.O]](capacity=k)
        self.slot_tree = List[Int](capacity=k)
        self.forest = RandomForestMetaData[Self.O.DataT, Self.O.LabelT](
            List[TreeMetaDataNode[Self.O.DataT]](), settled.params, Int32(group.d))
        self.forest.notices = settled.notices
        for _ in range(self.trees):  # small-loop(the trees: empty places)
            self.forest.trees.append(TreeMetaDataNode[Self.O.DataT](
                Int32(-1), Int32(0), Int32(0), Float64(0), List[Scalar[Self.O.DataT]](),
                List[SparseTreeNode[Self.O.DataT]](), Int32(0), List[Int32]()))
        self.x = group.x.copy()
        self.y = group.y.copy()
        self.ones = group.ones.copy()
        self.bins = group.preps[table].d_bins.copy()
        self.edges = group.preps[table].qr.quantiles_array.copy()
        self.counts = group.preps[table].qr.n_bins_array.copy()
        self.use_bins = group.preps[table].use_bins
        for s in range(k):  # small-loop(the trees in flight: their places in the one readback)
            self.builders[s].adopt_shared_splits(self.staging, s)

    def _quantiles(self) -> Quantiles[Self.O.DataT]:
        return Quantiles[Self.O.DataT](
            MutPointer[Scalar[Self.O.DataT], MutUntrackedOrigin](unsafe_from_address=Int(self.edges.unsafe_ptr())),
            MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(self.counts.unsafe_ptr())),
        )

    def _begun(mut self, ctx: DeviceContext, s: Int, tree: Int, mut instr: FitInstruments) raises -> TreeState[Self.O]:
        """Tree `tree` begun in slot `s`: its rows, its labels in their order and its first launches, by the lone loop's
        statements. NO wait (a tree whose root is a leaf ends here, with its leaf pass's own)."""
        var labels = MutPointer[Scalar[Self.O.LabelT], MutUntrackedOrigin](unsafe_from_address=Int(self.y.unsafe_ptr()))
        var fused = False
        comptime if FUSED_BOOTSTRAP_GATHER:
            fused = self.params.bootstrap
        if fused:
            launch_bootstrap_rows_labels(
                ctx, self.sampler.selected_rows_[s], labels,
                self.builders[s].labels_s.value().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
                self.sampler.n_selected, self.n, UInt64(Int(self.sampler.rng_seed_for(Int32(tree)))),
            )
        else:
            self.sampler.sample(ctx, Int32(tree), s)
        self.builders[s].reset_for_tree(Int32(tree), self.sampler.n_selected)
        var view = DatasetView[Self.O.DataT, Self.O.LabelT](
            MutPointer[Scalar[Self.O.DataT], MutUntrackedOrigin](unsafe_from_address=Int(self.x.unsafe_ptr())),
            labels,
            self.ones.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](),
            Int64(self.n), Int64(self.d), Int64(1), Int64(self.n), Int32(self.sampler.n_selected), Int32(self.d),
            self.sampler.rows_ptr(s), Int32(self.outputs), False,
            self.bins.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), self.use_bins, False,
        )
        if fused:
            view.labels = self.builders[s].labels_s.value().unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin]()
        else:
            self.builders[s].stage_sampled_order(ctx, view)
        var edges = self._quantiles()
        return self.builders[s].begin_tree(ctx, view, edges, instr)

    def _take(mut self, ctx: DeviceContext, s: Int, mut instr: FitInstruments) raises -> Bool:
        """Slot `s` takes the member's next tree that has work after its root; False when none is left."""
        while self.next_tree < self.trees:  # driver-loop: over the trees that end at their root
            var tree = self.next_tree
            self.next_tree += 1
            var state = self._begun(ctx, s, tree, instr)
            if state.done:
                swap(self.forest.trees[tree], state.tree)
                continue
            if s < len(self.states):
                self.states[s] = state^
                self.slot_tree[s] = tree
            else:
                self.states.append(state^)
                self.slot_tree.append(tree)
            return True
        return False

    def prime(mut self, ctx: DeviceContext, mut instr: FitInstruments) raises:
        """One tree a slot."""
        for s in range(len(self.builders)):  # driver-loop: over the trees in flight
            if not self._take(ctx, s, instr):
                break
        self.active = len(self.states)

    def flush(mut self, ctx: DeviceContext) raises:
        """Every tree in flight's splits on their way home, in one copy: NO wait."""
        flush_splits_downloads(ctx, self.staging, self.builders)

    def advance(mut self, ctx: DeviceContext, mut instr: FitInstruments) raises:
        """After the wait that ends `flush`: each tree in flight one step on (a tree that ends runs its leaf pass, with
        its own wait, and its slot takes the next)."""
        var edges = self._quantiles()
        for s in range(len(self.states)):  # driver-loop: over the trees in flight
            if self.slot_tree[s] < 0:
                continue
            if not self.builders[s].advance_tree(ctx, edges, self.states[s], instr):
                continue
            swap(self.forest.trees[self.slot_tree[s]], self.states[s].tree)
            if not self._take(ctx, s, instr):
                self.slot_tree[s] = -1
                self.active -= 1


def _served(request: _Request, m: Int) -> Bool:
    """Whether member `m` is fitted here (the module note, WHICH MEMBERS). A dozen compares."""
    return (request[].args[m].weights == 0 and request[].args[m].oob == 0 and request[].args[m].score == 0
        and request[].args[m].tree_start == 0 and request[].args[m].outputs <= 1 and request[].args[m].monotonic == 0
        and not request[].args[m].tree_importance and not request[].args[m].tree_balanced
        and not request[].args[m].x_missing and not request[].args[m].rows.given())


def _member_bytes[O: ObjectiveLike](args: ForestFitArgs, n: Int, d: Int, outputs: Int) raises -> Int:
    """The device bytes of a member's trees in flight, by the builder's own sizes (its workspace's from
    `workspace_layout`; its partition scratch, its row and label copies and its leaf staging from their rules)."""
    var k = max(min(args.i(14), args.i(3)), 1)
    var columns = n_sampled_cols_for(Float32(args.f(6)), d)
    var batch = Int32(args.i(15))
    var space = workspace_layout(batch, Int32(min(args.i(7), n)), Int32(outputs), n, columns, size_of[O.BinT](), 32, 32, 16, 4)
    var slots = max_blocks_dimx_for(batch, n) * TPB_DEFAULT
    var leaves = min(100000, max_nodes(Int32(args.i(4))))
    return k * (space.device_total + 32 * slots + 20 * n + 64 * Int(batch) + leaves * (64 + 4 * outputs))


def _group_bytes[O: ObjectiveLike](request: _Request, f: Int) raises -> Int:
    """The device bytes fold group `f` and its members take in a queue (the room's item): the rows twice while they are
    turned, the targets, a byte a cell for each distinct table, and the members'."""
    var first = request[].fold_first[f]
    var n = request[].args[first].i(0)
    var d = request[].args[first].i(1)
    var bytes = 8 * n * d + 8 * n
    for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (their sizes)
        var new = True
        for q in range(first, m):  # driver-loop: over the members before it (a table they share)
            if request[].args[q].i(7) == request[].args[m].i(7) and request[].args[q].i(13) == request[].args[m].i(13):
                new = False
                break
        if new:
            bytes += n * d + 8 * d * min(request[].args[m].i(7), n)
        bytes += _member_bytes[O](request[].args[m], n, d, max(request[].args[m].i(2), 1))
    return bytes


def _queue[O: ObjectiveLike](ctx: DeviceContext, request: _Request, f0: Int, f1: Int, mut groups: List[_Group],
                             mut grown: List[_Grow[O]]) raises:
    """Fold groups `f0` .. `f1` grown to their end: `grown` holds the members fitted, their forests whole."""
    var instr = FitInstruments.disabled()
    for f in range(f0, f1):  # driver-loop: over this queue's fold groups (their rows, then their members)
        try:
            groups.append(_Group(ctx, request, f))
        except:
            ctx.synchronize()  # (rows with a missing value, or refused: each lone fit)
            continue
        var g = len(groups) - 1
        var first = request[].fold_first[f]
        for m in range(first, first + request[].fold_count[f]):  # driver-loop: over the group's members (their machines)
            if not _served(request, m):
                continue
            try:
                var settled = _Settled(ctx, request[].args[m], request[].classifier, groups[g])
                var table = groups[g].table(ctx, Int(settled.params.tree_params.max_n_bins), settled.params.seed)
                grown.append(_Grow[O](ctx, m, settled, groups[g], table))
            except:
                ctx.synchronize()  # (its settings, or its buffers, refused: its lone fit)
    request[].queued = max(request[].queued, len(grown))
    ctx.synchronize()
    var started = fit_loop_start()
    var active = 0
    for q in range(len(grown)):  # driver-loop: over the queue's members (their first trees)
        grown[q].prime(ctx, instr)
        active += grown[q].active
    while active > 0:  # driver-loop: over the cycles (their number is the longest member's)
        for q in range(len(grown)):  # driver-loop: over the queue's members (their splits on their way home)
            if grown[q].active > 0:
                grown[q].flush(ctx)
        ctx.synchronize()  # every tree in flight, of every member
        request[].waits += 1
        active = 0
        for q in range(len(grown)):  # driver-loop: over the queue's members (their trees one step on)
            if grown[q].active > 0:
                grown[q].advance(ctx, instr)
                active += grown[q].active
    ctx.synchronize()
    request[].waits += 1
    for q in range(len(grown)):  # driver-loop: over the queue's members (the set's loop: they ran in it together)
        grown[q].forest.fit_loop = fit_loop_stop(started, grown[q].trees)


def _queue_ended[O: ObjectiveLike](ctx: DeviceContext, request: _Request, f0: Int, f1: Int, mut groups: List[_Group],
                                   mut grown: List[_Grow[O]]) raises:
    """`_queue`; where a step of it is refused (the device's memory), what is queued ends before the refusal goes on, so
    that the caller may release the buffers it reads."""
    try:
        _queue[O](ctx, request, f0, f1, groups, grown)
    except error:
        try:
            ctx.synchronize()
        except:
            pass  # (the step's own refusal stands)
        raise error^


def _keep[LT: DType](request: _Request, member: Int, mut forest: RandomForestMetaData[DT, LT]):
    """A member's forest into the export registry, as the lone fit's tail: its importances, its loop words, its handle.
    A refusal leaves it to its lone fit."""
    try:
        if request[].args[member].importance != 0:
            var d = request[].args[member].i(1)
            var values = List[Float32](length=d, fill=0.0)
            var per_tree = List[Float32]()
            compute_feature_importances_host(forest, values, per_tree, False)
            xf_importance_put(request[].args[member], d, values, per_tree)
        fit_loop_put(request[].args[member].loop, forest.fit_loop)
        var trees = RFExportTrees()
        swap(trees, forest.trees)
        request[].handles[member] = _retain_rf_handle(trees^, forest.notices)
        request[].status[member] = FOREST_MEMBER_FITTED
    except:
        pass  # (FOREST_MEMBER_ALONE)


def _classifiers(ctx: DeviceContext, request: _Request, f0: Int, f1: Int) raises:
    """One queue of a classifiers' request, its forests kept."""
    var groups = List[_Group](capacity=f1 - f0)
    var grown = List[_Grow[ClsObj]]()
    try:
        _queue_ended[ClsObj](ctx, request, f0, f1, groups, grown)
        for q in range(len(grown)):  # driver-loop: over the queue's members (their forests kept)
            var member = grown[q].member
            _keep[CLT](request, member, grown[q].forest)
    finally:
        # the launches above read these to the last wait
        _ = len(grown)
        _ = len(groups)


def _regressors(ctx: DeviceContext, request: _Request, f0: Int, f1: Int) raises:
    """One queue of a regressors' request, its forests kept."""
    var groups = List[_Group](capacity=f1 - f0)
    var grown = List[_Grow[RegObj]]()
    try:
        _queue_ended[RegObj](ctx, request, f0, f1, groups, grown)
        for q in range(len(grown)):  # driver-loop: over the queue's members (their forests kept)
            var member = grown[q].member
            _keep[RLT](request, member, grown[q].forest)
    finally:
        # the launches above read these to the last wait
        _ = len(grown)
        _ = len(groups)


def forest_fit_members_device(address: Int) raises -> Int:
    """The entry (the module note): 0 with every member's status written; 1, with nothing written, where the request is
    not served. Raised: the members not yet answered are their lone fits'; those answered FITTED hold their handles."""
    comptime if not FOREST_MEMBERS_SERVED:
        return 1
    var request = forest_members_at(address)
    var folds = len(request[].fold_first)
    if folds == 0:
        return 0
    var asked = FitInstruments()
    if asked.trace.enabled or asked.times.enabled:
        return 1
    var ctx = process_ctx[_DEVCTX_SLOT]()
    var item = 1
    for f in range(folds):  # driver-loop: over the fold groups (their sizes, for the room)
        item = max(item, _group_bytes[ClsObj](request, f) if request[].classifier else _group_bytes[RegObj](request, f))
    # THE ROOM (the module note): `per` groups a queue, one at least. Once a request
    var per = max(device_room(ctx, folds, item), 1)
    var f0 = 0
    while f0 < folds:  # driver-loop: over the queues of fold groups that the device's room holds
        var f1 = min(folds, f0 + per)
        if request[].classifier:
            _classifiers(ctx, request, f0, f1)
        else:
            _regressors(ctx, request, f0, f1)
        f0 = f1
    _ = ctx^
    return 0
