# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Multi-device IsolationForest fit: whole-tree shards over a `DevicePlan`.

The single-device fit (`isolation_forest/impl/isolation_forest.mojo`,
`IsolationForest.fit`) holds no device-count branch. `fit_dispatch` takes the
plan the binding entry read once; with `plan.single()` it calls that fit
unchanged (same arguments, same order, so the same bits). Otherwise each
owner builds a contiguous range of whole trees with the unchanged
single-device fit on its own device, seeded at the range's first global tree
id, and the root model keeps the owners' buffers (`IsolationForestModel.
shards`). No floating-point value from one owner is combined with another's
at fit time; scoring carries the path-length accumulator through global tree
order (`_pooled_path_lengths` in the impl file).
"""
from max.gpu.host import DeviceContext
from core.driver_device_ctx import driver_device_ctx, driver_key, driver_rank_own

from core.device_plan import DevicePlan
from core.host_parallel import host_parallelize
from core.identity_trace import IdentityTrace
from core.fit_loop_clock import fit_loop_start, fit_loop_stop
from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.fold_x_device import FOLD_X_STORE
from core.fold_x_word import fold_x_slot
from isolation_forest.impl.isolation_forest import (
    IFLaunchKnobs,
    IFModelShard,
    IF_params,
    IsolationForest,
    IsolationForestModel,
)


def fit_dispatch(
    plan: DevicePlan,
    forest: IsolationForest,
    ctx: DeviceContext,
    input_colmajor: List[Float32],
    n_rows: Int,
    n_cols: Int,
    mut model: IsolationForestModel,
    mut trace: IdentityTrace,
    knobs: IFLaunchKnobs = IFLaunchKnobs.default(),
    src_addr: Int = 0,
    global_tree_start: Int = 0,
    colmajor_addr: Int = 0,
) raises:
    """`forest.fit(...)` on one device, or whole-tree shards over `plan`.

    One device (`plan.single()`, the old `setting == "" or setting == "1"`
    test) runs `IsolationForest.fit` unchanged. Otherwise the root model gets
    the same prologue (checks, sizes, scalar fields) as a one-device fit, then
    the trees are built by `_fit_tree_shards`. The refusals and their order
    are the ones the old in-file branch had.
    """
    if plan.single():
        forest.fit(ctx, input_colmajor, n_rows, n_cols, model, trace, knobs,
                   src_addr, global_tree_start, colmajor_addr)
        return
    var shape = forest.fit_prologue(
        input_colmajor, n_rows, n_cols, model, src_addr, colmajor_addr
    )
    _ = shape^
    var count = Int(plan.setting)
    if count < 1 or count > 64:
        raise Error("parallel IsolationForest requires 1..64 devices")
    if trace.enabled:
        raise Error("parallel IsolationForest does not export diagnostic traces")
    # The fit loop clock (lane alm-forest, 2026-11-24): the whole-tree shards
    # build over the plan's devices; `_fit_tree_shards` returns after every
    # owner synchronized, so the second read adds no synchronization. The
    # region holds each owner's upload and scratch (one per device).
    var loop_start = fit_loop_start()
    _fit_tree_shards(plan, ctx, input_colmajor, src_addr, n_rows, n_cols,
                     forest.params, model, knobs, count, global_tree_start)
    model.fit_loop = fit_loop_stop(loop_start, forest.params.n_estimators)


def fit_params_dispatch(
    plan: DevicePlan,
    ctx: DeviceContext,
    mut forest: IsolationForestModel,
    input_colmajor: List[Float32],
    n_rows: Int,
    n_cols: Int,
    params: IF_params,
    mut trace: IdentityTrace,
    knobs: IFLaunchKnobs = IFLaunchKnobs.default(),
    src_addr: Int = 0,
    global_tree_start: Int = 0,
) raises:
    """The impl file's module-level `fit(ctx, forest, ...)` routed through
    `fit_dispatch`: build `IsolationForest(params)` and fit `forest`."""
    var if_model = IsolationForest(params)
    fit_dispatch(plan, if_model, ctx, input_colmajor, n_rows, n_cols, forest,
                 trace, knobs, src_addr, global_tree_start)


def _fit_tree_shards(plan: DevicePlan, ctx: DeviceContext,
    input_colmajor: List[Float32], src_addr: Int, rows: Int, columns: Int,
    params: IF_params, mut model: IsolationForestModel, knobs: IFLaunchKnobs,
    count: Int, global_tree_start: Int = 0,
) raises:
    """Build canonical whole-tree ranges and retain each owner's model buffers.
    `global_tree_start` (lane w707a): the index of the plan's first tree (a warm
    start grows its new trees only); each owner's stream base is its own first
    tree past it.

    Training data remains replicated. No complete forest is allocated on the
    root; only successful owners are published after every worker joins.

    THE FAULT ARM is isolation_forest/sabotage/w1084b_iforest_owner_stream_early.patch:
    every owner but the first seeds its trees one RNG stream early. `first` is a
    curand subsequence base and nothing else (every buffer is indexed by the
    LOCAL tree id), so the shard's trees are entirely different.
    """
    # fast-refusals (2026-12-07): the refusal outside IDENTICAL is gone. Each
    # owner builds whole trees with the one-device `forest.fit` of its mode;
    # trees never combine floats across owners, so `fast` takes the same split.
    var active = min(count, params.n_estimators)
    ctx.synchronize()
    var shards = List[IFModelShard]()
    # the record the shards' contexts are opened under, kept with them for predict / export (lane driver-ctx2,
    # core/driver_device_ctx.mojo KEPT CONTEXTS); once per fit
    var key = driver_key(False)
    for rank in range(active):
        var first = params.n_estimators * rank // active
        var width = params.n_estimators * (rank + 1) // active - first
        var device = driver_device_ctx(plan, rank)
        var rank_key = key.copy()
        # a repeated device's context is the rank's own (`driver_device_ctx` plan form, bound plans only)
        rank_key.own = plan.bound and driver_rank_own(plan.devices, rank)
        var feature_indices = device.enqueue_create_buffer[DType.int32](1)
        var feature = device.enqueue_create_buffer[DType.int32](1)
        var threshold = device.enqueue_create_buffer[DType.float32](1)
        var left = device.enqueue_create_buffer[DType.int32](1)
        var right = device.enqueue_create_buffer[DType.int32](1)
        var offsets = device.enqueue_create_buffer[DType.int32](1)
        var nodes = device.enqueue_create_buffer[DType.int32](1)
        var depths = device.enqueue_create_buffer[DType.int32](1)
        var marked = device.enqueue_create_buffer[DType.int32](1)  # (lane w1101b) the owner's coded words
        shards.append(IFModelShard(device^, feature_indices^, feature^,
            threshold^, left^, right^, offsets^, nodes^, depths^, first, width,
            List[Int32](), List[Int32](), rank_key^, marked^))
    # THE FOLD X WORD (lane vdf2-tail2): every owner fills its training copy
    # from the fold slot with `fold_x_fill` on its own context (a device
    # copy). AMD (HIP) cross-device copies are staged through pinned host
    # memory (core/multi_gpu.mojo `transfer_bytes`: MI300X SR-IOV peer copies
    # read stale cells), so there the slot is read ONCE into a pinned buffer
    # on the root context (the store's device) and every owner uploads from
    # it: a transport stage, no host pass over the cells.
    var owner_src = src_addr
    var staged = ctx.enqueue_create_host_buffer[DType.float32](1)
    comptime if TARGET_HAS_AMD_GPU:
        if src_addr < 0 and active > 1:
            staged = ctx.enqueue_create_host_buffer[DType.float32](max(rows * columns, 1))
            FOLD_X_STORE.get_or_create_ptr()[].read(ctx, fold_x_slot(src_addr), Int(staged.unsafe_ptr()),
                                                    rows * columns)
            owner_src = Int(staged.unsafe_ptr())
    # (lane w1441) a weighted fit's rows in a slot (`IF_params.drawn` below 0): every owner copies its own trees' part of it,
    # device to device, by the same rule
    var config = params.copy()
    var staged_rows = ctx.enqueue_create_host_buffer[DType.float32](1)
    comptime if TARGET_HAS_AMD_GPU:
        if params.drawn < 0 and active > 1:
            var words = params.n_estimators * min(params.max_samples, rows)
            staged_rows = ctx.enqueue_create_host_buffer[DType.float32](words)
            FOLD_X_STORE.get_or_create_ptr()[].read(ctx, fold_x_slot(params.drawn), Int(staged_rows.unsafe_ptr()), words)
            config.drawn = Int(staged_rows.unsafe_ptr())
    var failures = List[Int](length=active, fill=0)
    # (lane w1101b) one word an owner: its upload's scan found a NaN in X (every owner uploads the same X, so they
    # agree), and its trees then carry coded words (`IFModelShard.node_marked`)
    var with_missing = List[Int](length=active, fill=0)
    var sp = rebind[MutPointer[IFModelShard, MutUntrackedOrigin]](shards.unsafe_ptr())
    var fp = rebind[MutPointer[Int, MutUntrackedOrigin]](failures.unsafe_ptr())
    var wp = rebind[MutPointer[Int, MutUntrackedOrigin]](with_missing.unsafe_ptr())
    var xp = rebind[MutPointer[Float32, MutUntrackedOrigin]](input_colmajor.unsafe_ptr())
    var size = len(input_colmajor)
    def task(rank: Int) {imm sp, imm fp, imm wp, imm xp, imm size, imm owner_src,
                         imm rows, imm columns, imm knobs, imm config, imm global_tree_start}:
        try:
            ref shard = sp[unsafe_offset=rank]
            # cpu4-forest: the owner uploads the shared column-major block
            # from its address (no per-owner host copy)
            var data = List[Float32]()
            var cm_addr = 0
            if owner_src == 0:
                cm_addr = Int(xp)
            var local_config = config.copy()
            local_config.n_estimators = shard.count
            if config.drawn != 0:  # (lane w1373) the owner's own trees' rows
                local_config.drawn_first = shard.first * min(config.max_samples, rows)
            var forest = IsolationForest(local_config)
            var local = IsolationForestModel(shard.ctx)
            var trace = IdentityTrace.disabled()
            var tree_base = shard.first
            forest.fit(shard.ctx, data, rows, columns, local, trace,
                       knobs, owner_src, global_tree_start + tree_base, cm_addr)
            swap(shard.global_feature_indices, local.global_feature_indices)
            swap(shard.node_feature, local.node_feature)
            swap(shard.node_threshold, local.node_threshold)
            swap(shard.node_left, local.node_left)
            swap(shard.node_right, local.node_right)
            swap(shard.global_tree_offsets, local.global_tree_offsets)
            swap(shard.global_tree_n_nodes, local.global_tree_n_nodes)
            swap(shard.global_tree_max_depth, local.global_tree_max_depth)
            swap(shard.tree_n_nodes_host, local.tree_n_nodes_host)
            swap(shard.tree_max_depth_host, local.tree_max_depth_host)
            swap(shard.node_marked, local.node_marked)
            if local.missing:
                wp[unsafe_offset=rank] = 1
            _ = local^
            shard.ctx.synchronize()
        except:
            fp[unsafe_offset=rank] = 1
    if active == 1:
        task(0)
    else:
        host_parallelize(task, active)
    _ = staged^  # every owner's upload above read it (each synchronized)
    _ = staged_rows^
    for rank in range(active):  # small-loop(active: tree-shard owners): one entry per device owner, per-tree metadata words
        if failures[rank] != 0:
            raise Error("IsolationForest tree shard failed: " + String(rank))
    var node_counts = List[Int32]()
    var max_depths = List[Int32]()
    for rank in range(active):  # small-loop(active: tree-shard owners): one entry per device owner, per-tree metadata words
        for tree in range(shards[rank].count):  # small-loop(shards[rank].count: trees of one owner): two metadata words per tree, no rows
            node_counts.append(shards[rank].tree_n_nodes_host[tree])
            max_depths.append(shards[rank].tree_max_depth_host[tree])
    model.tree_n_nodes_host = node_counts^
    model.tree_max_depth_host = max_depths^
    # A model previously fitted on one device must also release its old full
    # root arrays. Allocate every placeholder before replacing any storage.
    var empty_root = IsolationForestModel(ctx)
    swap(model.global_feature_indices, empty_root.global_feature_indices)
    swap(model.node_feature, empty_root.node_feature)
    swap(model.node_threshold, empty_root.node_threshold)
    swap(model.node_left, empty_root.node_left)
    swap(model.node_right, empty_root.node_right)
    swap(model.global_tree_offsets, empty_root.global_tree_offsets)
    swap(model.global_tree_n_nodes, empty_root.global_tree_n_nodes)
    swap(model.global_tree_max_depth, empty_root.global_tree_max_depth)
    swap(model.node_marked, empty_root.node_marked)
    model.missing = False
    for rank in range(active):  # small-loop(active: tree-shard owners): one word per owner
        if with_missing[rank] != 0:
            model.missing = True
    model.shards = shards^
    _ = empty_root^
    model.fitted = True
