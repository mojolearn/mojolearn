# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest on the device (lane nf-portfolio-rsf, 2026-12-01): operations 2 (fit) and 3 (predict) of
"mojolearn.survx_rsf.v1" (survx/rsf_words.mojo).

FIT. The trees are grown by the random forest's device builder, unchanged: ensemble/randomforest.mojo
`fit_forest[RsfObjective]` (survx/rsf_objective.mojo, the one interface file: the classification histogram of the
time-slot codes with the log-rank statistic as the gain), with the forest's own quantile bins, level-wise node
batches, counter-based bootstrap streams (core/philox.mojo, seeded per tree) and pinned split order. The fitted trees
come back as the forest's node lists; their structure (column, threshold, left child) is copied into the outputs (a
driver loop over the model's nodes), and every leaf's curves are made ON THE DEVICE from its class shares by one
thread per node (`rsf_leaf_curves`, survx/rsf_body.mojo F4).

PREDICT. One thread per row: the row walks every tree (F5) and the leaves' curves are averaged in tree order (F6),
`rsf_predict_row`, each thread with its own 2 * slots words of one workspace; a large batch runs as consecutive
launches over row ranges (the range decides which thread runs a row, never what it computes).
"""
from std.math import ceildiv
from std.memory import unsafe_memcpy
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, TRANSFER_TIER_IDENTICAL
from core.hostptr import f32_ptr
from ensemble.device_layout import device_has_nan_f32, upload_forest_x
from ensemble.decisiontree.decisiontree import DecisionTreeParams
from ensemble.randomforest import RF_params, fit_forest
from survx.rsf_objective import RsfObjective
from survx.rsf_body import RF32, RI32, rsf_leaf_curves, rsf_predict_row
from survx.rsf_words import (
    FW_N, FW_D, FW_SLOTS, FW_TREES, FW_MAX_DEPTH, FW_MAX_LEAVES, FW_N_BINS, FW_MIN_LEAF, FW_MIN_SPLIT, FW_BOOTSTRAP,
    FW_SEED, FW_STREAMS, FW_BATCH, FW_NODE_BOUND, FF_MAX_FEATURES, FF_MAX_SAMPLES, FF_MIN_IMPURITY, FI_NODES,
    PW_N, PW_D, PW_TREES, PW_SLOTS, PW_NODES, PW_OUTPUTS, RSF_OUT_RISK, RSF_OUT_CHF, RSF_OUT_SURV,
)

comptime RSF_TPB = 64
#: The most Float32 workspace words one predict launch holds (256 MiB).
comptime RSF_WS_WORDS = 64 * 1024 * 1024
comptime RSF_CTX_SLOT = ("MojolearnSurvxRsfContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                         else "MojolearnSurvxRsfContextFastV1")
comptime _RSF_POOL = ("MojolearnSurvxRsfTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnSurvxRsfTransferStagesFastV1")
#: The forest builder's criterion word for the classification objective (ensemble/decisiontree CRITERION GINI = 0):
#: `RsfObjective` never reads it; it keeps the parameter checks of `DecisionTreeParams` satisfied.
comptime _RSF_BUILDER_CRITERION = Int32(0)


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), RSF_TPB)


def rsf_curves_kernel(shares: RF32, left: RI32, curves: RF32, slots_in: Int32, nodes_in: Int32):
    """Node t: its curves from its class shares when it is a leaf (F4), zeros when it is internal."""
    var t = _gid()
    if t >= Int(nodes_in):
        return
    var w = 2 * Int(slots_in)
    if Int(left[t]) == -1:
        rsf_leaf_curves(shares + t * w, curves + t * w, Int(slots_in))
    else:
        for k in range(w):  # small-loop(over one node's curve words)
            curves[t * w + k] = Float32(0)


def rsf_predict_kernel(x: RF32, offsets: RI32, colid: RI32, quesval: RF32, left: RI32, curves: RF32, chf: RF32,
                       surv: RF32, risk: RF32, ws: RF32, d_in: Int32, trees_in: Int32, slots_in: Int32,
                       first_in: Int32, count_in: Int32):
    """Row first + t on thread t, its scratch slice t of `ws`."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var slots = Int(slots_in)
    rsf_predict_row(Int(first_in) + t, x, Int(d_in), offsets, colid, quesval, left, curves, Int(trees_in), slots,
                    chf, surv, risk, ws + t * (2 * slots))


def _rsf_ctx() raises -> DeviceContext:
    return process_ctx[RSF_CTX_SLOT]()


def _up_f32(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), count, count)


def _up_i32(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.int32]:
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), count, count)


def _download(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int) raises:
    transfer_download_f32_into[_RSF_POOL](ctx, buf, n, f32_ptr(addr))


def rsf_rf_params(p: List[Int], f: List[Float64]) -> RF_params:
    """The forest's parameters from the plan words (the same values the host column gives its builder,
    survx/rsf_host.mojo `rsf_host_params`)."""
    return RF_params(
        n_trees=Int32(p[FW_TREES]),
        bootstrap=p[FW_BOOTSTRAP] != 0,
        max_samples=Float32(f[FF_MAX_SAMPLES]),
        seed=UInt64(p[FW_SEED]),
        n_streams=Int32(p[FW_STREAMS]),
        tree_params=DecisionTreeParams(
            max_depth=Int32(p[FW_MAX_DEPTH]),
            max_leaves=Int32(p[FW_MAX_LEAVES]) if p[FW_MAX_LEAVES] > 0 else Int32(-1),
            max_features=Float32(f[FF_MAX_FEATURES]),
            max_n_bins=Int32(p[FW_N_BINS]),
            min_samples_leaf=Int32(p[FW_MIN_LEAF]),
            min_samples_split=Int32(p[FW_MIN_SPLIT]),
            split_criterion=_RSF_BUILDER_CRITERION,
            min_impurity_decrease=Float32(f[FF_MIN_IMPURITY]),
            max_batch_size=Int32(p[FW_BATCH]),
        ),
    )


def rsf_fit_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 2 on the device. a: x, codes, offsets_out, colid_out, quesval_out, left_out, curves_out,
    info_out."""
    var n = p[FW_N]
    var d = p[FW_D]
    var slots = p[FW_SLOTS]
    var n_trees = p[FW_TREES]
    var bound = p[FW_NODE_BOUND]
    var ctx = _rsf_ctx()
    var dx = upload_forest_x(ctx, f32_ptr(a[0]), n, d, True)
    if device_has_nan_f32(ctx, dx, n * d):
        raise Error("ValueError: mojolearn.survx.RandomSurvivalForest.fit: X contains NaN")
    var dy = _up_i32(ctx, a[1], n)
    var dsw = ctx.enqueue_create_buffer[DType.float32](1)
    var rf_params = rsf_rf_params(p, f)
    var forest = fit_forest[RsfObjective](
        ctx, dx, dy, dsw, n, d, 2 * slots, rf_params, weights_on_device=False, host_x_addr=0, tree_start=0,
        oob_score=False, feature_importances=False, notices_to_stderr=False,
    )
    ctx.synchronize()
    # the forest's structure into the outputs (a driver loop over the model's trees and nodes: copies only)
    var offsets = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[2])
    var colid = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[3])
    var quesval = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[4])
    var left = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[5])
    var w = 2 * slots
    var total = 0
    for t in range(n_trees):  # driver-loop: over the fitted trees
        total += len(forest.trees[t].sparsetree)
    if total > n_trees * bound:
        raise Error("RuntimeError: mojolearn.survx.RandomSurvivalForest.fit: the forest holds " + String(total)
                    + " nodes, above the bound " + String(n_trees * bound))
    var shares = List[Float32](length=max(total * w, 1), fill=Float32(0))
    var at = 0
    for t in range(n_trees):  # driver-loop: over the fitted trees
        offsets[t] = Int32(at)
        ref tree = forest.trees[t]
        var k = len(tree.sparsetree)
        for node in range(k):  # driver-loop: over one tree's nodes (structure copies)
            var nd = tree.sparsetree[node]
            colid[at + node] = nd.ColumnId()
            quesval[at + node] = nd.QueryValue()
            left[at + node] = Int32(Int(nd.LeftChildId()))
        unsafe_memcpy(dest=shares.unsafe_ptr() + at * w, src=tree.vector_leaf.unsafe_ptr(), count=k * w)
        at += k
    offsets[n_trees] = Int32(at)
    # every leaf's curves on the device, one thread per node (F4)
    var dshares = _up_f32(ctx, Int(shares.unsafe_ptr()), total * w)
    var dleft = _up_i32(ctx, a[5], total)
    var dcurves = ctx.enqueue_create_buffer[DType.float32](max(total * w, 1))
    ctx.enqueue_function[rsf_curves_kernel](
        dshares.unsafe_ptr(), dleft.unsafe_ptr(), dcurves.unsafe_ptr(), Int32(slots), Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(RSF_TPB, 1, 1))
    ctx.synchronize()
    _download(ctx, dcurves, total * w, a[6])
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[7])[FI_NODES] = Float32(total)
    _ = dx^
    _ = dy^
    _ = dsw^
    _ = dshares^
    _ = dleft^
    _ = shares^
    _ = forest^
    _ = ctx^


def rsf_predict_device(a: List[Int], p: List[Int]) raises:
    """Operation 3 on the device. a: x, offsets, colid, quesval, left, curves, chf_out, surv_out, risk_out."""
    var n = p[PW_N]
    var d = p[PW_D]
    var n_trees = p[PW_TREES]
    var slots = p[PW_SLOTS]
    var nodes = p[PW_NODES]
    var T = slots - 1
    var ctx = _rsf_ctx()
    var dx = _up_f32(ctx, a[0], n * d)
    var doff = _up_i32(ctx, a[1], n_trees + 1)
    var dcol = _up_i32(ctx, a[2], nodes)
    var dq = _up_f32(ctx, a[3], nodes)
    var dl = _up_i32(ctx, a[4], nodes)
    var dc = _up_f32(ctx, a[5], nodes * 2 * slots)
    var dchf = ctx.enqueue_create_buffer[DType.float32](max(n * T, 1))
    var dsurv = ctx.enqueue_create_buffer[DType.float32](max(n * T, 1))
    var drisk = ctx.enqueue_create_buffer[DType.float32](n)
    var per = 2 * slots
    var span = max(1, min(n, RSF_WS_WORDS // max(per, 1)))
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < n:  # driver-loop: over the launch ranges of one batch of rows (one launch unless it is huge)
        var count = min(span, n - first)
        ctx.enqueue_function[rsf_predict_kernel](
            dx.unsafe_ptr(), doff.unsafe_ptr(), dcol.unsafe_ptr(), dq.unsafe_ptr(), dl.unsafe_ptr(), dc.unsafe_ptr(),
            dchf.unsafe_ptr(), dsurv.unsafe_ptr(), drisk.unsafe_ptr(), ws.unsafe_ptr(), Int32(d), Int32(n_trees),
            Int32(slots), Int32(first), Int32(count), grid_dim=(_grid(count), 1, 1), block_dim=(RSF_TPB, 1, 1))
        first += count
    ctx.synchronize()
    # only the outputs the caller reads leave the device (PW_OUTPUTS; lane care-review-trees: before, both (n, T)
    # curve arrays were downloaded on every call, `predict`'s risk-only call included)
    var outputs = p[PW_OUTPUTS]
    if T > 0 and (outputs & RSF_OUT_CHF) != 0:
        _download(ctx, dchf, n * T, a[6])
    if T > 0 and (outputs & RSF_OUT_SURV) != 0:
        _download(ctx, dsurv, n * T, a[7])
    if (outputs & RSF_OUT_RISK) != 0:
        _download(ctx, drisk, n, a[8])
    _ = dx^
    _ = doff^
    _ = dcol^
    _ = dq^
    _ = dl^
    _ = dc^
    _ = dchf^
    _ = dsurv^
    _ = ws^
