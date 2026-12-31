# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The random survival forest on the device (lane nf-portfolio-rsf, 2026-12-01): operations 2 (fit) and 3 (predict) of
"mojolearn.survx_rsf.v3" (survx/rsf_words.mojo).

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
from core.launch_words import launch_tid as _gid
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.fold_x_device import fold_x_emit, fold_x_fill, fold_x_fill_i32
from core.neural_context import process_ctx
from core.shared_slot import SharedSlot, shared_slot_lock, shared_slot_unlock
from core.transfer import transfer_upload_ptr, transfer_download_f32_into, TRANSFER_TIER_IDENTICAL
from core.hostptr import f32_ptr
from ensemble.device_layout import device_has_nan_f32, upload_forest_x
from ensemble.decisiontree.decisiontree import DecisionTreeParams
from ensemble.randomforest import RF_params, fit_forest, n_sampled_rows_for, bootstrap_mask_scatter_kernel
from ensemble.rsf_objective import RsfObjective
from ensemble.rsf_body import RF32, RI32, rsf_leaf_curves, rsf_leaf_low, rsf_predict_row, rsf_leaf_risk, rsf_side_words
from ensemble.oob_device import OOB_TPB, rf_oob_rows_kernel
from ensemble.decisiontree.batched_levelalgo.random_utils import fnv1a32_hash_seed_tree
from core.philox import launch_uniform_int
from survx.rsf_words import (
    FW_N, FW_D, FW_SLOTS, FW_TREES, FW_MAX_DEPTH, FW_MAX_LEAVES, FW_N_BINS, FW_MIN_LEAF, FW_MIN_SPLIT, FW_BOOTSTRAP,
    FW_SEED, FW_STREAMS, FW_BATCH, FW_NODE_BOUND, FW_TREE_START, FW_LOW, RSF_LOW_WORDS, FF_MAX_FEATURES, FF_MAX_SAMPLES, FF_MIN_IMPURITY, FI_NODES,
    PW_N, PW_D, PW_TREES, PW_SLOTS, PW_NODES, PW_OUTPUTS, RSF_OUT_RISK, RSF_OUT_CHF, RSF_OUT_SURV,
    RW_TREES, RW_SLOTS, RW_NODES, QW_N, QW_D, QW_TREES, QW_SLOTS, QW_NODES, QW_OUTPUTS, QW_HANDLE,
    OW_N, OW_D, OW_TREES, OW_SLOTS, OW_NODES, OW_SEED, OF_MAX_SAMPLES,
    PW_MISSING, QW_MISSING, OW_MISSING, RSF_INFINITY_REFUSAL, RSF_PREDICT_INFINITY,
)
from ensemble.device_missing import ForestMissingScan

comptime RSF_TPB = 64
#: The most Float32 workspace words one predict launch holds (256 MiB).
comptime RSF_WS_WORDS = 64 * 1024 * 1024
comptime RSF_CTX_SLOT = ("MojolearnSurvxRsfContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                         else "MojolearnSurvxRsfContextFastV1")
comptime _RSF_POOL = ("MojolearnSurvxRsfTransferStagesIdenticalV1" if TRANSFER_TIER_IDENTICAL
                      else "MojolearnSurvxRsfTransferStagesFastV1")
#: The forest builder's criterion word for the classification objective (ensemble/decisiontree CRITERION GINI = 0):
#: `RsfObjective` never reads it; it keeps the parameter checks of `DecisionTreeParams` satisfied.
comptime _RSF_BUILDER_CRITERION = 0


@always_inline
def _grid(n: Int) -> Int:
    return ceildiv(max(n, 1), RSF_TPB)


def rsf_curves_kernel(shares: RF32, left: RI32, curves: RF32, slots_in: Int32, nodes_in: Int32):
    """Node t: its curves from its class shares when it is a leaf (F4), zeros when it is internal."""
    var t = _gid()
    if t >= Int(nodes_in):
        return
    var w = 2 * Int(slots_in)
    if Int(left[unsafe_offset=t]) == -1:
        rsf_leaf_curves(shares.unsafe_offset(t * w), curves.unsafe_offset(t * w), Int(slots_in))
    else:
        for k in range(w):  # small-loop(over one node's curve words)
            curves[unsafe_offset=t * w + k] = Float32(0)


def rsf_low_kernel(shares: RF32, left: RI32, curves: RF32, dst: RF32, slots_in: Int32, nodes_in: Int32):
    """Node t: what it keeps under low_memory (`rsf_leaf_low`), its curves made in its own slice of `curves`."""
    var t = _gid()
    if t >= Int(nodes_in):
        return
    var w = 2 * Int(slots_in)
    rsf_leaf_low(shares.unsafe_offset(t * w), curves.unsafe_offset(t * w), dst.unsafe_offset(t * RSF_LOW_WORDS), Int(slots_in),
                 Int(left[unsafe_offset=t]) == -1)


def rsf_predict_kernel[MISSING: Bool](x: RF32, offsets: RI32, colid: RI32, quesval: RF32, left: RI32, curves: RF32, chf: RF32,
                       surv: RF32, risk: RF32, ws: RF32, d_in: Int32, trees_in: Int32, slots_in: Int32,
                       first_in: Int32, count_in: Int32):
    """Row first + t on thread t, its scratch slice t of `ws` (MISSING: `rsf_walk`'s)."""
    var t = _gid()
    if t >= Int(count_in):
        return
    var slots = Int(slots_in)
    rsf_predict_row[MISSING](Int(first_in) + t, x, Int(d_in), offsets, colid, quesval, left, curves, Int(trees_in), slots,
                    chf, surv, risk, ws.unsafe_offset(t * (2 * slots)))


def rsf_leaf_risk_kernel(curves: RF32, left: RI32, risk: RF32, slots_in: Int32, nodes_in: Int32):
    """Node t: one tree's risk at it when it is a leaf (F7), zero when it is internal (task T17)."""
    var t = _gid()
    if t >= Int(nodes_in):
        return
    if Int(left[unsafe_offset=t]) == -1:
        risk[unsafe_offset=t] = rsf_leaf_risk(curves.unsafe_offset(t * (2 * Int(slots_in))), Int(slots_in))
    else:
        risk[unsafe_offset=t] = Float32(0)


def _rsf_ctx() raises -> DeviceContext:
    return process_ctx[RSF_CTX_SLOT]()


def _up_f32(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.float32]:
    if addr < 0:  # a prediction's X in a hand-off slot (lane w833): one copy, device to device, in stream order
        var held = ctx.enqueue_create_buffer[DType.float32](max(count, 1))
        fold_x_fill(ctx, held, addr, count)
        return held^
    return transfer_upload_ptr[DType.float32](ctx, f32_ptr(addr), count, count)


def _up_i32(ctx: DeviceContext, addr: Int, count: Int) raises -> DeviceBuffer[DType.int32]:
    if addr < 0:  # (lane w1179) a fit's class codes in a hand-off slot: one copy of integers, device to device, in stream order
        var held = ctx.enqueue_create_buffer[DType.int32](max(count, 1))
        fold_x_fill_i32(ctx, held, addr, count)
        return held^
    return transfer_upload_ptr[DType.int32](
        ctx, MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=addr), count, count)


def _download(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], n: Int, addr: Int) raises:
    if addr < 0:  # (lane w1132d) an answer that stays on the device: one copy into the hand-off slot the word names, waited
        fold_x_emit(ctx, buf, addr, n)
        return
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


def rsf_fit_device(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """Operation 2 on the device. a: x, codes, offsets_out, colid_out, quesval_out, left_out, curves_out,
    info_out, rows_out. Answers 1 when X held a NaN (a missing value: survx/rsf_body.mojo F8; the forest builder's missing-aware
    form grows the trees and colid_out holds the MISSING model's words), else 0."""
    var n = p[FW_N]
    var d = p[FW_D]
    var slots = p[FW_SLOTS]
    var n_trees = p[FW_TREES]
    var bound = p[FW_NODE_BOUND]
    var ctx = _rsf_ctx()
    var dx = upload_forest_x(ctx, f32_ptr(a[0]), n, d, True)
    var missing = device_has_nan_f32(ctx, dx, n * d)
    if missing:
        # one more scan, of an X that holds a NaN alone: an infinity beside it is refused, in the host column's words
        var scan = ForestMissingScan(ctx)
        scan.enqueue(ctx, dx, n * d)
        ctx.synchronize()
        if scan.any_infinity():
            raise Error(RSF_INFINITY_REFUSAL)
    var dy = _up_i32(ctx, a[1], n)
    var dsw = ctx.enqueue_create_buffer[DType.float32](1)
    var rf_params = rsf_rf_params(p, f)
    var forest = fit_forest[RsfObjective, MISSING_SERVED=True](
        ctx, dx, dy, dsw, n, d, 2 * slots, rf_params, weights_on_device=False, host_x_addr=0, tree_start=p[FW_TREE_START],
        oob_score=False, feature_importances=False, notices_to_stderr=False, missing=missing,
    )
    ctx.synchronize()
    # the forest's structure into the outputs (a driver loop over the model's trees and nodes: copies only)
    var offsets = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[2])
    var colid = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[3])
    var quesval = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[4])
    var left = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[5])
    var node_rows = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=a[8])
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
        offsets[unsafe_offset=t] = Int32(at)
        ref tree = forest.trees[t]
        var k = len(tree.sparsetree)
        for node in range(k):  # driver-loop: over one tree's nodes (structure copies)
            var nd = tree.sparsetree[node]
            colid[unsafe_offset=at + node] = nd.ColumnId()
            quesval[unsafe_offset=at + node] = nd.QueryValue()
            left[unsafe_offset=at + node] = Int32(Int(nd.LeftChildId()))
            node_rows[unsafe_offset=at + node] = nd.InstanceCount()
        if missing:
            rsf_side_words(RI32(unsafe_from_address=a[3]).unsafe_offset(at),
                           RI32(unsafe_from_address=a[5]).unsafe_offset(at), tree.missing_left, d)
        unsafe_memcpy(dest=shares.unsafe_ptr().unsafe_offset(at * w), src=tree.vector_leaf.unsafe_ptr(), count=k * w)
        at += k
    offsets[unsafe_offset=n_trees] = Int32(at)
    # every leaf's curves on the device, one thread per node (F4)
    var dshares = _up_f32(ctx, Int(shares.unsafe_ptr()), total * w)
    var dleft = _up_i32(ctx, a[5], total)
    var dcurves = ctx.enqueue_create_buffer[DType.float32](max(total * w, 1))
    if p[FW_LOW] != 0:
        var dlow = ctx.enqueue_create_buffer[DType.float32](max(total * RSF_LOW_WORDS, 1))
        ctx.enqueue_function[rsf_low_kernel](
            dshares.unsafe_ptr(), dleft.unsafe_ptr(), dcurves.unsafe_ptr(), dlow.unsafe_ptr(), Int32(slots), Int32(total),
            grid_dim=(_grid(total), 1, 1), block_dim=(RSF_TPB, 1, 1))
        ctx.synchronize()
        _download(ctx, dlow, total * RSF_LOW_WORDS, a[6])
        _ = dlow^
    else:
        ctx.enqueue_function[rsf_curves_kernel](
            dshares.unsafe_ptr(), dleft.unsafe_ptr(), dcurves.unsafe_ptr(), Int32(slots), Int32(total),
            grid_dim=(_grid(total), 1, 1), block_dim=(RSF_TPB, 1, 1))
        ctx.synchronize()
        _download(ctx, dcurves, total * w, a[6])
    MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[7])[unsafe_offset=FI_NODES] = Float32(total)
    _ = dx^
    _ = dy^
    _ = dsw^
    _ = dshares^
    _ = dleft^
    _ = dcurves^
    _ = shares^
    _ = forest^
    _ = ctx^
    return 1 if missing else 0


def _rsf_predict_launch(ctx: DeviceContext, dx: RF32, doff: RI32, dcol: RI32, dq: RF32, dl: RI32, dc: RF32, n: Int,
                       d: Int, n_trees: Int, slots: Int, outputs: Int, chf_addr: Int, surv_addr: Int,
                       risk_addr: Int, missing: Bool, scans: List[ForestMissingScan]) raises -> Int:
    """F5 + F6 over a model already on the device (uploaded by this call, or resident): the launches, the one wait,
    and the downloads of the outputs the caller reads (PW_OUTPUTS). `missing`: the model is the MISSING model and the
    walk its missing form (one compare a launch). `scans`: the scan of X its caller queued before these launches
    (`_x_scan`), read after the wait: 1 and no output for a NaN, an infinity refused; none for a call by the missing
    form. The answer 0 otherwise."""
    var T = slots - 1
    var dchf = ctx.enqueue_create_buffer[DType.float32](max(n * T, 1))
    var dsurv = ctx.enqueue_create_buffer[DType.float32](max(n * T, 1))
    var drisk = ctx.enqueue_create_buffer[DType.float32](n)
    var per = 2 * slots
    var span = max(1, min(n, RSF_WS_WORDS // max(per, 1)))
    var ws = ctx.enqueue_create_buffer[DType.float32](span * per)
    var first = 0
    while first < n:  # driver-loop: over the launch ranges of one batch of rows (one launch unless it is huge)
        var count = min(span, n - first)
        if missing:
            ctx.enqueue_function[rsf_predict_kernel[True]](
                dx, doff, dcol, dq, dl, dc, dchf.unsafe_ptr(), dsurv.unsafe_ptr(), drisk.unsafe_ptr(), ws.unsafe_ptr(),
                Int32(d), Int32(n_trees), Int32(slots), Int32(first), Int32(count), grid_dim=(_grid(count), 1, 1),
                block_dim=(RSF_TPB, 1, 1))
        else:
            ctx.enqueue_function[rsf_predict_kernel[False]](
                dx, doff, dcol, dq, dl, dc, dchf.unsafe_ptr(), dsurv.unsafe_ptr(), drisk.unsafe_ptr(), ws.unsafe_ptr(),
                Int32(d), Int32(n_trees), Int32(slots), Int32(first), Int32(count), grid_dim=(_grid(count), 1, 1),
                block_dim=(RSF_TPB, 1, 1))
        first += count
    ctx.synchronize()
    if len(scans) > 0:
        if scans[0].any_infinity():
            raise Error(RSF_PREDICT_INFINITY)
        if scans[0].any_nan():
            return 1
    # only the outputs the caller reads leave the device (PW_OUTPUTS; lane care-review-trees: before, both (n, T)
    # curve arrays were downloaded on every call, `predict`'s risk-only call included)
    if T > 0 and (outputs & RSF_OUT_CHF) != 0:
        _download(ctx, dchf, n * T, chf_addr)
    if T > 0 and (outputs & RSF_OUT_SURV) != 0:
        _download(ctx, dsurv, n * T, surv_addr)
    if (outputs & RSF_OUT_RISK) != 0:
        _download(ctx, drisk, n, risk_addr)
    _ = dchf^
    _ = dsurv^
    _ = drisk^
    _ = ws^
    return 0


def _x_scan(ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], n: Int, missing: Bool) raises -> List[ForestMissingScan]:
    """The one read of a prediction's X (survx/rsf_words.mojo MISSING VALUES): one launch over its n words and the copy of
    its two flags, queued before the walk. None (`missing`) for a call that was already told of its NaN."""
    var scans = List[ForestMissingScan]()
    if not missing:
        scans.append(ForestMissingScan(ctx))
        scans[0].enqueue(ctx, dx, n)
    return scans^


def rsf_predict_device(a: List[Int], p: List[Int]) raises -> Int:
    """Operation 3 on the device. a: x, offsets, colid, quesval, left, curves, chf_out, surv_out, risk_out. The
    model is uploaded by this call (a binding without the resident store, or the door's first call on a model:
    operations 4 and 5 keep it on the device). Answers 1, and writes nothing, for an x with a NaN (PW_MISSING 0)."""
    var n = p[PW_N]
    var d = p[PW_D]
    var n_trees = p[PW_TREES]
    var slots = p[PW_SLOTS]
    var nodes = p[PW_NODES]
    var ctx = _rsf_ctx()
    var dx = _up_f32(ctx, a[0], n * d)
    var doff = _up_i32(ctx, a[1], n_trees + 1)
    var dcol = _up_i32(ctx, a[2], nodes)
    var dq = _up_f32(ctx, a[3], nodes)
    var dl = _up_i32(ctx, a[4], nodes)
    var dc = _up_f32(ctx, a[5], nodes * 2 * slots)
    var scans = _x_scan(ctx, dx, n * d, p[PW_MISSING] != 0)
    var held = _rsf_predict_launch(
        ctx, dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), doff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        dcol.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        dl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), n, d,
        n_trees, slots, p[PW_OUTPUTS], a[6], a[7], a[8], p[PW_MISSING] != 0, scans)
    _ = scans^
    _ = dx^
    _ = doff^
    _ = dcol^
    _ = dq^
    _ = dl^
    _ = dc^
    return held


def rsf_oob_device(a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation 6 on the device (task T17; survx/rsf_words.mojo). a: x, offsets, colid, quesval, left, curves,
    pred_out (float64 n), counts_out (int32 n). The ExtraTrees out-of-bag pass's form (ensemble/
    forest_auxiliary_device.mojo `forest_et_oob_device`): every tree's draw by the fit's own Philox launch
    (`launch_uniform_int` under `fnv1a32_hash_seed_tree(seed, tree)`, the forest builder's `RowSampler` default arm,
    with the fit's row count `n_sampled_rows_for`), marked by the builder's own `bootstrap_mask_scatter_kernel`; every
    leaf's risk (F7, one thread per node); then the random forest's out-of-bag walk (`rf_oob_rows_kernel`, one thread
    per row, one output word per node). X and the forest go up once; the predictions and the counts come down once.
    Nothing of this runs at a fit without oob_score, and nothing is kept from the fit for it."""
    var n = p[OW_N]
    var d = p[OW_D]
    var n_trees = p[OW_TREES]
    var slots = p[OW_SLOTS]
    var nodes = p[OW_NODES]
    var seed = UInt64(p[OW_SEED])
    var sampled = n_sampled_rows_for(True, Float32(f[OF_MAX_SAMPLES]), n)
    var ctx = _rsf_ctx()
    var dx = _up_f32(ctx, a[0], n * d)
    var doff = _up_i32(ctx, a[1], n_trees + 1)
    var dcol = _up_i32(ctx, a[2], nodes)
    var dq = _up_f32(ctx, a[3], nodes)
    var dl = _up_i32(ctx, a[4], nodes)
    var dc = _up_f32(ctx, a[5], nodes * 2 * slots)
    var drisk = ctx.enqueue_create_buffer[DType.float32](max(nodes, 1))
    ctx.enqueue_function[rsf_leaf_risk_kernel](
        dc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), dl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        drisk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(slots), Int32(nodes),
        grid_dim=(_grid(nodes), 1, 1), block_dim=(RSF_TPB, 1, 1))
    var dmask = ctx.enqueue_create_buffer[DType.uint8](max(n_trees * n, 1))
    ctx.enqueue_memset(dmask, UInt8(0))
    var ddraw = ctx.enqueue_create_buffer[DType.int32](max(sampled, 1))
    for t in range(n_trees):  # driver-loop: over trees (one draw launch and one mark launch a tree)
        launch_uniform_int(ctx, ddraw, sampled, Int32(0), Int32(n),
                           UInt64(Int(fnv1a32_hash_seed_tree(seed, Int32(t)))))
        ctx.enqueue_function[bootstrap_mask_scatter_kernel](
            dmask.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int64(t) * Int64(n),
            ddraw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), Int32(sampled), Int32(n),
            grid_dim=ceildiv(max(sampled, 1), 256), block_dim=256)
    var dacc = ctx.enqueue_create_buffer[DType.uint64](max(n, 1))
    var dcnt = ctx.enqueue_create_buffer[DType.int32](max(n, 1))
    var px = dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pm = dmask.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var po = doff.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pc = dcol.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pq = dq.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pl = dl.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pr = drisk.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pa = dacc.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var pn = dcnt.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if p[OW_MISSING] != 0:
        ctx.enqueue_function[rf_oob_rows_kernel[True]](
            px, pm, po, pc, pq, pl, pr, pa, pn, Int32(n), Int32(d), Int32(n_trees), Int32(1), Int32(1),
            grid_dim=ceildiv(n, OOB_TPB), block_dim=OOB_TPB)
    else:
        ctx.enqueue_function[rf_oob_rows_kernel[False]](
            px, pm, po, pc, pq, pl, pr, pa, pn, Int32(n), Int32(d), Int32(n_trees), Int32(1), Int32(1),
            grid_dim=ceildiv(n, OOB_TPB), block_dim=OOB_TPB)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=a[6]), src_buf=dacc)
    ctx.enqueue_copy(dst_ptr=MutPointer[Int32, MutAnyOrigin](unsafe_from_address=a[7]), src_buf=dcnt)
    ctx.synchronize()
    _ = dx^
    _ = doff^
    _ = dcol^
    _ = dq^
    _ = dl^
    _ = dc^
    _ = drisk^
    _ = dmask^
    _ = ddraw^
    _ = dacc^
    _ = dcnt^


# ---------------------------------------------------------------------------------------------------------------------
# THE RESIDENT MODEL (lane care-2-trees, 2026-12-02; care-review-trees open item). Operation 3 uploaded the whole fitted
# model (offsets, colid, quesval, left and the curves, nodes x 2 x slots floats: tens of MB for a large forest) on
# EVERY predict call. Operation 4 uploads it once into this process store and returns a handle; operation 5 predicts
# from the handle (only X goes up). The door keeps the handle in the model's native prepared record (weakly keyed, no
# pickling change) inside a resident capsule whose destructor calls the binding's `x_survx_rsf_release`, so the
# device copy goes when the model dies, is refit, or its fitted arrays are replaced. Same kernels, same words: no bit
# moves. The store is one per tier image (its DeviceContext is the image's `RSF_CTX_SLOT`).
# A handle is (generation mod 2^15) * 2^16 + index + 1: a released handle, another image's handle or a made-up word is
# refused, never read.
comptime _RSF_RESIDENT_NAME = ("MojolearnSurvxRsfResidentIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                               else "MojolearnSurvxRsfResidentFastV1")
comptime _RSF_INDEX_SPAN = 65536
comptime _RSF_GENERATIONS = 32768


struct _RsfResidentStore(Defaultable, Movable):
    var lock: List[Int64]
    var off: List[DeviceBuffer[DType.int32]]
    var col: List[DeviceBuffer[DType.int32]]
    var q: List[DeviceBuffer[DType.float32]]
    var left: List[DeviceBuffer[DType.int32]]
    var curves: List[DeviceBuffer[DType.float32]]
    #: per entry: n_trees, slots, nodes (3 words)
    var shape: List[Int]
    var generation: List[Int]
    var live: List[Bool]
    var free: List[Int]

    def __init__(out self):
        # side-effect free (the process slot's first creation may race)
        self.lock = List[Int64](length=1, fill=0)
        self.off = List[DeviceBuffer[DType.int32]]()
        self.col = List[DeviceBuffer[DType.int32]]()
        self.q = List[DeviceBuffer[DType.float32]]()
        self.left = List[DeviceBuffer[DType.int32]]()
        self.curves = List[DeviceBuffer[DType.float32]]()
        self.shape = List[Int]()
        self.generation = List[Int]()
        self.live = List[Bool]()
        self.free = List[Int]()


comptime _RSF_RESIDENT = SharedSlot[_RsfResidentStore, _RSF_RESIDENT_NAME]


def _rsf_store_lock() raises -> MutPointer[Int64, MutUntrackedOrigin]:
    var store = _RSF_RESIDENT.get_or_create_ptr()
    return rebind[MutPointer[Int64, MutUntrackedOrigin]](store[].lock.unsafe_ptr())


def _rsf_resident_index(handle: Int, n_trees: Int, slots: Int, nodes: Int) raises -> Int:
    """Under the store's lock: the entry of a live `handle` holding a model of exactly this shape."""
    var store = _RSF_RESIDENT.get_or_create_ptr()
    var index = handle % _RSF_INDEX_SPAN - 1
    if handle <= 0 or index < 0 or index >= len(store[].live):
        raise Error("RuntimeError: mojolearn.survx.RandomSurvivalForest: the device model was released")
    if not store[].live[index] or store[].generation[index] != handle // _RSF_INDEX_SPAN:
        raise Error("RuntimeError: mojolearn.survx.RandomSurvivalForest: the device model was released")
    if (store[].shape[3 * index] != n_trees or store[].shape[3 * index + 1] != slots
            or store[].shape[3 * index + 2] != nodes):
        raise Error("RuntimeError: mojolearn.survx.RandomSurvivalForest: the device model's shape does not match")
    return index


def rsf_resident_device(a: List[Int], p: List[Int]) raises -> Int:
    """Operation 4: the fitted model into the resident store; its handle. a: offsets, colid, quesval, left,
    curves."""
    var n_trees = p[RW_TREES]
    var slots = p[RW_SLOTS]
    var nodes = p[RW_NODES]
    var ctx = _rsf_ctx()
    var doff = _up_i32(ctx, a[0], n_trees + 1)
    var dcol = _up_i32(ctx, a[1], nodes)
    var dq = _up_f32(ctx, a[2], nodes)
    var dl = _up_i32(ctx, a[3], nodes)
    var dc = _up_f32(ctx, a[4], nodes * 2 * slots)
    var store = _RSF_RESIDENT.get_or_create_ptr()
    var lock = _rsf_store_lock()
    shared_slot_lock(lock)
    try:
        var index = -1
        if len(store[].free) > 0:
            index = store[].free.pop()
            store[].off[index] = doff^
            store[].col[index] = dcol^
            store[].q[index] = dq^
            store[].left[index] = dl^
            store[].curves[index] = dc^
        else:
            if len(store[].live) >= _RSF_INDEX_SPAN - 1:
                raise Error("RuntimeError: mojolearn.survx.RandomSurvivalForest: too many live device models")
            index = len(store[].live)
            store[].off.append(doff^)
            store[].col.append(dcol^)
            store[].q.append(dq^)
            store[].left.append(dl^)
            store[].curves.append(dc^)
            store[].shape.append(0)
            store[].shape.append(0)
            store[].shape.append(0)
            store[].generation.append(0)
            store[].live.append(False)
        store[].shape[3 * index] = n_trees
        store[].shape[3 * index + 1] = slots
        store[].shape[3 * index + 2] = nodes
        store[].generation[index] = (store[].generation[index] + 1) % _RSF_GENERATIONS
        store[].live[index] = True
        return store[].generation[index] * _RSF_INDEX_SPAN + index + 1
    finally:
        shared_slot_unlock(lock)


def rsf_predict_resident_device(a: List[Int], p: List[Int]) raises -> Int:
    """Operation 5: operation 3 over the resident model `p[QW_HANDLE]`; only X goes up. a: x, chf_out, surv_out,
    risk_out, colid. The door holds the handle's capsule through the call, so the entry cannot be released under it.
    QW_MISSING 1: the MISSING model's column words at `colid` go up beside X (a word a node, such a call alone) and are
    walked in the place of the resident columns."""
    var n = p[QW_N]
    var d = p[QW_D]
    var n_trees = p[QW_TREES]
    var slots = p[QW_SLOTS]
    var ctx = _rsf_ctx()
    var dx = _up_f32(ctx, a[0], n * d)
    var store = _RSF_RESIDENT.get_or_create_ptr()
    var lock = _rsf_store_lock()
    # the device addresses, read under the lock: an entry's buffers never move on the device (a growing list moves
    # only the DeviceBuffer records), and the entry stays live while the door holds its capsule
    var w_off = 0
    var w_col = 0
    var w_q = 0
    var w_left = 0
    var w_curves = 0
    shared_slot_lock(lock)
    try:
        var index = _rsf_resident_index(p[QW_HANDLE], n_trees, slots, p[QW_NODES])
        w_off = Int(store[].off[index].unsafe_ptr())
        w_col = Int(store[].col[index].unsafe_ptr())
        w_q = Int(store[].q[index].unsafe_ptr())
        w_left = Int(store[].left[index].unsafe_ptr())
        w_curves = Int(store[].curves[index].unsafe_ptr())
    finally:
        shared_slot_unlock(lock)
    var doff = RI32(unsafe_from_address=w_off)
    var dcol = RI32(unsafe_from_address=w_col)
    var dq = RF32(unsafe_from_address=w_q)
    var dl = RI32(unsafe_from_address=w_left)
    var dc = RF32(unsafe_from_address=w_curves)
    var missing = p[QW_MISSING] != 0
    var dwords = List[DeviceBuffer[DType.int32]]()
    if missing:
        dwords.append(_up_i32(ctx, a[4], p[QW_NODES]))
        dcol = dwords[0].unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var scans = _x_scan(ctx, dx, n * d, missing)
    var held = _rsf_predict_launch(ctx, dx.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), doff, dcol, dq, dl, dc, n, d,
                                   n_trees, slots, p[QW_OUTPUTS], a[1], a[2], a[3], missing, scans)
    _ = scans^
    _ = dwords^
    _ = dx^
    return held


def rsf_resident_release(handle: Int) raises:
    """The resident capsule's free entry (`x_survx_rsf_release`): the entry's device buffers go after the queue
    drains. A stale or unknown handle is ignored (the capsule frees once; nothing else holds a handle)."""
    var ctx = _rsf_ctx()
    ctx.synchronize()
    var store = _RSF_RESIDENT.get_or_create_ptr()
    var lock = _rsf_store_lock()
    shared_slot_lock(lock)
    try:
        var index = handle % _RSF_INDEX_SPAN - 1
        if handle <= 0 or index < 0 or index >= len(store[].live):
            return
        if not store[].live[index] or store[].generation[index] != handle // _RSF_INDEX_SPAN:
            return
        store[].live[index] = False
        store[].off[index] = ctx.enqueue_create_buffer[DType.int32](1)
        store[].col[index] = ctx.enqueue_create_buffer[DType.int32](1)
        store[].q[index] = ctx.enqueue_create_buffer[DType.float32](1)
        store[].left[index] = ctx.enqueue_create_buffer[DType.int32](1)
        store[].curves[index] = ctx.enqueue_create_buffer[DType.float32](1)
        store[].free.append(index)
    finally:
        shared_slot_unlock(lock)
