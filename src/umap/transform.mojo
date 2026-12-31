# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Dense query-to-training UMAP transform, on the device.

Reference structure: umap-learn umap_.py smooth_knn_dist, transform and
init_graph_transform (https://github.com/lmcinnes/umap/blob/master/umap/umap_.py).
Training coordinates never move. The graph is bipartite, represented by
query*k indices/weights, without a fuzzy union or query-query edges.
With supported local_connectivity=1, transform rho is zero. Sigma search
skips slot zero; memberships include it, including a zero-distance edge.

DEVICE ROUTE (lane cpu4-umap, 2026-10-04). Until this lane the whole
transform after the k-NN ran on the host in Float64 (memberships, the
initialization, every refinement epoch), a host route inside a GPU
transform. Now: the inputs go up once and are checked for finiteness on
the device; the k-NN runs over the uploaded training block
(`knn_search_resident`); its n x k result goes up once; ONE launch (one
thread per query row) computes the memberships, the starting coordinates,
the per-edge schedule ratios and the row keys; then one launch per epoch
(one thread per row, in place: rows are independent) refines; the result
comes back once. Refusals are flags on the device, read back as a handful
of words at three points, and raised with the old messages.

Numerical contract: the per-row statements are `umap/transform_rows.mojo`,
shared with the host column (`umap/host/umap_oracle.mojo::host_umap_transform`),
so every column computes the same words: binary64 steps in the portable soft
arithmetic (`core/soft_f64.mojo`; the Apple GPU has no float64), float32
steps through the pinned seams under the flush model. Refinement uses this
repository's SplitMix64 counter and floor-difference schedule, not umap-learn's
RNG and epochs-per-sample. Query batching does NOT change results: the sigma
floor's mean, the edge-weight scale and the negative-sample counter are all
per row, and the refinement epoch count does not read the request size, so a
batch of N is the concatenation of N batches of one, bitwise
(`umap/checks/batch_determinism_check.mojo`, `batch_epoch_cliff_check.mojo`).

Residual (neighbors family): the k-NN writes its result to host pointers, so
the n x k distances and indices make one host round trip. The queries go up
once (lane vdf-scope-cluster7: the k-NN reads the uploaded block on the
device, `knn_search_slot_queries`).
"""
# DEVIATION 2486: bulk host staging; stream/lifetime boundaries unchanged.
from core.fold_x_device import fold_x_emit
from core.hostptr import copy_f32
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu import block_dim, block_idx, thread_idx
from std.math import isfinite
from std.memory import bitcast
from neighbors.seam_knn import seam_knn_search_slot_queries, seam_knn_search_slot_queries_metric  # the nbr stack's entry
from umap.disconnection import UMAP_NAN, umap_cut_weights, umap_fitted_rows, umap_row_alone
from umap.output_metric_device import om_refine_device
from umap.output_metric_words import OM_EUCLIDEAN
from umap.pair_metrics import um_served
from umap.pair_metrics_device import umap_pair_knn_device
from umap.params import UMAPParams
from umap.transform_rows import (
    TR_EMBED_NONFINITE,
    TR_F32P,
    TR_FLAGS,
    TR_OK,
    TR_OUT_NONFINITE,
    TR_QUERY_NONFINITE,
    TR_TRAIN_NONFINITE,
    TR_U32P,
    TR_U64P,
    tr_alpha,
    tr_finite,
    tr_neg2ab,
    tr_raise,
    tr_rep2b,
    tr_row_initialize,
    tr_row_memberships,
    tr_row_refine_epoch,
    tr_row_refine_prep,
    tr_target,
)


comptime TR_TPB = 128
comptime _TR_I32P = MutPointer[Int32, MutAnyOrigin]


from core.launch_words import launch_tid as _tr_gid


@always_inline
def _tr_blocks(n: Int) -> Int:
    return max(1, (n + TR_TPB - 1) // TR_TPB)


def umap_transform_nonfinite_kernel(v: TR_F32P, flags: _TR_I32P, slot: Int32, n_in: Int32):
    """`flags[slot] = 1` on a NaN or infinity (every writer stores the same 1)."""
    var i = _tr_gid()
    if i >= Int(n_in):
        return
    if not tr_finite(v[unsafe_offset=i]):
        flags[unsafe_offset=Int(slot)] = Int32(1)


def umap_transform_prepare_kernel[CUT: Bool](
    dist: TR_F32P, idx: TR_U32P, weights: TR_F32P, emb: TR_F32P, coords: TR_F32P,
    scaled: TR_U64P, keys: TR_U64P, flags: _TR_I32P,
    rows_in: Int32, k_in: Int32, n_train_in: Int32, comps_in: Int32, target: UInt64, cut: Float32,
):
    """One thread per query row: memberships (`CUT`: 0 at `cut` or farther,
    umap/disconnection.mojo), starting coordinates, schedule
    ratios and row key (`transform_rows.mojo`); a refusal sets its flag."""
    var row = _tr_gid()
    if row >= Int(rows_in):
        return
    var k = Int(k_in)
    var status = tr_row_memberships(dist, weights, row, k, target)
    comptime if CUT:
        umap_cut_weights(dist, weights, row, k, cut)
    if status == TR_OK:
        status = tr_row_initialize(idx, weights, emb, coords, row, k, Int(n_train_in), Int(comps_in))
    if status == TR_OK:
        status = tr_row_refine_prep(idx, weights, scaled, keys, row, k)
    if status != TR_OK:
        flags[unsafe_offset=status] = Int32(1)


def umap_transform_alone_kernel(
    dist: TR_F32P, idx: TR_U32P, fitted: _TR_I32P, coords: TR_F32P, rows_in: Int32, k_in: Int32, comps_in: Int32,
    cut: Float32,
):
    """One thread per query row of a cut fit: NaN where `umap_row_alone` says so."""
    var row = _tr_gid()
    if row >= Int(rows_in):
        return
    if umap_row_alone(dist, idx, fitted, row, Int(k_in), cut):
        for c in range(Int(comps_in)):
            coords[unsafe_offset=row * Int(comps_in) + c] = UMAP_NAN


def umap_transform_epoch_kernel(
    coords: TR_F32P, emb: TR_F32P, idx: TR_U32P, scaled: TR_U64P, keys: TR_U64P,
    flags: _TR_I32P, rows_in: Int32, k_in: Int32, comps_in: Int32, n_train_in: Int32,
    epoch_in: Int32, alpha: Float32, a: Float32, b_word: UInt64,
    neg2ab: Float32, rep2b: Float32, seed: UInt64, negative_rate_in: Int32,
):
    """One refinement epoch, one thread per query row, in place."""
    var row = _tr_gid()
    if row >= Int(rows_in):
        return
    var epoch = Int(epoch_in)
    var status = tr_row_refine_epoch(
        coords, emb, idx, scaled, keys[unsafe_offset=row], row, Int(k_in), Int(comps_in),
        Int(n_train_in), epoch, epoch, alpha, a, b_word, neg2ab, rep2b, seed,
        Int(negative_rate_in),
    )
    if status != TR_OK:
        flags[unsafe_offset=status] = Int32(1)


def _tr_check(ctx: DeviceContext, flags: DeviceBuffer[DType.int32]) raises:
    """The refusal flags back (TR_FLAGS words); the lowest set one raises."""
    var words = List[Int32](length=TR_FLAGS, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=flags)
    ctx.synchronize()
    comptime for s in range(TR_FLAGS):
        if words[s] != Int32(0):
            tr_raise(s)


def _tr_flag_nonfinite(
    ctx: DeviceContext, mut buf: DeviceBuffer[DType.float32], n: Int,
    mut flags: DeviceBuffer[DType.int32], slot: Int,
) raises:
    if n > 0:
        ctx.enqueue_function[umap_transform_nonfinite_kernel](
            buf.unsafe_ptr(), flags.unsafe_ptr(), Int32(slot), Int32(n),
            grid_dim=_tr_blocks(n), block_dim=TR_TPB,
        )


def transform(
    ctx: DeviceContext, training_data: List[Float32], training_embedding: List[Float32],
    queries: List[Float32], n_train: Int, n_queries: Int, n_features: Int,
    params: UMAPParams, slot_word: Int = 0,
) raises -> List[Float32]:
    """The host-input transform: the training block and the queries go up
    once (bulk copies through pinned staging), then `transform_device` on
    those buffers (lane vdf-scope-cluster7: the k-NN reads the uploaded
    queries on the device, where they used to go up a second time).
    `slot_word`: as there."""
    params.validate(n_train)
    if n_queries < 1 or n_features < 1 or (params.n_components < 1 or params.n_components > 32):
        raise Error("UMAP transform supports nonempty dense queries and 1 to 32 output dimensions")
    if len(training_data) != n_train * n_features or len(queries) != n_queries * n_features or len(training_embedding) != n_train * params.n_components:
        raise Error("UMAP transform input shape mismatch")
    var n_x = len(training_data)
    var n_q = len(queries)
    var hx = ctx.enqueue_create_host_buffer[DType.float32](n_x)
    var hq = ctx.enqueue_create_host_buffer[DType.float32](n_q)
    ctx.synchronize()
    copy_f32(training_data.unsafe_ptr(), hx.unsafe_ptr(), n_x)
    copy_f32(queries.unsafe_ptr(), hq.unsafe_ptr(), n_q)
    var dx = ctx.enqueue_create_buffer[DType.float32](n_x)
    var dq = ctx.enqueue_create_buffer[DType.float32](n_q)
    ctx.enqueue_copy(dst_buf=dx, src_ptr=hx.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=dq, src_ptr=hq.unsafe_ptr())
    var result = transform_device(ctx, dx, dq, training_embedding, n_train, n_queries, n_features, params, slot_word)
    _ = hx^
    _ = hq^
    _ = dx^
    _ = dq^
    return result^


def transform_device(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dq: DeviceBuffer[DType.float32],
    training_given: List[Float32], n_train: Int, n_queries: Int, n_features: Int,
    params: UMAPParams, slot_word: Int = 0,
) raises -> List[Float32]:
    """`_transform_device` over the fitted coordinates; a cut fit's (umap/disconnection.mojo) with its NaN rows set
    apart first, and flagged."""
    if not params.cuts():
        var none = List[Int32]()
        return _transform_device(ctx, dx, dq, training_given, n_train, n_queries, n_features, params, slot_word, none)
    var fitted = training_given.copy()
    var flags = umap_fitted_rows(fitted, max(params.n_components, 1))
    return _transform_device(ctx, dx, dq, fitted, n_train, n_queries, n_features, params, slot_word, flags)


def _transform_device(
    ctx: DeviceContext, mut dx: DeviceBuffer[DType.float32], mut dq: DeviceBuffer[DType.float32],
    training_embedding: List[Float32], n_train: Int, n_queries: Int, n_features: Int,
    params: UMAPParams, slot_word: Int, fitted_flags: List[Int32],
) raises -> List[Float32]:
    """The transform over a training block and queries ALREADY ON THE DEVICE
    (each at least its rows x `n_features` float32 on `ctx`: the host form's
    uploads, or the metrics store's fitted-rows and fold slots, lane
    vdf-scope-cluster7). The refusals in the host form's order, the same
    kernels on the same words; neither block comes home. `slot_word` below 0
    (THE FOLD X WORD of a caller's slot of n_queries x n_components words,
    core/fold_x_device.mojo; audit w1042a): the coordinates go there on the
    device and the answer is an empty list."""
    params.validate(n_train)
    if n_queries < 1 or n_features < 1 or (params.n_components < 1 or params.n_components > 32):
        raise Error("UMAP transform supports nonempty dense queries and 1 to 32 output dimensions")
    if len(training_embedding) != n_train * params.n_components:
        raise Error("UMAP transform input shape mismatch")
    var k = params.n_neighbors
    var comps = params.n_components
    if n_queries < 1 or n_train < 2 or k < 2 or k > n_train:
        raise Error("UMAP transform initialization dimensions are unsupported")
    if n_train >= 2147483647 or n_queries * k >= 2147483647 or n_queries * comps >= 2147483647:
        raise Error("UMAP transform: sizes are past the Int32 launch arguments")

    # The fitted embedding up once; finiteness of all three checked on the
    # device.
    var n_x = n_train * n_features
    var n_q = n_queries * n_features
    var n_e = len(training_embedding)
    var he = ctx.enqueue_create_host_buffer[DType.float32](n_e)
    var hd = ctx.enqueue_create_host_buffer[DType.float32](n_queries * k)
    var hi = ctx.enqueue_create_host_buffer[DType.uint32](n_queries * k)
    ctx.synchronize()
    copy_f32(training_embedding.unsafe_ptr(), he.unsafe_ptr(), n_e)
    var flags = ctx.enqueue_create_buffer[DType.int32](TR_FLAGS)
    ctx.enqueue_memset(flags, Int32(0))
    var de = ctx.enqueue_create_buffer[DType.float32](n_e)
    ctx.enqueue_copy(dst_buf=de, src_ptr=he.unsafe_ptr())
    _tr_flag_nonfinite(ctx, dx, n_x, flags, TR_TRAIN_NONFINITE)
    _tr_flag_nonfinite(ctx, dq, n_q, flags, TR_QUERY_NONFINITE)
    _tr_flag_nonfinite(ctx, de, n_e, flags, TR_EMBED_NONFINITE)
    _tr_check(ctx, flags)
    _ = he^

    # The k-NN over the device training block and the device queries (host
    # result pointers: the neighbors family's interface).
    if params.metric == -1:
        _ = seam_knn_search_slot_queries(ctx, dx, n_train, dq, n_queries, n_features, k, hd.unsafe_ptr(),
                                         hi.unsafe_ptr())
    elif um_served(params.metric):  # (umap/pair_metrics.mojo, as the fit's)
        umap_pair_knn_device(ctx, dx, n_train, dq, n_queries, n_features, k, params.metric, params.metric_values,
                             Int(hd.unsafe_ptr()), Int(hi.unsafe_ptr()))
    else:
        _ = seam_knn_search_slot_queries_metric(ctx, dx, n_train, dq, n_queries, n_features, k, hd.unsafe_ptr(),
                                                hi.unsafe_ptr(), params.metric, params.metric_arg)
    ctx.synchronize()
    var edges = n_queries * k
    var dd = ctx.enqueue_create_buffer[DType.float32](edges)
    var di = ctx.enqueue_create_buffer[DType.uint32](edges)
    ctx.enqueue_copy(dst_buf=dd, src_ptr=hd.unsafe_ptr())
    ctx.enqueue_copy(dst_buf=di, src_ptr=hi.unsafe_ptr())
    _ = dx.unsafe_ptr()
    _ = dq.unsafe_ptr()

    # Memberships, starting coordinates, schedule ratios, row keys.
    var dw = ctx.enqueue_create_buffer[DType.float32](edges)
    var dc = ctx.enqueue_create_buffer[DType.float32](n_queries * comps)
    var ds = ctx.enqueue_create_buffer[DType.uint64](edges)
    var dk = ctx.enqueue_create_buffer[DType.uint64](n_queries)
    var rg = _tr_blocks(n_queries)
    if params.cuts():
        ctx.enqueue_function[umap_transform_prepare_kernel[True]](
            dd.unsafe_ptr(), di.unsafe_ptr(), dw.unsafe_ptr(), de.unsafe_ptr(), dc.unsafe_ptr(),
            ds.unsafe_ptr(), dk.unsafe_ptr(), flags.unsafe_ptr(),
            Int32(n_queries), Int32(k), Int32(n_train), Int32(comps), tr_target(k), params.disconnection,
            grid_dim=rg, block_dim=TR_TPB,
        )
    else:
        ctx.enqueue_function[umap_transform_prepare_kernel[False]](
            dd.unsafe_ptr(), di.unsafe_ptr(), dw.unsafe_ptr(), de.unsafe_ptr(), dc.unsafe_ptr(),
            ds.unsafe_ptr(), dk.unsafe_ptr(), flags.unsafe_ptr(),
            Int32(n_queries), Int32(k), Int32(n_train), Int32(comps), tr_target(k), params.disconnection,
            grid_dim=rg, block_dim=TR_TPB,
        )
    _tr_check(ctx, flags)
    _ = hd^
    _ = hi^

    var epochs = max(1, params.n_epochs // 3)
    if params.n_epochs == 0:
        # BATCH INVARIANCE. This read `100 if n_queries <= 10000 else 30`, so
        # one extra row in a request of ten thousand cut every other row's
        # refinement from 100 epochs to 30 and moved a row by 1.36 on a map
        # whose clusters sit about 11 apart, while the same one-row growth at
        # 9,999 moved no bit at all. The count no longer reads the request
        # size. The cost of that was measured, not asserted.
        epochs = 100
    var ab = params.curve()
    var a = ab[0]
    var b = ab[1]
    var lr = params.learning_rate
    var gamma = params.repulsion_strength
    var rate = params.negative_sample_rate
    if not isfinite(a) or not isfinite(b) or a <= Float32(0) or b <= Float32(0):
        raise Error("UMAP transform refinement requires positive finite parameters")
    if not isfinite(lr) or lr <= Float32(0) or (
        not isfinite(gamma) or gamma < Float32(0)
    ) or rate < 0 or rate > 2147483647:
        raise Error("UMAP transform optimizer controls are invalid")
    var b_word = bitcast[DType.uint64](Float64(b))
    var neg2ab = tr_neg2ab(a, b)
    var rep2b = tr_rep2b(gamma, b)
    var euclidean_epochs = epochs
    if params.output.code != OM_EUCLIDEAN:
        # a non-euclidean output metric's refinement (umap/output_metric_device.mojo) in the place of these epochs: one
        # compare a transform for every other
        if rate > 2147483646:
            raise Error("UMAP transform optimizer controls are invalid")
        om_refine_device(ctx, dc, de, di, ds, dk, flags, n_queries, k, comps, n_train, epochs, lr, rate, gamma, a, b,
                         params.random_seed, params.output)
        euclidean_epochs = 0
    for epoch in range(euclidean_epochs):
        ctx.enqueue_function[umap_transform_epoch_kernel](
            dc.unsafe_ptr(), de.unsafe_ptr(), di.unsafe_ptr(), ds.unsafe_ptr(), dk.unsafe_ptr(),
            flags.unsafe_ptr(), Int32(n_queries), Int32(k), Int32(comps), Int32(n_train),
            Int32(epoch), tr_alpha(epoch, epochs, lr), a, b_word, neg2ab, rep2b,
            params.random_seed, Int32(rate),
            grid_dim=rg, block_dim=TR_TPB,
        )
    _tr_flag_nonfinite(ctx, dc, n_queries * comps, flags, TR_OUT_NONFINITE)
    _tr_check(ctx, flags)
    if params.cuts():
        var df = ctx.enqueue_create_buffer[DType.int32](n_train)
        ctx.enqueue_copy(dst_buf=df, src_ptr=fitted_flags.unsafe_ptr())
        ctx.enqueue_function[umap_transform_alone_kernel](
            dd.unsafe_ptr(), di.unsafe_ptr(), df.unsafe_ptr(), dc.unsafe_ptr(), Int32(n_queries), Int32(k),
            Int32(comps), params.disconnection, grid_dim=rg, block_dim=TR_TPB,
        )
        ctx.synchronize()
        _ = df^
        _ = len(fitted_flags)

    # The result back once, or into the caller's slot (which waits too).
    var result = List[Float32](unsafe_uninit_length=0 if slot_word < 0 else n_queries * comps)
    if slot_word < 0:
        fold_x_emit(ctx, dc, slot_word, n_queries * comps)
    else:
        ctx.enqueue_copy(dst_ptr=result.unsafe_ptr(), src_buf=dc)
        ctx.synchronize()
    _ = flags^
    _ = dd^
    _ = de^
    _ = di^
    _ = dw^
    _ = dc^
    _ = ds^
    _ = dk^
    return result^
