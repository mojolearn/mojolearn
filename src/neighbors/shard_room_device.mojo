# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE k-NN SEARCH WITH ITS FITTED ROWS SPLIT OVER SEVERAL DEVICES, ON THE DEVICES (lane w1139): the bodies of the
operations NB_OP_ROOM_* and NB_OP_SEARCH_ROOM of neighbors/neighbors_entry_table.mojo. The driver
(parallel/parallel_devices_kept.mojo THE REFERENCE BLOCKS) names the devices and the order of the calls; every candidate
moves here.

A PART is one block of the fitted rows, a resident index of its own on its device (neighbors/resident_index.mojo). It is
searched as any index is, its answer goes device to device into its place in the ROOM on the first device, and the one
merge (neighbors/parts_merge_device.mojo, the IVF index's too) orders the parts' candidates.

THE ONE ORDER: ascending by (the distance the search selects by, the fitted row), as on one device: the metric's
distance, rooted where the metric has a root; the inner product negated, so the largest product is the nearest. The
merged rows then take the search's own last pass (neighbors/estimator.mojo `_knn_order_rows_device`), which puts a -0.0
beside a +0.0 by row, so the answer is the one-device answer word for word.

WHERE THE ANSWER GOES. kneighbors: one download, the products turned back. predict and predict_proba: the merged
neighbours stay in the room and the estimator's own vote reads them there; its answer is the one download."""
from std.memory import bitcast

from core.core_devctx_slot import CORE_DEVCTX_SLOT
from core.device_work_lock import DeviceWorkHold, device_work_entry_root0
from core.fold_x_device import fold_x_view
from core.hostptr import f32_ptr, i32_ptr, u32_ptr
from core.neural_context import process_ctx
from model_selection.msel_device_run import msel_rebase_offsets_i32_device_run
from neighbors.estimator import (
    _knn_negate_device, _knn_order_rows_device, knn_classifier_from_neighbors, knn_regressor_from_neighbors,
)
from neighbors.impl.detail.knn_brute_force import KNN_METHOD_AUTO
from neighbors.knn_metric_codes import KNN_DIST_INNER_PRODUCT
from neighbors.neighbors_entry_table import (
    NB_OP_ROOM_CLASSIFY, NB_OP_ROOM_CLOSE, NB_OP_ROOM_MERGE, NB_OP_ROOM_OPEN, NB_OP_ROOM_REGRESS, NB_OP_ROOM_SLOTS,
    NB_OP_ROW_STARTS_JOIN, NB_OP_SEARCH_ROOM, NB_ROOM_CLASSIFY_FIXED, nb_class_counts, nb_status_word,
)
from neighbors.parts_merge_device import (
    PartPlace, parts_merged, parts_put, parts_room_close, parts_room_lease, parts_room_open,
)
from neighbors.resident_index import knn_index_search
from x_prep.store_slot import x_prep_ctx

comptime _IntP = MutPointer[Int, MutUntrackedOrigin]


def _slots_run(dist_word: Int, ids_word: Int, rows: Int, width: Int, into: PartPlace) raises -> Int:
    """NB_OP_ROOM_SLOTS: a part's answer that lies in two hand-off slots (a fingerprint search's, which runs on the
    session's context) into its place in the room."""
    if dist_word >= 0 or ids_word >= 0 or rows < 1 or width < 1:
        raise Error("a search over several parts: the fingerprint search's answer is not in two slots")
    # the slots lie on the session's context, fixed at device 0: its record too, a nested pair (ops_entry_device.mojo
    # `nb_search_device_run`); given back after the copies' waits
    var hold = DeviceWorkHold(device_work_entry_root0())
    var ctx = x_prep_ctx()
    var dist = fold_x_view(dist_word, rows * width)
    var held = fold_x_view(ids_word, rows * width)
    var ids = held.create_sub_buffer[DType.uint32](0, rows * width)
    var staged = parts_put[CORE_DEVCTX_SLOT](ctx, into, dist, ids, rows, width)
    _ = dist^
    _ = ids^
    _ = held^
    hold.give()
    return staged


def _merge_run(room: Int, metric: Int, distances: Int, ids: Int) raises:
    """NB_OP_ROOM_MERGE: the parts' answers merged in the room (module note), and, for an address that is not 0, written to
    the caller's float32 distances and uint32 fitted rows, m x k each. The merged words stay in the room for a vote, the
    distances as the search selected by them."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    var held = parts_room_lease(room)
    ref place = held[]
    var cells = place.m * place.k
    var md = ctx.enqueue_create_buffer[DType.float32](cells)
    var mi = ctx.enqueue_create_buffer[DType.uint32](cells)
    # (every query has k candidates: each block answers min(k, its rows) and k is at most the fitted rows)
    parts_merged(ctx, place, md, mi, bitcast[DType.float32](UInt32(0x7F800000)))
    _knn_order_rows_device(ctx, md, mi, place.m, place.k)
    if distances != 0:
        if metric == KNN_DIST_INNER_PRODUCT:
            _knn_negate_device(ctx, md, cells)
        ctx.enqueue_copy(dst_ptr=f32_ptr(distances), src_buf=md)
    if ids != 0:
        ctx.enqueue_copy(dst_ptr=u32_ptr(ids), src_buf=mi)
    ctx.synchronize()
    if distances == 0 and ids == 0:
        place.merged_dist.append(md^)
        place.merged_ids.append(mi^)
    else:
        _ = md^
        _ = mi^
    _ = held^


def _vote_run(classify: Bool, a: _IntP, p: _IntP, np: Int) raises:
    """NB_OP_ROOM_CLASSIFY / NB_OP_ROOM_REGRESS: the estimator's vote or mean on the merged neighbours in the room."""
    var ctx = process_ctx[CORE_DEVCTX_SLOT]()
    var held = parts_room_lease(p[unsafe_offset=0])
    ref place = held[]
    if place.device != Int(ctx.id()) or len(place.merged_dist) != 1:
        raise Error("a search over several parts: the vote reads the merged neighbours where they were merged")
    # (no host words: the vote reads the two device addresses below)
    var none = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(0))
    var no_rows = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(0))
    var dist_there = Int(place.merged_dist[0].unsafe_ptr())
    var idx_there = Int(place.merged_ids[0].unsafe_ptr())
    var n_index = p[unsafe_offset=1]
    var n_outputs = p[unsafe_offset=2]
    if classify:
        var n_classes = nb_class_counts(p, NB_ROOM_CLASSIFY_FIXED, np, n_outputs)
        knn_classifier_from_neighbors(
            ctx, none, no_rows, n_index, place.m, place.k, i32_ptr(a[unsafe_offset=0]), n_outputs, n_classes,
            i32_ptr(a[unsafe_offset=1]), f32_ptr(a[unsafe_offset=2]), i32_ptr(a[unsafe_offset=3]),
            p[unsafe_offset=4] != 0, p[unsafe_offset=3], dist_there, idx_there,
        )
    else:
        knn_regressor_from_neighbors(
            ctx, none, no_rows, n_index, place.m, place.k, f32_ptr(a[unsafe_offset=0]), n_outputs,
            f32_ptr(a[unsafe_offset=1]), p[unsafe_offset=3], dist_there, idx_there,
        )
    ctx.synchronize()
    _ = held^  # the merged words live through the vote, which reads them by address


def nb_room_ops_run(operation: Int, a: _IntP, p: _IntP, np: Int, f: MutPointer[Float64, MutUntrackedOrigin]) raises -> Int:
    """The room operations (neighbors/neighbors_entry_table.mojo), on the calling thread's device."""
    if operation == NB_OP_ROOM_OPEN:
        return parts_room_open(process_ctx[CORE_DEVCTX_SLOT](), p[unsafe_offset=0], p[unsafe_offset=1], p[unsafe_offset=2])
    if operation == NB_OP_ROOM_CLOSE:
        parts_room_close(p[unsafe_offset=0])
        return 0
    if operation == NB_OP_SEARCH_ROOM:
        if a[unsafe_offset=0] == 0 or a[unsafe_offset=1] == 0:
            raise Error("mojolearn: null buffer address")
        # (no host words: the search leaves its answer in the room and reads neither)
        var none = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=Int(0))
        var no_rows = MutPointer[UInt32, MutUntrackedOrigin](unsafe_from_address=Int(0))
        var into = PartPlace(p[unsafe_offset=7], p[unsafe_offset=8], p[unsafe_offset=9], p[unsafe_offset=10])
        return knn_index_search(
            p[unsafe_offset=0], f32_ptr(a[unsafe_offset=0]), p[unsafe_offset=1], f32_ptr(a[unsafe_offset=1]),
            p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], none, no_rows, True,
            p[unsafe_offset=5], KNN_METHOD_AUTO, p[unsafe_offset=6], Float32(f[unsafe_offset=0]), False,
            nb_status_word(a[unsafe_offset=2]), into,
        )
    if operation == NB_OP_ROOM_SLOTS:
        return _slots_run(a[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=0], p[unsafe_offset=1],
                          PartPlace(p[unsafe_offset=2], p[unsafe_offset=3], p[unsafe_offset=4], p[unsafe_offset=5]))
    if operation == NB_OP_ROOM_MERGE:
        _merge_run(p[unsafe_offset=0], p[unsafe_offset=1], a[unsafe_offset=0], a[unsafe_offset=1])
        return 0
    if operation == NB_OP_ROW_STARTS_JOIN:
        msel_rebase_offsets_i32_device_run(a[unsafe_offset=0], p[unsafe_offset=0], a[unsafe_offset=1], p[unsafe_offset=1],
                                           p[unsafe_offset=2], a[unsafe_offset=2])
        return 0
    # NB_OP_ROOM_CLASSIFY, NB_OP_ROOM_REGRESS (`nb_ops_check_spans` refused any other id)
    _vote_run(operation == NB_OP_ROOM_CLASSIFY, a, p, np)
    return 0
