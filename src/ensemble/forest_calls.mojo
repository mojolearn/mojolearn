# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed native calls of a forest image's entry (lane calltable-forest,
2026-11-11; ABI ensemble/forest_fit_request.mojo). The caller passes plain
values and keeps its buffers alive until the call returns. Each call is one
indirect call through the entry the route names; a refusal of the image
comes back in the words it raised.
"""
from core.entry_table import EntryRef, entry_ref_call, entry_ref_op
from ensemble.forest_fit_request import (
    ForestFitArgs, XF_CAPS, XF_NUMERIC_MODE, XF_DT_DEFAULT_BINS, XF_FIT, XF_FIT_DART,
    XF_EXPORT_SIZES, XF_EXPORT_INTO, XF_EXPORT_RELEASE, XF_PREDICT, XF_RESIDENT_PREPARE,
    XF_RESIDENT_PREDICT, XF_RESIDENT_LABELS, XF_RESIDENT_RELEASE, XF_STRICT_PREPARE, XF_STRICT_PREDICT,
    XF_STRICT_RELEASE, XF_SESSION_OPEN, XF_SESSION_CLOSE, XF_FIT_SESSION, XF_ADA_OPEN, XF_FIT_ADA_ROUND,
    XF_STAGE_INPUT, XF_UNSTAGE_INPUT, XF_FIT_ROWS, XF_FIT_MEMBERS, XF_ANSWER_MEMBERS, XF_RESIDENT_ROWS, XF_META_MAX, XF_SHAPE_CLASSIFIER, XF_SHAPE_ROWMAJOR, forest_fit_words,
)


@fieldwise_init
struct ForestExport(Copyable, Movable):
    """An export handle's sizes and metadata words (XF_EXPORT_SIZES)."""
    var handle: Int
    var trees: Int
    var nodes: Int
    var outputs: Int
    var meta: List[Int]
    var missing: Bool  # the fit's X held a NaN: XF_EXPORT_INTO writes its nodes' missing sides, given a ninth array


def _none_f(n: Int = 0) -> List[Float64]:
    return List[Float64](length=n, fill=0.0)


def _call(key: EntryRef, op: Int, addrs: List[Int], ints: List[Int]) raises -> Int:
    # `entry_ref_op`: a ref marked GIL-free (a member's worker) says so with
    # the operation (core/entry_table.mojo, lane fx-gil); the image then
    # runs its fits and walks with no release (`forest_entry_dispatch`). An
    # unmarked ref (every door) adds 0.
    return entry_ref_call(key, entry_ref_op(key, op), addrs, ints, _none_f(len(ints)))


def xf_caps(key: EntryRef) raises -> Int:
    var none = List[Int]()
    return _call(key, XF_CAPS, none, none)


def xf_numeric_mode(key: EntryRef) raises -> Int:
    var none = List[Int]()
    return _call(key, XF_NUMERIC_MODE, none, none)


def xf_dt_default_bins(key: EntryRef) raises -> Int:
    """The former `rf_dt_default_bins` (128 in an image without one)."""
    var none = List[Int]()
    return _call(key, XF_DT_DEFAULT_BINS, none, none)


def _fit(key: EntryRef, op: Int, shape: Int, args: ForestFitArgs) raises -> Int:
    var words = forest_fit_words(args, shape)
    var handle = entry_ref_call(key, entry_ref_op(key, op), words, args.ints, args.floats)
    _ = args  # the views and flags stay alive through the call above
    return handle


def xf_fit(key: EntryRef, classifier: Bool, row_major: Bool, args: ForestFitArgs) raises -> Int:
    """One fit in the image the key names; its export handle (the former
    `rf_*_fit*_export` / `et_*_fit*` entries)."""
    var shape = (XF_SHAPE_CLASSIFIER if classifier else 0) | (XF_SHAPE_ROWMAJOR if row_major else 0)
    return _fit(key, XF_FIT, shape, args)


def xf_fit_dart(key: EntryRef, args: ForestFitArgs) raises -> Int:
    """A DART member fit on a DART session (the former
    `rf_regressor_fit_dart_export`)."""
    return _fit(key, XF_FIT_DART, 0, args)


def xf_export_sizes(key: EntryRef, handle: Int) raises -> ForestExport:
    var out = List[Int](length=5 + XF_META_MAX, fill=0)
    var addrs: List[Int] = [handle, Int(out.unsafe_ptr())]
    var none = List[Int]()
    _ = _call(key, XF_EXPORT_SIZES, addrs, none)
    var meta = List[Int]()
    for k in range(out[3]):  # small-loop(meta: at most XF_META_MAX export metadata words)
        meta.append(out[4 + k])
    var sizes = ForestExport(handle, out[0], out[1], out[2], meta^, out[4 + XF_META_MAX] != 0)
    _ = out
    return sizes^


def xf_export_into(key: EntryRef, export: ForestExport, dst: List[Int]) raises:
    """The owned fit into the caller's five arrays (the former `forest_export`); a sixth `dst` word, when given, is
    the int32 per-node array the image writes each node's training row count into (XF_EXPORT_INTO's seventh
    address)."""
    var addrs: List[Int] = [export.handle, dst[0], dst[1], dst[2], dst[3], dst[4]]
    if len(dst) > 5:
        addrs.append(dst[5])
    if len(dst) > 6:
        addrs.append(dst[6])  # (lane w520-s4a) each node's split gain, one soft binary64 word a node
    if len(dst) > 7:
        addrs.append(dst[7])  # (lane w520-s4a) tree_'s node moments, FOREST_NODE_MOMENTS float64 words a node
    if len(dst) > 8:
        addrs.append(dst[8])  # (lane w1101) the missing sides, one byte a node, written by a fit whose X held NaN
    var ints: List[Int] = [export.trees, export.nodes, export.outputs]
    _ = _call(key, XF_EXPORT_INTO, addrs, ints)


def xf_export_release(key: EntryRef, handle: Int) raises:
    var addrs: List[Int] = [handle]
    var none = List[Int]()
    _ = _call(key, XF_EXPORT_RELEASE, addrs, none)


def xf_predict(key: EntryRef, model: List[Int], x: Int, out_addr: Int, rows: Int, cols: Int, trees: Int,
               outputs: Int, regression: Bool, missing: Bool = False) raises -> Int:
    """The sequential vote (the former `rf_predict_proba` / `rf_predict_reg`
    / `et_predict`); rows written. `missing` (lane w1101b): `model` is a MISSING model (ensemble/missing_side.mojo,
    THE PREDICTION'S COLUMN WORD) and the rows may hold a NaN; sent as a sixth int only when set, so every other call
    sends the five ints it sent before."""
    var addrs: List[Int] = [model[0], model[1], model[2], model[3], model[4], x, out_addr]
    var ints: List[Int] = [rows, cols, trees, outputs, 1 if regression else 0]
    if missing:
        ints.append(1)
    return _call(key, XF_PREDICT, addrs, ints)


def xf_resident_prepare(key: EntryRef, model: List[Int], features: Int, trees: Int, outputs: Int,
                        ordered: Int, missing: Bool = False) raises -> Int:
    """The former `forest_prepare_gpu` (ordered -1: the image's default). `missing` (lane w1101b): a MISSING
    snapshot of a MISSING model, a fifth int sent only when set."""
    var ints: List[Int] = [features, trees, outputs, ordered]
    if missing:
        ints.append(1)
    return _call(key, XF_RESIDENT_PREPARE, model, ints)


def _query(key: EntryRef, op: Int, handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int,
           outputs: Int) raises -> Int:
    var addrs: List[Int] = [handle, x, out_addr]
    var ints: List[Int] = [rows, cols, outputs]
    return _call(key, op, addrs, ints)


def xf_resident_predict(key: EntryRef, handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int,
                        outputs: Int) raises -> Int:
    """The former `forest_predict_resident_reuse_gpu`."""
    return _query(key, XF_RESIDENT_PREDICT, handle, x, out_addr, rows, cols, outputs)


def xf_resident_labels(key: EntryRef, handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int,
                       outputs: Int, groups: Int = 1) raises -> Int:
    """The former `forest_predict_resident_labels_gpu`. `groups` (lane trees-multi2): a multi-output classifier's
    outputs, one int32 code per output (rows x groups) from the device argmax; sent as the request's fourth int only
    when above 1, so a one-output call sends the three ints it sent before."""
    if groups == 1:
        return _query(key, XF_RESIDENT_LABELS, handle, x, out_addr, rows, cols, outputs)
    var addrs: List[Int] = [handle, x, out_addr]
    var ints: List[Int] = [rows, cols, outputs, groups]
    return _call(key, XF_RESIDENT_LABELS, addrs, ints)


def xf_strict_prepare(key: EntryRef, model: List[Int], features: Int, trees: Int, outputs: Int,
                      missing: Bool = False) raises -> Int:
    """The former `forest_strict_prepare`. `missing` (lane w1101b): a MISSING snapshot, a fourth int sent only when
    set."""
    var ints: List[Int] = [features, trees, outputs]
    if missing:
        ints.append(1)
    return _call(key, XF_STRICT_PREPARE, model, ints)


def xf_strict_predict(key: EntryRef, handle: Int, x: Int, out_addr: Int, rows: Int, cols: Int,
                      outputs: Int) raises -> Int:
    """The former `forest_strict_predict`."""
    return _query(key, XF_STRICT_PREDICT, handle, x, out_addr, rows, cols, outputs)


def xf_snapshot_release(key: EntryRef, op: Int, handle: Int) raises:
    """XF_RESIDENT_RELEASE / XF_STRICT_RELEASE of a snapshot the call owns
    alone (a kept one is released by the resident table)."""
    var none = List[Int]()
    var ints: List[Int] = [handle]
    _ = _call(key, op, none, ints)


def xf_stage_input(key: EntryRef, x: Int, rows: Int, cols: Int) raises -> Bool:
    """XF_STAGE_INPUT: stage the C-order float32 rows at `x` once as the
    image's shared resident input for the member predictions that follow on
    this thread (lane mf-meta3c). False: nothing staged (a host image,
    several devices, no live snapshot); the members upload as before. The
    caller keeps the rows alive and unchanged until `xf_unstage_input`."""
    var addrs: List[Int] = [x]
    var ints: List[Int] = [rows, cols]
    return _call(key, XF_STAGE_INPUT, addrs, ints) == 1


def xf_unstage_input(key: EntryRef):
    """XF_UNSTAGE_INPUT: end `xf_stage_input`'s staging. Never raises (a
    failed unstage is ignored, as the door's `trees_unstage` ignores one)."""
    var none = List[Int]()
    try:
        _ = _call(key, XF_UNSTAGE_INPUT, none, none)
    except:
        pass


def xf_session_open(key: EntryRef, x: Int, rows: Int, cols: Int, row_major: Bool, share_tables: Bool) raises -> Int:
    """The former `rf_data_session_open`: X (float32, row-major or
    column-major) kept in the image for the member fits of one ensemble; the
    session handle. An image without XF_CAP_SESSION refuses."""
    var addrs: List[Int] = [x]
    var ints: List[Int] = [rows, cols, 1 if row_major else 0, 1 if share_tables else 0]
    return _call(key, XF_SESSION_OPEN, addrs, ints)


def xf_session_close(key: EntryRef, handle: Int) raises:
    """The former `rf_data_session_close`."""
    var none = List[Int]()
    var ints: List[Int] = [handle]
    _ = _call(key, XF_SESSION_CLOSE, none, ints)


def xf_fit_session(key: EntryRef, classifier: Bool, args: ForestFitArgs) raises -> Int:
    """A member fit on the data session `args.session`; its export handle
    (the former `rf_classifier_fit_weighted_session_export`: y = class
    codes, `weights` the row weights; and `rf_regressor_fit_session_rows_export`:
    x = the int32 row ids, y = their targets)."""
    return _fit(key, XF_FIT_SESSION, XF_SHAPE_CLASSIFIER if classifier else 0, args)


def xf_ada_open(key: EntryRef, handle: Int, w: Int, y: Int, cw: Int, n: Int, k: Int) raises:
    """The former `rf_ada_open`: an AdaBoost fit's weights, labels or
    targets and class_weight rows kept on the session's device."""
    var addrs: List[Int] = [w, y, cw]
    var ints: List[Int] = [handle, n, k]
    _ = _call(key, XF_ADA_OPEN, addrs, ints)


def xf_fit_ada_round(key: EntryRef, classifier: Bool, args: ForestFitArgs) raises -> Int:
    """One AdaBoost round on the data session `args.session` (the former
    `rf_classifier_fit_ada_round_export` / `rf_regressor_fit_ada_round_export`):
    the member's export handle; the step's four words are written at
    `args.stats`."""
    return _fit(key, XF_FIT_ADA_ROUND, XF_SHAPE_CLASSIFIER if classifier else 0, args)


def xf_fit_rows(key: EntryRef, classifier: Bool, args: ForestFitArgs) raises -> Int:
    """XF_FIT_ROWS (lane vdf-scope-trees; an image with XF_CAP_DEV_ROWS): a
    fit on the int64 rows `args.x` of the image's device store slot
    `args.session` (the whole X, row-major), taken on the device; its
    export handle, read and released as XF_FIT's."""
    return _fit(key, XF_FIT_ROWS, XF_SHAPE_CLASSIFIER if classifier else 0, args)


def xf_fit_members(key: EntryRef, address: Int) raises -> Int:
    """XF_FIT_MEMBERS (lane w1443; an image with XF_CAP_MEMBERS): `address` is a `ForestMembers` that is real memory
    across the call; 0, or 1 where the image does not serve it."""
    var addrs: List[Int] = [address]
    var none = List[Int]()
    return _call(key, XF_FIT_MEMBERS, addrs, none)


def xf_answer_members(key: EntryRef, address: Int) raises -> Int:
    """XF_ANSWER_MEMBERS (lane w1448): `address` is a `ForestAnswers` that is real memory across the call; 0, or 1 where the
    image does not serve it."""
    var addrs: List[Int] = [address]
    var none = List[Int]()
    return _call(key, XF_ANSWER_MEMBERS, addrs, none)


def xf_resident_rows(key: EntryRef, mode: Int, handle: Int, store_id: Int, idx: Int, out_addr: Int,
                     rows: Int, cols: Int, outputs: Int, groups: Int = 1) raises -> Int:
    """XF_RESIDENT_ROWS (lane vdf-scope-trees2a; an image with
    XF_CAP_DEV_ROWS): the resident vote (`mode` 0, float32 at `out_addr`),
    the int32 codes (1) of rows `idx` (`rows` host int64 words) of the
    image's device store slot `store_id`, taken on the device, or (2, lane
    vdf-scope-trees3) the count of those rows whose code equals the int32
    true code at `out_addr` (read on the device). `groups` (lane
    trees-multi2): a multi-output classifier's outputs (modes 1 and 2), sent
    as a sixth int only when above 1."""
    var addrs: List[Int] = [handle, idx, out_addr]
    var ints: List[Int] = [rows, cols, outputs, store_id, mode]
    if groups != 1:
        ints.append(groups)
    return _call(key, XF_RESIDENT_ROWS, addrs, ints)
