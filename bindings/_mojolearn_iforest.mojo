# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CPython boundary for the Isolation Forest lane (release family trees).

IsolationForest left `bindings/_mojolearn_svm.mojo` for this binding (lane
binding-split-1, 2026-11-28): the svm binding held it only because the two
lanes "landed in one slot, not because they share code" (that file's header),
and so a change to either release family (kernel: SVC and SVR; trees:
IsolationForest) rebuilt and re-recorded both. The entry bodies below are the
svm binding's, character for character: the typed iforest entry
(core/iforest_entry.mojo) and its member entry are published here under the
same tier and vendor keys, so the doors that resolve them by (tier, vendor)
(bindings/trees_public_iforest_door.mojo, the member door) find them as before.
The Python-visible names are the svm binding's (`iforest_resident_release`,
`iforest_device_scan`, `iforest_device_finite_scan`, `device_plan_*`); the
read-back probes are this binding's own (`iforest_vendor`,
`iforest_numeric_mode`).

Compiled with the svm binding's flags (not a `darwin_metal1` member, as the
svm binding is not), so every kernel compiles as it did there. Its process
DeviceContext and resident store are the ones the isolation_forest/ modules
name (SharedSlots by name), as before: nothing is held per binary.
"""

from core.experiment_guards_trees import TREES_GUARDS_OK
from bindings.device_plan_binding_pack import device_plan_enter_binding, device_plan_exit_binding, device_plan_log_binding
from core.device_plan import DevicePlan, device_plan_current, plan_for_single
from core.hostptr import f32_ptr, f64_ptr, list_f32
from core.shared_slot import SharedSlot
from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from checks.vendor import COMPILED_VENDOR
from isolation_forest.isolation_forest_member import isolation_forest_member_publish
from isolation_forest.impl.isolation_forest import (
    IF_DEVICE_TRANSPOSE,
    IDN_IF_QUERY_DEVICE,
    IDN_IF_RESIDENT,
    IDN_IF_SCORES_F64,
)

from isolation_forest.impl.isolation_tree_builder import IF_FAST_ROWMAJOR
from isolation_forest.estimator import (
    IF_WANT_PREDICT,
    IFResidentEntry,
    IFResidentKey,
    if_resident_fit_if_empty,
    if_resident_score,
    IFRunOutputs,
    if_resident_new_token,
    if_resident_put,
    if_resident_release,
    if_resident_take,
    iforest_run_host,
    iforest_run_resident,
)
from isolation_forest.forest_io import (
    IFForestWords,
    if_held_forest_export,
    if_held_forest_sizes,
    if_imported_if_empty,
    if_imported_key,
)
from isolation_forest.iforest_binding_run import iforest_resident_info_run, iforest_outputs_run
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.native_descriptor_abi import NativeDescriptorError
from core.forest_fit_request import fit_loop_put
from core.iforest_entry import (
    IFEntryOwner, IFExportRequest, IFForestRunRequest, IFForestSpans, IFImage, IFRunRequest, IF_CAP_DEVICE_SCAN,
    IF_CAP_RESIDENT, IF_CAP_SCORES_F64, IF_CAP_SLOT_X, IF_CAP_FIT_SLOT_X, if_entry_dispatch, if_entry_publish,
)

# Lane p3-svm-gp-kernel: the resident forest on every tier. `IDN_IF_RESIDENT`
# is IDENTICAL only, so a FAST binary refit the whole forest (and re-ran the
# contamination quantile) inside every score_samples / decision_function /
# predict call. The resident entry is mode-agnostic (the forest `fit` built,
# scored without a refit, isolation_forest/estimator.mojo "THE RESIDENT
# ENTRY"), so FAST takes it too. FAST outputs are those of
# the fit-time forest, the refit's own forest for unchanged training data.
# TOMBSTONE: MOJOLEARN_IDN_IF_RESIDENT_OFF (old path: the refit-per-call form; no A/B recorded for it) deleted 2026-11-15 by lane/expdel2-01-base; code recoverable at e51e8748dd.
# Restore: git apply experiments/removed/MOJOLEARN_IDN_IF_RESIDENT_OFF.patch
comptime _IF_RESIDENT_ROUTE = IDN_IF_RESIDENT or (
    GLOBAL_NUMERIC_MODE != NUMERIC_IDENTICAL
)
# Lane restore-iforest-kde (IDN_IF_SCORES_F64, isolation_forest/impl/
# isolation_forest.mojo): on the resident route `want` 3 and 4 are
# score_samples and decision_function written as float64 at the score
# address (the public dtype), so the door makes no cast pass. Advertised in
# the typed entry's IF_CAP_* bits (the `iforest_scores_f64` export, which
# nothing called after a99d74bf57, deleted 2026-11-21); any other binary
# refuses them as before.
comptime _IF_WIDE_ROUTE = _IF_RESIDENT_ROUTE and IDN_IF_SCORES_F64
comptime _IF_WANT_WIDE_BASE = 3


def _iforest_plan(r: IFRunRequest) raises -> DevicePlan:
    """A member's device plan: the ids its admit read on the public thread
    (`r.devices`, `r.device_count` > 1: exactly those devices, in rank
    order; no thread or environment question, so a caller's worker thread
    runs on them too), else its one device (`single`, its route's), else the
    calling thread's IsolationForest plan (the estimator's own doors)."""
    if r.device_count > 1 and r.devices != 0:
        var source = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=r.devices)
        var ids = List[Int](capacity=r.device_count)
        for k in range(r.device_count):  # driver-loop: over the plan's ranks (at most 64)
            ids.append(source[k])
        var root = ids[0]
        return DevicePlan(String(r.device_count), r.device_count, root, ids^, True)
    if r.single:
        return plan_for_single()
    return device_plan_current("MOJOLEARN_IFOREST_DEVICE_COUNT")


def _iforest_run(r: IFRunRequest) raises -> Int:
    """`IsolationForest.fit` plus ONE of `score_samples`,
    `decision_function` or `predict`, in one call (isolation_forest/,
    DEVIATIONS 680-686 and 750-751), over the typed request of
    core/iforest_entry.mojo (the former Python binding `iforest_run`'s
    sixteen / seventeen params, the same words). Returns `n_query`. Runs
    with the GIL released (the caller's); the resident store's take and put
    hold the store's own lock.

    `want` 0 and 1 write `n_query` float32 at `out_f32` and touch `out_i32`
    not at all; `want` 2 writes `n_query` int32 at `out_i32`. `info` is
    THREE float64 (offset_, max_samples_, n_features_in_), FOUR on the
    resident form (the token after this call last).

    Lane fam2-forests (`IDN_IF_RESIDENT`, isolation_forest/estimator.mojo
    "THE RESIDENT ENTRY"): `resident` with `token` 0 fits a fresh forest and
    keeps it; a live token whose key matches scores with NO fit; a token that
    is gone or whose key differs refits as DEVIATION 874 does and keeps the
    new forest. Lane fix-iforest-double-fit (2026-11-13): every binary takes
    the resident form from `fit` (token 0), so the forest that fit builds
    stays in the store until `iforest_forest_export` reads it out.
    """
    var want = r.want
    var wide_scores = False
    comptime if _IF_WIDE_ROUTE:
        if r.resident and (want == _IF_WANT_WIDE_BASE or want == _IF_WANT_WIDE_BASE + 1):
            wide_scores = True
            want -= _IF_WANT_WIDE_BASE
    if r.n_train <= 0 or r.n_features <= 0 or r.n_query <= 0:
        raise Error("iforest_run: n_train, n_features and n_query must all be positive")
    # THE FOLD X WORD on a multi-device plan (lane vdf2-tail2): every tree
    # owner fills its training copy from the fold slot with `fold_x_fill` on
    # its own context (isolation_forest/multi_gpu.mojo `_fit_tree_shards`:
    # the training rows are replicated, as the host rows are), and the
    # sharded scorer copies the query rows device to device per owner
    # (`_pooled_path_lengths`); no row visits the host.
    var tp = f32_ptr(r.train)
    var qp = f32_ptr(r.query)
    var ip = f64_ptr(r.info)
    # DEVIATION 2638: the training matrix is LENT by address (the caller
    # keeps it alive through this synchronous call) and transposed into the
    # pinned upload stage across the host pool.
    var train = List[Float32]()
    var query = List[Float32]()
    # Lane fam-forests (`IDN_IF_QUERY_DEVICE`, isolation_forest/impl/
    # isolation_forest.mojo): the query matrix is LENT by address too and
    # flushed and scanned on the device; otherwise the List copy as before.
    var q_addr = 0
    comptime if IDN_IF_QUERY_DEVICE:
        q_addr = Int(qp)
    else:
        # the define's off arm: one memcpy (no per-cell host loop)
        query = list_f32(qp, r.n_query * r.n_features)
    # The IsolationForest device plan, read ONCE here at the entry (the
    # thread-scoped plan, else MOJOLEARN_IFOREST_DEVICE_COUNT; a member's
    # request is `single`: one device, its route's); nothing below reads it
    # again (isolation_forest/multi_gpu.mojo::fit_dispatch).
    var plan = _iforest_plan(r)
    var res = IFRunOutputs()
    if r.resident:
        # keyed on the training WORD (a host address, or a member's fold slot)
        var key = IFResidentKey(
            r.train, r.n_train, r.n_features, r.n_estimators, r.max_samples_mode,
            r.max_samples_int, r.max_samples_frac, r.max_depth, r.max_features_mode,
            r.max_features_int, r.max_features_frac, r.bootstrap, r.random_state,
            r.contamination_auto, r.contamination,
        )
        var held = if_resident_take(r.token, key)
        var new_token = 0
        if len(held) == 0:
            new_token = if_resident_new_token()
        try:
            res = iforest_run_resident(
                plan, held, key, new_token, query, q_addr, r.n_query, want, r.out_f32, r.out_i32,
                wide_scores,
            )
        except e:
            # Preserve an existing caller-owned forest after a refused
            # query. A new token has not reached the caller yet: caching it
            # here would orphan its buffers until native-global teardown.
            if new_token == 0:
                if_resident_put(held)
            raise e
        if_resident_put(held)
        iforest_resident_info_run(res, ip)
        # The fit loop words the door asked for (IF_A_LOOP; lane alm-forest).
        fit_loop_put(r.loop, res.fit_loop)
        return r.n_query
    res = iforest_run_host(
        plan, train, r.n_train, r.n_features, query, r.n_query, r.n_estimators,
        r.max_samples_mode, r.max_samples_int, r.max_samples_frac, r.max_depth,
        r.max_features_mode, r.max_features_int, r.max_features_frac,
        r.bootstrap, r.random_state, r.contamination_auto, r.contamination,
        want, train_addr=r.train, query_addr=q_addr,
    )
    var out_i32_word = 0
    var out_f32_word = 0
    if want == IF_WANT_PREDICT:
        out_i32_word = r.out_i32
    else:
        out_f32_word = r.out_f32
    iforest_outputs_run(res, want, out_i32_word, out_f32_word, r.n_query, ip)
    fit_loop_put(r.loop, res.fit_loop)
    return r.n_query


struct _SvmIForestImage(IFImage):
    @staticmethod
    def caps() -> Int:
        var bits = 0
        comptime if _IF_RESIDENT_ROUTE:
            bits |= IF_CAP_RESIDENT
        comptime if _IF_WIDE_ROUTE:
            bits |= IF_CAP_SCORES_F64
        comptime if IF_DEVICE_TRANSPOSE or IF_FAST_ROWMAJOR:
            bits |= IF_CAP_DEVICE_SCAN
        # IF_CAP_SLOT_X (lane vdf-scope-trees2b): the lent query goes up through
        # `_upload_rowmajor_query_device`, which reads THE FOLD X WORD.
        comptime if IDN_IF_QUERY_DEVICE:
            bits |= IF_CAP_SLOT_X
        # IF_CAP_FIT_SLOT_X (lane vdf-scope-trees4): the fit's training upload
        # (`_upload_rowmajor_as_colmajor_device` / `_upload_rowmajor_fast`)
        # reads THE FOLD X WORD too, on the resident route
        comptime if _IF_RESIDENT_ROUTE and (IF_DEVICE_TRANSPOSE or IF_FAST_ROWMAJOR):
            bits |= IF_CAP_FIT_SLOT_X
        return bits

    @staticmethod
    def run(request: IFRunRequest) raises -> Int:
        return _iforest_run(request)

    @staticmethod
    def release(token: Int) raises:
        if_resident_release(token)

    @staticmethod
    def export(request: IFExportRequest) raises -> Int:
        return _iforest_export(request)

    @staticmethod
    def forest_run(request: IFForestRunRequest) raises -> Int:
        return _iforest_forest_run(request)


def svm_iforest_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                         result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """This image's iforest entry (core/iforest_entry.mojo)."""
    return if_entry_dispatch[_SvmIForestImage](operation, aa, na, pp, np, ff, nf, result, context, sink)


# TOMBSTONE: iforest_run (the Python-argument binding; both IsolationForest doors and the host doors now call the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees; code recoverable at b7d83c52a9.


def _forest_words(f: IFForestSpans) -> IFForestWords:
    """The forest spans of core/iforest_entry.mojo as forest_io's words."""
    return IFForestWords(f.offsets, f.feature, f.threshold, f.left, f.right, f.trees, f.total)


def _iforest_export(request: IFExportRequest) raises -> Int:
    """IF_OP_EXPORT (core/iforest_entry.mojo; was the Python binding
    `iforest_forest_export`, the same body): the fitted forest as the compact
    host form `save()`, pickle and the member's EXPORT write (lane
    fix-iforest-save-device-forest, isolation_forest/forest_io.mojo), read
    from the device, so a caller's in-place edit of the borrowed training X
    after fit never reaches a saved model.

    The resident forest `request.fit.token` names when its key matches (the
    forest every score of this estimator used), else a fresh fit from
    `train`, kept under a new token on a resident binary. Destinations 0 ask
    for the sizes only. `info` takes SIX float64: offset_, max_samples_,
    n_features_in_, token, trees, nodes. Runs with the GIL released (the
    caller's); the store's lock is held only for the take and the put."""
    var r = request.fit.copy()
    var key = IFResidentKey(
        r.train, r.n_train, r.n_features, r.n_estimators, r.max_samples_mode,
        r.max_samples_int, r.max_samples_frac, r.max_depth, r.max_features_mode,
        r.max_features_int, r.max_features_frac, r.bootstrap, r.random_state,
        r.contamination_auto, r.contamination,
    )
    var write = request.forest.offsets != 0
    var dst = _forest_words(request.forest)
    var ip = f64_ptr(r.info)
    var plan = _iforest_plan(r)
    # The sizes call keeps its forest in the store on every route, so the
    # copy call (same token) never fits again; a refit-per-call binary drops
    # it after the copy. At `fit` the token is the one the run just
    # returned on every route (lane fix-iforest-double-fit), so neither call
    # fits: the export reads the forest that fit built.
    var held = if_resident_take(r.token, key)
    var new_token = 0
    if len(held) == 0:
        new_token = if_resident_new_token()
    var n_trees = 0
    var n_nodes = 0
    try:
        if_resident_fit_if_empty(plan, held, key, new_token)
        var sizes = if_held_forest_sizes(held)
        n_trees = sizes[0]
        n_nodes = sizes[1]
        if write:
            if n_trees != dst.n_trees or n_nodes != dst.total:
                raise Error("iforest_forest_export: the destinations hold " + String(dst.n_trees) + " trees and "
                            + String(dst.total) + " nodes, the forest has " + String(n_trees) + " and "
                            + String(n_nodes))
            if_held_forest_export(held, dst)
    except e:
        if new_token == 0:
            if_resident_put(held)
        raise e
    var held_token = held[0].token
    ip.unsafe_store(0, held[0].est.offset_)
    ip.unsafe_store(1, Float64(held[0].est.max_samples_))
    ip.unsafe_store(2, Float64(key.n_features))
    ip.unsafe_store(3, Float64(held_token))
    ip.unsafe_store(4, Float64(n_trees))
    ip.unsafe_store(5, Float64(n_nodes))
    if _IF_RESIDENT_ROUTE or not write:
        if_resident_put(held)
    return n_trees


def _iforest_forest_run(r: IFForestRunRequest) raises -> Int:
    """IF_OP_FOREST_RUN (core/iforest_entry.mojo; was the Python binding
    `iforest_forest_run`, the same body): ONE of `score_samples`,
    `decision_function` or `predict` over a SAVED compact forest (a loaded
    or unpickled IsolationForest, an imported member): uploaded once
    (isolation_forest/forest_io.mojo `if_forest_import`) and scored by the
    resident scorer, the same kernels; no training matrix and no fit.

    `want` 0, 1, 2; 3 and 4 the float64 score_samples / decision_function
    where IF_CAP_SCORES_F64. `token` 0, or the token an earlier call
    returned (that imported forest scores with no upload). `info` takes
    FOUR float64 (offset_, max_samples_, n_features_in_, token). Runs with
    the GIL released (the caller's)."""
    var forest = _forest_words(r.forest)
    var n_features = r.n_features
    var n_query = r.n_query
    var want = r.want
    var wide_scores = False
    comptime if _IF_WIDE_ROUTE:
        if want == _IF_WANT_WIDE_BASE or want == _IF_WANT_WIDE_BASE + 1:
            wide_scores = True
            want -= _IF_WANT_WIDE_BASE
    if want < 0 or want > IF_WANT_PREDICT:
        raise Error("iforest_forest_run: want=" + String(want) + " is not one of 0, 1, 2")
    var qp = f32_ptr(r.query)
    var query = List[Float32]()
    var q_addr = 0
    comptime if IDN_IF_QUERY_DEVICE:
        q_addr = Int(qp)
    else:
        query = list_f32(qp, n_query * n_features)
    var out_f32 = 0
    var out_i32 = 0
    if want == IF_WANT_PREDICT:
        out_i32 = r.out_i32
        if out_i32 == 0:
            raise Error("iforest_forest_run: the label output address is null")
    else:
        out_f32 = r.out_f32
        if out_f32 == 0:
            raise Error("iforest_forest_run: the score output address is null")
    var ip = f64_ptr(r.info)
    var key = if_imported_key(forest, n_features, r.max_samples, r.offset)
    var held = if_resident_take(r.token, key) if _IF_RESIDENT_ROUTE else List[IFResidentEntry]()
    var new_token = 0
    if len(held) == 0:
        new_token = if_resident_new_token() if _IF_RESIDENT_ROUTE else 0
    var res = IFRunOutputs()
    try:
        if_imported_if_empty(held, key, new_token, forest, n_features, r.max_samples, r.offset)
        res = if_resident_score(held, n_features, query, q_addr, n_query, want, out_f32, out_i32, wide_scores)
    except e:
        if new_token == 0 and _IF_RESIDENT_ROUTE:
            if_resident_put(held)
        raise e
    comptime if _IF_RESIDENT_ROUTE:
        if_resident_put(held)
    iforest_resident_info_run(res, ip)
    _ = query^  # keep the query copy alive past the scoring above
    return n_query


# TOMBSTONE: iforest_forest_export, iforest_forest_run (the Python-argument bindings; save, pickle and a loaded model's scores now call IF_OP_EXPORT / IF_OP_FOREST_RUN of the native iforest entry, core/iforest_entry.mojo) deleted 2026-11-21 by lane/ma-pub-trees round 4; code recoverable at 0b76d181f1.

def iforest_device_finite_scan_binding() raises -> PythonObject:
    """1 when this build's IsolationForest fit refuses a non-finite training
    cell through a device scan (IF_FAST_ROWMAJOR, FAST on Apple), so the
    Python layer skips its host scan of the same cells; 0 otherwise."""
    return PythonObject(1 if IF_FAST_ROWMAJOR else 0)


def iforest_resident_release_binding(token: PythonObject) raises -> PythonObject:
    """Drop the resident forest `token` names (the Python estimator was
    refitted or collected). A token nobody holds is a no-op. Returns 0.
    Every route releases: a refit-per-call binary keeps a forest in the
    store between `fit`'s `iforest_run` and its export (lane
    fix-iforest-double-fit), so a refused export never orphans it."""
    if_resident_release(Int(py=token))
    return PythonObject(0)


def iforest_device_scan_binding() raises -> PythonObject:
    """1 when this binary's fit uploads the training matrix as raw row-major
    bytes and scans it for non-finite cells on the device
    (`IF_DEVICE_TRANSPOSE`, lane gap-trees-nv), so the Python layer's host
    scan before the fit is the same refusal twice; 0 otherwise."""
    comptime if IF_DEVICE_TRANSPOSE:
        return PythonObject(1)
    return PythonObject(0)


def iforest_vendor_binding() raises -> PythonObject:
    """THE ACCELERATOR API THIS BINARY WAS COMPILED FOR: 'metal', 'cuda',
    'hip' or 'none' (`checks/vendor.mojo`), as `svm_vendor` answers for the
    svm binding. `python/mojolearn/_backend.py` refuses at import when this
    disagrees with the vendor directory the set was loaded from."""
    return PythonObject(String(COMPILED_VENDOR))


def iforest_numeric_mode_binding() raises -> PythonObject:
    """THE BUILD'S TIER, as the `NUMERIC_*` code itself: 0 FAST, 1
    IDENTICAL, as `svm_numeric_mode` answers for the svm binding."""
    return PythonObject(GLOBAL_NUMERIC_MODE)


#: The member entry's publisher word (core/member_abi.mojo `member_publish`:
#: "any stable nonzero address of the image"). The svm binding passed its SVC
#: table's slot; this image holds no SVC table, so it names its own word.
comptime _IFOREST_MEMBER_PUBLISHER = SharedSlot[IFEntryOwner, "MojolearnIForestMemberPublisherV1"]


# The module body. Its @export PyInit lives in bindings/entry/entry__mojolearn_iforest.mojo
# (the per-binding build) and in the merged roots tools/merged_bindings.py
# writes from bindings/merged_groups.json (one shared file per directory set).
def build__mojolearn_iforest() -> PythonObject:
    comptime assert TREES_GUARDS_OK, "invalid integrated experiment configuration (trees guards)"
    try:
        var m = PythonModuleBuilder("_mojolearn_iforest")
        m.def_function[device_plan_enter_binding]("device_plan_enter")
        m.def_function[device_plan_exit_binding]("device_plan_exit")
        m.def_function[device_plan_log_binding]("device_plan_log")
        m.def_function[iforest_vendor_binding]("iforest_vendor")
        m.def_function[iforest_numeric_mode_binding]("iforest_numeric_mode")
        m.def_function[iforest_resident_release_binding]("iforest_resident_release")
        m.def_function[iforest_device_scan_binding]("iforest_device_scan")
        m.def_function[iforest_device_finite_scan_binding]("iforest_device_finite_scan")
        # A build with no GPU vendor ("none") publishes nothing (the svm
        # binding's rule, unchanged).
        var member_vendor = (1 if COMPILED_VENDOR == "metal" else 2 if COMPILED_VENDOR == "cuda" else 3 if COMPILED_VENDOR == "hip" else -1)
        if member_vendor > 0:
            # The IsolationForest entry (core/iforest_entry.mojo), the doors'
            # only way to the fit-and-score since iforest_run left.
            if_entry_publish["MojolearnSvmIForestEntryOwnerV1"](Int(GLOBAL_NUMERIC_MODE), member_vendor, svm_iforest_entry_v1)
            # Its member entry (isolation_forest/isolation_forest_member.mojo), over that entry.
            isolation_forest_member_publish(Int(GLOBAL_NUMERIC_MODE), member_vendor, Int(_IFOREST_MEMBER_PUBLISHER.get_or_create_ptr()))
        return m.finalize()
    except e:
        abort(String("failed to create _mojolearn_iforest: ", e))

