# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE HOST ISOLATIONFOREST ENTRY WITH NO PYTHON (lane fam1-c, 2026-12-06): the Python-free twin of the host image's
iforest entry `svm_host_iforest_entry_v1` and its member publication (bindings/_mojolearn_iforest_host.mojo), for a
caller that loads no Python binding: the C library (capi/), the Mojo API and the Mojo checks. As
ensemble/mojolearn_rf_host_run.mojo `rf_host_forest_entry_native` did for the forest.

A MECHANICAL COPY of the binding's typed bodies (the binding's entry takes no GIL either: it lived in bindings/
only because the module that publishes it is a Python extension): `_iforest_run`, `_SvmHostIForestImage` (here
`IForestHostNativeImage`), `_forest_words`, `_iforest_export`, `_iforest_forest_run`, each calling the same
isolation_forest/ run functions the binding calls (isolation_forest/iforest_host_impl.mojo, iforest_host_binding_run
.mojo, forest_io_host.mojo): the same fit, the same scores, the same bits.

ONE BODY, LATER: the binding's own copies are the Python pass's to delete: its `_iforest_run`, `_forest_words`,
`_iforest_export`, `_iforest_forest_run` and `_SvmHostIForestImage` go, and `svm_host_iforest_entry_v1` dispatches
`if_entry_dispatch[IForestHostNativeImage]` (bindings/_mojolearn_iforest_host.mojo:183-189). The bindings/ edit is not
this lane's (AGENTS.md "The core is Mojo only", "The order").

TWO BINARIES IN ONE PROCESS (lane afam1-c audit, 2026-12-06): the C library (or the Mojo API) and a Python image
`_mojolearn_iforest_host` loaded in the same process. The process-wide state these bodies touch, each a `SharedSlot`
resolved BY NAME through the runtime's one global table (core/shared_slot.mojo: one value per name per process), so
both binaries reach the SAME value and its ONE lock word:
  - the host resident store, isolation_forest/iforest_host_impl.mojo `IF_HOST_RESIDENT_STORE`
    ("MojolearnIForestHostResident<tier>V1"): token mint, take, put and release each under the store's one lock; a
    token minted through one binary's entry is found, reused or released through the other's. SAFE.
  - the IsolationForest member store, isolation_forest/isolation_forest_member.mojo `_STORE`
    ("MojolearnIsolationForestMemberStoreV6"), under its own lock: both member entries mint into it. SAFE.
  - core/host_predict_threads.mojo `_HOST_THREAD_POLICY`: read only. SAFE.
THE PUBLICATIONS ARE NOT SHAREABLE: the iforest entry table ("MojolearnEntriesIForest<tier>CPUV1", core/iforest_entry
.mojo) and the member table ("MojolearnMemberIsolationForest<tier>CPUV2", core/member_families.mojo) hold ONE
publication per (tier, vendor) and refuse a second one whose publisher word or entry pointer differs
(core/entry_table.mojo `entry_table_publish`). This file's owner slot, publisher slot and entry are other addresses than
the binding's, so whichever publishes second is refused; had this file published first, the binding's module
initialization would `abort` the process ("failed to create _mojolearn_iforest_host"). THEREFORE the C library and the
Mojo API NEVER call `publish_iforest_host_native`: their route (core/member_route_resolve.mojo, pass 2) names
`iforest_host_entry_native` and `isolation_forest_member_v2` directly in the `MemberPlan` (the member reads
`call.route.entry`, never the table), as the forest route names `rf_host_forest_entry_native`.
`publish_iforest_host_native` is for a Mojo check process, which loads no Python image.

Cost: none on any existing path (nothing calls this file but a Python-free caller).
"""
from checks.numerics import GLOBAL_NUMERIC_MODE
from ensemble.forest_fit_request import fit_loop_put
from core.hostptr import f64_ptr
from isolation_forest.iforest_entry import (
    IFEntryOwner, IFExportRequest, IFForestRunRequest, IFForestSpans, IFImage, IFRunRequest, IF_CAP_RESIDENT,
    IF_WANT_QUANTILE, if_entry_dispatch, if_entry_publish,
)
from core.native_descriptor_abi import NativeDescriptorError
from core.shared_slot import SharedSlot
from isolation_forest.estimator import IFResidentKey, IF_WANT_PREDICT
from isolation_forest.forest_io import IFForestWords, if_imported_key
from isolation_forest.forest_io_host import (
    if_host_entry_query,
    if_host_forest_export,
    if_host_forest_sizes,
    if_host_imported_if_empty,
    if_host_resident_fit_if_empty,
)
from isolation_forest.iforest_host_binding_run import iforest_host_outputs_run, iforest_host_resident_outputs_run
from isolation_forest.iforest_host_impl import (
    IForestHostEntry,
    IForestHostRun,
    if_host_resident_new_token,
    if_host_resident_put,
    if_host_resident_release,
    if_host_resident_take,
    iforest_host_forest_quantile,
    iforest_run_host,
    iforest_run_host_resident,
)
from isolation_forest.impl.isolation_forest import IDN_IF_RESIDENT
from isolation_forest.isolation_forest_member import isolation_forest_member_publish


def iforest_host_native_run(r: IFRunRequest) raises -> Int:
    """`IsolationForest.fit` plus ONE of `score_samples`, `decision_function` or `predict`, in one call, on the
    host, over the typed request of core/iforest_entry.mojo (bindings/_mojolearn_iforest_host.mojo `_iforest_run`,
    the same body: the oracle fit and score, the resident form under IDN_IF_RESIDENT)."""
    var want = r.want
    if r.n_train <= 0 or r.n_features <= 0 or r.n_query <= 0:
        raise Error("iforest_run: n_train, n_features and n_query must all be positive")
    var ip = f64_ptr(r.info)
    var out_f32_address = 0
    var out_i32_address = 0
    if want == IF_WANT_PREDICT:
        out_i32_address = r.out_i32
    else:
        out_f32_address = r.out_f32
    var run = IForestHostRun(List[Float32](), List[Int32](), Float64(-0.5), 0)
    if r.resident:
        var key = IFResidentKey(
            r.train, r.n_train, r.n_features, r.n_estimators, r.max_samples_mode,
            r.max_samples_int, r.max_samples_frac, r.max_depth, r.max_features_mode,
            r.max_features_int, r.max_features_frac, r.bootstrap, r.random_state,
            r.contamination_auto, r.contamination, r.tree_start,
        )
        var held = if_host_resident_take(r.token, key)
        var new_token = 0
        if len(held) == 0:
            new_token = if_host_resident_new_token()
        try:
            run = iforest_run_host_resident(held, key, new_token, r.query, r.n_query, want)
        except e:
            # Keep a caller-owned forest after a refused query; a new token has not reached the caller, so it is
            # not cached.
            if new_token == 0:
                if_host_resident_put(held)
            raise e
        var held_token = held[0].token
        if_host_resident_put(held)
        iforest_host_resident_outputs_run(
            run, want, out_i32_address, out_f32_address, r.n_query, r.n_features, held_token, ip
        )
        # The fit loop words the door asked for (IF_A_LOOP).
        fit_loop_put(r.loop, run.fit_loop)
        return r.n_query
    run = iforest_run_host(
        r.train, r.query, r.n_train, r.n_features, r.n_query, r.n_estimators,
        r.max_samples_mode, r.max_samples_int, r.max_samples_frac, r.max_depth,
        r.max_features_mode, r.max_features_int, r.max_features_frac, r.bootstrap,
        r.random_state, r.contamination_auto, r.contamination, want, r.tree_start,
    )
    iforest_host_outputs_run(run, want, out_i32_address, out_f32_address, r.n_query, r.n_features, ip)
    fit_loop_put(r.loop, run.fit_loop)
    return r.n_query


def _forest_words(f: IFForestSpans) -> IFForestWords:
    """The forest spans of core/iforest_entry.mojo as forest_io's words."""
    return IFForestWords(f.offsets, f.feature, f.threshold, f.left, f.right, f.trees, f.total)


def iforest_host_native_export(request: IFExportRequest) raises -> Int:
    """IF_OP_EXPORT on the host (bindings/_mojolearn_iforest_host.mojo `_iforest_export`, the same body): the
    forest the token names when its key matches, else a fresh fit from `train`. Destinations 0 ask for the sizes
    only. `info` takes SIX float64: offset_, max_samples_, n_features_in_, token, trees, nodes."""
    var r = request.fit.copy()
    var key = IFResidentKey(
        r.train, r.n_train, r.n_features, r.n_estimators, r.max_samples_mode,
        r.max_samples_int, r.max_samples_frac, r.max_depth, r.max_features_mode,
        r.max_features_int, r.max_features_frac, r.bootstrap, r.random_state,
        r.contamination_auto, r.contamination, r.tree_start,
    )
    var write = request.forest.offsets != 0
    var dst = _forest_words(request.forest)
    var ip = f64_ptr(r.info)
    # The sizes call keeps its forest in the store on every route, so the copy call (same token) never fits
    # again; a refit-per-call binary drops it after the copy.
    var held = if_host_resident_take(r.token, key)
    var new_token = 0
    if len(held) == 0:
        new_token = if_host_resident_new_token()
    var n_trees = 0
    var n_nodes = 0
    try:
        if_host_resident_fit_if_empty(held, key, new_token)
        var sizes = if_host_forest_sizes(held[0].fitted)
        n_trees = sizes[0]
        n_nodes = sizes[1]
        if write:
            if n_trees != dst.n_trees or n_nodes != dst.total:
                raise Error("iforest_forest_export: the destinations hold " + String(dst.n_trees) + " trees and "
                            + String(dst.total) + " nodes, the forest has " + String(n_trees) + " and "
                            + String(n_nodes))
            if_host_forest_export(held[0].fitted, dst)
    except e:
        if new_token == 0:
            if_host_resident_put(held)
        raise e
    var held_token = held[0].token
    ip[unsafe_offset=0] = held[0].fitted.offset_
    ip[unsafe_offset=1] = Float64(held[0].fitted.max_samples_)
    ip[unsafe_offset=2] = Float64(key.n_features)
    ip[unsafe_offset=3] = Float64(held_token)
    ip[unsafe_offset=4] = Float64(n_trees)
    ip[unsafe_offset=5] = Float64(n_nodes)
    if IDN_IF_RESIDENT or not write:
        if_host_resident_put(held)
    return n_trees


def iforest_host_native_forest_run(r: IFForestRunRequest) raises -> Int:
    """IF_OP_FOREST_RUN on the host (bindings/_mojolearn_iforest_host.mojo `_iforest_forest_run`, the same body):
    ONE of `score_samples`, `decision_function` or `predict` over a SAVED compact forest. `info` takes FOUR float64
    (offset_, max_samples_, n_features_in_, token)."""
    var forest = _forest_words(r.forest)
    var n_features = r.n_features
    var n_query = r.n_query
    var want = r.want
    if want == IF_WANT_QUANTILE:
        # (lane w707a) a warm start's `offset_`: the forest imported for this call alone (its offset is not known yet)
        var joined = List[IForestHostEntry]()
        if_host_imported_if_empty(joined, if_imported_key(forest, n_features, r.max_samples, r.offset), 0, forest,
                                  n_features, r.max_samples, r.offset)
        var words = f64_ptr(r.info)
        words[unsafe_offset=0] = iforest_host_forest_quantile(joined[0].fitted, r.query, n_query, n_features, r.percentile)
        words[unsafe_offset=3] = 0.0
        return n_query
    if want < 0 or want > IF_WANT_PREDICT:
        raise Error("iforest_forest_run: want=" + String(want) + " is not one of 0, 1, 2")
    var out_f32_address = 0
    var out_i32_address = 0
    if want == IF_WANT_PREDICT:
        out_i32_address = r.out_i32
    else:
        out_f32_address = r.out_f32
    var ip = f64_ptr(r.info)
    var key = if_imported_key(forest, n_features, r.max_samples, r.offset)
    var held = if_host_resident_take(r.token, key) if IDN_IF_RESIDENT else List[IForestHostEntry]()
    var new_token = 0
    if len(held) == 0:
        new_token = if_host_resident_new_token() if IDN_IF_RESIDENT else 0
    var run = IForestHostRun(List[Float32](), List[Int32](), Float64(-0.5), 0)
    try:
        if_host_imported_if_empty(held, key, new_token, forest, n_features, r.max_samples, r.offset)
        run = if_host_entry_query(held, r.query, n_query, n_features, want)
    except e:
        if new_token == 0 and IDN_IF_RESIDENT:
            if_host_resident_put(held)
        raise e
    var held_token = held[0].token
    comptime if IDN_IF_RESIDENT:
        if_host_resident_put(held)
    iforest_host_resident_outputs_run(
        run, want, out_i32_address, out_f32_address, n_query, n_features, held_token, ip
    )
    return n_query


struct IForestHostNativeImage(IFImage):
    """The host image's iforest operations (bindings/_mojolearn_iforest_host.mojo `_SvmHostIForestImage`, the same
    bodies): no float64 score route, no device scan."""

    @staticmethod
    def caps() -> Int:
        comptime if IDN_IF_RESIDENT:
            return IF_CAP_RESIDENT
        return 0

    @staticmethod
    def run(request: IFRunRequest) raises -> Int:
        return iforest_host_native_run(request)

    @staticmethod
    def release(token: Int) raises:
        if_host_resident_release(token)

    @staticmethod
    def export(request: IFExportRequest) raises -> Int:
        return iforest_host_native_export(request)

    @staticmethod
    def forest_run(request: IFForestRunRequest) raises -> Int:
        return iforest_host_native_forest_run(request)


def iforest_host_entry_native(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                              result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    """The host image's iforest entry (core/iforest_entry.mojo), CPU vendor 0, for a caller with no Python."""
    return if_entry_dispatch[IForestHostNativeImage](operation, aa, na, pp, np, ff, nf, result, context, sink)


#: The member entry's publisher word (core/member_abi.mojo `member_publish`: "any stable nonzero address of the
#: image"): this file's own word, apart from the binding's.
comptime _IFOREST_HOST_NATIVE_PUBLISHER = SharedSlot[IFEntryOwner, "MojolearnIForestHostNativeMemberPublisherV1"]


def publish_iforest_host_native() raises:
    """Publish `iforest_host_entry_native` under (this build's tier, CPU vendor 0), then the IsolationForest member
    over it (the order of the binding's module initialization), FOR A MOJO CHECK PROCESS ONLY (no Python image can
    be loaded there). Never from the C library or the Mojo API: the tables refuse a second publisher (module note);
    their route names these entries directly. Once per process."""
    if_entry_publish["MojolearnIForestEntryOwnerHostNativeV1"](Int(GLOBAL_NUMERIC_MODE), 0, iforest_host_entry_native)
    isolation_forest_member_publish(Int(GLOBAL_NUMERIC_MODE), 0, Int(_IFOREST_HOST_NATIVE_PUBLISHER.get_or_create_ptr()))
