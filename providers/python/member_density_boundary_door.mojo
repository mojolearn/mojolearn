# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Density family (DBSCAN, kind 1; KernelDensity,
kind 0; `_mojolearn_member = (MEMBER_FAMILY_DENSITY, kind)` on each class).
Recipe: MEMBER-ABI-V2.md; RUN: core/density_member.mojo.

KernelDensity is a member with fit, score_samples and score (no predict:
a grid search over its bandwidth scores it). Admit reads its own
validation (`_kde_validate`, bindings/kde_public_native_unpack.mojo); a
kernel or metric name outside the member's tables travels as its text (the
entry refuses it by name, as for the class's own door) and metric_params,
which that validation admits only as a single Minkowski p=2 the door does
not hand on, is not a word (lane mf-clu6); its route is the
estimators binding's `kde_native_api_v1` entry. Its pack publishes what
`_kde_fit` publishes (a released resident cache, input_copied_, _x frozen,
n_features_in_, n_samples_fit_, _w frozen or None). A DBSCAN with
prediction_data=False (and so any metric='precomputed' one) is a member
too (lane mf-clu6): word 7 says so, and its predict is the class's own
refusal; a precomputed X is checked square and non-negative at fit.

  * `density_member_admit` (UNPACK, once per member): the estimator's own
    reads and refusals in its fit's order
    (bindings/dbscan_public_native_unpack.mojo `dbscan_fit_settings`,
    `dbscan_fit_budget`), its binding through the estimator's own binding
    route (`estimator_binding(model, "_mojolearn_density")`) and that
    binding's `dbscan_native_api_v1` entry as the route's `entry`, its
    capability word in `route.flags`.
  * `density_member_pack` (PACK): the attributes `_dbscan_fit` publishes
    (bindings/dbscan_public_native_pack.mojo: n_iter_, labels_,
    n_features_in_, n_samples_fit_, core_sample_indices_, components_ and
    _core_labels frozen, input_copied_), through
    the same publication helper.
  * `density_member_state` (UNPACK): a member state from a fitted model.

SERIAL BY NATURE: one member's admission or publication (a few attribute
reads and block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import GILReleased
from bindings.admitted_family_door import admit_family, admit_family_weights
from providers.python.array_metadata_pyapi_door import ArrayPin
from cluster.dbscan_door_run import dbscan_check_x
from bindings.cluster_native_door import _reference_queries
from bindings.family_raw_attr_pack import family_raw_get
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, member_held_key, member_held_object_keep, member_held_view_identify,
    member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
# KernelDensity's public adapter (lane typed-core-L4 wave 5; the section at the end of this file).
from bindings.member_held_view_door import MEMBER_HELD_NO_ARRAY
from bindings.kde_public_native_unpack import KDEDense, _kde_dense, _kde_text, _kde_copy, _kde_copy_finite
from bindings.kde_native_boundary_pack import kde_array
from bindings.decomp_scalar_compare_unpack import decomp_equal_admitted
from bindings.host_sparse_native_door import host_sparse_format
from bindings.family_common_pack import family_field
from bindings.py_balanced import py_contains, py_type
from neighbors.neighbors_kde_run import (
    kde_immutable_capable, kde_resident_capable, kde_refuse_unfitted, kde_refuse_features,
)
from core.member_abi import MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_X_UNTESTED, MEMBER_WEIGHTS_TESTED
from bindings.member_family_view_pack import member_family_view
from core.member_families import MEMBER_FAMILY_DENSITY
from bindings.classical_arrays_door import classical_address, classical_c_bytes
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.cluster_keys_unpack import cluster_keys
from bindings.dbscan_native_boundary_pack import dbscan_array, dbscan_publish
from bindings.dbscan_native_boundary_unpack import DBSCANConnection
from bindings.dbscan_public_native_unpack import (
    dbscan_fit_settings, dbscan_fit_budget, dbscan_fit_marker, dbscan_predict_components, dbscan_predict_features,
    dbscan_predict_metric, dbscan_predict_eps,
)
from bindings.member_owner_unpack import MemberOwner
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.native_loaded_module_door import native_loaded_module
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze
from bindings.py_balanced import py_get, py_fields, py_setitem
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from core.dbscan_native_api import (
    DBSCAN_MODE, DBSCAN_VENDOR, DBSCAN_NATIVE_COUNT, DBSCAN_CAP_DEV_STORE, DBSCAN_CAP_RESIDENT, dbscan_empty_labels,
)
from core.kde_native_api import KDE_MODE, KDE_VENDOR, KDE_NATIVE_COUNT, KDE_CAP_DEV_STORE
from providers.python.family_store_route_door import family_store_route
from bindings.kde_native_boundary_unpack import KDEConnection
from bindings.kde_public_native_unpack import _kde_validate
from bindings.kde_public_native_unpack import _kde_release
from bindings.family_common_unpack import family_is_str, family_str
from bindings.py_balanced import py_call
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.cluster_member_words import member_words_append_text
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE,
    MEMBER_F64, MEMBER_I32, member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_X_ROWS_TESTED,
)
from providers.python.host_estimator_binding_pyapi_door import estimator_member_binding
from providers.python.neural_descriptor_pyapi_door import neural_descriptor_entry

comptime _KIND_DBSCAN = 1
comptime _KIND_KDE = 0
comptime _BLOCK_TRAIN = MEMBER_BLOCK_FAMILY + 4
comptime _BLOCK_WEIGHTS = MEMBER_BLOCK_FAMILY + 5


def _held_keep_or_free(model: PythonObject, plan_key: PythonObject, context: PythonObject, pins: PythonObject,
    plan: MemberPlan, state: Int, var words: List[Float64]) raises -> PythonObject:
    """`member_held_object_keep` of a NEW `state` (obligation 4 of bindings/member_held_view_door.mojo THE SAFETY
    RULES; wave 7 round 3, lane R3-CLU): the keep's only raise before it allocates the owner is its type refusal
    (the owner type is not loaded): the state is then still the caller's and is freed here, never leaked; any
    later raise is the owner's to free."""
    try:
        return member_held_object_keep(model, plan_key, context, pins, plan, state, words^)
    except error:
        if not member_held_type_ready():
            var call = MemberCall(plan.route, state)
            member_free(plan, call)
        raise error^


def _code(value: PythonObject, names: List[String]) raises -> Int:
    """The index of the exact string `value` in `names`, else -1."""
    if not family_is_str(value):
        return -1
    var text = family_str(value)
    for i in range(len(names)):  # driver-loop: at most nine option names
        if text == names[i]:
            return i
    return -1


def _kde_admit(model: PythonObject, fields: PythonObject, context: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """`_kde_fit`'s validation, then the words (always True: what the
    validation admits is a member)."""
    _kde_validate(fields, context)
    var words = _kde_words(fields)
    # An explicit Host* class (its own host-only word, lane mf-iterimp3b): the host image its own methods
    # bind (`estimator_member_binding`); any other class: the estimator's binding route, as before.
    var binding = estimator_member_binding(model, "_mojolearn_density", context)
    var pins = PythonObject(None)
    owner.plan.route = _kde_route(binding, True, pins)
    owner.plan.params = words^
    owner.pins = pins
    return True


def _kde_words(fields: PythonObject) raises -> List[Float64]:
    """KernelDensity's NEW words from the estimator's fields (split unchanged out of `_kde_admit`, lane
    typed-core-L4 wave 5, so the public adapter builds the same words; they are also its hold's words):
    [0] kind, [1] bandwidth, [2] kernel code, [3] metric code, then a name outside the tables as its text."""
    var kernels: List[String] = ["gaussian", "tophat", "epanechnikov", "exponential", "linear", "cosine"]
    var metrics: List[String] = ["euclidean", "l2", "sqeuclidean", "l1", "cityblock", "manhattan", "chebyshev",
        "cosine", "minkowski"]
    var kernel_field = py_get(fields, PythonObject("kernel"), PythonObject(None))
    var metric_field = py_get(fields, PythonObject("metric"), PythonObject(None))
    var kernel = _code(kernel_field, kernels)
    var metric = _code(metric_field, metrics)
    var bandwidth = Float64(py=py_call(builtin_types()[].t_float,
        py_get(fields, PythonObject("bandwidth"), PythonObject(None))))
    var words: List[Float64] = [Float64(_KIND_KDE), bandwidth, Float64(kernel), Float64(metric)]
    if kernel < 0 or metric < 0:
        # Names outside the tables (both are str: `_kde_validate` refused
        # anything else): their text, as the door's `_kde_text` hands it.
        var kernel_text = family_str(kernel_field) if kernel < 0 else String("")
        var metric_text = family_str(metric_field) if metric < 0 else String("")
        words.append(Float64(kernel_text.byte_length()))
        words.append(Float64(metric_text.byte_length()))
        member_words_append_text(words, kernel_text)
        member_words_append_text(words, metric_text)
    return words^


def _kde_route(binding: PythonObject, store: Bool, mut pins: PythonObject) raises -> DeviceRoute:
    """KernelDensity's route on `binding` (split unchanged out of `_kde_admit`, lane typed-core-L4 wave 5): its
    `kde_native_api_v1` entry, mode, vendor and capability word; `store`: the GPU image's resident store in
    `route.second` (a member set's folds; the public adapter has no scope and takes none, as its old door).
    `pins`: the binding, its provider and the store's pin."""
    var connection = KDEConnection(binding)
    var mode = connection.driver.metadata(KDE_MODE)
    var vendor = connection.driver.metadata(KDE_VENDOR) - 1
    if vendor < 0:
        raise Error("ImportError: mojolearn: the estimators binding names no vendor")
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(connection.driver.entry, entry_ref_word(mode, vendor, KDE_NATIVE_COUNT))
    route.flags = connection.capabilities
    # The GPU image's resident store (lane vdf-scope-cluster2b): its transport entry in `route.second`, so a
    # model-selection fold stays on the device (dbscan/density_member.mojo `_kde_rows`).
    var store_pin = PythonObject(None)
    if store and (route.flags & KDE_CAP_DEV_STORE) != 0:
        store_pin = family_store_route(binding, "estimators_store_v1", route)
    pins = Python.tuple(binding, connection.provider, store_pin)
    return route^


comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


def density_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. Every setting the class's fit admits is a
    member (lane mf-clu6): the answer is True or the class's own refusal."""
    if kind == _KIND_KDE:
        classical_connect_numpy(context)
        return _kde_admit(model, fields, context, owner)
    if kind != _KIND_DBSCAN:
        # Only kinds 0 and 1 are marked (python/mojolearn/density.py); any
        # other mark is the member's own NEW refusal, raised here (lane mf-clu6).
        raise Error("member ABI: density member kind " + String(kind) + " is not published")
    classical_connect_numpy(context)
    var builtins = native_loaded_module("builtins")
    var settings = dbscan_fit_settings(fields, builtins, context)
    var budget = dbscan_fit_budget(fields, builtins, context)
    # An explicit Host* class (its own host-only word, lane mf-iterimp3b): the host image its own methods
    # bind (`estimator_member_binding`); any other class: the estimator's binding route, as before.
    var binding = estimator_member_binding(model, "_mojolearn_density", context)
    var pins = PythonObject(None)
    var route = _dbscan_route(binding, True, pins)
    owner.plan.route = route
    var words: List[Float64] = [Float64(_KIND_DBSCAN), settings.eps, Float64(settings.min_samples),
        Float64(settings.metric), Float64(settings.method), Float64(settings.cap), Float64(budget),
        1.0 if settings.predicting else 0.0]
    owner.plan.params = words^
    owner.pins = pins
    return True


def _dbscan_route(binding: PythonObject, store: Bool, mut pins: PythonObject) raises -> DeviceRoute:
    """The DBSCAN route of `binding`: its `dbscan_native_api_v1` entry as the
    route's `entry`, its mode and vendor, its capability word in `route.flags`;
    `store`: the GPU image's resident store in `route.second` (a member set's
    folds; the public adapter has no scope and takes none). `pins`: the
    binding, its provider and the store's pin. Split unchanged out of
    `density_member_admit` (lane typed-core-L4) so the public adapter
    resolves the same route once per estimator."""
    var connection = DBSCANConnection(binding)
    var mode = connection.driver.metadata(DBSCAN_MODE)
    # The entry's vendor word is 1 + the member vendor (0: no vendor).
    var vendor = connection.driver.metadata(DBSCAN_VENDOR) - 1
    if vendor < 0:
        raise Error("ImportError: mojolearn: the estimators binding names no vendor")
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(connection.driver.entry, entry_ref_word(mode, vendor, DBSCAN_NATIVE_COUNT))
    route.flags = connection.capabilities
    # The GPU image's resident store (lane vdf-scope-cluster4, the store KernelDensity uses): its transport
    # entry in `route.second`, so a model-selection fold is fitted from a device-taken slot.
    var store_pin = PythonObject(None)
    if store and (route.flags & DBSCAN_CAP_DEV_STORE) != 0:
        store_pin = family_store_route(binding, "estimators_store_v1", route)
    pins = Python.tuple(binding, connection.provider, store_pin)
    return route^


def _export(plan: MemberPlan, mut call: MemberCall, block: Int) raises:
    call.block = block
    call.flags = 0
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)


def _i32_array(view: MemberMatrix, context: PythonObject) raises -> PythonObject:
    var count = view.rows * view.cols
    var array = dbscan_array(List[Int](length=1, fill=count), "<i4", context)
    if count > 0:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=Int(py=classical_address(array))),
            src=_I32P(unsafe_from_address=view.data), count=count)
    return array


def _kde_pack(model: PythonObject, context: PythonObject, plan: MemberPlan, state: Int) raises:
    """`_kde_fit`'s publications, in its order, from the state's blocks."""
    var model_fields = py_fields(model)
    _kde_release(model_fields)
    lifecycle_admit_fields(model_fields)
    var call = MemberCall(plan.route, state)
    _export(plan, call, _BLOCK_TRAIN)
    var n = call.dst.rows
    var d = call.dst.cols
    var shape: List[Int] = [n, d]
    var x = dbscan_array(shape, "<f4", context)
    if n * d > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(x))), src=f32_ptr(call.dst.data), count=n * d)
    _export(plan, call, _BLOCK_WEIGHTS)
    var weights = PythonObject(None)
    if call.dst.rows * call.dst.cols > 0:
        weights = dbscan_array(List[Int](length=1, fill=n), "<f4", context)
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(weights))), src=f32_ptr(call.dst.data), count=n)
    py_setitem(model_fields, "input_copied_", PythonObject(False))
    _ = fitted_freeze(x, context)
    py_setitem(model_fields, "_x", x)
    py_setitem(model_fields, "n_features_in_", PythonObject(d))
    py_setitem(model_fields, "n_samples_fit_", PythonObject(n))
    if weights is not None:
        _ = fitted_freeze(weights, context)
    py_setitem(model_fields, "_w", weights)


def _kde_state(fields: PythonObject, context: PythonObject, plan: MemberPlan) raises -> Int:
    """A KernelDensity state from a fitted model: `_x`, `_w`, [rows, features]."""
    var source = py_get(fields, PythonObject("_x"), PythonObject(None))
    if source is None:
        raise Error("mojolearn KernelDensity: call fit() first")
    var x = admit_family(source, 2, "_x", context).array
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var w_source = py_get(fields, PythonObject("_w"), PythonObject(None))
    var w = PythonObject(None)
    if w_source is not None:
        w = admit_family(w_source, 1, "_w", context).array
    var scalars: List[Float64] = [Float64(n), Float64(d)]
    var call = member_new(plan)
    try:
        call.block = _BLOCK_TRAIN
        call.x = MemberMatrix(Int(py=classical_address(x)) if n * d > 0 else 0, n, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if w is not None:
            call.block = _BLOCK_WEIGHTS
            call.x = MemberMatrix(Int(py=classical_address(w)) if n > 0 else 0, 1 if n > 0 else 0, n)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = x
    _ = source
    _ = w
    _ = w_source
    _ = len(scalars)
    return call.state


def density_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    `_dbscan_fit` publishes them (same names, dtypes, shapes and order)."""
    classical_connect_numpy(context)
    if Int(plan.params[0]) == _KIND_KDE:
        _kde_pack(model, context, plan, state)
        return
    var model_fields = py_fields(model)
    lifecycle_admit_fields(model_fields)
    var nk = cluster_keys()
    var call = MemberCall(plan.route, state)
    _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var n_iter = Int(scalars[0])
    var d = Int(scalars[1])
    _export(plan, call, MEMBER_BLOCK_FAMILY)
    var n = call.dst.cols
    var labels = _i32_array(call.dst, context)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 1)
    var indices = _i32_array(call.dst, context)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 2)
    var m = call.dst.rows
    var shape: List[Int] = [m, d]
    var components = dbscan_array(shape, "<f4", context)
    if m * d > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(components))), src=f32_ptr(call.dst.data), count=m * d)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 3)
    var core_labels = _i32_array(call.dst, context)
    # The member read the caller's X as it is: no input copy.
    py_setitem(model_fields, nk[].k_input_copied_, PythonObject(False))
    dbscan_publish(model_fields, "n_iter_", PythonObject(n_iter), context)
    dbscan_publish(model_fields, "labels_", labels, context)
    dbscan_publish(model_fields, "n_features_in_", PythonObject(d), context)
    dbscan_publish(model_fields, "n_samples_fit_", PythonObject(n), context)
    _ = fitted_freeze(indices, context)
    _ = fitted_freeze(components, context)
    _ = fitted_freeze(core_labels, context)
    dbscan_publish(model_fields, "core_sample_indices_", indices, context)
    dbscan_publish(model_fields, "components_", components, context)
    dbscan_publish(model_fields, "_core_labels", core_labels, context)


def density_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding the core rows of a fitted DBSCAN
    (labels_ are not needed to predict and are not imported). The caller
    frees it (`member_free`). `query` (the public predict's hold miss): an
    n_iter_ that is not a number imports as 0.0 instead of a refusal, as the
    old predict never read it (wave 6 audit AN)."""
    classical_connect_numpy(context)
    if Int(plan.params[0]) == _KIND_KDE:
        return _kde_state(fields, context, plan)
    var source = py_get(fields, PythonObject("components_"), PythonObject(None))
    if source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var components = admit_family(source, 2, "components_", context).array
    var m = Int(py=components.shape[0])
    var d = Int(py=components.shape[1])
    # The int32 vectors' raw C-order words, as the class's predict hands them over.
    var index_source = py_get(fields, PythonObject("core_sample_indices_"), PythonObject(None))
    var label_source = py_get(fields, PythonObject("_core_labels"), PythonObject(None))
    if index_source is None or label_source is None:
        raise Error("NotFittedError: this member is not fitted yet")
    var indices = classical_c_bytes(index_source, "core_sample_indices_", context)
    var core_labels = classical_c_bytes(label_source, "_core_labels", context)
    var n_iter = py_get(fields, PythonObject("n_iter_"), PythonObject(0))
    var iterations = 0.0
    if query:
        # f2ed0dbf1e bindings/dbscan_public_native_pack.mojo `_dbscan_predict` :125-147 and
        # bindings/dbscan_native_boundary_pack.mojo `dbscan_reference_labels` :62-99 never read n_iter_; the
        # import's re-point (`_dbscan_pack_views`, fit False) does not publish it.
        try:
            iterations = Float64(py=n_iter)
        except:
            iterations = 0.0
    else:
        iterations = Float64(py=n_iter)
    var scalars: List[Float64] = [iterations, Float64(d)]
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_FAMILY + 1
        call.x = MemberMatrix(native_buffer_address(indices) if m > 0 else 0, 1 if m > 0 else 0, m, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_FAMILY + 3
        call.x = MemberMatrix(native_buffer_address(core_labels) if m > 0 else 0, 1 if m > 0 else 0, m, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_FAMILY + 2
        call.x = MemberMatrix(Int(py=classical_address(components)) if m > 0 else 0, m, d)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 2, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = components
    _ = source
    _ = indices
    _ = core_labels
    _ = index_source
    _ = label_source
    _ = len(scalars)
    return call.state


# ---------------------------------------------------------------- DBSCAN public adapter (lane typed-core-L4, wave 4c)
# `DBSCAN.fit` / `fit_predict` / `predict` RUN by the density member with THE VIEW HOLD
# (pyout-L1-RESULT.md "Recipe"; KMeans, providers/python/member_kmeans_boundary_door.mojo, is the
# template). It replaces bindings/dbscan_public_native_pack.mojo `_dbscan_fit` / `_dbscan_predict` and the
# per-model resident reference owner (bindings/dbscan_native_boundary_unpack.mojo): the member state owns the
# core rows and their resident device copy (dbscan/density_member.mojo `_predict_rows`: prepared at the
# state's first predict on a DBSCAN_CAP_RESIDENT image, released with the state).
#
# THE BLOCK LIST of DBSCAN: core_sample_indices_ -> FAMILY + 1, components_ -> FAMILY + 2, _core_labels ->
# FAMILY + 3 (frozen views, compared: every predict read all three by address); labels_ -> FAMILY (a view, not
# frozen, not compared: no predict reads it); n_iter_ and n_features_in_ (SCALARS) and n_samples_fit_ are
# copied scalars. Words (compared: the old predict read them from the parameters per call): the metric code,
# eps and prediction_data (a set_params after fit makes the next predict import once with the new words, as
# the old door read them per predict). A fit that found no core sample publishes empty frozen arrays, as the
# old door did (no view of an empty block); its predict never reaches the hold (all -1, as before).


def _density_entry_check(binding: PythonObject, factory_name: String) raises:
    """THE REPLACED-FACTORY REFUSAL (lane typed-core-L4 wave 5b): the old DBSCAN / KernelDensity doors connected
    per fit and per query (`DBSCANConnection` / `KDEConnection` -> `neural_descriptor_connect_once`), whose first
    step reads the binding's factory entry and refuses anything but a compiled entry of that module ("TypeError:
    native provider requires compiled entry <name>"). A held plan resolves nothing, so this is that one read, at
    the old connection's place: on a dict-watching Python the cached entry (a key, one table find, one epoch
    compare), else the namespace read the old door made too; the connection's table loop and capability call are
    not repeated."""
    _ = neural_descriptor_entry(binding, factory_name)


def _dbscan_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without
    one: a miss, never a refusal here."""
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _dbscan_public_plan(model: PythonObject, binding: PythonObject, context: PythonObject,
    mut pins: PythonObject, check_entry: Bool) raises -> MemberPlan:
    """The member plan of this estimator's binding: the held one (a refit or an
    import resolves nothing), else resolved ONCE here (`_dbscan_route`, then the
    member entry). `pins`: what keeps the image loaded. `check_entry`: a held
    plan still reads the binding's compiled factory entry (`_density_entry_check`),
    where the old door connected per call; False where the caller already read it."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        if check_entry:
            _density_entry_check(binding, "dbscan_native_api_v1")
        pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_DENSITY
    plan.kind = _KIND_DBSCAN
    plan.route = _dbscan_route(binding, False, pins)
    plan.member = member_resolve_family(MEMBER_FAMILY_DENSITY, plan.route)
    return plan^


def _dbscan_empty_frozen(shape: List[Int], typestr: String, context: PythonObject) raises -> PythonObject:
    """An empty fitted array (no core sample), frozen as the old door froze it."""
    var array = dbscan_array(shape, typestr, context)
    _ = fitted_freeze(array, context)
    return array


def _dbscan_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, binding: PythonObject, pins: PythonObject, fit: Bool, metric: Int, eps: Float64,
    predicting: Bool) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and point core_sample_indices_, components_ and _core_labels at
    frozen views of its blocks; `fit`: first n_iter_, labels_ (a view),
    n_features_in_ and n_samples_fit_, in the old door's publication order.
    Used by fit and by the hold's import fallback (the re-point). Returns the
    owner."""
    var call = MemberCall(plan.route, state)
    var n_iter = 0
    var d = 0
    var labels_address = 0
    var n = 0
    var indices_address = 0
    var m = 0
    var components_address = 0
    var core_labels_address = 0
    try:
        _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        n_iter = Int(scalars[0])
        d = Int(scalars[1])
        if fit:
            _export(plan, call, MEMBER_BLOCK_FAMILY)
            labels_address = call.dst.data
            n = call.dst.cols
        _export(plan, call, MEMBER_BLOCK_FAMILY + 1)
        indices_address = call.dst.data
        m = call.dst.cols
        _export(plan, call, MEMBER_BLOCK_FAMILY + 2)
        components_address = call.dst.data
        _export(plan, call, MEMBER_BLOCK_FAMILY + 3)
        core_labels_address = call.dst.data
    except error:
        member_free(plan, call)
        raise error^
    var words: List[Float64] = [Float64(metric), eps, 1.0 if predicting else 0.0]
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): the three core arrays are keyed
    # on their data address AND the identity of the published object (each view is the field itself: premise 1),
    # after they are published below.
    var owner = _held_keep_or_free(model, binding, context, pins, plan, state, words^)
    if fit:
        dbscan_publish(fields, "n_iter_", PythonObject(n_iter), context)
        dbscan_publish(fields, "labels_", member_family_view(owner, labels_address, n, 0, "<i4", False, context),
            context)
        dbscan_publish(fields, "n_features_in_", PythonObject(d), context)
        dbscan_publish(fields, "n_samples_fit_", PythonObject(n), context)
    var indices: PythonObject
    var components: PythonObject
    var core_labels: PythonObject
    if m > 0:
        indices = member_family_view(owner, indices_address, m, 0, "<i4", True, context)
        components = member_family_view(owner, components_address, m, d, "<f4", True, context)
        core_labels = member_family_view(owner, core_labels_address, m, 0, "<i4", True, context)
    else:
        var shape: List[Int] = [0, d]
        indices = _dbscan_empty_frozen(List[Int](length=1, fill=0), "<i4", context)
        components = _dbscan_empty_frozen(shape, "<f4", context)
        core_labels = _dbscan_empty_frozen(List[Int](length=1, fill=0), "<i4", context)
    dbscan_publish(fields, "core_sample_indices_", indices, context)
    dbscan_publish(fields, "components_", components, context)
    dbscan_publish(fields, "_core_labels", core_labels, context)
    var keys = List[Int](capacity=6)
    member_held_key(keys, components, components_address)
    member_held_key(keys, indices, indices_address)
    member_held_key(keys, core_labels, core_labels_address)
    member_held_view_identify(owner, keys, List[Int]())
    return owner


def dbscan_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`DBSCAN.fit(X, y=None, sample_weight=None)` (fit_predict then returns
    the `labels_` view). UNPACK in the old door's order and words (settings,
    X, input_copied_, the X check, max_mbytes_per_batch, the weights), a NEW
    member state fitted with the GIL released, PACK as views.
    args: (binding, X, sample_weight[, admitted])."""
    var fields = py_fields(model)
    lifecycle_admit_fields(fields)
    var binding = args[0]
    var source = args[1]
    var weights_source = args[2]
    # The builtins module is resolved once per fit, as it was.
    var b = native_loaded_module("builtins")
    var settings = dbscan_fit_settings(fields, b, context)
    var nk = cluster_keys()
    # args[3] (present and True): `source` is the X the public lifecycle
    # admitted (2-D, C-order float32, refused there when not finite): no
    # second snapshot and no finite scan. Any other caller (a parallel plan)
    # keeps the full admission and the finite scan, as before.
    var admitted = dbscan_fit_marker(args, b)
    var x = source if admitted else admit_family(source, 2, "X", context).array
    py_setitem(fields, nk[].k_input_copied_, PythonObject(not (x is source)))
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var x_address = Int(py=classical_address(x))
    dbscan_check_x(x_address, n, d, admitted, settings.metric)
    var budget = dbscan_fit_budget(fields, b, context)
    var w = PythonObject(None)
    var weight_address = 0
    if weights_source is not None:
        var w_pin = ArrayPin()
        _ = admit_family_weights(weights_source, n, True, context, w_pin)
        w = w_pin.keep
        weight_address = Int(py=classical_address(w))
    var pins = PythonObject(None)
    var plan = _dbscan_public_plan(model, binding, context, pins, True)
    var words: List[Float64] = [Float64(_KIND_DBSCAN), settings.eps, Float64(settings.min_samples),
        Float64(settings.metric), Float64(settings.method), Float64(settings.cap), Float64(budget),
        1.0 if settings.predicting else 0.0]
    plan.params = words^
    var call = member_new(plan)
    var py = Python()
    try:
        call.x = MemberMatrix(x_address, n, d)
        # The X check above is the old door's, in its place: the member skips its own.
        call.flags = MEMBER_X_ROWS_TESTED
        if weights_source is not None:
            call.weights = MemberMatrix(weight_address, n, 1)
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = fields
        _ = binding
        _ = source
        _ = x
        _ = w
        _ = pins
        member_free(plan, call)
        raise error^
    # The borrowed X and weights stay alive through the fit above.
    _ = x^
    _ = w^
    _ = source
    # The member read its parameter words at NEW only: the kept plan holds none, so a predict's hold hit copies
    # no parameter list (`member_held_object_view` copies the plan per hit; wave 7 round 1, lane R1-CLU).
    plan.params = List[Float64]()
    _ = _dbscan_pack_views(model, fields, context, plan, call.state, binding, pins, True, settings.metric,
        settings.eps, settings.predicting)
    # TOMBSTONE: the always-empty `_resident_holder` (DBSCANHolder) deleted by lane typed-core-L4 wave 4d:
    # the held member state owns the resident core rows. Recoverable at 5315fd0a8f.


def _dbscan_hold(model: PythonObject, fields: PythonObject, components: PythonObject, binding: PythonObject,
    metric: Int, eps: Float64, context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while the three core arrays are
    still its views and metric / eps / prediction_data its words; else (load,
    unpickle, clone, an assigned field, a set_params) the fields imported ONCE
    into a new state (`density_member_state`: the same core arrays the old
    predict read by address), kept, and the three fields re-pointed to its
    frozen views."""
    var indices_source = family_raw_get(model, "core_sample_indices_")
    var core_labels_source = family_raw_get(model, "_core_labels")
    var keys = List[Int](capacity=6)
    member_held_key(keys, components, _dbscan_field_address(components))
    member_held_key(keys, indices_source, _dbscan_field_address(indices_source))
    member_held_key(keys, core_labels_source, _dbscan_field_address(core_labels_source))
    var words: List[Float64] = [Float64(metric), eps, 1.0]
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    var pins = PythonObject(None)
    var plan = _dbscan_public_plan(model, binding, context, pins, False)
    # A predict reads eps, the metric and prediction_data (True here: the
    # refusal ran before); the fit-only words are 0.
    var params: List[Float64] = [Float64(_KIND_DBSCAN), eps, 0.0, Float64(metric), 0.0, 0.0, 0.0, 1.0]
    plan.params = params^
    var state = density_member_state(model, fields, context, PythonObject(None), plan, True)
    plan.params = List[Float64]()  # read at NEW only; the kept plan holds none (as the fit's)
    var owner = _dbscan_pack_views(model, fields, context, plan, state, binding, pins, False, metric, eps, True)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def dbscan_public_predict(model: PythonObject, binding: PythonObject, source: PythonObject,
    context: PythonObject, resident: Bool) raises -> PythonObject:
    """`DBSCAN.predict`: the nearest core sample's label within eps, RUN by the
    held member state, with the old door's reads and refusals in its order
    (fitted and prediction_data, n_features_in_, the queries' admission, no
    core sample -> all -1, metric, eps). `resident` False: the historical
    internal query (`family_xc_dbscan_predict`) asks for no new resident
    reference set (the route without DBSCAN_CAP_RESIDENT); a state whose set
    is already resident answers from it (the same kernel words, same labels)."""
    var components = dbscan_predict_components(model, context)
    var n_features = dbscan_predict_features(model, context)
    var q = _reference_queries(source, n_features, "DBSCAN.predict", context)
    var nq = Int(py=q.shape[0])
    var n_core = Int(py=components.shape[0])
    if n_core == 0:
        var empty = dbscan_array(List[Int](length=1, fill=nq), "<i4", context)
        dbscan_empty_labels(Int(py=classical_address(empty)), nq)
        _ = empty  # keep the Python object alive through the native call above
        return empty
    var metric = dbscan_predict_metric(model, context)
    var eps = dbscan_predict_eps(model, context)
    # The old predict connected here (`dbscan_reference_labels`' DBSCANConnection): its entry refusal, per call.
    _density_entry_check(binding, "dbscan_native_api_v1")
    var fields = py_fields(model)
    var held = _dbscan_hold(model, fields, components, binding, metric, eps, context)
    var labels = dbscan_array(List[Int](length=1, fill=nq), "<i4", context)
    var call = MemberCall(held.plan.route, held.state)
    if not resident:
        call.route.flags = call.route.flags & ~DBSCAN_CAP_RESIDENT
    call.x = MemberMatrix(Int(py=classical_address(q)), nq, n_features)
    call.dst = MemberMatrix(Int(py=classical_address(labels)), nq, 1, MEMBER_I32)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = q
        _ = held.keeper
        _ = labels
        raise released_error^
    # In-flight queries pin the held owner (its state and resident core rows)
    # and the admitted queries.
    _ = held.keeper
    _ = q^
    return labels


# ---------------------------------------------------------------- KernelDensity public adapter
# Lane typed-core-L4 wave 5: KernelDensity's public fit, score_samples and score are ADAPTERS over the density
# member, kind 0 (dbscan/density_member.mojo `_kde_fit`, `_kde_scores_rows`: core/kde_native_api.mojo
# `KDENativeDriver` prepare / query / resident query, the requests of neighbors/neighbors_kde_run.mojo, the
# entries the deleted door ran). UNPACK is the old door's `_kde_fit` / `_kde_scores` read for read
# (bindings/kde_public_native_pack.mojo, deleted): the fit keeps its one owned, frozen snapshot `_x` (and `_w`)
# exactly as before, and the member BORROWS them (no copy); the member tests a host-route query where the door
# did (MEMBER_X_UNTESTED: one parallel scan) and skips the weights scan the door's admission made
# (MEMBER_WEIGHTS_TESTED). The plan (route, entry) is resolved once per estimator and held; the resident fit
# (KDE_CAP_RESIDENT images) is the held state's, uploaded at its first query and released with it.
# THE VIEW HOLD: key = the density binding the lifecycle hands in. Views: `_x` and `_w` (or MEMBER_HELD_NO_ARRAY)
# by address, both PINNED by the owner (with the arrays the state borrows) so no freed address can be reused
# while the record holds the owner. Words: the NEW words (`_kde_words`: bandwidth, the kernel and metric codes,
# an unknown name's text), read per query as the old door read bandwidth, kernel and metric per query. A miss
# (load, unpickle, clone, an assigned `_x` / `_w`, a set_params) re-borrows the fields in a new state (FIT: no
# copy, no scan, as the old door read them by address), after the old door's revalidation on a resident image.


def _kde_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without one: a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _kde_public_plan(model: PythonObject, binding: PythonObject, context: PythonObject,
    mut pins: PythonObject, check_entry: Bool) raises -> MemberPlan:
    """The member plan of this estimator's binding: the held one (a refit or a re-borrow resolves nothing), else
    resolved ONCE here (`_kde_route` with no store, as the old door connected, then the member entry). `pins`:
    the route's (an owner keeps (route pins, `_x`, x, `_w`, w)). `check_entry`: a held plan still reads the
    binding's compiled factory entry (`_density_entry_check`), where the old fit connected; False where the
    caller already read it."""
    var prior = member_held_route_plan(model, binding, context)
    if prior.published:
        if check_entry:
            _density_entry_check(binding, "kde_native_api_v1")
        var kept = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        var route_pins = kept[0]  # a local, not a return-position subscript (part 6, the tail-call rule)
        pins = route_pins
        var moved = MemberPlan()
        swap(moved, prior.plan)  # moved out of the view: no second copy (SHR-B)
        return moved^
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_DENSITY
    plan.kind = _KIND_KDE
    plan.route = _kde_route(binding, False, pins)
    plan.member = member_resolve_family(MEMBER_FAMILY_DENSITY, plan.route)
    return plan^


def _kde_borrow_keep(model: PythonObject, binding: PythonObject, context: PythonObject, pins: PythonObject,
    mut plan: MemberPlan, x_field: PythonObject, x: PythonObject, w_field: PythonObject,
    w: PythonObject) raises -> PythonObject:
    """NEW + FIT a state that BORROWS the float32 rows `x` and weights `w` (MEMBER_WEIGHTS_TESTED: no second
    weights scan), then hand it to the held owner (one record write), keyed on the FIELDS `_x` / `_w`. Returns
    the owner. `plan.params` (the NEW words) MOVE into the owner's hold words: the member read them at NEW only,
    so the kept plan holds none and a query's hold hit copies no parameter list (wave 7 round 1, lane R1-CLU)."""
    var n = Int(py=x.shape[0])
    var d = Int(py=x.shape[1])
    var call = member_new(plan)
    try:
        call.x = MemberMatrix(Int(py=classical_address(x)), n, d)
        if w is not None:
            call.weights = MemberMatrix(Int(py=classical_address(w)), n, 1)
            call.flags = MEMBER_WEIGHTS_TESTED
        with GILReleased(Python()):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    var words = List[Float64]()
    swap(words, plan.params)
    var kept = Python.tuple(pins, x_field, x, w_field, w)
    # THE OBJECT KEY, case (b) (wave 6, audit lane A4; bindings/member_held_view_door.mojo): the fields `_x` and
    # `_w` are kept as they are, keyed on their data address AND identity; the owner PINS both (`kept`), so
    # neither identity can be reused while the record holds it. No `_w`: (MEMBER_HELD_NO_ARRAY, None).
    var owner = _held_keep_or_free(model, binding, context, kept, plan, call.state, words^)
    var keys = List[Int](capacity=4)
    member_held_key(keys, x_field, _kde_field_address(x_field))
    member_held_key(keys, w_field, _kde_field_address(w_field) if w_field is not None else MEMBER_HELD_NO_ARRAY)
    member_held_view_identify(owner, keys, List[Int]())
    return owner


def kde_public_fit(model: PythonObject, args: PythonObject, context: PythonObject) raises:
    """`KernelDensity.fit(X, y=None, sample_weight=None)`: the old `_kde_fit` read for read (validation, the
    release of a resident cache, X's dense admission and `input_copied_`, the route (held, or resolved once
    where the old door connected), the owned finite snapshot of a borrowed X, `_x` frozen, n_features_in_,
    n_samples_fit_, the weights' admission and their snapshot, `_w`), then a NEW member state that borrows
    `_x` and `_w`, held. args: (binding, X, sample_weight)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    var binding = args[0]
    _kde_validate(fields, context)
    _kde_release(fields)
    lifecycle_admit_fields(fields)
    var dense = _kde_dense(args[1], context)
    var x = dense.array
    py_setitem(fields, "input_copied_", PythonObject(dense.copied))
    var pins = PythonObject(None)
    var plan = _kde_public_plan(model, binding, context, pins, True)
    var immutable = kde_immutable_capable(plan.route.flags)
    if not dense.copied:
        # The caller's own float32 buffer: the one owned snapshot, with the fit's finite test in the same pass.
        x = _kde_copy_finite(x, context)
    if immutable:
        py_setitem(fields, "input_copied_", PythonObject(True))
    _ = fitted_freeze(x, context)
    py_setitem(fields, "_x", x)
    py_setitem(fields, "n_features_in_", x.shape[1])
    py_setitem(fields, "n_samples_fit_", x.shape[0])
    var sample_weight = args[2]
    var w = PythonObject(None)
    if sample_weight is not None:
        # scikit-learn's _check_sample_weight (shape, finite, >= 0, not all zero, its wording).
        var w_pin = ArrayPin()
        var w_meta = admit_family_weights(sample_weight, Int(py=x.shape[0]), False, context, w_pin)
        w = w_pin.keep
        var bt = builtin_types()
        var filled = py_type(sample_weight) is bt[].t_int or py_type(sample_weight) is bt[].t_float
        if not w_meta.copied and not filled:
            w = _kde_copy(w, context)
        _ = fitted_freeze(w, context)
        py_setitem(fields, "_w", w)
    else:
        py_setitem(fields, "_w", PythonObject(None))
    plan.params = _kde_words(fields)
    _ = _kde_borrow_keep(model, binding, context, pins, plan, x, x, w, w)


def _kde_hold(model: PythonObject, fields: PythonObject, binding: PythonObject, context: PythonObject,
    x_field: PythonObject, w_field: PythonObject, var words: List[Float64]) raises -> MemberHeldView:
    """THE VIEW HOLD of a query (see the section notes). A miss revalidates on a resident image (the old
    door's changed-key rule), admits `_x` / `_w` as float32 (no finite test: the old door read them by
    address), and re-borrows them in a new held state."""
    var keys = List[Int](capacity=4)
    member_held_key(keys, x_field, _kde_field_address(x_field))
    member_held_key(keys, w_field, _kde_field_address(w_field) if w_field is not None else MEMBER_HELD_NO_ARRAY)
    var held = member_held_object_view(model, binding, context, keys, words)
    if held.published:
        return held^
    var pins = PythonObject(None)
    var plan = _kde_public_plan(model, binding, context, pins, False)
    if kde_resident_capable(plan.route.flags):
        _kde_validate(fields, context)
    var x = admit_family(x_field, 2, "_x", context).array
    var w = PythonObject(None)
    if w_field is not None:
        w = admit_family(w_field, 1, "_w", context).array
    plan.params = words^
    held.keeper = _kde_borrow_keep(model, binding, context, pins, plan, x_field, x, w_field, w)
    held.state = held.keeper.downcast_value_ptr[MemberHeldOwner]()[].state
    held.plan = plan^
    held.published = True
    return held^


def kde_public_scores(model: PythonObject, args: PythonObject, want_total: Bool,
    context: PythonObject) raises -> PythonObject:
    """`KernelDensity.score_samples(X)` (float32 log densities) or, with `want_total`, `score(X)` (their sum,
    folded by the entry): the old `_kde_scores` read for read (fitted check, the sparse query's densification,
    the width refusal, `_w`, a str bandwidth's revalidation), the hold, one member call with the GIL released
    (the resident query and its status word, or the host route's query scan and query). args: (binding, X)."""
    classical_connect_numpy(context)
    var fields = py_fields(model)
    lifecycle_admit_fields(fields)
    var binding = args[0]
    if not py_contains(fields, PythonObject("_x")):
        kde_refuse_unfitted()
    var q = args[1]
    if host_sparse_format(q).byte_length() > 0:
        var dense = _kde_dense(q, context)
        q = dense.array
    var features = family_field(fields, "n_features_in_")
    if not decomp_equal_admitted(q.shape[1], features):
        kde_refuse_features(family_str(q.shape[1]), _kde_text(features, context))
    var rows = Int(py=q.shape[0])
    var dst = PythonObject(None)
    if not want_total:
        dst = kde_array(List[Int](length=1, fill=rows), context)
    var w_field = family_field(fields, "_w")
    # The old door connected here (`KDEConnection` after the `_w` read): its entry refusal, per call.
    _density_entry_check(binding, "kde_native_api_v1")
    # A str bandwidth ('scott') revalidates on every route (the old `_kde_handle`): its refusal, here.
    if family_is_str(family_field(fields, "bandwidth")):
        _kde_validate(fields, context)
    var held = _kde_hold(model, fields, binding, context, family_field(fields, "_x"), w_field, _kde_words(fields))
    var call = MemberCall(held.plan.route, held.state)
    call.x = MemberMatrix(Int(py=classical_address(q)), rows, Int(py=q.shape[1]))
    call.flags = MEMBER_X_UNTESTED
    if not want_total:
        call.dst = MemberMatrix(Int(py=classical_address(dst)), rows, 1)
    try:
        with GILReleased(Python()):
            _ = member_call(held.plan.member, MEMBER_OP_SCORE if want_total else MEMBER_OP_SCORE_SAMPLES, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = q
        _ = dst
        _ = held
        raise released_error^
    _ = held.keeper  # the held owner (its state, the borrowed rows and the resident fit) through the call above
    _ = q
    if want_total:
        return PythonObject(call.value)
    return dst
