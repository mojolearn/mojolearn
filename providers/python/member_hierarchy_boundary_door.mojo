# SPDX-License-Identifier: Apache-2.0
"""The member boundary of the Hierarchy family (AgglomerativeClustering, kind
0; `_mojolearn_member = (MEMBER_FAMILY_HIERARCHY, 0)` on the class). Recipe:
MEMBER-ABI-V2.md; RUN: core/hierarchy_member.mojo.

Every setting the class's fit admits is a member (lane mf-clu6): both of
its numerical owners, the solver route and the x_cluster tree route (every
linkage and metric, a connectivity matrix, distance_threshold,
compute_distances), with prediction_data either way. A connectivity matrix
is read once here (dense or sparse, as `hierarchy_connectivity` reads it);
its refusals, a callable's included, are raised by the RUN at fit in
`_agglo_x`'s order.

  * `hierarchy_member_admit` (UNPACK, once per member): the class's own
    validation (`_agglo_validate`, bindings/cfb_agglo_door.mojo) over the
    instance's parameters, its prediction_data refusal, the estimators
    binding through the estimator's own binding route (the DBSCAN
    labeled-reference entry -> `route.entry`, its capability word ->
    `route.flags`), then on the solver route `_fast_mst`'s environment read
    and the solver binding (the process default mode) -> `route.second`, on
    the tree route the x_cluster binding -> `route.third` and, for cosine,
    the x_neighbors binding -> `route.fourth` (the estimator's mode, as
    `cfb_agglo_operation` selects them).
  * `hierarchy_member_pack` (PACK): what `_agglo_fit` and `_agglo_legacy` or
    `_agglo_x` publish, in that route's order (input_copied_ False: the
    member never copies X; _connectivity, _compute_distances, labels_,
    children_, n_clusters_, n_leaves_, n_boruvka_rounds_,
    n_connected_components_ and its warning, distances_ published or
    removed, n_features_in_, _fit_X or None) through the same publication
    helper (the resident reference rows are the member state's).
  * `agglo_public_fit` / `agglo_public_predict`: the class's public fit and
    predict as an adapter over this member with THE VIEW HOLD (lane
    typed-core-L4 wave 4d; bottom of this file).
  * `hierarchy_member_state` (UNPACK): a member state from a fitted model.

SERIAL BY NATURE: one member's admission or publication (a few attribute
reads and block copies); a caller runs its members in parallel.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.admitted_family_door import admit_family
from bindings.agglo_native_boundary_door import (
    AggloSolverConnection, AggloClusterConnection, AggloZeroRowsConnection, agglo_array, agglo_publish,
    agglo_integer_admitted, agglo_float_admitted,
)
from bindings.cluster_keys_unpack import cluster_keys
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze, fitted_is_freezable
from bindings.host_sparse_native_door import host_sparse_format, _sparse_fields
from bindings.admitted_family_door import admit_family_meta
from bindings.metrics_native_support_door import metric_warn
from bindings.native_owner_lifetime_door import native_release_admit
from bindings.py_balanced import py_item
from cluster.cfb_agglo_run import agglo_checks_zero_rows, agglo_warns_components, agglo_publishes_distances
from core.agglo_native_state import AggloOptions
from core.cluster_member_words import member_words_append_f32, member_words_append_text
from hierarchy.cluster_descriptor_schema import HIERARCHY_CLUSTER_OPERATIONS
from providers.python.array_metadata_pyapi_door import ArrayPin
from providers.python.hierarchy_connectivity_pyapi_door import hierarchy_connectivity
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit
from x_neighbors.descriptor_schema import XN_OPERATION_COUNT
from bindings.cfb_agglo_validate_unpack import _agglo_validate, _fast_mst
from bindings.classical_arrays_door import classical_address, classical_c_bytes, classical_is_array
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.cluster_fit_public_native_unpack import _attr
from bindings.dbscan_native_boundary_unpack import DBSCANConnection
from bindings.member_owner_unpack import MemberOwner, member_host_only
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_get, py_fields, py_type
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from core.dbscan_native_api import DBSCAN_MODE, DBSCAN_VENDOR, DBSCAN_NATIVE_COUNT
from core.device_route import DeviceRoute, DEVICE_CPU, DEVICE_GPU
from core.entry_table import EntryRef, entry_ref_word
from core.hostptr import f32_ptr
from core.member_abi import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_new, member_free,
    MEMBER_OP_EXPORT, MEMBER_OP_IMPORT, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY, MEMBER_IMPORT_DONE,
    MEMBER_F64, MEMBER_I32,
)
from hierarchy.solver_descriptor_schema import HIERARCHY_SOLVER_OPERATIONS
from providers.python.compiled_binding_snapshot_pyapi_door import CompiledBindingSnapshot
from providers.python.estimator_binding_pyapi_door import estimator_binding_host, estimator_binding_routed
from providers.python.host_estimator_binding_pyapi_door import estimator_member_binding
from providers.python.hierarchy_settings_pyapi_unpack import AggloSettings

from std.python._cpython import GILReleased, PyObjectPtr
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, PENDING_PYTHON_ERROR
from bindings.member_family_view_pack import member_family_view
from bindings.member_held_owner_unpack import MemberHeldOwner
from bindings.member_held_view_door import (
    MemberHeldView, member_held_route_plan, MEMBER_HELD_NO_ARRAY, member_held_key, member_held_object_keep,
    member_held_view_identify, member_held_object_view,
)
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.classical_validate_unpack import classical_view
from bindings.py_scalars import builtin_types
from cluster.cfb_agglo_run import (
    agglo_check_reference_width, agglo_check_label_rank, agglo_check_label_words,
)
from core.agglo_native_state import AGGLO_PAIRWISE_MAX_ROWS, agglo_linkage_code
from core.dbscan_native_api import DBSCAN_CAP_RESIDENT
from core.member_abi import (
    member_resolve_family, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_CONN_BORROWED, MEMBER_REFS_LENT,
)
from core.member_families import MEMBER_FAMILY_HIERARCHY
from providers.python.array_metadata_pyapi_door import ArrayMetadata, array_metadata_once, array_shape_once
from providers.python.hierarchy_connectivity_pyapi_door import HierarchyConnectivity

from bindings.cluster_native_door import _reference_queries
from bindings.classical_pandas_door import classical_admit_value
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.agglo_native_boundary_door import agglo_scalar_repr, agglo_hash_admitted
from core.agglo_native_state import agglo_metric_code
from bindings.native_loaded_module_door import NativeModules
from bindings.perf2_shared_fitted_field_pack import native_fitted_get

comptime _KIND_AGGLO = 0
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]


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


def _connectivity_words(source: PythonObject, context: PythonObject, mut words: List[Float64]) raises:
    """`hierarchy_connectivity`'s reads of a connectivity matrix, once, at
    UNPACK: its side, float32 words, edge count and edge mode are appended
    to `words` (NEW words 12-16 and the data behind them). X's row count is
    not known here, so the matrix's own side stands in for it; the shape
    check against X and any refusal its admission raised (a callable
    included: the class never calls one, its admission refuses it) are made
    at fit, where `_agglo_x` makes them (core/hierarchy_member.mojo)."""
    var side = 0
    var count = 0
    var edges = 0
    var mode = 0
    var refusal = String("")
    var data = List[Float64]()
    var nk = cluster_keys()
    try:
        var format = host_sparse_format(source)
        if format.byte_length() == 0:
            # The dense branch, as `hierarchy_connectivity` reads it.
            var pin = ArrayPin()
            var snapshot = admit_family_meta(source, 2, "connectivity", context, pin)
            side = snapshot.shape[0] if snapshot.shape[0] == snapshot.shape[1] else -1
            if side > 0:
                count = snapshot.count
                edges = snapshot.count
                mode = 1
                member_words_append_f32(data, snapshot.source.addr, count)
            _ = pin.keep
            _ = pin.owner
        else:
            # A sparse matrix's shape is read before its storage; a square
            # one is converted with its own side as the row count.
            var hint = 0
            try:
                var shape = py_item(_sparse_fields(source), nk[].k__shape)
                var first = Int(py=shape[0])
                hint = first if first == Int(py=shape[1]) else -1
            except:
                hint = 0
            if hint < 0:
                side = -1
            else:
                var aux = hierarchy_connectivity(source, hint, context)
                side = hint
                count = aux.count
                edges = aux.edges
                mode = aux.mode
                member_words_append_f32(data, aux.address, count)
                _ = aux^
    except error:
        refusal = String(error)
        side = 0
        count = 0
        edges = 0
        mode = 0
        data = List[Float64]()
    words.append(Float64(side))
    words.append(Float64(count))
    words.append(Float64(edges))
    words.append(Float64(mode))
    words.append(Float64(refusal.byte_length()))
    words.extend(data^)
    member_words_append_text(words, refusal)


def _agglo_fit_entries(mut route: DeviceRoute, options: AggloOptions, solver_binding: PythonObject,
    cluster_binding: PythonObject, neighbors_binding: PythonObject) raises -> PythonObject:
    """The fit entries of the route the class's predicate picks (split
    unchanged out of `hierarchy_member_admit`, lane typed-core-L4 wave 4d,
    so the public adapter builds the same route from the bindings its door
    resolved): the solver route's `hierarchy_solver_native_api_v1` entry in
    `route.second`, else the x_cluster entry in `route.third` and, for
    cosine, the x_neighbors entry in `route.fourth` (`neighbors_binding`
    already admitted). `route.mode` / `route.vendor` are the estimators
    image's. Returns the four pins (bindings and providers) of those entries."""
    var mode = route.mode
    var vendor = route.vendor
    route.has_second = False
    route.has_third = False
    route.has_fourth = False
    var pin_a = PythonObject(None)
    var pin_b = PythonObject(None)
    var pin_c = PythonObject(None)
    var pin_d = PythonObject(None)
    if options.solver_route():
        var solver = AggloSolverConnection(solver_binding)
        var solver_mode = solver.provider.downcast_value_ptr[CompiledBindingSnapshot]()[].mode
        route.second = EntryRef(solver.driver.entry, entry_ref_word(solver_mode, vendor, HIERARCHY_SOLVER_OPERATIONS))
        route.has_second = True
        pin_a = solver_binding
        pin_b = solver.provider
    else:
        var cluster = AggloClusterConnection(cluster_binding)
        var cluster_mode = cluster.provider.downcast_value_ptr[CompiledBindingSnapshot]()[].mode
        route.third = EntryRef(cluster.driver.entry, entry_ref_word(cluster_mode, vendor, HIERARCHY_CLUSTER_OPERATIONS))
        route.has_third = True
        pin_a = cluster_binding
        pin_b = cluster.provider
        if agglo_checks_zero_rows(options.metric):
            var neighbors = AggloZeroRowsConnection(neighbors_binding)
            route.fourth = EntryRef(neighbors.driver.native.entry, entry_ref_word(mode, vendor, XN_OPERATION_COUNT))
            route.has_fourth = True
            pin_c = neighbors_binding
            pin_d = neighbors.provider
    return Python.tuple(pin_a, pin_b, pin_c, pin_d)


def hierarchy_member_admit(model: PythonObject, fields: PythonObject, kind: Int, context: PythonObject,
    b: PythonObject, mut owner: MemberOwner) raises -> Bool:
    """UNPACK: fill `owner.plan.route`, `owner.plan.params` and `owner.pins`
    from the unfitted estimator. Every setting the class's fit admits is a
    member (lane mf-clu6): the answer is True or the class's own refusal."""
    if kind != _KIND_AGGLO:
        # Only kind 0 is marked (python/mojolearn/_hierarchy_impl.py); any
        # other mark is the member's own NEW refusal, raised here.
        raise Error("member ABI: hierarchy member kind " + String(kind) + " is not published")
    classical_connect_numpy(context)
    var connectivity = _attr(model, "connectivity")
    var settings = AggloSettings(_attr(model, "numeric_mode"), _attr(model, "n_clusters"), _attr(model, "metric"),
        connectivity, _attr(model, "linkage"), _attr(model, "c"), _attr(model, "memory"),
        _attr(model, "compute_full_tree"), _attr(model, "distance_threshold"), _attr(model, "compute_distances"),
        _attr(model, "prediction_data"))
    var options = _agglo_validate(settings, context)
    var builtins = native_loaded_module("builtins")
    if py_type(settings.prediction_data) is not builtins.bool:
        raise Error("TypeError: mojolearn AgglomerativeClustering: prediction_data must be a bool, got "
            + String(py_type(settings.prediction_data).__name__))
    options.prediction_data = Bool(py=settings.prediction_data)
    var solver_route = options.solver_route()
    var has_clusters = settings.n_clusters is not None
    var clusters = agglo_integer_admitted(settings.n_clusters) if has_clusters else 0
    var threshold = agglo_float_admitted(settings.distance_threshold) if options.has_threshold else Float64(0)
    # `_fast_mst` is read on the solver route only, as `_agglo_legacy` reads it.
    var fast = _fast_mst(0) if solver_route else False
    # An explicit Host* class (its own host-only word, lane mf-iterimp3b): the host image its own methods
    # bind (`estimator_member_binding`); any other class: the estimator's binding route, as before.
    var binding = estimator_member_binding(model, "_mojolearn_density", context)
    var connection = DBSCANConnection(binding)
    var mode = connection.driver.metadata(DBSCAN_MODE)
    var vendor = connection.driver.metadata(DBSCAN_VENDOR) - 1
    if vendor < 0:
        raise Error("ImportError: mojolearn: the estimators binding names no vendor")
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(connection.driver.entry, entry_ref_word(mode, vendor, DBSCAN_NATIVE_COUNT))
    route.flags = connection.capabilities
    var host_only = member_host_only(model)
    var solver_binding = PythonObject(None)
    var cluster_binding = PythonObject(None)
    var neighbors_binding = PythonObject(None)
    if solver_route:
        # The solver keeps the process default mode it always ran in (requested None). An explicit Host*
        # class (lane mf-iterimp3b): the CPU identical solver beside its host estimators image, never the
        # device one (the route's vendor word above is the host image's).
        # lane binding-split-1: the linkage binding (the solver binding's entries until then).
        solver_binding = (estimator_binding_host(model, "_mojolearn_linkage", context) if host_only
                          else estimator_binding_routed(model, PythonObject(None), "_mojolearn_linkage", context))
    else:
        # The x_cluster tree route (`_agglo_x`): the estimator's x_cluster image in its numeric mode, and
        # for cosine its x_neighbors image (the zero-row test), as `cfb_agglo_operation` selects them.
        cluster_binding = (estimator_binding_host(model, "_mojolearn_x_cluster", context) if host_only
                           else estimator_binding_routed(model, settings.numeric_mode, "_mojolearn_x_cluster",
                               context))
        if agglo_checks_zero_rows(options.metric):
            neighbors_binding = xn_admit(estimator_binding_host(model, "_mojolearn_x_neighbors", context)
                if host_only else estimator_binding_routed(model, settings.numeric_mode, "_mojolearn_x_neighbors",
                    context))
    var tail = _agglo_fit_entries(route, options, solver_binding, cluster_binding, neighbors_binding)
    owner.plan.route = route
    var words: List[Float64] = [Float64(_KIND_AGGLO), Float64(clusters), 1.0 if fast else 0.0,
        Float64(options.linkage), Float64(options.metric), 1.0 if options.constrained else 0.0,
        1.0 if options.has_threshold else 0.0, 1.0 if options.compute_distances else 0.0,
        1.0 if options.prediction_data else 0.0, Float64(options.full_tree), threshold,
        1.0 if has_clusters else 0.0]
    if options.constrained:
        _connectivity_words(connectivity, context, words)
    else:
        var empty: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0]
        words.extend(empty^)
    owner.plan.params = words^
    owner.pins = Python.tuple(binding, connection.provider, tail[0], tail[1], tail[2], tail[3])
    return True


def _options(plan: MemberPlan) -> AggloOptions:
    """The class's settings as NEW words 3-9 carry them."""
    return AggloOptions(Int(plan.params[3]), Int(plan.params[4]), plan.params[5] != 0.0, plan.params[6] != 0.0,
        plan.params[7] != 0.0, plan.params[8] != 0.0, Int(plan.params[9]))


def _export(plan: MemberPlan, mut call: MemberCall, block: Int, flags: Int = 0) raises:
    call.block = block
    call.flags = flags
    _ = member_call(plan.member, MEMBER_OP_EXPORT, call)


def _i32_array(view: MemberMatrix, var shape: List[Int], context: PythonObject) raises -> PythonObject:
    var count = view.rows * view.cols
    var array = agglo_array(shape, "<i4", context)
    if count > 0:
        unsafe_memcpy(dest=_I32P(unsafe_from_address=Int(py=classical_address(array))),
            src=_I32P(unsafe_from_address=view.data), count=count)
    return array


def hierarchy_member_pack(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, state: Int) raises:
    """PACK: write the fitted attributes of state `state` into `model`, as
    the class's fit publishes them on the route it took (`_agglo_fit`, then
    `_agglo_legacy` or `_agglo_x`: same names, dtypes, shapes and order)."""
    classical_connect_numpy(context)
    var model_fields = py_fields(model)
    lifecycle_admit_fields(model_fields)
    var options = _options(plan)
    var call = MemberCall(plan.route, state)
    _export(plan, call, MEMBER_BLOCK_SCALARS)
    var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
    var clusters = Int(scalars[0])
    var rounds = Int(scalars[1])
    var components = Int(scalars[2])
    _export(plan, call, MEMBER_BLOCK_FAMILY)
    var n = call.dst.cols
    var labels = _i32_array(call.dst, List[Int](length=1, fill=n), context)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 1)
    var children_shape: List[Int] = [call.dst.rows, 2]
    var children = _i32_array(call.dst, children_shape^, context)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 2)
    var d = call.dst.cols
    var fit_x = PythonObject(None)
    if call.dst.rows > 0:
        var shape: List[Int] = [n, d]
        fit_x = agglo_array(shape, "<f4", context)
        if n * d > 0:
            unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(fit_x))), src=f32_ptr(call.dst.data), count=n * d)
    _export(plan, call, MEMBER_BLOCK_FAMILY + 3)
    var merges = call.dst.cols
    var distances = agglo_array(List[Int](length=1, fill=merges), "<f4", context)
    if merges > 0:
        unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(distances))), src=f32_ptr(call.dst.data), count=merges)
    var connectivity = _attr(model, "connectivity")
    agglo_publish(model_fields, "input_copied_", PythonObject(False), context)
    agglo_publish(model_fields, "_connectivity",
        PythonObject("pairwise") if connectivity is None else connectivity, context)
    agglo_publish(model_fields, "_compute_distances", PythonObject(options.compute_distances), context)
    if options.solver_route():
        agglo_publish(model_fields, "labels_", labels, context)
        agglo_publish(model_fields, "children_", children, context)
        agglo_publish(model_fields, "n_clusters_", PythonObject(clusters), context)
        agglo_publish(model_fields, "n_leaves_", PythonObject(n), context)
        agglo_publish(model_fields, "n_boruvka_rounds_", PythonObject(rounds), context)
        agglo_publish(model_fields, "n_connected_components_", PythonObject(components), context)
        agglo_publish(model_fields, "n_features_in_", PythonObject(d), context)
        agglo_publish(model_fields, "_fit_X", fit_x, context)
        return
    # `_agglo_x`'s publications, in its order.
    agglo_publish(model_fields, "children_", children, context)
    agglo_publish(model_fields, "n_leaves_", PythonObject(n), context)
    agglo_publish(model_fields, "n_connected_components_", PythonObject(components), context)
    if agglo_warns_components(options.constrained, components):
        metric_warn("the number of connected components of the connectivity matrix is " + String(components)
                    + " > 1. Completing it to avoid stopping the tree early.",
                    native_loaded_module("builtins").UserWarning, context)
    if agglo_publishes_distances(options):
        agglo_publish(model_fields, "distances_", distances, context)
    else:
        var nk = cluster_keys()
        lifecycle_admit_fields(model_fields)
        native_release_admit(py_get(model_fields, nk[].k_distances_), context)
        _ = py_call(model_fields.pop, PythonObject("distances_"), PythonObject(None))
    agglo_publish(model_fields, "n_clusters_", PythonObject(clusters), context)
    agglo_publish(model_fields, "labels_", labels, context)
    agglo_publish(model_fields, "n_boruvka_rounds_", PythonObject(rounds), context)
    agglo_publish(model_fields, "n_features_in_", PythonObject(d), context)
    agglo_publish(model_fields, "_fit_X", fit_x, context)


def hierarchy_member_state(model: PythonObject, fields: PythonObject, context: PythonObject, b: PythonObject,
    plan: MemberPlan, query: Bool = False) raises -> Int:
    """UNPACK: a new member state holding the reference rows (`_fit_X`),
    labels_, children_ and the fitted scalars of a fitted model. The caller
    frees it (`member_free`). `query` (the public predict's hold miss): a
    children_ that has no C-order bytes is not imported and a scalar that is
    not a number imports as 0.0, instead of a refusal: the old predict read
    neither (wave 6 audit AN)."""
    var lent = PythonObject(None)
    return _hierarchy_state(model, fields, context, plan, query, False, lent)


def _hierarchy_state(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    query: Bool, lend: Bool, mut lent: PythonObject) raises -> Int:
    """`hierarchy_member_state`. `lend` (the public predict's hold miss, lane SAVE-F, w7b F4): the admitted
    reference rows (`_fit_X` itself when it is C-order float32, else the admission's cast copy) are LENT to the
    state (IMPORT with MEMBER_REFS_LENT: no copy, as the fit lends its cast X) and returned in `lent` for the
    caller's held owner to pin for the state's life; the old predict read `_fit_X` by address on every call.
    The META import (`lend` False) copies, as before."""
    classical_connect_numpy(context)
    var source = py_get(fields, PythonObject("_fit_X"), PythonObject(None))
    var label_source = py_get(fields, PythonObject("labels_"), PythonObject(None))
    if source is None or label_source is None:
        raise Error("mojolearn AgglomerativeClustering.predict: prediction data was not stored. Fit with"
            + " AgglomerativeClustering(prediction_data=True)")
    var refs = admit_family(source, 2, "fitted reference rows", context).array
    var n = Int(py=refs.shape[0])
    var d = Int(py=refs.shape[1])
    # The int32 vectors' raw C-order words, as the class's predict hands them over.
    var labels = classical_c_bytes(label_source, "labels_", context)
    var child_source = py_get(fields, PythonObject("children_"), PythonObject(None))
    var children = PythonObject(None)
    var merges = 0
    if child_source is not None:
        if query:
            # f2ed0dbf1e bindings/cfb_agglo_door.mojo `_agglo_predict` :306-333 read _fit_X and labels_ only;
            # the import's re-point (`_agglo_pack_views`, fit False) publishes no children_ view either.
            try:
                children = classical_c_bytes(child_source, "children_", context)
                merges = len(children) // 8
            except:
                children = PythonObject(None)
                merges = 0
        else:
            children = classical_c_bytes(child_source, "children_", context)
            merges = len(children) // 8
    var names: List[String] = ["n_clusters_", "n_boruvka_rounds_", "n_connected_components_"]
    var scalars = List[Float64](length=3, fill=0.0)
    for i in range(3):  # driver-loop: three fitted scalar attributes
        var value = py_get(fields, PythonObject(names[i]), PythonObject(None))
        if value is not None:
            if query:
                try:
                    scalars[i] = Float64(py=value)
                except:
                    scalars[i] = 0.0
            else:
                scalars[i] = Float64(py=value)
    var call = member_new(plan)
    try:
        call.block = MEMBER_BLOCK_FAMILY + 2
        call.x = MemberMatrix(Int(py=classical_address(refs)) if n * d > 0 else 0, n, d)
        # Lent only when `_fit_X` is an exact mojolearn Array that is no held owner's view (`_pin` None: a loaded,
        # unpickled or cast Array): a previous state's view stays copied, so its owner is not kept alive.
        var lending = lend and n * d > 0 and classical_is_array(refs, context) and refs._pin is None
        call.flags = MEMBER_REFS_LENT if lending else 0
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.flags = 0
        if lending:
            lent = refs
        call.block = MEMBER_BLOCK_FAMILY
        call.x = MemberMatrix(native_buffer_address(labels) if n > 0 else 0, 1 if n > 0 else 0, n, MEMBER_I32)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        if merges > 0:
            call.block = MEMBER_BLOCK_FAMILY + 1
            call.x = MemberMatrix(native_buffer_address(children), merges, 2, MEMBER_I32)
            _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        call.block = MEMBER_BLOCK_SCALARS
        call.x = MemberMatrix(Int(scalars.unsafe_ptr()), 1, 3, MEMBER_F64)
        call.flags = MEMBER_IMPORT_DONE
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
    except error:
        member_free(plan, call)
        raise error
    _ = refs
    _ = source
    _ = labels
    _ = label_source
    _ = children
    _ = child_source
    _ = len(scalars)
    return call.state


# ------------------------------------------------------------ THE PUBLIC ADAPTER
# (lane typed-core-L4 wave 4d) AgglomerativeClustering's public fit and
# predict over this member with THE VIEW HOLD (bindings/member_held_view_door.mojo):
# the door (bindings/cfb_agglo_door.mojo) admits as before and hands over;
# the member state owns labels_, children_, distances_ and the reference
# rows, and the public fields are views of its blocks (no copy at fit: the
# old door allocated and filled fresh arrays and copied `_fit_X`). Writable
# views, as the old fields were writable: an in-place write reaches the
# state, as the old per-call reads did.


def _agglo_field_address(value: PythonObject) -> Int:
    """The data address of a fitted array field, -1 for anything without one
    (None included): a miss, never a refusal here."""
    if value is None:
        return -1
    try:
        return Int(py=classical_address(value))
    except:
        return -1


def _agglo_head_route(estimators: PythonObject, mut pins: PythonObject) raises -> DeviceRoute:
    """The estimators image's labeled-reference entry as `route.entry`, its
    mode, vendor and capability word, as `hierarchy_member_admit` builds it.
    `pins`: (binding, provider)."""
    var connection = DBSCANConnection(estimators)
    var mode = connection.driver.metadata(DBSCAN_MODE)
    var vendor = connection.driver.metadata(DBSCAN_VENDOR) - 1
    if vendor < 0:
        raise Error("ImportError: mojolearn: the estimators binding names no vendor")
    var route = DeviceRoute(DEVICE_CPU if vendor == 0 else DEVICE_GPU)
    route.mode = mode
    route.vendor = vendor
    route.entry = EntryRef(connection.driver.entry, entry_ref_word(mode, vendor, DBSCAN_NATIVE_COUNT))
    route.flags = connection.capabilities
    pins = Python.tuple(estimators, connection.provider)
    return route


def _agglo_public_plan(model: PythonObject, estimators: PythonObject, context: PythonObject,
    mut head: PythonObject) raises -> MemberPlan:
    """The member plan of this estimator's estimators binding: the held one's
    member entry and head route (a refit or an import resolves nothing
    again), else resolved ONCE here. `head`: the head route's pins."""
    var prior = member_held_route_plan(model, estimators, context)
    if prior.published:
        # The held plan whole (its member entry and head route); the caller sets the fit entries and words.
        var held = MemberPlan()
        swap(held, prior.plan)  # moved out of the view: no second copy (SHR-B)
        var pins = prior.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
        head = Python.tuple(pins[0], pins[1])
        return held^
    var plan = MemberPlan()
    plan.family = MEMBER_FAMILY_HIERARCHY
    plan.kind = _KIND_AGGLO
    plan.route = _agglo_head_route(estimators, head)
    plan.member = member_resolve_family(MEMBER_FAMILY_HIERARCHY, plan.route)
    return plan^


def _agglo_view(owner: PythonObject, address: Int, rows: Int, cols: Int, typestr: String,
    context: PythonObject, readonly: Bool = False) raises -> PythonObject:
    """A writable view of a state block (`readonly`: frozen, as the old door's
    `fitted_freeze`), or (no words) a fresh empty array of the same shape, as
    the old door allocated it."""
    var count = rows * (1 if cols == 0 else cols)
    if count == 0:
        var shape = List[Int](length=1, fill=rows) if cols == 0 else List[Int](length=2, fill=0)
        if cols != 0:
            shape[0] = rows
            shape[1] = cols
        var empty = agglo_array(shape, typestr, context)
        if readonly:
            _ = fitted_freeze(empty, context)
        return empty
    return member_family_view(owner, address, rows, cols, typestr, readonly, context)


def _agglo_pack_views(model: PythonObject, fields: PythonObject, context: PythonObject, plan: MemberPlan,
    state: Int, estimators: PythonObject, pins: PythonObject, options: AggloOptions, fit: Bool,
    x_lent: PythonObject) raises -> PythonObject:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record
    write) and publish its blocks as views. `fit`: what `_agglo_legacy` or
    `_agglo_x` published, in that route's order; else (the hold's import)
    labels_ and _fit_X re-pointed to the new state's views. `x_lent`: the fit's
    cast X (the admission's own buffer) or None: its rows are the state's
    reference rows (MEMBER_REFS_LENT, no copy) and the owner pins it, as
    `_fit_copy` reused it; at the hold's import, the admitted `_fit_X` the
    import lent (`_hierarchy_state`). Returns the owner."""
    var call = MemberCall(plan.route, state)
    var clusters = 0
    var rounds = 0
    var components = 0
    var labels_address = 0
    var n = 0
    var children_address = 0
    var merges = 0
    var refs_address = 0
    var ref_rows = 0
    var d = 0
    var distances_address = 0
    var distance_count = 0
    try:
        _export(plan, call, MEMBER_BLOCK_SCALARS)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        clusters = Int(scalars[0])
        rounds = Int(scalars[1])
        components = Int(scalars[2])
        _export(plan, call, MEMBER_BLOCK_FAMILY)
        labels_address = call.dst.data
        n = call.dst.cols
        _export(plan, call, MEMBER_BLOCK_FAMILY + 1)
        children_address = call.dst.data
        merges = call.dst.rows
        # The reference rows, as the old `_fit_copy`: a cast X (the admission's own buffer) is answered as the
        # view, no copy (MEMBER_REFS_LENT); a caller-owned X is copied once by the state here.
        _export(plan, call, MEMBER_BLOCK_FAMILY + 2, MEMBER_REFS_LENT if x_lent is not None else 0)
        refs_address = call.dst.data
        ref_rows = call.dst.rows
        d = call.dst.cols
        _export(plan, call, MEMBER_BLOCK_FAMILY + 3)
        distances_address = call.dst.data
        distance_count = call.dst.cols
    except error:
        member_free(plan, call)
        raise error^
    # No reference rows kept (prediction_data False): the view word MEMBER_HELD_NO_ARRAY, never a data address
    # and never the -1 `_agglo_field_address` answers for an absent or unreadable `_fit_X`, so no field hits a
    # state without rows (an assigned `_fit_X` is admitted and imported, with the old door's refusals).
    # A lent cast X is pinned by the owner for the state's life (it reads those rows); none kept: no pin.
    var kept = pins + Python.tuple(x_lent) if (x_lent is not None and ref_rows > 0) else pins
    # THE OBJECT KEY (wave 6, audit lane A4; bindings/member_held_view_door.mojo): labels_ and _fit_X are keyed
    # on their data address AND the identity of the published view (each view is the field itself: premise 1).
    var owner = _held_keep_or_free(model, estimators, context, kept, plan, state, List[Float64]())
    # A fit that keeps prediction rows on an image with the resident reference set: labels_ and _fit_X read-only
    # from fit on, as the old fit froze them when it minted that set (f2ed0dbf1e
    # bindings/agglo_native_boundary_door.mojo `agglo_reference_owner` :318-338 via `agglo_mint`, called by
    # bindings/cfb_agglo_door.mojo :173 / :274); the member mints it at the first predict (lane FZ: they were
    # never frozen, so a write after that predict left the device copy stale). An import's re-point is frozen
    # by the resident predict that made it (`agglo_public_predict`).
    var frozen = fit and ref_rows > 0 and (plan.route.flags & DBSCAN_CAP_RESIDENT) != 0
    # The hold's import (lane R2-SAVE, round 2): the re-pointed labels_ keeps the read-only flag of the field it
    # replaces (an unpickled model whose resident predict froze the pair holds read-only Arrays; the old predict
    # read them as they were, read-only on every route).
    var labels_frozen = False
    if not fit:
        var prior = py_get(fields, PythonObject("labels_"), PythonObject(None))
        labels_frozen = classical_is_array(prior, context) and Bool(py=prior._readonly)
    var labels = _agglo_view(owner, labels_address, n, 0, "<i4", context, frozen or labels_frozen)
    # The import LENT the admitted `_fit_X` (lane R2-SAVE, round 2): it stays the field itself (or the admission's
    # cast copy: the spectral / Gp form), not a new view over its words, so the resident predict freezes THAT
    # object as the old door froze the loaded `_fit_X` (f2ed0dbf1e agglo_native_boundary_door.mojo
    # `agglo_reference_owner` :331-336), it keeps its own read-only flag, and a reference the user kept to it is
    # the field, as before. Same words, same address key; the owner pins it (`kept` above) and it holds no view
    # of this owner (`_pin` None): no cycle. Not when it is read-only and labels_ is not: `agglo_public_predict`
    # freezes the pair on the one `_fit_X._readonly` read, so that pair takes a writable view (as before).
    var keep_lent = (not fit and x_lent is not None and ref_rows > 0
                     and (labels_frozen or not Bool(py=x_lent._readonly)))
    var fit_x = PythonObject(None)
    if keep_lent:
        fit_x = x_lent
    elif ref_rows > 0:
        fit_x = _agglo_view(owner, refs_address, ref_rows, d, "<f4", context, frozen)
    var keys = List[Int](capacity=4)
    member_held_key(keys, labels, labels_address)
    member_held_key(keys, fit_x, refs_address if ref_rows > 0 else MEMBER_HELD_NO_ARRAY)
    member_held_view_identify(owner, keys, List[Int]())
    if not fit:
        agglo_publish(fields, "labels_", labels, context)
        agglo_publish(fields, "_fit_X", fit_x, context)
        return owner
    var children = _agglo_view(owner, children_address, merges, 2, "<i4", context)
    if options.solver_route():
        agglo_publish(fields, "labels_", labels, context)
        agglo_publish(fields, "children_", children, context)
        agglo_publish(fields, "n_clusters_", PythonObject(clusters), context)
        agglo_publish(fields, "n_leaves_", PythonObject(n), context)
        # -1 on a CPU-only install: the host numerical owner's marker.
        agglo_publish(fields, "n_boruvka_rounds_", PythonObject(rounds), context)
        agglo_publish(fields, "n_connected_components_", PythonObject(components), context)
        agglo_publish(fields, "n_features_in_", PythonObject(d), context)
        agglo_publish(fields, "_fit_X", fit_x, context)
        return owner
    # `_agglo_x`'s publications, in its order.
    agglo_publish(fields, "children_", children, context)
    agglo_publish(fields, "n_leaves_", PythonObject(n), context)
    agglo_publish(fields, "n_connected_components_", PythonObject(components), context)
    if agglo_warns_components(options.constrained, components):
        metric_warn("the number of connected components of the connectivity matrix is " + String(components)
                    + " > 1. Completing it to avoid stopping the tree early.",
                    native_loaded_module("builtins").UserWarning, context)
    if agglo_publishes_distances(options):
        agglo_publish(fields, "distances_", _agglo_view(owner, distances_address, distance_count, 0, "<f4", context),
            context)
    else:
        var nk = cluster_keys()
        lifecycle_admit_fields(fields)
        native_release_admit(py_get(fields, nk[].k_distances_), context)
        _ = py_call(fields.pop, PythonObject("distances_"), PythonObject(None))
    agglo_publish(fields, "n_clusters_", PythonObject(clusters), context)
    agglo_publish(fields, "labels_", labels, context)
    agglo_publish(fields, "n_boruvka_rounds_", PythonObject(rounds), context)
    agglo_publish(fields, "n_features_in_", PythonObject(d), context)
    agglo_publish(fields, "_fit_X", fit_x, context)
    return owner


# = hierarchy/hierarchy_member.mojo AGGLO_DEFER_CLUSTERS / AGGLO_DEFER_THRESHOLD / AGGLO_DEFERRED_MARKER
# (family-local FIT flags; spelled here so this adapter does not import the member module).
comptime _AGGLO_DEFER_CLUSTERS = 1 << 47
comptime _AGGLO_DEFER_THRESHOLD = 1 << 48
comptime _AGGLO_DEFERRED_MARKER = "mojolearn-agglo: the door's deferred parameter refusal"


struct _AggloDeferred(Movable):
    """A refusal of `int(n_clusters)` or `float(distance_threshold)` held until the member reaches the old
    door's admission point. `flag`: which (0: none). A Python exception the admission raised (the stash
    sentinel PYTHON_ERROR_PENDING) is taken out of the shared pending slot into `words` (type, value,
    traceback references, owned here) so a later admission's stash cannot overwrite it; else `text`."""
    var flag: Int
    var text: String
    var words: List[Int]

    def __init__(out self):
        self.flag = 0
        self.text = String("")
        self.words = List[Int]()


def _agglo_pending_release(words: List[Int]):
    """Drop the three owned references of a fetched exception (a held refusal that is never raised)."""
    if len(words) != 3 or (words[0] == 0 and words[1] == 0 and words[2] == 0):
        return
    for i in range(3):  # small-loop(three owned CPython exception references)
        if words[i] != 0:
            # The owned reference adopted and dropped (bindings/arena_owner_door.mojo `arena_unpin`'s form).
            var raw = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=words[i])
            var owned = PythonObject(from_owned=PyObjectPtr(upcast_from=Optional(raw)))
            _ = owned^


def _agglo_defer(error: Error, mut deferred: _AggloDeferred, flag: Int) raises:
    """Hold `error` (the first refusal only; a second one is released: the old door never reached it)."""
    var text = String(error)
    var taken = List[Int]()
    if text == PYTHON_ERROR_PENDING:
        var pending = PENDING_PYTHON_ERROR.get_or_create_ptr()
        taken = pending[].words.copy()
        pending[].words = List[Int](length=3, fill=0)
    if deferred.flag != 0:
        _agglo_pending_release(taken)
        return
    deferred.flag = flag
    deferred.text = text^
    deferred.words = taken^


def _agglo_deferred_drop(mut deferred: _AggloDeferred):
    _agglo_pending_release(deferred.words)
    deferred.words = List[Int]()
    deferred.flag = 0


def _agglo_deferred_error(mut deferred: _AggloDeferred) raises -> Error:
    """The held refusal as the old door raised it: a held Python exception goes back into the shared pending
    slot (whatever another admission stashed there is released first) behind the stash sentinel."""
    if len(deferred.words) == 3:
        var pending = PENDING_PYTHON_ERROR.get_or_create_ptr()
        var previous = pending[].words.copy()
        pending[].words = deferred.words.copy()
        _agglo_pending_release(previous)
        deferred.words = List[Int]()
    deferred.flag = 0
    return Error(deferred.text)


def agglo_public_fit(model: PythonObject, fields: PythonObject, settings: AggloSettings, estimators: PythonObject,
    solver: PythonObject, cluster: PythonObject, neighbors: PythonObject, x_snapshot: ArrayMetadata,
    x_pin: ArrayPin, context: PythonObject) raises:
    """`AgglomerativeClustering.fit(X)` (the door's `_agglo_fit`): its
    validation and first publications in its order, then a NEW member state
    fitted on the borrowed X with the GIL released (the route's checks, the
    solver or the x_cluster tree, in `_agglo_legacy` / `_agglo_x`'s order),
    PACK as views. The four bindings are the ones the door resolved (or a
    parallel plan pinned)."""
    var b = builtin_types()
    var options = _agglo_validate(settings, context)
    var connectivity = PythonObject("pairwise") if settings.connectivity is None else settings.connectivity
    agglo_publish(fields, "_connectivity", connectivity, context)
    agglo_publish(fields, "_compute_distances", PythonObject(options.compute_distances), context)
    var prediction_data = settings.prediction_data
    if py_type(prediction_data) is not b[].t_bool:
        var nk = cluster_keys()
        raise Error("TypeError: mojolearn AgglomerativeClustering: prediction_data must be a "
                    + "bool, got " + String(py_call(py_item(b[].t_type.__dict__, nk[].k___name__).__get__, py_type(prediction_data))))
    options.prediction_data = Bool(py=prediction_data)
    var n = x_snapshot.shape[0]
    var d = x_snapshot.shape[1]
    var solver_route = options.solver_route()
    var has_clusters = settings.n_clusters is not None
    # `_agglo_legacy` reads the platform rule only past the dense bound (the member applies the 64-feature one),
    # in its row check's arguments: before `int(n_clusters)`.
    var fast = solver_route and n > AGGLO_PAIRWISE_MAX_ROWS and _fast_mst(d)
    # THE OLD DOOR'S ORDER (wave 7 round 2, lane R2-CLU): `int(n_clusters)` and `float(distance_threshold)` came
    # after the route's row / precomputed / zero-row checks (and the threshold after the connectivity read), which
    # run in the member. A refusal of either is HELD here (`_AggloDeferred`, a pending Python exception taken out
    # of the shared slot) and the member raises a marker at the old point (AGGLO_DEFER_CLUSTERS /
    # AGGLO_DEFER_THRESHOLD); the except below turns it back into this refusal. A valid fit: no extra work.
    var deferred = _AggloDeferred()
    var clusters = 0
    if has_clusters:
        try:
            clusters = agglo_integer_admitted(settings.n_clusters)
        except error:
            _agglo_defer(error, deferred, _AGGLO_DEFER_CLUSTERS)
    var threshold = Float64(0)
    if options.has_threshold:
        try:
            threshold = agglo_float_admitted(settings.distance_threshold)
        except error:
            # Both refused: `int(n_clusters)` came first; this second refusal is dropped.
            _agglo_defer(error, deferred, _AGGLO_DEFER_THRESHOLD)
    var head = PythonObject(None)
    var plan = MemberPlan()
    var pins = PythonObject(None)
    var aux = HierarchyConnectivity(PythonObject(None), PythonObject(None), 0, 0, -1, 0)
    var refusal = String("")
    try:
        plan = _agglo_public_plan(model, estimators, context, head)
        var tail = _agglo_fit_entries(plan.route, options, solver, cluster, neighbors)
        pins = Python.tuple(head[0], head[1], tail[0], tail[1], tail[2], tail[3])
        var words: List[Float64] = [Float64(_KIND_AGGLO), Float64(clusters), 1.0 if fast else 0.0,
            Float64(options.linkage), Float64(options.metric), 1.0 if options.constrained else 0.0,
            1.0 if options.has_threshold else 0.0, 1.0 if options.compute_distances else 0.0,
            1.0 if options.prediction_data else 0.0, Float64(options.full_tree), threshold,
            1.0 if has_clusters else 0.0]
        # The connectivity matrix is read for this X as `_agglo_x` read it (`hierarchy_connectivity`, dense by
        # pointer) and LENT to the fit (MEMBER_CONN_BORROWED: no copy into the words); its refusal is raised by
        # the member in `_agglo_x`'s place (after the row, zero-row and cluster checks).
        if options.constrained:
            try:
                aux = hierarchy_connectivity(connectivity, n, context)
            except error:
                refusal = String(error)
            var conn: List[Float64] = [Float64(n), 0.0, Float64(aux.edges if refusal.byte_length() == 0 else 0),
                Float64(aux.mode if refusal.byte_length() == 0 else 0), Float64(refusal.byte_length())]
            words.extend(conn^)
            member_words_append_text(words, refusal)
        else:
            var empty: List[Float64] = [0.0, 0.0, 0.0, 0.0, 0.0]
            words.extend(empty^)
        plan.params = words^
    except error:
        # A held refusal is released when something before the fit raises (its references are owned here).
        _agglo_deferred_drop(deferred)
        raise error^
    var call = MemberCall(plan.route)
    try:
        call = member_new(plan)
    except error:
        _agglo_deferred_drop(deferred)
        raise error^
    var py = Python()
    try:
        call.x = MemberMatrix(x_snapshot.source.addr, n, d)
        if options.constrained:
            call.flags = MEMBER_CONN_BORROWED
            if refusal.byte_length() == 0 and aux.count > 0:
                call.y = MemberMatrix(aux.address, 1, aux.count)
        call.flags |= deferred.flag
        with GILReleased(py):
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = pins
        _ = aux
        member_free(plan, call)
        if deferred.flag != 0:
            if String(error) == _AGGLO_DEFERRED_MARKER:
                # The member reached the old door's admission point: its held refusal, as the door raised it.
                var held = _agglo_deferred_error(deferred)
                raise held^
            # Another refusal came first (the old door's order): the held one is released.
            _agglo_deferred_drop(deferred)
        raise error^
    # The borrowed X and connectivity words stay alive through the fit above. (With a held refusal the member
    # always raised its marker above: a held flag never reaches this point.)
    _ = aux^
    _ = x_snapshot
    _ = x_pin.keep
    # `_fit_copy`'s rule: a cast-created X (`x_snapshot.copied`) is the admission's own buffer, lent to the state.
    var x_lent = x_pin.keep if x_snapshot.copied else PythonObject(None)
    _ = _agglo_pack_views(model, fields, context, plan, call.state, estimators, pins, options, True, x_lent)


def _agglo_hold(model: PythonObject, fields: PythonObject, refs_source: PythonObject, estimators: PythonObject,
    metric: Int, query_cols: Int, context: PythonObject) raises -> MemberHeldView:
    """UNPACK of THE VIEW HOLD: the held state while labels_ and _fit_X are
    still its views; else (load, unpickle, clone, an assigned field) the old
    predict's checks of those fields in its words (reference rows, width,
    label rank and words), then the fields imported ONCE into a new state
    (`hierarchy_member_state`), kept, and labels_ / _fit_X re-pointed to its
    views."""
    var nk = cluster_keys()
    var label_source = py_get(fields, nk[].k_labels_)
    var keys = List[Int](capacity=4)
    member_held_key(keys, label_source, _agglo_field_address(label_source))
    member_held_key(keys, refs_source, _agglo_field_address(refs_source))
    var held = member_held_object_view(model, estimators, context, keys, List[Float64]())
    if held.published:
        return held^
    var refs_pin = ArrayPin()
    var refs = admit_family_meta(refs_source, 2, "fitted reference rows", context, refs_pin)
    agglo_check_reference_width(refs.shape[1], query_cols)
    var labels = classical_view(py_item(fields, nk[].k_labels_), context, "labels_")
    var labels_shape = array_shape_once(labels, context)
    agglo_check_label_rank(len(labels_shape))
    var labels_pin = ArrayPin()
    var labels_snapshot = array_metadata_once(labels, labels_shape^, "labels_", context, labels_pin)
    agglo_check_label_words(labels_snapshot.source.kind, labels_snapshot.source.itemsize, labels_snapshot.c_order,
                            labels_snapshot.count, refs.shape[0])
    _ = refs^
    _ = labels_snapshot^
    _ = refs_pin^
    _ = labels_pin^
    var head = PythonObject(None)
    var plan = _agglo_public_plan(model, estimators, context, head)
    # An import reads only the predict words: single linkage (the caller's refusal ran), the metric,
    # prediction_data; the fit-only words are 0.
    var words: List[Float64] = [Float64(_KIND_AGGLO), 0.0, 0.0, Float64(agglo_linkage_code("single")),
        Float64(metric), 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    plan.params = words^
    # The reference rows are LENT to the state (lane SAVE-F, w7b F4: no copy of `_fit_X`, which the old predict
    # read by address on every call), as the fit lends its cast X: `_agglo_pack_views` answers them as the
    # re-pointed `_fit_X` view (MEMBER_REFS_LENT) and its owner pins `lent` for the state's life.
    var lent = PythonObject(None)
    var state = _hierarchy_state(model, fields, context, plan, True, True, lent)
    var options = _options(plan)
    var pins = Python.tuple(head[0], head[1], PythonObject(None), PythonObject(None), PythonObject(None),
        PythonObject(None))
    var owner = _agglo_pack_views(model, fields, context, plan, state, estimators, pins, options, False, lent)
    held.plan = plan^
    held.state = state
    held.keeper = owner
    held.published = True
    return held^


def agglo_public_predict(model: PythonObject, refs_source: PythonObject, estimators: PythonObject, metric: Int,
    query_address: Int, queries: Int, query_cols: Int, resident: Bool, context: PythonObject) raises -> PythonObject:
    """`AgglomerativeClustering.predict` past the caller's own refusals (the
    predict rule, `_fit_X` None): the nearest reference row's label, RUN by
    the held member state with the GIL released. `resident` False: the
    historical internal query (`family_xc_agglo_predict`) asks for no new
    resident reference set (the route without DBSCAN_CAP_RESIDENT); a state
    whose set is already resident answers from it (the same kernel words)."""
    var fields = py_fields(model)
    var held = _agglo_hold(model, fields, refs_source, estimators, metric, query_cols, context)
    var dst = agglo_array(List[Int](length=1, fill=queries), "<i4", context)
    var call = MemberCall(held.plan.route, held.state)
    if not resident:
        call.route.flags = call.route.flags & ~DBSCAN_CAP_RESIDENT
    elif (call.route.flags & DBSCAN_CAP_RESIDENT) != 0:
        # The old public predict's rule before the member mints the resident set (f2ed0dbf1e
        # agglo_native_boundary_door.mojo `agglo_reference_owner` :331-336): _fit_X and labels_ read-only, both
        # exact Arrays or neither. A fit's views are frozen already (one flag read); an import's re-point here.
        # Past the hold both fields are its published views (a hit: the keyed objects; a miss: re-pointed), mojolearn
        # Arrays, frozen together: the one `_readonly` read decides, and only an unfrozen pair pays the two
        # admissions (wave 7 round 1, lane R1-CLU: every resident predict read labels_ and ran both admissions).
        var nk = cluster_keys()
        var refs_field = py_get(fields, nk[].k__fit_X)
        if not Bool(py=refs_field._readonly):
            var labels_field = py_get(fields, nk[].k_labels_)
            if fitted_is_freezable(refs_field, context) and fitted_is_freezable(labels_field, context):
                _ = fitted_freeze(refs_field, context)
                _ = fitted_freeze(labels_field, context)
                # An import's LENT `_fit_X` (lane SAVE-F: the user's own Array, now under the re-pointed view and
                # pinned as the owner's seventh pin) is frozen with it, as the old door froze that object itself:
                # a write through the user's handle after the resident set is minted stays refused (wave 7
                # round 3, lane R3-CLU). Once per state (only an unfrozen pair reaches here).
                var kept = held.keeper.downcast_value_ptr[MemberHeldOwner]()[].pins
                var lent = PythonObject(None)
                try:
                    lent = kept[6]  # absent (a fit's six route pins): nothing lent
                except:
                    lent = PythonObject(None)
                if lent is not None and fitted_is_freezable(lent, context):
                    _ = fitted_freeze(lent, context)
    call.x = MemberMatrix(query_address, queries, query_cols)
    call.dst = MemberMatrix(Int(py=classical_address(dst)), queries, 1, MEMBER_I32)
    var py = Python()
    try:
        with GILReleased(py):
            _ = member_call(held.plan.member, MEMBER_OP_PREDICT, call)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = held.keeper
        _ = dst
        raise released_error^
    # In-flight queries pin the held owner (its state and resident rows).
    _ = held.keeper
    return dst


def agglo_xc_predict(model: PythonObject, binding: PythonObject, source: PythonObject,
                     context: PythonObject) raises -> PythonObject:
    """The x_cluster leaf `family_xc_agglo_predict` (moved unchanged out of
    bindings/cluster_native_door.mojo `_agglo_predict`, lane typed-core-L4
    wave 4d): its refusals, then the held member state's query."""
    var b = native_loaded_module("builtins")
    # One attribute read for `labels_`: the fitted check (`hasattr`) and the
    # value used below. A fresh sentinel keeps "absent" apart from a stored None.
    var mods = NativeModules()
    var absent = py_call(b.object)
    var labels = native_fitted_get(mods, model, "labels_", absent)
    if labels is absent:
        raise Error("mojolearn AgglomerativeClustering.predict: this instance is not "
                    + "fitted yet; call fit first")
    var linkage = native_fitted_get(mods, model, "linkage")
    var metric = native_fitted_get(mods, model, "metric")
    host_inference_scalar(linkage, context, True)
    host_inference_scalar(metric, context, True)
    # `_predicts`: single linkage under a euclidean metric name.
    var predicts = py_type(linkage) is b.str and String(linkage) == "single"
    if predicts:
        agglo_hash_admitted(metric)
        predicts = (agglo_metric_code(String(metric)) == -1) if Bool(py=py_call(b.isinstance, metric, b.str)) else False
    if not predicts:
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering.predict: linkage=" + agglo_scalar_repr(linkage, context)
                    + ", metric=" + agglo_scalar_repr(metric, context) + " has no predict rule; DEVIATION 2740 is single "
                    + "linkage's own criterion (the nearest training row's cluster) under "
                    + "the euclidean metric only")
    var refs = native_fitted_get(mods, model, "_fit_X", PythonObject(None))
    if refs is None:
        raise Error("mojolearn AgglomerativeClustering.predict: prediction data was not "
                    + "stored. Fit with AgglomerativeClustering(prediction_data=True), "
                    + "which keeps the training rows this rule needs (DEVIATION 2740)")
    var feature_value = native_fitted_get(mods, model, "n_features_in_")
    host_inference_scalar(feature_value, context)
    var n_features = Int(py=feature_value)
    var q = _reference_queries(source, n_features, "AgglomerativeClustering.predict", context)
    classical_admit_value(refs, context)
    classical_admit_value(labels, context)
    # Historical internal entry: no new resident reference set (the held state's predict without
    # DBSCAN_CAP_RESIDENT; a set already resident answers, the same kernel words).
    var result = agglo_public_predict(model, refs, binding, agglo_metric_code(String(metric)),
        Int(py=classical_address(q)), Int(py=q.shape[0]), n_features, False, context)
    _ = q^
    return result
