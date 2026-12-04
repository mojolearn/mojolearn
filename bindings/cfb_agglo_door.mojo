# SPDX-License-Identifier: Apache-2.0
# AgglomerativeClustering public operation owner: native lifecycle, admission,
# binding selection, preparation and finished results. Solver linkage and the
# general x_cluster route and shared resident references use typed native
# descriptors. Public storage/image owners remain explicit boundary pins.
from std.memory import unsafe_memcpy
from std.os import getenv
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.admitted_family_door import admit_family_meta
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from bindings.classical_arrays_door import classical_address
from bindings.classical_validate_unpack import classical_view
from bindings.family_common_unpack import (
    FAMILY_F32P, family_repr, family_str,
    family_is_str,
)
from bindings.mode_metadata_native_door import _fields
from bindings.metrics_native_support_door import metric_warn
from providers.python.array_metadata_pyapi_door import ArrayMetadata, ArrayPin, array_metadata_once, array_shape_once
from providers.python.estimator_binding_pyapi_door import estimator_binding_routed
from providers.python.host_estimator_binding_pyapi_door import host_estimator_binding
from providers.python.x_neighbors_descriptor_pyapi_door import xn_admit
from providers.python.hierarchy_public_lifecycle_pyapi_unpack import hierarchy_public_begin, hierarchy_public_end, hierarchy_public_refusal
from providers.python.hierarchy_public_lifecycle_pyapi_pack import hierarchy_public_finish
from providers.python.hierarchy_connectivity_pyapi_door import HierarchyConnectivity, hierarchy_connectivity
from providers.python.hierarchy_settings_pyapi_unpack import AggloSettings
from bindings.agglo_native_boundary_door import (
    AggloBindings, AggloSolverConnection, AggloClusterConnection, AggloZeroRowsConnection,
    agglo_solver_run, agglo_cluster_run, agglo_zero_rows_run, agglo_array, agglo_publish, agglo_scalar_repr,
    agglo_hash_admitted, agglo_integer_admitted, agglo_float_admitted,
    agglo_fresh_holder, agglo_mint, agglo_reference_labels, agglo_holder_empty, agglo_release, agglo_holder_admit,
)
from core.agglo_native_api import AggloSolverScratch, AggloClusterScratch, AggloZeroRowsScratch
from core.device_route import device_mode_word
from core.agglo_native_state import (
    AggloOptions, AGGLO_PAIRWISE_MAX_ROWS, agglo_metric_code, agglo_linkage_code, agglo_predicts, agglo_tree_plan,
)
from bindings.operation_names_cfb import (
    CFB_OPN_FAMILY_CFB_AGGLO_FIT, CFB_OPN_FAMILY_CFB_AGGLO_FIT_PREDICT, CFB_OPN_FAMILY_CFB_AGGLO_PREDICT,
    CFB_OPN_FAMILY_CFB_AGGLO_GETSTATE, CFB_OPN_FAMILY_CFB_AGGLO_SETSTATE)
from cluster.cfb_agglo_run import (
    AGGLO_METRIC_UNKNOWN, agglo_linkage_refusal, agglo_check_connectivity, agglo_metric_refusal,
    agglo_ward_accepts, agglo_ward_refusal, agglo_check_cluster_choice, agglo_check_threshold_tree,
    agglo_full_tree_mode, agglo_check_solver_rows, agglo_check_solver_clusters, agglo_solver_request,
    agglo_check_tree_rows, agglo_check_precomputed, agglo_checks_zero_rows, agglo_check_zero_rows,
    agglo_zero_rows_request, agglo_check_requested_clusters, agglo_cluster_request, agglo_warns_components,
    agglo_publishes_distances, agglo_cut_counts, agglo_fitted_clusters, agglo_x_predicts, agglo_check_reference_width,
    agglo_check_label_rank, agglo_check_label_words,
)
from bindings.decomp_scalar_compare_unpack import decomp_equal_admitted
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.native_owner_lifetime_door import native_release_admit
from bindings.native_loaded_module_door import native_loaded_module
from bindings.cluster_keys_unpack import cluster_keys
from bindings.py_balanced import py_item

def _truth(value: PythonObject) raises -> Bool:
    """Truth conversion of the already admitted exact public scalar."""
    return Bool(py=value)


def _eq(a: PythonObject, b: PythonObject) raises -> Bool:
    """`a == b` as a truth value."""
    return decomp_equal_admitted(a, b)


def _agglo_validate(settings: AggloSettings, context: PythonObject) raises -> AggloOptions:
    """`AgglomerativeClustering._validate_params`: the normalized
    connectivity and compute_distances go to `_connectivity` and
    `_compute_distances`."""
    var n_clusters = settings.n_clusters
    var metric = settings.metric
    var connectivity = settings.connectivity
    var linkage = settings.linkage
    var c = settings.c
    var memory = settings.memory
    var compute_full_tree = settings.compute_full_tree
    var distance_threshold = settings.distance_threshold
    agglo_hash_admitted(linkage)
    var linkage_code = agglo_linkage_code(String(linkage)) if family_is_str(linkage) else -1
    if linkage_code < 0:
        raise agglo_linkage_refusal(agglo_scalar_repr(linkage, context))
    if connectivity is None:
        # scikit-learn's spelling of "no connectivity constraint": the full
        # dense graph, cuML's 'pairwise'.
        connectivity = PythonObject("pairwise")
    if family_is_str(connectivity):
        agglo_check_connectivity(String(connectivity))
    agglo_hash_admitted(metric)
    var metric_code = agglo_metric_code(String(metric)) if family_is_str(metric) else AGGLO_METRIC_UNKNOWN
    if metric_code == AGGLO_METRIC_UNKNOWN:
        raise agglo_metric_refusal(agglo_scalar_repr(metric, context))
    if not agglo_ward_accepts(linkage_code, metric_code):
        raise agglo_ward_refusal(family_str(metric))
    if not _eq(c, PythonObject(15)):
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering: c=" + agglo_scalar_repr(c, context) + " is refused. It "
                    + "tunes k = log(n) + c for the k-NN graph, cuML forwards it "
                    + "only when connectivity='knn' (linkage.cu:40, "
                    + "'use_knn ? c : 0'), and that arm is refused by name here, "
                    + "so any value you pass would reach nothing")
    if memory is not None:
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering: memory is refused; it is "
                    + "scikit-learn's joblib cache for a host tree build and there "
                    + "is no host tree here")
    if not (_eq(compute_full_tree, PythonObject("auto")) or _eq(compute_full_tree, PythonObject(True)) or _eq(compute_full_tree, PythonObject(False))):
        raise Error("compute_full_tree must be 'auto', True or False, got " + agglo_scalar_repr(compute_full_tree, context))
    var has_threshold = distance_threshold is not None
    agglo_check_cluster_choice(n_clusters is not None, has_threshold)
    # compute_full_tree's truth is read only where the pre-split door read it:
    # with a threshold set, and for a non-'auto' tree mode.
    if has_threshold:
        agglo_check_threshold_tree(True, _truth(compute_full_tree))
    var distances = _truth(settings.compute_distances)
    var auto_tree = family_is_str(compute_full_tree) and String(compute_full_tree) == "auto"
    var tree_mode = agglo_full_tree_mode(auto_tree, False if auto_tree else _truth(compute_full_tree))
    return AggloOptions(linkage_code, metric_code, not family_is_str(connectivity),
        distance_threshold is not None, distances, False, tree_mode)


def _fast_mst(n_cols: Int) raises -> Bool:
    """`_backend.requested_mode() == "fast" and sys.platform == "darwin" and
    n_cols <= 64`: FAST on Apple builds the Euclidean MST from Boruvka rounds
    without the dense graph."""
    var mode = String(getenv("MOJOLEARN_NUMERIC_MODE", "identical").strip()).lower()
    if mode != "fast" and mode != "identical":
        raise Error("ImportError: mojolearn: MOJOLEARN_NUMERIC_MODE=" + family_repr(PythonObject(mode))
                    + "; it must be 'fast', or 'identical' (the default)")
    return mode == "fast" and String(py=native_loaded_module("sys").platform) == "darwin" and n_cols <= 64


def _agglo_legacy(fields: PythonObject, settings: AggloSettings, options: AggloOptions, bindings: AggloBindings, x_snapshot: ArrayMetadata, x_pin: ArrayPin, context: PythonObject) raises:
    """cuML's single-linkage Boruvka route (`_mojolearn_linkage.linkage_fit`; the solver binding's until lane binding-split-1)."""
    var x = x_pin.keep
    var n_rows = x_snapshot.shape[0]
    var n_cols = x_snapshot.shape[1]
    # the platform rule reads the environment only past the dense bound
    agglo_check_solver_rows(n_rows, n_cols, n_rows > AGGLO_PAIRWISE_MAX_ROWS and _fast_mst(n_cols))
    var k = agglo_integer_admitted(settings.n_clusters)
    agglo_check_solver_clusters(k, n_rows)
    var children_shape: List[Int] = [n_rows - 1, 2]
    var children = agglo_array(children_shape, "<i4", context)
    var labels = agglo_array(List[Int](length=1, fill=n_rows), "<i4", context)
    var info = AggloSolverScratch()
    var solver = AggloSolverConnection(bindings.solver)
    var children_address = Int(py=classical_address(children))
    var labels_address = Int(py=classical_address(labels))
    # The solver ABI uses cuML's sqrt-Euclidean code 1; the reference ABI
    # uses code 0 (AGGLO_SOLVER_METRIC in the request builder).
    var request = agglo_solver_request(x_snapshot.source.addr, children_address, labels_address,
        info.address(), n_rows, n_cols, k)
    agglo_solver_run(solver, request)
    _ = solver^
    _ = labels
    _ = children
    _ = x
    agglo_publish(fields, "labels_", labels, context)
    agglo_publish(fields, "children_", children, context)
    agglo_publish(fields, "n_clusters_", PythonObject(k), context)
    agglo_publish(fields, "n_leaves_", PythonObject(n_rows), context)
    # -1 on a CPU-only install: preserve the host numerical owner's marker.
    agglo_publish(fields, "n_boruvka_rounds_", PythonObject(info.rounds()), context)
    _ = info  # native scratch remains live through both result reads
    agglo_publish(fields, "n_connected_components_", PythonObject(info.components()), context)
    _ = info  # native scratch remains live through both result reads
    agglo_publish(fields, "n_features_in_", PythonObject(n_cols), context)
    var predicting = options.prediction_data
    var fit_x = _fit_copy(x_snapshot, x_pin, context) if predicting else PythonObject(None)
    agglo_publish(fields, "_fit_X", fit_x, context)
    _ = x^
    agglo_fresh_holder(fields)
    if predicting:
        agglo_mint(fields, bindings.estimators, fit_x, labels, Int(py=classical_address(fit_x)), labels_address, n_rows, n_cols, context)


def _fit_copy(snapshot: ArrayMetadata, pin: ArrayPin, context: PythonObject) raises -> PythonObject:
    # A cast-created buffer is owned already. Caller-owned float32 Arrays and
    # ndarrays still copy, so writes after fit cannot move prediction references.
    if snapshot.copied:
        return pin.keep
    var result = agglo_array(snapshot.shape, "<f4", context)
    unsafe_memcpy(dest=FAMILY_F32P(unsafe_from_address=Int(py=classical_address(result))),
           src=FAMILY_F32P(unsafe_from_address=snapshot.source.addr), count=snapshot.count)
    return result


def _agglo_x(fields: PythonObject, settings: AggloSettings, options: AggloOptions, bindings: AggloBindings, x_snapshot: ArrayMetadata, x_pin: ArrayPin, context: PythonObject) raises:
    """The x_cluster route (`x_cluster/agglo.mojo`, ENTRY_AGGLO): every
    linkage, metric, connectivity matrix and the per-merge distances, with
    scikit-learn's `_fit` bookkeeping around it."""
    var b = native_loaded_module("builtins")
    var x = x_pin.keep
    var n = x_snapshot.shape[0]
    var d = x_snapshot.shape[1]
    agglo_check_tree_rows(n)
    var metric = options.metric
    agglo_check_precomputed(metric, n, d)
    if agglo_checks_zero_rows(metric):
        # the zero-row test on the device (the x_neighbors binding's
        # `xn_row_all_zero`, one flag per row from the bit patterns).
        agglo_check_zero_rows(d == 0)
        var zrow = AggloZeroRowsScratch(n)
        var zero_connection = AggloZeroRowsConnection(bindings.neighbors)
        var zero_request = agglo_zero_rows_request(x_snapshot.source.addr, zrow.address(), n, d)
        agglo_zero_rows_run(zero_connection, zero_request)
        _ = zero_connection^
        _ = x
        agglo_check_zero_rows(zrow.any_zero())
        _ = zrow^
    var n_clusters = settings.n_clusters
    var requested_clusters = 0
    if n_clusters is not None:
        requested_clusters = agglo_integer_admitted(n_clusters)
        agglo_check_requested_clusters(requested_clusters, n)
    var connectivity = settings.connectivity
    var thr = settings.distance_threshold
    var constrained = options.constrained
    var plan = agglo_tree_plan(options, n, requested_clusters)
    var n_merges = plan.merges
    var aux = HierarchyConnectivity(PythonObject(None), PythonObject(None), 0, 0, -1, 0)
    if constrained:
        aux = hierarchy_connectivity(connectivity, n, context)
    var threshold = agglo_float_admitted(thr) if options.has_threshold else Float64(0)
    var provider = AggloClusterConnection(bindings.cluster)
    # Capture each fresh output address once. The descriptor copies the typed
    # ClusterOut slots directly; no array.array/result-list extension ABI.
    var children_shape: List[Int] = [n_merges, 2]
    var children = agglo_array(children_shape, "<i4", context)
    var labels = agglo_array(List[Int](length=1, fill=n), "<i4", context)
    var distances = agglo_array(List[Int](length=1, fill=n_merges), "<f4", context)
    var children_address = Int(py=classical_address(children))
    var labels_address = Int(py=classical_address(labels))
    var distances_address = Int(py=classical_address(distances))
    var scalars = AggloClusterScratch()
    var request = agglo_cluster_request(x_snapshot.source.addr, aux.address, children_address,
        labels_address, distances_address, scalars.address(), x_snapshot.count, aux.count,
        n, d, options, aux.edges, plan, aux.mode, threshold)
    agglo_cluster_run(provider, request)
    _ = provider^
    _ = x_snapshot
    _ = aux^
    agglo_publish(fields, "children_", children, context)
    agglo_publish(fields, "n_leaves_", PythonObject(n), context)
    var components = scalars.components()
    agglo_publish(fields, "n_connected_components_", PythonObject(components), context)
    if agglo_warns_components(constrained, components):
        metric_warn("the number of connected components of the connectivity matrix is " + String(components)
                    + " > 1. Completing it to avoid stopping the tree early.", b.UserWarning, context)
    if agglo_publishes_distances(options):
        agglo_publish(fields, "distances_", distances, context)
    else:
        var nk = cluster_keys()
        lifecycle_admit_fields(fields)
        native_release_admit(py_get(fields, nk[].k_distances_), context)
        _ = py_call(fields.pop, PythonObject("distances_"), PythonObject(None))
    # The cut's cluster word is read only when the fitted count is the cut's.
    var cut_clusters = scalars.clusters() if agglo_cut_counts(options, plan) else 0
    var clusters = PythonObject(agglo_fitted_clusters(options, plan, cut_clusters, requested_clusters))
    _ = scalars^
    _ = children^
    _ = distances^
    agglo_publish(fields, "n_clusters_", clusters, context)
    agglo_publish(fields, "labels_", labels, context)
    agglo_publish(fields, "n_boruvka_rounds_", PythonObject(-1), context)
    agglo_publish(fields, "n_features_in_", PythonObject(d), context)
    var fit_x = PythonObject(None)
    var predicting = agglo_x_predicts(options)
    if predicting:
        fit_x = _fit_copy(x_snapshot, x_pin, context)
    agglo_publish(fields, "_fit_X", fit_x, context)
    _ = x^
    agglo_fresh_holder(fields)
    if predicting:
        agglo_mint(fields, bindings.estimators, fit_x, labels, Int(py=classical_address(fit_x)), labels_address, n, d, context)
    _ = labels^


def _predicts(settings: AggloSettings, context: PythonObject) raises -> Bool:
    if not _eq(settings.linkage, PythonObject("single")):
        return False
    agglo_hash_admitted(settings.metric)
    var metric = agglo_metric_code(String(settings.metric)) if family_is_str(settings.metric) else -2
    return agglo_predicts(3, metric)


def _agglo_fit(fields: PythonObject, settings: AggloSettings, bindings: AggloBindings, x: ArrayMetadata, x_pin: ArrayPin, context: PythonObject) raises:
    """`AgglomerativeClustering.fit(X)`."""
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
    # Keep both existing numerical owners and their unchanged route predicate.
    if options.solver_route():
        _agglo_legacy(fields, settings, options, bindings, x, x_pin, context)
    else:
        _agglo_x(fields, settings, options, bindings, x, x_pin, context)


def _agglo_predict(fields: PythonObject, settings: AggloSettings, binding: PythonObject,
                   query: ArrayMetadata, query_pin: ArrayPin, context: PythonObject) raises -> PythonObject:
    if not _predicts(settings, context):
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering.predict: only single linkage under the euclidean metric has a predict rule (DEVIATION 2740)")
    var nk = cluster_keys()
    var refs_source = py_get(fields, nk[].k__fit_X)
    if refs_source is None:
        raise Error("mojolearn AgglomerativeClustering.predict: prediction data was not stored. Fit with AgglomerativeClustering(prediction_data=True)")
    var refs_pin = ArrayPin()
    var refs = admit_family_meta(refs_source, 2, "fitted reference rows", context, refs_pin)
    agglo_check_reference_width(refs.shape[1], query.shape[1])
    var labels = classical_view(py_item(fields, nk[].k_labels_), context, "labels_")
    var labels_shape = array_shape_once(labels, context)
    agglo_check_label_rank(len(labels_shape))
    var labels_pin = ArrayPin()
    var labels_snapshot = array_metadata_once(labels, labels_shape^, "labels_", context, labels_pin)
    agglo_check_label_words(labels_snapshot.source.kind, labels_snapshot.source.itemsize, labels_snapshot.c_order,
                            labels_snapshot.count, refs.shape[0])
    # p3-neighbors-cluster: the resident record is keyed by the STORED field
    # objects (`_fit_X`, `labels_`), the ones fit minted it for; the per-call
    # snapshot and view objects were new every call, so it never hit.
    var result = agglo_reference_labels(fields, binding, refs_source, py_item(fields, nk[].k_labels_), query_pin.keep, refs.source.addr, labels_snapshot.source.addr,
                                           query.source.addr, refs.shape[0], query.shape[0], query.shape[1], context)
    _ = refs^
    _ = labels_snapshot^
    _ = refs_pin^  # the door's pins hold the fitted rows and labels through RUN
    _ = labels_pin^
    return result


def cfb_agglo_vendor_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`vendor_used()` of AgglomerativeClustering: the vendor word of the
    `_mojolearn_estimators` image every operation of the estimator takes
    from its binding route (`cpu` for a `device="cpu"` estimator beside a
    GPU set; a saved host class keeps its connected CPU binding), selected
    as `cfb_agglo_operation` selects it. Metadata, no input, in no loop."""
    var mode = py_get(_fields(model), "numeric_mode")
    var estimators = host_estimator_binding(model, "_mojolearn_density", mode, context)
    if estimators is None:
        estimators = estimator_binding_routed(model, mode, "_mojolearn_density", context)
    # lane binding-split-2: the labeled-reference image is the density binding (its probe `density_vendor`).
    return py_call(estimators.density_vendor)


def cfb_agglo_numeric_mode_used(model: PythonObject, context: PythonObject) raises -> PythonObject:
    """`numeric_mode_used()` of AgglomerativeClustering (lane mode-readback-2):
    the tier word of the density image `cfb_agglo_vendor_used` selects, from
    its compiled `density_numeric_mode` (1 identical, 0 fast). Metadata, no
    input, in no loop."""
    var mode = py_get(_fields(model), "numeric_mode")
    var estimators = host_estimator_binding(model, "_mojolearn_density", mode, context)
    if estimators is None:
        estimators = estimator_binding_routed(model, mode, "_mojolearn_density", context)
    return PythonObject(device_mode_word(Int(py=py_call(estimators.density_numeric_mode))))


def cfb_agglo_operation(model: PythonObject, operation: Int, args: PythonObject,
                        context: PythonObject) raises -> PythonObject:
    # `operation` is the leaf code of bindings/operation_names_cfb.mojo
    # (Agglomerative block; lane bw2-cluster: it was the name, up to five
    # String compares and two more in the lifecycle begin).
    # Public ABI: (None, X, y) for fit/fit_predict, (None, X) for predict.
    # Pickle operations transport plain admitted instance dictionaries only.
    if operation == CFB_OPN_FAMILY_CFB_AGGLO_GETSTATE:
        var fields = _fields(model)
        var state = py_call(builtin_types()[].t_dict, fields)
        _ = py_call(state.pop, "_resident_holder", PythonObject(None))
        return state
    var nk = cluster_keys()
    if operation == CFB_OPN_FAMILY_CFB_AGGLO_SETSTATE:
        var b = builtin_types()
        var state = args[0]
        if py_type(state) is not b[].t_dict:
            raise Error("TypeError: hierarchy pickle state requires a native dictionary")
        var names = py_call(b[].t_list, state.keys())
        for i in range(len(names)):  # driver-loop: exact restored field names before dictionary update
            if py_type(names[i]) is not b[].t_str:
                raise Error("TypeError: hierarchy pickle field names must be native strings")
        var fields = _fields(model)
        for i in range(len(names)):  # driver-loop: admit replaced public owners before native teardown
            if String(names[i]) != "_resident_holder" and py_contains(fields, names[i]) and fields[names[i]] is not state[names[i]]:
                native_release_admit(fields[names[i]], context)
        agglo_release(fields)
        lifecycle_admit_fields(fields)
        lifecycle_admit_fields(state)
        for i in range(len(names)):  # driver-loop: publish the admitted pickle schema after the release window
            if String(names[i]) != "_resident_holder":
                agglo_publish(fields, String(names[i]), state[names[i]], context)
        agglo_holder_admit(py_get(fields, nk[].k__resident_holder))
        agglo_publish(fields, "_resident_holder", agglo_holder_empty(), context)
        return PythonObject(None)
    if operation < CFB_OPN_FAMILY_CFB_AGGLO_FIT or operation > CFB_OPN_FAMILY_CFB_AGGLO_PREDICT:
        raise Error("RuntimeError: unknown AgglomerativeClustering operation code " + String(operation))
    # Parallel graph plans retain their original explicit four-module ABI.
    # Admit the same captured operation without reselecting its pinned modules.
    var explicit = len(args) == 5 and args[0] is not None
    var public_args = Python.tuple(PythonObject(None), args[4], PythonObject(None)) if explicit else args
    var call = hierarchy_public_begin(model, operation, public_args, context)
    var result = PythonObject(None)
    try:
        # The four modules are the ESTIMATOR'S: its binding route holds them
        # (one record read and, per held name, a name compare and two pointer
        # compares on a hit; the device is read on a miss only). A saved host
        # class keeps its connected CPU binding. The solver keeps the process
        # default mode it always ran in (requested None).
        var mode = call.settings.numeric_mode
        var estimators = args[0]
        if estimators is None:
            estimators = host_estimator_binding(model, "_mojolearn_density", mode, context)
        if estimators is None:
            estimators = estimator_binding_routed(model, mode, "_mojolearn_density", context)
        if call.fitting:
            var solver = args[1] if explicit else estimator_binding_routed(model, PythonObject(None), "_mojolearn_linkage", context)
            var cluster = args[2] if explicit else estimator_binding_routed(model, mode, "_mojolearn_x_cluster", context)
            var neighbors = xn_admit(args[3] if explicit else estimator_binding_routed(model, mode, "_mojolearn_x_neighbors", context))
            agglo_publish(call.fields, "input_copied_", PythonObject(not (call.x_pin.keep is call.source)), context)
            var bindings = AggloBindings(estimators, solver, cluster, neighbors)
            _agglo_fit(call.fields, call.settings, bindings, call.x, call.x_pin, context)
            result = py_item(call.fields, nk[].k_labels_) if operation == CFB_OPN_FAMILY_CFB_AGGLO_FIT_PREDICT else model
        else:
            result = _agglo_predict(call.fields, call.settings, estimators, call.x, call.x_pin, context)
    except error:
        var refused = hierarchy_public_refusal(error, call, model)
        raise refused^
    finally:
        hierarchy_public_end(model, call)
    return hierarchy_public_finish(model, result, call, context)
