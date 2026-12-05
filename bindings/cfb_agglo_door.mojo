# SPDX-License-Identifier: Apache-2.0
# AgglomerativeClustering public operation owner: native lifecycle, admission,
# binding selection, preparation and finished results. Solver linkage and the
# general x_cluster route and shared resident references use typed native
# descriptors. Public storage/image owners remain explicit boundary pins.
from std.memory import unsafe_memcpy
from std.os import getenv
from std.python import Python, PythonObject
from bindings.image_identity_pack import image_identity_words_of, image_identity_mode_of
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
    AggloSolverConnection, AggloClusterConnection, AggloZeroRowsConnection,
    agglo_array, agglo_publish, agglo_scalar_repr,
    agglo_hash_admitted, agglo_integer_admitted, agglo_float_admitted,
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
from providers.python.member_hierarchy_boundary_door import agglo_public_fit, agglo_public_predict
from bindings.py_balanced import py_item

# `_truth`, `_eq`, `_agglo_validate` and `_fast_mst` moved unchanged to
# bindings/cfb_agglo_validate_unpack.mojo (lane typed-core-L4 wave 4d).
from bindings.cfb_agglo_validate_unpack import _truth, _eq, _agglo_validate, _fast_mst


# TOMBSTONE: `_agglo_legacy`, `_fit_copy`, `_agglo_x` and `_agglo_fit` (the door's own fit: fresh output
# arrays, the solver / x_cluster / zero-row provider calls, the `_fit_X` copy, the resident mint) deleted by
# lane typed-core-L4 wave 4d: the public fit is an adapter over the hierarchy member
# (providers/python/member_hierarchy_boundary_door.mojo `agglo_public_fit`; same kernels and requests, run by
# hierarchy/hierarchy_member.mojo `_fit_solver` / `_fit_tree`). Restore: code recoverable at 5f585a7657.


comptime _NO_PREDICT_RULE = -1000003


def _predict_metric(settings: AggloSettings, context: PythonObject) raises -> Int:
    """`_predicts`: the metric code when the settings have a predict rule
    (single linkage under a euclidean metric name), else `_NO_PREDICT_RULE`."""
    if not _eq(settings.linkage, PythonObject("single")):
        return _NO_PREDICT_RULE
    agglo_hash_admitted(settings.metric)
    var metric = agglo_metric_code(String(settings.metric)) if family_is_str(settings.metric) else -2
    return metric if agglo_predicts(3, metric) else _NO_PREDICT_RULE


def _agglo_predict(model: PythonObject, fields: PythonObject, settings: AggloSettings, binding: PythonObject,
                   query: ArrayMetadata, query_pin: ArrayPin, context: PythonObject) raises -> PythonObject:
    """The door's refusals in its order, then the held member state's predict
    (`agglo_public_predict`: the reference-row checks on an import, the
    resident query on a GPU image)."""
    var metric = _predict_metric(settings, context)
    if metric == _NO_PREDICT_RULE:
        raise Error("NotImplementedError: mojolearn AgglomerativeClustering.predict: only single linkage under the euclidean metric has a predict rule (DEVIATION 2740)")
    var nk = cluster_keys()
    var refs_source = py_get(fields, nk[].k__fit_X)
    if refs_source is None:
        raise Error("mojolearn AgglomerativeClustering.predict: prediction data was not stored. Fit with AgglomerativeClustering(prediction_data=True)")
    var result = agglo_public_predict(model, refs_source, binding, metric, query.source.addr, query.shape[0],
        query.shape[1], True, context)
    # the admitted queries stay alive through RUN: query_pin is borrowed from the caller's `call.x_pin`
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
    # Lane IDR (wave 6): from the image's identity record (core/image_identity.mojo) when it published one.
    var vendor_text = String()
    var image_mode = 0
    if image_identity_words_of(estimators, "density", vendor_text, image_mode):
        return PythonObject(vendor_text)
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
    # Lane IDR (wave 6): from the image's identity record when it published one; else by name.
    var image_mode = image_identity_mode_of(estimators, "density")
    if image_mode >= 0:
        return PythonObject(device_mode_word(image_mode))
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
        # No resident holder since lane typed-core-L4 wave 4d (the held member state owns the rows).
        return py_call(builtin_types()[].t_dict, fields)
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
            if py_contains(fields, names[i]) and fields[names[i]] is not state[names[i]]:
                native_release_admit(fields[names[i]], context)
        lifecycle_admit_fields(fields)
        lifecycle_admit_fields(state)
        for i in range(len(names)):  # driver-loop: publish the admitted pickle schema
            agglo_publish(fields, String(names[i]), state[names[i]], context)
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
            agglo_public_fit(model, call.fields, call.settings, estimators, solver, cluster, neighbors, call.x,
                call.x_pin, context)
            result = py_item(call.fields, nk[].k_labels_) if operation == CFB_OPN_FAMILY_CFB_AGGLO_FIT_PREDICT else model
        else:
            result = _agglo_predict(model, call.fields, call.settings, estimators, call.x, call.x_pin, context)
    except error:
        var refused = hierarchy_public_refusal(error, call, model)
        raise refused^
    finally:
        hierarchy_public_end(model, call)
    return hierarchy_public_finish(model, result, call, context)
