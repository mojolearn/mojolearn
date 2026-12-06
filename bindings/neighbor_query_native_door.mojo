# SPDX-License-Identifier: Apache-2.0
# Complete standalone queries, sharing the worker's native search ownership.
from bindings.mode_answer_door import answer_mode_object
from core.mode_answer import MODE_FAMILY_NEIGHBORS
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.admitted_family_door import admit_family_meta
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_prepared_owner_unpack import prepared_get, prepared_put, prepared_drop, prepared_key_add, prepared_key_same
from bindings.native_error_class import error_without_class
from bindings.causal_exception_unpack import causal_borrowed_item, causal_set_exception
from bindings.optimizer_public_words_unpack import PYTHON_ERROR_PENDING, optimizer_python_error
from bindings.native_buffer_owner_pack import native_buffer_view
from bindings.py_balanced import py_call, py_type, py_get, py_fields, py_setitem, py_contains
from bindings.classical_attributes_door import classical_connect_numpy, classical_check_layout, classical_getattribute
from bindings.classical_arrays_door import classical_address, classical_is_array, classical_c_order
from bindings.admitted_input_unpack import classical_view
from bindings.classical_pandas_door import classical_admit_value, native_pandas_exact, _pd_class, _pd_fields, _pd_get, _pd_values
from bindings.sequential_admission_door import _ordinary_torch
from bindings.native_torch_admission_door import native_torch_numpy
from bindings.sequential_inputs_door import sequential_input, sequential_sequence
from bindings.family_common_pack import family_array, family_call, family_call_kw
from bindings.array_metadata_pyapi_door import ArrayMetadata, ArrayPin, array_shape_once, array_metadata_once, array_python_shape
from core.cast_in import CAST_KIND_FLOAT, CAST_KIND_SIGNED
from bindings.neighbors_knn_native_door import knn_door, knn_state_values, knn_state_unchanged
from bindings.neighbors_ann_native_door import _ivf_metric, ivf_member_plan, IVF_QUERY_STATE_SLOT
from bindings.ivf_ops_native_door import ivf_ops_key, ivf_door_search, ivf_door_extend
# THE IVF STATE (lane IVF, wave 6): the resident index is a neighbors member state, its owner in `_resident`.
from bindings.ivf_held_door import (
    ivf_held_drop, ivf_held_export, ivf_held_hit, ivf_held_keep, ivf_held_make, ivf_held_materialize,
    ivf_held_owner, ivf_held_pair, ivf_held_stamp_term,
)
from bindings.neighbors_knn_native_door import _knn_member_context
from core.member_abi import MemberMatrix, MEMBER_I32, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY, MEMBER_FIT_OPTIONS
from core.member_abi import member_call, member_call_of
from bindings.member_held_owner_unpack import MemberHeldOwner
from core.neighbors_ivf_words import NB_QUERY_IVF_SEARCH, nb_ivf_key_word
from bindings.image_identity_entry_unpack import image_identity_entry_mode
from std.python._cpython import GILReleased
from core.ivf_entry_table import IvfEntryKey, IvfIndexSpans, IvfIndexWords
from ivf.ivf_query_run import IVF_NO_HANDLE, IvfExtendRequest, IvfSearchRequest
from bindings.neighbors_ann_query_native_door import ann_pq_materialize
from bindings.parallel_neighbor_worker_door import neighbor_kneighbors, _radius, neighbor_radius_rows, _i32_vector, _flag
from bindings.host_inference_scalars_door import host_inference_scalar
from bindings.parallel_public_result_door import parallel_public_result
from bindings.public_result_door import _outside
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable, fitted_freeze
from bindings.py_optional import py_present
from bindings.estimator_binding_pyapi_door import estimator_binding_routed
from bindings.x_neighbors_admission_pyapi_door import xn_module
from bindings.radius_estimators_door import radius_estimator_query
from bindings.py_error_raise import native_error_raise, ERR_ATTRIBUTE, ERR_DEFAULT_TYPE, ERR_IMPORT, ERR_PENDING, ERR_RUNTIME, ERR_TYPE
from bindings.py_scalars import builtin_types


def _query_kind(model: PythonObject, context: PythonObject) raises -> PythonObject:
    classical_check_layout(model, context)
    var kind = py_get(context["neighbor_query_classes"], py_type(model))
    if kind is None:
        raise Error("TypeError: neighbor query requires an exact connected native model")
    return kind


def _query_route(model: PythonObject, kind: PythonObject, group: String, context: PythonObject) raises -> PythonObject:
    # `kind` comes from the caller's `_query_kind` (one layout check per call).
    var b = native_loaded_module("builtins")
    var fields = py_fields(model)
    var mode = py_get(fields, "numeric_mode")
    # The mode object as the estimator holds it (None: the process default):
    # the estimator's binding route pins this exact object.
    var requested = mode
    var host = Bool(py=kind[1])
    if host and mode is None:
        mode = PythonObject("identical")
    elif mode is None:
        mode = context["backend_fields"]["_DEFAULT_MODE"]
    if py_type(mode) is not b.str:
        raise Error("TypeError: numeric_mode must be a string or None")
    if host and String(mode) != "identical":
        raise Error("ValueError: saved CPU models require identical numeric mode")
    # Perf (perf2-neighbors): only a non-canonical spelling pays the two str
    # method calls (as estimator_binding_mode does); an exact canonical str is
    # already its own normal form.
    var spelled = String(mode)
    if spelled != "identical" and spelled != "fast":
        mode = py_call(py_call(mode.strip).lower)
    var mode_word = String(mode)
    if mode_word != "identical" and mode_word != "fast":
        raise Error("ValueError: numeric_mode must be identical or fast")
    answer_mode_object(mode, mode_word, MODE_FAMILY_NEIGHBORS)
    if not host:
        # DEVICE (lane dw-neighbors, 2026-11-21). The image is the one of the
        # ESTIMATOR'S device, from its binding route (the shared estimator
        # door, slot `device_bindings_v1`): resolved once per estimator,
        # binding name and mode object, with the compile-time mode check done
        # at that resolution; a later query is one record read and pointer
        # compares, then the import-time alias of that module (the captured
        # export table the query entries are read from, connected for the
        # device module and for the CPU module of `device="cpu"` by
        # bindings/mojolearn/_native_neighbor_queries.py `_connect_devices`).
        # Before: the PROCESS set, selected on every query from
        # `neighbor_query_routes[group][mode]` (two dictionary reads, an
        # `id()` call, a tuple build and a third read of the checked-route
        # table); a `device="cpu"` estimator would have queried the GPU.
        # The route is read under the family owners' shared context, the one
        # this estimator's fit and predict doors resolve under, so fit and
        # query share one route record. No device is read or compared here.
        var name = String("_mojolearn") if group == "base" else (
            String("_mojolearn_x_neighbors") if group == "sort" else String("_mojolearn_ivf"))
        var module = estimator_binding_routed(model, requested, name, context["neighbor_query_family_context"])
        if group == "sort":
            # The checked route of `_mojolearn_x_neighbors` in identical mode is its admitted
            # CompiledBindingSnapshot (estimator_checked_mode -> xn_admit_checked), not the module:
            # the alias rows are keyed by the module (one pointer read; fast mode returns the module).
            module = xn_module(module)
        var connected = py_get(context["neighbor_query_binding_aliases"], PythonObject(Int(module._obj_ptr)))
        if connected is None or connected[0] is not module:
            raise Error("ImportError: mojolearn: " + name + " is not connected to neighbor queries on this estimator's device")
        return connected[1]
    # A saved CPU model class (`mojolearn.host_model`): its explicit host
    # routes, connected when the host module loads.
    var routes = context["neighbor_query_host_routes"]
    var result = routes[group][mode]
    if py_type(result) is b.str:
        raise Error("ImportError: " + String(result))
    # The routes are fixed import-time modules: check each one's compile-time
    # mode once per process, not on every query.
    var checked = py_get(context, "neighbor_query_checked_routes")
    if checked is None or py_type(checked) is not b.dict:
        checked = Python.dict()
        py_setitem(context, "neighbor_query_checked_routes", checked)
    var key = Python.tuple(PythonObject(Int(result._obj_ptr)), mode)
    var seen = py_get(checked, key)
    if seen is not None and seen is result:
        return result
    var stem = String("mojolearn") if group == "base" else String("x_neighbors") if group == "sort" else String("ivf")
    var getter = knn_door(result, stem + "_numeric_mode")
    if getter is not None:
        # THE IMAGE IDENTITY RECORD (lane AIDR's entry-owner reader, bindings/image_identity_entry_unpack.mojo;
        # audit AIVF, wave 6): the captured getter is a compiled function of the image itself, whose record
        # answers the mode; the by-name call only for an entry whose owner registered no record.
        var got = image_identity_entry_mode(getter, stem)
        if got < 0:
            got = Int(py=family_call(getter))
        if got != (1 if String(mode) == "identical" else 0):
            raise Error("RuntimeError: neighbor binding reports a different compile-time numeric mode")
    py_setitem(checked, key, result)
    return result


def _resident_owner(cached: PythonObject, context: PythonObject) raises -> PythonObject:
    if cached is None:
        return cached
    var b = native_loaded_module("builtins")
    if py_type(cached) is not b.tuple or len(cached) != 3 or py_type(cached[1]) is not b.int:
        raise Error("TypeError: native resident state was replaced")
    var connected = py_get(context["neighbor_query_binding_aliases"], PythonObject(Int(cached[2]._obj_ptr)))
    if connected is None or connected[0] is not cached[2]:
        raise Error("TypeError: resident binding must be an import-time connected native owner")
    classical_admit_value(cached[0], context)
    if cached[2] is connected[1]:
        return cached  # unchanged identity keeps the admission stamp valid
    return Python.tuple(cached[0], cached[1], connected[1])


comptime _RADIUS_STATE_SLOT = "neighbor_radius_state_v1"


def _ivf_state_names() raises -> PythonObject:
    """The fitted array owners then the scalar configuration slots of the
    IVF/k-NN admission stamp, in `_admit_state`'s order."""
    var names = Python.tuple("_index", "centers_", "center_norms_", "list_offsets_", "list_indices_", "list_data_")
    var scalars = Python.tuple("n_samples_fit_", "n_features_in_", "n_rows_", "n_lists_", "metric_code_", "metric", "p", "algorithm", "query_tile", "_metric_value", "_metric_arg")
    return names + scalars


def _ivf_state_stamp(fields: PythonObject) raises -> PythonObject:
    """The IVF prepared-registry stamp of `fields` as it stands (the slot
    objects, then the stored `_resident`'s stamp term, `ivf_held_stamp_term`),
    as `_admit_state` writes it when the resident state is unchanged."""
    return knn_state_values(fields, _ivf_state_names()) + Python.tuple(ivf_held_stamp_term(py_get(fields, "_resident")))


def _admit_state(model: PythonObject, kind: PythonObject, context: PythonObject) raises -> Bool:
    """Admit the fitted state, once while it is unchanged: True when every
    fitted array, scalar and resident tuple is the object admitted before
    (or has just been admitted), so the query reads only its own input.
    k-NN stamps live in the resident holder (created by fit, never pickled);
    IVF and radius stamps in the native prepared registry, weakly keyed by the
    model and outside `__dict__` (IVF's is dropped by fit and extend)."""
    var fields = py_fields(model)
    var b = builtin_types()
    var names = Python.tuple("_index", "centers_", "center_norms_", "list_offsets_", "list_indices_", "list_data_")
    var scalars = Python.tuple("n_samples_fit_", "n_features_in_", "n_rows_", "n_lists_", "metric_code_", "metric", "p", "algorithm", "query_tile", "_metric_value", "_metric_arg")
    var text = String(kind[0])
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var holder = Optional[PythonObject]()
    if text == "knn":
        holder = py_present(py_get(fields, "_resident_holder"))
        if Bool(holder):
            if py_type(holder.value()) is not b[].t_dict:
                raise Error("TypeError: neighbor resident holder requires a native dictionary")
            var keys = py_call(b[].t_tuple, holder.value().keys())
            for i in range(len(keys)):  # driver-loop: resident metadata keys, before dictionary comparisons
                if py_type(keys[i]) is not b[].t_str:
                    raise Error("TypeError: resident metadata requires exact string keys")
    var mods = NativeModules()
    if text == "ivf" or Bool(holder):
        # IVF: the owner's stamp term (its pins tuple), never the owner (audit AIVF; `ivf_held_stamp_term`).
        var resident = py_get(holder.value(), "index") if Bool(holder) else ivf_held_stamp_term(
            py_get(fields, "_resident"))
        var stamp = knn_state_values(fields, names + scalars) + Python.tuple(resident)
        var stored = py_get(holder.value(), "admitted_query") if Bool(holder) else prepared_get(mods, IVF_QUERY_STATE_SLOT, model)
        if knn_state_unchanged(stored, stamp):
            return True
    # Radius models have no resident holder: their stamp (every slot object
    # and exact container items) lives in the native prepared registry,
    # weakly keyed by the model and outside `__dict__`.
    var radius_stamp = PythonObject(None)
    if text == "radius":
        radius_stamp = Python.list()
        for i in range(len(names)):  # small-loop(fixed fitted array owners)
            prepared_key_add(mods, radius_stamp, py_get(fields, names[i]))
        for i in range(len(scalars)):  # small-loop(fixed native query configuration)
            prepared_key_add(mods, radius_stamp, py_get(fields, scalars[i]))
        var record = prepared_get(mods, _RADIUS_STATE_SLOT, model)
        if record is not None and prepared_key_same(record, radius_stamp):
            return True
    var ndarray = py_get(context, "ndarray")  # lane loop-calls: resolved once before the loop (was one lookup per iteration)
    for i in range(len(names)):  # small-loop(fixed fitted array owners)
        var value = py_get(fields, names[i])
        if value is not None:
            classical_admit_value(value, context)
            if not classical_is_array(value, context) and py_type(value) is not ndarray:
                raise Error("TypeError: fitted neighbor arrays require native array storage")
            if not classical_c_order(value, context):
                raise Error("ValueError: fitted neighbor arrays require C-contiguous storage")
    for i in range(len(scalars)):  # small-loop(fixed native query configuration)
        var value = py_get(fields, scalars[i])
        if value is not None:
            host_inference_scalar(value, context)
    if text == "ivf":
        # The query leaves `__dict__` unchanged; the admission stamp goes to
        # the native prepared registry (never pickled). THE IVF STATE (lane
        # IVF): `_resident` holds the state's owner (bindings/ivf_held_door.mojo),
        # admitted by its exact type; it names no binding, so nothing is
        # rewritten (the old tuple's module was replaced by its query alias).
        # The stamp keeps the owner's pins tuple, not the owner (audit AIVF, wave 6: holding the owner kept a
        # state that set_params or a missed search dropped alive until the next fit, admission or death).
        var owner = ivf_held_owner(fields)
        var ivf_stamp = knn_state_values(fields, names + scalars) + Python.tuple(ivf_held_stamp_term(owner))
        var ivf_self_reference = False
        for i in range(len(ivf_stamp)):  # driver-loop: over the stamp objects, refusing a self-reference
            if ivf_stamp[i] is model:
                ivf_self_reference = True
                break
        if not ivf_self_reference:
            prepared_put(mods, IVF_QUERY_STATE_SLOT, model, ivf_stamp)
    elif text == "knn" and Bool(holder):
        py_setitem(holder.value(), "index", _resident_owner(py_get(holder.value(), "index"), context))
        py_setitem(holder.value(), "admitted_query", knn_state_values(fields, names + scalars) + Python.tuple(py_get(holder.value(), "index")))
    elif text == "radius":
        var self_reference = False
        for i in range(len(radius_stamp)):  # driver-loop: over the stamp objects, refusing a self-reference
            if radius_stamp[i] is model:
                self_reference = True
                break
        if not self_reference:
            prepared_put(mods, _RADIUS_STATE_SLOT, model, radius_stamp)
    return True


# TOMBSTONE (lane IVF, wave 6): `_ivf_key_entry` and `_ivf_materialize` (the export through the `_resident`
# tuple's handle, then the tuple's fifth key rewritten) deleted: bindings/ivf_held_door.mojo
# `ivf_held_materialize` exports through the IVF state and records the export beside the owner's key (the same
# one export, the same frozen array, the same later hit). Recoverable at d3d5ebf6e1.


def _ivf_filter(source: PythonObject, n: Int, context: PythonObject) raises -> PythonObject:
    if source is None:
        return PythonObject(None)
    classical_admit_value(source, context)
    var b = native_loaded_module("builtins")
    var value = source
    var bool_source = False
    var cls = py_type(value)
    if cls is b.list or cls is b.tuple:
        var packed = sequential_sequence(value, context)
        bool_source = String(packed[1]) == "b"
    elif native_pandas_exact(value):
        if cls is not _pd_class("pandas.core.series", "Series"):
            raise Error("ValueError: IVF filter must be a one-dimensional boolean array")
        var manager = py_get(_pd_fields(value), "_mgr")
        if py_type(manager) is not _pd_class("pandas.core.internals.managers", "SingleBlockManager"):
            raise Error("TypeError: IVF filter requires native pandas storage")
        var blocks = py_get(_pd_fields(manager), "blocks")
        if py_type(blocks) is not b.tuple or len(blocks) != 1:
            raise Error("ValueError: IVF filter requires one native boolean column")
        var block = blocks[0]
        var block_cls = py_type(block)
        if block_cls is not _pd_class("pandas.core.internals.blocks", "NumpyBlock") and block_cls is not _pd_class("pandas.core.internals.blocks", "NumericBlock") and block_cls is not _pd_class("pandas.core.internals.blocks", "ExtensionBlock"):
            raise Error("TypeError: IVF filter requires ordinary native pandas blocks")
        value = _pd_values(_pd_get("pandas._libs.internals", "Block", "values", block), True, context)[0]
        bool_source = String(native_buffer_view(value).format) == "?"
    else:
        if _ordinary_torch(cls, context):
            value = native_torch_numpy(value)
        if py_type(value) is not context["array_class"]:
            bool_source = String(native_buffer_view(value).format) == "?"
    if not bool_source:
        raise Error("ValueError: IVF filter must have boolean dtype")
    var view = classical_view(value, context, "filter")
    if Int(py=view.ndim) != 1:
        raise Error("mojolearn: filter must be 1-D, got " + String(Int(py=view.ndim)) + "-D")
    if Int(py=view.shape[0]) != n:
        raise Error("ValueError: IVF filter must have one flag per indexed row")
    return _i32_vector(value, "filter", context)


def _ivf_search(model: PythonObject, kind: PythonObject, args: PythonObject, admitted: Bool,
                context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var fields = py_fields(model)
    if not py_contains(fields, "list_data_") and not py_contains(fields, "_device_list_data"):
        raise Error("ValueError: call fit or load before search")
    var q_pin = ArrayPin()
    var q = admit_family_meta(args[0], 2, "queries", context, q_pin)
    var fitted = List[Int]([Int(py=fields["n_rows_"]), Int(py=fields["n_features_in_"]),
                           Int(py=fields["n_lists_"]), Int(py=fields["metric_code_"])])
    var dim = fitted[1]
    if q.shape[1] != dim:
        # The wording of the sibling refusals (extend's "X has N features",
        # x_ann/neighbors_ann_query_run.mojo's "queries have N features"):
        # e230964ecf had shortened it to "query feature count differs",
        # dropping the word the public contract names (w3f7-a, 2026-11-24).
        raise Error("ValueError: mojolearn IVFIndex: queries have " + String(q.shape[1])
                    + " features, the index has " + String(dim))
    var names = Python.tuple("n_lists", "n_probes", "n_neighbors", "kmeans_n_iters", "random_state")
    for i in range(len(names)):  # small-loop(five public integer parameters)
        if py_type(fields[names[i]]) is not b.int:
            raise Error("TypeError: " + String(names[i]) + " must be an int")
    var metric = fields["metric"]
    if py_type(metric) is not b.str and py_type(metric) is not b.int and py_type(metric) is not b.float:
        raise Error("TypeError: metric requires a native name or code")
    if Int(py=_ivf_metric(fields, context)) != fitted[3]:
        raise Error("ValueError: metric differs from the fitted index")
    var binding = _query_route(model, kind, "ivf", context)
    # Perf (perf2-neighbors): `_query_route` already checked this binding's
    # `ivf_numeric_mode` getter against the requested canonical mode (once per
    # process; codes identical=1, fast=0 as `_MODE_CODE`), so a canonical
    # request needs no second getter call per search. A non-canonical spelling
    # has no `_MODE_CODE` entry and keeps its refusal when the getter exists.
    var requested = py_get(fields, "numeric_mode")
    if requested is None:
        requested = PythonObject("identical") if Bool(py=kind[1]) else context["backend_fields"]["_DEFAULT_MODE"]
    var requested_text = String(requested)
    if requested_text != "identical" and requested_text != "fast":
        var mode = knn_door(binding, "ivf_numeric_mode")
        if mode is not None:
            var expected = py_get(context["family_xn_ann_ivf_mode_codes"], requested)
            if expected is None:
                raise Error("RuntimeError: IVF binding numeric mode differs from the requested mode")
            # The image identity record through the getter's owner (audit AIVF, wave 6); by name otherwise.
            var got = image_identity_entry_mode(mode, "ivf")
            if got < 0:
                got = Int(py=family_call(mode))
            if got != Int(py=expected):
                raise Error("RuntimeError: IVF binding numeric mode differs from the requested mode")
    var n = fitted[0]
    var m = q.shape[0]
    var k = Int(py=fields["n_neighbors"])
    if k < 1:
        raise Error("ValueError: n_neighbors must be positive")
    var dist = family_array(Python.tuple(m, k), "<f4", context)
    var ids = family_array(Python.tuple(m, k), "<i4", context)
    var count = family_array(Python.tuple(m), "<i4", context)
    var keep = _ivf_filter(args[1], n, context)
    var stored_pins = List[ArrayPin]()
    var stored_snapshots = _ivf_search_snapshots(fields, fitted, admitted, context, stored_pins)
    # RUN (ivf/ivf_query_run.mojo `ivf_search_run`): one call of the image's
    # IVF-Flat operations table under the key read here (one exact dictionary
    # read per search). Before, per search: `ivf_flat_index_prepare` and the
    # search export read by name, a four- to ten-address and a seven- or
    # eight-word Python list built and re-read word by word in the export,
    # and a Python call. Nothing is added per query.
    var ops_key = ivf_ops_key(binding)
    # THE IVF STATE (lane IVF): the estimator's resident index, made at the first search that misses.
    var owner = _ivf_held(model, kind, fields, binding, ops_key, stored_snapshots, stored_pins, fitted, context)
    var keep_address = 0 if keep is None else Int(py=classical_address(keep))
    if owner is None:
        # The per-call search (a fitted array that cannot be frozen) reads and admits the five; no state.
        ivf_door_search(ops_key, IvfSearchRequest(
            IvfIndexWords(n, dim, fitted[2], fitted[3]), IVF_NO_HANDLE, _ivf_snapshot_spans(stored_snapshots),
            q.source.addr, Int(py=classical_address(dist)), Int(py=classical_address(ids)),
            Int(py=classical_address(count)), keep_address, m, k, Int(py=fields["n_probes"]), False))
    else:
        # A resident search reads no stored array: the state's search (NB_QUERY_IVF_SEARCH), the same table
        # call with the same words as `ivf_door_search` with the handle, the GIL as that door held it.
        var native = owner.downcast_value_ptr[MemberHeldOwner]()
        var call = member_call_of(native[].plan, native[].state)
        var words: Array[Float64, 2] = [Float64(k), Float64(Int(py=fields["n_probes"]))]
        call.params = Int(words.unsafe_ptr())
        call.param_count = 2
        call.block = NB_QUERY_IVF_SEARCH
        call.flags = MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY
        call.x = MemberMatrix(q.source.addr, m, dim)
        call.dst = MemberMatrix(Int(py=classical_address(dist)), m, k)
        call.y = MemberMatrix(Int(py=classical_address(ids)), m, k, MEMBER_I32)
        call.column_index = MemberMatrix(Int(py=classical_address(count)), m, 1, MEMBER_I32)
        if keep_address != 0:
            call.row_index = MemberMatrix(keep_address, n, 1, MEMBER_I32)
        if ops_key.on_device():
            _ = member_call(native[].plan.member, MEMBER_OP_PREDICT, call)
        else:
            try:
                with GILReleased(Python()):
                    _ = member_call(native[].plan.member, MEMBER_OP_PREDICT, call)
            except released_error:
                # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
                _ = fields
                _ = owner
                _ = q_pin
                _ = ids
                _ = dist
                _ = keep
                _ = count
                raise released_error^
        _ = words  # the member read the words by address
    _ = owner  # a search in flight keeps the state (and its index) alive
    _ = q
    _ = q_pin
    _ = stored_snapshots
    _ = stored_pins
    _ = keep
    py_setitem(fields, "n_candidates_", count)
    return Python.tuple(dist, ids)


def _ivf_stored_snapshot(fields: PythonObject, name: String, expected: List[Int],
                         kind: Int, context: PythonObject, mut pin: ArrayPin, admitted: Bool = False) raises -> ArrayMetadata:
    # Fitted arrays are mutable public state. Admit exact storage before any
    # metadata read, then carry its owner and descriptor through the operation.
    # `admitted`: this exact object passed `_admit_state` (unchanged since).
    var value = py_get(fields, name)
    if not admitted:
        classical_admit_value(value, context)
    if not classical_is_array(value, context) and py_type(value) is not py_get(context, "ndarray"):
        raise Error("TypeError: " + name + " requires native array storage")
    var shape = array_shape_once(value, context)
    if len(shape) != len(expected):
        raise Error("ValueError: " + name + " has the wrong fitted shape")
    for i in range(len(shape)):  # small-loop(fitted array rank)
        if shape[i] != expected[i]:
            raise Error("ValueError: " + name + " has the wrong fitted shape")
    var snapshot = array_metadata_once(value, shape^, name, context, pin)
    if not snapshot.c_order:
        raise Error("ValueError: fitted neighbor arrays require C-contiguous storage")
    if not snapshot.native_byte_order or snapshot.source.kind != kind or snapshot.source.itemsize != 4:
        raise Error("TypeError: " + name + " requires its C-contiguous 32-bit fitted dtype")
    return snapshot^


def _ivf_search_snapshots(fields: PythonObject, fitted: List[Int], admitted: Bool,
                          context: PythonObject, mut pins: List[ArrayPin]) raises -> List[ArrayMetadata]:
    # Each fitted exporter is admitted and captured once for this search.
    # These retained owners cover cache-key construction, optional upload and
    # execution even if mutable Array slots are replaced during native work.
    var n = fitted[0]
    var dim = fitted[1]
    var lists = fitted[2]
    if n < 1 or dim < 1 or lists < 1 or lists > n:
        raise Error("ValueError: invalid fitted IVF index dimensions")
    # `pins[i]` is the door's pin of `snapshots[i]` (same order and length).
    var snapshots = List[ArrayMetadata]()
    pins = List[ArrayPin]()
    var p0 = ArrayPin()
    var p1 = ArrayPin()
    var p2 = ArrayPin()
    var p3 = ArrayPin()
    snapshots.append(_ivf_stored_snapshot(fields, "centers_", [lists, dim], CAST_KIND_FLOAT, context, p0, admitted))
    snapshots.append(_ivf_stored_snapshot(fields, "center_norms_", [lists], CAST_KIND_FLOAT, context, p1, admitted))
    snapshots.append(_ivf_stored_snapshot(fields, "list_offsets_", [lists + 1], CAST_KIND_SIGNED, context, p2, admitted))
    snapshots.append(_ivf_stored_snapshot(fields, "list_indices_", [n], CAST_KIND_SIGNED, context, p3, admitted))
    pins.append(p0^)
    pins.append(p1^)
    pins.append(p2^)
    pins.append(p3^)
    if py_get(fields, "list_data_") is not None:
        var p4 = ArrayPin()
        snapshots.append(_ivf_stored_snapshot(fields, "list_data_", [n, dim], CAST_KIND_FLOAT, context, p4, admitted))
        pins.append(p4^)
    return snapshots^


# TOMBSTONE (lane IVF, wave 6): `_ivf_snapshot_key` / `_ivf_key_equal` (the `_resident` tuple's Python key:
# a list of (id, address, shape) tuples, the words, the module id, compared recursively per search) deleted:
# THE KEY of bindings/ivf_held_door.mojo is 15 integers compared one by one (`_ivf_held_keys`,
# `ivf_held_hit`). Recoverable at d3d5ebf6e1.


def _ivf_held_keys(snapshots: List[ArrayMetadata], pins: List[ArrayPin], fitted: List[Int],
                   key_word: Int) raises -> List[Int]:
    """THE KEY (bindings/ivf_held_door.mojo) of this search: the captured arrays' (address, identity) pairs,
    (-1, -1) for list vectors still on the device, the four fitted words, the image's key word."""
    var keys = List[Int](capacity=15)
    for i in range(4):  # small-loop(the four small fitted arrays)
        ivf_held_pair(keys, pins[i].keep, snapshots[i].source.addr)
    if len(snapshots) == 5:
        ivf_held_pair(keys, pins[4].keep, snapshots[4].source.addr)
    else:
        keys.append(-1)
        keys.append(-1)
    for i in range(4):  # small-loop(the four fitted words)
        keys.append(fitted[i])
    keys.append(key_word)
    return keys^


def _ivf_list_export(owner: PythonObject, fields: PythonObject, mut snapshots: List[ArrayMetadata],
                     mut pins: List[ArrayPin], fitted: List[Int], context: PythonObject) raises:
    """A search's miss on a device index: its list vectors exported through the state that holds them (on a
    cross-device twin, its source's), frozen and published, the capture appended. The owner's key is not
    touched: the owner is dropped next (it may be a twin's source's). Moved from `_ivf_snapshot_materialize`."""
    if not py_contains(fields, "_device_list_data"):
        return
    if owner is None:
        raise Error("RuntimeError: resident IVF index was released before its list data was read")
    # Capture only the fresh export output; reuse every fitted input snapshot.
    var n = fitted[0]
    var dim = fitted[1]
    var data = family_array(Python.tuple(n, dim), "<f4", context)
    var output_pin = ArrayPin()
    var output = array_metadata_once(data, [n, dim], "list_data_", context, output_pin)
    ivf_held_export(owner, output.source.addr, n, dim)
    # The resident state keeps this data on the device (hazard class A).
    _ = fitted_freeze(data, context)
    py_setitem(fields, "list_data_", data)
    _ = py_call(fields.pop, "_device_list_data")
    if len(snapshots) == 4:
        snapshots.append(output^)
        pins.append(output_pin^)
    else:
        snapshots[4] = output^
        pins[4] = output_pin^


def _ivf_snapshot_spans(snapshots: List[ArrayMetadata]) raises -> IvfIndexSpans:
    """The captured addresses of the five fitted arrays (centres, their
    norms, offsets, ids, list vectors)."""
    if len(snapshots) != 5:
        raise Error("RuntimeError: fitted IVF vector storage is unavailable")
    return IvfIndexSpans(snapshots[0].source.addr, snapshots[1].source.addr, snapshots[2].source.addr,
                         snapshots[3].source.addr, snapshots[4].source.addr)


def _ivf_held(model: PythonObject, kind: PythonObject, fields: PythonObject, binding: PythonObject,
              ops_key: IvfEntryKey, mut snapshots: List[ArrayMetadata], mut pins: List[ArrayPin], fitted: List[Int],
              context: PythonObject) raises -> PythonObject:
    """THE IVF STATE this search runs on (its owner), made on first use, or None (a caller-assigned array that
    cannot be frozen keeps the per-call search). A HIT is one field read, the owner's type, 15 compares (the
    old door built a Python key of five (id, address, shape) tuples per search and compared it recursively).
    The key's image word is the IVF table's (`ivf_native_key`), which the minting module and its import-time
    query alias share, so a fit's state serves the queries (lane fb-rest's fix of 2026-11-17, where the module
    ids never matched and every first search exported, released and uploaded the index again, holds by
    construction). A MISS, once per state: the list vectors of a device index exported through the old state
    (`_ivf_list_export`), the old owner dropped where `ivf_release_held` released its handle, the arrays frozen
    (p3-neighbors-cluster, hazard class A: the key holds identity and address, never values), and a new state
    PREPAREs the five arrays (the one upload; `ivf_door_prepare` before, the same table call and GIL)."""
    var key_word = nb_ivf_key_word(ops_key.mode, ops_key.vendor, ops_key.image)
    var owner = ivf_held_owner(fields)
    if owner is not None and ivf_held_hit(owner, _ivf_held_keys(snapshots, pins, fitted, key_word)):
        return owner
    _ivf_list_export(owner, fields, snapshots, pins, fitted, context)
    ivf_held_drop(fields)
    _ = owner^  # this search's hold on the old state ends here: the drop above may have been its last
    for i in range(len(snapshots)):  # small-loop(five captured fitted arrays)
        if not fitted_is_freezable(pins[i].keep, context):
            return PythonObject(None)
    for i in range(len(snapshots)):  # small-loop(five captured fitted arrays)
        _ = fitted_freeze(pins[i].keep, context)
    var spans = _ivf_snapshot_spans(snapshots)
    # Once per fitted state (the first search after a fit on a CPU image, a load, an extend or a replaced
    # array), never per query. The member entry: the estimator's base image's on this device (resolved once
    # per estimator, THE ROUTE RECORD).
    var plan = ivf_member_plan(model, _query_route(model, kind, "base", context), context)
    var state = ivf_held_make(plan, 0, key_word, fitted[2], fitted[3], 0, 0, spans.list_data, fitted[0], fitted[1],
                              spans.copy(), ops_key.on_device())
    var held = ivf_held_keep(plan, state, _knn_member_context(context),
                             Python.tuple(pins[0].keep, pins[1].keep, pins[2].keep, pins[3].keep, pins[4].keep,
                                          binding),
                             _ivf_held_keys(snapshots, pins, fitted, key_word))
    py_setitem(fields, "_resident", held)
    return held


def _ivf_extend(model: PythonObject, kind: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var fields = py_fields(model)
    # Perf (perf2-neighbors): a stamp hit (the same fitted objects a search,
    # a clone or `_admit_state` admitted) skips the per-array admission of
    # the four stored arrays and `list_data_`; their shape/dtype/C-order
    # checks below still run. Read before the drop.
    var stamp_mods = NativeModules()
    var admitted = knn_state_unchanged(prepared_get(stamp_mods, IVF_QUERY_STATE_SLOT, model), _ivf_state_stamp(fields))
    # Extend replaces the fitted arrays: drop the admission stamp (and the
    # old arrays it holds); the next search admits the extended index once.
    prepared_drop(stamp_mods, IVF_QUERY_STATE_SLOT, model)
    var b = native_loaded_module("builtins")
    if not py_contains(fields, "list_data_") and not py_contains(fields, "_device_list_data"):
        raise Error("ValueError: mojolearn IVFIndex: call fit (or load) before extend")
    var x_pin = ArrayPin()
    var centers_pin = ArrayPin()
    var norms_pin = ArrayPin()
    var old_offsets_pin = ArrayPin()
    var old_indices_pin = ArrayPin()
    var old_data_pin = ArrayPin()
    var x = admit_family_meta(args[0], 2, "X", context, x_pin)
    var names = Python.tuple("n_rows_", "n_features_in_", "n_lists_", "metric_code_")
    for i in range(len(names)):  # small-loop(four fitted integer parameters)
        if py_type(fields[names[i]]) is not b.int:
            raise Error("TypeError: " + String(names[i]) + " must be an exact native integer")
    var n = Int(py=fields["n_rows_"])
    var dim = Int(py=fields["n_features_in_"])
    var n_lists = Int(py=fields["n_lists_"])
    var metric = Int(py=fields["metric_code_"])
    if n < 1 or dim < 1 or n_lists < 1 or n_lists > n or (metric != 0 and metric != 1):
        raise Error("ValueError: invalid fitted IVF index dimensions or metric")
    var m = x.shape[0]
    if x.shape[1] != dim:
        raise Error("ValueError: mojolearn IVFIndex: X has " + String(x.shape[1])
                    + " features, the index has " + String(dim))
    if Int(py=_ivf_metric(fields, context)) != metric:
        raise Error("ValueError: mojolearn IVFIndex: metric does not name the metric this index was built under")
    var centers = _ivf_stored_snapshot(fields, "centers_", [n_lists, dim], CAST_KIND_FLOAT, context, centers_pin, admitted)
    var norms = _ivf_stored_snapshot(fields, "center_norms_", [n_lists], CAST_KIND_FLOAT, context, norms_pin, admitted)
    var old_offsets = _ivf_stored_snapshot(fields, "list_offsets_", [n_lists + 1], CAST_KIND_SIGNED, context, old_offsets_pin, admitted)
    var old_indices = _ivf_stored_snapshot(fields, "list_indices_", [n], CAST_KIND_SIGNED, context, old_indices_pin, admitted)
    # THE IVF STATE (lane IVF): a device index's list vectors exported through the state (the one export the
    # old door made through the `_resident` tuple's handle; not frozen, as before; the owner is dropped below).
    # A hand-written `_resident` is refused first, in the words and at the point of the old `_resident_owner`.
    _ = ivf_held_owner(fields)
    _ = ivf_held_materialize(fields, False, context)
    # The device export above is a fresh native Array; any other list_data_
    # is the stamped object when `admitted`.
    var old_data = _ivf_stored_snapshot(fields, "list_data_", [n, dim], CAST_KIND_FLOAT, context, old_data_pin, admitted)
    var binding = _query_route(model, kind, "ivf", context)
    var ops_key = ivf_ops_key(binding)
    var total = n + m
    var offsets = family_array(Python.tuple(n_lists + 1), "<i4", context)
    var indices = family_array(Python.tuple(total), "<i4", context)
    var data = family_array(Python.tuple(total, dim), "<f4", context)
    var labels = family_array(Python.tuple(m), "<i4", context)
    # The extended index replaces this one: its state's hold is dropped where the old door released the handle;
    # the next search prepares the extended arrays once (no rebuild).
    ivf_held_drop(fields)
    # RUN (ivf/ivf_query_run.mojo `ivf_extend_run`): the image's table entry,
    # the existing compiled IVF algorithm and address order; no arithmetic
    # changes. Before: `ivf_flat_extend` read by name, a ten-address and a
    # five-word Python list and a Python call. Once per extend.
    ivf_door_extend(ops_key, IvfExtendRequest(
        IvfIndexWords(n, dim, n_lists, metric),
        IvfIndexSpans(centers.source.addr, norms.source.addr, old_offsets.source.addr, old_indices.source.addr,
                      old_data.source.addr),
        x.source.addr, m, Int(py=classical_address(offsets)), Int(py=classical_address(indices)),
        Int(py=classical_address(data)), Int(py=classical_address(labels))))
    _ = x
    _ = x_pin
    _ = centers
    _ = centers_pin
    _ = norms
    _ = norms_pin
    _ = old_offsets
    _ = old_offsets_pin
    _ = old_indices
    _ = old_indices_pin
    _ = old_data
    _ = old_data_pin
    py_setitem(fields, "list_offsets_", offsets)
    py_setitem(fields, "list_indices_", indices)
    # p3-neighbors-cluster: the extended index arrays are read-only (the
    # resident device copy is keyed by identity).
    _ = fitted_freeze(offsets, context)
    _ = fitted_freeze(indices, context)
    _ = fitted_freeze(data, context)
    py_setitem(fields, "list_data_", data)
    py_setitem(fields, "n_rows_", PythonObject(total))
    py_setitem(fields, "extend_labels_", labels)
    return model


def _ivf_clone(model: PythonObject, kind: PythonObject, context: PythonObject) raises -> PythonObject:
    """`IVFIndex._clone` (cuVS `ivf_flat::clone`'s role): a new instance of
    the model's class holding copies of the five index arrays, so an extend
    on it leaves this one as it was.

    Perf (perf2-neighbors): formerly Python glue making about 18 hooked
    attribute reads, five `tobytes`/`frombytes` round trips and an
    admission per array on every call. Now the fitted state is admitted
    through the IVF prepared-registry stamp (one compare while unchanged),
    each array is captured once and copied with one `memcpy` into a new
    Array, and the clone's `__dict__` gets the same keys, in the same order,
    as the Python version produced (constructor parameters, `numeric_mode`,
    the five arrays, then `n_features_in_`, `n_rows_`, `n_lists_`,
    `metric_code_`). A resident build's device-only list vectors are
    exported into this index first, as the former `getattr(self,
    "list_data_")` did."""
    var fields = py_fields(model)
    if not py_contains(fields, "list_data_") and not py_contains(fields, "_device_list_data"):
        raise Error("ValueError: mojolearn IVFIndex: call fit (or load) before _clone")
    var admitted = _admit_state(model, kind, context)
    var device = py_contains(fields, "_device_list_data")
    if device:
        _ = ivf_held_materialize(fields, True, context)
    var b = builtin_types()
    var counts = Python.tuple("n_features_in_", "n_rows_", "n_lists_", "metric_code_")
    for i in range(len(counts)):  # small-loop(four fitted integer parameters)
        if py_type(py_get(fields, counts[i])) is not b[].t_int:
            raise Error("TypeError: " + String(counts[i]) + " must be an exact native integer")
    var fitted = List[Int]([Int(py=fields["n_rows_"]), Int(py=fields["n_features_in_"]),
                           Int(py=fields["n_lists_"]), Int(py=fields["metric_code_"])])
    # The freshly exported `list_data_` is not covered by the stamp: admit
    # every array again in that (first-clone-only) case.
    var pins = List[ArrayPin]()
    var snapshots = _ivf_search_snapshots(fields, fitted, admitted and not device, context, pins)
    if len(snapshots) != 5:
        raise Error("RuntimeError: fitted IVF vector storage is unavailable")
    var keywords = Python.dict()
    var params = Python.tuple("n_lists", "n_probes", "n_neighbors", "kmeans_n_iters", "metric", "random_state")
    for i in range(len(params)):  # small-loop(six constructor parameters)
        py_setitem(keywords, params[i], py_get(fields, params[i]))
    # The clone runs on the source's device (None where the source holds no
    # `device`: a model loaded from an older file): the constructor admits it.
    py_setitem(keywords, "device", py_get(fields, "device"))
    # The class's own constructor (constructor-time parameter handling).
    var clone = family_call_kw(py_type(model), keywords)
    var target = py_fields(clone)
    py_setitem(target, "numeric_mode", py_get(fields, "numeric_mode"))
    var names = Python.tuple("centers_", "center_norms_", "list_offsets_", "list_indices_", "list_data_")
    var dtypes: List[String] = ["<f4", "<f4", "<i4", "<i4", "<f4"]
    for i in range(len(snapshots)):  # small-loop(five fitted index arrays, one memcpy each)
        var copy = family_array(array_python_shape(snapshots[i]), dtypes[i], context)
        if snapshots[i].count > 0:
            unsafe_memcpy(dest=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(copy))),
                   src=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=snapshots[i].source.addr),
                   count=snapshots[i].count * 4)
        py_setitem(target, names[i], copy)
    _ = snapshots
    _ = pins
    for i in range(len(counts)):  # small-loop(four fitted integer parameters)
        py_setitem(target, counts[i], fields[counts[i]])
    # The clone holds fresh native Arrays and the source's admitted scalar
    # objects: stamp it, so its first extend or search admits nothing again.
    var mods = NativeModules()
    prepared_put(mods, IVF_QUERY_STATE_SLOT, clone, _ivf_state_stamp(target))
    return clone


def neighbor_query(model: PythonObject, op: String, args: PythonObject, context: PythonObject) raises -> PythonObject:
    classical_connect_numpy(context)
    var kind = _query_kind(model, context)
    if op == "extend" and String(kind[0]) == "ivf":
        return _ivf_extend(model, kind, args, context)
    if op == "clone" and String(kind[0]) == "ivf":
        return _ivf_clone(model, kind, context)
    var admitted = _admit_state(model, kind, context)
    if op == "getstate" and String(kind[0]) == "ivf":
        var fields = py_fields(model)
        _ = ivf_held_materialize(fields, True, context)
        var state = py_call(builtin_types()[].t_dict, fields)
        _ = py_call(state.pop, "_resident", PythonObject(None))
        return state
    if op == "search" and String(kind[0]) == "ivf":
        return _ivf_search(model, kind, args, admitted, context)
    var binding = _query_route(model, kind, "base", context)
    if op == "kneighbors" and String(kind[0]) == "knn":
        return parallel_public_result(neighbor_kneighbors(model, args[0], args[1], args[2], binding, context), op, PythonObject(None), context)
    if op == "radius_neighbors" and String(kind[0]) == "radius":
        var kwargs = Python.dict()
        py_setitem(kwargs, "radius", args[1])
        py_setitem(kwargs, "return_distance", args[2])
        py_setitem(kwargs, "sort_results", args[3])
        var tables = Python.dict()
        var entries = Python.dict()
        # Resolve the fixed sort route only when requested; an unsorted CPU
        # query never needs the optional expansion binary.
        if _flag(args[3], "sort_results", context):
            py_setitem(entries, "_mojolearn_x_neighbors", _query_route(model, kind, "sort", context))
        py_setitem(tables, "worker_bindings", entries)
        # N451 (lane ne2-i-j) made `_radius` return its CSR triple for the
        # parallel worker; the public query builds the documented ragged
        # rows from it here, as the parallel parent does.
        return neighbor_radius_rows(_radius(model, args[0], kwargs, binding, tables, context), context)
    if op.startswith("rn_"):
        # lane radius-est-1: NearestNeighbors.radius_neighbors(_graph) and the radius estimators
        # (bindings/radius_estimators_door.mojo), after every older query. args[3] is sort_results for
        # rn_neighbors / rn_graph; the sort route is resolved only when it is asked for.
        var rn_tables = Python.dict()
        var rn_entries = Python.dict()
        if (op == "rn_neighbors" or op == "rn_graph") and _flag(args[3], "sort_results", context):
            py_setitem(rn_entries, "_mojolearn_x_neighbors", _query_route(model, kind, "sort", context))
        py_setitem(rn_tables, "worker_bindings", rn_entries)
        return radius_estimator_query(model, String(kind[0]), op, args, binding, rn_tables, context)
    raise Error("TypeError: unsupported native neighbor query for this model")


def neighbor_query_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        return neighbor_query(args[0], String(args[1]), args[2], args[3]).steal_data()
    except error:
        # family_call stashes the native binding's Python exception. Restore
        # its original type/message instead of exposing the sentinel (the
        # malformed IVF-index public test exercises this boundary).
        if String(error) == PYTHON_ERROR_PENDING:
            return optimizer_python_error(error^)
        if String(error).startswith("NotFittedError:"):
            # smoke2-pharm, 2026-11-30: the radius estimators' unfitted predict (bindings/radius_estimators_door.mojo)
            # is scikit-learn's NotFittedError, the context's active class (args[3]), as the nlme door raises it;
            # without that class it stays the ValueError it was
            try:
                ref cpy = Python().cpython()
                var cls = causal_borrowed_item(cpy.PyTuple_GetItem(args_ptr, 3), "active_not_fitted_class")
                return causal_set_exception(error_without_class(error, "NotFittedError"), cls)
            except:
                return raise_python_exception(error_without_class(error, "NotFittedError"), ExceptionType.ValueError)
        return native_error_raise(error, ERR_TYPE | ERR_RUNTIME | ERR_IMPORT)


def neighbor_query_attribute_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        var context = args[0]
        var model = args[1]
        var name = args[2]
        classical_connect_numpy(context)
        # Perf: every attribute read on a connected neighbor model lands here
        # (about 20 per _clone()). The public read below goes through
        # classical_getattribute, which runs classical_check_layout itself,
        # so the ordinary read checks the layout ONCE instead of twice. The
        # branches that answer or materialize before that read keep their own
        # check first, and an unconnected class still refuses through
        # _query_kind (layout refusal first, then the kind refusal).
        var kind = py_get(context["neighbor_query_classes"], py_type(model))
        if kind is None:
            kind = _query_kind(model, context)
        if py_type(name) is not builtin_types()[].t_str:
            raise Error("TypeError: attribute name must be a string")
        var text = String(name)
        var family = String(kind[0])
        var early = (family == "ivf" and text == "list_data_") or (family == "ann_pq" and text == "codes_") or (
            family == "knn" and (text == "_resident" or text == "used_query_tile_"
                                 or text == "n_candidate_distances_" or text == "classes_")) or (
            family == "radius" and text == "classes_")
        if early:
            classical_check_layout(model, context)
        var fields = py_fields(model) if early else PythonObject(None)
        if family == "ivf" and text == "list_data_":
            _ = _admit_state(model, kind, context)
            _ = ivf_held_materialize(fields, True, context)
        if family == "ann_pq" and text == "codes_":
            _ = ann_pq_materialize(model, context)
        # RadiusNeighborsClassifier.classes_ (smoke2-trees-neighbors, 2026-11-30): its fit stores the k-NN
        # classifier's label owners (bindings/neighbors_knn_native_door.mojo family_xn_knn_clf_classes), and its
        # Python property was refused here as an unconnected descriptor (L40S smoke of 79542eaaa0)
        # (`early` holds only for a k-NN or radius family when the name is classes_: an ordinary read pays one Bool)
        if early and text == "classes_" and Bool(
                py=py_get(context["neighbor_query_classifier_classes"], py_type(model), False)):
            if py_get(fields, "_y_cols") is None:
                raise Error("AttributeError: classes_ is set by fit")
            var labels = py_get(fields, "_label_names")
            if labels is not None:
                return labels.steal_data()
            var classes = fields["_classes_list"]
            if Bool(py=fields["outputs_2d_"]):
                return classes.steal_data()
            return classes[0].steal_data()
        if family == "knn":
            if text == "_resident":
                return py_get(py_get(fields, "_resident_holder", Python.dict()), "index").steal_data()
            if text == "used_query_tile_" or text == "n_candidate_distances_":
                var holder = py_get(fields, "_resident_holder", Python.dict())
                if not py_contains(holder, name):
                    raise Error("AttributeError: query diagnostic is not available")
                return holder[name].steal_data()
        var result = classical_getattribute(model, name, context)
        if not _outside(context, 0):
            if not early:
                fields = py_fields(model)
            var original = py_get(fields, name)
            if classical_is_array(original, context):
                result = original
        return result.steal_data()
    except error:
        return native_error_raise(error, ERR_PENDING | ERR_ATTRIBUTE | ERR_DEFAULT_TYPE)
