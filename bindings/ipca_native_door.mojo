# SPDX-License-Identifier: Apache-2.0
"""IncrementalPCA admission/publication around typed native requests and owners."""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.py_cpython_table import cpython_table
from bindings.py_scalars import builtin_types
from bindings.py_error_raise import (
    native_error_raise, ERR_PENDING, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_IMPORT, ERR_ATTRIBUTE, ERR_RUNTIME,
)
from bindings.py_balanced import py_call, py_get, py_type, py_fields, py_setitem, py_contains, py_item
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.classical_arrays_door import classical_address, classical_typed_native
from bindings.admitted_input_unpack import AdmittedX, admit_f32
from bindings.decomp_inputs_unpack import decomp_admit
from bindings.decomp_scalar_admission_unpack import decomp_scalar_admit
from bindings.decomp_truth_boundary_unpack import decomp_truth as _truth
from bindings.decomp_public_lifecycle_unpack import decomp_public_begin
from bindings.decomp_public_lifecycle_pack import decomp_public_finish
from x_decomp.decomp_public_lifecycle_run import decomp_public_method
from x_decomp.ipca_run import ipca_batch_size, ipca_reads_previous, ipca_check_features, ipca_check_inverse
from bindings.public_lifecycle_owner_door import lifecycle_end, lifecycle_admit_fields
from core.ipca_native_api import IPCAFitRequest, IPCAPartialRequest, IPCAPrevious, IPCAQueryRequest, IPCAFitResult, IPCAStateIds
from core.ipca_native_state import IPCAOutputRoom, ipca_output_shape
from bindings.ipca_descriptor_boundary_door import (
    ipca_connection,
    ipca_route_vendor, ipca_route_numeric_mode,
    ipca_run_fit,
    ipca_run_partial,
    ipca_run_query,
    ipca_run_free,
)
from x_decomp.ipca_descriptor_boundary_run import ipca_resident
from bindings.decomp_device_route_door import decomp_device_admit, decomp_route_clear
from bindings.ipca_owner_boundary_door import ipca_owner_drop, ipca_owner_adopt, ipca_owner_cached, ipca_owner_operand, ipca_owner_handle
from bindings.py_c_entry import c_entry_args
from bindings.py_keys import py_op_code
from bindings.ipca_keys_unpack import (
    IpcaKeys, ipca_keys, IPCA_OPN_FIT, IPCA_OPN_FIT_TRANSFORM, IPCA_OPN_PARTIAL_FIT, IPCA_OPN_TRANSFORM,
    IPCA_OPN_INVERSE_TRANSFORM, IPCA_OPN_VENDOR_USED, IPCA_OPN_DEVICE_SET, IPCA_OPN_NUMERIC_MODE_USED,
)

comptime F32P = MutPointer[Float32, MutUntrackedOrigin]
#: The held keys table: one slot fetch per door call, passed down by pointer.
comptime IpcaKeysPtr = UnsafePointer[IpcaKeys, MutUntrackedOrigin]


#: The classes IncrementalPCA's entry raises (its ladder before the conversion: these, else ValueError).
comptime _IPCA_ERRORS = ERR_PENDING | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_IMPORT | ERR_ATTRIBUTE | ERR_RUNTIME

def _admitted(model: PythonObject, context: PythonObject, nk: IpcaKeysPtr) raises -> Bool:
    var b = builtin_types()
    var cls = py_type(model)
    if py_type(cls) is not b[].t_type:
        return False
    var target = py_item(context, nk[].k_ipca_class)
    if py_type(target) is not b[].t_type:
        return False
    return cpython_table()[].PyType_IsSubtype(cls._obj_ptr, target._obj_ptr) != 0


def _int(value: PythonObject, context: PythonObject) raises -> Int:
    decomp_scalar_admit(value, context)
    return Int(py=py_call(builtin_types()[].t_int, value))


def _attr(model: PythonObject, fields: PythonObject, key: PythonObject) raises -> PythonObject:
    """`model.<key>` for an instance field (a held key), with Python's AttributeError."""
    lifecycle_admit_fields(fields)
    if not py_contains(fields, key):
        raise Error("AttributeError: '" + String(py_type(model).__name__) + "' object has no attribute '" + String(key) + "'")
    return py_item(fields, key)


def _set_mode(fields: PythonObject, context: PythonObject, nk: IpcaKeysPtr) raises:
    lifecycle_admit_fields(fields)
    var mode = py_get(fields, nk[].k_numeric_mode)
    if mode is None:
        mode = py_item(py_item(context, nk[].k_backend_fields), nk[].k__DEFAULT_MODE)
    py_setitem(fields, nk[].k_numeric_mode_, mode)


def _f32(rows: Int, cols: Int, context: PythonObject, nk: IpcaKeysPtr, vector: Bool = False) raises -> PythonObject:
    return classical_typed_native(ipca_output_shape(rows, cols, vector), "<f4", py_item(context, nk[].k_output_context))


def _requested(fields: PythonObject, context: PythonObject, nk: IpcaKeysPtr) raises -> Int:
    lifecycle_admit_fields(fields)
    var value = py_item(fields, nk[].k_n_components)
    return -1 if value is None else _int(value, context)


def _copy_output(dst: PythonObject, values: List[Float32], count: Int) raises:
    if count:
        unsafe_memcpy(dest=F32P(unsafe_from_address=Int(py=classical_address(dst))),
               src=F32P(unsafe_from_address=Int(values.unsafe_ptr())), count=count)
    _ = values
    _ = dst


def _publish(fields: PythonObject, room: IPCAOutputRoom, count: Int, features: Int,
             noise: Float64, context: PythonObject, nk: IpcaKeysPtr) raises:
    # Keep all six allocations, prefix copies and public writes in their
    # original order. Only the shape/size envelopes are native now.
    var components = _f32(count, features, context, nk)
    var singular = _f32(count, 0, context, nk, True)
    var mean = _f32(features, 0, context, nk, True)
    var variance = _f32(features, 0, context, nk, True)
    var explained = _f32(count, 0, context, nk, True)
    var ratio = _f32(count, 0, context, nk, True)
    _copy_output(components, room.values[0], count * features)
    _copy_output(singular, room.values[1], count)
    _copy_output(mean, room.values[2], features)
    _copy_output(variance, room.values[3], features)
    _copy_output(explained, room.values[4], count)
    _copy_output(ratio, room.values[5], count)
    py_setitem(fields, nk[].k_components_, components)
    py_setitem(fields, nk[].k_singular_values_, singular)
    py_setitem(fields, nk[].k_mean_, mean)
    py_setitem(fields, nk[].k_var_, variance)
    py_setitem(fields, nk[].k_explained_variance_, explained)
    py_setitem(fields, nk[].k_explained_variance_ratio_, ratio)
    py_setitem(fields, nk[].k_noise_variance_, PythonObject(noise))
    _ = room


def _state_key(index: Int, nk: IpcaKeysPtr) -> PythonObject:
    """The held key of resident state `index` (x_decomp/ipca_run.mojo `_state_name`'s order): no String or str
    built per read."""
    if index == 0:
        return nk[].k_components_.copy()
    if index == 1:
        return nk[].k_singular_values_.copy()
    if index == 2:
        return nk[].k_mean_.copy()
    if index == 3:
        return nk[].k_var_.copy()
    return nk[].k_explained_variance_.copy()


def _state_field(fields: PythonObject, index: Int, nk: IpcaKeysPtr) raises -> PythonObject:
    # Resident preparation and stale-owner release may relinquish the GIL.
    # Re-admit live dictionary keys before the next public-field probe.
    lifecycle_admit_fields(fields)
    return py_item(fields, _state_key(index, nk))


def _free_kept(connection: Int, mut result: IPCAFitResult) raises:
    if not result.kept:
        return
    for k in range(5):  # driver-loop: five returned resident handles
        var handle = result.state.values[k]
        result.state.values[k] = -1
        if handle >= 0:
            ipca_run_free(connection, handle)
    result.kept = False


def _adopt_state(model: PythonObject, fields: PythonObject, connection: Int,
                 mut result: IPCAFitResult, features: Int, nk: IpcaKeysPtr) raises:
    if not result.kept:
        return
    for k in range(5):  # driver-loop: five returned resident buffers
        var rows = result.count if k == 0 else 1
        var cols = features if (k == 0 or k == 2 or k == 3) else result.count
        try:
            var source = _state_field(fields, k, nk)
            var handle = result.state.values[k]
            result.state.values[k] = -1
            # The callee takes this handle even if packing the owner fails.
            ipca_owner_adopt(model, connection, source, k, rows, cols, handle)
        except error:
            _free_kept(connection, result)
            raise error^
    result.kept = False


def _finish_fit(model: PythonObject, fields: PythonObject, connection: Int,
                room: IPCAOutputRoom, mut result: IPCAFitResult, seen: Int,
                features: Int, context: PythonObject, nk: IpcaKeysPtr) raises:
    try:
        lifecycle_admit_fields(fields)
        py_setitem(fields, nk[].k_n_samples_seen_, PythonObject(seen))
        py_setitem(fields, nk[].k_n_components_, PythonObject(result.count))
        py_setitem(fields, nk[].k_n_features_in_, PythonObject(features))
        _publish(fields, room, result.count, features, result.noise, context, nk)
    except error:
        _free_kept(connection, result)
        raise error^
    _adopt_state(model, fields, connection, result, features, nk)


def ipca_fit(model: PythonObject, source: PythonObject, context: PythonObject, nk: IpcaKeysPtr) raises -> AdmittedX:
    var fields = py_fields(model)
    ipca_owner_drop(model)
    _set_mode(fields, context, nk)
    if py_contains(fields, nk[].k_components_):
        _ = py_call(fields.pop, nk[].k_components_)
    if py_contains(fields, nk[].k_n_samples_seen_):
        _ = py_call(fields.pop, nk[].k_n_samples_seen_)
    var x = decomp_admit(source, "IncrementalPCA", context)
    lifecycle_admit_fields(fields)
    var batch = py_item(fields, nk[].k_batch_size)
    var given = batch is not None
    var batch_size = ipca_batch_size(given, _int(batch, context) if given else 0, x.cols)  # RUN
    py_setitem(fields, nk[].k_batch_size_, PythonObject(batch_size))
    var requested = _requested(fields, context, nk)
    var connection = ipca_connection(model, fields, context)
    var room = IPCAOutputRoom(x.cols)
    var request = IPCAFitRequest(x.address, x.rows, x.cols, requested, batch_size,
        room.outputs(), ipca_resident(connection))
    try:
        var result = ipca_run_fit(connection, request)
        _finish_fit(model, fields, connection, room, result, x.rows, x.cols, context, nk)
    finally:
        _ = x
        _ = room
    return x^


def ipca_partial_fit(model: PythonObject, source: PythonObject, context: PythonObject,
                     nk: IpcaKeysPtr) raises -> PythonObject:
    var fields = py_fields(model)
    if not py_contains(fields, nk[].k_numeric_mode_):
        _set_mode(fields, context, nk)
    var x = decomp_admit(source, "IncrementalPCA", context)
    lifecycle_admit_fields(fields)
    var seen_value = py_get(fields, nk[].k_n_samples_seen_)
    var seen = 0 if seen_value is None else _int(seen_value, context)
    var connection = ipca_connection(model, fields, context)
    var room = IPCAOutputRoom(x.cols)
    var requested = _requested(fields, context, nk)
    var state = List[AdmittedX]()
    var held = List[PythonObject]()
    var previous_count = 0
    var previous_features = x.cols
    var resident = ipca_resident(connection)
    var ids = IPCAStateIds()
    var dummy = room.outputs().components
    var addresses: Array[Int, 4] = [dummy, dummy, dummy, dummy]
    if ipca_reads_previous(seen):  # RUN
        var components = admit_f32(_attr(model, fields, nk[].k_components_), 2, "components_", context)
        previous_count = components.rows
        previous_features = components.cols
        state.append(components^)
        state.append(admit_f32(_attr(model, fields, nk[].k_singular_values_), 1, "singular_values_", context))
        state.append(admit_f32(_attr(model, fields, nk[].k_mean_), 1, "mean_", context))
        state.append(admit_f32(_attr(model, fields, nk[].k_var_), 1, "var_", context))
        for k in range(4):  # driver-loop: four admitted prior-state buffers
            addresses[k] = state[k].address
            if resident and state[k].array is _state_field(fields, k, nk):
                var owner = ipca_owner_cached(model, connection, state[k].array, k, False)
                if owner is not None:
                    ids.values[k] = ipca_owner_handle(owner)
                    held.append(owner)
    var request = IPCAPartialRequest(x.address, x.rows, x.cols, requested, seen,
        previous_count, previous_features, IPCAPrevious(addresses[0], addresses[1], addresses[2], addresses[3]),
        room.outputs(), resident, ids^, resident)
    try:
        var result = ipca_run_partial(connection, request)
        _finish_fit(model, fields, connection, room, result, seen + x.rows, x.cols, context, nk)
    finally:
        # Older residents stay alive through adoption of every new owner.
        _ = held
        _ = state
        _ = room
        _ = x
    return model


def _check(model: PythonObject, fields: PythonObject, nk: IpcaKeysPtr) raises:
    if not py_contains(fields, nk[].k_components_):
        raise Error("RuntimeError: " + String(py_type(model).__name__) + " is not fitted; call fit first")


def _project(model: PythonObject, fields: PythonObject, x: AdmittedX, inverse: Bool,
             context: PythonObject, nk: IpcaKeysPtr) raises -> PythonObject:
    lifecycle_admit_fields(fields)
    var connection = ipca_connection(model, fields, context)
    var components = admit_f32(py_item(fields, nk[].k_components_), 2, "components_", context)
    var count = components.rows
    var features = components.cols
    if not inverse:
        ipca_check_features(_int(_attr(model, fields, nk[].k_n_features_in_), context), x.cols)  # RUN
    else:
        ipca_check_inverse(x.cols, count)  # RUN
    var mean = admit_f32(_attr(model, fields, nk[].k_mean_), 1, "mean_", context)
    var variance = admit_f32(_attr(model, fields, nk[].k_explained_variance_), 1, "explained_variance_", context)
    var dst = _f32(x.rows, features if inverse else count, context, nk)
    var whiten = _truth(_attr(model, fields, nk[].k_whiten), context)
    var held = List[PythonObject]()
    var ids = IPCAStateIds()
    var resident = ipca_resident(connection)
    if resident:
        # Only these three stored arrays are read by a query; borrowed and
        # converted storage keeps the original per-call upload path.
        if components.array is _state_field(fields, 0, nk):
            var owner = ipca_owner_operand(model, connection, components.array, 0, count, features, components.address)
            if owner is not None:
                ids.values[0] = ipca_owner_handle(owner)
                held.append(owner)
        if mean.array is _state_field(fields, 2, nk):
            var owner = ipca_owner_operand(model, connection, mean.array, 2, 1, features, mean.address)
            if owner is not None:
                ids.values[2] = ipca_owner_handle(owner)
                held.append(owner)
        if whiten and variance.array is _state_field(fields, 4, nk):
            var owner = ipca_owner_operand(model, connection, variance.array, 4, 1, count, variance.address)
            if owner is not None:
                ids.values[4] = ipca_owner_handle(owner)
                held.append(owner)
    var request = IPCAQueryRequest(x.address, x.rows, features, count, mean.address, components.address,
        variance.address, Int(py=classical_address(dst)), inverse, whiten, resident, ids^)
    try:
        ipca_run_query(connection, request)
    finally:
        _ = held
        _ = x
        _ = components
        _ = mean
        _ = variance
    return dst


def _ipca_dispatch(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject,
                   nk: IpcaKeysPtr) raises -> PythonObject:
    var result = PythonObject(None)
    if operation == IPCA_OPN_FIT:
        _ = ipca_fit(model, args[0], context, nk)
        result = model
    elif operation == IPCA_OPN_FIT_TRANSFORM:
        var x = ipca_fit(model, args[0], context, nk)
        result = _project(model, py_fields(model), x, False, context, nk)
        _ = x
    elif operation == IPCA_OPN_PARTIAL_FIT:
        result = ipca_partial_fit(model, args[0], context, nk)
    elif operation == IPCA_OPN_TRANSFORM or operation == IPCA_OPN_INVERSE_TRANSFORM:
        var fields = py_fields(model)
        _check(model, fields, nk)
        var x = decomp_admit(args[0], "IncrementalPCA", context)
        result = _project(model, fields, x, operation == IPCA_OPN_INVERSE_TRANSFORM, context, nk)
        _ = x
    elif operation == IPCA_OPN_VENDOR_USED:
        result = PythonObject(ipca_route_vendor(model, py_fields(model), context))
    elif operation == IPCA_OPN_DEVICE_SET:
        # The constructor and `set_params`: checked where it is given, and
        # the estimator's route dropped (its next operation reads the device once).
        decomp_device_admit(args[0], context)
        decomp_route_clear(model)
    elif operation == IPCA_OPN_NUMERIC_MODE_USED:
        # lane mode-readback-2: the compiled tier of the image the route
        # resolved; after every older operation
        result = PythonObject(ipca_route_numeric_mode(model, py_fields(model), context))
    else:
        raise Error("unknown private IncrementalPCA operation")
    return result


def ipca_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4, "TypeError: ipca_native_call requires model, operation, arguments and connected context")
        var model = call[0]
        var b = builtin_types()
        if py_type(call[1]) is not b[].t_str or py_type(call[2]) is not b[].t_tuple:
            raise Error("TypeError: native IncrementalPCA operation and argument tuple are required")
        var operation = String(call[1])
        var nk = ipca_keys()
        var code = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        if py_type(context) is not b[].t_dict:
            raise Error("TypeError: native IncrementalPCA requires connected context")
        if not _admitted(model, context, nk):
            raise Error("TypeError: the native IncrementalPCA owner requires an IncrementalPCA instance")
        classical_connect_numpy(context)
        var method = decomp_public_method(operation)
        var depth = decomp_public_begin(model, method, args, True, True, context)
        var result = PythonObject(None)
        try:
            result = _ipca_dispatch(model, code, args, context, nk)
        finally:
            lifecycle_end(model, method, depth)
        result = decomp_public_finish(model, method, args, result, "", context)
        return result.steal_data()
    except error:
        return native_error_raise(error, _IPCA_ERRORS)
