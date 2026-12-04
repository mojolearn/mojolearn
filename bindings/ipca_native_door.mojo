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
from providers.python.member_xdecomp_boundary_door import ipca_public_fit, ipca_public_partial_fit, ipca_public_query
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


# TOMBSTONE-NOTE (lane typed-core-L5, wave 4i): `_int`, `_attr`, `_set_mode`, `_f32`, `_requested`, `_copy_output`,
# `_publish`, `_state_key`, `_state_field`, `_free_kept`, `_adopt_state`, `_finish_fit`, `ipca_fit`,
# `ipca_partial_fit` and `_project` are gone: IncrementalPCA fit / fit_transform / partial_fit / transform /
# inverse_transform are the public door's `ipca_public_*` over the decomposition member (kind 0,
# providers/python/member_xdecomp_boundary_door.mojo); recoverable at the parent of the commit that removed them.


def _check(model: PythonObject, fields: PythonObject, nk: IpcaKeysPtr) raises:
    if not py_contains(fields, nk[].k_components_):
        raise Error("RuntimeError: " + String(py_type(model).__name__) + " is not fitted; call fit first")


def _ipca_dispatch(model: PythonObject, operation: Int, args: PythonObject, context: PythonObject,
                   nk: IpcaKeysPtr) raises -> PythonObject:
    var result = PythonObject(None)
    if operation == IPCA_OPN_FIT:
        _ = ipca_public_fit(model, args[0], context)
        result = model
    elif operation == IPCA_OPN_FIT_TRANSFORM:
        var x = ipca_public_fit(model, args[0], context)
        result = ipca_public_query(model, x, False, context)
        _ = x
    elif operation == IPCA_OPN_PARTIAL_FIT:
        result = ipca_public_partial_fit(model, args[0], context)
    elif operation == IPCA_OPN_TRANSFORM or operation == IPCA_OPN_INVERSE_TRANSFORM:
        var fields = py_fields(model)
        _check(model, fields, nk)
        var x = decomp_admit(args[0], "IncrementalPCA", context)
        result = ipca_public_query(model, x, operation == IPCA_OPN_INVERSE_TRANSFORM, context)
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
