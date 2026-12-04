# SPDX-License-Identifier: Apache-2.0
# The native PCA owner: every public PCA operation is one call into pca_c.
from std.python import Python, PythonObject
from bindings.py_cpython_table import cpython_table
from bindings.native_loaded_module_door import native_loaded_module
from std.python._cpython import PyObjectPtr
from bindings.py_error_raise import (
    native_error_raise_ctx, ERR_PENDING, ERR_NOT_FITTED_CTX, ERR_TYPE, ERR_NOT_IMPLEMENTED, ERR_IMPORT, ERR_ATTRIBUTE,
    ERR_RUNTIME,
)
from bindings.py_c_entry import c_entry_args
from bindings.py_balanced import py_call, py_get, py_type
from bindings.sequential_admission_door import sequential_admit_value
from providers.python.linear_metadata_boundary_door import classical_is_fitted
from bindings.classical_attributes_door import classical_connect_numpy
from bindings.pca_metadata_unpack import pca_dictionary, pca_fields, pca_entries
from bindings.pca_metadata_pack import pca_initialize, pca_get_params, pca_set_params
# Lane typed-core-L5 wave 4e: fit, fit_transform, transform and inverse_transform run over the decomposition
# member with the view hold (providers/python/member_decomposition_boundary_door.mojo `pca_public_*`).
from providers.python.member_decomposition_boundary_door import pca_public_fit, pca_public_query
from x_decomp.pca_descriptor_boundary_run import pca_mode, pca_vendor
from bindings.pca_archive_pack import pca_archive_save, pca_archive_load
from bindings.pca_keys_unpack import (
    pca_keys, PCA_OPN_LOAD, PCA_OPN_TRANSFORM, PCA_OPN_INVERSE_TRANSFORM, PCA_OPN_FIT, PCA_OPN_FIT_TRANSFORM,
    PCA_OPN_SAVE, PCA_OPN_INITIALIZE, PCA_OPN_GET_PARAMS, PCA_OPN_SET_PARAMS, PCA_OPN_IS_FITTED,
    PCA_OPN_NUMERIC_MODE_USED, PCA_OPN_VENDOR_USED,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item

#: The classes pca_c's ladder raised before the B3 conversion (bindings/py_error_raise.mojo): a pending caller
#: exception restored; NotFittedError as the context's class (args item 3); these; else ValueError.
comptime _PCA_ERRORS = (ERR_PENDING | ERR_NOT_FITTED_CTX | ERR_TYPE | ERR_NOT_IMPLEMENTED | ERR_IMPORT | ERR_ATTRIBUTE
                        | ERR_RUNTIME)


def _pca_admitted(b: PythonObject, model: PythonObject, loading: Bool, context: PythonObject) raises -> Bool:
    var nk = pca_keys()
    # PCA itself or an ordinary subclass of it (HostPCA, a user's class):
    # the class's MRO, read through type's own descriptor, holds PCA.
    # `b` is the builtins module the entry already admitted this call (one
    # module check per call, not two).
    var cls = model if loading else py_type(model)
    if py_type(cls) is not b.type:
        return False
    var target = py_item(context, nk[].k_pca_class)
    if py_type(target) is not b.type:
        return False
    # CPython's own subtype test walks the same tp_mro by identity in one
    # native call (no MRO tuple fetch or per-row Python indexing).
    # Resolved once per process in the shared table (pass 2), not by name per call.
    var t = cpython_table()
    return t[].PyType_IsSubtype(cls._obj_ptr, target._obj_ptr) != 0


def pca_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var call = c_entry_args(args_ptr, 4,
                                "TypeError: pca_native_call requires model, operation, arguments and connected context")
        var model = call[0]
        var b = native_loaded_module("builtins")
        if py_type(call[1]) is not b.str or py_type(call[2]) is not b.tuple:
            raise Error("TypeError: native PCA operation and argument tuple are required")
        var nk = pca_keys()
        var operation = py_op_code(nk[].ops, call[1])
        var args = call[2]
        var context = call[3]
        if py_type(context) is not b.dict:
            raise Error("TypeError: native PCA requires connected context")
        var loading = operation == PCA_OPN_LOAD
        if not _pca_admitted(b, model, loading, context):
            raise Error("TypeError: the native PCA owner requires a PCA instance")
        classical_connect_numpy(context)
        var result = PythonObject(None)
        if loading:
            _ = pca_dictionary(context)
            result = pca_archive_load(model, args[0], context)
            return result.steal_data()
        if operation == PCA_OPN_TRANSFORM or operation == PCA_OPN_INVERSE_TRANSFORM:
            # The query's native PCA provider owns sparse/pandas/Torch and
            # ordinary buffer admission. Sequential's narrower generic
            # admission must not preempt those supported native paths.
            result = pca_public_query(model, args[0], operation == PCA_OPN_INVERSE_TRANSFORM, context)
            return result.steal_data()
        if operation == PCA_OPN_FIT or operation == PCA_OPN_FIT_TRANSFORM:
            result = pca_public_fit(model, args, operation == PCA_OPN_FIT_TRANSFORM, context)
            return result.steal_data()
        # Archive paths use the strict shared native path/file admission;
        # other legacy operations retain their existing generic admission.
        if operation != PCA_OPN_SAVE:
            sequential_admit_value(args, context)
        var fields = pca_fields(model, context)
        if operation == PCA_OPN_INITIALIZE:
            result = pca_initialize(model, args, context)
        elif operation == PCA_OPN_GET_PARAMS:
            result = pca_get_params(model, context)
        elif operation == PCA_OPN_SET_PARAMS:
            result = pca_set_params(model, args[0], context)
        elif operation == PCA_OPN_IS_FITTED:
            result = classical_is_fitted(model)
        elif operation == PCA_OPN_SAVE:
            result = pca_archive_save(model, args[0], context)
        else:
            if py_get(context, nk[].k_ndarray) is None:
                raise Error("ImportError: mojolearn: PCA requires optional NumPy support. Install it with: "
                            + 'python -m pip install "mojolearn[numpy]" ("mojolearn[verify]" also includes NumPy).')
            var entries = pca_entries(model, fields, context)
            if operation == PCA_OPN_NUMERIC_MODE_USED:
                result = PythonObject("identical" if pca_mode(entries) == 1 else "fast")
            elif operation == PCA_OPN_VENDOR_USED:
                result = PythonObject(pca_vendor(entries))
            else:
                raise Error("unknown private PCA operation")
        return result.steal_data()
    except error:
        return native_error_raise_ctx(error, _PCA_ERRORS, args_ptr, 3)
