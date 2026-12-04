# SPDX-License-Identifier: Apache-2.0
# Native PCA constructor and scalar-parameter metadata. Public activation is
# separate: this private owner does not replace inherited Python API wrappers.
# The PACK half of the former `bindings/pca_metadata.mojo` (fence-flip-2 split, 2026-11-12);
# the UNPACK half is `bindings/pca_metadata_unpack.mojo`.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import NativeModules
from bindings.sequential_description_unpack import sequential_fields
from bindings.sequential_admission_door import sequential_admit_value
from bindings.py_balanced import py_call, py_contains, py_get, py_setitem, py_type
from bindings.member_held_view_door import member_held_drop


from bindings.pca_metadata_unpack import (
    pca_fields,
)
from bindings.pca_keys_unpack import pca_keys
from bindings.py_balanced import py_item
from bindings.decomp_device_route_door import decomp_device_admit, decomp_route_clear


def pca_initialize(model: PythonObject, args: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = pca_keys()
    if len(args) != 11:
        raise Error("TypeError: native PCA initialization requires its eleven constructor arguments")
    # `device` is checked where it is given, before any field changes: an
    # unknown value and an explicit 'gpu' on a CPU-only installation are
    # refused in words (bindings/decomp_device_route_door.mojo). The default
    # None is one identity compare.
    decomp_device_admit(args[10], context)
    decomp_route_clear(model)
    var fields = sequential_fields(model)
    var names = Python.tuple("n_components", "copy", "whiten", "svd_solver", "tol",
                             "iterated_power", "n_oversamples", "power_iteration_normalizer",
                             "random_state", "numeric_mode", "device")
    for k in range(len(names)):  # driver-loop: over fixed constructor argument metadata
        if k != 9 or args[k] is not None or not py_contains(fields, nk[].k_numeric_mode):
            py_setitem(fields, names[k], args[k])
    return PythonObject(None)


def pca_get_params(model: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = pca_keys()
    var fields = pca_fields(model, context)
    var names = py_item(context, nk[].k_pca_parameters)
    var result = Python.dict()
    for k in range(len(names)):  # driver-loop: over alphabetized public constructor parameters
        if not py_contains(fields, names[k]):
            raise Error("TypeError: constructor parameter is not stored under its own name")
        py_setitem(result, names[k], fields[names[k]])
    return result


def pca_set_params(model: PythonObject, values: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = builtin_types()
    if py_type(values) is not b[].t_dict:
        raise Error("TypeError: PCA parameters must be a native dict")
    if len(values) == 0:
        return model
    var current = pca_get_params(model, context)
    var keys = py_call(b[].t_list, values.keys())
    for k in range(len(keys)):  # driver-loop: over caller keyword names before mutation
        var key = keys[k]
        if py_type(key) is not b[].t_str:
            raise Error("TypeError: PCA parameter names must be native strings")
        var parts = py_call(key.partition, "__")
        if not py_contains(current, parts[0]):
            raise Error("Invalid parameter '" + String(parts[0]) + "' for PCA")
        if String(parts[1]) != "":
            raise Error("AttributeError: scalar parameter has no set_params")
        if String(parts[0]) == "device":
            decomp_device_admit(values[key], context)
        py_setitem(current, key, values[key])
    decomp_route_clear(model)
    # the fitted attributes are reset below: the held member state is no longer the model's (lane typed-core-L5)
    member_held_drop(model)
    var fields = sequential_fields(model)
    var stored = py_call(b[].t_list, fields.values())
    for k in range(len(stored)):  # driver-loop: over owned values before resetting the estimator dictionary
        sequential_admit_value(stored[k], context)
    fields.clear()
    _ = py_call(fields.update, current)
    return model
