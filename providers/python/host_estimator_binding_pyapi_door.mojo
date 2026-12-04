# SPDX-License-Identifier: Apache-2.0
# Import-connected saved-host routes. An inherited public method must keep
# its CPU owner even when the installation also has a GPU numeric-mode set.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_loaded_module_door import _loaded_fields
from bindings.py_balanced import py_type, py_get
from bindings.mode_metadata_native_door import _fields
from bindings.classical_attributes_door import _type_mro
from bindings.member_owner_unpack import member_host_only
from providers.python.estimator_binding_pyapi_door import (
    estimator_binding, estimator_binding_host, estimator_binding_mode, estimator_checked_mode,
)


def host_estimator_binding(model: PythonObject, name: String, requested: PythonObject,
                           context: PythonObject) raises -> PythonObject:
    var records = py_get(context, "family_host_binding_connections")
    if records is None or model is None:
        return PythonObject(None)
    var b = builtin_types()
    if py_type(records) is not b[].t_tuple:
        raise Error("TypeError: saved host binding records must retain their native tuple")
    var ancestry = _type_mro(py_type(model))
    for i in range(len(ancestry)):  # driver-loop: admitted class ancestry, once per public operation
        for j in range(len(records)):  # driver-loop: fixed import-connected host family inventory
            var record = records[j]
            if py_type(record) is not b[].t_tuple or len(record) != 5:
                raise Error("TypeError: saved host binding record changed")
            if ancestry[i] is not record[0]:
                continue
            if py_type(record[1]) is not b[].t_str or String(record[1]) != name:
                raise Error("ImportError: saved host class has no connected CPU binding for " + name)
            if requested is not None and (py_type(requested) is not b[].t_str or String(requested) != "identical"):
                raise Error("ValueError: saved model runs IDENTICAL only on the host")
            var module = record[2]
            if py_type(module) is b[].t_str:
                raise Error(String(module))
            # Native namespace access admits all keys and rejects module hooks.
            # Retained export identities prevent a replacement from changing
            # this CPU route or introducing a Python callback.
            var fields = _loaded_fields(module)
            var exports = record[3]
            if py_type(exports) is not b[].t_tuple:
                raise Error("TypeError: saved host binding exports changed")
            for k in range(len(exports)):  # driver-loop: connected native export identities
                var item = exports[k]
                if py_type(item) is not b[].t_tuple or len(item) != 2 or py_type(item[0]) is not b[].t_str:
                    raise Error("TypeError: saved host binding export record changed")
                if py_get(fields, item[0]) is not item[1]:
                    raise Error("TypeError: saved host binding export changed after connection")
            if py_type(record[4]) is not b[].t_str:
                raise Error("TypeError: saved host binding mode reader changed")
            return estimator_checked_mode(module, String(record[4]), name, "identical")
    return PythonObject(None)


def host_estimator_binding_mode(model: PythonObject, requested: PythonObject, name: String,
                                context: PythonObject) raises -> PythonObject:
    var host = host_estimator_binding(model, name, requested, context)
    if host is not None:
        return host
    return estimator_binding_mode(requested, name, context)


def host_estimator_binding_current(model: PythonObject, name: String,
                                   context: PythonObject) raises -> PythonObject:
    var mode = py_get(_fields(model), "numeric_mode") if model is not None else PythonObject(None)
    return host_estimator_binding_mode(model, mode, name, context)


def estimator_member_binding(model: PythonObject, name: String, context: PythonObject,
                             check_mode: Bool = True) raises -> PythonObject:
    """UNPACK of a member admission (lane mf-iterimp3b, 2026-11-23): the image
    a family's member binds for `model`. An explicit Host* class (its OWN
    host-only word, bindings/member_owner_unpack.mojo `member_host_only`):
    the exact CPU module its saved-host route connected at import
    (`host_estimator_binding`: HostDBSCAN, HostAgglomerativeClustering,
    HostSpectralClustering), else the CPU identical module of `name`
    (`estimator_binding_host`, its refusal of a saved non-identical mode
    first), never the device image its `device` field would select. Any other
    class: the estimator's binding route (`estimator_binding`), as before.
    Once per member admission; a member's calls never come back here."""
    if not member_host_only(model):
        return estimator_binding(model, name, context, check_mode)
    var host = host_estimator_binding(model, name, py_get(_fields(model), "numeric_mode"), context)
    if host is not None:
        return host
    return estimator_binding_host(model, name, context, check_mode)
