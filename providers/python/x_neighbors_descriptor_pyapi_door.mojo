# SPDX-License-Identifier: Apache-2.0
# One shared provider admission for the x_neighbors backend's existing packed
# CPU/GPU ABI. This introduces no provider class or estimator-specific transport.
from std.python import Python, PythonObject
from bindings.py_balanced import py_call, py_type
from providers.python.neural_descriptor_pyapi_door import (
    neural_descriptor_execute, neural_descriptor_connect_once,
)
from providers.python.estimator_binding_pyapi_door import estimator_binding
from providers.python.compiled_binding_snapshot_pyapi_door import CompiledBindingSnapshot
from providers.python.x_neighbors_admission_pyapi_door import xn_is_module, xn_module, xn_capabilities
from x_neighbors.descriptor_schema import xn_operation_id, XN_ABI_NAME, XN_OPERATION_COUNT


def xn_admit(binding: PythonObject) raises -> PythonObject:
    # Called by the full public native operation, never by item/iteration loops.
    if not xn_is_module(binding):
        _ = xn_module(binding)
        return binding
    # A module (fast mode, explicit internal callers) keeps its by-name
    # entries; identical public calls arrive as the admitted snapshot.
    # TOMBSTONE: MOJOLEARN_CLASSICAL_NATIVE_DISPATCH (removed without measurement: plumbing, rule 2026-11-22) deleted 2026-11-23 by lane/ab-prep-classical; code recoverable at 4d76a9e16e.
    # Restore: git apply ~/mojolearn-evidence/experiments-removed/MOJOLEARN_CLASSICAL_NATIVE_DISPATCH.patch; record in docs/TOMBSTONES.md.
    return binding


def xn_admit_arguments(args: PythonObject, context: PythonObject) raises -> PythonObject:
    var source = args[0]
    var backend = context["backend_fields"]
    if (py_type(source) is backend["_HostBinding"] or py_type(source) is backend["_NoGpuBinding"]):
        # Public functional callers may still carry an import-connected host
        # facade. Resolve its already-loaded module without invoking __getattr__.
        source = estimator_binding(PythonObject(None), "_mojolearn_x_neighbors", context)
    var binding = xn_admit(source)
    var result = Python.list(binding)
    for i in range(1, len(args)):  # driver-loop: over fixed public method arguments
        _ = py_call(result.append, args[i])
    return result


def _xn_module_provider(binding: PythonObject) raises -> PythonObject:
    """The typed x_neighbors table of a module binding (fast mode, explicit internal callers), connected once per
    module (lane typed-core-L8 wave 5b: the module case called the export `xn_<name>` by name with three boxed
    Python lists; now the same operation of the image's own table, as the admitted snapshot's case runs)."""
    var provider = neural_descriptor_connect_once(xn_module(binding), "x_neighbors_native_api_v1",
                                                  String(XN_ABI_NAME), XN_OPERATION_COUNT)
    return provider


def xn_execute(binding: PythonObject, name: String, addresses: PythonObject,
                ints: PythonObject, floats: PythonObject) raises:
    var a = List[Int]()
    var p = List[Int]()
    var f = List[Float64]()
    for i in range(len(addresses)):  # small-loop(named operation's fixed address schema)
        a.append(Int(py=addresses[i]))
    for i in range(len(ints)):  # small-loop(named operation's fixed integer schema)
        p.append(Int(py=ints[i]))
    for i in range(len(floats)):  # small-loop(named operation's fixed scalar schema)
        f.append(Float64(py=floats[i]))
    if xn_is_module(binding):
        _ = neural_descriptor_execute(_xn_module_provider(binding), xn_operation_id(name), a, p, f)
        return
    var snapshot = binding.downcast_value_ptr[CompiledBindingSnapshot]()
    _ = neural_descriptor_execute(snapshot[].provider, xn_operation_id(name), a, p, f)
