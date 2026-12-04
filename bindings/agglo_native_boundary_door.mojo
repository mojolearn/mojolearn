# SPDX-License-Identifier: Apache-2.0
"""Agglomerative provider, buffer and retained-reference unpack/pack boundary."""
from std.python import Python, PythonObject
from bindings.native_owner_registry_pack import borrowed_native_owner
from std.python._cpython import GILReleased, PyObjectPtr, ExternalFunction
from bindings.py_balanced import py_get, py_setitem, py_type
from bindings.native_loaded_module_door import native_interpreter_finalizing
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from bindings.native_owner_lifetime_door import native_release_admit
from bindings.py_cpython_table import cpython_table
from bindings.optimizer_public_words_unpack import stash_python_error
from core.shared_slot import SharedSlot
from bindings.classical_arrays_door import classical_address, classical_wrap_layout
from bindings.native_array_storage_door import native_array_zeros
from bindings.p3nc_fitted_freeze_unpack import fitted_is_freezable, fitted_freeze
from bindings.dbscan_native_boundary_unpack import DBSCANConnection
from providers.python.compiled_binding_snapshot_pyapi_door import CompiledBindingSnapshot
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_connect_once
from providers.python.hierarchy_solver_descriptor_pyapi_pack import hierarchy_solver_admit
from providers.python.hierarchy_cluster_descriptor_pyapi_pack import hierarchy_cluster_admit
from providers.python.x_neighbors_admission_pyapi_door import xn_is_module, xn_module
from core.native_array_layout import NativeArrayLayout, native_array_code
from core.neighbors_native_driver import XnDriver
from core.dbscan_native_api import DBSCAN_CAP_RESIDENT
from core.agglo_native_api import (
    AggloSolverRequest, AggloClusterRequest, AggloZeroRowsRequest,
    AggloSolverDriver, AggloClusterDriver, AggloZeroRowsDriver,
    agglo_reference_request, agglo_query_request, agglo_resident_query,
)
from core.agglo_native_state import AggloReferenceKey, AggloReferenceState
from x_neighbors.descriptor_schema import XN_ABI_NAME, XN_OPERATION_COUNT
from bindings.py_optional import py_present


@fieldwise_init
struct AggloSolverConnection(Movable):
    var provider: PythonObject
    var driver: AggloSolverDriver

    def __init__(out self, binding: PythonObject) raises:
        self.provider = hierarchy_solver_admit(binding)
        var native = self.provider.downcast_value_ptr[CompiledBindingSnapshot]()[].provider
        self.driver = AggloSolverDriver(native.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)


struct AggloClusterConnection(Movable):
    var provider: PythonObject
    var driver: AggloClusterDriver

    def __init__(out self, binding: PythonObject) raises:
        self.provider = hierarchy_cluster_admit(binding)
        var native = self.provider.downcast_value_ptr[CompiledBindingSnapshot]()[].provider
        self.driver = AggloClusterDriver(native.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)


struct AggloZeroRowsConnection(Movable):
    var provider: PythonObject
    var driver: AggloZeroRowsDriver

    def __init__(out self, binding: PythonObject) raises:
        var module = xn_module(binding)
        var provider: PythonObject
        if xn_is_module(binding):
            provider = neural_descriptor_connect_once(module, "x_neighbors_native_api_v1",
                String(XN_ABI_NAME), XN_OPERATION_COUNT)
        else:
            provider = binding.downcast_value_ptr[CompiledBindingSnapshot]()[].provider
        self.driver = AggloZeroRowsDriver(XnDriver(provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry))
        self.provider = provider
        _ = module
        _ = binding


def agglo_array(shape: List[Int], typestr: String, context: PythonObject) raises -> PythonObject:
    var layout = NativeArrayLayout(shape.copy(), 4)
    var storage = native_array_zeros(native_array_code(typestr), layout.count)
    return classical_wrap_layout(storage, layout, typestr, context)


comptime _AggloHash = ExternalFunction["PyObject_Hash", def(PyObjectPtr) thin abi("C") -> Int]
comptime _AggloRepr = ExternalFunction["PyObject_Repr", def(PyObjectPtr) thin abi("C") -> PyObjectPtr]


struct AggloScalarAPI(Defaultable, Movable):
    var hash_value: _AggloHash.type
    var repr_value: _AggloRepr.type

    def __init__(out self):
        ref cpy = Python().cpython()
        self.hash_value = _AggloHash.load(cpy.lib.borrow())
        self.repr_value = _AggloRepr.load(cpy.lib.borrow())


comptime AGGLO_SCALAR_API = SharedSlot[AggloScalarAPI, "MojolearnAggloScalarAPIV1"]


def agglo_hash_admitted(value: PythonObject) raises:
    # Preserve the former exact-dictionary unhashable-option refusal without
    # looking up a replaceable Python callable in builtins.
    var result = AGGLO_SCALAR_API.get_or_create_ptr()[].hash_value(value._obj_ptr)
    _ = value
    if result == -1:
        var failure = stash_python_error()
        raise failure^


def agglo_integer_admitted(value: PythonObject) raises -> Int:
    var pointer = cpython_table()[].PyNumber_Long(value._obj_ptr)
    if not pointer:
        var failure = stash_python_error()
        raise failure^
    var converted = PythonObject(from_owned=pointer)
    var result = Int(py=converted)
    _ = value
    return result


def agglo_float_admitted(value: PythonObject) raises -> Float64:
    var pointer = cpython_table()[].PyNumber_Float(value._obj_ptr)
    if not pointer:
        var failure = stash_python_error()
        raise failure^
    var converted = PythonObject(from_owned=pointer)
    var result = Float64(py=converted)
    _ = value
    return result


def agglo_scalar_repr(value: PythonObject, context: PythonObject) raises -> String:
    # hierarchy_settings already admits exact single-item numeric arrays for
    # truth/comparison. NumPy array repr can invoke global Python formatters.
    if py_type(value) is py_get(context, "ndarray"):
        return "<native scalar array>"
    var pointer = AGGLO_SCALAR_API.get_or_create_ptr()[].repr_value(value._obj_ptr)
    if not pointer:
        var failure = stash_python_error()
        raise failure^
    var rendered = PythonObject(from_owned=pointer)
    var result = String(py=rendered)
    _ = value
    return result


def agglo_publish(fields: PythonObject, name: String, value: PythonObject, context: PythonObject) raises:
    lifecycle_admit_fields(fields)
    var old = py_get(fields, name)
    if old is not value:
        native_release_admit(old, context)
    py_setitem(fields, name, value)


# TOMBSTONE: AggloBindings, `agglo_solver_run` / `agglo_cluster_run` / `agglo_zero_rows_run`,
# AggloReferenceOwner, AggloHolder (the model's `_resident_holder`), their pins functions,
# `agglo_holder*`, `agglo_release`, `agglo_fresh_holder`, `_agglo_prepare`, `agglo_reference_owner`,
# `agglo_mint` and `agglo_reference_labels` deleted by lane typed-core-L4 wave 4d: AgglomerativeClustering's
# fit and predict are an adapter over the hierarchy member, whose state owns the reference rows and their
# resident copy (hierarchy/hierarchy_member.mojo). Restore: code recoverable at 5f585a7657
# (git show 5f585a7657:bindings/agglo_native_boundary_door.mojo).
