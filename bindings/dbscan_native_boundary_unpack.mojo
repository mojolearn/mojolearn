# SPDX-License-Identifier: Apache-2.0
# DBSCAN boundary, UNPACK side: the provider connection and the model's
# `_resident_holder` (its admission and release; since lane typed-core-L4
# wave 4c it never holds a resident owner: the density member state owns the
# core rows and their resident copy). PACK is
# bindings/dbscan_native_boundary_pack.mojo. (The two were
# bindings/dbscan_native_boundary_door.mojo.)
from std.python import PythonObject
from bindings.native_owner_registry_pack import borrowed_native_owner
from bindings.py_balanced import py_fields, py_get
from bindings.public_lifecycle_owner_door import lifecycle_admit_fields
from providers.python.neural_descriptor_pyapi_door import NeuralDescriptorProvider, neural_descriptor_connect_once
from core.dbscan_native_api import DBSCAN_NATIVE_ABI, DBSCAN_NATIVE_COUNT, DBSCAN_CAPABILITIES, DBSCANNativeDriver


struct DBSCANConnection(Movable):
    var provider: PythonObject
    var driver: DBSCANNativeDriver
    var capabilities: Int

    def __init__(out self, binding: PythonObject) raises:
        self.provider = neural_descriptor_connect_once(binding, "dbscan_native_api_v1", String(DBSCAN_NATIVE_ABI), DBSCAN_NATIVE_COUNT)
        self.driver = DBSCANNativeDriver(self.provider.downcast_value_ptr[NeuralDescriptorProvider]()[].record[0].entry)
        self.capabilities = self.driver.metadata(DBSCAN_CAPABILITIES)


struct DBSCANHolder(Movable, Writable):
    # A boundary lifetime pin to the immutable native owner. The separate
    # owner's native state stays alive while a query pins it, even if this
    # holder is replaced. Changing this pin never changes model.__dict__.
    var resident: PythonObject

    def __init__(out self):
        self.resident = PythonObject(None)

    def write_to(self, mut writer: Some[Writer]):
        writer.write("DBSCANHolder")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def dbscan_holder_pins(value: Int, index: Int) abi("C") -> Int:
    if value == 0 or index < -1 or index >= 1:
        return -1
    try:
        var owner = borrowed_native_owner(value)
        var native = owner.downcast_value_ptr[DBSCANHolder]()
        var result = 1 if index == -1 else Int(native[].resident._obj_ptr)
        _ = owner
        return result
    except:
        return -1


def dbscan_holder_empty() raises -> PythonObject:
    var holder = DBSCANHolder()
    return PythonObject(alloc=holder^)


def dbscan_holder_admit(value: PythonObject) raises:
    if value is not None:
        try:
            _ = value.downcast_value_ptr[DBSCANHolder]()
        except:
            raise Error("TypeError: DBSCAN residency requires its native holder")


def dbscan_release(model: PythonObject) raises:
    var fields = py_fields(model)
    lifecycle_admit_fields(fields)
    var holder = py_get(fields, "_resident_holder")
    dbscan_holder_admit(holder)
    if holder is not None:
        holder.downcast_value_ptr[DBSCANHolder]()[].resident = PythonObject(None)
    _ = holder


# TOMBSTONE: DBSCANReferenceOwner (the per-model resident core rows), its pins
# function, `dbscan_run_fit` / `dbscan_run_count` / `dbscan_run_gather`,
# `_dbscan_prepare` and `dbscan_reference_owner` deleted by lane typed-core-L4
# wave 4c (DBSCAN is an adapter over the density member, whose state owns the
# core rows and their resident copy: dbscan/density_member.mojo).
# Restore: code recoverable at 1d40b36423 (git show 1d40b36423:bindings/dbscan_native_boundary_unpack.mojo).
