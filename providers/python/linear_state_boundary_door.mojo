# SPDX-License-Identifier: Apache-2.0
"""Lifetime pins for typed linear model records at the Python boundary.

The shared weak model-record table owns this envelope. RUN receives a copy
of its native state, and cannot access the Python owners retained here.
Public fitted buffers remain writable; each operation reconciles their
admitted descriptors before taking its immutable native snapshot.
"""
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder, lookup_py_type_object
from bindings.py_type_registry import py_type_absent, py_type_attach
from bindings.native_owner_registry_unpack import register_native_owner_type
from bindings.native_owner_registry_pack import borrowed_native_owner
from bindings.classical_arrays_door import classical_address
from core.linear_model_state import LinearModelState
from core.linear_registry import LINEAR_STATES
from core.state_registry import StateHandle

comptime _LINEAR_STATE_SLOT = "linear_model_state_v1"


struct LinearStateOwner(Movable, Writable):
    var handle: StateHandle
    var coefficients: PythonObject
    var means: PythonObject

    def __init__(out self, state: LinearModelState, coefficients: PythonObject, means: PythonObject) raises:
        self.handle = LINEAR_STATES.insert(state.copy())
        self.coefficients = coefficients
        self.means = means

    def __del__(deinit self):
        try:
            LINEAR_STATES.release(self.handle)
        except:
            pass  # Preserve quiet finalization; stale explicit release is refused.
        # Registry removal precedes destruction of the borrowed buffer pins.
        _ = self.coefficients
        _ = self.means

    def write_to(self, mut writer: Some[Writer]):
        writer.write("LinearStateOwner(handle=", self.handle.index, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


# TOMBSTONE (lane typed-core-L1, wave 3, 2026-12-04): linear_state_owner,
# linear_state_publish, linear_state_clear, LinearStateCall and
# linear_state_refresh are deleted: LinearRegression / Ridge hold their fitted
# state as a member state (bindings/member_held_view_door.mojo, THE VIEW HOLD)
# and their public arrays are its views. Code recoverable at fe49734640.
# `LinearStateOwner` and its registration stay until the entry binding
# bindings/_mojolearn_runtime_classical_host.mojo:41,124 drops them (an ask:
# entry bindings are not a lane's to edit); nothing constructs it now.


def linear_state_owner_pins(value: Int, index: Int) abi("C") -> Int:
    if not value or index < -1 or index > 1:
        return -1
    try:
        var owner = borrowed_native_owner(value)
        var native = owner.downcast_value_ptr[LinearStateOwner]()
        var result = 2
        if index == 0:
            result = Int(native[].coefficients._obj_ptr)
        elif index == 1:
            result = Int(native[].means._obj_ptr)
        _ = owner
        return result
    except:
        return -1


def register_linear_state_owner(mut module: PythonModuleBuilder) raises:
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[LinearStateOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[LinearStateOwner]("_LinearStateOwner")
        return
    py_type_attach(module.module, "_LinearStateOwner", existing)


def register_linear_state_owner_identity(published: PythonObject) raises:
    # After PythonModuleBuilder.finalize() only: Mojo 1.2 creates the type
    # object in finalize() (bindings/native_owner_registry.mojo).
    register_native_owner_type[LinearStateOwner](published, linear_state_owner_pins)
