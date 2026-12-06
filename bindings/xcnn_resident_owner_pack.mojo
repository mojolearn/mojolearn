# SPDX-License-Identifier: Apache-2.0
"""The native owner of one CNN layer's resident table (lane XCS, wave 7).

`XcnnResidentOwner` holds one Python-free x_cnn/resident_table.mojo `XcnnResidentTable` and nothing else: no Python
object, so no field or view it sits in can form a cycle through it (bindings/member_held_view_door.mojo, THE CYCLE
RULE). It sits in the layer's `_dev` field, where the Python `_Dev` object sat (python/mojolearn/_cnn_common.py):
the layer's death drops it once, and its `__del__` frees every handle the table still holds, in table order, the GIL
released around each free, and nothing while the interpreter tears down (the rule and the calls of the `_Dev`
finalizer, bindings/xcnn_native_pack.mojo `dev_finalize`).

The type is registered ONCE, by `_mojolearn_runtime_xseq_host` (the image that publishes `xcnn_native_call`, the only
door that allocates it), the pattern of bindings/xcnn_graph_store_owner_pack.mojo. SERIAL BY NATURE: one type
registration per process; one owner per layer and binding.
"""
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder, lookup_py_type_object, ExceptionType, raise_python_exception
from std.python._cpython import GILReleased, PyObjectPtr
# THE DEVICE-WORK LOCK (audit-device-lock; core/device_work_lock.mojo): the finalizer's device frees hold the lock
# inside the GIL release (a free racing another thread's launch on the context was the doubt it closes)
from bindings.py_device_work_released import DeviceWorkReleased
from bindings.py_type_registry import py_type_absent, py_type_attach
from bindings.py_balanced import py_type
from bindings.native_loaded_module_door import native_interpreter_finalizing
from x_cnn.resident_table import XcnnResidentTable
from x_cnn.tensor_run import xcnn_tensor_run_free


struct XcnnResidentOwner(Movable, Writable):
    """One layer's resident arrays on one binding."""

    var table: XcnnResidentTable

    def __init__(out self, var table: XcnnResidentTable):
        self.table = table^

    def __del__(deinit self):
        # tp_dealloc holds the GIL. Never raises: a failed free ends the walk, as the `_Dev` finalizer's one `try`
        # did; during interpreter teardown nothing is released (the process is ending).
        # The record is taken WHOLE out of `self` first (the owner's only field): a field read out of the middle of a
        # value being destroyed does not compile (first compile, 2026-12-05).
        var table = self.table^
        try:
            if native_interpreter_finalizing():
                return
            var entry = table.entry
            for i in range(len(table.handles)):  # driver-loop: release the owner's native allocation handles
                var word = table.handles[i]
                var py = Python()
                with DeviceWorkReleased():
                    xcnn_tensor_run_free(entry, word)
        except:
            pass

    def write_to(self, mut writer: Some[Writer]):
        writer.write("XcnnResidentOwner(native)")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def xcnn_resident_reduce_ex_c(py_self: PyObjectPtr, args: PyObjectPtr, kwargs: PyObjectPtr) abi("C") -> PyObjectPtr:
    """`owner.__reduce_ex__(protocol)`: always TypeError "cannot pickle 'module' object", the words pickle and
    copy.deepcopy of a layer raised at f2ed0dbf1e when they reached the old `_Dev` (its `b` field
    was the binding module). Without it they name this type. The error path only: no resident call reaches it."""
    return raise_python_exception(Error("cannot pickle 'module' object"), ExceptionType.TypeError)


def register_xcnn_resident_owner(mut module: PythonModuleBuilder) raises:
    """Module setup of the ONE registering image (before `finalize()`)."""
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[XcnnResidentOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = (
            module.add_type[XcnnResidentOwner]("_XcnnResidentOwner")
            .def_py_c_method(xcnn_resident_reduce_ex_c, "__reduce_ex__",
                "__reduce_ex__($self, protocol)\n--\n\nA layer's resident arrays are not picklable (TypeError).")
        )
        return
    py_type_attach(module.module, "_XcnnResidentOwner", existing)


def xcnn_resident_is(value: PythonObject) raises -> Bool:
    """`value` is an `XcnnResidentOwner` (one registered-type compare; the test `downcast_value_ptr` makes)."""
    return py_type(value) is lookup_py_type_object[XcnnResidentOwner]()


def xcnn_resident_new(var table: XcnnResidentTable) raises -> PythonObject:
    """A new owner of `table` (an empty table of one binding)."""
    return PythonObject(alloc=XcnnResidentOwner(table^))
