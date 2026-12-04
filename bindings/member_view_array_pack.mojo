# SPDX-License-Identifier: Apache-2.0
"""PACK of THE VIEW HOLD (bindings/member_held_door.mojo): a public fitted
array that IS a view of a member state's fitted block, pinned by the
estimator's held owner object.

`member_view_array(pin, address, rows, cols, typestr, context)`:
  * builds a mojolearn `Array` over the block's words (`PyMemoryView_FromMemory`,
    writable, no copy) whose `_pin` slot holds `pin` (the `MemberHeldOwner`),
    with no `_store` (as the x_prep mapped outputs,
    bindings/x_prep_native_owner_door.mojo `xprep_take`);
  * with NumPy connected (the context the estimator's old door read with
    `classical_numpy`), returns `numpy.asarray` of that Array: a zero-copy
    ndarray whose base is the Array (its `__array_interface__` on Python
    3.10 / 3.11, its `__buffer__` exporter on 3.12+; python/mojolearn/_array.py
    module note), so the ndarray keeps the Array and through it the owner
    alive on every supported Python version.

The owner frees the state only when the record AND every such array are
gone. An in-place write to the array writes the state's block: the next
member predict reads it.

`cols == 0` makes a 1-D array of `rows` words. `typestr` is "<f4" or "<f8".

SERIAL BY NATURE: one Array per published block, once per fit.
"""
from std.python import Python, PythonObject
from std.python._cpython import PyObjectPtr
from bindings.classical_arrays_door import classical_numpy
from bindings.classical_keys_unpack import classical_keys
from bindings.native_array_storage_admission_door import array_storage_admit
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_item, py_setattr


def member_view_array(pin: PythonObject, address: Int, rows: Int, cols: Int, typestr: String,
    context: PythonObject) raises -> PythonObject:
    """A writable public array over `rows` x `cols` words at `address` (a
    member state's EXPORT block), kept alive by `pin`."""
    var itemsize = 8 if typestr == "<f8" else 4
    var count = rows * (1 if cols == 0 else cols)
    var nbytes = count * itemsize
    if address == 0 and nbytes != 0:
        raise Error("RuntimeError: mojolearn: a fitted block has no words")
    ref cpy = Python().cpython()
    var raw = cpy.lib.get_function[PyObjectPtr]("PyMemoryView_FromMemory")(
        MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=address), nbytes, Int32(0x200))
    if not raw:
        raise cpy.unsafe_get_error()
    var bytes_view = PythonObject(from_owned=raw)
    var view = py_call(bytes_view.cast, PythonObject(String("d") if typestr == "<f8" else String("f")))
    var nk = classical_keys()
    var cls = py_item(context, nk[].k_array_class)
    _ = array_storage_admit(cls, cls, py_item(context, nk[].k_array_storage_slots), "Array native output")
    var shape = Python.tuple(rows) if cols == 0 else Python.tuple(rows, cols)
    var strides = Python.tuple(itemsize) if cols == 0 else Python.tuple(cols * itemsize, itemsize)
    var array = native_storage_allocate(cls)
    py_setattr(array, "_store", PythonObject(None))
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", pin)
    py_setattr(array, "_mv", view)
    py_setattr(array, "_addr", PythonObject(address))
    py_setattr(array, "_readonly", PythonObject(False))
    py_setattr(array, "shape", shape)
    py_setattr(array, "dtype", PythonObject(typestr))
    py_setattr(array, "ndim", PythonObject(1 if cols == 0 else 2))
    py_setattr(array, "size", PythonObject(count))
    py_setattr(array, "nbytes", PythonObject(nbytes))
    py_setattr(array, "itemsize", PythonObject(itemsize))
    py_setattr(array, "strides", strides)
    py_setattr(array, "order", PythonObject("C"))
    if not classical_numpy(context):
        return array
    return py_call(native_loaded_module("numpy").asarray, array)
