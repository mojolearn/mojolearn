# SPDX-License-Identifier: Apache-2.0
"""PACK of THE VIEW HOLD for a family whose public fitted arrays are ALWAYS
mojolearn `Array`s, never ndarrays (lane typed-core-L1, wave 4): the old
doors of the x_linear families (Lasso / ElasticNet, ...) allocated their
fitted arrays with `admitted_array` ("never an ndarray"), so their views keep
that type with or without NumPy.

`member_view_native_array(pin, address, rows, cols, typestr, context)` is
bindings/member_view_array_pack.mojo `member_view_array` WITHOUT its final
`numpy.asarray`: a writable mojolearn Array over the block's words
(`admitted_raw_view`, no copy) whose `_pin` slot holds `pin` (the
`MemberHeldOwner`). ASK (RESULT pyout-w4-L1): the shared hold file's owner
makes `member_view_array` this function plus the NumPy step, so the Array is
built in one place; until then the two bodies are the same calls.

`cols == 0` makes a 1-D array of `rows` words. `typestr` is "<f4" or "<f8".

SERIAL BY NATURE: one Array per published block, once per fit.
"""
from std.python import Python, PythonObject
from bindings.admitted_input_unpack import admitted_raw_view
from bindings.classical_keys_unpack import classical_keys
from bindings.native_array_storage_admission_door import array_storage_admit
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.py_balanced import py_item, py_setattr


def member_view_native_array(pin: PythonObject, address: Int, rows: Int, cols: Int, typestr: String,
    context: PythonObject) raises -> PythonObject:
    """A writable public mojolearn Array over `rows` x `cols` words at
    `address` (a member state's EXPORT block), kept alive by `pin`."""
    var itemsize = 8 if typestr == "<f8" else 4
    var count = rows * (1 if cols == 0 else cols)
    var nbytes = count * itemsize
    if address == 0 and nbytes != 0:
        raise Error("RuntimeError: mojolearn: a fitted block has no words")
    var view = admitted_raw_view(address, nbytes, False, typestr)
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
    return array
