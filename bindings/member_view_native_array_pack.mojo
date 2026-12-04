# SPDX-License-Identifier: Apache-2.0
"""PACK of THE VIEW HOLD for a family whose public fitted arrays are ALWAYS
mojolearn `Array`s, never ndarrays (lane typed-core-L1, wave 4): the old
doors of the x_linear families (Lasso / ElasticNet, ...) allocated their
fitted arrays with `admitted_array` ("never an ndarray"), so their views keep
that type with or without NumPy.

`member_view_native_array3(pin, address, a, b, c, typestr, context)`: the
3-D form of bindings/member_view_array_pack.mojo `member_view_native_array`
(the one body of the 1-D / 2-D view, which every family imports from there).
The duplicate 1-D / 2-D body this module held was removed by the lane
typed-core-L1 audit (2026-12-04): the shared one is the same calls.

SERIAL BY NATURE: one Array per published block, once per fit.
"""
from std.python import Python, PythonObject
from bindings.admitted_input_unpack import admitted_raw_view
from bindings.classical_keys_unpack import classical_keys
from bindings.native_array_storage_admission_door import array_storage_admit
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.py_balanced import py_item, py_setattr


def member_view_native_array3(pin: PythonObject, address: Int, a: Int, b: Int, c: Int, typestr: String,
    context: PythonObject) raises -> PythonObject:
    """bindings/member_view_array_pack.mojo `member_view_native_array` with the C-order shape (a, b, c) (lane
    typed-core-L1 wave 4e: ElasticNetCV's `mse_path_` over a list of l1
    ratios, which the old pack allocated (L, grid, folds)). The same calls;
    a separate body so the 1-D / 2-D one builds nothing more per view."""
    var itemsize = 8 if typestr == "<f8" else 4
    var count = a * b * c
    var nbytes = count * itemsize
    if address == 0 and nbytes != 0:
        raise Error("RuntimeError: mojolearn: a fitted block has no words")
    var view = admitted_raw_view(address, nbytes, False, typestr)
    var nk = classical_keys()
    var cls = py_item(context, nk[].k_array_class)
    _ = array_storage_admit(cls, cls, py_item(context, nk[].k_array_storage_slots), "Array native output")
    var array = native_storage_allocate(cls)
    py_setattr(array, "_store", PythonObject(None))
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", pin)
    py_setattr(array, "_mv", view)
    py_setattr(array, "_addr", PythonObject(address))
    py_setattr(array, "_readonly", PythonObject(False))
    py_setattr(array, "shape", Python.tuple(a, b, c))
    py_setattr(array, "dtype", PythonObject(typestr))
    py_setattr(array, "ndim", PythonObject(3))
    py_setattr(array, "size", PythonObject(count))
    py_setattr(array, "nbytes", PythonObject(nbytes))
    py_setattr(array, "itemsize", PythonObject(itemsize))
    py_setattr(array, "strides", Python.tuple(b * c * itemsize, c * itemsize, itemsize))
    py_setattr(array, "order", PythonObject("C"))
    return array
