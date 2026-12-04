# SPDX-License-Identifier: Apache-2.0
"""PACK of THE VIEW HOLD for a family whose public fitted arrays are
mojolearn Arrays with or without NumPy (the old doors' `family_array` /
`classical_wrap_layout` outputs) and may be frozen (`fitted_freeze`).

`member_family_view(pin, address, rows, cols, typestr, readonly, context)`
is bindings/member_view_array_pack.mojo `member_view_array` without its
NumPy branch and with the `_readonly` word: a view of a member state's
EXPORT block (`admitted_raw_view`, no copy) whose `_pin` slot holds the
held owner. Moved unchanged out of providers/python/member_kmeans_boundary_door.mojo
(`_kmeans_view_array`, lane typed-core-L4 wave 4) so KMeans and DBSCAN share
it. ASK (lane 8 owns member_view_array_pack.mojo): give `member_view_array`
`numpy` and `readonly` words, then this file goes.
"""
from std.python import Python, PythonObject
from bindings.admitted_input_unpack import admitted_raw_view
from bindings.classical_keys_unpack import classical_keys
from bindings.native_array_storage_admission_door import array_storage_admit
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.py_balanced import py_item, py_setattr


def member_family_view(pin: PythonObject, address: Int, rows: Int, cols: Int, typestr: String, readonly: Bool,
    context: PythonObject) raises -> PythonObject:
    """A public mojolearn Array over `rows` x `cols` words of a member state's
    EXPORT block, pinned by the held owner `pin`; `readonly`: the old door's
    frozen `cluster_centers_` (`fitted_freeze`: `_readonly` set). KMeans'
    fitted attributes are mojolearn Arrays with or without NumPy (the old
    door's `family_array`), so unlike bindings/member_view_array_pack.mojo
    `member_view_array` this never returns an ndarray. ASK (lane 8 owns that
    file): `member_view_array` with `numpy` and `readonly` words, then this
    helper goes. `cols == 0`: a 1-D array of `rows` words. `typestr`: "<f4"
    or "<i4" (four-byte words)."""
    var itemsize = 4
    var count = rows * (1 if cols == 0 else cols)
    var shape = Python.tuple(rows) if cols == 0 else Python.tuple(rows, cols)
    var strides = Python.tuple(itemsize) if cols == 0 else Python.tuple(cols * itemsize, itemsize)
    return _family_view(pin, address, count, shape, strides, 1 if cols == 0 else 2, typestr, readonly, context)


def member_family_view_shape(pin: PythonObject, address: Int, shape: List[Int], typestr: String, readonly: Bool,
    context: PythonObject) raises -> PythonObject:
    """`member_family_view` of rank 1 to 3 (lane typed-core-L4 wave 4g: the
    mixtures' k x d x d precision factors and by-type covariances): a C-order
    view of `shape` over a member state's EXPORT block, pinned by `pin`."""
    var itemsize = 4
    var rank = len(shape)
    var dims: PythonObject
    var strides: PythonObject
    var count: Int
    if rank == 1:
        count = shape[0]
        dims = Python.tuple(shape[0])
        strides = Python.tuple(itemsize)
    elif rank == 2:
        count = shape[0] * shape[1]
        dims = Python.tuple(shape[0], shape[1])
        strides = Python.tuple(shape[1] * itemsize, itemsize)
    elif rank == 3:
        count = shape[0] * shape[1] * shape[2]
        dims = Python.tuple(shape[0], shape[1], shape[2])
        strides = Python.tuple(shape[1] * shape[2] * itemsize, shape[2] * itemsize, itemsize)
    else:
        raise Error("RuntimeError: mojolearn: a fitted view has rank 1 to 3")
    return _family_view(pin, address, count, dims, strides, rank, typestr, readonly, context)


def _family_view(pin: PythonObject, address: Int, count: Int, shape: PythonObject, strides: PythonObject, ndim: Int,
    typestr: String, readonly: Bool, context: PythonObject) raises -> PythonObject:
    var itemsize = 4
    var nbytes = count * itemsize
    if address == 0 and nbytes != 0:
        raise Error("RuntimeError: mojolearn: a fitted block has no words")
    var view = admitted_raw_view(address, nbytes, False, typestr)
    var ck = classical_keys()
    var cls = py_item(context, ck[].k_array_class)
    _ = array_storage_admit(cls, cls, py_item(context, ck[].k_array_storage_slots), "Array native output")
    var array = native_storage_allocate(cls)
    py_setattr(array, "_store", PythonObject(None))
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", pin)
    py_setattr(array, "_mv", view)
    py_setattr(array, "_addr", PythonObject(address))
    py_setattr(array, "_readonly", PythonObject(readonly))
    py_setattr(array, "shape", shape)
    py_setattr(array, "dtype", PythonObject(typestr))
    py_setattr(array, "ndim", PythonObject(ndim))
    py_setattr(array, "size", PythonObject(count))
    py_setattr(array, "nbytes", PythonObject(nbytes))
    py_setattr(array, "itemsize", PythonObject(itemsize))
    py_setattr(array, "strides", strides)
    py_setattr(array, "order", PythonObject("C"))
    return array
