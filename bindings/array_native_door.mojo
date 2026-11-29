# SPDX-License-Identifier: Apache-2.0
# The public operations of `mojolearn.Array` (python/mojolearn/_array.py) as
# ONE native entry, `array_native_call(op, array, context, *args)` (or
# `(op, context, array, *args)` from the property-bound methods).
#
# Each operation is the former Python method, statement for statement, with
# the same CPython C calls it made (memoryview casts and tolist, array.array
# construction, struct pack/unpack, slice.indices, int(), getattr) and the
# same core helpers (cast_elements, reduce_stat, strided_copy_bytes, the
# functions `_buffer._native` resolves, captured once at connection). Results
# are byte-identical to the Python definitions, which stay only as test
# oracles outside the product (python/mojolearn/tests/_array_reference.py).
#
# A caller's own object can still run its own code where the Python method
# did: an `__index__`, `__int__` or dtype attribute of an index, a shape or a
# dtype argument. The library itself executes no Python here.
from bindings.array_from_buffer_native_door import array_from_buffer
from std.python import Python, PythonObject
from bindings.base_helpers_key_unpack import base_helpers_key
from bindings.labels_stat_boundary_pack import labels_stat_pack
from bindings.base_helpers_released_unpack import base_reduce_stat, base_equal_elements
from std.python._cpython import PyObjectPtr
from std.python.bindings import ExceptionType, raise_python_exception
from bindings.native_loaded_module_door import native_loaded_module
from bindings.native_buffer_owner_pack import native_buffer_view, native_storage_allocate
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem, py_setattr
from bindings.py_typed_call import py_call_typed
from bindings.py_cpython_table import cpython_table
from bindings.py_optional import py_present
from bindings.array_native_run import _rebuild, _prod, _c_strides, _f_strides, _both_orders, _is_int, _is_float, _address_in
from bindings.array_keys_unpack import (
    array_keys,
    ARRAY_OPN_ARGMAX,
    ARRAY_OPN_ARRAY,
    ARRAY_OPN_ASTYPE,
    ARRAY_OPN_AS_C,
    ARRAY_OPN_AS_ORDER,
    ARRAY_OPN_BOOL,
    ARRAY_OPN_BUFFER,
    ARRAY_OPN_COPY,
    ARRAY_OPN_EQ,
    ARRAY_OPN_FLAGS,
    ARRAY_OPN_FROMBYTES,
    ARRAY_OPN_FROM_BUFFER,
    ARRAY_OPN_FROM_FLAT,
    ARRAY_OPN_FROM_LIST,
    ARRAY_OPN_FULL,
    ARRAY_OPN_GETITEM,
    ARRAY_OPN_HAS_ORDER,
    ARRAY_OPN_INIT,
    ARRAY_OPN_INTERFACE,
    ARRAY_OPN_ITER,
    ARRAY_OPN_LEN,
    ARRAY_OPN_MAX,
    ARRAY_OPN_MIN,
    ARRAY_OPN_NE,
    ARRAY_OPN_OWNED,
    ARRAY_OPN_RAVEL,
    ARRAY_OPN_REDUCE,
    ARRAY_OPN_REPR,
    ARRAY_OPN_RESHAPE,
    ARRAY_OPN_ROW,
    ARRAY_OPN_SETSTATE,
    ARRAY_OPN_SUM,
    ARRAY_OPN_TOBYTES,
    ARRAY_OPN_TOLIST,
    ARRAY_OPN_VIEW_OF,
    ARRAY_OPN_REAL,
    ARRAY_OPN_IMAG,
)
from bindings.py_keys import py_op_code
from bindings.py_balanced import py_item


# ------------------------------------------------------------------ calls
#
# A caller's exception raised inside a C call (a user `__index__`, struct.pack,
# slice.indices) reaches the caller unchanged: it stays SET, as CPython's own C
# functions leave it, and the entry returns NULL for it. Nothing between the
# failing call and the entry's boundary calls into Python except reference
# releases, which preserve a pending exception.

comptime ARRAY_PYTHON_ERROR_PENDING = "mojolearn-array: a Python exception is pending"


def stash_python_error() -> Error:
    """The Error that stands for the exception the last CPython call set."""
    return Error(ARRAY_PYTHON_ERROR_PENDING)


def _raise_error(error: Error) -> PyObjectPtr:
    """Raise the Python class an error names (`ValueError: ...`) without its
    prefix, or restore a caller's pending exception unchanged."""
    var message = String(error)
    if message == ARRAY_PYTHON_ERROR_PENDING:
        return PyObjectPtr()  # the caller's exception is still set
    if message.startswith("ValueError: "):
        return raise_python_exception(Error(message[byte=12:]), ExceptionType.ValueError)
    if message.startswith("TypeError: "):
        return raise_python_exception(Error(message[byte=11:]), ExceptionType.TypeError)
    if message.startswith("IndexError: "):
        return raise_python_exception(Error(message[byte=12:]), ExceptionType("PyExc_IndexError"))
    if message.startswith("BufferError: "):
        return raise_python_exception(Error(message[byte=13:]), ExceptionType("PyExc_BufferError"))
    if message.startswith("OverflowError: "):
        return raise_python_exception(Error(message[byte=15:]), ExceptionType("PyExc_OverflowError"))
    if message.startswith("RuntimeError: "):
        return raise_python_exception(Error(message[byte=14:]), ExceptionType("PyExc_RuntimeError"))
    return raise_python_exception(error)


def _call(callable: PythonObject, *args: PythonObject) raises -> PythonObject:
    """`callable(*args)`; an exception it raises reaches the caller unchanged
    (type, message and traceback), as the Python method let it through."""
    ref cpy = Python().cpython()
    var envelope = cpy.PyTuple_New(len(args))
    if not envelope:
        var failure = stash_python_error()
        raise failure^
    for i in range(len(args)):  # small-loop(args: positional arguments of one call): bounded by the call site
        _ = cpy.PyTuple_SetItem(envelope, i, cpy.Py_NewRef(args[i]._obj_ptr))
    var result = cpy.PyObject_Call(callable._obj_ptr, envelope, PyObjectPtr())
    cpy.Py_DecRef(envelope)
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def _call_tuple(callable: PythonObject, arguments: PythonObject) raises -> PythonObject:
    """`callable(*arguments)` for an argument tuple built here."""
    ref cpy = Python().cpython()
    var result = cpy.PyObject_Call(callable._obj_ptr, arguments._obj_ptr, PyObjectPtr())
    if not result:
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def _attr(owner: PythonObject, name: String) raises -> PythonObject:
    """`getattr(owner, name)`: a Python attribute whose name is also a Mojo
    `PythonObject` member (a dunder, `copy`), read through the builtin."""
    return _call(native_loaded_module("builtins").getattr, owner, PythonObject(name))


def _truth(value: PythonObject) raises -> Bool:
    return Bool(py=_call(native_loaded_module("builtins").bool, value))


def _text(value: PythonObject) raises -> String:
    """`str(value)`, as an f-string field formats it."""
    return String(_call(native_loaded_module("builtins").str, value))


def _repr(value: PythonObject) raises -> String:
    return String(_call(native_loaded_module("builtins").repr, value))


def _helper(key: String, size: Int, context: PythonObject) raises -> PythonObject:
    """The connected core helper `key` for a non-empty block, else None."""
    var nk = array_keys()
    if size <= 0:
        return PythonObject(None)
    return py_get(py_item(context, nk[].k_helpers), PythonObject(key))


# --------------------------------------------------------------- metadata


def _ints(values: PythonObject) raises -> List[Int]:
    var out = List[Int]()
    for i in range(len(values)):  # driver-loop: over array rank metadata
        out.append(Int(py=values[i]))
    return out^


def _tuple(values: List[Int]) raises -> PythonObject:
    var items = Python.list()
    for i in range(len(values)):  # driver-loop: over array rank metadata
        _ = py_call(items.append, PythonObject(values[i]))
    return py_call(native_loaded_module("builtins").tuple, items)


# COMPLEX64 RESULTS (lane fft-3, 2026-11-29). mojolearn.fft returns complex results as Arrays of dtype '<c8'
# (bindings/x_fft_door.mojo `_complex_array`). Such an Array is not a constructible dtype (Array(shape, '<c8'),
# from_list and astype to it refuse with the unsupported-dtype words), but every operation on one works: its store
# is an `array.array('d')` (8 bytes an element, the complex64 bytes uninterpreted) and its `_mv` a format 'd'
# memoryview of the same bytes, so every layout operation (views, reshape, copies, slices, rows, order changes,
# pickling) moves whole elements unchanged; the operations that read values (tolist, scalar indexing, iteration,
# bool, ==, sum, real, imag) read the float32 parts (`_complex_values`, `_part`); a memoryview export, min, max,
# argmax and astype to a real dtype refuse in words. The two tables lookups below answer '<c8' on their miss path
# only, so every other dtype pays one `is None` test.
comptime _C8 = "<c8"


def _code(dtype: String, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    var code = py_get(py_item(context, nk[].k_codes), PythonObject(dtype))
    if code is None and dtype == _C8:
        return PythonObject("d")
    return code


def _set_meta(array: PythonObject, shape: PythonObject, dtype: String, order: String,
              view: PythonObject, context: PythonObject) raises:
    """`Array._set_meta`: the shape, dtype and layout slots, then the size check."""
    var nk = array_keys()
    var dims = _ints(shape)
    var found = py_get(py_item(context, nk[].k_itemsizes), PythonObject(dtype))
    if found is None and dtype == _C8:
        found = PythonObject(8)
    var itemsize = Int(py=found)
    var size = _prod(dims)
    py_setattr(array, "shape", shape)
    py_setattr(array, "dtype", PythonObject(dtype))
    py_setattr(array, "ndim", PythonObject(len(dims)))
    py_setattr(array, "size", PythonObject(size))
    py_setattr(array, "itemsize", PythonObject(itemsize))
    py_setattr(array, "nbytes", PythonObject(size * itemsize))
    py_setattr(array, "order", PythonObject(order))
    if order == "C":
        py_setattr(array, "strides", _tuple(_c_strides(dims, itemsize)))
    else:
        py_setattr(array, "strides", _tuple(_f_strides(dims, itemsize)))
    if len(view) != size:
        raise Error("ValueError: mojolearn: buffer holds " + String(len(view)) + " elements, shape "
                    + _text(shape) + " needs " + String(size))


def _init_owned(array: PythonObject, store: PythonObject, shape: PythonObject, dtype: String,
                order: String, context: PythonObject) raises -> PythonObject:
    """`Array._init_owned`: `array` owns `store`, an `array.array`."""
    var code = _code(dtype, context)
    var view = native_buffer_view(store)
    if String(view.format) != String(code):
        view = _call(_call(view.cast, PythonObject("B")).cast, code)
    py_setattr(array, "_store", store)
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", PythonObject(None))
    py_setattr(array, "_mv", view)
    py_setattr(array, "_addr", _call(store.buffer_info)[0])
    py_setattr(array, "_readonly", PythonObject(False))
    _set_meta(array, shape, dtype, order, view, context)
    return array


def _owned(store: PythonObject, shape: PythonObject, dtype: String, order: String,
           context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    return _init_owned(native_storage_allocate(py_item(context, nk[].k_array_class)), store, shape, dtype, order, context)


def _owned_as(cls: PythonObject, store: PythonObject, shape: PythonObject, dtype: String, order: String,
              context: PythonObject) raises -> PythonObject:
    """`cls._owned(...)` for the class a classmethod constructor was called on."""
    return _init_owned(native_storage_allocate(cls), store, shape, dtype, order, context)


def _view_into(view: PythonObject, other: PythonObject, shape: PythonObject, dtype: String, order: String,
               context: PythonObject) raises:
    """Fill the slots of `view` as another shape over `other`'s memory, `other` kept alive."""
    py_setattr(view, "_store", other._store)
    py_setattr(view, "_base", other)
    py_setattr(view, "_pin", other._pin)
    py_setattr(view, "_mv", other._mv)
    py_setattr(view, "_addr", other._addr)
    py_setattr(view, "_readonly", other._readonly)
    _set_meta(view, shape, dtype, order, other._mv, context)


def _view_of(other: PythonObject, shape: PythonObject, order: String, context: PythonObject) raises -> PythonObject:
    """`Array._view_of`: another shape over the same memory, `other` kept alive."""
    var nk = array_keys()
    var view = native_storage_allocate(py_item(context, nk[].k_array_class))
    _view_into(view, other, shape, String(other.dtype), order, context)
    return view


def _new_store(code: PythonObject, size: Int, context: PythonObject) raises -> PythonObject:
    """`_new_store`: a zero-filled `array.array` of `size` elements."""
    var nk = array_keys()
    if size == 0:
        return _call(py_item(context, nk[].k_array_type), code)
    var seed = _call(py_item(context, nk[].k_array_type), code, Python.list(PythonObject(0)))
    return _call(_attr(seed, "__mul__"), PythonObject(size))


def _values(view: PythonObject, dtype: String, context: PythonObject) raises -> PythonObject:
    """`_to_py_values`: Python scalars of a flat store memoryview."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    if dtype == "<f2":
        var n = len(view)
        if n == 0:
            return Python.list()
        return _call(b.list, _call(py_item(context, nk[].k_struct_unpack), PythonObject("<" + String(n) + "e"), _call(view.tobytes)))
    if dtype == _C8:
        return _complex_values(view)
    return _call(view.tolist)


def _complex_values(view: PythonObject) raises -> PythonObject:
    """Python complex values of a flat complex64 memoryview (format 'd', one element per item): the float32 parts
    read by two strided memoryview reads in C and paired by `map(complex, re, im)`; no Python frame (lane fft-3)."""
    var b = native_loaded_module("builtins")
    var pairs = _call(_call(view.cast, PythonObject("B")).cast, PythonObject("f"))
    var getitem = _attr(pairs, "__getitem__")
    var re = _call(_call(getitem, _call(b.slice, PythonObject(0), PythonObject(None), PythonObject(2))).tolist)
    var im = _call(_call(getitem, _call(b.slice, PythonObject(1), PythonObject(None), PythonObject(2))).tolist)
    return _call(b.list, _call(b.map, b.complex, re, im))


def _complex_nest(flat: PythonObject, dims: List[Int], context: PythonObject) raises -> PythonObject:
    """The nested lists of a C-order block of `dims` from its flat values (no zero dimension): each axis from the
    innermost out grouped by `list(map(list, zip(*[iter(level)] * n)))`, all in C (lane fft-3)."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var operator = py_item(context, nk[].k_operator)
    var level = flat
    for k in range(len(dims) - 1, 0, -1):  # driver-loop: over the array's axes (its rank), innermost first
        var repeated = _call(operator.mul, Python.tuple(_call(b.iter, level)), PythonObject(dims[k]))
        level = _call(b.list, _call(b.map, b.list, _call_tuple(b.zip, repeated)))
    return level


def _part(a: PythonObject, which: Int, context: PythonObject) raises -> PythonObject:
    """The real (0) or imaginary (1) parts of a complex64 Array as a new C-order float32 Array of its shape, the
    words copied bit for bit by one strided memoryview read in C (lane fft-3)."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var c = _as_c(a, context)
    var pairs = _call(_call(c._mv.cast, PythonObject("B")).cast, PythonObject("f"))
    var part = _call(_attr(pairs, "__getitem__"), _call(b.slice, PythonObject(which), PythonObject(None), PythonObject(2)))
    var store = _call(py_item(context, nk[].k_array_type), PythonObject("f"))
    _ = _call(store.frombytes, _call(part.tobytes))
    return _owned(store, c.shape, "<f4", "C", context)


def _real(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """`a.real`: of a complex64 Array its real parts (a float32 C-order copy); of a real Array a view of itself,
    as NumPy returns (lane fft-3)."""
    if String(a.dtype) != _C8:
        return _view_of(a, a.shape, String(a.order), context)
    return _part(a, 0, context)


def _imag(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """`a.imag`: of a complex64 Array its imaginary parts (a float32 C-order copy); of a real Array zeros of its
    dtype and shape, as NumPy returns (lane fft-3)."""
    var dtype = String(a.dtype)
    if dtype != _C8:
        return _owned(_new_store(_code(dtype, context), Int(py=a.size), context), a.shape, dtype, "C", context)
    return _part(a, 1, context)


def _strided_copy(src_addr: PythonObject, dst_addr: PythonObject, itemsize: Int, shape: List[Int],
                  src_strides: List[Int], dst_strides: List[Int], src_base: Int, dst_base: Int,
                  context: PythonObject) raises:
    """`_strided_copy`: one call of the core helper `strided_copy_bytes`."""
    var nk = array_keys()
    var words = Python.list()
    for i in range(len(shape)):  # driver-loop: over array rank metadata
        _ = py_call(words.append, PythonObject(shape[i]))
    for i in range(len(src_strides)):  # driver-loop: over array rank metadata
        _ = py_call(words.append, PythonObject(src_strides[i]))
    for i in range(len(dst_strides)):  # driver-loop: over array rank metadata
        _ = py_call(words.append, PythonObject(dst_strides[i]))
    _ = py_call(words.append, PythonObject(src_base))
    _ = py_call(words.append, PythonObject(dst_base))
    var dims = _call(py_item(context, nk[].k_array_type), PythonObject("q"), words)
    var copy = py_get(py_item(context, nk[].k_helpers), PythonObject("strided_copy_bytes"))
    if copy is None:
        var failure = _rebuild("strided_copy_bytes")
        raise failure^
    _ = _call(copy, src_addr, dst_addr, _call(dims.buffer_info)[0], PythonObject(len(shape)), PythonObject(itemsize))
    _ = dims  # the dimension words stay alive through the native copy


def _reorder(a: PythonObject, src_order: String, target: PythonObject, context: PythonObject) raises:
    """`_reorder`: the elements of `a` into `target` in the other layout."""
    var shape = _ints(a.shape)
    if len(shape) <= 1 or Int(py=a.size) == 0:
        var b = native_loaded_module("builtins")
        _ = _call(_attr(native_buffer_view(target), "__setitem__"), _call(b.slice, PythonObject(None)), a._mv)
        return
    var cs = _c_strides(shape, 1)
    var fs = _f_strides(shape, 1)
    if src_order == "C":
        _strided_copy(a._addr, _call(target.buffer_info)[0], Int(py=a.itemsize), shape, cs, fs, 0, 0, context)
    else:
        _strided_copy(a._addr, _call(target.buffer_info)[0], Int(py=a.itemsize), shape, fs, cs, 0, 0, context)


def _as_c(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Array._as_c`: self if C-order, a relabeled view when both layouts
    coincide, else a C-order copy."""
    if String(a.order) == "C":
        return a
    if _both_orders(_ints(a.shape)):
        return _view_of(a, a.shape, "C", context)
    var dtype = String(a.dtype)
    var out = _new_store(_code(dtype, context), Int(py=a.size), context)
    _reorder(a, "F", out, context)
    return _owned(out, a.shape, dtype, "C", context)


def _admit(a: PythonObject, context: PythonObject) raises:
    var nk = array_keys()
    # p3-array-arena: the exact Array class (every Array the library makes)
    # needs no ancestry walk; a subclass keeps the MRO check.
    if py_type(a) is py_item(context, nk[].k_array_class):
        return
    var b = native_loaded_module("builtins")
    var ancestry = py_call(py_item(b.type.__dict__, nk[].k___mro__).__get__, py_type(a))
    for i in range(len(ancestry)):  # driver-loop: the connected Array class in the instance's ancestry
        if ancestry[i] is py_item(context, nk[].k_array_class):
            return
    raise Error("TypeError: native Array operations require a mojolearn Array")


# ------------------------------------------------------------ operations


def _length(a: PythonObject) raises -> PythonObject:
    if Int(py=a.ndim) == 0:
        raise Error("TypeError: len() of a 0-d Array")
    return a.shape[0]


def _representation(a: PythonObject) raises -> PythonObject:
    return PythonObject("Array(shape=" + _text(a.shape) + ", dtype=" + _repr(a.dtype) + ")")


def _flags(a: PythonObject) raises -> PythonObject:
    var both = _both_orders(_ints(a.shape))
    var order = String(a.order)
    var out = Python.dict()
    py_setitem(out, PythonObject("C_CONTIGUOUS"), PythonObject(order == "C" or both))
    py_setitem(out, PythonObject("F_CONTIGUOUS"), PythonObject(order == "F" or both))
    py_setitem(out, PythonObject("WRITEABLE"), PythonObject(not _truth(a._readonly)))
    return out


def _interface(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """Version 3; `strides` None means C-contiguous."""
    var nk = array_keys()
    var address = a._addr
    if not _truth(a.size) and not _truth(address):
        address = py_item(context, nk[].k_empty_address)
    var out = Python.dict()
    py_setitem(out, PythonObject("shape"), a.shape)
    py_setitem(out, PythonObject("typestr"), a.dtype)
    py_setitem(out, PythonObject("data"), Python.tuple(address, PythonObject(_truth(a._readonly))))
    if String(a.order) == "C":
        py_setitem(out, PythonObject("strides"), PythonObject(None))
    else:
        py_setitem(out, PythonObject("strides"), a.strides)
    py_setitem(out, PythonObject("version"), PythonObject(3))
    return out


def _bool(a: PythonObject, context: PythonObject) raises -> PythonObject:
    if Int(py=a.size) != 1:
        raise Error("ValueError: mojolearn: the truth value of an Array with more than one element is ambiguous")
    return PythonObject(_truth(_values(a._mv, String(a.dtype), context)[0]))


def _copy(a: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    var dtype = String(a.dtype)
    var store = _call(py_item(context, nk[].k_array_type), _code(dtype, context))
    _ = _call(store.frombytes, _call(a._mv.cast, PythonObject("B")))  # one memcpy
    return _owned(store, a.shape, dtype, String(a.order), context)


def _empty_nest(shape: List[Int], depth: Int) raises -> PythonObject:
    """The nested lists of an empty block, up to its first zero dimension."""
    var out = Python.list()
    if depth >= len(shape) or shape[depth] == 0:
        return out
    for _ in range(shape[depth]):  # driver-loop: list structure of an empty block, no elements
        _ = py_call(out.append, _empty_nest(shape, depth + 1))
    return out


def _tolist(a: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    var c = _as_c(a, context)
    var dtype = String(c.dtype)
    if Int(py=a.ndim) == 0:
        return _values(c._mv, dtype, context)[0]
    if Int(py=c.size) == 0:
        return _empty_nest(_ints(c.shape), 0)
    if dtype == "<f2":
        var flat = _call(py_item(context, nk[].k_array_type), PythonObject("d"), _values(c._mv, dtype, context))
        return _call(_call(_call(native_buffer_view(flat).cast, PythonObject("B")).cast, PythonObject("d"), c.shape).tolist)
    if dtype == _C8:
        return _complex_nest(_complex_values(c._mv), _ints(c.shape), context)
    return _call(_call(_call(c._mv.cast, PythonObject("B")).cast, _code(dtype, context), c.shape).tolist)


def _row(c: PythonObject, shape: PythonObject, step: Int, i: Int, context: PythonObject) raises -> PythonObject:
    """`Array._row_view`: row `i` of a C-order Array, zero-copy."""
    var nk = array_keys()
    var view = native_storage_allocate(py_item(context, nk[].k_array_class))
    var offset = i * step
    py_setattr(view, "_store", c._store)
    py_setattr(view, "_base", c)
    py_setattr(view, "_pin", c._pin)
    # p3-array-arena: the row slice through the C API (PySlice_New and
    # PyObject_GetItem; the same memoryview slice), not a builtins
    # namespace connection plus two Python calls per row.
    ref cpy = Python().cpython()
    var start = PythonObject(offset)
    var stop = PythonObject(offset + step)
    var raw_slice = cpy.lib.get_function[PyObjectPtr]("PySlice_New")(start._obj_ptr, stop._obj_ptr, PyObjectPtr())
    if not raw_slice:
        var failure = stash_python_error()
        raise failure^
    var bounds = PythonObject(from_owned=raw_slice)
    var memory = c._mv
    var raw_part = cpython_table()[].PyObject_GetItem(memory._obj_ptr, bounds._obj_ptr)
    if not raw_part:
        var failure = stash_python_error()
        raise failure^
    var part = PythonObject(from_owned=raw_part)
    py_setattr(view, "_mv", part)
    py_setattr(view, "_addr", PythonObject(Int(py=c._addr) + offset * Int(py=c.itemsize)))
    py_setattr(view, "_readonly", c._readonly)
    _set_meta(view, shape, String(c.dtype), "C", part, context)
    return view


def _iterate(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """1-D: an iterator over the Python values. Rank 2+: a lazy iterator of
    zero-copy row views, `map(partial(entry, "row", c, context, shape, step),
    range(rows))`, made of C objects only."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var ndim = Int(py=a.ndim)
    if ndim == 0:
        raise Error("TypeError: iteration over a 0-d Array")
    if ndim == 1:
        return _call(b.iter, _values(a._mv, String(a.dtype), context))
    var c = _as_c(a, context)
    var dims = _ints(c.shape)
    var rest = List[Int]()
    for i in range(1, len(dims)):  # driver-loop: over array rank metadata
        rest.append(dims[i])
    var row = _call(py_item(context, nk[].k_partial), py_item(context, nk[].k_entry), PythonObject("row"), c, context,
                    _tuple(rest), PythonObject(_prod(rest)))
    return _call(b.map, row, _call(b.range, PythonObject(dims[0])))


def _reshape(a: PythonObject, requested: PythonObject, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var shape_arg = requested
    if _truth(_call(b.isinstance, requested, b.int)):
        shape_arg = Python.tuple(requested)
    var dims = _ints(_call(b.list, _call(b.map, b.int, shape_arg)))  # int(s) per entry, as the method did
    var size = Int(py=a.size)
    var unknown = 0
    var at = -1
    for i in range(len(dims)):  # driver-loop: over the requested rank
        if dims[i] == -1:
            unknown += 1
            if at < 0:
                at = i
    if unknown > 1:
        raise Error("ValueError: mojolearn: reshape allows one -1")
    if at >= 0:
        var known = 1
        for i in range(len(dims)):  # driver-loop: over the requested rank
            if dims[i] != -1:
                known *= dims[i]
        if known == 0 or size % known != 0:
            raise Error("ValueError: mojolearn: cannot reshape size " + String(size) + " into " + _text(_tuple(dims)))
        dims[at] = size // known
    var shape = _tuple(dims)
    if _prod(dims) != size:
        raise Error("ValueError: mojolearn: cannot reshape size " + String(size) + " into " + _text(shape))
    return _view_of(_as_c(a, context), shape, "C", context)


# ---------------------------------------------------------------- indexing


def _same_dtype_store(raw: PythonObject, dtype: String, context: PythonObject) raises -> PythonObject:
    """`_buffer._same_dtype_store`: a byte copy, a float32 one quieting a
    signaling NaN through `cast_elements` (None without that helper)."""
    var nk = array_keys()
    var store = _call(py_item(context, nk[].k_array_type), _code(dtype, context))
    _ = _call(store.frombytes, raw)
    if dtype != "<f4" or len(store) == 0:
        return store
    var cast = py_get(py_item(context, nk[].k_helpers), PythonObject("cast_elements"))
    if cast is None:
        return PythonObject(None)
    var at = _call(store.buffer_info)[0]
    _ = _call(cast, at, PythonObject(0), at, PythonObject(0), PythonObject(len(store)))
    return store


def _getitem(a: PythonObject, key: PythonObject, context: PythonObject) raises -> PythonObject:
    """Int / slice / tuple of them. Full integer indexing returns a Python
    scalar; anything else a C-order copy."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var operator = py_item(context, nk[].k_operator)
    var c = _as_c(a, context)
    var shape = _ints(c.shape)
    var ndim = len(shape)
    var keys = Python.tuple(key)
    if _truth(_call(b.isinstance, key, b.tuple)):
        keys = _call(b.tuple, key)
    if len(keys) > ndim:
        raise Error("IndexError: mojolearn: too many indices (" + String(len(keys)) + ") for shape " + _text(c.shape))
    # One entry per axis: (is_slice, start or index, step, count).
    var sliced = List[Bool]()
    var first = List[Int]()
    var steps = List[Int]()
    var counts = List[Int]()
    for axis in range(len(keys)):  # driver-loop: one index entry per array axis
        var k = keys[axis]
        var n = shape[axis]
        if py_type(k) is b.slice:
            var bounds = _call(k.indices, PythonObject(n))
            var start = Int(py=bounds[0])
            var stop = Int(py=bounds[1])
            var step = Int(py=bounds[2])
            var count = 0
            if step > 0 and stop > start:
                count = (stop - start + step - 1) // step
            elif step < 0 and start > stop:
                count = (start - stop - step - 1) // (-step)
            sliced.append(True)
            first.append(start)
            steps.append(step)
            counts.append(count)
        elif _truth(_call(b.isinstance, k, b.int)) or _truth(_call(b.hasattr, k, PythonObject("__index__"))):
            var index = _call(_attr(k, "__index__"))
            if (_truth(_call(operator.lt, index, PythonObject(-n)))
                    or _truth(_call(operator.ge, index, PythonObject(n)))):
                raise Error("IndexError: mojolearn: index " + _text(index) + " out of range for axis "
                            + String(axis) + " of size " + String(n))
            var value = Int(py=index)
            if n != 0:
                value = value % n
                if value < 0:
                    value += n
            sliced.append(False)
            first.append(value)
            steps.append(0)
            counts.append(0)
        else:
            raise Error("TypeError: mojolearn: Array indices are ints, slices or tuples of them, not "
                        + String(py_type(k).__name__))
    for axis in range(len(keys), ndim):  # driver-loop: one entry per remaining array axis
        sliced.append(True)
        first.append(0)
        steps.append(1)
        counts.append(shape[axis])
    var cs = _c_strides(shape, 1)
    var base = 0
    var out_shape = List[Int]()
    var out_strides = List[Int]()
    for axis in range(ndim):  # driver-loop: one entry per array axis
        base += first[axis] * cs[axis]
        if sliced[axis]:
            out_shape.append(counts[axis])
            out_strides.append(steps[axis] * cs[axis])
    var dtype = String(c.dtype)
    if len(out_shape) == 0:
        var one = _call(_attr(c._mv, "__getitem__"), _call(b.slice, PythonObject(base), PythonObject(base + 1)))
        return _values(one, dtype, context)[0]
    # `_contiguous_block`: leading integer indices, at most one step-1
    # slice, then only whole axes is ONE run; `_block_store` copies a run of
    # at least 256 elements in one move.
    # Optional, not a PythonObject(None) sentinel (modular/modular#7546).
    var store = Optional[PythonObject]()
    var axis = 0
    var offset = 0
    while axis < ndim and not sliced[axis]:  # driver-loop: leading integer indices
        offset += first[axis] * cs[axis]
        axis += 1
    var contiguous = axis < ndim and steps[axis] == 1
    if contiguous:
        for later in range(axis + 1, ndim):  # driver-loop: one check per trailing array axis
            if not sliced[later] or first[later] != 0 or steps[later] != 1 or counts[later] != shape[later]:
                contiguous = False
    if contiguous:
        var run_start = offset + first[axis] * cs[axis]
        var run_length = counts[axis] * cs[axis]
        if run_length >= Int(py=py_item(context, nk[].k_native_min)):
            var raw = _call(_call(_attr(c._mv, "__getitem__"), _call(b.slice, PythonObject(run_start),
                                                                    PythonObject(run_start + run_length))).cast,
                            PythonObject("B"))
            store = py_present(_same_dtype_store(raw, dtype, context))
    if not store:
        var total = _prod(out_shape)
        store = py_present(_new_store(_code(dtype, context), total, context))
        if total > 0:
            _strided_copy(c._addr, _call(store.value().buffer_info)[0], Int(py=c.itemsize), out_shape,
                          out_strides, _c_strides(out_shape, 1), base, 0, context)
            if dtype == "<f4":
                # A strided float32 selection is quieted like the block copy,
                # so a copy's bits do not depend on the selection's layout.
                var cast = py_get(py_item(context, nk[].k_helpers), PythonObject("cast_elements"))
                if cast is not None:
                    var at = _call(store.value().buffer_info)[0]
                    _ = _call(cast, at, PythonObject(0), at, PythonObject(0), PythonObject(total))
    # The strided copy read c's raw address: a C-order copy made by _as_c
    # must outlive it (Mojo ends a local at its last named use).
    _ = c^
    return _owned(store.value(), _tuple(out_shape), dtype, "C", context)


# ------------------------------------------------------------ conversion


def _normalize(dtype: PythonObject, context: PythonObject) raises -> String:
    """`normalize_dtype`: a supported typestr, or the method's ValueError."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var aliases = py_item(context, nk[].k_aliases)
    var codes = py_item(context, nk[].k_codes)
    if _truth(_call(b.isinstance, dtype, b.str)):
        var ts = _call(aliases.get, dtype, dtype)
        if py_contains(codes, ts):
            return String(ts)
        raise Error("ValueError: mojolearn: unsupported dtype " + _repr(dtype) + "; supported: "
                    + String(_call(PythonObject(", ").join, py_item(context, nk[].k_supported))))
    if dtype is b.float:
        return "<f8"
    if dtype is b.int:
        return "<i8"
    if dtype is b.bool:
        return "<u1"
    var s = _call(b.getattr, dtype, PythonObject("str"), PythonObject(None))
    if _truth(_call(b.isinstance, s, b.str)):
        return _normalize(s, context)
    var n = _call(b.getattr, dtype, PythonObject("__name__"), PythonObject(None))
    if _truth(_call(b.isinstance, n, b.str)) and py_contains(aliases, n):
        return String(py_get(aliases, n))
    raise Error("ValueError: mojolearn: unsupported dtype " + _repr(dtype))


def _from_flat(flat: PythonObject, shape: PythonObject, dtype: String, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    return _from_flat_as(py_item(context, nk[].k_array_class), flat, shape, dtype, context)


def _from_flat_as(cls: PythonObject, flat: PythonObject, shape: PythonObject, dtype: String,
                  context: PythonObject) raises -> PythonObject:
    """`Array._from_flat`: a C-order Array of Python values."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var code = _code(dtype, context)
    var store = PythonObject(None)
    if dtype == "<f2":
        store = _call(py_item(context, nk[].k_array_type), PythonObject("H"))
        if len(flat) > 0:
            var arguments = Python.list(PythonObject("<" + String(len(flat)) + "e"))
            _ = _call(arguments.extend, flat)
            _ = _call(store.frombytes, _call_tuple(py_item(context, nk[].k_struct_pack), _call(b.tuple, arguments)))
    else:
        try:
            store = py_call_typed(py_item(context, nk[].k_array_type), code, flat)
        except error:
            var message = String(error)
            if message.startswith("TypeError: ") or message.startswith("OverflowError: "):
                var detail = message[byte=message.find(": ") + 2:]
                raise Error("TypeError: mojolearn: cannot build a " + dtype + " Array from these values: "
                            + String(detail))
            raise error^
    return _owned_as(cls, store, shape, dtype, "C", context)


def _flatten_fast(nested: PythonObject, context: PythonObject) raises -> PythonObject:
    """`_flatten_fast`: `(shape, flat)` for a flat list of Python scalars or
    a list of equal-length rows of them, by C builtins; None otherwise."""
    var nk = array_keys()
    # p3-array-arena: one native walk over the exact list/tuple items (exact
    # type addresses, borrowed reads, no Python callbacks), then one walk that
    # fills the flat list; was set(map(type)), set(map(len)), list(chain),
    # set(map(type)) over Python objects. Same answers: the scalar and row
    # classes are the exact members of the connected sets (int, float, bool;
    # list, tuple), so a subclass still takes the general reader.
    var b = native_loaded_module("builtins")
    var kind = py_type(nested)
    if (kind is not b.list and kind is not b.tuple) or len(nested) == 0:
        return PythonObject(None)
    ref cpy = Python().cpython()
    var scalars = _member_addresses(py_item(context, nk[].k_scalar_type_set))
    var row_types = _member_addresses(py_item(context, nk[].k_row_type_set))
    var list_class = Int(b.list._obj_ptr)
    var get_list = cpy.lib.get_function[PyObjectPtr]("PyList_GetItem")
    var get_tuple = cpy.lib.get_function[PyObjectPtr]("PyTuple_GetItem")
    var n = len(nested)
    var outer_list = kind is b.list
    var all_scalar = True
    var all_rows = True
    for i in range(n):  # driver-loop: classify each top-level item by its exact class address
        var raw = get_list(nested._obj_ptr, i) if outer_list else get_tuple(nested._obj_ptr, i)
        if not raw:
            var failure = stash_python_error()
            raise failure^
        var cls = Int(_type_address(raw))
        all_scalar = all_scalar and _address_in(cls, scalars)
        all_rows = all_rows and _address_in(cls, row_types)
        if not all_scalar and not all_rows:
            return PythonObject(None)
    if all_scalar:
        return Python.tuple(Python.tuple(PythonObject(n)), _call(b.list, nested))
    var width = -1
    for i in range(n):  # driver-loop: one equal-width check over the exact rows
        var row = PythonObject(from_borrowed=get_list(nested._obj_ptr, i) if outer_list else get_tuple(nested._obj_ptr, i))
        var w = len(row)
        if width < 0:
            width = w
        elif w != width:
            return PythonObject(None)
    var raw_flat = cpy.lib.get_function[PyObjectPtr]("PyList_New")(n * width)
    if not raw_flat:
        var failure = stash_python_error()
        raise failure^
    var flat = PythonObject(from_owned=raw_flat)
    var set_item = cpy.lib.get_function[Int32]("PyList_SetItem")
    for i in range(n):  # driver-loop: copy each row's item references into the flat list, checking exact scalar classes
        var row = PythonObject(from_borrowed=get_list(nested._obj_ptr, i) if outer_list else get_tuple(nested._obj_ptr, i))
        var row_list = Int(_type_address(row._obj_ptr)) == list_class
        for j in range(width):  # driver-loop: items of one row
            var item = get_list(row._obj_ptr, j) if row_list else get_tuple(row._obj_ptr, j)
            if not item:
                var failure = stash_python_error()
                raise failure^
            if not _address_in(Int(_type_address(item)), scalars):
                return PythonObject(None)
            # PyList_SetItem steals the new reference.
            if set_item(flat._obj_ptr, i * width + j, cpy.Py_NewRef(item)) != 0:
                var failure = stash_python_error()
                raise failure^
    return Python.tuple(Python.tuple(PythonObject(n), PythonObject(width)), flat)


def _type_address(raw: PyObjectPtr) raises -> PyObjectPtr:
    """The exact class of an object, as a borrowed address (the object keeps
    its class alive)."""
    ref cpy = Python().cpython()
    var cls = cpy.PyObject_Type(raw)
    cpy.Py_DecRef(cls)
    return cls


def _member_addresses(members: PythonObject) raises -> List[Int]:
    """The element addresses of a small connected frozenset of classes (the
    context retains the set, so the members stay alive)."""
    ref cpy = Python().cpython()
    var out = List[Int]()
    var iter_table = cpython_table()
    var raw_iterator = iter_table[].PyObject_GetIter(members._obj_ptr)
    if not raw_iterator:
        var failure = stash_python_error()
        raise failure^
    var iterator = PythonObject(from_owned=raw_iterator)
    while True:  # driver-loop: over the few connected class-set members
        var raw = iter_table[].PyIter_Next(iterator._obj_ptr)
        if not raw:
            if cpy.PyErr_Occurred():
                var failure = stash_python_error()
                raise failure^
            break
        out.append(Int(raw))
        cpy.Py_DecRef(raw)
    return out^


def _from_list(cls: PythonObject, nested: PythonObject, requested: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Array.from_list`: a new C-order Array from a (nested) list of numbers."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var dtype = _normalize(requested, context)
    var shape = PythonObject(None)
    var flat = PythonObject(None)
    if _truth(_call(b.isinstance, nested, py_item(context, nk[].k_array_class))):
        var c = _as_c(nested, context)
        shape = nested.shape
        flat = _values(c._mv, String(c.dtype), context)
    else:
        var fast = _flatten_fast(nested, context)
        if fast is not None:
            shape = fast[0]
            flat = fast[1]
        else:
            # The general walk (a ragged or mixed nested list, Arrays inside
            # it) is the user-object reader's native "nested" read.
            var got = _call(py_item(context, nk[].k_user_objects), PythonObject("nested"), nested, py_item(context, nk[].k_array_class))
            if py_type(got) is b.tuple and len(got) == 3 and _truth(_call(py_item(context, nk[].k_operator).eq, got[0], PythonObject("__refuse__"))):
                raise Error(String(got[1]) + ": " + String(got[2]))
            shape = _call(b.tuple, got[0])
            flat = got[1]
    return _from_flat_as(cls, flat, shape, dtype, context)


def _astype_reference(a: PythonObject, dtype: String, context: PythonObject) raises -> PythonObject:
    """The conversion `cast_elements` declined: the same C calls the Python
    definition makes, so the same result or the same refusal words."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var src = String(a.dtype)
    var code = _code(dtype, context)
    var out = PythonObject(None)
    if src == "<f2" or dtype == "<f2":
        var values = _values(a._mv, src, context)
        if _is_int(dtype):
            values = _call(b.list, _call(b.map, b.int, values))
        out = _from_flat(values, a.shape, dtype, context)
    elif _is_float(dtype):
        out = _owned(_call(py_item(context, nk[].k_array_type), code, a._mv), a.shape, dtype, "C", context)
    elif _is_int(src):
        var store = PythonObject(None)
        try:
            store = py_call_typed(py_item(context, nk[].k_array_type), code, a._mv)
        except error:
            var message = String(error)
            if message.startswith("OverflowError: "):
                raise Error("OverflowError: mojolearn: value does not fit " + dtype + ": "
                            + String(message[byte=15:]))
            raise error^
        out = _owned(store, a.shape, dtype, "C", context)
    else:
        out = _from_flat(_call(b.list, _call(b.map, b.int, a._mv)), a.shape, dtype, context)
    var order = String(a.order)
    py_setattr(out, "order", PythonObject(order))
    _set_meta(out, a.shape, dtype, order, out._mv, context)
    return out


def _names_c8(dtype: PythonObject) raises -> Bool:
    """True for a spelling of complex64: '<c8', 'c8', '=c8', 'complex64', or an object whose `str` is '<c8' (a
    NumPy dtype) or whose `__name__` is 'complex64' (NumPy's scalar type); nothing imported (lane fft-3)."""
    var b = native_loaded_module("builtins")
    if _truth(_call(b.isinstance, dtype, b.str)):
        var text = String(dtype)
        return text == _C8 or text == "c8" or text == "=c8" or text == "complex64"
    var typestr = _call(b.getattr, dtype, PythonObject("str"), PythonObject(None))
    if _truth(_call(b.isinstance, typestr, b.str)):
        return String(typestr) == _C8
    var n = _call(b.getattr, dtype, PythonObject("__name__"), PythonObject(None))
    if _truth(_call(b.isinstance, n, b.str)):
        return String(n) == "complex64"
    return False


def _complex_astype(a: PythonObject, requested: PythonObject, context: PythonObject) raises -> PythonObject:
    """`astype` of a complex64 Array: to complex64 a copy; to a real dtype refused in words (it would discard the
    imaginary part), naming `.real` / `.imag`; anything else the unsupported-dtype words (lane fft-3)."""
    if _names_c8(requested):
        return _copy(a, context)
    var target = _normalize(requested, context)
    raise Error("TypeError: mojolearn: astype(" + _repr(PythonObject(target)) + ") of a complex64 Array would "
                + "discard the imaginary part; take .real or .imag (float32) first, or use numpy.asarray(a)")


def _astype(a: PythonObject, requested: PythonObject, context: PythonObject) raises -> PythonObject:
    """A converted copy (always a copy, even for the same dtype)."""
    var nk = array_keys()
    var src = String(a.dtype)
    if src == _C8:
        return _complex_astype(a, requested, context)
    var dtype = _normalize(requested, context)
    if dtype == src:
        return _copy(a, context)
    var code = _code(dtype, context)
    var size = Int(py=a.size)
    var order = String(a.order)
    if size == 0:
        return _owned(_new_store(code, 0, context), a.shape, dtype, order, context)
    var sc = py_get(py_item(context, nk[].k_native_codes), PythonObject(src))
    var dc = py_get(py_item(context, nk[].k_native_codes), PythonObject(dtype))
    var cast = _helper("cast_elements", size, context)
    if sc is not None and dc is not None and cast is not None:
        var store = _new_store(code, size, context)
        var status = _call(cast, a._addr, sc, _call(store.buffer_info)[0], dc, PythonObject(size))
        if Int(py=status) == 0:
            return _owned(store, a.shape, dtype, order, context)
    if cast is None:
        var failure = _rebuild("cast_elements")
        raise failure^
    # The helper met an element the conversion refuses: raise its words.
    return _astype_reference(a, dtype, context)


# ------------------------------------------------------------ reductions


def _reduce(a: PythonObject, what: Int, name: String, context: PythonObject) raises -> PythonObject:
    """min (0), max (1), float sum (2) and argmax (3) in storage order."""
    var nk = array_keys()
    var size = Int(py=a.size)
    var code = py_get(py_item(context, nk[].k_native_codes), a.dtype)
    var stat = _helper("reduce_stat", size, context)
    if code is not None and stat is not None:
        return labels_stat_pack(base_reduce_stat(base_helpers_key(py_item(context, nk[].k_helpers)), Int(py=a._addr), Int(py=code),
                                                 size, what))
    if code is None and String(a.dtype) == _C8:
        # complex numbers have no order of their own (lane fft-3)
        raise Error("TypeError: mojolearn: " + name + " of a complex64 Array is not defined; take .real, .imag or "
                    + "abs values first, or use numpy.asarray(a)")
    if size == 0:
        raise Error("ValueError: mojolearn: " + name + " of an empty Array")
    var failure = _rebuild("reduce_stat")
    raise failure^


def _sum(a: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    var dtype = String(a.dtype)
    var size = Int(py=a.size)
    if size == 0:
        if _is_int(dtype):
            return PythonObject(0)
        if dtype == _C8:
            return _call(native_loaded_module("builtins").complex, PythonObject(0.0), PythonObject(0.0))
        return PythonObject(0.0)
    var stat = _helper("reduce_stat", size, context)
    var code = py_get(py_item(context, nk[].k_native_codes), a.dtype)
    if stat is None or code is None:
        if code is None and dtype == _C8:
            # lane fft-3: complex(sum of the real parts, sum of the imaginary parts), each the float sum in storage
            # order of the float32 parts
            return _call(native_loaded_module("builtins").complex, _sum(_part(a, 0, context), context),
                         _sum(_part(a, 1, context), context))
        var failure = _rebuild("reduce_stat")
        raise failure^
    if _is_float(dtype):
        return labels_stat_pack(base_reduce_stat(base_helpers_key(py_item(context, nk[].k_helpers)), Int(py=a._addr), Int(py=code),
                                                 size, 2))
    # The exact integer sum: (hi << 64) + (mid << 32) + low of a 128-bit total.
    var parts = labels_stat_pack(base_reduce_stat(base_helpers_key(py_item(context, nk[].k_helpers)), Int(py=a._addr), Int(py=code),
                                                  size, 5))
    var operator = py_item(context, nk[].k_operator)
    var b = native_loaded_module("builtins")
    var hi = _call(b.int, parts[0])
    var mid = _call(b.int, parts[1])
    var low = _call(b.int, parts[2])
    var total = _call(operator.add, _call(operator.lshift, hi, PythonObject(64)), _call(operator.lshift, mid, PythonObject(32)))
    return _call(operator.add, total, low)


# -------------------------------------------------------------- equality


def _exact_in(given: PythonObject, dtype: String, context: PythonObject) raises -> PythonObject:
    """`_exact_in`: `given` (a Python int, float or bool) as an element of
    `dtype` that compares equal to it exactly under `==`, or None."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var operator = py_item(context, nk[].k_operator)
    var value = given
    if _truth(_call(b.isinstance, value, b.bool)):
        value = _call(b.int, value)
    var bounds = py_get(py_item(context, nk[].k_int_bounds), PythonObject(dtype))
    if bounds is not None:
        if _truth(_call(b.isinstance, value, b.float)):
            if (_truth(_call(operator.ne, value, value))
                    or _truth(_call(operator.eq, value, py_item(context, nk[].k_infinity)))
                    or _truth(_call(operator.eq, value, py_item(context, nk[].k_minus_infinity)))
                    or _truth(_call(operator.ne, value, _call(b.int, value)))):
                return PythonObject(None)
            value = _call(b.int, value)
        if _truth(_call(operator.le, bounds[0], value)) and _truth(_call(operator.le, value, bounds[1])):
            return value
        return PythonObject(None)
    if _truth(_call(b.isinstance, value, b.int)):
        var widened = PythonObject(None)
        try:
            widened = py_call_typed(b.float, value)
        except error:
            if String(error).startswith("OverflowError: "):
                return PythonObject(None)
            raise error^
        if _truth(_call(operator.ne, widened, value)):
            return PythonObject(None)  # an int no double holds: no float element equals it
        value = widened
    if _truth(_call(operator.ne, value, value)):
        return PythonObject(None)  # NaN equals nothing
    if dtype == "<f4" or dtype == "<f2":
        var fmt = PythonObject("<f") if dtype == "<f4" else PythonObject("<e")
        var packed = PythonObject(None)
        try:
            packed = py_call_typed(py_item(context, nk[].k_struct_pack), fmt, value)
        except error:
            if String(error).startswith("OverflowError: "):
                return PythonObject(None)
            raise error^
        var g = _call(py_item(context, nk[].k_struct_unpack), fmt, packed)[0]
        if _truth(_call(operator.ne, g, value)):
            return PythonObject(None)
        return g
    return value


def _zero_flags(size: Int, context: PythonObject) raises -> PythonObject:
    """`array.array("B", bytes(size))`."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    return _call(py_item(context, nk[].k_array_type), PythonObject("B"), _call(b.bytes, PythonObject(size)))


def _equal(a: PythonObject, other: PythonObject, context: PythonObject) raises -> PythonObject:
    """Elementwise equality against an Array of the same shape or a scalar,
    as a `'<u1'` Array of 0/1; NotImplemented for any other operand."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var operator = py_item(context, nk[].k_operator)
    var dtype = String(a.dtype)
    if dtype == _C8:
        # lane fft-3: an element of a complex64 Array is equal when both parts are (NumPy's rule): the parts'
        # comparisons (this function on float32 Arrays) joined by `bytes(map(operator.and_, ...))` in C. Against a
        # complex64 Array its parts, a real Array or number the real parts and zero, a complex number its parts.
        var cls = py_item(context, nk[].k_array_class)
        var re = _part(a, 0, context)
        var im = _part(a, 1, context)
        var eq_re = PythonObject(None)
        var eq_im = PythonObject(None)
        if _truth(_call(b.isinstance, other, cls)):
            if String(other.dtype) == _C8:
                eq_re = _equal(re, _part(other, 0, context), context)
                eq_im = _equal(im, _part(other, 1, context), context)
            else:
                eq_re = _equal(re, other, context)
                eq_im = _equal(im, PythonObject(0.0), context)
        elif _truth(_call(b.isinstance, other, b.complex)):
            eq_re = _equal(re, other.real, context)
            eq_im = _equal(im, other.imag, context)
        elif _truth(_call(b.isinstance, other, py_item(context, nk[].k_scalar_types))):
            eq_re = _equal(re, other, context)
            eq_im = _equal(im, PythonObject(0.0), context)
        else:
            return py_item(context, nk[].k_not_implemented)
        var joined = _call(b.bytes, _call(b.map, operator.and_, _call(eq_re._mv.tobytes), _call(eq_im._mv.tobytes)))
        return _owned(_call(py_item(context, nk[].k_array_type), PythonObject("B"), joined), a.shape, "<u1", "C", context)
    var size = Int(py=a.size)
    var is_array = _truth(_call(b.isinstance, other, py_item(context, nk[].k_array_class)))
    var same_shape = is_array and _truth(_call(operator.eq, other.shape, a.shape))
    var scalar = _truth(_call(b.isinstance, other, py_item(context, nk[].k_scalar_types)))
    var equal = _helper("equal_elements", size, context)
    var code = py_get(py_item(context, nk[].k_native_codes), a.dtype)
    if same_shape:
        if code is not None and String(other.dtype) == dtype and equal is not None:
            var x = _as_c(a, context)
            var y = _as_c(other, context)
            var store = _zero_flags(size, context)
            _ = base_equal_elements(base_helpers_key(py_item(context, nk[].k_helpers)), Int(py=x._addr), Int(py=y._addr),
                                    Int(py=code), size, Int(py=_call(store.buffer_info)[0]))
            _ = store  # keep the flag store alive through the native call above
            # The helper reads raw addresses: a C-order copy made by _as_c
            # must outlive the call (Mojo ends a local at its last named use).
            _ = x^
            _ = y^
            return _owned(store, a.shape, "<u1", "C", context)
    elif scalar:
        if size == 0:
            return _owned(_call(py_item(context, nk[].k_array_type), PythonObject("B")), a.shape, "<u1", "C", context)
        if code is not None and equal is not None:
            var v = _exact_in(other, dtype, context)
            var store = _zero_flags(size, context)
            if v is not None:
                var x = _as_c(a, context)
                var fill = _call(_attr(_call(py_item(context, nk[].k_array_type), _code(dtype, context), Python.list(v)), "__mul__"),
                                 PythonObject(size))
                _ = base_equal_elements(base_helpers_key(py_item(context, nk[].k_helpers)), Int(py=x._addr),
                                        Int(py=_call(fill.buffer_info)[0]), Int(py=code), size,
                                        Int(py=_call(store.buffer_info)[0]))
                # Keep the copy and the repeated scalar alive through the call.
                _ = x^
                _ = fill^
            return _owned(store, a.shape, "<u1", "C", context)
        var failure = _rebuild("equal_elements")
        raise failure^
    if same_shape:
        if size == 0:
            return _owned(_call(py_item(context, nk[].k_array_type), PythonObject("B")), a.shape, "<u1", "C", context)
        var theirs = String(other.dtype)
        if theirs == dtype:
            var failure = _rebuild("equal_elements")
            raise failure^
        if theirs == _C8:
            return _equal(other, a, context)  # lane fft-3: the complex64 operand's rule above (== is symmetric)
        # Two dtypes: both widened EXACTLY to one dtype, then one native
        # comparison; int64 against a float compares with the helper's exact
        # int == float rule.
        var a_int = _is_int(dtype)
        var b_int = _is_int(theirs)
        if a_int and b_int:
            return _equal(_astype(a, PythonObject("<i8"), context), _astype(other, PythonObject("<i8"), context), context)
        if dtype != "<i8" and theirs != "<i8":
            return _equal(_astype(a, PythonObject("<f8"), context), _astype(other, PythonObject("<f8"), context), context)
        if equal is None:
            var failure = _rebuild("equal_elements")
            raise failure^
        var ints = a if a_int else other
        var floats = other if a_int else a
        var ia = _as_c(ints, context)
        if String(ints.dtype) != "<i8":
            ia = _as_c(_astype(ints, PythonObject("<i8"), context), context)
        var fa = _as_c(floats, context)
        if String(floats.dtype) != "<f8":
            fa = _as_c(_astype(floats, PythonObject("<f8"), context), context)
        var store = _zero_flags(size, context)
        _ = base_equal_elements(base_helpers_key(py_item(context, nk[].k_helpers)), Int(py=ia._addr), Int(py=fa._addr),
                                Int(py=py_item(context, nk[].k_eq_i64_f64)), size, Int(py=_call(store.buffer_info)[0]))
        # The widened copies stay alive through the raw-address call.
        _ = ia^
        _ = fa^
        return _owned(store, a.shape, "<u1", "C", context)
    if is_array:
        raise Error("ValueError: mojolearn: shapes " + _text(a.shape) + " and " + _text(other.shape) + " differ")
    return py_item(context, nk[].k_not_implemented)


def _not_equal(a: PythonObject, other: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    var eq = _equal(a, other, context)
    if eq is py_item(context, nk[].k_not_implemented):
        return eq
    # `bytes.translate` flips 0 and 1 in C
    var flipped = _call(_call(eq._mv.tobytes).translate, py_item(context, nk[].k_not_table))
    return _owned(_call(py_item(context, nk[].k_array_type), PythonObject("B"), flipped), a.shape, "<u1", "C", context)


# --------------------------------------------------------------- interop


def _array_protocol(a: PythonObject, dtype: PythonObject, copy: PythonObject, context: PythonObject) raises -> PythonObject:
    """`numpy.asarray(a)` through `__array__`; NumPy is read from
    `sys.modules`, never imported."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    var np = py_get(py_item(context, nk[].k_sys_modules), PythonObject("numpy"))
    if np is None:
        raise Error("TypeError: mojolearn: Array.__array__ needs NumPy loaded")
    var carrier = native_storage_allocate(py_item(context, nk[].k_interface_class))
    py_setattr(carrier, "_owner", a)
    py_setattr(carrier, "__array_interface__", _interface(a, context))
    var out = _call(np.asarray, carrier)
    if dtype is not None and _truth(_call(py_item(context, nk[].k_operator).ne, out.dtype, _call(np.dtype, dtype))):
        if copy is not None and py_type(copy) is b.bool and not _truth(copy):
            raise Error("ValueError: mojolearn: a dtype change needs a copy")
        return _call(out.astype, dtype)
    if _truth(copy):
        return _call(_attr(out, "copy"))
    return out


def _buffer(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """Python 3.12+ buffer protocol: a memoryview with this Array's shape,
    read-only when the Array is (`_readonly`, set by the fitted-freeze rule
    of bindings/p3nc_fitted_freeze.mojo)."""
    var view = _buffer_view(a, context)
    if _truth(a._readonly):
        # NumPy reads the buffer BEFORE __array_interface__, so a writable
        # memoryview here made `numpy.asarray(frozen)` writable although the
        # interface reports read-only (test_tsa_resident_state, 2026-11-07).
        return _call(view.toreadonly)
    return view


def _buffer_view(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """The memoryview of `_buffer`, before the read-only rule."""
    var dtype = String(a.dtype)
    var ndim = Int(py=a.ndim)
    if dtype == "<f2":
        raise Error("BufferError: mojolearn: a float16 Array has no memoryview format; use "
                    + "numpy.asarray (zero-copy) or tolist()")
    if dtype == _C8:
        # Python's memoryview cannot be given the complex64 format ('Zf') without NumPy (lane fft-3)
        raise Error("BufferError: mojolearn: a complex64 Array has no memoryview format without NumPy; use "
                    + "numpy.asarray (zero-copy), tolist(), tobytes() or .real / .imag")
    if ndim == 0:
        # A 0-d view (shape ()), not the flat one-element store: NumPy reads
        # the buffer before __array_interface__, so the flat view made
        # numpy.asarray of a 0-d Array 1-D.
        return _call(_call(a._mv.cast, PythonObject("B")).cast, _code(dtype, context), a.shape)
    if String(a.order) != "C" and ndim > 1:
        raise Error("BufferError: mojolearn: an F-order Array cannot be exported as a memoryview; "
                    + "use numpy.asarray (zero-copy), tobytes() or reshape() for a C-order copy")
    var code = _code(dtype, context)
    if Int(py=a.size) == 0:
        if ndim == 1:
            return _call(_call(a._mv.cast, PythonObject("B")).cast, code)
        raise Error("BufferError: mojolearn: an empty matrix has no memoryview shape; use "
                    + "numpy.asarray (zero-copy), tobytes() or reshape(-1)")
    return _call(_call(a._mv.cast, PythonObject("B")).cast, code, a.shape)


def _reduce_protocol(a: PythonObject, context: PythonObject) raises -> PythonObject:
    """`__reduce__`: values and layout, never a borrowed pointer.

    `(copyreg.__newobj__, (cls,), state)`: pickle (protocol 2 and later) and
    `copy` rebuild the instance with `cls.__new__` (C) and hand `state` to
    `__setstate__`, which is this entry again (`_set_state`). No Python
    reconstructor runs on load (the former `_array._restore_array` did, once
    per Array field of every pickled estimator)."""
    var nk = array_keys()
    return Python.tuple(py_item(context, nk[].k_newobj), Python.tuple(py_type(a)),
                        Python.tuple(_call(a._mv.tobytes), a.shape, a.dtype, a.order, a._readonly))


def _set_state(a: PythonObject, state: PythonObject, context: PythonObject) raises -> PythonObject:
    """`__setstate__` of a pickled Array: `state` is `(bytes, shape, dtype,
    order, readonly)` from `_reduce_protocol`. A writable Array gets its own
    `array.array` store; a read-only one stays a read-only view of the bytes."""
    var nk = array_keys()
    var b = native_loaded_module("builtins")
    if py_type(state) is not b.tuple or len(state) != 5:
        raise Error("TypeError: mojolearn: an Array pickle state is (bytes, shape, dtype, order, readonly)")
    if py_type(state[1]) is not b.tuple:
        raise Error("TypeError: mojolearn: an Array pickle state carries its shape as a tuple")
    var dtype = String(state[2])
    var order = String(state[3])
    var code = _code(dtype, context)
    if _truth(state[4]):
        var flat = array_from_buffer(py_item(context, nk[].k_array_class), _call(_call(b.memoryview, state[0]).cast, code), context)
        _view_into(a, flat, state[1], dtype, order, context)
        return PythonObject(None)
    var store = _call(py_item(context, nk[].k_array_type), code)
    _ = _call(store.frombytes, state[0])
    _ = _init_owned(a, store, state[1], dtype, order, context)
    return PythonObject(None)


def _initialize(a: PythonObject, shape: PythonObject, requested: PythonObject, context: PythonObject) raises -> PythonObject:
    """`Array(shape, dtype)`: a zero-filled C-order block."""
    var dtype = _normalize(requested, context)
    var checked = _checked_shape(shape)
    var store = _new_store(_code(dtype, context), _prod(_ints(checked)), context)
    _ = _init_owned(a, store, checked, dtype, "C", context)
    return PythonObject(None)


def _checked_shape(shape: PythonObject) raises -> PythonObject:
    """`_check_shape`: an int or a sequence of ints as a tuple of ints, a
    negative dimension refused."""
    var b = native_loaded_module("builtins")
    var shape_arg = shape
    if _truth(_call(b.isinstance, shape, b.int)):
        shape_arg = Python.tuple(shape)
    var checked = _call(b.tuple, _call(b.map, b.int, shape_arg))
    var dims = _ints(checked)
    for i in range(len(dims)):  # driver-loop: over the requested rank
        if dims[i] < 0:
            raise Error("ValueError: mojolearn: negative dimension in shape " + _text(checked))
    return checked


def _full(cls: PythonObject, shape: PythonObject, value: PythonObject, requested: PythonObject,
          context: PythonObject) raises -> PythonObject:
    """`_buffer.full`: a C-order block of `shape` holding `value` (one
    conversion of `value`, the store repeated natively)."""
    var nk = array_keys()
    var dtype = _normalize(requested, context)
    var one = _from_list(cls, Python.list(value), PythonObject(dtype), context)
    var checked = _checked_shape(shape)
    var size = _prod(_ints(checked))
    var store = PythonObject(None)
    if size > 0:
        store = _call(_attr(one._store, "__mul__"), PythonObject(size))
    else:
        store = _call(py_item(context, nk[].k_array_type), one._store.typecode)
    _ = one  # the one-element store stays alive through the repeat
    return _owned_as(cls, store, checked, dtype, "C", context)


def _frombytes(cls: PythonObject, raw: PythonObject, requested: PythonObject, shape: PythonObject,
               context: PythonObject) raises -> PythonObject:
    """`_buffer.frombytes`: an owned C-order block holding a copy of `raw`."""
    var nk = array_keys()
    var dtype = _normalize(requested, context)
    var checked = _checked_shape(shape)
    var need = _prod(_ints(checked)) * Int(py=py_get(py_item(context, nk[].k_itemsizes), PythonObject(dtype)))
    var given = len(raw)
    if given != need:
        raise Error("ValueError: mojolearn: " + String(given) + " bytes do not fill shape " + _text(checked)
                    + " of " + dtype + " (" + String(need) + " bytes)")
    var store = _call(py_item(context, nk[].k_array_type), _code(dtype, context))
    _ = _call(store.frombytes, raw)
    return _owned_as(cls, store, checked, dtype, "C", context)


def _as_order(a: PythonObject, order: String, context: PythonObject) raises -> PythonObject:
    """`Array._as_order`: self when already laid out as `order`, a relabeled
    view when both layouts coincide, else a copy in `order`."""
    if String(a.order) == order:
        return a
    if _both_orders(_ints(a.shape)):
        return _view_of(a, a.shape, order, context)
    if order == "C":
        return _as_c(a, context)
    var dtype = String(a.dtype)
    var out = _new_store(_code(dtype, context), Int(py=a.size), context)
    _reorder(a, "C", out, context)
    return _owned(out, a.shape, dtype, "F", context)


def _admit_class(cls: PythonObject, what: String, context: PythonObject) raises:
    """A classmethod constructor's `cls`: the connected Array class or a subclass."""
    var nk = array_keys()
    # PERF FIX (perf-audit-3, 2026-11-11): the exact connected class (every
    # library-built Array) is admitted by identity, as `_admit` does, before
    # the builtins lookup and the `issubclass` call; a subclass keeps them.
    if cls is py_item(context, nk[].k_array_class):
        return
    var b = native_loaded_module("builtins")
    if py_type(cls) is not b.type or not _truth(_call(b.issubclass, cls, py_item(context, nk[].k_array_class))):
        raise Error("TypeError: " + what + " builds a mojolearn Array class")


# ------------------------------------------------------------------ door


def _dispatch(op: Int, a: PythonObject, context: PythonObject, args: PythonObject) raises -> PythonObject:
    # `args` is the whole call tuple (op, array, context, *operation args):
    # the operation arguments are read at 3.. in place, no copied list.
    if op == ARRAY_OPN_INIT:
        return _initialize(a, args[3], args[4], context)
    if op == ARRAY_OPN_FROM_BUFFER:
        return array_from_buffer(a, args[3], context)
    if op == ARRAY_OPN_FROM_LIST:
        # `a` is the class the classmethod was called on.
        _admit_class(a, "Array.from_list", context)
        return _from_list(a, args[3], args[4], context)
    # lane pyout-runtime-boundary (2026-11-11): the constructors whose shape,
    # size and stride arithmetic ran in Python (`Array._owned`,
    # `Array._from_flat`, `_buffer.full`, `_buffer.frombytes`); `a` is the class.
    if op == ARRAY_OPN_OWNED:
        _admit_class(a, "Array._owned", context)
        return _owned_as(a, args[3], args[4], String(args[5]), String(args[6]), context)
    if op == ARRAY_OPN_FROM_FLAT:
        _admit_class(a, "Array._from_flat", context)
        return _from_flat_as(a, args[3], args[4], String(args[5]), context)
    if op == ARRAY_OPN_FULL:
        _admit_class(a, "full", context)
        return _full(a, args[3], args[4], args[5], context)
    if op == ARRAY_OPN_FROMBYTES:
        _admit_class(a, "frombytes", context)
        return _frombytes(a, args[3], args[4], args[5], context)
    _admit(a, context)
    # lane pyout-runtime-boundary: the layout operations the Python methods
    # `_view_of`, `_as_c`, `_as_order` and `_has_order` computed.
    if op == ARRAY_OPN_VIEW_OF:
        return _view_of(a, args[3], String(args[4]), context)
    if op == ARRAY_OPN_AS_C:
        return _as_c(a, context)
    if op == ARRAY_OPN_AS_ORDER:
        return _as_order(a, String(args[3]), context)
    if op == ARRAY_OPN_HAS_ORDER:
        return PythonObject(String(a.order) == String(args[3]) or _both_orders(_ints(a.shape)))
    # p3-array-arena: the per-row and per-element operations first.
    if op == ARRAY_OPN_ROW:
        return _row(a, args[3], Int(py=args[4]), Int(py=args[5]), context)
    if op == ARRAY_OPN_GETITEM:
        return _getitem(a, args[3], context)
    if op == ARRAY_OPN_LEN:
        return _length(a)
    if op == ARRAY_OPN_REPR:
        return _representation(a)
    if op == ARRAY_OPN_FLAGS:
        return _flags(a)
    if op == ARRAY_OPN_INTERFACE:
        return _interface(a, context)
    if op == ARRAY_OPN_BOOL:
        return _bool(a, context)
    if op == ARRAY_OPN_TOBYTES:
        return _call(a._mv.tobytes)
    if op == ARRAY_OPN_COPY:
        return _copy(a, context)
    if op == ARRAY_OPN_TOLIST:
        return _tolist(a, context)
    if op == ARRAY_OPN_ITER:
        return _iterate(a, context)
    if op == ARRAY_OPN_RESHAPE:
        return _reshape(a, args[3], context)
    if op == ARRAY_OPN_RAVEL:
        return _reshape(a, Python.tuple(PythonObject(-1)), context)
    if op == ARRAY_OPN_ASTYPE:
        return _astype(a, args[3], context)
    if op == ARRAY_OPN_MIN:
        return _reduce(a, 0, "min", context)
    if op == ARRAY_OPN_MAX:
        return _reduce(a, 1, "max", context)
    if op == ARRAY_OPN_SUM:
        return _sum(a, context)
    if op == ARRAY_OPN_ARGMAX:
        return _reduce(_as_c(a, context), 3, "argmax", context)
    if op == ARRAY_OPN_EQ:
        return _equal(a, args[3], context)
    if op == ARRAY_OPN_NE:
        return _not_equal(a, args[3], context)
    if op == ARRAY_OPN_ARRAY:
        return _array_protocol(a, args[3], args[4], context)
    if op == ARRAY_OPN_BUFFER:
        return _buffer(a, context)
    if op == ARRAY_OPN_REDUCE:
        return _reduce_protocol(a, context)
    if op == ARRAY_OPN_SETSTATE:
        return _set_state(a, args[3], context)
    # lane fft-3: after every older operation, so none of them pays a compare
    if op == ARRAY_OPN_REAL:
        return _real(a, context)
    if op == ARRAY_OPN_IMAG:
        return _imag(a, context)
    raise Error("TypeError: unknown native Array operation " + String(args[0]))


def array_native_c(py_self: PyObjectPtr, args_ptr: PyObjectPtr) abi("C") -> PyObjectPtr:
    try:
        var args = PythonObject(from_borrowed=args_ptr)
        if len(args) < 3:
            raise Error("TypeError: native Array operations expect an operation, an Array and a context")
        var name = args[0]
        if py_type(name) is not py_type(PythonObject("")):
            raise Error("TypeError: native Array operation names are exact strings")
        # One lookup with the caller's own str (bindings/py_keys.mojo): the
        # former door copied the name into a String and compared it against
        # up to 35 names (11 before the per-row operation).
        var nk = array_keys()
        var op = py_op_code(nk[].ops, name)
        # Two layouts reach this entry. The methods and properties of
        # `Array` in _array.py are `functools.partial(entry, op, context)`
        # bound by a C `property` (no Python frame), so they arrive as
        # (op, context, array, *args); the classmethods and the reference
        # tests call (op, array, context, *args). The context is a dict and
        # an Array (or the Array class) never is; the operation arguments
        # sit at 3.. in both.
        var first = args[1]
        if py_type(first) is native_loaded_module("builtins").dict:
            var bound = _dispatch(op, args[2], first, args)
            return bound.steal_data()
        var result = _dispatch(op, first, args[2], args)
        return result.steal_data()
    except error:
        return _raise_error(error)
