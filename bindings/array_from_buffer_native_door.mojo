# SPDX-License-Identifier: Apache-2.0
# Native zero-copy Array construction. Admission precedes buffer acquisition;
# only retained native slots publish the completed object, without callbacks.
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from std.python._cpython import PyObjectPtr
from bindings.py_cpython_table import cpython_table
from bindings.native_numpy_metadata_unpack import native_numpy_dtype
from bindings.native_buffer_owner_pack import native_storage_allocate
from bindings.py_typed_call import py_call_typed, typed_python_error
from bindings.py_balanced import py_call, py_type, py_get, py_contains, py_setitem
from providers.python.borrowed_buffer_pyapi_unpack import admit_native_buffer_exporter, AdmittedBorrowedBuffer
from bindings.array_keys_unpack import array_keys
from bindings.native_owner_registry_unpack import registered_native_owner_pins
from bindings.py_balanced import py_item
from bindings.native_array_storage_admission_door import (
    array_storage_namespace as _namespace, array_storage_class, array_storage_admit,
)


def _is_array_class(cls: PythonObject, context: PythonObject) raises -> Bool:
    var nk = array_keys()
    return array_storage_class(cls, py_item(context, nk[].k_array_class))


def _slots(cls: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    return array_storage_admit(cls, py_item(context, nk[].k_array_class), py_item(context, nk[].k_from_buffer_slots))


def _tuple(values: List[Int]) raises -> PythonObject:
    var result = Python.list()
    for i in range(len(values)):  # small-loop(captured buffer shape or stride words)
        _ = py_call(result.append, PythonObject(values[i]))
    return py_call(builtin_types()[].t_tuple, result)


def _dtype(original: String, itemsize: Int, context: PythonObject) raises -> String:
    var nk = array_keys()
    var fmt = original
    if fmt.startswith("@") or fmt.startswith("=") or fmt.startswith("<") or fmt.startswith(">") or fmt.startswith("!") or fmt.startswith("|"):
        if (fmt.startswith(">") or fmt.startswith("!")) and itemsize > 1:
            raise Error("TypeError: mojolearn: big-endian buffer format is not supported")
        var bare = String(fmt[byte=1:])
        fmt = bare^
    var dtype = String("")
    if fmt == "f":
        dtype = "<f4"
    elif fmt == "d":
        dtype = "<f8"
    elif fmt == "e":
        dtype = "<f2"
    elif fmt == "b" or fmt == "h" or fmt == "i" or fmt == "l" or fmt == "q" or fmt == "n":
        dtype = "<i" + String(itemsize)
    elif fmt == "B" or fmt == "H" or fmt == "I" or fmt == "L" or fmt == "Q" or fmt == "N" or fmt == "P":
        dtype = "<u" + String(itemsize)
    elif fmt.startswith("Z"):
        # One wording with the KDE fit door (host_kde_fit_native_door.mojo) and
        # scikit-learn's check_array: the format is named.
        raise Error("ValueError: Complex data not supported: buffer format '" + fmt + "' is complex")
    if dtype == "" or not py_contains(py_item(context, nk[].k_codes), PythonObject(dtype)):
        raise Error("TypeError: mojolearn: buffer format " + original + " is not a supported Array dtype")
    if itemsize != Int(py=py_item(context, nk[].k_itemsizes)[PythonObject(dtype)]):
        raise Error("TypeError: mojolearn: buffer format and itemsize disagree")
    return dtype


def _admit_buffer(value: PythonObject, context: PythonObject, depth: Int = 0) raises:
    var nk = array_keys()
    if depth > 64:
        raise Error("TypeError: native buffer exporter nesting exceeds the supported limit")
    var b = builtin_types()
    var cls = py_type(value)
    if cls is b[].t_memoryview:
        # The typed native descriptor also preserves a released view's ValueError.
        var owner = py_call_typed(py_item(b[].t_memoryview.__dict__, nk[].k_obj).__get__, value)
        if owner is not None:
            _admit_buffer(owner, context, depth + 1)
        return
    if cls is py_item(context, nk[].k_from_buffer_mmap):
        # Array setup retains the canonical mmap extension independently of the
        # optional corpus API; exact native mmap remains a supported exporter.
        var fields = _namespace(cls)
        var hooks = py_item(context, nk[].k_from_buffer_mmap_hooks)
        for name in ["__buffer__", "__release_buffer__"]:  # small-loop(retained native mmap buffer protocols)
            if py_get(fields, PythonObject(name)) is not hooks[PythonObject(name)]:
                raise Error("TypeError: mmap buffer protocols changed after native Array connection")
        return
    try:
        admit_native_buffer_exporter(value)
        return
    except:
        pass  # scalar exporters below are admitted by native dtype identities
    ref cpy = Python().cpython()
    var flags = cpython_table()[].PyType_GetFlags(cls._obj_ptr)
    if (flags & UInt64(512)) == 0 and py_get(py_item(context, nk[].k_modules), nk[].k_numpy) is not None:
        # NumPy scalar buffers are zero-dimensional native exporters too.
        # Derive exact scalar identities from the checked C dtype constructor,
        # not mutable NumPy scalar-name exports or Python isinstance hooks.
        var dtype_class = native_numpy_dtype(context)
        var scalar_types = py_get(context, nk[].k_from_buffer_scalar_types)
        if scalar_types is None:
            scalar_types = Python.list()
            for code in ["<f4", "<f8", "<i4", "<i8", "<u4", "<u1", "<f2", "<u2", "<i1", "<c8", "<c16"]:  # small-loop(supported native scalar exporter metadata and complex refusal)
                var dtype = py_call(dtype_class, PythonObject(code))
                _ = py_call(scalar_types.append, dtype.type)
            scalar_types = py_call(b[].t_tuple, scalar_types)
            py_setitem(context, nk[].k_from_buffer_scalar_types, scalar_types)
        for i in range(len(scalar_types)):  # small-loop(exact supported native scalar exporters)
            if cls is scalar_types[i]:
                return
    raise Error("TypeError: Array.from_buffer requires native buffer exporters without Python protocols")


def array_from_buffer(cls: PythonObject, obj: PythonObject, context: PythonObject) raises -> PythonObject:
    var nk = array_keys()
    var slots = _slots(cls, context)
    var b = builtin_types()
    var store = obj
    var base = PythonObject(None)
    # The registered owner of a public fitted view's words (below); None for every other source.
    var owner_pin = PythonObject(None)
    var captured = Python.dict()
    var is_array = _is_array_class(py_type(obj), context)
    if is_array:
        var source_slots = _slots(py_type(obj), context)
        var names = py_call(b[].t_list, source_slots.keys())
        for i in range(len(names)):  # small-loop(capture each native Array field exactly once)
            py_setitem(captured, names[i], py_call(source_slots[names[i]].__get__, obj, py_type(obj)))
        store = py_item(captured, nk[].k__store)
        if store is None:
            store = py_item(captured, nk[].k__mv)
            if py_type(store) is not b[].t_memoryview:
                raise Error("TypeError: Array.from_buffer needs retained native backing storage")
            if store.obj is None:
                # A public fitted VIEW (bindings/member_view_array_pack.mojo and its kin): its words are owned by
                # its `_pin`, an exact registered native owner (the estimator's MemberHeldOwner). The result is a
                # view of the same form: no `_store`, that owner as `_pin`, `obj` as `_base` (audit lane ARL,
                # wave 6: refused here before; the old doors' Arrays had a `_store`). Refusal path only.
                owner_pin = py_item(captured, nk[].k__pin)
                if owner_pin is None or not registered_native_owner_pins(py_type(owner_pin)):
                    raise Error("TypeError: Array.from_buffer needs retained native backing storage")
        base = obj
    _admit_buffer(store, context)
    # The first native memoryview captures exporter metadata and pins its owner.
    # All subsequent layout reads use this private view, never the source again.
    ref cpy = Python().cpython()
    var raw_pin = cpy.lib.get_function[PyObjectPtr]("PyMemoryView_FromObject")(store._obj_ptr)
    if not raw_pin:
        raise typed_python_error()
    var pin = PythonObject(from_owned=raw_pin)
    var borrowed = AdmittedBorrowedBuffer(pin)
    var layout = borrowed.layout.value().copy()
    var c_order = layout.count == 0 or layout.contiguous()
    var f_order = True
    var stride = layout.itemsize
    for i in range(len(layout.shape)):  # small-loop(admitted Fortran storage strides)
        f_order = f_order and layout.suboffsets[i] < 0 and (layout.count == 0 or layout.shape[i] <= 1 or layout.strides[i] == stride)
        stride *= layout.shape[i]
    if not c_order and not f_order:
        raise Error("ValueError: mojolearn: from_buffer needs a contiguous buffer")
    var shape = layout.shape.copy()
    var dtype = _dtype(borrowed.format, layout.itemsize, context) if not is_array else String("")
    var order = String("C") if c_order else String("F")
    var address = layout.address
    var readonly = layout.readonly
    if is_array:
        if (py_type(py_item(captured, nk[].k_shape)) is not b[].t_tuple or py_type(py_item(captured, nk[].k_strides)) is not b[].t_tuple
                or py_type(py_item(captured, nk[].k_dtype)) is not b[].t_str or py_type(py_item(captured, nk[].k_order)) is not b[].t_str
                or py_type(py_item(captured, nk[].k__readonly)) is not b[].t_bool):
            raise Error("TypeError: Array.from_buffer requires native shape, dtype and layout metadata")
        for name in ["_addr", "size", "nbytes", "ndim", "itemsize"]:  # small-loop(native Array size/address schema)
            if py_type(captured[name]) is not b[].t_int:
                raise Error("TypeError: Array.from_buffer requires native integer size metadata")
        dtype = String(py_item(captured, nk[].k_dtype))
        order = String(py_item(captured, nk[].k_order))
        if not py_contains(py_item(context, nk[].k_codes), PythonObject(dtype)) or (order != "C" and order != "F"):
            raise Error("TypeError: Array.from_buffer requires supported contiguous Array storage")
        shape = List[Int]()
        var dims = py_item(captured, nk[].k_shape)
        for i in range(len(dims)):  # small-loop(admit captured Array dimensions)
            if py_type(dims[i]) is not b[].t_int or Int(py=dims[i]) < 0:
                raise Error("TypeError: Array.from_buffer requires nonnegative integer dimensions")
            shape.append(Int(py=dims[i]))
        address = Int(py=py_item(captured, nk[].k__addr))
        readonly = Bool(py=py_item(captured, nk[].k__readonly))
        if layout.readonly and not readonly:
            raise Error("TypeError: Array metadata cannot make readonly backing storage writable")
    var itemsize = Int(py=py_item(context, nk[].k_itemsizes)[PythonObject(dtype)])
    var count = 1
    for i in range(len(shape)):  # small-loop(admitted output shape product)
        if shape[i] != 0 and count > 9223372036854775807 // shape[i]:
            raise Error("ValueError: Array shape exceeds native indexing")
        count *= shape[i]
    if count > 9223372036854775807 // itemsize:
        raise Error("ValueError: Array byte size exceeds native indexing")
    var nbytes = count * itemsize
    var strides = List[Int](length=len(shape), fill=0)
    stride = itemsize
    for i in range(len(shape)):  # small-loop(publish canonical contiguous strides)
        var axis = len(shape) - i - 1 if order == "C" else i
        strides[axis] = stride
        stride *= shape[axis]
    if is_array:
        var old_strides = py_item(captured, nk[].k_strides)
        if (len(old_strides) != len(shape) or Int(py=py_item(captured, nk[].k_ndim)) != len(shape)
                or Int(py=py_item(captured, nk[].k_size)) != count or Int(py=py_item(captured, nk[].k_nbytes)) != nbytes
                or Int(py=py_item(captured, nk[].k_itemsize)) != itemsize):
            raise Error("ValueError: Array storage metadata is inconsistent")
        for i in range(len(shape)):  # small-loop(validate source layout against its captured order)
            if py_type(old_strides[i]) is not b[].t_int or (count != 0 and shape[i] > 1 and Int(py=old_strides[i]) != strides[i]):
                raise Error("ValueError: Array strides differ from its declared contiguous order")
    var available = layout.count * layout.itemsize
    var offset = address - layout.address if nbytes != 0 else 0
    if offset < 0 or offset > available or nbytes > available - offset:
        raise Error("ValueError: Array view lies outside its retained native storage")
    var raw_address = address if nbytes != 0 else Int(py=py_item(context, nk[].k_empty_address))
    var raw = cpy.lib.get_function[PyObjectPtr]("PyMemoryView_FromMemory")(raw_address, nbytes, Int32(0x100 if readonly else 0x200))
    if not raw:
        raise typed_python_error()
    var bytes_view = PythonObject(from_owned=raw)
    var view = py_call(bytes_view.cast, py_item(context, nk[].k_codes)[PythonObject(dtype)])
    var result = native_storage_allocate(cls)
    # p3-array-arena: the fixed member slots written straight through the
    # retained setters, in the old order (no field dict, no key list).
    _ = py_call(py_item(slots, nk[].k__store).__set__, result, store if owner_pin is None else PythonObject(None))
    _ = py_call(py_item(slots, nk[].k__base).__set__, result, base)
    _ = py_call(py_item(slots, nk[].k__pin).__set__, result, pin if owner_pin is None else owner_pin)
    _ = py_call(py_item(slots, nk[].k__mv).__set__, result, view)
    _ = py_call(py_item(slots, nk[].k__addr).__set__, result, PythonObject(address))
    _ = py_call(py_item(slots, nk[].k__readonly).__set__, result, PythonObject(readonly))
    _ = py_call(py_item(slots, nk[].k_shape).__set__, result, _tuple(shape))
    _ = py_call(py_item(slots, nk[].k_dtype).__set__, result, PythonObject(dtype))
    _ = py_call(py_item(slots, nk[].k_order).__set__, result, PythonObject(order))
    _ = py_call(py_item(slots, nk[].k_strides).__set__, result, _tuple(strides))
    _ = py_call(py_item(slots, nk[].k_ndim).__set__, result, PythonObject(len(shape)))
    _ = py_call(py_item(slots, nk[].k_size).__set__, result, PythonObject(count))
    _ = py_call(py_item(slots, nk[].k_nbytes).__set__, result, PythonObject(nbytes))
    _ = py_call(py_item(slots, nk[].k_itemsize).__set__, result, PythonObject(itemsize))
    _ = borrowed^
    return result
