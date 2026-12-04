# SPDX-License-Identifier: Apache-2.0
# Native classical ABI preparation. Only admitted native buffers are read;
# dtype conversion is the shared integer-defined CastIn conversion.
#
# Two array types cross this door. With NumPy installed, inputs are read as
# and outputs made as ndarrays (the context connects `ndarray`). Without
# NumPy, they are mojolearn Arrays: a caller's Array is read in place, a buffer
# or a nested sequence is packed once into an Array, and every output and
# working buffer is an Array assembled from its slots (no Python code runs).
# The kernels see the same element values either way, so both installs
# compute the same bits.
from bindings.native_array_storage_door import native_array_from_bytes, native_array_zeros
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_cpython_table import cpython_table
from bindings.p3_labels_metrics_native_door import p3_type_word
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.native_buffer_owner_pack import native_buffer_view, native_storage_allocate
from bindings.py_balanced import py_call, py_type, py_get, py_setattr
from core.cast_in import cast_in_kind, NPY_HALF, NPY_FLOAT, NPY_DOUBLE
from bindings.sequential_arrays_door import sequential_array, sequential_array_native, sequential_address
from bindings.sequential_inputs_door import sequential_input, sequential_sequence_native
from core.sequential_input_plan import sequence_array_typestr
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.native_array_storage_admission_door import array_storage_admit, array_storage_address
from core.native_array_layout import NativeArrayLayout, native_matrix_shape, native_array_code as _store_code, native_array_itemsize
from providers.python.array_layout_boundary_unpack import native_shape_unpack
from providers.python.array_layout_boundary_pack import native_shape_pack
from bindings.classical_keys_unpack import classical_keys
from bindings.py_balanced import py_item
from bindings.native_array_storage_door import native_array_unfilled
from bindings.arrow_table_unpack import (
    arrow_table_kind, arrow_table_read, arrow_table_fill, arrow_table_shape, arrow_array_typestr,
    ArrowTableCapture, ARROW_NONE,
)


def classical_numpy(context: PythonObject) raises -> Bool:
    """True when NumPy is connected: arrays are ndarrays. Otherwise they are
    mojolearn Arrays."""
    var nk = classical_keys()
    return py_get(context, nk[].k_ndarray) is not None


def classical_is_array(value: PythonObject, context: PythonObject) raises -> Bool:
    """True for an exact mojolearn Array."""
    var nk = classical_keys()
    return py_type(value) is py_item(context, nk[].k_array_class)


def classical_address(value: PythonObject) raises -> PythonObject:
    """The data address of an ndarray or a mojolearn Array. An Array's is its
    `_addr` slot, read without running any of its Python properties."""
    # p3-labels-metrics: the Array class read by C dict lookups (sys.modules,
    # then the module's own dict), not the sys module stamp walk, a
    # `.modules` attribute and a module attribute read per address.
    ref cpy = Python().cpython()
    var t = cpython_table()
    var modules = t[].PyImport_GetModuleDict()
    if modules:
        var module_key = PythonObject("mojolearn._array")
        var module = t[].PyDict_GetItem(modules, module_key._obj_ptr)
        if module:
            # NULL (SystemError set) for an object that is not a module:
            # cleared, and the general path below answers.
            var fields = cpython_table()[].PyModule_GetDict(module)
            if fields:
                var array_key = PythonObject("Array")
                var cls = t[].PyDict_GetItem(fields, array_key._obj_ptr)
                if cls and p3_type_word(value._obj_ptr) == Int(cls):
                    return array_storage_address(value)
                return sequential_address(value)
            cpython_table()[].PyErr_Clear()
    var module = py_get(native_loaded_module("sys").modules, "mojolearn._array")
    if module is not None and py_type(value) is module.Array:
        return array_storage_address(value)
    return sequential_address(value)


def classical_same_buffer(source: PythonObject, value: PythonObject) raises -> Bool:
    """Whether the admitted `value` reads `source`'s own buffer (admission
    made no copy): the same object, or the same data address. A source with
    no buffer (a list, a scalar) answers False. The metric doors' residency
    test (lane vdf-xm-wire2): only a caller's buffer is kept resident inside
    `resident()`; a converted copy is a per-call temporary."""
    if source is value:
        return True
    try:
        return Int(py=classical_address(source)) == Int(py=classical_address(value))
    except:
        return False


def classical_wrap_array(store: PythonObject, shape: PythonObject, typestr: String, order: String,
                         context: PythonObject) raises -> PythonObject:
    """A mojolearn Array owning `store`, an `array.array` of the dtype's store
    code laid out in `order`. Assembled from its slots, so no Python runs."""
    var layout = NativeArrayLayout(native_shape_unpack(shape), Int(py=store.itemsize), order)
    return classical_wrap_layout(store, layout, typestr, context)


def classical_wrap_layout(store: PythonObject, layout: NativeArrayLayout, typestr: String,
    context: PythonObject) raises -> PythonObject:
    if layout.count != len(store):
        raise Error("RuntimeError: an array store does not match its shape")
    var nk = classical_keys()
    var cls = py_item(context, nk[].k_array_class)
    _ = array_storage_admit(cls, cls, py_item(context, nk[].k_array_storage_slots), "Array native output")
    return classical_wrap_admitted_layout(cls, store, layout, typestr)


def classical_wrap_admitted_layout(cls: PythonObject, store: PythonObject, layout: NativeArrayLayout,
                                   typestr: String) raises -> PythonObject:
    # The slot writes of classical_wrap_layout for a class whose storage layout
    # the CALLER already admitted. array_storage_admit requires the slot
    # descriptors' __objclass__ to be `cls` itself and refuses a class carrying
    # __del__, so a connected Array subclass (the byte LM's pooled logits,
    # admitted by its own pinned-ancestry check in byte_lm_trainer_native_door)
    # can never pass it; that refusal ("Array native storage descriptors
    # changed") broke lm-forward logits from 80df8451eb on.
    if layout.count != len(store):
        raise Error("RuntimeError: an array store does not match its shape")
    var array = native_storage_allocate(cls)
    py_setattr(array, "_store", store)
    py_setattr(array, "_base", PythonObject(None))
    py_setattr(array, "_pin", PythonObject(None))
    py_setattr(array, "_mv", native_buffer_view(store))
    py_setattr(array, "_addr", PythonObject(native_buffer_address(store)))
    py_setattr(array, "_readonly", PythonObject(False))
    py_setattr(array, "shape", native_shape_pack(layout.shape))
    py_setattr(array, "dtype", PythonObject(typestr))
    py_setattr(array, "ndim", PythonObject(len(layout.shape)))
    py_setattr(array, "size", PythonObject(layout.count))
    py_setattr(array, "nbytes", PythonObject(layout.nbytes))
    py_setattr(array, "itemsize", PythonObject(layout.itemsize))
    py_setattr(array, "strides", native_shape_pack(layout.strides))
    py_setattr(array, "order", PythonObject(layout.order))
    return array


def classical_typed(shape: PythonObject, typestr: String, context: PythonObject) raises -> PythonObject:
    """A zero-filled C-order array of `shape` holding "<f4", "<f8" or "<i8"."""
    return classical_typed_native(native_shape_unpack(shape), typestr, context)


def classical_typed_native(shape: List[Int], typestr: String, context: PythonObject) raises -> PythonObject:
    if classical_numpy(context):
        var key = String("float32") if typestr == "<f4" else (String("float64") if typestr == "<f8" else String("int64"))
        return sequential_array_native(shape, context[PythonObject(key)], context)
    var width = native_array_itemsize(typestr)
    var layout = NativeArrayLayout(shape.copy(), width)
    var store = native_array_zeros(String(_store_code(typestr)), layout.count)
    return classical_wrap_layout(store, layout, typestr, context)


def classical_array(rows: Int, cols: Int, context: PythonObject, wide: Bool = False) raises -> PythonObject:
    return classical_typed_native(native_matrix_shape(rows, cols),
                           "<f8" if wide else "<f4", context)


def _buffer_typestr(view: PythonObject, name: String) raises -> String:
    """The Array dtype holding a native buffer format's elements."""
    var format = String(view.format)
    var item = Int(py=view.itemsize)
    var code = format
    if format.byte_length() == 2:
        var first = String(format[byte=0:1])
        if first == ">" or first == "!":
            raise Error("TypeError: " + name + " must be in native byte order")
        if first == "@" or first == "=" or first == "<":
            code = String(format[byte=1:2])
    if code == "f" and item == 4:
        return "<f4"
    if code == "d" and item == 8:
        return "<f8"
    if code == "e" and item == 2:
        return "<f2"
    if (code == "?" or code == "B") and item == 1:
        # A bool's bytes are 0 and 1, read as the same unsigned bytes.
        return "<u1"
    if code == "b" and item == 1:
        return "<i1"
    if code == "H" and item == 2:
        return "<u2"
    if code == "i" or code == "l" or code == "q" or code == "n":
        if item == 4:
            return "<i4"
        if item == 8:
            return "<i8"
    if (code == "I" or code == "L") and item == 4:
        return "<u4"
    raise Error("TypeError: " + name + " has buffer format '" + format + "'; without NumPy, mojolearn reads "
                + "bool, int8, uint8, uint16, int32, uint32, int64, float16, float32 and float64 buffers")


def classical_input(value: PythonObject, context: PythonObject, name: String = "input") raises -> PythonObject:
    """An admitted input as an array, before any cast: an ndarray view with
    NumPy, a mojolearn Array without it (the caller's own Array, or one
    C-order copy of a buffer's or a nested sequence's numbers)."""
    if classical_numpy(context):
        return sequential_input(value, context)
    if classical_is_array(value, context):
        return value
    var b = builtin_types()
    var nk = classical_keys()
    if py_type(value) is b[].t_memoryview or py_type(value) is py_item(context, nk[].k_array_type) or py_type(value) is b[].t_bytearray:
        var view = native_buffer_view(value)
        var typestr = _buffer_typestr(view, name)
        # memoryview.tobytes packs any strides in C order, in C.
        var store = native_array_from_bytes(String(_store_code(typestr)), py_call(view.tobytes, "C"))
        return classical_wrap_array(store, view.shape, typestr, "C", context)
    try:
        return _classical_sequence_input(value, context, name)
    except error:
        # Lane dataframe-1: a pyarrow or Polars table or column, where the
        # sequence reader refused it (an Array, buffer or list caller never
        # reaches this handler): one C-order copy as a mojolearn Array.
        var arrow = arrow_table_kind(value)
        if arrow == ARROW_NONE:
            raise error^
        return _classical_arrow_input(value, arrow, context, name)


@always_inline
def _classical_sequence_input(value: PythonObject, context: PythonObject, name: String) raises -> PythonObject:
    """`classical_input`'s nested-sequence form without NumPy: one packed
    copy as a mojolearn Array."""
    var packed = sequential_sequence_native(value, context)
    var typestr = sequence_array_typestr(packed.kind, packed.itemsize, name)
    var layout = NativeArrayLayout(packed.shape.copy(), packed.itemsize)
    return classical_wrap_layout(packed.storage, layout, typestr, context)


def _classical_arrow_input(value: PythonObject, kind: Int, context: PythonObject, name: String) raises -> PythonObject:
    """An Arrow input (bindings/arrow_table_unpack.mojo) without NumPy: ONE
    fresh C-order mojolearn Array of its columns' promoted dtype (the nearest
    Array dtype, `arrow_array_typestr`), rows x cols for a table, rows for a
    column."""
    var capture = ArrowTableCapture()
    var result = PythonObject(None)
    try:
        arrow_table_read(capture, value, kind, name)
        var typestr = arrow_array_typestr(capture.plan.letter, capture.plan.itemsize)
        var width = native_array_itemsize(typestr)
        var letter = String(typestr[byte=1:2])
        var count = capture.plan.count()
        var store = native_array_unfilled(String(_store_code(typestr)), count)
        var destination = native_buffer_address(store) if count > 0 else 0
        arrow_table_fill(capture, destination, letter, width, name)
        var layout = NativeArrayLayout(arrow_table_shape(capture), width)
        result = classical_wrap_layout(store, layout, typestr, context)
    finally:
        capture.release()
    return result


def classical_kind(value: PythonObject, context: PythonObject) raises -> String:
    """The element kind letter: 'b', 'i', 'u', 'f' or 'c' for an ndarray;
    'i', 'u' or 'f' for an Array (its dtype is a little-endian typestr)."""
    if classical_is_array(value, context):
        return String(value.dtype[1])
    return String(value.dtype.kind)


def classical_cast_kind(value: PythonObject, item: Int, name: String, context: PythonObject) raises -> Int:
    """The CastIn element kind of an admitted array."""
    if classical_is_array(value, context):
        var letter = classical_kind(value, context)
        if letter == "f":
            return cast_in_kind(NPY_HALF if item == 2 else (NPY_FLOAT if item == 4 else NPY_DOUBLE), item, name)
        # Signed numbers are odd and unsigned even in the dtype numbering.
        return cast_in_kind(1 if letter == "i" else 2, item, name)
    return cast_in_kind(Int(py=value.dtype.num), item, name)


def classical_c_order(value: PythonObject, context: PythonObject) raises -> Bool:
    """True when the array is laid out in C order."""
    if classical_is_array(value, context):
        return String(value.order) == "C" or Int(py=value.ndim) < 2
    return Bool(py=value.flags.c_contiguous)


def classical_dtype_is(dtype: PythonObject, canonical: PythonObject, typestr: String) raises -> Bool:
    """`dtype` is NumPy's `canonical` dtype: the same object, or an equal
    instance of the same exact C dtype class (`.str` is its typestr). An
    unpickled ndarray carries a NEW dtype instance (numpy.dtype's reduce
    rebuilds it with copy=True), so identity alone refused arrays returned
    by a pool worker. No dtype method or protocol is called."""
    if dtype is canonical:
        return True
    return py_type(dtype) is py_type(canonical) and String(dtype.str) == typestr


def classical_is_f32(value: PythonObject, context: PythonObject) raises -> Bool:
    if classical_is_array(value, context):
        return String(value.dtype) == "<f4"
    var nk = classical_keys()
    return classical_dtype_is(value.dtype, py_item(context, nk[].k_float32), "<f4")


def classical_dtype_str(value: PythonObject, context: PythonObject) raises -> String:
    """The array's typestr, such as "<f4"."""
    if classical_is_array(value, context):
        return String(value.dtype)
    return String(value.dtype.str)


def classical_c_bytes(value: PythonObject, name: String, context: PythonObject) raises -> PythonObject:
    """The array's bytes in C order: a borrowed byte view of a C-ordered
    array, otherwise one copy."""
    var b = builtin_types()
    if classical_is_array(value, context):
        if not classical_c_order(value, context):
            raise Error("TypeError: " + name + " must be a C-ordered Array to be saved without NumPy")
        return b[].t_bytes() if Int(py=value.nbytes) == 0 else py_call(value._mv.cast, "B")
    var view = native_buffer_view(value)
    if Int(py=value.nbytes) == 0:
        return b[].t_bytes()
    return py_call(view.cast, "B") if Bool(py=value.flags.c_contiguous) else py_call(view.tobytes, "C")


def classical_i64(value: PythonObject, index: Int) raises -> Int:
    """Element `index` of a checked int64 array of at most two elements
    (C and Fortran order coincide)."""
    return Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(value)))[index])


def classical_f64(value: PythonObject, index: Int) raises -> Float64:
    """Element `index` of a checked float64 array of at most two elements."""
    return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=Int(py=classical_address(value)))[index]


# TOMBSTONE: classical_host_f32 (superseded by the one admission path) deleted 2026-11-08 by lane consol-a0-admission; code recoverable at ef4bce3a7e.
# Restore: experiments/removed/A0_ADMISSION_HELPERS.patch. Its body is
# bindings/admitted_input_unpack.mojo `admit_x(source, ndim, name, context, ...)`, same signature.


def classical_word(value: PythonObject, index: Int = 0) raises -> Float64:
    var address = Int(py=classical_address(value))
    if Int(py=value.itemsize) == 8:
        return MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address)[index]
    return Float64(MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address)[index])


# TOMBSTONE: classical_host_weights (zero callers) deleted 2026-11-08 by lane consol-a0-admission; code recoverable at ef4bce3a7e.
# Restore: experiments/removed/A0_ADMISSION_HELPERS.patch. sample_weight is admitted by
# bindings/admitted_input_unpack.mojo `admit_weights`.
# TOMBSTONE: classical_host_weights (orphan function: no caller) deleted 2026-11-08 by 7b2e1d1d83; code recoverable at 41ffcec665.
# Restore: git apply experiments/removed/dead_entries_orphan_functions.patch
