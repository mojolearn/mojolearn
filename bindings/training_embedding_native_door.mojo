# SPDX-License-Identifier: Apache-2.0
# Public embedding input preparation and ownership; numerical entries unchanged.
from bindings.training_layers_device_unpack import embedding_device
from std.python import Python, PythonObject
from bindings.py_scalars import builtin_types
from bindings.optimizer_container_boundary_unpack import OptimizerInputOwners
from bindings.native_loaded_module_door import native_loaded_module
from std.python._cpython import GILReleased, PyObjectPtr
from bindings.py_balanced import py_call, py_type, py_get
from bindings.optimizer_admission_door import opt_value, opt_numpy
from bindings.optimizer_public_words_unpack import stash_python_error
from bindings.optimizer_public_door import tensor_view, new_array
from core.tensor_view import TensorView
from training.optimizer_input_plan import optimizer_contiguous_address
from bindings.array_layout_boundary_pack import native_shape_pack
from std.memory import unsafe_memcpy
from bindings.optimizer_device_native_door import shape_count
from bindings.training_rms_native_unpack import rms_host_view
from bindings.training_scalar_native_door import training_scalar_number
from bindings.native_numpy_metadata_pack import native_numpy_type
from bindings.sequence_dtype_native_door import sequence_dtype_classes, sequence_dtype_instance, sequence_dtype_create
from gemm.f16_widen import f16_bits_to_f32
from core.training_embedding_inputs import embedding_pack, embedding_cast_refusal
from core.hotpath_impl import cast_elements
from bindings.py_cpython_table import cpython_table
from bindings.optimizer_keys_unpack import optimizer_keys
from bindings.optimizer_keys_unpack import OPTIMIZER_OPN_EMBEDDING_BACKWARD
from bindings.py_balanced import py_item
from bindings.optimizer_descriptor_boundary_door import training_primitive_call, PRIM_EMBEDDING_FORWARD, PRIM_EMBEDDING_BACKWARD


def embedding_native_call(entry: PythonObject, args: PythonObject, list_store: Bool = False) raises -> PythonObject:
    # Call only an admitted native constructor/slot, preserving its exception.
    ref cpy = Python().cpython()
    var result = cpy.PyObject_Call(entry._obj_ptr, args._obj_ptr, PyObjectPtr())
    if not result:
        if list_store:
            # Array._from_flat wrapped native numeric storage construction
            # failures in TypeError. The admitted inputs have no hooks.
            cpython_table()[].PyErr_Clear()
            raise Error("TypeError: cannot build an index Array from these native values")
        var failure = stash_python_error()
        raise failure^
    return PythonObject(from_owned=result)


def embedding_array_leaves(value: PythonObject, mut dims: List[Int], depth: Int,
                           mut leaf_depth: Int, leaves: PythonObject) raises:
    var buffer_pins = OptimizerInputOwners()
    try:
        var value_owner = value
        var view = TensorView()
        _ = tensor_view(value, view, buffer_pins)
        if leaf_depth >= 0 and leaf_depth != depth + len(view.shape):
            raise Error("ValueError: embedding indices must be rectangular")
        leaf_depth = depth + len(view.shape)
        for j in range(len(view.shape)):  # driver-loop: nested Array shape metadata
            if depth + j == len(dims):
                dims.append(view.shape[j])
            elif dims[depth + j] != view.shape[j]:
                raise Error("ValueError: embedding indices must be rectangular")
        if len(dims) != leaf_depth:
            raise Error("ValueError: embedding indices must be rectangular")
        var count = shape_count(view.shape)
        var packed = embedding_pack(view.addr, view.shape, view.strides, view.itemsize, False, 0, count)
        var pointer = packed.unsafe_ptr()
        var dtype = String(value.dtype)
        # The dtype is decided once per Array, not by a string chain per element.
        var code = 0
        if dtype == "<f4":
            code = 1
        elif dtype == "<f8":
            code = 2
        elif dtype == "<f2":
            code = 3
        elif dtype == "<i8":
            code = 4
        elif dtype == "<i4":
            code = 5
        elif dtype == "<u4":
            code = 6
        elif dtype == "<u2":
            code = 7
        elif dtype == "<i1":
            code = 8
        elif dtype == "<u1":
            code = 9
        if code == 0 and count > 0:
            raise Error("TypeError: nested index Array has an unsupported dtype")
        for i in range(count):  # driver-loop: serialize nested native Array leaves into the admitted index envelope
            var scalar = PythonObject(None)
            if code == 1:
                scalar = PythonObject(Float64(pointer.bitcast[Float32]()[i]))
            elif code == 2:
                scalar = PythonObject(pointer.bitcast[Float64]()[i])
            elif code == 3:
                scalar = PythonObject(Float64(f16_bits_to_f32(pointer.bitcast[UInt16]()[i])))
            elif code == 4:
                scalar = PythonObject(Int(pointer.bitcast[Int64]()[i]))
            elif code == 5:
                scalar = PythonObject(Int(pointer.bitcast[Int32]()[i]))
            elif code == 6:
                scalar = PythonObject(Int(pointer.bitcast[UInt32]()[i]))
            elif code == 7:
                scalar = PythonObject(Int(pointer.bitcast[UInt16]()[i]))
            elif code == 8:
                scalar = PythonObject(Int(pointer.bitcast[Int8]()[i]))
            else:
                scalar = PythonObject(Int(pointer[i]))
            py_call(leaves.append, scalar)
        _ = packed^
        _ = value_owner^
    finally:
        _ = buffer_pins^



def embedding_leaves(value: PythonObject, mut dims: List[Int], depth: Int,
                     mut leaf_depth: Int, leaves: PythonObject, context: PythonObject) raises:
    var cls = py_type(value)
    var nk = optimizer_keys()
    if cls is py_item(context, nk[].k_array_class):
        embedding_array_leaves(value, dims, depth, leaf_depth, leaves)
        return
    var native_array = False
    if opt_numpy(cls, context):
        # Only exact ndarray has a nonempty native shape; NumPy scalar shape
        # is empty and its scalar class is retained as a leaf below.
        native_array = cls is native_numpy_type("ndarray", context)
    if cls is py_item(context, nk[].k_container_types)[0] or cls is py_item(context, nk[].k_container_types)[1] or native_array:
        if native_array and Int(py=value.ndim) == 0:
            raise Error("TypeError: iteration over a 0-d array")
        if native_array:
            embedding_numpy_dtype(value, context)
        var size = len(value)
        if depth == len(dims):
            dims.append(size)
        elif dims[depth] != size:
            raise Error("ValueError: embedding indices must be rectangular")
        if leaf_depth >= 0 and depth >= leaf_depth:
            raise Error("ValueError: embedding indices must be rectangular")
        for i in range(size):  # driver-loop: native traversal of the caller's index container
            # Exact native ndarray basic integer indexing returns only an
            # owned native view/scalar. Each next leaf is admitted before use.
            embedding_leaves(value[i], dims, depth + 1, leaf_depth, leaves, context)
        return
    if leaf_depth >= 0 and leaf_depth != depth:
        raise Error("ValueError: embedding indices must be rectangular")
    leaf_depth = depth
    if len(dims) != depth:
        raise Error("ValueError: embedding indices must be rectangular")
    opt_value(value, context)
    py_call(leaves.append, value)


def _int32_leaf(item: PythonObject, int_type: PythonObject, mut codes: List[Int32]) raises -> Bool:
    # One exact int leaf that fits int32, appended; False sends the whole
    # input to the general walk (which raises the same refusals as before).
    if py_type(item) is not int_type:
        return False
    var v = 0
    try:
        v = Int(py=item)
    except:
        return False
    if v < -2147483648 or v > 2147483647:
        return False
    codes.append(Int32(v))
    return True


def embedding_int_list(value: PythonObject) raises -> PythonObject:
    """The common index input, an exact list/tuple of exact ints (or a
    rectangular list/tuple of such rows) that fit int32, read in one native
    pass into a new int32 Array: (array, address, count, shape) or None for
    every other input (lane p3-neural-blocks). The general path walked each
    leaf through Python (admission, a bound append), scanned the leaves
    twice more, built an `array('q')` through a Python call and cast it with
    a second binding call. Same int32 values: an exact int in int32 range
    is exactly what that cast produced; anything else (bool, float, a NumPy
    scalar, out of range, ragged, deeper nesting, empty) takes the general
    path and its refusals."""
    var b = builtin_types()
    var cls = py_type(value)
    if cls is not b[].t_list and cls is not b[].t_tuple:
        return PythonObject(None)
    var rows = len(value)
    if rows == 0:
        return PythonObject(None)
    var first = value[0]
    var nested = py_type(first) is b[].t_list or py_type(first) is b[].t_tuple
    var width = len(first) if nested else 1
    if width == 0:
        return PythonObject(None)
    var codes = List[Int32](capacity=rows * width)
    var shape = List[Int]()
    shape.append(rows)
    if nested:
        shape.append(width)
        for i in range(rows):  # driver-loop: rows of the caller's index list
            var row = value[i]
            var row_cls = py_type(row)
            if (row_cls is not b[].t_list and row_cls is not b[].t_tuple) or len(row) != width:
                return PythonObject(None)
            for j in range(width):  # driver-loop: one native read per index of the row
                if not _int32_leaf(row[j], b[].t_int, codes):
                    return PythonObject(None)
    else:
        for i in range(rows):  # driver-loop: one native read per index
            if not _int32_leaf(value[i], b[].t_int, codes):
                return PythonObject(None)
    var count = len(codes)
    var out = new_array([count], "<i4")
    unsafe_memcpy(dest=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=out._addr)),
           src=codes.unsafe_ptr().unsafe_origin_cast[MutUntrackedOrigin](), count=count)
    # The untracked-origin source pointer does not extend `codes`' lifetime:
    # without this keep-alive the list's buffer can be freed (ASAP
    # destruction after its last tracked use) before the copy reads it, and
    # forward([1, 2]) read allocator words as ids (test_cluster_input_refusals::
    # test_embedding_refuses_float_ids: "id 341002080 at position 0").
    _ = codes^
    return Python.tuple(out, out._addr, count, native_shape_pack(shape))


def embedding_numpy_dtype(value: PythonObject, context: PythonObject) raises:
    var dtype = value.dtype
    var admitted = sequence_dtype_instance(dtype, sequence_dtype_classes(context))
    for code in ["q", "Q"]:  # driver-loop: native long-long descriptor aliases
        admitted = admitted or py_type(dtype) is py_type(sequence_dtype_create(PythonObject(code), context))
    if not admitted:
        raise Error("TypeError: embedding indices require a built-in native dtype")
    var kind = String(dtype.kind)
    if kind == "c":
        raise Error("ValueError: Complex data not supported for embedding indices")
    if kind != "b" and kind != "i" and kind != "u" and kind != "f" and kind != "O":
        raise Error("TypeError: embedding indices require a supported real numeric buffer")


def embedding_leaf_store(leaves: PythonObject, object_array: Bool, context: PythonObject) raises -> PythonObject:
    var b = native_loaded_module("builtins")
    var floating = False
    # The native float64 scalar class is read once per call, not once per
    # leaf (it was a dtype construction inside the leaf loop).
    # Optional, not a PythonObject(None) sentinel: Mojo 1.2.0 fails to lower a loop-carried PythonObject read and reassigned in the loop (modular/modular#7546). Its presence is the read-once flag.
    var f8_type = Optional[PythonObject]()
    for i in range(len(leaves)):  # driver-loop: validate every input scalar before any native conversion slot
        var value = leaves[i]
        var cls = py_type(value)
        var builtin = cls is b.bool or cls is b.int or cls is b.float
        var numpy = opt_numpy(cls, context)
        if not builtin and not numpy:
            raise Error("TypeError: embedding indices require native real numbers without Python conversion hooks")
        if numpy:
            if cls is native_numpy_type("ndarray", context):
                # An ndarray stored inside an object array is not a real
                # scalar. Never invoke its conversion protocol as a leaf.
                raise Error("TypeError: embedding object indices require real scalar values")
            var kind = String(value.dtype.kind)
            if kind != "b" and kind != "i" and kind != "u" and kind != "f":
                raise Error("TypeError: embedding indices require real numbers")
        # The previous list door inferred f64 only from Python float or its
        # native float64 subtype. Object buffers with any NumPy real scalar
        # used f64; retain that distinct promotion before the int32 cast.
        if numpy and not object_array and not floating and not f8_type:
            f8_type = sequence_dtype_create(PythonObject("f8"), context).type
        floating = floating or cls is b.float or (numpy and (object_array or (Bool(f8_type) and cls is f8_type.value())))
    if not floating:
        for i in range(len(leaves)):  # driver-loop: preserve the list door's integer-leaf admission
            var cls = py_type(leaves[i])
            if cls is not b.int and cls is not b.bool:
                raise Error("TypeError: embedding index lists require native Python integers or a floating-point leaf")
    var nk = optimizer_keys()
    var constructor = py_item(context, nk[].k_array_type)
    if constructor is not py_item(context, nk[].k_buffer_types)[2]:
        raise Error("TypeError: embedding index storage requires the connected native array constructor")
    var store = embedding_native_call(constructor, Python.tuple("d" if floating else "q", leaves), True)
    return Python.tuple(store, 1 if floating else 3)


def embedding_indices(value: PythonObject, context: PythonObject, mut buffer_pins: OptimizerInputOwners) raises -> PythonObject:
    var fast = embedding_int_list(value)
    if fast is not None:
        return Python.tuple(fast[0], fast[1], fast[2])
    var value_owner = value
    var nk = optimizer_keys()
    var numpy = py_get(py_item(context, nk[].k_modules), nk[].k_numpy)
    # The complex-scalar refusal reads NumPy scalar classes only: an exact
    # ndarray or Array is neither, so it skips the class loop (lane
    # p3-neural-blocks; it was two boxed reads per scalar class per call).
    var value_cls = py_type(value)
    var container = value_cls is py_item(context, nk[].k_array_class) or (numpy is not None and value_cls is native_numpy_type("ndarray", context))
    if not container and numpy is not None and py_type(numpy) is py_item(context, nk[].k_module_type):
        var classes = sequence_dtype_classes(context)
        for i in range(len(classes)):  # driver-loop: preserve native complex-scalar refusal before general admission
            if py_type(value) is classes[i][1] and String(value.dtype.kind) == "c":
                raise Error("ValueError: Complex data not supported for embedding indices")
    opt_value(value, context)
    var b = native_loaded_module("builtins")
    if opt_numpy(py_type(value), context):
        embedding_numpy_dtype(value, context)
    var view = TensorView()
    var storage = PythonObject(None)
    var source_code = -1
    var bytes = List[UInt8]()
    var count = 0
    var source_addr = 0
    if tensor_view(value, view, buffer_pins):
        count = shape_count(view.shape)
        if count == 0:
            raise Error("ValueError: embedding indices must be nonempty")
        var format = view.fmt
        var swapped = format.startswith(">") or format.startswith("!")
        if format.byte_length() > 1 and (swapped or format.startswith("@") or format.startswith("=") or format.startswith("<")):
            var normalized = String(format[byte=1:])
            format = normalized^
        if format == "O":
            # Exact native object ndarray + admitted builtin dtype. Public
            # scalar item access INCREFs one stored object, with no numeric
            # conversion; admit every resulting leaf before calling a slot.
            var leaves = Python.list()
            ref cpy = Python().cpython()
            # The stored object pointers are read straight from the buffer
            # in logical C order (lane p3-neural-blocks): no index tuple, no
            # by-name PyObject_GetItem per element. An exact object ndarray's
            # item access returned the same stored object (one new
            # reference); the leaves are admitted below as before.
            var steps = view.strides.copy()
            if not view.has_strides or len(steps) != len(view.shape):
                steps = List[Int](length=len(view.shape), fill=0)
                var step = view.itemsize
                for j in range(len(view.shape) - 1, -1, -1):  # driver-loop: C-order strides of the object buffer
                    steps[j] = step
                    step *= view.shape[j]
            for i in range(count):  # driver-loop: native index-container item unboxing in logical C order
                var remaining = i
                var offset = 0
                for j in range(len(view.shape) - 1, -1, -1):  # driver-loop: byte offset of one stored item
                    offset += (remaining % view.shape[j]) * steps[j]
                    remaining //= view.shape[j]
                var raw = MutPointer[PyObjectPtr, MutUntrackedOrigin](unsafe_from_address=view.addr + offset)[0]
                if not raw:
                    raise Error("TypeError: embedding indices contain an uninitialized object slot")
                var scalar = PythonObject(from_owned=cpy.Py_NewRef(raw))
                py_call(leaves.append, scalar)
            var packed = embedding_leaf_store(leaves, True, context)
            storage = packed[0]
            source_code = Int(py=packed[1])
            source_addr = Int(py=py_call(storage.buffer_info)[0])
            _ = leaves^
        else:
            if format.startswith("Z"):
                raise Error("ValueError: Complex data not supported for embedding indices")
            if format == "f" and view.itemsize == 4:
                source_code = 0
            elif format == "d" and view.itemsize == 8:
                source_code = 1
            elif (format == "i" or format == "l" or format == "q" or format == "n") and view.itemsize == 4:
                source_code = 2
            elif (format == "i" or format == "l" or format == "q" or format == "n") and view.itemsize == 8:
                source_code = 3
            elif (format == "I" or format == "L" or format == "Q" or format == "N") and view.itemsize == 4:
                source_code = 4
            elif (format == "?" or format == "B") and view.itemsize == 1:
                source_code = 5
            elif format == "H" and view.itemsize == 2:
                source_code = 6
            elif format == "b" and view.itemsize == 1:
                source_code = 7
            elif format == "e" and view.itemsize == 2:
                source_code = 8
            elif format == "h" and view.itemsize == 2:
                source_code = 9
            elif (format == "L" or format == "Q" or format == "N") and view.itemsize == 8:
                source_code = 10
            else:
                raise Error("TypeError: embedding indices require a supported real numeric buffer")
            if source_code == 2 and view.c_contig and not swapped:
                # Existing contiguous int32 indices are already the kernel
                # contract. Keep their owner alive and pass the same bytes.
                return Python.tuple(value, view.addr, count)
            bytes = embedding_pack(view.addr, view.shape, view.strides, view.itemsize, swapped, source_code, count)
            source_code = 2 if source_code == 9 else (3 if source_code == 10 else source_code)
            source_addr = Int(bytes.unsafe_ptr())
    else:
        var dims = List[Int]()
        var depth = -1
        var leaves = Python.list()
        embedding_leaves(value, dims, 0, depth, leaves, context)
        count = len(leaves)
        if count == 0:
            raise Error("ValueError: embedding indices must be nonempty")
        var packed = embedding_leaf_store(leaves, False, context)
        storage = packed[0]
        source_code = Int(py=packed[1])
        source_addr = Int(py=py_call(storage.buffer_info)[0])
        _ = leaves^
    var result = new_array([count], "<i4")
    # The index cast is the typed kernel itself (core/hotpath_impl.mojo `cast_elements`, the body the base
    # binding's by-name `cast_elements` ran), called directly with the GIL released (lane typed-core-L8 wave 5;
    # was a py_call of the context's `embedding_index_cast` entry with five boxed words, after a type check).
    # The cell is still admitted as before (wave 5b): a replaced cell is refused in the old words, at the old
    # cost (two held-key reads and one type compare per call); it is never called.
    var entry = py_item(context, nk[].k_embedding_index_cast)
    if py_type(entry) is not py_item(context, nk[].k_device_finalizer_types)[2]:
        raise Error("TypeError: embedding requires its connected compiled index cast")
    var result_addr = Int(py=result._addr)
    var status = 0
    try:
        with GILReleased(Python()):
            status = cast_elements(source_addr, source_code, result_addr, 2, count)
    except released_error:
        # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
        _ = result
        _ = value_owner
        _ = storage
        raise released_error^
    if status != 0:
        embedding_cast_refusal(source_addr, source_code, count)
    _ = bytes^
    _ = storage^
    _ = value_owner^
    return Python.tuple(result, result._addr, count)


def training_embedding_operation(operation: Int, where: PythonObject, values: PythonObject, entries: PythonObject,
                                 context: PythonObject) raises -> PythonObject:
    var buffer_pins = OptimizerInputOwners()
    try:
        var backward = operation == OPTIMIZER_OPN_EMBEDDING_BACKWARD
        # the arguments and the admitted `device` item (lane vdf-linalg; read by the router)
        if len(values) != (4 if backward else 3):
            raise Error("TypeError: invalid embedding argument envelope")
        # lane typed-core-L8 wave 4e: the host route calls the image's typed primitive table (PRIM_EMBEDDING_*); the
        # by-name entry is never called. Its admission is kept as the old door made it (lane TFIX2-OWNERS, as
        # 98140b8af8 kept the index-cast cell's): a replaced entry is refused in the old words, at the old cost (one
        # dictionary read and one type compare per call), before any argument is read.
        var nk = optimizer_keys()
        var entry = py_item(entries, where)
        if py_type(entry) is not py_item(context, nk[].k_device_finalizer_types)[2]:
            raise Error("TypeError: embedding requires its connected compiled entry")
        var input = values[0]
        if py_type(input) is py_item(context, nk[].k_device_class):
            # lane vdf-linalg2: a TrainDeviceArray weight / dy runs the device
            # entry in place (bindings/training_layers_device_unpack.mojo);
            # the ids are admitted as on the host path
            var dev_ids = embedding_indices(values[1], context, buffer_pins)
            var dev_vocab = 0
            if backward:
                dev_vocab = Int(py=training_scalar_number(values[2], where, context, True))
                if dev_vocab < 0:
                    raise Error("ValueError: negative embedding vocabulary size")
            var dev_result = embedding_device(backward, where, input, Int(py=dev_ids[1]), Int(py=dev_ids[2]),
                                              dev_vocab, entries, context)
            _ = dev_ids^
            return dev_result
        var view = TensorView()
        rms_host_view(input, "dy" if backward else "weight", where, view, buffer_pins)
        if len(view.shape) != 2:
            raise Error("ValueError: mojolearn." + String(py=where) + ": " + ("dy must be (N, D)" if backward else "weight must be (V, D)"))
        var ids = embedding_indices(values[1], context, buffer_pins)
        var count = Int(py=ids[2])
        if backward and count != view.shape[0]:
            raise Error("ValueError: mojolearn.embedding_backward: ids and dy row counts differ")
        var vocab = view.shape[0]
        if backward:
            vocab = Int(py=training_scalar_number(values[2], where, context, True))
            if vocab < 0:
                raise Error("ValueError: negative embedding vocabulary size")
        _ = shape_count([vocab, view.shape[1]])
        var result = new_array([vocab if backward else count, view.shape[1]], "<f4")
        var keep = List[List[Float32]]()
        var address = 0
        try:
            with GILReleased(Python()):
                address = optimizer_contiguous_address(view, keep)
        except released_error:
            # THE SAFETY RULES 1 (RAISE-EDGE): named on the raise edge too
            _ = result
            _ = ids
            raise released_error^
        if backward:
            # The public contract converted vocab for allocation and again for
            # launch metadata; preserve native scalar warnings from both calls.
            vocab = Int(py=training_scalar_number(values[2], where, context, True))
        _ = training_primitive_call(entries, PRIM_EMBEDDING_BACKWARD if backward else PRIM_EMBEDDING_FORWARD,
                                    [Int(py=result._addr), address, Int(py=ids[1])], [count, vocab, view.shape[1]],
                                    List[Float64]())
        _ = keep^
        _ = input^
        _ = ids^
        return result
    finally:
        _ = buffer_pins^
