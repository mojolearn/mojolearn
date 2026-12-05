# SPDX-License-Identifier: Apache-2.0
"""CPython container allocation used by the native generation owner: the UNPACK
(buffer admission to an address and words) and PACK (a native store wrapped as an
Array) of the generation family. Its RUN is typed, in
`core/generation_buffers_impl.mojo`: id conversion, layout words, the state
shape check and the state copy. No device or process question is asked here.

Only C builtins are invoked. Array.__init__, reshape, __buffer__, and package
helpers never run. A foreign buffer is packed inside the operation's boundary.

Every call with an argument, attribute assignment and type query goes through
bindings/py_balanced.mojo: Mojo 1.0's PythonObject call and `__setattr__` keep
one extra reference on each argument or value (docs/MODULAR_ASKS.md), which
kept every array built here, and the caller's buffers, alive for ever.
"""
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module, NativeModules
from bindings.native_class_admission_door import class_record, class_admit
from bindings.py_balanced import py_call, py_setattr, py_type, py_setitem, py_contains
from bindings.native_array_snapshot_door import native_array_slots, native_array_snapshot
from bindings.native_array_storage_door import native_array_zeros, native_array_unfilled
from bindings.native_buffer_address_unpack import native_buffer_address
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze_foreign
from core.weight_epoch import weight_epoch_bump
from providers.python.borrowed_buffer_pyapi_unpack import admit_native_buffer_exporter
from core.generation_buffers_impl import (
    generation_ids_into, generation_array_layout, generation_shape_size, generation_shape_text,
    generation_bytes_copy,
)
from core.shared_slot import SharedSlot


struct GenerationBoundary(Defaultable, Movable):
    var bi: PythonObject
    var arrays: PythonObject
    var array_cls: PythonObject
    var state_cls: PythonObject
    var layer_classes: PythonObject
    var stream_cls: PythonObject
    # The Array context dictionary, built once per connected Array class
    # (formerly a new dictionary per call).
    var array_context: PythonObject
    # The class tuple admitted last and its layer-registry size: a repeat
    # call with the same tuple object and an unchanged registry size skips
    # the full re-admission (generator draws call this per draw).
    var admitted_classes: PythonObject
    var admitted_layer_count: Int

    def __init__(out self):
        self.bi = PythonObject(None)
        self.arrays = PythonObject(None)
        self.array_cls = PythonObject(None)
        self.state_cls = PythonObject(None)
        self.layer_classes = PythonObject(None)
        self.stream_cls = PythonObject(None)
        self.array_context = PythonObject(None)
        self.admitted_classes = PythonObject(None)
        self.admitted_layer_count = -1


comptime GENERATION_BOUNDARY = SharedSlot[GenerationBoundary, "MojolearnCausalGenerationBoundaryV1"]


def generation_initialize_binding(classes: PythonObject) raises -> PythonObject:
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    if (g[].admitted_classes is not None and classes is g[].admitted_classes
            and len(classes[2]) == g[].admitted_layer_count):
        return PythonObject(None)
    g[].bi = native_loaded_module("builtins")
    if py_type(classes) is not g[].bi.tuple or len(classes) != 4:
        raise Error("TypeError: generation requires its import-connected class tuple")
    for index in [0, 1, 3]:  # small-loop(generation owner class identities)
        if py_type(classes[index]) is not g[].bi.type:
            raise Error("TypeError: generation owner classes require native type metadata")
    if g[].array_cls is not None and g[].array_cls is not classes[0]:
        raise Error("TypeError: generation Array identity cannot be replaced")
    if ((g[].state_cls is not None and g[].state_cls is not classes[1])
            or (g[].stream_cls is not None and g[].stream_cls is not classes[3])):
        raise Error("TypeError: generation state and stream identities cannot be replaced")
    if py_type(classes[2]) is not g[].bi.dict:
        raise Error("TypeError: generation layer classes require an exact dictionary")
    var layer_names = py_call(g[].bi.list, classes[2].keys())
    for i in range(len(layer_names)):  # small-loop(import-connected layer class registry)
        if py_type(layer_names[i]) is not g[].bi.str:
            raise Error("TypeError: generation layer class names require native strings")
    var layer_classes = py_call(g[].bi.dict, classes[2])
    if g[].layer_classes is not None and len(g[].layer_classes) != len(layer_names):
        raise Error("TypeError: generation layer class registry cannot be resized")
    for i in range(len(layer_names)):  # small-loop(capture generation layer class identities)
        if py_type(layer_classes[layer_names[i]]) is not g[].bi.type:
            raise Error("TypeError: generation layer classes require native type metadata")
        if g[].layer_classes is not None:
            if (not py_contains(g[].layer_classes, layer_names[i])
                    or g[].layer_classes[layer_names[i]] is not layer_classes[layer_names[i]]):
                raise Error("TypeError: generation layer class identities cannot be replaced")
    g[].arrays = native_loaded_module("array").array
    g[].array_cls = classes[0]
    g[].state_cls = classes[1]
    g[].layer_classes = layer_classes
    g[].stream_cls = classes[3]
    g[].admitted_classes = classes
    g[].admitted_layer_count = len(layer_names)
    return PythonObject(None)


def generation_array_context() raises -> PythonObject:
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    var cls = g[].array_cls
    if cls is None:
        raise Error("RuntimeError: generation requires its import-time Array connection")
    # The Array class identity can never be replaced after connection
    # (generation_initialize_binding refuses it), so one context serves
    # every call.
    if g[].array_context is None or g[].array_context["array_class"] is not cls:
        g[].array_context = Python.dict(array_class=cls)
    return g[].array_context


comptime _GENERATION_SETTERS = "generation_array_setters_v1"
# The order `_generation_array` writes the storage slots of a new Array in.
comptime _SET_STORE = 0
comptime _SET_BASE = 1
comptime _SET_PIN = 2
comptime _SET_MV = 3
comptime _SET_ADDR = 4
comptime _SET_READONLY = 5
comptime _SET_SHAPE = 6
comptime _SET_DTYPE = 7
comptime _SET_NDIM = 8
comptime _SET_SIZE = 9
comptime _SET_NBYTES = 10
comptime _SET_ITEMSIZE = 11
comptime _SET_ORDER = 12
comptime _SET_STRIDES = 13


def _generation_setters() raises -> PythonObject:
    # The bound `__set__` of each admitted Array storage descriptor, in the
    # write order above, kept per class epoch (type watcher): a class change
    # re-runs the full descriptor admission. One record read per new Array
    # replaces fourteen by-name dictionary reads and fourteen `__set__`
    # attribute reads. The descriptors reference the Array class, which the
    # generation boundary already holds for the process lifetime.
    var mods = NativeModules()
    var cls = GENERATION_BOUNDARY.get_or_create_ptr()[].array_cls
    var cached = class_record(mods, _GENERATION_SETTERS, cls)
    if cached is not None:
        return cached
    var slots = native_array_slots(mods, generation_array_context())
    var setters = Python.tuple(
        slots["_store"].__set__, slots["_base"].__set__, slots["_pin"].__set__, slots["_mv"].__set__,
        slots["_addr"].__set__, slots["_readonly"].__set__, slots["shape"].__set__, slots["dtype"].__set__,
        slots["ndim"].__set__, slots["size"].__set__, slots["nbytes"].__set__, slots["itemsize"].__set__,
        slots["order"].__set__, slots["strides"].__set__)
    class_admit(mods, _GENERATION_SETTERS, cls, setters)
    return setters


def generation_array_snapshot(value: PythonObject) raises -> PythonObject:
    return native_array_snapshot(value, generation_array_context(), True)


def generation_buffer_view(value: PythonObject) raises -> PythonObject:
    # A fresh native memoryview owns the admitted export and freezes metadata.
    # Releasing a caller's original memoryview cannot invalidate this owner.
    admit_native_buffer_exporter(value)
    return py_call(GENERATION_BOUNDARY.get_or_create_ptr()[].bi.memoryview, value)


def py_ints(values: List[Int]) raises -> PythonObject:
    var out = GENERATION_BOUNDARY.get_or_create_ptr()[].bi.list()
    var append = out.append
    for i in range(len(values)):  # small-loop(argument words handed to a binding entry)
        _ = py_call(append, values[i])
    return out


def generation_array(dims: List[Int], code: String = "f") raises -> PythonObject:
    """A ZERO-FILLED C-order Array of `dims` and `code` ("f", "i" or "b"),
    for a buffer a kernel reads, accumulates into or writes only in part."""
    return _generation_array(dims, code, False)


def generation_array_unfilled(dims: List[Int], code: String = "f") raises -> PythonObject:
    """`generation_array` over UNINITIALIZED storage, for an output that one
    native call overwrites element by element before anything reads it (lane
    fix-mamba3-unfilled-arrays, 2026-11-13: the Mamba-3 forward's y and four
    reports were zero-filled per call where 0.8.55 left them unfilled).
    Never use it for a buffer a kernel reads, accumulates into or writes
    only in part: those keep `generation_array`'s zeros.

    lane fix-output-zero-fill (2026-11-14): the store is an unfilled
    array.array (`native_array_unfilled`), the same store type and slots as
    `generation_array`. It was an uninitialized bytearray with `_mv` cast to
    `code` plus a 16-byte alignment check; the array.array item block is one
    PyMem_Malloc block, 16-byte aligned like the zero-filled store, so that
    second Array layout and its check are deleted."""
    return _generation_array(dims, code, True)


def _generation_array(dims: List[Int], code: String, unfilled: Bool) raises -> PythonObject:
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    if g[].array_cls is None:
        raise Error("RuntimeError: generation requires its import-time Array connection")
    var setters = _generation_setters()
    if code != "f" and code != "i" and code != "b":
        raise Error("generation: unsupported native allocation dtype")
    var itemsize = 1 if code == "b" else 4
    # RUN: the element count and the row-major strides, as words.
    var stride_words = List[Int]()
    var n = generation_array_layout(dims, itemsize, stride_words)
    # PACK: one native store wrapped as an Array; each slot is set through
    # its held setter (no intermediate dictionary or key list), in the
    # former order.
    var store = native_array_unfilled(code, n) if unfilled else native_array_zeros(code, n)
    var result = py_call(g[].bi.object.__new__, g[].array_cls)
    var shape = py_call(g[].bi.tuple, py_ints(dims))
    var strides = py_call(g[].bi.tuple, py_ints(stride_words))
    py_call(setters[_SET_STORE], result, store)
    py_call(setters[_SET_BASE], result, PythonObject(None))
    py_call(setters[_SET_PIN], result, PythonObject(None))
    py_call(setters[_SET_MV], result, py_call(g[].bi.memoryview, store))
    py_call(setters[_SET_ADDR], result, store.buffer_info()[0])
    py_call(setters[_SET_READONLY], result, PythonObject(False))
    py_call(setters[_SET_SHAPE], result, shape)
    py_call(setters[_SET_DTYPE], result, PythonObject("<f4" if code == "f" else ("<i4" if code == "i" else "<i1")))
    py_call(setters[_SET_NDIM], result, PythonObject(len(dims)))
    py_call(setters[_SET_SIZE], result, PythonObject(n))
    py_call(setters[_SET_NBYTES], result, PythonObject(n * itemsize))
    py_call(setters[_SET_ITEMSIZE], result, PythonObject(itemsize))
    py_call(setters[_SET_ORDER], result, PythonObject("C"))
    py_call(setters[_SET_STRIDES], result, strides)
    return result


def generation_array_view(dims: List[Int], address: Int, view: PythonObject, pin: PythonObject) raises -> PythonObject:
    """A writable float32 C-order Array of `dims` over words a native owner
    holds at `address` (lane LMS, wave 6: the CausalLM state buffers,
    bindings/causal_state_storage_pack.mojo). The VIEW form every member view
    publisher writes (bindings/member_family_view_pack.mojo `_family_view`):
    `_store` None, `_base` None, `_mv` the raw float32 memoryview `view` over
    the words (no exporter), `_pin` the registered native owner `pin`, which
    frees the words when its last holder lets go. The other slots are the
    ones `generation_array` writes for the same `dims` (same shape, strides,
    dtype, order and read-only word), through the same held setters.
    One Array per buffer, once per state allocation."""
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    if g[].array_cls is None:
        raise Error("RuntimeError: generation requires its import-time Array connection")
    var setters = _generation_setters()
    var stride_words = List[Int]()
    var n = generation_array_layout(dims, 4, stride_words)
    var result = py_call(g[].bi.object.__new__, g[].array_cls)
    var shape = py_call(g[].bi.tuple, py_ints(dims))
    var strides = py_call(g[].bi.tuple, py_ints(stride_words))
    py_call(setters[_SET_STORE], result, PythonObject(None))
    py_call(setters[_SET_BASE], result, PythonObject(None))
    py_call(setters[_SET_PIN], result, pin)
    py_call(setters[_SET_MV], result, view)
    py_call(setters[_SET_ADDR], result, PythonObject(address))
    py_call(setters[_SET_READONLY], result, PythonObject(False))
    py_call(setters[_SET_SHAPE], result, shape)
    py_call(setters[_SET_DTYPE], result, PythonObject("<f4"))
    py_call(setters[_SET_NDIM], result, PythonObject(len(dims)))
    py_call(setters[_SET_SIZE], result, PythonObject(n))
    py_call(setters[_SET_NBYTES], result, PythonObject(n * 4))
    py_call(setters[_SET_ITEMSIZE], result, PythonObject(4))
    py_call(setters[_SET_ORDER], result, PythonObject("C"))
    py_call(setters[_SET_STRIDES], result, strides)
    return result


def generation_address(value: PythonObject, mut keep: List[PythonObject]) raises -> Int:
    if value is None:
        return 0
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    if py_type(value) is g[].array_cls:
        var captured = generation_array_snapshot(value)
        if String(captured.order) != "C":
            raise Error("generation: internal model and state arrays must be C-contiguous")
        keep.append(captured)
        return Int(py=captured._addr)
    var view = generation_buffer_view(value)
    if not Bool(py=view.c_contiguous):
        raise Error("generation: internal model and state buffers must be C-contiguous")
    # Copy read-only model weights to a native owner. Mutable state is created
    # as Array by this owner; supplied state arrays are validated separately.
    var format = String(view.format)
    if format != "f" and format != "i" and format != "b":
        raise Error("generation: unsupported native model buffer format " + format)
    return _generation_pack_foreign(view, format, keep)


def _generation_pack_foreign(view: PythonObject, format: String, mut keep: List[PythonObject]) raises -> Int:
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    # lane fix-output-zero-fill (2026-11-14): unfilled; the slice assignment writes every byte.
    var packed = native_array_unfilled(format, Int(py=view.nbytes) // Int(py=view.itemsize))
    var destination = py_call(py_call(g[].bi.memoryview, packed).cast, "B")
    py_setitem(destination, py_call(g[].bi.slice, PythonObject(None)), py_call(view.cast, "B"))
    keep.append(view)
    keep.append(packed)
    return Int(py=packed.buffer_info()[0])


def generation_weight_address(value: PythonObject, mut keep: List[PythonObject]) raises -> Int:
    # Row N200 (foreign weights): the address of a model weight that every
    # kernel only reads. A C-contiguous foreign buffer (ndarray, array.array,
    # memoryview) aligned for its item width is read in place through the
    # private memoryview kept in `keep` (formerly copied whole into a new
    # native store on every call) once the read-only rule holds for it
    # (lesson 10): `fitted_freeze_foreign` clears an exact ndarray's
    # writeable flag; a buffer that cannot be frozen keeps the per-call
    # copy. Never use this for an output or a state
    # buffer: a kernel write would then reach the caller's buffer, where the
    # copy used to absorb it. Array weights take the snapshot path as before.
    #
    # Lane x45c (core/weight_epoch.mojo): every weight this door hands to a
    # kernel is read-only from here on, so a resident copy keyed by its
    # address stays valid until the weight epoch moves. The epoch moves when
    # a weight that was writeable until now is frozen (a new or reassigned
    # array, at its first use) and on every per-call copy of storage that
    # cannot be frozen (its address names new bytes each call). The resident
    # copies compare no weight bytes.
    if value is None:
        return 0
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    if py_type(value) is g[].array_cls:
        if not Bool(py=value._readonly):
            py_setattr(value, "_readonly", PythonObject(True))
            weight_epoch_bump()
        return generation_address(value, keep)
    var view = generation_buffer_view(value)
    if not Bool(py=view.c_contiguous):
        raise Error("generation: internal model and state buffers must be C-contiguous")
    var format = String(view.format)
    if format != "f" and format != "i" and format != "b":
        raise Error("generation: unsupported native model buffer format " + format)
    var itemsize = Int(py=view.itemsize)
    var address = native_buffer_address(view)
    var was_writeable = not Bool(py=view.readonly)
    if address != 0 and (itemsize == 1 or address % itemsize == 0) and fitted_freeze_foreign(value):
        if was_writeable:
            weight_epoch_bump()
        keep.append(view)
        return address
    weight_epoch_bump()
    return _generation_pack_foreign(view, format, keep)


def generation_ids(value: PythonObject, vocab: Int, step: Bool = False) raises -> PythonObject:
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    var shape = PythonObject(None)
    var view = PythonObject(None)
    var captured_owner = PythonObject(None)
    var column_major = False
    if py_type(value) is g[].array_cls:
        var captured = generation_array_snapshot(value)
        column_major = String(captured.order) == "F"
        shape = captured.shape
        view = captured._mv
        # Retain the captured base export alongside the typed view while IDs
        # are copied, including ownerless physical views used by Array.
        captured_owner = captured
    else:
        view = generation_buffer_view(value)
        shape = view.shape
    var rank = len(shape)
    if (not step and rank != 2) or (step and rank != 1 and rank != 2):
        raise Error("generation: ids must have shape (B, L), or (B,) for step")
    var b = Int(py=shape[0])
    var l = 1 if rank == 1 else Int(py=shape[1])
    if b < 1 or l < 1 or (step and l != 1):
        raise Error("generation: ids must be nonempty, with one token per row for step")
    var fmt = String(view.format)
    if fmt != "i" and fmt != "q" and fmt != "l" and fmt != "h" and fmt != "b" and fmt != "I" and fmt != "Q" and fmt != "L" and fmt != "H" and fmt != "B":
        raise Error("TypeError: generation ids must be integer (a native-endian integer buffer)")
    var out = generation_array([b, l], "i")
    var dst = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=Int(py=out._addr))
    var signed = fmt == "b" or fmt == "h" or fmt == "i" or fmt == "l" or fmt == "q"
    if Bool(py=view.c_contiguous):
        # A contiguous buffer is read in place: its storage-order bytes are
        # what `tobytes("C")` copied into the staging store (twice, through
        # the bytes object and the slice assignment) before this one native
        # conversion, which now reads the caller's buffer directly.
        generation_ids_into(native_buffer_address(view), Int(py=view.itemsize), signed, b, l, column_major, vocab, dst)
        _ = view
        _ = captured_owner
        return out
    # Pack strided buffer inputs with the CPython buffer implementation; all
    # validation and conversion below is a Mojo loop over native storage.
    # lane fix-output-zero-fill (2026-11-14): unfilled; the slice assignment writes every byte.
    var packed = native_array_unfilled(fmt, Int(py=view.nbytes) // Int(py=view.itemsize))
    var destination = py_call(py_call(g[].bi.memoryview, packed).cast, "B")
    py_setitem(destination, py_call(g[].bi.slice, PythonObject(None)), py_call(view.tobytes, "C"))
    generation_ids_into(Int(py=packed.buffer_info()[0]), Int(py=packed.itemsize), signed, b, l, column_major, vocab, dst)
    _ = packed^
    _ = captured_owner
    return out


def generation_copy(value: PythonObject) raises -> PythonObject:
    var captured = generation_array_snapshot(value)
    var dims = List[Int]()
    for i in range(len(captured.shape)):  # small-loop(array shape dimension words)
        dims.append(Int(py=captured.shape[i]))
    var code = "f" if String(captured.dtype) == "<f4" else "i"
    if String(captured.dtype) != "<f4" and String(captured.dtype) != "<i4":
        raise Error("TypeError: generation state copy requires float32 or int32 storage")
    # lane fix-output-zero-fill (2026-11-14): unfilled; the one memcpy below
    # writes all nbytes (was a zero fill it overwrote: 86.7% of the
    # samba-forward profile, SambaStack.state_dict -> samba_snapshot, the
    # per-round state receipt outside the clock). One allocation, one copy.
    var out = generation_array_unfilled(dims, code)
    generation_bytes_copy(Int(py=out._addr), Int(py=captured._addr), Int(py=captured.nbytes))
    _ = captured
    return out


def generation_mutable(
    value: PythonObject, expected: List[Int], mut keep: List[PythonObject], mut copies: List[PythonObject],
    name: String = "",
) raises -> Int:
    var g = GENERATION_BOUNDARY.get_or_create_ptr()
    var label = String("state buffer")
    if name != "":
        label = "state buffer " + name
    var view = PythonObject(None)
    var shape = PythonObject(None)
    if value is None:
        raise Error("CausalLM: " + label + " is missing; allocate_state() makes a complete state")
    if py_type(value) is g[].array_cls:
        var captured = generation_array_snapshot(value)
        if String(captured.dtype) != "<f4" or String(captured.order) != "C" or Bool(py=captured._readonly):
            raise Error("CausalLM: " + label + " must be writable C-contiguous float32 (it is updated in place)")
        view = captured._mv
        shape = captured.shape
        keep.append(captured)
    else:
        view = generation_buffer_view(value)
        shape = view.shape
        if Bool(py=view.readonly) or not Bool(py=view.c_contiguous) or String(view.format) != "f":
            raise Error("CausalLM: " + label + " must be writable C-contiguous float32 (it is updated in place)")
    # UNPACK the shape words, RUN the typed compare. The expected shape is
    # spelled only for a refusal (it was built as text on every call).
    if len(shape) != len(expected):
        raise Error("CausalLM: " + label + " has shape " + String(shape) + ", want " + generation_shape_text(expected))
    var words = List[Int]()
    for i in range(len(expected)):  # small-loop(state buffer shape dims)
        words.append(Int(py=shape[i]))
    var size = generation_shape_size(words, expected)
    if size < 0:
        raise Error("CausalLM: " + label + " has shape " + String(shape) + ", want " + generation_shape_text(expected))
    if Int(py=view.nbytes) != size * 4:
        raise Error("CausalLM: " + label + " span differs from its shape")
    var address: Int
    if py_type(value) is g[].array_cls:
        address = Int(py=keep[len(keep) - 1]._addr)
    else:
        # The immutable internal view is the already-captured metadata owner.
        address = generation_address(view, keep)
        var pair = g[].bi.list()
        _ = py_call(pair.append, view)
        _ = py_call(pair.append, keep[len(keep) - 1])
        copies.append(pair)
    return address
