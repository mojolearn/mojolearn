# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""DLPACK AND ARROW OUT (lane interchange, 2026-12-10; capi/mojolearn_core.h "DLPACK AND THE ARROW C DATA INTERFACE").

An array is HANDED OUT as a DLPack managed tensor or as an Arrow C data interface array / schema pair, over its own
bytes: NO COPY of the data. Two sources:

  A RESULT FIELD (capi mojolearn_result_dlpack / _arrow): the field's bytes in the result, read in place. The export
      holds the result (core/result_store.mojo `result_hold`): its bytes stay until both the handle is freed and every
      export of it is released, whichever comes last (`result_drop`). The handle stays readable as before.
  A LENT ARRAY (capi mojolearn_dlpack_lend / _arrow_lend): any `mojolearn_strided` the caller describes (a language's
      own array, e.g. Python's Array, a member output the adapter allocated), with the caller's release callback
      `release(context)`, called EXACTLY ONCE when the last export of it is released. The core never frees the bytes.

THE EXPORT BLOCK (`_Export`, allocated once per export, freed once): the DLPack header words (a
DLManagedTensorVersioned or a DLManagedTensor, then 8 shape and 8 stride words), or the Arrow child structs, buffer
arrays, format texts and TEXT offsets; its holders word (`refs`: one per struct that may still be released: 1 for
DLPack, 2 for an Arrow pair, 4 when the pair has a fixed-size-list child), and what to drop last (the result's address
or the lend's release + context). Every deleter / release drops one holder with an atomic decrement; the one that
leaves 0 drops the source and frees the block. A consumer may release the structs from any thread.

DLPACK OUT: kDLCPU (device 0), and (lane w683, ABI 17) kDLCUDA / kDLROCM with its device id for a RESULT's DEVICE FIELD
(core/result_array.mojo RESULT_LAYOUT_DEVICE: a Program's run on device arrays given no output arrays), over the
device words the RESULT owns, not READ_ONLY, freed with the RESULT's last holder; an Arrow export of one is refused;
dtype by the inverse of core/dlpack_in.mojo `dlpack_dtype`; explicit element strides
(never NULL); a VERSIONED tensor (DLPack 1.0) carries READ_ONLY for a result field (the result's bytes are read by its
handle too) and for a lend that says so; a 0.x tensor of either is known by its export block (lane w701a,
`dlpack_export_read_only`), so this library never writes it. Refused in words: TEXT, date-time, BOOL32, NONE /
ESTIMATOR words, a byte stride that is not a whole number of elements.

ARROW OUT: rank 0 or 1: a primitive array ("c" "s" "i" "l" "C" "S" "I" "L" "e" "f" "g"); rank 2: a fixed-size list
"+w:<cols>" of `rows` items whose one child (named "item", nullable: Arrow's list child) is the rows x cols primitive
array (C order: the list layout); a TEXT
result field: utf8 "u" (int32 offsets; "U", int64 offsets, past 2^31 - 1 bytes) over the field's own bytes (its NUL
separators lie between the offsets, as Arrow allows), the offsets built once (a serial scan by nature: each offset is
the previous one's end). No validity bitmap (null_count 0). Refused in words: rank above 2 (DLPack carries it), a lend
that is not dense C order, BOOL / BOOL32 (Arrow booleans are bits), complex, bfloat16, date-time, NONE / ESTIMATOR.

CARE: once per export (a few words written, one allocation); nothing per element except the TEXT offsets scan, paid
only by a caller who hands a TEXT field out as Arrow.
"""
from std.memory.alloc import unsafe_alloc
from std.atomic import Atomic
from core.result_store import (
    FunctionResultPtr, result_at, result_field, result_hold, result_drop, RESULT_DTYPE_TEXT, result_item_bytes,
    RESULT_LAYOUT_DEVICE,
)
from core.admission_array import admission_item_bytes

comptime _I64P = MutPointer[Int64, MutUntrackedOrigin]
comptime _I32P = MutPointer[Int32, MutUntrackedOrigin]
comptime _U32P = MutPointer[UInt32, MutUntrackedOrigin]
comptime _U16P = MutPointer[UInt16, MutUntrackedOrigin]
comptime _U8P = MutPointer[UInt8, MutUntrackedOrigin]
comptime _U64P = MutPointer[UInt64, MutUntrackedOrigin]

#: capi MOJOLEARN_DLPACK_VERSIONED (core/dlpack_in.mojo DLPACK_VERSIONED: the same word)
comptime OUT_DLPACK_VERSIONED = 1
#: capi MOJOLEARN_DLPACK_READ_ONLY: a lend whose bytes the consumer must not write (or-ed into a lend's flags)
comptime OUT_DLPACK_READ_ONLY = 2

#: a deleter / release callback: void (*)(void *)
comptime ExportCallback = def(Int) thin abi("C") -> NoneType

#: the DLPack header words of an export: a versioned tensor's 80 bytes (10 words), then 8 shape and 8 stride words
comptime _DL_HEADER_WORDS = 10
comptime _DL_SHAPE_AT = 10
comptime _DL_STRIDES_AT = 18
comptime _DL_WORDS = 26
#: Arrow struct words: ArrowSchema 9 (format, name, metadata, flags, n_children, children, dictionary, release,
#: private_data), ArrowArray 10 (length, null_count, offset, n_buffers, n_children, buffers, children, dictionary,
#: release, private_data)
comptime _SCHEMA_WORDS = 9
comptime _ARRAY_WORDS = 10
#: a fixed-size list's child field: named "item" and nullable, Arrow's own list child (what `pyarrow.list_(t, n)`
#: builds), so the imported type equals the list type a consumer writes. A child schema with a NULL name is refused by
#: Arrow C++'s import ("Expected non-null name in imported array child"); a nullable child with null_count 0 and no
#: validity buffer is valid Arrow.
comptime _LIST_CHILD_NAME = "item"
comptime _ARROW_FLAG_NULLABLE = Int64(2)


struct _Export(Movable):
    """One export (module note: THE EXPORT BLOCK)."""
    var words: List[Int64]
    var refs: List[Int64]
    var result: Int
    var release: Int
    var context: Int
    var text: List[UInt8]
    var offsets: List[Int64]
    # lane w701a: the DLPack export's bytes must not be written (OUT_DLPACK_READ_ONLY, or a result field's): kept here
    # because a DLPack 0.x tensor has no flag for it (`dlpack_export_read_only`)
    var read_only: Bool

    def __init__(out self, result: Int, release: Int, context: Int, refs: Int):
        self.read_only = False
        self.words = List[Int64]()
        self.refs = List[Int64](length=1, fill=Int64(refs))
        self.result = result
        self.release = release
        self.context = context
        self.text = List[UInt8]()
        self.offsets = List[Int64]()


comptime _ExportPtr = MutPointer[_Export, MutUntrackedOrigin]


def _callback_of(code: Int) -> ExportCallback:
    var word = code
    var callback = Pointer(to=word).unsafe_bitcast[ExportCallback]()[]
    _ = word
    return callback


def _callback_word(callback: ExportCallback) -> Int:
    var held = callback
    var code = Pointer(to=held).unsafe_bitcast[Int]()[]
    _ = held
    return code


def _export_new(result: Int, release: Int, context: Int, refs: Int) -> Int:
    var block = unsafe_alloc[_Export](1)
    block.unsafe_write(_Export(result, release, context, refs))
    return Int(block)


def _export_drop(block: Int):
    """One holder of the export at `block` gone; the last one drops its source (the result's hold, or the lend's
    release, called once) and frees the block, once. Never raises."""
    if block == 0:
        return
    var p = _ExportPtr(unsafe_from_address=block)
    var before = Atomic.fetch_add(rebind[_I64P](p[].refs.unsafe_ptr()), Int64(-1))
    if before != Int64(1):
        return
    if p[].result != 0:
        result_drop(p[].result)
    if p[].release != 0:
        _callback_of(p[].release)(p[].context)
    p.unsafe_deinit_pointee()
    p.unsafe_free()


# ---- the callbacks a consumer calls (C ABI; each drops one holder)


def _dl_delete_versioned(managed: Int) abi("C") -> NoneType:
    """A DLManagedTensorVersioned's deleter: manager_ctx @8 is the export block."""
    if managed != 0:
        _export_drop(Int(_I64P(unsafe_from_address=managed + 8)[]))
    return None


def _dl_delete(managed: Int) abi("C") -> NoneType:
    """A DLManagedTensor's deleter: manager_ctx @48 is the export block."""
    if managed != 0:
        _export_drop(Int(_I64P(unsafe_from_address=managed + 48)[]))
    return None


def dlpack_export_read_only(managed: Int) -> Bool:
    """Lane w701a: whether the DLManagedTensor (DLPack 0.x) at `managed` is one THIS library exported with read-only
    bytes: a language's lend of a value it never changes in place (R, Lean, a Rust shared borrow, a C++ const array:
    OUT_DLPACK_READ_ONLY) or a result field. The format has no read-only flag, so the export is known by its deleter and
    its block says it (core/dlpack_in.mojo `dlpack_describe` asks: a call that writes such a tensor is refused, once for
    every language). Any other producer's tensor: False. Once per 0.x tensor given."""
    var deleter: ExportCallback = _dl_delete
    if Int(_I64P(unsafe_from_address=managed + 56)[]) != _callback_word(deleter):
        return False
    var block = Int(_I64P(unsafe_from_address=managed + 48)[])
    return block != 0 and _ExportPtr(unsafe_from_address=block)[].read_only


def _release_children(children: Int, n: Int, release_word: Int):
    """Release each child struct still unreleased (Arrow: a parent's release releases its children; a child the
    consumer moved out has a NULL release and is left alone)."""
    for i in range(n):  # small-loop(a struct's children: at most one here)
        var child = Int(_I64P(unsafe_from_address=children)[unsafe_offset=i])
        if child != 0:
            var code = Int(_I64P(unsafe_from_address=child)[unsafe_offset=release_word])
            if code != 0:
                _callback_of(code)(child)


def _arrow_array_release(array: Int) abi("C") -> NoneType:
    """An ArrowArray's release (the top array's and its child's): children first, then this struct marked released
    (release NULL) and its holder dropped."""
    if array == 0:
        return None
    var w = _I64P(unsafe_from_address=array)
    if w[unsafe_offset=8] == 0:
        return None
    _release_children(Int(w[unsafe_offset=6]), Int(w[unsafe_offset=4]), 8)
    var block = Int(w[unsafe_offset=9])
    w[unsafe_offset=8] = 0
    _export_drop(block)
    return None


def _arrow_schema_release(schema: Int) abi("C") -> NoneType:
    """An ArrowSchema's release (the top schema's and its child's), as `_arrow_array_release`."""
    if schema == 0:
        return None
    var w = _I64P(unsafe_from_address=schema)
    if w[unsafe_offset=7] == 0:
        return None
    _release_children(Int(w[unsafe_offset=5]), Int(w[unsafe_offset=4]), 7)
    var block = Int(w[unsafe_offset=8])
    w[unsafe_offset=7] = 0
    _export_drop(block)
    return None


# ---- what an array is


struct ExportSource(Copyable, Movable):
    """The array an export hands out: `data` its element (0, 0, ...), `dtype` a MOJOLEARN_DTYPE_*, `rank` 0 .. 8 with
    `extents` and BYTE `strides` (rank of each), `bytes` its byte count (a TEXT field's whole bytes), `values` a TEXT
    field's value count. Read once per export."""
    var data: Int
    var dtype: Int
    var rank: Int
    var extents: List[Int]
    var strides: List[Int]
    var bytes: Int
    var values: Int
    # lane w683 (ABI 17): the DLPack device of `data`: kDLCPU 1 / device 0 for every host source, kDLCUDA 2 or kDLROCM
    # 10 and the device id for a RESULT's device field (core/result_array.mojo RESULT_LAYOUT_DEVICE)
    var device_type: Int
    var device_id: Int

    def __init__(out self):
        self.data = 0
        self.dtype = -1
        self.rank = 0
        self.extents = List[Int]()
        self.strides = List[Int]()
        self.bytes = 0
        self.values = 0
        self.device_type = 1
        self.device_id = 0


def _c_strides(mut source: ExportSource, item: Int):
    source.strides = List[Int](length=source.rank, fill=0)
    var step = item
    var a = source.rank - 1
    while a >= 0:  # small-loop(the axes, last first)
        source.strides[a] = step
        step *= max(source.extents[a], 1)
        a -= 1


def export_source_of_field(result: FunctionResultPtr, name: String) raises -> ExportSource:
    """A RESULT field as an ExportSource (its own bytes, C order). Refused in words: no such field."""
    ref field = result[].arrays[result_field(result, name)]
    var source = ExportSource()
    if field.on_device():
        # lane w683: a DEVICE FIELD (core/result_array.mojo RESULT_LAYOUT_DEVICE): its elements at the header's device
        # address, its element dtype without the device word, C order (the core allocated it dense); a few word reads
        source.data = field.device_word(0)
        source.device_type = field.device_word(1)
        source.device_id = field.device_word(2)
        source.dtype = field.dtype & ~RESULT_LAYOUT_DEVICE
        source.rank = field.rank
        for a in range(field.rank):  # small-loop(the field's axes: at most 8)
            source.extents.append(field.extent(a))
        source.values = field.count()
        source.bytes = source.values * result_item_bytes(source.dtype)
        _c_strides(source, result_item_bytes(source.dtype))
        return source^
    source.data = Int(field.data.unsafe_ptr())
    source.dtype = field.dtype
    source.rank = field.rank
    for a in range(field.rank):  # small-loop(the field's axes: at most 8; a zero-width field's second extent is 0)
        source.extents.append(field.extent(a))
    source.bytes = field.byte_count()
    source.values = field.rows if field.dtype == RESULT_DTYPE_TEXT else field.count()
    if field.dtype != RESULT_DTYPE_TEXT:
        _c_strides(source, result_item_bytes(field.dtype))
    return source^


def export_source_of_descriptor(desc: Int) raises -> ExportSource:
    """A `mojolearn_strided` descriptor (a lend) as an ExportSource: its data, dtype, rank, extents and byte strides
    as written (any order); refused in words: NULL, a rank outside 0 .. 8, a dtype with no element size, the
    byte-swap / epoch / NA flags (a lend is native elements)."""
    if desc == 0:
        raise Error("ValueError: the array descriptor is NULL")
    var w = _I64P(unsafe_from_address=desc)
    var source = ExportSource()
    source.data = Int(w[unsafe_offset=0])
    source.dtype = Int(w[unsafe_offset=1])
    source.rank = Int(w[unsafe_offset=2])
    if source.rank < 0 or source.rank > 8:
        raise Error("ValueError: an array of rank " + String(source.rank) + " (0 .. 8 are lent)")
    if Int(w[unsafe_offset=4]) != 0:
        raise Error("ValueError: a lent array is native elements: its descriptor's flags must be 0, got "
            + String(Int(w[unsafe_offset=4])))
    var item = admission_item_bytes(source.dtype)
    if item == 0:
        raise Error("TypeError: a lent array of dtype word " + String(source.dtype) + ": not an element type")
    var count = 1
    for a in range(source.rank):  # small-loop(the axes: at most 8)
        var extent = Int(w[unsafe_offset=6 + a])
        if extent < 0:
            raise Error("ValueError: a lent array with the negative extent " + String(extent))
        source.extents.append(extent)
        source.strides.append(Int(w[unsafe_offset=14 + a]))
        count *= extent
    if source.data == 0 and count > 0:
        raise Error("ValueError: a lent array of " + String(count) + " elements with a NULL data pointer")
    source.bytes = count * item
    source.values = count
    return source^


# ---- DLPack


def _dl_type(dtype: Int, mut code: Int, mut bits: Int) -> Bool:
    """The DLPack (code, bits) of a MOJOLEARN_DTYPE_* (the inverse of core/dlpack_in.mojo `dlpack_dtype`)."""
    if dtype == 0 or dtype == 1 or dtype == 6:
        code = 2
        bits = 32 if dtype == 0 else (64 if dtype == 1 else 16)
    elif dtype == 7:
        code = 4
        bits = 16
    elif dtype == 10 or dtype == 17 or dtype == 2 or dtype == 3:
        code = 0
        bits = 8 if dtype == 10 else (16 if dtype == 17 else (32 if dtype == 2 else 64))
    elif dtype == 4 or dtype == 18 or dtype == 9 or dtype == 19:
        code = 1
        bits = 8 if dtype == 4 else (16 if dtype == 18 else (32 if dtype == 9 else 64))
    elif dtype == 11 or dtype == 12:
        code = 5
        bits = 64 if dtype == 11 else 128
    elif dtype == 16:
        code = 6
        bits = 8
    else:
        return False
    return True


def export_dlpack(source: ExportSource, flags: Int, result: Int, release: Int, context: Int,
                  read_only: Bool) raises -> Int:
    """`source` as a DLPack managed tensor (module note: DLPACK OUT): the address of a DLManagedTensorVersioned (flags
    OUT_DLPACK_VERSIONED) or a DLManagedTensor, whose deleter drops the export (and, last, `result`'s hold or the
    lend's `release(context)`). Refused in words before anything is made; on a refusal the caller still owns what it
    passed (the hold is not taken: the caller takes it after this answers)."""
    var code = 0
    var bits = 0
    if not _dl_type(source.dtype, code, bits):
        raise Error("TypeError: an array of dtype word " + String(source.dtype) + " has no DLPack element type (text, "
            + "date-time and 4-byte logical arrays are read with mojolearn_result_get)")
    var item = bits // 8
    for a in range(source.rank):  # small-loop(the axes: at most 8)
        if source.strides[a] % item != 0:
            raise Error("ValueError: a byte stride of " + String(source.strides[a]) + " is not a whole number of "
                + String(item) + "-byte elements: DLPack strides count elements")
    var versioned = (flags & OUT_DLPACK_VERSIONED) != 0
    var block = _export_new(result, release, context, 1)
    var p = _ExportPtr(unsafe_from_address=block)
    p[].words = List[Int64](length=_DL_WORDS, fill=Int64(0))
    p[].read_only = read_only
    var base = Int(p[].words.unsafe_ptr())
    var shape_at = base + 8 * _DL_SHAPE_AT
    var strides_at = base + 8 * _DL_STRIDES_AT
    for a in range(source.rank):  # small-loop(the axes: at most 8)
        _I64P(unsafe_from_address=shape_at)[unsafe_offset=a] = Int64(source.extents[a])
        _I64P(unsafe_from_address=strides_at)[unsafe_offset=a] = Int64(source.strides[a] // item)
    # a non-NULL data pointer even for no element (some consumers refuse NULL): the block's own words, never read
    var data = source.data if source.data != 0 else base
    var tensor = base + (32 if versioned else 0)
    if versioned:
        _U32P(unsafe_from_address=base)[] = UInt32(1)  # version 1.0
        _U32P(unsafe_from_address=base + 4)[] = UInt32(0)
        _I64P(unsafe_from_address=base + 8)[] = Int64(block)  # manager_ctx
        var deleter: ExportCallback = _dl_delete_versioned
        _I64P(unsafe_from_address=base + 16)[] = Int64(_callback_word(deleter))
        _U64P(unsafe_from_address=base + 24)[] = UInt64(1) if read_only else UInt64(0)  # DLPACK_FLAG_BITMASK_READ_ONLY
    else:
        _I64P(unsafe_from_address=base + 48)[] = Int64(block)  # manager_ctx
        var deleter: ExportCallback = _dl_delete
        _I64P(unsafe_from_address=base + 56)[] = Int64(_callback_word(deleter))
    _I64P(unsafe_from_address=tensor)[] = Int64(data)
    # kDLCPU 1 / device 0 for a host source; lane w683: kDLCUDA 2 / kDLROCM 10 and its id for a RESULT's device field
    _I32P(unsafe_from_address=tensor + 8)[] = Int32(source.device_type)
    _I32P(unsafe_from_address=tensor + 12)[] = Int32(source.device_id)
    _I32P(unsafe_from_address=tensor + 16)[] = Int32(source.rank)
    _U8P(unsafe_from_address=tensor + 20)[] = UInt8(code)
    _U8P(unsafe_from_address=tensor + 21)[] = UInt8(bits)
    _U16P(unsafe_from_address=tensor + 22)[] = UInt16(1)
    _I64P(unsafe_from_address=tensor + 24)[] = Int64(shape_at)
    _I64P(unsafe_from_address=tensor + 32)[] = Int64(strides_at)
    _U64P(unsafe_from_address=tensor + 40)[] = UInt64(0)
    return base


# ---- Arrow


def _arrow_format(dtype: Int) -> String:
    """The Arrow primitive format of a MOJOLEARN_DTYPE_*, empty for one Arrow has no zero-copy form of."""
    if dtype == 0:
        return "f"
    if dtype == 1:
        return "g"
    if dtype == 6:
        return "e"
    if dtype == 10:
        return "c"
    if dtype == 17:
        return "s"
    if dtype == 2:
        return "i"
    if dtype == 3:
        return "l"
    if dtype == 4:
        return "C"
    if dtype == 18:
        return "S"
    if dtype == 9:
        return "I"
    if dtype == 19:
        return "L"
    return ""


def _put_text(mut text: List[UInt8], value: String) -> Int:
    """Append `value` and a NUL to `text` (sized before: the list never grows past its capacity once addresses are
    taken), answering its offset."""
    var at = len(text)
    for b in value.as_bytes():  # small-loop(a format string's few bytes)
        text.append(b)
    text.append(UInt8(0))
    return at


def export_arrow(source: ExportSource, array_out: Int, schema_out: Int, result: Int, release: Int,
                 context: Int) raises:
    """`source` into the caller's ArrowArray at `array_out` and ArrowSchema at `schema_out` (module note: ARROW OUT),
    each with its own release; the last release drops the export (and, last, `result`'s hold or the lend's
    `release(context)`). Refused in words before anything is written."""
    if array_out == 0 or schema_out == 0:
        raise Error("ValueError: the ArrowArray and ArrowSchema to fill must not be NULL")
    var text_field = source.dtype == RESULT_DTYPE_TEXT and result != 0
    var format = String("u") if text_field else _arrow_format(source.dtype)
    if format.byte_length() == 0:
        raise Error("TypeError: an array of dtype word " + String(source.dtype) + " has no Arrow form without a copy "
            + "(Arrow booleans are bits; Arrow has no complex or bfloat16 type): hand it out as DLPack")
    if source.rank > 2:
        raise Error("ValueError: an array of rank " + String(source.rank) + ": Arrow carries columns and fixed-size "
            + "lists (rank 0 .. 2): hand it out as DLPack")
    if text_field and source.rank != 1:
        raise Error("ValueError: a TEXT field of rank " + String(source.rank) + ": Arrow strings are one column")
    var item = 1 if text_field else admission_item_bytes(source.dtype)
    if not text_field:
        var step = item
        var a = source.rank - 1
        while a >= 0:  # small-loop(the axes, last first)
            if source.extents[a] > 1 and source.strides[a] != step:
                raise Error("ValueError: Arrow buffers are dense C order: this array is strided (copy it with "
                    + "mojolearn_array_contiguous first, or hand it out as DLPack)")
            step *= max(source.extents[a], 1)
            a -= 1
    var rows = 1 if source.rank == 0 else source.extents[0]
    var cols = source.extents[1] if source.rank == 2 else 1
    var listed = source.rank == 2 and not text_field
    var refs = 4 if listed else 2
    var block = _export_new(result, release, context, refs)
    var p = _ExportPtr(unsafe_from_address=block)
    var large = False
    if text_field:
        # the values' offsets over the field's own bytes: value r is [offsets[r], offsets[r + 1]) with its NUL after
        large = source.bytes > 2147483647
        p[].offsets = List[Int64](length=source.values + 1, fill=Int64(0))
        var bytes = _U8P(unsafe_from_address=source.data)
        var start = 0
        var at = 0
        for r in range(source.values):  # driver-loop: the TEXT values in order (each offset is the last one's end)
            var end = start
            while end < source.bytes and Int(bytes[unsafe_offset=end]) != 0:  # small-loop(one value's bytes)
                end += 1
            p[].offsets[at] = Int64(start)
            p[].offsets[at + 1] = Int64(end)
            at += 1
            start = end + 1
        if not large:
            # int32 offsets, packed in place into the same words (two a word): value r's start at int32 r
            var packed = List[Int64](length=(source.values + 2) // 2 + 1, fill=Int64(0))
            var q = _I32P(unsafe_from_address=Int(packed.unsafe_ptr()))
            for r in range(source.values + 1):  # driver-loop: the offsets, narrowed once
                q[unsafe_offset=r] = Int32(Int(p[].offsets[r]))
            p[].offsets = packed^
        if large:
            format = "U"
    # the words of every struct the export owns: [child schema 9][child array 10][buffers 3][child buffers 2]
    # [children pointer 1][child children pointer 1]
    p[].words = List[Int64](length=_SCHEMA_WORDS + _ARRAY_WORDS + 3 + 2 + 2, fill=Int64(0))
    var base = Int(p[].words.unsafe_ptr())
    var child_schema = base
    var child_array = base + 8 * _SCHEMA_WORDS
    var buffers = child_array + 8 * _ARRAY_WORDS
    var child_buffers = buffers + 8 * 3
    var schema_children = child_buffers + 8 * 2
    var array_children = schema_children + 8
    # the format texts, sized once before any address is taken
    var top_format = ("+w:" + String(cols)) if listed else format
    p[].text = List[UInt8](capacity=top_format.byte_length() + format.byte_length() + _LIST_CHILD_NAME.byte_length()
                           + 4)
    var top_at = _put_text(p[].text, top_format)
    var child_at = _put_text(p[].text, format)
    var name_at = _put_text(p[].text, _LIST_CHILD_NAME)
    var text = Int(p[].text.unsafe_ptr())
    var array_release: ExportCallback = _arrow_array_release
    var schema_release: ExportCallback = _arrow_schema_release
    var array_word = Int64(_callback_word(array_release))
    var schema_word = Int64(_callback_word(schema_release))
    var data = source.data if source.data != 0 else base
    var s = _I64P(unsafe_from_address=schema_out)
    var a = _I64P(unsafe_from_address=array_out)
    for w in range(_SCHEMA_WORDS):  # small-loop(the struct's words)
        s[unsafe_offset=w] = 0
    for w in range(_ARRAY_WORDS):  # small-loop(the struct's words)
        a[unsafe_offset=w] = 0
    s[unsafe_offset=0] = Int64(text + top_at)
    s[unsafe_offset=7] = schema_word
    s[unsafe_offset=8] = Int64(block)
    a[unsafe_offset=0] = Int64(rows)
    a[unsafe_offset=8] = array_word
    a[unsafe_offset=9] = Int64(block)
    var b = _I64P(unsafe_from_address=buffers)
    if listed:
        # the fixed-size list: one (absent) validity buffer and one child, the rows x cols primitive array
        var cs = _I64P(unsafe_from_address=child_schema)
        var ca = _I64P(unsafe_from_address=child_array)
        cs[unsafe_offset=0] = Int64(text + child_at)
        cs[unsafe_offset=1] = Int64(text + name_at)  # a child's name is required by Arrow C++'s import ("Expected non-null name")
        cs[unsafe_offset=3] = _ARROW_FLAG_NULLABLE
        cs[unsafe_offset=7] = schema_word
        cs[unsafe_offset=8] = Int64(block)
        ca[unsafe_offset=0] = Int64(rows * cols)
        ca[unsafe_offset=3] = 2
        ca[unsafe_offset=5] = Int64(child_buffers)
        ca[unsafe_offset=8] = array_word
        ca[unsafe_offset=9] = Int64(block)
        var cb = _I64P(unsafe_from_address=child_buffers)
        cb[unsafe_offset=0] = 0
        cb[unsafe_offset=1] = Int64(data)
        _I64P(unsafe_from_address=schema_children)[] = Int64(child_schema)
        _I64P(unsafe_from_address=array_children)[] = Int64(child_array)
        s[unsafe_offset=4] = 1
        s[unsafe_offset=5] = Int64(schema_children)
        a[unsafe_offset=3] = 1
        a[unsafe_offset=4] = 1
        a[unsafe_offset=5] = Int64(buffers)
        a[unsafe_offset=6] = Int64(array_children)
        b[unsafe_offset=0] = 0
    elif text_field:
        a[unsafe_offset=3] = 3
        a[unsafe_offset=5] = Int64(buffers)
        b[unsafe_offset=0] = 0
        b[unsafe_offset=1] = Int64(Int(p[].offsets.unsafe_ptr()))
        b[unsafe_offset=2] = Int64(data)
    else:
        a[unsafe_offset=3] = 2
        a[unsafe_offset=5] = Int64(buffers)
        b[unsafe_offset=0] = 0
        b[unsafe_offset=1] = Int64(data)
    s[unsafe_offset=3] = 0  # flags: not nullable (no validity bitmap)


# ---- the C entries' bodies (capi/mojolearn_core_capi.mojo calls these, one each)


def result_export_dlpack(handle: Int, name: String, flags: Int) raises -> Int:
    """RESULT field `name` of `handle` as a DLPack managed tensor over the field's own bytes (READ_ONLY when
    versioned: the handle still reads them); the export holds the result until its deleter runs. Audit interchange:
    the hold is taken FIRST (under the store's lock) and the field read from the held result, so a free on another
    thread between the two can never leave the export reading freed bytes."""
    var address = result_hold(handle)
    try:
        var source = export_source_of_field(FunctionResultPtr(unsafe_from_address=address), name)
        # lane w683: a device field is not READ_ONLY (no handle reads its device words: a host read is refused, so
        # the consumer may write its tensor in place, as PyTorch's own outputs); a host field stays READ_ONLY
        return export_dlpack(source, flags, address, 0, 0, source.device_type == 1)
    except error:
        result_drop(address)  # the refused export never held it
        raise error


def result_export_arrow(handle: Int, name: String, array_out: Int, schema_out: Int) raises:
    """RESULT field `name` of `handle` into the caller's ArrowArray / ArrowSchema over the field's own bytes; the
    export holds the result until both are released. Audit interchange: hold first, as `result_export_dlpack`."""
    var address = result_hold(handle)
    try:
        var source = export_source_of_field(FunctionResultPtr(unsafe_from_address=address), name)
        if source.device_type != 1:
            # lane w683: the Arrow C data interface is host memory; a device field goes out as DLPack only
            raise Error("TypeError: result field '" + name + "' lives on the device: Arrow arrays are host memory; hand "
                + "it out with mojolearn_result_dlpack")
        export_arrow(source, array_out, schema_out, address, 0, 0)
    except error:
        result_drop(address)
        raise error


def lend_dlpack(desc: Int, flags: Int, release: Int, context: Int) raises -> Int:
    """The caller's array described at `desc` as a DLPack managed tensor over its own bytes; `release(context)` is
    called once when the tensor's deleter runs (never on a refusal: the caller still owns its array then)."""
    return export_dlpack(export_source_of_descriptor(desc), flags, 0, release, context,
                         (flags & OUT_DLPACK_READ_ONLY) != 0)


def lend_arrow(desc: Int, release: Int, context: Int, array_out: Int, schema_out: Int) raises:
    """The caller's array described at `desc` into an ArrowArray / ArrowSchema over its own bytes; `release(context)`
    is called once when both are released (never on a refusal)."""
    export_arrow(export_source_of_descriptor(desc), array_out, schema_out, 0, release, context)


def release_arrow_structs(array: Int, schema: Int):
    """Any producer's ArrowArray (release @ word 8) and ArrowSchema (release @ word 7): each release callback called
    when it is set (capi mojolearn_arrow_release, for a language that cannot call a C function pointer). A released
    struct has a NULL release (the Arrow rule): calling this twice does nothing the second time. Never raises."""
    if array != 0:
        var code = Int(_I64P(unsafe_from_address=array)[unsafe_offset=8])
        if code != 0:
            _callback_of(code)(array)
    if schema != 0:
        var code = Int(_I64P(unsafe_from_address=schema)[unsafe_offset=7])
        if code != 0:
            _callback_of(code)(schema)
