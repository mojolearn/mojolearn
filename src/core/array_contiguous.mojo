# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A C-ORDER COPY OF A DESCRIBED ARRAY (thin-core audit of lane adapters-thin, 2026-12-09; adapters-thin-RESULT.md
remainder 4: "Array.from_buffer of column-major / read-only buffers: needs a core copy function"). A language package's
own array type (the Python adapter's `Array` without NumPy) views a writable C-contiguous buffer by pointer; any other
buffer (column-major, strided, negative strides, read-only memory) is copied ONCE here into dense C order, so no
adapter walks strides or lays elements out itself.

THE COPY: the elements of the `mojolearn_strided` descriptor (capi/mojolearn_core.h; its data, dtype, rank 0 .. 8,
extents and BYTE strides of any sign) written to `dst` in C order, each element's bytes AS STORED (no conversion, no
byte swap: the caller's array type keeps the source's element type). A dense C-order source is one block copy.

PARALLEL: the rows (every axis but the last) are independent units split across the host's cores
(core/host_parallel.mojo `host_parallelize`, the grain rule on the element count); each row walks the last axis by
its stride. A copy has no order to keep, so the bits never depend on the split. Cost: once per copy the caller asks.
"""
from std.memory import unsafe_memcpy
from core.host_parallel import host_parallelize
from core.admission_array import admission_item_bytes
from core.checked_size import checked_mul  # lane w461 (safe input): the copy's size cannot wrap

comptime _WordsPtr = MutPointer[Int64, MutUntrackedOrigin]
comptime _BytesPtr = MutPointer[UInt8, MutUntrackedOrigin]


def array_contiguous_bytes(desc: Int) raises -> Int:
    """The bytes a C-order copy of the described array needs (its element count times its element size)."""
    if desc == 0:
        raise Error("ValueError: mojolearn_array_contiguous: the descriptor must not be NULL")
    var words = _WordsPtr(unsafe_from_address=desc)
    var item = admission_item_bytes(Int(words[unsafe_offset=1]))
    if item == 0:
        raise Error("TypeError: mojolearn_array_contiguous: dtype " + String(Int(words[unsafe_offset=1])) + " is no element type")
    var rank = Int(words[unsafe_offset=2])
    if rank < 0 or rank > 8:
        raise Error("ValueError: mojolearn_array_contiguous: rank " + String(rank) + " is not in 0 .. 8")
    var n = 1
    for axis in range(rank):  # small-loop(the array's axes)
        var extent = Int(words[unsafe_offset=6 + axis])
        if extent < 0:
            raise Error("ValueError: mojolearn_array_contiguous: extent " + String(axis) + " is negative")
        # lane w461 (safe input): a wrapped count made `need` small, the dst test passed, and the rows wrote past the
        # dst; the product and its bytes are checked (once per copy, the same loop over the axes)
        n = checked_mul(n, extent, "mojolearn_array_contiguous: the array's extents")
    return checked_mul(n, item, "mojolearn_array_contiguous: the array's bytes")


def array_contiguous(desc: Int, dst: Int, dst_bytes: Int) raises:
    """The described array copied into `dst` in C order (module note); `dst_bytes` must hold
    `array_contiguous_bytes(desc)`. Refused in words: a NULL descriptor, data or dst, a dtype with no element size, a
    rank outside 0 .. 8, a dst too short (nothing written)."""
    var need = array_contiguous_bytes(desc)
    if need == 0:
        return
    var words = _WordsPtr(unsafe_from_address=desc)
    var data = Int(words[unsafe_offset=0])
    if data == 0 or dst == 0 or dst_bytes < need:
        raise Error("ValueError: mojolearn_array_contiguous: the copy needs " + String(need) + " bytes from non-NULL "
            + "data into a dst of at least that many (dst " + String(dst_bytes) + " bytes)")
    var item = admission_item_bytes(Int(words[unsafe_offset=1]))
    var rank = Int(words[unsafe_offset=2])
    # a dense C-order source (an axis of extent 1 may have any stride): one block copy
    var expect = item
    var dense = True
    var axis = rank - 1
    while axis >= 0:  # small-loop(the array's axes)
        var extent = Int(words[unsafe_offset=6 + axis])
        if extent > 1 and Int(words[unsafe_offset=14 + axis]) != expect:
            dense = False
        expect *= extent
        axis -= 1
    if dense:
        unsafe_memcpy(dest=_BytesPtr(unsafe_from_address=dst), src=_BytesPtr(unsafe_from_address=data), count=need)
        return
    var last = Int(words[unsafe_offset=6 + rank - 1])  # rank >= 1 here: a rank-0 array is one element, always dense
    var last_stride = Int(words[unsafe_offset=14 + rank - 1])
    var rows = need // (item * last)
    var row_bytes = last * item

    def one(r: Int) {imm words, imm data, imm dst, imm item, imm rank, imm last, imm last_stride, imm row_bytes}:
        # the row's source offset: r unravelled over axes rank-2 .. 0 (C order), each by its byte stride
        var rest = r
        var at = data
        var ax = rank - 2
        while ax >= 0:  # small-loop(the leading axes of one row)
            var extent = Int(words[unsafe_offset=6 + ax])
            at += (rest % extent) * Int(words[unsafe_offset=14 + ax])
            rest //= extent
            ax -= 1
        var out = dst + r * row_bytes
        for j in range(last):  # native data loop (one row's elements, this task's share)
            unsafe_memcpy(dest=_BytesPtr(unsafe_from_address=out + j * item),
                          src=_BytesPtr(unsafe_from_address=at + j * last_stride), count=item)

    host_parallelize(one, rows, need // item)
