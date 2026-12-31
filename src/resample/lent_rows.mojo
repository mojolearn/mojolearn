# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE ROWS OF A RESAMPLING CALL WHOSE SAMPLES LIE ON THE DEVICE (lane w1280): what resample/fn_entry.mojo does to a sample before the
table's replicates and to a null distribution after them, for stats.bootstrap and stats.permutation_test. Operation RS_OP_LENT_ROWS of the
resample table (resample/resample_native.mojo) on a GPU column; the CPU library is lent no device array and has none.

THE REQUEST: addresses (source, destination), ints (a kind of resample/lent_words.mojo LR_*, elements, then the kind's own two words, and for LR_LAY the slices' rank, their
extents and the words from one place of each axis to the next). Both addresses are device memory but LR_UP's source. The entry owns every
word named (core/device_lent.mojo `LentAnswers`: rooms and answers). Each operation waits. CARE: once per array, or per slice, per call."""
from std.memory import bitcast
from max.gpu import block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.device_lent import device_view
from resample.lent_words import LR_COPY, LR_FILL, LR_PAIR, LR_REPEAT, LR_TURN, LR_UP
from resample.resample_statistics import PERM_HOLDS_INFINITY, PERM_HOLDS_NAN
from resample.resample_store import resample_store_ctx

comptime _TPB = 256
comptime _FP = MutPointer[Float32, MutAnyOrigin]
comptime _LP = MutPointer[Int64, MutAnyOrigin]
#: the values one thread of the finiteness scan reads
comptime _CHUNK = 4096
#: past it a value of a bootstrap's sample is refused (resample/estimator.mojo): the word of 3.4e38, which orders the sizes as it does
comptime _LARGEST = bitcast[DType.uint32](Float32(3.4e38))


def lent_rows_kernel(dst: _FP, src: _FP, desc: _LP, n: Int64, kind: Int64, one: Int64, two: Int64):
    """Value i of LR_PAIR, LR_REPEAT, LR_TURN and LR_LAY (module note), one a thread."""
    var i = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if i >= Int(n):
        return
    if Int(kind) == LR_PAIR:
        dst.unsafe_store(2 * i + Int(one), src.unsafe_load(i))
    elif Int(kind) == LR_REPEAT:
        dst.unsafe_store(i, src.unsafe_load(i // Int(one)))
    elif Int(kind) == LR_TURN:
        dst.unsafe_store(i, src.unsafe_load((i % Int(one)) * Int(two) + i // Int(one)))
    else:
        var rank = Int(desc[unsafe_offset=0])
        var at = (i % Int(one)) * Int(two)
        var left = i // Int(one)
        for back in range(rank):  # small-loop(the slices' axes, from the last)
            var k = rank - back
            var extent = Int(desc[unsafe_offset=k])
            at += (left % extent) * Int(desc[unsafe_offset=rank + k])
            left //= extent
        dst.unsafe_store(i, src.unsafe_load(at))


def lent_rows_scan_kernel(src: _FP, n: Int64, held: _LP):
    """Chunk c's two words: what its values hold that is not finite (PERM_HOLDS_*), and its first value that is a NaN or beyond _LARGEST
    (n: none)."""
    var c = Int(block_idx.x) * _TPB + Int(thread_idx.x)
    if c * _CHUNK >= Int(n):
        return
    var what = 0
    var first = Int(n)
    for i in range(c * _CHUNK, min((c + 1) * _CHUNK, Int(n))):  # one chunk's values
        # (integer tests of the word: no shader compiler may take a NaN for a number)
        var size = bitcast[DType.uint32](src.unsafe_load(i)) & UInt32(0x7FFFFFFF)
        if size >= UInt32(0x7F800000):
            what |= PERM_HOLDS_NAN if size > UInt32(0x7F800000) else PERM_HOLDS_INFINITY
        if first == Int(n) and size > _LARGEST:
            first = i
    held.unsafe_store(2 * c, Int64(what))
    held.unsafe_store(2 * c + 1, Int64(first))


def lent_rows_held_kernel(held: _LP, chunks: Int64, said: _LP):
    """The chunks' words as the sample's two: one thread, a few thousand chunks at the most."""
    var what = Int64(0)
    var first = held.unsafe_load(1)
    for c in range(Int(chunks)):  # the chunks
        what |= held.unsafe_load(2 * c)
        first = min(first, held.unsafe_load(2 * c + 1))
    said.unsafe_store(0, what)
    said.unsafe_store(1, first)


struct RowsHeld(ImplicitlyCopyable, Movable):
    """What a sample on the device holds that is not finite: PERM_HOLDS_* words, and the place of the first value a bootstrap refuses, or
    the sample's length."""
    var what: Int
    var first: Int

    def __init__(out self, what: Int, first: Int):
        self.what = what
        self.first = first


def rows_held(address: Int, n: Int) raises -> RowsHeld:
    """`RowsHeld` of the `n` float32 values at device `address`. Two launches and one wait, once a sample a call: the pass
    resample_statistics.mojo `perm_not_finite` makes over host memory."""
    if n <= 0:
        return RowsHeld(0, n)
    var ctx = resample_store_ctx()
    var chunks = (n + _CHUNK - 1) // _CHUNK
    var held = ctx.enqueue_create_buffer[DType.int64](2 * chunks)
    var said = ctx.enqueue_create_buffer[DType.int64](2)
    ctx.enqueue_function[lent_rows_scan_kernel](
        _FP(unsafe_from_address=address), Int64(n), held.unsafe_ptr(),
        grid_dim=((chunks + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.enqueue_function[lent_rows_held_kernel](
        held.unsafe_ptr(), Int64(chunks), said.unsafe_ptr(), grid_dim=(1, 1, 1), block_dim=(1, 1, 1),
    )
    var words = List[Int64](length=2, fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=words.unsafe_ptr(), src_buf=said)
    ctx.synchronize()
    _ = held^
    _ = said^
    return RowsHeld(Int(words[0]), Int(words[1]))


def lent_rows(a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    """RS_OP_LENT_ROWS (module note)."""
    if len(a) != 2 or len(p) < 4 or len(f) > 1:
        raise Error("resample native ABI: the lent rows take (source, destination) and (kind, elements, two words, ..)")
    var kind = p[0]
    var n = p[1]
    if n <= 0:
        return 0
    var ctx = resample_store_ctx()
    if kind == LR_UP or kind == LR_COPY or kind == LR_FILL:
        var dst = device_view[DType.float32](ctx, a[1], n)
        if kind == LR_FILL:
            dst.enqueue_fill(Float32(f[0]))
        elif kind == LR_UP:
            ctx.enqueue_copy(dst_buf=dst, src_ptr=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=a[0]))
        else:
            var src = device_view[DType.float32](ctx, a[0], n)
            ctx.enqueue_copy(dst_buf=dst, src_buf=src)
            _ = src^
        ctx.synchronize()
        _ = dst^  # a view: the entry owns the words
        return 0
    var words = List[Int64]()
    for k in range(4, len(p)):  # small-loop(LR_LAY's rank, extents and steps)
        words.append(Int64(p[k]))
    if len(words) == 0:
        words.append(Int64(0))
    var desc = ctx.enqueue_create_buffer[DType.int64](len(words))
    ctx.enqueue_copy(dst_buf=desc, src_ptr=words.unsafe_ptr())
    ctx.enqueue_function[lent_rows_kernel](
        _FP(unsafe_from_address=a[1]), _FP(unsafe_from_address=a[0]), desc.unsafe_ptr(), Int64(n), Int64(kind), Int64(p[2]), Int64(p[3]),
        grid_dim=((n + _TPB - 1) // _TPB, 1, 1), block_dim=(_TPB, 1, 1),
    )
    ctx.synchronize()
    _ = len(words)
    _ = desc^
    return 0
