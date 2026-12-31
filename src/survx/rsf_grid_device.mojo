# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE RANDOM SURVIVAL FOREST'S TIME GRID AND CLASS CODES OF A y THAT LIES IN A DEVICE SLOT (lane w1179): what
ensemble/rsf_grid.mojo makes of host columns, on the device, from the n rows (event, time) of the slot. The grid's distinct
event times come home (they are the fitted attribute unique_times_); the codes stay, in a slot the forest's fit reads.

THE STEPS, each parallel over the rows:
  1. KEY, one thread a row: a subject that had the event gives its time's order-preserving integer; a censored one the key
     _CENSORED, above every time; a row the fit refuses (an event that is not 0 or 1, a time that is not finite) the key
     _REFUSED, above every time and below _CENSORED;
  2. the distinct keys ascending, by the library's one device encoder (core/label_encode_device.mojo): the grid, then at most
     the two marks, which say in two words home whether a row is refused and whether one is censored;
  3. CODE, one thread a row: 2 * (the grid times <= its time, a binary search) + its event; TIME, one thread a grid time: its
     float32 bits back from its key.

SAME ANSWER AS THE HOST'S: integers and comparisons alone. The order of the keys is the order of the times; a -0.0 and a
+0.0 have one key, and the grid holds +0.0 (survx/survx_member.mojo writes the host column's times so)."""
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast
from core.fold_x_device import fold_x_fill_i32, fold_x_store_into
from core.label_encode import LABEL_KIND_U64
from core.label_encode_device import device_unique_inverse_resident
from core.launch_words import launch_tid as _tid
from survx.reads import request_ptr
from survx.rsf_words import (
    RGW_CODES, RGW_INFO, RGW_LEN, RGW_N, RGW_TIMES, RGW_Y, RSF_GRID_CENSORED, RSF_GRID_REFUSED,
)

comptime _TPB = 256
comptime _IP = MutPointer[Int32, MutAnyOrigin]
comptime _KP = MutPointer[UInt64, MutAnyOrigin]
comptime _REFUSED = UInt64(1) << 33
comptime _CENSORED = UInt64(1) << 34


@always_inline
def _time_key(bits: UInt32) -> UInt64:
    """The order of finite float32 numbers as integers; one key for both zeros."""
    if (bits & UInt32(0x7FFFFFFF)) == UInt32(0):
        return UInt64(0x80000000)
    return UInt64(~bits) if (bits >> UInt32(31)) != UInt32(0) else UInt64(bits | UInt32(0x80000000))


@always_inline
def _key_time(key: UInt64) -> UInt32:
    """`_time_key` turned back."""
    var word = UInt32(key & UInt64(0xFFFFFFFF))
    return word ^ UInt32(0x80000000) if (word >> UInt32(31)) != UInt32(0) else ~word


def rsf_key_kernel(y: _IP, n: Int32, keys: _KP):
    """The key of row i of the (event, time) rows (module note, 1)."""
    var i = _tid()
    if i >= Int(n):
        return
    var event = bitcast[DType.uint32](y.unsafe_load(2 * i))
    var time = bitcast[DType.uint32](y.unsafe_load(2 * i + 1))
    var censored = (event & UInt32(0x7FFFFFFF)) == UInt32(0)
    var key = _CENSORED if censored else _time_key(time)
    if (not censored and event != UInt32(0x3F800000)) or (time & UInt32(0x7F800000)) == UInt32(0x7F800000):
        key = _REFUSED
    keys.unsafe_store(i, key)


def rsf_code_kernel(y: _IP, n: Int32, grid: _KP, count: Int32, codes: _IP):
    """The code of row i over the `count` ascending grid keys (module note, 3)."""
    var i = _tid()
    if i >= Int(n):
        return
    var key = _time_key(bitcast[DType.uint32](y.unsafe_load(2 * i + 1)))
    var lo = 0
    var hi = Int(count)
    while lo < hi:
        var mid = (lo + hi) // 2
        if grid.unsafe_load(mid) <= key:
            lo = mid + 1
        else:
            hi = mid
    var event = (bitcast[DType.uint32](y.unsafe_load(2 * i)) & UInt32(0x7FFFFFFF)) != UInt32(0)
    codes.unsafe_store(i, Int32(2 * lo + (1 if event else 0)))


def rsf_time_kernel(grid: _KP, count: Int32, times: _IP):
    """The float32 bits of grid time i."""
    var i = _tid()
    if i < Int(count):
        times.unsafe_store(i, bitcast[DType.int32](_key_time(grid.unsafe_load(i))))


def rsf_grid_device(ctx: DeviceContext, address: Int, count: Int) raises:
    """RUN_RSF_GRID (survx/rsf_words.mojo RGW_*): the codes of the slot's rows into their slot, the grid's times into host
    float32 words, and what was found into RGW_INFO: how many times, or RSF_GRID_REFUSED or RSF_GRID_CENSORED (every
    subject), with nothing written. Two waits, and the codes' own."""
    if count != RGW_LEN:
        raise Error("RuntimeError: survx grid request of " + String(count) + " words")
    var r = request_ptr(address)
    var n = r[unsafe_offset=RGW_N]
    var info = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=r[unsafe_offset=RGW_INFO])
    var blocks = (n + _TPB - 1) // _TPB
    var y = ctx.enqueue_create_buffer[DType.int32](2 * n)
    fold_x_fill_i32(ctx, y, r[unsafe_offset=RGW_Y], 2 * n)
    var keys = ctx.enqueue_create_buffer[DType.uint64](n)
    var grid = ctx.enqueue_create_buffer[DType.uint64](n)
    var codes = ctx.enqueue_create_buffer[DType.int32](n)
    ctx.enqueue_function[rsf_key_kernel](
        y.unsafe_ptr(), Int32(n), keys.unsafe_ptr(), grid_dim=blocks, block_dim=_TPB)
    var found = device_unique_inverse_resident(ctx, keys, n, LABEL_KIND_U64, codes, grid)  # (waits)
    # the last two keys: the marks, where the rows hold any
    var last = List[UInt64](length=2, fill=UInt64(0))
    var taken = min(found, 2)
    var tail = grid.create_sub_buffer[DType.uint64](found - taken, taken)
    ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=Int(last.unsafe_ptr())), src_buf=tail)
    ctx.synchronize()
    _ = tail^
    var censored = last[taken - 1] == _CENSORED
    var refused = last[taken - 1] == _REFUSED or (taken == 2 and last[0] == _REFUSED)
    var times = found - (1 if censored else 0)
    if refused or times == 0:
        info[] = RSF_GRID_REFUSED if refused else RSF_GRID_CENSORED
    else:
        var bits = ctx.enqueue_create_buffer[DType.int32](times)
        ctx.enqueue_function[rsf_code_kernel](
            y.unsafe_ptr(), Int32(n), grid.unsafe_ptr(), Int32(times), codes.unsafe_ptr(), grid_dim=blocks, block_dim=_TPB)
        ctx.enqueue_function[rsf_time_kernel](
            grid.unsafe_ptr(), Int32(times), bits.unsafe_ptr(), grid_dim=(times + _TPB - 1) // _TPB, block_dim=_TPB)
        ctx.enqueue_copy(
            dst_ptr=MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=r[unsafe_offset=RGW_TIMES]), src_buf=bits)
        fold_x_store_into(ctx, r[unsafe_offset=RGW_CODES], codes, n)  # (waits)
        ctx.synchronize()
        _ = bits^
        info[] = times
    _ = y^
    _ = keys^
    _ = grid^
    _ = codes^
