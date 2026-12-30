# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The multi-GPU neighbor shards' top-k merge on the device
(lane cpu4-python).

The GPU binding merged every device's top-k candidates on the host
(`shard_topk_merge_f32`). It is a kernel here; the host loop stays the host
column. One thread per query row walks the shards' candidates in the host
loop's order and keeps the k best in its output row by the host's order (the
composite key (twiddled distance bits, global index), then the float
insertion sort). The k best of a total order are the k first of the host's
full sort: the same words. A refusal records its row's status and the lowest
refusing row wins (`Atomic.min`), the row the host stopped at.

The IVF index's merge, root and plan that lived here are the IVF family's now
(ivf/parts_device.mojo, lane w1139).
"""
from std.atomic import Atomic
from std.memory import bitcast
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL  # the NaN key of `_twiddle`

comptime _TPB = 256
comptime _I32 = MutPointer[Int32, MutAnyOrigin]
comptime _U32 = MutPointer[UInt32, MutAnyOrigin]
comptime _I64 = MutPointer[Int64, MutAnyOrigin]
comptime _U64 = MutPointer[UInt64, MutAnyOrigin]
comptime _HU32 = MutPointer[UInt32, MutUntrackedOrigin]
comptime _HI64 = MutPointer[Int64, MutUntrackedOrigin]
#: "no refusing row" for the Atomic.min of the refusing rows
comptime _NO_ROW = Int32(2147483647)


from core.launch_words import launch_tid as _tid


@always_inline
def _blocks(count: Int) -> Int:
    return (count + _TPB - 1) // _TPB if count > 0 else 1


def _read2(ctx: DeviceContext, mut buf: DeviceBuffer[DType.int32]) raises -> SIMD[DType.int32, 2]:
    var h = ctx.enqueue_create_host_buffer[DType.int32](2)
    ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=buf)
    ctx.synchronize()
    var out = SIMD[DType.int32, 2](h.unsafe_ptr().unsafe_load(0), h.unsafe_ptr().unsafe_load(1))
    _ = h^
    return out


# ---- the reference shard merge -----------------------------------------------


@always_inline
def _twiddle(bits: UInt32) -> UInt32:
    # in `identical` a NaN is keyed by value first (lane w451a-audit; select_warpsort.mojo `twiddle_in`): the one quiet
    # NaN 0x7FC00000, after +inf on every vendor
    var b = bits
    comptime if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL:
        if (b & UInt32(0x7FFFFFFF)) > UInt32(0x7F800000):
            b = UInt32(0x7FC00000)
    return b ^ (UInt32(0xFFFFFFFF) if (b & UInt32(0x80000000)) != 0 else UInt32(0x80000000))


@always_inline
def _untwiddle(tw: UInt32) -> UInt32:
    return tw ^ (UInt32(0x80000000) if (tw & UInt32(0x80000000)) != 0 else UInt32(0xFFFFFFFF))


def _topk_merge_kernel(
    dist: _U32, ids: _I64, meta: _I64, S_: Int32, nq_: Int32, k_: Int32,
    keys: _U64, od: _U32, oi: _U32, st: _I32, bad: _I32,
):
    """Row `row`: every shard's candidates as composite keys (twiddled
    distance bits << 32 | global index), the k smallest kept ascending in
    keys[row k ..], then the float insertion sort (ties by index) into
    od/oi. meta per shard s: [offset of its block, first, end, width].
    Status 1 a local id outside its shard, 2 fewer than k candidates."""
    var row = _tid()
    if row >= Int(nq_):
        return
    var S = Int(S_)
    var k = Int(k_)
    var base = row * k
    var filled = 0
    var status = 0
    for r in range(S):
        var off = Int(meta.unsafe_load(4 * r))
        var first = Int(meta.unsafe_load(4 * r + 1))
        var end = Int(meta.unsafe_load(4 * r + 2))
        var width = Int(meta.unsafe_load(4 * r + 3))
        for j in range(width):
            var at_src = off + row * width + j
            var local = Int(ids.unsafe_load(at_src))
            if local < 0 or local >= end - first:
                status = 1
                break
            var key = (UInt64(_twiddle(dist.unsafe_load(at_src))) << 32) | UInt64(first + local)
            var at: Int
            if filled < k:
                at = filled
                filled += 1
            else:
                if not (keys.unsafe_load(base + k - 1) > key):
                    continue
                at = k - 1
            while at > 0 and keys.unsafe_load(base + at - 1) > key:
                keys.unsafe_store(base + at, keys.unsafe_load(base + at - 1))
                at -= 1
            keys.unsafe_store(base + at, key)
        if status != 0:
            break
    if status == 0 and filled < k:
        status = 2
    if status != 0:
        st.unsafe_store(row, Int32(status))
        _ = Atomic[Int32].min(bad, Int32(row))
        return
    for a in range(k):
        var kv = keys.unsafe_load(base + a)
        od.unsafe_store(base + a, _untwiddle(UInt32(kv >> 32)))
        oi.unsafe_store(base + a, UInt32(kv & UInt64(0xFFFFFFFF)))
    # estimator.mojo's host insertion sort on the float distance
    for a in range(1, k):
        var tb = od.unsafe_load(base + a)
        var tix = oi.unsafe_load(base + a)
        var dv = bitcast[DType.float32](tb)
        var b = a - 1
        while b >= 0:
            var dprev = bitcast[DType.float32](od.unsafe_load(base + b))
            if dprev < dv or (dprev == dv and oi.unsafe_load(base + b) <= tix):
                break
            od.unsafe_store(base + b + 1, od.unsafe_load(base + b))
            oi.unsafe_store(base + b + 1, oi.unsafe_load(base + b))
            b -= 1
        od.unsafe_store(base + b + 1, tb)
        oi.unsafe_store(base + b + 1, tix)


def device_shard_topk_merge_f32(
    ctx: DeviceContext, table: _HI64, S: Int, nq: Int, k: Int, od_addr: Int, oi_addr: Int,
) raises -> Int:
    """`shard_topk_merge_f32` on the device: 0, or the refusing row's status
    (the lowest refusing row's, as the host loop stops there)."""
    var total = 0
    for r in range(S):  # small-loop(S: one reference shard per device): block offsets, no row data
        total += nq * Int(table[unsafe_offset=5 * r + 4])
    var dist = ctx.enqueue_create_buffer[DType.uint32](max(total, 1))
    var ids = ctx.enqueue_create_buffer[DType.int64](max(total, 1))
    var hmeta = ctx.enqueue_create_host_buffer[DType.int64](4 * S)
    ctx.synchronize()
    var off = 0
    for r in range(S):  # small-loop(S: one reference shard per device): one copy per shard array, launch arguments only
        var width = Int(table[unsafe_offset=5 * r + 4])
        hmeta.unsafe_ptr().unsafe_store(4 * r, Int64(off))
        hmeta.unsafe_ptr().unsafe_store(4 * r + 1, table[unsafe_offset=5 * r + 2])
        hmeta.unsafe_ptr().unsafe_store(4 * r + 2, table[unsafe_offset=5 * r + 3])
        hmeta.unsafe_ptr().unsafe_store(4 * r + 3, Int64(width))
        if nq * width > 0:
            var dsub = dist.create_sub_buffer[DType.uint32](off, nq * width)
            ctx.enqueue_copy(dst_buf=dsub, src_ptr=_HU32(unsafe_from_address=Int(table[unsafe_offset=5 * r])))
            var isub = ids.create_sub_buffer[DType.int64](off, nq * width)
            ctx.enqueue_copy(dst_buf=isub, src_ptr=_HI64(unsafe_from_address=Int(table[unsafe_offset=5 * r + 1])))
            _ = dsub^
            _ = isub^
        off += nq * width
    var meta = ctx.enqueue_create_buffer[DType.int64](4 * S)
    ctx.enqueue_copy(dst_buf=meta, src_ptr=hmeta.unsafe_ptr())
    var keys = ctx.enqueue_create_buffer[DType.uint64](nq * k)
    var od = ctx.enqueue_create_buffer[DType.uint32](nq * k)
    var oi = ctx.enqueue_create_buffer[DType.uint32](nq * k)
    var st = ctx.enqueue_create_buffer[DType.int32](nq)
    var bad = ctx.enqueue_create_buffer[DType.int32](2)
    ctx.enqueue_memset(st, Int32(0))
    ctx.enqueue_memset(bad, _NO_ROW)
    ctx.enqueue_function[_topk_merge_kernel](
        dist.unsafe_ptr(), ids.unsafe_ptr(), meta.unsafe_ptr(), Int32(S), Int32(nq), Int32(k),
        keys.unsafe_ptr(), od.unsafe_ptr(), oi.unsafe_ptr(), st.unsafe_ptr(), bad.unsafe_ptr(),
        grid_dim=_blocks(nq), block_dim=_TPB,
    )
    var b = _read2(ctx, bad)
    var rc = 0
    if b[0] != _NO_ROW:
        var one = st.create_sub_buffer[DType.int32](Int(b[0]), 1)
        var h = ctx.enqueue_create_host_buffer[DType.int32](1)
        ctx.enqueue_copy(dst_ptr=h.unsafe_ptr(), src_buf=one)
        ctx.synchronize()
        rc = Int(h.unsafe_ptr().unsafe_load(0))
        _ = h^
        _ = one^
    else:
        ctx.enqueue_copy(dst_ptr=_HU32(unsafe_from_address=od_addr), src_buf=od)
        ctx.enqueue_copy(dst_ptr=_HU32(unsafe_from_address=oi_addr), src_buf=oi)
        ctx.synchronize()
    _ = hmeta^
    _ = dist^
    _ = ids^
    _ = meta^
    _ = keys^
    _ = od^
    _ = oi^
    _ = st^
    _ = bad^
    return rc
