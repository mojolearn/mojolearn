# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The device twin of `core/host_sort64.mojo` `host_sort_ids64` (lane cov-nf-c, 2026-12-01, the GPU-gap round): the
indices 0 .. n-1 ordered by (key, index) ascending, for float64 keys held as UInt64 words (core/d64_words.mojo).

HOW. A float64 word maps to an unsigned key whose integer order is the float order (a negative word is inverted, a
non-negative one gets its sign bit set), after -0 is read as +0 (the host's `<` holds -0 == +0, and the tie then goes
to the index). Two stable LSD radix sorts of (u32 key, u32 index) pairs (`core/stable_radix_sort.mojo`, integer work
only, no atomics): the low 32 bits first, then the high 32 bits gathered in that order. Stability makes the result
the order by (high, low, index), which is (key, index): the host sort's total order, so the two columns give one
permutation. No NaN key (the callers refuse or never form one). At most 2^32 - 1 keys.

Enqueued only, except the scratch buffers it creates; the caller decides when to wait. No module state.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.soft_f64 import SF64_SIGN
from core.stable_radix_sort import stable_radix_sort_pairs_u32, stable_radix_counts_len, stable_radix_bsum_len

comptime DS64_TPB = 256
comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _U32P = MutPointer[UInt32, MutAnyOrigin]


@always_inline
def sortable64(w: UInt64) -> UInt64:
    """The unsigned key of a float64 word: integer order = float order, -0 read as +0, and any NaN word read as the
    one quiet NaN 0x7FF8000000000000 (a NaN is keyed by value: its payload and sign, the hardware's, never move its
    place; one compare)."""
    var v = w
    if (v & ~SF64_SIGN) == 0:
        v = UInt64(0)
    elif (v & ~SF64_SIGN) > UInt64(0x7FF0000000000000):
        v = UInt64(0x7FF8000000000000)
    if (v & SF64_SIGN) != 0:
        return ~v
    return v | SF64_SIGN


def _ds64_low_kernel(keys: _U64P, lo: _U32P, ids: _U32P, n: Int32):
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(n):
        return
    lo[unsafe_offset=i] = UInt32(sortable64(keys[unsafe_offset=i]) & UInt64(0xFFFFFFFF))
    ids[unsafe_offset=i] = UInt32(i)


def _ds64_high_kernel(keys: _U64P, hi: _U32P, ids: _U32P, n: Int32):
    var r = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if r >= Int(n):
        return
    hi[unsafe_offset=r] = UInt32(sortable64(keys[unsafe_offset=Int(ids[unsafe_offset=r])]) >> 32)


def device_sort_ids64(ctx: DeviceContext, mut keys: DeviceBuffer[DType.uint64], n: Int,
                      mut ids: DeviceBuffer[DType.uint32]) raises:
    """`ids[0:n]` = the indices ordered by (keys[i], i) ascending (`host_sort_ids64`'s order). `ids` holds at least
    max(n, 1) slots. Enqueued; the scratch buffers live to the end of this call (named again below)."""
    if n <= 0:
        return
    var grid = (n + DS64_TPB - 1) // DS64_TPB
    var half = ctx.enqueue_create_buffer[DType.uint32](n)
    var tk = ctx.enqueue_create_buffer[DType.uint32](n)
    var tv = ctx.enqueue_create_buffer[DType.uint32](n)
    var counts = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_counts_len(n), 1))
    var bsum = ctx.enqueue_create_buffer[DType.int32](max(stable_radix_bsum_len(n), 1))
    ctx.enqueue_function[_ds64_low_kernel](
        keys.unsafe_ptr(), half.unsafe_ptr(), ids.unsafe_ptr(), Int32(n), grid_dim=grid, block_dim=DS64_TPB,
    )
    stable_radix_sort_pairs_u32(ctx, n, 32, half, ids, tk, tv, counts, bsum)
    ctx.enqueue_function[_ds64_high_kernel](
        keys.unsafe_ptr(), half.unsafe_ptr(), ids.unsafe_ptr(), Int32(n), grid_dim=grid, block_dim=DS64_TPB,
    )
    stable_radix_sort_pairs_u32(ctx, n, 32, half, ids, tk, tv, counts, bsum)
    ctx.synchronize()
    _ = half^
    _ = tk^
    _ = tv^
    _ = counts^
    _ = bsum^
