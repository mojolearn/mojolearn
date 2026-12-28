# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE FIXED FOLD and the integer scans on the device (lane cov-nf-c-gpu-causal, 2026-12-01, the GPU-gap round).

THE FOLD. `dev_sums` folds k vectors of n words (vector j at word j * stride): one thread per (vector, chunk) runs
causal/bodies.mojo `chunk_fold`, then one thread per vector folds its chunk totals (`totals_fold`): the order of
causal/common.mojo `fixed_sum`, so the same word. `dev_prefix` is `fixed_prefix`: the chunk totals, one thread per
vector over the offsets (`offsets_fold`), one thread per (vector, chunk) scanning its chunk and adding its offset (`chunk_scan`).

LENGTHS ON THE DEVICE. A length can be the output of an earlier step (a compaction's count): every launch here
reads n from the call's int64 length vector `lens[li]` on the device, and is sized by a host upper bound `cap`. So
no length is read back to the host between two device steps.

THE INTEGER SCAN. `dev_iscan` is the exclusive prefix of n int64 words (per-chunk totals, one thread over the
offsets, one thread per chunk writing): exact integers, so any order gives the same words; the total goes to
`lens[out]`.

Enqueued only (no synchronize), except the scratch buffers each call keeps named to its end. No module state.
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.d64_words import D64_ZERO
from causal.bodies import WP64, WPI, FOLD_CHUNK, fold_chunks, chunk_fold, totals_fold, offsets_fold, chunk_scan

comptime CF_TPB = 128


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def cf_grid(total: Int) -> Int:
    return max(1, (total + CF_TPB - 1) // CF_TPB)


def k_fold_chunks(src: WP64, stride: Int32, k: Int32, lens: WPI, li: Int32, parts: WP64, cap_chunks: Int32):
    var t = _tid()
    var cc = Int(cap_chunks)
    if t >= Int(k) * cc:
        return
    var j = t // cc
    var c = t % cc
    var n = Int(lens[unsafe_offset=Int(li)])
    if c >= fold_chunks(n):
        return
    parts[unsafe_offset=j * cc + c] = chunk_fold(src.unsafe_offset(j * Int(stride)), n, c)


def k_fold_totals(parts: WP64, k: Int32, lens: WPI, li: Int32, cap_chunks: Int32, dst: WP64, dst_off: Int32):
    var j = _tid()
    if j >= Int(k):
        return
    var n = Int(lens[unsafe_offset=Int(li)])
    if n <= 0:
        dst[unsafe_offset=Int(dst_off) + j] = D64_ZERO  # causal/common.mojo fixed_sum: 0.0 for no terms
        return
    dst[unsafe_offset=Int(dst_off) + j] = totals_fold(parts.unsafe_offset(j * Int(cap_chunks)), fold_chunks(n))


def k_fold_offsets(parts: WP64, k: Int32, lens: WPI, li: Int32, cap_chunks: Int32, offs: WP64):
    var j = _tid()
    if j >= Int(k):
        return
    var n = Int(lens[unsafe_offset=Int(li)])
    offsets_fold(parts.unsafe_offset(j * Int(cap_chunks)), fold_chunks(n), offs.unsafe_offset(j * Int(cap_chunks)))


def k_fold_scan(src: WP64, stride: Int32, k: Int32, lens: WPI, li: Int32, offs: WP64, cap_chunks: Int32,
                dst: WP64):
    var t = _tid()
    var cc = Int(cap_chunks)
    if t >= Int(k) * cc:
        return
    var j = t // cc
    var c = t % cc
    var n = Int(lens[unsafe_offset=Int(li)])
    if n <= 0 or c >= fold_chunks(n):
        return
    chunk_scan(src.unsafe_offset(j * Int(stride)), n, c, offs[unsafe_offset=j * cc + c], dst.unsafe_offset(j * Int(stride)))


def dev_sums(ctx: DeviceContext, mut src: DeviceBuffer[DType.uint64], stride: Int, k: Int,
             mut lens: DeviceBuffer[DType.int64], li: Int, cap: Int, mut dst: DeviceBuffer[DType.uint64],
             dst_off: Int) raises:
    """dst[dst_off + j] = THE FIXED FOLD of vector j (n = lens[li] <= cap words at src + j * stride), j < k."""
    var cc = fold_chunks(cap)
    var parts = ctx.enqueue_create_buffer[DType.uint64](max(k * cc, 1))
    ctx.enqueue_function[k_fold_chunks](
        src.unsafe_ptr(), Int32(stride), Int32(k), lens.unsafe_ptr(), Int32(li), parts.unsafe_ptr(), Int32(cc),
        grid_dim=cf_grid(k * cc), block_dim=CF_TPB,
    )
    ctx.enqueue_function[k_fold_totals](
        parts.unsafe_ptr(), Int32(k), lens.unsafe_ptr(), Int32(li), Int32(cc), dst.unsafe_ptr(), Int32(dst_off),
        grid_dim=cf_grid(k), block_dim=CF_TPB,
    )
    ctx.synchronize()
    _ = parts^


def dev_prefix(ctx: DeviceContext, mut src: DeviceBuffer[DType.uint64], stride: Int, k: Int,
               mut lens: DeviceBuffer[DType.int64], li: Int, cap: Int, mut dst: DeviceBuffer[DType.uint64]) raises:
    """dst + j * stride = the inclusive fixed prefix of vector j (causal/common.mojo `fixed_prefix`), j < k."""
    var cc = fold_chunks(cap)
    var parts = ctx.enqueue_create_buffer[DType.uint64](max(k * cc, 1))
    var offs = ctx.enqueue_create_buffer[DType.uint64](max(k * cc, 1))
    ctx.enqueue_function[k_fold_chunks](
        src.unsafe_ptr(), Int32(stride), Int32(k), lens.unsafe_ptr(), Int32(li), parts.unsafe_ptr(), Int32(cc),
        grid_dim=cf_grid(k * cc), block_dim=CF_TPB,
    )
    ctx.enqueue_function[k_fold_offsets](
        parts.unsafe_ptr(), Int32(k), lens.unsafe_ptr(), Int32(li), Int32(cc), offs.unsafe_ptr(),
        grid_dim=cf_grid(k), block_dim=CF_TPB,
    )
    ctx.enqueue_function[k_fold_scan](
        src.unsafe_ptr(), Int32(stride), Int32(k), lens.unsafe_ptr(), Int32(li), offs.unsafe_ptr(), Int32(cc),
        dst.unsafe_ptr(), grid_dim=cf_grid(k * cc), block_dim=CF_TPB,
    )
    ctx.synchronize()
    _ = parts^
    _ = offs^


# ---------------------------------------------------------------- the integer exclusive scan


def k_iscan_chunks(vals: WPI, lens: WPI, li: Int32, parts: WPI, cap_chunks: Int32):
    var c = _tid()
    if c >= Int(cap_chunks):
        return
    var n = Int(lens[unsafe_offset=Int(li)])
    var acc = Int64(0)
    for i in range(c * FOLD_CHUNK, min(n, (c + 1) * FOLD_CHUNK)):  # the chunk's words
        acc += vals[unsafe_offset=i]
    parts[unsafe_offset=c] = acc


def k_iscan_offsets(parts: WPI, lens: WPI, li: Int32, out_slot: Int32, cap_chunks: Int32):
    if _tid() != 0:
        return
    var n = Int(lens[unsafe_offset=Int(li)])
    var running = Int64(0)
    for c in range(fold_chunks(n)):  # small-loop(the chunk offsets, integers)
        var here = parts[unsafe_offset=c]
        parts[unsafe_offset=c] = running
        running += here
    lens[unsafe_offset=Int(out_slot)] = running


def k_iscan_write(vals: WPI, lens: WPI, li: Int32, parts: WPI, ex: WPI, cap_chunks: Int32):
    var c = _tid()
    if c >= Int(cap_chunks):
        return
    var n = Int(lens[unsafe_offset=Int(li)])
    var acc = parts[unsafe_offset=c]
    for i in range(c * FOLD_CHUNK, min(n, (c + 1) * FOLD_CHUNK)):  # the chunk's words
        ex[unsafe_offset=i] = acc
        acc += vals[unsafe_offset=i]


def dev_iscan(ctx: DeviceContext, mut vals: DeviceBuffer[DType.int64], mut lens: DeviceBuffer[DType.int64],
              li: Int, cap: Int, mut ex: DeviceBuffer[DType.int64], out_slot: Int) raises:
    """ex[i] = vals[0] + ... + vals[i - 1] over n = lens[li] words; lens[out_slot] = the total."""
    var cc = fold_chunks(cap)
    var parts = ctx.enqueue_create_buffer[DType.int64](cc)
    ctx.enqueue_function[k_iscan_chunks](
        vals.unsafe_ptr(), lens.unsafe_ptr(), Int32(li), parts.unsafe_ptr(), Int32(cc),
        grid_dim=cf_grid(cc), block_dim=CF_TPB,
    )
    ctx.enqueue_function[k_iscan_offsets](
        parts.unsafe_ptr(), lens.unsafe_ptr(), Int32(li), Int32(out_slot), Int32(cc), grid_dim=1, block_dim=1,
    )
    ctx.enqueue_function[k_iscan_write](
        vals.unsafe_ptr(), lens.unsafe_ptr(), Int32(li), parts.unsafe_ptr(), ex.unsafe_ptr(), Int32(cc),
        grid_dim=cf_grid(cc), block_dim=CF_TPB,
    )
    ctx.synchronize()
    _ = parts^
