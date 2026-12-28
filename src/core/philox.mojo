# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RAFT's Philox generator and `uniformInt`, the thing that decides which rows every tree in the forest is trained on."""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from core.launch_log import log_launch
from core.lemire_draw import custom_next_uniform_int_u32
from max.gpu import block_dim, block_idx, thread_idx
from std.math import ceildiv
from max.gpu.host import DeviceBuffer, DeviceContext

from core.philox4x32 import philox4x32_10  # the rounds: a leaf without device imports, the CPU column's too
from core.philox_state import (  # the generator and its draws, likewise: imported back under their names
    PhiloxState, custom_next_uniform_double, philox_next_double, philox_next_u64,
)


# The generator (`PhiloxState`) and its 64-bit and double draws live in core/philox_state.mojo, the rounds in
# core/philox4x32.mojo, `U32Stream` and `custom_next_uniform_int_u32` in core/lemire_draw.mojo: one body for the device,
# the host column, the forest's CPU column and ExtraTrees' draws. This file holds the launches that fill a buffer.


comptime RNG_BLOCK_THREADS = 256

comptime RNG_GRID_BLOCKS = 4 * 108

comptime RNG_STRIDE = RNG_GRID_BLOCKS * RNG_BLOCK_THREADS  # 110592


def uniform_int_kernel(
    ptr: MutPointer[Int32, MutAnyOrigin],
    n: Int32,
    start: Int32,
    diff_bits: Int32,
    seed_lo: Int32,
    seed_hi: Int32,
    base_lo: Int32,
    base_hi: Int32,
    stride: Int32,
):
    uniform_int_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), ptr, n, start, diff_bits, seed_lo, seed_hi, base_lo, base_hi, stride)


@always_inline
def uniform_int_kernel_cell(gid_: Int,
    ptr: MutPointer[Int32, MutAnyOrigin],
    n: Int32,
    start: Int32,
    diff_bits: Int32,
    seed_lo: Int32,
    seed_hi: Int32,
    base_lo: Int32,
    base_hi: Int32,
    stride: Int32,
):
    """`rngKernel<1>` (`rng_device.cuh:675-694`) with `ParamType = UniformIntDistParams<int, uint32_t>`."""
    var tid = gid_
    var len = Int(n)
    if tid >= len:
        return
    var seed = (
        (seed_hi.cast[DType.uint64]() & 0xFFFFFFFF) << 32
    ) | (seed_lo.cast[DType.uint64]() & 0xFFFFFFFF)
    var base = (
        (base_hi.cast[DType.uint64]() & 0xFFFFFFFF) << 32
    ) | (base_lo.cast[DType.uint64]() & 0xFFFFFFFF)
    var diff = diff_bits.cast[DType.uint32]()

    var gen = PhiloxState.init(seed, base + UInt64(tid), UInt64(0))
    var step = Int(stride)
    var idx = tid
    while idx < len:
        ptr[unsafe_offset=idx] = custom_next_uniform_int_u32(gen, start, diff)
        idx += step


def uniform_int_host(
    seed: UInt64,
    base_subsequence: UInt64,
    stride: Int,
    n: Int,
    start: Int32,
    end: Int32,
) raises -> List[Int32]:
    """The same mapping on the host, thread by thread, for a CPU fallback and for the check's non-device layers."""
    if end <= start:
        raise Error(
            "random integers: 'end' must be greater than 'start';"
            " got start=" + String(start) + " end=" + String(end)
        )
    var diff = (end.cast[DType.uint32]() - start.cast[DType.uint32]())
    var out = List[Int32]()
    for _ in range(n):
        out.append(Int32(0))
    for tid in range(stride):
        if tid >= n:
            break
        var gen = PhiloxState.init(
            seed, base_subsequence + UInt64(tid), UInt64(0)
        )
        var idx = tid
        while idx < n:
            out[idx] = custom_next_uniform_int_u32(gen, start, diff)
            idx += stride
    return out^


def launch_uniform_int_ex(
    ctx: DeviceContext,
    mut out_buf: DeviceBuffer[DType.int32],
    n: Int,
    start: Int32,
    end: Int32,
    seed: UInt64,
    base_subsequence: UInt64,
    stride: Int,
) raises:
    """`raft::random::uniformInt<int>` with the launch geometry exposed."""
    if end <= start:
        raise Error(
            "random integers: 'end' must be greater than 'start';"
            " got start=" + String(start) + " end=" + String(end)
        )
    if stride % RNG_BLOCK_THREADS != 0 or stride <= 0:
        raise Error(
            "mojolearn: internal error in the random integer draw: the thread count must be a"
            " positive multiple of " + String(RNG_BLOCK_THREADS) + ", got "
            + String(stride) + "; please report it"
        )
    if n <= 0:
        return

    var full_blocks = stride // RNG_BLOCK_THREADS
    var need_blocks = ceildiv(n, RNG_BLOCK_THREADS)
    var n_blocks = full_blocks if full_blocks < need_blocks else need_blocks

    var diff = end.cast[DType.uint32]() - start.cast[DType.uint32]()

    log_launch("philox_uniform_int")
    comptime if HOST_COLUMN:
        ctx.synchronize()
        var _l1_a0 = out_buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var _l1_a1 = Int32(n)
        var _l1_a2 = start
        var _l1_a3 = diff.cast[DType.int32]()
        var _l1_a4 = (seed & 0xFFFFFFFF).cast[DType.uint32]().cast[DType.int32]()
        var _l1_a5 = (seed >> 32).cast[DType.uint32]().cast[DType.int32]()
        var _l1_a6 = (base_subsequence & 0xFFFFFFFF).cast[DType.uint32]().cast[ DType.int32 ]()
        var _l1_a7 = (base_subsequence >> 32).cast[DType.uint32]().cast[DType.int32]()
        var _l1_a8 = Int32(stride)
        def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2, imm _l1_a3, imm _l1_a4, imm _l1_a5, imm _l1_a6, imm _l1_a7, imm _l1_a8}:
            uniform_int_kernel_cell(gid_, _l1_a0, _l1_a1, _l1_a2, _l1_a3, _l1_a4, _l1_a5, _l1_a6, _l1_a7, _l1_a8)
        # (lane w944a: it stated 0) an index draws every stride-th word of the n: a generator's block a word
        host_launch(_launch_1, launch_count((n_blocks, 1, 1), (RNG_BLOCK_THREADS, 1, 1)), 128 * (n // stride + 1))
    else:
        ctx.enqueue_function[uniform_int_kernel](
            out_buf.unsafe_ptr(),
            Int32(n),
            start,
            diff.cast[DType.int32](),
            (seed & 0xFFFFFFFF).cast[DType.uint32]().cast[DType.int32](),
            (seed >> 32).cast[DType.uint32]().cast[DType.int32](),
            (base_subsequence & 0xFFFFFFFF).cast[DType.uint32]().cast[
                DType.int32
            ](),
            (base_subsequence >> 32).cast[DType.uint32]().cast[DType.int32](),
            Int32(stride),
            grid_dim=n_blocks,
            block_dim=RNG_BLOCK_THREADS,
        )
    _ = out_buf.unsafe_ptr()


def launch_uniform_int(
    ctx: DeviceContext,
    mut out_buf: DeviceBuffer[DType.int32],
    n: Int,
    start: Int32,
    end: Int32,
    seed: UInt64,
) raises:
    """cuML's call, `randomforest.cuh:140-142`: raft::random::uniformInt<int>( stream_resources, rng_state, selected_rows.data(), selected_rows.size(), 0, n_rows_); `n` is `selected_rows.size()` (= `n_sampled_rows`), `start` is their `0`, `end` is their `n_rows_`, and `seed` is the fnv1a32 chain's `rs` widened to 64 bits."""
    launch_uniform_int_ex(
        ctx, out_buf, n, start, end, seed, UInt64(0), RNG_STRIDE
    )



def uniform_double_host(
    seed: UInt64,
    base_subsequence: UInt64,
    stride: Int,
    n: Int,
    start: Float64,
    end: Float64,
) -> List[Float64]:
    """`raft::random::uniform<double>`, `rng_impl.cuh:78-86`, on the host."""
    var out = List[Float64]()
    for _ in range(n):
        out.append(Float64(0.0))
    for tid in range(stride):
        if tid >= n:
            break
        var gen = PhiloxState.init(
            seed, base_subsequence + UInt64(tid), UInt64(0)
        )
        var idx = tid
        while idx < n:
            out[idx] = custom_next_uniform_double(gen, start, end)
            idx += stride
    return out^
