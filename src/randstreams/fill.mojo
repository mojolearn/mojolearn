# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Batched fills of draws `first .. first + n - 1` of one stream (lane nf-randstreams, 2026-12-01; contract:
randstreams/INTERFACE.md).

ONE UNIT = ONE PHILOX BLOCK. A unit computes its block once and writes the draws of that block that fall inside the
requested slice: four uniforms or exponentials, two normals, one gamma, one integer, one permutation element. The
unit body (`rs_fill_unit`, `rs_fill_int_unit`, `rs_perm_unit`) is the ONE body: the device kernel runs one unit per
thread, the host column runs chunks of units on the host cores (`host_parallelize`). Each draw is a pure function
of its own index, so neither the thread count, the launch geometry nor the chunking moves a bit; a slice of a stream
equals the same elements of the whole stream.

The device fills only ENQUEUE on the caller's context; the caller owns the buffer and its synchronization. No
module state.
"""
from std.math import isfinite
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_task_count_work, host_predict_chunk
from randstreams.stream import (
    RandStream,
    rs_stream_words,
    rs_block,
    rs_uniform_word,
    rs_exponential_word,
    rs_normal_words,
    rs_normal_value,
    rs_gamma_consts,
    rs_gamma_at,
    rs_integer_words,
    rs_integer_threshold,
    rs_permutation_half,
    rs_permutation_walk,
    RS_GAMMA_MAX_INDEX,
    RS_MAX_RANGE,
    RS_MAX_PERMUTATION,
)

comptime RS_UNIFORM = 1
comptime RS_NORMAL = 2
comptime RS_EXPONENTIAL = 3
comptime RS_GAMMA = 4

comptime RS_TPB = 256

comptime RsF32P = MutPointer[Float32, MutAnyOrigin]
comptime RsI64P = MutPointer[Int64, MutAnyOrigin]


@always_inline
def rs_per_unit(kind: Int) -> UInt64:
    """Draws per unit (per Philox block) of a float kind."""
    if kind == RS_NORMAL:
        return 2
    if kind == RS_GAMMA:
        return 1
    return 4


@always_inline
def rs_unit_count(first: UInt64, n: Int, per: UInt64) -> Int:
    """The units (blocks) the slice touches."""
    if n <= 0:
        return 0
    var last = first + UInt64(n - 1)
    return Int(last // per - first // per) + 1


def rs_fill_admit(n: Int, first: UInt64, kind: Int, a: Float32, b: Float32) raises:
    """The refusals of a float fill, shared by both columns and by every caller (before any launch)."""
    if n < 0:
        raise Error("ValueError: randstreams: the draw count must be >= 0, got " + String(n))
    if kind < RS_UNIFORM or kind > RS_GAMMA:
        raise Error("RuntimeError: randstreams: unknown draw kind " + String(kind))
    if not isfinite(a) or not isfinite(b):
        raise Error("ValueError: randstreams: the distribution parameters must be finite")
    if kind == RS_NORMAL and b < Float32(0.0):
        raise Error("ValueError: randstreams: normal scale must be >= 0")
    if kind == RS_EXPONENTIAL and a < Float32(0.0):
        raise Error("ValueError: randstreams: exponential scale must be >= 0")
    if kind == RS_GAMMA:
        if a < Float32(0.0):
            raise Error("ValueError: randstreams: gamma shape must be >= 0")
        if b < Float32(0.0):
            raise Error("ValueError: randstreams: gamma scale must be >= 0")
        if n > 0 and first + UInt64(n) > RS_GAMMA_MAX_INDEX:
            raise Error("ValueError: randstreams: gamma draws are indexed below 2^56")


@always_inline
def rs_fill_unit(dst: RsF32P, n: Int, s: RandStream, first: UInt64, kind: Int, a: Float32, b: Float32,
                 d: Float32, c: Float32, unit: Int):
    """THE ONE BODY of a float fill: unit `unit` of the slice (its block is `first // per + unit`) writes the draws
    of its block that lie in [first, first + n) to `dst[i - first]`."""
    var per = rs_per_unit(kind)
    var blk = first // per + UInt64(unit)
    var end = first + UInt64(n)
    if kind == RS_GAMMA:
        var i = blk
        if i >= first and i < end:
            dst.unsafe_store(Int(i - first), rs_gamma_at(s, i, a, b, d, c))
        return
    var w = rs_block(s, blk)
    if kind == RS_NORMAL:
        var i0 = blk * 2
        if i0 >= first and i0 < end:
            dst.unsafe_store(Int(i0 - first), rs_normal_value(rs_normal_words(w[0], w[1]), a, b))
        var i1 = i0 + 1
        if i1 >= first and i1 < end:
            dst.unsafe_store(Int(i1 - first), rs_normal_value(rs_normal_words(w[2], w[3]), a, b))
        return
    var base = blk * 4
    _put_word(dst, w[0], base, first, end, kind, a, b)
    _put_word(dst, w[1], base + 1, first, end, kind, a, b)
    _put_word(dst, w[2], base + 2, first, end, kind, a, b)
    _put_word(dst, w[3], base + 3, first, end, kind, a, b)


@always_inline
def _put_word(dst: RsF32P, w: UInt32, i: UInt64, first: UInt64, end: UInt64, kind: Int, a: Float32, b: Float32):
    """Draw i (one word: uniform or exponential) into dst[i - first] when it lies in [first, end)."""
    if i >= first and i < end:
        var v: Float32
        if kind == RS_EXPONENTIAL:
            v = rs_exponential_word(w, a)
        else:
            v = rs_uniform_word(w, a, b)
        dst.unsafe_store(Int(i - first), v)


@always_inline
def rs_fill_int_unit(dst: RsI64P, n: Int, s: RandStream, first: UInt64, low: Int64, r: UInt64, threshold: UInt64,
                     unit: Int):
    """THE ONE BODY of an integer fill: draw `first + unit` from its own block."""
    if unit >= n:
        return
    var i = first + UInt64(unit)
    dst.unsafe_store(unit, rs_integer_words(rs_block(s, i), low, r, threshold))


@always_inline
def rs_perm_unit(dst: RsI64P, n: UInt64, h: Int, s: RandStream, unit: Int):
    """THE ONE BODY of a permutation: element `unit` of the permutation of [0, n)."""
    if UInt64(unit) >= n:
        return
    dst.unsafe_store(unit, rs_permutation_walk(s, n, h, UInt64(unit)).cast[DType.int64]())


# ---------------------------------------------------------------- the device kernels (one unit per thread)


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _stream_of(s0: Int32, s1: Int32, s2: Int32, s3: Int32) -> RandStream:
    return rs_stream_words(
        s0.cast[DType.uint32](), s1.cast[DType.uint32](), s2.cast[DType.uint32](), s3.cast[DType.uint32]()
    )


def rs_fill_kernel(dst: RsF32P, n: Int64, units: Int64, first: Int64, s0: Int32, s1: Int32, s2: Int32, s3: Int32,
                   kind: Int32, a: Float32, b: Float32, d: Float32, c: Float32):
    var u = _tid()
    if u >= Int(units):
        return
    rs_fill_unit(dst, Int(n), _stream_of(s0, s1, s2, s3), first.cast[DType.uint64](), Int(kind), a, b, d, c, u)


def rs_fill_int_kernel(dst: RsI64P, n: Int64, first: Int64, s0: Int32, s1: Int32, s2: Int32, s3: Int32,
                       low: Int64, r: Int64, threshold: Int64):
    var u = _tid()
    rs_fill_int_unit(dst, Int(n), _stream_of(s0, s1, s2, s3), first.cast[DType.uint64](), low,
                     r.cast[DType.uint64](), threshold.cast[DType.uint64](), u)


def rs_perm_kernel(dst: RsI64P, n: Int64, h: Int32, s0: Int32, s1: Int32, s2: Int32, s3: Int32):
    rs_perm_unit(dst, n.cast[DType.uint64](), Int(h), _stream_of(s0, s1, s2, s3), _tid())


@always_inline
def _grid(units: Int) -> Int:
    return (units + RS_TPB - 1) // RS_TPB


@always_inline
def _w(x: UInt32) -> Int32:
    return x.cast[DType.int32]()


# ---------------------------------------------------------------- the public fills


def rs_fill_host(dst: MutPointer[Float32, MutUntrackedOrigin], n: Int, s: RandStream, first: UInt64, kind: Int,
                 a: Float32, b: Float32) raises:
    """Draws `first .. first + n - 1` of `kind` into `dst[0 .. n)` on the host cores."""
    rs_fill_admit(n, first, kind, a, b)
    if n == 0:
        return
    var dc = rs_gamma_consts(a) if kind == RS_GAMMA else SIMD[DType.float32, 2](0.0, 0.0)
    var d = dc[0]
    var c = dc[1]
    var units = rs_unit_count(first, n, rs_per_unit(kind))
    var tasks = host_predict_task_count_work(units, units * 4)
    if tasks < 1:
        tasks = 1
    var chunk = host_predict_chunk(units, tasks)
    var p = RsF32P(unsafe_from_address=Int(dst))

    def task(t: Int) {imm p, imm n, imm s, imm first, imm kind, imm a, imm b, imm d, imm c, imm units, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, units)):  # this task's units
            rs_fill_unit(p, n, s, first, kind, a, b, d, c, u)

    host_parallelize(task, tasks)


def rs_fill_device(ctx: DeviceContext, dst: RsF32P, n: Int, s: RandStream, first: UInt64, kind: Int, a: Float32,
                   b: Float32) raises:
    """The same draws into the device words at `dst` (enqueue only)."""
    rs_fill_admit(n, first, kind, a, b)
    if n == 0:
        return
    var dc = rs_gamma_consts(a) if kind == RS_GAMMA else SIMD[DType.float32, 2](0.0, 0.0)
    var units = rs_unit_count(first, n, rs_per_unit(kind))
    ctx.enqueue_function[rs_fill_kernel](
        dst, Int64(n), Int64(units), first.cast[DType.int64](),
        _w(s.seed_lo), _w(s.seed_hi), _w(s.stream_lo), _w(s.stream_hi),
        Int32(kind), a, b, dc[0], dc[1],
        grid_dim=(_grid(units), 1, 1), block_dim=(RS_TPB, 1, 1),
    )


def rs_int_admit(n: Int, r: UInt64) raises:
    if n < 0:
        raise Error("ValueError: randstreams: the draw count must be >= 0, got " + String(n))
    if r < 1 or r > RS_MAX_RANGE:
        raise Error("ValueError: randstreams: integers need 1 <= high - low <= 2**32, got " + String(r))


def rs_fill_int_host(dst: MutPointer[Int64, MutUntrackedOrigin], n: Int, s: RandStream, first: UInt64, low: Int64,
                     r: UInt64) raises:
    """Integer draws `first .. first + n - 1` in [low, low + r) on the host cores."""
    rs_int_admit(n, r)
    if n == 0:
        return
    var threshold = rs_integer_threshold(r)
    var tasks = host_predict_task_count_work(n, n * 4)
    if tasks < 1:
        tasks = 1
    var chunk = host_predict_chunk(n, tasks)
    var p = RsI64P(unsafe_from_address=Int(dst))

    def task(t: Int) {imm p, imm n, imm s, imm first, imm low, imm r, imm threshold, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, n)):  # this task's draws
            rs_fill_int_unit(p, n, s, first, low, r, threshold, u)

    host_parallelize(task, tasks)


def rs_fill_int_device(ctx: DeviceContext, dst: RsI64P, n: Int, s: RandStream, first: UInt64, low: Int64,
                       r: UInt64) raises:
    rs_int_admit(n, r)
    if n == 0:
        return
    ctx.enqueue_function[rs_fill_int_kernel](
        dst, Int64(n), first.cast[DType.int64](),
        _w(s.seed_lo), _w(s.seed_hi), _w(s.stream_lo), _w(s.stream_hi),
        low, r.cast[DType.int64](), rs_integer_threshold(r).cast[DType.int64](),
        grid_dim=(_grid(n), 1, 1), block_dim=(RS_TPB, 1, 1),
    )


def rs_perm_admit(n: Int) raises:
    if n < 1 or UInt64(n) > RS_MAX_PERMUTATION:
        raise Error("ValueError: randstreams: a permutation needs 1 <= n <= 2**32, got " + String(n))


def rs_permutation_host(dst: MutPointer[Int64, MutUntrackedOrigin], n: Int, s: RandStream) raises:
    """The permutation of [0, n) of stream `s` into `dst[0 .. n)` on the host cores."""
    rs_perm_admit(n)
    var h = rs_permutation_half(UInt64(n))
    var tasks = host_predict_task_count_work(n, n * 16)
    if tasks < 1:
        tasks = 1
    var chunk = host_predict_chunk(n, tasks)
    var p = RsI64P(unsafe_from_address=Int(dst))
    var nn = UInt64(n)

    def task(t: Int) {imm p, imm n, imm nn, imm h, imm s, imm chunk}:
        for u in range(t * chunk, min((t + 1) * chunk, n)):  # this task's elements
            rs_perm_unit(p, nn, h, s, u)

    host_parallelize(task, tasks)


def rs_permutation_device(ctx: DeviceContext, dst: RsI64P, n: Int, s: RandStream) raises:
    rs_perm_admit(n)
    var h = rs_permutation_half(UInt64(n))
    ctx.enqueue_function[rs_perm_kernel](
        dst, Int64(n), Int32(h), _w(s.seed_lo), _w(s.seed_hi), _w(s.stream_lo), _w(s.stream_hi),
        grid_dim=(_grid(n), 1, 1), block_dim=(RS_TPB, 1, 1),
    )
