# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The neural-training random stream: Philox4x32-10 keyed by
(seed, stream id, element index), so every draw is a pure function of its
position and never of the launch geometry.

`core/philox.mojo` (the forest lane's, read-only here) supplies the block
function `philox4x32_10`; this file supplies the neural stream's LAYOUT:

    counter = (block_lo, block_hi, stream_id, stream_hi)   key = (seed_lo, seed_hi)
    (stream_hi: a 64-bit stream's high word; 0 where a caller gives none)

    uniform  element i reads block i // 4, word i % 4
    normal   element i reads block i // 2, words 2*(i%2) and 2*(i%2)+1
    dropout  element i reads the UNIFORM word of element i (same layout)

INTEGER-TO-FLOAT MAPPING, fixed and exact on every vendor:

    unit(x)      = Float32(x >> 8) * 2^-24            in [0, 1), exact
    unit_open(x) = Float32((x >> 8) + 1) * 2^-24      in (0, 1], exact

    uniform(lo, hi):  ftz(fma(unit, hi - lo, lo))       ONE rounding
    normal(mean, sd): u1 = unit_open(w0), u2 = unit(w1)
                      r  = ftz(sqrt(ftz(-2 * log(u1))))
                      z  = ftz(r * cos(ftz(2*pi * u2)))
                      ftz(fma(sd, z, mean))
    dropout(p, s):    keep = unit >= p ; y = keep ? ftz(x * s) : +0.0
                      backward dx = keep ? ftz(dy * s) : +0.0

`log`, `sqrt` and `cos` go through the `identical_*` seams of
`checks/numerics.mojo`, so the IDENTICAL build uses the portable
implementations and FAST uses the vendor's. The scale `s = 1 / (1 - p)`
and the span `hi - lo` are HOST float32 scalars handed in by the caller.
"""

from core.host_column import HOST_COLUMN, host_launch, launch_count
from max.gpu import block_dim, block_idx, thread_idx
from std.math import isfinite
from core.host_finite_scan import host_all_finite_f32, host_first_nonfinite_f32
from std.memory import bitcast
from max.gpu.host import DeviceContext

from core.philox import philox4x32_10
from core.philox_unit import neural_unit, NRNG_TWO_POW_M24_BITS
from checks.numerics import (
    ftz,
    identical_cos,
    identical_log,
    identical_mul,
    identical_mul_add,
    identical_sqrt,
)


comptime NRNG_TPB = 256

comptime NRNG_UNIFORM = 0
comptime NRNG_NORMAL = 1
comptime NRNG_DROPOUT_FORWARD = 2
comptime NRNG_DROPOUT_BACKWARD = 3

comptime NRNG_TWO_PI_BITS: UInt32 = 0x40C90FDB


@always_inline
def neural_block(
    seed_lo: UInt32, seed_hi: UInt32, stream_id: UInt32, block_index: UInt64, stream_hi: UInt32 = 0
) -> SIMD[DType.uint32, 4]:
    """The four words of one (seed, stream, block) cell; the stream is stream_id + 2^32 stream_hi."""
    var ctr = SIMD[DType.uint32, 4](
        UInt32(block_index & 0xFFFFFFFF),
        UInt32((block_index >> 32) & 0xFFFFFFFF),
        stream_id,
        stream_hi,
    )
    var key = SIMD[DType.uint32, 2](seed_lo, seed_hi)
    return philox4x32_10(ctr, key)


@always_inline
def neural_unit_open(x: UInt32) -> Float32:
    """`((x >> 8) + 1) * 2^-24` in (0, 1], exact; the log argument."""
    var scale = bitcast[DType.float32](NRNG_TWO_POW_M24_BITS)
    return Float32(Int(x >> 8) + 1) * scale


@always_inline
def neural_uniform_at(
    seed_lo: UInt32, seed_hi: UInt32, stream_id: UInt32, index: Int,
    lo: Float32, span: Float32,
) -> Float32:
    var words = neural_block(seed_lo, seed_hi, stream_id, UInt64(index // 4))
    var w = index - (index // 4) * 4
    var x: UInt32
    if w == 1:
        x = words[1]
    elif w == 2:
        x = words[2]
    elif w == 3:
        x = words[3]
    else:
        x = words[0]
    return ftz(identical_mul_add(neural_unit(x), ftz(span), ftz(lo)))


@always_inline
def neural_unit_at(
    seed_lo: UInt32, seed_hi: UInt32, stream_id: UInt32, index: Int, stream_hi: UInt32 = 0
) -> Float32:
    """The dropout coin of element `index`: the uniform word in [0, 1)."""
    var words = neural_block(seed_lo, seed_hi, stream_id, UInt64(index // 4), stream_hi)
    var w = index - (index // 4) * 4
    var x: UInt32
    if w == 1:
        x = words[1]
    elif w == 2:
        x = words[2]
    elif w == 3:
        x = words[3]
    else:
        x = words[0]
    return neural_unit(x)


@always_inline
def neural_normal_at(
    seed_lo: UInt32, seed_hi: UInt32, stream_id: UInt32, index: Int,
    mean: Float32, sd: Float32, stream_hi: UInt32 = 0,
) -> Float32:
    var words = neural_block(seed_lo, seed_hi, stream_id, UInt64(index // 2), stream_hi)
    var w0 = (index - (index // 2) * 2) * 2
    var x0: UInt32
    var x1: UInt32
    if w0 == 2:
        x0 = words[2]
        x1 = words[3]
    else:
        x0 = words[0]
        x1 = words[1]
    var z = neural_normal_words(x0, x1)
    return ftz(identical_mul_add(ftz(sd), z, ftz(mean)))


@always_inline
def neural_normal_words(x0: UInt32, x1: UInt32) -> Float32:
    """The standard normal of two stream words (header: Box-Muller, u1 = unit_open(x0), u2 = unit(x1)): the ONE
    body of the stream's normal, read by `neural_normal_at` and by the count samplers' rejection attempts
    (autograd/special_fn.mojo, lane scvi-2: moved out of neural_normal_at, the same operations in the same
    order)."""
    var u1 = neural_unit_open(x0)
    var u2 = neural_unit(x1)
    var l = identical_log(u1)
    var t = ftz(identical_mul(Float32(-2.0), l))
    var r = ftz(identical_sqrt(t))
    var two_pi = bitcast[DType.float32](NRNG_TWO_PI_BITS)
    var c = ftz(identical_cos(ftz(identical_mul(two_pi, u2))))
    return ftz(identical_mul(r, c))


def neural_rng_kernel(
    out_buf: MutPointer[Float32, MutAnyOrigin],
    in_buf: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    offset_in: Int32,
    seed_lo_in: Int32,
    seed_hi_in: Int32,
    stream_in: Int32,
    kind_in: Int32,
    a: Float32,
    b: Float32,
):
    neural_rng_kernel_cell(Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x), out_buf, in_buf, n_in, offset_in, seed_lo_in, seed_hi_in, stream_in, kind_in, a, b)


@always_inline
def neural_rng_kernel_cell(gid_: Int,
    out_buf: MutPointer[Float32, MutAnyOrigin],
    in_buf: MutPointer[Float32, MutAnyOrigin],
    n_in: Int32,
    offset_in: Int32,
    seed_lo_in: Int32,
    seed_hi_in: Int32,
    stream_in: Int32,
    kind_in: Int32,
    a: Float32,
    b: Float32,
):
    """One thread per element. `offset` is the element index of `out[0]`,
    so a slice of a stream equals the same elements of the whole stream.
    `a`, `b` are (lo, span) for UNIFORM, (mean, sd) for NORMAL and
    (p, scale) for the two DROPOUT arms."""
    var n = Int(n_in)
    var i = gid_
    if i >= n:
        return
    var index = Int(offset_in) + i
    var seed_lo = seed_lo_in.cast[DType.uint32]()
    var seed_hi = seed_hi_in.cast[DType.uint32]()
    var stream = stream_in.cast[DType.uint32]()
    var kind = Int(kind_in)
    if kind == NRNG_UNIFORM:
        out_buf.unsafe_store(
            i, neural_uniform_at(seed_lo, seed_hi, stream, index, a, b)
        )
        return
    if kind == NRNG_NORMAL:
        out_buf.unsafe_store(
            i, neural_normal_at(seed_lo, seed_hi, stream, index, a, b)
        )
        return
    var coin = neural_unit_at(seed_lo, seed_hi, stream, index)
    var value = Float32(0.0)
    # lane seeds: p flushed as residual_dropout's cell flushes it (training/residual_dropout_contract.mojo:64): a
    # subnormal p against a zero draw compared differently on the host and a denormal-flushing device
    if coin >= ftz(a):
        value = ftz(identical_mul(ftz(in_buf.unsafe_load(i)), ftz(b)))
    out_buf.unsafe_store(i, value)


def neural_rng_admit(
    n: Int,
    offset: Int,
    seed_lo: Int,
    seed_hi: Int,
    stream_id: Int,
    kind: Int,
    a: Float32,
    b: Float32,
) raises -> Bool:
    """The words' refusals shared by every form of the draw (host input
    pointers here, training device arrays in training/neural_rng_dev_run.mojo).
    Returns whether `kind` reads an input (the two DROPOUT arms); the input's
    finite scan is the caller's, on the side the input lives."""
    if n < 1:
        raise Error("mojolearn neural rng: n must be at least 1, got " + String(n))
    if offset < 0:
        raise Error("mojolearn neural rng: offset must be >= 0, got " + String(offset))
    if kind < NRNG_UNIFORM or kind > NRNG_DROPOUT_BACKWARD:
        raise Error("mojolearn neural rng: unknown kind " + String(kind))
    if seed_lo < 0 or seed_lo > 0xFFFFFFFF or seed_hi < 0 or seed_hi > 0xFFFFFFFF:
        raise Error("mojolearn neural rng: seed halves must be 32-bit unsigned")
    if stream_id < 0 or stream_id > 0xFFFFFFFF:
        raise Error("mojolearn neural rng: stream id must be 32-bit unsigned")
    if not isfinite(a) or not isfinite(b):
        raise Error("mojolearn neural rng: non-finite scalar parameter")
    if kind == NRNG_UNIFORM and b < Float32(0.0):
        raise Error("mojolearn neural rng: uniform span must be >= 0")
    if kind == NRNG_NORMAL and b < Float32(0.0):
        raise Error("mojolearn neural rng: normal sd must be >= 0")
    var reads_input = kind == NRNG_DROPOUT_FORWARD or kind == NRNG_DROPOUT_BACKWARD
    if reads_input:
        if a < Float32(0.0) or a >= Float32(1.0):
            raise Error("mojolearn neural rng: dropout p must be in [0, 1)")
        if b <= Float32(0.0):
            raise Error("mojolearn neural rng: dropout scale must be > 0")
    return reads_input


def neural_rng_host(
    ctx: DeviceContext,
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    in_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    offset: Int,
    seed_lo: Int,
    seed_hi: Int,
    stream_id: Int,
    kind: Int,
    a: Float32,
    b: Float32,
) raises -> Int:
    """`n` draws of `kind` into `out_ptr`, elements `offset .. offset + n`
    of stream `(seed, stream_id)`. The DROPOUT arms read `n` floats from
    `in_ptr` (x for the forward, dy for the backward); the other two never
    touch it and it may be a one-float placeholder. Returns `n`."""
    comptime if HOST_COLUMN:
        # lane r8-go-py-audit (round 8 Go SIGSEGV, 2026-12-10): the host column draws straight into the caller's
        # words with no context (`neural_rng_host_direct`); the shared process context `ctx` is never touched here
        return neural_rng_host_direct(out_ptr, in_ptr, n, offset, seed_lo, seed_hi, stream_id, kind, a, b)
    else:
        var reads_input = neural_rng_admit(n, offset, seed_lo, seed_hi, stream_id, kind, a, b)
        if reads_input:
            # parallel: the one host finite scan; the index walk runs only on a refusal
            if not host_all_finite_f32(in_ptr, n):
                raise Error(
                    "mojolearn neural rng: non-finite dropout input at "
                    + String(host_first_nonfinite_f32(in_ptr, n))
                )
        var in_n = n if reads_input else 1
        var out_buf = ctx.enqueue_create_buffer[DType.float32](n)
        var in_buf = ctx.enqueue_create_buffer[DType.float32](in_n)
        if reads_input:
            ctx.enqueue_copy(dst_buf=in_buf, src_ptr=in_ptr)
        ctx.synchronize()
        ctx.enqueue_function[neural_rng_kernel](
            out_buf.unsafe_ptr(),
            in_buf.unsafe_ptr(),
            Int32(n),
            Int32(offset),
            UInt32(seed_lo).cast[DType.int32](),
            UInt32(seed_hi).cast[DType.int32](),
            UInt32(stream_id).cast[DType.int32](),
            Int32(kind),
            a,
            b,
            grid_dim=((n + NRNG_TPB - 1) // NRNG_TPB, 1, 1),
            block_dim=(NRNG_TPB, 1, 1),
        )
        ctx.synchronize()
        ctx.enqueue_copy(dst_ptr=out_ptr, src_buf=out_buf)
        ctx.synchronize()
        _ = out_buf^
        _ = in_buf^
        return n


def neural_rng_host_direct(
    out_ptr: MutPointer[Float32, MutUntrackedOrigin],
    in_ptr: MutPointer[Float32, MutUntrackedOrigin],
    n: Int,
    offset: Int,
    seed_lo: Int,
    seed_hi: Int,
    stream_id: Int,
    kind: Int,
    a: Float32,
    b: Float32,
) raises -> Int:
    """`neural_rng_host` on the HOST column, with no DeviceContext (lane r8-go-py-audit, 2026-12-10).

    WHY. The host column's form made two context buffers, copied the input in, ran the cells on the buffers and
    copied the output back, on the ONE process-lifetime context of its slot (training/mojolearn_training_host_impl
    `neural_rng_host_into`, "MojolearnTrainingHostRngContextV1"). A Generator (MEMBER_GIL_FREE | MEMBER_STATE_LOCKED,
    lane core10) runs off the process lock under its own state's lock, and the CPU column takes no device-work lock
    (core/device_work_lock.mojo "CPU routes take nothing"), so two outside threads drawing on two Generators (round 8:
    Go's parallel member cases, csmoke_b.p3nn2b_generator `uniform(shape=4)`, SIGSEGV in mojolearn_member_call_named)
    created, copied, synchronized and freed on one context at once: the context's queue and allocator are not safe
    across threads (core/device_work_lock.mojo WHY). On the host the "device" words ARE host words, so the cells now
    read `in_ptr` and write `out_ptr` in place: nothing process-wide is touched, and two calls share nothing.

    BITS: the same cells (`neural_rng_kernel_cell`) over the same words, element by element (cell i reads input i and
    writes output i only, so an output that is its input is still correct); no bit moves. COST: two buffer
    allocations, two copies and three synchronizations per draw are gone; the one host split is as before."""
    var reads_input = neural_rng_admit(n, offset, seed_lo, seed_hi, stream_id, kind, a, b)
    if reads_input:
        # parallel: the one host finite scan; the index walk runs only on a refusal
        if not host_all_finite_f32(in_ptr, n):
            raise Error(
                "mojolearn neural rng: non-finite dropout input at "
                + String(host_first_nonfinite_f32(in_ptr, n))
            )
    var _l1_a0 = out_ptr.unsafe_origin_cast[MutAnyOrigin]()
    var _l1_a1 = in_ptr.unsafe_origin_cast[MutAnyOrigin]()
    var _l1_a2 = Int32(n)
    var _l1_a3 = Int32(offset)
    var _l1_a4 = UInt32(seed_lo).cast[DType.int32]()
    var _l1_a5 = UInt32(seed_hi).cast[DType.int32]()
    var _l1_a6 = UInt32(stream_id).cast[DType.int32]()
    var _l1_a7 = Int32(kind)
    var _l1_a8 = a
    var _l1_a9 = b

    def _launch_1(gid_: Int) {imm _l1_a0, imm _l1_a1, imm _l1_a2, imm _l1_a3, imm _l1_a4, imm _l1_a5, imm _l1_a6, imm _l1_a7, imm _l1_a8, imm _l1_a9}:
        neural_rng_kernel_cell(gid_, _l1_a0, _l1_a1, _l1_a2, _l1_a3, _l1_a4, _l1_a5, _l1_a6, _l1_a7, _l1_a8, _l1_a9)

    # (lane w944a: it stated 0) a word: a generator's block, and for a normal a logarithm, a root and a cosine
    host_launch(_launch_1, launch_count(((n + NRNG_TPB - 1) // NRNG_TPB, 1, 1), (NRNG_TPB, 1, 1)), 200)
    return n
