# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The astro family on the device (lane nf-orbit, 2026-12-01): every operation of the table "mojolearn.astro.v1" is
ONE launch of `astro_kernel[WHICH]`, one thread per item (a rotation, a point, a pair of points, an orbit, a body of
an ensemble), the body astro/items.mojo `astro_item[WHICH]`, the same body the host column runs.

One upload of each input slot and of the call's words, the launch, one download of each output slot, one
synchronize: no host step between them. A propagated body keeps its solver state in its own span of a device
workspace the launch sizes (ASTRO_WS words per body: the pkpd pattern, pkpd/pkpd_device_run.mojo), never in a large
per-thread frame (AGENTS.md: CUDA reserves a kernel's frame for every device thread).
"""
from std.math import ceildiv
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from core.neural_context import process_ctx
from astro.math import FPtr, IPtr
from astro.plan import (
    ASTRO_OPERATIONS, ASTRO_SLOTS, W_N, W_NIN, W_NOUT, W_NSCR, W_CNT, W_LEN, F_LEN,
)
from astro.items import astro_item

#: Threads per block. A propagated body's thread carries the solver's scalars and its stage loop in registers; a
#: small block keeps occupancy from collapsing on the register-heavy integrators (pkpd's reasoning, every vendor).
comptime ASTRO_TPB = 64

#: This binding's ONE process-lifetime DeviceContext (core/neural_context.mojo): a context per call exhausts Metal
#: command queues.
comptime ASTRO_CTX_SLOT = ("MojolearnAstroContextIdenticalV1" if GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
                           else "MojolearnAstroContextFastV1")


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


def astro_kernel[WHICH: Int](p0: FPtr, p1: FPtr, p2: FPtr, p3: FPtr, p4: FPtr, p5: FPtr, p6: FPtr, p7: FPtr,
                             p8: FPtr, iw: IPtr, fw: FPtr, n_in: Int32):
    var i = _gid()
    if i >= Int(n_in):
        return
    astro_item[WHICH](p0, p1, p2, p3, p4, p5, p6, p7, p8, iw, fw, i)


@always_inline
def _fptr(address: Int) -> FPtr:
    return MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address).unsafe_origin_cast[MutAnyOrigin]()


def _slot(ctx: DeviceContext, s: Int, a: List[Int], p: List[Int]) raises -> DeviceBuffer[DType.float32]:
    """Slot s on the device: an input uploaded, an output or the scratch slot allocated, an unused slot one word."""
    var nin = p[W_NIN]
    var nout = p[W_NOUT]
    if s < nin:
        var cnt = p[W_CNT + s]
        var buf = ctx.enqueue_create_buffer[DType.float32](cnt)
        ctx.enqueue_copy(dst_buf=buf, src_ptr=_fptr(a[s]))
        return buf^
    if s < nin + nout or (s == nin + nout and p[W_NSCR] > 0):
        return ctx.enqueue_create_buffer[DType.float32](p[W_CNT + s])
    return ctx.enqueue_create_buffer[DType.float32](1)


def _download(ctx: DeviceContext, buf: DeviceBuffer[DType.float32], s: Int, a: List[Int], p: List[Int]) raises:
    """Enqueue the copy of output slot s into the caller's array (nothing for any other slot)."""
    var nin = p[W_NIN]
    if s >= nin and s < nin + p[W_NOUT]:
        ctx.enqueue_copy(dst_ptr=_fptr(a[s]), src_buf=buf)


def _run_device[WHICH: Int](a: List[Int], p: List[Int], f: List[Float64]) raises:
    var n = p[W_N]
    var ctx = process_ctx[ASTRO_CTX_SLOT]()
    var iwords = List[Int32](length=W_LEN, fill=Int32(0))
    for k in range(W_LEN):  # small-loop(W_LEN words of the call)
        iwords[k] = Int32(p[k])
    var fwords = List[Float32](length=F_LEN, fill=Float32(0))
    for k in range(F_LEN):  # small-loop(F_LEN words of the call)
        fwords[k] = Float32(f[k])
    var ib = ctx.enqueue_create_buffer[DType.int32](W_LEN)
    ctx.enqueue_copy(dst_buf=ib, src_ptr=MutPointer[Int32, MutUntrackedOrigin](
        unsafe_from_address=Int(iwords.unsafe_ptr())).unsafe_origin_cast[MutAnyOrigin]())
    var fb = ctx.enqueue_create_buffer[DType.float32](F_LEN)
    ctx.enqueue_copy(dst_buf=fb, src_ptr=_fptr(Int(fwords.unsafe_ptr())))
    var b0 = _slot(ctx, 0, a, p)
    var b1 = _slot(ctx, 1, a, p)
    var b2 = _slot(ctx, 2, a, p)
    var b3 = _slot(ctx, 3, a, p)
    var b4 = _slot(ctx, 4, a, p)
    var b5 = _slot(ctx, 5, a, p)
    var b6 = _slot(ctx, 6, a, p)
    var b7 = _slot(ctx, 7, a, p)
    var b8 = _slot(ctx, 8, a, p)
    ctx.enqueue_function[astro_kernel[WHICH]](
        b0.unsafe_ptr(), b1.unsafe_ptr(), b2.unsafe_ptr(), b3.unsafe_ptr(), b4.unsafe_ptr(), b5.unsafe_ptr(),
        b6.unsafe_ptr(), b7.unsafe_ptr(), b8.unsafe_ptr(), ib.unsafe_ptr(), fb.unsafe_ptr(), Int32(n),
        grid_dim=ceildiv(n, ASTRO_TPB), block_dim=ASTRO_TPB,
    )
    _download(ctx, b0, 0, a, p)
    _download(ctx, b1, 1, a, p)
    _download(ctx, b2, 2, a, p)
    _download(ctx, b3, 3, a, p)
    _download(ctx, b4, 4, a, p)
    _download(ctx, b5, 5, a, p)
    _download(ctx, b6, 6, a, p)
    _download(ctx, b7, 7, a, p)
    _download(ctx, b8, 8, a, p)
    ctx.synchronize()
    # every buffer and both host word lists are read by the queued copies and the launch above: named past the drain
    _ = b0^
    _ = b1^
    _ = b2^
    _ = b3^
    _ = b4^
    _ = b5^
    _ = b6^
    _ = b7^
    _ = b8^
    _ = ib^
    _ = fb^
    _ = len(iwords)
    _ = len(fwords)


def astro_run_device(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises:
    """Operation `op` (1..ASTRO_OPERATIONS - 1, checked by the table) on the device."""
    comptime for w in range(1, ASTRO_OPERATIONS):
        if op == w:
            _run_device[w](a, p, f)
            return
    raise Error("astro native ABI: unknown operation " + String(op))
