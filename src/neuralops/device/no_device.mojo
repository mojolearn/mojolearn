# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The neural-operator family on the device (lane nf-neural-ops, 2026-12-01); the arithmetic is
neuralops/no_body.mojo's, the host column is neuralops/host/no_host.mojo (the same steps, the same body, the same
words).

ONE UPLOAD, ONE DOWNLOAD. The program's inputs (the caller's arrays and the graph views the plan made) go up once;
every step runs on the device, ONE launch of `no_step_kernel` over all of its elements (one thread per element:
an output word, a node and head, an edge); the outputs come down once, at the end. The host does no arithmetic on
values between the upload and the download: every coefficient a step reads was made by the plan before the upload.
The loop over the steps is the program's driver loop. The FFT steps run the FFT family's device pass
(x_fft/device/fft_device.mojo `fft_device_pass`) on this binding's context; its kept tables live in that family's
process store (a SharedSlot found by name: a table made on another context is a miss and is made again).
"""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext
from core.hostptr import f32_ptr, i32_ptr
from core.device_lent import device_view, publish_words
from core.member_dtypes import MEMBER_F32
from core.neural_context import process_ctx
from core.science_ctx_slots import NEURALOPS_CTX_SLOT
from core.session_queue import on_session_queue
from core.transfer import transfer_upload_ptr, transfer_download_f32_into
from x_fft.fft_plan import FftPass
from x_fft.device.fft_device import fft_device_pass
from neuralops.no_body import (
    NoPtr, NoIPtr, no_step_point, no_count, NO_ZERO, NO_FFT, NO_FFT_FORWARD, NO_FFT_INVERSE,
)
from neuralops.no_plan import NoProgram, NO_BUF_INPUT, NO_BUF_OUTPUT, NO_BUF_INPUT_THERE, NO_BUF_OUTPUT_THERE

#: Threads per block of every step launch.
comptime NO_TPB = 256

#: This binding's process DeviceContext slot (one per tier, as every binding names its own).
comptime _NO_DEVCTX_SLOT = NEURALOPS_CTX_SLOT

#: The staging pool of the downloads.
comptime _NO_POOL = "MojolearnXNeuralopsDownloadV1"


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(total: Int) -> Int:
    return (total + NO_TPB - 1) // NO_TPB


def no_step_kernel(op: Int32, p0: NoPtr, p1: NoPtr, p2: NoPtr, p3: NoPtr, p4: NoPtr, q0: NoIPtr, q1: NoIPtr,
                   q2: NoIPtr, q3: NoIPtr, n0: Int32, n1: Int32, n2: Int32, n3: Int32, n4: Int32, n5: Int32,
                   n6: Int32, n7: Int32, c0: Float32, c1: Float32, total: Int32):
    """Element `gid` of one step: neuralops/no_body.mojo `no_step_point`, the host's body."""
    var i = _gid()
    if i >= Int(total):
        return
    no_step_point(Int(op), i, p0, p1, p2, p3, p4, q0, q1, q2, q3, Int(n0), Int(n1), Int(n2), Int(n3), Int(n4),
                  Int(n5), Int(n6), Int(n7), c0, c1)


@always_inline
def _p(mut buf: DeviceBuffer[DType.float32]) -> NoPtr:
    """The kernel pointer of a buffer the caller holds (AGENTS.md part 6: never from a temporary)."""
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


@always_inline
def _q(mut buf: DeviceBuffer[DType.int32]) -> NoIPtr:
    return buf.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()


def _launch(ctx: DeviceContext, op: Int, p0: NoPtr, p1: NoPtr, p2: NoPtr, p3: NoPtr, p4: NoPtr, q0: NoIPtr,
            q1: NoIPtr, q2: NoIPtr, q3: NoIPtr, n: List[Int], c0: Float32, c1: Float32, total: Int) raises:
    if total <= 0:
        return
    ctx.enqueue_function[no_step_kernel](
        Int32(op), p0, p1, p2, p3, p4, q0, q1, q2, q3, Int32(n[0]), Int32(n[1]), Int32(n[2]), Int32(n[3]),
        Int32(n[4]), Int32(n[5]), Int32(n[6]), Int32(n[7]), c0, c1, Int32(total),
        grid_dim=(_grid(total), 1, 1), block_dim=(NO_TPB, 1, 1),
    )


def _fft_pass(kind: Int, axis: Int, length: Int) -> FftPass:
    """neuralops/host/no_host.mojo `_fft_pass`: the same pass, the same scale word."""
    var inverse = kind != NO_FFT_FORWARD
    var scale = Float32(1)
    var scaled = False
    if kind == NO_FFT_INVERSE and length > 1:
        scale = Float32(Float64(1) / Float64(length))
        scaled = True
    return FftPass(axis, length, length, inverse, False, scale, scaled)


def _device_fft(ctx: DeviceContext, src: NoPtr, tmp: NoPtr, dst: NoPtr, lines: Int, length: Int, kind: Int,
                rows: Int, alone: Bool, mut hold: List[DeviceBuffer[DType.float32]]) raises:
    """neuralops/host/no_host.mojo `_host_fft` on the device: the same passes in the same order."""
    if rows == 0:
        var dims: List[Int] = [lines, length]
        fft_device_pass(ctx, src, False, dims, _fft_pass(kind, 1, length), False, False, False, dst, hold)
        return
    var dims2: List[Int] = [lines, rows, length]
    if alone:
        fft_device_pass(ctx, src, False, dims2, _fft_pass(kind, 1, rows), False, False, False, dst, hold)
        return
    fft_device_pass(ctx, src, False, dims2, _fft_pass(kind, 2, length), False, False, False, tmp, hold)
    fft_device_pass(ctx, tmp, False, dims2, _fft_pass(kind, 1, rows), False, False, False, dst, hold)


def no_run_device(p: NoProgram) raises:
    """RUN on the device: the uploads, one launch per step, the downloads of the outputs. A buffer whose kind says it lies
    on the device (no_plan.mojo NO_BUF_INPUT_THERE / NO_BUF_OUTPUT_THERE) crosses nothing."""
    comptime assert on_session_queue(_NO_DEVCTX_SLOT), "core/session_queue.mojo lists core/science_ctx_slots.mojo"
    var ctx = process_ctx[_NO_DEVCTX_SLOT]()
    var nf = len(p.f_len)
    var ni = len(p.i_len)
    var zero_n: List[Int] = [0, 0, 0, 0, 0, 0, 0, 0]
    var fb = List[DeviceBuffer[DType.float32]]()
    for b in range(nf):  # driver-loop: over the program's buffers
        if p.f_kind[b] == NO_BUF_INPUT:
            fb.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(p.f_addr[b]), p.f_len[b], p.f_len[b]))
        elif p.f_kind[b] >= NO_BUF_INPUT_THERE:  # an input or an output that lies on the device
            fb.append(device_view[DType.float32](ctx, p.f_addr[b], p.f_len[b]))
        else:
            fb.append(ctx.enqueue_create_buffer[DType.float32](p.f_len[b]))
    # the slot an unused argument points at (never read)
    fb.append(ctx.enqueue_create_buffer[DType.float32](1))
    var ib = List[DeviceBuffer[DType.int32]]()
    for b in range(ni):  # driver-loop: over the program's int buffers
        if p.i_kind[b] == NO_BUF_INPUT:
            ib.append(transfer_upload_ptr[DType.int32](ctx, i32_ptr(p.i_addr[b]), p.i_len[b], p.i_len[b]))
        else:
            var made = ctx.enqueue_create_buffer[DType.int32](p.i_len[b])
            ctx.enqueue_memset(made, Int32(0))
            ib.append(made^)
    ib.append(ctx.enqueue_create_buffer[DType.int32](1))
    var dummy_f = nf
    var dummy_i = ni
    # scratch and outputs start at zero (the host column's fill), one launch each
    for b in range(nf):  # driver-loop: over the program's buffers
        if p.f_kind[b] != NO_BUF_INPUT and p.f_kind[b] != NO_BUF_INPUT_THERE:
            var z = _p(fb[b])
            var qd = _q(ib[dummy_i])
            _launch(ctx, NO_ZERO, z, z, z, z, z, qd, qd, qd, qd, zero_n, Float32(0), Float32(0), p.f_len[b])
    var hold = List[DeviceBuffer[DType.float32]]()
    # audit-e-neural: the step's slot and size lists made once a run and refilled a step (they were three heap
    # lists a step)
    var ids = List[Int](length=5, fill=0)
    var iq = List[Int](length=4, fill=0)
    var n = List[Int](length=8, fill=0)
    for s in range(p.step_count()):  # driver-loop: over the program's steps (step s + 1 reads step s)
        var op = p.step_word(s, 0)
        for k in range(5):  # driver-loop: over the step's buffer slots
            var b = p.step_word(s, 1 + k)
            ids[k] = b if b >= 0 else dummy_f
        for k in range(4):  # driver-loop: over the step's int buffer slots
            var b = p.step_word(s, 6 + k)
            iq[k] = b if b >= 0 else dummy_i
        for k in range(8):  # driver-loop: over the step's size words
            n[k] = p.step_word(s, 10 + k)
        # each pointer from its own buffer, one statement each (never a conditional expression between two device
        # pointers: it reads zeros on Metal, pde/device/pde_device.mojo)
        var f0 = _p(fb[ids[0]])
        var f1 = _p(fb[ids[1]])
        var f2 = _p(fb[ids[2]])
        var f3 = _p(fb[ids[3]])
        var f4 = _p(fb[ids[4]])
        var g0 = _q(ib[iq[0]])
        var g1 = _q(ib[iq[1]])
        var g2 = _q(ib[iq[2]])
        var g3 = _q(ib[iq[3]])
        if op == NO_FFT:
            _device_fft(ctx, f0, f1, f2, n[0], n[1], n[2], n[3], n[4] == 1, hold)
            continue
        var count = no_count(op, n[0], n[1], n[2], n[3], n[4], n[5], n[6])
        _launch(ctx, op, f0, f1, f2, f3, f4, g0, g1, g2, g3, n, p.step_coef(s, 18), p.step_coef(s, 19), count)
    for b in range(nf):  # driver-loop: over the program's buffers; the outputs come down once
        if p.f_kind[b] == NO_BUF_OUTPUT:
            transfer_download_f32_into[_NO_POOL](ctx, fb[b], p.f_len[b], f32_ptr(p.f_addr[b]))  # waits inside
        elif p.f_kind[b] == NO_BUF_OUTPUT_THERE:
            publish_words(ctx, p.f_addr[b], p.f_len[b], MEMBER_F32)
    ctx.synchronize()
    _ = hold^
    _ = fb^
    _ = ib^
