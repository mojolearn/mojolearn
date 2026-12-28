# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BINARY MORPHOLOGY'S PROGRAMS ON THE DEVICE (lane w753a, 2026-12-23): image/ndi_binary.mojo's programs over uint8
buffers, each pass one launch with one thread per output element, the window's body `ndi_binary_point` (the host
column's). One upload an input, one of the program's words, the passes, one download; the host reads two flag words every
NDI_SETTLE_STEPS steps of a window that repeats until nothing changes. The kind of a window and whether it has a mask are
the launch's own kernel."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.member_dtypes import MEMBER_U8
from core.neural_context import process_ctx
from core.transfer import transfer_download_list, transfer_upload_list
from image.ndi_binary import (
    NDI_BINARY_ANY, NDI_BINARY_NOT, NDI_BINARY_ONES, NDI_BINARY_WITHOUT, NDI_SETTLE_STEPS, NDI_UNSETTLED, NdiU8Ptr,
    ndi_binary_blend, ndi_binary_point,
)
from image.ndi_device import _gid, _grid, ndi_buffer
from image.ndi_program import NDI_PASS_BLEND, NDI_PASS_SETTLE, NdiPass, NdiProgram
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, img_stays, img_there, img_up


def ndi_binary_truth_kernel(src: ImgF32Ptr, dst: NdiU8Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = UInt8(1) if src[unsafe_offset=t] != Float32(0) else UInt8(0)


def ndi_binary_kernel[ANY: Bool](src: NdiU8Ptr, dst: NdiU8Ptr, g: ImgI32Ptr, rank: Int32, m: Int32, border: Int32,
                                 n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_binary_point[ANY](src, g, Int(rank), Int(m), UInt8(1) if border != 0 else UInt8(0), t)


def ndi_binary_masked_kernel[ANY: Bool](src: NdiU8Ptr, dst: NdiU8Ptr, mask: NdiU8Ptr, g: ImgI32Ptr, rank: Int32,
                                        m: Int32, border: Int32, n: Int32):
    """Where the mask is 0 the element keeps its word."""
    var t = _gid()
    if t < Int(n):
        if mask[unsafe_offset=t] == UInt8(0):
            dst[unsafe_offset=t] = src[unsafe_offset=t]
        else:
            dst[unsafe_offset=t] = ndi_binary_point[ANY](src, g, Int(rank), Int(m), UInt8(1) if border != 0 else UInt8(0), t)


def ndi_binary_blend_kernel[KIND: Int](a: NdiU8Ptr, b: NdiU8Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        a[unsafe_offset=t] = ndi_binary_blend[KIND](a[unsafe_offset=t], b[unsafe_offset=t])


def ndi_change_kernel[T: DType](a: MutPointer[Scalar[T], MutAnyOrigin], b: MutPointer[Scalar[T], MutAnyOrigin],
                                flag: ImgI32Ptr, n: Int32):
    """flag[0] = 1 when an element differs (every writer stores the same word)."""
    var t = _gid()
    if t < Int(n) and a[unsafe_offset=t] != b[unsafe_offset=t]:
        flag[unsafe_offset=0] = Int32(1)


def _window[ANY: Bool](ctx: DeviceContext, held: List[DeviceBuffer[DType.uint8]], p: NdiPass, src: Int, dst: Int,
                       g: ImgI32Ptr, rank: Int, border: Int32, n: Int) raises:
    if p.mask >= 0:
        ctx.enqueue_function[ndi_binary_masked_kernel[ANY]](
            ndi_buffer(held, src), ndi_buffer(held, dst), ndi_buffer(held, p.mask), g.unsafe_offset(p.words), Int32(rank),
            Int32(p.size), border, Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
    else:
        ctx.enqueue_function[ndi_binary_kernel[ANY]](
            ndi_buffer(held, src), ndi_buffer(held, dst), g.unsafe_offset(p.words), Int32(rank), Int32(p.size), border, Int32(n),
            grid_dim=_grid(n), block_dim=IMG_TPB)


def _blend[KIND: Int](ctx: DeviceContext, held: List[DeviceBuffer[DType.uint8]], p: NdiPass, n: Int) raises:
    ctx.enqueue_function[ndi_binary_blend_kernel[KIND]](
        ndi_buffer(held, p.dst), ndi_buffer(held, p.src), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)


def _step(ctx: DeviceContext, held: List[DeviceBuffer[DType.uint8]], p: NdiPass, src: Int, dst: Int, g: ImgI32Ptr,
          rank: Int, border: Int32, n: Int) raises:
    if p.kind == NDI_BINARY_ANY:
        _window[True](ctx, held, p, src, dst, g, rank, border, n)
    else:
        _window[False](ctx, held, p, src, dst, g, rank, border, n)


def _settle(ctx: DeviceContext, mut held: List[DeviceBuffer[DType.uint8]], p: NdiPass, g: ImgI32Ptr, rank: Int,
            border: Int32, n: Int) raises:
    """The window of `p` from its src to its dst and back until a step changes no word; both buffers hold the answer
    then. A window that may cycle (p.lead 1) is compared with an earlier image too, kept anew after 1, 2, 4 ... reads:
    meeting it again proves a cycle (Brent), which is refused."""
    var flag = ctx.enqueue_create_buffer[DType.int32](2)
    var seen = len(held)
    if p.lead != 0:
        held.append(ctx.enqueue_create_buffer[DType.uint8](n))
        ctx.enqueue_copy(dst_buf=held[seen], src_buf=held[p.src])
    var reads = 0
    var renew = 1
    while True:  # driver-loop: over the steps, until one changes nothing
        ctx.enqueue_memset(flag, Int32(0))
        for k in range(NDI_SETTLE_STEPS):  # driver-loop: over the steps between two reads of the flags
            if k % 2 == 0:
                _step(ctx, held, p, p.src, p.dst, g, rank, border, n)
            else:
                _step(ctx, held, p, p.dst, p.src, g, rank, border, n)
        ctx.enqueue_function[ndi_change_kernel[DType.uint8]](
            ndi_buffer(held, p.src), ndi_buffer(held, p.dst), flag.unsafe_ptr(), Int32(n), grid_dim=_grid(n),
            block_dim=IMG_TPB)
        if p.lead != 0:
            ctx.enqueue_function[ndi_change_kernel[DType.uint8]](
                ndi_buffer(held, p.src), ndi_buffer(held, seen), flag.unsafe_ptr().unsafe_offset(1), Int32(n), grid_dim=_grid(n),
                block_dim=IMG_TPB)
        var changed = transfer_download_list[DType.int32](ctx, flag, 2)
        if changed[0] == 0:
            break
        if p.lead != 0:
            if changed[1] == 0:
                raise Error(NDI_UNSETTLED)
            reads += 1
            if reads == renew:
                ctx.enqueue_copy(dst_buf=held[seen], src_buf=held[p.src])
                reads = 0
                renew *= 2
    if p.lead != 0:
        _ = held.pop()  # nothing queued reads it: the flags' download waited for every launch above
    _ = flag^


def ndi_run_binary_device(srcs: List[Int], program: NdiProgram, dst: Int, lent: Int = 0, stays: Bool = False) raises:
    """The program over the truths of the float32 arrays at `srcs` (its input buffers); its answer as program.n uint8
    0 / 1 at `dst`. Lane w912: bit k of `lent`: srcs[k] is device memory; `stays`: `dst` is."""
    var n = program.n
    var rank = len(program.dims)
    var border = Int32(1) if program.cval != Float32(0) else Int32(0)
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var given = List[DeviceBuffer[DType.float32]](capacity=len(srcs))
    var held = List[DeviceBuffer[DType.uint8]](capacity=program.buffers + 1)
    for k in range(len(srcs)):  # driver-loop: over the call's input arrays (one or two)
        given.append(img_up(ctx, srcs[k], n, img_there(lent, k)))
        held.append(ctx.enqueue_create_buffer[DType.uint8](n))
        ctx.enqueue_function[ndi_binary_truth_kernel](
            ndi_buffer(given, k), ndi_buffer(held, k), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
    for _ in range(len(srcs), program.buffers):  # driver-loop: over the program's work buffers (two)
        held.append(ctx.enqueue_create_buffer[DType.uint8](n))
    var words = len(program.words)
    var g = transfer_upload_list[DType.int32](ctx, program.words, words, max(words, 1))
    var gp: ImgI32Ptr = g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for k in range(len(program.passes)):  # driver-loop: over the program's passes
        var p = program.passes[k]
        if p.what == NDI_PASS_SETTLE:
            _settle(ctx, held, p, gp, rank, border, n)
        elif p.what == NDI_PASS_BLEND:
            if p.kind == NDI_BINARY_WITHOUT:
                _blend[NDI_BINARY_WITHOUT](ctx, held, p, n)
            elif p.kind == NDI_BINARY_NOT:
                _blend[NDI_BINARY_NOT](ctx, held, p, n)
            else:
                _blend[NDI_BINARY_ONES](ctx, held, p, n)
        else:
            _step(ctx, held, p, p.src, p.dst, gp, rank, border, n)
    if stays:
        img_stays[DType.uint8](ctx, held[program.answer], dst, n, MEMBER_U8)
    else:
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst),
                         src_buf=held[program.answer])
        ctx.synchronize()
    _ = g^
    _ = held^
    _ = given^
