# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW FILTERS ON THE DEVICE (lane w753, 2026-12-23): a program of image/ndi_program.mojo, each pass one launch
with one thread per output element running a body of image/ndi_body.mojo (the bodies the host column runs). One upload
of the input, one of the program's words, the passes, one download; no host step over elements. A pass' kind is chosen
once per launch at compile time, its boundary mode is a launch word."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.hostptr import f32_ptr
from core.neural_context import process_ctx
from core.transfer import transfer_download_f32_into, transfer_upload_list, transfer_upload_ptr
from image.ndi_body import (
    NDI_BLEND_ADD, NDI_BLEND_ADD_SQUARE, NDI_BLEND_COPY, NDI_BLEND_FROM, NDI_BLEND_LESS, NDI_BLEND_ROOT,
    NDI_BLEND_SQUARE, NDI_LINE_EVEN, NDI_LINE_MAX, NDI_LINE_MEAN, NDI_LINE_MIN, NDI_LINE_ODD, NDI_LINE_TAPS,
    NDI_WINDOW_MAX, NDI_WINDOW_MIN, NDI_WINDOW_RANK_FEW, NDI_WINDOW_RANK_MANY, NDI_WINDOW_SUM, ndi_blend_point,
    ndi_line_point, ndi_window_point,
)
from image.ndi_program import NDI_PASS_LINE, NDI_PASS_WINDOW, NdiPass, NdiProgram
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, _IMG_POOL


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return max((n + IMG_TPB - 1) // IMG_TPB, 1)


def ndi_line_kernel[KIND: Int](src: ImgF32Ptr, dst: ImgF32Ptr, w: ImgF32Ptr, size: Int32, lead: Int32, stride: Int32,
                               span: Int32, fmode: Int32, cval: Float32, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[t] = ndi_line_point[KIND](src, w, Int(size), Int(lead), Int(stride), Int(span), Int(fmode), cval, t)


def ndi_window_kernel[KIND: Int](src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr, rank: Int32, m: Int32,
                                 pick: Int32, fmode: Int32, cval: Float32, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[t] = ndi_window_point[KIND](src, g, v, Int(rank), Int(m), Int(pick), Int(fmode), cval, t)


def ndi_blend_kernel[KIND: Int](a: ImgF32Ptr, b: ImgF32Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        a[t] = ndi_blend_point[KIND](a[t], b[t])


def _line[KIND: Int](ctx: DeviceContext, p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, w: ImgF32Ptr, cval: Float32,
                     n: Int) raises:
    ctx.enqueue_function[ndi_line_kernel[KIND]](
        src, dst, w + p.values, Int32(p.size), Int32(p.lead), Int32(p.stride), Int32(p.span), Int32(p.fmode), cval,
        Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)


def _window[KIND: Int](ctx: DeviceContext, p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr,
                       rank: Int, cval: Float32, n: Int) raises:
    ctx.enqueue_function[ndi_window_kernel[KIND]](
        src, dst, g + p.words, v + p.values, Int32(rank), Int32(p.size), Int32(p.lead), Int32(p.fmode), cval, Int32(n),
        grid_dim=_grid(n), block_dim=IMG_TPB)


def _blend[KIND: Int](ctx: DeviceContext, a: ImgF32Ptr, b: ImgF32Ptr, n: Int) raises:
    ctx.enqueue_function[ndi_blend_kernel[KIND]](a, b, Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)


def ndi_pass_device(ctx: DeviceContext, p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr,
                    rank: Int, cval: Float32, n: Int) raises:
    """One pass, queued: the kind picks its kernel once."""
    if p.what == NDI_PASS_LINE:
        if p.kind == NDI_LINE_TAPS:
            _line[NDI_LINE_TAPS](ctx, p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_EVEN:
            _line[NDI_LINE_EVEN](ctx, p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_ODD:
            _line[NDI_LINE_ODD](ctx, p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_MEAN:
            _line[NDI_LINE_MEAN](ctx, p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_MIN:
            _line[NDI_LINE_MIN](ctx, p, src, dst, v, cval, n)
        else:
            _line[NDI_LINE_MAX](ctx, p, src, dst, v, cval, n)
    elif p.what == NDI_PASS_WINDOW:
        if p.kind == NDI_WINDOW_SUM:
            _window[NDI_WINDOW_SUM](ctx, p, src, dst, g, v, rank, cval, n)
        elif p.kind == NDI_WINDOW_MIN:
            _window[NDI_WINDOW_MIN](ctx, p, src, dst, g, v, rank, cval, n)
        elif p.kind == NDI_WINDOW_MAX:
            _window[NDI_WINDOW_MAX](ctx, p, src, dst, g, v, rank, cval, n)
        elif p.kind == NDI_WINDOW_RANK_FEW:
            _window[NDI_WINDOW_RANK_FEW](ctx, p, src, dst, g, v, rank, cval, n)
        else:
            _window[NDI_WINDOW_RANK_MANY](ctx, p, src, dst, g, v, rank, cval, n)
    else:
        if p.kind == NDI_BLEND_COPY:
            _blend[NDI_BLEND_COPY](ctx, dst, src, n)
        elif p.kind == NDI_BLEND_ADD:
            _blend[NDI_BLEND_ADD](ctx, dst, src, n)
        elif p.kind == NDI_BLEND_LESS:
            _blend[NDI_BLEND_LESS](ctx, dst, src, n)
        elif p.kind == NDI_BLEND_FROM:
            _blend[NDI_BLEND_FROM](ctx, dst, src, n)
        elif p.kind == NDI_BLEND_SQUARE:
            _blend[NDI_BLEND_SQUARE](ctx, dst, src, n)
        elif p.kind == NDI_BLEND_ADD_SQUARE:
            _blend[NDI_BLEND_ADD_SQUARE](ctx, dst, src, n)
        else:
            _blend[NDI_BLEND_ROOT](ctx, dst, src, n)


@always_inline
def ndi_buffer(held: List[DeviceBuffer[DType.float32]], k: Int) -> ImgF32Ptr:
    """Buffer k as a launch argument (recast: two of one list's buffers in one launch read as aliased otherwise)."""
    return held[k].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def ndi_run_device(src: Int, program: NdiProgram, dst: Int) raises:
    """The program over the float32 array at `src` into `dst` (program.n words each)."""
    var n = program.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var held = List[DeviceBuffer[DType.float32]](capacity=program.buffers)
    held.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(src), n, n))
    for _ in range(1, program.buffers):  # driver-loop: over the program's work buffers (at most four)
        held.append(ctx.enqueue_create_buffer[DType.float32](n))
    var words = len(program.words)
    var values = len(program.values)
    var g = transfer_upload_list[DType.int32](ctx, program.words, words, max(words, 1))
    var v = transfer_upload_list[DType.float32](ctx, program.values, values, max(values, 1))
    var gp: ImgI32Ptr = g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var vp: ImgF32Ptr = v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for k in range(len(program.passes)):  # driver-loop: over the program's passes
        var p = program.passes[k]
        ndi_pass_device(ctx, p, ndi_buffer(held, p.src), ndi_buffer(held, p.dst), gp, vp, len(program.dims),
                        program.cval, n)
    transfer_download_f32_into[_IMG_POOL](ctx, held[program.answer], n, f32_ptr(dst))
    _ = v^
    _ = g^
    _ = held^
