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
from core.transfer import (
    transfer_download_f32_into, transfer_download_list, transfer_upload_list, transfer_upload_ptr,
)
from image.ndi_body import (
    NDI_BLEND_ADD, NDI_BLEND_ADD_SQUARE, NDI_BLEND_COPY, NDI_BLEND_FROM, NDI_BLEND_LESS, NDI_BLEND_ROOT,
    NDI_BLEND_SQUARE, NDI_BLEND_WITHOUT, NDI_LINE_EVEN, NDI_LINE_MAX, NDI_LINE_MEAN, NDI_LINE_MIN, NDI_LINE_ODD,
    NDI_LINE_TAPS, NDI_WINDOW_ALL, NDI_WINDOW_ANY, NDI_WINDOW_MAX, NDI_WINDOW_MIN, NDI_WINDOW_RANK_FEW, NDI_WINDOW_RANK_MANY, NDI_WINDOW_SUM, ndi_blend_point,
    ndi_line_point, ndi_window_point,
)
from image.ndi_fourier import NDI_FOURIER_SHIFT, NdiFourier, NdiU64Ptr, ndi_fourier_point
from image.ndi_program import (
    NDI_PASS_KEEP, NDI_PASS_LINE, NDI_PASS_SETTLE, NDI_PASS_WINDOW, NDI_SETTLE_STEPS, NDI_UNSETTLED, NdiPass, NdiProgram,
)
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
        elif p.kind == NDI_WINDOW_ALL:
            _window[NDI_WINDOW_ALL](ctx, p, src, dst, g, v, rank, cval, n)
        elif p.kind == NDI_WINDOW_ANY:
            _window[NDI_WINDOW_ANY](ctx, p, src, dst, g, v, rank, cval, n)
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
        elif p.kind == NDI_BLEND_WITHOUT:
            _blend[NDI_BLEND_WITHOUT](ctx, dst, src, n)
        else:
            _blend[NDI_BLEND_ROOT](ctx, dst, src, n)


def ndi_fourier_kernel[KIND: Int](src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, steps: NdiU64Ptr, rank: Int32,
                                  pairs: Int32, n: Int32):
    var t = _gid()
    if t < Int(n):
        ndi_fourier_point[KIND](src, dst, g, steps, Int(rank), pairs != 0, t)


def ndi_fourier_device[KIND: Int](src: Int, f: NdiFourier, dst: Int) raises:
    """A Fourier filter over the float32 words (pairs of them for a complex transform) at `src` into `dst`: one thread an
    element."""
    var n_in = 2 * f.n if f.pairs else f.n
    var n_out = 2 * f.n if (f.pairs or KIND == NDI_FOURIER_SHIFT) else f.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = transfer_upload_ptr[DType.float32](ctx, f32_ptr(src), n_in, n_in)
    var g = transfer_upload_list[DType.int32](ctx, f.words, len(f.words), len(f.words))
    var steps = transfer_upload_list[DType.uint64](ctx, f.steps, len(f.steps), len(f.steps))
    var y = ctx.enqueue_create_buffer[DType.float32](n_out)
    ctx.enqueue_function[ndi_fourier_kernel[KIND]](
        x.unsafe_ptr(), y.unsafe_ptr(), g.unsafe_ptr(), steps.unsafe_ptr(), Int32(f.rank), Int32(1 if f.pairs else 0),
        Int32(f.n), grid_dim=_grid(f.n), block_dim=IMG_TPB)
    transfer_download_f32_into[_IMG_POOL](ctx, y, n_out, f32_ptr(dst))
    _ = y^
    _ = steps^
    _ = g^
    _ = x^


@always_inline
def ndi_buffer(held: List[DeviceBuffer[DType.float32]], k: Int) -> ImgF32Ptr:
    """Buffer k as a launch argument (recast: two of one list's buffers in one launch read as aliased otherwise)."""
    return held[k].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def ndi_keep_kernel(dst: ImgF32Ptr, src: ImgF32Ptr, mask: ImgF32Ptr, n: Int32):
    """Outside the mask dst takes src's word."""
    var t = _gid()
    if t < Int(n) and mask[t] == Float32(0):
        dst[t] = src[t]


def ndi_change_kernel(a: ImgF32Ptr, b: ImgF32Ptr, flag: ImgI32Ptr, n: Int32):
    """flag[0] = 1 when an element's truth differs (every writer stores the same word)."""
    var t = _gid()
    if t < Int(n) and (a[t] != Float32(0)) != (b[t] != Float32(0)):
        flag[0] = Int32(1)


def ndi_truth_kernel(src: ImgF32Ptr, dst: MutPointer[UInt8, MutAnyOrigin], n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[t] = UInt8(1) if src[t] != Float32(0) else UInt8(0)


def _keep(ctx: DeviceContext, held: List[DeviceBuffer[DType.float32]], dst: Int, src: Int, mask: Int, n: Int) raises:
    ctx.enqueue_function[ndi_keep_kernel](
        ndi_buffer(held, dst), ndi_buffer(held, src), ndi_buffer(held, mask), Int32(n), grid_dim=_grid(n),
        block_dim=IMG_TPB)


def _settle(ctx: DeviceContext, held: List[DeviceBuffer[DType.float32]], p: NdiPass, g: ImgI32Ptr, v: ImgF32Ptr,
            rank: Int, cval: Float32, n: Int) raises:
    """The window of `p` from its src to its dst and back until a step changes no element's truth, NDI_SETTLE_STEPS steps
    between two reads of the one flag. When it stops both buffers hold the same truths."""
    var step = p
    step.what = NDI_PASS_WINDOW
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    var done = 0
    while True:  # driver-loop: over the steps, until one changes nothing (one word read every NDI_SETTLE_STEPS)
        ctx.enqueue_memset(flag, Int32(0))
        for k in range(NDI_SETTLE_STEPS):  # driver-loop: over the steps between two reads of the flag
            step.src = p.src if k % 2 == 0 else p.dst
            step.dst = p.dst if k % 2 == 0 else p.src
            ndi_pass_device(ctx, step, ndi_buffer(held, step.src), ndi_buffer(held, step.dst), g, v, rank, cval, n)
            if p.mask >= 0:
                _keep(ctx, held, step.dst, step.src, p.mask, n)
        ctx.enqueue_function[ndi_change_kernel](
            ndi_buffer(held, p.src), ndi_buffer(held, p.dst), flag.unsafe_ptr(), Int32(n), grid_dim=_grid(n),
            block_dim=IMG_TPB)
        var changed = transfer_download_list[DType.int32](ctx, flag, 1)
        if changed[0] == 0:
            break
        done += NDI_SETTLE_STEPS
        if done > n + NDI_SETTLE_STEPS:
            raise Error(NDI_UNSETTLED)
    _ = flag^


def ndi_run_device(srcs: List[Int], program: NdiProgram, dst: Int, truth: Bool = False) raises:
    """The program over the float32 arrays at `srcs` (its input buffers) into `dst`, program.n words each; `truth`: the
    answer as uint8 0 / 1."""
    var n = program.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var held = List[DeviceBuffer[DType.float32]](capacity=program.buffers)
    for k in range(len(srcs)):  # driver-loop: over the call's input arrays (one or two)
        held.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(srcs[k]), n, n))
    for _ in range(len(srcs), program.buffers):  # driver-loop: over the program's work buffers (at most four)
        held.append(ctx.enqueue_create_buffer[DType.float32](n))
    var words = len(program.words)
    var values = len(program.values)
    var g = transfer_upload_list[DType.int32](ctx, program.words, words, max(words, 1))
    var v = transfer_upload_list[DType.float32](ctx, program.values, values, max(values, 1))
    var gp: ImgI32Ptr = g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var vp: ImgF32Ptr = v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    for k in range(len(program.passes)):  # driver-loop: over the program's passes
        var p = program.passes[k]
        if p.what == NDI_PASS_KEEP:
            _keep(ctx, held, p.dst, p.src, p.mask, n)
        elif p.what == NDI_PASS_SETTLE:
            _settle(ctx, held, p, gp, vp, len(program.dims), program.cval, n)
        else:
            ndi_pass_device(ctx, p, ndi_buffer(held, p.src), ndi_buffer(held, p.dst), gp, vp, len(program.dims),
                            program.cval, n)
    if truth:
        var bytes = ctx.enqueue_create_buffer[DType.uint8](n)
        ctx.enqueue_function[ndi_truth_kernel](
            ndi_buffer(held, program.answer), bytes.unsafe_ptr(), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt8, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=bytes)
        ctx.synchronize()
        _ = bytes^
    else:
        transfer_download_f32_into[_IMG_POOL](ctx, held[program.answer], n, f32_ptr(dst))
    _ = v^
    _ = g^
    _ = held^
