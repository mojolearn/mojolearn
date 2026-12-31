# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW FILTERS ON THE DEVICE (lane w753, 2026-12-23): a program of image/ndi_program.mojo, each pass one launch
with one thread per output element running a body of image/ndi_body.mojo (the bodies the host column runs). One upload
of the input, one of the program's words, the passes, one download; no host step over elements. A pass' kind is chosen
once per launch at compile time, its boundary mode is a launch word."""
from std.memory import bitcast

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import answer_words, device_answer_end, device_view, lent_words, publish_words
from core.hostptr import f32_ptr
from core.member_dtypes import MEMBER_F32, MEMBER_F64
from core.neural_context import process_ctx
from core.transfer import transfer_download_f32_into, transfer_upload_list, transfer_upload_ptr
from image.ndi_body import (
    NDI_BLEND_ADD, NDI_BLEND_ADD_SQUARE, NDI_BLEND_COPY, NDI_BLEND_FROM, NDI_BLEND_LESS, NDI_BLEND_ROOT,
    NDI_BLEND_SQUARE, NDI_LINE_EVEN, NDI_LINE_MAX, NDI_LINE_MEAN, NDI_LINE_MIN, NDI_LINE_ODD, NDI_LINE_TAPS,
    NDI_WINDOW_GIVEN, NDI_WINDOW_MAX, NDI_WINDOW_MIN, NDI_WINDOW_RANK_FEW, NDI_WINDOW_RANK_MANY, NDI_WINDOW_SUM, ndi_blend_point,
    ndi_line_point, ndi_rank_point, ndi_window_point,
)
from image.ndi_fourier import NDI_FOURIER_SHIFT, NdiFourier, NdiU64Ptr, ndi_fourier_point
from image.ndi_program import NDI_PASS_LINE, NDI_PASS_WINDOW, NdiPass, NdiProgram
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, _IMG_POOL, img_up


from core.launch_words import launch_tid as _gid


@always_inline
def _grid(n: Int) -> Int:
    return max((n + IMG_TPB - 1) // IMG_TPB, 1)


def ndi_line_kernel[KIND: Int](src: ImgF32Ptr, dst: ImgF32Ptr, w: ImgF32Ptr, size: Int32, lead: Int32, stride: Int32,
                               span: Int32, fmode: Int32, cval: Float32, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_line_point[KIND](src, w, Int(size), Int(lead), Int(stride), Int(span), Int(fmode), cval, t)


def ndi_window_kernel[KIND: Int](src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr, rank: Int32, m: Int32,
                                 fmode: Int32, cval: Float32, n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_window_point[KIND](src, g, v, Int(rank), Int(m), Int(fmode), cval, t)


def ndi_rank_kernel[KIND: Int, E: DType, K: DType](src: MutPointer[Scalar[E], MutAnyOrigin],
                                                   dst: MutPointer[Scalar[E], MutAnyOrigin], g: ImgI32Ptr, rank: Int32,
                                                   m: Int32, pick: Int32, fmode: Int32, cval: Scalar[E], n: Int32):
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = ndi_rank_point[KIND, E, K](src, g, Int(rank), Int(m), Int(pick), Int(fmode), cval, t)


def ndi_blend_kernel[KIND: Int](a: ImgF32Ptr, b: ImgF32Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        a[unsafe_offset=t] = ndi_blend_point[KIND](a[unsafe_offset=t], b[unsafe_offset=t])


def _line[KIND: Int](ctx: DeviceContext, p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, w: ImgF32Ptr, cval: Float32,
                     n: Int) raises:
    ctx.enqueue_function[ndi_line_kernel[KIND]](
        src, dst, w.unsafe_offset(p.values), Int32(p.size), Int32(p.lead), Int32(p.stride), Int32(p.span), Int32(p.fmode), cval,
        Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)


def _window[KIND: Int](ctx: DeviceContext, p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr,
                       rank: Int, cval: Float32, n: Int) raises:
    ctx.enqueue_function[ndi_window_kernel[KIND]](
        src, dst, g.unsafe_offset(p.words), v.unsafe_offset(p.values), Int32(rank), Int32(p.size), Int32(p.fmode), cval, Int32(n),
        grid_dim=_grid(n), block_dim=IMG_TPB)


def _ranked[E: DType, K: DType](ctx: DeviceContext, p: NdiPass, src: MutPointer[Scalar[E], MutAnyOrigin],
                                dst: MutPointer[Scalar[E], MutAnyOrigin], g: ImgI32Ptr, rank: Int, cval: Scalar[E],
                                n: Int) raises:
    """A window pass of a rank, queued."""
    if p.kind == NDI_WINDOW_RANK_FEW:
        ctx.enqueue_function[ndi_rank_kernel[NDI_WINDOW_RANK_FEW, E, K]](
            src, dst, g.unsafe_offset(p.words), Int32(rank), Int32(p.size), Int32(p.lead), Int32(p.fmode), cval, Int32(n),
            grid_dim=_grid(n), block_dim=IMG_TPB)
    else:
        ctx.enqueue_function[ndi_rank_kernel[NDI_WINDOW_RANK_MANY, E, K]](
            src, dst, g.unsafe_offset(p.words), Int32(rank), Int32(p.size), Int32(p.lead), Int32(p.fmode), cval, Int32(n),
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
        elif p.kind == NDI_WINDOW_GIVEN:
            _window[NDI_WINDOW_GIVEN](ctx, p, src, dst, g, v, rank, cval, n)
        else:
            _ranked[DType.float32, DType.uint32](ctx, p, src, dst, g, rank, cval, n)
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


def ndi_fourier_kernel[KIND: Int](src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, steps: NdiU64Ptr, rank: Int32,
                                  pairs: Int32, n: Int32):
    var t = _gid()
    if t < Int(n):
        ndi_fourier_point[KIND](src, dst, g, steps, Int(rank), pairs != 0, t)


def ndi_fourier_device[KIND: Int](src: Int, f: NdiFourier, dst: Int, lent: Bool = False, stays: Bool = False) raises:
    """A Fourier filter over the float32 words (pairs of them for a complex transform) at `src` into `dst`: one thread an
    element. `lent`, `stays`: they are device memory (lane w912)."""
    var n_in = 2 * f.n if f.pairs else f.n
    var n_out = 2 * f.n if (f.pairs or KIND == NDI_FOURIER_SHIFT) else f.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x = img_up(ctx, src, n_in, lent)
    var g = transfer_upload_list[DType.int32](ctx, f.words, len(f.words), len(f.words))
    var steps = transfer_upload_list[DType.uint64](ctx, f.steps, len(f.steps), len(f.steps))
    var y = answer_words[DType.float32](ctx, dst, n_out, stays)
    ctx.enqueue_function[ndi_fourier_kernel[KIND]](
        x.unsafe_ptr(), y.unsafe_ptr(), g.unsafe_ptr(), steps.unsafe_ptr(), Int32(f.rank), Int32(1 if f.pairs else 0),
        Int32(f.n), grid_dim=_grid(f.n), block_dim=IMG_TPB)
    if stays:
        device_answer_end(ctx, dst, n_out, MEMBER_F32)
    else:
        transfer_download_f32_into[_IMG_POOL](ctx, y, n_out, f32_ptr(dst))
    _ = y^
    _ = steps^
    _ = g^
    _ = x^


@always_inline
def ndi_buffer[T: DType](held: List[DeviceBuffer[T]], k: Int) -> MutPointer[Scalar[T], MutAnyOrigin]:
    """Buffer k as a launch argument (recast: two of one list's buffers in one launch read as aliased otherwise)."""
    return held[k].unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _writes_an_input(program: NdiProgram, inputs: Int) -> Bool:
    for k in range(len(program.passes)):  # small-loop(the program's passes)
        if program.passes[k].dst < inputs:
            return True
    return False


def ndi_run_device(srcs: List[Int], program: NdiProgram, dst: Int, lent: Bool = False, stays: Bool = False,
                   taps: Int = 0) raises:
    """The program over the float32 arrays at `srcs` (its input buffers) into `dst`, program.n words each. Lane w891
    (core/device_lent.mojo): `lent`: `srcs` are device memory, read there (copied there first by a program that works in
    an input buffer: a caller's words are never written); `stays`: `dst` is the answer's device memory, which the pass that
    makes the answer writes. `taps`: the device address of the weights of a program of one pass, made there
    (image/ndi_pairs.mojo `NdiTaps`), in the place of the program's own values (0: those)."""
    var n = program.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var held = List[DeviceBuffer[DType.float32]](capacity=program.buffers)
    var copied = lent and _writes_an_input(program, len(srcs))
    for k in range(len(srcs)):  # driver-loop: over the call's input arrays (one or two)
        if copied:
            var own = ctx.enqueue_create_buffer[DType.float32](n)
            ctx.enqueue_copy(dst_buf=own, src_buf=lent_words[DType.float32](ctx, srcs[k], n, True))
            held.append(own^)
        elif lent:
            held.append(lent_words[DType.float32](ctx, srcs[k], n, True))
        else:
            held.append(transfer_upload_ptr[DType.float32](ctx, f32_ptr(srcs[k]), n, n))
    for k in range(len(srcs), program.buffers):  # driver-loop: over the program's work buffers (at most four)
        held.append(answer_words[DType.float32](ctx, dst, n, stays and k == program.answer))
    var words = len(program.words)
    var values = len(program.values)
    var g = transfer_upload_list[DType.int32](ctx, program.words, words, max(words, 1))
    var v = transfer_upload_list[DType.float32](ctx, program.values, values if taps == 0 else 0,
                                                max(values, 1) if taps == 0 else 1)
    var gp: ImgI32Ptr = g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    var vp: ImgF32Ptr = v.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
    if taps != 0:
        vp = ImgF32Ptr(unsafe_from_address=taps)
    for k in range(len(program.passes)):  # driver-loop: over the program's passes
        var p = program.passes[k]
        ndi_pass_device(ctx, p, ndi_buffer(held, p.src), ndi_buffer(held, p.dst), gp, vp, len(program.dims),
                        program.cval, n)
    if stays:
        if program.answer < len(srcs):  # (a program whose answer is an input buffer: no pass, or one worked in)
            ctx.enqueue_copy(dst_buf=answer_words[DType.float32](ctx, dst, n, True), src_buf=held[program.answer])
        publish_words(ctx, dst, n, MEMBER_F32)
        ctx.synchronize()
    else:
        transfer_download_f32_into[_IMG_POOL](ctx, held[program.answer], n, f32_ptr(dst))
    _ = v^
    _ = g^
    _ = held^


def ndi_rank_device64(src: Int, program: NdiProgram, cval: Float64, dst: Int, lent: Bool = False,
                      stays: Bool = False) raises:
    """A program of one rank pass over the binary64 array at `src` into `dst`, program.n words each: one upload, one
    launch, one download; neither transfer for one that is device memory (`lent`, `stays`: lane w912). The device orders the
    values' words, so it needs no float64."""
    var n = program.n
    var ctx = process_ctx[IMG_CTX_SLOT]()
    var x: DeviceBuffer[DType.uint64]
    if lent:
        x = device_view[DType.uint64](ctx, src, n)
    else:
        x = transfer_upload_ptr[DType.uint64](
            ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=src), n, n)
    var words = len(program.words)
    var g = transfer_upload_list[DType.int32](ctx, program.words, words, words)
    var y = answer_words[DType.uint64](ctx, dst, n, stays)
    _ranked[DType.uint64, DType.uint64](
        ctx, program.passes[0], x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        y.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), g.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](),
        len(program.dims), bitcast[DType.uint64](cval), n)
    if stays:
        device_answer_end(ctx, dst, n, MEMBER_F64)
    else:
        ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=y)
        ctx.synchronize()
    _ = y^  # read by the launch and the copy above
    _ = g^
    _ = x^
