# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE WINDOW FILTERS ON THE HOST COLUMN (lane w753, 2026-12-23): image/ndi_device.mojo's programs, pass for pass, each
element by the same body of image/ndi_body.mojo, over the host's cores: contiguous tasks of output elements, each
writing only its own words, so the split moves no bit. HOST ONLY: no launch.

Every address becomes a typed pointer once per call; a pass' kind is chosen once, before its tasks."""
from std.memory import bitcast, unsafe_memcpy

from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_predict_chunk, host_predict_task_count_work
from image.host.ndi_words import ndi_words
from image.ndi_body import (
    NDI_BLEND_ADD, NDI_BLEND_ADD_SQUARE, NDI_BLEND_COPY, NDI_BLEND_FROM, NDI_BLEND_LESS, NDI_BLEND_ROOT,
    NDI_BLEND_SQUARE, NDI_LINE_EVEN, NDI_LINE_MAX, NDI_LINE_MEAN, NDI_LINE_MIN, NDI_LINE_ODD, NDI_LINE_TAPS,
    NDI_WINDOW_MAX, NDI_WINDOW_MIN, NDI_WINDOW_RANK_FEW, NDI_WINDOW_RANK_MANY, NDI_WINDOW_SUM, ndi_blend_point,
    ndi_line_point, ndi_rank_point, ndi_window_point,
)
from image.ndi_fourier import NdiFourier, NdiU64Ptr, ndi_fourier_point
from image.ndi_program import NDI_PASS_LINE, NDI_PASS_WINDOW, NdiPass, NdiProgram
from image.resample_body import ImgF32Ptr, ImgI32Ptr


def _line[KIND: Int](p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, v: ImgF32Ptr, cval: Float32, n: Int):
    var tasks = host_predict_task_count_work(n, n * p.size)
    var chunk = host_predict_chunk(n, tasks)
    var w = v.unsafe_offset(p.values)

    def task(u: Int) {imm p, imm src, imm dst, imm w, imm cval, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = ndi_line_point[KIND](src, w, p.size, p.lead, p.stride, p.span, p.fmode, cval, t)

    host_parallelize(task, tasks)


def _window[KIND: Int](p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr, rank: Int, cval: Float32,
                       n: Int):
    var tasks = host_predict_task_count_work(n, n * p.size * rank)
    var chunk = host_predict_chunk(n, tasks)
    var words = g.unsafe_offset(p.words)
    var values = v.unsafe_offset(p.values)

    def task(u: Int) {imm p, imm src, imm dst, imm words, imm values, imm rank, imm cval, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = ndi_window_point[KIND](src, words, values, rank, p.size, p.fmode, cval, t)

    host_parallelize(task, tasks)


def _ranked[KIND: Int, E: DType, K: DType](p: NdiPass, src: MutPointer[Scalar[E], MutAnyOrigin],
                                           dst: MutPointer[Scalar[E], MutAnyOrigin], g: ImgI32Ptr, rank: Int,
                                           cval: Scalar[E], n: Int):
    var tasks = host_predict_task_count_work(n, n * p.size * (32 if KIND == NDI_WINDOW_RANK_MANY else rank))
    var chunk = host_predict_chunk(n, tasks)
    var words = g.unsafe_offset(p.words)

    def task(u: Int) {imm p, imm src, imm dst, imm words, imm rank, imm cval, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = ndi_rank_point[KIND, E, K](src, words, rank, p.size, p.lead, p.fmode, cval, t)

    host_parallelize(task, tasks)


def _blend[KIND: Int](a: ImgF32Ptr, b: ImgF32Ptr, n: Int):
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(u: Int) {imm a, imm b, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            a[unsafe_offset=t] = ndi_blend_point[KIND](a[unsafe_offset=t], b[unsafe_offset=t])

    host_parallelize(task, tasks)


def ndi_pass_host(p: NdiPass, src: ImgF32Ptr, dst: ImgF32Ptr, g: ImgI32Ptr, v: ImgF32Ptr, rank: Int, cval: Float32,
                  n: Int):
    """One pass: the kind picks its loop once."""
    if p.what == NDI_PASS_LINE:
        if p.kind == NDI_LINE_TAPS:
            _line[NDI_LINE_TAPS](p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_EVEN:
            _line[NDI_LINE_EVEN](p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_ODD:
            _line[NDI_LINE_ODD](p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_MEAN:
            _line[NDI_LINE_MEAN](p, src, dst, v, cval, n)
        elif p.kind == NDI_LINE_MIN:
            _line[NDI_LINE_MIN](p, src, dst, v, cval, n)
        else:
            _line[NDI_LINE_MAX](p, src, dst, v, cval, n)
    elif p.what == NDI_PASS_WINDOW:
        if p.kind == NDI_WINDOW_SUM:
            _window[NDI_WINDOW_SUM](p, src, dst, g, v, rank, cval, n)
        elif p.kind == NDI_WINDOW_MIN:
            _window[NDI_WINDOW_MIN](p, src, dst, g, v, rank, cval, n)
        elif p.kind == NDI_WINDOW_MAX:
            _window[NDI_WINDOW_MAX](p, src, dst, g, v, rank, cval, n)
        elif p.kind == NDI_WINDOW_RANK_FEW:
            _ranked[NDI_WINDOW_RANK_FEW, DType.float32, DType.uint32](p, src, dst, g, rank, cval, n)
        else:
            _ranked[NDI_WINDOW_RANK_MANY, DType.float32, DType.uint32](p, src, dst, g, rank, cval, n)
    else:
        if p.kind == NDI_BLEND_COPY:
            _blend[NDI_BLEND_COPY](dst, src, n)
        elif p.kind == NDI_BLEND_ADD:
            _blend[NDI_BLEND_ADD](dst, src, n)
        elif p.kind == NDI_BLEND_LESS:
            _blend[NDI_BLEND_LESS](dst, src, n)
        elif p.kind == NDI_BLEND_FROM:
            _blend[NDI_BLEND_FROM](dst, src, n)
        elif p.kind == NDI_BLEND_SQUARE:
            _blend[NDI_BLEND_SQUARE](dst, src, n)
        elif p.kind == NDI_BLEND_ADD_SQUARE:
            _blend[NDI_BLEND_ADD_SQUARE](dst, src, n)
        else:
            _blend[NDI_BLEND_ROOT](dst, src, n)


def ndi_fourier_host[KIND: Int](src: Int, f: NdiFourier, dst: Int):
    """A Fourier filter (image/ndi_fourier.mojo) over the elements at `src` into `dst`."""
    var n = f.n
    var rank = f.rank
    var pairs = f.pairs
    var tasks = host_predict_task_count_work(n, n * 64 * rank)
    var chunk = host_predict_chunk(n, tasks)
    var x = ImgF32Ptr(unsafe_from_address=src)
    var y = ImgF32Ptr(unsafe_from_address=dst)
    var g: ImgI32Ptr = ndi_words(f.words)
    var steps: NdiU64Ptr = ndi_words(f.steps)

    def task(u: Int) {imm x, imm y, imm g, imm steps, imm rank, imm pairs, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            ndi_fourier_point[KIND](x, y, g, steps, rank, pairs, t)

    host_parallelize(task, tasks)


def ndi_run_host(srcs: List[Int], program: NdiProgram, dst: Int) raises:
    """The program over the float32 arrays at `srcs` (its input buffers) into `dst`, program.n words each. An input that
    a pass writes is copied first: the caller's arrays are read only. The answer's buffer is `dst` itself."""
    var n = program.n
    var written = List[Bool](length=program.buffers, fill=False)
    for k in range(len(program.passes)):  # driver-loop: over the program's passes
        written[program.passes[k].dst] = True
    var held = List[List[Float32]](capacity=program.buffers)
    var at = List[HostF32Ptr](capacity=program.buffers)
    for k in range(program.buffers):  # driver-loop: over the program's buffers (at most six)
        var given = k < len(srcs)
        if k == program.answer:
            held.append(List[Float32]())
            at.append(HostF32Ptr(unsafe_from_address=dst))
        elif given and not written[k]:
            held.append(List[Float32]())
            at.append(HostF32Ptr(unsafe_from_address=srcs[k]))
            continue
        else:
            held.append(List[Float32](unsafe_uninit_length=n))
            at.append(HostF32Ptr(unsafe_from_address=Int(held[k].unsafe_ptr())))
        if given:
            unsafe_memcpy(dest=at[k], src=HostF32Ptr(unsafe_from_address=srcs[k]), count=n)
    var g: ImgI32Ptr = ndi_words(program.words)
    var v: ImgF32Ptr = ndi_words(program.values)
    for k in range(len(program.passes)):  # driver-loop: over the program's passes
        var p = program.passes[k]
        var a = at[p.src].unsafe_origin_cast[MutAnyOrigin]()
        var b = at[p.dst].unsafe_origin_cast[MutAnyOrigin]()
        ndi_pass_host(p, a, b, g, v, len(program.dims), program.cval, n)
    _ = len(held)  # read through `at` by every pass above


def ndi_rank_host64(src: Int, program: NdiProgram, cval: Float64, dst: Int):
    """image/ndi_device.mojo `ndi_rank_device64` on the host: a program of one rank pass over binary64 words."""
    var p = program.passes[0]
    var x = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=src)
    var y = MutPointer[UInt64, MutAnyOrigin](unsafe_from_address=dst)
    var g: ImgI32Ptr = ndi_words(program.words)
    var fill = bitcast[DType.uint64](cval)
    if p.kind == NDI_WINDOW_RANK_FEW:
        _ranked[NDI_WINDOW_RANK_FEW, DType.uint64, DType.uint64](p, x, y, g, len(program.dims), fill, program.n)
    else:
        _ranked[NDI_WINDOW_RANK_MANY, DType.uint64, DType.uint64](p, x, y, g, len(program.dims), fill, program.n)
