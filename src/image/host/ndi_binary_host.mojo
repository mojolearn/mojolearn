# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""BINARY MORPHOLOGY'S PROGRAMS ON THE HOST COLUMN (lane w753a, 2026-12-23): image/ndi_binary_device.mojo's, pass for
pass, each element by the same body (`ndi_binary_point`), over the host's cores: contiguous tasks of output elements,
each writing only its own bytes, so the split moves no bit. HOST ONLY: no launch."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_predict_chunk, host_predict_task_count_work
from image.host.ndi_words import ndi_words
from image.ndi_binary import (
    NDI_BINARY_ANY, NDI_BINARY_NOT, NDI_BINARY_ONES, NDI_BINARY_WITHOUT, NDI_SETTLE_STEPS, NDI_UNSETTLED, NdiU8Ptr,
    ndi_binary_blend, ndi_binary_point,
)
from image.ndi_program import NDI_PASS_BLEND, NDI_PASS_SETTLE, NdiPass, NdiProgram
from image.resample_body import ImgI32Ptr


def _buffer(held: List[List[UInt8]], k: Int) -> NdiU8Ptr:
    """Buffer k, whose words the tasks of a pass write by ranges of their own."""
    return ndi_words(held[k])


def _truth(src: HostF32Ptr, dst: NdiU8Ptr, n: Int):
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(u: Int) {imm src, imm dst, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = UInt8(1) if src[unsafe_offset=t] != Float32(0) else UInt8(0)

    host_parallelize(task, tasks)


def _copy(src: NdiU8Ptr, dst: NdiU8Ptr, n: Int):
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(u: Int) {imm src, imm dst, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = src[unsafe_offset=t]

    host_parallelize(task, tasks)


def _window[ANY: Bool](p: NdiPass, src: NdiU8Ptr, dst: NdiU8Ptr, g: ImgI32Ptr, rank: Int, border: UInt8, n: Int):
    var tasks = host_predict_task_count_work(n, n * p.size * rank)
    var chunk = host_predict_chunk(n, tasks)
    var words = g.unsafe_offset(p.words)

    def task(u: Int) {imm p, imm src, imm dst, imm words, imm rank, imm border, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = ndi_binary_point[ANY](src, words, rank, p.size, border, t)

    host_parallelize(task, tasks)


def _masked_window[ANY: Bool](p: NdiPass, src: NdiU8Ptr, dst: NdiU8Ptr, mask: NdiU8Ptr, g: ImgI32Ptr, rank: Int,
                              border: UInt8, n: Int):
    """Where the mask is 0 the element keeps its word."""
    var tasks = host_predict_task_count_work(n, n * p.size * rank)
    var chunk = host_predict_chunk(n, tasks)
    var words = g.unsafe_offset(p.words)

    def task(u: Int) {imm p, imm src, imm dst, imm mask, imm words, imm rank, imm border, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            if mask[unsafe_offset=t] == UInt8(0):
                dst[unsafe_offset=t] = src[unsafe_offset=t]
            else:
                dst[unsafe_offset=t] = ndi_binary_point[ANY](src, words, rank, p.size, border, t)

    host_parallelize(task, tasks)


def _step(held: List[List[UInt8]], p: NdiPass, src: Int, dst: Int, g: ImgI32Ptr, rank: Int, border: UInt8, n: Int):
    if p.mask >= 0:
        if p.kind == NDI_BINARY_ANY:
            _masked_window[True](p, _buffer(held, src), _buffer(held, dst), _buffer(held, p.mask), g, rank, border, n)
        else:
            _masked_window[False](p, _buffer(held, src), _buffer(held, dst), _buffer(held, p.mask), g, rank, border, n)
    elif p.kind == NDI_BINARY_ANY:
        _window[True](p, _buffer(held, src), _buffer(held, dst), g, rank, border, n)
    else:
        _window[False](p, _buffer(held, src), _buffer(held, dst), g, rank, border, n)


def _blend[KIND: Int](a: NdiU8Ptr, b: NdiU8Ptr, n: Int):
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(u: Int) {imm a, imm b, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            a[unsafe_offset=t] = ndi_binary_blend[KIND](a[unsafe_offset=t], b[unsafe_offset=t])

    host_parallelize(task, tasks)


def _differs(a: NdiU8Ptr, b: NdiU8Ptr, n: Int) -> Bool:
    """Whether an element differs between two buffers: a word for each task, read when all are done."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var found = List[UInt8](length=tasks, fill=UInt8(0))
    var f: NdiU8Ptr = ndi_words(found)

    def task(u: Int) {imm a, imm b, imm f, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements, until one differs
            if a[unsafe_offset=t] != b[unsafe_offset=t]:
                f[unsafe_offset=u] = UInt8(1)
                return

    host_parallelize(task, tasks)
    for u in range(tasks):  # driver-loop: over the tasks' words
        if found[u] != 0:
            return True
    return False


def _settle(mut held: List[List[UInt8]], p: NdiPass, g: ImgI32Ptr, rank: Int, border: UInt8, n: Int) raises:
    """image/ndi_binary_device.mojo's `_settle`."""
    var seen = len(held)
    if p.lead != 0:
        held.append(List[UInt8](unsafe_uninit_length=n))
        _copy(_buffer(held, p.src), _buffer(held, seen), n)
    var reads = 0
    var renew = 1
    while True:  # driver-loop: over the steps, until one changes nothing
        for k in range(NDI_SETTLE_STEPS):  # driver-loop: over the steps between two comparisons
            if k % 2 == 0:
                _step(held, p, p.src, p.dst, g, rank, border, n)
            else:
                _step(held, p, p.dst, p.src, g, rank, border, n)
        if not _differs(_buffer(held, p.src), _buffer(held, p.dst), n):
            break
        if p.lead != 0:
            if not _differs(_buffer(held, p.src), _buffer(held, seen), n):
                raise Error(NDI_UNSETTLED)
            reads += 1
            if reads == renew:
                _copy(_buffer(held, p.src), _buffer(held, seen), n)
                reads = 0
                renew *= 2
    if p.lead != 0:
        _ = held.pop()


def ndi_run_binary_host(srcs: List[Int], program: NdiProgram, dst: Int) raises:
    """The program over the truths of the float32 arrays at `srcs` (its input buffers); its answer as program.n uint8
    0 / 1 at `dst`."""
    var n = program.n
    var rank = len(program.dims)
    var border = UInt8(1) if program.cval != Float32(0) else UInt8(0)
    var held = List[List[UInt8]](capacity=program.buffers + 1)
    for k in range(program.buffers):  # driver-loop: over the program's buffers (at most four)
        held.append(List[UInt8](unsafe_uninit_length=n))
        if k < len(srcs):
            _truth(HostF32Ptr(unsafe_from_address=srcs[k]), _buffer(held, k), n)
    var g: ImgI32Ptr = ndi_words(program.words)
    for k in range(len(program.passes)):  # driver-loop: over the program's passes
        var p = program.passes[k]
        if p.what == NDI_PASS_SETTLE:
            _settle(held, p, g, rank, border, n)
        elif p.what == NDI_PASS_BLEND:
            if p.kind == NDI_BINARY_WITHOUT:
                _blend[NDI_BINARY_WITHOUT](_buffer(held, p.dst), _buffer(held, p.src), n)
            elif p.kind == NDI_BINARY_NOT:
                _blend[NDI_BINARY_NOT](_buffer(held, p.dst), _buffer(held, p.src), n)
            else:
                _blend[NDI_BINARY_ONES](_buffer(held, p.dst), _buffer(held, p.src), n)
        else:
            _step(held, p, p.src, p.dst, g, rank, border, n)
    _copy(_buffer(held, program.answer), NdiU8Ptr(unsafe_from_address=dst), n)
    _ = len(held)  # read through `_buffer` by every pass above
