# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TRANSFORMS ON THE HOST COLUMN (lane w753, 2026-12-23; exact words since lane w753a):
image/ndi_distance_device.mojo's passes over the host's cores, contiguous tasks of whole lines or of elements, each with
its own scratch; the split moves no bit. HOST ONLY.

A chamfer transform is scipy's two raster passes: serial by nature, each element reading the words written before it.
The device reaches the same counts by steps of all the elements at once, as many as the largest distance; the raster
passes read each element twice whatever the distance, with the same body."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_predict_chunk, host_predict_task_count_work
from image.host.ndi_words import ndi_words as _at
from image.ndi_distance import (
    NDI_CHAMFER, NDI_CHESSBOARD, NDI_EUCLIDEAN, NdiDistance, ndi_box_last, ndi_chamfer_point, ndi_chessboard_line,
    ndi_distance_index, ndi_distance_root, ndi_envelope_line, ndi_last_zero_line, ndi_sampled_distance,
    ndi_sampled_line, ndi_taxicab_line,
)
from image.ndi_fourier import NdiU64Ptr
from image.resample_body import ImgI32Ptr
from medimg.body import mi_line_base


def _start[T: DType](x: HostF32Ptr, g: MutPointer[Scalar[T], MutAnyOrigin], site: ImgI32Ptr, n: Int, tracked: Bool,
                     none: Scalar[T]):
    """0 and its own number at a 0, `none` and no number elsewhere."""
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(u: Int) {imm x, imm g, imm site, imm n, imm tracked, imm none, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            var zero = x[unsafe_offset=t] == Float32(0)
            g[unsafe_offset=t] = Scalar[T](0) if zero else none
            if tracked:
                site[unsafe_offset=t] = Int32(t) if zero else Int32(-1)

    host_parallelize(task, tasks)


def _envelope[T: DType, FROM: Bool, LAST: Bool](
    p: NdiDistance, a: Int, src: MutPointer[Scalar[T], MutAnyOrigin], dst: MutPointer[Scalar[T], MutAnyOrigin],
    near: ImgI32Ptr, nearest: ImgI32Ptr):
    var n = p.dims[a]
    var stride = p.strides[a]
    var lines = p.n // n
    var tasks = host_predict_task_count_work(lines, p.n * 8)
    var chunk = host_predict_chunk(lines, tasks)
    var scratch = List[Int32](unsafe_uninit_length=2 * tasks * n)
    var v: ImgI32Ptr = _at(scratch)

    def task(u: Int) {imm src, imm dst, imm near, imm nearest, imm v, imm n, imm stride, imm lines, imm chunk}:
        for l in range(u * chunk, min((u + 1) * chunk, lines)):  # this task's lines
            ndi_envelope_line[T, FROM, LAST](src, dst, near, nearest, v.unsafe_offset(2 * u * n), v.unsafe_offset((2 * u + 1) * n),
                                             mi_line_base(l, stride, n), stride, n)

    host_parallelize(task, tasks)
    _ = len(scratch)


def _sampled[LAST: Bool](p: NdiDistance, a: Int, src: NdiU64Ptr, dst: NdiU64Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr):
    var n = p.dims[a]
    var stride = p.strides[a]
    var step = p.steps[a]
    var lines = p.n // n
    var tasks = host_predict_task_count_work(lines, p.n * 16)
    var chunk = host_predict_chunk(lines, tasks)
    var scratch = List[Int32](unsafe_uninit_length=tasks * n)
    var v: ImgI32Ptr = _at(scratch)

    def task(u: Int) {imm src, imm dst, imm near, imm nearest, imm v, imm n, imm stride, imm step, imm lines,
                      imm chunk}:
        for l in range(u * chunk, min((u + 1) * chunk, lines)):  # this task's lines
            ndi_sampled_line[LAST](src, dst, near, nearest, v.unsafe_offset(u * n), mi_line_base(l, stride, n), stride, n, step)

    host_parallelize(task, tasks)
    _ = len(scratch)


def _taxicab[FROM: Bool](p: NdiDistance, a: Int, src: ImgI32Ptr, dst: ImgI32Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr):
    var n = p.dims[a]
    var stride = p.strides[a]
    var lines = p.n // n
    var tasks = host_predict_task_count_work(lines, p.n * 4)
    var chunk = host_predict_chunk(lines, tasks)
    var scratch = List[Int32](unsafe_uninit_length=tasks * n)
    var v: ImgI32Ptr = _at(scratch)

    def task(u: Int) {imm src, imm dst, imm near, imm nearest, imm v, imm n, imm stride, imm lines, imm chunk}:
        for l in range(u * chunk, min((u + 1) * chunk, lines)):  # this task's lines
            ndi_taxicab_line[FROM](src, dst, near, nearest, v.unsafe_offset(u * n), mi_line_base(l, stride, n), stride, n)

    host_parallelize(task, tasks)
    _ = len(scratch)


def _chessboard(p: NdiDistance, a: Int, src: ImgI32Ptr, dst: ImgI32Ptr):
    var n = p.dims[a]
    var stride = p.strides[a]
    var lines = p.n // n
    var tasks = host_predict_task_count_work(lines, p.n * 8)
    var chunk = host_predict_chunk(lines, tasks)

    def task(u: Int) {imm src, imm dst, imm n, imm stride, imm lines, imm chunk}:
        for l in range(u * chunk, min((u + 1) * chunk, lines)):  # this task's lines
            ndi_chessboard_line(src, dst, mi_line_base(l, stride, n), stride, n)

    host_parallelize(task, tasks)


def _box(p: NdiDistance, distance: ImgI32Ptr, behind: ImgI32Ptr, site: ImgI32Ptr, g: ImgI32Ptr):
    """The nearest zeros of the chessboard distances."""
    var n = p.n
    var rank = len(p.dims)
    var d = p.dims[rank - 1]
    var lines = n // d
    var tasks = host_predict_task_count_work(lines, n)
    var chunk = host_predict_chunk(lines, tasks)

    def zeros(u: Int) {imm distance, imm behind, imm d, imm lines, imm chunk}:
        for l in range(u * chunk, min((u + 1) * chunk, lines)):  # this task's lines
            ndi_last_zero_line(distance, behind, l * d, d)

    host_parallelize(zeros, tasks)
    var parts = host_predict_task_count_work(n, n * 16)
    var part = host_predict_chunk(n, parts)

    def pick(u: Int) {imm distance, imm behind, imm site, imm g, imm rank, imm n, imm part}:
        for t in range(u * part, min((u + 1) * part, n)):  # this task's elements
            site[unsafe_offset=t] = ndi_box_last(distance, behind, g, rank, t)

    host_parallelize(pick, parts)


def _positions(p: NdiDistance, site: ImgI32Ptr):
    """The positions of the zeros numbered `site`, one array for each axis."""
    var n = p.n
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)
    var where = ImgI32Ptr(unsafe_from_address=p.indices)
    for a in range(len(p.dims)):  # driver-loop: over the array's axes
        var stride = p.strides[a]
        var d = p.dims[a]
        var axis = where.unsafe_offset(a * n)

        def place(u: Int) {imm site, imm axis, imm stride, imm d, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                axis[unsafe_offset=t] = ndi_distance_index(site[unsafe_offset=t], stride, d)

        host_parallelize(place, tasks)


def _lengths(p: NdiDistance) -> List[Int32]:
    """The array's lengths, then its steps."""
    var words = List[Int32]()
    for a in range(len(p.dims)):  # small-loop(the array's axes)
        words.append(Int32(p.dims[a]))
    for a in range(len(p.dims)):  # small-loop(the array's axes)
        words.append(Int32(p.strides[a]))
    return words^


def _euclidean[T: DType](x: HostF32Ptr, p: NdiDistance):
    var n = p.n
    var g0 = List[Scalar[T]](unsafe_uninit_length=n)
    var g1 = List[Scalar[T]](unsafe_uninit_length=n)
    var tracked = p.tracked()
    var s0 = List[Int32](unsafe_uninit_length=n if tracked else 1)
    var s1 = List[Int32](unsafe_uninit_length=n if tracked else 1)
    var g = _at(g0)
    var h = _at(g1)
    var s: ImgI32Ptr = _at(s0)
    var r: ImgI32Ptr = _at(s1)
    _start[T](x, g, s, n, tracked, Scalar[T](-1))
    for k in range(len(p.dims)):  # driver-loop: over the array's axes
        var a = p.axis(k)
        if p.dims[a] <= 1:
            continue
        if not tracked:
            _envelope[T, False, False](p, a, g, h, s, r)
        elif p.last:
            _envelope[T, True, True](p, a, g, h, s, r)
        else:
            _envelope[T, True, False](p, a, g, h, s, r)
        swap(g, h)
        swap(s, r)
    if p.distances != 0:
        var roots = NdiU64Ptr(unsafe_from_address=p.distances)
        var tasks = host_predict_task_count_work(n, n * 8)
        var chunk = host_predict_chunk(n, tasks)

        def root(u: Int) {imm g, imm roots, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                roots[unsafe_offset=t] = ndi_distance_root(Int(g[unsafe_offset=t]))

        host_parallelize(root, tasks)
    if p.indices != 0:
        _positions(p, s)
    _ = len(g0)  # read through the pointers above
    _ = len(g1)
    _ = len(s0)
    _ = len(s1)


def _spaced(x: HostF32Ptr, p: NdiDistance):
    var n = p.n
    var rank = len(p.dims)
    var g0 = List[UInt64](unsafe_uninit_length=n)
    var g1 = List[UInt64](unsafe_uninit_length=n)
    var s0 = List[Int32](unsafe_uninit_length=n)
    var s1 = List[Int32](unsafe_uninit_length=n)
    var g: NdiU64Ptr = _at(g0)
    var h: NdiU64Ptr = _at(g1)
    var s: ImgI32Ptr = _at(s0)
    var r: ImgI32Ptr = _at(s1)
    _start[DType.uint64](x, g, s, n, True, UInt64(0))
    for k in range(rank):  # driver-loop: over the array's axes
        var a = p.axis(k)
        if p.dims[a] <= 1:
            continue
        if p.last:
            _sampled[True](p, a, g, h, s, r)
        else:
            _sampled[False](p, a, g, h, s, r)
        swap(g, h)
        swap(s, r)
    if p.distances != 0:
        var words = _lengths(p)
        var w: ImgI32Ptr = _at(words)
        var steps: NdiU64Ptr = _at(p.steps)
        var roots = NdiU64Ptr(unsafe_from_address=p.distances)
        var tasks = host_predict_task_count_work(n, n * 8 * rank)
        var chunk = host_predict_chunk(n, tasks)

        def root(u: Int) {imm s, imm w, imm steps, imm roots, imm rank, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                roots[unsafe_offset=t] = ndi_sampled_distance(Int(s[unsafe_offset=t]), w, steps, rank, t)

        host_parallelize(root, tasks)
        _ = len(words)
    if p.indices != 0:
        _positions(p, s)
    _ = len(g0)  # read through the pointers above
    _ = len(g1)
    _ = len(s0)
    _ = len(s1)


def _store(src: ImgI32Ptr, address: Int, n: Int):
    var dst = ImgI32Ptr(unsafe_from_address=address)
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def task(u: Int) {imm src, imm dst, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = src[unsafe_offset=t]

    host_parallelize(task, tasks)


def _counted(x: HostF32Ptr, p: NdiDistance):
    """The taxicab and the chessboard distances."""
    var n = p.n
    var g0 = List[Int32](unsafe_uninit_length=n)
    var g1 = List[Int32](unsafe_uninit_length=n)
    var tracked = p.indices != 0
    var s0 = List[Int32](unsafe_uninit_length=n if tracked else 1)
    var s1 = List[Int32](unsafe_uninit_length=n if tracked else 1)
    var g: ImgI32Ptr = _at(g0)
    var h: ImgI32Ptr = _at(g1)
    var s: ImgI32Ptr = _at(s0)
    var r: ImgI32Ptr = _at(s1)
    _start[DType.int32](x, g, s, n, p.tracked(), Int32(-1))
    for k in range(len(p.dims)):  # driver-loop: over the array's axes
        var a = p.axis(k)
        if p.dims[a] <= 1:
            continue
        if p.metric == NDI_CHESSBOARD:
            _chessboard(p, a, g, h)
        elif tracked:
            _taxicab[True](p, a, g, h, s, r)
        else:
            _taxicab[False](p, a, g, h, s, r)
        swap(g, h)
        swap(s, r)
    if p.distances != 0:
        _store(g, p.distances, n)
    if tracked:
        if p.boxed():
            var words = _lengths(p)
            _box(p, g, r, s, _at(words))
            _ = len(words)
        _positions(p, s)
    _ = len(g0)  # read through the pointers above
    _ = len(g1)
    _ = len(s0)
    _ = len(s1)


def _chamfer(x: HostF32Ptr, p: NdiDistance):
    var n = p.n
    var rank = len(p.dims)
    var tracked = p.indices != 0
    var steps = List[Int32](unsafe_uninit_length=n)
    var sites = List[Int32](unsafe_uninit_length=n if tracked else 1)
    var d: ImgI32Ptr = _at(steps)
    var s: ImgI32Ptr = _at(sites)
    var first: ImgI32Ptr = _at(p.before)
    var second: ImgI32Ptr = _at(p.after)
    _start[DType.int32](x, d, s, n, False, Int32(-1))
    var via = -1
    if tracked:
        for t in range(n):  # native data loop (each element its own zero until a step finds one)
            s[unsafe_offset=t] = Int32(t)
    for t in range(n):  # native data loop (the first raster pass: serial by nature, module note)
        d[unsafe_offset=t] = ndi_chamfer_point(d[unsafe_offset=t], d, first, rank, p.count, t, via)
        if tracked and via >= 0:
            s[unsafe_offset=t] = s[unsafe_offset=via]
    for t in range(n - 1, -1, -1):  # native data loop (the second raster pass)
        d[unsafe_offset=t] = ndi_chamfer_point(d[unsafe_offset=t], d, second, rank, p.count, t, via)
        if tracked and via >= 0:
            s[unsafe_offset=t] = s[unsafe_offset=via]
    if p.distances != 0:
        _store(d, p.distances, n)
    if tracked:
        _positions(p, s)
    _ = len(steps)  # read through the pointers above
    _ = len(sites)


def ndi_distance_host(src: Int, p: NdiDistance):
    """The transform of the float32 array at `src` into the addresses of the plan."""
    var x = HostF32Ptr(unsafe_from_address=src)
    if p.metric == NDI_CHAMFER:
        _chamfer(x, p)
    elif p.metric != NDI_EUCLIDEAN:
        _counted(x, p)
    elif p.sampled():
        _spaced(x, p)
    elif p.wide:
        _euclidean[DType.int64](x, p)
    else:
        _euclidean[DType.int32](x, p)
