# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCE TRANSFORMS ON THE HOST COLUMN (lane w753, 2026-12-23): image/ndi_distance_device.mojo's passes over the
host's cores, contiguous tasks of whole lines, each with its own scratch; the split moves no bit. HOST ONLY."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from image.ndi_distance import (
    NDI_CHESSBOARD, NDI_EUCLIDEAN, NDI_TAXICAB, NdiDistance, ndi_distance_count, ndi_distance_index, ndi_distance_line,
    ndi_distance_root,
)
from image.resample_body import ImgF32Ptr, ImgI32Ptr
from medimg.body import mi_inf, mi_line_base


def _axis_pass[METRIC: Int, FROM: Bool](p: NdiDistance, a: Int, src: ImgF32Ptr, dst: ImgF32Ptr, near: ImgI32Ptr,
                                        nearest: ImgI32Ptr):
    var n = p.dims[a]
    var stride = p.strides[a]
    var w = p.weights[a]
    var lines = p.n // n
    var tasks = host_predict_task_count_work(lines, p.n * 8)
    var chunk = host_predict_chunk(lines, tasks)
    var places = List[Int32](unsafe_uninit_length=tasks * n)
    var meets = List[Float32](unsafe_uninit_length=tasks * (n + 1))
    var v = ImgI32Ptr(unsafe_from_address=Int(places.unsafe_ptr()))
    var z = ImgF32Ptr(unsafe_from_address=Int(meets.unsafe_ptr()))

    def task(u: Int) {imm src, imm dst, imm near, imm nearest, imm v, imm z, imm n, imm stride, imm w, imm lines,
                      imm chunk}:
        for l in range(u * chunk, min((u + 1) * chunk, lines)):  # this task's lines
            ndi_distance_line[METRIC, FROM](src, dst, near, nearest, v + u * n, z + u * (n + 1),
                                            mi_line_base(l, stride, n), stride, n, w)

    host_parallelize(task, tasks)
    _ = len(places)
    _ = len(meets)


def _pass[METRIC: Int](p: NdiDistance, a: Int, src: ImgF32Ptr, dst: ImgF32Ptr, near: ImgI32Ptr, nearest: ImgI32Ptr):
    if p.sites:
        _axis_pass[METRIC, True](p, a, src, dst, near, nearest)
    else:
        _axis_pass[METRIC, False](p, a, src, dst, near, nearest)


def ndi_distance_host(src: Int, p: NdiDistance):
    """The transform of the float32 array at `src` into the addresses of the plan."""
    var n = p.n
    var tracked = n if p.sites else 1
    var g0 = List[Float32](unsafe_uninit_length=n)
    var g1 = List[Float32](unsafe_uninit_length=n)
    var s0 = List[Int32](unsafe_uninit_length=tracked)
    var s1 = List[Int32](unsafe_uninit_length=tracked)
    var x = ImgF32Ptr(unsafe_from_address=src)
    var g = ImgF32Ptr(unsafe_from_address=Int(g0.unsafe_ptr()))
    var h = ImgF32Ptr(unsafe_from_address=Int(g1.unsafe_ptr()))
    var s = ImgI32Ptr(unsafe_from_address=Int(s0.unsafe_ptr()))
    var r = ImgI32Ptr(unsafe_from_address=Int(s1.unsafe_ptr()))
    var sites = p.sites
    var tasks = host_predict_task_count_work(n, n)
    var chunk = host_predict_chunk(n, tasks)

    def start(u: Int) {imm x, imm g, imm s, imm n, imm chunk, imm sites}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            var zero = x[t] == Float32(0)
            g[t] = Float32(0) if zero else mi_inf()
            if sites:
                s[t] = Int32(t) if zero else Int32(-1)

    host_parallelize(start, tasks)
    for a in range(len(p.dims)):  # driver-loop: over the array's axes
        if p.dims[a] <= 1:
            continue
        if p.metric == NDI_EUCLIDEAN:
            _pass[NDI_EUCLIDEAN](p, a, g, h, s, r)
        elif p.metric == NDI_TAXICAB:
            _pass[NDI_TAXICAB](p, a, g, h, s, r)
        else:
            _pass[NDI_CHESSBOARD](p, a, g, h, s, r)
        swap(g, h)
        swap(s, r)
    if p.distances != 0 and p.metric == NDI_EUCLIDEAN:
        var reals = ImgF32Ptr(unsafe_from_address=p.distances)

        def roots(u: Int) {imm g, imm reals, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                reals[t] = ndi_distance_root(g[t])

        host_parallelize(roots, tasks)
    elif p.distances != 0:
        var whole = ImgI32Ptr(unsafe_from_address=p.distances)

        def counts(u: Int) {imm g, imm whole, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                whole[t] = ndi_distance_count(g[t])

        host_parallelize(counts, tasks)
    if p.sites:
        var where = ImgI32Ptr(unsafe_from_address=p.indices)
        for a in range(len(p.dims)):  # driver-loop: over the array's axes
            var stride = p.strides[a]
            var d = p.dims[a]
            var axis = where + a * n

            def place(u: Int) {imm s, imm axis, imm stride, imm d, imm n, imm chunk}:
                for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                    axis[t] = ndi_distance_index(s[t], stride, d)

            host_parallelize(place, tasks)
    _ = len(g0)  # read through the pointers above
    _ = len(g1)
    _ = len(s0)
    _ = len(s1)
