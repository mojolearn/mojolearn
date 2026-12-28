# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""CONNECTED FEATURES AND FILLED HOLES IN ANY NUMBER OF DIMENSIONS ON THE HOST COLUMN (lane w753a, 2026-12-23):
image/ndi_label_device.mojo's steps over the host's cores, contiguous tasks of elements, each writing only its own words.
HOST ONLY."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import HostF32Ptr, host_predict_chunk, host_predict_task_count_work
from image.host.ndi_binary_host import ndi_run_binary_host
from image.host.ndi_words import ndi_words as _at
from image.ndi_binary import ndi_fill_program
from image.ndi_label import (
    NDI_LABEL_NONE, NdiLabelPlan, ndi_fill_dims, ndi_fill_element, ndi_label_point, ndi_label_start,
)
from image.resample_body import ImgI32Ptr


def ndi_label_host(a: List[Int], p: List[Int]) -> Int:
    """The int32 labels of the float32 array a[0] into a[1]; the number of features."""
    var plan = NdiLabelPlan(p)
    var n = plan.n
    var rank = plan.rank
    var m = plan.count
    var x = HostF32Ptr(unsafe_from_address=a[0])
    var one = List[Int32](unsafe_uninit_length=n)
    var two = List[Int32](unsafe_uninit_length=n)
    var src = _at(one)
    var dst = _at(two)
    var g = _at(plan.words)
    var tasks = host_predict_task_count_work(n, n * (m + 1) * rank)
    var chunk = host_predict_chunk(n, tasks)
    var found = List[Int32](length=tasks, fill=Int32(0))
    var f = _at(found)

    def start(u: Int) {imm x, imm src, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            src[unsafe_offset=t] = ndi_label_start(x[unsafe_offset=t], t)

    host_parallelize(start, tasks)
    while True:  # driver-loop: over the steps, until one changes nothing

        def step(u: Int) {imm src, imm dst, imm g, imm f, imm rank, imm m, imm n, imm chunk}:
            var changed = Int32(0)
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                var least = ndi_label_point(src, g, rank, m, t)
                dst[unsafe_offset=t] = least
                if least != src[unsafe_offset=t]:
                    changed = Int32(1)
            f[unsafe_offset=u] = changed

        host_parallelize(step, tasks)
        swap(src, dst)
        var some = False
        for u in range(tasks):  # driver-loop: over the tasks' words
            if found[u] != 0:
                some = True
        if not some:
            break

    # `src` and `dst` hold the same numbers: `dst` takes the features that start before each task's own
    def count(u: Int) {imm src, imm f, imm n, imm chunk}:
        var here = Int32(0)
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            if src[unsafe_offset=t] == Int32(t):
                here += Int32(1)
        f[unsafe_offset=u] = here

    host_parallelize(count, tasks)
    var total = Int32(0)
    for u in range(tasks):  # driver-loop: over the tasks' counts
        var here = found[u]
        found[u] = total
        total += here

    def rank_firsts(u: Int) {imm src, imm dst, imm f, imm n, imm chunk}:
        var at = f[unsafe_offset=u]
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            if src[unsafe_offset=t] == Int32(t):
                at += Int32(1)
                dst[unsafe_offset=t] = at

    host_parallelize(rank_firsts, tasks)
    var y = ImgI32Ptr(unsafe_from_address=a[1])

    def number(u: Int) {imm src, imm dst, imm y, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            y[unsafe_offset=t] = Int32(0) if src[unsafe_offset=t] == NDI_LABEL_NONE else dst[unsafe_offset=Int(src[unsafe_offset=t])]

    host_parallelize(number, tasks)
    _ = len(one)  # read through the pointers above
    _ = len(two)
    _ = len(plan.words)
    return Int(total)


def ndi_fill_host(a: List[Int], p: List[Int]) raises:
    """The float32 array a[0] with its holes filled into the uint8 words a[1]."""
    ndi_run_binary_host([a[0]], ndi_fill_program(ndi_fill_dims(p), ndi_fill_element(p)), a[1])
