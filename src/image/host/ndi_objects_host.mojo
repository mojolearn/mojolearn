# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""find_objects AND value_indices ON THE HOST COLUMN (lane w753a, 2026-12-23): the steps of image/ndi_objects.mojo over
the host's cores, the cells the device's launches run (image/ndi_objects_device.mojo). HOST ONLY."""
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from core.host_sort64 import host_sort_ids64
from image.host.ndi_words import ndi_words as _at
from image.ndi_fourier import NdiU64Ptr
from image.ndi_objects import (
    NdiObjectsColumn, NdiValuesColumn, OBJECT_CHUNK, object_corners, object_most, value_same, value_whole,
)
from image.patches_body import ImgI64Ptr
from image.resample_body import ImgI32Ptr

comptime _WP = MutPointer[Int, MutAnyOrigin]


def _places(order: List[Int]) -> _WP:
    """The ordered positions (core/host_sort64.mojo answers Int, which image/host/ndi_words.mojo does not take)."""
    return order.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


struct NdiObjectsHost(NdiObjectsColumn):
    """The array of one find_objects call."""
    var x: Int
    var n: Int

    def __init__(out self, address: Int, n: Int, there: Bool) raises:
        self.x = address
        self.n = n

    def most(self) raises -> Int:
        """The largest label, 0 when none is above it."""
        var top = List[Int32](length=1, fill=Int32(0))
        var chunks = (self.n + OBJECT_CHUNK - 1) // OBJECT_CHUNK
        var tasks = host_predict_task_count_work(chunks, self.n)
        var part = host_predict_chunk(chunks, tasks)
        var x = NdiU64Ptr(unsafe_from_address=self.x)
        var w: ImgI32Ptr = _at(top)
        var n = self.n

        def task(u: Int) {imm x, imm w, imm n, imm chunks, imm part}:
            for c in range(u * part, min((u + 1) * part, chunks)):  # this task's chunks
                object_most(x, n, c, w)

        host_parallelize(task, tasks)
        return Int(top[0])

    def boxes(self, g: List[Int32], m: Int, mut low: List[Int32], mut high: List[Int32]) raises:
        """The lowest and the highest position of labels 1 .. m on each axis; a label that is not there keeps the
        largest word below and -1 above."""
        var rank = len(g) // 2
        low = List[Int32](length=m * rank, fill=Int32.MAX)
        high = List[Int32](length=m * rank, fill=Int32(-1))
        var n = self.n
        var tasks = host_predict_task_count_work(n, n * 2 * rank)
        var chunk = host_predict_chunk(n, tasks)
        var x = NdiU64Ptr(unsafe_from_address=self.x)
        var words: ImgI32Ptr = _at(g)
        var below: ImgI32Ptr = _at(low)
        var above: ImgI32Ptr = _at(high)

        def task(u: Int) {imm x, imm words, imm below, imm above, imm rank, imm m, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                object_corners(x, words, rank, m, below, above, t)

        host_parallelize(task, tasks)


struct NdiValuesHost(NdiValuesColumn):
    """The elements of one value_indices call in the order of their values."""
    var order: List[Int]
    var dims: List[Int]
    var strides: List[Int]
    var whole: Bool  # every element is a whole number (else nothing below is made)
    var starts: List[Int32]  # each run's first place, then n
    var values: List[UInt64]

    def __init__(out self, address: Int, n: Int, dims: List[Int], strides: List[Int], there: Bool) raises:
        self.order = List[Int]()
        self.dims = dims.copy()
        self.strides = strides.copy()
        self.starts = List[Int32]()
        self.values = List[UInt64]()
        var x = NdiU64Ptr(unsafe_from_address=address)
        var tasks = host_predict_task_count_work(n, n)
        var chunk = host_predict_chunk(n, tasks)
        var found = List[Int32](length=tasks, fill=Int32(0))
        var f: ImgI32Ptr = _at(found)

        def check(u: Int) {imm x, imm f, imm n, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements, until one is no whole number
                if not value_whole(x[unsafe_offset=t]):
                    f[unsafe_offset=u] = Int32(1)
                    return

        host_parallelize(check, tasks)
        self.whole = True
        for u in range(tasks):  # driver-loop: over the tasks' words
            if found[u] != 0:
                self.whole = False
        if not self.whole:
            return
        self.order = host_sort_ids64(MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=address), n)
        var o = _places(self.order)

        def count(u: Int) {imm x, imm o, imm f, imm n, imm chunk}:
            var here = 0
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's places
                if _starts(x, o, t):
                    here += 1
            f[unsafe_offset=u] = Int32(here)

        host_parallelize(count, tasks)
        var runs = 0
        for u in range(tasks):  # driver-loop: over the tasks' counts
            var here = Int(found[u])
            found[u] = Int32(runs)
            runs += here
        self.starts = List[Int32](length=runs + 1, fill=Int32(n))
        self.values = List[UInt64](length=runs, fill=UInt64(0))
        var s: ImgI32Ptr = _at(self.starts)
        var v: NdiU64Ptr = _at(self.values)

        def fill(u: Int) {imm x, imm o, imm f, imm s, imm v, imm n, imm chunk}:
            var at = Int(f[unsafe_offset=u])
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's places
                if _starts(x, o, t):
                    s[unsafe_offset=at] = Int32(t)
                    v[unsafe_offset=at] = x[unsafe_offset=o[unsafe_offset=t]]
                    at += 1

        host_parallelize(fill, tasks)
        _ = len(found)

    def all_whole(self) -> Bool:
        return self.whole

    def runs(self) -> List[Int32]:
        return self.starts.copy()

    def distinct(self) -> List[UInt64]:
        return self.values.copy()

    def store(self, axis: Int, first: Int, count: Int, address: Int) raises:
        """The positions on one axis of the places first .. first + count - 1 into the caller's int64 words."""
        var y = ImgI64Ptr(unsafe_from_address=address)
        var o = _places(self.order)
        var stride = self.strides[axis]
        var d = self.dims[axis]
        var tasks = host_predict_task_count_work(count, count)
        var chunk = host_predict_chunk(count, tasks)

        def task(u: Int) {imm y, imm o, imm stride, imm d, imm first, imm count, imm chunk}:
            for i in range(u * chunk, min((u + 1) * chunk, count)):  # this task's places
                y[unsafe_offset=i] = Int64((o[unsafe_offset=first + i] // stride) % d)

        host_parallelize(task, tasks)

    def finish(self) raises:
        pass


@always_inline
def _starts(x: NdiU64Ptr, order: _WP, t: Int) -> Bool:
    """Whether a run of equal values starts at place t."""
    return t == 0 or not value_same(x[unsafe_offset=order[unsafe_offset=t]], x[unsafe_offset=order[unsafe_offset=t - 1]])
