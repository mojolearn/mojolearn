# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MEASUREMENTS OF LABELLED ARRAYS ON THE HOST COLUMN (lane w753, 2026-12-23): the steps of image/ndi_measure.mojo
over the host's cores, the cells the device's launches run (image/ndi_measure_device.mojo). The order by group is one
answer whatever makes it: here each task counts its own stretch of elements, the counts are placed group by group and
task by task, and each task writes its elements in turn. HOST ONLY."""
from std.builtin.sort import sort

from core.d64_words import D64_ZERO, ddiv, dfrom_int, dlt, dv, dw
from core.host_parallel import host_parallelize
from core.host_predict_threads import host_predict_chunk, host_predict_task_count_work
from image.host.ndi_words import ndi_words
from image.ndi_fourier import NdiU64Ptr
from image.ndi_measure import (
    MEASURE_SQUARES, measure_answer, measure_bin, measure_chunk, measure_chunk_length, measure_chunks, measure_group,
    measure_join, measure_key, measure_median, measure_place, measure_spread,
)
from image.ndi_measure_plan import NdiLent, NdiMeasure, NdiMeasureColumn, measure_groups_into
from image.patches_body import ImgI64Ptr
from image.resample_body import ImgI32Ptr
from optimize.program_request import ProgramRequest

comptime _F64Ptr = MutPointer[Float64, MutAnyOrigin]


def _spread(lent: NdiLent, n: Int) -> List[UInt64]:
    """The n elements of a lent array that is broadcast; none for one that has the common shape."""
    if len(lent.spread) == 0:
        return List[UInt64]()
    var rank = len(lent.spread) // 3
    var whole = List[UInt64](unsafe_uninit_length=n)
    var tasks = host_predict_task_count_work(n, n * rank)
    var chunk = host_predict_chunk(n, tasks)
    var src = NdiU64Ptr(unsafe_from_address=lent.address)
    var dst: NdiU64Ptr = ndi_words(whole)
    var g: ImgI32Ptr = ndi_words(lent.spread)

    def task(u: Int) {imm src, imm dst, imm g, imm rank, imm n, imm chunk}:
        for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
            dst[unsafe_offset=t] = src[unsafe_offset=measure_spread(g, rank, t)]

    host_parallelize(task, tasks)
    return whole^


struct NdiMeasureHost(NdiMeasureColumn):
    var plan: NdiMeasure
    var x: Int  # the address of the n elements: the caller's, or `own`'s
    var own: List[UInt64]  # the elements of an array that is broadcast
    var order: List[Int32]  # the positions in order
    var start: List[Int32]
    var chunks: List[Int32]  # each group's first chunk, then the number of chunks
    var part: List[UInt64]
    var held: List[List[UInt64]]
    var words: List[UInt64]
    var width: Int
    var length: Int  # the elements of a chunk

    def __init__(out self, plan: NdiMeasure, by_value: Bool) raises:
        """The elements ordered by group (`by_value`: by value within it), and the groups' bounds."""
        var n = plan.n
        var k = plan.groups()
        self.plan = plan.copy()
        self.own = _spread(plan.x, n)
        self.x = Int(self.own.unsafe_ptr()) if len(self.own) > 0 else plan.x.address
        var repeated = _spread(plan.labels, n)
        self.order = List[Int32](unsafe_uninit_length=n)
        self.start = List[Int32](length=k + 1, fill=Int32(0))
        self.chunks = List[Int32](length=k + 1, fill=Int32(0))
        self.words = List[UInt64]()
        self.width = 1
        self.length = measure_chunk_length(n)
        self.held = List[List[UInt64]]()
        for _ in range(2):  # driver-loop: over the two slots
            self.held.append(List[UInt64](length=2 * k, fill=UInt64(0)))
        var group = List[Int32](unsafe_uninit_length=n)
        var tasks = host_predict_task_count_work(n, n * 16)
        var chunk = host_predict_chunk(n, tasks)
        var table = List[Int32](length=tasks * (k + 1), fill=Int32(0))
        var labels_at = Int(repeated.unsafe_ptr()) if len(repeated) > 0 else plan.labels.address
        var labels = NdiU64Ptr(unsafe_from_address=labels_at if labels_at != 0 else self.x)
        var keys: NdiU64Ptr = ndi_words(self.plan.keys)
        var g: ImgI32Ptr = ndi_words(group)
        var c: ImgI32Ptr = ndi_words(table)
        var o: ImgI32Ptr = ndi_words(self.order)
        var rule = 0 if labels_at == 0 else (1 if plan.positive else 2)

        def count(u: Int) {imm labels, imm keys, imm g, imm c, imm n, imm k, imm chunk, imm rule}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                var at = 0
                if rule == 1:
                    at = 0 if dlt(D64_ZERO, labels[unsafe_offset=t]) else k
                elif rule == 2:
                    at = measure_group(labels[unsafe_offset=t], keys, k)
                g[unsafe_offset=t] = Int32(at)
                c[unsafe_offset=u * (k + 1) + at] += Int32(1)

        host_parallelize(count, tasks)
        var before = Int32(0)
        for at in range(k + 1):  # driver-loop: over the groups' counts, each task's in turn
            self.start[at] = before
            for u in range(tasks):  # driver-loop: over the tasks' counts
                var here = c[unsafe_offset=u * (k + 1) + at]
                c[unsafe_offset=u * (k + 1) + at] = before
                before += here

        def place(u: Int) {imm g, imm c, imm o, imm n, imm k, imm chunk}:
            for t in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements, in their order
                var slot = u * (k + 1) + Int(g[unsafe_offset=t])
                o[unsafe_offset=Int(c[unsafe_offset=slot])] = Int32(t)
                c[unsafe_offset=slot] += Int32(1)

        host_parallelize(place, tasks)
        _ = len(repeated)
        _ = len(group)
        _ = len(table)
        var total = 0
        for at in range(k):  # driver-loop: over the groups
            self.chunks[at] = Int32(total)
            total += measure_chunks(Int(self.start[at + 1]) - Int(self.start[at]), self.length)
        self.chunks[k] = Int32(total)
        self.part = List[UInt64](length=2 * max(total, 1), fill=UInt64(0))
        if by_value:
            _order_by_value(self.x, self.order, self.start, k, n)

    def fold[KIND: Int](mut self, slot: Int, axis: Int) raises:
        var k = self.plan.groups()
        var x = NdiU64Ptr(unsafe_from_address=self.x)
        var o: ImgI32Ptr = ndi_words(self.order)
        var s: ImgI32Ptr = ndi_words(self.start)
        var c: ImgI32Ptr = ndi_words(self.chunks)
        var p: NdiU64Ptr = ndi_words(self.part)
        var sums: NdiU64Ptr = ndi_words(self.held[0])
        var held: NdiU64Ptr = ndi_words(self.held[slot])
        var stride = self.plan.strides[axis]
        var d = self.plan.dims[axis]
        var total = Int(self.chunks[k])
        var tasks = host_predict_task_count_work(total, self.plan.n)
        var chunk = host_predict_chunk(total, tasks)

        var length = self.length

        def folds(u: Int) {imm x, imm o, imm s, imm c, imm p, imm sums, imm k, imm stride, imm d, imm total, imm chunk,
                           imm length}:
            var g = 0
            for at in range(u * chunk, min((u + 1) * chunk, total)):  # this task's chunks
                while Int(c[unsafe_offset=g + 1]) <= at:
                    g += 1
                var first = Int(s[unsafe_offset=g]) + (at - Int(c[unsafe_offset=g])) * length
                var centre = D64_ZERO
                comptime if KIND == MEASURE_SQUARES:
                    centre = ddiv(sums[unsafe_offset=2 * g], dfrom_int(Int(s[unsafe_offset=g + 1]) - Int(s[unsafe_offset=g])))
                measure_chunk[KIND](x, o, first, min(first + length, Int(s[unsafe_offset=g + 1])), centre, stride, d, p, at)

        if total > 0:
            host_parallelize(folds, tasks)
        var gtasks = host_predict_task_count_work(k, k + total)
        var gchunk = host_predict_chunk(k, gtasks)

        def joins(u: Int) {imm p, imm c, imm held, imm k, imm gchunk}:
            for g in range(u * gchunk, min((u + 1) * gchunk, k)):  # this task's groups
                measure_join[KIND](p, Int(c[unsafe_offset=g]), Int(c[unsafe_offset=g + 1]), held, g)

        host_parallelize(joins, gtasks)

    def begin(mut self, width: Int) raises:
        self.width = width
        self.words = List[UInt64](length=len(self.plan.wanted) * width, fill=UInt64(0))

    def answer(mut self, slot: Int, how: Int, at: Int) raises:
        for j in range(len(self.plan.wanted)):  # driver-loop: over the labels asked for
            var g = Int(self.plan.wanted[j])
            self.words[j * self.width + at] = measure_answer(
                self.held[slot][2 * g], Int(self.start[g + 1]) - Int(self.start[g]), self.held[0][2 * g], how)

    def finish(mut self, dst: Int, stays: Bool) raises:
        var y = MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst)
        for j in range(len(self.words)):  # driver-loop: over the labels asked for
            y[unsafe_offset=j] = self.words[j]

    def places(mut self, slot: Int, dst: Int) raises:
        var y = ImgI64Ptr(unsafe_from_address=dst)
        var rank = len(self.plan.dims)
        for j in range(len(self.plan.wanted)):  # driver-loop: over the labels asked for
            for a in range(rank):  # small-loop(the array's axes)
                y[unsafe_offset=j * rank + a] = measure_place(self.held[slot][2 * Int(self.plan.wanted[j]) + 1],
                                                self.plan.strides[a], self.plan.dims[a])

    def median(mut self, dst: Int, stays: Bool) raises:
        var y = NdiU64Ptr(unsafe_from_address=dst)
        var x = NdiU64Ptr(unsafe_from_address=self.x)
        var o: ImgI32Ptr = ndi_words(self.order)
        for j in range(len(self.plan.wanted)):  # driver-loop: over the labels asked for
            var g = Int(self.plan.wanted[j])
            y[unsafe_offset=j] = measure_median(x, o, Int(self.start[g]), Int(self.start[g + 1]) - Int(self.start[g]))

    def histogram(mut self, bins: Int, low: Float64, high: Float64, dst: Int, stays: Bool) raises:
        """Each task counts whole groups, or a stretch of one: a task's own table, added up group by group."""
        var k = self.plan.groups()
        var n = Int(self.start[k])  # the elements of a group
        var x = NdiU64Ptr(unsafe_from_address=self.x)
        var o: ImgI32Ptr = ndi_words(self.order)
        var s: ImgI32Ptr = ndi_words(self.start)
        var tasks = host_predict_task_count_work(max(n, 1), n * 16)
        var chunk = host_predict_chunk(max(n, 1), tasks)
        var lo = dw(low)
        var hi = dw(high)
        var bin_of = List[Int32](unsafe_uninit_length=max(n, 1))
        var b: ImgI32Ptr = ndi_words(bin_of)

        def find(u: Int) {imm x, imm o, imm b, imm n, imm chunk, imm bins, imm lo, imm hi}:
            for i in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                b[unsafe_offset=i] = Int32(measure_bin(x[unsafe_offset=Int(o[unsafe_offset=i])], bins, lo, hi))

        host_parallelize(find, tasks)
        var counts = List[Int64](length=k * bins, fill=Int64(0))
        var c: ImgI64Ptr = ndi_words(counts)
        var gtasks = host_predict_task_count_work(k, n)
        var gchunk = host_predict_chunk(k, gtasks)

        def tally(u: Int) {imm b, imm s, imm c, imm k, imm gchunk, imm bins}:
            for g in range(u * gchunk, min((u + 1) * gchunk, k)):  # this task's groups
                for i in range(Int(s[unsafe_offset=g]), Int(s[unsafe_offset=g + 1])):  # the group's elements
                    if b[unsafe_offset=i] >= 0:
                        c[unsafe_offset=g * bins + Int(b[unsafe_offset=i])] += Int64(1)

        host_parallelize(tally, gtasks)
        _ = len(bin_of)
        var y = ImgI64Ptr(unsafe_from_address=dst)
        for j in range(len(self.plan.wanted)):  # driver-loop: over the labels asked for
            for i in range(bins):  # driver-loop: over the bins (a parameter)
                y[unsafe_offset=j * bins + i] = counts[Int(self.plan.wanted[j]) * bins + i]

    def ordered(mut self, mut r: ProgramRequest) raises:
        var n = measure_groups_into(self.start, self.plan.groups(), r)
        if n == 0:
            return
        r.own = List[Float64](unsafe_uninit_length=n)
        var x = NdiU64Ptr(unsafe_from_address=self.x)
        var o: ImgI32Ptr = ndi_words(self.order)
        var v: _F64Ptr = ndi_words(r.own)
        var tasks = host_predict_task_count_work(n, n)
        var chunk = host_predict_chunk(n, tasks)

        def take(u: Int) {imm x, imm o, imm v, imm n, imm chunk}:
            for i in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                v[unsafe_offset=i] = dv(x[unsafe_offset=Int(o[unsafe_offset=i])])

        host_parallelize(take, tasks)
        if not r.passed:
            return
        r.positions = List[Float64](unsafe_uninit_length=n)
        var p: _F64Ptr = ndi_words(r.positions)

        def place(u: Int) {imm o, imm p, imm n, imm chunk}:
            for i in range(u * chunk, min((u + 1) * chunk, n)):  # this task's elements
                p[unsafe_offset=i] = Float64(Int(o[unsafe_offset=i]))

        host_parallelize(place, tasks)


def _order_by_value(x: Int, mut order: List[Int32], start: List[Int32], k: Int, n: Int):
    """Each group's positions ordered by value, then position: the groups run on every core, a group's sort is one
    task's (its order is unique, so the split moves no bit)."""
    var words = NdiU64Ptr(unsafe_from_address=x)
    var o: ImgI32Ptr = ndi_words(order)
    var s: ImgI32Ptr = ndi_words(start)

    def one(g: Int) {imm words, imm o, imm s}:
        var first = Int(s[unsafe_offset=g])
        var count = Int(s[unsafe_offset=g + 1]) - first
        if count < 2:
            return

        def before(a: Int32, b: Int32) {imm words} -> Bool:
            var ka = measure_key(words[unsafe_offset=Int(a)])
            var kb = measure_key(words[unsafe_offset=Int(b)])
            return ka < kb or (ka == kb and a < b)

        sort(Span(unsafe_ptr=o.unsafe_offset(first), length=count), before)

    host_parallelize(one, k, n * 16)
