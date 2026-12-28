# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""WHERE THE LABELS AND THE VALUES OF AN ARRAY LIE (lane w753a, 2026-12-23): scipy.ndimage's find_objects and
value_indices, one element's or one place's work each, written once for the kernels (image/ndi_objects_device.mojo) and
the host loops (image/host/ndi_objects_host.mojo).

find_objects: each element lowers the lowest and raises the highest position of its label on every axis by atomic
integer minima and maxima, exact in any order.
value_indices: the elements ordered by value, then by position (the shared sorts, core/device_sort64.mojo and
core/host_sort64.mojo); a run of equal values is one answer, its positions ascending as scipy's."""
from std.atomic import Atomic
from std.memory import bitcast

from core.d64_words import D64, dabs, deq, dfloor, disnan, dlt, dto_int
from image.ndi_fourier import NdiU64Ptr
from image.resample_body import ImgI32Ptr

#: One past the largest label and the largest whole number an int32 word and a float64 word hold exactly.
comptime _LABEL_END = bitcast[DType.uint64](Float64(2147483648.0))
comptime _WHOLE_END = bitcast[DType.uint64](Float64(9007199254740992.0))
#: The elements one thread or task step reads for the largest label.
comptime OBJECT_CHUNK = 1024


trait NdiObjectsColumn(Deinitable, Movable):
    """find_objects over one array of n float64 words, on a column. `there`: the words are device memory (lane w912; never on
    the host's)."""

    def __init__(out self, address: Int, n: Int, there: Bool) raises:
        ...

    def most(self) raises -> Int:
        """The largest label, 0 when none is above it."""
        ...

    def boxes(self, g: List[Int32], m: Int, mut low: List[Int32], mut high: List[Int32]) raises:
        """The lowest and the highest position of labels 1 .. m on each axis; a label that is not there keeps the
        largest word below and -1 above. `g`: the array's lengths, then its steps."""
        ...


trait NdiValuesColumn(Deinitable, Movable):
    """value_indices over one array of n float64 words, on a column: the elements ordered by value, then position."""

    def __init__(out self, address: Int, n: Int, dims: List[Int], strides: List[Int], there: Bool) raises:
        ...

    def all_whole(self) -> Bool:
        """Whether every element is a whole number; else there are no runs."""
        ...

    def runs(self) -> List[Int32]:
        """Each run's first place, then n."""
        ...

    def distinct(self) -> List[UInt64]:
        """Each run's value."""
        ...

    def store(self, axis: Int, first: Int, count: Int, address: Int) raises:
        """The positions on one axis of the places first .. first + count - 1 into the caller's int64 words, there when
        `finish` returns."""
        ...

    def finish(self) raises:
        ...


@always_inline
def object_label(v: D64) -> Int:
    """An element's label: its whole part, 0 for one no int32 word holds."""
    if disnan(v) or not dlt(dabs(v), _LABEL_END):
        return 0
    return dto_int(v)


@always_inline
def object_most(x: NdiU64Ptr, n: Int, chunk: Int, top: ImgI32Ptr):
    """The largest label of a chunk of the elements into top[0]."""
    var most = 0
    for t in range(chunk * OBJECT_CHUNK, min((chunk + 1) * OBJECT_CHUNK, n)):  # native data loop (one chunk)
        most = max(most, object_label(x[unsafe_offset=t]))
    _ = Atomic.max(top, Int32(most))


@always_inline
def object_corners(x: NdiU64Ptr, g: ImgI32Ptr, rank: Int, m: Int, low: ImgI32Ptr, high: ImgI32Ptr, t: Int):
    """Element t's position into the box of its label, 1 .. m. `g`: the array's lengths, then its steps."""
    var l = object_label(x[unsafe_offset=t]) - 1
    if l < 0 or l >= m:
        return
    for a in range(rank):  # small-loop(rank <= NDI_MAX_RANK)
        var c = Int32((t // Int(g[unsafe_offset=rank + a])) % Int(g[unsafe_offset=a]))
        _ = Atomic.min(low.unsafe_offset(l * rank).unsafe_offset(a), c)
        _ = Atomic.max(high.unsafe_offset(l * rank).unsafe_offset(a), c)


@always_inline
def value_same(a: D64, b: D64) -> Bool:
    """Whether two whole numbers are one: equal words, or the two zeros."""
    return a == b or ((a | b) << 1) == 0


@always_inline
def value_whole(v: D64) -> Bool:
    """Whether v is a whole number a float64 word holds exactly."""
    return not disnan(v) and dlt(dabs(v), _WHOLE_END) and deq(dfloor(v), v)
