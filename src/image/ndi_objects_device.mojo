# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""find_objects AND value_indices ON THE DEVICE (lane w753a, 2026-12-23): the steps of image/ndi_objects.mojo as
launches, a thread an element or a place. One upload of the array; of find_objects the largest label (when it is asked)
and the boxes come back, of value_indices the number of values, their runs and their positions."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.device_lent import device_view
from core.device_sort64 import device_sort_ids64
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.neural_context import process_ctx
from core.transfer import transfer_download_list, transfer_upload_list, transfer_upload_ptr
from image.ndi_device import _gid, _grid
from image.ndi_fourier import NdiU64Ptr
from image.ndi_objects import (
    NdiObjectsColumn, NdiValuesColumn, OBJECT_CHUNK, object_corners, object_most, value_same, value_whole,
)
from image.patches_body import ImgI64Ptr
from image.resample_body import ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB

comptime _U32Ptr = MutPointer[UInt32, MutAnyOrigin]


def object_most_kernel(x: NdiU64Ptr, top: ImgI32Ptr, n: Int32, chunks: Int32):
    var c = _gid()
    if c < Int(chunks):
        object_most(x, Int(n), c, top)


def object_corners_kernel(x: NdiU64Ptr, g: ImgI32Ptr, low: ImgI32Ptr, high: ImgI32Ptr, rank: Int32, m: Int32,
                          n: Int32):
    var t = _gid()
    if t < Int(n):
        object_corners(x, g, Int(rank), Int(m), low, high, t)


def value_whole_kernel(x: NdiU64Ptr, flag: ImgI32Ptr, n: Int32):
    """flag[0] = 1 when an element is no whole number (every writer stores the same word)."""
    var t = _gid()
    if t < Int(n) and not value_whole(x[unsafe_offset=t]):
        flag[unsafe_offset=0] = Int32(1)


def value_start_kernel(x: NdiU64Ptr, ids: _U32Ptr, mark: ImgI32Ptr, n: Int32):
    """mark[t] = 1 where a run of equal values starts; the word past the last place is 0."""
    var t = _gid()
    if t > Int(n):
        return
    if t == Int(n):
        mark[unsafe_offset=t] = Int32(0)
    elif t == 0:
        mark[unsafe_offset=t] = Int32(1)
    else:
        mark[unsafe_offset=t] = Int32(0) if value_same(x[unsafe_offset=Int(ids[unsafe_offset=t])], x[unsafe_offset=Int(ids[unsafe_offset=t - 1])]) else Int32(1)


def value_run_kernel(x: NdiU64Ptr, ids: _U32Ptr, before: ImgI32Ptr, start: ImgI32Ptr, value: NdiU64Ptr, n: Int32):
    """The first place and the value of every run, from the runs started before each place."""
    var t = _gid()
    if t < Int(n) and before[unsafe_offset=t + 1] != before[unsafe_offset=t]:
        start[unsafe_offset=Int(before[unsafe_offset=t])] = Int32(t)
        value[unsafe_offset=Int(before[unsafe_offset=t])] = x[unsafe_offset=Int(ids[unsafe_offset=t])]


def value_place_kernel(ids: _U32Ptr, dst: ImgI64Ptr, n: Int32, stride: Int32, d: Int32, axis: Int32):
    """The ordered elements' positions on one axis, the words axis n + t."""
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=Int(axis) * Int(n) + t] = Int64((Int(ids[unsafe_offset=t]) // Int(stride)) % Int(d))


@always_inline
def _word[dt: DType](buffer: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A buffer as a launch argument."""
    return buffer.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


def _lent(ctx: DeviceContext, address: Int, n: Int, there: Bool) raises -> DeviceBuffer[DType.uint64]:
    """n float64 words as their bits: uploaded, or (`there`) read where they lie; no launch writes them."""
    if there:
        return device_view[DType.uint64](ctx, address, n)
    return transfer_upload_ptr[DType.uint64](
        ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=address), n, n)


struct NdiObjectsDevice(NdiObjectsColumn):
    """The array of one find_objects call."""
    var ctx: DeviceContext
    var x: DeviceBuffer[DType.uint64]
    var n: Int

    def __init__(out self, address: Int, n: Int, there: Bool) raises:
        self.ctx = process_ctx[IMG_CTX_SLOT]()
        self.x = _lent(self.ctx, address, n, there)
        self.n = n

    def most(self) raises -> Int:
        """The largest label, 0 when none is above it."""
        var top = self.ctx.enqueue_create_buffer[DType.int32](1)
        self.ctx.enqueue_memset(top, Int32(0))
        var chunks = (self.n + OBJECT_CHUNK - 1) // OBJECT_CHUNK
        self.ctx.enqueue_function[object_most_kernel](
            _word(self.x), _word(top), Int32(self.n), Int32(chunks), grid_dim=_grid(chunks), block_dim=IMG_TPB)
        var found = transfer_download_list[DType.int32](self.ctx, top, 1)
        _ = top^
        return Int(found[0])

    def boxes(self, g: List[Int32], m: Int, mut low: List[Int32], mut high: List[Int32]) raises:
        """The lowest and the highest position of labels 1 .. m on each axis; a label that is not there keeps the
        largest word below and -1 above."""
        var rank = len(g) // 2
        var words = transfer_upload_list[DType.int32](self.ctx, g, len(g), len(g))
        var below = self.ctx.enqueue_create_buffer[DType.int32](m * rank)
        var above = self.ctx.enqueue_create_buffer[DType.int32](m * rank)
        self.ctx.enqueue_memset(below, Int32.MAX)
        self.ctx.enqueue_memset(above, Int32(-1))
        self.ctx.enqueue_function[object_corners_kernel](
            _word(self.x), _word(words), _word(below), _word(above), Int32(rank), Int32(m), Int32(self.n),
            grid_dim=_grid(self.n), block_dim=IMG_TPB)
        low = transfer_download_list[DType.int32](self.ctx, below, m * rank)
        high = transfer_download_list[DType.int32](self.ctx, above, m * rank)
        _ = above^
        _ = below^
        _ = words^


struct NdiValuesDevice(NdiValuesColumn):
    """The elements of one value_indices call in the order of their values."""
    var ctx: DeviceContext
    var places: DeviceBuffer[DType.int64]  # the ordered positions, one stretch of n words an axis
    var n: Int
    var whole: Bool  # every element is a whole number (else nothing below is made)
    var starts: List[Int32]  # each run's first place, then n
    var values: List[UInt64]

    def __init__(out self, address: Int, n: Int, dims: List[Int], strides: List[Int], there: Bool) raises:
        var ctx = process_ctx[IMG_CTX_SLOT]()
        var rank = len(dims)
        var x = _lent(ctx, address, n, there)
        var flag = ctx.enqueue_create_buffer[DType.int32](1)
        ctx.enqueue_memset(flag, Int32(0))
        ctx.enqueue_function[value_whole_kernel](_word(x), _word(flag), Int32(n), grid_dim=_grid(n), block_dim=IMG_TPB)
        var found = transfer_download_list[DType.int32](ctx, flag, 1)
        _ = flag^
        self.n = n
        self.whole = found[0] == 0
        self.starts = List[Int32]()
        self.values = List[UInt64]()
        if not self.whole:
            self.places = ctx.enqueue_create_buffer[DType.int64](1)
            _ = x^
            self.ctx = ctx^
            return
        var ids = ctx.enqueue_create_buffer[DType.uint32](n)
        device_sort_ids64(ctx, x, n, ids)
        var before = ctx.enqueue_create_buffer[DType.int32](n + 1)
        ctx.enqueue_function[value_start_kernel](
            _word(x), _word(ids), _word(before), Int32(n), grid_dim=_grid(n + 1), block_dim=IMG_TPB)
        var sums = ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(n + 1), 1))
        frs_exclusive_scan(ctx, before, n + 1, sums)
        var last = before.create_sub_buffer[DType.int32](n, 1)
        var total = transfer_download_list[DType.int32](ctx, last, 1)
        var runs = Int(total[0])
        var start = ctx.enqueue_create_buffer[DType.int32](runs)
        var value = ctx.enqueue_create_buffer[DType.uint64](runs)
        ctx.enqueue_function[value_run_kernel](
            _word(x), _word(ids), _word(before), _word(start), _word(value), Int32(n), grid_dim=_grid(n),
            block_dim=IMG_TPB)
        self.places = ctx.enqueue_create_buffer[DType.int64](rank * n)
        for a in range(rank):  # driver-loop: over the array's axes
            ctx.enqueue_function[value_place_kernel](
                _word(ids), _word(self.places), Int32(n), Int32(strides[a]), Int32(dims[a]), Int32(a),
                grid_dim=_grid(n), block_dim=IMG_TPB)
        self.starts = transfer_download_list[DType.int32](ctx, start, runs)
        self.starts.append(Int32(n))
        self.values = transfer_download_list[DType.uint64](ctx, value, runs)
        _ = value^
        _ = start^
        _ = last^
        _ = sums^
        _ = before^
        _ = ids^
        _ = x^
        self.ctx = ctx^

    def all_whole(self) -> Bool:
        return self.whole

    def runs(self) -> List[Int32]:
        return self.starts.copy()

    def distinct(self) -> List[UInt64]:
        return self.values.copy()

    def store(self, axis: Int, first: Int, count: Int, address: Int) raises:
        """The positions on one axis of the places first .. first + count - 1 into the caller's int64 words."""
        var part = self.places.create_sub_buffer[DType.int64](axis * self.n + first, count)
        self.ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=address), src_buf=part)
        _ = part^

    def finish(self) raises:
        self.ctx.synchronize()
