# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE MEASUREMENTS OF LABELLED ARRAYS ON THE DEVICE (lane w753, 2026-12-23): the steps of image/ndi_measure.mojo as
launches, a thread a cell: the elements' groups, the stable radix sort of core/fast_radix_sort.mojo, the chunks, the
groups, the labels asked for. One upload of the array and its labels; one word (the chunks' number) is read back before
the answers."""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer, DeviceContext

from core.d64_words import D64, D64_ZERO, ddiv, dfrom_int, dlt, dw
from core.device_lent import device_view
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len, frs_exclusive_scan, frs_scan_blocks
from core.member_dtypes import MEMBER_F64, MEMBER_I64
from core.neural_context import process_ctx
from core.transfer import transfer_download_list, transfer_upload_list, transfer_upload_ptr
from image.ndi_fourier import NdiU64Ptr
from image.ndi_measure import (
    MEASURE_SQUARES, measure_answer, measure_bin, measure_chunk, measure_chunk_length, measure_chunks, measure_first,
    measure_group, measure_join, measure_key, measure_median, measure_place, measure_spread,
)
from image.ndi_measure_plan import NdiLent, NdiMeasure, NdiMeasureColumn, measure_groups_into
from image.patches_body import ImgI64Ptr
from image.resample_body import ImgI32Ptr
from image.resample_device import IMG_CTX_SLOT, IMG_TPB, img_stays
from optimize.program_request import ProgramRequest

comptime _U32Ptr = MutPointer[UInt32, MutAnyOrigin]


@always_inline
def _gid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(n: Int) -> Int:
    return max((n + IMG_TPB - 1) // IMG_TPB, 1)


# ---------------------------------------------------------------------------------------------------- kernels


def measure_spread_kernel(src: NdiU64Ptr, dst: NdiU64Ptr, g: ImgI32Ptr, rank: Int32, n: Int32):
    """A broadcast array in the common shape."""
    var t = _gid()
    if t < Int(n):
        dst[unsafe_offset=t] = src[unsafe_offset=measure_spread(g, Int(rank), t)]


def measure_group_kernel(labels: NdiU64Ptr, keys: NdiU64Ptr, group: ImgI32Ptr, n: Int32, k: Int32, rule: Int32):
    """Every element's group; `rule` 0: all in group 0, 1: a label above 0 is group 0, 2: by `keys`."""
    var t = _gid()
    if t >= Int(n):
        return
    if rule == 0:
        group[unsafe_offset=t] = Int32(0)
    elif rule == 1:
        group[unsafe_offset=t] = Int32(0) if dlt(D64_ZERO, labels[unsafe_offset=t]) else Int32(1)
    else:
        group[unsafe_offset=t] = Int32(measure_group(labels[unsafe_offset=t], keys, Int(k)))


def measure_order_kernel(x: NdiU64Ptr, group: ImgI32Ptr, order: _U32Ptr, word: _U32Ptr, n: Int32, what: Int32):
    """The sort word of the element at each place of `order`: `what` 0 or 1 its value's low or high half, 2 its group;
    3 begins the order itself with the positions and their groups."""
    var t = _gid()
    if t >= Int(n):
        return
    if what == 3:
        order[unsafe_offset=t] = UInt32(t)
        word[unsafe_offset=t] = UInt32(Int(group[unsafe_offset=t]))
        return
    var at = Int(order[unsafe_offset=t])
    if what == 2:
        word[unsafe_offset=t] = UInt32(Int(group[unsafe_offset=at]))
    else:
        var key = measure_key(x[unsafe_offset=at])
        word[unsafe_offset=t] = UInt32(key & UInt64(0xFFFFFFFF)) if what == 0 else UInt32(key >> 32)


def measure_start_kernel(word: _U32Ptr, order: _U32Ptr, group: ImgI32Ptr, place: ImgI32Ptr, n: Int32):
    """The ordered groups and positions as int32 words."""
    var t = _gid()
    if t < Int(n):
        group[unsafe_offset=t] = Int32(Int(word[unsafe_offset=t]))
        place[unsafe_offset=t] = Int32(Int(order[unsafe_offset=t]))


def measure_bounds_kernel(group: ImgI32Ptr, start: ImgI32Ptr, chunks: ImgI32Ptr, n: Int32, k: Int32, length: Int32):
    """start[g]: the first ordered place of group g (start[k]: past the last group); chunks[g] its number of chunks."""
    var g = _gid()
    if g > Int(k):
        return
    var first = measure_first(group, Int(n), g)
    start[unsafe_offset=g] = Int32(first)
    chunks[unsafe_offset=g] = Int32(0) if g == Int(k) else Int32(
        measure_chunks(measure_first(group, Int(n), g + 1) - first, Int(length)))


def measure_chunk_kernel[KIND: Int](x: NdiU64Ptr, order: ImgI32Ptr, start: ImgI32Ptr, chunks: ImgI32Ptr,
                                    held: NdiU64Ptr, part: NdiU64Ptr, total: Int32, k: Int32, stride: Int32, d: Int32,
                                    length: Int32):
    """Chunk c of the whole list: its group is the last whose first chunk is not after c."""
    var c = _gid()
    if c >= Int(total):
        return
    var g = measure_first(chunks, Int(k), c + 1) - 1
    var first = Int(start[unsafe_offset=g]) + (c - Int(chunks[unsafe_offset=g])) * Int(length)
    var stop = min(first + Int(length), Int(start[unsafe_offset=g + 1]))
    var centre = D64_ZERO
    comptime if KIND == MEASURE_SQUARES:
        centre = ddiv(held[unsafe_offset=2 * g], dfrom_int(Int(start[unsafe_offset=g + 1]) - Int(start[unsafe_offset=g])))
    measure_chunk[KIND](x, order, first, stop, centre, Int(stride), Int(d), part, c)


def measure_join_kernel[KIND: Int](part: NdiU64Ptr, chunks: ImgI32Ptr, held: NdiU64Ptr, k: Int32):
    var g = _gid()
    if g < Int(k):
        measure_join[KIND](part, Int(chunks[unsafe_offset=g]), Int(chunks[unsafe_offset=g + 1]), held, g)


def measure_answer_kernel(held: NdiU64Ptr, sums: NdiU64Ptr, start: ImgI32Ptr, wanted: ImgI32Ptr, dst: NdiU64Ptr,
                          count: Int32, width: Int32, at: Int32, how: Int32):
    var j = _gid()
    if j < Int(count):
        var g = Int(wanted[unsafe_offset=j])
        dst[unsafe_offset=j * Int(width) + Int(at)] = measure_answer(
            held[unsafe_offset=2 * g], Int(start[unsafe_offset=g + 1]) - Int(start[unsafe_offset=g]), sums[unsafe_offset=2 * g], Int(how))


def measure_place_kernel(held: NdiU64Ptr, wanted: ImgI32Ptr, dst: ImgI64Ptr, count: Int32, rank: Int32, axis: Int32,
                         stride: Int32, d: Int32):
    var j = _gid()
    if j < Int(count):
        dst[unsafe_offset=j * Int(rank) + Int(axis)] = measure_place(held[unsafe_offset=2 * Int(wanted[unsafe_offset=j]) + 1], Int(stride), Int(d))


def measure_median_kernel(x: NdiU64Ptr, order: ImgI32Ptr, start: ImgI32Ptr, wanted: ImgI32Ptr, dst: NdiU64Ptr,
                          count: Int32):
    var j = _gid()
    if j < Int(count):
        var g = Int(wanted[unsafe_offset=j])
        dst[unsafe_offset=j] = measure_median(x, order, Int(start[unsafe_offset=g]), Int(start[unsafe_offset=g + 1]) - Int(start[unsafe_offset=g]))


def measure_zero_kernel(counts: ImgI32Ptr, n: Int32):
    var t = _gid()
    if t < Int(n):
        counts[unsafe_offset=t] = Int32(0)


def measure_bin_kernel(x: NdiU64Ptr, order: ImgI32Ptr, group: ImgI32Ptr, counts: ImgI32Ptr, n: Int32, k: Int32,
                       bins: Int32, low: UInt64, high: UInt64):
    """One added to the bin of each element of a group (integer adds: exact in any order)."""
    var t = _gid()
    if t >= Int(n) or group[unsafe_offset=t] >= k:
        return
    var b = measure_bin(x[unsafe_offset=Int(order[unsafe_offset=t])], Int(bins), low, high)
    if b >= 0:
        _ = Atomic.fetch_add(counts.unsafe_offset(Int(group[unsafe_offset=t]) * Int(bins)).unsafe_offset(b), Int32(1))


def measure_counts_kernel(counts: ImgI32Ptr, wanted: ImgI32Ptr, dst: ImgI64Ptr, total: Int32, bins: Int32):
    var t = _gid()
    if t < Int(total):
        var j = t // Int(bins)
        dst[unsafe_offset=t] = Int64(Int(counts[unsafe_offset=Int(wanted[unsafe_offset=j]) * Int(bins) + t - j * Int(bins)]))


def measure_ordered_kernel(x: NdiU64Ptr, order: ImgI32Ptr, values: NdiU64Ptr, places: NdiU64Ptr, n: Int32, passed: Int32):
    """The element at each place of the order, and with `passed` its position as a float64 number's word."""
    var t = _gid()
    if t >= Int(n):
        return
    var at = Int(order[unsafe_offset=t])
    values[unsafe_offset=t] = x[unsafe_offset=at]
    if passed != 0:
        places[unsafe_offset=t] = dfrom_int(at)


# ---------------------------------------------------------------------------------------------------- the column


@always_inline
def _word[dt: DType](buffer: DeviceBuffer[dt]) -> MutPointer[Scalar[dt], MutAnyOrigin]:
    """A buffer as a launch argument."""
    return buffer.unsafe_ptr().unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin]()


struct NdiMeasureDevice(NdiMeasureColumn):
    var ctx: DeviceContext
    var plan: NdiMeasure
    var x: DeviceBuffer[DType.uint64]
    var group: DeviceBuffer[DType.int32]  # the groups in order
    var order: DeviceBuffer[DType.int32]  # the positions in order
    var start: DeviceBuffer[DType.int32]
    var chunks: DeviceBuffer[DType.int32]
    var wanted: DeviceBuffer[DType.int32]
    var part: DeviceBuffer[DType.uint64]
    var slots: List[DeviceBuffer[DType.uint64]]
    var words: DeviceBuffer[DType.uint64]  # the answer begun
    var width: Int
    var total: Int  # the chunks

    def __init__(out self, plan: NdiMeasure, by_value: Bool) raises:
        """The elements ordered by group (`by_value`: by value within it), and the groups' bounds."""
        var n = plan.n
        var k = plan.groups()
        var ctx = process_ctx[IMG_CTX_SLOT]()
        self.plan = plan.copy()
        self.x = _upload(ctx, plan.x, n)
        self.group = ctx.enqueue_create_buffer[DType.int32](n)
        self.order = ctx.enqueue_create_buffer[DType.int32](n)
        self.start = ctx.enqueue_create_buffer[DType.int32](k + 1)
        self.chunks = ctx.enqueue_create_buffer[DType.int32](k + 1)
        self.wanted = transfer_upload_list[DType.int32](ctx, plan.wanted, len(plan.wanted), max(len(plan.wanted), 1))
        var labels = _upload(ctx, plan.labels, n)
        var keys = transfer_upload_list[DType.uint64](ctx, plan.keys, len(plan.keys), max(len(plan.keys), 1))
        var rule = 0 if plan.labels.address == 0 else (1 if plan.positive else 2)
        ctx.enqueue_function[measure_group_kernel](
            _word(labels), _word(keys), _word(self.group), Int32(n), Int32(k), Int32(rule), grid_dim=_grid(n),
            block_dim=IMG_TPB)
        var word = ctx.enqueue_create_buffer[DType.uint32](n)
        var place = ctx.enqueue_create_buffer[DType.uint32](n)
        var word2 = ctx.enqueue_create_buffer[DType.uint32](n)
        var place2 = ctx.enqueue_create_buffer[DType.uint32](n)
        var counts = ctx.enqueue_create_buffer[DType.int32](frs_counts_len(n))
        ctx.enqueue_function[measure_order_kernel](
            _word(self.x), _word(self.group), _word(place), _word(word), Int32(n), Int32(3), grid_dim=_grid(n),
            block_dim=IMG_TPB)
        if by_value:
            # driver-loop: over the sort's words, the value's two halves and the group (without labels there is one)
            for what in range(3 if rule != 0 else 2):
                ctx.enqueue_function[measure_order_kernel](
                    _word(self.x), _word(self.group), _word(place), _word(word), Int32(n), Int32(what),
                    grid_dim=_grid(n), block_dim=IMG_TPB)
                fast_radix_sort_pairs_u32(ctx, n, word, place, word2, place2, counts)
            if rule == 0:
                ctx.enqueue_function[measure_order_kernel](
                    _word(self.x), _word(self.group), _word(place), _word(word), Int32(n), Int32(2), grid_dim=_grid(n),
                    block_dim=IMG_TPB)
        elif rule != 0:  # (one group is in order as it is)
            fast_radix_sort_pairs_u32(ctx, n, word, place, word2, place2, counts)
        ctx.enqueue_function[measure_start_kernel](
            _word(word), _word(place), _word(self.group), _word(self.order), Int32(n), grid_dim=_grid(n),
            block_dim=IMG_TPB)
        ctx.enqueue_function[measure_bounds_kernel](
            _word(self.group), _word(self.start), _word(self.chunks), Int32(n), Int32(k),
            Int32(measure_chunk_length(n)), grid_dim=_grid(k + 1), block_dim=IMG_TPB)
        var sums = ctx.enqueue_create_buffer[DType.int32](max(frs_scan_blocks(k + 1), 1))
        frs_exclusive_scan(ctx, self.chunks, k + 1, sums)
        var last = self.chunks.create_sub_buffer[DType.int32](k, 1)
        var read_back = transfer_download_list[DType.int32](ctx, last, 1)
        self.total = Int(read_back[0])
        _ = last^
        _ = sums^
        _ = counts^
        _ = place2^
        _ = word2^
        _ = place^
        _ = word^
        _ = keys^
        _ = labels^
        self.part = ctx.enqueue_create_buffer[DType.uint64](2 * max(self.total, 1))
        self.slots = List[DeviceBuffer[DType.uint64]]()
        for _ in range(2):  # driver-loop: over the two slots
            self.slots.append(ctx.enqueue_create_buffer[DType.uint64](2 * k))
        self.words = ctx.enqueue_create_buffer[DType.uint64](1)
        self.width = 1
        self.ctx = ctx^

    def fold[KIND: Int](mut self, slot: Int, axis: Int) raises:
        var k = self.plan.groups()
        if self.total > 0:
            self.ctx.enqueue_function[measure_chunk_kernel[KIND]](
                _word(self.x), _word(self.order), _word(self.start), _word(self.chunks), _word(self.slots[0]),
                _word(self.part), Int32(self.total), Int32(k), Int32(self.plan.strides[axis]),
                Int32(self.plan.dims[axis]), Int32(measure_chunk_length(self.plan.n)), grid_dim=_grid(self.total),
                block_dim=IMG_TPB)
        self.ctx.enqueue_function[measure_join_kernel[KIND]](
            _word(self.part), _word(self.chunks), _word(self.slots[slot]), Int32(k), grid_dim=_grid(k),
            block_dim=IMG_TPB)

    def begin(mut self, width: Int) raises:
        self.width = width
        self.words = self.ctx.enqueue_create_buffer[DType.uint64](max(len(self.plan.wanted) * width, 1))

    def answer(mut self, slot: Int, how: Int, at: Int) raises:
        var count = len(self.plan.wanted)
        self.ctx.enqueue_function[measure_answer_kernel](
            _word(self.slots[slot]), _word(self.slots[0]), _word(self.start), _word(self.wanted), _word(self.words),
            Int32(count), Int32(self.width), Int32(at), Int32(how), grid_dim=_grid(count), block_dim=IMG_TPB)

    def finish(mut self, dst: Int, stays: Bool) raises:
        if stays and len(self.plan.wanted) > 0:
            img_stays[DType.uint64](self.ctx, self.words, dst, len(self.plan.wanted) * self.width, MEMBER_F64)
            return
        if len(self.plan.wanted) > 0:
            self.ctx.enqueue_copy(dst_ptr=MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=dst),
                                  src_buf=self.words)
        self.ctx.synchronize()

    def places(mut self, slot: Int, dst: Int) raises:
        var count = len(self.plan.wanted)
        var rank = len(self.plan.dims)
        var made = self.ctx.enqueue_create_buffer[DType.int64](max(count * rank, 1))
        for a in range(rank):  # driver-loop: over the array's axes
            self.ctx.enqueue_function[measure_place_kernel](
                _word(self.slots[slot]), _word(self.wanted), _word(made), Int32(count), Int32(rank), Int32(a),
                Int32(self.plan.strides[a]), Int32(self.plan.dims[a]), grid_dim=_grid(count), block_dim=IMG_TPB)
        self._store(made, count * rank, dst, False)
        _ = made^

    def median(mut self, dst: Int, stays: Bool) raises:
        var count = len(self.plan.wanted)
        self.begin(1)
        self.ctx.enqueue_function[measure_median_kernel](
            _word(self.x), _word(self.order), _word(self.start), _word(self.wanted), _word(self.words), Int32(count),
            grid_dim=_grid(count), block_dim=IMG_TPB)
        self.finish(dst, stays)

    def histogram(mut self, bins: Int, low: Float64, high: Float64, dst: Int, stays: Bool) raises:
        var k = self.plan.groups()
        var total = len(self.plan.wanted) * bins
        var counts = self.ctx.enqueue_create_buffer[DType.int32](k * bins)
        var made = self.ctx.enqueue_create_buffer[DType.int64](max(total, 1))
        self.ctx.enqueue_function[measure_zero_kernel](
            _word(counts), Int32(k * bins), grid_dim=_grid(k * bins), block_dim=IMG_TPB)
        self.ctx.enqueue_function[measure_bin_kernel](
            _word(self.x), _word(self.order), _word(self.group), _word(counts), Int32(self.plan.n), Int32(k),
            Int32(bins), dw(low), dw(high), grid_dim=_grid(self.plan.n), block_dim=IMG_TPB)
        self.ctx.enqueue_function[measure_counts_kernel](
            _word(counts), _word(self.wanted), _word(made), Int32(total), Int32(bins), grid_dim=_grid(total),
            block_dim=IMG_TPB)
        self._store(made, total, dst, stays)
        _ = made^
        _ = counts^

    def ordered(mut self, mut r: ProgramRequest) raises:
        """(The elements stay on the device: the optimizers' unit reads the request's buffers on this context. The groups' bounds
        come home, since the program is lowered for each count; that one wait covers the launch before it, so this column may go
        when the method returns. The elements without a group lie behind the last bound and are not read.)"""
        var n = self.plan.n
        var k = self.plan.groups()
        r.device.append(self.ctx.enqueue_create_buffer[DType.uint64](n))
        r.device.append(self.ctx.enqueue_create_buffer[DType.uint64](n if r.passed else 1))
        self.ctx.enqueue_function[measure_ordered_kernel](
            _word(self.x), _word(self.order), _word(r.device[0]), _word(r.device[1]), Int32(n), Int32(1 if r.passed else 0),
            grid_dim=_grid(n), block_dim=IMG_TPB)
        _ = measure_groups_into(transfer_download_list[DType.int32](self.ctx, self.start, k + 1), k, r)

    def _store(self, made: DeviceBuffer[DType.int64], n: Int, dst: Int, stays: Bool) raises:
        """The words of `made` (its whole length when n is above 0) into the caller's, or the device words they stay in;
        waits."""
        if stays and n > 0:
            img_stays[DType.int64](self.ctx, made, dst, n, MEMBER_I64)
            return
        if n > 0:
            self.ctx.enqueue_copy(dst_ptr=MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=dst), src_buf=made)
        self.ctx.synchronize()


def _upload(ctx: DeviceContext, lent: NdiLent, n: Int) raises -> DeviceBuffer[DType.uint64]:
    """A lent array's n float64 words as their bits, repeated on the device where it is broadcast (one word no kernel
    reads when none is lent)."""
    if lent.address == 0:
        return ctx.enqueue_create_buffer[DType.uint64](1)
    var own: DeviceBuffer[DType.uint64]
    if lent.there:  # lane w912: read where it lies (no launch of this file writes its input)
        own = device_view[DType.uint64](ctx, lent.address, lent.count)
    else:
        own = transfer_upload_ptr[DType.uint64](
            ctx, MutPointer[UInt64, MutUntrackedOrigin](unsafe_from_address=lent.address), lent.count, lent.count)
    if len(lent.spread) == 0:
        return own^
    var g = transfer_upload_list[DType.int32](ctx, lent.spread, len(lent.spread), len(lent.spread))
    var whole = ctx.enqueue_create_buffer[DType.uint64](n)
    ctx.enqueue_function[measure_spread_kernel](
        _word(own), _word(whole), _word(g), Int32(len(lent.spread) // 3), Int32(n), grid_dim=_grid(n),
        block_dim=IMG_TPB)
    ctx.synchronize()  # the lent words are let go here
    _ = g^
    _ = own^
    return whole^
