# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""scipy.spatial.Rectangle's NUMBERS, a coordinate at a time, on float64 words (core/d64_words.mojo: the same words on every
column). The four bodies (`box_cell`, `box_product`, `split_cell`, `gap_cell`) are what spatial/points_fn_entry.mojo's
`_rectangle` runs over host bounds; below them, for bounds that lie on the device (`_rectangle_lent`), the same bodies a thread a
coordinate. Every launch here is enqueued on the family's queue, waits and leaves its answer on the device; nothing comes to the
host. No state."""
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceBuffer
from core.d64_words import D64_ONE, D64_ZERO, dge, disnan, dle, dmul, dsub
from core.device_lent import device_answer_end, device_view, lent_words
from core.member_dtypes import MEMBER_F64
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.neural_context import process_ctx
from core.session_queue import DISTANCE_CTX_SLOT

comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
comptime _TPB = 256

#: what `box_kernel` makes of the bounds
comptime BOX_WORDS = 0  # the box: m lows, then m highs
comptime BOX_BOUNDS = 1  # the maxes and the mins as two rows
comptime _NOT_HERE = "RuntimeError: mojolearn core: a CPU library was lent an array on a device"


@always_inline
def np_greater(a: UInt64, b: UInt64) -> UInt64:
    """NumPy's maximum of two numbers: the first of them that is a NaN when either is one."""
    if disnan(a):
        return a
    if disnan(b):
        return b
    return a if dge(a, b) else b


@always_inline
def np_lesser(a: UInt64, b: UInt64) -> UInt64:
    if disnan(a):
        return a
    if disnan(b):
        return b
    return a if dle(a, b) else b


@always_inline
def _tid() -> Int:
    return Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)


@always_inline
def _grid(count: Int) -> Int:
    return max((count + _TPB - 1) // _TPB, 1)


@always_inline
def box_cell(k: Int, m: Int, form: Int, highs: _U64P, lows: _U64P, dst: _U64P):
    """Coordinate k of a rectangle of m: the lesser and the greater of the two numbers given, where `form` has them."""
    var low = np_lesser(highs.unsafe_load(k), lows.unsafe_load(k))
    var high = np_greater(highs.unsafe_load(k), lows.unsafe_load(k))
    if form == BOX_WORDS:
        dst.unsafe_store(k, low)
        dst.unsafe_store(m + k, high)
    else:
        dst.unsafe_store(k, high)
        dst.unsafe_store(m + k, low)


@always_inline
def box_product(m: Int, box: _U64P) -> UInt64:
    """The volume: the sides' product in the order of the axes (NumPy's prod)."""
    var volume = D64_ONE
    for k in range(m):  # small-loop(a rectangle's coordinates)
        volume = dmul(volume, dsub(box.unsafe_load(m + k), box.unsafe_load(k)))
    return volume


@always_inline
def split_cell(k: Int, m: Int, axis: Int, cut: UInt64, box: _U64P, less_top: _U64P, less_low: _U64P, more_top: _U64P,
               more_low: _U64P):
    """Coordinate k of Rectangle(mins, mid) and of Rectangle(mid, maxes)."""
    var low = box.unsafe_load(k)
    var high = box.unsafe_load(m + k)
    var middle_top = cut if k == axis else high
    var middle_low = cut if k == axis else low
    less_top.unsafe_store(k, np_greater(low, middle_top))
    less_low.unsafe_store(k, np_lesser(low, middle_top))
    more_top.unsafe_store(k, np_greater(middle_low, high))
    more_low.unsafe_store(k, np_lesser(middle_low, high))


@always_inline
def gap_cell(k: Int, m: Int, theirs: Int, near: Bool, box: _U64P, other: _U64P) -> UInt64:
    """The gap of two rectangles (`near`), or their widest reach, along coordinate k; one of a single interval has it along
    every one (NumPy's broadcast)."""
    var a = k if m != 1 else 0
    var b = k if theirs != 1 else 0
    var low = box.unsafe_load(a)
    var high = box.unsafe_load(m + a)
    var other_low = other.unsafe_load(b)
    var other_high = other.unsafe_load(theirs + b)
    if near:
        return np_greater(D64_ZERO, np_greater(dsub(low, other_high), dsub(other_low, high)))
    return np_greater(dsub(high, other_low), dsub(other_high, low))


def box_kernel(highs: _U64P, lows: _U64P, dst: _U64P, m: Int64, form: Int32):
    var k = _tid()
    if k < Int(m):
        box_cell(k, Int(m), Int(form), highs, lows, dst)


def box_volume_kernel(box: _U64P, dst: _U64P, m: Int64):
    """One thread: the product's order is the axes'."""
    if _tid() == 0:
        dst.unsafe_store(0, box_product(Int(m), box))


def box_split_kernel(box: _U64P, less_top: _U64P, less_low: _U64P, more_top: _U64P, more_low: _U64P, m: Int64, axis: Int64,
                     cut: UInt64):
    var k = _tid()
    if k < Int(m):
        split_cell(k, Int(m), Int(axis), cut, box, less_top, less_low, more_top, more_low)


def box_gap_kernel(box: _U64P, other: _U64P, dst: _U64P, count: Int64, m: Int64, theirs: Int64, near: Int32):
    var k = _tid()
    if k < Int(count):
        dst.unsafe_store(k, gap_cell(k, Int(m), Int(theirs), near != 0, box, other))


def box_lent(highs: Int, highs_there: Bool, lows: Int, lows_there: Bool, m: Int, form: Int) raises -> DeviceBuffer[DType.uint64]:
    """The 2 m words of `form` of the rectangle of the m >= 1 maxes and mins at `highs` and `lows` (float64; `.._there`: on the
    device, else host words that go up once)."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(_NOT_HERE)
    else:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var top = lent_words[DType.uint64](ctx, highs, m, highs_there)
        var low = lent_words[DType.uint64](ctx, lows, m, lows_there)
        var made = ctx.enqueue_create_buffer[DType.uint64](2 * m)
        ctx.enqueue_function[box_kernel](
            top.unsafe_ptr(), low.unsafe_ptr(), made.unsafe_ptr(), Int64(m), Int32(form), grid_dim=_grid(m), block_dim=_TPB)
        ctx.synchronize()
        _ = top^  # read by the launch above
        _ = low^
        return made^


def box_answers(box: DeviceBuffer[DType.uint64], m: Int, maxes: Int, mins: Int, bounds: Int) raises:
    """The rectangle's three answers from its BOX_BOUNDS words, at device addresses of m, m and 2 m numbers."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(_NOT_HERE)
    else:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var top = device_view[DType.uint64](ctx, maxes, m)
        var low = device_view[DType.uint64](ctx, mins, m)
        var both = device_view[DType.uint64](ctx, bounds, 2 * m)
        ctx.enqueue_copy(dst_buf=top, src_buf=box.create_sub_buffer[DType.uint64](0, m))
        ctx.enqueue_copy(dst_buf=low, src_buf=box.create_sub_buffer[DType.uint64](m, m))
        ctx.enqueue_copy(dst_buf=both, src_buf=box)
        device_answer_end(ctx, maxes, m, MEMBER_F64, False)
        device_answer_end(ctx, mins, m, MEMBER_F64, False)
        device_answer_end(ctx, bounds, 2 * m, MEMBER_F64)
        _ = top^  # views, written by the copies above
        _ = low^
        _ = both^


def box_volume(mut box: DeviceBuffer[DType.uint64], m: Int, dst: Int) raises:
    """The volume of the rectangle of BOX_WORDS `box`, one number at device `dst`."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(_NOT_HERE)
    else:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var to = device_view[DType.uint64](ctx, dst, 1)
        ctx.enqueue_function[box_volume_kernel](box.unsafe_ptr(), to.unsafe_ptr(), Int64(m), grid_dim=1, block_dim=1)
        device_answer_end(ctx, dst, 1, MEMBER_F64)
        _ = to^


def box_split(mut box: DeviceBuffer[DType.uint64], m: Int, axis: Int, cut: UInt64, dst: List[Int]) raises:
    """The bounds of the two parts of the rectangle of BOX_WORDS `box`: less' maxes and mins, greater's, at the four device
    addresses `dst`, m numbers each."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(_NOT_HERE)
    else:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        ctx.enqueue_function[box_split_kernel](
            box.unsafe_ptr(), _U64P(unsafe_from_address=dst[0]), _U64P(unsafe_from_address=dst[1]),
            _U64P(unsafe_from_address=dst[2]), _U64P(unsafe_from_address=dst[3]), Int64(m), Int64(axis), cut,
            grid_dim=_grid(m), block_dim=_TPB)
        for k in range(4):  # small-loop(the four answers)
            device_answer_end(ctx, dst[k], m, MEMBER_F64, k == 3)


def box_gap(mut box: DeviceBuffer[DType.uint64], m: Int, mut other: DeviceBuffer[DType.uint64], theirs: Int,
            near: Bool) raises -> DeviceBuffer[DType.uint64]:
    """The gap (`near`) or the widest reach of two rectangles of BOX_WORDS along each of their coordinates."""
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        raise Error(_NOT_HERE)
    else:
        var ctx = process_ctx[DISTANCE_CTX_SLOT]()
        var count = max(m, theirs)
        var made = ctx.enqueue_create_buffer[DType.uint64](count)
        ctx.enqueue_function[box_gap_kernel](
            box.unsafe_ptr(), other.unsafe_ptr(), made.unsafe_ptr(), Int64(count), Int64(m), Int64(theirs),
            Int32(1) if near else Int32(0), grid_dim=_grid(count), block_dim=_TPB)
        ctx.synchronize()
        return made^
