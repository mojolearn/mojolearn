# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE INTERPOLATION FUNCTIONS' CHECKS OF AN ARRAY THAT LIES ON THE DEVICE (lane w912, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what interpolate/admit.mojo asks of a host array in one pass over the cores,
asked of a lent one (core/device_lent.mojo) where it lies. Each is one launch over the array and one word home: a thread looks
through a run of numbers and stores 1 in the one flag where one of them fails; only 1 is ever stored, so the threads' order does
not matter. Whether a number is finite is core/device_lent.mojo's `lent_marks`, and an array whose numbers a
host plan reads as places comes home by its `lent_home`.

Called once per lent array whose admission has the rule, on the structured solves' context, one of the session's queue. No
state."""
from max.gpu import block_dim, block_idx, thread_idx

from core.d64_words import D64, dabs, dadd, deq, dle, dlt, dmul, dsub, dv, dw
from core.device_lent import device_view, lent_words
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT

comptime _TPB = 256
#: the numbers one thread looks through
comptime _RUN = 64
comptime _TWO = D64(0x4000000000000000)
comptime _THREE = D64(0x4008000000000000)
#: 1e-8
comptime _NEAR = D64(0x3E45798EE2308C3A)


@always_inline
def _first_of_run() -> Int:
    return (Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)) * _RUN


def lent_outside_kernel(x: MutPointer[UInt64, MutAnyOrigin], flag: MutPointer[Int32, MutAnyOrigin], count: Int64, first: Int64,
                        step: Int64, low: UInt64, high: UInt64):
    """Whether one of the float64 numbers x[first + i step] lies below `low` or above `high` (a NaN is neither)."""
    var lo = _first_of_run()
    for i in range(lo, min(lo + _RUN, Int(count))):
        var v = x.unsafe_load(Int(first) + i * Int(step))
        if dlt(v, low) or dlt(high, v):
            flag.unsafe_store(0, Int32(1))


def lent_rows_kernel(x: MutPointer[Int64, MutAnyOrigin], flag: MutPointer[Int32, MutAnyOrigin], count: Int64, low: Int64,
                     high: Int64):
    """Whether one of the int64 numbers lies outside low .. high - 1."""
    var lo = _first_of_run()
    for i in range(lo, min(lo + _RUN, Int(count))):
        var v = x.unsafe_load(i)
        if v < low or v >= high:
            flag.unsafe_store(0, Int32(1))


def lent_order_kernel(x: MutPointer[UInt64, MutAnyOrigin], flags: MutPointer[Int32, MutAnyOrigin], count: Int64):
    """What interpolate/admit.mojo `ip_order` asks of n float64 places: flag 0 one that is not finite, flag 1 one equal to the
    place before it, flag 2 one that is not above or equal to it."""
    var lo = _first_of_run()
    for i in range(lo, min(lo + _RUN, Int(count))):
        var v = x.unsafe_load(i)
        if (v & 0x7FFFFFFFFFFFFFFF) >= 0x7FF0000000000000:
            flags.unsafe_store(0, Int32(1))
        if i > 0:
            var before = x.unsafe_load(i - 1)
            if deq(v, before):
                flags.unsafe_store(1, Int32(1))
            elif not dlt(before, v):
                flags.unsafe_store(2, Int32(1))


def lent_order(address: Int, count: Int, first: Int, last: Int, mut low: Float64, mut high: Float64) raises -> Int:
    """The flags of `lent_order_kernel` over the count >= 1 places at device `address`, flag k as bit k; `low` and `high` become
    the places number `first` and `last`, which the admission's rules read. One launch and one wait: five words come home."""
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var flags = ctx.enqueue_create_buffer[DType.int32](3)
    ctx.enqueue_memset(flags, Int32(0))
    var x = device_view[DType.uint64](ctx, address, count)
    ctx.enqueue_function[lent_order_kernel](x.unsafe_ptr(), flags.unsafe_ptr(), Int64(count),
                                            grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
    var home = List[Int32](length=3, fill=Int32(0))
    var ends = List[UInt64](length=2, fill=UInt64(0))
    var one = device_view[DType.uint64](ctx, address + 8 * first, 1)
    var other = device_view[DType.uint64](ctx, address + 8 * last, 1)
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flags)
    ctx.enqueue_copy(dst_ptr=ends.unsafe_ptr(), src_buf=one)
    ctx.enqueue_copy(dst_ptr=ends.unsafe_ptr().unsafe_offset(1), src_buf=other)
    ctx.synchronize()
    _ = flags^  # written by the launch and read by the copies: named after the wait
    _ = x^
    _ = one^
    _ = other^
    low = dv(ends[0])
    high = dv(ends[1])
    return Int(home[0]) + 2 * Int(home[1]) + 4 * Int(home[2])


def lent_outside(address: Int, count: Int, first: Int, step: Int, low: Float64, high: Float64) raises -> Bool:
    """`lent_outside_kernel` over the `count` numbers at device `address`. Waits."""
    if count <= 0:
        return False
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var x = device_view[DType.uint64](ctx, address, first + (count - 1) * step + 1)
    ctx.enqueue_function[lent_outside_kernel](
        x.unsafe_ptr(), flag.unsafe_ptr(), Int64(count), Int64(first), Int64(step), dw(low), dw(high),
        grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = flag^  # written by the launch and read by the copy: named after the wait
    _ = x^
    return home[0] != 0


@always_inline
def cubics_fit(c3: D64, c2: D64, c1: D64, a0: D64, d3: D64, d2: D64, d1: D64, b0: D64, h: D64, third: Bool) -> Bool:
    """Whether the cubic of the coefficients c3, c2, c1, a0 goes over into the next one, d3, d2, d1, b0, as one spline does,
    its piece of length h: value, slope and second derivative the same there (third: the third
    one too), each difference, as the part of the value it makes over the piece's length, at most 1e-8 of the sizes of all such
    parts. The one body of the host's pass and of the kernel below (interpolate/spline_entry.mojo)."""
    var a3 = dmul(dmul(dmul(c3, h), h), h)
    var a2 = dmul(dmul(c2, h), h)
    var a1 = dmul(c1, h)
    var b3 = dmul(dmul(dmul(d3, h), h), h)
    var b2 = dmul(dmul(d2, h), h)
    var b1 = dmul(d1, h)
    var size = dadd(dadd(dadd(dabs(a3), dabs(a2)), dabs(a1)), dabs(a0))
    size = dadd(dadd(dadd(dadd(size, dabs(b3)), dabs(b2)), dabs(b1)), dabs(b0))
    size = dmul(_NEAR, size)
    var most = dmul(_THREE, size)
    if not dle(dabs(dsub(dadd(dadd(dadd(a3, a2), a1), a0), b0)), size):
        return False
    if not dle(dabs(dsub(dadd(dadd(dmul(_THREE, a3), dmul(_TWO, a2)), a1), b1)), most):
        return False
    if not dle(dabs(dsub(dadd(dmul(_THREE, a3), a2), b2)), most):
        return False
    return not third or dle(dabs(dsub(a3, b3)), size)


def lent_twice_kernel(x: MutPointer[UInt64, MutAnyOrigin], flag: MutPointer[Int32, MutAnyOrigin], count: Int64,
                      side_by_side: Int32):
    """Whether node t is an earlier one again (side_by_side: and the one right before it is another), one thread a node."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t < 1 or t >= Int(count):
        return
    var v = x.unsafe_load(t)
    if side_by_side != 0 and deq(x.unsafe_load(t - 1), v):
        return
    for j in range(t):  # the nodes before it: a polynomial has some thousands at most
        if deq(x.unsafe_load(j), v):
            flag.unsafe_store(0, Int32(1))
            return


def lent_twice(address: Int, count: Int, side_by_side: Bool) raises -> Bool:
    """`lent_twice_kernel` over the nodes at device `address`. Waits."""
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var x = device_view[DType.uint64](ctx, address, count)
    ctx.enqueue_function[lent_twice_kernel](x.unsafe_ptr(), flag.unsafe_ptr(), Int64(count), Int32(1 if side_by_side else 0),
                                            grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = flag^  # written by the launch and read by the copy: named after the wait
    _ = x^
    return home[0] != 0


def lent_repeats_kernel(x: MutPointer[UInt64, MutAnyOrigin], flag: MutPointer[Int32, MutAnyOrigin], count: Int64, first: Int64,
                        apart: Int64):
    """Whether one of the float64 numbers x[first + i] equals the one `apart` after it."""
    var lo = _first_of_run()
    for i in range(lo, min(lo + _RUN, Int(count))):
        if deq(x.unsafe_load(Int(first) + i), x.unsafe_load(Int(first) + i + Int(apart))):
            flag.unsafe_store(0, Int32(1))


def lent_repeats(address: Int, count: Int, first: Int, apart: Int) raises -> Bool:
    """`lent_repeats_kernel` over `count` pairs of the numbers at device `address`. Waits."""
    if count <= 0:
        return False
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var x = device_view[DType.uint64](ctx, address, first + count + apart)
    ctx.enqueue_function[lent_repeats_kernel](
        x.unsafe_ptr(), flag.unsafe_ptr(), Int64(count), Int64(first), Int64(apart),
        grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = flag^  # written by the launch and read by the copy: named after the wait
    _ = x^
    return home[0] != 0


def lent_cubics_kernel(c: MutPointer[UInt64, MutAnyOrigin], x: MutPointer[UInt64, MutAnyOrigin],
                       flag: MutPointer[Int32, MutAnyOrigin], units: Int64, first: Int64, layer: Int64, curves: Int64,
                       third: Int32):
    """Whether curve t % curves parts at breakpoint t // curves of those from `first` on, the breakpoints x; one thread each."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(units):
        return
    var g = t // Int(curves)
    var at = Int(first) * Int(curves) + t
    var on = at + Int(curves)
    var deep = Int(layer)
    if not cubics_fit(c[unsafe_offset=at], c[unsafe_offset=deep + at], c[unsafe_offset=2 * deep + at], c[unsafe_offset=3 * deep + at], c[unsafe_offset=on], c[unsafe_offset=deep + on], c[unsafe_offset=2 * deep + on],
                      c[unsafe_offset=3 * deep + on],
                      dsub(x[unsafe_offset=Int(first) + g + 1], x[unsafe_offset=Int(first) + g]), third != 0):
        flag.unsafe_store(0, Int32(1))


def lent_cubics_part(address: Int, c_lent: Bool, x_address: Int, x_lent: Bool, first: Int, count: Int, layer: Int, curves: Int,
                     third: Bool) raises -> Bool:
    """Whether a curve parts at one of the `count` breakpoints from `first` on, the coefficients (4, m, curves) at `address`,
    layer m curves, the m + 1 breakpoints at `x_address`: each a lent array, or the caller's host words, which go up. Waits."""
    var units = count * curves
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var x = lent_words[DType.uint64](ctx, x_address, layer // curves + 1, x_lent)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var c = lent_words[DType.uint64](ctx, address, 4 * layer, c_lent)
    ctx.enqueue_function[lent_cubics_kernel](
        c.unsafe_ptr(), x.unsafe_ptr(), flag.unsafe_ptr(), Int64(units), Int64(first), Int64(layer), Int64(curves),
        Int32(1 if third else 0), grid_dim=(units + _TPB - 1) // _TPB, block_dim=_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = flag^  # written by the launch and read by the copy: named after the wait
    _ = x^
    _ = c^
    return home[0] != 0


def lent_rows_outside(address: Int, count: Int, low: Int, high: Int) raises -> Bool:
    """`lent_rows_kernel` over the `count` int64 numbers at device `address`. Waits."""
    if count <= 0:
        return False
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var x = device_view[DType.int64](ctx, address, count)
    ctx.enqueue_function[lent_rows_kernel](x.unsafe_ptr(), flag.unsafe_ptr(), Int64(count), Int64(low), Int64(high),
                                           grid_dim=(count + _RUN * _TPB - 1) // (_RUN * _TPB), block_dim=_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = flag^  # written by the launch and read by the copy: named after the wait
    _ = x^
    return home[0] != 0
