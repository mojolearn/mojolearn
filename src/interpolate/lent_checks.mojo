# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE INTERPOLATION FUNCTIONS' CHECKS OF AN ARRAY THAT LIES ON THE DEVICE (lane w912, 2026-12-25;
docs/plans/SCIENTIFIC_COMPOSITION.md part (d) T2): what interpolate/admit.mojo asks of a host array in one pass over the cores,
asked of a lent one (core/device_lent.mojo) where it lies. Each is one launch over the array and one word home: a thread looks
through a run of numbers and stores 1 in the one flag where one of them fails; only 1 is ever stored, so the threads' order does
not matter. Whether a number is finite is core/device_lent.mojo's `lent_marks`. `lent_numbers` brings an array home, where a
function's request makes it places that its host plan reads.

Called once per lent array whose admission has the rule, on the structured solves' context, one of the session's queue. No
state."""
from max.gpu import block_dim, block_idx, thread_idx

from core.d64_words import D64, dabs, dadd, dle, dlt, dmul, dsub, dw
from core.device_lent import device_view
from core.launch_log import activity_downloaded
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
def cubics_fit(c: MutPointer[UInt64, MutAnyOrigin], layer: Int, at: Int, on: Int, h: D64, third: Bool) -> Bool:
    """Whether the cubic whose coefficients, the highest power first, are the words c[at], c[at + layer] .. goes over into the
    one at `on` as one spline does, its piece of length h: value, slope and second derivative the same there (third: the third
    one too), each difference, as the part of the value it makes over the piece's length, at most 1e-8 of the sizes of all such
    parts. The one body of the host's pass and of the kernel below (interpolate/spline_entry.mojo)."""
    var a3 = dmul(dmul(dmul(c[at], h), h), h)
    var a2 = dmul(dmul(c[layer + at], h), h)
    var a1 = dmul(c[2 * layer + at], h)
    var a0 = c[3 * layer + at]
    var b3 = dmul(dmul(dmul(c[on], h), h), h)
    var b2 = dmul(dmul(c[layer + on], h), h)
    var b1 = dmul(c[2 * layer + on], h)
    var b0 = c[3 * layer + on]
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


def lent_cubics_kernel(c: MutPointer[UInt64, MutAnyOrigin], gaps: MutPointer[UInt64, MutAnyOrigin],
                       flag: MutPointer[Int32, MutAnyOrigin], units: Int64, first: Int64, layer: Int64, curves: Int64,
                       third: Int32):
    """Whether curve t % curves parts at breakpoint t // curves of those from `first` on; one thread each."""
    var t = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if t >= Int(units):
        return
    var g = t // Int(curves)
    var at = Int(first) * Int(curves) + t
    if not cubics_fit(c, Int(layer), at, at + Int(curves), gaps[g], third != 0):
        flag.unsafe_store(0, Int32(1))


def lent_cubics_part(address: Int, var gaps: List[Float64], first: Int, layer: Int, curves: Int, third: Bool) raises -> Bool:
    """Whether a curve parts at one of the len(gaps) breakpoints from `first` on, the coefficients (4, m, curves) at device
    `address`, layer m curves; gaps the pieces' lengths. Waits."""
    var units = len(gaps) * curves
    var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
    var lengths = ctx.enqueue_create_buffer[DType.uint64](len(gaps))
    ctx.enqueue_copy(dst_buf=lengths, src_ptr=gaps.unsafe_ptr().bitcast[UInt64]())
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(flag, Int32(0))
    var c = device_view[DType.uint64](ctx, address, 4 * layer)
    ctx.enqueue_function[lent_cubics_kernel](
        c.unsafe_ptr(), lengths.unsafe_ptr(), flag.unsafe_ptr(), Int64(units), Int64(first), Int64(layer), Int64(curves),
        Int32(1 if third else 0), grid_dim=(units + _TPB - 1) // _TPB, block_dim=_TPB)
    var home = List[Int32](length=1, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=flag)
    ctx.synchronize()
    _ = flag^  # written by the launch and read by the copy: named after the wait
    _ = lengths^
    _ = c^
    _ = len(gaps)  # read by the upload above
    return home[0] != 0


def lent_numbers(address: Int, count: Int) raises -> List[Float64]:
    """The `count` float64 numbers at device `address`, on the host. Waits; a download, counted as one."""
    var home = List[Float64](length=count, fill=0.0)
    if count > 0:
        var ctx = process_ctx[STRUCTURED_CTX_SLOT]()
        var x = device_view[DType.float64](ctx, address, count)
        activity_downloaded(8 * count)
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=x)
        ctx.synchronize()
        _ = x^  # read by the copy: named after the wait
    return home^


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
