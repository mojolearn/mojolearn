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

from core.d64_words import dlt, dw
from core.device_lent import device_view
from core.launch_log import activity_downloaded
from core.neural_context import process_ctx
from core.structured_context import STRUCTURED_CTX_SLOT

comptime _TPB = 256
#: the numbers one thread looks through
comptime _RUN = 64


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
