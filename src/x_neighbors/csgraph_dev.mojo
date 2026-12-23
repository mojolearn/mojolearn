# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""WHAT THE DEVICE RUNS OF `sparse.csgraph` AND OF THE HULLS SHARE (lane w781, 2026-12-23): the stable sort of (key, value)
pairs with its scratch kept between calls, and a buffer made longer. Used by x_neighbors/csgraph_order.mojo,
csgraph_flow.mojo, csgraph_match.mojo and hull_dev.mojo, whose drivers sort once per level or round. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len


struct DevSorter(Movable):
    """core/fast_radix_sort.mojo's stable sort with its scratch for up to `cap` pairs; more pairs make it longer."""
    var cap: Int
    var keys: DeviceBuffer[DType.uint32]
    var values: DeviceBuffer[DType.uint32]
    var counts: DeviceBuffer[DType.int32]

    def __init__(out self, ctx: DeviceContext, cap: Int) raises:
        self.cap = max(cap, 1)
        self.keys = ctx.enqueue_create_buffer[DType.uint32](self.cap)
        self.values = ctx.enqueue_create_buffer[DType.uint32](self.cap)
        self.counts = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(self.cap), 1))

    def sort(
        mut self, ctx: DeviceContext, size: Int, mut keys: DeviceBuffer[DType.uint32],
        mut values: DeviceBuffer[DType.uint32],
    ) raises:
        """`keys[0:size]` ascending, `values` with them, equal keys in the order they had. Enqueued only."""
        if size > self.cap:
            ctx.synchronize()  # the passes queued before still read the shorter scratch
            self.cap = max(size, 2 * self.cap)
            self.keys = ctx.enqueue_create_buffer[DType.uint32](self.cap)
            self.values = ctx.enqueue_create_buffer[DType.uint32](self.cap)
            self.counts = ctx.enqueue_create_buffer[DType.int32](max(frs_counts_len(self.cap), 1))
        fast_radix_sort_pairs_u32(ctx, size, keys, values, self.keys, self.values, self.counts)


def dev_longer[dt: DType](
    ctx: DeviceContext, mut buf: DeviceBuffer[dt], used: Int, need: Int
) raises:
    """`buf` holds at least `need` cells; its first `used` keep their words. It grows by doubling, so a run of calls copies
    each word a bounded number of times."""
    if need <= len(buf):
        return
    var longer = ctx.enqueue_create_buffer[dt](max(need, 2 * len(buf)))
    if used > 0:
        var src = buf.create_sub_buffer[dt](0, used)
        var dst = longer.create_sub_buffer[dt](0, used)
        ctx.enqueue_copy(dst_buf=dst, src_buf=src)
        ctx.synchronize()
        _ = src^
        _ = dst^
    else:
        ctx.synchronize()  # a launch queued before may still read the shorter one
    swap(buf, longer)
    _ = longer^
