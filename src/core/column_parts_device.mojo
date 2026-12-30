# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A MATRIX WHOSE COLUMNS ARE CUT OVER SEVERAL DEVICES, ON THE DEVICES (lane w1142): the one body of the two moves between a
row-major host matrix of float32 words and its column ranges, each a dense block on its own device.

  columns_cut      the host matrix up, each range's columns gathered and put into the range's block (the scalers' fit:
                   preprocessing/column_blocks_device.mojo; a loaded forecaster's series: holtwinters/series_parts_device.mojo)
  columns_joined   the blocks' columns scattered side by side, the whole matrix home in one piece (ExponentialSmoothing's
                   fitted components, and its predict and forecast over several devices)

THE ROOM. The first device holds a stretch of whole rows at a time, at most `cells` words of them (the callers' bound:
parallel/parallel_shard_native_run.mojo `room_cells`), so a matrix larger than that costs more waits, never more memory; a
stretch's words read no other's, so the answer does not depend on the bound.

WHAT CROSSES THE HOST LINK, for r rows of c columns: 4 r c bytes, once, in either direction, however many devices and ranges
there are. A range on another device than the first is one device copy a stretch (core/multi_gpu.mojo `transfer_bytes`);
between two AMD devices it is staged through pinned host memory, and those words are what both functions return. Before, the
host's workers copied the ranges' columns line by line (parallel/parallel_drive.mojo `par_gather_cols`, `par_place_cols`).

The words are moved, never computed with. No state."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.hostptr import f32_ptr
from core.multi_gpu import copy_columns_kernel, transfer_bytes

comptime _TPB = 256


struct ColumnParts(Movable):
    """The column ranges of one matrix: for range p its first column, its width, its block (rows x width words, row-major) and
    the context the calling thread uses on the block's device (core/driver_device_ctx.mojo `driver_process_ctx`)."""
    var first: List[Int]
    var width: List[Int]
    var blocks: List[DeviceBuffer[DType.float32]]
    var contexts: List[DeviceContext]

    def __init__(out self, capacity: Int):
        self.first = List[Int](capacity=capacity)
        self.width = List[Int](capacity=capacity)
        self.blocks = List[DeviceBuffer[DType.float32]](capacity=capacity)
        self.contexts = List[DeviceContext](capacity=capacity)

    def add(mut self, first: Int, width: Int, var block: DeviceBuffer[DType.float32], var context: DeviceContext):
        self.first.append(first)
        self.width.append(width)
        self.blocks.append(block^)
        self.contexts.append(context^)

    def check(self, rows: Int, cols: Int) raises -> Int:
        """The widest range; refused where a range is empty, outside the matrix or longer than its block."""
        var most = 0
        for p in range(len(self.first)):  # driver-loop: over the column ranges
            var w = self.width[p]
            if self.first[p] < 0 or w < 1 or self.first[p] + w > cols or len(self.blocks[p]) < rows * w:
                raise Error("columns over several devices: the range " + String(self.first[p]) + " + " + String(w) + " of "
                            + String(cols) + " columns and its block of " + String(len(self.blocks[p])) + " words")
            most = max(most, w)
        if rows < 1 or most < 1:
            raise Error("columns over several devices: a matrix of no rows, or no column range")
        return most


def _stretch(rows: Int, cols: Int, cells: Int) -> Int:
    """The rows of one room (module note): as many as `cells` words hold, at least one."""
    return min(rows, max(cells // cols, 1))


def _launch[scatter: Bool](ctx: DeviceContext, mut whole: DeviceBuffer[DType.float32],
                           mut packed: DeviceBuffer[DType.float32], cols: Int, first: Int, width: Int, rows: Int) raises:
    """One launch, a thread a word: `width` columns of the whole rows and the packed block, one into the other."""
    var count = rows * width
    ctx.enqueue_function[copy_columns_kernel[scatter]](
        whole.unsafe_ptr(), packed.unsafe_ptr(), Int32(cols), Int32(first), Int32(width), Int32(count),
        grid_dim=(count + _TPB - 1) // _TPB, block_dim=_TPB,
    )


def columns_cut(ctx: DeviceContext, x: Int, rows: Int, cols: Int, mut parts: ColumnParts, cells: Int) raises -> Int:
    """The host matrix at `x` (rows x cols, row-major) into the blocks of `parts`, through rooms on `ctx`'s device (module
    note). Returns the words that passed through host memory between two devices. Complete on return."""
    var most = parts.check(rows, cols)
    var step = _stretch(rows, cols, cells)
    var home = Int(ctx.id())
    var room = ctx.enqueue_create_buffer[DType.float32](step * cols)
    var packed = ctx.enqueue_create_buffer[DType.float32](step * most)
    ctx.synchronize()
    var staged = 0
    var at = 0
    while at < rows:  # driver-loop: over the rooms
        var m = min(step, rows - at)
        var whole = room.create_sub_buffer[DType.float32](0, m * cols)
        ctx.enqueue_copy(dst_buf=whole, src_ptr=f32_ptr(x + 4 * at * cols))
        for p in range(len(parts.first)):  # driver-loop: over the column ranges
            var w = parts.width[p]
            var place = parts.blocks[p].create_sub_buffer[DType.float32](at * w, m * w)
            if Int(parts.contexts[p].id()) == home:
                _launch[False](ctx, whole, place, cols, parts.first[p], w, m)
                continue
            var sent = packed.create_sub_buffer[DType.float32](0, m * w)
            _launch[False](ctx, whole, sent, cols, parts.first[p], w, m)
            ctx.synchronize()  # the words are there before another device's queue reads them
            transfer_bytes(ctx, parts.contexts[p], sent, place, m * w, True)
            parts.contexts[p].synchronize()  # and are read before the next range takes their place
            comptime if TARGET_HAS_AMD_GPU:
                staged += m * w
        ctx.synchronize()  # the caller's rows and this room's launches: done
        _ = whole^
        at += m
    _ = packed^
    _ = room^
    return staged


def columns_joined(ctx: DeviceContext, dst: Int, rows: Int, cols: Int, mut parts: ColumnParts, cells: Int) raises -> Int:
    """The blocks of `parts` side by side into the host matrix at `dst` (rows x cols, row-major), through rooms on `ctx`'s
    device (module note); the ranges cover every column. Each block is complete before the call. Returns as `columns_cut`."""
    var most = parts.check(rows, cols)
    var covered = 0
    for p in range(len(parts.width)):  # driver-loop: over the column ranges
        covered += parts.width[p]
    if covered != cols:
        raise Error("columns over several devices: the ranges hold " + String(covered) + " of " + String(cols) + " columns")
    var step = _stretch(rows, cols, cells)
    var home = Int(ctx.id())
    var room = ctx.enqueue_create_buffer[DType.float32](step * cols)
    var packed = ctx.enqueue_create_buffer[DType.float32](step * most)
    ctx.synchronize()  # the memory exists before another device's queue writes it
    var staged = 0
    var at = 0
    while at < rows:  # driver-loop: over the rooms
        var m = min(step, rows - at)
        var whole = room.create_sub_buffer[DType.float32](0, m * cols)
        for p in range(len(parts.first)):  # driver-loop: over the column ranges
            var w = parts.width[p]
            var part = parts.blocks[p].create_sub_buffer[DType.float32](at * w, m * w)
            if Int(parts.contexts[p].id()) == home:
                _launch[True](ctx, whole, part, cols, parts.first[p], w, m)
                continue
            var came = packed.create_sub_buffer[DType.float32](0, m * w)
            transfer_bytes(parts.contexts[p], ctx, part, came, m * w, True)
            ctx.synchronize()
            _launch[True](ctx, whole, came, cols, parts.first[p], w, m)
            ctx.synchronize()  # scattered before the next range takes their place
            comptime if TARGET_HAS_AMD_GPU:
                staged += m * w
        ctx.enqueue_copy(dst_ptr=f32_ptr(dst + 4 * at * cols), src_buf=whole)
        ctx.synchronize()
        _ = whole^
        at += m
    _ = packed^
    _ = room^
    return staged
