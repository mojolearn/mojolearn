# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A MATRIX WHOSE COLUMNS ARE CUT OVER SEVERAL DEVICES, ON THE DEVICES (lane w1142): the one body of the two moves between a
row-major host matrix of float32 words and its column ranges, each a dense block on its own device.

  columns_cut      the host matrix up, each range's columns gathered and put into the range's block (the scalers' fit:
                   preprocessing/column_blocks_device.mojo; a loaded forecaster's series: holtwinters/series_parts_device.mojo)
  columns_joined   the blocks' columns scattered side by side, the whole matrix home in one piece (ExponentialSmoothing's
                   fitted components, and its predict and forecast over several devices)

THE ROOM. The first device holds a stretch of whole rows at a time, with the widest range that leaves it packed beside them, at
most `cells` words together (the callers' bound: parallel/parallel_shard_native_run.mojo `room_cells`), so a matrix larger than
that costs more waits, never more memory; a stretch's words read no other's, so the answer does not depend on the bound.

A RANGE TOO LARGE FOR ITS DEVICE. A range stays on its device where the device has the memory for it (`part_stays`). One that
does not lies in host memory, a dense block like the others (`ColumnParts.add_home`): the cut packs its columns on the first
device and sends them home, the join sends them up and scatters them there. Its words cross the host link once more in each
direction, and no host loop runs over them.

WHAT CROSSES THE HOST LINK, for r rows of c columns: 4 r c bytes, once, in either direction, however many devices and ranges
there are. A range on another device than the first is one device copy a stretch (core/multi_gpu.mojo `transfer_bytes`);
between two AMD devices it is staged through pinned host memory, and those words are what both functions return.

The words are moved, never computed with. State: the bound a native check may set (`part_stays`), one word a process, 0 in every
other use."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.accelerator_target import TARGET_HAS_AMD_GPU
from core.device_room import device_room
from core.hostptr import f32_ptr
from core.multi_gpu import copy_columns_kernel, transfer_bytes
from core.shared_slot import SharedSlot

comptime _TPB = 256

#: How many times over a device's free memory must hold a part that stays there: the part itself, and the work on it or on the
#: next one, at most three times its words (a Holt-Winters fit: its input twice and its components twice are two and two
#: thirds; a scaler's NaN fill: the rows, the filled rows and their slot). A reckoned bound on bytes, whatever the shape.
comptime PART_ROOM = 4


struct _PartsBound(Defaultable, Movable):
    """0, or the most words of a part that stays on a device, set by a native check."""
    var words: Int

    def __init__(out self):
        self.words = 0


comptime _PARTS_BOUND = SharedSlot[_PartsBound, "MojolearnColumnPartsBoundV1"]


def part_stays(ctx: DeviceContext, words: Int, beside: Int = 0) raises -> Bool:
    """Whether a part of `words` float32 words stays on `ctx`'s device while the other parts are worked on: the device's free
    memory now is PART_ROOM times the part and the `beside` words of a room that will lie there too. Read once a part."""
    var bound = _PARTS_BOUND.get_or_create_ptr()[].words
    if bound > 0:
        return words <= bound
    return Int(ctx.get_memory_info()[0]) // 4 >= PART_ROOM * words + beside


def part_words_set(words: Int) raises:
    """Bound the parts that stay on a device for the calls that follow, so that a few words are too many (checks/native_tests/
    parallel_rooms_device.mojo); 0: the devices' memory again. For a check alone, with no driver call running beside it."""
    var bound = _PARTS_BOUND.get_or_create_ptr()
    bound[].words = words


struct ColumnParts(Movable):
    """The column ranges of one matrix: for range p its first column, its width, its block (rows x width words, row-major) and
    the context the calling thread uses on the block's device (core/driver_device_ctx.mojo `driver_process_ctx`); or, where
    `home` is not 0, the address of its block in host memory, which the caller keeps through the call."""
    var first: List[Int]
    var width: List[Int]
    var blocks: List[DeviceBuffer[DType.float32]]
    var contexts: List[DeviceContext]
    var home: List[Int]

    def __init__(out self, capacity: Int):
        self.first = List[Int](capacity=capacity)
        self.width = List[Int](capacity=capacity)
        self.blocks = List[DeviceBuffer[DType.float32]](capacity=capacity)
        self.contexts = List[DeviceContext](capacity=capacity)
        self.home = List[Int](capacity=capacity)

    def add(mut self, first: Int, width: Int, var block: DeviceBuffer[DType.float32], var context: DeviceContext):
        self.first.append(first)
        self.width.append(width)
        self.blocks.append(block^)
        self.contexts.append(context^)
        self.home.append(0)

    def add_home(mut self, first: Int, width: Int, address: Int, var context: DeviceContext) raises:
        """A range whose block lies in host memory (module note); `context` is its device's, on which nothing is put."""
        var none = context.enqueue_create_buffer[DType.float32](1)
        self.add(first, width, none^, context^)
        self.home[len(self.home) - 1] = address

    def check(self, rows: Int, cols: Int, first_device: Int) raises -> Int:
        """The widest range that leaves the first device packed, 0 when none does; refused where a range is empty, outside the
        matrix or longer than its block."""
        var most = 0
        for p in range(len(self.first)):  # driver-loop: over the column ranges
            var w = self.width[p]
            if (self.first[p] < 0 or w < 1 or self.first[p] + w > cols
                    or (self.home[p] == 0 and len(self.blocks[p]) < rows * w)):
                raise Error("columns over several devices: the range " + String(self.first[p]) + " + " + String(w) + " of "
                            + String(cols) + " columns and its block of " + String(len(self.blocks[p])) + " words")
            if self.home[p] != 0 or Int(self.contexts[p].id()) != first_device:
                most = max(most, w)
        if rows < 1 or len(self.first) < 1:
            raise Error("columns over several devices: a matrix of no rows, or no column range")
        return most


def _stretch(ctx: DeviceContext, rows: Int, words: Int, cells: Int) raises -> Int:
    """The rows of one room (module note), `words` of it each: as many as `cells` words hold, fewer where the device has less
    free (lane w1383; core/device_room.mojo), at least one. Once a cut or a join."""
    return max(1, device_room(ctx, min(rows, max(cells // words, 1)), 4 * words))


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
    var here = Int(ctx.id())
    var most = parts.check(rows, cols, here)
    var step = _stretch(ctx, rows, cols + most, cells)
    var room = ctx.enqueue_create_buffer[DType.float32](step * cols)
    var packed = ctx.enqueue_create_buffer[DType.float32](max(step * most, 1))
    ctx.synchronize()
    var staged = 0
    var at = 0
    while at < rows:  # driver-loop: over the rooms
        var m = min(step, rows - at)
        var whole = room.create_sub_buffer[DType.float32](0, m * cols)
        ctx.enqueue_copy(dst_buf=whole, src_ptr=f32_ptr(x + 4 * at * cols))
        for p in range(len(parts.first)):  # driver-loop: over the column ranges
            var w = parts.width[p]
            if parts.home[p] == 0 and Int(parts.contexts[p].id()) == here:
                var place = parts.blocks[p].create_sub_buffer[DType.float32](at * w, m * w)
                _launch[False](ctx, whole, place, cols, parts.first[p], w, m)
                continue
            var sent = packed.create_sub_buffer[DType.float32](0, m * w)
            _launch[False](ctx, whole, sent, cols, parts.first[p], w, m)
            if parts.home[p] != 0:
                # on this one queue: read before the next range takes its place, home by the room's wait
                ctx.enqueue_copy(dst_ptr=f32_ptr(parts.home[p] + 4 * at * w), src_buf=sent)
                continue
            ctx.synchronize()  # the words are there before another device's queue reads them
            var place = parts.blocks[p].create_sub_buffer[DType.float32](at * w, m * w)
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
    var here = Int(ctx.id())
    var most = parts.check(rows, cols, here)
    var covered = 0
    for p in range(len(parts.width)):  # driver-loop: over the column ranges
        covered += parts.width[p]
    if covered != cols:
        raise Error("columns over several devices: the ranges hold " + String(covered) + " of " + String(cols) + " columns")
    var step = _stretch(ctx, rows, cols + most, cells)
    var room = ctx.enqueue_create_buffer[DType.float32](step * cols)
    var packed = ctx.enqueue_create_buffer[DType.float32](max(step * most, 1))
    ctx.synchronize()  # the memory exists before another device's queue writes it
    var staged = 0
    var at = 0
    while at < rows:  # driver-loop: over the rooms
        var m = min(step, rows - at)
        var whole = room.create_sub_buffer[DType.float32](0, m * cols)
        var reading = False  # a launch of a range from host memory may still read the packed words
        for p in range(len(parts.first)):  # driver-loop: over the column ranges
            var w = parts.width[p]
            if parts.home[p] == 0 and Int(parts.contexts[p].id()) == here:
                var part = parts.blocks[p].create_sub_buffer[DType.float32](at * w, m * w)
                _launch[True](ctx, whole, part, cols, parts.first[p], w, m)
                continue
            var came = packed.create_sub_buffer[DType.float32](0, m * w)
            if parts.home[p] != 0:
                # on this one queue: scattered before the next range takes its place
                ctx.enqueue_copy(dst_buf=came, src_ptr=f32_ptr(parts.home[p] + 4 * at * w))
                _launch[True](ctx, whole, came, cols, parts.first[p], w, m)
                reading = True
                continue
            if reading:
                ctx.synchronize()
                reading = False
            var part = parts.blocks[p].create_sub_buffer[DType.float32](at * w, m * w)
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
