# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SPARSE OPERAND OF THE QUASI-NEWTON SOLVER (lane w1095; cuML's `simple_mat/sparse.hpp`, whose `qnFitSparse` takes
a CSR): the two products the solver reads X through, over a CSR on the device, never rows x features words.

The matrix is the core's one CSR member form (core/sparse_admit.mojo `SparseCsr32`: int32 offsets and columns, float32
values) and the arithmetic core/csr_cells.mojo's:

  X W      one thread a (row, class): `csr_dot_cell` over the row's stored entries in storage order.
  X' dZ    over X's CSC form, made once a fit, each column's entries in ascending row order: `csr_dot_cell` over the
           column. Its blocks of FOLD_BLOCK entries (a function of the column's length alone) have a thread each and the
           block partials are added ascending by one thread a (column, class), so a column every row stores is as parallel
           as the rest, and the words are `csr_dot_cell`'s, which the host column (glm/host/qn_oracle.mojo) runs whole.

No atomic, no order that depends on the device: the same words on every vendor and the host.

THE CSC is a stable sort of the entries by column (core/fast_radix_sort.mojo): a CSR's entries come row by row, so each
column's stay in ascending row order, the order of core/csr_host.mojo `csr_transpose_host`.

SEVERAL DEVICES (`split`): each has its run of blocks, and the root adds the partials as it does its own: the words of
one device."""
from max.gpu.host import DeviceBuffer, DeviceContext

from core.csr_cells import F32Ptr, FOLD_BLOCK, I32Ptr, add, csr_dot_block_cell, csr_lower_bound
from core.csr_kernels import csr_mm_kernel
from core.device_fold import device_exclusive_scan_total_from, scan_total_blocks
from core.device_plan import DevicePlan
from core.device_zero import enqueue_fill
from core.driver_device_ctx import driver_device_ctx
from core.fast_radix_sort import fast_radix_sort_pairs_u32, frs_counts_len
from core.fold_x_device import fold_x_fill
from core.hostptr import f32_ptr, i32_ptr
from core.launch_words import launch_tid
from core.multi_gpu import peer_clone, transfer_queued
from core.request_words import request_int

comptime _TPB = 256
comptime _U32Ptr = MutPointer[UInt32, MutAnyOrigin]


def _grid(items: Int) -> Int:
    return max(1, (items + _TPB - 1) // _TPB)


def sparse_entry_kernel(idx: I32Ptr, keys: _U32Ptr, places: _U32Ptr, nnz: Int32):
    """The sort's input: entry e's column and its place."""
    var e = launch_tid()
    if e < Int(nnz):
        keys.unsafe_store(e, UInt32(idx.unsafe_load(e)))
        places.unsafe_store(e, UInt32(e))


def sparse_entry_rows_kernel(ptr: I32Ptr, row_of: I32Ptr, rows: Int32):
    """The row of every entry, one thread a row."""
    var r = launch_tid()
    if r < Int(rows):
        for e in range(Int(ptr.unsafe_load(r)), Int(ptr.unsafe_load(r + 1))):
            row_of.unsafe_store(e, Int32(r))


def sparse_gather_kernel(keys: _U32Ptr, places: _U32Ptr, row_of: I32Ptr, val: F32Ptr, columns: I32Ptr, trow: I32Ptr,
                         tval: F32Ptr, nnz: Int32):
    """The CSC's entry e: the column, the row and the value of the entry the sort put there."""
    var e = launch_tid()
    if e < Int(nnz):
        var at = Int(places.unsafe_load(e))
        columns.unsafe_store(e, Int32(keys.unsafe_load(e)))
        trow.unsafe_store(e, row_of.unsafe_load(at))
        tval.unsafe_store(e, val.unsafe_load(at))


def sparse_column_start_kernel(columns: I32Ptr, starts: I32Ptr, nnz: Int32, cols: Int32):
    """starts[c], c in [0, cols]: the first sorted entry whose column is c or later."""
    var c = launch_tid()
    if c <= Int(cols):
        starts.unsafe_store(c, Int32(csr_lower_bound(columns, 0, Int(nnz), c)))


def sparse_block_count_kernel(starts: I32Ptr, counts: I32Ptr, cols: Int32):
    """The blocks of FOLD_BLOCK entries of each column (none of an empty one)."""
    var c = launch_tid()
    if c < Int(cols):
        var held = Int(starts.unsafe_load(c + 1)) - Int(starts.unsafe_load(c))
        counts.unsafe_store(c, Int32((held + FOLD_BLOCK - 1) // FOLD_BLOCK))


def sparse_block_start_kernel(starts: I32Ptr, first: I32Ptr, block_at: I32Ptr, cols: Int32):
    """The first entry of every block, one thread a column. The blocks of all columns lie side by side in the entries, so
    a block ends where the next one starts (the words behind the last block's hold the entry count)."""
    var c = launch_tid()
    if c < Int(cols):
        var p0 = Int(starts.unsafe_load(c))
        var b0 = Int(first.unsafe_load(c))
        for b in range(b0, Int(first.unsafe_load(c + 1))):
            block_at.unsafe_store(b, Int32(p0 + (b - b0) * FOLD_BLOCK))


def sparse_block_kernel(block_at: I32Ptr, trow: I32Ptr, tval: F32Ptr, dz: F32Ptr, part: F32Ptr, blocks: Int32,
                        classes: Int32, base: Int32):
    """part[c + C b]: block b's entries folded against class c's dZ. `base`: the first entry `trow` and `tval` hold."""
    var t = launch_tid()
    var C = Int(classes)
    if t < Int(blocks) * C:
        var b = t // C
        var from_entry = Int(block_at.unsafe_load(b)) - Int(base)
        var to_entry = Int(block_at.unsafe_load(b + 1)) - Int(base)
        part.unsafe_store(t, csr_dot_block_cell(trow, tval, dz, from_entry, to_entry, t - b * C, C))


def sparse_block_fold_kernel(first: I32Ptr, part: F32Ptr, dst: F32Ptr, cols: Int32, classes: Int32):
    """dst[c + C j]: column j's block partials of class c added ascending (`csr_dot_cell`'s fold)."""
    var t = launch_tid()
    var C = Int(classes)
    if t < Int(cols) * C:
        var j = t // C
        var c = t - j * C
        var total = Float32(0)
        for b in range(Int(first.unsafe_load(j)), Int(first.unsafe_load(j + 1))):
            total = add(total, part.unsafe_load(c + C * b))
        dst.unsafe_store(t, total)


struct QnSparseShard(Copyable, Movable):
    """One device's run of blocks [first, first + count) and the entries they fold."""

    var ctx: DeviceContext
    var block_at: DeviceBuffer[DType.int32]
    var trow: DeviceBuffer[DType.int32]
    var tval: DeviceBuffer[DType.float32]
    var first: Int
    var count: Int
    var base: Int
    #: its copy of dZ and its blocks' partials, one word each until the first gradient makes them at the fit's classes
    var dz: DeviceBuffer[DType.float32]
    var part: DeviceBuffer[DType.float32]

    def __init__(out self, var ctx: DeviceContext, var block_at: DeviceBuffer[DType.int32],
                 var trow: DeviceBuffer[DType.int32], var tval: DeviceBuffer[DType.float32], first: Int, count: Int,
                 base: Int) raises:
        self.dz = ctx.enqueue_create_buffer[DType.float32](1)
        self.part = ctx.enqueue_create_buffer[DType.float32](1)
        self.ctx = ctx^
        self.block_at = block_at^
        self.trow = trow^
        self.tval = tval^
        self.first = first
        self.count = count
        self.base = base

    def room(mut self, dz_words: Int, classes: Int) raises:
        """The buffers a gradient of `classes` outputs writes on this device; two compares once they are there."""
        if len(self.dz) != dz_words or len(self.part) != self.count * classes:
            self.dz = self.ctx.enqueue_create_buffer[DType.float32](dz_words)
            self.part = self.ctx.enqueue_create_buffer[DType.float32](self.count * classes)
            self.ctx.synchronize()  # the memory exists before the root's queue writes it


struct QnSparseX(Copyable, Movable):
    """The CSR on the device and, after `transpose`, its CSC with the blocks of X' dZ. A copy shares the buffers (they are
    read only once made), so the machines of a one-vs-rest fit read one upload."""

    var rows: Int
    var cols: Int
    var nnz: Int
    var ptr: DeviceBuffer[DType.int32]
    var idx: DeviceBuffer[DType.int32]
    var val: DeviceBuffer[DType.float32]
    #: at most this many blocks: a column has one more than its whole runs of FOLD_BLOCK entries
    var blocks: Int
    var first: DeviceBuffer[DType.int32]
    var block_at: DeviceBuffer[DType.int32]
    var trow: DeviceBuffer[DType.int32]
    var tval: DeviceBuffer[DType.float32]
    var shards: List[QnSparseShard]

    def __init__(out self, ctx: DeviceContext, block: Int, rows: Int, cols: Int) raises:
        """The member block at host address `block` ([indptr, indices, data, nnz], core/member_csr_x.mojo FORM_CSR) in this
        fit's buffers: an upload of host arrays, or, for arrays in hand-off slots, a copy on the device. Enqueued: the
        caller's next wait ends the borrow of either."""
        var nnz = request_int(block, 3)
        self.rows = rows
        self.cols = cols
        self.nnz = nnz
        self.ptr = ctx.enqueue_create_buffer[DType.int32](rows + 1)
        self.idx = ctx.enqueue_create_buffer[DType.int32](max(nnz, 1))
        self.val = ctx.enqueue_create_buffer[DType.float32](max(nnz, 1))
        self.blocks = 0
        self.first = ctx.enqueue_create_buffer[DType.int32](1)
        self.block_at = ctx.enqueue_create_buffer[DType.int32](1)
        self.trow = ctx.enqueue_create_buffer[DType.int32](1)
        self.tval = ctx.enqueue_create_buffer[DType.float32](1)
        self.shards = List[QnSparseShard]()
        if request_int(block, 0) < 0:  # (THE FOLD X WORDS of three slots, core/fold_x_device.mojo; one compare a fit)
            fold_x_fill(ctx, self.ptr.create_sub_buffer[DType.float32](0, rows + 1), request_int(block, 0), rows + 1)
            if nnz > 0:
                fold_x_fill(ctx, self.idx.create_sub_buffer[DType.float32](0, nnz), request_int(block, 1), nnz)
                fold_x_fill(ctx, self.val, request_int(block, 2), nnz)
            return
        ctx.enqueue_copy(dst_buf=self.ptr, src_ptr=i32_ptr(request_int(block, 0)))
        if nnz > 0:
            ctx.enqueue_copy(dst_buf=self.idx, src_ptr=i32_ptr(request_int(block, 1)))
            ctx.enqueue_copy(dst_buf=self.val, src_ptr=f32_ptr(request_int(block, 2)))

    def transpose(mut self, ctx: DeviceContext) raises:
        """The CSC and its blocks (module docstring), once a fit. One wait, which also ends the upload's borrow."""
        var held = max(self.nnz, 1)
        self.blocks = self.cols + self.nnz // FOLD_BLOCK
        self.trow = ctx.enqueue_create_buffer[DType.int32](held)
        self.tval = ctx.enqueue_create_buffer[DType.float32](held)
        self.first = ctx.enqueue_create_buffer[DType.int32](self.cols + 1)
        self.block_at = ctx.enqueue_create_buffer[DType.int32](self.blocks + 1)
        var keys = ctx.enqueue_create_buffer[DType.uint32](held)
        var places = ctx.enqueue_create_buffer[DType.uint32](held)
        var keys_work = ctx.enqueue_create_buffer[DType.uint32](held)
        var places_work = ctx.enqueue_create_buffer[DType.uint32](held)
        var digits = ctx.enqueue_create_buffer[DType.int32](frs_counts_len(held))
        var row_of = ctx.enqueue_create_buffer[DType.int32](held)
        var columns = ctx.enqueue_create_buffer[DType.int32](held)
        var starts = ctx.enqueue_create_buffer[DType.int32](self.cols + 1)
        var counts = ctx.enqueue_create_buffer[DType.int32](self.cols)
        var sums = ctx.enqueue_create_buffer[DType.int32](scan_total_blocks(self.cols))
        if self.nnz > 0:
            ctx.enqueue_function[sparse_entry_kernel](
                self.idx.unsafe_ptr(), keys.unsafe_ptr(), places.unsafe_ptr(), Int32(self.nnz),
                grid_dim=(_grid(self.nnz), 1, 1), block_dim=(_TPB, 1, 1))
            ctx.enqueue_function[sparse_entry_rows_kernel](
                self.ptr.unsafe_ptr(), row_of.unsafe_ptr(), Int32(self.rows),
                grid_dim=(_grid(self.rows), 1, 1), block_dim=(_TPB, 1, 1))
            fast_radix_sort_pairs_u32(ctx, self.nnz, keys, places, keys_work, places_work, digits)
            ctx.enqueue_function[sparse_gather_kernel](
                keys.unsafe_ptr(), places.unsafe_ptr(), row_of.unsafe_ptr(), self.val.unsafe_ptr(),
                columns.unsafe_ptr(), self.trow.unsafe_ptr(), self.tval.unsafe_ptr(), Int32(self.nnz),
                grid_dim=(_grid(self.nnz), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[sparse_column_start_kernel](
            columns.unsafe_ptr(), starts.unsafe_ptr(), Int32(self.nnz), Int32(self.cols),
            grid_dim=(_grid(self.cols + 1), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.enqueue_function[sparse_block_count_kernel](
            starts.unsafe_ptr(), counts.unsafe_ptr(), Int32(self.cols),
            grid_dim=(_grid(self.cols), 1, 1), block_dim=(_TPB, 1, 1))
        device_exclusive_scan_total_from(ctx, counts, self.first, self.cols, sums)
        enqueue_fill[DType.int32](ctx, self.block_at, Int32(self.nnz))
        ctx.enqueue_function[sparse_block_start_kernel](
            starts.unsafe_ptr(), self.first.unsafe_ptr(), self.block_at.unsafe_ptr(), Int32(self.cols),
            grid_dim=(_grid(self.cols), 1, 1), block_dim=(_TPB, 1, 1))
        ctx.synchronize()
        _ = sums^  # the scratch, named past the wait above
        _ = counts^
        _ = starts^
        _ = columns^
        _ = row_of^
        _ = digits^
        _ = places_work^
        _ = keys_work^
        _ = places^
        _ = keys^

    def split(mut self, dplan: DevicePlan, ctx: DeviceContext) raises:
        """The blocks shared out over the plan's devices, once a fit, after `transpose`; nothing for a plan of one."""
        if dplan.single():
            return
        var count = Int(dplan.setting)
        if count < 1 or count > 64:
            raise Error("parallel GLM requires 1..64 devices")
        var home = ctx.enqueue_create_host_buffer[DType.int32](self.blocks + 1)
        ctx.enqueue_copy(dst_ptr=home.unsafe_ptr(), src_buf=self.block_at)
        ctx.synchronize()
        var active = min(count, self.blocks)
        for rank in range(active):  # driver-loop: over the plan's device shards
            var first = self.blocks * rank // active
            var held = self.blocks * (rank + 1) // active - first
            var base = Int(home.unsafe_ptr().unsafe_load(first))
            var entries = Int(home.unsafe_ptr().unsafe_load(first + held)) - base
            # (blocks of no entry at the end: a view of one entry, which nothing reads)
            var at = base if entries > 0 else 0
            var device = driver_device_ctx(dplan, rank)
            var at_view = self.block_at.create_sub_buffer[DType.int32](first, held + 1)
            var row_view = self.trow.create_sub_buffer[DType.int32](at, max(entries, 1))
            var val_view = self.tval.create_sub_buffer[DType.float32](at, max(entries, 1))
            var at_there = peer_clone(ctx, device, at_view)
            var rows_there = peer_clone(ctx, device, row_view)
            var vals_there = peer_clone(ctx, device, val_view)
            device.synchronize()
            _ = at_view^
            _ = row_view^
            _ = val_view^
            self.shards.append(QnSparseShard(device^, at_there^, rows_there^, vals_there^, first, held, base))
        _ = home^

    def shard_room(mut self, classes: Int) raises:
        """Every device's gradient buffers, made before the machines of a one-vs-rest fit take their copies of this
        operand, so that they share them (each machine made its own). Nothing for one device."""
        for rank in range(len(self.shards)):  # driver-loop: over the plan's device shards
            self.shards[rank].room(self.rows * classes, classes)

    def work_floats(self, classes: Int) -> Int:
        """The float32 words of `gradient`'s `part`."""
        return max(self.blocks * classes, 1)

    def forward(mut self, ctx: DeviceContext, mut z: DeviceBuffer[DType.float32], mut w: DeviceBuffer[DType.float32],
                classes: Int) raises:
        """z[c + C r] = the row r of X against w[c + C j], j below the features (a bias behind them is not read)."""
        ctx.enqueue_function[csr_mm_kernel](
            self.ptr.unsafe_ptr(), self.idx.unsafe_ptr(), self.val.unsafe_ptr(), w.unsafe_ptr(), z.unsafe_ptr(),
            Int32(self.rows), Int32(classes),
            grid_dim=(_grid(self.rows * classes), 1, 1), block_dim=(_TPB, 1, 1))

    def gradient(mut self, ctx: DeviceContext, mut dst: DeviceBuffer[DType.float32],
                 mut dz: DeviceBuffer[DType.float32], mut part: DeviceBuffer[DType.float32], classes: Int) raises:
        """dst[c + C j] = the column j of X against dz[c + C r]."""
        if len(self.shards) == 0:
            ctx.enqueue_function[sparse_block_kernel](
                self.block_at.unsafe_ptr(), self.trow.unsafe_ptr(), self.tval.unsafe_ptr(), dz.unsafe_ptr(),
                part.unsafe_ptr(), Int32(self.blocks), Int32(classes), Int32(0),
                grid_dim=(_grid(self.blocks * classes), 1, 1), block_dim=(_TPB, 1, 1))
        else:
            self._gradient_shards(ctx, dz, part, classes)
        ctx.enqueue_function[sparse_block_fold_kernel](
            self.first.unsafe_ptr(), part.unsafe_ptr(), dst.unsafe_ptr(), Int32(self.cols), Int32(classes),
            grid_dim=(_grid(self.cols * classes), 1, 1), block_dim=(_TPB, 1, 1))

    def _gradient_shards(mut self, ctx: DeviceContext, mut dz: DeviceBuffer[DType.float32],
                         mut part: DeviceBuffer[DType.float32], classes: Int) raises:
        """The block partials of every device, brought to the root's `part`. Waits (dZ crosses the devices)."""
        ctx.synchronize()
        for rank in range(len(self.shards)):  # driver-loop: over the plan's device shards
            ref shard = self.shards[rank]
            shard.room(len(dz), classes)  # (made by the fit's first gradient)
            transfer_queued(ctx, shard.ctx, dz, shard.dz)
        ctx.synchronize()  # one wait for every device's copy
        for rank in range(len(self.shards)):  # driver-loop: over the plan's device shards
            ref shard = self.shards[rank]
            shard.ctx.enqueue_function[sparse_block_kernel](
                shard.block_at.unsafe_ptr(), shard.trow.unsafe_ptr(), shard.tval.unsafe_ptr(),
                shard.dz.unsafe_ptr(), shard.part.unsafe_ptr(), Int32(shard.count), Int32(classes),
                Int32(shard.base),
                grid_dim=(_grid(shard.count * classes), 1, 1), block_dim=(_TPB, 1, 1))
        var places = List[DeviceBuffer[DType.float32]](capacity=len(self.shards))
        for rank in range(len(self.shards)):  # driver-loop: over the plan's device shards
            ref shard = self.shards[rank]
            shard.ctx.synchronize()
            places.append(part.create_sub_buffer[DType.float32](shard.first * classes, shard.count * classes))
            transfer_queued(shard.ctx, ctx, shard.part, places[rank])
        for rank in range(len(self.shards)):  # driver-loop: over the plan's device shards (every copy is under way)
            self.shards[rank].ctx.synchronize()
        ctx.synchronize()
        _ = places^  # the copies above run on the root's queue: past its wait
