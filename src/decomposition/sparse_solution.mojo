# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A SPARSE SOLUTION LEFT ON THE DEVICE (lane w1332): X of A X = B for a sparse B, as spsolve's and inv's three arrays. A block of right
sides at a time is solved (decomposition/sparse_square_run.mojo); the nonzeros of its columns are counted and written by one thread a
column, a scan between them; the blocks' rows of X^T are put one under the other, and X is their transpose (core/csr_turn.mojo). The
entries and their order are those of the host's packing (`SquareSolver.solve_sparse`). The host reads one word a block, how many entries it
has.

CARE: once per call; the loop is over the blocks. No state. A buffer a launch reads is named after the wait that ends it."""
from max.gpu.host import DeviceBuffer
from core.csr_turn import TurnAt, csr_turn_room, csr_turn_structure
from core.d64_words import D64_ZERO, dabs
from core.fast_radix_sort import frs_exclusive_scan, frs_scan_blocks
from core.neural_context import process_ctx
from decomposition.eig_general_run import GE_TPB, _gid, _grid
from decomposition.sparse_algebra_run import SpMat
from decomposition.sparse_matrix64 import SpCsr
from decomposition.sparse_series import series_gather_kernel
from decomposition.sparse_square_run import SquareSolver, _SideWords
from decomposition.structured_cells import StPtr
from decomposition.structured_run import StWords
from decomposition.tridiag_fn_run import TD_CTX_SLOT
from x_decomp.cells import I32Ptr

comptime _I32_MAX = 2147483647


def solution_line_kernel[FILL: Bool](y: StPtr, offsets: I32Ptr, columns: I32Ptr, values: StPtr, order: Int64, width: Int64):
    """Column c of the order x width block y: how many of its numbers are not 0, to offsets[c] (0 behind the last column); or (FILL) their rows
    and themselves from offsets[c] on."""
    var c = _gid()
    var k = Int(width)
    if c > k:
        return
    var at = 0
    comptime if FILL:
        if c == k:
            return
        at = Int(offsets.unsafe_load(c))
    if c < k:
        for r in range(Int(order)):
            var v = y.unsafe_load(r * k + c)
            if dabs(v) != D64_ZERO:
                comptime if FILL:
                    columns.unsafe_store(at, Int32(r))
                    values.unsafe_store(at, v)
                at += 1
    comptime if not FILL:
        offsets.unsafe_store(c, Int32(at))


def solution_offset_kernel(src: I32Ptr, dst: I32Ptr, count: Int64, before: Int64):
    """A block's offsets among those of all."""
    var c = _gid()
    if c < Int(count):
        dst.unsafe_store(c, src.unsafe_load(c) + Int32(Int(before)))


struct _Block(Movable):
    """The nonzeros of one block's columns, a column a row."""
    var width: Int
    var entries: Int
    var offsets: DeviceBuffer[DType.int32]
    var columns: DeviceBuffer[DType.int32]
    var values: DeviceBuffer[DType.uint64]

    def __init__(out self, y: StPtr, n: Int, width: Int) raises:
        """Waits."""
        var ctx = process_ctx[TD_CTX_SLOT]()
        self.width = width
        self.offsets = ctx.enqueue_create_buffer[DType.int32](width + 1)
        var none_i = ctx.enqueue_create_buffer[DType.int32](1)
        var none_w = ctx.enqueue_create_buffer[DType.uint64](1)
        var sums = ctx.enqueue_create_buffer[DType.int32](frs_scan_blocks(width + 1))
        ctx.enqueue_function[solution_line_kernel[False]](y, self.offsets.unsafe_ptr(), none_i.unsafe_ptr(), none_w.unsafe_ptr(), Int64(n),
                                                          Int64(width), grid_dim=_grid(width + 1), block_dim=GE_TPB)
        frs_exclusive_scan(ctx, self.offsets, width + 1, sums)
        var total = List[Int32](length=1, fill=Int32(0))
        var last = self.offsets.create_sub_buffer[DType.int32](width, 1)
        ctx.enqueue_copy(dst_ptr=total.unsafe_ptr(), src_buf=last)
        ctx.synchronize()
        _ = last^  # read by the copy, as the others by the launches: named after the wait
        _ = sums^
        _ = none_i^
        _ = none_w^
        self.entries = Int(total[0])
        self.columns = ctx.enqueue_create_buffer[DType.int32](max(self.entries, 1))
        self.values = ctx.enqueue_create_buffer[DType.uint64](max(self.entries, 1))
        if self.entries > 0:
            ctx.enqueue_function[solution_line_kernel[True]](y, self.offsets.unsafe_ptr(), self.columns.unsafe_ptr(), self.values.unsafe_ptr(),
                                                             Int64(n), Int64(width), grid_dim=_grid(width + 1), block_dim=GE_TPB)
            ctx.synchronize()


def solved_sparse_there[DEVICE: Bool](mut lu: SquareSolver[DEVICE], sides: SpCsr, mut made: List[SpMat[DEVICE]]) raises -> Bool:
    """X of A X = B, `sides` B^T (its values on the host or on the device), put into `made`, on the device. False, and nothing in `made`, for one
    whose transposition would pass what a 32-bit index reaches: the host packs that one. Waits. A GPU run's."""
    comptime if not DEVICE:
        return False
    else:
        var ctx = process_ctx[TD_CTX_SLOT]()
        var n = lu.n
        var k = sides.rows
        var most = lu.sides(k)
        lu.open_sides(most)
        var given = _SideWords[DEVICE](sides)
        var blocks = List[_Block]()
        var entries = 0
        for first in range(0, k, most):  # driver-loop: over the blocks of right sides
            var width = min(most, k - first)
            lu._place(given, first, width)
            lu.solve(width)
            blocks.append(_Block(lu.y_at(), n, width))
            entries += blocks[len(blocks) - 1].entries
            if csr_turn_room(k, n, entries) > _I32_MAX:
                given.keep()
                sides.val.keep()
                return False
        given.keep()  # read by launches the waits ended, as the host's lists are by its uploads
        sides.val.keep()
        var at = TurnAt(k, n, entries)
        var words = ctx.enqueue_create_buffer[DType.int32](csr_turn_room(k, n, entries))
        var joined = ctx.enqueue_create_buffer[DType.uint64](max(entries, 1))
        var row = 0
        var before = 0
        for b in range(len(blocks)):  # driver-loop: over the blocks
            var starts = words.create_sub_buffer[DType.int32](at.ptr + row, blocks[b].width + 1)
            ctx.enqueue_function[solution_offset_kernel](blocks[b].offsets.unsafe_ptr(), starts.unsafe_ptr(), Int64(blocks[b].width + 1),
                                                         Int64(before), grid_dim=_grid(blocks[b].width + 1), block_dim=GE_TPB)
            if blocks[b].entries > 0:
                var rows = words.create_sub_buffer[DType.int32](at.idx + before, blocks[b].entries)
                var values = joined.create_sub_buffer[DType.uint64](before, blocks[b].entries)
                ctx.enqueue_copy(dst_buf=rows, src_buf=blocks[b].columns)
                ctx.enqueue_copy(dst_buf=values, src_buf=blocks[b].values)
            row += blocks[b].width
            before += blocks[b].entries
        csr_turn_structure(ctx, words, k, n, entries)
        var ptr = StWords[DType.int32, DEVICE](n + 1, 0, False)
        var idx = StWords[DType.int32, DEVICE](entries, 0, False)
        var val = StWords[DType.uint64, DEVICE](entries, 0, False)
        var offsets = words.create_sub_buffer[DType.int32](at.t_ptr, n + 1)
        ctx.enqueue_copy(dst_buf=ptr.held[0], src_buf=offsets)
        if entries > 0:
            var columns = words.create_sub_buffer[DType.int32](at.t_idx, entries)
            var places = words.create_sub_buffer[DType.int32](at.place, entries)
            ctx.enqueue_copy(dst_buf=idx.held[0], src_buf=columns)
            ctx.enqueue_function[series_gather_kernel](joined.unsafe_ptr(), places.unsafe_ptr(), val.at(), Int64(entries),
                                                       grid_dim=_grid(entries), block_dim=GE_TPB)
        ctx.synchronize()
        _ = len(blocks)  # read by the copies the wait ended
        _ = joined^
        _ = words^
        made.append(SpMat[DEVICE](n, k, entries, ptr^, idx^, val^))
        return True
