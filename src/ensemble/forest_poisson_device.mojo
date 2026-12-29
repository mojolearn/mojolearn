# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LEAVES' POISSON SUMS ON THE DEVICE (lane w707a; ensemble/forest_poisson_units.mojo says what and why): each
row's two integer terms by one launch, then a tree at a time its draw by its fit's own launch and one thread a drawn row,
which walks to its leaf and adds the row's terms there as
8-bit pieces into 32-bit counters (order-free exact sums without a 64-bit atomic, which Metal lacks), and one thread a cell
folds the counters into the Int64 totals after at most POISSON_CHUNK rows, before a counter could overflow. X, y, the
weights and the forest go up once; the totals come down once."""
from std.atomic import Atomic
from max.gpu import block_dim, block_idx, grid_dim, thread_idx
from max.gpu.host import DeviceContext
from core.fold_x_device import fold_x_fill
from core.neural_context import process_ctx
from ensemble.forest_auxiliary_device import ForestDrawsDevice
from ensemble.forest_auxiliary_units import AuxF32, AuxI32, ForestOobDraws, forest_et_oob_sampled
from ensemble.forest_poisson_units import poisson_down, poisson_exponent, poisson_leaf_of, poisson_sums, poisson_terms

#: the pieces of a term below 2^31, 8 bits each, and the counters a cell takes (two terms)
comptime POISSON_PIECES = 4
comptime POISSON_COUNTERS = 2 * POISSON_PIECES
#: the rows whose pieces fit a counter: 255 * 2^23 < 2^31
comptime POISSON_CHUNK = 1 << 23
comptime POISSON_TPB = 256
#: the largest-value scan's blocks: each thread strides the values and makes one atomic max
comptime POISSON_SCAN_BLOCKS = 64


def poisson_largest_kernel(values: MutPointer[Int32, MutAnyOrigin], n: Int64, top: MutPointer[Int32, MutAnyOrigin]):
    """top[0] = the largest float32 bit pattern of n non-negative values."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var step = Int(grid_dim.x) * Int(block_dim.x)
    var best = Int32(0)
    while i < Int(n):
        best = max(best, values[unsafe_offset=i])
        i += step
    if best > Int32(0):
        _ = Atomic.max(top, best)


def poisson_terms_kernel(
    y: MutPointer[Float32, MutAnyOrigin],
    w: MutPointer[Float32, MutAnyOrigin],
    terms: MutPointer[UInt32, MutAnyOrigin],
    cells: Int64,
    targets: Int32,
    weighted: Int32,
    y_down: UInt64,
    w_down: UInt64,
):
    """One (row, target) a thread, once a fit: its two terms at 2 * (row * targets + target)."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(cells):
        return
    var row = i // Int(targets)
    var term = poisson_terms(y[unsafe_offset=i], w[unsafe_offset=row if weighted != Int32(0) else 0], weighted != Int32(0), y_down, w_down)
    terms[unsafe_offset=2 * i] = term.sum
    terms[unsafe_offset=2 * i + 1] = term.log


def poisson_scatter_kernel[MISSING: Bool](
    x: MutPointer[Float32, MutAnyOrigin],
    terms: MutPointer[UInt32, MutAnyOrigin],
    draw: MutPointer[Int32, MutAnyOrigin],
    colid: MutPointer[Int32, MutAnyOrigin],
    quesval: MutPointer[Float32, MutAnyOrigin],
    left: MutPointer[Int32, MutAnyOrigin],
    counters: MutPointer[Int32, MutAnyOrigin],
    base: Int32,
    first: Int32,
    count: Int32,
    rows: Int32,
    cols: Int32,
    targets: Int32,
    row_major: Int32,
    drawn: Int32,
):
    """One drawn row a thread: its leaf in the tree at node `base`, its terms' pieces added to the leaf's counters
    (`drawn` 0: no bootstrap, draw i is row i). MISSING (lane w1101b, compile time; the launch names it):
    `poisson_leaf_of`'s."""
    var i = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if i >= Int(count):
        return
    i += Int(first)
    var row = Int(draw[unsafe_offset=i]) if drawn != Int32(0) else i
    var node = poisson_leaf_of[MISSING](colid, quesval, left, Int(base), x, row, Int(rows), Int(cols), row_major != Int32(0))
    for o in range(Int(targets)):  # small-loop(the targets)
        var sum_term = terms[unsafe_offset=2 * (row * Int(targets) + o)]
        var log_term = terms[unsafe_offset=2 * (row * Int(targets) + o) + 1]
        var at = counters.unsafe_offset((node * Int(targets) + o) * POISSON_COUNTERS)
        for k in range(POISSON_PIECES):  # small-loop(the pieces)
            var a = (sum_term >> UInt32(8 * k)) & UInt32(255)
            var b = (log_term >> UInt32(8 * k)) & UInt32(255)
            if a != UInt32(0):
                _ = Atomic.fetch_add(at.unsafe_offset(k), Int32(Int(a)))
            if b != UInt32(0):
                _ = Atomic.fetch_add(at.unsafe_offset(POISSON_PIECES).unsafe_offset(k), Int32(Int(b)))


def poisson_fold_kernel(counters: MutPointer[Int32, MutAnyOrigin], totals: MutPointer[Int64, MutAnyOrigin],
                        base: Int64, cells: Int32):
    """One (node, target) a thread: its counters into its two Int64 totals from cell `base` on, the counters set to 0
    for the next rows."""
    var c = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if c >= Int(cells):
        return
    var at = counters.unsafe_offset(c * POISSON_COUNTERS)
    var a = Int64(0)
    var b = Int64(0)
    for k in range(POISSON_PIECES):  # small-loop(the pieces)
        a += Int64(at[unsafe_offset=k]) << Int64(8 * k)
        b += Int64(at[unsafe_offset=POISSON_PIECES + k]) << Int64(8 * k)
        at[unsafe_offset=k] = Int32(0)
        at[unsafe_offset=POISSON_PIECES + k] = Int32(0)
    var cell = 2 * (Int(base) + c)
    totals[unsafe_offset=cell] = totals[unsafe_offset=cell] + a
    totals[unsafe_offset=cell + 1] = totals[unsafe_offset=cell + 1] + b


def forest_poisson_sums_device(forest: List[Int], trees: Int, targets: Int, x: Int, y: Int, weights: Int, rows: Int,
                               cols: Int, bootstrap: Bool, draws: ForestOobDraws, row_major: Bool, dst: Int) raises:
    """`forest_poisson_sums_host` on the glue's device: the same integers, so the same words."""
    var ctx = process_ctx["MojolearnTreesT39AuxiliaryV1"]()
    var offsets = AuxI32(unsafe_from_address=forest[0])
    var nodes = Int(offsets[unsafe_offset=trees])
    var weighted = weights != 0
    var sampled = forest_et_oob_sampled(rows, draws.max_samples) if bootstrap else rows
    var widest = 1
    for t in range(trees):  # driver-loop: over trees (the widest one sizes the counters)
        widest = max(widest, Int(offsets[unsafe_offset=t + 1]) - Int(offsets[unsafe_offset=t]))
    var dcol = ctx.enqueue_create_buffer[DType.int32](max(nodes, 1))
    var dthr = ctx.enqueue_create_buffer[DType.float32](max(nodes, 1))
    var dleft = ctx.enqueue_create_buffer[DType.int32](max(nodes, 1))
    var dx = ctx.enqueue_create_buffer[DType.float32](max(rows * cols, 1))
    var dy = ctx.enqueue_create_buffer[DType.float32](max(rows * targets, 1))
    var dw = ctx.enqueue_create_buffer[DType.float32](rows if weighted else 1)
    var ddraw = ctx.enqueue_create_buffer[DType.int32](max(sampled, 1) if bootstrap else 1)
    var dcount = ctx.enqueue_create_buffer[DType.int32](widest * targets * POISSON_COUNTERS)
    var dtotal = ctx.enqueue_create_buffer[DType.int64](max(2 * nodes * targets, 1))
    var dtop_y = ctx.enqueue_create_buffer[DType.int32](1)
    var dtop_w = ctx.enqueue_create_buffer[DType.int32](1)
    ctx.enqueue_memset(dcount, Int32(0))
    ctx.enqueue_memset(dtotal, Int64(0))
    ctx.enqueue_memset(dtop_y, Int32(0))
    ctx.enqueue_memset(dtop_w, Int32(0))
    ctx.enqueue_copy(dst_buf=dcol, src_ptr=AuxI32(unsafe_from_address=forest[1]))
    ctx.enqueue_copy(dst_buf=dthr, src_ptr=AuxF32(unsafe_from_address=forest[2]))
    ctx.enqueue_copy(dst_buf=dleft, src_ptr=AuxI32(unsafe_from_address=forest[3]))
    fold_x_fill(ctx, dx, x, rows * cols)  # (lane w1090d: X and y host addresses, or a fit's hand-off slots)
    fold_x_fill(ctx, dy, y, rows * targets)
    ctx.enqueue_function[poisson_largest_kernel](
        dy.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Int32](), Int64(rows * targets),
        dtop_y.unsafe_ptr(), grid_dim=POISSON_SCAN_BLOCKS, block_dim=POISSON_TPB)
    if weighted:
        fold_x_fill(ctx, dw, weights, rows)  # (lane w1107: a host address, or the weights' hand-off slot)
        ctx.enqueue_function[poisson_largest_kernel](
            dw.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]().unsafe_bitcast[Int32](), Int64(rows),
            dtop_w.unsafe_ptr(), grid_dim=POISSON_SCAN_BLOCKS, block_dim=POISSON_TPB)
    var tops = List[Int32](length=2, fill=Int32(0))
    ctx.enqueue_copy(dst_ptr=tops.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=dtop_y)
    ctx.enqueue_copy(dst_ptr=(tops.unsafe_ptr().unsafe_offset(1)).unsafe_origin_cast[MutAnyOrigin](), src_buf=dtop_w)
    ctx.synchronize()
    var y_exp = poisson_exponent(tops[0])
    var w_exp = poisson_exponent(tops[1]) if weighted else 0
    var dterm = ctx.enqueue_create_buffer[DType.uint32](max(2 * rows * targets, 1))
    ctx.enqueue_function[poisson_terms_kernel](
        dy.unsafe_ptr(), dw.unsafe_ptr(), dterm.unsafe_ptr(), Int64(rows * targets), Int32(targets),
        Int32(1) if weighted else Int32(0), poisson_down(y_exp), poisson_down(w_exp),
        grid_dim=(rows * targets + POISSON_TPB - 1) // POISSON_TPB, block_dim=POISSON_TPB)
    var steer = ForestDrawsDevice(ctx, draws, rows, bootstrap)
    for t in range(trees):  # driver-loop: over trees (a draw launch, then a scatter and a fold launch a chunk of rows)
        if bootstrap:
            steer.launch(ctx, ddraw, t, rows, sampled)
        var base = Int(offsets[unsafe_offset=t])
        var cells = (Int(offsets[unsafe_offset=t + 1]) - base) * targets
        var first = 0
        while first < sampled:  # driver-loop: over the row chunks (POISSON_CHUNK)
            var count = min(sampled - first, POISSON_CHUNK)
            if draws.missing:
                # (lane w1101b) a MISSING model and rows that may hold a NaN: the walk's missing form
                ctx.enqueue_function[poisson_scatter_kernel[True]](
                    dx.unsafe_ptr(), dterm.unsafe_ptr(), ddraw.unsafe_ptr(), dcol.unsafe_ptr(),
                    dthr.unsafe_ptr(), dleft.unsafe_ptr(), dcount.unsafe_ptr(), Int32(base), Int32(first), Int32(count),
                    Int32(rows), Int32(cols), Int32(targets), Int32(1) if row_major else Int32(0),
                    Int32(1) if bootstrap else Int32(0), grid_dim=(count + POISSON_TPB - 1) // POISSON_TPB, block_dim=POISSON_TPB)
            else:
                ctx.enqueue_function[poisson_scatter_kernel[False]](
                    dx.unsafe_ptr(), dterm.unsafe_ptr(), ddraw.unsafe_ptr(), dcol.unsafe_ptr(),
                    dthr.unsafe_ptr(), dleft.unsafe_ptr(), dcount.unsafe_ptr(), Int32(base), Int32(first), Int32(count),
                    Int32(rows), Int32(cols), Int32(targets), Int32(1) if row_major else Int32(0),
                    Int32(1) if bootstrap else Int32(0), grid_dim=(count + POISSON_TPB - 1) // POISSON_TPB, block_dim=POISSON_TPB)
            ctx.enqueue_function[poisson_fold_kernel](
                dcount.unsafe_ptr(), dtotal.unsafe_ptr(), Int64(base * targets), Int32(cells),
                grid_dim=(cells + POISSON_TPB - 1) // POISSON_TPB, block_dim=POISSON_TPB)
            first += count
    var totals = List[Int64](length=max(2 * nodes * targets, 1), fill=Int64(0))
    ctx.enqueue_copy(dst_ptr=totals.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), src_buf=dtotal)
    ctx.synchronize()
    poisson_sums(Int(totals.unsafe_ptr()), nodes * targets, y_exp, w_exp, dst)
    _ = len(totals)
    _ = len(tops)
    _ = steer^
    _ = dcol^
    _ = dthr^
    _ = dleft^
    _ = dx^
    _ = dy^
    _ = dterm^
    _ = dw^
    _ = ddraw^
    _ = dcount^
    _ = dtotal^
    _ = dtop_y^
    _ = dtop_w^
