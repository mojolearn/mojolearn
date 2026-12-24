# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE METRIC'S SPACE, the device column (lane w709; neighbors/metric_space.mojo's module note): the rows uploaded once,
one launch with one thread per moved coordinate over the one cell `metric_space_cell`, the moved rows downloaded once.
Whether a factor scales a column or a triangular matrix mixes them is a compile-time choice of the kernel, made once per
launch. Launched only for a state with metric_params: once per fit or import and once per query. State: none (two units
compile this file: the neighbours table's and the DBSCAN table's, each on its own context)."""
from std.atomic import Atomic
from std.math import ceildiv, isfinite
from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from core.device_zero import enqueue_fill
from core.fold_x_device import fold_x_emit, fold_x_fill
from neighbors.metric_space import metric_space_cell, metric_space_check, MSPACE_SCALE, MSPACE_LOWER

comptime _TPB = 256
comptime _FP = MutPointer[Float32, MutAnyOrigin]
comptime _IP = MutPointer[Int32, MutAnyOrigin]


def metric_space_kernel[LINEAR: Bool](x: _FP, c: _FP, m: _FP, dst: _FP, flag: _IP, cells: Int64, d: Int32,
                                      lower: Int32):
    """dst[row, i] = coordinate i of row `row` moved; flag[0] = 1 when a moved value is not finite."""
    var at = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if at >= Int(cells):
        return
    var width = Int(d)
    var row = at // width
    var v = metric_space_cell[LINEAR](x, c, m, row, at - row * width, width, lower != 0)
    dst.unsafe_store(at, v)
    if not isfinite(v):
        _ = Atomic.max(flag, Int32(1))


def metric_space_device(ctx: DeviceContext, x: Int, centre: Int, map_words: Int, dst: Int, rows: Int, d: Int,
                        kind: Int) raises -> Int:
    """The device column of the move: `rows` x `d` float32 rows at `x` into the words at `dst`, each a host address or a
    slot's word (core/fold_x_device.mojo; lane w833: a prediction's rows moved without leaving the device). 1 when a
    moved value is not finite, else 0. Synchronized before it returns."""
    metric_space_check(x, centre, map_words, dst, rows, d, kind)
    if rows == 0:
        return 0
    var cells = rows * d
    var linear = kind != MSPACE_SCALE
    var dx = ctx.enqueue_create_buffer[DType.float32](cells)
    var dc = ctx.enqueue_create_buffer[DType.float32](d)
    var dm = ctx.enqueue_create_buffer[DType.float32](d * d if linear else d)
    var moved = ctx.enqueue_create_buffer[DType.float32](cells)
    var flag = ctx.enqueue_create_buffer[DType.int32](1)
    fold_x_fill(ctx, dx, x, cells)
    ctx.enqueue_copy(dst_buf=dc, src_ptr=_FP(unsafe_from_address=centre))
    ctx.enqueue_copy(dst_buf=dm, src_ptr=_FP(unsafe_from_address=map_words))
    enqueue_fill(ctx, flag, Int32(0))
    var px = _FP(unsafe_from_address=Int(dx.unsafe_ptr()))
    var pc = _FP(unsafe_from_address=Int(dc.unsafe_ptr()))
    var pm = _FP(unsafe_from_address=Int(dm.unsafe_ptr()))
    var po = _FP(unsafe_from_address=Int(moved.unsafe_ptr()))
    var pf = _IP(unsafe_from_address=Int(flag.unsafe_ptr()))
    if linear:
        ctx.enqueue_function[metric_space_kernel[True]](
            px, pc, pm, po, pf, Int64(cells), Int32(d), Int32(1 if kind == MSPACE_LOWER else 0),
            grid_dim=ceildiv(cells, _TPB), block_dim=_TPB,
        )
    else:
        ctx.enqueue_function[metric_space_kernel[False]](
            px, pc, pm, po, pf, Int64(cells), Int32(d), Int32(0), grid_dim=ceildiv(cells, _TPB), block_dim=_TPB,
        )
    var status = ctx.enqueue_create_host_buffer[DType.int32](1)
    ctx.enqueue_copy(dst_buf=status, src_buf=flag)
    fold_x_emit(ctx, moved, dst, cells)  # waits: the rows and the word above are both home
    var word = Int(status.unsafe_ptr().unsafe_load(0))
    _ = status^
    _ = dx^  # read by the launch through its address: named after the synchronize
    _ = dc^
    _ = dm^
    _ = moved^
    _ = flag^
    return word
