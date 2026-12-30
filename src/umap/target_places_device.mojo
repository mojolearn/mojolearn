# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PLACES OF AN ORDERED TARGET THAT LIES ON THE DEVICE (lane w1144; umap/target_places.mojo says what a place is): the
two passes over y's rows as launches, for a fit that is handed y in a slot. The numbers are the host body's: a least and a
greatest value, a sum of whole numbers (64-bit integers), and one binary64 subtraction and division a row
(core/soft_f64.mojo, whose results are the hardware's). What comes home is four words; what goes up is, for counts, the
place of every count between the least and the greatest. Before, such a y came home for the places and the places went
up."""
from core.launch_words import launch_tid as _tid
from core.soft_f64 import sf64_div, sf64_from_f32, sf64_sub, sf64_to_f32
from checks.numerics import ftz
from max.gpu.host import DeviceBuffer, DeviceContext
from std.memory import bitcast
from umap.graph import _finite
from umap.output_metric_device import _dp
from umap.sparse_graph import _ug_blocks
from umap.sparse_graph_cells import UG_F32P, UG_TPB
from umap.target_places import UMAP_MOST_COUNT, UMAP_NOT_COUNTS, umap_places_counted, umap_places_scale

comptime _U64P = MutPointer[UInt64, MutAnyOrigin]
#: the words of one part of the rows (and of the whole): the least and the greatest value (float32 bits), the sum of its
#: counts, and 1 where a value is no number the target may hold
comptime _FOLD_WORDS = 4
#: the most parts: one thread folds them all, and each thread of the launch before it reads the rows of one
comptime _MOST_PARTS = 4096


def ug_places_fold_kernel[COUNTS: Bool](y: UG_F32P, parts: _U64P, n: Int32, rows: Int32, count: Int32):
    """One thread a part: the least, the greatest and the sum of its `rows` rows, in their order."""
    var t = _tid()
    if t >= Int(count):
        return
    var lo = t * Int(rows)
    var hi = min(lo + Int(rows), Int(n))
    var least = ftz(y.unsafe_load(lo))
    var greatest = least
    var total = UInt64(0)
    var bad = UInt64(0)
    for i in range(lo, hi):
        var v = ftz(y.unsafe_load(i))
        if v < least:
            least = v
        if v > greatest:
            greatest = v
        comptime if COUNTS:
            if v >= Float32(0.0) and v <= UMAP_MOST_COUNT and Float32(Int(v)) == v:
                total += UInt64(Int(v))
            else:
                bad = UInt64(1)
        else:
            if not _finite(v):
                bad = UInt64(1)
    parts.unsafe_store(_FOLD_WORDS * t, UInt64(bitcast[DType.uint32](least)))
    parts.unsafe_store(_FOLD_WORDS * t + 1, UInt64(bitcast[DType.uint32](greatest)))
    parts.unsafe_store(_FOLD_WORDS * t + 2, total)
    parts.unsafe_store(_FOLD_WORDS * t + 3, bad)


def ug_places_whole_kernel(parts: _U64P, whole: _U64P, count: Int32):
    """One thread: the parts' words folded into the whole's, at most `_MOST_PARTS` of them."""
    if _tid() != 0:
        return
    var least = bitcast[DType.float32](UInt32(parts.unsafe_load(0)))
    var greatest = bitcast[DType.float32](UInt32(parts.unsafe_load(1)))
    var total = parts.unsafe_load(2)
    var bad = parts.unsafe_load(3)
    for p in range(1, Int(count)):
        var low = bitcast[DType.float32](UInt32(parts.unsafe_load(_FOLD_WORDS * p)))
        var high = bitcast[DType.float32](UInt32(parts.unsafe_load(_FOLD_WORDS * p + 1)))
        if low < least:
            least = low
        if high > greatest:
            greatest = high
        total += parts.unsafe_load(_FOLD_WORDS * p + 2)
        bad |= parts.unsafe_load(_FOLD_WORDS * p + 3)
    whole.unsafe_store(0, UInt64(bitcast[DType.uint32](least)))
    whole.unsafe_store(1, UInt64(bitcast[DType.uint32](greatest)))
    whole.unsafe_store(2, total)
    whole.unsafe_store(3, bad)


def ug_places_kernel[COUNTS: Bool](
    y: UG_F32P, table: UG_F32P, places: UG_F32P, n: Int32, first: Int32, least: UInt64, half: UInt64
):
    """One thread a row: its place, (y - least) / half in binary64, rounded once; a count's is read from the table of the
    counts from `first` on."""
    var i = _tid()
    if i >= Int(n):
        return
    var v = ftz(y.unsafe_load(i))
    comptime if COUNTS:
        places.unsafe_store(i, table.unsafe_load(Int(v) - Int(first)))
    else:
        places.unsafe_store(i, sf64_to_f32(sf64_div(sf64_sub(sf64_from_f32(v), least), half)))


def umap_target_places_device(ctx: DeviceContext, d_y: DeviceBuffer[DType.float32], n: Int, dims: Int,
                              metric: Int) raises -> DeviceBuffer[DType.float32]:
    """`umap_target_places` of the n rows of `d_y`: the same refusals and the same places. Two launches, four words home,
    one launch; the caller holds `d_y` and the answer past its own wait."""
    var counts = umap_places_counted(dims, metric)
    var rows = max(UG_TPB, (n + _MOST_PARTS - 1) // _MOST_PARTS)
    var parts = (n + rows - 1) // rows
    var d_parts = ctx.enqueue_create_buffer[DType.uint64](_FOLD_WORDS * parts)
    var d_whole = ctx.enqueue_create_buffer[DType.uint64](_FOLD_WORDS)
    if counts:
        ctx.enqueue_function[ug_places_fold_kernel[True]](
            _dp(d_y), _dp(d_parts), Int32(n), Int32(rows), Int32(parts), grid_dim=_ug_blocks(parts), block_dim=UG_TPB)
    else:
        ctx.enqueue_function[ug_places_fold_kernel[False]](
            _dp(d_y), _dp(d_parts), Int32(n), Int32(rows), Int32(parts), grid_dim=_ug_blocks(parts), block_dim=UG_TPB)
    ctx.enqueue_function[ug_places_whole_kernel](_dp(d_parts), _dp(d_whole), Int32(parts), grid_dim=1, block_dim=1)
    var said = List[UInt64](length=_FOLD_WORDS, fill=UInt64(0))
    ctx.enqueue_copy(dst_ptr=said.unsafe_ptr(), src_buf=d_whole)
    ctx.synchronize()
    _ = d_parts^
    _ = d_whole^
    if said[3] != 0:
        raise Error(String(UMAP_NOT_COUNTS) if counts else String("UMAP continuous y must be finite with one row per sample"))
    var least = Float64(bitcast[DType.float32](UInt32(said[0])))
    var greatest = Float64(bitcast[DType.float32](UInt32(said[1])))
    var steps = List[Float64]()
    var half = umap_places_scale(least, greatest, Float64(said[2]), n, counts, steps)
    var d_places = ctx.enqueue_create_buffer[DType.float32](n)
    if len(steps) > 0:
        var table = List[Float32](capacity=len(steps))
        for k in range(len(steps)):  # small-loop(the counts from the least to the greatest, one division each)
            table.append(Float32(steps[k] / half))
        var d_table = ctx.enqueue_create_buffer[DType.float32](len(table))
        ctx.enqueue_copy(dst_buf=d_table, src_ptr=table.unsafe_ptr())
        ctx.enqueue_function[ug_places_kernel[True]](
            _dp(d_y), _dp(d_table), _dp(d_places), Int32(n), Int32(Int(least)), UInt64(0), UInt64(0),
            grid_dim=_ug_blocks(n), block_dim=UG_TPB)
        ctx.synchronize()
        _ = len(table)  # read by the upload above
        _ = d_table^
    else:
        ctx.enqueue_function[ug_places_kernel[False]](
            _dp(d_y), _dp(d_y), _dp(d_places), Int32(n), Int32(0), bitcast[DType.uint64](least),
            bitcast[DType.uint64](half), grid_dim=_ug_blocks(n), block_dim=UG_TPB)
    return d_places^
