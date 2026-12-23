# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE POOLED COLUMNS OF A MATRIX (lane w735, 2026-12-23: FeatureAgglomeration.transform), in the `items.mojo`
contract: one item is one output cell, the device runs it as one thread (`pool_dev.mojo`) and the host column as one
step of a loop over its cores (`pool_host.mojo`), the same statements in the same order, so every column stores the same
bits.

The columns of `src` (n rows x d columns, row major) are grouped: group c's columns are order[starts[c] : starts[c + 1]],
ascending, and output cell (row i, group c) is one number of row i's values there:

  POOL_MEAN    their mean: the float-float sum in the ascending column order, divided by the count as float-float and
               rounded once (cluster/plus_plus_cells.mojo `ff_mean_cell`, the mean of the clustering's own column means);
  POOL_MEDIAN  their median: the middle value, or the mean of the two middle values (x_neighbors/sort_items.mojo
               `median_middle`, NearestCentroid's);
  POOL_MAX, POOL_MIN  the largest, the smallest.

The three order statistics compare the values' bits as integers (`sort_items._nc_key`'s order: both zeros one key), never
as floats: a float compare on an Apple GPU reads a subnormal as zero. The middle value is found by its bits, the highest
first (32 passes over the group's columns), so a cell needs no storage of its own. Which statistic is a compile-time
parameter, chosen once per launch.

Nothing here imports a GPU module, so the CPU-only library compiles it.
"""
from std.memory import bitcast
from checks.numerics import ftz
from cluster.plus_plus_cells import ff_mean_cell
from x_decomp.ff import FF, ff_add
from x_neighbors.items import FP, IP
from x_neighbors.sort_items import _nc_key, median_middle

comptime POOL_MEAN = 0
comptime POOL_MEDIAN = 1
comptime POOL_MAX = 2
comptime POOL_MIN = 3
comptime POOL_FUNCS = 4


@always_inline
def _pool_key(v: Float32) -> UInt32:
    """The value's order as an unsigned integer (`_nc_key` with its sign bit turned)."""
    return bitcast[DType.uint32](_nc_key(v)) ^ UInt32(0x80000000)


@always_inline
def _pool_value(key: UInt32) -> Float32:
    """The value of a `_pool_key` (zero for either zero)."""
    var b = bitcast[DType.int32](key ^ UInt32(0x80000000))
    return bitcast[DType.float32](b ^ Int32(0x7FFFFFFF) if b < 0 else b)


@always_inline
def _pool_rank_key(src: FP, order: IP, row: Int, lo: Int, hi: Int, rank: Int) -> UInt32:
    """The key of rank `rank` (from 0) among row `row`'s values at the columns order[lo : hi]."""
    var prefix = UInt32(0)
    var left = rank
    for step in range(32):
        var shift = UInt32(31 - step)
        var want = prefix << UInt32(1)
        var zeros = 0
        for q in range(lo, hi):
            if (_pool_key(src.unsafe_load(row + Int(order.unsafe_load(q)))) >> shift) == want:
                zeros += 1
        if left < zeros:
            prefix = want
        else:
            left -= zeros
            prefix = want | UInt32(1)
    return prefix


@always_inline
def pool_cols_item[FUNC: Int](t: Int, src: FP, order: IP, starts: IP, res: FP, d: Int, k: Int):
    """res[i, c], t = i * k + c: the pooled value of row i over group c's columns (module note)."""
    var i = t // k
    var c = t - i * k
    var row = i * d
    var lo = Int(starts.unsafe_load(c))
    var hi = Int(starts.unsafe_load(c + 1))
    comptime if FUNC == POOL_MEAN:
        var acc = FF(Float32(0), Float32(0))
        for q in range(lo, hi):
            acc = ff_add(acc, FF(ftz(src.unsafe_load(row + Int(order.unsafe_load(q)))), Float32(0)))
        res.unsafe_store(t, ff_mean_cell(acc.hi, acc.lo, hi - lo))
    elif FUNC == POOL_MEDIAN:
        var m = hi - lo
        var low = _pool_rank_key(src, order, row, lo, hi, (m - 1) // 2)
        if m % 2 == 1:
            res.unsafe_store(t, _pool_value(low))
            return
        # the upper middle: the lower one again when more than half the values are at most it, else the next above it
        var at_most = 0
        var above = UInt32(0xFFFFFFFF)
        for q in range(lo, hi):
            var key = _pool_key(src.unsafe_load(row + Int(order.unsafe_load(q))))
            if key <= low:
                at_most += 1
            elif key < above:
                above = key
        res.unsafe_store(t, median_middle(_pool_value(low), _pool_value(low if at_most > m // 2 else above)))
    else:
        var best = _pool_key(src.unsafe_load(row + Int(order.unsafe_load(lo))))
        for q in range(lo + 1, hi):
            var key = _pool_key(src.unsafe_load(row + Int(order.unsafe_load(q))))
            comptime if FUNC == POOL_MAX:
                if key > best:
                    best = key
            else:
                if key < best:
                    best = key
        res.unsafe_store(t, _pool_value(best))


def pool_cols_check(n: Int, d: Int, k: Int, func: Int) raises:
    """The operation's words (both columns), before any buffer is read."""
    if n < 0 or d < 1 or k < 1 or k > d or func < 0 or func >= POOL_FUNCS:
        raise Error("x_neighbors pool_cols: invalid sizes or statistic")
