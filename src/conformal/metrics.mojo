# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The conformal metrics MAPIE users read (lane nf-conformal, 2026-12-01): coverage and mean width of intervals and
of prediction sets, one value per confidence level.

Coverage and set size are integer counts per fixed chunk of CW_SUM_CHUNK rows (exact), the chunk counts added, then
divided once by n (IEEE). The mean width of intervals is the fixed-order sum (chunks of CW_SUM_CHUNK rows folded
ascending, then the chunk totals ascending) of the widths hi - lo, divided once by n. One unit of work is one
(level, chunk): the host runs the units across the cores, the device one thread each, then one finish per level.
The bodies are conformal/words.mojo (`cw_reg_covered_count`, `cw_class_covered_count`, `cw_class_size_count`,
`cw_width_chunk`, `cw_fold_totals`, `cw_share`, `cw_mean`), the device kernels' too.
"""
from core.host_parallel import host_parallelize
from core.d64_words import dv
from conformal.common import F64P, U8P, up
from conformal.words import (
    UP, BP, CW_SUM_CHUNK, cw_reg_covered_count, cw_class_covered_count, cw_class_size_count, cw_width_chunk,
    cw_fold_totals, cw_share, cw_mean,
)

comptime METRIC_REG_COVERAGE = 0
comptime METRIC_CLASS_COVERAGE = 1
comptime METRIC_CLASS_WIDTH = 2


@always_inline
def metric_chunks(n: Int) -> Int:
    return max((n + CW_SUM_CHUNK - 1) // CW_SUM_CHUNK, 1)


@always_inline
def metric_count_unit(what: Int, y: UP, intervals: UP, sets: BP, k_classes: Int, n: Int, n_levels: Int,
                      unit: Int, chunks: Int) -> Int:
    """The count of one (level, chunk) unit: unit = level * chunks + chunk."""
    var l = unit // chunks
    var c = unit % chunks
    var i0 = c * CW_SUM_CHUNK
    var i1 = min(i0 + CW_SUM_CHUNK, n)
    if what == METRIC_REG_COVERAGE:
        return cw_reg_covered_count(y, intervals, n_levels, l, i0, i1)
    if what == METRIC_CLASS_COVERAGE:
        return cw_class_covered_count(y, sets, k_classes, n_levels, l, i0, i1)
    return cw_class_size_count(sets, k_classes, n_levels, l, i0, i1)


def _count_metric(what: Int, y: F64P, intervals: F64P, sets: U8P, k_classes: Int, n: Int, n_levels: Int,
                  dst: F64P):
    """dst[l] = (the level's count) / n, one unit per (level, chunk) across the cores."""
    var chunks = metric_chunks(n)
    var counts = List[Int](length=n_levels * chunks, fill=0)
    var cp = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=Int(counts.unsafe_ptr()))
    var yp = up(y)
    var ip = up(intervals)
    var sp = BP(unsafe_from_address=Int(sets))

    def body(unit: Int) {imm what, imm yp, imm ip, imm sp, imm k_classes, imm n, imm n_levels, imm chunks, imm cp}:
        cp[unsafe_offset=unit] = metric_count_unit(what, yp, ip, sp, k_classes, n, n_levels, unit, chunks)

    host_parallelize(body, n_levels * chunks, 8 * n_levels * n * max(k_classes, 1))
    for l in range(n_levels):  # small-loop(confidence levels: the chunk counts of each, exact integers)
        var total = 0
        for c in range(chunks):  # small-loop(chunks)
            total += counts[l * chunks + c]
        dst[unsafe_offset=l] = dv(cw_share(total, n))


def regression_coverage_into(y: F64P, n: Int, intervals: F64P, n_levels: Int, dst: F64P):
    """The share of rows whose y lies in its interval, per level. intervals[(i, side, l)], shape (n, 2, L)."""
    var dummy = List[UInt8](length=1, fill=0)
    _count_metric(METRIC_REG_COVERAGE, y, intervals, U8P(unsafe_from_address=Int(dummy.unsafe_ptr())), 1, n,
                  n_levels, dst)
    _ = len(dummy)


def class_coverage_into(y: F64P, n: Int, sets: U8P, k_classes: Int, n_levels: Int, dst: F64P):
    """The share of rows whose true class is in its set, per level. sets[(i, k, l)], shape (n, K, L)."""
    _count_metric(METRIC_CLASS_COVERAGE, y, y, sets, k_classes, n, n_levels, dst)


def class_width_into(sets: U8P, n: Int, k_classes: Int, n_levels: Int, dst: F64P):
    """The mean set size, per level."""
    var dummy = List[Float64](length=1, fill=0.0)
    var dp = F64P(unsafe_from_address=Int(dummy.unsafe_ptr()))
    _count_metric(METRIC_CLASS_WIDTH, dp, dp, sets, k_classes, n, n_levels, dst)
    _ = len(dummy)


def regression_width_into(intervals: F64P, n: Int, n_levels: Int, dst: F64P):
    """The mean of hi - lo over the rows, per level: the chunk sums across the cores (one unit per (level, chunk)),
    then each level's chunk totals ascending, divided once by n."""
    var chunks = metric_chunks(n)
    var totals = List[Float64](length=n_levels * chunks, fill=0.0)
    var tp = up(F64P(unsafe_from_address=Int(totals.unsafe_ptr())))
    var ip = up(intervals)

    def body(unit: Int) {imm ip, imm n, imm n_levels, imm chunks, imm tp}:
        var l = unit // chunks
        var c = unit % chunks
        tp[unsafe_offset=unit] = cw_width_chunk(ip, n_levels, l, c * CW_SUM_CHUNK, min((c + 1) * CW_SUM_CHUNK, n))

    host_parallelize(body, n_levels * chunks, 8 * n_levels * n)
    for l in range(n_levels):  # small-loop(confidence levels)
        dst[unsafe_offset=l] = dv(cw_mean(cw_fold_totals(tp.unsafe_offset(l * chunks), chunks), n))
    _ = len(totals)


def regression_coverage(y: F64P, n: Int, intervals: F64P, n_levels: Int) -> List[Float64]:
    var out = List[Float64](length=n_levels, fill=0.0)
    regression_coverage_into(y, n, intervals, n_levels, F64P(unsafe_from_address=Int(out.unsafe_ptr())))
    return out^


def regression_width(intervals: F64P, n: Int, n_levels: Int) -> List[Float64]:
    var out = List[Float64](length=n_levels, fill=0.0)
    regression_width_into(intervals, n, n_levels, F64P(unsafe_from_address=Int(out.unsafe_ptr())))
    return out^


def class_coverage(y: F64P, n: Int, sets: U8P, k_classes: Int, n_levels: Int) -> List[Float64]:
    var out = List[Float64](length=n_levels, fill=0.0)
    class_coverage_into(y, n, sets, k_classes, n_levels, F64P(unsafe_from_address=Int(out.unsafe_ptr())))
    return out^


def class_width(sets: U8P, n: Int, k_classes: Int, n_levels: Int) -> List[Float64]:
    var out = List[Float64](length=n_levels, fill=0.0)
    class_width_into(sets, n, k_classes, n_levels, F64P(unsafe_from_address=Int(out.unsafe_ptr())))
    return out^
