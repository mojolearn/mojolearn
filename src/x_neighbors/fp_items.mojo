# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Fingerprint similarity (lane chem-graph-1, 2026-11-29): Tanimoto (the
Jaccard index of bit vectors) on BIT-PACKED rows and the MinMax (generalised
Tanimoto) index on non-negative count rows, as item functions written once
for the GPU driver (`x_neighbors/fp_dev.mojo`, one thread per item) and the
host driver (`x_neighbors/fp_host.mojo`, the same items across the cores).

References: scipy.spatial.distance.jaccard (two all-zero rows have
dissimilarity 0, so similarity 1), RDKit `DataStructs.TanimotoSimilarity`
(|a & b| / |a | b| over the set bits) and the MinMax index
sum_f min(x_f, y_f) / sum_f max(x_f, y_f) (RDKit's `FingerprintSimilarity`
with `DataStructs.TanimotoSimilarity` on count vectors computes the same
quotient).

THE NUMERIC CONTRACT (the same bits on every column):
  * Tanimoto: both counts are EXACT integers (a popcount per word, words
    ascending; the word width is chosen by the row's byte count and the
    buffer's alignment and never changes a count), then ONE correctly rounded
    float32 division (`identical_div`). The distance is (|a|b| - |a&b|) /
    |a|b|, the exact integer numerator, not 1 - similarity.
  * MinMax: the two sums run over the features ascending, each add rounded
    once and `ftz`'d (`_add`), then one division; the distance is
    (sum max - sum min) / sum max.
  * k-nearest selection: strict `<` insertion, so an equal distance keeps
    the lower index (x_neighbors DEVIATION 5207's rule). The index rows are
    split into chunks; every chunk keeps its own k best ascending and the
    merge offers the chunks in ascending order to the same strict insertion,
    which returns the k smallest (distance, index) pairs exactly as one pass
    over the index rows would. The chunk count is therefore a cost choice
    only and never moves a bit.
  * no float64, no atomics, no tree reduction whose shape depends on a launch.

Nothing here imports a GPU module, so the CPU-only host binding compiles it.
"""
from std.bit import pop_count
from std.memory import bitcast
from checks.numerics import ftz, identical_div, identical_mul_add
# The metric words, chunk rules and per-cell bodies live in x_neighbors/fp_cells.mojo (moved unchanged by lane
# audit-build: the kernel family compiles them and not the items below) and are re-exported here.
from x_neighbors.fp_cells import (
    FP, IP, BP, FP_TANIMOTO, FP_MINMAX, FP_TARGET_CELLS, FP_MIN_CHUNK_ROWS, FP_SCAN_BLOCK,
    fp_chunks, fp_chunk_rows, fp_word_bytes, fp_row_bytes,
    fp_bit_counts, fp_tanimoto_cell, fp_minmax_cell, fp_tanimoto_dense_cell, fp_value,
)


# ------------------------------------------------------------------ items


def fp_check_item(t: Int, x: BP, part: IP, count: Int):
    """MinMax admission, one item per FP_SCAN_BLOCK block t of the float32
    counts: part[t] = 1 when a value in it is negative or not finite."""
    var xf = x.unsafe_bitcast[Float32]()
    var lo = t * FP_SCAN_BLOCK
    var hi = min(lo + FP_SCAN_BLOCK, count)
    var bad = Int32(0)
    for e in range(lo, hi):
        var v = xf.unsafe_load(e)
        if not (v >= Float32(0)) or v == bitcast[DType.float32](UInt32(0x7F800000)):
            bad = 1
    part.unsafe_store(t, bad)


def fp_check_fold_item(t: Int, part: IP, info: IP, blocks: Int):
    """One item: info[0] = 1 when any block flagged a bad value."""
    var bad = Int32(0)
    for b in range(blocks):
        if part.unsafe_load(b) != 0:
            bad = 1
    info.unsafe_store(0, bad)


def fp_pair_item(t: Int, x: BP, y: BP, res: FP, m: Int, width: Int, word: Int, metric: Int, dist: Int):
    """Cell t = i * m + j of the n x m similarity or distance matrix."""
    var i = t // m
    var j = t - i * m
    res.unsafe_store(t, fp_value(x, i, y, j, width, word, metric, dist))


def fp_knn_chunk_item(
    t: Int, x: BP, y: BP, cd: FP, ci: IP, m: Int, width: Int, word: Int, metric: Int,
    k: Int, chunks: Int, rows: Int, exclude_self: Int,
):
    """Item t = r * chunks + c: the k smallest distances of query row r to
    the index rows of chunk c ([c * rows, (c + 1) * rows) within m), ascending
    by (distance, index) by strict insertion, into slots t * k ...; unfilled
    slots hold +inf and index -1. exclude_self skips index row r."""
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    var r = t // chunks
    var c = t - r * chunks
    var base = t * k
    for s in range(k):
        cd.unsafe_store(base + s, inf)
        ci.unsafe_store(base + s, Int32(-1))
    var worst = inf
    var lo = c * rows
    var hi = min(lo + rows, m)
    for j in range(lo, hi):
        if exclude_self != 0 and j == r:
            continue
        var v = fp_value(x, r, y, j, width, word, metric, 1)
        if not (v < worst):
            continue
        var s = k - 1
        while s > 0 and v < cd.unsafe_load(base + s - 1):
            cd.unsafe_store(base + s, cd.unsafe_load(base + s - 1))
            ci.unsafe_store(base + s, ci.unsafe_load(base + s - 1))
            s -= 1
        cd.unsafe_store(base + s, v)
        ci.unsafe_store(base + s, Int32(j))
        worst = cd.unsafe_load(base + k - 1)


def fp_knn_merge_item(t: Int, cd: FP, ci: IP, dist: FP, idx: IP, k: Int, chunks: Int):
    """Query row t: the chunks' lists offered in ascending chunk order (each
    ascending by (distance, index)) to strict insertion, which gives the k
    smallest (distance, index) pairs over every index row."""
    var inf = bitcast[DType.float32](UInt32(0x7F800000))
    var base = t * k
    for s in range(k):
        dist.unsafe_store(base + s, inf)
        idx.unsafe_store(base + s, Int32(-1))
    var worst = inf
    for c in range(chunks):
        var cb = (t * chunks + c) * k
        for e in range(k):
            var j = ci.unsafe_load(cb + e)
            if j < 0:
                break
            var v = cd.unsafe_load(cb + e)
            if not (v < worst):
                break
            var s = k - 1
            while s > 0 and v < dist.unsafe_load(base + s - 1):
                dist.unsafe_store(base + s, dist.unsafe_load(base + s - 1))
                idx.unsafe_store(base + s, idx.unsafe_load(base + s - 1))
                s -= 1
            dist.unsafe_store(base + s, v)
            idx.unsafe_store(base + s, j)
            worst = dist.unsafe_load(base + k - 1)


def fp_radius_count_item(
    t: Int, x: BP, y: BP, cnt: IP, m: Int, width: Int, word: Int, metric: Int,
    chunks: Int, rows: Int, exclude_self: Int, radius: Float32,
):
    """Item t = r * chunks + c: how many index rows of chunk c lie within
    `radius` (distance <= radius) of query row r."""
    var r = t // chunks
    var c = t - r * chunks
    var lo = c * rows
    var hi = min(lo + rows, m)
    var count = Int32(0)
    for j in range(lo, hi):
        if exclude_self != 0 and j == r:
            continue
        if fp_value(x, r, y, j, width, word, metric, 1) <= radius:
            count += 1
    cnt.unsafe_store(t, count)


def fp_scan_part_item(t: Int, cnt: IP, part: IP, cells: Int):
    """Block t of the cell counts: its sum (exact int32)."""
    var lo = t * FP_SCAN_BLOCK
    var hi = min(lo + FP_SCAN_BLOCK, cells)
    var s = Int32(0)
    for e in range(lo, hi):
        s += cnt.unsafe_load(e)
    part.unsafe_store(t, s)


def fp_scan_top_item(t: Int, part: IP, info: IP, blocks: Int):
    """One item: the exclusive scan of the block sums in place; the total to
    info[0]."""
    var run = Int32(0)
    for b in range(blocks):
        var c = part.unsafe_load(b)
        part.unsafe_store(b, run)
        run += c
    info.unsafe_store(0, run)


def fp_scan_fill_item(t: Int, cnt: IP, part: IP, off: IP, cells: Int):
    """Block t: every cell's exclusive offset (the block's scanned offset
    plus the counts before it in the block), written to off."""
    var lo = t * FP_SCAN_BLOCK
    var hi = min(lo + FP_SCAN_BLOCK, cells)
    var run = part.unsafe_load(t)
    for e in range(lo, hi):
        off.unsafe_store(e, run)
        run += cnt.unsafe_load(e)


def fp_indptr_item(t: Int, off: IP, info: IP, indptr: IP, n: Int, chunks: Int):
    """Row offset t of the CSR result: the offset of cell (t, 0), the total
    for t == n."""
    if t == n:
        indptr.unsafe_store(t, info.unsafe_load(0))
    else:
        indptr.unsafe_store(t, off.unsafe_load(t * chunks))


def fp_radius_emit_item(
    t: Int, x: BP, y: BP, off: IP, out_idx: IP, out_dist: FP, m: Int, width: Int, word: Int,
    metric: Int, chunks: Int, rows: Int, exclude_self: Int, radius: Float32,
):
    """Item t = r * chunks + c: the index rows of chunk c within `radius` of
    query row r, ascending, with their distances, from offset off[t] on."""
    var r = t // chunks
    var c = t - r * chunks
    var lo = c * rows
    var hi = min(lo + rows, m)
    var at = Int(off.unsafe_load(t))
    for j in range(lo, hi):
        if exclude_self != 0 and j == r:
            continue
        var v = fp_value(x, r, y, j, width, word, metric, 1)
        if v <= radius:
            out_idx.unsafe_store(at, Int32(j))
            out_dist.unsafe_store(at, v)
            at += 1
