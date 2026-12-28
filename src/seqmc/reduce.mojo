# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The family's long reductions and its scan, one body each for the host column and the device (lane nf-particle-hmm,
2026-12-01).

ROW TREES (`level_body`). A slab of G groups x n rows x W columns, row r of group g at (g n + r) W. Its column sums
(or maxima) per group are the pairwise tree of seqmc/arith.mojo `tree_sum`, made level by level: at step s (1, 2, 4,
... while s < n) unit (g, p, c) folds row p 2s + s into row p 2s when that row exists. Every unit of a level writes
its own row and reads one no unit of the level writes, so a level is one launch (device) or one parallel split (host)
and the result, row 0 of each group, does not depend on the split. The bits are those of `tree_sum` over the same n
values.

THE BLOCKED SCAN (`scan_chunk_body`, `scan_offsets_body`, `scan_apply_body`). The inclusive prefix sums of n weights
per group, in chunks of SEQ_SCAN_CHUNK rows: each chunk scans its own rows ascending from 0 (one unit per (group,
chunk)), one unit per group turns the chunk totals into exclusive offsets ascending, then every row of a chunk past
the first adds its chunk's offset. The chunk is a constant, never a core or thread count, so the rounding is one
order on every column (survival/common.mojo's blocked scans, the same construction).

Typed Mojo only; no Python, no allocation, no launch.
"""
from seqmc.arith import F32P, ad, mx

#: rows per chunk of the blocked scan
comptime SEQ_SCAN_CHUNK = 256

comptime REDUCE_SUM = 0
comptime REDUCE_MAX = 1


@always_inline
def level_pairs(n: Int, step: Int) -> Int:
    """Units per group and column at level `step`: one per row index p 2 step below n."""
    return (n + 2 * step - 1) // (2 * step)


@always_inline
def level_body(unit: Int, s: F32P, groups: Int, n: Int, width: Int, step: Int, op: Int):
    """One unit of a tree level: unit = (g pairs + p) width + c."""
    var pairs = level_pairs(n, step)
    var c = unit % width
    var gp = unit // width
    var g = gp // pairs
    var p = gp % pairs
    if g >= groups:
        return
    var i = p * 2 * step
    if i + step >= n:
        return
    var a = (g * n + i) * width + c
    var b = (g * n + i + step) * width + c
    if op == REDUCE_MAX:
        s[unsafe_offset=a] = mx(s[unsafe_offset=a], s[unsafe_offset=b])
    else:
        s[unsafe_offset=a] = ad(s[unsafe_offset=a], s[unsafe_offset=b])


@always_inline
def chunk_count(n: Int) -> Int:
    return (n + SEQ_SCAN_CHUNK - 1) // SEQ_SCAN_CHUNK


@always_inline
def scan_chunk_body(unit: Int, w: F32P, cdf: F32P, tot: F32P, groups: Int, n: Int):
    """Unit (g, chunk): the chunk's inclusive running sum, ascending from 0, and its total."""
    var chunks = chunk_count(n)
    var g = unit // chunks
    var c = unit % chunks
    if g >= groups:
        return
    var run = Float32(0.0)
    var lo = c * SEQ_SCAN_CHUNK
    var hi = min(lo + SEQ_SCAN_CHUNK, n)
    for i in range(lo, hi):  # small-loop(one chunk's rows, ascending: the pinned scan order)
        run = ad(run, w[unsafe_offset=g * n + i])
        cdf[unsafe_offset=g * n + i] = run
    tot[unsafe_offset=g * chunks + c] = run


@always_inline
def scan_offsets_body(g: Int, tot: F32P, groups: Int, n: Int):
    """Unit g: the chunk totals become exclusive offsets, ascending."""
    if g >= groups:
        return
    var chunks = chunk_count(n)
    var acc = Float32(0.0)
    for c in range(chunks):  # small-loop(the group's chunk totals, n / SEQ_SCAN_CHUNK of them, ascending)
        var v = tot[unsafe_offset=g * chunks + c]
        tot[unsafe_offset=g * chunks + c] = acc
        acc = ad(acc, v)


@always_inline
def scan_apply_body(unit: Int, cdf: F32P, tot: F32P, groups: Int, n: Int):
    """Unit (g, row): a row past the first chunk adds its chunk's offset."""
    var g = unit // n
    var i = unit % n
    if g >= groups:
        return
    var c = i // SEQ_SCAN_CHUNK
    if c > 0:
        cdf[unsafe_offset=g * n + i] = ad(cdf[unsafe_offset=g * n + i], tot[unsafe_offset=g * chunk_count(n) + c])
