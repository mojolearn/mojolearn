# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The exclusive scan of per-molecule Int64 word counts (lane nf-chem, 2026-12-01): a molecule's workspace offset is
the sum of the counts before it. Three items, the same on both columns: block sums (CHEM_SCAN_BLOCK molecules a
block, ascending), the scan of the block sums (one item, ascending) and each block's fill. Exact integers, so the
block size is a cost choice and never moves a word. Int64 because a large batch's workspace can pass 2^31 words
(x_neighbors' fp_scan items are Int32)."""

comptime LP = MutPointer[Int64, MutAnyOrigin]

comptime CHEM_SCAN_BLOCK = 1024


@always_inline
def scan_blocks(count: Int) -> Int:
    return (count + CHEM_SCAN_BLOCK - 1) // CHEM_SCAN_BLOCK if count > 0 else 0


@always_inline
def scan_part_item(t: Int, cnt: LP, part: LP, count: Int):
    """Block t: the sum of its counts."""
    var lo = t * CHEM_SCAN_BLOCK
    var hi = min(lo + CHEM_SCAN_BLOCK, count)
    var s = Int64(0)
    for e in range(lo, hi):
        s += cnt[unsafe_offset=e]
    part[unsafe_offset=t] = s


@always_inline
def scan_top_item(t: Int, part: LP, total: LP, blocks: Int):
    """One item: the exclusive scan of the block sums in place; the total to total[0]."""
    var run = Int64(0)
    for b in range(blocks):
        var c = part[unsafe_offset=b]
        part[unsafe_offset=b] = run
        run += c
    total[unsafe_offset=0] = run


@always_inline
def scan_fill_item(t: Int, cnt: LP, part: LP, off: LP, count: Int):
    """Block t: each count's exclusive offset."""
    var lo = t * CHEM_SCAN_BLOCK
    var hi = min(lo + CHEM_SCAN_BLOCK, count)
    var run = part[unsafe_offset=t]
    for e in range(lo, hi):
        off[unsafe_offset=e] = run
        run += cnt[unsafe_offset=e]
