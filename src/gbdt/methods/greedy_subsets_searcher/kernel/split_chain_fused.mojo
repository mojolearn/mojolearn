# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The non-symmetric split chain in four launches (FAST Apple default).

Depthwise only (lane apple-fast-depthwise). The chain
`greedy_search_helper_depthwise.mojo` runs per level on the row-index-only
schedule (DEVIATION 1902) is eight launches:

    update_partition_stats_from_split   (1, n_split) x 32
    split_and_make_sequence             flags + a sequence nobody reads
    partition count / scan / place      gather_map + sorted_flags
    copy_index + gather_index           row_index -> temp -> row_index
    update_partitions_after_split       border search over sorted_flags

The fused chain is four, with the same row permutation, the same partitions
and the same partition stats, bit for bit. Its kernels are in
`kernel/dw2_level.mojo` (four rows per thread):

    K1 `dw2_flags_count_kernel`     the side test of every row (written to
        `flags`) and each chunk's zero count, in one pass. The sequence plane
        and the separate count pass are gone.
    K2 `dw2_scan_update_kernel`     one block per split leaf: the chunk scan,
        the leaf's zero count, the partition update and the DEVIATION 1901
        stats update. The border the old update kernel searched for in
        `sorted_flags` IS the leaf's zero count (zeros sort first), so it is
        written directly. The parent's {offset, size} is snapshotted per SLOT
        first (`slot_off`, `slot_sz`), because K3 and K4 still need the
        parent's range after K2 has overwritten the left child's size.
    K3 `dw2_place_scatter_kernel`   the place pass, which SCATTERS the row
        index instead of writing a gather map: `tmp[off + dst] =
        row_index[off + i]` is `row_index[off + j] = tmp[off + gmap[off + j]]`
        with `gmap[off + dst] = i`, the same permutation.
    K4 `dw2_copy_back_kernel`       tmp -> row_index over the split ranges.

Integer counts only: no float is re-associated anywhere in the chain, and
the stats update is DEVIATION 1901's body verbatim. So the arm is a pure
schedule change against the FAST path it replaces. This file holds the
device's split selection, which goes behind the winner fold.
"""

from max.gpu import block_dim, block_idx, thread_idx
from std.memory import bitcast

# TOMBSTONE: MOJOLEARN_GBDT_DW2_PART_VEC4_OFF (old path of a decided A/B: the four fused kernels at one row per thread, `fused_flags_count_kernel`, `fused_scan_update_kernel`, `fused_place_scatter_kernel`, `fused_copy_back_kernel`; EXP:110 KEPT the four-row form, taxi 12,711 -> 11,361 ms) deleted 2026-12-30 by lane/w1140; code recoverable at 817c7d385c.
# Restore: git apply experiments/removed/MOJOLEARN_GBDT_DW2_PART_VEC4_OFF.patch; record in docs/TOMBSTONES.md.

# ---- DW_NO_LEVEL_SYNC (FAST, Apple; default) -----------------------------
#: `dw_select_splits_kernel`'s block (one thread per scored leaf).
# TOMBSTONE: MOJOLEARN_AFT_N05 (DELETE-EXPERIMENT, never-run Apple FAST programme card, rule g; non-owner fold to False) deleted 2026-11-15 by lane/expdel2-43-trees; code recoverable at f2d53d03bd.
# Restore: git apply experiments/removed/MOJOLEARN_AFT_N05.expdel2-43-trees.patch; record in docs/TOMBSTONES.md.
comptime DW_SELECT_BLOCK = 64
#: Words per `CFeature` record in the split payload (`CFEATURE_BYTES // 4`).
comptime DW_FEAT_WORDS = 6
#: The fold's record layout (`split_resolve.WINNER_RECORD_WORDS` and
#: `WINNER_STATUS_DEFINED`), restated so this file imports no kernel module.
comptime DW_WINNER_WORDS = 5
comptime DW_WINNER_DEFINED = UInt32(1)


def dw_select_splits_kernel(
    winner: MutPointer[UInt32, MutAnyOrigin],
    visit: MutPointer[UInt32, MutAnyOrigin],
    n_visit_in: Int32,
    leaves_count_in: Int32,
    feat_table: MutPointer[UInt32, MutAnyOrigin],
    left_leaves: MutPointer[UInt32, MutAnyOrigin],
    right_leaves: MutPointer[UInt32, MutAnyOrigin],
    split_features: MutPointer[UInt32, MutAnyOrigin],
    split_bins: MutPointer[UInt32, MutAnyOrigin],
    win_cells: MutPointer[UInt32, MutAnyOrigin],
    n_split_out: MutPointer[UInt32, MutAnyOrigin],
):
    """The Depthwise `SelectLeavesToSplit` and the split payload, on the
    device. One thread per scored leaf `v` (the visit list is ascending, so
    visit order is leaf-id order, the host selection's order): selected iff
    the fold's record is DEFINED with `Gain < 0` (their `Score < 0`, and the
    two are one number on this kernel). Its slot is the count of selected
    records before it, so slot `r` gets left = the leaf, right =
    `leaves_count + r`, the bin, the winning cell, and the feature's
    `CFeature` words (`feat_table`, offset already in elements). The last
    thread writes the split count. Integer moves only; the host rebuilds
    the same lists after the level's one readback and checks the count."""
    var n_visit = Int(n_visit_in)
    var v = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    if v >= n_visit:
        return
    var rank = 0
    for u in range(v):
        var ub = u * DW_WINNER_WORDS
        if winner.unsafe_load(ub + 3) == DW_WINNER_DEFINED:
            if bitcast[DType.float32](winner.unsafe_load(ub + 2)) < Float32(
                0.0
            ):
                rank += 1
    var base = v * DW_WINNER_WORDS
    var selected = False
    if winner.unsafe_load(base + 3) == DW_WINNER_DEFINED:
        selected = bitcast[DType.float32](
            winner.unsafe_load(base + 2)
        ) < Float32(0.0)
    if selected:
        left_leaves.unsafe_store(rank, visit.unsafe_load(v))
        right_leaves.unsafe_store(
            rank, UInt32(Int(leaves_count_in) + rank)
        )
        split_bins.unsafe_store(rank, winner.unsafe_load(base + 1))
        win_cells.unsafe_store(rank, winner.unsafe_load(base + 4))
        var feat = Int(winner.unsafe_load(base))
        for w in range(DW_FEAT_WORDS):
            split_features.unsafe_store(
                rank * DW_FEAT_WORDS + w,
                feat_table.unsafe_load(feat * DW_FEAT_WORDS + w),
            )
    if v == n_visit - 1:
        n_split_out.unsafe_store(0, UInt32(rank + (1 if selected else 0)))
