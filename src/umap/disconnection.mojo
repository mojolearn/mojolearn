# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""umap-learn's DISCONNECTION DISTANCE, the words both columns share. A neighbor at that distance or farther is no edge of
the fuzzy graph: a row of the k-NN, sorted by distance, is cut at its first such neighbor (umap/sparse_graph_cells.mojo
`ug_row_kept`), its bandwidth is found on the edges left (loose, every one of weight 1, when they are too few to reach the
target), and a row without one is a vertex of its own, whose coordinates are NaN. A new row of a transform keeps the
bandwidth of all its neighbors, as umap-learn's does, and loses the edges alone; it is NaN when none is left, or when one
that is left ends at a training row that is NaN.

THE CARRIER. The cut travels in the metric's word of every UMAP operation: a plain code, or, with a cut, the code plus 8 in
the low byte, the cut's float32 bits above it and a mark at bit 40. A fit without one sends the word it sent.

A leaf: no device import, no state."""
from std.memory import bitcast
from umap.pair_metrics import UM_DICE, UM_JACCARD

#: no cut (infinity)
comptime UMAP_NO_CUT = bitcast[DType.float32](UInt32(0x7F800000))
comptime UMAP_NAN = bitcast[DType.float32](UInt32(0x7FC00000))
comptime _MARK = 1 << 40
#: where a training row that is NaN stands while a transform draws from the training rows: so far that no force of the
#: layout from there reaches a query (its square is finite, the force's coefficient 0)
comptime UMAP_FAR = Float32(1.0e15)


def umap_metric_word(metric: Int, cut: Float32) -> Int:
    """The metric's word of a fit cut at `cut`."""
    if not (cut < UMAP_NO_CUT):
        return metric
    return _MARK | (Int(bitcast[DType.uint32](cut)) << 8) | (metric + 8)


def umap_metric_code(word: Int) -> Int:
    return word if word < _MARK else (word & 255) - 8


def umap_metric_cut(word: Int) -> Float32:
    return UMAP_NO_CUT if word < _MARK else bitcast[DType.float32](UInt32((word >> 8) & 0xFFFFFFFF))


def umap_default_cut(metric: Int) -> Float32:
    """disconnection_distance=None: umap-learn's greatest distance of the metric where it has one (cosine and correlation:
    2, two rows that point opposite ways share nothing; jaccard and dice: 1, no true value in common), else none."""
    if metric == 2 or metric == 10:
        return Float32(2.0)
    return Float32(1.0) if metric == UM_JACCARD or metric == UM_DICE else UMAP_NO_CUT


def umap_mark_isolated(offsets: List[Int], address: Int) raises:
    """The rows of the finished graph without an edge: [their count, a flag a row] at `address` (UMAPParams.isolated_at).
    A graph without any edge has no layout and is refused."""
    var flags = MutPointer[Int32, MutUntrackedOrigin](unsafe_from_address=address)
    var count = 0
    for i in range(len(offsets) - 1):  # small-loop(two words a row, by a fit that cuts alone)
        var alone = offsets[i] == offsets[i + 1]
        flags[unsafe_offset=1 + i] = Int32(1) if alone else Int32(0)
        count += Int(alone)
    flags[unsafe_offset=0] = Int32(count)
    if count == len(offsets) - 1:
        raise Error("ValueError: UMAP disconnection_distance leaves no edge: every row's neighbors are at that distance or "
                    + "farther")


def umap_isolated_rows(mut embedding: List[Float32], flags: List[Int32], width: Int):
    """The flagged rows of `embedding` NaN; nothing for a fit without a cut (`flags` empty) or without such a row."""
    if len(flags) == 0 or flags[0] == Int32(0):
        return
    for i in range(len(flags) - 1):
        if flags[1 + i] != Int32(0):
            for c in range(width):
                embedding[i * width + c] = UMAP_NAN


def umap_fitted_rows(mut fitted: List[Float32], width: Int) -> List[Int32]:
    """A cut transform's training coordinates: the NaN rows moved to UMAP_FAR; a flag a row, 1 for those."""
    var rows = len(fitted) // width
    var flags = List[Int32](length=rows, fill=Int32(0))
    for i in range(rows):
        if fitted[i * width] != fitted[i * width]:
            flags[i] = Int32(1)
            for c in range(width):
                fitted[i * width + c] = UMAP_FAR
    return flags^


@always_inline
def umap_cut_weights(dp: MutPointer[Float32, MutAnyOrigin], wp: MutPointer[Float32, MutAnyOrigin], row: Int, k: Int,
                     cut: Float32):
    """A transform's row after its memberships: 0 for every neighbor at `cut` or farther. A row all of whose neighbors are
    keeps them (`umap_row_alone` answers it)."""
    var base = row * k
    if not (dp[unsafe_offset=base] < cut):
        return
    for j in range(1, k):
        if not (dp[unsafe_offset=base + j] < cut):
            wp[unsafe_offset=base + j] = Float32(0.0)


@always_inline
def umap_row_alone(dp: MutPointer[Float32, MutAnyOrigin], ip: MutPointer[UInt32, MutAnyOrigin],
                   flags: MutPointer[Int32, MutAnyOrigin], row: Int, k: Int, cut: Float32) -> Bool:
    """A transform's row that is NaN: no neighbor nearer than `cut`, or one that is a training row without coordinates."""
    var base = row * k
    var alone = not (dp[unsafe_offset=base] < cut)
    for j in range(k):
        if dp[unsafe_offset=base + j] < cut and flags[unsafe_offset=Int(ip[unsafe_offset=base + j])] != Int32(0):
            alone = True
    return alone
