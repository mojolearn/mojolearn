# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE EDIT DISTANCE OF TWO TEXTS AND THE EDGE IT WEIGHS (UMAP `target_metric='string'`; umap/text_target.mojo has the
form of the texts), the one body of the device's launches (umap/text_target_device.mojo) and the host column
(umap/host/text_target_host.mojo).

The distance is Levenshtein's (V. I. Levenshtein, 1966): the fewest insertions, deletions and substitutions of one
character that turn a text into the other, by the table of R. A. Wagner and M. J. Fischer (Journal of the ACM 21, 1974)
kept as one row of whole numbers. Whole-number arithmetic: the same on every column.

With L the longest text of the fit, umap-learn 0.6.1 (distances.py `get_discrete_params`, `levenshtein`; read for
behaviour only) divides the distance by L / 3 and cuts it there, so two texts are between 0 and 1 apart:
d = min(edits / (L / 3), 1). `ug_text_far` is the cut, in whole numbers."""
from checks.numerics import ftz
from core.soft_f64 import SF64_ONE, sf64_div, sf64_from_int
from umap.sparse_graph_cells import ug_held_weight


struct TextWords[D: DType](ImplicitlyCopyable, Movable):
    """A BLOCK OF THE TEXTS' WORDS, AND THE ONE PLACE THEY ARE READ AND WRITTEN: the cells below, their kernels and the
    host loops name a word by its place, `row[at]`; a kernel's argument, or a host list's address, becomes a block where
    it is handed over, and its owner stays the caller's. One pointer, no check, every method inlined: a read is a load
    and a write a store."""

    var at: MutPointer[Scalar[Self.D], MutUntrackedOrigin]

    @always_inline
    @implicit
    def __init__(out self, at: MutPointer[Scalar[Self.D], MutAnyOrigin]):
        self.at = at.unsafe_origin_cast[MutUntrackedOrigin]()

    @always_inline
    def __getitem__(self, k: Int) -> Scalar[Self.D]:
        return self.at[unsafe_offset=k]

    @always_inline
    def __setitem__(self, k: Int, v: Scalar[Self.D]):
        self.at[unsafe_offset=k] = v


#: the texts' whole numbers, the graph's columns and rows, its values
comptime TextInts = TextWords[DType.int32]
comptime TextIds = TextWords[DType.uint32]
comptime TextReals = TextWords[DType.float32]


@always_inline
def ug_text_far(edits: Int, longest: Int) -> Bool:
    """Whether `edits` reach the cut, a third of the longest text's length."""
    return 3 * edits >= longest


@always_inline
def ug_text_of(codes: TextInts, rows: TextIds, e: Int) -> Int:
    """The text of the row the edge `e` names in `rows` (the graph's rows or its columns, one an edge)."""
    return Int(codes[Int(rows[e])])


@always_inline
def ug_text_pair(a: Int, b: Int, classes: Int) -> Int:
    """The place of the pair of texts a, b (either order) in a table of classes x classes."""
    return min(a, b) * classes + max(a, b)


@always_inline
def ug_text_edits(points: TextInts, starts: TextInts, row: TextInts, at: Int, stride: Int, one: Int, other: Int,
                  longest: Int, lo: Int, hi: Int) -> Int32:
    """THE EDIT DISTANCE of the texts `one` and `other`, two different ones: the table's rows lo .. hi - 1, one a
    character of the longer text, over the row `row[at + j stride]`, j = 0 .. the shorter text's length, which holds the
    rows before `lo`. The distance once `hi` is at least the longer length; any call after that answers it again. Two
    lengths whose difference alone reaches the cut: `longest`, which is past it, and no table; nor for a text longer than
    `longest`, which no row holds, so no edge reads its distance."""
    var a = one
    var b = other
    var la = Int(starts[a + 1]) - Int(starts[a])
    var lb = Int(starts[b + 1]) - Int(starts[b])
    if la < lb:
        a = other
        b = one
        var held = la
        la = lb
        lb = held
    if la > longest or ug_text_far(la - lb, longest):  # (longer than any row's text: one that no row holds)
        return Int32(longest)
    var pa = Int(starts[a])
    var pb = Int(starts[b])
    if lo == 0:
        for j in range(lb + 1):
            row[at + j * stride] = Int32(j)
    for i in range(lo, min(hi, la)):
        var c = points[pa + i]
        var corner = row[at]  # the row above, one place to the left
        var left = Int32(i + 1)
        row[at] = left
        for j in range(lb):
            var place = at + (j + 1) * stride
            var above = row[place]
            var swapped = corner
            if points[pb + j] != c:
                swapped += Int32(1)
            left = min(min(above, left) + Int32(1), swapped)
            row[place] = left
            corner = above
    return row[at + lb * stride]


@always_inline
def ug_text_weight(w: Float32, same: Bool, edits: Int32, longest: Int, third: UInt64, scale: UInt64) -> Float32:
    """An edge scaled by exp(-scale d) of its ends' texts (`ug_held_weight`): itself for one text at both ends (`same`,
    whose `edits` nobody counted), else d = edits / `third`, or 1 from the cut on. `third`: binary64 L / 3
    (umap/text_target.mojo `umap_text_third`)."""
    if same:
        return ftz(w)
    var apart = SF64_ONE
    if not ug_text_far(Int(edits), longest):
        apart = sf64_div(sf64_from_int(Int(edits)), third)
    return ug_held_weight(w, apart, scale)
