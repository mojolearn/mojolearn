# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""A GROUP'S ROWS SUMMED A BLOCK A THREAD (lane w1005a, 2026-12-28): what GEE, MixedLM and MixedGLM share where a group is
too long for one thread. The bodies of a thread, over the host's cores and as kernels.

THE FOLD. A group's rows are cut into blocks of MMW_BLOCK_ROWS from its first row on. A block's sum starts at 0 and takes
its rows in order; the group's sum is its first block's and then the others', in order (`mmw_chain_w`). The length of a
block is a constant, so the sum is one word on every column, whatever thread, task or launch made it, and a group of one
block has the word of the plain chain. Its error grows with a block's rows plus the blocks, not with the group's rows.

THE TABLE `cut` (integers, once per fit: mixedmodels/blocks.mojo): the blocks before group g, groups + 1 words; every group
has one block at least. A thread finds its block's group by halving.
"""
from core.d64_words import D64, dadd
from mixedmodels.gee_words import WP, SP

#: the rows of a block (PINNED: it is the order of the sums). A block is a few thousand float64 operations of one element,
#: which is more than a thread's own start, and a group of 100,000 rows still is 400 threads an element.
comptime MMW_BLOCK_ROWS = 256


@always_inline
def mmw_find(table: SP, at: Int, count: Int, value: Int) -> Int:
    """The last q < count whose word table[at + q] is at most `value`; the words ascend and the first one is."""
    var low = 0
    var high = count
    for _ in range(64):  # small-loop(halvings: at most the bits of count)
        if high - low <= 1:
            break
        var middle = (low + high) // 2
        if Int(table[unsafe_offset=at + middle]) <= value:
            low = middle
        else:
            high = middle
    return low


struct RowBlock(ImplicitlyCopyable, Movable):
    """Block `block` of a fit: its group g, that group's rows r0 .. r1 - 1 and its own j0 .. j1 - 1 (sorted positions)."""
    var g: Int
    var r0: Int
    var r1: Int
    var j0: Int
    var j1: Int

    @always_inline
    def __init__(out self, block: Int, base: Int, count: Int, starts: SP, cut: SP):
        """`block` is one of the groups base .. base + count - 1."""
        self.g = base + mmw_find(cut, base, count, block)
        self.r0 = Int(starts[unsafe_offset=self.g])
        self.r1 = Int(starts[unsafe_offset=self.g + 1])
        self.j0 = self.r0 + (block - Int(cut[unsafe_offset=self.g])) * MMW_BLOCK_ROWS
        self.j1 = min(self.j0 + MMW_BLOCK_ROWS, self.r1)


@always_inline
def mmw_chain_w(first: D64, parts: WP, at: Int, step: Int, count: Int) -> D64:
    """`first` and then the `count` words from parts[at], `step` apart, in order: the blocks of a group after its first."""
    var v = first
    for b in range(count):  # the group's blocks after the first
        v = dadd(v, parts[unsafe_offset=at + b * step])
    return v


@always_inline
def mmw_block_fold_w(unit: Int, base: Int, width: Int, cut: SP, parts: WP):
    """Element unit % width of the sums of group base + unit // width, into its first block's place; the partials of the
    groups from `base` on are at parts[0], `width` words a block."""
    var g = base + unit // width
    var first = Int(cut[unsafe_offset=g])
    var more = Int(cut[unsafe_offset=g + 1]) - first - 1
    if more < 1:
        return
    var at = (first - Int(cut[unsafe_offset=base])) * width + unit % width
    parts[unsafe_offset=at] = mmw_chain_w(parts[unsafe_offset=at], parts, at + width, width, more)
