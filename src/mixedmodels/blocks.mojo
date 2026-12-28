# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The table of a fit's row blocks (lane w1005a, 2026-12-28): mixedmodels/blocks_words.mojo's `cut`, the batches of groups
whose partial sums fit a budget together, and the rule that says which fits need it. Integers of the group layout, once per
fit, on the host of either column.

THE RULE (`mm_rows_long`). A fit whose groups have one block each may give a thread a leaf of MMW_LEAF_GROUPS groups, rows and
all, which holds no table and no partial sums. It is the better form until a thread has more to do than a launch costs: a
thread runs its operations one after another, some 10 ns each where float64 is the hardware's and some 100 ns where it is
software (Apple), so MMW_THREAD_STEPS = 2^18 of them are milliseconds, the price of the launches that would divide them, and
far below what macOS ends. So the blocks are taken where a group has more than one or a leaf has more operations than
that. The rule reads sizes alone and is the same on every column.
"""
from mixedmodels.gee_words import MMW_LEAF_GROUPS
from mixedmodels.blocks_words import MMW_BLOCK_ROWS

#: the float64 operations a thread may have before its rows are divided (module note)
comptime MMW_THREAD_STEPS = 1 << 18
#: the float64 operations of one launch. macOS ends a launch that holds the GPU for seconds. On Apple an operation is a
#: software double of some hundred integer instructions, so 2^25 of them are a few 10^9 instructions; the smallest supported
#: GPU has eight cores of 128 lanes at more than 10^9 cycles a second, so even at a tenth of its rate the launch is well
#: under a tenth of a second there. Elsewhere it is milliseconds of work for some microseconds of launch. A step whose one
#: unit costs more is one unit a launch. The slices move no bit: a unit writes its own words.
comptime MMW_LAUNCH_STEPS = 1 << 25


def mm_rows_long(starts: List[Int], most: Int, cost: Int) -> Bool:
    """Whether the groups' rows are summed a block a thread (module note, THE RULE): `most` the largest group's rows, `cost`
    the float64 operations of one row."""
    if most > MMW_BLOCK_ROWS:
        return True
    var groups = len(starts) - 1
    for g in range(0, groups, MMW_LEAF_GROUPS):  # small-loop(the leaves: two integers each)
        if (starts[min(g + MMW_LEAF_GROUPS, groups)] - starts[g]) * cost > MMW_THREAD_STEPS:
            return True
    return False


struct BlockPlan(Copyable, Movable):
    """`cut`; the batches (the first group of each, and the end): runs of whole leaves whose partial sums, `width` words a
    block, fit `budget` words together, a leaf above it a batch of its own; the words of the largest batch; the blocks of the
    largest group; the rows of the longest block (what a unit over a block costs is stated with them)."""
    var groups: Int
    var cut: List[Int]
    var batches: List[Int]
    var words: Int
    var most: Int
    var rows: Int

    def __init__(out self):
        """No blocks."""
        self.groups = 0
        self.cut = List[Int]()
        self.batches = List[Int]()
        self.words = 0
        self.most = 0
        self.rows = 0

    def __init__(out self, starts: List[Int], width: Int, budget: Int):
        var groups = len(starts) - 1
        self.groups = groups
        self.cut = List[Int](length=groups + 1, fill=0)
        self.batches = List[Int]()
        self.batches.append(0)
        self.words = 0
        self.most = 1
        self.rows = 1
        for g in range(groups):  # serial by nature (an inclusive prefix; integers)
            var m = starts[g + 1] - starts[g]
            var own = max((m + MMW_BLOCK_ROWS - 1) // MMW_BLOCK_ROWS, 1)
            self.rows = max(self.rows, min(m, MMW_BLOCK_ROWS))
            self.most = max(self.most, own)
            self.cut[g + 1] = self.cut[g] + own
        var words = 0
        for g in range(0, groups, MMW_LEAF_GROUPS):  # serial by nature (a prefix that starts again where a batch is full)
            var own = (self.cut[min(g + MMW_LEAF_GROUPS, groups)] - self.cut[g]) * width
            if words > 0 and words + own > budget:
                self.batches.append(g)
                words = 0
            words += own
            self.words = max(self.words, words)
        self.batches.append(groups)

    def blocks(self) -> Int:
        """The blocks of the fit."""
        return self.cut[self.groups]
