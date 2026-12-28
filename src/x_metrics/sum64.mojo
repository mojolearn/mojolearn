# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GROUPED SUMS THAT COUNT (op `group_sum64`): each group's sum of value x weight in binary64, as scikit-learn's own sums
are, so a count or a total of whole weights is exact to 2^53. The Float32 `group_sum` (x_metrics/group.mojo), exact to 2^24
only, stays the fold of the regression and clustering metrics, whose columns are measured values.

THE FOLD, one for every caller: PairSum's tree (x_metrics/common.mojo, DEVIATION 6100) over binary64 words. The rows of a group,
in ascending order, fill leaves of LEAF rows, each added in order from 0.0; full leaves merge pairwise, the older on the left;
the partial leaf then takes each level's leftover, smallest level first. A function of the group's size alone, so the host and
every device add in one order. A product of two Float32 words is exact in binary64.

The operations are core/d64_words.mojo's: the double unit on the host, NVIDIA and AMD, correctly rounded integer arithmetic on
an Apple GPU, one word everywhere. The unit `sum64_unit` runs a caller's stage unplanned; the planner (x_metrics/plan.mojo)
replaces it by a unit a leaf, one stage a level and a unit a group, the same tree."""
from core.d64_words import D64, D64_ZERO, dabs, dadd, dfrom_f32, dfrom_int, dmul
from x_metrics.common import FP, IP, LEAF, STACK, X_METRICS_HOST_SABOTAGE, ld, ldi, p
from x_metrics.par import _slot_group
from x_metrics.tail import ld64, st64

#: 2^-23, binary64: how far the host's negative control moves a leaf.
comptime _ULP32 = UInt64(0x3E80000000000000)


@always_inline
def _leaf_add64(leaf: D64, v: D64) -> D64:
    """One add inside a leaf; the host's negative control (x_metrics/common.mojo) moves it, as it moves `leaf_add`."""
    comptime if X_METRICS_HOST_SABOTAGE:
        return dadd(dadd(leaf, v), dmul(_ULP32, dabs(leaf)))
    else:
        return dadd(leaf, v)


@always_inline
def _addend(f: FP, r: Int, V: Int, W: Int) -> D64:
    """Row r's value x weight (`V`, `W` -1: one; not both)."""
    if V < 0:
        return dfrom_f32(ld(f, W + r))
    var v = dfrom_f32(ld(f, V + r))
    if W < 0:
        return v
    return dmul(v, dfrom_f32(ld(f, W + r)))


struct PairSum64(Movable):
    """PairSum (x_metrics/common.mojo) over binary64 words: the same tree, another word."""
    var stack: Array[UInt64, STACK]
    var depth: Int
    var count: Int
    var leaf: UInt64
    var nleaf: Int

    def __init__(out self):
        self.stack = Array[UInt64, STACK](fill=UInt64(0))
        self.depth = 0
        self.count = 0
        self.leaf = D64_ZERO
        self.nleaf = 0

    @always_inline
    def add(mut self, v: D64):
        self.leaf = _leaf_add64(self.leaf, v)
        self.nleaf += 1
        if self.nleaf == LEAF:
            var x = self.leaf
            var c = self.count
            while (c & 1) == 1:
                self.depth -= 1
                x = dadd(self.stack[self.depth], x)
                c >>= 1
            self.stack[self.depth] = x
            self.depth += 1
            self.count += 1
            self.leaf = D64_ZERO
            self.nleaf = 0

    def result(self) -> D64:
        var acc = self.leaf
        var i = self.depth - 1
        while i >= 0:
            acc = dadd(self.stack[i], acc)
            i -= 1
        return acc


def sum64_unit(t: Int, f: FP, q: IP):
    """The caller's stage, q = [OFF, ORD, V, W, OUT]; t = group: OUT + 2t = the binary64 sum over the group's rows r (OFF, ORD
    of `group_sort`), ascending, of V[r] x W[r] (either -1: one; both: the group's size)."""
    var OFF = p(q, 0)
    var V = p(q, 2)
    var W = p(q, 3)
    var lo = ldi(f, OFF + t)
    var hi = ldi(f, OFF + t + 1)
    if V < 0 and W < 0:
        st64(f, p(q, 4) + 2 * t, dfrom_int(hi - lo))
        return
    var acc = PairSum64()
    for i in range(lo, hi):
        acc.add(_addend(f, ldi(f, p(q, 1) + i), V, W))
    st64(f, p(q, 4) + 2 * t, acc.result())


def sum64_leaf_unit(t: Int, f: FP, q: IP):
    """q = [OFF, ORD, V, W, S, m]; t = slot: leaf i of group g lies at slot OFF[g] // LEAF + g + i (x_metrics/par.mojo
    `fold_leaf_unit`'s layout), two words a slot."""
    var OFF = p(q, 0)
    var ORD = p(q, 1)
    var V = p(q, 2)
    var W = p(q, 3)
    var g = _slot_group(f, OFF, p(q, 5), t)
    var lo = ldi(f, OFF + g)
    var hi = ldi(f, OFF + g + 1)
    var i = t - (lo // LEAF + g)
    var start = lo + i * LEAF
    if i < 0 or start >= hi:
        return
    var leaf = D64_ZERO
    for pos in range(start, min(start + LEAF, hi)):
        leaf = _leaf_add64(leaf, _addend(f, ldi(f, ORD + pos), V, W))
    st64(f, p(q, 4) + 2 * t, leaf)


def sum64_level_unit(t: Int, f: FP, q: IP):
    """q = [OFF, S, m, j]; t = slot: `fold_level_unit`'s merge of level j."""
    var OFF = p(q, 0)
    var S = p(q, 1)
    var j = p(q, 3)
    var g = _slot_group(f, OFF, p(q, 2), t)
    var lo = ldi(f, OFF + g)
    var i = t - (lo // LEAF + g)
    var full = (ldi(f, OFF + g + 1) - lo) // LEAF
    if i < 0 or i >= full:
        return
    var step = 1 << j
    if (i & (2 * step - 1)) != 0 or (i >> j) + 1 >= (full >> j):
        return
    st64(f, S + 2 * t, dadd(ld64(f, S + 2 * t), ld64(f, S + 2 * (t + step))))


def sum64_final_unit(t: Int, f: FP, q: IP):
    """q = [OFF, S, OUT]; t = group: `PairSum64.result()` from the slots."""
    var S = p(q, 1)
    var lo = ldi(f, p(q, 0) + t)
    var size = ldi(f, p(q, 0) + t + 1) - lo
    var full = size // LEAF
    var row0 = lo // LEAF + t
    var acc = D64_ZERO
    if size - full * LEAF > 0:
        acc = ld64(f, S + 2 * (row0 + full))
    var j = 0
    while (full >> j) > 0:
        var nodes = full >> j
        if (nodes & 1) == 1:
            acc = dadd(ld64(f, S + 2 * (row0 + ((nodes - 1) << j))), acc)
        j += 1
    st64(f, p(q, 2) + 2 * t, acc)
