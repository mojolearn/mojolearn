# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE REGION THAT n OUTCOMES DO NOT DOMINATE, as boxes that share no volume: the one body of moo.nondominated_partitioning and of the hypervolume
acquisition functions (bayesopt/volume_cells.mojo), which take it from here. Here the LARGEST is sought, as in every acquisition function, above
a reference point.

The numbers of each of the first M - 1 objectives, cut at the reference point and in ascending order, divide its axis into n + 1 intervals, the last
without an end. Each of the (n + 1)^(M - 1) columns of intervals is one box: in the last objective it begins at the largest number of the outcomes
that reach past the column in all the others, and has no end. In two objectives these are the n + 1 steps of the staircase; in three the count is
the square of that, more than a partition made for the front needs, but each box is found by itself and the count is known before any outcome is
read. A box of no width stands for two equal numbers and holds nothing.

A leaf: the 64-bit arithmetic alone. No allocation, no state."""
from core.d64_words import D64_INF, dge, dgt, deq, dlt, dmax
from optimize.word_column import WordP


@always_inline
def moo_box_count(n: Int, m: Int, most: Int) -> Int:
    """The boxes of n outcomes, or `most` + 1 where there are more."""
    var count = 1
    for _ in range(m - 1):  # small-loop(the objectives)
        if count > most // (n + 1):
            return most + 1
        count *= n + 1
    return count


@always_inline
def moo_ascend_one(y: WordP, step: Int, next: Int, n: Int, e: Int, i: Int, ref_: WordP, ascending: WordP):
    """Outcome i's number of objective e, cut at the reference point, into its place of the n ascending ones. Outcome j's objective e stands at
    y[j step + e next]."""
    var bound = ref_[unsafe_offset=e]
    var mine = dmax(y[unsafe_offset=i * step + e * next], bound)
    var place = 0
    for j in range(n):  # the outcomes
        var theirs = dmax(y[unsafe_offset=j * step + e * next], bound)
        if dlt(theirs, mine) or (j < i and deq(theirs, mine)):
            place += 1
    ascending[unsafe_offset=e * n + place] = mine


@always_inline
def moo_box(box: Int, y: WordP, step: Int, next: Int, n: Int, m: Int, ref_: WordP, ascending: WordP, lower: WordP, upper: WordP):
    """Box number `box`: its m lower bounds and its m upper ones."""
    var rest = box
    for e in range(m - 1):  # the objectives but the last
        var at = rest % (n + 1)
        rest //= n + 1
        lower[unsafe_offset=e] = ref_[unsafe_offset=e] if at == 0 else ascending[unsafe_offset=e * n + at - 1]
        upper[unsafe_offset=e] = D64_INF if at == n else ascending[unsafe_offset=e * n + at]
    var height = ref_[unsafe_offset=m - 1]
    for j in range(n):  # the outcomes
        var covers = True
        for e in range(m - 1):  # the objectives but the last
            covers = covers and dge(y[unsafe_offset=j * step + e * next], upper[unsafe_offset=e])
        if covers and dgt(y[unsafe_offset=j * step + (m - 1) * next], height):
            height = y[unsafe_offset=j * step + (m - 1) * next]
    lower[unsafe_offset=m - 1] = height
    upper[unsafe_offset=m - 1] = D64_INF
