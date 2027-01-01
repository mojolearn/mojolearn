# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SPEA2 (E. Zitzler, M. Laumanns and L. Thiele, 2001), one function a launch (the integers: moo/words.mojo). The set judged is the archive and the
new members together.

THE FITNESS of a member is R + D: R, the raw fitness, the sum over the members that dominate it of how many members each of those dominates (its
strength), 0 of one that none dominates; D = 1 / (s + 2), the density, s the distance to its k-th nearest in the objectives, k the whole part of
the root of the count of both sets. R is a whole number and D at most 1/2, so the two kept apart (the rank and the worth of moo/words.mojo)
stand in the order of their sum.

THE ARCHIVE is the members that none dominates; where they are too few, the best of the others fill it; where too many, one leaves at a time:
the one that is nearest to another, of equally near ones the one whose next distance is smaller, and so on through the members still there. Each
leaving changes the distances the next one is decided by, so the paper's loop is a launch a leaving; within one every member compares itself with
the others by itself. Of two members that are equal in all of it the later one leaves. A member leaves by the number of its round, and one that
bears the number of the round at hand still counts as there, so a round's units need no order (a word read while it is written has halves of either
number, and is no smaller than the round's whichever they are).

A MEMBER THAT BREAKS A CONSTRAINT is dominated by every one that breaks them by less (moo/sort_cells.mojo `moo_dominates`). No allocation, no
state."""
from core.d64_words import D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dfma, dlt, dneg, dsqrt, dsub
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP
from moo.sort_cells import moo_dominates
from moo.words import MOO_UNSET, MS_LEN, MS_RANK, MS_WORTH


@always_inline
def moo_strength(i: Int, a: QuadArgs, w: WordP):
    """MC_STRENGTH. How many members member i dominates."""
    var y = w.unsafe_offset(a.i3)
    var s = w.unsafe_offset(max(a.i4, 0))
    var count = 0
    for j in range(a.i0):  # the members
        if j != i and moo_dominates(y, s, a.i4 >= 0, i, j, a.i1, a.i2):
            count += 1
    w[unsafe_offset=a.i5 + i] = UInt64(count)


@always_inline
def moo_raw(i: Int, a: QuadArgs, w: WordP):
    """MC_RAW. Member i's raw fitness, as its rank."""
    var y = w.unsafe_offset(a.i3)
    var s = w.unsafe_offset(max(a.i4, 0))
    var total = UInt64(0)
    for j in range(a.i0):  # the members
        if j != i and moo_dominates(y, s, a.i4 >= 0, j, i, a.i1, a.i2):
            total += w[unsafe_offset=a.i5 + j]
    w[unsafe_offset=a.i6 + i * MS_LEN + MS_RANK] = total


@always_inline
def moo_apart[SCALED: Bool](u: Int, a: QuadArgs, w: WordP):
    """MC_APART. The square of the distance between members u // n and u % n. Two numbers that are equal, infinite ones too, are 0 apart. SCALED: each
    objective in its range."""
    var i = u // a.i0
    var j = u - i * a.i0
    var total = D64_ZERO
    for k in range(a.i1):  # the objectives
        var mine = w[unsafe_offset=a.i3 + i * a.i2 + k]
        var theirs = w[unsafe_offset=a.i3 + j * a.i2 + k]
        if not deq(mine, theirs):
            var d = dsub(mine, theirs)
            comptime if SCALED:
                d = ddiv(d, w[unsafe_offset=a.i5 + k])
            total = dfma(d, d, total)
    w[unsafe_offset=a.i4 + u] = total


@always_inline
def moo_nearer(u: Int, a: QuadArgs, w: WordP):
    """MC_NEARER. Member u % n into its place among the others of member u // n, the nearest first; a member is the last of its own."""
    var n = a.i0
    var i = u // n
    var j = u - i * n
    var place = n - 1
    if j != i:
        place = 0
        var row = w.unsafe_offset(a.i1 + i * n)
        var mine = row[unsafe_offset=j]
        for l in range(n):  # the others
            if l != i and l != j and (dlt(row[unsafe_offset=l], mine) or (l < j and deq(row[unsafe_offset=l], mine))):
                place += 1
    w[unsafe_offset=a.i2 + i * n + place] = UInt64(j)


@always_inline
def moo_density(i: Int, a: QuadArgs, w: WordP):
    """MC_DENSITY. Minus 1 / (s + 2), as member i's worth: the sparser, the better."""
    var n = a.i0
    var far = w[unsafe_offset=a.i1 + i * n + Int(w[unsafe_offset=a.i2 + i * n + a.i3 - 1])]
    w[unsafe_offset=a.i4 + i * MS_LEN + MS_WORTH] = dneg(ddiv(D64_ONE, dadd(dsqrt(far), D64_TWO)))


@always_inline
def moo_free(a: QuadArgs, w: WordP):
    """MC_FREE. One unit: a word a member."""
    var count = 0
    for i in range(a.i0):  # the members
        count += 1 if w[unsafe_offset=a.i1 + i * MS_LEN + MS_RANK] == UInt64(0) else 0
    w[unsafe_offset=a.i2] = UInt64(count)


@always_inline
def _there(s: WordP, left: WordP, j: Int, round: Int) -> Bool:
    """Whether member j is one that none dominates and has not left in a round before this one."""
    return s[unsafe_offset=j * MS_LEN + MS_RANK] == UInt64(0) and left[unsafe_offset=j] >= UInt64(round)


@always_inline
def _crowded_more(i: Int, j: Int, n: Int, apart: WordP, nearer: WordP, s: WordP, left: WordP, round: Int) -> Bool:
    """Member j leaves rather than member i: the first distance in which their lists of those still there differ is the smaller one of j; where
    none does, the later of the two."""
    var p = 0
    var q = 0
    while True:  # the places of the two lists
        while p < n - 1 and not _there(s, left, Int(nearer[unsafe_offset=i * n + p]), round):
            p += 1
        while q < n - 1 and not _there(s, left, Int(nearer[unsafe_offset=j * n + q]), round):
            q += 1
        if p >= n - 1 or q >= n - 1:  # (both lists are of the same count, and end together)
            return j > i
        var mine = apart[unsafe_offset=i * n + Int(nearer[unsafe_offset=i * n + p])]
        var theirs = apart[unsafe_offset=j * n + Int(nearer[unsafe_offset=j * n + q])]
        if not deq(mine, theirs):
            return dlt(theirs, mine)
        p += 1
        q += 1


@always_inline
def moo_thin(i: Int, a: QuadArgs, w: WordP):
    """MC_THIN. Member i leaves in round i5 if no other one leaves rather than it."""
    var n = a.i0
    var s = w.unsafe_offset(a.i3)
    var left = w.unsafe_offset(a.i4)
    if not _there(s, left, i, a.i5):
        return
    for j in range(n):  # the others still there
        if j != i and _there(s, left, j, a.i5) and _crowded_more(i, j, n, w.unsafe_offset(a.i1), w.unsafe_offset(a.i2), s, left, a.i5):
            return
    left[unsafe_offset=i] = UInt64(a.i5)


@always_inline
def moo_thinned(i: Int, a: QuadArgs, w: WordP):
    """MC_THINNED. A member that left stands behind all others."""
    if w[unsafe_offset=a.i0 + i] != MOO_UNSET:
        w[unsafe_offset=a.i1 + i * MS_LEN + MS_RANK] = MOO_UNSET
