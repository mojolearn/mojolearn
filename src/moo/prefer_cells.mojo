# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""R-NSGA-II (K. Deb and J. Sundar, 2006), one function a launch (the integers: moo/words.mojo): NSGA-II whose members of one front are told apart by
how near they are to the caller's reference points.

THE PREFERENCE DISTANCE. For each reference point the members of a front are ranked by their distance to it, each objective measured in the range of
the members, the nearest first; a member's is the best of its ranks. Every objective counts the same.

THE CLEARING keeps the members apart: in an order of chance each member of the front that is still there clears every other one whose numbers differ
from its own by at most epsilon in all, the sum of the differences over the ranges; a cleared one stands behind every one that is kept. One after
another that is a chain, whose answer each member finds by itself once those drawn before it have theirs: it is cleared where one of them that is
kept is that near, kept where all of them that are that near are cleared. Rounds go until every member has its state, and the states are those of
the chain. No allocation, no state."""
from core.d64_words import D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfma, dfrom_int, dgt, dlt, dmax, dmin, dneg, dsub
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP
from moo.words import MOO_UNSET, MS_LEN, MS_RANK, MS_WORTH

comptime _KEPT = UInt64(0)
comptime _CLEARED = UInt64(1)


@always_inline
def moo_width(k: Int, a: QuadArgs, w: WordP):
    """MC_WIDTH. The range of objective k over the members that have a rank, infinite numbers left out; 1 where there is none."""
    var low = D64_INF
    var high = D64_NEG_INF
    for i in range(a.i0):  # the members
        var v = w[unsafe_offset=a.i2 + i * a.i3 + k]
        if w[unsafe_offset=a.i1 + i] != MOO_UNSET and dlt(v, D64_INF) and dgt(v, D64_NEG_INF):
            low = dmin(low, v)
            high = dmax(high, v)
    w[unsafe_offset=a.i4 + k] = dsub(high, low) if dgt(high, low) else D64_ONE


@always_inline
def moo_aim(u: Int, a: QuadArgs, w: WordP):
    """MC_AIM. The square of the distance from member u // R to reference point u % R."""
    var i = u // a.i4
    var r = u - i * a.i4
    var total = D64_ZERO
    for k in range(a.i2):  # the objectives
        var d = ddiv(dsub(w[unsafe_offset=a.i0 + i * a.i1 + k], w[unsafe_offset=a.i3 + r * a.i2 + k]), w[unsafe_offset=a.i5 + k])
        total = dfma(d, d, total)
    w[unsafe_offset=a.i6 + u] = total


@always_inline
def moo_prefer(i: Int, a: QuadArgs, w: WordP):
    """MC_PREFER. Member i's best rank, from 1, among its front's members over the reference points."""
    var front = w[unsafe_offset=a.i1 + i]
    var best = a.i0
    for r in range(a.i2):  # the reference points
        var mine = w[unsafe_offset=a.i3 + i * a.i2 + r]
        var rank = 1
        for j in range(a.i0):  # the members of its front
            if w[unsafe_offset=a.i1 + j] != front or j == i:
                continue
            var theirs = w[unsafe_offset=a.i3 + j * a.i2 + r]
            rank += 1 if dlt(theirs, mine) or (j < i and deq(theirs, mine)) else 0
        best = min(best, rank)
    w[unsafe_offset=a.i4 + i] = UInt64(best)


@always_inline
def moo_clear_one(i: Int, a: QuadArgs, w: WordP):
    """MC_CLEAR. Member i's state, once those near it and drawn before it have theirs. A member without a rank is cleared."""
    var old = w.unsafe_offset(a.i5)
    var made = w.unsafe_offset(a.i6)
    made[unsafe_offset=i] = old[unsafe_offset=i]
    if old[unsafe_offset=i] != MOO_UNSET:
        return
    var front = w[unsafe_offset=a.i1 + i]
    if front == MOO_UNSET:
        made[unsafe_offset=i] = _CLEARED
        return
    var epsilon = w[unsafe_offset=a.i4 + a.i9]
    var second = w[unsafe_offset=a.i8 + i]
    var waits = False
    for j in range(a.i0):  # the members of its front drawn before it
        var first = w[unsafe_offset=a.i8 + j]
        if j == i or w[unsafe_offset=a.i1 + j] != front or first > second or (first == second and j > i) or old[unsafe_offset=j] == _CLEARED:
            continue
        var total = D64_ZERO
        for k in range(a.i9):  # the objectives
            var mine = w[unsafe_offset=a.i2 + i * a.i3 + k]
            var theirs = w[unsafe_offset=a.i2 + j * a.i3 + k]
            if not deq(mine, theirs):  # (two infinite numbers are equal)
                total = dadd(total, ddiv(dabs(dsub(mine, theirs)), w[unsafe_offset=a.i4 + k]))
        if dgt(total, epsilon):
            continue
        if old[unsafe_offset=j] == _KEPT:
            made[unsafe_offset=i] = _CLEARED
            return
        waits = True
    if not waits:
        made[unsafe_offset=i] = _KEPT


@always_inline
def moo_preferred(i: Int, a: QuadArgs, w: WordP):
    """MC_PREFERRED. Member i's rank, and minus its preference distance, every cleared one behind every kept one of its front, as its worth."""
    var behind = a.i0 if w[unsafe_offset=a.i3 + i] == _CLEARED else 0
    w[unsafe_offset=a.i4 + i * MS_LEN + MS_RANK] = w[unsafe_offset=a.i1 + i]
    w[unsafe_offset=a.i4 + i * MS_LEN + MS_WORTH] = dneg(dfrom_int(Int(w[unsafe_offset=a.i2 + i]) + behind))
