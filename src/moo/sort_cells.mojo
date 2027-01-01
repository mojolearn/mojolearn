# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""FRONTS, CROWDING AND SELECTION, one function a launch; a host task's turn and a device thread run the same ones (moo/cells.mojo). The rows
hold the objectives, each to be made small, and then the constraints; the integers of a launch: moo/words.mojo.

THE FRONTS (K. Deb, A. Pratap, S. Agarwal and T. Meyarivan, 2002) are peeled a round each: a member that no member without a rank dominates
takes the round's number. A round reads the ranks of the one before it and writes its own, so its units need no order, and a member that has
a rank costs one word.

A MEMBER THAT BREAKS A CONSTRAINT (the same paper): it is dominated by every member that breaks them by less.

CROWDING: of a member and each objective the distance between the next smaller and the next larger number of its front over the front's
range; their mean (the paper has the sum), infinite at either end. Members of one number stand in the order they were given. An objective in
which a front has one number only says nothing. No allocation, no state."""
from core.d64_words import D64, D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dadd, ddiv, deq, dfma, dfrom_int, dgt, disnan, dlt, dmul, dsub
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP
from moo.words import MOO_RUN, MOO_UNSET, MS_BROKEN, MS_LEN, MS_RANK, MS_WORTH


@always_inline
def moo_dominates(y: WordP, s: WordP, judged: Bool, i: Int, j: Int, m: Int, wide: Int) -> Bool:
    """Member i dominates member j. `judged`: the scores s say how far each breaks the constraints."""
    if judged:
        var mine = s[unsafe_offset=i * MS_LEN + MS_BROKEN]
        var theirs = s[unsafe_offset=j * MS_LEN + MS_BROKEN]
        if dgt(mine, D64_ZERO) or dgt(theirs, D64_ZERO):
            return dlt(mine, theirs)
    var better = False
    for k in range(m):  # the objectives
        var a = y[unsafe_offset=i * wide + k]
        var b = y[unsafe_offset=j * wide + k]
        if dgt(a, b):
            return False
        better = better or dlt(a, b)
    return better


@always_inline
def moo_twins(y: WordP, i: Int, j: Int, m: Int, wide: Int) -> Bool:
    for k in range(m):  # the objectives
        if not deq(y[unsafe_offset=i * wide + k], y[unsafe_offset=j * wide + k]):
            return False
    return True


@always_inline
def moo_rank(i: Int, a: QuadArgs, w: WordP):
    """MC_RANK."""
    var old = w.unsafe_offset(a.i5)
    var made = w.unsafe_offset(a.i6)
    var mine = old[unsafe_offset=i]
    if mine != MOO_UNSET:
        made[unsafe_offset=i] = mine
        return
    var y = w.unsafe_offset(a.i3)
    var judged = a.i4 >= 0
    var s = w.unsafe_offset(a.i4 if judged else 0)
    for j in range(a.i0):  # the members
        if j == i or old[unsafe_offset=j] != MOO_UNSET:
            continue
        if moo_dominates(y, s, judged, j, i, a.i1, a.i2):
            made[unsafe_offset=i] = MOO_UNSET
            return
    made[unsafe_offset=i] = UInt64(a.i7)


@always_inline
def moo_tally(b: Int, a: QuadArgs, w: WordP):
    """MC_TALLY."""
    var left = 0
    var ranks = 0
    for i in range(b * MOO_RUN, min((b + 1) * MOO_RUN, a.i1)):  # the run's members
        var rank = w[unsafe_offset=a.i0 + i]
        if rank == MOO_UNSET:
            left += 1
        else:
            ranks = max(ranks, Int(rank) + 1)
    w[unsafe_offset=a.i2 + 2 * b] = UInt64(left)
    w[unsafe_offset=a.i2 + 2 * b + 1] = UInt64(ranks)


@always_inline
def moo_tallied(a: QuadArgs, w: WordP):
    """MC_TALLIED."""
    var left = UInt64(0)
    var ranks = UInt64(0)
    for b in range(a.i1):  # the runs
        left += w[unsafe_offset=a.i0 + 2 * b]
        ranks = max(ranks, w[unsafe_offset=a.i0 + 2 * b + 1])
    w[unsafe_offset=a.i2] = left
    w[unsafe_offset=a.i2 + 1] = ranks


struct _Front(Movable):
    """What one objective of a member's front holds: its ends, the member's two neighbours, and where each stands."""

    var low: D64
    var high: D64
    var below: D64
    var above: D64
    var at_low: Int
    var at_high: Int
    var at_below: Int   # -1: none
    var at_above: Int

    @always_inline
    def __init__(out self, i: Int, k: Int, n: Int, m: Int, wide: Int, y: WordP, ranks: WordP, ranked: Bool, once: Bool):
        self.low = D64_INF
        self.high = D64_NEG_INF
        self.below = D64_NEG_INF
        self.above = D64_INF
        self.at_low = i
        self.at_high = i
        self.at_below = -1
        self.at_above = -1
        var v = y[unsafe_offset=i * wide + k]
        var own = ranks[unsafe_offset=i] if ranked else UInt64(0)
        for j in range(n):  # the members of its front
            if ranked and ranks[unsafe_offset=j] != own:
                continue
            var u = y[unsafe_offset=j * wide + k]
            if dlt(u, self.low):
                self.low = u
                self.at_low = j
            if dgt(u, self.high):
                self.high = u
                self.at_high = j
            if j == i:
                continue
            var level = deq(u, v)
            if level and once and moo_twins(y, i, j, m, wide):
                continue
            if dlt(u, v) or (level and j < i):
                # (of equal ones the nearest in the order given: the last before, the first after)
                if self.at_below < 0 or not dlt(u, self.below):
                    self.below = u
                    self.at_below = j
            elif self.at_above < 0 or dlt(u, self.above):
                self.above = u
                self.at_above = j


@always_inline
def _alone(i: Int, n: Int, m: Int, wide: Int, y: WordP, ranks: WordP, ranked: Bool, once: Bool, mut value: D64) -> Bool:
    """Whether the crowding of member i is said without its neighbours: infinite in a front of two, 0 for a twin of an earlier member."""
    var own = ranks[unsafe_offset=i] if ranked else UInt64(0)
    var count = 0
    var twin = False
    for j in range(n):  # the members of its front
        if ranked and ranks[unsafe_offset=j] != own:
            continue
        count += 1
        twin = twin or (once and j < i and moo_twins(y, i, j, m, wide))
    value = D64_INF if count <= 2 else D64_ZERO
    return count <= 2 or twin


@always_inline
def moo_crowd[KEEPS: Bool](i: Int, a: QuadArgs, w: WordP):
    """MC_CROWD. KEEPS: beside it, one word before, the member's rank."""
    var y = w.unsafe_offset(a.i3)
    var ranked = a.i4 >= 0
    var ranks = w.unsafe_offset(a.i4 if ranked else 0)
    var to = w.unsafe_offset(a.i5 + i * a.i6)
    comptime if KEEPS:
        w[unsafe_offset=a.i5 + i * a.i6 - 1] = ranks[unsafe_offset=i]
    if ranked and ranks[unsafe_offset=i] == MOO_UNSET:
        to[unsafe_offset=0] = D64_ZERO
        return
    var value = D64_ZERO
    if not _alone(i, a.i0, a.i1, a.i2, y, ranks, ranked, a.i7 != 0, value):
        for k in range(a.i1):  # the objectives
            var front = _Front(i, k, a.i0, a.i1, a.i2, y, ranks, ranked, a.i7 != 0)
            var range_ = dsub(front.high, front.low)
            if not dgt(range_, D64_ZERO):
                continue
            if front.at_below < 0 or front.at_above < 0:
                value = D64_INF
                break
            if range_ != D64_INF:
                value = dadd(value, ddiv(dsub(front.above, front.below), range_))
        if value != D64_INF:
            value = ddiv(value, dfrom_int(a.i1))
    to[unsafe_offset=0] = value


@always_inline
def moo_crowd_ends(i: Int, a: QuadArgs, w: WordP):
    """MC_CROWD_ENDS. Where the four numbers that an objective's part of member i's crowding is made of stand: the one below, the one above, the
    least, the largest; four times MOO_UNSET for a part that no number moves."""
    var y = w.unsafe_offset(a.i3)
    var ranked = a.i4 >= 0
    var ranks = w.unsafe_offset(a.i4 if ranked else 0)
    var to = w.unsafe_offset(a.i5 + i * 4 * a.i1)
    for e in range(4 * a.i1):  # the places
        to[unsafe_offset=e] = MOO_UNSET
    var value = D64_ZERO
    if _alone(i, a.i0, a.i1, a.i2, y, ranks, ranked, a.i6 != 0, value):
        return
    for k in range(a.i1):  # the objectives
        var front = _Front(i, k, a.i0, a.i1, a.i2, y, ranks, ranked, a.i6 != 0)
        var range_ = dsub(front.high, front.low)
        if not dgt(range_, D64_ZERO) or range_ == D64_INF:
            continue
        if front.at_below < 0 or front.at_above < 0:
            for e in range(4 * a.i1):  # (an end: infinite, whatever the others are)
                to[unsafe_offset=e] = MOO_UNSET
            return
        to[unsafe_offset=4 * k] = UInt64(front.at_below)
        to[unsafe_offset=4 * k + 1] = UInt64(front.at_above)
        to[unsafe_offset=4 * k + 2] = UInt64(front.at_low)
        to[unsafe_offset=4 * k + 3] = UInt64(front.at_high)


@always_inline
def moo_crowd_pull(u: Int, a: QuadArgs, w: WordP):
    """MC_CROWD_PULL. The gradient in number u = (member j, objective k): over the members whose part k reads it. Of member i's part
    (above - below) / (high - low) / M the slopes are 1 / range, -1 / range, part / range in the least and -part / range in the largest."""
    var m = a.i1
    var j = u // m
    var k = u - j * m
    var y = w.unsafe_offset(a.i2)
    var total = D64_ZERO
    for i in range(a.i0):  # the members
        var at = w.unsafe_offset(a.i3 + (i * m + k) * 4)
        if at[unsafe_offset=0] == MOO_UNSET:
            continue
        var g = w[unsafe_offset=a.i4 + i]
        if g == D64_ZERO:
            continue
        var is_below = Int(at[unsafe_offset=0]) == j
        var is_above = Int(at[unsafe_offset=1]) == j
        var is_low = Int(at[unsafe_offset=2]) == j
        var is_high = Int(at[unsafe_offset=3]) == j
        if not (is_below or is_above or is_low or is_high):
            continue
        var range_ = dsub(y[unsafe_offset=Int(at[unsafe_offset=3]) * m + k], y[unsafe_offset=Int(at[unsafe_offset=2]) * m + k])
        var part = ddiv(dsub(y[unsafe_offset=Int(at[unsafe_offset=1]) * m + k], y[unsafe_offset=Int(at[unsafe_offset=0]) * m + k]), range_)
        var slope = D64_ZERO
        if is_above:
            slope = dadd(slope, D64_ONE)
        if is_below:
            slope = dsub(slope, D64_ONE)
        if is_low:
            slope = dadd(slope, part)
        if is_high:
            slope = dsub(slope, part)
        total = dfma(g, ddiv(slope, range_), total)
    w[unsafe_offset=a.i5 + u] = ddiv(total, dfrom_int(m))


# ---------------------------------------------------------------- selection


@always_inline
def _before(s: WordP, j: Int, i: Int) -> Bool:
    """Member j is taken before member i: the smaller rank, then the larger worth, then the earlier one."""
    var first = s[unsafe_offset=j * MS_LEN + MS_RANK]
    var second = s[unsafe_offset=i * MS_LEN + MS_RANK]
    if first != second:
        return first < second
    var mine = s[unsafe_offset=j * MS_LEN + MS_WORTH]
    var theirs = s[unsafe_offset=i * MS_LEN + MS_WORTH]
    if deq(mine, theirs):
        return j < i
    return dgt(mine, theirs)


@always_inline
def moo_place(i: Int, a: QuadArgs, w: WordP):
    """MC_PLACE. Member i into its place of the order, if it is one of those that are kept."""
    var s = w.unsafe_offset(a.i1)
    var place = 0
    for j in range(a.i0):  # the members
        if j != i and _before(s, j, i):
            place += 1
            if place >= a.i3:
                return
    w[unsafe_offset=a.i2 + place] = UInt64(i)


@always_inline
def moo_gather(u: Int, a: QuadArgs, w: WordP):
    """MC_GATHER. Number u of the rows in their new order."""
    var row = u // a.i3
    w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + Int(w[unsafe_offset=a.i2 + row]) * a.i3 + u - row * a.i3]


@always_inline
def moo_take(u: Int, a: QuadArgs, w: WordP):
    """MC_TAKE. Number u of the columns taken."""
    var row = u // a.i3
    w[unsafe_offset=a.i4 + u] = w[unsafe_offset=a.i0 + row * a.i1 + a.i2 + u - row * a.i3]


@always_inline
def moo_broken(t: Int, a: QuadArgs, w: WordP):
    """MC_BROKEN. How far member i4 + t breaks the constraints, the sum of what is above 0; a number that is none is an infinity, never better
    than another."""
    var i = a.i4 + t
    var row = w.unsafe_offset(a.i0 + i * a.i1)
    var total = D64_ZERO
    for k in range(a.i1):  # the objectives, then the constraints
        if disnan(row[unsafe_offset=k]):
            row[unsafe_offset=k] = D64_INF
        if k >= a.i2 and dgt(row[unsafe_offset=k], D64_ZERO):
            total = dadd(total, row[unsafe_offset=k])
    w[unsafe_offset=a.i3 + i * MS_LEN + MS_BROKEN] = total


@always_inline
def moo_mask(i: Int, a: QuadArgs, w: WordP):
    """MC_MASK. 1 where no row dominates row i, nor (i5) is an earlier one the same. Where the largest is sought the one that is dominated is the
    one of the smaller numbers: the same test with the two exchanged."""
    var y = w.unsafe_offset(a.i3)
    var kept = UInt64(1)
    var turned = a.i6 != 0
    for j in range(a.i0):  # the rows
        if j == i:
            continue
        if moo_dominates(y, y, False, i if turned else j, j if turned else i, a.i1, a.i2) or (
            a.i5 != 0 and j < i and moo_twins(y, i, j, a.i1, a.i2)
        ):
            kept = UInt64(0)
            break
    w[unsafe_offset=a.i4 + i] = kept


# ---------------------------------------------------------------- sums


@always_inline
def moo_fold(u: Int, a: QuadArgs, w: WordP):
    """MC_FOLD. Run b of column c of the rows, u = c runs + b."""
    var runs = max((a.i2 + MOO_RUN - 1) // MOO_RUN, 1)
    var c = u // runs
    var b = u - c * runs
    var total = D64_ZERO
    for i in range(b * MOO_RUN, min((b + 1) * MOO_RUN, a.i2)):  # the run's rows
        total = dadd(total, w[unsafe_offset=a.i0 + i * a.i1 + c])
    w[unsafe_offset=a.i3 + u] = total


@always_inline
def moo_folded(c: Int, a: QuadArgs, w: WordP):
    """MC_FOLDED. The sum of column c, over i4 and times the number at i3."""
    var total = D64_ZERO
    for b in range(a.i1):  # the runs, in order
        total = dadd(total, w[unsafe_offset=a.i0 + c * a.i1 + b])
    if a.i4 > 0:
        total = ddiv(total, dfrom_int(a.i4))
    if a.i3 >= 0:
        total = dmul(total, w[unsafe_offset=a.i3])
    w[unsafe_offset=a.i2 + c] = total
