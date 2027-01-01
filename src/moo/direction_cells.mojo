# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SELECTION BY DIRECTIONS, one function a launch (the integers: moo/words.mojo).

THE DIRECTIONS (I. Das and J. Dennis, 1998): the points of the simplex whose M numbers are whole multiples of 1 / p, in the order of their
numbers; row i is found by itself.

NSGA-III (K. Deb and H. Jain, 2014). The fronts that fit are kept whole; of the first one that does not (THE LAST FRONT) some members are. The
objectives of both are measured from the ideal point, in units of the intercepts of the plane through the M extreme points; where those give no
plane, of the first front's range. Each member belongs to the direction it is nearest to. The paper then fills the places one at a time: the
direction with the fewest members takes one more, of equal ones one at random; one that had none takes its nearest, else one at random. A
direction that holds r members of the whole fronts takes its first new one at turn r, its second at turn r + 1: as the fewest is always next, the
members are taken in the order of their turns, and the order in which a direction takes its own and the one among directions at the same turn are
the draws. So a member's place is known by itself, of turn and draw, and the whole is one launch.

MOEA/D (Q. Zhang and H. Li, 2007). A generation takes the directions one after another (the paper's step 2): direction i makes a new member of two
of its neighbours' (2.1), the ideal point takes in its objectives (2.3), and each neighbour for whose own scalarization the new member is no worse
goes on with it (2.4), so the next direction sees what this one left. Two directions whose neighbourhoods share no direction neither write nor
read a member of the other's. THE TURNS: every direction has a number, the least that no direction sharing a neighbour with it and drawn before
it has (M. Jones and P. Plassmann, 1993); the directions of a turn move together, and the turns follow one another. That is the loop of the
paper over the directions in the order of their turns, and within one in their own order: the ideal point that direction i of a turn is judged
from holds the new members of the directions before it and its own (MC_LEAST_SO_FAR). Parents that are any two members (H. Li and Q. Zhang, 2009:
`prob_neighbor_mating` below 1) are read as the turn before left them.
No allocation, no state. `own`: the unit's own words."""
from core.d64_words import D64_INF, D64_NEG_INF, D64_ONE, D64_ZERO, dabs, ddiv, dfma, dfrom_int, dgt, disnan, dle, dlt, dmax, dmin, dmul, dneg, dsub
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP
from randstreams.stream import rs_u32_at
from moo.evolve_cells import moo_stream
from moo.scalar_body import moo_scalar
from moo.words import MG_D, MG_WIDE, MOO_UNSET, MS_BROKEN, MS_LEN, MS_RANK, MS_WORTH, MT_TURN

comptime _LEAST_WIDTH = UInt64(0x3EB0C6F7A0B5ED8D)  # 1e-6
comptime _OFF_AXIS = UInt64(0x412E848000000000)     # 1e6: one over the weight of the other objectives in an extreme point

#: a member's words of its direction: the direction's place, the distance from it, the member's draw
comptime MN_PLACE = 0
comptime MN_DISTANCE = 1
comptime MN_DRAW = 2
comptime MN_LEN = 3


def moo_direction_count(m: Int, partitions: Int, most: Int) -> Int:
    """The rows of the directions, or `most` + 1 where there are more."""
    var count = 1
    for i in range(1, m):  # small-loop(the objectives)
        if count > (most // (partitions + i)) * i:
            return most + 1
        count = count * (partitions + i) // i
    return count


@always_inline
def _ways(left: Int, parts: Int) -> Int:
    """How many ways `left` ones are dealt to `parts` places."""
    var count = 1
    for i in range(1, parts):  # the places
        count = count * (left + i) // i
    return count


@always_inline
def moo_direction(row: Int, a: QuadArgs, w: WordP):
    """MC_DIRECTION."""
    var m = a.i1
    var to = w.unsafe_offset(a.i0 + row * m)
    var rest = row
    var left = a.i2
    for e in range(m):  # the objectives
        var v = left
        if e < m - 1:
            v = 0
            while True:  # the values of this number, in order
                var ways = _ways(left - v, m - 1 - e)
                if rest < ways:
                    break
                rest -= ways
                v += 1
        left -= v
        var share = ddiv(dfrom_int(v), dfrom_int(a.i2))
        if a.i3 >= 0:  # drawn toward the middle
            var scaling = w[unsafe_offset=a.i3]
            share = dfma(share, scaling, ddiv(dsub(D64_ONE, scaling), dfrom_int(m)))
        to[unsafe_offset=e] = share


# ---------------------------------------------------------------- NSGA-III


@always_inline
def moo_class(i: Int, a: QuadArgs, w: WordP):
    """MC_CLASS. 0 of a member of a front that is kept whole, 1 of the last front, 2 of the others."""
    var s = w.unsafe_offset(a.i1)
    var mine = s[unsafe_offset=i * MS_LEN + MS_RANK]
    var before = 0
    var upto = 0
    for j in range(a.i0):  # the members
        var rank = s[unsafe_offset=j * MS_LEN + MS_RANK]
        before += 1 if rank < mine else 0
        upto += 1 if rank <= mine else 0
    var kind = UInt64(2)
    if mine != MOO_UNSET and before < a.i2:
        kind = UInt64(0) if upto <= a.i2 else UInt64(1)
    w[unsafe_offset=a.i3 + i] = kind


@always_inline
def moo_least(k: Int, a: QuadArgs, w: WordP):
    """MC_LEAST. The least number of objective k, the objectives side by side."""
    var least = w[unsafe_offset=a.i4 + k] if a.i6 != 0 else D64_INF
    for i in range(a.i0):  # the members
        if a.i3 < 0 or w[unsafe_offset=a.i3 + i] != UInt64(2):
            least = dmin(least, w[unsafe_offset=a.i1 + (a.i5 + i) * a.i2 + k])
    w[unsafe_offset=a.i4 + k] = least


@always_inline
def moo_most(u: Int, a: QuadArgs, w: WordP):
    """MC_MOST."""
    var k = u % a.i5
    var first = u < a.i5
    var most = D64_NEG_INF
    for i in range(a.i0):  # the members
        var counts = w[unsafe_offset=a.i4 + i * MS_LEN + MS_RANK] == UInt64(0) if first else w[unsafe_offset=a.i3 + i] != UInt64(2)
        if counts:
            most = dmax(most, w[unsafe_offset=a.i1 + i * a.i2 + k])
    w[unsafe_offset=a.i6 + u] = most


@always_inline
def moo_off_axis(k: Int, m: Int, row: Int, ideal: Int, w: WordP) -> UInt64:
    """How far the m objectives at `row` are from axis k through the ideal point: their largest number from it, the others counted a million times."""
    var largest = D64_NEG_INF
    for e in range(m):  # the objectives
        var d = dsub(w[unsafe_offset=row + e], w[unsafe_offset=ideal + e])
        largest = dmax(largest, d if e == k else dmul(d, _OFF_AXIS))
    return largest


@always_inline
def moo_extreme(k: Int, a: QuadArgs, w: WordP):
    """MC_EXTREME. The member nearest to axis k: the least of its largest number from the ideal point, the others counted a million times."""
    var least = D64_INF
    var place = 0
    for i in range(a.i0):  # the members
        if w[unsafe_offset=a.i3 + i] == UInt64(2):
            continue
        var largest = moo_off_axis(k, a.i5, a.i1 + i * a.i2, a.i4, w)
        if dlt(largest, least):
            least = largest
            place = i
    w[unsafe_offset=a.i6 + k] = UInt64(place)


@always_inline
def _plane(m: Int, rows: WordP) -> Bool:
    """The m equations of rows of m + 1 numbers solved by elimination, each answer left in its row's last number. False: there is no one answer."""
    var wide = m + 1
    for c in range(m):  # the unknowns
        var pivot = c
        for i in range(c + 1, m):  # the rows below
            if dgt(dabs(rows[unsafe_offset=i * wide + c]), dabs(rows[unsafe_offset=pivot * wide + c])):
                pivot = i
        if not dgt(dabs(rows[unsafe_offset=pivot * wide + c]), D64_ZERO):
            return False
        for e in range(wide):  # the row's numbers
            var held = rows[unsafe_offset=c * wide + e]
            rows[unsafe_offset=c * wide + e] = rows[unsafe_offset=pivot * wide + e]
            rows[unsafe_offset=pivot * wide + e] = held
        for i in range(m):  # the other rows
            if i == c:
                continue
            var factor = dneg(ddiv(rows[unsafe_offset=i * wide + c], rows[unsafe_offset=c * wide + c]))
            for e in range(c, wide):  # the row's numbers
                rows[unsafe_offset=i * wide + e] = dfma(factor, rows[unsafe_offset=c * wide + e], rows[unsafe_offset=i * wide + e])
    for c in range(m):  # the unknowns
        rows[unsafe_offset=c * wide + m] = ddiv(rows[unsafe_offset=c * wide + m], rows[unsafe_offset=c * wide + c])
    return True


@always_inline
def moo_plane(a: QuadArgs, w: WordP, own: WordP):
    """MC_PLANE. What each objective is measured in. One unit: a system of M equations."""
    var m = a.i0
    for k in range(m):  # the extreme points
        var row = w.unsafe_offset(a.i1 + Int(w[unsafe_offset=a.i3 + k]) * a.i2)
        for e in range(m):  # the objectives
            own[unsafe_offset=k * (m + 1) + e] = dsub(row[unsafe_offset=e], w[unsafe_offset=a.i4 + e])
        own[unsafe_offset=k * (m + 1) + m] = D64_ONE
    var fine = _plane(m, own)
    for k in range(m):  # the intercepts are one over the answers
        var v = own[unsafe_offset=k * (m + 1) + m]
        fine = fine and dgt(v, D64_ZERO) and dgt(ddiv(D64_ONE, v), _LEAST_WIDTH)
    for k in range(m):  # the objectives
        var kept = dsub(w[unsafe_offset=a.i5 + m + k], w[unsafe_offset=a.i4 + k])  # the range of all that are kept
        var width = dsub(w[unsafe_offset=a.i5 + k], w[unsafe_offset=a.i4 + k])
        if fine:
            width = dmin(ddiv(D64_ONE, own[unsafe_offset=k * (m + 1) + m]), kept)
        if not dgt(width, _LEAST_WIDTH):
            width = kept if dgt(kept, _LEAST_WIDTH) else D64_ONE
        w[unsafe_offset=a.i6 + k] = width


@always_inline
def moo_associate(i: Int, a: QuadArgs, w: WordP):
    """MC_ASSOCIATE. The direction whose line member i is nearest to, the first of equal ones, the square of the distance, and the member's draw."""
    var to = w.unsafe_offset(a.i8 + i * MN_LEN)
    to[unsafe_offset=MN_PLACE] = MOO_UNSET
    if w[unsafe_offset=a.i3 + i] == UInt64(2):
        return
    var m = a.i2
    var row = w.unsafe_offset(a.i0 + i * a.i1)
    var ideal = w.unsafe_offset(a.i4)
    var widths = w.unsafe_offset(a.i5)
    var least = D64_INF
    var place = 0
    for h in range(a.i7):  # the directions
        var line = w.unsafe_offset(a.i6 + h * m)
        var along = D64_ZERO
        var norm = D64_ZERO
        for e in range(m):  # the objectives
            var v = ddiv(dsub(row[unsafe_offset=e], ideal[unsafe_offset=e]), widths[unsafe_offset=e])
            along = dfma(v, line[unsafe_offset=e], along)
            norm = dfma(line[unsafe_offset=e], line[unsafe_offset=e], norm)
        var step = ddiv(along, norm)
        var total = D64_ZERO
        for e in range(m):  # the objectives
            var v = dsub(ddiv(dsub(row[unsafe_offset=e], ideal[unsafe_offset=e]), widths[unsafe_offset=e]), dmul(step, line[unsafe_offset=e]))
            total = dfma(v, v, total)
        if dlt(total, least):
            least = total
            place = h
    to[unsafe_offset=MN_PLACE] = UInt64(place)
    to[unsafe_offset=MN_DISTANCE] = least
    to[unsafe_offset=MN_DRAW] = UInt64(rs_u32_at(moo_stream(UInt64(a.i9), MT_TURN, a.i10, 0), UInt64(i)))


@always_inline
def moo_count(h: Int, a: QuadArgs, w: WordP):
    """MC_COUNT. The members of the whole fronts that belong to direction h."""
    var count = 0
    for i in range(a.i0):  # the members
        if w[unsafe_offset=a.i1 + i] == UInt64(0) and Int(w[unsafe_offset=a.i2 + i * MN_LEN + MN_PLACE]) == h:
            count += 1
    w[unsafe_offset=a.i3 + h] = UInt64(count)


@always_inline
def moo_turn(i: Int, a: QuadArgs, w: WordP):
    """MC_TURN. Member i's worth: of the last front minus its turn, and behind that its direction's draw (module note)."""
    var worth = w.unsafe_offset(a.i4 + i * MS_LEN + MS_WORTH)
    worth[unsafe_offset=0] = D64_INF
    if w[unsafe_offset=a.i1 + i] != UInt64(1):
        return
    var near = w.unsafe_offset(a.i2)
    var mine = near.unsafe_offset(i * MN_LEN)
    var h = mine[unsafe_offset=MN_PLACE]
    var held = Int(w[unsafe_offset=a.i3 + Int(h)])
    var nearest = i
    var earlier = 0
    for j in range(a.i0):  # the last front's members of this direction
        var theirs = near.unsafe_offset(j * MN_LEN)
        if w[unsafe_offset=a.i1 + j] != UInt64(1) or theirs[unsafe_offset=MN_PLACE] != h:
            continue
        var best = near.unsafe_offset(nearest * MN_LEN)
        if dlt(theirs[unsafe_offset=MN_DISTANCE], best[unsafe_offset=MN_DISTANCE]) or (
            j < nearest and not dgt(theirs[unsafe_offset=MN_DISTANCE], best[unsafe_offset=MN_DISTANCE])
        ):
            nearest = j
        var first = theirs[unsafe_offset=MN_DRAW]
        var second = mine[unsafe_offset=MN_DRAW]
        if j != i and (first < second or (first == second and j < i)):
            earlier += 1
    var turn = held + earlier
    if held == 0:
        if nearest == i:
            turn = 0
        else:  # (the nearest is before it, whatever its draw)
            var ahead = near[unsafe_offset=nearest * MN_LEN + MN_DRAW]
            var second = mine[unsafe_offset=MN_DRAW]
            var counted = ahead < second or (ahead == second and nearest < i)
            turn = earlier if counted else earlier + 1
    var draw = Int(rs_u32_at(moo_stream(UInt64(a.i5), MT_TURN, a.i6, 1), h))
    worth[unsafe_offset=0] = dneg(dfrom_int(turn * (1 << 32) + draw))


# ---------------------------------------------------------------- MOEA/D


@always_inline
def moo_neighbours(i: Int, a: QuadArgs, w: WordP, own: WordP):
    """MC_NEIGHBOURS. The T directions nearest to direction i, itself the first. own: a distance a direction."""
    var m = a.i2
    var mine = w.unsafe_offset(a.i0 + i * m)
    for j in range(a.i1):  # the directions
        var total = D64_ZERO
        for e in range(m):  # the objectives
            var d = dsub(w[unsafe_offset=a.i0 + j * m + e], mine[unsafe_offset=e])
            total = dfma(d, d, total)
        own[unsafe_offset=j] = total
    for s in range(a.i3):  # the neighbours, the nearest first
        var place = -1
        for j in range(a.i1):  # the directions
            if dlt(own[unsafe_offset=j], D64_ZERO):
                continue
            if place < 0 or dlt(own[unsafe_offset=j], own[unsafe_offset=place]):
                place = j
        w[unsafe_offset=a.i4 + i * a.i3 + s] = UInt64(place)
        own[unsafe_offset=place] = dneg(D64_ONE)  # taken


@always_inline
def moo_mark(u: Int, a: QuadArgs, w: WordP):
    """MC_MARK. Word u % i2 of direction u // i2's neighbourhood, a bit a direction."""
    var i = u // a.i2
    var base = (u - i * a.i2) * 64
    var bits = UInt64(0)
    for s in range(a.i1):  # the neighbours
        var j = Int(w[unsafe_offset=a.i0 + i * a.i1 + s]) - base
        if j >= 0 and j < 64:
            bits |= UInt64(1) << UInt64(j)
    w[unsafe_offset=a.i3 + u] = bits


@always_inline
def moo_turns(i: Int, a: QuadArgs, w: WordP, own: WordP):
    """MC_TURNS. Direction i's turn, once every direction that shares a neighbour with it and was drawn before it has one: the least that none of
    those has. own: a bit a turn."""
    var old = w.unsafe_offset(a.i5)
    var made = w.unsafe_offset(a.i6)
    made[unsafe_offset=i] = old[unsafe_offset=i]
    if old[unsafe_offset=i] != MOO_UNSET:
        return
    var wide = a.i2
    var mine = w.unsafe_offset(a.i1 + i * wide)
    var second = w[unsafe_offset=a.i3 + i]
    for e in range(wide):  # the turns, 64 a word
        own[unsafe_offset=e] = UInt64(0)
    for j in range(a.i0):  # the directions drawn before it
        var first = w[unsafe_offset=a.i3 + j]
        if j == i or first > second or (first == second and j > i):
            continue
        var theirs = w.unsafe_offset(a.i1 + j * wide)
        var shared = False
        for e in range(wide):  # the directions, 64 a word
            shared = shared or (mine[unsafe_offset=e] & theirs[unsafe_offset=e]) != UInt64(0)
        if not shared:
            continue
        var turn = old[unsafe_offset=j]
        if turn == MOO_UNSET:
            return
        own[unsafe_offset=Int(turn >> 6)] |= UInt64(1) << (turn & 63)
    var least = 0
    while (own[unsafe_offset=least // 64] >> UInt64(least % 64)) & 1 == 1:  # (fewer are taken than there are directions)
        least += 1
    made[unsafe_offset=i] = UInt64(least)


@always_inline
def moo_order(i: Int, a: QuadArgs, w: WordP):
    """MC_ORDER. Direction i into its place: by turn, and within one by its own number."""
    var mine = w[unsafe_offset=a.i1 + i]
    var place = 0
    for j in range(a.i0):  # the directions
        var theirs = w[unsafe_offset=a.i1 + j]
        place += 1 if theirs < mine or (theirs == mine and j < i) else 0
    w[unsafe_offset=a.i2 + place] = UInt64(i)


@always_inline
def moo_turn_size(g: Int, a: QuadArgs, w: WordP):
    """MC_TURN_SIZE. How many directions turn g has."""
    var count = 0
    for i in range(a.i0):  # the directions
        count += 1 if Int(w[unsafe_offset=a.i1 + i]) == g else 0
    w[unsafe_offset=a.i2 + g] = UInt64(count)


@always_inline
def moo_least_so_far(u: Int, a: QuadArgs, w: WordP):
    """MC_LEAST_SO_FAR. Objective u % M of the ideal point that the direction at place u // M of the turn is judged from."""
    var t = u // a.i2
    var k = u - t * a.i2
    var least = w[unsafe_offset=a.i3 + k]
    for i in range(t + 1):  # the new members up to its own
        least = dmin(least, w[unsafe_offset=a.i0 + i * a.i1 + k])
    w[unsafe_offset=a.i4 + u] = least


@always_inline
def moo_replace[KIND: Int](u: Int, a: QuadArgs, w: WordP):
    """MC_REPLACE. Neighbour u % T of the direction at place u // T of the turn goes on with the new member made for that direction, which stands at
    n + u // T of the rows, where it breaks the constraints by less, or by as much and is no worse for the neighbour. The neighbourhoods of a turn
    share no direction, so no other unit reads or writes this member."""
    var n = a.i1
    var m = a.i2
    var near = a.i7
    var t = u // near
    var g = w.unsafe_offset(a.i9)
    var d = Int(g[unsafe_offset=MG_D])
    var wide = Int(g[unsafe_offset=MG_WIDE])
    var k = Int(w[unsafe_offset=a.i6 + Int(w[unsafe_offset=a.i10 + t]) * near + u - t * near])
    var broken = w[unsafe_offset=a.i5 + k * MS_LEN + MS_BROKEN]
    var theirs = w[unsafe_offset=a.i5 + (n + t) * MS_LEN + MS_BROKEN]
    if dgt(theirs, broken):
        return
    var mine = w.unsafe_offset(a.i4 + k * wide)
    var made = w.unsafe_offset(a.i4 + (n + t) * wide)
    if not dlt(theirs, broken):
        var line = w.unsafe_offset(a.i0 + k * m)
        var ideal = w.unsafe_offset(a.i8 + t * m)
        var held = moo_scalar[KIND](mine, line, ideal, True, g, m)  # (none of a member with an infinite objective: it is never kept for that)
        if not (disnan(held) or dle(moo_scalar[KIND](made, line, ideal, True, g, m), held)):
            return
    for e in range(wide):  # its objectives and constraints
        mine[unsafe_offset=e] = made[unsafe_offset=e]
    for j in range(d):  # its variables
        w[unsafe_offset=a.i3 + k * d + j] = w[unsafe_offset=a.i3 + (n + t) * d + j]
    w[unsafe_offset=a.i5 + k * MS_LEN + MS_BROKEN] = theirs
