# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""HOW NEAR A SET OF POINTS IS TO A FRONT, one function a launch (the integers: moo/words.mojo). Objectives are to be made small.

  gd, gd_plus     the mean over the points of the distance to the nearest point of the front
  igd, igd_plus   the mean over the front of the distance to the nearest point
The distance is Euclid's; the plus forms (H. Ishibuchi, H. Masuda, Y. Tanigaki and Y. Nojima, 2015) count of a point a and a point z of the front
only what a is worse by: the root of the sum of max(a_k - z_k, 0)^2.

  spread          Delta of two objectives (K. Deb and others, 2002): with the points ascending in the first objective, d_i the distances between
                  neighbours and d_f and d_l those from the first and the last point to the front's ends,
                      (d_f + d_l + sum |d_i - mean d|) / (d_f + d_l + sum d_i).

THE GRADIENTS are those of the nearest pairs and of the order as they stand: between two changes of either the indicators are differentiable. A
distance of 0 has the slope 0. No allocation, no state."""
from core.d64_words import D64, D64_INF, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfma, dfrom_int, dgt, dlt, dmax, dmul, dneg, dsqrt, dsub
from optimize.quad_words import QuadArgs
from optimize.word_column import WordP
from moo.words import (
    ME_FIRST, ME_HIGH, ME_LAST, ME_LOW, ME_TO_HIGH, ME_TO_LOW, MOO_UNSET, MU_ASTRAY, MU_GAPS, MU_SIGNS, MU_SPREAD,
)


@always_inline
def _apart(a: WordP, b: WordP, m: Int) -> D64:
    """Euclid's distance."""
    var total = D64_ZERO
    for k in range(m):  # the objectives
        var d = dsub(a[unsafe_offset=k], b[unsafe_offset=k])
        total = dfma(d, d, total)
    return dsqrt(total)


@always_inline
def _squared[PLUS: Bool](a: WordP, z: WordP, m: Int) -> D64:
    """The distance's square, from the point a to the point z of the front."""
    var total = D64_ZERO
    for k in range(m):  # the objectives
        var d = dsub(a[unsafe_offset=k], z[unsafe_offset=k])
        comptime if PLUS:
            d = dmax(d, D64_ZERO)
        total = dfma(d, d, total)
    return total


@always_inline
def moo_nearest[PLUS: Bool](i: Int, a: QuadArgs, w: WordP):
    """MC_NEAREST. The distance from row i to the nearest of the others, the first of equal ones, and its place."""
    var m = a.i3
    var mine = w.unsafe_offset(a.i0 + i * m)
    var least = D64_INF
    var place = 0
    for j in range(a.i2):  # the others
        var theirs = w.unsafe_offset(a.i1 + j * m)
        var d = _squared[PLUS](theirs, mine, m) if a.i6 != 0 else _squared[PLUS](mine, theirs, m)
        if dlt(d, least):
            least = d
            place = j
    w[unsafe_offset=a.i4 + i] = dsqrt(least)
    w[unsafe_offset=a.i5 + i] = UInt64(place)


@always_inline
def moo_near_pull[PLUS: Bool](u: Int, a: QuadArgs, w: WordP):
    """MC_NEAR_PULL. The gradient in number u = (row, objective) of one of the two sets: the row's own nearest pair, or (i7 above 0) the pairs of
    the i7 rows of the other set whose nearest it is."""
    var m = a.i2
    var j = u // m
    var k = u - j * m
    var x = w[unsafe_offset=a.i0 + u]
    var total = D64_ZERO
    var looked = a.i7 > 0
    for t in range(a.i7 if looked else 1):  # the pairs
        var i = t if looked else j
        var place = Int(w[unsafe_offset=a.i4 + i])
        if looked and place != j:
            continue
        var d = w[unsafe_offset=a.i3 + i]
        if not dgt(d, D64_ZERO):
            continue
        var part = dsub(x, w[unsafe_offset=a.i1 + (t if looked else place) * m + k])
        comptime if PLUS:  # (a point's number less the front's, where it is above 0)
            part = dneg(dmax(dneg(part), D64_ZERO)) if a.i8 != 0 else dmax(part, D64_ZERO)
        total = dadd(total, ddiv(part, d))
    w[unsafe_offset=a.i6 + u] = dmul(total, w[unsafe_offset=a.i5])


# ---------------------------------------------------------------- the spread


@always_inline
def moo_gap(i: Int, a: QuadArgs, w: WordP):
    """MC_GAP. Row i's neighbours in the order of the first objective, and its distance to the next one; MOO_UNSET and 0 where it has none."""
    var rows = w.unsafe_offset(a.i0)
    var v = rows[unsafe_offset=2 * i]
    var next = -1
    var before = -1
    for j in range(a.i1):  # the rows
        if j == i:
            continue
        var u = rows[unsafe_offset=2 * j]
        if dlt(u, v) or (j < i and deq(u, v)):
            if before < 0 or not dlt(u, rows[unsafe_offset=2 * before]):
                before = j
        elif next < 0 or dlt(u, rows[unsafe_offset=2 * next]):
            next = j
    var to = w.unsafe_offset(a.i2 + 3 * i)
    to[unsafe_offset=0] = UInt64(next) if next >= 0 else MOO_UNSET
    to[unsafe_offset=1] = D64_ZERO
    if next >= 0:
        to[unsafe_offset=1] = _apart(rows.unsafe_offset(2 * i), rows.unsafe_offset(2 * next), 2)
    to[unsafe_offset=2] = UInt64(before) if before >= 0 else MOO_UNSET


@always_inline
def moo_ends(a: QuadArgs, w: WordP):
    """MC_ENDS. One unit: a few comparisons a row."""
    var rows = w.unsafe_offset(a.i0)
    var front = w.unsafe_offset(a.i2)
    var gaps = w.unsafe_offset(a.i4)
    var to = w.unsafe_offset(a.i5)
    for i in range(a.i1):  # the rows
        if gaps[unsafe_offset=3 * i] == MOO_UNSET:
            to[unsafe_offset=ME_LAST] = UInt64(i)
        if gaps[unsafe_offset=3 * i + 2] == MOO_UNSET:
            to[unsafe_offset=ME_FIRST] = UInt64(i)
    var low = 0
    var high = 0
    for j in range(a.i3):  # the front
        if dlt(front[unsafe_offset=2 * j], front[unsafe_offset=2 * low]):
            low = j
        if dgt(front[unsafe_offset=2 * j], front[unsafe_offset=2 * high]):
            high = j
    to[unsafe_offset=ME_LOW] = UInt64(low)
    to[unsafe_offset=ME_HIGH] = UInt64(high)
    to[unsafe_offset=ME_TO_LOW] = D64_ZERO
    to[unsafe_offset=ME_TO_HIGH] = D64_ZERO
    if a.i3 > 0:
        to[unsafe_offset=ME_TO_LOW] = _apart(rows.unsafe_offset(2 * Int(to[unsafe_offset=ME_FIRST])), front.unsafe_offset(2 * low), 2)
        to[unsafe_offset=ME_TO_HIGH] = _apart(rows.unsafe_offset(2 * Int(to[unsafe_offset=ME_LAST])), front.unsafe_offset(2 * high), 2)


@always_inline
def _astray(gap: D64, sum: D64, n: Int) -> D64:
    """A distance less their mean."""
    return dsub(gap, ddiv(sum, dfrom_int(n - 1)))


@always_inline
def _sign(x: D64) -> D64:
    if dgt(x, D64_ZERO):
        return D64_ONE
    return dneg(D64_ONE) if dlt(x, D64_ZERO) else D64_ZERO


@always_inline
def moo_astray(i: Int, a: QuadArgs, w: WordP):
    """MC_ASTRAY."""
    var off = D64_ZERO
    if w[unsafe_offset=a.i0 + 3 * i] != MOO_UNSET:
        off = _astray(w[unsafe_offset=a.i0 + 3 * i + 1], w[unsafe_offset=a.i2 + MU_GAPS], a.i1)
    w[unsafe_offset=a.i3 + 2 * i] = dabs(off)
    w[unsafe_offset=a.i3 + 2 * i + 1] = _sign(off)


@always_inline
def moo_spread(a: QuadArgs, w: WordP):
    """MC_SPREAD. 0 where every point and the front's ends are one point."""
    var ends = dadd(w[unsafe_offset=a.i0 + ME_TO_LOW], w[unsafe_offset=a.i0 + ME_TO_HIGH])
    var sums = w.unsafe_offset(a.i1)
    var whole = dadd(ends, sums[unsafe_offset=MU_GAPS])
    sums[unsafe_offset=MU_SPREAD] = ddiv(dadd(ends, sums[unsafe_offset=MU_ASTRAY]), whole) if dgt(whole, D64_ZERO) else D64_ZERO


@always_inline
def moo_spread_pull(u: Int, a: QuadArgs, w: WordP):
    """MC_SPREAD_PULL. The gradient in number u = (row, objective): Delta's slope in d_i is (sign_i - mean sign - Delta) over the denominator, in d_f and
    d_l (1 - Delta) over it."""
    var j = u // 2
    var k = u - 2 * j
    var rows = w.unsafe_offset(a.i0)
    var gaps = w.unsafe_offset(a.i2)
    var ends = w.unsafe_offset(a.i3)
    var sums = w.unsafe_offset(a.i5)
    var value = sums[unsafe_offset=MU_SPREAD]
    var whole = dadd(dadd(ends[unsafe_offset=ME_TO_LOW], ends[unsafe_offset=ME_TO_HIGH]), sums[unsafe_offset=MU_GAPS])
    var x = rows[unsafe_offset=u]
    var total = D64_ZERO
    if dgt(whole, D64_ZERO):
        var level = dadd(ddiv(sums[unsafe_offset=MU_SIGNS], dfrom_int(a.i1 - 1)), value)
        for side in range(2):  # the distance to the next row, and the one from the row before
            var other = gaps[unsafe_offset=3 * j + 2 * side]
            if other == MOO_UNSET:
                continue
            var gap = gaps[unsafe_offset=3 * (j if side == 0 else Int(other)) + 1]
            if not dgt(gap, D64_ZERO):
                continue
            var weight = dsub(_sign(_astray(gap, sums[unsafe_offset=MU_GAPS], a.i1)), level)
            total = dfma(weight, ddiv(dsub(x, rows[unsafe_offset=2 * Int(other) + k]), gap), total)
        for side in range(2):  # the distances to the front's ends
            var reach = ends[unsafe_offset=ME_TO_LOW + side]
            if Int(ends[unsafe_offset=ME_FIRST + side]) != j or not dgt(reach, D64_ZERO):
                continue
            var end = w[unsafe_offset=a.i4 + 2 * Int(ends[unsafe_offset=ME_LOW + side]) + k]
            total = dfma(dsub(D64_ONE, value), ddiv(dsub(x, end), reach), total)
        total = ddiv(total, whole)
    w[unsafe_offset=a.i7 + u] = dmul(total, w[unsafe_offset=a.i6])
