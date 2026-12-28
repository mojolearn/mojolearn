# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE PROJECTION OF A NESTED CORRELATION THAT HAS NO FACTOR, ONE UNIT A THREAD (lane w1054, 2026-12-28): the bodies of
mixedmodels/gee_nested.mojo `_project`, over the host's cores and as kernels. A step skips the groups that have a factor.

WHAT IT GIVES (statsmodels' `cov_nearest`; the group's correlation R, the threshold t):
  'clipped'  R's eigenvalues below t raised to t, V max(l, t) V', then its rows and columns divided by the roots of its
             diagonal, which is 1 again.
  'nearest'  the nearest correlation matrix whose eigenvalues are at least t: N. J. Higham, "Computing the nearest
             correlation matrix - a problem from finance", IMA Journal of Numerical Analysis 22 (2002), 329-343: the
             same raising and the unit diagonal in turn, the raising with Dykstra's correction D. At most 100 m turns, as
             there; a group ends before them when a turn moves none of its elements by more than 2^-48.

THE EIGENVALUES are cyclic Jacobi's with the pairs of a round disjoint (R. P. Brent and F. T. Luk, SIAM Journal on
Scientific and Statistical Computing 6 (1985), 69-84), on one symmetric matrix A <- J' A J and V <- V J: a round takes the
rotations from A (NP_TURNS, a thread a pair), then A J and V J (NP_ACROSS, a thread a row), then J' (A J) (NP_DOWN, a
thread a column). A pair whose element is within m 2^-50 is left alone, and a sweep that turns no pair is the last. Every
element's order is stated by the rounds, so no launch or batch moves a bit.

THE WORKSPACE is four times the batch's (`hold` words each, a group at its block's place in each): A, V, X (the
correlation the next try takes) and D. Past the m m words of a group in V stands whether its last turn moved it; past
those in A, the rotations of a round (c, s a pair), then the roots of X's diagonal.
"""
from core.d64_words import D64, D64_ZERO, D64_ONE, D64_TWO, dadd, dsub, dmul, ddiv, dgt, dabs, dmax, dsqrt, dfrom_int
from mixedmodels.gee_words import WP, SP
from mixedmodels.gee_general_words import ggw_shared
from mixedmodels.gee_nested_words import NestedSpot, ns_row, NS_OPEN

#: a sweep's rounds are at most the largest group's rows; far fewer sweeps than these are taken
comptime NP_SWEEPS = 30
#: statsmodels' `n_fact` of corr_nearest
comptime NP_TURNS_A_ROW = 100

comptime NP_LOAD = 0  # a row: the correlation as estimated into X (the first try), D to 0
comptime NP_START = 1  # a row: A = X - D, V = I
comptime NP_QUIET = 2  # one unit: the flag to 0
comptime NP_TURNS = 3  # a pair: its rotation
comptime NP_ACROSS = 4  # a row of A and of V
comptime NP_DOWN = 5  # a column of A
comptime NP_RAISE = 6  # an element of V max(l, t) V'
comptime NP_JUDGE = 7  # a group ('nearest'): whether it takes another turn
comptime NP_ROOTS = 8  # a row ('clipped'): the root of its diagonal element
comptime NP_UNIT = 9  # a row ('clipped'): divided by them
comptime NP_OPEN = 10  # a group: open for the next try
comptime NP_BACK = 11  # a row of the workspace's correlation: X's
comptime NP_IDENTITY = 12  # a row of it: the identity's

#: a group's state here beside the NS_* ones: its turns are over
comptime NP_NEAR = Int64(3)

comptime NP_HUNDREDTH = UInt64(0x3F847AE147AE147B)  # 0.01
comptime NP_SMALL = UInt64(0x3CD0000000000000)  # 2^-50
comptime NP_STILL = UInt64(0x3CF0000000000000)  # 2^-48


@always_inline
def _threshold(tries: Int) -> D64:
    """statsmodels' threshold: 0.01, doubled a try."""
    var t = NP_HUNDREDTH
    for _ in range(tries):  # small-loop(the tries)
        t = dmul(D64_TWO, t)
    return t


@always_inline
def _seats(m: Int) -> Int:
    """The rows of a round's table: m, or one more that sits its partner out."""
    return m + m % 2


@always_inline
def _pair(t: Int, round: Int, m: Int, mut low: Int, mut high: Int) -> Bool:
    """Pair t of a round (the circle method: the last seat stays, the others move on by one). False: it has one row only."""
    var ring = _seats(m) - 1
    var a = ring
    var b = round
    if t > 0:
        a = (round + t) % ring
        b = (round - t + ring) % ring
    low = min(a, b)
    high = max(a, b)
    return high < m


@always_inline
def np_turn(row: NestedSpot, round: Int, pw: WP, flag: SP):
    """NP_TURNS: the rotation that makes A's element of a pair 0 (the smaller of the two)."""
    var m = row.m
    if row.i >= _seats(m) // 2 or round >= _seats(m) - 1:
        return
    var low = 0
    var high = 0
    var c = D64_ONE
    var s = D64_ZERO
    if _pair(row.i, round, m, low, high):
        var off = pw[unsafe_offset=row.at + low * m + high]
        if dgt(dabs(off), dmul(dfrom_int(m), NP_SMALL)):
            var th = ddiv(dsub(pw[unsafe_offset=row.at + high * m + high], pw[unsafe_offset=row.at + low * m + low]),
                          dmul(D64_TWO, off))
            var t = ddiv(D64_ONE, dadd(dabs(th), dsqrt(dadd(dmul(th, th), D64_ONE))))
            if dgt(D64_ZERO, th):
                t = dsub(D64_ZERO, t)
            c = ddiv(D64_ONE, dsqrt(dadd(dmul(t, t), D64_ONE)))
            s = dmul(t, c)
            flag[unsafe_offset=0] = 1
    var to = row.at + m * m + 2 * row.i
    pw[unsafe_offset=to] = c
    pw[unsafe_offset=to + 1] = s


@always_inline
def _rotate(pw: WP, x: Int, y: Int, c: D64, s: D64):
    var a = pw[unsafe_offset=x]
    var b = pw[unsafe_offset=y]
    pw[unsafe_offset=x] = dsub(dmul(c, a), dmul(s, b))
    pw[unsafe_offset=y] = dadd(dmul(s, a), dmul(c, b))


@always_inline
def np_rotations[DOWN: Bool](row: NestedSpot, round: Int, hold: Int, pw: WP):
    """NP_ACROSS: the round's rotations on row i of A and of V. NP_DOWN: on column i of A."""
    var m = row.m
    if round >= _seats(m) - 1:
        return
    var low = 0
    var high = 0
    for t in range(_seats(m) // 2):  # the round's pairs
        var at = row.at + m * m + 2 * t
        var s = pw[unsafe_offset=at + 1]
        if s == D64_ZERO or not _pair(t, round, m, low, high):
            continue
        var c = pw[unsafe_offset=at]
        comptime if DOWN:
            _rotate(pw, row.at + low * m + row.i, row.at + high * m + row.i, c, s)
        else:
            var a = row.at + row.i * m
            _rotate(pw, a + low, a + high, c, s)
            _rotate(pw, hold + a + low, hold + a + high, c, s)


@always_inline
def np_raise(row: NestedSpot, j: Int, tries: Int, nearest: Bool, hold: Int, pw: WP):
    """NP_RAISE: element (i, j) of V max(l, t) V' into X, l on A's diagonal; 'nearest': D, and X's diagonal to 1 where an
    eigenvalue was raised."""
    var m = row.m
    if j >= m:
        return
    var t = _threshold(tries)
    var a = hold + row.at + max(row.i, j) * m  # both triangles by the same products
    var b = hold + row.at + min(row.i, j) * m
    var v = D64_ZERO
    var raised = False
    for k in range(m):  # the eigenvalues
        var l = pw[unsafe_offset=row.at + k * m + k]
        raised = raised or dgt(t, l)
        v = dadd(v, dmul(dmul(pw[unsafe_offset=a + k], dmax(l, t)), pw[unsafe_offset=b + k]))
    var x = 2 * hold + row.at + row.i * m + j
    if not nearest:
        pw[unsafe_offset=x] = v
        return
    var d = x + hold
    var before = pw[unsafe_offset=x]
    pw[unsafe_offset=d] = dsub(v, dsub(before, pw[unsafe_offset=d]))
    if raised and row.i == j:
        v = D64_ONE
    pw[unsafe_offset=x] = v
    if raised and dgt(dabs(dsub(v, before)), NP_STILL):
        pw[unsafe_offset=hold + row.at + m * m] = D64_ONE


@always_inline
def np_row[STEP: Int](row: NestedSpot, nearest: Bool, tries: Int, levels: Int, nest: WP, dep: WP, hold: Int, pw: WP, ws: WP):
    """The steps that write row i of a group's matrices."""
    var m = row.m
    var i = row.i
    var a = row.at + i * m
    var x = 2 * hold + a
    comptime if STEP == NP_LOAD:
        for j in range(m):  # the group's rows
            if tries == 0:
                pw[unsafe_offset=x + j] = D64_ONE if i == j else dep[unsafe_offset=ggw_shared(
                    nest, levels, row.first + max(i, j), row.first + min(i, j))]
            if nearest:
                pw[unsafe_offset=x + hold + j] = D64_ZERO
    elif STEP == NP_START:
        if i == 0:
            pw[unsafe_offset=hold + row.at + m * m] = D64_ZERO
        for j in range(m):  # the group's rows
            var v = pw[unsafe_offset=x + j]
            pw[unsafe_offset=a + j] = dsub(v, pw[unsafe_offset=x + hold + j]) if nearest else v
            pw[unsafe_offset=hold + a + j] = D64_ONE if i == j else D64_ZERO
    elif STEP == NP_ROOTS:
        pw[unsafe_offset=row.at + m * m + i] = dsqrt(pw[unsafe_offset=x + i])
    elif STEP == NP_UNIT:
        var roots = row.at + m * m
        for j in range(m):  # the group's rows
            pw[unsafe_offset=x + j] = D64_ONE if i == j else ddiv(
                ddiv(pw[unsafe_offset=x + j], pw[unsafe_offset=roots + min(i, j)]), pw[unsafe_offset=roots + max(i, j)])
    else:
        for j in range(i + 1):  # the group's rows up to this one
            var one = D64_ONE if i == j else D64_ZERO
            ws[unsafe_offset=a + j] = pw[unsafe_offset=x + j] if STEP == NP_BACK else one


@always_inline
def np_unit[STEP: Int](unit: Int, base: Int, slots: Int, k0: Int, tries: Int, nearest: Bool, groups: Int, levels: Int,
                       nest: WP, starts: SP, dep: WP, tab: SP, hold: Int, pw: WP, ws: WP, status: SP, flag: SP):
    """Unit `unit` of a step (the table above). k0: a sweep's round (NP_TURNS, NP_ACROSS, NP_DOWN), the largest group's
    rows (NP_RAISE), the turns taken before this one (NP_JUDGE)."""
    comptime if STEP == NP_QUIET:
        flag[unsafe_offset=0] = 0
    elif STEP == NP_JUDGE or STEP == NP_OPEN:
        var spot = NestedSpot(base + unit, 0, starts, tab, groups)
        var state = status[unsafe_offset=spot.slot]
        comptime if STEP == NP_OPEN:
            if state == NP_NEAR:
                status[unsafe_offset=spot.slot] = NS_OPEN
        else:
            if state != NS_OPEN:
                return
            var m = spot.m
            if pw[unsafe_offset=hold + spot.at + m * m] == D64_ZERO or k0 + 1 >= NP_TURNS_A_ROW * m:
                status[unsafe_offset=spot.slot] = NP_NEAR
            else:
                flag[unsafe_offset=0] = 1
    else:
        var row = ns_row(unit // k0 if STEP == NP_RAISE else unit, base, slots, starts, tab, groups)
        if row.i >= row.m or status[unsafe_offset=row.slot] != NS_OPEN:
            return
        comptime if STEP == NP_TURNS:
            np_turn(row, k0, pw, flag)
        elif STEP == NP_ACROSS or STEP == NP_DOWN:
            np_rotations[STEP == NP_DOWN](row, k0, hold, pw)
        elif STEP == NP_RAISE:
            np_raise(row, unit % k0, tries, nearest, hold, pw)
        else:
            np_row[STEP](row, nearest, tries, levels, nest, dep, hold, pw, ws)
