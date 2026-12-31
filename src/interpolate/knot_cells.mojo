# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE KNOTS OF A SPLINE WHERE THEY LIE, one a unit (lane w1281). `knot_word` is the one body of the launch IC_KNOTS, which
makes the knots of a spline through data on the device from places that lie there, and of the host lists of
interpolate/spline_run.mojo (`not_a_knot`, `end_knots`, `circle_knots`). The others are what splines on lent knots ask of
them: where a place falls, more knots put in, one B-spline alone, which intervals are empty. No allocation, no state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, deq, dfrom_int, disnan, dle, dlt, dmul, dsub
from decomposition.structured_cells import StPtr
from interpolate.words import IP_RUN, InterpArgs, KNOTS_BETWEEN, KNOTS_ENDS, KNOTS_SITES


@always_inline
def knot_count(n: Int, k: Int, kind: Int) -> Int:
    """How many knots the spline of degree k through n places has."""
    if kind == KNOTS_SITES:
        return n + 1
    return max(n, k + 1) + k + 1 if kind == KNOTS_BETWEEN else n + 2 * k


@always_inline
def _ring_place(x: StPtr, n: Int, k: Int, i: Int) -> D64:
    """Knot i of a period: the place (odd k), or, inside, the middle between it and the one before (even k)."""
    if k % 2 == 1 or i == 0 or i == n - 1:
        return x[unsafe_offset=i]
    return dsub(x[unsafe_offset=i], dmul(dsub(x[unsafe_offset=i], x[unsafe_offset=i - 1]), D64_HALF))


@always_inline
def knot_word(x: StPtr, low: D64, high: D64, n: Int, k: Int, kind: Int, i: Int) -> D64:
    """Knot i. KNOTS_BETWEEN: the places (odd k) or their middles (even k) without the first and last few, and the ends low
    and high k + 1 times. KNOTS_ENDS: every place, the first and the last k times more. KNOTS_RING: a period's, and k more a
    side, a period away from the ones at the other end, each a step from the one beside it. KNOTS_SITES (degree 0): low, the
    places after the first, high."""
    if kind == KNOTS_SITES:
        return low if i == 0 else (high if i >= n else x[unsafe_offset=min(i, n - 1)])
    if kind == KNOTS_BETWEEN:
        if i <= k:
            return low
        if i >= max(n, k + 1):
            return high
        if k % 2 == 1:
            return x[unsafe_offset=i - (k + 1) // 2]
        var j = i - k // 2 - 1
        return dmul(dadd(x[unsafe_offset=j], x[unsafe_offset=j + 1]), D64_HALF)
    if kind == KNOTS_ENDS:
        return x[unsafe_offset=min(max(i - k, 0), n - 1)]
    var made = _ring_place(x, n, k, min(max(i - k, 0), n - 1))
    for step in range(k - i):  # small-loop(the knots before the first place: at most k)
        var back = n - 2 - step % (n - 1)
        made = dsub(made, dsub(_ring_place(x, n, k, back + 1), _ring_place(x, n, k, back)))
    for step in range(i - n - k + 1):  # small-loop(the knots after the last place: at most k)
        var on = step % (n - 1)
        made = dadd(made, dsub(_ring_place(x, n, k, on + 1), _ring_place(x, n, k, on)))
    return made


@always_inline
def ic_knots(u: Int, a: InterpArgs, w: StPtr):
    """i0 the places, i1 the knots, i2 and i3 the words low and high, i4 n, i5 k, i6 the kind."""
    w[unsafe_offset=a.i1 + u] = knot_word(w.unsafe_offset(a.i0), w[unsafe_offset=a.i2], w[unsafe_offset=a.i3], a.i4, a.i5, a.i6, u)


@always_inline
def ic_knot_find(u: Int, a: InterpArgs, w: StPtr):
    """Unit 0: how many of the i4 ascending knots at i0 lie below the word i1; unit 1: how many are not above it. A float64
    count at i2 + u, by halves."""
    var x = w[unsafe_offset=a.i1]
    var low = 0
    var high = a.i4
    while low < high:  # small-loop(log2 of the knots)
        var middle = (low + high) // 2
        var t = w[unsafe_offset=a.i0 + middle]
        if dlt(t, x) or (u == 1 and dle(t, x)):
            low = middle + 1
        else:
            high = middle
    w[unsafe_offset=a.i2 + u] = dfrom_int(low)


@always_inline
def ic_knot_put(u: Int, a: InterpArgs, w: StPtr):
    """Knot u, at i1, of the knots at i0 after the word i2 was put in i5 times behind the first i4 of them."""
    if u < a.i4:
        w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + u]
    elif u < a.i4 + a.i5:
        w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i2]
    else:
        w[unsafe_offset=a.i1 + u] = w[unsafe_offset=a.i0 + u - a.i5]


@always_inline
def ic_element(u: Int, a: InterpArgs, w: StPtr):
    """The one B-spline of degree i5 over the i4 knots at i0, as a spline: knot u at i1, the i5 more at each end one unit away,
    and coefficient u at i2, its own alone 1."""
    var j = u - a.i5
    var t = w[unsafe_offset=a.i0 + min(max(j, 0), a.i4 - 1)]
    if j < 0:
        t = dsub(t, D64_ONE)
    elif j >= a.i4:
        t = dadd(t, D64_ONE)
    w[unsafe_offset=a.i1 + u] = t
    w[unsafe_offset=a.i2 + u] = D64_ONE if j == 0 else D64_ZERO


@always_inline
def ends_part(first: D64, last: D64, start: D64, end: D64, turns: D64, periodic: Bool) -> D64:
    """The integral between two places from the antiderivative there, `first` and `last`; periodic: and `turns` whole periods,
    whose ends have `start` and `end`."""
    var part = dsub(last, first)
    return dadd(part, dmul(turns, dsub(end, start))) if periodic else part


@always_inline
def ic_ends_part(u: Int, a: InterpArgs, w: StPtr):
    """Curve u's integral at i1 + u; the antiderivative at the ends, i4 curves an end, at i0; i2 the word `turns`, i3 whether
    there are a period's ends too."""
    var at = w.unsafe_offset(a.i0 + u)
    var periodic = a.i3 != 0
    w[unsafe_offset=a.i1 + u] = ends_part(at[unsafe_offset=0], at[unsafe_offset=a.i4], at[unsafe_offset=2 * a.i4] if periodic else D64_ZERO,
                                          at[unsafe_offset=3 * a.i4] if periodic else D64_ZERO, w[unsafe_offset=a.i2], periodic)


@always_inline
def ic_filled(u: Int, a: InterpArgs, w: StPtr):
    """How many of the i4 words of row u at i0 stand before the NaN that fill its end, a float64 count at i1 + u."""
    var length = a.i4
    while length > 0 and disnan(w[unsafe_offset=a.i0 + u * a.i4 + length - 1]):  # small-loop(the filling)
        length -= 1
    w[unsafe_offset=a.i1 + u] = dfrom_int(length)


# ---- Schoenberg and Whitney's condition where the sites, the weights and the knots lie (interpolate/spline_run.mojo
# `sites_there`): the B-splines in their order each take the first site of a weight above 0 that they hold and none before them
# took. Counted among the sites of such a weight, B-spline j takes number max(the one before it took + 1, A), A the first it
# holds, so the most of A - l over l <= j, plus j; it must hold that one. The sums and the greatest numbers so far go by runs of
# IP_RUN, a run a unit, and over the runs by doublings of the reach: whole numbers, so in any order the same.


@always_inline
def ic_sites_heavy(u: Int, a: InterpArgs, w: StPtr):
    """At i1 + u how many of run u - 1, of IP_RUN, of the i4 weights at i0 are above 0, a whole number; 0 for unit 0. Summed up to each
    unit (IC_SITES_REACH): how many stand before each run, and behind the last all of them."""
    var count = 0
    if u > 0:
        for i in range((u - 1) * IP_RUN, min(u * IP_RUN, a.i4)):  # the run's weights
            count += 1 if dlt(D64_ZERO, w[unsafe_offset=a.i0 + i]) else 0
    w[unsafe_offset=a.i1 + u] = UInt64(count)


@always_inline
def ic_sites_reach(u: Int, a: InterpArgs, w: StPtr):
    """One doubling: word u at i0 joined with the one i4 before it, at i1; i5 0: added up, 1: the greater one. After the reaches 1, 2,
    4 .. each word stands for all up to it."""
    var own = w[unsafe_offset=a.i0 + u]
    if u >= a.i4:
        var before = w[unsafe_offset=a.i0 + u - a.i4]
        own = max(own, before) if a.i5 != 0 else own + before
    w[unsafe_offset=a.i1 + u] = own


@always_inline
def _heavy_before(a: InterpArgs, w: StPtr, site: Int) -> Int:
    """How many of the sites before `site` have a weight above 0."""
    var run = site // IP_RUN
    var count = Int(w[unsafe_offset=a.i3 + run])
    for i in range(run * IP_RUN, site):  # less than a run
        count += 1 if dlt(D64_ZERO, w[unsafe_offset=a.i1 + i]) else 0
    return count


@always_inline
def _sites_below(a: InterpArgs, w: StPtr, x: D64, too: Bool) -> Int:
    """How many of the ascending sites lie below x (too: or at it), by halves."""
    var low = 0
    var high = a.i4
    while low < high:  # small-loop(log2 of the sites)
        var middle = (low + high) // 2
        var site = w[unsafe_offset=a.i0 + middle]
        if dlt(site, x) or (too and dle(site, x)):
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def ic_sites_own(j: Int, a: InterpArgs, w: StPtr):
    """B-spline j of i6 of degree i5 over the knots at i2; i0 the i4 sites, i1 their weights, i3 the counts before each run. At
    i7 + 2 j the number of the first site it holds and of the one after the last, among those of a weight above 0, each with
    i6 - j added; 0 for the second where it holds none. It is not 0 at a site strictly between its knots, at its first knot where
    that is k + 1 times there, and at its last where that is the end of the knots' interval (`_holds`)."""
    var k = a.i5
    var left = w[unsafe_offset=a.i2 + j]
    var right = w[unsafe_offset=a.i2 + j + k + 1]
    var first = _sites_below(a, w, left, not deq(w[unsafe_offset=a.i2 + j + k], left))
    var end = _sites_below(a, w, right, deq(right, w[unsafe_offset=a.i2 + a.i6]) and deq(w[unsafe_offset=a.i2 + j + 1], right))
    w[unsafe_offset=a.i7 + 2 * j] = UInt64(_heavy_before(a, w, first) + a.i6 - j)
    w[unsafe_offset=a.i7 + 2 * j + 1] = UInt64(_heavy_before(a, w, end) + a.i6 - j) if dlt(left, right) else UInt64(0)


@always_inline
def ic_sites_most(u: Int, a: InterpArgs, w: StPtr):
    """At i1 + u the greatest first number (`ic_sites_own`) of run u - 1, of IP_RUN, of the i4 B-splines at i0; 0 for unit 0."""
    var most = UInt64(0)
    if u > 0:
        for j in range((u - 1) * IP_RUN, min(u * IP_RUN, a.i4)):  # the run's B-splines
            most = max(most, w[unsafe_offset=a.i0 + 2 * j])
    w[unsafe_offset=a.i1 + u] = most


@always_inline
def ic_sites_determine(u: Int, a: InterpArgs, w: StPtr):
    """1.0 at i1 + u where each B-spline of run u, of IP_RUN, of the i4 whose numbers stand at i0 has a site of its own, else 0; i2 the
    greatest first number before each run."""
    var most = w[unsafe_offset=a.i2 + u]
    var held = True
    for j in range(u * IP_RUN, min((u + 1) * IP_RUN, a.i4)):  # the run's B-splines, in order
        most = max(most, w[unsafe_offset=a.i0 + 2 * j])
        if most >= w[unsafe_offset=a.i0 + 2 * j + 1]:
            held = False
            break
    w[unsafe_offset=a.i1 + u] = D64_ONE if held else D64_ZERO


@always_inline
def ic_gap_key(u: Int, a: InterpArgs, w: StPtr):
    """0 at i1 + u where the interval from knot u to the next one lies in the spline's own (u from i5 on) and is not empty,
    else 1; the knots at i0."""
    var holds = u >= a.i5 and dlt(w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i0 + u + 1])
    w[unsafe_offset=a.i1 + u] = D64_ZERO if holds else D64_ONE
