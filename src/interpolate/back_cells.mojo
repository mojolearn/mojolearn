# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""INTERPOLANTS TRANSPOSED AND DIFFERENTIATED (lane w992, 2026-12-28): what numbers at the points send back to the values of one
polynomial (the barycentric formula) and to the data of a radial basis interpolant, that interpolant's derivatives, and the
corners and weights of a place in a simplex. Each function is one unit of a launch (interpolate/words.mojo IC_*), called by
interpolate/cells.mojo `interp_cell` on the host and in a kernel.

REAL MAPS. Every weight here is real, so the gradient of complex values in PyTorch's convention (dL / d re + i dL / d im, the
conjugate Wirtinger derivative) is the same map of the gradient's two parts, each by itself: no weight is conjugated.

A SUM OVER THE POINTS is made in runs of IP_RUN of them, a unit each, and the runs' parts are added in order (IC_BACK_MEET): the
same additions on every column. Float64 words; no allocation, no state."""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import (
    D64, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dexp, dfrom_int, dgt, dlog, dlt, dmul, dneg, dsqrt, dsub,
)
from decomposition.structured_cells import StPtr
from interpolate.field_cells import _far, _member, _monomial, _radial
from interpolate.words import (
    FACET_AXES, IP_BLOCK, IP_RUN, InterpArgs, RBF_CUBIC, RBF_EXP, RBF_INVERSE_MULTIQUADRIC, RBF_INVERSE_QUADRATIC, RBF_LINEAR,
    RBF_LOG, RBF_QUINTIC, ip_blocks,
)
from x_decomp.cells import I32Ptr

comptime _THREE = UInt64(0x4008000000000000)
comptime _FIVE = UInt64(0x4014000000000000)


# ---------------------------------------------------------------- one polynomial, transposed


@always_inline
def ic_back_over(q: Int, a: InterpArgs, w: StPtr):
    """IC_BACK_OVER. Of point q of those at i2, two words at i3 + 2 q: the sum of the weights (i5) over its distances to the i4
    nodes at i0, and 1 + the node it stands on (an integer), 0 for none. The sum in IC_BARY's order."""
    var x = w[unsafe_offset=a.i2 + q]
    var total = D64_ZERO
    var hit = 0
    for j in range(a.i4):  # the nodes
        var gap = dsub(x, w[unsafe_offset=a.i0 + j])
        if deq(gap, D64_ZERO):
            hit = j + 1
        else:
            total = dadd(total, ddiv(w[unsafe_offset=a.i5 + j], gap))
    w[unsafe_offset=a.i3 + 2 * q] = total
    w[unsafe_offset=a.i3 + 2 * q + 1] = UInt64(hit)


@always_inline
def ic_back_share(u: Int, a: InterpArgs, w: StPtr):
    """IC_BACK_SHARE. Unit r (A n B) + k, at i11 + u: what the points of run r (IP_RUN of the i10) send back to word k of the
    values (A, n, B), node i's: the sum of g times the node's share of the formula there. i1 the numbers g at the points (A, Q,
    B), i3 IC_BACK_OVER's words; i0 the nodes, i5 their weights, i2 the points, i4 n, i8 A, i9 B."""
    var size = a.i8 * a.i4 * a.i9
    var r = u // size
    var k = u - r * size
    var row = k // a.i9
    var after = k - row * a.i9
    var before = row // a.i4
    var i = row - before * a.i4
    var node = w[unsafe_offset=a.i0 + i]
    var weight = w[unsafe_offset=a.i5 + i]
    var g = w.unsafe_offset(a.i1).unsafe_offset(before * a.i10 * a.i9).unsafe_offset(after)
    var sum = D64_ZERO
    for q in range(r * IP_RUN, min((r + 1) * IP_RUN, a.i10)):  # the run's points
        var hit = Int(w[unsafe_offset=a.i3 + 2 * q + 1])
        var own = g[unsafe_offset=q * a.i9]
        if hit == i + 1:
            sum = dadd(sum, own)
        elif hit == 0:
            var share = ddiv(ddiv(weight, dsub(w[unsafe_offset=a.i2 + q], node)), w[unsafe_offset=a.i3 + 2 * q])
            sum = dadd(sum, dmul(own, share))
    w[unsafe_offset=a.i11 + u] = sum


@always_inline
def ic_back_meet(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_BACK_MEET. Word u of the i5 of each of i4 parts, one behind the other from i0 on, added up in order: at i1 + u, or
    (i6 1) word u of y, the systems' lines."""
    var sum = D64_ZERO
    for r in range(a.i4):  # the runs, in order
        sum = dadd(sum, w[unsafe_offset=a.i0 + r * a.i5 + u])
    if a.i6 != 0:
        y[unsafe_offset=u] = sum
    else:
        w[unsafe_offset=a.i1 + u] = dcanon(sum)


# ---------------------------------------------------------------- radial basis functions


@always_inline
def _basis[CLASS: Int](i: Int, x: StPtr, a: InterpArgs, w: StPtr, member: Int, frame: StPtr) -> D64:
    """Row i of a system at the point x: the kernel to data point `member` (i below i4), or monomial i - i4. IC_RBF_AT's words."""
    var d = a.i5
    if i < a.i4:
        return _radial[CLASS](a.i7, _far(x, w.unsafe_offset(a.i0).unsafe_offset(member * d), d, w[unsafe_offset=a.i8]))
    return _monomial(x, w.unsafe_offset(a.i1).unsafe_offset((i - a.i4) * d), frame, d)


@always_inline
def _radial_rate[CLASS: Int](kind: Int, s2: D64) -> D64:
    """Twice the derivative of `_radial` in s2. The kernels -r, s^2 log s have none, or no finite one, at 0, where the
    distance's own derivative is 0: 0 there."""
    comptime if CLASS == RBF_LOG:
        return D64_ZERO if deq(s2, D64_ZERO) else dadd(dlog(s2), D64_ONE)
    elif CLASS == RBF_EXP:
        return dneg(dmul(D64_TWO, dexp(dneg(s2))))
    else:
        if kind == RBF_LINEAR:
            return D64_ZERO if deq(s2, D64_ZERO) else dneg(ddiv(D64_ONE, dsqrt(s2)))
        if kind == RBF_CUBIC:
            return dmul(_THREE, dsqrt(s2))
        if kind == RBF_QUINTIC:
            return dneg(dmul(_FIVE, dmul(s2, dsqrt(s2))))
        var under = dadd(D64_ONE, s2)
        if kind == RBF_INVERSE_QUADRATIC:
            return dneg(ddiv(D64_TWO, dmul(under, under)))
        var root = dsqrt(under)
        return dneg(ddiv(D64_ONE, dmul(root, under))) if kind == RBF_INVERSE_MULTIQUADRIC else dneg(ddiv(D64_ONE, root))


@always_inline
def _monomial_rate(x: StPtr, powers: StPtr, frame: StPtr, d: Int, e: Int) -> D64:
    """The derivative of `_monomial` along coordinate e."""
    var power = Int(powers[unsafe_offset=e])
    if power == 0:
        return D64_ZERO
    var product = ddiv(dfrom_int(power), frame[unsafe_offset=d + e])
    for k in range(d):
        var z = ddiv(dsub(x[unsafe_offset=k], frame[unsafe_offset=k]), frame[unsafe_offset=d + k])
        for _ in range(Int(powers[unsafe_offset=k]) - (1 if k == e else 0)):
            product = dmul(product, z)
    return product


@always_inline
def ic_rbf_slope[CLASS: Int](u: Int, a: InterpArgs, w: StPtr, y: StPtr, mp: I32Ptr):
    """IC_RBF_SLOPE. IC_RBF_AT's words: the derivatives of its values at point q along coordinate e, unit (q D + e) blocks + b, at
    i11, (Q, V, D)."""
    var blocks = ip_blocks(a.i10)
    var row = u // blocks
    var from_v = (u - row * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var d = a.i5
    var q = row // d
    var e = row - q * d
    var m = a.i4
    var order = m + a.i6
    var g = q if a.i9 != 0 else 0
    var x = w.unsafe_offset(a.i3).unsafe_offset(q * d)
    var frame = w.unsafe_offset(a.i2).unsafe_offset(2 * d * g)
    var lines = y.unsafe_offset((g * a.i10 + from_v) * order)
    var scale2 = w[unsafe_offset=a.i8]
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    for i in range(order):  # the kernels, then the monomials
        var value: D64
        if i < m:
            var p = w.unsafe_offset(a.i0).unsafe_offset(_member(a, mp, g, i) * d)
            var gap = dmul(scale2, dsub(x[unsafe_offset=e], p[unsafe_offset=e]))
            value = dmul(_radial_rate[CLASS](a.i7, _far(x, p, d, scale2)), gap)
        else:
            value = _monomial_rate(x, w.unsafe_offset(a.i1).unsafe_offset((i - m) * d), frame, d, e)
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(value, lines[unsafe_offset=v * order + i]))
    for v in range(count):
        w[unsafe_offset=a.i11 + (q * a.i10 + from_v + v) * d + e] = dcanon(sums[v])


@always_inline
def ic_rbf_pull[CLASS: Int](u: Int, a: InterpArgs, w: StPtr):
    """IC_RBF_PULL. Unit (r N + i) blocks + b: the sums over the points of run r (IP_RUN of the i9 at i3) of row i of the one
    system at the point times the numbers there (i12, (Q, V)), of the block's curves: word i of line v of part r, the parts (V, N)
    at i11. The other words IC_RBF_AT's."""
    var order = a.i4 + a.i6
    var blocks = ip_blocks(a.i10)
    var row = u // blocks
    var from_v = (u - row * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var r = row // order
    var i = row - r * order
    var frame = w.unsafe_offset(a.i2)
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    for q in range(r * IP_RUN, min((r + 1) * IP_RUN, a.i9)):  # the run's points
        var value = _basis[CLASS](i, w.unsafe_offset(a.i3).unsafe_offset(q * a.i5), a, w, i, frame)
        var g = w.unsafe_offset(a.i12).unsafe_offset(q * a.i10 + from_v)
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(value, g[unsafe_offset=v]))
    for v in range(count):
        w[unsafe_offset=a.i11 + (r * a.i10 + from_v + v) * order + i] = sums[v]


@always_inline
def ic_rbf_reach[CLASS: Int](u: Int, a: InterpArgs, w: StPtr, y: StPtr, mp: I32Ptr):
    """IC_RBF_REACH. Unit g N + i, word u of y: row i of system g at its own point g (i3). IC_RBF_AT's words, i9 1."""
    var order = a.i4 + a.i6
    var g = u // order
    var i = u - g * order
    var member = _member(a, mp, g, i) if i < a.i4 else 0
    y[unsafe_offset=u] = _basis[CLASS](i, w.unsafe_offset(a.i3).unsafe_offset(g * a.i5), a, w, member,
                                       w.unsafe_offset(a.i2).unsafe_offset(2 * a.i5 * g))


@always_inline
def ic_rbf_keep(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_RBF_KEEP. The first i4 of the i5 words of each line of y, to i1: i6 0 a line behind the other; 1 word j of line v of the
    i10 at j V + v."""
    var line = u // a.i4
    var j = u - line * a.i4
    if a.i6 != 0:
        w[unsafe_offset=a.i1 + j * a.i10 + line] = dcanon(y[unsafe_offset=line * a.i5 + j])
    else:
        w[unsafe_offset=a.i1 + u] = y[unsafe_offset=line * a.i5 + j]


# ---------------------------------------------------------------- neighbourhoods, transposed: the members by data point


@always_inline
def ic_member_key(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_MEMBER_KEY. Place u's number as a float64 word, at i0 + u."""
    w[unsafe_offset=a.i0 + u] = dfrom_int(Int(mp[unsafe_offset=u]))


@always_inline
def _member_part(t: Int, v: Int, a: InterpArgs, w: StPtr, mp: I32Ptr) -> D64:
    """What member mp[t] of the neighbourhoods, member j of point q's i4, sends back: its word at i1 times number (q, v) at i2."""
    var s = Int(mp[unsafe_offset=t])
    return dmul(w[unsafe_offset=a.i1 + s], w[unsafe_offset=a.i2 + s // a.i4 * a.i10 + v])


@always_inline
def ic_pull_run(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_PULL_RUN. Unit r V + v, at i3 + u: the sum of `_member_part` over run r (IP_RUN of the i5 members, by data point)."""
    var r = u // a.i10
    var v = u - r * a.i10
    var sum = D64_ZERO
    for t in range(r * IP_RUN, min((r + 1) * IP_RUN, a.i5)):  # the run's members
        sum = dadd(sum, _member_part(t, v, a, w, mp))
    w[unsafe_offset=a.i3 + u] = sum


@always_inline
def _first_of(keys: StPtr, count: Int, key: D64) -> Int:
    """The first of `count` ascending words that is not below key."""
    var low = 0
    var high = count
    while low < high:
        var middle = (low + high) // 2
        if dlt(keys[unsafe_offset=middle], key):
            low = middle + 1
        else:
            high = middle
    return low


@always_inline
def ic_pull_at(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_PULL_AT. Unit i V + v, at i6 + u: the sum of `_member_part` over data point i's members, those whose sorted key (i0) is
    i: the members before the first whole run, the whole runs' sums (i3), the members behind the last."""
    var i = u // a.i10
    var v = u - i * a.i10
    var keys = w.unsafe_offset(a.i0)
    var t = _first_of(keys, a.i5, dfrom_int(i))
    var end = _first_of(keys, a.i5, dfrom_int(i + 1))
    var sum = D64_ZERO
    while t < end:
        if t % IP_RUN == 0 and t + IP_RUN <= end:
            sum = dadd(sum, w[unsafe_offset=a.i3 + t // IP_RUN * a.i10 + v])
            t += IP_RUN
        else:
            sum = dadd(sum, _member_part(t, v, a, w, mp))
            t += 1
    w[unsafe_offset=a.i6 + u] = dcanon(sum)


# ---------------------------------------------------------------- a place in a simplex


@always_inline
def ic_corners(u: Int, a: InterpArgs, w: StPtr):
    """IC_CORNERS. Unit q (D + 1) + k of the places at i0 (IC_MIX's words, i4 = D + 1 corners): the row of corner k as an int64
    word at i1 + u, -1 where the point has no place, and its weight at i2 + u, then 0."""
    var q = u // a.i4
    var k = u - q * a.i4
    var place = w.unsafe_offset(a.i0).unsafe_offset(q * (1 + 2 * a.i4))
    var there = place[unsafe_offset=0] != UInt64(0)
    w[unsafe_offset=a.i1 + u] = place[unsafe_offset=1 + k] if there else UInt64(0xFFFFFFFFFFFFFFFF)
    w[unsafe_offset=a.i2 + u] = dcanon(place[unsafe_offset=1 + a.i4 + k]) if there else D64_ZERO


@always_inline
def ic_corner_slope(q: Int, a: InterpArgs, w: StPtr):
    """IC_CORNER_SLOPE. The derivatives of point q's weights along the D = i5 coordinates, (D + 1, D) words at i2 + q D (D + 1), 0
    where it has no place. i0 the places as IC_CORNERS', i1 the points as given.

    With the edges E, row k the corner k + 1 less corner 0, x less corner 0 is the transpose of E times the weights of the corners
    from 1 on: their derivatives are the rows of the transposed inverse of E, corner 0's the opposite of their sum. E is inverted
    by elimination with the largest pivot of a column."""
    var d = a.i5
    var corners = d + 1
    var place = w.unsafe_offset(a.i0).unsafe_offset(q * (1 + 2 * corners))
    var dst = w.unsafe_offset(a.i2).unsafe_offset(q * d * corners)
    if place[unsafe_offset=0] == UInt64(0):
        for k in range(d * corners):
            dst[unsafe_offset=k] = D64_ZERO
        return
    var edges = Array[UInt64, FACET_AXES * FACET_AXES](fill=D64_ZERO)
    var turned = Array[UInt64, FACET_AXES * FACET_AXES](fill=D64_ZERO)  # begins as the unit matrix, ends as the inverse
    var origin = w.unsafe_offset(a.i1).unsafe_offset(Int(place[unsafe_offset=1]) * d)
    for k in range(d):  # the edges
        var p = w.unsafe_offset(a.i1).unsafe_offset(Int(place[unsafe_offset=2 + k]) * d)
        turned[k * FACET_AXES + k] = D64_ONE
        for e in range(d):
            edges[k * FACET_AXES + e] = dsub(p[unsafe_offset=e], origin[unsafe_offset=e])
    for c in range(d):  # the columns
        var pivot = c
        for k in range(c + 1, d):
            if dgt(dabs(edges[k * FACET_AXES + c]), dabs(edges[pivot * FACET_AXES + c])):
                pivot = k
        var under = edges[pivot * FACET_AXES + c]
        for e in range(d):  # the pivot's row to its place, over the pivot
            var one = edges[pivot * FACET_AXES + e]
            var other = turned[pivot * FACET_AXES + e]
            edges[pivot * FACET_AXES + e] = edges[c * FACET_AXES + e]
            turned[pivot * FACET_AXES + e] = turned[c * FACET_AXES + e]
            edges[c * FACET_AXES + e] = ddiv(one, under)
            turned[c * FACET_AXES + e] = ddiv(other, under)
        for k in range(d):  # the other rows
            if k == c:
                continue
            var part = edges[k * FACET_AXES + c]
            for e in range(d):
                edges[k * FACET_AXES + e] = trsm_term_d64(part, edges[c * FACET_AXES + e], edges[k * FACET_AXES + e])
                turned[k * FACET_AXES + e] = trsm_term_d64(part, turned[c * FACET_AXES + e], turned[k * FACET_AXES + e])
    for e in range(d):  # the coordinates
        var rest = D64_ZERO
        for k in range(d):
            var own = turned[e * FACET_AXES + k]  # word (e, k) of the inverse: d weight k + 1 / d x_e
            dst[unsafe_offset=(k + 1) * d + e] = dcanon(own)
            rest = dsub(rest, own)
        dst[unsafe_offset=e] = dcanon(rest)
