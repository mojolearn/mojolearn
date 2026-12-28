# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DISTANCES OF THE OLDER RBF'S `norm` (lane w806, 2026-12-23): scipy's metrics by name, as the square of the scaled
distance, which is what the radial functions take (interpolate/field_cells.mojo `_radial`). Each function is one unit of a
launch: one pair of points. The euclidean distance is not here: the radial basis system computes it where it needs it.

WHY NOT spatial.distance.cdist'S CELLS. Those are float32 (neighbors/impl/distance/detail/distance_cells.mojo); a radial
basis system is solved in float64 and loses the digits of its condition number, so its distances are float64 words here.

A family of formulas a launch, the metric itself an integer read once a unit: a kernel holds a few formulas, not all. d
coordinates in ascending order; no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_ONE, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dfrom_int, dgt, dlt, dmax, dmul, dneg, dsqrt, dsub,
)
from core.special_d64 import sd_log1p
from decomposition.structured_cells import StPtr
from interpolate.field_cells import _radial
from interpolate.words import (
    IP_BLOCK, InterpArgs, NORM_BRAYCURTIS, NORM_CANBERRA, NORM_CHEBYSHEV, NORM_CITYBLOCK, NORM_CORRELATION, NORM_DICE,
    NORM_HAMMING, NORM_JACCARD, NORM_MAHALANOBIS, NORM_ROGERSTANIMOTO, NORM_RUSSELLRAO, NORM_SEUCLIDEAN, NORM_SOKALSNEATH,
    ip_blocks,
)

comptime _QUARTER = UInt64(0x3FD0000000000000)
comptime _LN2 = UInt64(0x3FE62E42FEFA39EF)


@always_inline
def _put(u: Int, a: InterpArgs, w: StPtr, far: D64):
    """The pair's distance, squared and times the word i8, at i2 + u."""
    w[unsafe_offset=a.i2 + u] = dmul(w[unsafe_offset=a.i8], dmul(far, far))


@always_inline
def _first_of(u: Int, a: InterpArgs, w: StPtr) -> StPtr:
    """Unit i n + j is point i of those at i1 and node j of the n = i4 at i0, each i5 numbers: this is the point."""
    return w.unsafe_offset(a.i1).unsafe_offset((u // a.i4) * a.i5)


@always_inline
def _node_of(u: Int, a: InterpArgs, w: StPtr) -> StPtr:
    return w.unsafe_offset(a.i0).unsafe_offset((u - (u // a.i4) * a.i4) * a.i5)


@always_inline
def ic_norm_sum(u: Int, a: InterpArgs, w: StPtr):
    """IC_NORM_SUM. The metrics (i6) made of one or two sums over the coordinates' differences. i7: 1 over the variances
    ('seuclidean')."""
    var x = _first_of(u, a, w)
    var y = _node_of(u, a, w)
    var kind = a.i6
    var sum = D64_ZERO
    var under = D64_ZERO
    for e in range(a.i5):  # the coordinates
        var gap = dabs(dsub(x[unsafe_offset=e], y[unsafe_offset=e]))
        if kind == NORM_CHEBYSHEV:
            sum = dmax(sum, gap)
        elif kind == NORM_CITYBLOCK or kind == NORM_BRAYCURTIS:
            sum = dadd(sum, gap)
            under = dadd(under, dabs(dadd(x[unsafe_offset=e], y[unsafe_offset=e])))
        elif kind == NORM_CANBERRA:
            var size = dadd(dabs(x[unsafe_offset=e]), dabs(y[unsafe_offset=e]))
            if dgt(size, D64_ZERO):
                sum = dadd(sum, ddiv(gap, size))
        elif kind == NORM_HAMMING:
            if dgt(gap, D64_ZERO):
                sum = dadd(sum, D64_ONE)
        elif kind == NORM_SEUCLIDEAN:
            sum = dadd(sum, dmul(dmul(gap, gap), w[unsafe_offset=a.i7 + e]))
        else:  # sqeuclidean
            sum = dadd(sum, dmul(gap, gap))
    if kind == NORM_SEUCLIDEAN:
        w[unsafe_offset=a.i2 + u] = dmul(w[unsafe_offset=a.i8], sum)
        return
    if kind == NORM_BRAYCURTIS:
        sum = sum if deq(sum, D64_ZERO) else ddiv(sum, under)  # (the origin is at 0 from itself, not 0 / 0)
    elif kind == NORM_HAMMING:
        sum = ddiv(sum, dfrom_int(a.i5))
    _put(u, a, w, sum)


@always_inline
def ic_norm_dot(u: Int, a: InterpArgs, w: StPtr):
    """IC_NORM_DOT. 'cosine', 'correlation' (the cosine of the numbers less their means) and 'mahalanobis' (i7 the inverse
    covariance, row by row)."""
    var x = _first_of(u, a, w)
    var y = _node_of(u, a, w)
    var d = a.i5
    if a.i6 == NORM_MAHALANOBIS:
        var total = D64_ZERO
        for e in range(d):
            var row = D64_ZERO
            for g in range(d):
                row = dadd(row, dmul(w[unsafe_offset=a.i7 + e * d + g], dsub(x[unsafe_offset=g], y[unsafe_offset=g])))
            total = dadd(total, dmul(dsub(x[unsafe_offset=e], y[unsafe_offset=e]), row))
        w[unsafe_offset=a.i2 + u] = dmul(w[unsafe_offset=a.i8], dmax(total, D64_ZERO))
        return
    var mx = D64_ZERO
    var my = D64_ZERO
    if a.i6 == NORM_CORRELATION:
        for e in range(d):
            mx = dadd(mx, x[unsafe_offset=e])
            my = dadd(my, y[unsafe_offset=e])
        mx = ddiv(mx, dfrom_int(d))
        my = ddiv(my, dfrom_int(d))
    var xy = D64_ZERO
    var xx = D64_ZERO
    var yy = D64_ZERO
    for e in range(d):
        var p = dsub(x[unsafe_offset=e], mx)
        var q = dsub(y[unsafe_offset=e], my)
        xy = dadd(xy, dmul(p, q))
        xx = dadd(xx, dmul(p, p))
        yy = dadd(yy, dmul(q, q))
    var rx = dsqrt(xx)
    var ry = dsqrt(yy)
    var far = dmax(dsub(D64_ONE, ddiv(xy, dmul(rx, ry))), D64_ZERO)
    if dlt(far, _QUARTER):
        # half the square of the two directions' difference: 1 less a cosine next to 1 has no digit below 1e-16 (lane w834)
        far = D64_ZERO
        for e in range(d):
            var gap = dsub(ddiv(dsub(x[unsafe_offset=e], mx), rx), ddiv(dsub(y[unsafe_offset=e], my), ry))
            far = dadd(far, dmul(gap, gap))
        far = dmul(D64_HALF, far)
    _put(u, a, w, far)


@always_inline
def ic_norm_log(u: Int, a: InterpArgs, w: StPtr):
    """IC_NORM_LOG. 'jensenshannon': the root of the mean of the two relative entropies to the mean of the points taken as
    distributions. With m = (p + q) / 2 and t = (p - q) / (p + q), p log(p / m) + q log(q / m) is
    m (t log((1 + t) / (1 - t)) + log(1 - t^2)), 2 t^2 less t^2 at a small t: the two entropies themselves are of the order t
    and of two signs, and kept no digit below t = 1e-8 (lane w834)."""
    var x = _first_of(u, a, w)
    var y = _node_of(u, a, w)
    var sx = D64_ZERO
    var sy = D64_ZERO
    for e in range(a.i5):
        sx = dadd(sx, x[unsafe_offset=e])
        sy = dadd(sy, y[unsafe_offset=e])
    var total = D64_ZERO
    for e in range(a.i5):
        var p = ddiv(x[unsafe_offset=e], sx)
        var q = ddiv(y[unsafe_offset=e], sy)
        var both = dadd(p, q)
        if dgt(p, D64_ZERO) and dgt(q, D64_ZERO):
            var t = ddiv(dsub(p, q), both)
            var part = dmul(t, sd_log1p(ddiv(dadd(t, t), dsub(D64_ONE, t))))
            part = dadd(part, sd_log1p(dneg(dmul(t, t))))
            total = dadd(total, dmul(dmul(D64_HALF, both), part))
        elif dgt(both, D64_ZERO):  # one of them is 0
            total = dadd(total, dmul(both, _LN2))
    w[unsafe_offset=a.i2 + u] = dmul(w[unsafe_offset=a.i8], dmax(dmul(D64_HALF, total), D64_ZERO))


@always_inline
def ic_norm_flag(u: Int, a: InterpArgs, w: StPtr):
    """IC_NORM_FLAG. The metrics of truth values (a coordinate is one that is not 0), from how many coordinates hold in both
    points, in one, in none."""
    var x = _first_of(u, a, w)
    var y = _node_of(u, a, w)
    var both = 0
    var one = 0
    var other = 0
    for e in range(a.i5):
        var p = not deq(x[unsafe_offset=e], D64_ZERO)
        var q = not deq(y[unsafe_offset=e], D64_ZERO)
        if p and q:
            both += 1
        elif p:
            one += 1
        elif q:
            other += 1
    var none = a.i5 - both - one - other
    var apart = one + other
    var kind = a.i6
    var over = apart
    var under = both + apart
    if kind == NORM_DICE:
        under = 2 * both + apart
    elif kind == NORM_ROGERSTANIMOTO:
        over = 2 * apart
        under = both + none + 2 * apart
    elif kind == NORM_RUSSELLRAO:
        over = a.i5 - both
        under = a.i5
    elif kind == NORM_SOKALSNEATH:
        over = 2 * apart
        under = both + 2 * apart
    elif kind != NORM_JACCARD:  # yule
        over = 2 * one * other
        under = both * none + one * other
    _put(u, a, w, D64_ZERO if over == 0 else ddiv(dfrom_int(over), dfrom_int(under)))


# ---------------------------------------------------------------- the system over given distances


@always_inline
def ic_norm_row[CLASS: Int](u: Int, a: InterpArgs, w: StPtr, s: StPtr):
    """IC_NORM_ROW. Word i M + j of the system s of M = i4 nodes: the function i7 at the squared distance i0 + u, the word i3
    more on the diagonal."""
    var value = _radial[CLASS](a.i7, w[unsafe_offset=a.i0 + u])
    s[unsafe_offset=u] = dadd(value, w[unsafe_offset=a.i3]) if u % (a.i4 + 1) == 0 else value


@always_inline
def ic_norm_at[CLASS: Int](u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_NORM_AT. The values at point q, unit q blocks + b, at i11, (Q, V = i10): the function at the squared distances to the
    M nodes, i0 + q M on, times the solution's lines."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var m = a.i4
    var lines = y.unsafe_offset(from_v * m)
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    for i in range(m):  # the nodes
        var value = _radial[CLASS](a.i7, w[unsafe_offset=a.i0 + q * m + i])
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(value, lines[unsafe_offset=v * m + i]))
    for v in range(count):
        w[unsafe_offset=a.i11 + q * a.i10 + from_v + v] = dcanon(sums[v])


@always_inline
def ic_lay(u: Int, a: InterpArgs, w: StPtr, s: StPtr):
    """IC_LAY. Word i0 + u as word u of a full system."""
    s[unsafe_offset=u] = w[unsafe_offset=a.i0 + u]
