# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""TENSOR PRODUCTS IN SEVERAL DIMENSIONS (lane w806, 2026-12-23): the value and the partial derivatives of a tensor product of
B-splines and of a piecewise tensor product polynomial at a point, a row of the matrix of the first, and the integrals of
one axis's B-splines. Each function is one unit of a launch (interpolate/words.mojo IC_*), called by interpolate/cells.mojo
`interp_cell` on the host and in a kernel. (interpn's own tensor product, one degree for all axes and no derivative, is
interpolate/field_cells.mojo `ic_grid_spline`.)

AN AXIS'S HEAD, TENSOR_HEAD integers: 0 the coefficients n (of a polynomial: the pieces m), 1 where its knots (its m + 1
breakpoints) are, 2 the step between two of its places among the coefficients' (in places: the axes after these are one
stride more), 3 the degree k (the coefficients a piece), 4 the order of the derivative, 5 the step between two powers (a
polynomial's).

Float64 words in one fixed order; no allocation, no state."""
from std.memory import bitcast
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_ZERO, dadd, dcanon, dfrom_int, dgt, disnan, dlt, dmax, dmin, dmul, dneg, dsub,
)
from core.spline_cells import SPLINE_WIDE, bs_basis, bs_interval, bs_rows, pw_segment, row_at, row_put
from decomposition.structured_cells import StPtr
from interpolate.words import GRID_AXES, IP_BLOCK, InterpArgs, OUT_EDGE, OUT_EXTEND, TENSOR_HEAD, TENSOR_WIDE, ip_blocks

#: Gauss and Legendre's nodes and weights of two and three points: sqrt(1 / 3), sqrt(3 / 5), 5 / 18 and 4 / 9
comptime _ROOT_1_3 = bitcast[DType.uint64](Float64(0.5773502691896257))
comptime _ROOT_3_5 = bitcast[DType.uint64](Float64(0.7745966692414834))
comptime _5_18 = bitcast[DType.uint64](Float64(5.0 / 18.0))
comptime _4_9 = bitcast[DType.uint64](Float64(4.0 / 9.0))


@always_inline
def _tensor_sum[LENT: Bool](w: StPtr, c_at: Int, at: Int, axes: Int, curves: Int, from_v: Int, count: Int,
                            weights: Array[UInt64, TENSOR_WIDE], lent: StPtr, first: Array[UInt64, GRID_AXES],
                            sizes: Array[UInt64, GRID_AXES], steps: Array[UInt64, GRID_AXES],
                            mut sums: Array[UInt64, IP_BLOCK]):
    """The coefficients around place `at`, sizes[d] of them along axis d and steps[d] places apart, each times the product
    of its axes' weights (axis d's begin at first[d]), the last axis fastest: the sums of `count` curves from from_v on."""
    var digit = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var terms = 1
    for d in range(axes):
        terms *= Int(sizes[d])
    for term in range(terms):  # the products
        var weight = D64_ONE
        var place = at
        for d in range(axes):
            weight = dmul(weight, row_at[LENT](weights, lent, Int(first[d] + digit[d])))
            place += Int(digit[d]) * Int(steps[d])
        var c = w.unsafe_offset(c_at).unsafe_offset(place * curves).unsafe_offset(from_v)
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(weight, c[unsafe_offset=v]))
        var d = axes - 1
        while d >= 0:  # the next product
            digit[d] += 1
            if digit[d] < sizes[d]:
                break
            digit[d] = UInt64(0)
            d -= 1


@always_inline
def ic_tensor[LENT: Bool](u: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_TENSOR. The derivative of the axes' orders of the tensor product of B-splines with the coefficients (the axes, V) at
    i1, at point q of the Q x i4 at i2: unit q blocks + b, V = i10 curves in blocks of IP_BLOCK, at i3, (Q, V). i5 the axes'
    heads (module note); i7 what a point outside an axis's [t[k], t[n]] takes: OUT_EXTEND the end piece, OUT_EDGE the value at
    the nearest place of the domain, anything else NaN. A derivative of a higher order than the degree is 0."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var axes = a.i4
    var dst = w.unsafe_offset(a.i3).unsafe_offset(q * a.i10).unsafe_offset(from_v)
    var weights = Array[UInt64, TENSOR_WIDE](fill=D64_ZERO)
    var first = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var sizes = Array[UInt64, GRID_AXES](fill=UInt64(1))
    var steps = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var at = 0
    var used = 0
    var gone = False  # a NaN
    var flat = False  # a derivative that is 0
    for d in range(axes):  # each axis's B-splines there
        var head = w.unsafe_offset(a.i5).unsafe_offset(d * TENSOR_HEAD)
        var n = Int(head[unsafe_offset=0])
        var t = w.unsafe_offset(Int(head[unsafe_offset=1]))
        var k = Int(head[unsafe_offset=3])
        var nu = Int(head[unsafe_offset=4])
        var x = w[unsafe_offset=a.i2 + q * axes + d]
        if disnan(x):
            gone = True
            x = t[unsafe_offset=k]
        var under = dlt(x, t[unsafe_offset=k])
        if a.i7 != OUT_EXTEND and (under or dgt(x, t[unsafe_offset=n])):
            x = t[unsafe_offset=k] if under else t[unsafe_offset=n]
            gone = gone or a.i7 != OUT_EDGE
        first[d] = UInt64(used)
        sizes[d] = UInt64(k + 1)
        steps[d] = head[unsafe_offset=2]
        if nu > k:
            flat = True
        else:
            var ell = bs_interval(t, k, n, x)
            bs_rows[LENT](t, x, k, ell, nu, h, lent.unsafe_offset(used))
            comptime if not LENT:
                for j in range(k + 1):
                    weights[used + j] = h[j]
            at += (ell - k) * Int(head[unsafe_offset=2])
        used += k + 1
    if gone or flat:
        for v in range(count):
            dst[unsafe_offset=v] = D64_NAN if gone else D64_ZERO
        return
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    _tensor_sum[LENT](w, a.i1, at, axes, a.i10, from_v, count, weights, lent, first, sizes, steps, sums)
    for v in range(count):
        dst[unsafe_offset=v] = dcanon(sums[v])


@always_inline
def ic_tensor_piece[LENT: Bool](u: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_TENSOR_PIECE. As IC_TENSOR for a piecewise tensor product polynomial: the coefficients (the axes' powers, the axes'
    pieces, V), the highest power first. A derivative is taken inside the piece that holds the point, each one half open but
    the last. i7 OUT_EXTEND the end pieces beyond the breakpoints, else NaN."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var axes = a.i4
    var dst = w.unsafe_offset(a.i3).unsafe_offset(q * a.i10).unsafe_offset(from_v)
    var weights = Array[UInt64, TENSOR_WIDE](fill=D64_ZERO)
    var first = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var sizes = Array[UInt64, GRID_AXES](fill=UInt64(1))
    var steps = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var at = 0
    var used = 0
    for d in range(axes):  # each axis's powers there
        var head = w.unsafe_offset(a.i5).unsafe_offset(d * TENSOR_HEAD)
        var m = Int(head[unsafe_offset=0])
        var places = w.unsafe_offset(Int(head[unsafe_offset=1]))
        var powers = Int(head[unsafe_offset=3])
        var nu = Int(head[unsafe_offset=4])
        var x = w[unsafe_offset=a.i2 + q * axes + d]
        if disnan(x) or (a.i7 != OUT_EXTEND and (dlt(x, places[unsafe_offset=0]) or dgt(x, places[unsafe_offset=m]))):
            for v in range(count):
                dst[unsafe_offset=v] = D64_NAN
            return
        var piece = pw_segment(places, m, x)
        var z = dsub(x, places[unsafe_offset=piece])
        first[d] = UInt64(used)
        sizes[d] = UInt64(powers)
        steps[d] = head[unsafe_offset=5]
        at += piece * Int(head[unsafe_offset=2])
        var power = D64_ONE
        comptime if LENT:  # (the frame's words are 0 from the start)
            for p in range(min(nu, powers)):  # the powers that the derivative takes away
                row_put[LENT](weights, lent, used + powers - 1 - p, D64_ZERO)
        for p in range(nu, powers):  # z^(p - nu) times the derivative's factor of z^p
            var factor = power
            for e in range(nu):
                factor = dmul(factor, dfrom_int(p - e))
            row_put[LENT](weights, lent, used + powers - 1 - p, factor)
            power = dmul(power, z)
        used += powers
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    _tensor_sum[LENT](w, a.i1, at, axes, a.i10, from_v, count, weights, lent, first, sizes, steps, sums)
    for v in range(count):
        dst[unsafe_offset=v] = dcanon(sums[v])


@always_inline
def ic_tensor_row[LENT: Bool](q: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_TENSOR_ROW. Row q of the matrix of the products of B-splines at the points i2 (Q x i4) as a CSR matrix: its i6 values
    at i3, their columns at i7 and where the next row begins at i8 + q + 1 (int64 words). i5 the heads, their steps the
    coefficients' in row-major order."""
    var axes = a.i4
    var weights = Array[UInt64, TENSOR_WIDE](fill=D64_ZERO)
    var digit = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var first = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var at = 0
    var used = 0
    for d in range(axes):  # each axis's B-splines there
        var head = w.unsafe_offset(a.i5).unsafe_offset(d * TENSOR_HEAD)
        var t = w.unsafe_offset(Int(head[unsafe_offset=1]))
        var k = Int(head[unsafe_offset=3])
        var x = w[unsafe_offset=a.i2 + q * axes + d]
        var ell = bs_interval(t, k, Int(head[unsafe_offset=0]), x)
        bs_rows[LENT](t, x, k, ell, 0, h, lent.unsafe_offset(used))
        comptime if not LENT:
            for j in range(k + 1):
                weights[used + j] = h[j]
        first[d] = UInt64(used)
        at += (ell - k) * Int(head[unsafe_offset=2])
        used += k + 1
    for term in range(a.i6):  # the products, the last axis fastest: the columns ascend
        var weight = D64_ONE
        var place = at
        for d in range(axes):
            weight = dmul(weight, row_at[LENT](weights, lent, Int(first[d] + digit[d])))
            place += Int(digit[d]) * Int(w[unsafe_offset=a.i5 + d * TENSOR_HEAD + 2])
        w[unsafe_offset=a.i3 + q * a.i6 + term] = weight
        w[unsafe_offset=a.i7 + q * a.i6 + term] = UInt64(place)
        var d = axes - 1
        while d >= 0:  # the next product
            digit[d] += 1
            if digit[d] <= w[unsafe_offset=a.i5 + d * TENSOR_HEAD + 3]:
                break
            digit[d] = UInt64(0)
            d -= 1
    if q == 0:
        w[unsafe_offset=a.i8] = UInt64(0)
    w[unsafe_offset=a.i8 + q + 1] = UInt64((q + 1) * a.i6)


@always_inline
def ic_mass(i: Int, a: InterpArgs, w: StPtr):
    """IC_MASS. The integral of B-spline i of degree i5 <= 5 between the words i2 and i2 + 1 (inside the domain), at i3 + i, i0 the
    knots: over each of its pieces that the range touches Gauss and Legendre's rule of as many nodes as the degree asks for,
    which is exact there, so that every term is of one sign (lane w834: two integrals from the first knot, FITPACK's way, keep
    no digit of a short range)."""
    var k = a.i5
    var t = w.unsafe_offset(a.i0)
    var turned = dgt(w[unsafe_offset=a.i2], w[unsafe_offset=a.i2 + 1])
    var low = w[unsafe_offset=a.i2 + 1] if turned else w[unsafe_offset=a.i2]
    var high = w[unsafe_offset=a.i2] if turned else w[unsafe_offset=a.i2 + 1]
    var nodes = k // 2 + 1
    var reach = _ROOT_3_5 if nodes == 3 else _ROOT_1_3
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var sum = D64_ZERO
    for j in range(k + 1):  # the pieces under the B-spline
        var from_ = dmax(low, t[unsafe_offset=i + j])
        var width = dsub(dmin(high, t[unsafe_offset=i + j + 1]), from_)
        if not dgt(width, D64_ZERO):
            continue
        for g in range(nodes):  # the rule's nodes
            var place = D64_HALF
            if nodes > 1 and 2 * g != nodes - 1:
                place = dmul(D64_HALF, dsub(D64_ONE, reach) if g == 0 else dadd(D64_ONE, reach))
            var share = D64_ONE
            if nodes == 2:
                share = D64_HALF
            elif nodes == 3:
                share = _4_9 if g == 1 else _5_18
            bs_basis(t, dadd(from_, dmul(width, place)), k, i + j, 0, h)
            sum = dadd(sum, dmul(width, dmul(share, h[k - j])))
    w[unsafe_offset=a.i3 + i] = dcanon(sum) if not turned else dneg(sum)


@always_inline
def ic_mass_row(i: Int, a: InterpArgs, w: StPtr):
    """IC_MASS_ROW. Row i of the i5 columns of coefficients at i1 times the integrals of both axes (i0 + i, i2 on), at i3 + i."""
    var sum = D64_ZERO
    for j in range(a.i5):
        sum = dadd(sum, dmul(w[unsafe_offset=a.i1 + i * a.i5 + j], w[unsafe_offset=a.i2 + j]))
    w[unsafe_offset=a.i3 + i] = dmul(w[unsafe_offset=a.i0 + i], sum)


@always_inline
def ic_fold(u: Int, a: InterpArgs, w: StPtr):
    """IC_FOLD. Run r of line l, unit l i7 + r, at i1 + u: the sum of the words i0 + l i5 + e i6 for e in the run's part of
    0 .. i4 - 1 (runs of one length, in order)."""
    var line = u // a.i7
    var run = u - line * a.i7
    var chunk = (a.i4 + a.i7 - 1) // a.i7
    var sum = D64_ZERO
    for e in range(run * chunk, min((run + 1) * chunk, a.i4)):  # this run's words
        sum = dadd(sum, w[unsafe_offset=a.i0 + line * a.i5 + e * a.i6])
    w[unsafe_offset=a.i1 + u] = sum
