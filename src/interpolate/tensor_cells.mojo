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
from core.d64_words import (
    D64, D64_NAN, D64_ONE, D64_ZERO, dadd, dcanon, ddiv, dfrom_int, dgt, disnan, dlt, dmul, dsub,
)
from core.spline_cells import SPLINE_WIDE, bs_basis, bs_interval, pw_segment
from decomposition.structured_cells import StPtr
from interpolate.words import GRID_AXES, IP_BLOCK, InterpArgs, OUT_EDGE, OUT_EXTEND, TENSOR_HEAD, TENSOR_WIDE, ip_blocks


@always_inline
def _tensor_sum(w: StPtr, c_at: Int, at: Int, axes: Int, curves: Int, from_v: Int, count: Int,
                weights: Array[UInt64, TENSOR_WIDE], first: Array[UInt64, GRID_AXES], sizes: Array[UInt64, GRID_AXES],
                steps: Array[UInt64, GRID_AXES], mut sums: Array[UInt64, IP_BLOCK]):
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
            weight = dmul(weight, weights[Int(first[d] + digit[d])])
            place += Int(digit[d]) * Int(steps[d])
        var c = w + c_at + place * curves + from_v
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(weight, c[v]))
        var d = axes - 1
        while d >= 0:  # the next product
            digit[d] += 1
            if digit[d] < sizes[d]:
                break
            digit[d] = UInt64(0)
            d -= 1


@always_inline
def ic_tensor(u: Int, a: InterpArgs, w: StPtr):
    """IC_TENSOR. The derivative of the axes' orders of the tensor product of B-splines with the coefficients (the axes, V) at
    i1, at point q of the Q x i4 at i2: unit q blocks + b, V = i10 curves in blocks of IP_BLOCK, at i3, (Q, V). i5 the axes'
    heads (module note); i7 what a point outside an axis's [t[k], t[n]] takes: OUT_EXTEND the end piece, OUT_EDGE the value at
    the nearest place of the domain, anything else NaN. A derivative of a higher order than the degree is 0."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var axes = a.i4
    var dst = w + a.i3 + q * a.i10 + from_v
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
        var head = w + a.i5 + d * TENSOR_HEAD
        var n = Int(head[0])
        var t = w + Int(head[1])
        var k = Int(head[3])
        var nu = Int(head[4])
        var x = w[a.i2 + q * axes + d]
        if disnan(x):
            gone = True
            x = t[k]
        var under = dlt(x, t[k])
        if a.i7 != OUT_EXTEND and (under or dgt(x, t[n])):
            x = t[k] if under else t[n]
            gone = gone or a.i7 != OUT_EDGE
        first[d] = UInt64(used)
        sizes[d] = UInt64(k + 1)
        steps[d] = head[2]
        if nu > k:
            flat = True
        else:
            var ell = bs_interval(t, k, n, x)
            bs_basis(t, x, k, ell, nu, h)
            for j in range(k + 1):
                weights[used + j] = h[j]
            at += (ell - k) * Int(head[2])
        used += k + 1
    if gone or flat:
        for v in range(count):
            dst[v] = D64_NAN if gone else D64_ZERO
        return
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    _tensor_sum(w, a.i1, at, axes, a.i10, from_v, count, weights, first, sizes, steps, sums)
    for v in range(count):
        dst[v] = dcanon(sums[v])


@always_inline
def ic_tensor_piece(u: Int, a: InterpArgs, w: StPtr):
    """IC_TENSOR_PIECE. As IC_TENSOR for a piecewise tensor product polynomial: the coefficients (the axes' powers, the axes'
    pieces, V), the highest power first. A derivative is taken inside the piece that holds the point, each one half open but
    the last. i7 OUT_EXTEND the end pieces beyond the breakpoints, else NaN."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var axes = a.i4
    var dst = w + a.i3 + q * a.i10 + from_v
    var weights = Array[UInt64, TENSOR_WIDE](fill=D64_ZERO)
    var first = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var sizes = Array[UInt64, GRID_AXES](fill=UInt64(1))
    var steps = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var at = 0
    var used = 0
    for d in range(axes):  # each axis's powers there
        var head = w + a.i5 + d * TENSOR_HEAD
        var m = Int(head[0])
        var places = w + Int(head[1])
        var powers = Int(head[3])
        var nu = Int(head[4])
        var x = w[a.i2 + q * axes + d]
        if disnan(x) or (a.i7 != OUT_EXTEND and (dlt(x, places[0]) or dgt(x, places[m]))):
            for v in range(count):
                dst[v] = D64_NAN
            return
        var piece = pw_segment(places, m, x)
        var z = dsub(x, places[piece])
        first[d] = UInt64(used)
        sizes[d] = UInt64(powers)
        steps[d] = head[5]
        at += piece * Int(head[2])
        var power = D64_ONE
        for p in range(nu, powers):  # z^(p - nu) times the derivative's factor of z^p
            var factor = power
            for e in range(nu):
                factor = dmul(factor, dfrom_int(p - e))
            weights[used + powers - 1 - p] = factor
            power = dmul(power, z)
        used += powers
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    _tensor_sum(w, a.i1, at, axes, a.i10, from_v, count, weights, first, sizes, steps, sums)
    for v in range(count):
        dst[v] = dcanon(sums[v])


@always_inline
def ic_tensor_row(q: Int, a: InterpArgs, w: StPtr):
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
        var head = w + a.i5 + d * TENSOR_HEAD
        var t = w + Int(head[1])
        var k = Int(head[3])
        var x = w[a.i2 + q * axes + d]
        var ell = bs_interval(t, k, Int(head[0]), x)
        bs_basis(t, x, k, ell, 0, h)
        for j in range(k + 1):
            weights[used + j] = h[j]
        first[d] = UInt64(used)
        at += (ell - k) * Int(head[2])
        used += k + 1
    for term in range(a.i6):  # the products, the last axis fastest: the columns ascend
        var weight = D64_ONE
        var place = at
        for d in range(axes):
            weight = dmul(weight, weights[Int(first[d] + digit[d])])
            place += Int(digit[d]) * Int(w[a.i5 + d * TENSOR_HEAD + 2])
        w[a.i3 + q * a.i6 + term] = weight
        w[a.i7 + q * a.i6 + term] = UInt64(place)
        var d = axes - 1
        while d >= 0:  # the next product
            digit[d] += 1
            if digit[d] <= w[a.i5 + d * TENSOR_HEAD + 3]:
                break
            digit[d] = UInt64(0)
            d -= 1
    if q == 0:
        w[a.i8] = UInt64(0)
    w[a.i8 + q + 1] = UInt64((q + 1) * a.i6)


@always_inline
def _mass_to(i: Int, x: D64, t: StPtr, n: Int, k: Int) -> D64:
    """The integral of B-spline i of degree k up to x, over its whole integral: the sum of the B-splines of degree k + 1
    behind it at x (t the knots with one more at each end, so that those have them all)."""
    var ell = bs_interval(t, k + 1, n + 1, x)
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    bs_basis(t, x, k + 1, ell, 0, h)
    var sum = D64_ZERO
    for j in range(k + 2):
        if ell - k - 1 + j > i:
            sum = dadd(sum, h[j])
    return sum


@always_inline
def ic_mass(i: Int, a: InterpArgs, w: StPtr):
    """IC_MASS. The integral of B-spline i of degree i5 between the words i2 and i2 + 1 (inside the domain), at i3 + i. i0 the
    knots with the first and the last one once more, i4 the B-splines."""
    var k = a.i5
    var t = w + a.i0
    var part = dsub(_mass_to(i, w[a.i2 + 1], t, a.i4, k), _mass_to(i, w[a.i2], t, a.i4, k))
    w[a.i3 + i] = dmul(ddiv(dsub(t[i + k + 2], t[i + 1]), dfrom_int(k + 1)), part)


@always_inline
def ic_mass_row(i: Int, a: InterpArgs, w: StPtr):
    """IC_MASS_ROW. Row i of the i5 columns of coefficients at i1 times the integrals of both axes (i0 + i, i2 on), at i3 + i."""
    var sum = D64_ZERO
    for j in range(a.i5):
        sum = dadd(sum, dmul(w[a.i1 + i * a.i5 + j], w[a.i2 + j]))
    w[a.i3 + i] = dmul(w[a.i0 + i], sum)


@always_inline
def ic_fold(u: Int, a: InterpArgs, w: StPtr):
    """IC_FOLD. Run r of line l, unit l i7 + r, at i1 + u: the sum of the words i0 + l i5 + e i6 for e in the run's part of
    0 .. i4 - 1 (runs of one length, in order)."""
    var line = u // a.i7
    var run = u - line * a.i7
    var chunk = (a.i4 + a.i7 - 1) // a.i7
    var sum = D64_ZERO
    for e in range(run * chunk, min((run + 1) * chunk, a.i4)):  # this run's words
        sum = dadd(sum, w[a.i0 + line * a.i5 + e * a.i6])
    w[a.i1 + u] = sum
