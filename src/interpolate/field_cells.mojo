# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""POLYNOMIALS, GRIDS AND SCATTERED POINTS (lane w764): one polynomial through all the data in the barycentric and in
Newton's form, the values of a rectangular grid between its points (linear, nearest, the monotone cubic along each axis,
the tensor product of B-splines) and radial basis functions with a polynomial part. Each function is one unit of a
launch (interpolate/words.mojo IC_*), called by interpolate/cells.mojo `interp_cell` on the host and in a kernel.

Float64 words in one fixed order; no allocation, no state."""
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_ZERO, dabs, dadd, dcanon, ddiv, deq, dexp, dfrom_int, dgt, disnan, dlog, dlt, dmax,
    dmin, dmul, dneg, dsqrt, dsub,
)
from core.d64_math import dfactorial
from core.spline_cells import SPLINE_WIDE, bs_basis, bs_interval, pw_segment
from decomposition.structured_cells import StPtr
from interpolate.piece_cells import hermite_powers, pchip_end, pchip_middle
from interpolate.words import (
    GRID_AXES, GRID_HEAD, IP_BLOCK, InterpArgs, OUT_WORDS, POLY_ORDERS, RBF_CUBIC, RBF_EXP, RBF_INVERSE_MULTIQUADRIC,
    RBF_INVERSE_QUADRATIC, RBF_LINEAR, RBF_LOG, RBF_QUINTIC, ip_blocks,
)
from x_decomp.cells import I32Ptr

comptime _GRID_WEIGHTS = GRID_AXES * 6  # degree 5 at most


# ---------------------------------------------------------------- one polynomial


@always_inline
def ic_bary_weight(j: Int, a: InterpArgs, w: StPtr):
    """IC_BARY_WEIGHT. Node j's weight at i2 + j: 1 over the product of its distances to the others, each times the word i3
    (4 over the nodes' range, which keeps the product near 1; a factor of all the weights cancels). i0 the i4 nodes, all
    different; i5 the same nodes in the order the products take them (the seed's: a run of near or of far nodes would
    take the product out of the doubles)."""
    var x = w[unsafe_offset=a.i0 + j]
    var product = D64_ONE
    for k in range(a.i4):  # the other nodes, in the products' order
        var other = w[unsafe_offset=a.i5 + k]
        if not deq(other, x):
            product = dmul(product, dmul(w[unsafe_offset=a.i3], dsub(x, other)))
    w[unsafe_offset=a.i2 + j] = ddiv(D64_ONE, product)


@always_inline
def ic_rational(k: Int, a: InterpArgs, w: StPtr):
    """IC_RATIONAL. Node k's weight at i2 + k of Floater and Hormann's interpolant of degree i5: the sum, over the runs of i5 +
    1 neighbours that hold node k, of 1 over the product of its distances to the others of the run, each times the word i3
    (the mean number of nodes a unit of length, a factor of all the weights cancels), its sign changing from node to node.
    i0 the i4 nodes, rising."""
    var n = a.i4
    var d = a.i5
    var x = w[unsafe_offset=a.i0 + k]
    var total = D64_ZERO
    for i in range(max(0, k - d), min(k, n - 1 - d) + 1):  # the runs that hold node k
        var product = D64_ONE
        for j in range(i, i + d + 1):
            if j != k:
                product = ddiv(product, dabs(dmul(w[unsafe_offset=a.i3], dsub(x, w[unsafe_offset=a.i0 + j]))))
        total = dadd(total, product)
    w[unsafe_offset=a.i2 + k] = total if (k - d) % 2 == 0 else dneg(total)


@always_inline
def ic_rational_back(k: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_RATIONAL_BACK. The k-th weight at i0 times the word i2, at the place mp[k] that its node had (i4 0: at k) from i1 on, and
    its size at i3 + k."""
    var made = dmul(w[unsafe_offset=a.i0 + k], w[unsafe_offset=a.i2])
    w[unsafe_offset=a.i1 + (Int(mp[unsafe_offset=k]) if a.i4 != 0 else k)] = made
    w[unsafe_offset=a.i3 + k] = dabs(made)


@always_inline
def ic_pade_row(u: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr):
    """IC_PADE_ROW. The i4 = m equations of a Pade denominator: that the powers n + 1 .. n + m (n = i5) of the series at i0 times
    it vanish. Units 0 .. m^2 - 1 a word of the matrix, then a word of its right-hand side."""
    var m = a.i4
    if u >= m * m:
        y[unsafe_offset=u - m * m] = dneg(w[unsafe_offset=a.i0 + a.i5 + 1 + u - m * m])
        return
    var row = u // m
    var term = a.i5 + row - (u - row * m)
    s[unsafe_offset=u] = w[unsafe_offset=a.i0 + term] if term >= 0 else D64_ZERO


@always_inline
def ic_pade(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_PADE. The coefficients of the approximant, the highest power first: units 0 .. n the numerator's at i1, then the
    denominator's m + 1 at i2; its constant is 1 and the others the solution y of IC_PADE_ROW's system. i0 the series, i4 m,
    i5 n."""
    var n = a.i5
    if u > n:
        var j = u - n - 1
        w[unsafe_offset=a.i2 + a.i4 - j] = D64_ONE if j == 0 else y[unsafe_offset=j - 1]
        return
    var sum = dadd(D64_ZERO, dmul(D64_ONE, w[unsafe_offset=a.i0 + u]))
    for j in range(1, min(u, a.i4) + 1):  # the denominator's terms
        sum = dadd(sum, dmul(y[unsafe_offset=j - 1], w[unsafe_offset=a.i0 + u - j]))
    w[unsafe_offset=a.i1 + n - u] = sum


# DERIVATIVES BESIDE A NODE (lane w831). Schneider and Werner's formula divides p(x) - f_j by x - x_j: at a point 1e-8 from a
# node that lost eight digits of the first derivative and sixteen of the second. The nearest node z is taken out first:
# p(t) = f_z + (t - z) r(t), r the polynomial through (f_j - f_z) / (x_j - z) at the other nodes, whose weights are
# w_j (x_j - z), and x is near none of those. Order m over its factorial is r's order m - 1 and x - z times its order m.


@always_inline
def _nearest_node(x: D64, nodes: StPtr, n: Int) -> Int:
    var near = 0
    for j in range(1, n):  # the nodes
        if dlt(dabs(dsub(x, nodes[unsafe_offset=j])), dabs(dsub(x, nodes[unsafe_offset=near]))):
            near = j
    return near


@always_inline
def _rest_share(x: D64, z: D64, node: D64, weight: D64) -> D64:
    """The share of a node of r's formula at x."""
    return ddiv(dmul(weight, dsub(node, z)), dsub(x, node))


@always_inline
def ic_bary(u: Int, a: InterpArgs, w: StPtr):
    """IC_BARY. The derivative of order i6 < POLY_ORDERS at point q of the polynomials through the values (A, n, B) at i1, by
    the barycentric formula and Schneider and Werner's for the derivatives (of r, the note above): the divided differences over
    the point repeated and one node, each from the one before. i0 the nodes, i5 their weights, i2 the points, i3 the answers (A, Q,
    B), i4 n, i8 A, i9 B, i10 Q. Unit q blocks + b as IC_BSPLINE's."""
    var curves = a.i8 * a.i9
    var blocks = ip_blocks(curves)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var n = a.i4
    var x = w[unsafe_offset=a.i2 + q]
    var nodes = w.unsafe_offset(a.i0)
    var weights = w.unsafe_offset(a.i5)
    var total = D64_ZERO
    if a.i6 == 0:
        var hit = -1
        for j in range(n):  # the node the point stands on, else the sum of the formula's shares
            if deq(x, nodes[unsafe_offset=j]):
                hit = j
            else:
                total = dadd(total, ddiv(weights[unsafe_offset=j], dsub(x, nodes[unsafe_offset=j])))
        for v in range(from_v, min(from_v + IP_BLOCK, curves)):  # this block's curves
            var before = v // a.i9
            var after = v - before * a.i9
            var c = w.unsafe_offset(a.i1).unsafe_offset(before * n * a.i9).unsafe_offset(after)
            var value = c[unsafe_offset=max(hit, 0) * a.i9]
            if hit < 0:
                var sum = D64_ZERO
                for j in range(n):  # the nodes, in order
                    sum = dadd(sum, dmul(ddiv(weights[unsafe_offset=j], dsub(x, nodes[unsafe_offset=j])), c[unsafe_offset=j * a.i9]))
                value = ddiv(sum, total)
            w[unsafe_offset=a.i3 + (before * a.i10 + q) * a.i9 + after] = dcanon(value)
        return
    # an order from 1 on: r's orders in p (the note above)
    var near = _nearest_node(x, nodes, n)
    var z = nodes[unsafe_offset=near]
    var off = dsub(x, z)
    for j in range(n):  # the other nodes
        if j != near:
            total = dadd(total, _rest_share(x, z, nodes[unsafe_offset=j], weights[unsafe_offset=j]))
    var most = a.i6 if a.i6 < n - 1 and not deq(off, D64_ZERO) else a.i6 - 1
    var last = dfactorial(a.i6)
    for v in range(from_v, min(from_v + IP_BLOCK, curves)):  # this block's curves
        var before = v // a.i9
        var after = v - before * a.i9
        var c = w.unsafe_offset(a.i1).unsafe_offset(before * n * a.i9).unsafe_offset(after)
        var held = c[unsafe_offset=near * a.i9]
        var p = Array[UInt64, POLY_ORDERS](fill=D64_ZERO)
        for m in range(most + 1):  # r's orders
            var sum = D64_ZERO
            for j in range(n):  # the other nodes, in order
                if j == near:
                    continue
                var gap = dsub(x, nodes[unsafe_offset=j])
                var d = ddiv(dsub(c[unsafe_offset=j * a.i9], held), dsub(nodes[unsafe_offset=j], z))
                for l in range(m):
                    d = ddiv(dsub(p[l], d), gap)
                sum = dadd(sum, dmul(_rest_share(x, z, nodes[unsafe_offset=j], weights[unsafe_offset=j]), d))
            p[m] = ddiv(sum, total)
        var made = p[a.i6 - 1]
        if most == a.i6:
            made = dadd(made, dmul(off, p[a.i6]))
        w[unsafe_offset=a.i3 + (before * a.i10 + q) * a.i9 + after] = dcanon(dmul(last, made))


@always_inline
def ic_newton(v: Int, a: InterpArgs, w: StPtr):
    """IC_NEWTON. The divided differences of curve v of the values (A, n, B) at i1 over the i4 nodes at i0, at i2 + v n. A node
    given m times running is a point where the value and the m - 1 first derivatives are given, in that order."""
    var n = a.i4
    var x = w.unsafe_offset(a.i0)
    var before = v // a.i9
    var c = w.unsafe_offset(a.i1).unsafe_offset(before * n * a.i9).unsafe_offset(v - before * a.i9)
    var d = w.unsafe_offset(a.i2).unsafe_offset(v * n)
    var start = 0
    for i in range(n):
        if i > 0 and not deq(x[unsafe_offset=i], x[unsafe_offset=i - 1]):
            start = i
        d[unsafe_offset=i] = c[unsafe_offset=start * a.i9]
    var factorial = D64_ONE
    for j in range(1, n):  # the orders
        factorial = dmul(factorial, dfrom_int(j))
        for back in range(n - j):
            var i = n - 1 - back
            if deq(x[unsafe_offset=i], x[unsafe_offset=i - j]):
                var first = i - j
                while first > 0 and deq(x[unsafe_offset=first - 1], x[unsafe_offset=i]):  # the node's first place
                    first -= 1
                d[unsafe_offset=i] = ddiv(c[unsafe_offset=(first + j) * a.i9], factorial)
            else:
                d[unsafe_offset=i] = ddiv(dsub(d[unsafe_offset=i], d[unsafe_offset=i - 1]), dsub(x[unsafe_offset=i], x[unsafe_offset=i - j]))


@always_inline
def ic_newton_at(u: Int, a: InterpArgs, w: StPtr):
    """IC_NEWTON_AT. As IC_BARY, i1 the divided differences, a line of n a curve."""
    var curves = a.i8 * a.i9
    var blocks = ip_blocks(curves)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var n = a.i4
    var x = w[unsafe_offset=a.i2 + q]
    var last = dfactorial(a.i6)
    for v in range(from_v, min(from_v + IP_BLOCK, curves)):  # this block's curves
        var d = w.unsafe_offset(a.i1).unsafe_offset(v * n)
        var p = Array[UInt64, POLY_ORDERS](fill=D64_ZERO)
        for back in range(n):  # Horner's steps, each on the value and its derivatives over their factorials
            var i = n - 1 - back
            var gap = dsub(x, w[unsafe_offset=a.i0 + i])
            for down in range(a.i6):
                var m = a.i6 - down
                p[m] = dadd(dmul(p[m], gap), p[m - 1])
            p[0] = dadd(dmul(p[0], gap), d[unsafe_offset=i])
        var before = v // a.i9
        w[unsafe_offset=a.i3 + (before * a.i10 + q) * a.i9 + (v - before * a.i9)] = dcanon(dmul(last, p[a.i6]))


# EVERY ORDER AT ONCE. The two cells below are `ic_bary` and `ic_newton_at` with the orders in the answer's own words, where
# those two keep them in the frame: there one order is asked for at many curves, and the frame's registers and the place
# found once for a block of curves are what makes them fast; here each order is an answer, so none is computed twice and
# there is no most of them.


@always_inline
def _every_order(u: Int, a: InterpArgs, mut q: Int, mut v: Int, mut c_at: Int):
    """The point q, the curve v = a B + b and the place b of it in the values' last axes, of word u of (A, Q, B)."""
    var row = u // a.i9
    var before = row // a.i10
    q = row - before * a.i10
    c_at = u - row * a.i9
    v = before * a.i9 + c_at


@always_inline
def _over_factorials(orders: Int, p: StPtr, step: Int):
    """The orders' divided forms at p, `step` words apart, times their factorials."""
    var factorial = D64_ONE
    for m in range(orders):
        if m > 1:
            factorial = dmul(factorial, dfrom_int(m))
        p[unsafe_offset=m * step] = dcanon(dmul(factorial, p[unsafe_offset=m * step]))


@always_inline
def ic_bary_all(u: Int, a: InterpArgs, w: StPtr):
    """IC_BARY_ALL. The value and the first derivatives, i6 of them, at one point of one curve: word u of (A, Q, B) at i3 and
    the words A Q B further on each. The rest as IC_BARY's. The orders from i4 on, which such a polynomial does not have, are
    zeros."""
    var q = 0
    var v = 0
    var b = 0
    _every_order(u, a, q, v, b)
    var n = a.i4
    var x = w[unsafe_offset=a.i2 + q]
    var nodes = w.unsafe_offset(a.i0)
    var weights = w.unsafe_offset(a.i5)
    var c = w.unsafe_offset(a.i1).unsafe_offset((v - b) * n).unsafe_offset(b)
    var p = w.unsafe_offset(a.i3).unsafe_offset(u)
    var step = a.i8 * a.i9 * a.i10
    var orders = min(a.i6, n)
    var hit = -1
    var total = D64_ZERO
    for j in range(n):  # the node the point stands on, else the sum of the formula's shares
        if deq(x, nodes[unsafe_offset=j]):
            hit = j
        else:
            total = dadd(total, ddiv(weights[unsafe_offset=j], dsub(x, nodes[unsafe_offset=j])))
    if hit >= 0:
        p[unsafe_offset=0] = c[unsafe_offset=hit * a.i9]
    else:
        var sum = D64_ZERO
        for j in range(n):  # the nodes, in order
            sum = dadd(sum, dmul(ddiv(weights[unsafe_offset=j], dsub(x, nodes[unsafe_offset=j])), c[unsafe_offset=j * a.i9]))
        p[unsafe_offset=0] = ddiv(sum, total)
    if orders > 1:  # (`ic_bary`'s note: r's order m stands at the word of order m + 1 until all are made)
        var near = _nearest_node(x, nodes, n)
        var z = nodes[unsafe_offset=near]
        var off = dsub(x, z)
        var held = c[unsafe_offset=near * a.i9]
        var shares = D64_ZERO
        for j in range(n):  # the other nodes
            if j != near:
                shares = dadd(shares, _rest_share(x, z, nodes[unsafe_offset=j], weights[unsafe_offset=j]))
        var highest = D64_ZERO  # r's order orders - 1, 0 where r has none
        for m in range(orders if orders < n else orders - 1):  # r's orders
            var sum = D64_ZERO
            for j in range(n):  # the other nodes, in order
                if j == near:
                    continue
                var gap = dsub(x, nodes[unsafe_offset=j])
                var d = ddiv(dsub(c[unsafe_offset=j * a.i9], held), dsub(nodes[unsafe_offset=j], z))
                for l in range(m):
                    d = ddiv(dsub(p[unsafe_offset=(l + 1) * step], d), gap)
                sum = dadd(sum, dmul(_rest_share(x, z, nodes[unsafe_offset=j], weights[unsafe_offset=j]), d))
            if m == orders - 1:
                highest = ddiv(sum, shares)
            else:
                p[unsafe_offset=(m + 1) * step] = ddiv(sum, shares)
        for m in range(1, orders):
            var above = highest if m == orders - 1 else p[unsafe_offset=(m + 1) * step]
            p[unsafe_offset=m * step] = dadd(p[unsafe_offset=m * step], dmul(off, above))
    _over_factorials(orders, p, step)
    for m in range(orders, a.i6):
        p[unsafe_offset=m * step] = D64_ZERO


@always_inline
def ic_newton_all(u: Int, a: InterpArgs, w: StPtr):
    """IC_NEWTON_ALL. As IC_BARY_ALL, i1 the divided differences, a line of n a curve."""
    var q = 0
    var v = 0
    var b = 0
    _every_order(u, a, q, v, b)
    var n = a.i4
    var x = w[unsafe_offset=a.i2 + q]
    var d = w.unsafe_offset(a.i1).unsafe_offset(v * n)
    var p = w.unsafe_offset(a.i3).unsafe_offset(u)
    var step = a.i8 * a.i9 * a.i10
    var orders = min(a.i6, n)
    for m in range(a.i6):
        p[unsafe_offset=m * step] = D64_ZERO
    for back in range(n):  # Horner's steps, each on the value and its derivatives over their factorials
        var i = n - 1 - back
        var gap = dsub(x, w[unsafe_offset=a.i0 + i])
        for down in range(1, orders):
            var m = orders - down
            p[unsafe_offset=m * step] = dadd(dmul(p[unsafe_offset=m * step], gap), p[unsafe_offset=(m - 1) * step])
        p[unsafe_offset=0] = dadd(dmul(p[unsafe_offset=0], gap), d[unsafe_offset=i])
    _over_factorials(orders, p, step)


@always_inline
def ic_bary_more(u: Int, a: InterpArgs, w: StPtr):
    """IC_BARY_MORE. The weight of node u of the i4 nodes at i0 and the i6 new ones at i1 behind them, at i2 + u, from the
    old nodes' weights at i5. An old node's is its old one over its distances to the new nodes. A new node's is the first
    old one's times the ratios of the two nodes' distances to the other old nodes, over its own to the first and to the
    other new ones: the factor that all the old weights share is in it once, as in theirs. The distances divided by, i6 for
    each node, are each times the word i3."""
    var n = a.i4
    if u < n:
        var kept = w[unsafe_offset=a.i5 + u]
        for k in range(a.i6):  # the new nodes
            kept = ddiv(kept, dmul(w[unsafe_offset=a.i3], dsub(w[unsafe_offset=a.i0 + u], w[unsafe_offset=a.i1 + k])))
        w[unsafe_offset=a.i2 + u] = kept
        return
    var x = w[unsafe_offset=a.i1 + u - n]
    var first = w[unsafe_offset=a.i0]
    var weight = ddiv(w[unsafe_offset=a.i5], dmul(w[unsafe_offset=a.i3], dsub(x, first)))
    for k in range(1, n):  # the other old nodes
        weight = dmul(weight, ddiv(dsub(first, w[unsafe_offset=a.i0 + k]), dsub(x, w[unsafe_offset=a.i0 + k])))
    for k in range(a.i6):  # the other new ones
        if k != u - n:
            weight = ddiv(weight, dmul(w[unsafe_offset=a.i3], dsub(x, w[unsafe_offset=a.i1 + k])))
    w[unsafe_offset=a.i2 + u] = weight


@always_inline
def ic_newton_powers(v: Int, a: InterpArgs, w: StPtr):
    """IC_NEWTON_POWERS. Curve v's polynomial in powers of x, the highest first, at i3 + v n, from its divided differences
    (i1) over the i4 nodes at i0."""
    var n = a.i4
    var d = w.unsafe_offset(a.i1).unsafe_offset(v * n)
    var c = w.unsafe_offset(a.i3).unsafe_offset(v * n)
    c[unsafe_offset=0] = d[unsafe_offset=n - 1]
    for made in range(1, n):  # times (x - node), and the next difference
        var node = w[unsafe_offset=a.i0 + n - 1 - made]
        c[unsafe_offset=made] = D64_ZERO
        for back in range(made):
            var p = made - back
            c[unsafe_offset=p] = dsub(c[unsafe_offset=p], dmul(node, c[unsafe_offset=p - 1]))
        c[unsafe_offset=made] = dadd(c[unsafe_offset=made], d[unsafe_offset=n - 1 - made])


# ---------------------------------------------------------------- a rectangular grid


@always_inline
def _grid_outside(u: Int, a: InterpArgs, w: StPtr, head: StPtr, x: StPtr) -> Int:
    """0: evaluate at the point; 1: it has a NaN; 2: it lies outside the grid and takes the word i8, an odd curve the one after
    it (interpolate/admit.mojo `ip_outside_words`)."""
    var state = 0
    for d in range(a.i4):  # the axes
        var places = w.unsafe_offset(Int(head[unsafe_offset=d * GRID_HEAD + 1]))
        if disnan(x[unsafe_offset=d]):
            return 1
        if a.i7 == OUT_WORDS and (dlt(x[unsafe_offset=d], places[unsafe_offset=0]) or dgt(x[unsafe_offset=d], places[unsafe_offset=Int(head[unsafe_offset=d * GRID_HEAD]) - 1])):
            state = 2
    return state


@always_inline
def ic_grid(u: Int, a: InterpArgs, w: StPtr):
    """IC_GRID. The values (the grid, V) at i1 at point q of the Q x i4 at i2, unit q blocks + b, at i3, (Q, V): linear along
    each axis, or (i6 1) the nearest place, the lower one from halfway. i5 the axes' heads, GRID_HEAD integers each: the
    places n, where they are, the step between two of them among the grid's; i7, i8 what a point outside takes; i10 V."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var axes = a.i4
    var head = w.unsafe_offset(a.i5)
    var x = w.unsafe_offset(a.i2).unsafe_offset(q * axes)
    var count = min(IP_BLOCK, a.i10 - from_v)
    var dst = w.unsafe_offset(a.i3).unsafe_offset(q * a.i10).unsafe_offset(from_v)
    var state = _grid_outside(u, a, w, head, x)
    if state != 0:
        for v in range(count):
            dst[unsafe_offset=v] = D64_NAN if state == 1 else w[unsafe_offset=a.i8 + (v & 1)]
        return
    var share = Array[UInt64, GRID_AXES](fill=D64_ZERO)
    var step = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var at = 0
    for d in range(axes):  # the cell that holds the point
        var n = Int(head[unsafe_offset=d * GRID_HEAD])
        if n < 2:
            continue
        var places = w.unsafe_offset(Int(head[unsafe_offset=d * GRID_HEAD + 1]))
        var stride = Int(head[unsafe_offset=d * GRID_HEAD + 2])
        var low = pw_segment(places, n - 1, x[unsafe_offset=d])
        var part = ddiv(dsub(x[unsafe_offset=d], places[unsafe_offset=low]), dsub(places[unsafe_offset=low + 1], places[unsafe_offset=low]))
        if a.i6 != 0:
            low += 1 if dgt(part, D64_HALF) else 0
        else:
            share[d] = part
            step[d] = UInt64(stride)
        at += low * stride
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    var corners = 1 if a.i6 != 0 else 1 << axes
    for corner in range(corners):  # the cell's corners, the last axis fastest
        var weight = D64_ONE
        var place = at
        for d in range(axes):
            if (corner >> (axes - 1 - d)) & 1 == 1:
                weight = dmul(weight, share[d])
                place += Int(step[d])
            else:
                weight = dmul(weight, dsub(D64_ONE, share[d]))
        if deq(weight, D64_ZERO):  # (a corner of no weight: its value, a NaN too, plays no part)
            continue
        var c = w.unsafe_offset(a.i1).unsafe_offset(place * a.i10).unsafe_offset(from_v)
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(weight, c[unsafe_offset=v]))
    for v in range(count):
        dst[unsafe_offset=v] = dcanon(sums[v])


@always_inline
def ic_grid_spline(u: Int, a: InterpArgs, w: StPtr):
    """IC_GRID_SPLINE. As IC_GRID, i1 the coefficients of the tensor product of B-splines of degree i6, each head's second
    integer the axis's knots, i9 its points' places (heads of the same form)."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var axes = a.i4
    var k = a.i6
    var head = w.unsafe_offset(a.i5)
    var x = w.unsafe_offset(a.i2).unsafe_offset(q * axes)
    var count = min(IP_BLOCK, a.i10 - from_v)
    var dst = w.unsafe_offset(a.i3).unsafe_offset(q * a.i10).unsafe_offset(from_v)
    var state = _grid_outside(u, a, w, w.unsafe_offset(a.i9), x)
    if state != 0:
        for v in range(count):
            dst[unsafe_offset=v] = D64_NAN if state == 1 else w[unsafe_offset=a.i8 + (v & 1)]
        return
    var weights = Array[UInt64, _GRID_WEIGHTS](fill=D64_ZERO)
    var digit = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var at = 0
    var terms = 1
    for d in range(axes):  # each axis's B-splines there
        var t = w.unsafe_offset(Int(head[unsafe_offset=d * GRID_HEAD + 1]))
        var ell = bs_interval(t, k, Int(head[unsafe_offset=d * GRID_HEAD]), x[unsafe_offset=d])
        bs_basis(t, x[unsafe_offset=d], k, ell, 0, h)
        for j in range(k + 1):
            weights[d * 6 + j] = h[j]
        at += (ell - k) * Int(head[unsafe_offset=d * GRID_HEAD + 2])
        terms *= k + 1
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    for term in range(terms):  # the products, the last axis fastest
        var weight = D64_ONE
        var place = at
        for d in range(axes):
            weight = dmul(weight, weights[d * 6 + Int(digit[d])])
            place += Int(digit[d]) * Int(head[unsafe_offset=d * GRID_HEAD + 2])
        var c = w.unsafe_offset(a.i1).unsafe_offset(place * a.i10).unsafe_offset(from_v)
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(weight, c[unsafe_offset=v]))
        var d = axes - 1
        while d >= 0:  # the next product
            digit[d] += 1
            if Int(digit[d]) <= k:
                break
            digit[d] = UInt64(0)
            d -= 1
    for v in range(count):
        dst[unsafe_offset=v] = dcanon(sums[v])


@always_inline
def ic_grid_pchip(u: Int, a: InterpArgs, w: StPtr):
    """IC_GRID_PCHIP. As IC_GRID, unit q V + v: the monotone cubic along the last axis at each place of the others, then along
    the one before of those values, and so on. A cubic's two slopes need four neighbouring places (each axis has four or
    more), so 4^axes values are read, kept four an axis."""
    var q = u // a.i10
    var v = u - q * a.i10
    var axes = a.i4
    var head = w.unsafe_offset(a.i5)
    var x = w.unsafe_offset(a.i2).unsafe_offset(q * axes)
    var state = _grid_outside(u, a, w, head, x)
    if state != 0:
        w[unsafe_offset=a.i3 + u] = D64_NAN if state == 1 else w[unsafe_offset=a.i8 + (v & 1)]
        return
    var held = Array[UInt64, GRID_AXES * 4](fill=D64_ZERO)
    var first = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var inside = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var digit = Array[UInt64, GRID_AXES](fill=UInt64(0))
    var values = 1
    for d in range(axes):  # the four places an axis
        var n = Int(head[unsafe_offset=d * GRID_HEAD])
        var low = pw_segment(w.unsafe_offset(Int(head[unsafe_offset=d * GRID_HEAD + 1])), n - 1, x[unsafe_offset=d])
        var start = min(max(low - 1, 0), n - 4)
        first[d] = UInt64(start)
        inside[d] = UInt64(low - start)
        values *= 4
    var result = D64_ZERO
    for value in range(values):  # the values, the last axis fastest
        var place = 0
        for d in range(axes):
            place += (Int(first[d]) + Int(digit[d])) * Int(head[unsafe_offset=d * GRID_HEAD + 2])
        var made = w[unsafe_offset=a.i1 + place * a.i10 + v]
        var d = axes - 1
        while d >= 0:  # four values of an axis make one of the axis before
            var place_in = Int(digit[d])
            held[d * 4 + place_in] = made
            if place_in < 3:
                digit[d] += 1
                break
            digit[d] = UInt64(0)
            var p = w.unsafe_offset(Int(head[unsafe_offset=d * GRID_HEAD + 1])).unsafe_offset(Int(first[d]))
            var i = Int(inside[d])
            var h = Array[UInt64, 3](fill=D64_ZERO)
            var m = Array[UInt64, 3](fill=D64_ZERO)
            for j in range(3):
                h[j] = dsub(p[unsafe_offset=j + 1], p[unsafe_offset=j])
                m[j] = ddiv(dsub(held[d * 4 + j + 1], held[d * 4 + j]), h[j])
            var d0 = pchip_end(h[0], h[1], m[0], m[1]) if i == 0 else pchip_middle(h[i - 1], h[i], m[i - 1], m[i])
            var d1 = pchip_end(h[2], h[1], m[2], m[1]) if i == 2 else pchip_middle(h[i], h[i + 1], m[i], m[i + 1])
            var c3 = D64_ZERO
            var c2 = D64_ZERO
            var y0 = held[d * 4 + i]
            hermite_powers(h[i], y0, held[d * 4 + i + 1], d0, d1, c3, c2)
            var z = dsub(x[unsafe_offset=d], p[unsafe_offset=i])
            made = dadd(dmul(dadd(dmul(dadd(dmul(c3, z), c2), z), d0), z), y0)
            result = made
            d -= 1
    w[unsafe_offset=a.i3 + u] = dcanon(result)


# ---------------------------------------------------------------- the nearest point


@always_inline
def ic_within(q: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_WITHIN. The V values of point q at i2 are NaN where its nearest point, mp[q], does not lie nearer than the word
    i3 + d (scipy's distance_upper_bound). i0 the points, i1 the points asked for, d = i4 coordinates each, measured in the d
    words at i3; the word i3 + d + 1 the norm's p, i5 which: 1 and 2 those, 0 the largest coordinate, 3 any other. i10 V."""
    var d = a.i4
    var x = w.unsafe_offset(a.i1).unsafe_offset(q * d)
    var p = w.unsafe_offset(a.i0).unsafe_offset(Int(mp[unsafe_offset=q]) * d)
    var sum = D64_ZERO
    var most = D64_ZERO
    for e in range(d):
        var far = ddiv(dabs(dsub(x[unsafe_offset=e], p[unsafe_offset=e])), w[unsafe_offset=a.i3 + e])
        most = dmax(most, far)
        if a.i5 == 1:
            sum = dadd(sum, far)
        elif a.i5 == 2:
            sum = dadd(sum, dmul(far, far))
    if a.i5 == 0:
        sum = most
    elif a.i5 == 2:
        sum = dsqrt(sum)
    elif a.i5 == 3 and dgt(most, D64_ZERO):  # over the largest coordinate, so that no power leaves float64
        var power = w[unsafe_offset=a.i3 + d + 1]
        for e in range(d):
            var share = ddiv(ddiv(dabs(dsub(x[unsafe_offset=e], p[unsafe_offset=e])), w[unsafe_offset=a.i3 + e]), most)
            if dgt(share, D64_ZERO):
                sum = dadd(sum, dexp(dmul(power, dlog(share))))
        sum = dmul(most, dexp(ddiv(dlog(sum), power)))
    if dlt(sum, w[unsafe_offset=a.i3 + d]):
        return
    var dst = w.unsafe_offset(a.i2).unsafe_offset(q * a.i10)
    for v in range(a.i10):
        dst[unsafe_offset=v] = D64_NAN


# ---------------------------------------------------------------- radial basis functions


@always_inline
def _radial[CLASS: Int](kind: Int, s2: D64) -> D64:
    """The function RBF_* at the square s2 of the scaled distance. CLASS: 1 the one with a logarithm, 2 the exponential, 0
    the others, made of a root and products."""
    comptime if CLASS == RBF_LOG:
        if deq(s2, D64_ZERO):
            return D64_ZERO
        return dmul(D64_HALF, dmul(s2, dlog(s2)))
    elif CLASS == RBF_EXP:
        return dexp(dneg(s2))
    else:
        if kind == RBF_INVERSE_QUADRATIC:
            return ddiv(D64_ONE, dadd(D64_ONE, s2))
        if kind <= RBF_QUINTIC:
            var r = dsqrt(s2)
            if kind == RBF_LINEAR:
                return dneg(r)
            if kind == RBF_CUBIC:
                return dmul(s2, r)
            return dneg(dmul(dmul(s2, s2), r))
        var root = dsqrt(dadd(D64_ONE, s2))
        return ddiv(D64_ONE, root) if kind == RBF_INVERSE_MULTIQUADRIC else dneg(root)


@always_inline
def _far(x: StPtr, y: StPtr, d: Int, scale2: D64) -> D64:
    """The square of the distance between two points of d numbers, times scale2."""
    var sum = D64_ZERO
    for k in range(d):
        var gap = dsub(x[unsafe_offset=k], y[unsafe_offset=k])
        sum = dadd(sum, dmul(gap, gap))
    return dmul(scale2, sum)


@always_inline
def _monomial(x: StPtr, powers: StPtr, frame: StPtr, d: Int) -> D64:
    """The product of the shifted and scaled coordinates of x, each to its power (integers). frame: d shifts, d scales."""
    var product = D64_ONE
    for k in range(d):
        var z = ddiv(dsub(x[unsafe_offset=k], frame[unsafe_offset=k]), frame[unsafe_offset=d + k])
        for e in range(Int(powers[unsafe_offset=k])):
            product = dmul(product, z)
    return product


@always_inline
def _member(a: InterpArgs, mp: I32Ptr, system: Int, i: Int) -> Int:
    """The data point that is member i of a system: mp's (i9 1), or the i-th."""
    return Int(mp[unsafe_offset=system * a.i4 + i]) if a.i9 != 0 else i


@always_inline
def ic_rbf_frame(u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr):
    """IC_RBF_FRAME. Unit g d + k: the middle and the half range of coordinate k over system g's points (1 where it is 0),
    at i2 + 2 d g + k and d words on. i0 the points, i4 a system's points, i5 d, i9 as `_member`'s."""
    var d = a.i5
    var g = u // d
    var k = u - g * d
    var low = w[unsafe_offset=a.i0 + _member(a, mp, g, 0) * d + k]
    var high = low
    for i in range(1, a.i4):  # the system's points
        var x = w[unsafe_offset=a.i0 + _member(a, mp, g, i) * d + k]
        low = dmin(low, x)
        high = dmax(high, x)
    var half = dmul(D64_HALF, dsub(high, low))
    w[unsafe_offset=a.i2 + 2 * d * g + k] = dmul(D64_HALF, dadd(high, low))
    w[unsafe_offset=a.i2 + 2 * d * g + d + k] = D64_ONE if deq(half, D64_ZERO) else half


@always_inline
def ic_rbf_row[CLASS: Int](u: Int, a: InterpArgs, w: StPtr, s: StPtr, mp: I32Ptr):
    """IC_RBF_ROW. Row i of system g, unit g N + i, N = i4 + i6: the kernel's values with the smoothing on the diagonal, the
    monomials beside and below them (0 where both are monomials: s begins as zeros), N words a row. i0 the points, i1 the
    i6 monomials' powers, i2 the frames, i3 the smoothing, i5 d, i7 the kind, i8 the square of the scale (a word)."""
    var m = a.i4
    var order = m + a.i6
    var g = u // order
    var i = u - g * order
    var d = a.i5
    var frame = w.unsafe_offset(a.i2).unsafe_offset(2 * d * g)
    var row = s.unsafe_offset((g * order + i) * order)
    if i < m:
        var own = _member(a, mp, g, i)
        var x = w.unsafe_offset(a.i0).unsafe_offset(own * d)
        for j in range(m):  # the points
            var value = _radial[CLASS](a.i7, _far(x, w.unsafe_offset(a.i0).unsafe_offset(_member(a, mp, g, j) * d), d, w[unsafe_offset=a.i8]))
            if i == j:
                value = dadd(value, w[unsafe_offset=a.i3 + own])
            row[unsafe_offset=j] = value
        for r in range(a.i6):  # the monomials
            row[unsafe_offset=m + r] = _monomial(x, w.unsafe_offset(a.i1).unsafe_offset(r * d), frame, d)
    else:
        for j in range(m):
            row[unsafe_offset=j] = _monomial(w.unsafe_offset(a.i0).unsafe_offset(_member(a, mp, g, j) * d), w.unsafe_offset(a.i1).unsafe_offset((i - m) * d), frame, d)


@always_inline
def ic_rbf_side(u: Int, a: InterpArgs, w: StPtr, y: StPtr, mp: I32Ptr):
    """IC_RBF_SIDE. Word i of line g V + v of y, unit (g V + v) N + i: member i's datum of curve v (i3 the data, (n, V)), 0 for
    a monomial's equation. i10 V."""
    var order = a.i4 + a.i6
    var line = u // order
    var i = u - line * order
    var g = line // a.i10
    y[unsafe_offset=u] = w[unsafe_offset=a.i3 + _member(a, mp, g, i) * a.i10 + (line - g * a.i10)] if i < a.i4 else D64_ZERO


@always_inline
def ic_rbf_at[CLASS: Int](u: Int, a: InterpArgs, w: StPtr, y: StPtr, mp: I32Ptr):
    """IC_RBF_AT. The values at point q, unit q blocks + b, at i11, (Q, V): the kernels and the monomials there times the
    solution's lines. i3 the points asked for; with i9 1 point q has its own system q, else all take system 0."""
    var blocks = ip_blocks(a.i10)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var count = min(IP_BLOCK, a.i10 - from_v)
    var m = a.i4
    var order = m + a.i6
    var d = a.i5
    var g = q if a.i9 != 0 else 0
    var x = w.unsafe_offset(a.i3).unsafe_offset(q * d)
    var frame = w.unsafe_offset(a.i2).unsafe_offset(2 * d * g)
    var lines = y.unsafe_offset((g * a.i10 + from_v) * order)
    var sums = Array[UInt64, IP_BLOCK](fill=D64_ZERO)
    for i in range(order):  # the kernels, then the monomials
        var value: D64
        if i < m:
            value = _radial[CLASS](a.i7, _far(x, w.unsafe_offset(a.i0).unsafe_offset(_member(a, mp, g, i) * d), d, w[unsafe_offset=a.i8]))
        else:
            value = _monomial(x, w.unsafe_offset(a.i1).unsafe_offset((i - m) * d), frame, d)
        for v in range(count):  # this block's curves
            sums[v] = dadd(sums[v], dmul(value, lines[unsafe_offset=v * order + i]))
    for v in range(count):
        w[unsafe_offset=a.i11 + q * a.i10 + from_v + v] = dcanon(sums[v])
