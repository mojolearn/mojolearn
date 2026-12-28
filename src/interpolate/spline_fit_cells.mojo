# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""B-SPLINES (lane w764): their values, the equations of a spline through data, the normal equations of a least-squares
one with the penalty on the jumps of its highest derivative, a spline's derivative, antiderivative, further knots and
pieces, and the smoothing spline of Reinsch with its cross-validation score. Each function is one unit of a launch
(interpolate/words.mojo IC_*), called by interpolate/cells.mojo `interp_cell` on the host and in a kernel. The B-splines
at a point are core/spline_cells.mojo `bs_rows`.

Float64 words in one fixed order; no allocation, no state."""
from cholesky.trsm_cell import trsm_term_d64
from core.d64_words import (
    D64, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dadd, dcanon, ddiv, deq, dfrom_int, dgt, dlt, dmul, dneg, dsub,
)
from core.spline_cells import SPLINE_WIDE, bs_interval, bs_rows, row_at
from decomposition.structured_cells import StPtr
from interpolate.piece_cells import ip_outside
from interpolate.words import IP_BLOCK, InterpArgs, OUT_WORDS, ip_blocks
from x_decomp.cells import I32Ptr

comptime _THREE = UInt64(0x4008000000000000)
comptime _SIX = UInt64(0x4018000000000000)


@always_inline
def ic_bspline[LENT: Bool](u: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_BSPLINE. i0 the knots, i1 the coefficients (A, n, B), i2 the Q points, i3 the answers (A, Q, B), i4 n, i5 k, i6
    the derivative's order, i7 what a point outside [t[k], t[n]] takes (OUT_*), i8 A, i9 B, i10 Q, i11 the step between two
    answers; OUT_WORDS: word i12 below, i12 + 1 above, an odd curve those two further. Unit q blocks + b: point q, curves IP_BLOCK b on: the interval and
    the B-splines are found once for them."""
    var curves = a.i8 * a.i9
    var blocks = ip_blocks(curves)
    var q = u // blocks
    var from_v = (u - q * blocks) * IP_BLOCK
    var t = w.unsafe_offset(a.i0)
    var n = a.i4
    var k = a.i5
    var state = 0
    var x = ip_outside(a.i7, w[unsafe_offset=a.i2 + q], t[unsafe_offset=k], t[unsafe_offset=n], state)
    var word = D64_NAN
    var beside = D64_NAN  # an odd curve's: the second part of a complex number
    if a.i7 == OUT_WORDS and state == 1:
        if dlt(x, t[unsafe_offset=k]):
            word = w[unsafe_offset=a.i12]
            beside = w[unsafe_offset=a.i12 + 2]
        elif dgt(x, t[unsafe_offset=n]):
            word = w[unsafe_offset=a.i12 + 1]
            beside = w[unsafe_offset=a.i12 + 3]
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var ell = k
    if state == 0 and a.i6 <= k:
        ell = bs_interval(t, k, n, x)
        bs_rows[LENT](t, x, k, ell, a.i6, h, lent)
    for v in range(from_v, min(from_v + IP_BLOCK, curves)):  # this block's curves
        var before = v // a.i9
        var after = v - before * a.i9
        var c = w.unsafe_offset(a.i1 + (before * n + ell - k) * a.i9 + after)
        var sum = D64_ZERO
        if state == 1:
            sum = word if v & 1 == 0 else beside
        elif state == 0 and a.i6 <= k:
            for j in range(k + 1):  # the B-splines there
                sum = dadd(sum, dmul(row_at[LENT](h, lent, j), c[unsafe_offset=j * a.i9]))
        w[unsafe_offset=a.i3 + ((before * a.i10 + q) * a.i9 + after) * a.i11] = dcanon(sum)


# ---------------------------------------------------------------- a spline through data


@always_inline
def ic_collocation[LENT: Bool](r: Int, a: InterpArgs, w: StPtr, s: StPtr, lent: StPtr):
    """IC_COLLOCATION. Equation r of N = i4 into the band s of the solver's LU (k diagonals a side and k rows for the fill:
    entry (r, j) at (2 k + r - j) N + j). i0 the knots, i1 the i7 data sites, i5 k, i6 how many conditions stand before
    the data; i8 the conditions' orders (integers): those at the first site, then those at the last."""
    var order = a.i4
    var k = a.i5
    var nu = 0
    var x: D64
    if r < a.i6:
        x = w[unsafe_offset=a.i1]
        nu = Int(w[unsafe_offset=a.i8 + r])
    elif r < a.i6 + a.i7:
        x = w[unsafe_offset=a.i1 + r - a.i6]
    else:
        x = w[unsafe_offset=a.i1 + a.i7 - 1]
        nu = Int(w[unsafe_offset=a.i8 + r - a.i7])
    var t = w.unsafe_offset(a.i0)
    var ell = bs_interval(t, k, order, x)
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    bs_rows[LENT](t, x, k, ell, nu, h, lent)
    for j in range(k + 1):  # the B-splines there
        var col = ell - k + j
        var off = r - col
        if off >= -k and off <= k:
            s[unsafe_offset=(2 * k + off) * order + col] = row_at[LENT](h, lent, j)


@always_inline
def ic_lines(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_LINES. i11 0: unit v N + r is word r of line v of y: a condition's value (i7: (i6, V)), a datum of the values
    (A, n, B) at i1, or a condition's value at the last site (i8). i11 1: the lines back as values (A, N, B) at i3. i4 n,
    i5 N, i9 B, i10 V."""
    var order = a.i5
    var v = u // order
    var r = u - v * order
    var before = v // a.i9
    var after = v - before * a.i9
    if a.i11 != 0:
        w[unsafe_offset=a.i3 + (before * order + r) * a.i9 + after] = dcanon(y[unsafe_offset=u])
    elif r < a.i6:
        y[unsafe_offset=u] = w[unsafe_offset=a.i7 + r * a.i10 + v]
    elif r < a.i6 + a.i4:
        y[unsafe_offset=u] = w[unsafe_offset=a.i1 + (before * a.i4 + r - a.i6) * a.i9 + after]
    else:
        y[unsafe_offset=u] = w[unsafe_offset=a.i8 + (r - a.i6 - a.i4) * a.i10 + v]


# ---------------------------------------------------------------- least squares


@always_inline
def ic_basis[LENT: Bool](j: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_BASIS. Data site j's row of the table at i2, k + 2 words: the first B-spline that is not zero there (an integer),
    then the k + 1 values times the site's weight (i3; below 0: none). i0 the knots, i1 the sites, i4 n, i5 k."""
    var k = a.i5
    var t = w.unsafe_offset(a.i0)
    var x = w[unsafe_offset=a.i1 + j]
    var ell = bs_interval(t, k, a.i4, x)
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    bs_rows[LENT](t, x, k, ell, 0, h, lent)
    var dst = w.unsafe_offset(a.i2).unsafe_offset(j * (k + 2))
    dst[unsafe_offset=0] = UInt64(ell - k)
    for e in range(k + 1):
        var one = row_at[LENT](h, lent, e)
        dst[unsafe_offset=1 + e] = dmul(one, w[unsafe_offset=a.i3 + j]) if a.i3 >= 0 else one


@always_inline
def _site_from(table: StPtr, step: Int, m: Int, first: Int) -> Int:
    """The first of the m sites, ascending, whose first B-spline is `first` or a later one; m where there is none."""
    var low = -1
    var high = m
    while high - low > 1:  # the halvings
        var middle = (low + high) // 2
        if Int(table[unsafe_offset=middle * step]) >= first:
            high = middle
        else:
            low = middle
    return high


@always_inline
def ic_normal(u: Int, a: InterpArgs, w: StPtr):
    """IC_NORMAL. Run r of entry (e, j) of the normal equations, unit (e n + j) R + r, at i8 + u: for e <= k the product
    of columns j and j + e of the weighted table, for e = k + 1 + v that of column j and curve v's weighted data. i1 the
    values (A, m, B), i2 the table, i3 the weights, i4 n, i5 k, i6 m, i7 R, i9 B. A column's sites are cut into R runs of
    one length, each ascending. i10: the units begin with that e (k + 1: the data's products alone)."""
    var runs = a.i7
    var entry = u // runs
    var run = u - entry * runs
    entry += a.i10 * a.i4
    var e = entry // a.i4
    var j = entry - e * a.i4
    var k = a.i5
    var step = k + 2
    var table = w.unsafe_offset(a.i2)
    var begin = _site_from(table, step, a.i6, j - k)
    var end = _site_from(table, step, a.i6, j + 1)
    var chunk = (end - begin + runs - 1) // runs
    var sum = D64_ZERO
    var before = 0
    var after = 0
    if e > k:
        before = (e - k - 1) // a.i9
        after = e - k - 1 - before * a.i9
    for i in range(begin + run * chunk, min(begin + (run + 1) * chunk, end)):  # this run's sites
        var row = table.unsafe_offset(i * step)
        var place = j - Int(row[unsafe_offset=0])
        if e > k:
            var datum = dmul(w[unsafe_offset=a.i3 + i], w[unsafe_offset=a.i1 + (before * a.i6 + i) * a.i9 + after])
            sum = dadd(sum, dmul(row[unsafe_offset=1 + place], datum))
        elif place + e <= k:
            sum = dadd(sum, dmul(row[unsafe_offset=1 + place], row[unsafe_offset=1 + place + e]))
    w[unsafe_offset=a.i8 + entry * runs + run] = sum


@always_inline
def ic_normal_join(u: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr):
    """IC_NORMAL_JOIN. Unit e n + j: for e <= U = i6 the entry (j + e, j) of the matrix, into its lower band s (row e), the
    runs added in order and the penalty's part with them; for e = U + 1 + v word j of line v of y. i2 the runs, i4 n, i5
    k, i7 R, i3 the jumps (g = i8 rows of k + 2 words, row q over the B-splines q on), i9 the word that multiplies their
    products (g 0: none). i10 above 0, a step of the solve (`LeastSquares.refine`): the units begin with that e, U + 1, and
    word j is less the jumps' part of the equations at the coefficients, line v of n words at i0."""
    var n = a.i4
    var k = a.i5
    var e = u // n
    var j = u - e * n
    e += a.i10
    var sum = D64_ZERO
    var part = e if e <= a.i6 else e - a.i6 + k
    if part != k + 1 or e > a.i6:
        for r in range(a.i7):  # the runs, in order
            sum = dadd(sum, w[unsafe_offset=a.i2 + (part * n + j) * a.i7 + r])
    if e > a.i6:
        var line = (e - a.i6 - 1) * n
        if a.i10 > 0 and a.i8 > 0:
            var pull = D64_ZERO
            for q in range(max(j - k - 1, 0), min(j, a.i8 - 1) + 1):  # the knots whose jumps hold it
                var row = w.unsafe_offset(a.i3).unsafe_offset(q * (k + 2))
                var jump = D64_ZERO
                for l in range(k + 2):
                    jump = dadd(jump, dmul(row[unsafe_offset=l], w[unsafe_offset=a.i0 + line + q + l]))
                pull = dadd(pull, dmul(row[unsafe_offset=j - q], jump))
            sum = dsub(sum, dmul(w[unsafe_offset=a.i9], pull))
        y[unsafe_offset=line + j] = sum
        return
    if a.i8 > 0:
        var jumps = D64_ZERO
        for q in range(max(j + e - k - 1, 0), min(j, a.i8 - 1) + 1):  # the knots whose jumps hold both
            var row = w.unsafe_offset(a.i3).unsafe_offset(q * (k + 2))
            jumps = dadd(jumps, dmul(row[unsafe_offset=j - q], row[unsafe_offset=j + e - q]))
        sum = dadd(sum, dmul(w[unsafe_offset=a.i9], jumps))
    s[unsafe_offset=u] = sum


@always_inline
def ic_jump[LENT: Bool](q: Int, a: InterpArgs, w: StPtr, lent: StPtr):
    """IC_JUMP. The jumps of the k-th derivatives at interior knot t[k + 1 + q] of the k + 2 B-splines q .. q + k + 1, at
    i2 + q (k + 2). i0 the knots, i5 k."""
    var k = a.i5
    var t = w.unsafe_offset(a.i0)
    var ell = k + 1 + q
    var left = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var right = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var beside = lent.unsafe_offset(k + 1) if LENT else lent  # the second row
    bs_rows[LENT](t, t[unsafe_offset=ell], k, ell - 1, k, left, lent)
    bs_rows[LENT](t, t[unsafe_offset=ell], k, ell, k, right, beside)
    var dst = w.unsafe_offset(a.i2).unsafe_offset(q * (k + 2))
    dst[unsafe_offset=0] = dneg(row_at[LENT](left, lent, 0))
    for j in range(1, k + 1):
        dst[unsafe_offset=j] = dsub(row_at[LENT](right, beside, j - 1), row_at[LENT](left, lent, j))
    dst[unsafe_offset=k + 1] = row_at[LENT](right, beside, k)


@always_inline
def ic_residual(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_RESIDUAL. Run r of the sum of (weight (datum - spline))^2 over the sites of knot interval g, unit g R + r, at i8 +
    u. i1 the m data, i2 the table, i3 the weights, i5 k, i6 m, i7 R; the coefficients are line 0 of y."""
    var runs = a.i7
    var g = u // runs
    var run = u - g * runs
    var step = a.i5 + 2
    var table = w.unsafe_offset(a.i2)
    var begin = _site_from(table, step, a.i6, g)
    var end = _site_from(table, step, a.i6, g + 1)
    var chunk = (end - begin + runs - 1) // runs
    var sum = D64_ZERO
    for i in range(begin + run * chunk, min(begin + (run + 1) * chunk, end)):  # this run's sites
        var row = table.unsafe_offset(i * step)
        var rest = dmul(w[unsafe_offset=a.i3 + i], w[unsafe_offset=a.i1 + i])
        for e in range(a.i5 + 1):
            rest = dsub(rest, dmul(row[unsafe_offset=1 + e], y[unsafe_offset=g + e]))
        sum = dadd(sum, dmul(rest, rest))
    w[unsafe_offset=a.i8 + u] = sum


# ---------------------------------------------------------------- a spline's calculus


@always_inline
def ic_spline_shift(u: Int, a: InterpArgs, w: StPtr):
    """IC_SPLINE_SHIFT. Unit i V + v. i0 the knots, i1 the coefficients (n, V), i2 the answer, i4 n, i5 k, i10 V. i6 0: the
    derivative's coefficient i of n - 1; 1: coefficient i + 1 of the antiderivative less the one before it (IC_SCAN adds
    them up)."""
    var i = u // a.i10
    var t = w.unsafe_offset(a.i0)
    var k = a.i5
    var own = w[unsafe_offset=a.i1 + u]
    if a.i6 != 0:
        w[unsafe_offset=a.i2 + u] = ddiv(dmul(own, dsub(t[unsafe_offset=i + k + 1], t[unsafe_offset=i])), dfrom_int(k + 1))
        return
    var width = dsub(t[unsafe_offset=i + k + 1], t[unsafe_offset=i + 1])
    var rise = dsub(w[unsafe_offset=a.i1 + u + a.i10], own)
    w[unsafe_offset=a.i2 + u] = D64_ZERO if deq(width, D64_ZERO) else dcanon(ddiv(dmul(dfrom_int(k), rise), width))


@always_inline
def ic_insert(u: Int, a: InterpArgs, w: StPtr):
    """IC_INSERT. Unit i V + v: coefficient i of n + 1 after one knot more at the word i7, in interval i6 (Boehm's rule). i0
    the old knots, i1 the old coefficients (n, V), i2 the answer, i5 k, i10 V."""
    var i = u // a.i10
    var k = a.i5
    var ell = a.i6
    var src = w.unsafe_offset(a.i1).unsafe_offset(u)
    if i <= ell - k:
        w[unsafe_offset=a.i2 + u] = src[unsafe_offset=0]
    elif i > ell:
        w[unsafe_offset=a.i2 + u] = w[unsafe_offset=a.i1 + u - a.i10]
    else:
        var t = w.unsafe_offset(a.i0)
        var share = ddiv(dsub(w[unsafe_offset=a.i7], t[unsafe_offset=i]), dsub(t[unsafe_offset=i + k], t[unsafe_offset=i]))
        w[unsafe_offset=a.i2 + u] = dcanon(dadd(dmul(share, src[unsafe_offset=0]), dmul(dsub(D64_ONE, share), w[unsafe_offset=a.i1 + u - a.i10])))


@always_inline
def ic_spline_piece[LENT: Bool](u: Int, a: InterpArgs, w: StPtr, mp: I32Ptr, lent: StPtr):
    """IC_SPLINE_PIECE. Unit i V + v: piece i of curve v in powers of x less its left end: the spline's derivatives there,
    each over its factorial, at i2, (k + 1, m, V), the highest power first. i0 the knots, i1 the coefficients (n, V), i4 m,
    i5 k, i10 V; mp[i] the knot interval of piece i."""
    var i = u // a.i10
    var v = u - i * a.i10
    var k = a.i5
    var t = w.unsafe_offset(a.i0)
    var ell = Int(mp[unsafe_offset=i])
    var c = w.unsafe_offset(a.i1).unsafe_offset((ell - k) * a.i10).unsafe_offset(v)
    var h = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)
    var factorial = D64_ONE
    for p in range(k + 1):  # the powers, the constant first
        bs_rows[LENT](t, t[unsafe_offset=ell], k, ell, p, h, lent)
        var sum = D64_ZERO
        for j in range(k + 1):
            sum = dadd(sum, dmul(row_at[LENT](h, lent, j), c[unsafe_offset=j * a.i10]))
        w[unsafe_offset=a.i2 + (k - p) * a.i4 * a.i10 + u] = dcanon(ddiv(sum, factorial))
        factorial = dmul(factorial, dfrom_int(p + 1))


@always_inline
def ic_blossom(u: Int, a: InterpArgs, w: StPtr):
    """IC_BLOSSOM. Unit i V + v, a word at i2 + u: coefficient i of the spline of degree i5 = k over the knots at i0 that has the
    m pieces at i1, (k + 1, m, V), in powers of x less the breakpoints at i3. i4 m, i10 V.

    A piece's polynomial has one symmetric form of k arguments, linear in each, that is the polynomial where all are x; the
    coefficient is that form at the k knots after the i-th, of any piece on which the i-th B-spline is not 0. Piece i, or
    the last, is one (scipy's from_power_basis takes the same)."""
    var i = u // a.i10
    var v = u - i * a.i10
    var k = a.i5
    var t = w.unsafe_offset(a.i0)
    var piece = min(i, a.i4 - 1)
    var start = w[unsafe_offset=a.i3 + piece]
    var sums = Array[UInt64, SPLINE_WIDE](fill=D64_ZERO)  # of the products of j of the k arguments
    sums[0] = D64_ONE
    for l in range(k):
        var gap = dsub(t[unsafe_offset=i + 1 + l], start)
        for back in range(l + 1):
            var j = l + 1 - back
            sums[j] = dadd(sums[j], dmul(gap, sums[j - 1]))
    var c = w.unsafe_offset(a.i1).unsafe_offset(piece * a.i10).unsafe_offset(v)
    var total = D64_ZERO
    var ways = 1  # k over j
    for j in range(k + 1):  # the powers
        total = dadd(total, ddiv(dmul(c[unsafe_offset=(k - j) * a.i4 * a.i10], sums[j]), dfrom_int(ways)))
        ways = ways * (k - j) // (j + 1)
    w[unsafe_offset=a.i2 + u] = dcanon(total)


@always_inline
def ic_miss(i: Int, a: InterpArgs, w: StPtr):
    """IC_MISS. Datum i's share of a fit's residual, at i4 + i: the square of its weight (i3) times what the spline's value
    (i2) lacks of it (i1)."""
    var part = dmul(w[unsafe_offset=a.i3 + i], dsub(w[unsafe_offset=a.i1 + i], w[unsafe_offset=a.i2 + i]))
    w[unsafe_offset=a.i4 + i] = dmul(part, part)


# ---------------------------------------------------------------- the smoothing spline


@always_inline
def _gap(x: StPtr, i: Int) -> D64:
    return dsub(x[unsafe_offset=i + 1], x[unsafe_offset=i])


@always_inline
def _bend(x: StPtr, j: Int, which: Int) -> D64:
    """The three entries of column j of Q (the second differences): rows j, j + 1, j + 2."""
    if which == 0:
        return ddiv(D64_ONE, _gap(x, j))
    if which == 2:
        return ddiv(D64_ONE, _gap(x, j + 1))
    return dneg(dadd(ddiv(D64_ONE, _gap(x, j)), ddiv(D64_ONE, _gap(x, j + 1))))


@always_inline
def _stiff(x: StPtr, order: Int, j: Int, e: Int) -> D64:
    """Entry (j + e, j) of R, the second derivatives' products (order n - 2)."""
    if j + e >= order or e > 1:
        return D64_ZERO
    if e == 0:
        return ddiv(dadd(_gap(x, j), _gap(x, j + 1)), _THREE)
    return ddiv(_gap(x, j + 1), _SIX)


@always_inline
def _bent(x: StPtr, weights: StPtr, order: Int, j: Int, e: Int) -> D64:
    """Entry (j + e, j) of Q^T W^-1 Q."""
    if j + e >= order:
        return D64_ZERO
    var sum = D64_ZERO
    for row in range(e, 3):  # the rows both columns hold
        sum = dadd(sum, ddiv(dmul(_bend(x, j, row), _bend(x, j + e, row - e)), weights[unsafe_offset=j + row]))
    return sum


@always_inline
def ic_smooth_row(u: Int, a: InterpArgs, w: StPtr, s: StPtr, y: StPtr):
    """IC_SMOOTH_ROW. Reinsch's equations for the second derivatives, order N = i4 - 2. The first 3 N i7 units: entry (j + e,
    j) of R + lam Q^T W^-1 Q into the lower band of system v of s (unit (3 v + e) N + j), lam the word i6 + v; then unit v N +
    j: word j of line v of y, the second differences of curve v of the values (A, n, B) at i1. i0 the n sites, i3 the
    weights, i9 B."""
    var order = a.i4 - 2
    var x = w.unsafe_offset(a.i0)
    var bands = 3 * order * a.i7
    if u >= bands:
        var v = (u - bands) // order
        var j = u - bands - v * order
        var before = v // a.i9
        var c = w.unsafe_offset(a.i1).unsafe_offset((before * a.i4 + j) * a.i9).unsafe_offset(v - before * a.i9)
        y[unsafe_offset=u - bands] = dsub(ddiv(dsub(c[unsafe_offset=2 * a.i9], c[unsafe_offset=a.i9]), _gap(x, j + 1)), ddiv(dsub(c[unsafe_offset=a.i9], c[unsafe_offset=0]), _gap(x, j)))
        return
    var row = u // order
    var j = u - row * order
    var v = row // 3
    s[unsafe_offset=u] = dadd(_stiff(x, order, j, row - 3 * v), dmul(w[unsafe_offset=a.i6 + v], _bent(x, w.unsafe_offset(a.i3), order, j, row - 3 * v)))


@always_inline
def _pulled(x: StPtr, n: Int, i: Int, g0: D64, g1: D64, g2: D64) -> D64:
    """Word i of Q g: g0, g1, g2 the words i - 2, i - 1 and i of g (zeros outside it)."""
    var right = D64_ZERO if i == n - 1 else ddiv(dsub(g2, g1), _gap(x, i))
    var left = D64_ZERO if i == 0 else ddiv(dsub(g1, g0), _gap(x, i - 1))
    return dsub(right, left)


@always_inline
def ic_smooth_value(u: Int, a: InterpArgs, w: StPtr, y: StPtr):
    """IC_SMOOTH_VALUE. Unit v n + i: the smoothing spline's value at site i of curve v, at i2 as values (1, n, V): the datum
    less lam / weight times Q g. The other words as IC_SMOOTH_ROW's (i7 1: one lam for all curves); i10 V."""
    var n = a.i4
    var order = n - 2
    var v = u // n
    var i = u - v * n
    var g = y.unsafe_offset(v * order)
    var g0 = g[unsafe_offset=i - 2] if i >= 2 else D64_ZERO
    var g1 = g[unsafe_offset=i - 1] if i >= 1 and i - 1 < order else D64_ZERO
    var g2 = g[unsafe_offset=i] if i < order else D64_ZERO
    var before = v // a.i9
    var datum = w[unsafe_offset=a.i1 + (before * n + i) * a.i9 + (v - before * a.i9)]
    var pull = dmul(ddiv(w[unsafe_offset=a.i6 + (v if a.i7 > 1 else 0)], w[unsafe_offset=a.i3 + i]), _pulled(w.unsafe_offset(a.i0), n, i, g0, g1, g2))
    w[unsafe_offset=a.i2 + i * a.i10 + v] = dsub(datum, pull)


@always_inline
def ic_gcv(u: Int, a: InterpArgs, w: StPtr):
    """IC_GCV. The generalized cross-validation score of the parameter at i6 + u, for curve v = u // i7, at i8 + u: the mean
    of the squared residuals over the square of the trace of I - A over n (Hutchinson and de Hoog: the trace needs only
    the inverse's band, found backwards from the factor's). i5 the scratch, 4 (n - 2) words a unit: the factor's pivots and
    two diagonals and the forward solution. A chain of n steps: one thread a parameter."""
    var n = a.i4
    var order = n - 2
    var x = w.unsafe_offset(a.i0)
    var weights = w.unsafe_offset(a.i3)
    var lam = w[unsafe_offset=a.i6 + u]
    var v = u // a.i7
    var before = v // a.i9
    var c = w.unsafe_offset(a.i1).unsafe_offset(before * n * a.i9).unsafe_offset(v - before * a.i9)
    var pivots = w.unsafe_offset(a.i5).unsafe_offset(u * 4 * order)
    var one = pivots.unsafe_offset(order)
    var two = one.unsafe_offset(order)
    var z = two.unsafe_offset(order)
    for j in range(order):  # the factor L D L^T and L z = Q^T y
        var d = dadd(_stiff(x, order, j, 0), dmul(lam, _bent(x, weights, order, j, 0)))
        var side = dadd(_stiff(x, order, j, 1), dmul(lam, _bent(x, weights, order, j, 1)))
        var r = dsub(ddiv(dsub(c[unsafe_offset=(j + 2) * a.i9], c[unsafe_offset=(j + 1) * a.i9]), _gap(x, j + 1)),
                     ddiv(dsub(c[unsafe_offset=(j + 1) * a.i9], c[unsafe_offset=j * a.i9]), _gap(x, j)))
        if j >= 1:
            var l1 = one[unsafe_offset=j - 1]
            var pushed = dmul(l1, pivots[unsafe_offset=j - 1])
            d = trsm_term_d64(l1, pushed, d)
            side = trsm_term_d64(two[unsafe_offset=j - 1], pushed, side)
            r = trsm_term_d64(l1, z[unsafe_offset=j - 1], r)
        if j >= 2:
            var l2 = two[unsafe_offset=j - 2]
            d = trsm_term_d64(dmul(l2, pivots[unsafe_offset=j - 2]), l2, d)
            r = trsm_term_d64(l2, z[unsafe_offset=j - 2], r)
        pivots[unsafe_offset=j] = d
        one[unsafe_offset=j] = ddiv(side, d)
        two[unsafe_offset=j] = ddiv(dmul(lam, _bent(x, weights, order, j, 2)), d)
        z[unsafe_offset=j] = r
    # backwards: g the second derivatives, (s00, s01, s02) the inverse's row j from its diagonal on
    var g1 = D64_ZERO
    var g2 = D64_ZERO
    var s11 = D64_ZERO
    var s12 = D64_ZERO
    var s22 = D64_ZERO
    var trace = D64_ZERO
    var squares = D64_ZERO
    for back in range(n):
        var j = order - 1 - back
        var g0 = D64_ZERO
        if j >= 0:
            var l1 = one[unsafe_offset=j]
            var l2 = two[unsafe_offset=j]
            g0 = trsm_term_d64(l2, g2, trsm_term_d64(l1, g1, ddiv(z[unsafe_offset=j], pivots[unsafe_offset=j])))
            var s02 = dneg(dadd(dmul(l1, s12), dmul(l2, s22)))
            var s01 = dneg(dadd(dmul(l1, s11), dmul(l2, s12)))
            var s00 = trsm_term_d64(l2, s02, trsm_term_d64(l1, s01, ddiv(D64_ONE, pivots[unsafe_offset=j])))
            var sides = dadd(dmul(_bent(x, weights, order, j, 1), s01), dmul(_bent(x, weights, order, j, 2), s02))
            trace = dadd(trace, dadd(dmul(_bent(x, weights, order, j, 0), s00), dmul(D64_TWO, sides)))
            s22 = s11
            s12 = s01
            s11 = s00
        var rest = dmul(ddiv(lam, weights[unsafe_offset=j + 2]), _pulled(x, n, j + 2, g0, g1, g2))
        squares = dadd(squares, dmul(rest, rest))
        g2 = g1
        g1 = g0
    var count = dfrom_int(n)
    var part = ddiv(dmul(lam, trace), count)
    w[unsafe_offset=a.i8 + u] = ddiv(ddiv(squares, count), dmul(part, part))
