# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF THE METHODS THAT PUT THE POINTS IN ORDER, analyze.rbd_fast, analyze.delta and analyze.pawn (sensitivity/words.mojo
lists the steps and their numbers; sensitivity/cells.mojo `sens_cell` is their one door).

A LINE of an order is one replicate and variable: line (r - first) d + j holds the places of replicate r's points in the order of
variable j, ties by their place. The keys are whole numbers that order as the numbers do (-0 as 0, no number last), the places int32, two a
word, and a pass of the merge is core/resample_index_map.mojo's `permutation_merge_place`.

ANALYZE.DELTA (Borgonovo 2007; Plischke, Borgonovo and Smith 2013). The points in the order of a variable are cut into M classes of
places floor(m N / M) .. floor((m + 1) N / M) - 1. With f the density of Y and f_m that of a class, delta = sum_m n_m / (2 N) of the
integral of |f - f_m|, by the trapezoidal rule at SENS_GRID points from the least to the largest Y. A density is a Gaussian kernel
estimate with Silverman's width. A class whose Y are all one number has no density, and f alone is integrated. The estimate less its
bootstrap bias is 2 delta - the mean of the replicates.

ANALYZE.PAWN (Pianosi and Wagener 2015, 2018): the largest distance between the distribution function of Y and that of the Y of the
points of one class of a variable, the classes cut at the variable's quantiles s / S.

No state, no allocation, no launch."""
from core.d64_words import (
    D64, D64_HALF, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, deq, dexp, dfrom_int, dgt, disnan, dle, dlt, dmax, dmul, dpow,
    dsqrt, dsub, dw,
)
from core.resample_index_map import draw_row_index, permutation_merge_place
from core.words_up import TailsP
from sensitivity.words import (
    SC_ACROSS, SC_ALONG, SC_BACK, SC_CLASS, SC_CLASS_GAP, SC_COUNT, SC_DELTA, SC_DENSITY, SC_DENSITY_OF, SC_EDGE, SC_EXTREME, SC_FIRST,
    SC_GAP, SC_KEYS, SC_LARGEST, SC_MERGE, SC_PLACES, SC_PUT, SC_RANKED, SC_SUMMARY, SC_UNBIAS, SC_WAVE_PULL, SC_WITHIN, SENS_BLOCK,
    SENS_GRID, wave_lines,
)

comptime _I32P = MutPointer[Int32, MutAnyOrigin]
comptime _SIGN = UInt64(0x8000000000000000)
comptime _INFINITE = UInt64(0x7FF0000000000000)
comptime _ROOT_TWO_PI = dw(2.5066282746310002)
comptime _FIFTH = dw(-0.2)
comptime _THREE_QUARTERS = dw(0.75)


@always_inline
def _n(p: TailsP, k: Int) -> Int:
    return Int(p[unsafe_offset=k])


@always_inline
def _key(x: D64) -> UInt64:
    """A whole number that orders as x does."""
    var size = x & ~_SIGN
    if size > _INFINITE:
        return ~UInt64(0)
    if size == UInt64(0):
        return _SIGN
    return ~x if x != size else x | _SIGN


@always_inline
def _point(p: TailsP, r: Int, k: Int) -> Int:
    """The point at place k of replicate r (`p`: as SC_KEYS)."""
    if r == _n(p, 3):
        return k
    return Int(draw_row_index(p[unsafe_offset=4], r, k, Int32(_n(p, 0))))


@always_inline
def _up_and_down(k: Int, n: Int) -> Int:
    """Place k of 0, 2, 4, .., 5, 3, 1: the places of an ascending order that go up and come back down."""
    var up = 2 * k
    return up if up < n else 2 * (n - 1 - k) + 1


# ---------------------------------------------------------------- the order, and Y along it


@always_inline
def _keys(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    var n = _n(p, 0)
    var d = _n(p, 1)
    var line = i // n
    var r = _n(p, 2) + line // d
    d0[unsafe_offset=i] = _key(a[unsafe_offset=_point(p, r, i - line * n) * d + line % d])


@always_inline
def _merge(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Place i of one pass: runs of `width` places joined two by two."""
    var n = _n(p, 0)
    var first = i // n * n
    permutation_merge_place(d0.unsafe_bitcast[Int32]().unsafe_offset(first), a.unsafe_bitcast[Int32]().unsafe_offset(first),
                            b.unsafe_offset(first), n, _n(p, 1), i - first)


@always_inline
def _along[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Y at place i of the order b."""
    var n = _n(p, 0)
    var line = i // n
    var k = i - line * n
    comptime if KIND == 1:
        k = _up_and_down(k, n)
    var place = Int(b.unsafe_bitcast[Int32]()[unsafe_offset=line * n + k])
    d0[unsafe_offset=i] = a[unsafe_offset=_point(p, _n(p, 2) + line // _n(p, 1), place)]


# ---------------------------------------------------------------- the gradient of analyze.rbd_fast


@always_inline
def _wave_pull(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, wave: TailsP):
    """The gradient c of the indices at place k of a curve y (`wave`: the cosines and then the sines of k turns over N). S = D / V / (1 - bias) less a constant, D twice the sum over the harmonics of
    |c_f|^2 and V the variance: dD / dy_k = (2 / N) (y's part at those frequencies)_k and dV / dy_k = (2 / N) (y_k - mean)."""
    var n = _n(p, 0)
    var harmonics = _n(p, 1)
    var lines = wave_lines(0, harmonics)
    var line = i // n
    var k = i - line * n
    var own = b.unsafe_offset(line * lines)
    var size = dfrom_int(n)
    var mean = ddiv(own[unsafe_offset=lines - 3], size)
    var variance = dsub(ddiv(own[unsafe_offset=lines - 2], size), dmul(mean, mean))
    var part = D64_ZERO  # half of y's part at place k, and half of D
    var power = D64_ZERO
    for q in range(harmonics):  # the frequencies
        var x = ddiv(own[unsafe_offset=2 * q], size)
        var y = ddiv(own[unsafe_offset=2 * q + 1], size)
        var turn = (q + 1) * k % n
        part = dadd(part, dadd(dmul(x, wave[unsafe_offset=turn]), dmul(y, wave[unsafe_offset=n + turn])))
        power = dadd(power, dadd(dmul(x, x), dmul(y, y)))
    var share = ddiv(dmul(D64_TWO, power), variance)
    var slope = dsub(dmul(D64_TWO, part), dmul(share, dsub(a[unsafe_offset=i], mean)))
    var over = dmul(variance, dfrom_int(n - 2 * harmonics))  # (V N (1 - bias share))
    d0[unsafe_offset=i] = ddiv(dmul(dmul(D64_TWO, slope), c[unsafe_offset=line]), over)


# ---------------------------------------------------------------- analyze.delta


@always_inline
def _extreme[KIND: Int](i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """The least or the largest of a run of SENS_BLOCK numbers."""
    var best = a[unsafe_offset=i * SENS_BLOCK]
    for k in range(i * SENS_BLOCK + 1, min((i + 1) * SENS_BLOCK, _n(p, 0))):  # the run
        var x = a[unsafe_offset=k]
        comptime if KIND == 0:
            best = x if dlt(x, best) else best
        else:
            best = x if dgt(x, best) else best
    d0[unsafe_offset=i] = best


@always_inline
def _width(squares: D64, n: Int) -> D64:
    """Silverman's width of a kernel estimate from n numbers whose squares about their mean add up to `squares`:
    (3 n / 4)^(-1/5) times their standard deviation (divisor n - 1)."""
    return dmul(dpow(dmul(_THREE_QUARTERS, dfrom_int(n)), _FIFTH), dsqrt(ddiv(squares, dfrom_int(n - 1))))


@always_inline
def _about(sums: TailsP, n: Int) -> D64:
    """The squares of n numbers about their mean, from their sum and the sum of their squares."""
    return dsub(sums[unsafe_offset=1], ddiv(dmul(sums[unsafe_offset=0], sums[unsafe_offset=0]), dfrom_int(n)))


@always_inline
def _grid(ends: TailsP, g: Int) -> D64:
    """Point g of the grid between two ends."""
    return dadd(ends[unsafe_offset=0], dmul(ddiv(dfrom_int(g), dfrom_int(SENS_GRID - 1)), dsub(ends[unsafe_offset=1], ends[unsafe_offset=0])))


@always_inline
def _bell(z: D64) -> D64:
    """exp(-z^2 / 2)."""
    return dexp(dmul(dmul(z, z), dsub(D64_ZERO, D64_HALF)))


@always_inline
def _bump(at: D64, y: D64, width: D64) -> D64:
    """The kernel of a point y at `at`."""
    return _bell(ddiv(dsub(at, y), width))


@always_inline
def _density(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Block i of the sum of the kernels of a replicate's points at a point of the grid. p's words 0, 3 and 4 are SC_KEYS'."""
    var n = _n(p, 0)
    var nb = _n(p, 1)
    var sum_of = i // nb
    var block = i - sum_of * nb
    var line = sum_of // SENS_GRID
    var r = _n(p, 2) + line
    var at = _grid(c, sum_of - line * SENS_GRID)
    var width = _width(_about(b.unsafe_offset(2 * r), n), n)
    var total = D64_ZERO
    for k in range(block * SENS_BLOCK, min(n, (block + 1) * SENS_BLOCK)):  # the block's places
        total = dadd(total, _bump(at, a[unsafe_offset=_point(p, r, k)], width))
    d0[unsafe_offset=i] = total


@always_inline
def _class_ends(m: Int, n: Int, classes: Int, mut first: Int, mut past: Int):
    first = m * n // classes
    past = (m + 1) * n // classes


@always_inline
def _class(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Class i's sum of Y, and its squares about its mean."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var line = i // classes
    var first = 0
    var past = 0
    _class_ends(i - line * classes, n, classes, first, past)
    var own = a.unsafe_offset(line * n)
    var total = D64_ZERO
    for k in range(first, past):  # the class's points
        total = dadd(total, own[unsafe_offset=k])
    var mean = ddiv(total, dfrom_int(past - first))
    var squares = D64_ZERO
    for k in range(first, past):  # the class's points
        var gap = dsub(own[unsafe_offset=k], mean)
        squares = dadd(squares, dmul(gap, gap))
    d0[unsafe_offset=2 * i] = total
    d0[unsafe_offset=2 * i + 1] = squares


@always_inline
def _class_gap[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """|f - f_m| at a point of the grid (KIND 1: f - f_m), times n_m / (2 N)."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var unit = i // SENS_GRID
    var g = i - unit * SENS_GRID
    var line = unit // classes
    var first = 0
    var past = 0
    _class_ends(unit - line * classes, n, classes, first, past)
    var many = past - first
    var gap = c[unsafe_offset=line // _n(p, 2) * SENS_GRID + g]
    var squares = b[unsafe_offset=2 * unit + 1]
    if many > 1 and dgt(squares, D64_ZERO):
        var width = _width(squares, many)
        var at = _grid(a.unsafe_offset(_n(p, 3)), g)
        var own = a.unsafe_offset(line * n)
        var total = D64_ZERO
        for k in range(first, past):  # the class's points
            total = dadd(total, _bump(at, own[unsafe_offset=k], width))
        gap = dsub(gap, ddiv(total, dmul(dmul(dfrom_int(many), width), _ROOT_TWO_PI)))
    comptime if KIND == 0:
        gap = dabs(gap)
    d0[unsafe_offset=i] = dmul(gap, ddiv(dfrom_int(many), dfrom_int(2 * n)))


@always_inline
def _delta(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The trapezoidal rule over the grid, added over a line's classes."""
    var classes = _n(p, 0)
    var ends = b.unsafe_offset(_n(p, 3))
    var total = D64_ZERO
    for m in range(classes):  # the classes
        var own = a.unsafe_offset((i * classes + m) * SENS_GRID)
        for g in range(SENS_GRID):  # the grid
            var x = own[unsafe_offset=g]
            total = dadd(total, dmul(D64_HALF, x) if g == 0 or g == SENS_GRID - 1 else x)
    var step = ddiv(dsub(ends[unsafe_offset=1], ends[unsafe_offset=0]), dfrom_int(SENS_GRID - 1))
    d0[unsafe_offset=_n(p, 2) * _n(p, 1) + i] = dmul(total, step)


@always_inline
def _first(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """S1 from the classes: the variance of their means over the variance of Y."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var d = _n(p, 2)
    var sums = b.unsafe_offset(2 * (_n(p, 3) + i // d))
    var mean = ddiv(sums[unsafe_offset=0], dfrom_int(n))
    var total = D64_ZERO
    for m in range(classes):  # the classes
        var first = 0
        var past = 0
        _class_ends(m, n, classes, first, past)
        var many = dfrom_int(past - first)
        var gap = dsub(ddiv(a[unsafe_offset=2 * (i * classes + m)], many), mean)
        total = dadd(total, dmul(many, dmul(gap, gap)))
    d0[unsafe_offset=_n(p, 3) * d + i] = ddiv(total, _about(sums, n))


@always_inline
def _unbias(j: Int, p: TailsP, a: TailsP, d0: TailsP):
    """Twice the sample's index less the mean of its replicates'."""
    var draws = _n(p, 0)
    var d = _n(p, 1)
    var own = a[unsafe_offset=draws * d + j]
    var total = D64_ZERO
    for r in range(draws):  # the replicates
        total = dadd(total, a[unsafe_offset=r * d + j])
    d0[unsafe_offset=j] = own if draws == 0 else dsub(dmul(D64_TWO, own), ddiv(total, dfrom_int(draws)))


# ---------------------------------------------------------------- analyze.pawn


@always_inline
def _edge(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The quantile s / S of variable v, by a line between the two numbers beside it."""
    var n = _n(p, 0)
    var d = _n(p, 1)
    var classes = _n(p, 2)
    var v = i // (classes + 1)
    var at = (i - v * (classes + 1)) * (n - 1)
    var order = b.unsafe_bitcast[Int32]().unsafe_offset(v * n)
    var low = a[unsafe_offset=Int(order[unsafe_offset=at // classes]) * d + v]
    var high = a[unsafe_offset=Int(order[unsafe_offset=min(at // classes + 1, n - 1)]) * d + v]
    d0[unsafe_offset=i] = dadd(low, dmul(ddiv(dfrom_int(at % classes), dfrom_int(classes)), dsub(high, low)))


@always_inline
def _ranked(k: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The point at place k of the order of Y, twice, and 1 where the next one's Y is another number."""
    var order = b.unsafe_bitcast[Int32]()
    var own = Int(order[unsafe_offset=k])
    var last = k + 1 == _n(p, 0) or not deq(a[unsafe_offset=own], a[unsafe_offset=Int(order[unsafe_offset=min(k + 1, _n(p, 0) - 1)])])
    d0[unsafe_offset=k] = UInt64(2 * own + (1 if last else 0))


@always_inline
def _within(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """The class of variable v that the point at place k of the order of Y is in: closed below, the last one above too; `classes` for no
    number."""
    var n = _n(p, 0)
    var classes = _n(p, 2)
    var v = i // n
    var x = a[unsafe_offset=Int(c[unsafe_offset=i - v * n] >> UInt64(1)) * _n(p, 1) + v]
    var edges = b.unsafe_offset(v * (classes + 1))
    var found = classes
    for s in range(classes):  # the classes, to the first that holds it
        if dle(edges[unsafe_offset=s], x) and (dlt(x, edges[unsafe_offset=s + 1]) or s == classes - 1):
            found = s
            break
    d0[unsafe_offset=i] = UInt64(found)


@always_inline
def _count(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """The points of a class among a block of the places of the order of Y."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var nb = _n(p, 2)
    var line = i // nb
    var block = i - line * nb
    var v = line // classes
    var found = 0
    for k in range(block * SENS_BLOCK, min(n, (block + 1) * SENS_BLOCK)):  # the block's places
        if Int(a[unsafe_offset=v * n + k]) == line - v * classes:
            found += 1
    d0[unsafe_offset=i] = UInt64(found)


@always_inline
def _gap(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """The largest distance of the two distribution functions at the places of a block; no number for a class of no point."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var nb = _n(p, 2)
    var line = i // nb
    var block = i - line * nb
    var v = line // classes
    var before = 0
    var whole = 0
    for t in range(nb):  # the blocks
        var here = Int(b[unsafe_offset=line * nb + t])
        whole += here
        if t < block:
            before += here
    var largest = D64_ZERO
    for k in range(block * SENS_BLOCK, min(n, (block + 1) * SENS_BLOCK)):  # the block's places
        if Int(a[unsafe_offset=v * n + k]) == line - v * classes:
            before += 1
        if (c[unsafe_offset=k] & UInt64(1)) != UInt64(0):  # (after the last of equal Y)
            var gap = dsub(ddiv(dfrom_int(before), dfrom_int(whole)), ddiv(dfrom_int(k + 1), dfrom_int(n)))
            largest = dmax(largest, dabs(gap))
    d0[unsafe_offset=i] = largest if whole > 0 else D64_NAN


@always_inline
def _largest(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    var nb = _n(p, 0)
    var best = a[unsafe_offset=i * nb]
    for t in range(1, nb):  # the blocks
        if dgt(a[unsafe_offset=i * nb + t], best):
            best = a[unsafe_offset=i * nb + t]
    d0[unsafe_offset=i] = best


@always_inline
def _summary[KIND: Int](v: Int, p: TailsP, a: TailsP, d0: TailsP):
    """A number of the distances of variable v's classes that hold points."""
    var classes = _n(p, 0)
    var own = a.unsafe_offset(v * classes)
    var many = 0
    var total = D64_ZERO
    var best = D64_NAN
    for s in range(classes):  # the classes
        var x = own[unsafe_offset=s]
        if disnan(x):
            continue
        many += 1
        total = dadd(total, x)
        comptime if KIND == 0:
            best = x if disnan(best) or dlt(x, best) else best
        elif KIND == 3:
            best = x if disnan(best) or dgt(x, best) else best
    comptime if KIND == 1 or KIND >= 4:
        best = ddiv(total, dfrom_int(many))
    comptime if KIND == 2:
        var two = D64_ZERO  # the two in the middle, one number where their count is odd
        for s in range(classes):  # the classes
            var x = own[unsafe_offset=s]
            if disnan(x):
                continue
            var place = 0
            for t in range(classes):  # the classes
                var other = own[unsafe_offset=t]
                if not disnan(other) and (dlt(other, x) or (t < s and deq(other, x))):
                    place += 1
            if place == (many - 1) // 2:
                two = dadd(two, x)
            if place == many // 2:
                two = dadd(two, x)
        best = dmul(D64_HALF, two) if many > 0 else D64_NAN
    comptime if KIND >= 4:
        var squares = D64_ZERO
        for s in range(classes):  # the classes
            var x = own[unsafe_offset=s]
            if not disnan(x):
                squares = dadd(squares, dmul(dsub(x, best), dsub(x, best)))
        var spread = dsqrt(ddiv(squares, dfrom_int(many)))
        comptime if KIND == 4:
            best = ddiv(spread, best)
        else:
            best = spread
    d0[unsafe_offset=v] = best


# ---------------------------------------------------------------- the door


@always_inline
def sens_cell_order[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step of this file."""
    comptime if CELL == SC_KEYS:
        _keys(i, p, a, d0)
    elif CELL == SC_PLACES:
        d0.unsafe_bitcast[Int32]()[unsafe_offset=i] = Int32(i % _n(p, 0))
    elif CELL == SC_MERGE:
        _merge(i, p, a, b, d0)
    elif CELL == SC_ALONG:
        _along[KIND](i, p, a, b, d0)
    elif CELL == SC_WAVE_PULL:
        _wave_pull(i, p, a, b, c, d0, d1)
    elif CELL == SC_BACK:
        # place i of an order (KIND 1: of the curve that goes up and down it) back at the point it is of
        var n = _n(p, 0)
        var first = i // n * n
        var k = i - first
        comptime if KIND == 1:
            k = _up_and_down(k, n)
        d0[unsafe_offset=first + Int(b.unsafe_bitcast[Int32]()[unsafe_offset=first + k])] = a[unsafe_offset=i]
    elif CELL == SC_ACROSS:
        var total = D64_ZERO
        for line in range(_n(p, 1)):  # the variables
            total = dadd(total, a[unsafe_offset=line * _n(p, 0) + i])
        d0[unsafe_offset=i] = total
    elif CELL == SC_EXTREME:
        _extreme[KIND](i, p, a, d0)
    elif CELL == SC_PUT:
        d0[unsafe_offset=_n(p, 0) + i] = a[unsafe_offset=i]
    elif CELL == SC_DENSITY:
        _density(i, p, a, b, c, d0)
    elif CELL == SC_DENSITY_OF:
        var n = _n(p, 0)
        var width = _width(_about(b.unsafe_offset(2 * (_n(p, 1) + i // SENS_GRID)), n), n)
        d0[unsafe_offset=i] = ddiv(a[unsafe_offset=i], dmul(dmul(dfrom_int(n), width), _ROOT_TWO_PI))
    elif CELL == SC_CLASS:
        _class(i, p, a, d0)
    elif CELL == SC_CLASS_GAP:
        _class_gap[KIND](i, p, a, b, c, d0)
    elif CELL == SC_DELTA:
        _delta(i, p, a, b, d0)
    elif CELL == SC_FIRST:
        _first(i, p, a, b, d0)
    elif CELL == SC_UNBIAS:
        _unbias(i, p, a, d0)
    elif CELL == SC_EDGE:
        _edge(i, p, a, b, d0)
    elif CELL == SC_RANKED:
        _ranked(i, p, a, b, d0)
    elif CELL == SC_WITHIN:
        _within(i, p, a, b, c, d0)
    elif CELL == SC_COUNT:
        _count(i, p, a, d0)
    elif CELL == SC_GAP:
        _gap(i, p, a, b, c, d0)
    elif CELL == SC_LARGEST:
        _largest(i, p, a, d0)
    else:
        comptime assert CELL == SC_SUMMARY, "sensitivity/cells_order.mojo: unknown step"
        _summary[KIND](i, p, a, d0)
