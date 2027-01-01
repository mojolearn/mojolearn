# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WEAK FORM of an identification (lane w1332; D. Messenger and D. Bortz, J. Comput. Phys. 443, 2021, 110525): in the place of the samples,
K drawn boxes of space and time, and in the place of each number there its integral over the box against a test function

    w = the product over the axes of (1 - s^2)^p,    s from -1 to 1 across the box,

which is 0 at the box' faces with its first p - 1 derivatives. So a derivative of the state is never taken of the samples: the integral of w times
d^a u is that of (-1)^|a| d^a w times u, and the target's, that of w times u's derivative in time, is that of - d w / dt times u. A feature that is
a function times a derivative is no derivative itself: it is integrated as it is, its derivative a difference along the axis.

THE INTEGRALS are exact for the samples' interpolant that is linear along each axis. Along one axis, with phi_i the hat of place i and g_m the m-th
derivative of (1 - s^2)^p (its integral from -1 on for m = -1, that one's for m = -2), the part of an interval of length D, in s, that goes to its
right end is

    h^(1 - o) (g_(o-1)(s1) - (g_(o-2)(s1) - g_(o-2)(s0)) / D),    o the derivatives taken, h the box' half length,

and the rest of h^(1 - o) (g_(o-1)(s1) - g_(o-1)(s0)) to its left end. So a box holds one line of weights an axis and order, and a number of the
box is a sum over its places of a product of weights.

A BOX: its centre is drawn evenly from where it fits into the axis (stream e of the seed for axis e, place k for box k), and it then reaches out to the next
places of the grid on both sides.

float64 words in one fixed order. No allocation, no state."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_ZERO, dadd, ddiv, dfma, dfrom_int, dle, dlt, dmul, dneg, dsub, dw
from optimize.quad_words import QuadArgs
from optimize.word_column import WordColumn
from randstreams.stream import rs_stream, rs_u32_at
from sindy.cells import PW, _int
from sindy.words import (
    SC_WEAK_BACK, SC_WEAK_BOX, SC_WEAK_GATHER, WH_AXES, WH_COORDS, WH_HALF, WH_LEN, WH_ORDERS, WH_POLY, WH_RANGES, WH_ROWS, WH_SEED, WH_SIZES,
    WH_TOTAL, WH_WEIGHTS, WH_WIDE,
)

comptime _WORD = dw(2.3283064365386963e-10)  # 2^-32


# ---------------------------------------------------------------- the cells


@always_inline
def _value(coefs: PW, wide: Int, s: D64) -> D64:
    """A polynomial at s, its coefficients the lowest first."""
    var v = D64_ZERO
    for back in range(wide):  # small-loop(the coefficients, the highest first)
        v = dfma(v, s, coefs[unsafe_offset=wide - 1 - back])
    return v


@always_inline
def _box(u: Int, h: PW, w: PW):
    """SC_WEAK_BOX. Axis e of box k (u = k axes + e): where it begins, how many places it holds, and their weights for every order."""
    var axes = _int(h, WH_AXES)
    var k = u // axes
    var e = u - k * axes
    var size = w.unsafe_offset(_int(h, WH_SIZES) + 3 * e)
    var n = _int(size, 0)
    var x = w.unsafe_offset(_int(h, WH_COORDS) + _int(size, 1))
    var half = w[unsafe_offset=_int(h, WH_HALF) + e]
    var room = dsub(dsub(x[unsafe_offset=n - 1], x[unsafe_offset=0]), dadd(half, half))
    var drawn = dmul(dfrom_int(Int(rs_u32_at(rs_stream(h[unsafe_offset=WH_SEED], UInt64(e)), UInt64(k)))), _WORD)
    var first = dfma(drawn, room, x[unsafe_offset=0])
    var end = dadd(first, dadd(half, half))
    var low = 0
    while low + 2 < n and dle(x[unsafe_offset=low + 1], first):  # the places of the axis
        low += 1
    var high = low + 1
    while high + 1 < n and dlt(x[unsafe_offset=high], end):  # as above
        high += 1
    var own = w.unsafe_offset(_int(h, WH_RANGES) + 2 * u)
    own[unsafe_offset=0] = UInt64(low)
    own[unsafe_offset=1] = UInt64(high - low + 1)
    var middle = dmul(D64_HALF, dadd(x[unsafe_offset=low], x[unsafe_offset=high]))
    var wide = dmul(D64_HALF, dsub(x[unsafe_offset=high], x[unsafe_offset=low]))
    var count = _int(h, WH_WIDE)
    var scale = wide
    for o in range(_int(h, WH_ORDERS)):  # small-loop(the orders)
        var dst = w.unsafe_offset(_int(h, WH_WEIGHTS) + (k * _int(h, WH_ORDERS) + o) * _int(h, WH_TOTAL) + _int(size, 1))
        for i in range(n):  # the axis
            dst[unsafe_offset=i] = D64_ZERO
        var once = w.unsafe_offset(_int(h, WH_POLY) + (o + 1) * count)
        var twice = w.unsafe_offset(_int(h, WH_POLY) + o * count)
        var s0 = dneg(D64_ONE)
        var once0 = _value(once, count, s0)
        var twice0 = _value(twice, count, s0)
        for i in range(low, high):  # the box' intervals
            var s1 = ddiv(dsub(x[unsafe_offset=i + 1], middle), wide)
            var once1 = _value(once, count, s1)
            var twice1 = _value(twice, count, s1)
            var right = dmul(scale, dsub(once1, ddiv(dsub(twice1, twice0), dsub(s1, s0))))
            var left = dsub(dmul(scale, dsub(once1, once0)), right)
            dst[unsafe_offset=i] = dadd(dst[unsafe_offset=i], left)
            dst[unsafe_offset=i + 1] = dadd(dst[unsafe_offset=i + 1], right)
            s0 = s1
            once0 = once1
            twice0 = twice1
        scale = ddiv(scale, wide)


@always_inline
def _line(h: PW, w: PW, k: Int, e: Int, form: PW) -> PW:
    """The weights of box k along axis e for the order a column's form has there."""
    var o = _int(form, 1 + e)
    return w.unsafe_offset(_int(h, WH_WEIGHTS) + (k * _int(h, WH_ORDERS) + o) * _int(h, WH_TOTAL) + _int(w, _int(h, WH_SIZES) + 3 * e + 1))


@always_inline
def _gather(u: Int, a: QuadArgs, h: PW, w: PW):
    """SC_WEAK_GATHER. Number c of box k (u = k i3 + c) into i2, from the i3 numbers of each sample at i1; i4 the forms of the columns (a sign,
    then an order an axis)."""
    var axes = _int(h, WH_AXES)
    var k = u // a.i3
    var c = u - k * a.i3
    var form = w.unsafe_offset(a.i4 + c * (axes + 1))
    var ranges = w.unsafe_offset(_int(h, WH_RANGES) + 2 * k * axes)
    var lines = 1
    for e in range(axes - 1):  # small-loop(the axes of space)
        lines *= _int(ranges, 2 * e + 1)
    var low = _int(ranges, 2 * (axes - 1))
    var count = _int(ranges, 2 * (axes - 1) + 1)
    var along = _line(h, w, k, axes - 1, form)
    var total = D64_ZERO
    for line in range(lines):  # the box' lines in time
        var left = line
        var at = 0
        var weight = form[unsafe_offset=0]
        for back in range(axes - 1):  # small-loop(the axes of space, the last first)
            var e = axes - 2 - back
            var many = _int(ranges, 2 * e + 1)
            var i = _int(ranges, 2 * e) + left % many
            left //= many
            at += i * _int(w, _int(h, WH_SIZES) + 3 * e + 2)
            weight = dmul(weight, _line(h, w, k, e, form)[unsafe_offset=i])
        var s = D64_ZERO
        for i in range(low, low + count):  # the line
            s = dfma(along[unsafe_offset=i], w[unsafe_offset=a.i1 + (at + i) * a.i3 + c], s)
        total = dfma(weight, s, total)
    w[unsafe_offset=a.i2 + u] = total


@always_inline
def _spread(u: Int, a: QuadArgs, h: PW, w: PW, scr: PW):
    """SC_WEAK_BACK. `_gather`'s transposed product: number c of sample i (u = i i3 + c) into i2, or (i5) added to what stands there, from the
    boxes' numbers at i1."""
    var axes = _int(h, WH_AXES)
    var i = u // a.i3
    var c = u - i * a.i3
    var form = w.unsafe_offset(a.i4 + c * (axes + 1))
    for e in range(axes):  # small-loop(the sample's place along each axis, the same for every box)
        var size = w.unsafe_offset(_int(h, WH_SIZES) + 3 * e)
        scr[unsafe_offset=e] = UInt64(i // _int(size, 2) % _int(size, 0))
    var total = D64_ZERO
    for k in range(_int(h, WH_ROWS)):  # the boxes
        var weight = form[unsafe_offset=0]
        var inside = True
        for e in range(axes):  # small-loop(the axes)
            var at = _int(scr, e)
            var own = w.unsafe_offset(_int(h, WH_RANGES) + 2 * (k * axes + e))
            if at < _int(own, 0) or at >= _int(own, 0) + _int(own, 1):
                inside = False
                break
            weight = dmul(weight, _line(h, w, k, e, form)[unsafe_offset=at])
        if inside:
            total = dfma(weight, w[unsafe_offset=a.i1 + k * a.i3 + c], total)
    var dst = a.i2 + u
    w[unsafe_offset=dst] = dadd(w[unsafe_offset=dst], total) if a.i5 != 0 else total


@always_inline
def weak_cell[CELL: Int](u: Int, a: QuadArgs, w: PW, scr: PW):
    """Unit u of the launch CELL; i0 where the head stands (sindy/words.mojo WH_*); `scr`: the unit's own words."""
    var h = w.unsafe_offset(a.i0)
    comptime if CELL == SC_WEAK_BOX:
        _box(u, h, w)
    elif CELL == SC_WEAK_GATHER:
        _gather(u, a, h, w)
    else:
        comptime assert CELL == SC_WEAK_BACK, "sindy/weak.mojo: no such launch"
        _spread(u, a, h, w, scr)


# ---------------------------------------------------------------- the driver


@fieldwise_init
struct SindyBoxes(Copyable, Movable):
    """What a weak library says of its boxes: how many, the power of the test function, the seed, the times, and half a box' length along each axis, time
    the last."""

    var count: Int
    var power: Int
    var seed: Int
    var times: List[Float64]
    var half: List[Float64]


def _test_polynomials(power: Int, orders: Int) -> List[UInt64]:
    """(1 - s^2)^power integrated twice and once from -1 on, itself, and its derivatives: orders + 1 rows of 2 power + 3 coefficients."""
    var wide = 2 * power + 3
    var own = List[Float64](length=wide, fill=0.0)
    var number = 1.0  # (the binomial coefficients, whole)
    for k in range(power + 1):  # small-loop(at most 17)
        own[2 * k] = number if k % 2 == 0 else -number
        number = number * Float64(power - k) / Float64(k + 1)
    var rows = List[List[Float64]]()
    var line = own.copy()
    var summed = List[List[Float64]]()
    for _ in range(2):  # small-loop(the two integrals)
        var more = List[Float64](length=wide, fill=0.0)
        var at_start = 0.0
        for k in range(wide - 1):  # small-loop(the coefficients)
            more[k + 1] = line[k] / Float64(k + 1)
            at_start += more[k + 1] if (k + 1) % 2 == 0 else -more[k + 1]
        more[0] = -at_start
        summed.append(more.copy())
        line = more^
    rows.append(summed[1].copy())
    rows.append(summed[0].copy())
    line = own^
    for _ in range(max(orders - 1, 0)):  # small-loop(the derivatives)
        rows.append(line.copy())
        var less = List[Float64](length=wide, fill=0.0)
        for k in range(1, wide):  # small-loop(the coefficients)
            less[k - 1] = line[k] * Float64(k)
        line = less^
    var words = List[UInt64](capacity=len(rows) * wide)
    for r in range(len(rows)):  # small-loop(as above)
        for k in range(wide):  # small-loop(as above)
            words.append(dw(rows[r][k]))
    return words^


struct SindyWeak(Movable):
    """The boxes of one call on a column: places, and the launches between the samples' numbers and the boxes'."""

    var rows: Int
    var samples: Int
    var columns: Int
    var states: Int
    var orders: Int      # the orders a line of weights is made for, 0 among them
    var total: Int       # the places of all axes together
    var box: Int         # the places of the grid
    var head: List[UInt64]
    var tables: List[List[UInt64]]  # what `make` puts: the axes, the places, the half lengths, the polynomials, the features' forms, the targets'
    var at: List[Int]
    var head_at: Int

    def __init__(out self):
        """None: a call over the samples themselves."""
        self.rows = 0
        self.samples = 0
        self.columns = 0
        self.states = 0
        self.orders = 0
        self.total = 0
        self.box = 0
        self.head = List[UInt64]()
        self.tables = List[List[UInt64]]()
        self.at = List[Int]()
        self.head_at = 0

    def __init__(out self, boxes: SindyBoxes, grids: List[List[Float64]], orders: List[List[Int]], kinds: List[Int], states: Int, given: Bool,
                 first: Int):
        """Its places from `first` on. `grids`: the axes of space; `orders`, `kinds`: the multi-indices, and which of them each feature is the
        derivative of (0: none, else its number + 1); `given`: the targets are a given derivative, integrated as they are."""
        var axes = len(grids) + 1
        self.rows = boxes.count
        self.columns = len(kinds)
        self.states = states
        self.orders = 2  # (the targets' derivative in time)
        for a in range(len(orders)):  # small-loop(the multi-indices)
            for e in range(axes - 1):  # small-loop(the axes)
                self.orders = max(self.orders, orders[a][e] + 1)
        var sizes = List[UInt64](length=3 * axes, fill=UInt64(0))
        var places = List[UInt64]()
        var apart = 1
        for back in range(axes):  # small-loop(the axes, the last first)
            var e = axes - 1 - back
            var n = len(boxes.times) if e == axes - 1 else len(grids[e])
            sizes[3 * e] = UInt64(n)
            sizes[3 * e + 2] = UInt64(apart)
            apart *= n
        self.samples = apart
        self.box = apart
        for e in range(axes):  # small-loop(the axes)
            sizes[3 * e + 1] = UInt64(len(places))
            for i in range(Int(sizes[3 * e])):  # admission: an axis' places
                places.append(dw(boxes.times[i] if e == axes - 1 else grids[e][i]))
        self.total = len(places)
        var half = List[UInt64]()
        for e in range(axes):  # small-loop(the axes)
            half.append(dw(boxes.half[e]))
        var forms = List[UInt64]()
        for f in range(len(kinds)):  # small-loop(the features)
            var whole = 0
            var own = List[UInt64](length=axes, fill=UInt64(0))
            if kinds[f] > 0:
                for e in range(axes - 1):  # small-loop(the axes)
                    own[e] = UInt64(orders[kinds[f] - 1][e])
                    whole += orders[kinds[f] - 1][e]
            forms.append(dw(1.0 if whole % 2 == 0 else -1.0))
            forms.extend(own^)
        var targets = List[UInt64]()
        for _ in range(states):  # small-loop(the state)
            targets.append(dw(1.0 if given else -1.0))
            for e in range(axes):  # small-loop(the axes)
                targets.append(UInt64(1 if e == axes - 1 and not given else 0))
        self.tables = List[List[UInt64]]()
        self.tables.append(sizes^)
        self.tables.append(places^)
        self.tables.append(half^)
        self.tables.append(_test_polynomials(boxes.power, self.orders))
        self.tables.append(forms^)
        self.tables.append(targets^)
        self.head_at = first
        self.at = List[Int]()
        var next_at = first + WH_LEN
        for k in range(len(self.tables)):  # small-loop(the tables)
            self.at.append(next_at)
            next_at += len(self.tables[k])
        self.head = List[UInt64](length=WH_LEN, fill=UInt64(0))
        self.head[WH_AXES] = UInt64(axes)
        self.head[WH_ROWS] = UInt64(self.rows)
        self.head[WH_ORDERS] = UInt64(self.orders)
        self.head[WH_TOTAL] = UInt64(self.total)
        self.head[WH_SIZES] = UInt64(self.at[0])
        self.head[WH_COORDS] = UInt64(self.at[1])
        self.head[WH_HALF] = UInt64(self.at[2])
        self.head[WH_POLY] = UInt64(self.at[3])
        self.head[WH_WIDE] = UInt64(2 * boxes.power + 3)
        self.head[WH_SEED] = UInt64(boxes.seed)
        self.head[WH_RANGES] = UInt64(next_at)
        self.head[WH_WEIGHTS] = UInt64(next_at + 2 * axes * self.rows)

    def words(self) -> Int:
        """The words from its first place on."""
        return Int(self.head[WH_WEIGHTS]) + self.rows * self.orders * self.total - self.head_at

    def make[C: WordColumn](self, mut c: C) raises:
        """The boxes and their weights."""
        c.put(self.head_at, self.head.copy())
        for k in range(len(self.tables)):  # small-loop(the tables)
            c.put(self.at[k], self.tables[k].copy())
        var axes = Int(self.head[WH_AXES])
        c.run[SC_WEAK_BOX](self.rows * axes, 0, 0, 8 * self.orders * self.total // axes * Int(self.head[WH_WIDE]), QuadArgs(self.head_at))

    def gather[C: WordColumn](self, mut c: C, src: Int, dst: Int, targets: Bool) raises:
        """The features at the samples, or the targets', as the boxes' numbers."""
        var columns = self.states if targets else self.columns
        c.run[SC_WEAK_GATHER](self.rows * columns, 0, 0, 3 * self.box, QuadArgs(self.head_at, src, dst, columns, self.at[5 if targets else 4]))

    def spread[C: WordColumn](self, mut c: C, src: Int, dst: Int, targets: Bool, added: Bool) raises:
        """The transposed product."""
        var columns = self.states if targets else self.columns
        c.run[SC_WEAK_BACK](self.samples * columns, Int(self.head[WH_AXES]), 0, 12 * self.rows, QuadArgs(self.head_at, src, dst, columns, self.at[5 if targets else 4],
                                                                                  1 if added else 0))
