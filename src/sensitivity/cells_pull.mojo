# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF THE GRADIENT OF analyze.delta IN Y (sensitivity/words.mojo lists the steps; sensitivity/cells_order.mojo has the
forward steps and the mathematics; sensitivity/cells.mojo `sens_cell` is the one door).

THE DERIVATIVE. With L the number whose gradient in delta_j is g_j, a replicate r of variable j weighs w = g_j (2 of the sample, or 1 without
a bootstrap; -1 over the draws of a draw), and L is the sum over the lines, the classes m and the grid's points t of

    s (f(t) - f_m(t)),    s = w sign(f - f_m) h c_t n_m / (2 N),    h the grid's step, c_t the trapezoid's 1/2 or 1.

A density of n numbers y_k of width u is C sum_k b_k, C = 1 / (n u sqrt(2 pi)), b = exp(-z^2 / 2), z = (t - y_k) / u. It moves by C b z / u
with y_k, by - C (sum b z) / u with t, and by C (sum b (z^2 - 1)) / u with u, itself by u (y_k - mean) / squares with y_k. So a point takes
of a density A e_k + B (y_k - mean): e_k = sum_t s b z, A = C / u, B = C (sum_k sum_t s b (z^2 - 1)) / squares, with the sign minus for a
class. The grid stands between the least and the largest Y of the sample: each t moves by its share tau of the way with the upper end and by
1 - tau with the lower one, and h with their difference. What an end takes is shared alike by the points that stand on it.
S1 = sum_m n_m (mean_m - mean)^2 / squares moves by (2 (mean_m - mean) - 2 S1 (y_k - mean)) / squares.

WHERE THE DERIVATIVE DOES NOT EXIST: a class whose Y are all one number has no density and is left out of the forward sum, and so here.

No state, no allocation, no launch."""
from core.d64_words import D64, D64_HALF, D64_ONE, D64_TWO, D64_ZERO, dadd, ddiv, deq, dfrom_int, dgt, dlt, dmul, dneg, dsub
from core.words_up import TailsP
from sensitivity.cells_order import _ROOT_TWO_PI, _about, _bell, _class_ends, _n, _point, _width
from sensitivity.words import (
    SC_PULL_ACROSS, SC_PULL_ADD, SC_PULL_BUMP, SC_PULL_CLASS, SC_PULL_END, SC_PULL_GATHER, SC_PULL_MEANS, SC_PULL_MEANS_AT, SC_PULL_POINTS,
    SC_PULL_SHARED, SC_PULL_SIDES, SC_PULL_SIGN, SC_PULL_STEP, SC_PULL_TIED, SC_PULL_VALUE, SC_PULL_WHOLE, SENS_GRID,
)

#: the words of a density: A, B, the mean of its numbers, and what the upper and the lower end of the grid take of it
comptime PULL_WORDS = 5


@always_inline
def _class_at(k: Int, n: Int, classes: Int) -> Int:
    """The class of place k of an order: the last m with m n // classes <= k."""
    return ((k + 1) * classes - 1) // n


@always_inline
def _sign(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """s of the module note, from the forward's f - f_m (its scale is above 0)."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var d = _n(p, 2)
    var draws = _n(p, 4)
    var unit = i // SENS_GRID
    var g = i - unit * SENS_GRID
    var line = unit // classes
    var first = 0
    var past = 0
    _class_ends(unit - line * classes, n, classes, first, past)
    var gap = a[unsafe_offset=i]
    var made = D64_ZERO
    if not deq(gap, D64_ZERO):
        var ends = b.unsafe_offset(_n(p, 5))
        made = ddiv(dsub(ends[unsafe_offset=1], ends[unsafe_offset=0]), dfrom_int(SENS_GRID - 1))
        made = dmul(made, ddiv(dfrom_int(past - first), dfrom_int(2 * n)))
        if g == 0 or g == SENS_GRID - 1:
            made = dmul(made, D64_HALF)
        made = dmul(made, c[unsafe_offset=line % d])
        if _n(p, 3) + line // d < draws:
            made = dneg(ddiv(made, dfrom_int(draws)))
        elif draws > 0:
            made = dmul(D64_TWO, made)
        if dlt(gap, D64_ZERO):
            made = dneg(made)
    d0[unsafe_offset=i] = made


@always_inline
def _shared(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """The s of every class of every variable of a draw, which the density of all its Y takes."""
    var many = _n(p, 0) * _n(p, 1)
    var r = i // SENS_GRID
    var g = i - r * SENS_GRID
    var total = D64_ZERO
    for u in range(many):  # the classes of the variables
        total = dadd(total, a[unsafe_offset=(r * many + u) * SENS_GRID + g])
    d0[unsafe_offset=i] = total


@always_inline
def _bump_pull(y: D64, ends: TailsP, shares: TailsP, width: D64, s: TailsP, d0: TailsP, at: Int, step: Int):
    """Of one number y the sums over the grid of s b z, s b (z^2 - 1) and s b z tau, at d0[at], d0[at + step], d0[at + 2 step]."""
    var e = D64_ZERO
    var q = D64_ZERO
    var h = D64_ZERO
    # (`_grid`, with the ends read once and each point's share of the way, tau, from the step's numbers)
    var low = ends[unsafe_offset=0]
    var span = dsub(ends[unsafe_offset=1], low)
    for g in range(SENS_GRID):  # the grid
        var share = shares[unsafe_offset=g]
        var z = ddiv(dsub(dadd(low, dmul(share, span)), y), width)
        var sb = dmul(s[unsafe_offset=g], _bell(z))
        var sbz = dmul(sb, z)
        e = dadd(e, sbz)
        q = dadd(q, dsub(dmul(sbz, z), sb))
        h = dadd(h, dmul(sbz, share))
    d0[unsafe_offset=at] = e
    d0[unsafe_offset=at + step] = q
    d0[unsafe_offset=at + 2 * step] = h


@always_inline
def _bump[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """`_bump_pull` of a point: KIND 0 at its place of a line, in its class; 1 at its place of a draw, among all."""
    var n = _n(p, 0)
    var line = i // n
    var k = i - line * n
    var at = 3 * line * n + k
    comptime if KIND == 0:
        var classes = _n(p, 1)
        var m = _class_at(k, n, classes)
        var first = 0
        var past = 0
        _class_ends(m, n, classes, first, past)
        var unit = line * classes + m
        var squares = b[unsafe_offset=2 * unit + 1]
        if past - first > 1 and dgt(squares, D64_ZERO):
            _bump_pull(a[unsafe_offset=i], a.unsafe_offset(_n(p, 2)), p.unsafe_offset(3), _width(squares, past - first), c.unsafe_offset(unit * SENS_GRID), d0, at, n)
        else:
            for w in range(3):  # small-loop(no density: nothing)
                d0[unsafe_offset=at + w * n] = D64_ZERO
    else:
        var r = _n(p, 2) + line
        var width = _width(_about(b.unsafe_offset(2 * r), n), n)
        _bump_pull(a[unsafe_offset=_point(p, r, k)], c.unsafe_offset(_n(p, 5)), p.unsafe_offset(6), width, c.unsafe_offset(line * SENS_GRID), d0, at, n)


@always_inline
def _density_words(e: D64, q: D64, h: D64, squares: D64, mean: D64, many: Int, own: Bool, d0: TailsP):
    """The PULL_WORDS of a density of `many` numbers from the sums of `_bump_pull` over them; `own`: a class's, which L holds with minus."""
    var width = _width(squares, many)
    var scale = ddiv(D64_ONE, dmul(dmul(dfrom_int(many), width), _ROOT_TWO_PI))
    if own:
        scale = dneg(scale)
    var over = ddiv(scale, width)
    d0[unsafe_offset=0] = over
    d0[unsafe_offset=1] = ddiv(dmul(scale, q), squares)
    d0[unsafe_offset=2] = mean
    d0[unsafe_offset=3] = dneg(dmul(over, h))
    d0[unsafe_offset=4] = dneg(dmul(over, dsub(e, h)))


@always_inline
def _class_words(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """The words of class i's density; nothing of a class without one."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var line = i // classes
    var first = 0
    var past = 0
    _class_ends(i - line * classes, n, classes, first, past)
    var squares = b[unsafe_offset=2 * i + 1]
    var mine = d0.unsafe_offset(PULL_WORDS * i)
    if past - first < 2 or not dgt(squares, D64_ZERO):
        for w in range(PULL_WORDS):  # small-loop(the words)
            mine[unsafe_offset=w] = D64_ZERO
        return
    var own = a.unsafe_offset(3 * line * n)
    var e = D64_ZERO
    var q = D64_ZERO
    var h = D64_ZERO
    for k in range(first, past):  # the class's points
        e = dadd(e, own[unsafe_offset=k])
        q = dadd(q, own[unsafe_offset=n + k])
        h = dadd(h, own[unsafe_offset=2 * n + k])
    _density_words(e, q, h, squares, ddiv(b[unsafe_offset=2 * i], dfrom_int(past - first)), past - first, True, mine)


@always_inline
def _step(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """What the upper end takes of line i through the grid's step: L's part of the line over the ends' distance (the lower end takes minus it)."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var ends = c.unsafe_offset(_n(p, 2))
    var total = D64_ZERO
    for m in range(classes):  # the classes
        var first = 0
        var past = 0
        _class_ends(m, n, classes, first, past)
        if past == first:
            continue
        var part = D64_ZERO
        for g in range((i * classes + m) * SENS_GRID, (i * classes + m + 1) * SENS_GRID):  # the grid
            part = dadd(part, dmul(a[unsafe_offset=g], b[unsafe_offset=g]))
        total = dadd(total, dmul(part, ddiv(dfrom_int(2 * n), dfrom_int(past - first))))
    d0[unsafe_offset=i] = ddiv(total, dsub(ends[unsafe_offset=1], ends[unsafe_offset=0]))


@always_inline
def _value[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """What place i of a line (KIND 0) or of a draw (1) takes of its density: A e + B (y - mean)."""
    var n = _n(p, 0)
    var line = i // n
    var k = i - line * n
    var words = b
    var y = D64_ZERO
    comptime if KIND == 0:
        words = b.unsafe_offset(PULL_WORDS * (line * _n(p, 1) + _class_at(k, n, _n(p, 1))))
        y = c[unsafe_offset=i]
    else:
        words = b.unsafe_offset(PULL_WORDS * line)
        y = c[unsafe_offset=_point(p, _n(p, 2) + line, k)]
    d0[unsafe_offset=i] = dadd(dmul(words[unsafe_offset=0], a[unsafe_offset=3 * line * n + k]),
                               dmul(words[unsafe_offset=1], dsub(y, words[unsafe_offset=2])))


@always_inline
def _means(j: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Of S1 of variable j of the sample itself: for each class 2 g (mean_m - mean) / squares, then 2 g S1 / squares and the mean."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var sums = b.unsafe_offset(2 * _n(p, 2))
    var mean = ddiv(sums[unsafe_offset=0], dfrom_int(n))
    var squares = _about(sums, n)
    var weight = ddiv(dmul(D64_TWO, c[unsafe_offset=_n(p, 3) + j]), squares)
    var own = d0.unsafe_offset(j * (classes + 2))
    var total = D64_ZERO
    for m in range(classes):  # the classes
        var first = 0
        var past = 0
        _class_ends(m, n, classes, first, past)
        var many = dfrom_int(past - first)
        var gap = dsub(ddiv(a[unsafe_offset=2 * ((_n(p, 4) + j) * classes + m)], many), mean)
        total = dadd(total, dmul(many, dmul(gap, gap)))
        own[unsafe_offset=m] = dmul(weight, gap)
    own[unsafe_offset=classes] = dmul(weight, ddiv(total, squares))
    own[unsafe_offset=classes + 1] = mean


@always_inline
def _means_at(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Place i of the sample's own lines takes S1's part too."""
    var n = _n(p, 0)
    var classes = _n(p, 1)
    var j = i // n
    var k = i - j * n
    var own = b.unsafe_offset(j * (classes + 2))
    var at = _n(p, 2) * n + i
    var slope = dsub(own[unsafe_offset=_class_at(k, n, classes)],
                     dmul(own[unsafe_offset=classes], dsub(a[unsafe_offset=at], own[unsafe_offset=classes + 1])))
    d0[unsafe_offset=at] = dadd(d0[unsafe_offset=at], slope)


@always_inline
def _across(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Place k of draw r: what its lines give it, one a variable, and (b) what the density of all the draw's Y does."""
    var n = _n(p, 0)
    var d = _n(p, 1)
    var r = i // n
    var k = i - r * n
    var total = D64_ZERO
    for j in range(d):  # the variables
        total = dadd(total, a[unsafe_offset=(r * d + j) * n + k])
    d0[unsafe_offset=i] = dadd(total, b[unsafe_offset=i]) if _n(p, 2) != 0 else total


@always_inline
def _gather(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Point i: the sum over the draws of a part, in order, of the places at which a draw took it: b the places of each draw in the order of
    their points, c the points."""
    var n = _n(p, 0)
    var total = D64_ZERO if _n(p, 2) != 0 else d0[unsafe_offset=i]
    for r in range(_n(p, 1)):  # the draws of the part
        var order = b.unsafe_bitcast[Int32]().unsafe_offset(r * n)
        var low = 0
        var high = n
        while low < high:  # the first place that took a point from i on
            var middle = (low + high) // 2
            if Int(c[unsafe_offset=r * n + Int(order[unsafe_offset=middle])]) < i:
                low = middle + 1
            else:
                high = middle
        while low < n and Int(c[unsafe_offset=r * n + Int(order[unsafe_offset=low])]) == i:  # the places that took it
            total = dadd(total, a[unsafe_offset=r * n + Int(order[unsafe_offset=low])])
            low += 1
    d0[unsafe_offset=i] = total


@always_inline
def _sides(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Two lines of numbers, what the lower and what the upper end takes: of each class's density, of each draw's, and of each line's step."""
    var cut = _n(p, 0)
    var draws = _n(p, 1)
    var each = cut + draws + _n(p, 2)
    var upper = i >= each
    var k = i - each if upper else i
    var word = 3 if upper else 4
    var made = D64_ZERO
    if k < cut:
        made = a[unsafe_offset=PULL_WORDS * k + word]
    elif k < cut + draws:
        made = b[unsafe_offset=PULL_WORDS * (k - cut) + word]
    else:
        made = c[unsafe_offset=k - cut - draws]
        if not upper:
            made = dneg(made)
    d0[unsafe_offset=i] = made


@always_inline
def _end(i: Int, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """Point i's gradient: its own, and its share of what an end takes where it stands on one (c: what the lower and the upper end take, how
    many points stand on each, and the two ends)."""
    var y = b[unsafe_offset=i]
    var made = a[unsafe_offset=i]
    for side in range(2):  # small-loop(the two ends)
        if deq(y, c[unsafe_offset=4 + side]):
            made = dadd(made, ddiv(c[unsafe_offset=side], c[unsafe_offset=2 + side]))
    d0[unsafe_offset=i] = made


@always_inline
def sens_cell_pull[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step of this file."""
    comptime if CELL == SC_PULL_SIGN:
        _sign(i, p, a, b, c, d0)
    elif CELL == SC_PULL_SHARED:
        _shared(i, p, a, d0)
    elif CELL == SC_PULL_BUMP:
        _bump[KIND](i, p, a, b, c, d0)
    elif CELL == SC_PULL_CLASS:
        _class_words(i, p, a, b, d0)
    elif CELL == SC_PULL_WHOLE:
        # the density of all of draw i's Y (a: the sums of its three lines, b: of its numbers and their squares)
        var n = _n(p, 0)
        var sums = b.unsafe_offset(2 * (_n(p, 1) + i))
        _density_words(a[unsafe_offset=3 * i], a[unsafe_offset=3 * i + 1], a[unsafe_offset=3 * i + 2], _about(sums, n),
                       ddiv(sums[unsafe_offset=0], dfrom_int(n)), n, False, d0.unsafe_offset(PULL_WORDS * i))
    elif CELL == SC_PULL_STEP:
        _step(i, p, a, b, c, d0)
    elif CELL == SC_PULL_VALUE:
        _value[KIND](i, p, a, b, c, d0)
    elif CELL == SC_PULL_MEANS:
        _means(i, p, a, b, c, d0)
    elif CELL == SC_PULL_MEANS_AT:
        _means_at(i, p, a, b, d0)
    elif CELL == SC_PULL_ACROSS:
        _across(i, p, a, b, d0)
    elif CELL == SC_PULL_POINTS:
        # the point at place i of the draws of a part, a whole number: the key its places are put in order by
        var n = _n(p, 0)
        d0[unsafe_offset=i] = UInt64(_point(p, _n(p, 2) + i // n, i % n))
    elif CELL == SC_PULL_GATHER:
        _gather(i, p, a, b, c, d0)
    elif CELL == SC_PULL_SIDES:
        _sides(i, p, a, b, c, d0)
    elif CELL == SC_PULL_ADD:
        d0[unsafe_offset=i] = a[unsafe_offset=i] if _n(p, 0) != 0 else dadd(d0[unsafe_offset=i], a[unsafe_offset=i])
    elif CELL == SC_PULL_TIED:
        # two lines: 1 where a number stands on the lower end, then where it stands on the upper one (b)
        var n = _n(p, 0)
        var side = i // n
        d0[unsafe_offset=i] = D64_ONE if deq(a[unsafe_offset=i - side * n], b[unsafe_offset=side]) else D64_ZERO
    else:
        comptime assert CELL == SC_PULL_END, "sensitivity/cells_pull.mojo: unknown step"
        _end(i, a, b, c, d0)
