# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF EACH STEP OF analyze.hdmr AND OF ITS GRADIENT (sensitivity/words.mojo lists the steps and THE FIT'S WORDS, HW_*;
sensitivity/cells.mojo `sens_cell` is the one door).

THE EXPANSION (Li, Rabitz and others 2010: a high-dimensional model representation of a random sample). Y less its mean is a sum of
functions of one variable, of two and of three. A function of one variable is a combination of the m + 3 cubic B-splines of m intervals over
the variable's range; of two or three, of the products of theirs. Each draw k of the bootstrap takes R of the points, none twice.

THE FITS, each a least squares with the penalty lambda on the squares of its coefficients. ORDER 1: the functions of all the variables
together, (B'B + lambda) c = B'y with B the splines of every variable side by side: where the sweeps over one variable at a time (backfitting)
come to rest. ORDER 2: each pair by itself from what order 1 leaves; ORDER 3: each triple from what order 2 leaves.

THE INDICES (Li and others 2010, a covariance decomposition). With e_u term u at the draw's points, E their sum and V the variance of Y there:
Sa_u = var(e_u) / V, Sb_u = cov(e_u, E - e_u) / V and S_u = cov(e_u, Y) / V.

THE GRADIENT. With g the gradients in Sa, Sb and S, each over V and the draws, and every number less its mean, L moves with e_u by
2 ga_u e_u + g_u y + gb_u (E - 2 e_u) + sum_w gb_w e_w, and with y itself by sum_u g_u e_u - 2 (L / V) y. An order's functions are
P r, P = F (F'F + lambda)^-1 F' symmetric, of what is left before it, r: so the terms' gradients go back through the same factors, the last
order first.

No state, no allocation, no launch."""
from cholesky.chol_cell import chol_backward_d64, chol_factor_d64, chol_forward_d64
from core.d64_words import (
    D64, D64_NAN, D64_ONE, D64_TWO, D64_ZERO, dabs, dadd, ddiv, dfrom_int, dgt, dlt, dmax, dmin, dmul, dneg, dsub, dto_int, dw,
)
from core.resample_index_map import draw_permutation_key
from core.words_up import TailsP
from sensitivity.cells_order import _n
from sensitivity.words import (
    HL_OF_DRAW, HL_OF_TERM, HW_BASIS, HW_BLOCKS, HW_D, HW_FIRST, HW_N, HW_OWN, HW_ROWS, HW_SIZE, HW_SYSTEMS, HW_TERMS, SC_HD_BASIS,
    SC_HD_FACTOR, SC_HD_GRAM, SC_HD_INDEX, SC_HD_KEYS, SC_HD_LINES, SC_HD_MEAN, SC_HD_MOVE, SC_HD_PULL, SC_HD_PULL_SHARED, SC_HD_PUT,
    SC_HD_RANGE, SC_HD_RANGE_JOIN, SC_HD_REST, SC_HD_SIDE, SC_HD_SOLVE, SC_HD_TERM, SC_HD_TEST, SC_HD_VALUES, SC_HD_WEIGHT, SENS_BLOCK,
    sens_pair,
)

comptime _THREE = dw(3.0)
comptime _FOUR = dw(4.0)
comptime _SIX = dw(6.0)


# ---------------------------------------------------------------- the terms and their splines


@always_inline
def _triple(d: Int, u: Int, mut first: Int, mut second: Int, mut third: Int):
    """Triple u of d variables: (0, 1, 2), (0, 1, 3), .., (0, 2, 3), .."""
    var left = u
    first = 0
    while left >= (d - 1 - first) * (d - 2 - first) // 2:  # the triples of the variables before
        left -= (d - 1 - first) * (d - 2 - first) // 2
        first += 1
    var j = 0
    var k = 0
    sens_pair(d - 1 - first, left, j, k)
    second = first + 1 + j
    third = first + 1 + k


@always_inline
def _members(d: Int, u: Int, end1: Int, end2: Int, mut first: Int, mut second: Int, mut third: Int):
    """The variables of term u of all the orders, -1 for those it has not."""
    second = -1
    third = -1
    if u < end1:
        first = u
    elif u < end2:
        sens_pair(d, u - end1, first, second)
    else:
        _triple(d, u - end2, first, second, third)


@always_inline
def _spline(x: D64, r: Int, intervals: Int) -> D64:
    """Cubic B-spline r of `intervals` equal parts of [0, 1] at x, six times the one of a partition of unity: 4 - 6 t^2 + 3 |t|^3 and
    (2 - |t|)^3, t the distance from its middle in intervals. (The knots are equal: no table of them, as interpolate's splines take.)"""
    var t = dabs(dsub(dmul(x, dfrom_int(intervals)), dfrom_int(r - 1)))
    if not dlt(t, D64_TWO):
        return D64_ZERO
    if not dlt(t, D64_ONE):
        var rest = dsub(D64_TWO, t)
        return dmul(dmul(rest, rest), rest)
    var square = dmul(t, t)
    return dadd(dsub(_FOUR, dmul(_SIX, square)), dmul(_THREE, dmul(square, t)))


struct _Columns[KIND: Int](ImplicitlyCopyable, Movable):
    """The variables of one system of order KIND, found once a unit: `column` is column c of its matrix."""
    var d: Int
    var m: Int
    var first: Int
    var second: Int
    var third: Int

    @always_inline
    def __init__(out self, p: TailsP, system: Int):
        self.d = _n(p, HW_D)
        self.m = _n(p, HW_BASIS)
        self.first = 0
        self.second = 0
        self.third = 0
        comptime if Self.KIND == 2:
            sens_pair(self.d, system, self.first, self.second)
        elif Self.KIND == 3:
            _triple(self.d, system, self.first, self.second, self.third)

    @always_inline
    def column(self, c: Int) -> _Column[Self.KIND]:
        var made = _Column[Self.KIND](self.d * self.m, c)
        comptime if Self.KIND == 2:
            made.one = self.first * self.m + c // self.m
            made.two = self.second * self.m + c % self.m
        elif Self.KIND == 3:
            var left = c // self.m
            made.one = self.first * self.m + left // self.m
            made.two = self.second * self.m + left % self.m
            made.three = self.third * self.m + c % self.m
        return made


struct _Column[KIND: Int](ImplicitlyCopyable, Movable):
    """A column of such a matrix: where its splines stand among a point's, found once for all the points; `at` is its number at one."""
    var span: Int
    var one: Int
    var two: Int
    var three: Int

    @always_inline
    def __init__(out self, span: Int, one: Int):
        self.span = span
        self.one = one
        self.two = 0
        self.three = 0

    @always_inline
    def at(self, basis: TailsP, point: Int) -> D64:
        var own = basis.unsafe_offset(point * self.span)
        comptime if Self.KIND == 1:
            return own[unsafe_offset=self.one]
        elif Self.KIND == 2:
            return dmul(own[unsafe_offset=self.one], own[unsafe_offset=self.two])
        else:
            return dmul(dmul(own[unsafe_offset=self.one], own[unsafe_offset=self.two]), own[unsafe_offset=self.three])


@always_inline
def _row(order: TailsP, n: Int, draw: Int, i: Int) -> Int:
    """The point that row i of a draw is."""
    return Int(order.unsafe_bitcast[Int32]()[unsafe_offset=draw * n + i])


# ---------------------------------------------------------------- the splines at the points


@always_inline
def _range(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """The least and the largest number of a variable in a block of points."""
    var n = _n(p, 0)
    var d = _n(p, 1)
    var nb = _n(p, 2)
    var j = i // nb
    var block = i - j * nb
    var low = a[unsafe_offset=block * SENS_BLOCK * d + j]
    var high = low
    for k in range(block * SENS_BLOCK + 1, min(n, (block + 1) * SENS_BLOCK)):  # the block's points
        var x = a[unsafe_offset=k * d + j]
        low = dmin(low, x)
        high = dmax(high, x)
    d0[unsafe_offset=2 * i] = low
    d0[unsafe_offset=2 * i + 1] = high


@always_inline
def _range_join(j: Int, p: TailsP, a: TailsP, d0: TailsP):
    var nb = _n(p, 0)
    var low = a[unsafe_offset=2 * j * nb]
    var high = a[unsafe_offset=2 * j * nb + 1]
    for b in range(1, nb):  # the blocks
        low = dmin(low, a[unsafe_offset=2 * (j * nb + b)])
        high = dmax(high, a[unsafe_offset=2 * (j * nb + b) + 1])
    d0[unsafe_offset=2 * j] = low
    d0[unsafe_offset=2 * j + 1] = high


# ---------------------------------------------------------------- the fits


@always_inline
def _gram[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """A block of an entry of F'F of a system of a draw, on and below the diagonal (a: the splines, b: the draws' points)."""
    var size = _n(p, HW_SIZE)
    var systems = _n(p, HW_SYSTEMS)
    var nb = _n(p, HW_BLOCKS)
    var entry = i // nb
    var block = i - entry * nb
    var whole = entry // (size * size)
    var place = entry - whole * size * size
    var row = place // size
    var column = place - row * size
    var total = D64_ZERO
    if column <= row:
        var draw = whole // systems
        var own = _Columns[KIND](p, whole - draw * systems)
        var left = own.column(row)
        var right = own.column(column)
        for k in range(block * SENS_BLOCK, min(_n(p, HW_ROWS), (block + 1) * SENS_BLOCK)):  # the block's rows
            var point = _row(b, _n(p, HW_N), draw, k)
            total = dadd(total, dmul(left.at(a, point), right.at(a, point)))
    d0[unsafe_offset=i] = total


@always_inline
def _factor(i: Int, p: TailsP, d0: TailsP):
    """System i with the penalty on its diagonal, and its Cholesky factor in its place; no numbers where a pivot is not above 0."""
    var size = _n(p, 0)
    var at = i * size * size
    for k in range(size):  # small-loop(the diagonal)
        d0[unsafe_offset=at + k * size + k] = dadd(d0[unsafe_offset=at + k * size + k], p[unsafe_offset=1])
    if chol_factor_d64(d0, at, at, size) != 0:
        for k in range(size):  # small-loop(as above)
            d0[unsafe_offset=at + k * size + k] = D64_NAN


@always_inline
def _side[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """A block of an entry of F'v of a system of a draw: v the draw's line of c, or (HW_OWN) the line of the entry's own term."""
    var size = _n(p, HW_SIZE)
    var systems = _n(p, HW_SYSTEMS)
    var nb = _n(p, HW_BLOCKS)
    var rows = _n(p, HW_ROWS)
    var entry = i // nb
    var block = i - entry * nb
    var whole = entry // size
    var column = entry - whole * size
    var draw = whole // systems
    var system = whole - draw * systems
    var line = draw
    if _n(p, HW_OWN) != 0:
        var term = system
        comptime if KIND == 1:
            term = column // _n(p, HW_BASIS)
        line = draw * _n(p, HW_TERMS) + _n(p, HW_FIRST) + term
    var own = _Columns[KIND](p, system).column(column)
    var total = D64_ZERO
    for k in range(block * SENS_BLOCK, min(rows, (block + 1) * SENS_BLOCK)):  # the block's rows
        total = dadd(total, dmul(own.at(a, _row(b, _n(p, HW_N), draw, k)), c[unsafe_offset=line * rows + k]))
    d0[unsafe_offset=i] = total


@always_inline
def _term[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """A term of the order at a row of a draw, from the coefficients c, in its place among the terms in all."""
    var rows = _n(p, HW_ROWS)
    var size = _n(p, HW_SIZE)
    var systems = _n(p, HW_SYSTEMS)
    var m = _n(p, HW_BASIS)
    var terms = systems
    comptime if KIND == 1:
        terms = _n(p, HW_D)
    var line = i // rows
    var k = i - line * rows
    var draw = line // terms
    var term = line - draw * terms
    var system = term
    var first = 0
    var many = size
    comptime if KIND == 1:  # (the variable's own columns of the one system)
        system = 0
        first = term * m
        many = m
    var own = _Columns[KIND](p, system)
    var point = _row(b, _n(p, HW_N), draw, k)
    var coefficients = c.unsafe_offset((draw * systems + system) * size)
    var total = D64_ZERO
    for q in range(first, first + many):  # the term's columns
        total = dadd(total, dmul(own.column(q).at(a, point), coefficients[unsafe_offset=q]))
    d0[unsafe_offset=(draw * _n(p, HW_TERMS) + _n(p, HW_FIRST) + term) * rows + k] = total


@always_inline
def _rest[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    var rows = _n(p, 0)
    var draw = i // rows
    var k = i - draw * rows
    var own = (draw * _n(p, 3) + _n(p, 2)) * rows + k
    var total = D64_ZERO
    for u in range(_n(p, 1)):  # the terms
        total = dadd(total, a[unsafe_offset=own + u * rows])
    comptime if KIND == 0:
        total = dsub(b[unsafe_offset=i], total)
    elif KIND == 1:
        total = dadd(b[unsafe_offset=i], total)
    d0[unsafe_offset=i] = total


# ---------------------------------------------------------------- the indices


@always_inline
def _lines(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """The lines HL_* of each draw: a the terms, b Y less its mean, c the terms' sum."""
    var rows = _n(p, 0)
    var terms = _n(p, 1)
    var each = HL_OF_TERM * terms + HL_OF_DRAW
    var line = i // rows
    var k = i - line * rows
    var draw = line // each
    var which = line - draw * each
    var y = b[unsafe_offset=draw * rows + k]
    var whole = c[unsafe_offset=draw * rows + k]
    var made = whole
    if which < HL_OF_TERM * terms:
        var kind = which // terms
        made = a[unsafe_offset=(draw * terms + which - kind * terms) * rows + k]
        if kind == 1:
            made = dmul(made, made)
        elif kind == 2:
            made = dmul(made, y)
        elif kind == 3:
            made = dmul(made, whole)
    elif which == HL_OF_TERM * terms + 1:
        made = dmul(y, y)
    elif which == HL_OF_TERM * terms + 2:
        made = y
    d0[unsafe_offset=i] = made


@always_inline
def _about_means(product: D64, x: D64, y: D64, rows: Int) -> D64:
    """The sum of products of two lines about their means, from the sums."""
    return dsub(product, ddiv(dmul(x, y), dfrom_int(rows)))


@always_inline
def _room(sums: TailsP, terms: Int, rows: Int) -> D64:
    """The squares of a draw's Y about their mean."""
    var own = sums.unsafe_offset(HL_OF_TERM * terms)
    return _about_means(own[unsafe_offset=1], own[unsafe_offset=2], own[unsafe_offset=2], rows)


@always_inline
def _index(sums: TailsP, terms: Int, rows: Int, which: Int, u: Int, room: D64) -> D64:
    """Sa (which 0), Sb (1) or S (2) of term u from a draw's sums and its `_room`."""
    var mean = sums[unsafe_offset=u]
    var own = sums.unsafe_offset(HL_OF_TERM * terms)
    var made = D64_ZERO
    if which == 2:
        made = _about_means(sums[unsafe_offset=2 * terms + u], mean, own[unsafe_offset=2], rows)
    else:
        made = _about_means(sums[unsafe_offset=terms + u], mean, mean, rows)
        if which == 1:
            made = dsub(_about_means(sums[unsafe_offset=3 * terms + u], mean, own[unsafe_offset=0], rows), made)
    return ddiv(made, room)


@always_inline
def _holds(d: Int, u: Int, end1: Int, end2: Int, j: Int) -> Bool:
    """Whether variable j is one of term u's."""
    var first = 0
    var second = 0
    var third = 0
    _members(d, u, end1, end2, first, second, third)
    return first == j or second == j or third == j


@always_inline
def _numbers(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """The numbers of a draw: Sa, Sb and S of every term, ST of every variable (the S of the terms that hold it), and the sums of the three."""
    var rows = _n(p, 0)
    var terms = _n(p, 1)
    var d = _n(p, 2)
    var each = 3 * terms + d + 3
    var draw = i // each
    var v = i - draw * each
    var sums = a.unsafe_offset(draw * (HL_OF_TERM * terms + HL_OF_DRAW))
    var room = _room(sums, terms, rows)
    var made = D64_ZERO
    if v < 3 * terms:
        made = _index(sums, terms, rows, v // terms, v % terms, room)
    elif v < 3 * terms + d:
        for u in range(terms):  # the terms
            if _holds(d, u, _n(p, 3), _n(p, 4), v - 3 * terms):
                made = dadd(made, _index(sums, terms, rows, 2, u, room))
    else:
        for u in range(terms):  # the terms
            made = dadd(made, _index(sums, terms, rows, v - 3 * terms - d, u, room))
    d0[unsafe_offset=i] = made


@always_inline
def _test(i: Int, p: TailsP, a: TailsP, d0: TailsP):
    """1 where term u of a draw is told from nothing by the F test of Y's squares about the mean with it and without."""
    var rows = _n(p, 0)
    var terms = _n(p, 1)
    var draw = i // terms
    var u = i - draw * terms
    var sums = a.unsafe_offset(draw * (HL_OF_TERM * terms + HL_OF_DRAW))
    var order = 0 if u < _n(p, 2) else (1 if u < _n(p, 3) else 2)
    var size = _n(p, 4 + 2 * order)
    # with it less without: 2 e y - e^2
    var gain = dsub(dmul(D64_TWO, sums[unsafe_offset=2 * terms + u]), sums[unsafe_offset=terms + u])
    var left = dsub(_room(sums, terms, rows), gain)
    var f = ddiv(ddiv(gain, dfrom_int(size)), ddiv(left, dfrom_int(rows - size)))
    d0[unsafe_offset=i] = D64_ONE if dgt(f, p[unsafe_offset=5 + 2 * order]) else D64_ZERO


# ---------------------------------------------------------------- the gradient


@always_inline
def _weight(i: Int, p: TailsP, a: TailsP, b: TailsP, d0: TailsP):
    """Of a draw, over its V and the draws: the gradients in Sa, Sb and S of every term (S with those of the ST that hold it), then - 2 L / V.
    b: four lines of `terms` numbers, the gradients in Sa, Sb, S and ST."""
    var rows = _n(p, 0)
    var terms = _n(p, 1)
    var each = 3 * terms + 1
    var draw = i // each
    var v = i - draw * each
    var sums = a.unsafe_offset(draw * (HL_OF_TERM * terms + HL_OF_DRAW))
    var room = _room(sums, terms, rows)
    var over = ddiv(D64_ONE, dmul(room, dfrom_int(_n(p, 5))))
    var made = D64_ZERO
    if v < 3 * terms:
        made = _given(p, b, v // terms, v % terms)
    else:
        for u in range(terms):  # the terms
            for which in range(3):  # small-loop(Sa, Sb and S)
                made = dadd(made, dmul(_given(p, b, which, u), _index(sums, terms, rows, which, u, room)))
        made = dneg(dmul(D64_TWO, made))
    d0[unsafe_offset=i] = dmul(over, made)


@always_inline
def _given(p: TailsP, b: TailsP, which: Int, u: Int) -> D64:
    """The gradient given in Sa, Sb or S of term u."""
    var terms = _n(p, 1)
    var made = b[unsafe_offset=which * terms + u]
    if which == 2:
        var first = 0
        var second = 0
        var third = 0
        _members(_n(p, 2), u, _n(p, 3), _n(p, 4), first, second, third)
        made = dadd(made, b[unsafe_offset=3 * terms + first])
        if second >= 0:
            made = dadd(made, b[unsafe_offset=3 * terms + second])
        if third >= 0:
            made = dadd(made, b[unsafe_offset=3 * terms + third])
    return made


@always_inline
def _less_mean(lines: TailsP, means: TailsP, line: Int, rows: Int, k: Int) -> D64:
    """Number k of a line of a draw, less the line's mean."""
    return dsub(lines[unsafe_offset=line * rows + k], means[unsafe_offset=line])


@always_inline
def _pull(i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """2 ga e + g y + gb (E - 2 e) of a term at a row (a: the lines, b: their means, c: `_weight`)."""
    var rows = _n(p, 0)
    var terms = _n(p, 1)
    var each = HL_OF_TERM * terms + HL_OF_DRAW
    var line = i // rows
    var k = i - line * rows
    var draw = line // terms
    var u = line - draw * terms
    var lines = a.unsafe_offset(draw * each * rows)
    var means = b.unsafe_offset(draw * each)
    var weights = c.unsafe_offset(draw * (3 * terms + 1))
    var twice = dmul(D64_TWO, _less_mean(lines, means, u, rows, k))
    var whole = _less_mean(lines, means, HL_OF_TERM * terms, rows, k)
    var y = _less_mean(lines, means, HL_OF_TERM * terms + 2, rows, k)
    var made = dadd(dmul(weights[unsafe_offset=u], twice), dmul(weights[unsafe_offset=2 * terms + u], y))
    d0[unsafe_offset=i] = dadd(made, dmul(weights[unsafe_offset=terms + u], dsub(whole, twice)))


@always_inline
def _pull_shared[KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP):
    """KIND 0: the sum of gb e over the terms, which each of them takes; 1: the sum of g e, less 2 L / V times y, which y takes itself."""
    var rows = _n(p, 0)
    var terms = _n(p, 1)
    var each = HL_OF_TERM * terms + HL_OF_DRAW
    var draw = i // rows
    var k = i - draw * rows
    var lines = a.unsafe_offset(draw * each * rows)
    var means = b.unsafe_offset(draw * each)
    var weights = c.unsafe_offset(draw * (3 * terms + 1))
    var total = D64_ZERO
    for u in range(terms):  # the terms
        total = dadd(total, dmul(weights[unsafe_offset=(KIND + 1) * terms + u], _less_mean(lines, means, u, rows, k)))
    comptime if KIND == 1:
        total = dadd(total, dmul(weights[unsafe_offset=3 * terms], _less_mean(lines, means, HL_OF_TERM * terms + 2, rows, k)))
    d0[unsafe_offset=i] = total


@always_inline
def sens_cell_hdmr[CELL: Int, KIND: Int](i: Int, p: TailsP, a: TailsP, b: TailsP, c: TailsP, d0: TailsP, d1: TailsP):
    """Unit i of a step of this file."""
    comptime if CELL == SC_HD_RANGE:
        _range(i, p, a, d0)
    elif CELL == SC_HD_RANGE_JOIN:
        _range_join(i, p, a, d0)
    elif CELL == SC_HD_BASIS:
        # spline r of variable j at a point (a), the variable's range (b) taken to [0, 1]
        var d = _n(p, 0)
        var m = _n(p, 1) + 3
        var at = i // m
        var ends = b.unsafe_offset(2 * (at % d))
        var width = dsub(ends[unsafe_offset=1], ends[unsafe_offset=0])
        var x = ddiv(dsub(a[unsafe_offset=at], ends[unsafe_offset=0]), width) if dgt(width, D64_ZERO) else D64_ZERO
        d0[unsafe_offset=i] = _spline(x, i - at * m, _n(p, 1))
    elif CELL == SC_HD_KEYS:
        var n = _n(p, 0)
        d0[unsafe_offset=i] = draw_permutation_key(p[unsafe_offset=2], _n(p, 1) + i // n, i % n)
    elif CELL == SC_HD_VALUES:
        var rows = _n(p, 1)
        d0[unsafe_offset=i] = a[unsafe_offset=_row(b, _n(p, 0), i // rows, i % rows)]
    elif CELL == SC_HD_GRAM:
        _gram[KIND](i, p, a, b, d0)
    elif CELL == SC_HD_FACTOR:
        _factor(i, p, d0)
    elif CELL == SC_HD_SIDE:
        _side[KIND](i, p, a, b, c, d0)
    elif CELL == SC_HD_SOLVE:
        # the coefficients of system i in the place of its right-hand side (a: the factors)
        var size = _n(p, 0)
        chol_forward_d64(a, i * size * size, size, d0, i * size, 1, i * size, 1)
        chol_backward_d64(a, i * size * size, size, d0, i * size, 1, i * size, 1)
    elif CELL == SC_HD_TERM:
        _term[KIND](i, p, a, b, c, d0)
    elif CELL == SC_HD_REST:
        _rest[KIND](i, p, a, b, d0)
    elif CELL == SC_HD_LINES:
        _lines(i, p, a, b, c, d0)
    elif CELL == SC_HD_INDEX:
        _numbers(i, p, a, d0)
    elif CELL == SC_HD_TEST:
        _test(i, p, a, d0)
    elif CELL == SC_HD_MEAN:
        var draws = _n(p, 0)
        var total = D64_ZERO
        for r in range(draws):  # the draws
            total = dadd(total, a[unsafe_offset=r * _n(p, 1) + i])
        comptime if KIND == 0:
            total = ddiv(total, dfrom_int(draws))
        elif KIND == 2:
            total = UInt64(dto_int(total))
        d0[unsafe_offset=i] = total
    elif CELL == SC_HD_WEIGHT:
        _weight(i, p, a, b, d0)
    elif CELL == SC_HD_PULL:
        _pull(i, p, a, b, c, d0)
    elif CELL == SC_HD_PULL_SHARED:
        _pull_shared[KIND](i, p, a, b, c, d0)
    elif CELL == SC_HD_MOVE:
        # a term of the order at a row of a draw, and the draw's line b
        var rows = _n(p, 0)
        var line = i // rows
        var draw = line // _n(p, 1)
        var at = (draw * _n(p, 3) + _n(p, 2) + line - draw * _n(p, 1)) * rows + i - line * rows
        var moved = b[unsafe_offset=draw * rows + i - line * rows]
        comptime if KIND == 1:
            moved = dneg(moved)
        d0[unsafe_offset=at] = dadd(d0[unsafe_offset=at], moved)
    else:
        comptime assert CELL == SC_HD_PUT, "sensitivity/cells_hdmr.mojo: unknown step"
        # place i of a draw's order: its number at the point it is, 0 of a point the draw left out
        var n = _n(p, 0)
        var rows = _n(p, 1)
        var draw = i // n
        var k = i - draw * n
        d0[unsafe_offset=draw * n + _row(b, n, draw, k)] = a[unsafe_offset=draw * rows + k] if k < rows else D64_ZERO
