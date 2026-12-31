# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SETUP OF THE TWO NUMERICAL INVERSES: a table of polynomials in the probability (sampling/words.mojo TABLE_INVERSE), cut finer
until a probability taken to a number and back by the distribution function moves by no more than u_resolution.

POLYNOMIAL (G. Derflinger, W. Hoermann, J. Leydold, ACM TOMACS 20 (2010), 18: random variate generation by numerical inversion when
only the density is known). The density is integrated between g + 1 nodes of a piece by the five-point rule of Gauss and Legendre,
the polynomial of degree g through the nodes takes the integrals back to the nodes, and it is judged in the middle, in probability,
between each two of them, by the same rule from the node below. The rule itself is judged by the two halves on both sides of that middle:
at a pole or a jump of the density their sum differs from the whole, and the piece is cut until what it holds no longer counts.
HERMITE (W. Hoermann, J. Leydold, ACM TOMACS 13 (2003), 347): the distribution function at a piece's ends, with the density (order 3)
and its derivative (order 5) there, judged at the piece's middle.

Every piece that is still cut is asked for in the same round, so a setup asks for the density a few tens of times, each time at all its
points at once, on the column. The pieces, at most _MOST, are the table's own structure: the host makes their polynomials, each piece by
itself and over the cores where they are many (core/host_column.mojo `host_items` with the operations counted), in core/d64_words.mojo's
arithmetic, so every library makes the same table. What stays one pass over the pieces is what adds one to the last (the area, the
probabilities below, the guide) or only moves words (`Pieces.cut`). No state.

THE REFUSALS. What the density or the distribution function itself makes impossible is scipy.stats.sampling's UNURANError, here, in
sampling/reach.mojo, hat_setup.mojo and draws.mojo; an argument that is none (sampling_entry.mojo) is a ValueError, as SciPy's."""
from core.host_column import host_items
from sampling.density import ASK_CDF, ASK_PDF, Density
from sampling.reach import reach_of, reach_of_cdf
from sampling.real import Real, larger, real, whole
from sampling.words import (
    RULE_POINTS, T_A, T_AREA, T_COUNT, T_GUIDE, T_HEAD, T_HIGH, T_KIND, T_LAST, T_LOW, T_MAGIC, T_ORDER, TABLE_INVERSE,
    TABLE_MAGIC, rule_node, rule_weight,
)

comptime _MOST = 100000
#: a pole is approached by halves, and 1,100 of them pass every float64
comptime _ROUNDS = 1200

# what a round makes of an open piece
comptime _STRAIGHT = 0
comptime _JUDGED = 1
comptime _SPLIT = 2
comptime _FALLS = 3


struct Pieces(Movable):
    """The pieces, rising: their ends, their probabilities, whether each is finished, and `2 order - 1` words of its polynomial in Newton's
    form, order - 1 nodes and then order coefficients."""
    var order: Int
    var low: List[Real]
    var high: List[Real]
    var mass: List[Real]
    var made: List[Bool]
    var words: List[Real]

    def __init__(out self, order: Int):
        self.order = order
        self.low = List[Real]()
        self.high = List[Real]()
        self.mass = List[Real]()
        self.made = List[Bool]()
        self.words = List[Real]()

    def add(mut self, low: Real, high: Real):
        """One more open piece."""
        self.low.append(low)
        self.high.append(high)
        self.mass.append(real(0.0))
        self.made.append(False)
        for _ in range(2 * self.order - 1):  # small-loop(a polynomial's words)
            self.words.append(real(0.0))

    def count(self) -> Int:
        return len(self.low)

    def middle(self, k: Int) -> Real:
        return self.low[k] + (self.high[k] - self.low[k]) * real(0.5)

    def open(self) -> List[Int]:
        var which = List[Int]()
        for k in range(len(self.made)):  # driver-loop: over a table's pieces
            if not self.made[k]:
                which.append(k)
        return which^

    def straight(mut self, k: Int, mass: Real):
        """A line over piece k: of one that holds nothing, its lower end."""
        var at = k * (2 * self.order - 1)
        for j in range(2 * self.order - 1):  # small-loop(a polynomial's words)
            self.words[at + j] = real(0.0)
        if mass > real(0.0):
            self.words[at + self.order - 1] = (self.high[k] - self.low[k]) / mass
        self.mass[k] = mass
        self.made[k] = True

    def at(self, k: Int, v: Real) -> Real:
        """Piece k's number at v above its lower probability."""
        var nodes = k * (2 * self.order - 1)
        var terms = nodes + self.order - 1
        var p = self.words[terms + self.order - 1]
        for j in range(self.order - 2, -1, -1):  # small-loop(the terms)
            p = self.words[terms + j] + (v - self.words[nodes + j]) * p
        return self.low[k] + v * p

    def through(mut self, k: Int, x: List[Real], u: List[Real], first: Int, mut guess: List[Real], to: Int) -> Int:
        """Piece k's polynomial through its order + 1 nodes, the words of x and u from `first`, and its numbers at the middles between them,
        in `guess` from `to`; _SPLIT where it does not rise."""
        var order = self.order
        var nodes = k * (2 * order - 1)
        var terms = nodes + order - 1
        for j in range(1, order + 1):  # small-loop(the nodes)
            if not (u[first + j] > u[first + j - 1]):
                return _SPLIT
            self.words[terms + j - 1] = x[first + j] - x[first]
        for level in range(1, order + 1):  # small-loop(the divided differences, the first of which is 0 at the lower end)
            for j in range(order, level - 1, -1):  # small-loop(as above)
                var before = self.words[terms + j - 2] if j > 1 else real(0.0)
                self.words[terms + j - 1] = (self.words[terms + j - 1] - before) / (u[first + j] - u[first + j - level])
        for j in range(1, order):  # small-loop(the nodes)
            self.words[nodes + j - 1] = u[first + j]
        for j in range(1, order + 1):  # small-loop(the places judged)
            var y = self.at(k, (u[first + j - 1] + u[first + j]) * real(0.5))
            guess[to + j - 1] = y
            if not (y >= x[first + j - 1] and y <= x[first + j]):
                return _SPLIT
        return _JUDGED

    def cut(self, split: List[Bool], where: String) raises -> Pieces:
        """The pieces with each of `split` in two, open."""
        var made = Pieces(self.order)
        var each = 2 * self.order - 1
        for k in range(self.count()):  # driver-loop: over a table's pieces
            if not split[k]:
                made.low.append(self.low[k])
                made.high.append(self.high[k])
                made.mass.append(self.mass[k])
                made.made.append(self.made[k])
                for j in range(each):  # small-loop(a polynomial's words)
                    made.words.append(self.words[k * each + j])
                continue
            var middle = self.middle(k)
            if not (middle > self.low[k] and middle < self.high[k]):
                raise Error("UNURANError: " + where + ": u_resolution is not reached at " + String(middle.value())
                            + ", where the function jumps by more than it: give a larger one, or the jump as an end of the domain")
            made.add(self.low[k], middle)
            made.add(middle, self.high[k])
        if made.count() > _MOST:
            raise Error("UNURANError: " + where + ": u_resolution needs more than " + String(_MOST) + " pieces: give a larger one")
        return made^


@always_inline
def _rule_points(mut points: List[Real], at: Int, low: Real, high: Real):
    """The rule's nodes over (low, high), the words of `points` from `at`."""
    var half = (high - low) * real(0.5)
    for k in range(RULE_POINTS):  # small-loop(the rule)
        points[at + k] = low + half + half * Real(rule_node(k))


@always_inline
def _rule_sum(v: List[Real], at: Int, low: Real, high: Real) -> Real:
    var half = (high - low) * real(0.5)
    var sum = real(0.0)
    for k in range(RULE_POINTS):  # small-loop(the rule)
        sum = sum + half * (Real(rule_weight(k)) * v[at + k])
    return sum


def table_of(pieces: Pieces, low: Real, high: Real, area: Real, error: Real) -> List[UInt64]:
    """The table of finished pieces, whose probabilities add up to `area`."""
    var n = pieces.count()
    var order = pieces.order
    var each = 2 * order - 1
    var t = List[UInt64](length=T_HEAD + 3 * n + 1 + n * each, fill=UInt64(0))
    t[T_MAGIC] = whole(TABLE_MAGIC).w
    t[T_KIND] = whole(TABLE_INVERSE).w
    t[T_COUNT] = whole(n).w
    t[T_ORDER] = whole(order).w
    t[T_LOW] = low.w
    t[T_HIGH] = high.w
    t[T_GUIDE] = whole(n).w
    t[T_AREA] = area.w
    t[T_A] = error.w
    t[T_LAST] = pieces.high[n - 1].w
    var below = real(0.0)
    for k in range(n):  # driver-loop: over a table's pieces
        t[T_HEAD + k] = (below / area).w
        t[T_HEAD + n + 1 + k] = pieces.low[k].w
        below = below + pieces.mass[k]
    t[T_HEAD + n] = real(1.0).w

    def scaled(k: Int) {imm pieces, imm area, imm order, imm each, imm n, mut t}:
        var at = T_HEAD + 3 * n + 1 + k * each
        for j in range(order - 1):  # small-loop(the nodes)
            t[at + j] = (pieces.words[k * each + j] / area).w
        var scale = area  # (the terms are divided by powers of the probability: over the whole area, multiplied by its powers)
        for j in range(order):  # small-loop(the terms)
            t[at + order - 1 + j] = (pieces.words[k * each + order - 1 + j] * scale).w
            scale = scale * area

    host_items(scaled, n, n * 3 * order)
    var piece = 0
    for g in range(n):  # driver-loop: over the guide's entries
        var x = whole(g) / whole(n)
        while piece < n - 1 and Real(t[T_HEAD + piece + 1]) < x:  # (the pieces are walked once for all entries)
            piece += 1
        t[T_HEAD + 2 * n + 1 + g] = whole(piece).w
    return t^


def polynomial_table(mut f: Density, center: Real, low: Real, high: Real, order: Int, resolution: Real) raises -> List[UInt64]:
    """NumericalInversePolynomial's table (module note)."""
    var reach = reach_of(f, center, low, high, resolution * real(0.01))
    if len(reach.edges) < 2:
        raise Error("UNURANError: " + f.where + ": the domain holds no part of the density")
    var pieces = Pieces(order)
    for k in range(len(reach.edges) - 1):  # small-loop(the first cut)
        pieces.add(reach.edges[k], reach.edges[k + 1])
    # the nodes: s^2 (3 - 2 s) of equal parts, close to Chebyshev's (1 - cos pi s) / 2 and exact in float64 arithmetic
    var shares = List[Real]()
    for k in range(order + 1):  # small-loop(the nodes)
        var s = whole(k) / whole(order)
        shares.append(s * s * (real(3.0) - (s + s)))
    var wide = order + 1
    var worst = real(0.0)
    for _ in range(_ROUNDS):  # driver-loop: over the rounds of cutting
        var which = pieces.open()
        var m = len(which)
        if m == 0:
            break
        var x = List[Real](length=m * wide, fill=real(0.0))  # order + 1 nodes a piece
        var points = List[Real](length=m * order * RULE_POINTS, fill=real(0.0))

        def placed(w: Int) {imm pieces, imm which, imm shares, imm order, imm wide, mut x, mut points}:
            var a = pieces.low[which[w]]
            var b = pieces.high[which[w]]
            for k in range(wide):  # small-loop(the nodes)
                x[w * wide + k] = b if k == order else a + (b - a) * shares[k]
                if k > 0:
                    _rule_points(points, (w * order + k - 1) * RULE_POINTS, x[w * wide + k - 1], x[w * wide + k])

        host_items(placed, m, m * order * 20)
        var v = f.values(ASK_PDF, points)
        var u = List[Real](length=m * wide, fill=real(0.0))  # the probability from the piece's lower end to each node

        def summed(w: Int) {imm v, imm x, imm order, imm wide, mut u}:
            var held = real(0.0)
            for k in range(1, wide):  # small-loop(the nodes)
                held = held + _rule_sum(v, (w * order + k - 1) * RULE_POINTS, x[w * wide + k - 1], x[w * wide + k])
                u[w * wide + k] = held

        host_items(summed, m, m * order * 18)
        for w in range(m):  # driver-loop: over the open pieces
            var held = u[w * wide + order]
            if not (held >= real(0.0) and held.finite()):
                raise Error("UNURANError: " + f.where + ": the density is negative or not finite between " + String(x[w * wide].value())
                            + " and " + String(x[w * wide + order].value()) + ": give the place as an end of the domain")
            pieces.mass[which[w]] = held
        var area = real(0.0)
        for k in range(pieces.count()):  # driver-loop: over a table's pieces
            area = area + pieces.mass[k]
        var allowed = resolution * area
        # each open piece's polynomial, and the points that judge it
        var fate = List[Int](length=m, fill=_STRAIGHT)
        var guess = List[Real](length=m * order, fill=real(0.0))
        var least = allowed * real(0.015625)

        def shaped(w: Int) {imm which, imm x, imm u, imm order, imm wide, imm least, mut pieces, mut guess, mut fate}:
            var mass = u[w * wide + order]
            if mass <= least:  # (nothing that u_resolution sees)
                pieces.straight(which[w], mass)
            else:
                fate[w] = pieces.through(which[w], x, u, w * wide, guess, w * order)

        host_items(shaped, m, m * order * (4 * order + 6))
        var split = List[Bool](length=pieces.count(), fill=False)
        var judged = List[Int]()
        for w in range(m):  # driver-loop: over the open pieces
            if fate[w] == _SPLIT:
                split[which[w]] = True
            elif fate[w] == _JUDGED:
                judged.append(w)
        var n = len(judged)
        points = List[Real](length=2 * n * order * RULE_POINTS, fill=real(0.0))

        def halved(j: Int) {imm judged, imm x, imm guess, imm order, imm wide, mut points}:
            var first = judged[j] * wide
            for k in range(order):  # small-loop(the places judged): the rule below each and above it
                var y = guess[judged[j] * order + k]
                var at = 2 * (j * order + k) * RULE_POINTS
                _rule_points(points, at, x[first + k], y)
                _rule_points(points, at + RULE_POINTS, y, x[first + k + 1])

        host_items(halved, n, n * order * 36)
        v = f.values(ASK_PDF, points)
        var off = List[Real](length=n, fill=real(0.0))   # the polynomial's largest error at a middle
        var lost = List[Real](length=n, fill=real(0.0))  # what the rule and its halves differ by, over the piece

        def weighed(j: Int) {imm judged, imm x, imm u, imm v, imm guess, imm order, imm wide, mut off, mut lost}:
            var first = judged[j] * wide
            for k in range(order):  # small-loop(the places judged)
                var y = guess[judged[j] * order + k]
                var at = 2 * (j * order + k) * RULE_POINTS
                var under = _rule_sum(v, at, x[first + k], y)
                var over = _rule_sum(v, at + RULE_POINTS, y, x[first + k + 1])
                var gap = (u[first + k] + under - (u[first + k] + u[first + k + 1]) * real(0.5)).size()
                off[j] = gap if gap > off[j] else off[j]
                lost[j] = lost[j] + (under + over - (u[first + k + 1] - u[first + k])).size()  # (a NaN stays in it: the piece is cut)

        host_items(weighed, n, n * order * 44)
        # the rule may lose a quarter of u_resolution over all pieces, each its share by what it holds; never asked for less than rounding
        var share = resolution * real(0.25) + whole(order) * real(4.440892098500626e-16)
        for j in range(n):  # driver-loop: over the judged pieces
            var k = which[judged[j]]
            var spare = share * pieces.mass[k] + allowed * real(6.103515625e-05)
            if off[j] <= allowed * real(0.5) and lost[j] <= spare:
                pieces.made[k] = True
                worst = larger(worst, off[j] + lost[j])
            else:
                split[k] = True
        pieces = pieces.cut(split, f.where)
    if len(pieces.open()) != 0:
        raise Error("UNURANError: " + f.where + ": u_resolution is not reached: the density has a pole or a jump inside its domain")
    var area = real(0.0)
    for k in range(pieces.count()):  # driver-loop: over a table's pieces
        area = area + pieces.mass[k]
    return table_of(pieces, low, high, area, worst / area)


struct _Ends(Movable):
    """The distribution function, the density and its derivative at the pieces' ends."""
    var x: List[Real]
    var u: List[Real]
    var f: List[Real]
    var d: List[Real]

    def __init__(out self):
        self.x = List[Real]()
        self.u = List[Real]()
        self.f = List[Real]()
        self.d = List[Real]()


def _ends_of(mut f: Density, var x: List[Real], order: Int, low: Real, high: Real, bottom: Real, whole_: Real) raises -> _Ends:
    var made = _Ends()
    var u = f.values(ASK_CDF, x)
    for k in range(len(u)):  # driver-loop: over the new ends
        made.u.append((u[k] - bottom) / whole_)
    if order > 1:
        var v = f.values(ASK_PDF, x)
        for k in range(len(v)):  # driver-loop: over the new ends
            made.f.append(v[k] / whole_)
    if order > 3:
        var v = f.slopes(x, low, high)
        for k in range(len(v)):  # driver-loop: over the new ends
            made.d.append(v[k] / whole_)
    made.x = x^
    return made^


def _hermite(mut p: Pieces, k: Int, e: _Ends) -> Bool:
    """Piece k's polynomial from its two ends; False where it may turn back."""
    var order = p.order
    var n = k * (2 * order - 1)  # its nodes, then
    var c = n + order - 1        # its coefficients
    var d = e.u[k + 1] - e.u[k]
    var secant = (p.high[k] - p.low[k]) / d
    p.mass[k] = d
    if order == 1:
        p.words[c] = secant
        return True
    if not (e.f[k] > real(0.0) and e.f[k + 1] > real(0.0) and e.f[k].finite() and e.f[k + 1].finite()):
        return False
    var a = real(1.0) / e.f[k]
    var b = real(1.0) / e.f[k + 1]
    # the divided differences over the lower end (twice or three times), then the upper one; the nodes at the lower end are 0
    var t001 = (secant - a) / d
    var t011 = (b - secant) / d
    p.words[c] = a
    if order == 3:
        p.words[c + 1] = t001
        p.words[c + 2] = (t011 - t001) / d
        p.words[n + 1] = d
        return a <= secant * real(3.0) and b <= secant * real(3.0)  # (F. Fritsch, R. Carlson 1980: it rises)
    var bend = -(e.d[k] * (a * (a * a))) * real(0.5)  # half the second derivative of the inverse, -f' / f^3
    var bent = -(e.d[k + 1] * (b * (b * b))) * real(0.5)
    if not (bend.finite() and bent.finite()):
        return False
    var t0001 = (t001 - bend) / d
    var t0011 = (t011 - t001) / d
    var t0111 = (bent - t011) / d
    var t00011 = (t0011 - t0001) / d
    var t00111 = (t0111 - t0011) / d
    p.words[c + 1] = bend
    p.words[c + 2] = t0001
    p.words[c + 3] = t00011
    p.words[c + 4] = (t00111 - t00011) / d
    p.words[n + 2] = d
    p.words[n + 3] = d
    var before = p.low[k]
    for j in range(1, 9):  # small-loop(eight places: it rises)
        var y = p.high[k] if j == 8 else p.at(k, d * real(Float64(j) * 0.125))
        if not (y > before):
            return False
        before = y
    return True


def hermite_table(mut f: Density, low: Real, high: Real, order: Int, resolution: Real, points: List[Real]) raises -> List[UInt64]:
    """NumericalInverseHermite's table (module note)."""
    var bottom = real(0.0)
    var top = real(1.0)
    if low.finite() or high.finite():  # (the distribution held to the domain)
        var at: List[Real] = [low if low.finite() else high, high if high.finite() else low]
        var v = f.values(ASK_CDF, at)
        bottom = v[0] if low.finite() else bottom
        top = v[1] if high.finite() else top
    var held = top - bottom
    if not (held > real(0.0)):
        raise Error("UNURANError: " + f.where + ": cdf does not rise over the domain")
    var center = f.middle() if f.is_law() else real(0.0)
    var edges = reach_of_cdf(f, center, low, high, resolution * real(0.03125), points, bottom, held)
    if len(edges) < 2:
        raise Error("UNURANError: " + f.where + ": the domain holds no part of the distribution")
    var pieces = Pieces(order)
    for k in range(len(edges) - 1):  # small-loop(the first cut)
        pieces.add(edges[k], edges[k + 1])
    var ends = _ends_of(f, edges^, order, low, high, bottom, held)
    var worst = real(0.0)
    var least = resolution * real(0.03125)
    for _ in range(_ROUNDS):  # driver-loop: over the rounds of cutting
        var which = pieces.open()
        var m = len(which)
        if m == 0:
            break
        var fate = List[Int](length=m, fill=_STRAIGHT)
        var tried = List[Real](length=m, fill=real(0.0))

        def shaped(w: Int) {imm which, imm ends, imm least, mut pieces, mut tried, mut fate}:
            var k = which[w]
            var mass = ends.u[k + 1] - ends.u[k]
            if mass < real(0.0) or not mass.finite():
                fate[w] = _FALLS
            elif mass <= least:
                pieces.straight(k, mass)
            elif _hermite(pieces, k, ends):
                fate[w] = _JUDGED
                tried[w] = pieces.at(k, mass * real(0.5))
            else:
                fate[w] = _SPLIT

        host_items(shaped, m, m * 34 * order)
        var split = List[Bool](length=pieces.count(), fill=False)
        var judged = List[Int]()
        var guess = List[Real]()
        for w in range(m):  # driver-loop: over the open pieces
            var k = which[w]
            if fate[w] == _FALLS:
                raise Error("UNURANError: " + f.where + ": cdf falls between " + String(ends.x[k].value()) + " and "
                            + String(ends.x[k + 1].value()))
            if fate[w] == _JUDGED:
                judged.append(k)
                guess.append(tried[w])
            elif fate[w] == _SPLIT:
                split[k] = True
        var v = f.values(ASK_CDF, guess)
        for j in range(len(judged)):  # driver-loop: over the judged pieces
            var k = judged[j]
            var off = ((v[j] - bottom) / held - (ends.u[k] + ends.u[k + 1]) * real(0.5)).size()
            if off <= resolution:
                pieces.made[k] = True
                worst = off if off > worst else worst
            else:
                split[k] = True
        # the ends of the next round's pieces: a middle beside each lower end that is cut
        var fresh = List[Real]()
        for k in range(pieces.count()):  # driver-loop: over a table's pieces
            if split[k]:
                fresh.append(pieces.middle(k))
        pieces = pieces.cut(split, f.where)
        if len(fresh) == 0:
            break
        var between = _ends_of(f, fresh^, order, low, high, bottom, held)
        var next = _Ends()
        var at = 0
        for k in range(len(ends.x)):  # driver-loop: over the ends
            next.x.append(ends.x[k])
            next.u.append(ends.u[k])
            if order > 1:
                next.f.append(ends.f[k])
            if order > 3:
                next.d.append(ends.d[k])
            if k < len(split) and split[k]:
                next.x.append(between.x[at])
                next.u.append(between.u[at])
                if order > 1:
                    next.f.append(between.f[at])
                if order > 3:
                    next.d.append(between.d[at])
                at += 1
        ends = next^
    if len(pieces.open()) != 0:
        raise Error("UNURANError: " + f.where + ": u_resolution is not reached: cdf jumps inside its domain")
    var area = real(0.0)
    for k in range(pieces.count()):  # driver-loop: over a table's pieces
        area = area + pieces.mass[k]
    return table_of(pieces, low, high, area, worst)
