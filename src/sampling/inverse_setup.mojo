# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE SETUP OF THE TWO NUMERICAL INVERSES: a table of polynomials in the probability (sampling/words.mojo TABLE_INVERSE), cut finer
until a probability taken to a number and back by the distribution function moves by no more than u_resolution.

POLYNOMIAL (G. Derflinger, W. Hoermann, J. Leydold, ACM TOMACS 20 (2010), 18: random variate generation by numerical inversion when
only the density is known). The density is integrated between g + 1 nodes of a piece by the five-point rule of Gauss and Legendre,
the polynomial of degree g through the nodes takes the integrals back to the nodes, and it is judged in the middle, in probability,
between each two of them, by the same rule from the node below. HERMITE (W. Hoermann, J. Leydold, ACM TOMACS 13 (2003), 347): the
distribution function at a piece's ends, with the density (order 3) and its derivative (order 5) there, judged at the piece's middle.

Every piece that is still cut is asked for in the same round, so a setup asks for the density a few tens of times, each time at all its
points at once. The pieces, at most _MOST, are the table's own structure: the host makes their polynomials, in core/d64_words.mojo's
arithmetic, so every library makes the same table. No state."""
from sampling.density import ASK_CDF, ASK_PDF, Density
from sampling.reach import reach_of, reach_of_cdf
from sampling.real import Real, real, whole
from sampling.words import (
    RULE_POINTS, T_A, T_AREA, T_COUNT, T_GUIDE, T_HEAD, T_HIGH, T_KIND, T_LAST, T_LOW, T_MAGIC, T_ORDER, TABLE_INVERSE,
    TABLE_MAGIC, rule_node, rule_weight,
)

comptime _MOST = 100000
comptime _ROUNDS = 200


struct Piece(Copyable, Movable):
    """One piece: its ends, its probability, and its polynomial in Newton's form (order - 1 nodes, order coefficients)."""
    var low: Real
    var high: Real
    var mass: Real
    var nodes: List[Real]
    var terms: List[Real]
    var made: Bool

    def __init__(out self, low: Real, high: Real):
        self.low = low
        self.high = high
        self.mass = real(0.0)
        self.nodes = List[Real]()
        self.terms = List[Real]()
        self.made = False

    def straight(mut self, mass: Real, order: Int):
        """A line over the piece: of one that holds nothing, its lower end."""
        self.mass = mass
        self.nodes = List[Real](length=order - 1, fill=real(0.0))
        self.terms = List[Real](length=order, fill=real(0.0))
        if mass > real(0.0):
            self.terms[0] = (self.high - self.low) / mass
        self.made = True

    def at(self, v: Real) -> Real:
        """The polynomial's number at v above the piece's lower probability."""
        var k = len(self.terms) - 1
        var p = self.terms[k]
        while k > 0:  # small-loop(the terms)
            k -= 1
            p = self.terms[k] + (v - self.nodes[k]) * p
        return self.low + v * p


def _cut(var pieces: List[Piece], split: List[Bool], where: String) raises -> List[Piece]:
    """The pieces with each of `split` in two."""
    var made = List[Piece](capacity=len(pieces) + 8)
    for k in range(len(pieces)):  # driver-loop: over a table's pieces
        if not split[k]:
            made.append(pieces[k].copy())
            continue
        var middle = pieces[k].low + (pieces[k].high - pieces[k].low) * real(0.5)
        if not (middle > pieces[k].low and middle < pieces[k].high):
            raise Error("ValueError: " + where + ": u_resolution is not reached at " + String(middle.value())
                        + ", where the function jumps by more than it: give a larger one, or the jump as an end of the domain")
        made.append(Piece(pieces[k].low, middle))
        made.append(Piece(middle, pieces[k].high))
    if len(made) > _MOST:
        raise Error("ValueError: " + where + ": u_resolution needs more than " + String(_MOST) + " pieces: give a larger one")
    return made^


def _open(pieces: List[Piece]) -> List[Int]:
    var which = List[Int]()
    for k in range(len(pieces)):  # driver-loop: over a table's pieces
        if not pieces[k].made:
            which.append(k)
    return which^


def _rule_points(mut points: List[Real], low: Real, high: Real):
    var half = (high - low) * real(0.5)
    for k in range(RULE_POINTS):  # small-loop(the rule)
        points.append(low + half + half * Real(rule_node(k)))


def _rule_sum(v: List[Real], at: Int, low: Real, high: Real) -> Real:
    var half = (high - low) * real(0.5)
    var sum = real(0.0)
    for k in range(RULE_POINTS):  # small-loop(the rule)
        sum = sum + half * (Real(rule_weight(k)) * v[at + k])
    return sum


def table_of(pieces: List[Piece], order: Int, low: Real, high: Real, area: Real, error: Real) -> List[UInt64]:
    """The table of finished pieces, whose probabilities add up to `area`."""
    var n = len(pieces)
    var t = List[UInt64](length=T_HEAD + 3 * n + 1 + n * (2 * order - 1), fill=UInt64(0))
    t[T_MAGIC] = whole(TABLE_MAGIC).w
    t[T_KIND] = whole(TABLE_INVERSE).w
    t[T_COUNT] = whole(n).w
    t[T_ORDER] = whole(order).w
    t[T_LOW] = low.w
    t[T_HIGH] = high.w
    t[T_GUIDE] = whole(n).w
    t[T_AREA] = area.w
    t[T_A] = error.w
    t[T_LAST] = pieces[n - 1].high.w
    var below = real(0.0)
    var at = T_HEAD + 3 * n + 1
    for k in range(n):  # driver-loop: over a table's pieces
        t[T_HEAD + k] = (below / area).w
        t[T_HEAD + n + 1 + k] = pieces[k].low.w
        below = below + pieces[k].mass
        for j in range(order - 1):  # small-loop(the nodes)
            t[at + j] = (pieces[k].nodes[j] / area).w
        var scale = area  # (the terms are divided by powers of the probability: over the whole area, multiplied by its powers)
        for j in range(order):  # small-loop(the terms)
            t[at + order - 1 + j] = (pieces[k].terms[j] * scale).w
            scale = scale * area
        at += 2 * order - 1
    t[T_HEAD + n] = real(1.0).w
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
        raise Error("ValueError: " + f.where + ": the domain holds no part of the density")
    var pieces = List[Piece]()
    for k in range(len(reach.edges) - 1):  # small-loop(the first cut)
        pieces.append(Piece(reach.edges[k], reach.edges[k + 1]))
    # the nodes: s^2 (3 - 2 s) of equal parts, close to Chebyshev's (1 - cos pi s) / 2 and exact in float64 arithmetic
    var shares = List[Real]()
    for k in range(order + 1):  # small-loop(the nodes)
        var s = whole(k) / whole(order)
        shares.append(s * s * (real(3.0) - (s + s)))
    var area = real(0.0)
    var worst = real(0.0)
    for _ in range(_ROUNDS):  # driver-loop: over the rounds of cutting
        var which = _open(pieces)
        if len(which) == 0:
            break
        var x = List[Real]()      # order + 1 nodes a piece
        var points = List[Real]()
        for w in range(len(which)):  # driver-loop: over the open pieces
            ref p = pieces[which[w]]
            for k in range(order + 1):  # small-loop(the nodes)
                x.append(p.high if k == order else p.low + (p.high - p.low) * shares[k])
                if k > 0:
                    _rule_points(points, x[len(x) - 2], x[len(x) - 1])
        var v = f.values(ASK_PDF, points)
        var u = List[Real]()      # the probability from the piece's lower end to each node
        area = real(0.0)
        for w in range(len(which)):  # driver-loop: over the open pieces
            var held = real(0.0)
            for k in range(order + 1):  # small-loop(the nodes)
                var node = w * (order + 1) + k
                if k > 0:
                    held = held + _rule_sum(v, (w * order + k - 1) * RULE_POINTS, x[node - 1], x[node])
                u.append(held)
            if not held.finite():
                raise Error("ValueError: " + f.where + ": the density is not finite between " + String(x[w * (order + 1)].value())
                            + " and " + String(x[w * (order + 1) + order].value()) + ": give the place as an end of the domain")
            pieces[which[w]].mass = held
        for k in range(len(pieces)):  # driver-loop: over a table's pieces
            area = area + pieces[k].mass
        var allowed = resolution * area
        # each open piece's polynomial, and the points that judge it
        var split = List[Bool](length=len(pieces), fill=False)
        var judged = List[Int]()
        var guess = List[Real]()
        points = List[Real]()
        for w in range(len(which)):  # driver-loop: over the open pieces
            var first = w * (order + 1)
            var mass = u[first + order]
            if mass <= allowed * real(0.015625):  # (nothing that u_resolution sees)
                pieces[which[w]].straight(mass, order)
                continue
            var rises = True
            var c = List[Real]()
            for k in range(order + 1):  # small-loop(the nodes)
                c.append(x[first + k] - x[first])
                rises = rises and (k == 0 or u[first + k] > u[first + k - 1])
            if rises:
                for level in range(1, order + 1):  # small-loop(the divided differences)
                    for k in range(order, level - 1, -1):  # small-loop(as above)
                        c[k] = (c[k] - c[k - 1]) / (u[first + k] - u[first + k - level])
                ref p = pieces[which[w]]
                p.nodes = List[Real]()
                p.terms = List[Real]()
                for k in range(1, order + 1):  # small-loop(the terms)
                    p.terms.append(c[k])
                    if k < order:
                        p.nodes.append(u[first + k])
                for k in range(1, order + 1):  # small-loop(the places judged)
                    var y = p.at((u[first + k - 1] + u[first + k]) * real(0.5))
                    guess.append(y)
                    rises = rises and y >= x[first + k - 1] and y <= x[first + k]
                if rises:
                    for k in range(order):  # small-loop(as above)
                        _rule_points(points, x[first + k], guess[len(guess) - order + k])
                    judged.append(w)
                else:
                    guess.resize(len(guess) - order, real(0.0))
            if not rises:
                split[which[w]] = True
        v = f.values(ASK_PDF, points)
        for j in range(len(judged)):  # driver-loop: over the judged pieces
            var first = judged[j] * (order + 1)
            var off = real(0.0)
            for k in range(order):  # small-loop(the places judged)
                var y = guess[j * order + k]
                var reached = u[first + k] + _rule_sum(v, (j * order + k) * RULE_POINTS, x[first + k], y)
                var gap = (reached - (u[first + k] + u[first + k + 1]) * real(0.5)).size()
                off = gap if gap > off else off
            if off <= allowed * real(0.5):
                pieces[which[judged[j]]].made = True
                worst = off if off > worst else worst
            else:
                split[which[judged[j]]] = True
        pieces = _cut(pieces^, split, f.where)
    if len(_open(pieces)) != 0:
        raise Error("ValueError: " + f.where + ": u_resolution is not reached: the density has a pole or a jump inside its domain")
    area = real(0.0)
    for k in range(len(pieces)):  # driver-loop: over a table's pieces
        area = area + pieces[k].mass
    return table_of(pieces, order, low, high, area, worst / area)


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


def _hermite(mut p: Piece, e: _Ends, k: Int, order: Int) -> Bool:
    """Piece k's polynomial from its two ends; False where it may turn back."""
    var d = e.u[k + 1] - e.u[k]
    var secant = (p.high - p.low) / d
    p.mass = d
    p.nodes = List[Real](length=order - 1, fill=real(0.0))
    p.terms = List[Real](length=order, fill=real(0.0))
    if order == 1:
        p.terms[0] = secant
        return True
    if not (e.f[k] > real(0.0) and e.f[k + 1] > real(0.0) and e.f[k].finite() and e.f[k + 1].finite()):
        return False
    var a = real(1.0) / e.f[k]
    var b = real(1.0) / e.f[k + 1]
    # the divided differences over the lower end (twice or three times), then the upper one
    var t001 = (secant - a) / d
    var t011 = (b - secant) / d
    p.terms[0] = a
    if order == 3:
        p.terms[1] = t001
        p.terms[2] = (t011 - t001) / d
        p.nodes[1] = d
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
    p.terms[1] = bend
    p.terms[2] = t0001
    p.terms[3] = t00011
    p.terms[4] = (t00111 - t00011) / d
    p.nodes[2] = d
    p.nodes[3] = d
    var before = p.low
    for j in range(1, 9):  # small-loop(eight places: it rises)
        var y = p.high if j == 8 else p.at(d * real(Float64(j) * 0.125))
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
        raise Error("ValueError: " + f.where + ": cdf does not rise over the domain")
    var center = f.middle() if f.is_law() else real(0.0)
    var edges = reach_of_cdf(f, center, low, high, resolution * real(0.03125), points)
    if len(edges) < 2:
        raise Error("ValueError: " + f.where + ": the domain holds no part of the distribution")
    var pieces = List[Piece]()
    for k in range(len(edges) - 1):  # small-loop(the first cut)
        pieces.append(Piece(edges[k], edges[k + 1]))
    var ends = _ends_of(f, edges^, order, low, high, bottom, held)
    var worst = real(0.0)
    for _ in range(_ROUNDS):  # driver-loop: over the rounds of cutting
        var which = _open(pieces)
        if len(which) == 0:
            break
        var split = List[Bool](length=len(pieces), fill=False)
        var judged = List[Int]()
        var guess = List[Real]()
        for w in range(len(which)):  # driver-loop: over the open pieces
            var k = which[w]
            var mass = ends.u[k + 1] - ends.u[k]
            if mass < real(0.0) or not mass.finite():
                raise Error("ValueError: " + f.where + ": cdf falls between " + String(ends.x[k].value()) + " and "
                            + String(ends.x[k + 1].value()))
            if mass <= resolution * real(0.03125):
                pieces[k].straight(mass, order)
            elif _hermite(pieces[k], ends, k, order):
                judged.append(k)
                guess.append(pieces[k].at(mass * real(0.5)))
            else:
                split[k] = True
        var v = f.values(ASK_CDF, guess)
        for j in range(len(judged)):  # driver-loop: over the judged pieces
            var k = judged[j]
            var off = ((v[j] - bottom) / held - (ends.u[k] + ends.u[k + 1]) * real(0.5)).size()
            if off <= resolution:
                pieces[k].made = True
                worst = off if off > worst else worst
            else:
                split[k] = True
        # the ends of the next round's pieces: a middle beside each lower end that is cut
        var fresh = List[Real]()
        for k in range(len(pieces)):  # driver-loop: over a table's pieces
            if split[k]:
                fresh.append(pieces[k].low + (pieces[k].high - pieces[k].low) * real(0.5))
        pieces = _cut(pieces^, split, f.where)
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
    if len(_open(pieces)) != 0:
        raise Error("ValueError: " + f.where + ": u_resolution is not reached: cdf jumps inside its domain")
    var area = real(0.0)
    for k in range(len(pieces)):  # driver-loop: over a table's pieces
        area = area + pieces[k].mass
    return table_of(pieces, order, low, high, area, worst)
