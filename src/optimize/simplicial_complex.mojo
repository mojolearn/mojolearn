# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""shgo's simplicial complex as scipy grows it (lane w795; scipy/optimize/_shgo_lib/_complex.py `Complex`: cyclic_product,
refine_local_space, split_edge, vpool), a vertex at a time, for the calls whose complex is not one of the whole ones that
optimize/simplicial_body.mojo states in closed form: rounds of n more vertices end inside a refinement, and from three
variables on scipy's refined cells do not have the edges of Freudenthal's triangulation.

THE GROWTH. scipy's methods are generators that a round advances until the complex has n vertices more, looking after
every `yield`. Here one pass runs through all rounds: `_pause` stands at each yield, and closes the round (`rounds`: how
many vertices there are, and every vertex's neighbours) where the count has come. The branches scipy has for symmetric
variables are not here: no call has them.

ONE ORDER IS OURS: the corners of a cell are taken in the order in which they were joined to its centre, where scipy goes
through a Python set, whose order is that of the hashes of the coordinates. It decides which part of a cell a round that
ends inside it has, and nothing of a whole refinement.

PLACES are whole numbers of 1 / 2^bits of a side, `bits` + 1 bits a variable in one Int, so equal places are equal
numbers, whatever the bounds; the middle of two vertices is exact.

Host only, once per call, sequential by definition (each vertex is made from the ones before); no state."""
from std.collections import Dict

comptime COMPLEX_MOST_LINKS = 16777216  # the neighbours of a round are float32 words of a launch: exact up to here
comptime COMPLEX_MOST = 14              # the variables: the first triangulation alone has 2 (3^n - 2^n) of them


struct ComplexRound(Copyable, Movable):
    """The complex at the end of a round: vertex t's neighbours are links[first[t] .. first[t + 1])."""

    var points: Int
    var first: List[Int]
    var links: List[Int32]

    def __init__(out self):
        self.points = 0
        self.first = List[Int]()
        self.links = List[Int32]()


struct SimplicialComplex(Movable):
    var n: Int
    var bits: Int
    var more: Int          # the vertices a round adds; 0: a round refines every cell there is
    var wanted: Int        # the rounds
    var most: Int          # the vertices there is room for
    var goal: Int
    var over: Bool         # every round is closed, or `full`
    var full: Bool         # the next round has no room
    var places: List[Int]
    var near: List[List[Int32]]
    var found: Dict[Int, Int]     # a place's vertex
    var halved: Dict[Int, Int]    # the middle of a pair already split (scipy's cache: a pair is split once)
    var cells: List[Int]   # the cells to refine, two opposite corners each, first in first out
    var next_cell: Int
    var rounds: List[ComplexRound]

    def __init__(out self, n: Int, more: Int, wanted: Int, most: Int) raises:
        """`wanted` rounds, or fewer where a round would pass `most` vertices (`full`)."""
        self.n = n
        self.bits = min(62 // n - 1, 30)
        self.more = more
        self.wanted = wanted
        self.most = most
        self.goal = more
        self.over = False
        self.full = False
        self.places = List[Int]()
        self.near = List[List[Int32]]()
        self.found = Dict[Int, Int]()
        self.halved = Dict[Int, Int]()
        self.cells = List[Int]()
        self.next_cell = 0
        self.rounds = List[ComplexRound]()
        self._begin()
        if more == 0 and not self.over:
            self._close()
        while not self.over:  # driver-loop: over the refinements
            var last = len(self.cells) // 2 if more == 0 else self.next_cell + 1
            while self.next_cell < last and not self.over:  # driver-loop: over the cells of one
                var k = self.next_cell
                self.next_cell += 1
                self._refine(self.cells[2 * k], self.cells[2 * k + 1])
            if more == 0 and not self.over:
                self._close()

    # ---------------------------------------------------------------- the rounds

    def _close(mut self):
        """A round ends here."""
        var r = ComplexRound()
        r.points = len(self.places)
        r.first.append(0)
        for t in range(r.points):  # driver-loop: over the vertices
            for k in range(len(self.near[t])):  # small-loop(over one vertex's neighbours)
                r.links.append(self.near[t][k])
            r.first.append(len(r.links))
        if len(r.links) > COMPLEX_MOST_LINKS:
            self.full = True
            self.over = True
            return
        self.rounds.append(r^)
        self.over = len(self.rounds) == self.wanted
        self.goal = len(self.places) + self.more

    def _pause(mut self) -> Bool:
        """scipy's yield: the round is closed where it has its vertices. Whether the growth is over."""
        if len(self.places) > self.most:
            self.full = True
            self.over = True
        elif self.more > 0 and not self.over and len(self.places) >= self.goal:
            self._close()
        return self.over

    # ---------------------------------------------------------------- vertices and edges

    @always_inline
    def digit(self, t: Int, j: Int) -> Int:
        """Vertex t's place in variable j, in 1 / 2^bits of the side."""
        return self._digit(self.places[t], j)

    @always_inline
    def _digit(self, place: Int, j: Int) -> Int:
        return (place >> (j * (self.bits + 1))) & ((1 << (self.bits + 1)) - 1)

    def _vertex(mut self, place: Int) -> Int:
        """The vertex at a place, made where there is none."""
        var t = self.found.get(place, -1)
        if t < 0:
            t = len(self.places)
            self.found[place] = t
            self.places.append(place)
            self.near.append(List[Int32]())
        return t

    def joined(self, u: Int, v: Int) -> Bool:
        """Whether u and v share an edge (the shorter of the two lists is read)."""
        var by_u = len(self.near[u]) <= len(self.near[v])
        var at = u if by_u else v
        var other = Int32(v if by_u else u)
        for k in range(len(self.near[at])):  # small-loop(over one vertex's neighbours)
            if self.near[at][k] == other:
                return True
        return False

    def _join(mut self, u: Int, v: Int):
        if u != v and not self.joined(u, v):
            self.near[u].append(Int32(v))
            self.near[v].append(Int32(u))

    def _drop(mut self, u: Int, v: Int):
        """v leaves u's neighbours, the others in their order."""
        for k in range(len(self.near[u])):  # small-loop(over one vertex's neighbours)
            if self.near[u][k] == Int32(v):
                _ = self.near[u].pop(k)
                return

    def _split(mut self, u: Int, v: Int) -> Int:
        """The middle of u and v, joined to both; their own edge goes. A pair is split once."""
        var pair = (u << 31) | v
        var m = self.halved.get(pair, -1)
        if m >= 0:
            return m
        if u != v and self.joined(u, v):
            self._drop(u, v)
            self._drop(v, u)
        var from_ = self.places[u]
        # every variable's difference is even (the pair's cell is at least two units wide), so the whole number's half
        # is the half of each
        m = self._vertex(from_ + (self.places[v] - from_) // 2)
        self._join(m, u)
        self._join(m, v)
        self.halved[pair] = m
        return m

    # ---------------------------------------------------------------- scipy's cyclic_product: the first triangulation

    def _begin(mut self):
        var n = self.n
        var side = 1 << self.bits
        var whole = 0
        for j in range(n):  # small-loop(over the variables)
            whole += side << (j * (self.bits + 1))
        var lo = self._vertex(0)
        if self._pause():
            return
        var hi = self._vertex(whole)
        self._join(hi, lo)
        if self._pause():
            return
        var second = self._vertex(side)
        self._join(lo, second)
        if self._pause():
            return
        # the pairs one step apart along each variable so far, lower and upper ends, and the pairs apart in several
        var lower = List[List[Int]]()
        var upper = List[List[Int]]()
        lower.append(List[Int](length=1, fill=lo))
        upper.append(List[Int](length=1, fill=second))
        var cross = List[Int]()
        for d in range(1, n):  # driver-loop: over the variables
            var up = side << (d * (self.bits + 1))
            var old_lower = lower.copy()
            var old_upper = upper.copy()
            lower.append(List[Int]())
            upper.append(List[Int]())
            for j in range(d):  # driver-loop: over the variables before it
                for k in range(len(old_lower[j])):  # driver-loop: over the pairs along one
                    var vl = old_lower[j][k]
                    var vu = old_upper[j][k]
                    var al = self._vertex(self.places[vl] + up)
                    self._join(vl, al)
                    if self._pause():
                        return
                    var au = self._vertex(self.places[vu] + up)
                    self._join(vu, au)
                    self._join(al, au)
                    self._join(vl, au)
                    cross.append(vl)
                    cross.append(au)
                    lower[d].append(vl)
                    lower[d].append(vu)
                    upper[d].append(al)
                    upper[d].append(au)
                    lower[j].append(al)
                    upper[j].append(au)
                    if self._pause():
                        return
            for k in range(len(cross) // 2):  # driver-loop: over the pairs apart in several variables
                var v = cross[2 * k]
                var w = cross[2 * k + 1]
                var av = self._raised(v, d, up)
                var aw = self._raised(w, d, up)
                self._join(v, aw)
                self._join(av, aw)
                cross.append(v)
                cross.append(aw)
                cross.append(av)
                cross.append(aw)
        # the long diagonal gives way to the centre
        self._drop(lo, hi)
        self._drop(hi, lo)
        var centre = self._split(lo, hi)
        var around = self.near[lo].copy()
        for k in range(len(around)):  # small-loop(over the corner's neighbours: all others)
            self._join(Int(around[k]), centre)
        self.cells.append(lo)
        self.cells.append(hi)
        _ = self._pause()

    @always_inline
    def _raised(mut self, v: Int, d: Int, up: Int) -> Int:
        """v on the upper side of variable d (v itself where it is there)."""
        var place = self.places[v]
        return self._vertex(place + up - (self._digit(place, d) << (d * (self.bits + 1))))

    # ---------------------------------------------------------------- scipy's refine_local_space

    def _refine(mut self, corner: Int, across: Int):
        """The cell between two opposite vertices is cut into 2^n, each with its own centre. Names as scipy's: c_ is a
        middle, a_ and b_ the upper side of the variable at hand, d_ the middle between the two sides."""
        var n = self.n
        var width = self.bits + 1
        var low = 0
        var high = 0
        for j in range(n):  # small-loop(over the variables)
            var u = self.digit(corner, j)
            var v = self.digit(across, j)
            low += min(u, v) << (j * width)
            high += max(u, v) << (j * width)
        var vo = self._vertex(low)
        var vs = self._vertex(high)
        var vco = self._split(vo, vs)
        var corners = self.near[vco].copy()
        var a0 = self._vertex(low + self._digit(high - low, 0))
        var cv = self._split(vo, a0)
        self._join(cv, vco)
        if self._pause():
            return
        var co = List[List[Int]]()
        var cc = List[List[Int]]()
        var cu = List[List[Int]]()
        co.append(List[Int](length=1, fill=vo))
        cc.append(List[Int](length=1, fill=cv))
        cu.append(List[Int](length=1, fill=a0))
        var cross = List[Int]()  # five vertices each: a middle, then two pairs around it
        for d in range(1, n):  # driver-loop: over the variables
            var up = self._digit(high - low, d) << (d * width)
            var o_co = co.copy()
            var o_cc = cc.copy()
            var o_cu = cu.copy()
            co.append(List[Int]())
            cc.append(List[Int]())
            cu.append(List[Int]())
            for k in range(len(cross) // 5):  # driver-loop: over the middles so far
                var v = List[Int](capacity=5)
                for e in range(5):  # small-loop(the five)
                    v.append(cross[5 * k + e])
                if self._lift(v, up, vco, cross):
                    return
            for j in range(d):  # driver-loop: over the variables before it
                for k in range(len(o_co[j])):  # driver-loop: over the edges along one
                    var vl = o_co[j][k]
                    var vc = o_cc[j][k]
                    var vu = o_cu[j][k]
                    var al = self._vertex(self.places[vl] + up)
                    var au = self._vertex(self.places[vu] + up)
                    var c_vc = self._split(vl, au)
                    _ = self._split(vl, vu)
                    self._join(c_vc, vco)
                    self._join(c_vc, vc)
                    self._join(c_vc, vl)
                    self._join(c_vc, vu)
                    self._join(c_vc, al)
                    self._join(c_vc, au)
                    if self._pause():
                        return
                    var c_vl = self._split(vl, al)
                    self._join(c_vl, vco)
                    self._join(c_vc, c_vl)
                    if self._pause():
                        return
                    var c_vu = self._split(vu, au)
                    self._join(c_vu, vco)
                    self._join(c_vc, c_vu)
                    if self._pause():
                        return
                    var a_vc = self._split(al, au)
                    self._join(a_vc, vco)
                    self._join(a_vc, c_vc)
                    cross.append(c_vc)
                    cross.append(vl)
                    cross.append(vu)
                    cross.append(al)
                    cross.append(au)
                    co[d].append(vl)
                    co[d].append(vc)
                    co[d].append(vu)
                    cc[d].append(c_vl)
                    cc[d].append(c_vc)
                    cc[d].append(c_vu)
                    cu[d].append(al)
                    cu[d].append(a_vc)
                    cu[d].append(au)
                    co[j].append(c_vl)
                    co[j].append(al)
                    cc[j].append(c_vc)
                    cc[j].append(a_vc)
                    cu[j].append(c_vu)
                    cu[j].append(au)
                    if self._pause():
                        return
        for k in range(len(corners)):  # small-loop(over the cell's corners)
            self.cells.append(vco)
            self.cells.append(Int(corners[k]))
        # each part's centre takes the place of its diagonal, and is joined to what the two ends have inside the part
        var pools = List[List[Int32]]()
        for k in range(len(corners)):  # driver-loop: over the cell's parts
            pools.append(self._inside(vco, Int(corners[k])))
        for k in range(len(corners)):  # driver-loop: over the cell's parts
            var centre = self._split(vco, Int(corners[k]))
            for e in range(len(pools[k])):  # small-loop(over one part's vertices)
                self._join(centre, Int(pools[k][e]))
            if self._pause():
                return

    def _lift(mut self, v: List[Int], up: Int, vco: Int, mut cross: List[Int]) -> Bool:
        """A middle v[0] and the four vertices around it, with their copies on the upper side of a variable (`up`), as
        scipy joins them. Whether the growth is over."""
        var bc = self._vertex(self.places[v[0]] + up)
        self._join(bc, vco)
        if self._pause():
            return True
        var dc = self._split(v[0], bc)
        self._join(dc, bc)
        for e in range(1, 5):  # small-loop(the four)
            self._join(dc, v[e])
        if self._pause():
            return True
        var b = List[Int](capacity=4)
        for e in range(1, 5):  # small-loop(the four)
            b.append(self._vertex(self.places[v[e]] + up))
            self._join(bc, b[e - 1])
            self._join(dc, b[e - 1])
            if e == 3:
                _ = self._split(b[1], b[2])
            elif e == 4:
                _ = self._split(v[1], b[3])
                _ = self._split(b[0], b[3])
            if self._pause():
                return True
        self._join(dc, vco)
        if self._pause():
            return True
        var m = List[Int](capacity=4)
        for e in range(1, 5):  # small-loop(the four)
            m.append(self._split(v[e], b[e - 1]))
            self._join(dc, m[e - 1])
            if self._pause():
                return True
        for e in range(8):  # small-loop(every pair of the eight, once)
            var s = v[e + 1] if e < 4 else b[e - 4]
            for g in range(e + 1, 8):  # small-loop(the later ones)
                _ = self._split(s, v[g + 1] if g < 4 else b[g - 4])
        var groups: List[Int] = [bc, b[0], b[1], b[2], b[3], dc, m[0], m[1], m[2], m[3], dc, v[1], b[0], v[4], b[3],
                                 dc, v[2], b[1], v[3], b[2]]
        cross.extend(groups^)
        return False

    def _inside(self, u: Int, v: Int) -> List[Int32]:
        """The neighbours of u and of v that lie in the box between them, each once."""
        var l = List[Int32]()
        for which in range(2):  # small-loop(the two ends)
            var at = u if which == 0 else v
            for k in range(len(self.near[at])):  # small-loop(over one vertex's neighbours)
                var w = Int(self.near[at][k])
                var there = True
                for j in range(self.n):  # small-loop(over the variables)
                    var x = self.digit(w, j)
                    var p = self.digit(u, j)
                    var q = self.digit(v, j)
                    there = there and x >= min(p, q) and x <= max(p, q)
                if there and (which == 0 or not self.joined(w, u)):
                    l.append(Int32(w))
        return l^
