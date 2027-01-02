# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE AXIS OF THE GRID: its nodes, the ghost nodes beyond its ends, what the boundary conditions make of their values, and the weights of its
derivatives. Host code, once a call, over the axis' own nodes; float64 words in one fixed order (core/d64_words.mojo), so the numbers are the
same on every machine. No state. The mathematics is docs/families/mol.md's.

THE GHOSTS. A stencil of every node is the same one, and the ends are met by `half` more values beyond each:
  periodic    the values of the other end
  otherwise   p(z), p the polynomial of degree m through the m nodes nearest to the end that satisfies the condition alpha u + beta du/dn = g at the
              boundary a (n outward). With l_q the basis polynomials of those nodes and w(z) the product of z - x_q,
                  p(z) = sum_q l_q(z) u_q + c w(z),   c = (g - sum_q (alpha l_q(a) + beta s l_q'(a)) u_q) / (alpha w(a) + beta s w'(a)),
              s = -1 at the low end and 1 at the high one: a row of numbers times the m nodes, and one times g
  open        the polynomial through the m + 1 nearest nodes, no condition
WHERE THEY STAND. Mirrored at the boundary; a boundary more than three quarters of a spacing beyond the last node (an axis of inner nodes) is
itself the first ghost, so that equal spacing goes on. A node on the boundary is not mirrored."""
from core.d64_words import D64, D64_ONE, D64_ZERO, dabs, dadd, ddiv, deq, dfrom_int, dgt, dlt, dmul, dneg, dsub, dv, dw
from core.host_column import host_items
from mol.words import END_DIRICHLET, END_NEUMANN, END_OPEN, END_PERIODIC, END_ROBIN
from sindy.fornberg import fornberg_weights


struct MolEnd(ImplicitlyCopyable, Movable):
    """What holds at one end of an axis (END_*), where, and a Robin condition's coefficient."""

    var kind: Int
    var at: D64
    var coefficient: D64

    def __init__(out self, kind: Int, at: D64, coefficient: D64):
        self.kind = kind
        self.at = at
        self.coefficient = coefficient


struct MolClosure(Copyable, Movable):
    """The ghosts of one end in ascending order: ghost j is sum_q c[j nodes + q] u[first + q], and g[j] times the boundary's value."""

    var first: Int
    var nodes: Int
    var c: List[D64]
    var g: List[D64]

    def __init__(out self):
        self.first = 0
        self.nodes = 0
        self.c = List[D64]()
        self.g = List[D64]()

    def reads(self) -> Bool:
        """Whether a ghost depends on a node."""
        for k in range(len(self.c)):  # small-loop(an end's few numbers)
            if not deq(self.c[k], D64_ZERO):
                return True
        return False

    def named(self, j: Int, mut found: List[Int]):
        """The nodes ghost j is made of, ascending, behind those found."""
        for q in range(self.nodes):  # small-loop(an end's nodes)
            if not deq(self.c[j * self.nodes + q], D64_ZERO):
                found.append(self.first + q)

    def asks(self) -> Bool:
        """Whether a ghost depends on the boundary's value."""
        for k in range(len(self.g)):  # small-loop(an end's ghosts)
            if not deq(self.g[k], D64_ZERO):
                return True
        return False


struct MolAxis(Copyable, Movable):
    """An axis with its ghosts."""

    var n: Int
    var half: Int               # the ghosts beyond each end
    var x: List[D64]
    var e: List[D64]            # the places of the ghosts and the nodes, n + 2 half of them
    var uniform: Bool           # all of them one step apart
    var step: D64
    var periodic: Bool
    var low: MolClosure
    var high: MolClosure

    def __init__(out self, x: List[D64], low: MolEnd, high: MolEnd, half: Int, nodes: Int, where: String, name: String, single: Bool = False,
                 wide: Bool = False) raises:
        """`half` ghosts at each end, by the polynomials of `nodes` nodes. `single`: the nodes are float32 numbers. `wide`: the program is for
        float64."""
        self.n = len(x)
        self.half = half
        self.x = x.copy()
        self.periodic = low.kind == END_PERIODIC
        self.low = MolClosure()
        self.high = MolClosure()
        self.e = List[D64](capacity=len(x) + 2 * half)
        self.uniform = True
        self.step = D64_ONE
        var n = self.n
        var least = max(2 * half + 1, 2) if self.periodic else max(max(half + 1, nodes + 1), 2)
        if n < least:
            raise Error("ValueError: " + where + ": the terms and their accuracy need at least " + String(least) + " nodes along " + name + ", got "
                        + String(n))
        var around = dsub(high.at, low.at)
        var before = List[D64]()  # outward from the low end
        var behind = List[D64]()
        if self.periodic:
            if not dgt(dsub(dadd(x[0], around), x[n - 1]), D64_ZERO):
                raise Error("ValueError: " + where + ": " + name + " is periodic: its nodes are those of one period, the last one short of the first "
                            + "one's image at " + String(dv(dadd(x[0], around))))
            for j in range(half):  # small-loop(the ghosts)
                before.append(dsub(x[n - 1 - j], around))
                behind.append(dadd(x[j], around))
        else:
            var near = List[D64]()  # the nodes, nearest to the end first
            var far = List[D64]()
            for j in range(least):  # small-loop(the nodes an end reads)
                near.append(x[j])
                far.append(x[n - 1 - j])
            before = _ghosts(near, low, half)
            behind = _ghosts(far, high, half)
            self.low = _closed(near, low, True, before, nodes, n, where, name)
            self.high = _closed(far, high, False, behind, nodes, n, where, name)
        for j in range(half):  # small-loop(the ghosts)
            self.e.append(before[half - 1 - j])
        self.e.extend(x.copy())
        self.e.extend(behind^)
        self._spaced(single, wide)

    def _spaced(mut self, single: Bool, wide: Bool):
        """Whether the places are one step apart, to the rounding of float32 numbers, and the step. That rounding is at most a thousandth of a step,
        which is then how far from its node a value is read; of nodes that are float32 numbers, whose steps may be as small as it, a
        quarter. `wide`: float64 nodes are held to the rounding of float64 ones, sixteen spacings."""
        var count = len(self.e)
        var step = ddiv(dsub(self.e[count - 1], self.e[0]), dfrom_int(count - 1))
        var most = dabs(self.e[0]) if dgt(dabs(self.e[0]), dabs(self.e[count - 1])) else dabs(self.e[count - 1])
        var slack = dmul(dw(3.6e-15 if wide and not single else 5.0e-7), most)
        var share = dmul(dw(0.25 if single else 1.0e-3), step)
        if dgt(slack, share):
            slack = share
        for k in range(count):  # admission: the axis' nodes
            if dgt(dabs(dsub(self.e[k], dadd(self.e[0], dmul(step, dfrom_int(k))))), slack):
                self.uniform = False
                return
        self.step = step

    def centred(self, derivative: Int, half: Int) raises -> List[D64]:
        """The weights of the 2 half + 1 places around a node in the derivative of that order: one set where the axis is uniform, else one a node,
        by node and then by place."""
        var size = 2 * half + 1
        if self.uniform:
            var places = List[D64](capacity=size)
            for k in range(size):  # small-loop(the stencil)
                places.append(dfrom_int(k - half))
            var table = _table(places, derivative)
            var scale = D64_ONE
            for _ in range(derivative):  # small-loop(the derivative's order)
                scale = dmul(scale, self.step)
            var weights = List[D64](capacity=size)
            for k in range(size):  # small-loop(as above)
                weights.append(ddiv(table[k * (derivative + 1) + derivative], scale))
            return weights^
        var weights = List[D64](length=self.n * size, fill=D64_ZERO)
        var into = weights.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin]()
        var first = self.half - half
        var e = self.e.copy()

        def node(i: Int) {imm e, imm into, imm size, imm first, imm half, imm derivative}:
            var places = List[D64](capacity=size)
            for k in range(size):  # small-loop(the stencil)
                places.append(dsub(e[first + i + k], e[first + i + half]))
            var table = _table(places, derivative)
            for k in range(size):  # small-loop(as above)
                into[unsafe_offset=i * size + k] = table[k * (derivative + 1) + derivative]

        host_items(node, self.n, self.n * size * size * (derivative + 1) * 8)
        _ = len(weights)  # written through its pointer above
        return weights^

    def spacings(self) -> List[D64]:
        """1 over the distance of each two places that follow one another."""
        var made = List[D64](capacity=len(self.e) - 1)
        for k in range(len(self.e) - 1):  # admission: the axis' nodes
            made.append(ddiv(D64_ONE, dsub(self.e[k + 1], self.e[k])))
        return made^

    def sources(self, place: Int) -> List[Int]:
        """The nodes that the value at place `place` of `e` is made of, ascending."""
        var found = List[Int]()
        var i = place - self.half
        if i >= 0 and i < self.n:
            found.append(i)
        elif self.periodic:
            found.append(i + self.n if i < 0 else i - self.n)
        else:
            if i < 0:
                self.low.named(place, found)
            else:
                self.high.named(i - self.n, found)
        return found^


def mol_half(derivative: Int, order: Int) -> Int:
    """The places each side of a node in the centred stencil of a derivative to an even order."""
    return (derivative + 1) // 2 + order // 2 - 1


def mol_nodes(derivative: Int, order: Int) -> Int:
    """The nodes of an end's polynomial: its error over the derivative's power of the spacing is one order below the stencil's, which is what an
    end may lose without the solution's losing any (docs/families/mol.md)."""
    return max(order + derivative - 2, 1)


def _table(places: List[D64], derivative: Int) -> List[D64]:
    """The weights of the values at `places` in the derivatives of order 0 .. derivative at 0, a row a place."""
    var x = places.copy()
    var c = List[D64](length=len(x) * (derivative + 1), fill=D64_ZERO)
    fornberg_weights(x.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), c.unsafe_ptr().unsafe_origin_cast[MutAnyOrigin](), len(x), derivative)
    _ = len(x)  # read through its pointer above
    return c^


def _ghosts(near: List[D64], end: MolEnd, count: Int) -> List[D64]:
    """The ghosts' places, outward (module note WHERE THEY STAND)."""
    var made = List[D64](capacity=count)
    if count == 0:
        return made^
    var about = near[0] if end.kind == END_OPEN else end.at
    var twice = dadd(about, about)
    var gap = dabs(dsub(near[0], about))
    var j = 0
    if deq(gap, D64_ZERO):
        j = 1
    elif dgt(gap, dmul(dw(0.75), dabs(dsub(near[1], near[0])))):
        made.append(about)
    while len(made) < count:  # small-loop(the ghosts)
        made.append(dsub(twice, near[j]))
        j += 1
    return made^


def _product(z: D64, near: List[D64], m: Int, without: Int) -> D64:
    """The product of z - x_q over the first m nodes but one."""
    var v = D64_ONE
    for q in range(m):  # small-loop(the end's nodes)
        if q != without:
            v = dmul(v, dsub(z, near[q]))
    return v


def _closed(near: List[D64], end: MolEnd, low: Bool, ghosts: List[D64], nodes: Int, n: Int, where: String, name: String) raises -> MolClosure:
    """The closure of one end (module note THE GHOSTS)."""
    var made = MolClosure()
    var open = end.kind == END_OPEN
    var m = nodes + 1 if open else nodes
    var count = len(ghosts)
    made.nodes = m
    made.first = 0 if low else n - m
    made.c = List[D64](length=count * m, fill=D64_ZERO)
    made.g = List[D64](length=count, fill=D64_ZERO)
    var at_end = List[D64]()
    var share = D64_ONE
    if not open:
        var alpha = D64_ONE if end.kind == END_DIRICHLET else (end.coefficient if end.kind == END_ROBIN else D64_ZERO)
        var beta = D64_ZERO if end.kind == END_DIRICHLET else (dneg(D64_ONE) if low else D64_ONE)
        var places = List[D64](capacity=m)
        for q in range(m):  # small-loop(the end's nodes)
            places.append(dsub(near[q], end.at))
        var table = _table(places, 1)
        var slope = D64_ZERO
        for q in range(m):  # small-loop(as above)
            slope = dadd(slope, _product(end.at, near, m, q))
            at_end.append(dadd(dmul(alpha, table[2 * q]), dmul(beta, table[2 * q + 1])))
        share = dadd(dmul(alpha, _product(end.at, near, m, -1)), dmul(beta, slope))
        if deq(share, D64_ZERO):
            if end.kind == END_DIRICHLET:
                raise Error("ValueError: " + where + ": a node of " + name + " stands on a boundary whose value is given: it is no unknown; leave it out of "
                            + name + " and give the boundary's place in bounds")
            raise Error("ValueError: " + where + ": the boundary condition at the " + ("low" if low else "high") + " end of " + name
                        + " does not decide the value beyond it with this coefficient")
    for j in range(count):  # small-loop(the ghosts)
        var places = List[D64](capacity=m)
        for q in range(m):  # small-loop(the end's nodes)
            places.append(dsub(near[q], ghosts[j]))
        var table = _table(places, 0)
        var row = count - 1 - j if low else j  # (ascending)
        var over = D64_ZERO
        if not open:
            over = ddiv(_product(ghosts[j], near, m, -1), share)
            made.g[row] = over
        for q in range(m):  # small-loop(as above)
            var v = table[q]
            if not open:
                v = dsub(v, dmul(over, at_end[q]))
            if dlt(dabs(v), dw(1.0e-12)):  # (the rounding of a number that is 0)
                v = D64_ZERO
            made.c[row * m + (q if low else m - 1 - q)] = v
    return made^


def mol_end(word: String, where: String) raises -> Int:
    """A boundary's code by its word."""
    if word == "periodic":
        return END_PERIODIC
    if word == "dirichlet":
        return END_DIRICHLET
    if word == "neumann":
        return END_NEUMANN
    if word == "robin":
        return END_ROBIN
    if word == "open":
        return END_OPEN
    raise Error("ValueError: " + where + ": boundary names 'periodic', 'dirichlet', 'neumann', 'robin' and 'open', got '" + word + "'")
