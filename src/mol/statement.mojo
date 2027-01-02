# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""AN EQUATION AS IT IS STATED: the grid, the boundary conditions, the terms its programs read and what each needs of an axis. Host, once a
call. No state.

THE TERMS, by their names: u; x, y, z (the nodes' places); u_ and the axes it is differentiated along, u_x, u_xx, u_xy, u_xxyy (at most
MOL_MOST_DERIVATIVE along one axis); u_x- and u_x+, the first derivative from the low and from the high side; laplacian."""
from core.d64_words import D64, D64_ZERO
from mol.stencils import MolAxis, MolEnd, mol_half, mol_nodes
from mol.words import (
    END_OPEN, END_PERIODIC, MOL_MOST_DERIVATIVE, SCHEME_CENTRAL, SCHEME_UPWIND, SCHEME_UPWIND3,
)

comptime TERM_VALUE = 0
comptime TERM_PLACE = 1
comptime TERM_DERIVATIVE = 2
comptime TERM_SIDED = 3
comptime TERM_LAPLACIAN = 4


struct MolTerm(Copyable, Movable):
    """A term: TERM_*, its axis (a place, a one-sided derivative), its orders by axis, and its side, -1 or 1."""

    var kind: Int
    var axis: Int
    var orders: List[Int]
    var side: Int

    def __init__(out self, kind: Int, axis: Int, var orders: List[Int], side: Int):
        self.kind = kind
        self.axis = axis
        self.orders = orders^
        self.side = side

    def first(self) -> Int:
        """The axis a derivative is taken along first: u's own boundary conditions hold there."""
        for a in range(len(self.orders)):  # small-loop(the axes)
            if self.orders[a] > 0:
                return a
        return -1


def axis_name(a: Int) -> String:
    var names: List[String] = [String("x"), String("y"), String("z")]
    return names[a].copy()


def mol_term(word: String, axes: Int, where: String) raises -> MolTerm:
    """A term by its name."""
    var none = List[Int]()
    if word == "u":
        return MolTerm(TERM_VALUE, 0, none^, 0)
    if word == "laplacian":
        return MolTerm(TERM_LAPLACIAN, 0, none^, 0)
    for a in range(axes):  # small-loop(the axes)
        if word == axis_name(a):
            return MolTerm(TERM_PLACE, a, none^, 0)
        if word == "u_" + axis_name(a) + "-":
            return MolTerm(TERM_SIDED, a, none^, -1)
        if word == "u_" + axis_name(a) + "+":
            return MolTerm(TERM_SIDED, a, none^, 1)
    var orders = List[Int](length=axes, fill=0)
    var known = word.startswith("u_") and word.byte_length() > 2
    if known:
        var bytes = word.as_bytes()
        for k in range(2, len(bytes)):  # small-loop(a name's letters)
            var a = Int(bytes[k]) - 120  # (x, y, z: 120, 121, 122)
            if a < 0 or a >= axes:
                known = False
                break
            orders[a] += 1
            known = known and orders[a] <= MOL_MOST_DERIVATIVE
    if not known:
        raise Error("ValueError: " + where + ": '" + word + "' names no term on a grid of " + String(axes) + (" axis" if axes == 1 else " axes")
                    + ": u, " + ("x" if axes == 1 else ("x, y" if axes == 2 else "x, y, z"))
                    + ", u_ with the axes of a derivative (u_x, u_xx; at most four of one axis), u_x- and u_x+ (from one side) and laplacian")
    return MolTerm(TERM_DERIVATIVE, 0, orders^, 0)


def scheme_half(scheme: Int, order: Int) -> Int:
    """The nodes a scheme reads on the longer side of a node."""
    if scheme == SCHEME_CENTRAL:
        return order // 2
    return 1 if scheme == SCHEME_UPWIND else (2 if scheme == SCHEME_UPWIND3 else 3)


def scheme_nodes(scheme: Int, order: Int) -> Int:
    """The nodes of an end's polynomial for a scheme, one order below it (mol/stencils.mojo `mol_nodes`, of a first derivative)."""
    if scheme == SCHEME_CENTRAL:
        return mol_nodes(1, order)
    return 1 if scheme == SCHEME_UPWIND else (2 if scheme == SCHEME_UPWIND3 else 4)


struct MolStatement(Movable):
    """The equation."""

    var where: String
    var x: List[List[D64]]          # by axis, its nodes
    var single: List[Bool]          # and whether all are float32 numbers
    var low: List[MolEnd]
    var high: List[MolEnd]
    var terms: List[MolTerm]
    var flux_terms: List[MolTerm]
    var has_flux: Bool
    var order: Int
    var scheme: Int
    var speed: Float64
    var components: Int
    var wide: Bool  # the program is for float64 (mol/record.mojo WIDE)

    def __init__(out self, var where: String):
        self.where = where^
        self.x = List[List[D64]]()
        self.single = List[Bool]()
        self.low = List[MolEnd]()
        self.high = List[MolEnd]()
        self.terms = List[MolTerm]()
        self.flux_terms = List[MolTerm]()
        self.has_flux = False
        self.order = 2
        self.scheme = SCHEME_UPWIND
        self.speed = 0.0
        self.components = 1
        self.wide = False

    def axes(self) -> Int:
        return len(self.x)

    def nodes(self) -> Int:
        """The nodes of the grid."""
        var count = 1
        for a in range(len(self.x)):  # small-loop(the axes)
            count *= len(self.x[a])
        return count

    def outer(self, a: Int) -> Int:
        """The nodes of the axes before a."""
        var count = 1
        for b in range(a):  # small-loop(the axes)
            count *= len(self.x[b])
        return count

    def inner(self, a: Int) -> Int:
        """The nodes of the axes behind a."""
        var count = 1
        for b in range(a + 1, len(self.x)):  # small-loop(the axes)
            count *= len(self.x[b])
        return count

    def uses(self, a: Int, mut half: Int, mut nodes: Int, mut below: Int, mut above: Int) raises:
        """What the terms and the flux read of u along axis a under its own boundary conditions: the ghosts each side, the nodes of the ends'
        polynomials, and the farthest nodes below and above a node."""
        half = 0
        nodes = 1
        below = 0
        above = 0
        for k in range(len(self.terms)):  # small-loop(the terms)
            ref term = self.terms[k]
            var d = 0
            if term.kind == TERM_LAPLACIAN:
                d = 2
            elif term.kind == TERM_DERIVATIVE and term.first() == a:
                d = term.orders[a]
            if d > 0:
                var wide = mol_half(d, self.order)
                half = max(half, wide)
                nodes = max(nodes, mol_nodes(d, self.order))
                below = max(below, wide)
                above = max(above, wide)
            elif term.kind == TERM_SIDED and term.axis == a:
                if self.scheme == SCHEME_CENTRAL:
                    raise Error("ValueError: " + self.where + ": a derivative from one side, u_" + axis_name(a) + ("-" if term.side < 0 else "+")
                                + ", needs scheme 'upwind', 'upwind3' or 'weno5', not 'central'")
                var wide = scheme_half(self.scheme, self.order)
                half = max(half, wide)
                nodes = max(nodes, scheme_nodes(self.scheme, self.order))
                below = max(below, wide if term.side < 0 else wide - 1)
                above = max(above, wide if term.side > 0 else wide - 1)
        if self.has_flux:
            var wide = scheme_half(self.scheme, self.order)
            half = max(half, wide)
            nodes = max(nodes, scheme_nodes(self.scheme, self.order))
            below = max(below, wide)
            above = max(above, wide)

    def axis(self, a: Int, half: Int, nodes: Int) raises -> MolAxis:
        """Axis a under u's own boundary conditions."""
        return MolAxis(self.x[a], self.low[a], self.high[a], half, nodes, self.where, axis_name(a), self.single[a], self.wide)

    def open_axis(self, a: Int, derivative: Int) raises -> MolAxis:
        """Axis a for a derivative of a derivative: a period goes on, and beyond another end nothing is known of it."""
        var low = self.low[a]
        var high = self.high[a]
        if low.kind != END_PERIODIC:
            low = MolEnd(END_OPEN, low.at, D64_ZERO)
            high = MolEnd(END_OPEN, high.at, D64_ZERO)
        return MolAxis(self.x[a], low, high, mol_half(derivative, self.order), mol_nodes(derivative, self.order), self.where, axis_name(a),
                       self.single[a], self.wide)
