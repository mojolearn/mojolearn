# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEMI-DISCRETE PROGRAM u' = F(t, u, args) of an equation (mol/statement.mojo): differential operators as nodes of a saved program. Host,
once a call, over the nodes of small programs; the numbers of the grid are nobody's loop here. No state.

THE LAYOUT. u holds its components one behind another, each a grid in the order of (x, y, z), z the fastest: the matrix (components, nodes). For
an axis a of n nodes with `inner` nodes behind it, u laid as (components * outer, n * inner) and turned has the axis first: node i's numbers
are the `inner` rows from i * inner on, so a shift along a is a slice of whole rows, whose words lie together and cost nothing
(usermodel/lower.mojo). With the ghosts stacked before and behind it (mol/stencils.mojo THE GHOSTS) every stencil is a sum of scaled slices, a
few operations that one launch runs for all the nodes (usermodel/stages.mojo).

A FLUX f is taken in conservation form: the rate loses (h(i + 1/2) - h(i - 1/2)) / dx, h at every face by the scheme, so what leaves one node
enters the next. f's program runs on the nodes and the ghosts of each axis, whose values the boundary conditions give. With a wave speed c at
least the largest |f'(u)|, f is (f + c u) / 2, which moves up the axis, and (f - c u) / 2, which moves down it (Lax and Friedrichs); each is
reconstructed at the face from its own side: by the node upstream, to third order, or by the weighted essentially non-oscillatory scheme of
Jiang and Shu (J. Comput. Phys. 126, 1996, 202-228, the public mathematics). A one-sided derivative of u is the same reconstruction of u's
differences (Jiang and Peng, SIAM J. Sci. Comput. 21, 2000, 2126-2143)."""
from core.d64_words import D64, D64_ONE, D64_ZERO, ddiv, deq, dv
from mol.record import MolGiven, MolRecord, mol_pieces
from mol.statement import TERM_DERIVATIVE, TERM_PLACE, TERM_SIDED, TERM_VALUE, MolStatement, MolTerm, axis_name
from mol.stencils import MolAxis, MolClosure, mol_half
from mol.weno5_numbers import WENO5_BEND, WENO5_LEAST, WENO5_SHARE_AHEAD, WENO5_SHARE_FAR, WENO5_SHARE_MIDDLE, WENO5_SLOPE
from mol.words import SCHEME_CENTRAL, SCHEME_UPWIND, SCHEME_UPWIND3
from optimize.record_slopes import ProgramRecord, record_count
from usermodel.lower import UmRecord

#: the inputs of the program that is written
comptime _T = 0
comptime _U = 1


struct MolPrograms(Movable):
    """The caller's programs."""

    var rate: List[MolGiven]       # none or one each
    var flux: List[MolGiven]
    var ends: List[MolGiven]

    def __init__(out self):
        self.rate = List[MolGiven]()
        self.flux = List[MolGiven]()
        self.ends = List[MolGiven]()


struct _Builder(Movable):
    """The program and what of it is already written."""

    var w: MolRecord
    var s: MolStatement
    var axes: List[MolAxis]
    var extended: List[Int]        # by axis: u with its ghosts, the axis first
    var is_extended: List[Bool]
    var ends: Int                  # the boundaries' values, (sides, components)
    var ends_known: List[D64]      # or their numbers
    var ends_asked: Bool           # a program gives them

    def __init__(out self, var s: MolStatement, var ends_known: List[D64]) raises:
        self.w = MolRecord(s.wide)
        self.axes = List[MolAxis]()
        self.extended = List[Int]()
        self.is_extended = List[Bool]()
        self.ends = 0
        self.ends_known = ends_known^
        self.ends_asked = False
        for a in range(s.axes()):  # small-loop(the axes)
            var half = 0
            var nodes = 1
            var below = 0
            var above = 0
            s.uses(a, half, nodes, below, above)
            self.axes.append(s.axis(a, half, nodes))
            self.extended.append(0)
            self.is_extended.append(False)
        self.s = s^

    # ---------------------------------------------------------------- the layout

    def leading(mut self, v: Int, a: Int, planes: Int) -> Int:
        """The field v, (components, outer * planes * inner) numbers, with axis a first: (planes * inner, components * outer)."""
        var across = self.s.components * self.s.outer(a)
        var along = planes * self.s.inner(a)
        if across == 1:
            return self.w.laid(v, along, 1)
        var wide = self.w.laid(v, across, along)
        return self.w.turned(wide)

    def field(mut self, v: Int, a: Int, planes: Int) -> Int:
        """`leading` undone: (components, outer * planes * inner)."""
        var across = self.s.components * self.s.outer(a)
        var along = planes * self.s.inner(a)
        var count = self.s.outer(a) * along
        if across == 1:
            return self.w.laid(v, 1, count)
        var wide = self.w.turned(v)
        return self.w.laid(wide, self.s.components, count)

    def planes_of(mut self, e: Int, a: Int, first: Int, count: Int) -> Int:
        """Planes first .. first + count - 1 of a field whose axis a is first."""
        var inner = self.s.inner(a)
        return self.w.rows_of(e, first * inner, count * inner)

    def repeated(mut self, values: List[D64], a: Int) -> Int:
        """One number a plane of axis a, as a column with one a row."""
        var inner = self.s.inner(a)
        return self.w.spread(len(values) * inner, 1, values, inner)

    # ---------------------------------------------------------------- the ghosts

    def end_values(mut self, side: Int, a: Int, mut known: Bool) -> Int:
        """The value of boundary `side` (twice the axis, one more at its high end), a number a column of a plane, (1, components * outer) or
        (1, 1). `known` False: it is 0."""
        known = True
        var m = self.s.components
        var outer = self.s.outer(a)
        var row = 0
        if self.ends_asked:
            row = self.w.rows_of(self.ends, side, 1)
        else:
            var values = List[D64]()
            var zero = True
            for c in range(m):  # small-loop(the components)
                values.append(self.ends_known[side * m + c])
                zero = zero and deq(values[c], D64_ZERO)
            if zero:
                known = False
                return 0
            row = self.w.constant(1, m, values)
        if outer == 1 or m == 1:
            return row
        var column = self.w.laid(row, m, 1)
        var ones = self.w.filled(1, outer, 1.0)
        var every = self.w.times(column, ones)
        return self.w.laid(every, 1, m * outer)

    def ghosts(mut self, v: Int, a: Int, close: MolClosure, count: Int, side: Int) -> Int:
        """The `count` planes beyond an end of v (axis a first). `side` -1: an open end."""
        var inner = self.s.inner(a)
        var across = self.s.components * self.s.outer(a)
        var parts = List[Int]()
        if close.reads():
            var near = self.planes_of(v, a, close.first, close.nodes)
            var lines = self.w.laid(near, close.nodes, inner * across)
            var c = self.w.constant(count, close.nodes, close.c)
            var made = self.w.product(c, lines)
            parts.append(self.w.laid(made, count * inner, across))
        if side >= 0 and close.asks():
            var known = True
            var value = self.end_values(side, a, known)
            if known:
                var share = self.repeated(close.g, a)
                parts.append(self.w.times(share, value))
        if len(parts) == 0:
            return self.w.filled(count * inner, across, 0.0)
        var all = self.w.summed(parts)
        # (the boundary's part alone is one column where its value is one number)
        if len(parts) == 1 and not close.reads() and across > 1:
            var wide = self.w.filled(1, across, 1.0)
            return self.w.times(all, wide)
        return all

    def with_ghosts(mut self, v: Int, a: Int, axis: MolAxis, own: Bool) -> Int:
        """v (axis a first) between its ghosts. `own`: v is u, whose boundary conditions have values."""
        var half = axis.half
        if half == 0:
            return v
        var before: Int
        var behind: Int
        if axis.periodic:
            before = self.planes_of(v, a, axis.n - half, half)
            behind = self.planes_of(v, a, 0, half)
        else:
            before = self.ghosts(v, a, axis.low, half, 2 * a if own else -1)
            behind = self.ghosts(v, a, axis.high, half, 2 * a + 1 if own else -1)
        return self.w.stacked([before, v, behind])

    def own(mut self, a: Int) -> Int:
        """u between its ghosts along axis a, written where first asked."""
        if not self.is_extended[a]:
            var axis = self.axes[a].copy()
            var v = self.leading(_U, a, axis.n)
            var made = self.with_ghosts(v, a, axis, True)
            self.extended[a] = made
            self.is_extended[a] = True
        return self.extended[a]

    # ---------------------------------------------------------------- the operators

    def centred(mut self, e: Int, a: Int, axis: MolAxis, derivative: Int) raises -> Int:
        """The centred stencil of a derivative at every node, of e, which has ghosts. Axis a first. Pairs of places the same distance off are
        joined before they are scaled, so an odd derivative of a constant is 0 exactly."""
        var half = mol_half(derivative, self.s.order)
        var size = 2 * half + 1
        var weights = axis.centred(derivative, half)
        var parts = List[Int]()
        if axis.uniform:
            var even = derivative % 2 == 0
            for k in range(1, half + 1):  # small-loop(the stencil)
                var c = weights[half + k]
                if deq(c, D64_ZERO):
                    continue
                var up = self.planes_of(e, a, axis.half + k, axis.n)
                var down = self.planes_of(e, a, axis.half - k, axis.n)
                var pair = self.w.plus(up, down) if even else self.w.less(up, down)
                parts.append(self.w.scaled(pair, dv(c)))
            if even:
                var here = self.planes_of(e, a, axis.half, axis.n)
                parts.append(self.w.scaled(here, dv(weights[half])))
            return self.w.summed(parts)
        for k in range(size):  # small-loop(the stencil)
            var column = List[D64](capacity=axis.n)
            for i in range(axis.n):  # admission: the axis' nodes, once a call
                column.append(weights[i * size + k])
            var c = self.repeated(column, a)
            var there = self.planes_of(e, a, axis.half - half + k, axis.n)
            parts.append(self.w.times(there, c))
        return self.w.summed(parts)

    def derivative(mut self, term: MolTerm) raises -> Int:
        """A derivative, mixed or not, of u: (components, nodes). Along its first axis u's boundary conditions hold; what follows is a derivative of
        that field, whose ends are open."""
        var first = term.first()
        var axis = self.axes[first].copy()
        var e = self.own(first)
        var v = self.centred(e, first, axis, term.orders[first])
        v = self.field(v, first, axis.n)
        for b in range(first + 1, len(term.orders)):  # small-loop(the axes)
            if term.orders[b] == 0:
                continue
            var further = self.s.open_axis(b, term.orders[b])
            var lead = self.leading(v, b, further.n)
            var between = self.with_ghosts(lead, b, further, False)
            v = self.centred(between, b, further, term.orders[b])
            v = self.field(v, b, further.n)
        return v

    def sided(mut self, a: Int, side: Int) raises -> Int:
        """du/dx from the low side (-1) or the high one (1): the scheme's reconstruction of the differences of neighbours."""
        var axis = self.axes[a].copy()
        var e = self.own(a)
        var gaps = axis.n + 2 * axis.half - 1
        var up = self.planes_of(e, a, 1, gaps)
        var down = self.planes_of(e, a, 0, gaps)
        var d = self.w.less(up, down)
        if axis.uniform:
            d = self.w.scaled(d, dv(ddiv(D64_ONE, axis.step)))
        else:
            if self.s.scheme != SCHEME_UPWIND:
                raise _uneven(self.s.where, a)
            var each = self.repeated(axis.spacings(), a)
            d = self.w.times(d, each)
        # difference k of `d` is the one below place k + 1: the one below node i is i + half - 1
        var v = self.reconstructed(d, a, axis.half - 3 if side < 0 else axis.half + 2, 1 if side < 0 else -1, axis.n)
        return self.field(v, a, axis.n)

    def reconstructed(mut self, d: Int, a: Int, first: Int, stride: Int, count: Int) -> Int:
        """The scheme's value at `count` faces from the five planes around each that lie upstream to downstream: v_j the planes from
        first + j stride on, v_2 the one the face belongs to, v_3 the one beyond the face."""
        var near = self.planes_of(d, a, first + 2 * stride, count)
        if self.s.scheme == SCHEME_UPWIND:
            return near
        var back = self.planes_of(d, a, first + stride, count)
        var ahead = self.planes_of(d, a, first + 3 * stride, count)
        if self.s.scheme == SCHEME_UPWIND3:
            # (-v_1 + 5 v_2 + 2 v_3) / 6
            var p1 = self.w.scaled(near, 5.0 / 6.0)
            var p2 = self.w.scaled(ahead, 1.0 / 3.0)
            var p3 = self.w.scaled(back, -1.0 / 6.0)
            return self.w.summed([p1, p2, p3])
        var far = self.planes_of(d, a, first, count)
        var beyond = self.planes_of(d, a, first + 4 * stride, count)
        # the three parabolas' values at the face and their roughness, then the weights 1, 6 and 3 tenths over its square
        var r0 = self._parabola(far, back, near, 1.0 / 3.0, -7.0 / 6.0, 11.0 / 6.0)
        var r1 = self._parabola(back, near, ahead, -1.0 / 6.0, 5.0 / 6.0, 1.0 / 3.0)
        var r2 = self._parabola(near, ahead, beyond, 1.0 / 3.0, 5.0 / 6.0, -1.0 / 6.0)
        var b0 = self._roughness(far, back, near, 1.0, -4.0, 3.0)
        var b1 = self._roughness(back, near, ahead, 1.0, 0.0, -1.0)
        var b2 = self._roughness(near, ahead, beyond, 3.0, -4.0, 1.0)
        var w0 = self._weight(b0, WENO5_SHARE_FAR)
        var w1 = self._weight(b1, WENO5_SHARE_MIDDLE)
        var w2 = self._weight(b2, WENO5_SHARE_AHEAD)
        var all = self.w.summed([w0, w1, w2])
        var q0 = self.w.times(w0, r0)
        var q1 = self.w.times(w1, r1)
        var q2 = self.w.times(w2, r2)
        var whole = self.w.summed([q0, q1, q2])
        return self.w.over(whole, all)

    def _parabola(mut self, p: Int, q: Int, r: Int, a: Float64, b: Float64, c: Float64) -> Int:
        """a p + b q + c r."""
        var x = self.w.scaled(p, a)
        var y = self.w.scaled(q, b)
        var z = self.w.scaled(r, c)
        return self.w.summed([x, y, z])

    def _roughness(mut self, p: Int, q: Int, r: Int, a: Float64, b: Float64, c: Float64) -> Int:
        """13/12 (p - 2 q + r)^2 + 1/4 (a p + b q + c r)^2."""
        var ends = self.w.plus(p, r)
        var twice = self.w.scaled(q, 2.0)
        var curve = self.w.less(ends, twice)
        var squared = self.w.times(curve, curve)
        var first = self.w.scaled(squared, WENO5_BEND)
        var x = self.w.scaled(p, a)
        var z = self.w.scaled(r, c)
        var slope = self.w.plus(x, z)
        if b != 0.0:
            var y = self.w.scaled(q, b)
            slope = self.w.plus(slope, y)
        var steep = self.w.times(slope, slope)
        var second = self.w.scaled(steep, WENO5_SLOPE)
        return self.w.plus(first, second)

    def _weight(mut self, rough: Int, share: Float64) -> Int:
        """share / (1e-6 + rough)^2, Jiang and Shu's."""
        var least = self.w.filled(1, 1, WENO5_LEAST)
        var sum = self.w.plus(rough, least)
        var one = self.w.inverted(sum)
        var two = self.w.times(one, one)
        return self.w.scaled(two, share)

    # ---------------------------------------------------------------- the programs

    def places(mut self, b: Int, a: Int) -> Int:
        """The coordinate along axis b of every node, (1, nodes); with a >= 0 of every node and every ghost of axis a."""
        var count = 1
        var inner = 1
        for c in range(self.s.axes()):  # small-loop(the axes)
            var own = len(self.axes[c].e) if c == a else self.axes[c].n
            count *= own
            if c > b:
                inner *= own
        var x = self.axes[b].e.copy() if b == a else self.axes[b].x.copy()
        return self.w.spread(1, count, x, inner)

    def term(mut self, t: MolTerm) raises -> Int:
        """A term's numbers at the nodes, (components, nodes), or (1, nodes) for a place."""
        if t.kind == TERM_VALUE:
            return _U
        if t.kind == TERM_PLACE:
            return self.places(t.axis, -1)
        if t.kind == TERM_SIDED:
            return self.sided(t.axis, t.side)
        if t.kind == TERM_DERIVATIVE:
            return self.derivative(t)
        var parts = List[Int]()
        for a in range(self.s.axes()):  # small-loop(the axes: the laplacian's second derivatives)
            var axis = self.axes[a].copy()
            var e = self.own(a)
            var v = self.centred(e, a, axis, 2)
            parts.append(self.field(v, a, axis.n))
        return self.w.summed(parts)

    def set_inside(mut self, given: MolGiven, source: ProgramRecord, name: String, var values: List[Int]) raises -> Int:
        """A caller's program over `values`, the time first, and args' inputs: its answer."""
        var asked: List[Int] = [source.answer]
        return self.pieces_inside(given, source, name, values^, asked)[0]

    def pieces_inside(mut self, given: MolGiven, source: ProgramRecord, name: String, var values: List[Int], asked: List[Int]) raises -> List[Int]:
        """`set_inside`, for the values `asked` of the program and the nodes they are made of alone."""
        var fixed = len(values)
        var further = len(source.inputs) - fixed
        var own = len(self.w.r.inputs) - 2
        if further != 0 and further != own:
            raise Error("ValueError: " + self.s.where + ": " + name + " takes " + String(further) + " inputs of args, and another program " + String(own))
        for k in range(further):  # small-loop(args' inputs)
            if record_count(source.inputs[fixed + k]) != record_count(self.w.r.inputs[2 + k]):
                raise Error("ValueError: " + self.s.where + ": the programs take args of other counts")
            values.append(self.w.shaped(2 + k, source.inputs[fixed + k]))
        return self.w.inlined(given, source, values, asked)

    def rate(mut self, given: MolGiven) raises -> Int:
        """The caller's rate at the nodes: (components, nodes)."""
        var source = ProgramRecord(given.ints)
        var nodes = self.s.nodes()
        var m = self.s.components
        var values: List[Int] = [0]
        _inputs_checked(source, 1 + len(self.s.terms), "program", self.s.where)
        values[0] = self.w.shaped(_T, source.inputs[0])
        for k in range(len(self.s.terms)):  # small-loop(the terms)
            var t = self.s.terms[k].copy()
            var held = nodes if t.kind == TERM_PLACE else m * nodes
            if record_count(source.inputs[1 + k]) != held:
                raise Error("ValueError: " + self.s.where + ": program's input " + String(1 + k) + " holds " + String(record_count(source.inputs[1 + k]))
                            + " numbers; the term it is given holds " + String(held))
            var v = self.term(t)
            values.append(self.w.shaped(v, source.inputs[1 + k]))
        if record_count(source.answer_dims) != m * nodes:
            raise Error("ValueError: " + self.s.where + ": program answers " + String(record_count(source.answer_dims)) + " numbers; the rate of u has "
                        + String(m * nodes))
        var answer = self.set_inside(given, source, String("program"), values^)
        return self.w.laid(answer, m, nodes)

    def divergence(mut self, given: MolGiven) raises -> Int:
        """Minus the divergence of the caller's flux (module note A FLUX): (components, nodes)."""
        var source = ProgramRecord(given.ints)
        var nodes = self.s.nodes()
        var m = self.s.components
        var axes = self.s.axes()
        _inputs_checked(source, 1 + len(self.s.flux_terms), "flux", self.s.where)
        if record_count(source.answer_dims) != axes * m * nodes:
            raise Error("ValueError: " + self.s.where + ": flux answers " + String(record_count(source.answer_dims)) + " numbers; for each of the "
                        + String(axes) + " axes it has one a number of u, " + String(axes * m * nodes))
        # an answer joined of one piece a component and axis: along an axis its own are asked, and no other axis' flux is computed there
        var pieces = mol_pieces(source)
        var apart = len(pieces) == axes * m
        var total = List[Int]()
        for a in range(axes):  # small-loop(the axes)
            var axis = self.axes[a].copy()
            if not axis.uniform:
                raise _uneven(self.s.where, a)
            var planes = len(axis.e)
            var wide = nodes // axis.n * planes
            var e = self.own(a)
            var values: List[Int] = [0]
            values[0] = self.w.shaped(_T, source.inputs[0])
            for k in range(len(self.s.flux_terms)):  # small-loop(the terms)
                var t = self.s.flux_terms[k].copy()
                var v: Int
                var held = m * nodes
                if t.kind == TERM_VALUE:
                    v = self.field(e, a, planes)
                elif t.kind == TERM_PLACE:
                    v = self.places(t.axis, a)
                    held = nodes
                else:
                    raise Error("ValueError: " + self.s.where + ": flux_terms are u and the nodes' places: a flux that a derivative of u makes, as "
                                + "diffusion's, is a term of program")
                var dims = source.inputs[1 + k].copy()
                if len(dims) == 0 or record_count(dims) != held or dims[len(dims) - 1] != nodes:
                    raise Error("ValueError: " + self.s.where + ": flux's input " + String(1 + k) + " is the term at every node along its last axis, ("
                                + String(nodes) + ",) or (components, " + String(nodes) + ")")
                dims[len(dims) - 1] = wide
                values.append(self.w.shaped(v, dims))
            var mine: Int
            if apart:
                var asked = List[Int]()
                for c in range(m):  # small-loop(the components)
                    asked.append(pieces[a * m + c])
                var rows = self.pieces_inside(given, source, String("flux"), values^, asked)
                for c in range(m):  # small-loop(the components)
                    rows[c] = self.w.laid(rows[c], 1, wide)
                mine = rows[0] if m == 1 else self.w.stacked(rows^)
            else:
                var answer = self.set_inside(given, source, String("flux"), values^)
                var every = self.w.laid(answer, axes * m, wide)
                mine = self.w.rows_of(every, a * m, m)
            var f = self.leading(mine, a, planes)
            var faces = self._faces(f, e, a, axis)
            var enters = self.planes_of(faces, a, 0, axis.n)
            var leaves = self.planes_of(faces, a, 1, axis.n)
            var kept = self.w.less(enters, leaves)
            kept = self.w.scaled(kept, dv(ddiv(D64_ONE, axis.step)))
            total.append(self.field(kept, a, axis.n))
        return self.w.summed(total)

    def _faces(mut self, f: Int, e: Int, a: Int, axis: MolAxis) -> Int:
        """The flux at the n + 1 faces of the nodes, the first below node 0: plane `half - 1` is the one below it."""
        var below = axis.half - 1
        var count = axis.n + 1
        if self.s.scheme == SCHEME_CENTRAL:
            # the mean of the two nodes, and to orders 4 and 6 of the pairs around them
            var one = self._pair(f, a, below, 0, count)
            if self.s.order == 2:
                return self.w.scaled(one, 0.5)
            var two = self._pair(f, a, below, 1, count)
            if self.s.order == 4:
                var c1 = self.w.scaled(one, 7.0 / 12.0)
                var c2 = self.w.scaled(two, -1.0 / 12.0)
                return self.w.plus(c1, c2)
            var three = self._pair(f, a, below, 2, count)
            var c1 = self.w.scaled(one, 37.0 / 60.0)
            var c2 = self.w.scaled(two, -8.0 / 60.0)
            var c3 = self.w.scaled(three, 1.0 / 60.0)
            return self.w.summed([c1, c2, c3])
        var moved = self.w.scaled(e, self.s.speed)
        var up_sum = self.w.plus(f, moved)
        var down_sum = self.w.less(f, moved)
        var up = self.w.scaled(up_sum, 0.5)
        var down = self.w.scaled(down_sum, 0.5)
        var from_low = self.reconstructed(up, a, below - 2, 1, count)
        var from_high = self.reconstructed(down, a, below + 3, -1, count)
        return self.w.plus(from_low, from_high)

    def _pair(mut self, f: Int, a: Int, below: Int, off: Int, count: Int) -> Int:
        """The two nodes `off` nodes beyond the face's own, added."""
        var low = self.planes_of(f, a, below - off, count)
        var high = self.planes_of(f, a, below + 1 + off, count)
        return self.w.plus(low, high)

    def boundaries(mut self, given: MolGiven) raises:
        """The boundaries' values by the caller's program of the time and args."""
        var source = ProgramRecord(given.ints)
        var sides = 2 * self.s.axes()
        var m = self.s.components
        _inputs_checked(source, 1, "boundary_program", self.s.where)
        if record_count(source.answer_dims) != sides * m:
            raise Error("ValueError: " + self.s.where + ": boundary_program answers " + String(record_count(source.answer_dims))
                        + " numbers; it answers one for each end of each axis and each component, " + String(sides * m))
        var values: List[Int] = [0]
        values[0] = self.w.shaped(_T, source.inputs[0])
        var answer = self.set_inside(given, source, String("boundary_program"), values^)
        self.ends = self.w.laid(answer, sides, m)
        self.ends_asked = True


def _inputs_checked(source: ProgramRecord, least: Int, name: String, where: String) raises:
    if len(source.inputs) < least:
        raise Error("ValueError: " + where + ": " + name + " takes the time, then each of its terms, then args: at least " + String(least) + " inputs, got "
                    + String(len(source.inputs)))
    if record_count(source.inputs[0]) != 1:
        raise Error("ValueError: " + where + ": " + name + "'s first input is the time, one number")


def _uneven(where: String, a: Int) -> Error:
    return Error("ValueError: " + where + ": the nodes along " + axis_name(a) + " are not equally spaced, which 'upwind3', 'weno5' and a flux need: "
                 + "take centred derivatives, or scheme='upwind' for a derivative from one side")


def _further(given: List[MolGiven], fixed: Int) raises -> List[Int]:
    """The counts of the inputs of a program, where it is given, behind its first `fixed`."""
    var counts = List[Int]()
    if len(given) > 0:
        var source = ProgramRecord(given[0].ints)
        for k in range(fixed, len(source.inputs)):  # small-loop(a program's further inputs)
            counts.append(record_count(source.inputs[k]))
    return counts^


def mol_program(var s: MolStatement, programs: MolPrograms, var ends_known: List[D64]) raises -> UmRecord:
    """The semi-discrete program (module note): f(t (1,), u (components * nodes,), args..) -> (components * nodes,)."""
    var count = s.components * s.nodes()
    var where = s.where.copy()
    var b = _Builder(s^, ends_known^)
    b.w.r.inputs.append([1])
    b.w.r.inputs.append([count])
    # args' inputs, as the first program that has any takes them
    var further = _further(programs.rate, 1 + len(b.s.terms))
    if len(further) == 0:
        further = _further(programs.flux, 1 + len(b.s.flux_terms))
    if len(further) == 0:
        further = _further(programs.ends, 1)
    for k in range(len(further)):  # small-loop(args' inputs)
        b.w.r.inputs.append([further[k]])
    if len(programs.ends) > 0:
        b.boundaries(programs.ends[0])
    var parts = List[Int]()
    if len(programs.rate) > 0:
        parts.append(b.rate(programs.rate[0]))
    if len(programs.flux) > 0:
        parts.append(b.divergence(programs.flux[0]))
    var all = b.w.summed(parts)
    return b.w.finished(all, count, where + ": the semi-discrete program")
