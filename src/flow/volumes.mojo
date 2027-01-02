# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""CONSERVATION LAWS BY FINITE VOLUMES, ONE TO THREE AXES, AND THE TRANSPOSE OF A STEP (lane S15): the steps of pde.finite_volume (flow/volume_entry.mojo is
its entry). The state is what is kept, [members, fields, cells]: the density (the water's depth), the momentum along x (y, z), and the gas' energy.

A RATE is made in stages, each a launch over every member:
    1 `Primitives`  q = (density, velocities, pressure) of every cell; of the water the surface h + z for the depth
    2 `Edges`       along an axis, q on both sides of every face from the cells around it (flow/fluxes.mojo THE EDGES), a field at a time
    3 `Fluxes`      the flux through every face (THE FLUXES)
    4 `Gathered`    what enters less what leaves, over h; 2 to 4 for each axis
and a step is a convex sum of forward steps (C.-W. Shu and S. Osher, J. Comput. Phys. 77 (1988) 439): u_k = alpha_k y + beta_k (u_(k-1) + dt R(u_(k-1))), k = 1 .. K.
What is between 2 and 3, a number a face, side and field, is what keeps the transpose cheap: it goes back through the same stages, a flux'
derivatives taken once a face and not once for every cell that it reads.

THE WATER'S BED z. A face has one bed, the mean of its two cells', and its depths are the surfaces there less it; a cell feels
    -(F - g h_L^2 / 2) + (F - g h_R^2 / 2) - g (h_L + h_R) / 2 (eta_L - eta_R),
h_L and eta_L inside its upper face, h_R and eta_R inside its lower one: the pressure's difference less the bed's slope, added by hand so that both vanish. Still
water under a level surface has F = g h^2 / 2 and eta_L = eta_R to the bit, and stays still (the idea of E. Audusse et al., SIAM J. Sci. Comput. 25 (2004) 2050).

THE SIDES. Cells outside are those inside: the first or last again (an open side), or the mirrored ones with the velocity across turned (a wall), or those
of the other end. The transpose sends what such a cell was given to the cell it stands for (`_image`).

THE SYSTEM'S NUMBERS are [members, 2] words on the column: gamma or g, and the Coriolis parameter. Their gradients are taken in launches of their own, and only where
they are asked. gamma stands in the pressure, p = (gamma - 1) (E - r |u|^2 / 2), whose slope in it is p / (gamma - 1), and in the flux (`NumberBack`); g in the
flux and in what a cell takes off by hand; the Coriolis parameter f in the turning alone, whose slope is (r v, - r u).

CARE: nothing is allocated, waited for or read home in a step. Every number is a word W (pkpd/width_steps.mojo), chosen once a call. State: none."""
from core.width_words import ueq, ugt, uneg, unum
from flow.dual import Dual
from flow.fluxes import (
    EDGE_CELL, EDGE_MINMOD, EDGE_SUPERBEE, EDGE_VAN_LEER, EDGE_WENO5, FLUX_HLL, FLUX_HLLC, FLUX_RUSANOV, SYSTEM_EULER, SYSTEM_WATER, Side, edge_reach, edge_value,
    face_flux, water_pressure, water_weight,
)
from flow.march import MarchStep, copied
from flow.transform import Laid
from pde.pde_body import pde_coord, pde_extent, pde_pick, pde_stride
from pkpd.width_steps import WPtr, oa, ofma, om, onum, oq, os
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords, word_bytes

comptime SIDES_PERIODIC = 0
comptime SIDES_OPEN = 1
comptime SIDES_WALL = 2


struct Line(ImplicitlyCopyable, Movable):
    """A launch's axis: n cells `stride` apart; the faces of a line are n + 1, number c below cell c. g: n the cells, i0 .. i2 the extents, i3 the axes, i4 the
    sides + 4 times the axis, i5 the fields, i6 the faces of a member."""

    var axis: Int
    var n: Int
    var stride: Int
    var sides: Int
    var across: Int  # the field that is the momentum along the axis

    @always_inline
    def __init__[W: DType](out self, g: StiffArgsOf[W]):
        self.axis = (g.i4 >> 2) & 3
        self.sides = g.i4 & 3
        self.n = pde_extent(g.i0, g.i1, g.i2, self.axis)
        self.stride = pde_stride(g.i1, g.i2, self.axis)
        self.across = 1 + 2 - self.axis

    @always_inline
    def face_of(self, i: Int, c: Int) -> Int:
        """Face c of cell i's line."""
        return ((i // (self.n * self.stride)) * (self.n + 1) + c) * self.stride + i % self.stride

    @always_inline
    def place(self, face: Int) -> Int:
        """A face's number c in its line."""
        return (face // self.stride) % (self.n + 1)

    @always_inline
    def first_cell(self, face: Int) -> Int:
        """Cell 0 of a face's line."""
        return (face // (self.stride * (self.n + 1))) * self.n * self.stride + face % self.stride

    @always_inline
    def stands_for(self, p: Int) -> Int:
        """The cell of the line that place p, which may lie outside, is."""
        if p >= 0 and p < self.n:
            return p
        if self.sides == SIDES_PERIODIC:
            return p + self.n if p < 0 else p - self.n
        if self.sides == SIDES_OPEN:
            return 0 if p < 0 else self.n - 1
        return -1 - p if p < 0 else 2 * self.n - 1 - p

    @always_inline
    def turns(self, p: Int) -> Bool:
        """Whether place p is a mirrored one."""
        return self.sides == SIDES_WALL and (p < 0 or p >= self.n)


@always_inline
def _image(line: Line, which: Int, c: Int, reach: Int) -> Int:
    """Place number `which` of 0 .. 2 reach that may stand for cell c: c itself, then those outside; -99: it does not."""
    if which == 0:
        return c
    var p = -which if which <= reach else line.n - 1 + which - reach
    return p if line.stands_for(p) == c else -99


@always_inline
def _over[W: DType, //](g: StiffArgsOf[W], line: Line) -> Scalar[W]:
    return pde_pick(line.axis, g.s0, g.s1, g.s2)


@always_inline
def number_room(n: Int) -> Int:
    """The words a member needs for one number a face or a cell: an axis of n_k >= 4 cells has n / n_k (n_k + 1) faces, at most n + n / 4."""
    return n + n // 4


struct NumbersLaid[W: DType](StiffWordCell):
    """a [members, 2]: gamma or g out of b and the Coriolis parameter out of c, one number for all (i0, i1 0) or one a member (1); s0 and s1 where b (i2 0) or c
    (i3 0) is not given."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=2 * u] = b[unsafe_offset=u * g.i0] if g.i2 != 0 else g.s0
        a[unsafe_offset=2 * u + 1] = c[unsafe_offset=u * g.i1] if g.i3 != 0 else g.s1


struct Primitives[W: DType, SYSTEM: Int](StiffWordCell):
    """a = q of the states b, the bed c (i6 1: given), d the systems' numbers, an item a member's cell."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var src = b.unsafe_offset(member * g.i5 * g.n + i)
        var dst = a.unsafe_offset(member * g.i5 * g.n + i)
        var r = src[unsafe_offset=0]
        var square = unum[Self.E, 0.0]()
        for k in range(1, 1 + g.i3):  # small-loop(the directions)
            var x = oq(src[unsafe_offset=k * g.n], r)
            square = ofma(x, src[unsafe_offset=k * g.n], square)
            dst[unsafe_offset=k * g.n] = x
        comptime if Self.SYSTEM == SYSTEM_EULER:
            dst[unsafe_offset=0] = r
            var k = 1 + g.i3
            dst[unsafe_offset=k * g.n] = om(os(d[unsafe_offset=2 * member], unum[Self.E, 1.0]()), ofma(unum[Self.E, -0.5](), square, src[unsafe_offset=k * g.n]))
        else:
            dst[unsafe_offset=0] = oa(r, c[unsafe_offset=u]) if g.i6 != 0 else r


@always_inline
def _edge[W: DType, //, EDGE: Int, K: Int](row: WPtr[W], line: Line, first: Int, c: Int, upper: Bool, flips: Bool, positive: Bool, seed: Int) -> Dual[W, K]:
    """The value of a field (`row` its cells) on one side of face c: below it, or above (`upper`). `flips`: a mirrored cell's has the other sign. Derivative
    0 is the one in the `seed`-th of the five cells read, as it stands in the line."""
    var x0 = Dual[W, K](unum[W, 0.0]())
    var x1 = x0
    var x2 = x0
    var x3 = x0
    var x4 = x0
    comptime for j in range(5):
        comptime if abs(j - 2) < edge_reach[EDGE]():
            var place = c + 2 - j if upper else c - 3 + j
            var x = row[unsafe_offset=first + line.stands_for(place) * line.stride]
            var turned = flips and line.turns(place)
            var made = Dual[W, K](uneg(x) if turned else x).seeded(0 if seed == j else -1, unum[W, -1.0]() if turned else unum[W, 1.0]())
            comptime if j == 0:
                x0 = made
            elif j == 1:
                x1 = made
            elif j == 2:
                x2 = made
            elif j == 3:
                x3 = made
            else:
                x4 = made
    var value = edge_value[EDGE](x0, x1, x2, x3, x4)
    comptime if EDGE == EDGE_WENO5:
        if positive and not ugt(value.v, unum[W, 0.0]()):  # (a density or a pressure below 0 beside a jump: the cell's own)
            return x2
    return value


@always_inline
def _is_positive[SYSTEM: Int](k: Int, fields: Int) -> Bool:
    """Whether field k must stay above 0 (the water's is its surface, which may not)."""
    comptime if SYSTEM == SYSTEM_EULER:
        return k == 0 or k == fields - 1
    else:
        return False


struct Edges[W: DType, SYSTEM: Int, EDGE: Int](StiffWordCell):
    """a [members, fields, 2 sides, faces] of q, b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = Line(g)
        var row = u // g.i6
        var face = u - row * g.i6
        var field = row // 2
        var k = field % g.i5
        a[unsafe_offset=u] = _edge[Self.EDGE, 0](b.unsafe_offset(field * g.n), line, line.first_cell(face), line.place(face), row % 2 == 1, k == line.across,
                                                _is_positive[Self.SYSTEM](k, g.i5), -1).v


struct EdgesBack[W: DType, SYSTEM: Int, EDGE: Int](StiffWordCell):
    """a [members, fields, n] += the gradient in q, b, of the one in the faces' sides, c."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        comptime REACH = edge_reach[Self.EDGE]()
        var line = Line(g)
        var field = u // g.n
        var i = u - field * g.n
        var k = field % g.i5
        var own = pde_coord(i, g.i1, g.i2, line.axis)
        var first = i - own * line.stride
        var bars = c.unsafe_offset(2 * field * g.i6)
        var sum = a[unsafe_offset=u]
        for which in range(1 + 2 * REACH):  # small-loop(the places that are this cell)
            var place = _image(line, which, own, REACH)
            if place == -99:
                continue
            for at in range(max(place - REACH + 1, 0), min(place + REACH, line.n) + 1):  # small-loop(the faces that read it)
                for upper in range(2):  # small-loop(their sides)
                    var seed = at + 2 - place if upper == 1 else place - at + 3
                    if abs(seed - 2) < REACH:
                        var slope = _edge[Self.EDGE, 1](b.unsafe_offset(field * g.n), line, first, at, upper == 1, k == line.across,
                                                        _is_positive[Self.SYSTEM](k, g.i5), seed).d[0]
                        sum = ofma(slope, bars[unsafe_offset=upper * g.i6 + line.face_of(i, at)], sum)
        a[unsafe_offset=u] = sum


@always_inline
def _bed[W: DType, //](z: WPtr[W], line: Line, first: Int, c: Int, given: Bool) -> Scalar[W]:
    """The bed at face c: the mean of the two cells'."""
    if not given:
        return unum[W, 0.0]()
    return om(unum[W, 0.5](), oa(z[unsafe_offset=first + line.stands_for(c - 1) * line.stride], z[unsafe_offset=first + line.stands_for(c) * line.stride]))


@always_inline
def _side[W: DType, K: Int, //, SYSTEM: Int, MOVES: Bool](edges: WPtr[W], face: Int, upper: Int, g: StiffArgsOf[W], line: Line, bed: Scalar[W], number: Dual[W, K],
                                                         seeds: Bool) -> Side[W, K]:
    """One side of a face out of a member's `edges`, its velocity across first. Derivatives 0 .. 4, where `seeds`: in the density (of the water the depth), the
    three velocities and the pressure; where MOVES those of the system's number, `number`."""
    var zero = Dual[W, K](unum[W, 0.0]())
    var one = unum[W, 1.0]()
    var at = edges.unsafe_offset(upper * g.i6 + face)
    var apart = 2 * g.i6
    var own = line.across - 1
    var r = Dual[W, K](os(at[unsafe_offset=0], bed)).seeded(0 if seeds else -1, one)
    var n = Dual[W, K](at[unsafe_offset=(1 + own) * apart]).seeded(1 if seeds else -1, one)
    var s = zero
    var t = zero
    if g.i3 > 1:
        s = Dual[W, K](at[unsafe_offset=(1 + (own + 1) % g.i3) * apart]).seeded(2 if seeds else -1, one)
    if g.i3 > 2:
        t = Dual[W, K](at[unsafe_offset=(1 + (own + 2) % g.i3) * apart]).seeded(3 if seeds else -1, one)
    comptime if SYSTEM == SYSTEM_EULER:
        return Side[W, K](r, n, s, t, Dual[W, K](at[unsafe_offset=(1 + g.i3) * apart]).seeded(4 if seeds else -1, one))
    else:
        return Side[W, K](r, n, s, t, water_pressure[MOVES](r, number))


struct Fluxes[W: DType, SYSTEM: Int, FLUX: Int](StiffWordCell):
    """a [members, fields, faces] through the faces whose sides are b, an item a member's face; c the bed (i4's bit 4: given); d the systems' numbers."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = Line(g)
        var member = u // g.i6
        var face = u - member * g.i6
        var edges = b.unsafe_offset(2 * member * g.i5 * g.i6)
        var bed = _bed(c.unsafe_offset(member * g.n), line, line.first_cell(face), line.place(face), (g.i4 & 16) != 0)
        var number = Dual[Self.E, 0](d[unsafe_offset=2 * member])
        var made = face_flux[Self.SYSTEM, Self.FLUX, False](_side[Self.SYSTEM, False](edges, face, 0, g, line, bed, number, False),
                                                            _side[Self.SYSTEM, False](edges, face, 1, g, line, bed, number, False), number)
        var dst = a.unsafe_offset(member * g.i5 * g.i6 + face)
        var own = line.across - 1
        dst[unsafe_offset=0] = made.r.v
        dst[unsafe_offset=(1 + own) * g.i6] = made.n.v
        if g.i3 > 1:
            dst[unsafe_offset=(1 + (own + 1) % g.i3) * g.i6] = made.s.v
        if g.i3 > 2:
            dst[unsafe_offset=(1 + (own + 2) % g.i3) * g.i6] = made.t.v
        comptime if Self.SYSTEM == SYSTEM_EULER:
            dst[unsafe_offset=(1 + g.i3) * g.i6] = made.p.v


struct Gathered[W: DType, SYSTEM: Int](StiffWordCell):
    """a [members, fields, n], the rate, += what the fluxes b bring along the axis (i4's bit 5: the first axis, which sets it); c the faces' sides, d the bed, e the
    systems' numbers."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = Line(g)
        var row = u // g.n
        var i = u - row * g.n
        var member = row // g.i5
        var k = row - member * g.i5
        var own = pde_coord(i, g.i1, g.i2, line.axis)
        var low = line.face_of(i, own)
        var high = low + line.stride
        var over = _over(g, line)
        var x = b[unsafe_offset=row * g.i6 + low]
        var y = b[unsafe_offset=row * g.i6 + high]
        var rate = unum[Self.E, 0.0]()
        comptime if Self.SYSTEM == SYSTEM_WATER:
            if k == line.across:
                var edges = c.unsafe_offset(2 * member * g.i5 * g.i6)
                var z = d.unsafe_offset(member * g.n)
                var first = i - own * line.stride
                var given = (g.i4 & 16) != 0
                var below = edges[unsafe_offset=g.i6 + low]
                var above = edges[unsafe_offset=high]
                var hr = os(below, _bed(z, line, first, own, given))
                var hl = os(above, _bed(z, line, first, own + 1, given))
                var gravity = e[unsafe_offset=2 * member]
                x = os(x, water_weight(hr, gravity))
                y = os(y, water_weight(hl, gravity))
                rate = uneg(om(om(om(unum[Self.E, 0.5](), gravity), oa(hl, hr)), os(above, below)))
        rate = om(over, oa(rate, os(x, y)))
        a[unsafe_offset=u] = rate if (g.i4 & 32) != 0 else oa(a[unsafe_offset=u], rate)


@always_inline
def _flux_bar[W: DType, //](mu: WPtr[W], g: StiffArgsOf[W], line: Line, place: Int, over: Scalar[W]) -> SIMD[W, 8]:
    """The gradient in the flux through face `place`, a field each, of the one in a member's rate, whose word at the cell above the face `mu` is: of that cell,
    which the flux enters, less that of the cell below."""
    var bar = SIMD[W, 8](unum[W, 0.0]())
    for k in range(g.i5):  # small-loop(the fields)
        var x = unum[W, 0.0]()
        if place < line.n:
            x = mu[unsafe_offset=k * g.n]
        if place > 0:
            x = os(x, mu[unsafe_offset=k * g.n - line.stride])
        bar[k] = om(over, x)
    return bar


@always_inline
def _pulled[W: DType, K: Int, //, SYSTEM: Int](bar: SIMD[W, 8], flux: Side[W, K], own: Int, axes: Int, lane: Int) -> Scalar[W]:
    """The sum over the fields of bar times derivative `lane` of the flux."""
    var x = ofma(bar[1 + own], flux.n.d[lane], om(bar[0], flux.r.d[lane]))
    if axes > 1:
        x = ofma(bar[1 + (own + 1) % axes], flux.s.d[lane], x)
    if axes > 2:
        x = ofma(bar[1 + (own + 2) % axes], flux.t.d[lane], x)
    comptime if SYSTEM == SYSTEM_EULER:
        x = ofma(bar[1 + axes], flux.p.d[lane], x)
    return x


struct FluxesBack[W: DType, SYSTEM: Int, FLUX: Int](StiffWordCell):
    """The transpose of `Gathered` and `Fluxes`: a [members, fields, 2 sides, faces], the gradient in the faces' sides, b, of the one in the rate, c; e
    [members, faces] that in the bed at the face; d the bed, f the systems' numbers. An item a member's face."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = Line(g)
        var member = u // g.i6
        var face = u - member * g.i6
        var place = line.place(face)
        var first = line.first_cell(face)
        var edges = b.unsafe_offset(2 * member * g.i5 * g.i6)
        var given = (g.i4 & 16) != 0
        var z = d.unsafe_offset(member * g.n)
        var bed = _bed(z, line, first, place, given)
        var over = _over(g, line)
        var mu = c.unsafe_offset(member * g.i5 * g.n + first + place * line.stride)
        var has_below = place > 0
        var has_above = place < line.n
        var bar = _flux_bar(mu, g, line, place, over)
        var own = line.across - 1
        var bed_bar = unum[Self.E, 0.0]()
        var gravity = f[unsafe_offset=2 * member]
        var number = Dual[Self.E, 5](gravity)
        for upper in range(2):  # small-loop(the two sides)
            var flux = face_flux[Self.SYSTEM, Self.FLUX, False](_side[Self.SYSTEM, False](edges, face, 0, g, line, bed, number, upper == 0),
                                                                _side[Self.SYSTEM, False](edges, face, 1, g, line, bed, number, upper == 1), number)
            var made = SIMD[Self.E, 8](unum[Self.E, 0.0]())
            comptime for j in range(5):
                made[j] = _pulled[Self.SYSTEM](bar, flux, own, g.i3, j)
            comptime if Self.SYSTEM == SYSTEM_WATER:
                # what the cell inside this side takes off by hand (module note THE WATER'S BED): the upper side is the lower end of the cell above
                if (upper == 1 and has_above) or (upper == 0 and has_below):
                    var ours = om(over, mu[unsafe_offset=(1 + own) * g.n - (0 if upper == 1 else line.stride)])
                    var here = edges[unsafe_offset=upper * g.i6 + face]
                    var other = face + line.stride if upper == 1 else face - line.stride
                    var there = edges[unsafe_offset=(1 - upper) * g.i6 + other]
                    var h = os(here, bed)
                    var h_there = os(there, _bed(z, line, first, place + (1 if upper == 1 else -1), given))
                    var rise = os(there, here) if upper == 1 else os(here, there)
                    var pressure = om(gravity, om(h, ours))
                    var slope = om(om(om(unum[Self.E, 0.5](), gravity), oa(h, h_there)), ours)
                    made[0] = oa(made[0], uneg(pressure) if upper == 1 else pressure)
                    made[0] = ofma(uneg(om(unum[Self.E, 0.5](), gravity)), om(rise, ours), made[0])
                    bed_bar = os(bed_bar, made[0])
                    made[0] = oa(made[0], slope if upper == 1 else uneg(slope))
                else:
                    bed_bar = os(bed_bar, made[0])
            var dst = a.unsafe_offset((2 * member * g.i5 + upper) * g.i6 + face)
            dst[unsafe_offset=0] = made[0]
            dst[unsafe_offset=2 * (1 + own) * g.i6] = made[1]
            if g.i3 > 1:
                dst[unsafe_offset=2 * (1 + (own + 1) % g.i3) * g.i6] = made[2]
            if g.i3 > 2:
                dst[unsafe_offset=2 * (1 + (own + 2) % g.i3) * g.i6] = made[3]
            comptime if Self.SYSTEM == SYSTEM_EULER:
                dst[unsafe_offset=2 * (1 + g.i3) * g.i6] = made[4]
        comptime if Self.SYSTEM == SYSTEM_WATER:
            if given:
                e[unsafe_offset=u] = bed_bar


struct NumberBack[W: DType, SYSTEM: Int, FLUX: Int](StiffWordCell):
    """a [members, number_room(n)] += a face's part in the gradient in the system's number: through the flux, and of the water through what the cells beside the face
    take off by hand, whose product with the surface's rise stands at the cell's lower face. b the faces' sides, c the gradient in the rate, d the bed, f the
    systems' numbers. An item a member's face."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = Line(g)
        var member = u // g.i6
        var face = u - member * g.i6
        var place = line.place(face)
        var first = line.first_cell(face)
        var edges = b.unsafe_offset(2 * member * g.i5 * g.i6)
        var given = (g.i4 & 16) != 0
        var z = d.unsafe_offset(member * g.n)
        var bed = _bed(z, line, first, place, given)
        var over = _over(g, line)
        var mu = c.unsafe_offset(member * g.i5 * g.n + first + place * line.stride)
        var own = line.across - 1
        var number = Dual[Self.E, 1](f[unsafe_offset=2 * member]).seeded(0, unum[Self.E, 1.0]())
        var flux = face_flux[Self.SYSTEM, Self.FLUX, True](_side[Self.SYSTEM, True](edges, face, 0, g, line, bed, number, False),
                                                           _side[Self.SYSTEM, True](edges, face, 1, g, line, bed, number, False), number)
        var sum = _pulled[Self.SYSTEM](_flux_bar(mu, g, line, place, over), flux, own, g.i3, 0)
        comptime if Self.SYSTEM == SYSTEM_WATER:
            if place < line.n:  # the cell above: - h_R^2 / 2 - (h_L + h_R) (eta_L - eta_R) / 2
                var ours = om(over, mu[unsafe_offset=(1 + own) * g.n])
                var low = edges[unsafe_offset=g.i6 + face]
                var high = edges[unsafe_offset=face + line.stride]
                var hr = os(low, bed)
                var hl = os(high, _bed(z, line, first, place + 1, given))
                sum = ofma(uneg(water_weight(hr, unum[Self.E, 1.0]())), ours, sum)
                sum = ofma(uneg(om(om(unum[Self.E, 0.5](), oa(hl, hr)), os(high, low))), ours, sum)
            if place > 0:  # the cell below: + h_L^2 / 2
                var hl = os(edges[unsafe_offset=face], bed)
                sum = ofma(water_weight(hl, unum[Self.E, 1.0]()), om(over, mu[unsafe_offset=(1 + own) * g.n - line.stride]), sum)
        var at = member * number_room(g.n) + face
        a[unsafe_offset=at] = oa(a[unsafe_offset=at], sum)


struct PressureBack[W: DType](StiffWordCell):
    """a [members, number_room(n)] += a cell's part in the gradient in gamma through the gas' pressure, p / (gamma - 1) times the gradient in p: b is q, c the gradient in it,
    f the systems' numbers."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var from_ = (member * g.i5 + g.i5 - 1) * g.n + i
        var slope = oq(b[unsafe_offset=from_], os(f[unsafe_offset=2 * member], unum[Self.E, 1.0]()))
        var at = member * number_room(g.n) + i
        a[unsafe_offset=at] = ofma(slope, c[unsafe_offset=from_], a[unsafe_offset=at])


struct TurnBack[W: DType](StiffWordCell):
    """a [members, n] += a cell's part in the gradient in the Coriolis parameter: the momentum b = (.., r u, r v) turned, against the gradient c in the rate."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var at = (member * g.i5 + 1) * g.n + u - member * g.n
        var sum = ofma(b[unsafe_offset=at + g.n], c[unsafe_offset=at], a[unsafe_offset=u])
        a[unsafe_offset=u] = ofma(uneg(b[unsafe_offset=at]), c[unsafe_offset=at + g.n], sum)


struct SurfaceBack[W: DType](StiffWordCell):
    """a [members, n], the gradient in the bed, += the one in the surface, the first field of b: the surface is h + z."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        a[unsafe_offset=u] = oa(a[unsafe_offset=u], b[unsafe_offset=member * g.i5 * g.n + u - member * g.n])


struct BedBack[W: DType](StiffWordCell):
    """a [members, n], the gradient in the bed, += half of that in the bed at every face, b, that the cell is beside, or stands for a cell beside."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = Line(g)
        var member = u // g.n
        var i = u - member * g.n
        var own = pde_coord(i, g.i1, g.i2, line.axis)
        var sum = unum[Self.E, 0.0]()
        for which in range(3):  # small-loop(the places that are this cell)
            var place = _image(line, which, own, 1)
            if place == -99:
                continue
            for at in range(max(place, 0), min(place + 1, line.n) + 1):  # small-loop(the two faces)
                sum = oa(sum, b[unsafe_offset=member * g.i6 + line.face_of(i, at)])
        a[unsafe_offset=u] = ofma(unum[Self.E, 0.5](), sum, a[unsafe_offset=u])


struct Forwarded[W: DType](StiffWordCell):
    """a = alpha y + beta (u + dt (rate + forcing + turning)): y b, u c, the rate d, the forcing e (i4 0: none, 1: one for all, 2: one a member). s0 alpha, s1 beta, s2
    dt. i6 1: a Coriolis parameter, number 1 of each member's two in f, turns the momentum: + f v along x, - f u along y."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var rate = d[unsafe_offset=u]
        var row = u // g.n
        var k = row % g.i5
        if g.i4 == 1:
            rate = oa(rate, e[unsafe_offset=k * g.n + u - row * g.n])
        elif g.i4 == 2:
            rate = oa(rate, e[unsafe_offset=u])
        if g.i6 != 0:
            var turn = f[unsafe_offset=2 * (row // g.i5) + 1]
            if k == 1:
                rate = ofma(turn, c[unsafe_offset=u + g.n], rate)
            elif k == 2:
                rate = ofma(uneg(turn), c[unsafe_offset=u - g.n], rate)
        var moved = om(g.s1, ofma(g.s2, rate, c[unsafe_offset=u]))
        a[unsafe_offset=u] = ofma(g.s0, b[unsafe_offset=u], moved) if not ueq(g.s0, unum[Self.E, 0.0]()) else moved


struct StateBack[W: DType, SYSTEM: Int](StiffWordCell):
    """a, the gradient in a stage's state: beta (s1) times the one after the stage, e, with what the rate's, beta dt (s2) times it, gives by turning (s0
    1: a Coriolis parameter), and that in q, d, through q, b. c the bed (i6 1: given), f the systems' numbers. An item a member's cell."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var at = member * g.i5 * g.n + i
        var bar = d.unsafe_offset(at)
        var x = b.unsafe_offset(at)
        var lam = e.unsafe_offset(at)
        var dst = a.unsafe_offset(at)
        var r = x[unsafe_offset=0]
        var first = ofma(g.s1, lam[unsafe_offset=0], bar[unsafe_offset=0])
        comptime if Self.SYSTEM == SYSTEM_WATER:
            if g.i6 != 0:
                r = os(r, c[unsafe_offset=u])
        var less = unum[Self.E, 0.0]()
        comptime if Self.SYSTEM == SYSTEM_EULER:
            less = om(os(f[unsafe_offset=2 * member], unum[Self.E, 1.0]()), bar[unsafe_offset=(1 + g.i3) * g.n])
            dst[unsafe_offset=(1 + g.i3) * g.n] = ofma(g.s1, lam[unsafe_offset=(1 + g.i3) * g.n], less)
        for k in range(1, 1 + g.i3):  # small-loop(the directions)
            var v = x[unsafe_offset=k * g.n]
            var of_v = oq(bar[unsafe_offset=k * g.n], r)
            var made = ofma(g.s1, lam[unsafe_offset=k * g.n], of_v)
            made = ofma(uneg(less), v, made)
            if not ueq(g.s0, unum[Self.E, 0.0]()):
                var turn = om(f[unsafe_offset=2 * member + 1], om(g.s1, g.s2))
                if k == 1:
                    made = ofma(uneg(turn), lam[unsafe_offset=2 * g.n], made)
                elif k == 2:
                    made = ofma(turn, lam[unsafe_offset=g.n], made)
            dst[unsafe_offset=k * g.n] = made
            first = ofma(uneg(v), of_v, first)
            first = ofma(om(unum[Self.E, 0.5](), less), om(v, v), first)
        dst[unsafe_offset=0] = first


struct Volumes[DEVICE: Bool, W: DType](MarchStep, Movable):
    """The steps of a call, and their transposes."""

    comptime ON_DEVICE = Self.DEVICE
    comptime E = Self.W
    comptime Args = StiffArgsOf[Self.W]
    comptime BYTES = word_bytes[Self.W]()

    var system: Int
    var flux: Int
    var edge: Int
    var stages: Int
    var members: Int
    var fields: Int
    var count: Int  # words of a state
    var g: StiffArgsOf[Self.W]  # n, i0 .. i3, i5 and s0 .. s2 of the cells; i4 the sides
    var dt: Scalar[Self.W]
    var numbers: Int  # [members, 2] (module note THE SYSTEM'S NUMBERS)
    var turns: Bool  # a Coriolis parameter is given
    var bed: Int  # [members, n]; 0: none
    var force: Int
    var force_by: Int
    var q: Int
    var edges: Int
    var through: Int
    var rate: Int
    var states: Int  # the stages' states, `stages` of them (the first is the step's own)
    var q_bar: Int
    var edges_bar: Int
    var bed_face: Int
    var mu: Int
    var lam: Int
    var start_bar: Int
    var bed_bar: Int  # [members, n]; 0: not asked
    var force_bar: Int
    var number_bar: Int  # [members, number_room(n)]: the gradient in gamma, or g, a face and a cell each; 0: not asked
    var turn_bar: Int  # [members, n]: that in the Coriolis parameter; 0: not asked

    def __init__(out self, mut col: StiffColumn[Self.ON_DEVICE], system: Int, flux: Int, edge: Int, stages: Int, members: Int, fields: Int, g: StiffArgsOf[Self.W],
                 dt: Scalar[Self.W], numbers: Int, turns: Bool, bed: Int, force: Int, force_by: Int, pulls: Bool, number_pulls: Bool) raises:
        """`pulls`: the transposes follow; `number_pulls`: with the gradient in gamma, or g (the Coriolis parameter's goes with `turns`)."""
        self.system = system
        self.flux = flux
        self.edge = edge
        self.stages = stages
        self.members = members
        self.fields = fields
        self.count = members * fields * g.n
        self.g = g
        self.g.i5 = fields
        self.dt = dt
        self.numbers = numbers
        self.turns = turns
        self.bed = bed
        self.force = force
        self.force_by = force_by
        var faces = 0
        for axis in range(3 - g.i3, 3):  # small-loop(the axes)
            var n = pde_extent(g.i0, g.i1, g.i2, axis)
            faces = max(faces, g.n // n * (n + 1))
        self.q = col.room[Self.W](self.count)
        self.edges = col.room[Self.W](2 * members * fields * faces)
        self.through = col.room[Self.W](members * fields * faces)
        self.rate = col.room[Self.W](self.count)
        self.states = col.room[Self.W](stages * self.count)
        self.q_bar = col.room[Self.W](self.count) if pulls else 0
        self.edges_bar = col.room[Self.W](2 * members * fields * faces) if pulls else 0
        self.bed_face = col.room[Self.W](members * faces) if pulls else 0
        self.mu = col.room[Self.W](self.count) if pulls else 0
        self.lam = col.room[Self.W](self.count) if pulls else 0
        self.start_bar = col.room[Self.W](self.count) if pulls else 0
        self.bed_bar = col.room[Self.W](members * g.n, True) if pulls and bed != 0 else 0
        self.force_bar = col.room[Self.W](self.count, True) if pulls and force != 0 else 0
        self.number_bar = col.room[Self.W](members * number_room(g.n), True) if number_pulls else 0
        self.turn_bar = col.room[Self.W](members * g.n, True) if pulls and turns else 0

    def words(self) -> Int:
        return self.count

    def _along(self, axis: Int) -> StiffArgsOf[Self.W]:
        """The launch's numbers for one axis (`Line`)."""
        var g = self.g
        var n = pde_extent(g.i0, g.i1, g.i2, axis)
        g.i6 = g.n // n * (n + 1)
        g.i4 = self.g.i4 + 4 * axis + (16 if self.bed != 0 else 0) + (32 if axis == 3 - g.i3 else 0)
        return g

    def primitives(self, mut col: StiffColumn[Self.ON_DEVICE], state: Int) raises:
        """q of a state, left in `q`."""
        var g = self.g
        g.i6 = 1 if self.bed != 0 else 0
        var x = StiffWords(a=self.q, b=state, c=self.bed, d=self.numbers)
        if self.system == SYSTEM_EULER:
            col.word_cells[Primitives[Self.W, SYSTEM_EULER]](self.members * g.n, 20, g, x)
        else:
            col.word_cells[Primitives[Self.W, SYSTEM_WATER]](self.members * g.n, 12, g, x)

    def _edges_by[EDGE: Int](self, mut col: StiffColumn[Self.ON_DEVICE], g: StiffArgsOf[Self.W], back: Bool) raises:
        if back:
            var x = StiffWords(a=self.q_bar, b=self.q, c=self.edges_bar)
            if self.system == SYSTEM_EULER:
                col.word_cells[EdgesBack[Self.W, SYSTEM_EULER, EDGE]](self.count, 400, g, x)
            else:
                col.word_cells[EdgesBack[Self.W, SYSTEM_WATER, EDGE]](self.count, 400, g, x)
            return
        var x = StiffWords(a=self.edges, b=self.q)
        if self.system == SYSTEM_EULER:
            col.word_cells[Edges[Self.W, SYSTEM_EULER, EDGE]](2 * self.members * self.fields * g.i6, 40, g, x)
        else:
            col.word_cells[Edges[Self.W, SYSTEM_WATER, EDGE]](2 * self.members * self.fields * g.i6, 40, g, x)

    def _edges(self, mut col: StiffColumn[Self.ON_DEVICE], g: StiffArgsOf[Self.W], back: Bool) raises:
        if self.edge == EDGE_CELL:
            self._edges_by[EDGE_CELL](col, g, back)
        elif self.edge == EDGE_MINMOD:
            self._edges_by[EDGE_MINMOD](col, g, back)
        elif self.edge == EDGE_VAN_LEER:
            self._edges_by[EDGE_VAN_LEER](col, g, back)
        elif self.edge == EDGE_SUPERBEE:
            self._edges_by[EDGE_SUPERBEE](col, g, back)
        else:
            self._edges_by[EDGE_WENO5](col, g, back)

    def _flux_by[SYSTEM: Int, FLUX: Int](self, mut col: StiffColumn[Self.ON_DEVICE], g: StiffArgsOf[Self.W], back: Bool) raises:
        if back:
            col.word_cells[FluxesBack[Self.W, SYSTEM, FLUX]](self.members * g.i6, 900, g,
                                                             StiffWords(a=self.edges_bar, b=self.edges, c=self.mu, d=self.bed, e=self.bed_face, f=self.numbers))
            if self.number_bar != 0:
                col.word_cells[NumberBack[Self.W, SYSTEM, FLUX]](self.members * g.i6, 200, g,
                                                                 StiffWords(a=self.number_bar, b=self.edges, c=self.mu, d=self.bed, f=self.numbers))
        else:
            col.word_cells[Fluxes[Self.W, SYSTEM, FLUX]](self.members * g.i6, 100, g, StiffWords(a=self.through, b=self.edges, c=self.bed, d=self.numbers))

    def _flux_of[SYSTEM: Int](self, mut col: StiffColumn[Self.ON_DEVICE], g: StiffArgsOf[Self.W], back: Bool) raises:
        if self.flux == FLUX_RUSANOV:
            self._flux_by[SYSTEM, FLUX_RUSANOV](col, g, back)
        elif self.flux == FLUX_HLL:
            self._flux_by[SYSTEM, FLUX_HLL](col, g, back)
        else:
            self._flux_by[SYSTEM, FLUX_HLLC](col, g, back)

    def _fluxes(self, mut col: StiffColumn[Self.ON_DEVICE], g: StiffArgsOf[Self.W], back: Bool) raises:
        if self.system == SYSTEM_EULER:
            self._flux_of[SYSTEM_EULER](col, g, back)
        else:
            self._flux_of[SYSTEM_WATER](col, g, back)

    def _numbers(self, k: Int) -> SIMD[Self.W, 2]:
        """alpha and beta of stage k."""
        if k == 0:
            return SIMD[Self.W, 2](unum[Self.W, 0.0](), unum[Self.W, 1.0]())
        if self.stages == 2:
            return SIMD[Self.W, 2](unum[Self.W, 0.5]())
        if k == 1:
            return SIMD[Self.W, 2](unum[Self.W, 0.75](), unum[Self.W, 0.25]())
        return SIMD[Self.W, 2](onum[Self.W, 1.0 / 3.0](), onum[Self.W, 2.0 / 3.0]())

    def _forward(self, mut col: StiffColumn[Self.ON_DEVICE], k: Int, y: Int, state: Int, into: Int) raises:
        """Stage k from `state`."""
        self.primitives(col, state)
        for axis in range(3 - self.g.i3, 3):  # driver-loop: over the axes
            var g = self._along(axis)
            self._edges(col, g, False)
            self._fluxes(col, g, False)
            var x = StiffWords(a=self.rate, b=self.through, c=self.edges, d=self.bed, e=self.numbers)
            if self.system == SYSTEM_EULER:
                col.word_cells[Gathered[Self.W, SYSTEM_EULER]](self.count, 4, g, x)
            else:
                col.word_cells[Gathered[Self.W, SYSTEM_WATER]](self.count, 12, g, x)
        var by = self._numbers(k)
        col.word_cells[Forwarded[Self.W]](self.count, 8,
                                          Self.Args(n=self.g.n, i4=self.force_by, i5=self.fields, i6=1 if self.turns else 0, s0=by[0], s1=by[1], s2=self.dt),
                                          StiffWords(a=into, b=y, c=state, d=self.rate, e=self.force, f=self.numbers))

    def step(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, new: Int) raises:
        var at = y
        for k in range(self.stages):  # driver-loop: over the stages
            var into = new if k == self.stages - 1 else self.states + Self.BYTES * k * self.count
            self._forward(col, k, y, at, into)
            at = into

    def step_back(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, lam: Int) raises:
        """mu, the gradient in a stage's rate, is beta dt times the one after the stage; the stages' states are made again first."""
        var at = y
        for k in range(self.stages - 1):  # driver-loop: over the stages
            var into = self.states + Self.BYTES * k * self.count
            self._forward(col, k, y, at, into)
            at = into
        copied[Self.W](col, self.lam, lam, self.count)
        col.word_cells[Laid[Self.W, 0]](self.count, 1, Self.Args(), StiffWords(a=self.start_bar))
        for k in range(self.stages - 1, -1, -1):  # driver-loop: over the stages, the last first
            var by = self._numbers(k)
            var state = self.states + Self.BYTES * (k - 1) * self.count if k > 0 else y
            col.word_cells[Passed[Self.W]](self.count, 4, Self.Args(i4=1 if self.force_bar != 0 else 0, s0=by[0], s1=by[1], s2=self.dt),
                                           StiffWords(a=self.mu, b=self.lam, c=self.start_bar, d=self.force_bar))
            if self.turn_bar != 0:
                col.word_cells[TurnBack[Self.W]](self.members * self.g.n, 4, self.g, StiffWords(a=self.turn_bar, b=state, c=self.mu))
            self.primitives(col, state)
            col.word_cells[Laid[Self.W, 0]](self.count, 1, Self.Args(), StiffWords(a=self.q_bar))
            for axis in range(3 - self.g.i3, 3):  # driver-loop: over the axes
                var g = self._along(axis)
                self._edges(col, g, False)
                self._fluxes(col, g, True)
                self._edges(col, g, True)
                if self.bed_bar != 0:
                    col.word_cells[BedBack[Self.W]](self.members * g.n, 12, g, StiffWords(a=self.bed_bar, b=self.bed_face))
            if self.bed_bar != 0:
                col.word_cells[SurfaceBack[Self.W]](self.members * self.g.n, 1, self.g, StiffWords(a=self.bed_bar, b=self.q_bar))
            if self.number_bar != 0 and self.system == SYSTEM_EULER:
                col.word_cells[PressureBack[Self.W]](self.members * self.g.n, 6, self.g, StiffWords(a=self.number_bar, b=self.q, c=self.q_bar, f=self.numbers))
            var g = self.g
            g.i6 = 1 if self.bed != 0 else 0
            g.s0 = unum[Self.W, 1.0]() if self.turns else unum[Self.W, 0.0]()
            g.s1 = by[1]
            g.s2 = self.dt
            var x = StiffWords(a=self.rate, b=self.q, c=self.bed, d=self.q_bar, e=self.lam, f=self.numbers)
            if self.system == SYSTEM_EULER:
                col.word_cells[StateBack[Self.W, SYSTEM_EULER]](self.members * g.n, 40, g, x)
            else:
                col.word_cells[StateBack[Self.W, SYSTEM_WATER]](self.members * g.n, 40, g, x)
            swap(self.rate, self.lam)
        col.word_cells[Laid[Self.W, 2]](self.count, 1, Self.Args(), StiffWords(a=lam, b=self.lam, c=self.start_bar))


struct Passed[W: DType](StiffWordCell):
    """What the gradient b after a stage gives before the rate: a = beta dt b, the one in the rate; c += alpha b, in the step's start; d += a, in the forcing (i4 1:
    asked). s0 alpha, s1 beta, s2 dt."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var x = b[unsafe_offset=u]
        var mu = om(om(g.s1, g.s2), x)
        a[unsafe_offset=u] = mu
        c[unsafe_offset=u] = ofma(g.s0, x, c[unsafe_offset=u])
        if g.i4 == 1:
            d[unsafe_offset=u] = oa(d[unsafe_offset=u], mu)
