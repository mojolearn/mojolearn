# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE INCOMPRESSIBLE NAVIER-STOKES EQUATIONS ON A PERIODIC BOX (lane S15), one body for two axes and for three:
    u' = rate lap u + N(u),   N = P(f - div(u u)),   div u = 0,
P the projection on the fields without divergence, which takes the pressure's place: in Fourier space v - k (k . v) / |k|^2. Direction c is x for
0, y for 1, z for 2, along the array's last axis, the one before it and the first.

THE PRODUCTS. div(u u) needs the products u_a u_b, a <= b, and the projection takes any multiple of the identity out of them: with the last
square taken from the others two are left of three on two axes, and five of six on three. So an evaluation is one transform back and one
forward of a complex field on two axes, two back and three forward on three (flow/transform.mojo TWO FIELDS A TRANSFORM). The products are
taken of kept modes and kept modes alone are read off them, so none is aliased: without viscosity and forcing the equation in space
conserves the energy, and on two axes the enstrophy too, exactly but for rounding; the time steps to their order.

VORTICITY AND STREAMFUNCTION (two axes). w = dv/dx - du/dy, lap psi = -w, u = dpsi/dy, v = -dpsi/dx: in Fourier space psi = w / |k|^2, the Poisson
solve of pde.spectral_poisson, and its derivatives are products: one cell makes both velocities of w (`OfStream`), another w of them (`Curl`);
each times |k|^2 or over it is the other's transpose. The steps are taken of the velocity, which has the same coefficients.

THE TRANSPOSE. With m = P lambda, <lambda, N'(u) v> = sum_ab <d_b m_a, u_a v_b + v_a u_b> = <v, w>, w_a = sum_b u_b (d_a m_b + d_b m_a): the matrix has no
trace, so it takes the products' number of transforms, and w the velocity's.

A CLOSURE, what the scales that a grid leaves out do to those it holds, is a caller's program (a formula, or a network that is learned): at every point it
takes the velocity's gradient, du_a / dx_b in the order (a, b), and answers a stress tau_ab so, whose symmetric part's divergence is added:
N = P(f - div(u u - tau)). So it is taken off the products where they stand, and momentum is kept whatever it answers. It costs the transforms of the gradient, 2 back on two axes and 5 on three. Its transpose:
what the products are given, with the other sign, is tau's; through the program it is the gradient's, whose forward transforms meet -i k.

State: none."""
from core.width_words import ueq, ugt, uneg, unum
from flow.mode_steps import FlowRight
from flow.point_program import READS_FIELDS, READS_PLACE, PointProgram
from flow.transform import (
    FlowGrid, Joined, Laid, PairedFields, PairedRead, Parted, Transforms, coefficient_of, mode_kept, mode_partner, mode_wave, pairs_of,
)
from pkpd.width_steps import WPtr, oa, ofma, om, oq, os
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords, word_bytes


@always_inline
def products_of(axes: Int) -> Int:
    """The products an evaluation transforms: 2 or 5."""
    return axes * (axes + 1) // 2 - 1


@always_inline
def product_at(axes: Int, a: Int, b: Int) -> Int:
    """Where the product of directions a and b stands, a != b, or a = b below the last direction: those of two directions first."""
    return a + b - 1 if a != b else axes * (axes - 1) // 2 + a


@always_inline
def product_first(axes: Int, t: Int) -> Int:
    """The first direction of product t."""
    var mixed = axes * (axes - 1) // 2
    if t >= mixed:
        return t - mixed
    return 1 if t == 2 else 0


@always_inline
def product_second(axes: Int, t: Int) -> Int:
    """Its second one, the first again for a square."""
    var mixed = axes * (axes - 1) // 2
    if t >= mixed:
        return t - mixed
    return 2 if t == 2 else t + 1


@always_inline
def _real[W: DType, //](fields: WPtr[W], n: Int, c: Int, i: Int) -> Scalar[W]:
    """Real field c of a member's, carried two a complex one."""
    return fields[unsafe_offset=2 * ((c // 2) * n + i) + c % 2]


struct Products[W: DType](StiffWordCell):
    """A point's products a [members, pairs, n], two a complex number, of the velocities b [members, pairs, n]."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = u // g.n
        var i = u - line * g.n
        var count = products_of(g.i3)
        var member = line // pairs_of(count)
        var v = b.unsafe_offset(2 * member * pairs_of(g.i3) * g.n)
        var t = 2 * (line - member * pairs_of(count))
        for half in range(2):  # small-loop(the two)
            var made = unum[Self.E, 0.0]()
            if t + half < count:
                var x = _real(v, g.n, product_first(g.i3, t + half), i)
                var y = _real(v, g.n, product_second(g.i3, t + half), i)
                if t + half < g.i3 * (g.i3 - 1) // 2:
                    made = om(x, y)
                else:  # a square less the last one
                    var last = _real(v, g.n, g.i3 - 1, i)
                    made = om(os(x, last), oa(x, last))
            a[unsafe_offset=2 * u + half] = made


@always_inline
def _wave_square[W: DType, //](i: Int, g: StiffArgsOf[W]) -> Scalar[W]:
    var sum = unum[W, 0.0]()
    for c in range(g.i3):  # small-loop(the directions)
        var k = mode_wave(i, g, c)
        sum = ofma(k, k, sum)
    return sum


struct Momentum[W: DType](StiffWordCell):
    """N's coefficients a [members, axes, n], an item a member's mode, of the products' transforms b; c the forcing's, projected, one a member
    (i5 = 2), one for all (1) or none (0)."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var axes = g.i3
        var dst = a.unsafe_offset(2 * (member * axes * g.n + i))
        if not mode_kept(i, g):
            for r in range(axes):  # small-loop(the directions)
                dst[unsafe_offset=2 * r * g.n] = unum[Self.E, 0.0]()
                dst[unsafe_offset=2 * r * g.n + 1] = unum[Self.E, 0.0]()
            return
        var partner = mode_partner(i, g)
        var made = b.unsafe_offset(2 * member * pairs_of(products_of(axes)) * g.n)
        var re = SIMD[Self.E, 4](unum[Self.E, 0.0]())
        var im = SIMD[Self.E, 4](unum[Self.E, 0.0]())
        for t in range(products_of(axes)):  # small-loop(the products)
            var x = coefficient_of(made, t, i, partner, g.n)
            var r = product_first(axes, t)
            var s = product_second(axes, t)
            var along = mode_wave(i, g, s)
            re[r] = ofma(along, x[0], re[r])
            im[r] = ofma(along, x[1], im[r])
            if r != s:
                var other = mode_wave(i, g, r)
                re[s] = ofma(other, x[0], re[s])
                im[s] = ofma(other, x[1], im[s])
        var square = _wave_square(i, g)
        var part = _along(re, im, i, g, square)
        for r in range(axes):  # small-loop(the directions)
            var k = mode_wave(i, g, r)
            # -i (r - k (k . r) / |k|^2)
            var out_re = os(im[r], om(k, part[1]))
            var out_im = os(om(k, part[0]), re[r])
            if g.i5 > 0:
                var at = 2 * (((member if g.i5 == 2 else 0) * axes + r) * g.n + i)
                out_re = oa(out_re, c[unsafe_offset=at])
                out_im = oa(out_im, c[unsafe_offset=at + 1])
            dst[unsafe_offset=2 * r * g.n] = out_re
            dst[unsafe_offset=2 * r * g.n + 1] = out_im


@always_inline
def _along[W: DType, //](re: SIMD[W, 4], im: SIMD[W, 4], i: Int, g: StiffArgsOf[W], square: Scalar[W]) -> SIMD[W, 2]:
    """(k . v) / |k|^2 of a mode's vector, 0 for the mean."""
    if ueq(square, unum[W, 0.0]()):
        return SIMD[W, 2](unum[W, 0.0]())
    var x = unum[W, 0.0]()
    var y = unum[W, 0.0]()
    for c in range(g.i3):  # small-loop(the directions)
        var k = mode_wave(i, g, c)
        x = ofma(k, re[c], x)
        y = ofma(k, im[c], y)
    return SIMD[W, 2](oq(x, square), oq(y, square))


@always_inline
def _projected[W: DType, //](src: WPtr[W], i: Int, g: StiffArgsOf[W], mut re: SIMD[W, 4], mut im: SIMD[W, 4]):
    """P of a member's mode: src [axes, n]."""
    for c in range(g.i3):  # small-loop(the directions)
        re[c] = src[unsafe_offset=2 * (c * g.n + i)]
        im[c] = src[unsafe_offset=2 * (c * g.n + i) + 1]
    var part = _along(re, im, i, g, _wave_square(i, g))
    for c in range(g.i3):  # small-loop(the directions)
        var k = mode_wave(i, g, c)
        re[c] = os(re[c], om(k, part[0]))
        im[c] = os(im[c], om(k, part[1]))


struct Projected[ADD: Bool, W: DType](StiffWordCell):
    """a = P b, or a += P b, [members, axes, n], an item a member's mode. a may be b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var first = 2 * member * g.i3 * g.n
        var re = SIMD[Self.E, 4](unum[Self.E, 0.0]())
        var im = SIMD[Self.E, 4](unum[Self.E, 0.0]())
        _projected(b.unsafe_offset(first), i, g, re, im)
        var dst = a.unsafe_offset(first + 2 * i)
        for r in range(g.i3):  # small-loop(the directions)
            var at = 2 * r * g.n
            comptime if Self.ADD:
                re[r] = oa(dst[unsafe_offset=at], re[r])
                im[r] = oa(dst[unsafe_offset=at + 1], im[r])
            dst[unsafe_offset=at] = re[r]
            dst[unsafe_offset=at + 1] = im[r]


struct Strained[W: DType](StiffWordCell):
    """The coefficients a [members, pairs, n], two fields a complex one, of d_r m_s + d_s m_r in the products' order, m = P b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = u // g.n
        var i = u - line * g.n
        var count = products_of(g.i3)
        var member = line // pairs_of(count)
        var t = 2 * (line - member * pairs_of(count))
        var re = SIMD[Self.E, 4](unum[Self.E, 0.0]())
        var im = SIMD[Self.E, 4](unum[Self.E, 0.0]())
        _projected(b.unsafe_offset(2 * member * g.i3 * g.n), i, g, re, im)
        var x = _strain(t, i, g, re, im)
        if t + 1 < count:
            var y = _strain(t + 1, i, g, re, im)
            x = SIMD[Self.E, 2](os(x[0], y[1]), oa(x[1], y[0]))
        a[unsafe_offset=2 * u] = x[0]
        a[unsafe_offset=2 * u + 1] = x[1]


@always_inline
def _strain[W: DType, //](t: Int, i: Int, g: StiffArgsOf[W], re: SIMD[W, 4], im: SIMD[W, 4]) -> SIMD[W, 2]:
    """i (k_r m_s + k_s m_r)."""
    var r = product_first(g.i3, t)
    var s = product_second(g.i3, t)
    var kr = mode_wave(i, g, r)
    var ks = mode_wave(i, g, s)
    return SIMD[W, 2](uneg(ofma(kr, im[s], om(ks, im[r]))), ofma(kr, re[s], om(ks, re[r])))


struct Carried[W: DType](StiffWordCell):
    """A point of a [members, pairs, n], two fields a complex number: w_r = sum_s v_s S_rs, the velocities b and the matrix c as `Products` and
    `Strained` lay them out; its last diagonal number is less the sum of the others."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = u // g.n
        var i = u - line * g.n
        var axes = g.i3
        var member = line // pairs_of(axes)
        var v = b.unsafe_offset(2 * member * pairs_of(axes) * g.n)
        var m = c.unsafe_offset(2 * member * pairs_of(products_of(axes)) * g.n)
        var first = 2 * (line - member * pairs_of(axes))
        for half in range(2):  # small-loop(the two)
            var r = first + half
            var sum = unum[Self.E, 0.0]()
            if r < axes:
                for s in range(axes):  # small-loop(the directions)
                    var x = unum[Self.E, 0.0]()
                    if r == s and r == axes - 1:
                        for t in range(axes - 1):  # small-loop(the other diagonal numbers)
                            x = os(x, _real(m, g.n, product_at(axes, t, t), i))
                    else:
                        x = _real(m, g.n, product_at(axes, r, s), i)
                    sum = ofma(_real(v, g.n, s, i), x, sum)
            a[unsafe_offset=2 * u + half] = sum


struct GradientLaid[W: DType](StiffWordCell):
    """The coefficients a [members, pairs, n], two fields a complex one, of du_r / dx_s in the order (r, s), of the velocities b [members, axes, n]."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var count = g.i3 * g.i3
        var line = u // g.n
        var i = u - line * g.n
        var member = line // pairs_of(count)
        var first = 2 * (line - member * pairs_of(count))
        var v = b.unsafe_offset(2 * member * g.i3 * g.n + 2 * i)
        var re = unum[Self.E, 0.0]()
        var im = unum[Self.E, 0.0]()
        for half in range(2):  # small-loop(the two)
            var t = first + half
            if t < count:
                var k = mode_wave(i, g, t % g.i3)
                var at = 2 * (t // g.i3) * g.n
                var x = uneg(om(k, v[unsafe_offset=at + 1]))
                var y = om(k, v[unsafe_offset=at])
                re = oa(re, x) if half == 0 else os(re, y)
                im = oa(im, y if half == 0 else x)
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


struct StressTaken[W: DType](StiffWordCell):
    """a, the products [members, pairs, n] as `Products` lays them out, less the symmetric part of the stress b [members, pairs, n], whose number (r, s) is
    field r axes + s: of a square less the last, the stress so too."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = u // g.n
        var i = u - line * g.n
        var count = products_of(g.i3)
        var member = line // pairs_of(count)
        var tau = b.unsafe_offset(2 * member * pairs_of(g.i3 * g.i3) * g.n)
        var first = 2 * (line - member * pairs_of(count))
        for half in range(2):  # small-loop(the two)
            var t = first + half
            if t < count:
                var r = product_first(g.i3, t)
                var s = product_second(g.i3, t)
                var x = _real(tau, g.n, r * g.i3 + s, i)
                if r == s:
                    x = os(x, _real(tau, g.n, g.i3 * g.i3 - 1, i))
                else:
                    x = om(unum[Self.E, 0.5](), oa(x, _real(tau, g.n, s * g.i3 + r, i)))
                a[unsafe_offset=2 * u + half] = os(a[unsafe_offset=2 * u + half], x)


struct StressBack[W: DType](StiffWordCell):
    """The transpose: a, the gradient in the stress [members, pairs, n], less half of the matrix b that `Strained` states (that is what a product of two
    directions is given, and twice what a square is); its last diagonal number is less the sum of the others."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var line = u // g.n
        var i = u - line * g.n
        var count = g.i3 * g.i3
        var member = line // pairs_of(count)
        var m = b.unsafe_offset(2 * member * pairs_of(products_of(g.i3)) * g.n)
        var first = 2 * (line - member * pairs_of(count))
        for half in range(2):  # small-loop(the two)
            var x = unum[Self.E, 0.0]()
            if first + half < count:
                var r = (first + half) // g.i3
                var s = (first + half) % g.i3
                if r == s and r == g.i3 - 1:
                    for t in range(g.i3 - 1):  # small-loop(the other diagonal numbers)
                        x = ofma(unum[Self.E, 0.5](), _real(m, g.n, product_at(g.i3, t, t), i), x)
                else:
                    x = om(unum[Self.E, -0.5](), _real(m, g.n, product_at(g.i3, r, s), i))
            a[unsafe_offset=2 * u + half] = x


struct GradientBack[W: DType](StiffWordCell):
    """a [members, axes, n] += the transpose of `GradientLaid` and its transforms: - sum_s i k_s times the transform of the gradient in du_r / dx_s, out of b's
    transforms [members, pairs, n]."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        if not mode_kept(i, g):
            return
        var member = row // g.i3
        var r = row - member * g.i3
        var made = b.unsafe_offset(2 * member * pairs_of(g.i3 * g.i3) * g.n)
        var partner = mode_partner(i, g)
        var re = a[unsafe_offset=2 * u]
        var im = a[unsafe_offset=2 * u + 1]
        for s in range(g.i3):  # small-loop(the directions)
            var x = coefficient_of(made, r * g.i3 + s, i, partner, g.n)
            var k = mode_wave(i, g, s)
            re = ofma(k, x[1], re)
            im = ofma(uneg(k), x[0], im)
        a[unsafe_offset=2 * u] = re
        a[unsafe_offset=2 * u + 1] = im


struct Incompressible[DEVICE: Bool, W: DType](FlowRight, Movable):
    """The equation's N over a batch."""

    comptime ON_DEVICE = Self.DEVICE
    comptime E = Self.W
    comptime Args = StiffArgsOf[Self.W]

    var passes: Transforms[Self.ON_DEVICE, Self.W]
    var members: Int
    var axes: Int
    var parts: Int  # the numbers a point's state or forcing is given by: the vorticity (1), or the vector
    var room: Int  # coefficients of `parts` fields a member
    var force: Int  # the forcing's coefficients, projected; 0: none
    var force_by: Int  # 2: one a member, 1: one for all, 0: none
    var force_bar: Int  # the gradient in them, one a member; 0: not asked
    var program: List[PointProgram[Self.ON_DEVICE, Self.W, READS_PLACE]]  # the one that answers the forcing at a time and a place, or none
    var force_time: Scalar[Self.W]  # the time `force` is of, where a program answers it
    var kept: Int  # the stages' velocities, for the transpose; 0: none
    var closure: List[PointProgram[Self.ON_DEVICE, Self.W, READS_FIELDS]]  # the one that answers the stress, or none
    var stress: Int
    var slopes: Int  # the stages' velocity gradients, for the closure's transpose

    def __init__(out self, mut col: StiffColumn[Self.ON_DEVICE], grid: FlowGrid[Self.W], members: Int, pulls: Bool, closed: Bool) raises:
        """`closed`: a closure follows (`closure` is filled by the caller)."""
        self.members = members
        self.axes = grid.axes
        self.parts = 1 if grid.axes == 2 else grid.axes
        var most = max(pairs_of(products_of(grid.axes)), pairs_of(grid.axes + 1))
        if closed:
            most = max(most, pairs_of(grid.axes * grid.axes))
        self.passes = Transforms[Self.ON_DEVICE, Self.W](col, grid, members * most)
        self.closure = List[PointProgram[Self.ON_DEVICE, Self.W, READS_FIELDS]]()
        self.stress = col.room[Self.W](2 * members * pairs_of(grid.axes * grid.axes) * grid.points) if closed else 0
        self.slopes = col.room[Self.W](4 * 2 * members * pairs_of(grid.axes * grid.axes) * grid.points) if closed and pulls else 0
        self.room = col.room[Self.W](2 * members * self.parts * grid.points)
        self.force = 0
        self.force_by = 0
        self.force_bar = 0
        self.program = List[PointProgram[Self.ON_DEVICE, Self.W, READS_PLACE]]()
        self.force_time = unum[Self.W, -1.0]()
        self.kept = col.room[Self.W](4 * 2 * members * pairs_of(grid.axes) * grid.points) if pulls else 0

    def _velocity_words(self) -> Int:
        return 2 * self.members * pairs_of(self.axes) * self.passes.grid.points

    def taken(mut self, mut col: StiffColumn[Self.ON_DEVICE], members: Int, into: Int) raises:
        """The coefficients `into` of the velocities that the fields in `passes.one`, two a complex one, state: of a vorticity, or the vector's part
        without divergence."""
        var n = self.passes.grid.points
        self.passes.parted(col, members, self.parts, self.room)
        var g = self.passes.grid.args()
        if self.axes == 2:
            col.word_cells[OfStream[True, Self.W]](members * n, 16, g, StiffWords(a=into, b=self.room))
        else:
            col.word_cells[Projected[False, Self.W]](members * n, 30, g, StiffWords(a=into, b=self.room))

    def stated(mut self, mut col: StiffColumn[Self.ON_DEVICE], fields: Int, members: Int, into: Int) raises:
        """`taken` of real fields one behind another."""
        var n = self.passes.grid.points
        col.word_cells[PairedFields[Self.W]](members * pairs_of(self.parts) * n, 2, Self.Args(n=n, i4=self.parts), StiffWords(a=self.passes.one, b=fields))
        self.taken(col, members, into)

    def taken_back(mut self, mut col: StiffColumn[Self.ON_DEVICE], spectra: Int, members: Int) raises:
        """The transpose of `taken`: the gradient in the fields of the one in the velocities' coefficients, left in `passes.one`."""
        var n = self.passes.grid.points
        var g = self.passes.grid.args()
        if self.axes == 2:
            col.word_cells[Curl[True, Self.W]](members * n, 16, g, StiffWords(a=self.room, b=spectra))
        else:
            col.word_cells[Projected[False, Self.W]](members * n, 30, g, StiffWords(a=self.room, b=spectra))
        self.passes.joined(col, self.room, members, self.parts)

    def stated_back(mut self, mut col: StiffColumn[Self.ON_DEVICE], spectra: Int, members: Int, into: Int) raises:
        """The transpose of `stated`."""
        var n = self.passes.grid.points
        self.taken_back(col, spectra, members)
        col.word_cells[PairedRead[Self.W]](members * self.parts * n, 1, Self.Args(n=n, i4=self.parts), StiffWords(a=into, b=self.passes.one))

    def shared_bar(self, mut col: StiffColumn[Self.ON_DEVICE], bars: Int) raises -> Int:
        """The gradient in the coefficients of the forcing, of each member's: itself, or the sum where they share one."""
        if self.force_by == 2 or self.members == 1:
            return bars
        var words = 2 * self.axes * self.passes.grid.points
        col.word_cells[MembersAdded[Self.W]](words, self.members, Self.Args(i0=words, i1=self.members), StiffWords(a=self.force_bar, b=bars))
        return self.force_bar

    def value(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Scalar[Self.W], y: Int, into: Int, slot: Int) raises:
        var n = self.passes.grid.points
        var lines = self.members * pairs_of(self.axes)
        var made = self.members * pairs_of(products_of(self.axes))
        var g = self.passes.grid.args(i5=self.force_by)
        if len(self.program) > 0 and not ueq(t, self.force_time):  # (two stages of ETDRK4, and a step's end and the next one's start, have one time)
            self.program[0].value(col, t, 0, self.passes.one)
            self.taken(col, self.program[0].members, self.force)
            self.force_time = t
        if len(self.closure) > 0:
            var wide = self.members * pairs_of(self.axes * self.axes)
            col.word_cells[GradientLaid[Self.W]](wide * n, 8, g, StiffWords(a=self.passes.one, b=y))
            self.passes.turned(col, wide, True)
            if slot >= 0:
                col.word_cells[Laid[Self.W, 1]](2 * wide * n, 1, Self.Args(), StiffWords(a=self.slopes + 2 * word_bytes[Self.W]() * slot * wide * n, b=self.passes.one))
            self.closure[0].value(col, t, self.passes.one, self.stress)
        col.word_cells[Joined[Self.W]](lines * n, 2, Self.Args(n=n, i4=self.axes), StiffWords(a=self.passes.one, b=y))
        self.passes.turned(col, lines, True)
        if slot >= 0:
            col.word_cells[Laid[Self.W, 1]](self._velocity_words(), 1, Self.Args(), StiffWords(a=self.kept + word_bytes[Self.W]() * slot * self._velocity_words(), b=self.passes.one))
        col.word_cells[Products[Self.W]](made * n, 8, g, StiffWords(a=self.passes.other, b=self.passes.one))
        swap(self.passes.one, self.passes.other)
        if len(self.closure) > 0:
            col.word_cells[StressTaken[Self.W]](made * n, 8, g, StiffWords(a=self.passes.one, b=self.stress))
        self.passes.turned(col, made, False)
        col.word_cells[Momentum[Self.W]](self.members * n, 80, g, StiffWords(a=into, b=self.passes.one, c=self.force))

    def pulled(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Scalar[Self.W], lam: Int, into: Int, slot: Int) raises:
        var n = self.passes.grid.points
        var lines = self.members * pairs_of(self.axes)
        var made = self.members * pairs_of(products_of(self.axes))
        var g = self.passes.grid.args(i4=self.axes)
        if len(self.program) > 0:
            if self.program[0].gained != 0:
                self.taken_back(col, self.shared_bar(col, lam), self.program[0].members)
                self.program[0].pulled(col, t, 0, self.passes.one, 0)
        elif self.force_bar != 0:
            col.word_cells[Projected[True, Self.W]](self.members * n, 30, g, StiffWords(a=self.force_bar, b=lam))
        col.word_cells[Strained[Self.W]](made * n, 40, g, StiffWords(a=self.passes.one, b=lam))
        self.passes.turned(col, made, True)
        if len(self.closure) > 0:
            col.word_cells[StressBack[Self.W]](self.members * pairs_of(self.axes * self.axes) * n, 16, g, StiffWords(a=self.stress, b=self.passes.one))
        col.word_cells[Carried[Self.W]](lines * n, 16, g,
                           StiffWords(a=self.passes.other, b=self.kept + word_bytes[Self.W]() * slot * self._velocity_words(), c=self.passes.one))
        swap(self.passes.one, self.passes.other)
        self.passes.turned(col, lines, False)
        col.word_cells[Parted[Self.W]](self.members * self.axes * n, 16, g, StiffWords(a=into, b=self.passes.one))
        if len(self.closure) > 0:
            var wide = self.members * pairs_of(self.axes * self.axes)
            self.closure[0].pulled(col, t, self.slopes + 2 * word_bytes[Self.W]() * slot * wide * n, self.stress, self.passes.one)
            self.passes.turned(col, wide, False)
            col.word_cells[GradientBack[Self.W]](self.members * self.axes * n, 20, g, StiffWords(a=into, b=self.passes.one))


struct OfStream[DIVIDED: Bool, W: DType](StiffWordCell):
    """Both velocities a [members, 2, n] of the coefficients b [members, n]: i (k_y, -k_x) b, over |k|^2 where DIVIDED: then b is a vorticity. An item a
    member's mode."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var re = b[unsafe_offset=2 * u]
        var im = b[unsafe_offset=2 * u + 1]
        var kx = mode_wave(i, g, 0)
        var ky = mode_wave(i, g, 1)
        comptime if Self.DIVIDED:
            var square = _wave_square(i, g)
            kx = oq(kx, square) if ugt(square, unum[Self.E, 0.0]()) else unum[Self.E, 0.0]()
            ky = oq(ky, square) if ugt(square, unum[Self.E, 0.0]()) else unum[Self.E, 0.0]()
        var at = 2 * (2 * member * g.n + i)
        a[unsafe_offset=at] = uneg(om(ky, im))
        a[unsafe_offset=at + 1] = om(ky, re)
        a[unsafe_offset=at + 2 * g.n] = om(kx, im)
        a[unsafe_offset=at + 2 * g.n + 1] = uneg(om(kx, re))


struct Curl[DIVIDED: Bool, W: DType](StiffWordCell):
    """a [members, n] = i (k_x b_y - k_y b_x) of the velocities b [members, 2, n]: their vorticity; over |k|^2 where DIVIDED."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var at = 2 * (2 * member * g.n + i)
        var kx = mode_wave(i, g, 0)
        var ky = mode_wave(i, g, 1)
        comptime if Self.DIVIDED:
            var square = _wave_square(i, g)
            kx = oq(kx, square) if ugt(square, unum[Self.E, 0.0]()) else unum[Self.E, 0.0]()
            ky = oq(ky, square) if ugt(square, unum[Self.E, 0.0]()) else unum[Self.E, 0.0]()
        var re = os(om(kx, b[unsafe_offset=at + 2 * g.n]), om(ky, b[unsafe_offset=at]))
        var im = os(om(kx, b[unsafe_offset=at + 2 * g.n + 1]), om(ky, b[unsafe_offset=at + 1]))
        a[unsafe_offset=2 * u] = uneg(im)
        a[unsafe_offset=2 * u + 1] = re


struct Invariants[W: DType](StiffWordCell):
    """A mode's part in the energy and in the enstrophy, a [members, 2, n] of the velocities b [members, axes, n]: |u|^2 / 2 and |k|^2 |u|^2 / 2 over
    n^2, whose sums are the means over the box of |u|^2 / 2 and |curl u|^2 / 2. s3 = 1 / n."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var member = row // 2
        var sum = unum[Self.E, 0.0]()
        for r in range(g.i3):  # small-loop(the directions)
            var at = 2 * ((member * g.i3 + r) * g.n + i)
            var re = om(g.s3, b[unsafe_offset=at])
            var im = om(g.s3, b[unsafe_offset=at + 1])
            sum = ofma(re, re, ofma(im, im, sum))
        sum = om(unum[Self.E, 0.5](), sum)
        a[unsafe_offset=u] = sum if row % 2 == 0 else om(_wave_square(i, g), sum)


struct InvariantsBack[CURLED: Bool, W: DType](StiffWordCell):
    """a += s3 c_member b, [members, axes, n], with |k|^2 where CURLED: the gradient in the velocities b of the energies', or the enstrophies', c. s3 =
    1 / n."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var x = om(g.s3, c[unsafe_offset=row // g.i3])
        comptime if Self.CURLED:
            x = om(x, _wave_square(u - row * g.n, g))
        a[unsafe_offset=2 * u] = ofma(x, b[unsafe_offset=2 * u], a[unsafe_offset=2 * u])
        a[unsafe_offset=2 * u + 1] = ofma(x, b[unsafe_offset=2 * u + 1], a[unsafe_offset=2 * u + 1])


struct Picked[W: DType](StiffWordCell):
    """a [members] = number i0 of each member's i1 in b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = b[unsafe_offset=u * g.i1 + g.i0]


struct MembersAdded[W: DType](StiffWordCell):
    """a [i0] = the sum of b's i1 rows of i0 words, ascending: the gradient in what the members share."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var sum = unum[Self.E, 0.0]()
        for m in range(g.i1):  # small-loop(the members)
            sum = oa(sum, b[unsafe_offset=m * g.i0 + u])
        a[unsafe_offset=u] = sum
