# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE LATTICE BOLTZMANN METHOD ON NINE VELOCITIES (lane S15): pde.lattice_boltzmann and its transpose behind the C interface.

THE STEP (Y. H. Qian, D. d'Humieres and P. Lallemand, Europhys. Lett. 17 (1992) 479), in units of a cell and a step: the populations f_q of a cell come from the
cells they left, f_q(x) = g_q(x - c_q), and relax toward an equilibrium,
    g_q = f_q - w (f_q - E_q(r, u)) + S_q,   E_q = W_q r (1 + 3 c.u + 9 (c.u)^2 / 2 - 3 u.u / 2),   w = 1 / (3 nu + 1/2),
with r = sum f_q, r u = sum c_q f_q + F / 2 and the force's part S_q = (1 - w / 2) W_q (3 (c - u) + 9 (c.u) c) . F of Z. Guo, C. Zheng and B. Shi (Phys. Rev.
E 65 (2002) 046308). A wall half a cell outside sends a population back the way it came. The state is g, so a step is one launch: a cell
gathers, sums and relaxes. Mass is kept, and every collision adds F to the momentum.

THE TRANSPOSE. g depends on f directly, 1 - w, and through five numbers, r, the two sums of c f, w and F, whose derivatives flow/dual.mojo carries through
the same text; then each population's gradient goes back to the cell it left.

CARE, a step: one launch, nine reads and writes a cell; backward two. No wait. Before the steps one word comes home where densities are given: whether each is
above 0. State: none."""
from cde.request import Answers, joined, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_q, pk_s
from flow.box_poisson import BOX_CLOSED, BOX_PERIODIC, side_of, sides_word
from flow.dual import Dual
from flow.incompressible import MembersAdded
from flow.march import MarchStep, copied, marched, marched_back
from flow.mode_steps import rates_summed
from flow.request import (
    A_FIELD, A_FORCING, A_GRAD, A_GRAD_MORE, A_RATE, A_VELOCITY, Given, I_METHOD, I_WITH_RATE, above, answer_words, every_of, landed, lent_words, refuse_shape,
    steps_of,
)
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords

comptime LATTICE = 9


@always_inline
def way_x(q: Int) -> Int:
    """c_q along x: 0; 1, 0, -1, 0 of the four ways along the axes; 1, -1, -1, 1 of the four between."""
    if q == 1 or q == 5 or q == 8:
        return 1
    return -1 if q == 3 or q == 6 or q == 7 else 0


@always_inline
def way_y(q: Int) -> Int:
    if q == 2 or q == 5 or q == 6:
        return 1
    return -1 if q == 4 or q == 7 or q == 8 else 0


@always_inline
def way_back(q: Int) -> Int:
    """The opposite way."""
    if q == 0:
        return 0
    return 1 + (q + 1) % 4 if q < 5 else 5 + (q - 3) % 4


@always_inline
def way_weight(q: Int) -> Float32:
    if q == 0:
        return Float32(4.0 / 9.0)
    return Float32(1.0 / 9.0) if q < 5 else Float32(1.0 / 36.0)


@always_inline
def reached(i: Int, g: StiffArgs, x: Int, y: Int) -> Int:
    """The cell x and y further than cell i, -1 behind a wall. g: i1 and i2 the extents, i4 the sides."""
    var ny = g.i1
    var nx = g.i2
    var cy = i // nx + y
    var cx = i % nx + x
    if cy < 0 or cy >= ny:
        if side_of(g.i4, 1) == BOX_CLOSED:
            return -1
        cy = cy + ny if cy < 0 else cy - ny
    if cx < 0 or cx >= nx:
        if side_of(g.i4, 2) == BOX_CLOSED:
            return -1
        cx = cx + nx if cx < 0 else cx - nx
    return cy * nx + cx


@always_inline
def balanced[W: Int](q: Int, r: Dual[W], x: Dual[W], y: Dual[W]) -> Dual[W]:
    """E_q of the density r and the velocity (x, y)."""
    var along = x.scaled(Float32(way_x(q))).plus(y.scaled(Float32(way_y(q))))
    var square = x.times(x).plus(y.times(y)).scaled(Float32(1.5))
    var sum = along.scaled(Float32(3)).plus(along.times(along).scaled(Float32(4.5))).less(square).shifted(Float32(1))
    return r.times(sum).scaled(way_weight(q))


struct Cellful[W: Int](ImplicitlyCopyable, Movable):
    """What a cell's relaxation reads beside its populations: the density, the velocity, w and the force."""

    var r: Dual[Self.W]
    var x: Dual[Self.W]
    var y: Dual[Self.W]
    var w: Dual[Self.W]
    var fx: Dual[Self.W]
    var fy: Dual[Self.W]

    @always_inline
    def __init__(out self, r: Float32, jx: Float32, jy: Float32, w: Float32, fx: Float32, fy: Float32):
        """Derivatives 0 .. 5 are those in r, jx = sum c_x f, jy, w, fx and fy."""
        self.r = Dual[Self.W](r).seeded(0, Float32(1))
        self.w = Dual[Self.W](w).seeded(3, Float32(1))
        self.fx = Dual[Self.W](fx).seeded(4, Float32(1))
        self.fy = Dual[Self.W](fy).seeded(5, Float32(1))
        self.x = Dual[Self.W](jx).seeded(1, Float32(1)).plus(self.fx.scaled(Float32(0.5))).over(self.r)
        self.y = Dual[Self.W](jy).seeded(2, Float32(1)).plus(self.fy.scaled(Float32(0.5))).over(self.r)

    @always_inline
    def change(self, q: Int, f: Float32) -> Dual[Self.W]:
        """g_q - f_q."""
        var toward = balanced(q, self.r, self.x, self.y).less(Dual[Self.W](f)).times(self.w)
        var cx = Float32(way_x(q))
        var cy = Float32(way_y(q))
        var along = self.x.scaled(cx).plus(self.y.scaled(cy)).scaled(Float32(9))
        var px = along.scaled(cx).less(self.x.scaled(Float32(3))).shifted(pk_m(Float32(3), cx))
        var py = along.scaled(cy).less(self.y.scaled(Float32(3))).shifted(pk_m(Float32(3), cy))
        var push = px.times(self.fx).plus(py.times(self.fy)).scaled(way_weight(q))
        return toward.plus(push.times(self.w.scaled(Float32(-0.5)).shifted(Float32(1))))


@always_inline
def _gathered(src: FPtr, i: Int, g: StiffArgs, q: Int) -> Float32:
    """f_q of cell i out of a member's populations."""
    var behind = reached(i, g, -way_x(q), -way_y(q))
    return src[unsafe_offset=q * g.n + behind] if behind >= 0 else src[unsafe_offset=way_back(q) * g.n + i]


@always_inline
def _read[W: Int](src: FPtr, i: Int, g: StiffArgs, mut f: SIMD[DType.float32, 16], rate: Float32, force: FPtr) -> Cellful[W]:
    """A cell's populations and what they add up to; `force` its x part's word, the y part's n further."""
    var r = Float32(0)
    var jx = Float32(0)
    var jy = Float32(0)
    for q in range(LATTICE):  # small-loop(the nine ways)
        var x = _gathered(src, i, g, q)
        f[q] = x
        r = pk_a(r, x)
        jx = pk_fma(Float32(way_x(q)), x, jx)
        jy = pk_fma(Float32(way_y(q)), x, jy)
    var fx = Float32(0)
    var fy = Float32(0)
    if g.i5 != 0:
        fx = force[unsafe_offset=0]
        fy = force[unsafe_offset=g.n]
    return Cellful[W](r, jx, jy, relaxing(rate), fx, fy)


@always_inline
def relaxing(nu: Float32) -> Float32:
    """w."""
    return pk_q(Float32(1), pk_fma(Float32(3), nu, Float32(0.5)))


@always_inline
def _force_at(force: FPtr, g: StiffArgs, member: Int, i: Int) -> FPtr:
    """i5: 0 no force, 1 one for all, 2 one a member."""
    return force.unsafe_offset((2 * member * g.n if g.i5 == 2 else 0) + i)


struct Collided(StiffCell):
    """a, the state [members, 9, n] after a step from b; c the viscosities (i6 1: one a member), d the force."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var own = SIMD[DType.float32, 16](0.0)
        var cell = _read[0](b.unsafe_offset(LATTICE * member * g.n), i, g, own, c[unsafe_offset=member * g.i6], _force_at(d, g, member, i))
        for k in range(LATTICE):  # small-loop(the nine ways)
            a[unsafe_offset=(LATTICE * member + k) * g.n + i] = pk_a(own[k], cell.change(k, own[k]).v)


struct CollidedBack(StiffCell):
    """a [members, 9, n], the gradient in what a cell gathers, of the one in the state after the step, e; b the state before, c, d as `Collided`'s. f [members, 3, n]
    += those in w and in the force's two parts."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var own = SIMD[DType.float32, 16](0.0)
        var cell = _read[6](b.unsafe_offset(LATTICE * member * g.n), i, g, own, c[unsafe_offset=member * g.i6], _force_at(d, g, member, i))
        var lam = e.unsafe_offset(LATTICE * member * g.n + i)
        var sum = SIMD[DType.float32, 8](0.0)
        for k in range(LATTICE):  # small-loop(the nine ways)
            var made = cell.change(k, own[k])
            comptime for j in range(6):
                sum[j] = pk_fma(lam[unsafe_offset=k * g.n], made.d[j], sum[j])
        var stays = pk_s(Float32(1), cell.w.v)
        for k in range(LATTICE):  # small-loop(as above)
            var x = pk_fma(stays, lam[unsafe_offset=k * g.n], sum[0])
            x = pk_fma(Float32(way_x(k)), sum[1], x)
            a[unsafe_offset=(LATTICE * member + k) * g.n + i] = pk_fma(Float32(way_y(k)), sum[2], x)
        var gained = f.unsafe_offset(3 * member * g.n + i)
        for k in range(3):  # small-loop(w and the force)
            gained[unsafe_offset=k * g.n] = pk_a(gained[unsafe_offset=k * g.n], sum[3 + k])


struct Returned(StiffCell):
    """a [members, 9, n]: what was given to each population of b where it arrived goes to where it left."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var k = row % LATTICE
        var to = reached(i, g, way_x(k), way_y(k))
        a[unsafe_offset=u] = b[unsafe_offset=row * g.n + to] if to >= 0 else b[unsafe_offset=(row - k + way_back(k)) * g.n + i]


struct Begun(StiffCell):
    """a, the state of the velocities b [members, 2, n] and the densities c (i3 1: given, else 1): the equilibrium and half of the force d."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var v = b.unsafe_offset(2 * member * g.n + i)
        var r = Dual[0](c[unsafe_offset=u] if g.i3 == 1 else Float32(1))
        for k in range(LATTICE):  # small-loop(the nine ways)
            var made = balanced(k, r, Dual[0](v[unsafe_offset=0]), Dual[0](v[unsafe_offset=g.n])).v
            if g.i5 != 0:
                var push = _force_at(d, g, member, i)
                var along = pk_a(pk_m(Float32(way_x(k)), push[unsafe_offset=0]), pk_m(Float32(way_y(k)), push[unsafe_offset=g.n]))
                made = pk_fma(pk_m(Float32(1.5), way_weight(k)), along, made)
            a[unsafe_offset=(LATTICE * member + k) * g.n + i] = made


struct BegunBack(StiffCell):
    """The transpose: a [members, 2, n] the gradient in the velocities b, d [members, n] in the densities c, of the one in the state, e; f += in the force."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var v = b.unsafe_offset(2 * member * g.n + i)
        var r = Dual[3](c[unsafe_offset=u] if g.i3 == 1 else Float32(1)).seeded(0, Float32(1))
        var x = Dual[3](v[unsafe_offset=0]).seeded(1, Float32(1))
        var y = Dual[3](v[unsafe_offset=g.n]).seeded(2, Float32(1))
        var sum = SIMD[DType.float32, 8](0.0)
        for k in range(LATTICE):  # small-loop(the nine ways)
            var lam = e[unsafe_offset=(LATTICE * member + k) * g.n + i]
            var made = balanced(k, r, x, y)
            comptime for j in range(3):
                sum[j] = pk_fma(lam, made.d[j], sum[j])
            var push = pk_m(pk_m(Float32(1.5), way_weight(k)), lam)
            sum[3] = pk_fma(Float32(way_x(k)), push, sum[3])
            sum[4] = pk_fma(Float32(way_y(k)), push, sum[4])
        a[unsafe_offset=2 * member * g.n + i] = sum[1]
        a[unsafe_offset=(2 * member + 1) * g.n + i] = sum[2]
        d[unsafe_offset=u] = sum[0]
        var gained = f.unsafe_offset(3 * member * g.n + i)
        gained[unsafe_offset=g.n] = pk_a(gained[unsafe_offset=g.n], sum[3])
        gained[unsafe_offset=2 * g.n] = pk_a(gained[unsafe_offset=2 * g.n], sum[4])


struct Seen(StiffCell):
    """The densities c [members, n] and the velocities a [members, 2, n] of the state b: the momentum less half of the force d, over the density."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var seen = _seen(b, d, g, member, i)
        c[unsafe_offset=u] = seen[0]
        a[unsafe_offset=2 * member * g.n + i] = seen[1]
        a[unsafe_offset=(2 * member + 1) * g.n + i] = seen[2]


@always_inline
def _seen(b: FPtr, d: FPtr, g: StiffArgs, member: Int, i: Int) -> SIMD[DType.float32, 4]:
    """A cell's density and velocity."""
    var r = Float32(0)
    var jx = Float32(0)
    var jy = Float32(0)
    for k in range(LATTICE):  # small-loop(the nine ways)
        var x = b[unsafe_offset=(LATTICE * member + k) * g.n + i]
        r = pk_a(r, x)
        jx = pk_fma(Float32(way_x(k)), x, jx)
        jy = pk_fma(Float32(way_y(k)), x, jy)
    if g.i5 != 0:
        var push = _force_at(d, g, member, i)
        jx = pk_fma(Float32(-0.5), push[unsafe_offset=0], jx)
        jy = pk_fma(Float32(-0.5), push[unsafe_offset=g.n], jy)
    return SIMD[DType.float32, 4](r, pk_q(jx, r), pk_q(jy, r), Float32(0))


struct SeenBack(StiffCell):
    """a [members, 9, n], the gradient in the state b of those in its velocities, c (i3's bit 1: given), and densities, e (bit 2: given); d the force; f += in
    the force."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var seen = _seen(b, d, g, member, i)
        var bx = Float32(0)
        var by = Float32(0)
        if (g.i3 & 1) != 0:
            bx = pk_q(c[unsafe_offset=2 * member * g.n + i], seen[0])
            by = pk_q(c[unsafe_offset=(2 * member + 1) * g.n + i], seen[0])
        var first = e[unsafe_offset=u] if (g.i3 & 2) != 0 else Float32(0)
        first = pk_fma(-seen[1], bx, pk_fma(-seen[2], by, first))
        for k in range(LATTICE):  # small-loop(the nine ways)
            a[unsafe_offset=(LATTICE * member + k) * g.n + i] = pk_fma(Float32(way_x(k)), bx, pk_fma(Float32(way_y(k)), by, first))
        var gained = f.unsafe_offset(3 * member * g.n + i)
        gained[unsafe_offset=g.n] = pk_fma(Float32(-0.5), bx, gained[unsafe_offset=g.n])
        gained[unsafe_offset=2 * g.n] = pk_fma(Float32(-0.5), by, gained[unsafe_offset=2 * g.n])


struct Slowed(StiffCell):
    """a = dw / dnu times b, the gradient in w: -3 w^2, at the viscosity c."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var x = relaxing(c[unsafe_offset=u])
        a[unsafe_offset=u] = pk_m(pk_m(Float32(-3), pk_m(x, x)), b[unsafe_offset=u])


struct Row[COUNT: Int](StiffCell):
    """a [members, i4, n] = rows i3 .. i3 + i4 - 1 of each member's COUNT in b."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var member = row // g.i4
        a[unsafe_offset=u] = b[unsafe_offset=(Self.COUNT * member + g.i3 + row - member * g.i4) * g.n + u - row * g.n]


struct LatticeCall(Movable):
    var where: String
    var field: Given
    var rate: Given
    var force: Given
    var density: Given
    var lead: List[Int]
    var box: List[Int]
    var members: Int
    var g: StiffArgs
    var steps: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, where: String) raises:
        self.where = where.copy()
        self.field = Given(a, q, A_FIELD)
        self.rate = Given(a, q, A_RATE)
        self.force = Given(a, q, A_FORCING)
        self.density = Given(a, q, A_VELOCITY)
        var rank = len(self.field.shape)
        if rank < 3 or self.field.shape[rank - 3] != 2 or self.field.shape[rank - 2] < 2 or self.field.shape[rank - 1] < 2:
            refuse_shape(self.field, "velocity0", "the shape (..., 2, ny, nx), two cells or more an axis", where)
        self.lead = lead_of(self.field.shape, 3)
        self.members = f5_count(self.lead)
        if self.members < 1:
            refuse_shape(self.field, "velocity0", "a member or more", where)
        self.box = [self.field.shape[rank - 2], self.field.shape[rank - 1]]
        if self.rate.count != 1 and not same_shape(self.rate.shape, self.lead):
            refuse_shape(self.rate, "viscosity", "one number, or the axes of the batch", where)
        if self.density.address != 0 and not same_shape(self.density.shape, joined(self.lead, self.box)):
            refuse_shape(self.density, "density0", "the shape (..., ny, nx)", where)
        if self.force.address != 0 and not same_shape(self.force.shape, self.field.shape) and not same_shape(self.force.shape, joined([2], self.box)):
            refuse_shape(self.force, "forcing", "the shape of one member's velocity0, or of all of them", where)
        var form = q[unsafe_offset=I_METHOD]  # as navier_stokes_walls'
        var kinds: List[Int] = [BOX_PERIODIC if form == 2 else BOX_CLOSED, BOX_CLOSED if form == 0 else BOX_PERIODIC]
        var by = 0
        if self.force.address != 0:
            by = 2 if self.force.count == self.field.count else 1
        self.g = StiffArgs(n=self.box[0] * self.box[1], i0=1, i1=self.box[0], i2=self.box[1], i4=sides_word(kinds), i5=by, i6=1 if self.rate.count > 1 else 0)
        self.steps = steps_of(q, where)
        self.field.checked("velocity0", where, True)
        self.rate.checked("viscosity", where, False)
        if self.density.address != 0:
            self.density.checked("density0", where, False)
        if self.force.address != 0:
            self.force.checked("forcing", where, True)

    def there(self) -> Bool:
        return self.field.there or self.rate.there or self.force.there or self.density.there

    def density_shape(self) -> List[Int]:
        return joined(self.lead, self.box)


struct LatticeSteps[DEVICE: Bool](MarchStep, Movable):
    comptime ON_DEVICE = Self.DEVICE

    var g: StiffArgs
    var members: Int
    var start: Int  # the velocities and the densities given
    var density: Int
    var rate: Int
    var force: Int
    var bars: Int  # what a cell's gathered populations are given
    var gained: Int  # [members, 3, n]: in w and in the force

    def __init__(out self, mut col: StiffColumn[Self.ON_DEVICE], call: LatticeCall, pulls: Bool) raises:
        self.g = call.g
        self.members = call.members
        self.start = lent_words(col, call.field)
        self.density = lent_words(col, call.density) if call.density.address != 0 else 0
        self.rate = lent_words(col, call.rate)
        self.force = lent_words(col, call.force) if call.force.address != 0 else 0
        var cells = call.members * call.g.n
        if self.density != 0:
            above(col, self.density, 1, cells, 0, 0, "density0", call.where)
        self.bars = col.rent(LATTICE * cells) if pulls else 0
        self.gained = col.rent(3 * cells, True) if pulls else 0

    def cells(self) -> Int:
        return self.members * self.g.n

    def words(self) -> Int:
        return LATTICE * self.members * self.g.n

    def _with(self, i3: Int) -> StiffArgs:
        var g = self.g
        g.i3 = i3
        return g

    def begun(self, mut col: StiffColumn[Self.ON_DEVICE], into: Int) raises:
        col.cells[Begun](self.cells(), 200, self._with(1 if self.density != 0 else 0), StiffWords(a=into, b=self.start, c=self.density, d=self.force))

    def step(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, new: Int) raises:
        col.cells[Collided](self.cells(), 500, self.g, StiffWords(a=new, b=y, c=self.rate, d=self.force))

    def step_back(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, lam: Int) raises:
        col.cells[CollidedBack](self.cells(), 3000, self.g, StiffWords(a=self.bars, b=y, c=self.rate, d=self.force, e=lam, f=self.gained))
        col.cells[Returned](self.words(), 4, self.g, StiffWords(a=lam, b=self.bars))


def lattice_boltzmann[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    var call = LatticeCall(a, q, String("mojolearn.pde.lattice_boltzmann"))
    var col = StiffColumn[DEVICE]()
    var there = call.there()
    var answers = Answers(there)
    var velocity = answers.place("velocity", call.field.shape)
    var density = answers.place("density", call.density_shape())
    var run = LatticeSteps[DEVICE](col, call, False)
    var y = col.rent(run.words())
    var other = col.rent(run.words())
    run.begun(col, y)
    var last = marched(run, col, 0, call.steps, y, other)
    var velocity_words = answer_words(col, velocity, call.field.count, there)
    var density_words = answer_words(col, density, run.cells(), there)
    col.cells[Seen](run.cells(), 40, call.g, StiffWords(a=velocity_words, b=last, c=density_words, d=run.force))
    landed(col, velocity_words, velocity, call.field.count, there)
    landed(col, density_words, density, run.cells(), there)
    col.wait()
    answers.mint(result)
    col.close()


def lattice_boltzmann_vjp[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """The steps again and the transpose of each."""
    var call = LatticeCall(a, q, String("mojolearn.pde.lattice_boltzmann_vjp"))
    var by_velocity = Given(a, q, A_GRAD)
    var by_density = Given(a, q, A_GRAD_MORE)
    if by_velocity.address == 0 and by_density.address == 0:
        raise Error("TypeError: " + call.where + ": give grad_velocity or grad_density, or both")
    if by_velocity.address != 0 and not same_shape(by_velocity.shape, call.field.shape):
        refuse_shape(by_velocity, "grad_velocity", "the shape of velocity0", call.where)
    if by_density.address != 0 and not same_shape(by_density.shape, call.density_shape()):
        refuse_shape(by_density, "grad_density", "the shape of the density answered", call.where)
    var every = every_of(q, call.where)
    var with_rate = q[unsafe_offset=I_WITH_RATE] != 0
    var col = StiffColumn[DEVICE]()
    var there = call.there() or by_velocity.there or by_density.there
    var answers = Answers(there)
    var count = call.field.count
    var n = call.g.n
    var m = call.members
    var field_at = answers.place("grad_velocity0", call.field.shape)
    var rate_at = answers.place("grad_viscosity", call.rate.shape) if with_rate else 0
    var force_at = answers.place("grad_forcing", call.force.shape) if call.force.address != 0 else 0
    var density_at = answers.place("grad_density0", call.density.shape) if call.density.address != 0 else 0
    var run = LatticeSteps[DEVICE](col, call, True)
    var y = col.rent(run.words())
    var other = col.rent(run.words())
    var lam = col.rent(run.words())
    # the last state, whose velocity is a quotient: the steps once more, before those with the transposes
    run.begun(col, y)
    var last = marched(run, col, 0, call.steps, y, other)
    var given = (1 if by_velocity.address != 0 else 0) + (2 if by_density.address != 0 else 0)
    var velocity_bar = lent_words(col, by_velocity) if by_velocity.address != 0 else 0
    var density_bar = lent_words(col, by_density) if by_density.address != 0 else 0
    col.cells[SeenBack](m * n, 60, run._with(given), StiffWords(a=lam, b=last, c=velocity_bar, d=run.force, e=density_bar, f=run.gained))
    run.begun(col, y)
    marched_back(run, col, call.steps, every, y, other, lam)
    var field_words = answer_words(col, field_at, count, there)
    var density_words = answer_words(col, density_at, m * n, there) if density_at != 0 else col.rent(m * n)
    col.cells[BegunBack](m * n, 400, run._with(1 if run.density != 0 else 0),
                         StiffWords(a=field_words, b=run.start, c=run.density, d=density_words, e=lam, f=run.gained))
    landed(col, field_words, field_at, count, there)
    if density_at != 0:
        landed(col, density_words, density_at, m * n, there)
    if with_rate:
        var terms = col.rent(m * n)
        col.cells[Row[3]](m * n, 1, StiffArgs(n=n, i3=0, i4=1), StiffWords(a=terms, b=run.gained))
        var of_w = col.rent(call.rate.count)
        rates_summed(col, terms, m, 1, n, call.g.i6 != 0, False, Float32(1), of_w)
        var rate_words = answer_words(col, rate_at, call.rate.count, there)
        col.cells[Slowed](call.rate.count, 8, StiffArgs(), StiffWords(a=rate_words, b=of_w, c=run.rate))
        landed(col, rate_words, rate_at, call.rate.count, there)
    if force_at != 0:
        var each = col.rent(count)
        col.cells[Row[3]](count, 1, StiffArgs(n=n, i3=1, i4=2), StiffWords(a=each, b=run.gained))
        var force_words = answer_words(col, force_at, call.force.count, there)
        if call.g.i5 == 2:
            copied(col, force_words, each, count)
        else:
            col.cells[MembersAdded](call.force.count, m, StiffArgs(i0=call.force.count, i1=m), StiffWords(a=force_words, b=each))
        landed(col, force_words, force_at, call.force.count, there)
    col.wait()
    answers.mint(result)
    col.close()
