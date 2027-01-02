# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""INCOMPRESSIBLE FLOW BETWEEN WALLS (lane S15), two axes or three: pde.navier_stokes_walls and its transpose behind the C interface.

THE GRID is the staggered one of F. H. Harlow and J. E. Welch (Phys. Fluids 8 (1965) 2182): the pressure in the middle of a cell, the velocity's part along x on
its faces across x, and so on. Place i of part c is the face of cell i on its lower side along c, so an array holds as many faces as cells: the
walls' lower face stands at 0, where the velocity is 0, and the upper one is not stored.

A STEP is A. J. Chorin's (Math. Comp. 22 (1968) 745), of first order in dt:
    u* = u + dt (-div(u u) + nu lap u + f),   lap phi = div u*,   u+ = u* - grad phi,   p = phi / dt,
with central differences; u u at the edges between faces by the means of the two beside it. Along a wall the velocity outside is twice the wall's less
the one inside. phi is found outright (flow/box_poisson.mojo, closed sides where there are walls), for the matrix div grad of these very differences:
what leaves a cell after a step is rounding.

THE TRANSPOSE. The projection is its own. With lambda the projected gradient, the products' is a sum over the edges: the edge below face i along d of part
c, where the product is A B with A the mean of part d and B that of part c, carries
    S = (lambda_c[i] - lambda_c[i - d]) / h_d + (lambda_d[i] - lambda_d[i - c]) / h_c,
so part c gets dt A S / 2 from the two edges it is beside, along every d; in a cell's middle, where the product is the square of a mean e, e times the
difference of lambda_c over the cell from the two cells it is beside. Diffusion is its own transpose, the walls at rest. A wall's velocity V_c enters u* of the faces beside
it as 2 dt nu V_c / h_d^2 and nowhere else, so its gradient is the sum over them, the members and the steps of 2 dt nu / h_d^2 times lambda_c: made once, at the end,
out of what a forcing is given (`walls_gradient`).

THE STEP'S LENGTH HAS NO GRADIENT, here as in the unit's other schemes: dt belongs to the scheme and not to the flow. How the answer moves with it is the scheme's error, which a
fit would make larger or smaller at will, and, at a fixed number of steps, the flow's own rate of change, the equation's right side.

CARE, a step: two launches, the divergence, the solve (four launches and two passes an axis) and the difference. The passes' work buffers are flow/transform.mojo's
note WHAT A PASS LEAVES BEHIND. Every number is a word W (pkpd/width_steps.mojo), chosen once a call. State: none."""
from cde.request import joined, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from core.width_words import uneg, unum
from flow.box_poisson import BOX_CLOSED, BOX_PERIODIC, BoxPoisson, neighbour_of, side_of, sides_word
from flow.incompressible import MembersAdded
from flow.march import MarchStep, copied, marched, marched_back
from flow.mode_steps import RowSums, rates_summed
from flow.request import (
    A_FIELD, A_FORCING, A_GRAD, A_GRAD_MORE, A_RATE, A_VELOCITY, F_DT, FlowAnswers, Given, I_METHOD, I_WITH_RATE, answer_words, axes_of, every_of, landed, lengths,
    lent_words, positive, refuse_shape, steps_of,
)
from flow.transform import FlowGrid
from pde.pde_body import pde_coord, pde_pick
from pkpd.width_steps import WPtr, oa, ofma, om, os, oword
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords, word_bytes


@always_inline
def on_wall[W: DType, //](i: Int, g: StiffArgsOf[W], c: Int) -> Bool:
    """Whether face i of part c lies in a wall."""
    return side_of(g.i4, 2 - c) != BOX_PERIODIC and pde_coord(i, g.i1, g.i2, 2 - c) == 0


@always_inline
def _over[W: DType, //](g: StiffArgsOf[W], d: Int) -> Scalar[W]:
    """1 / h along direction d."""
    return pde_pick(2 - d, g.s0, g.s1, g.s2)


@always_inline
def _mean[W: DType, //](x: Scalar[W], y: Scalar[W]) -> Scalar[W]:
    return om(unum[W, 0.5](), oa(x, y))


@always_inline
def _edge_low[W: DType, //](i: Int, g: StiffArgsOf[W], c: Int, d: Int) -> Int:
    """The cell before i along d where the edge below face i along d is inside the box, -1 where it lies in a wall across c or d."""
    if on_wall(i, g, c):
        return -1
    return max(neighbour_of(i, g, 2 - d, False), -1)


@always_inline
def _edge_product[W: DType, //](v: WPtr[W], i: Int, g: StiffArgsOf[W], c: Int, d: Int) -> Scalar[W]:
    """u_c u_d on the edge below face i of part c along d, d another direction."""
    var low = _edge_low(i, g, c, d)
    if low < 0:
        return unum[W, 0.0]()
    var before = neighbour_of(i, g, 2 - c, False)
    return om(_mean(v[unsafe_offset=d * g.n + i], v[unsafe_offset=d * g.n + before]), _mean(v[unsafe_offset=c * g.n + i], v[unsafe_offset=c * g.n + low]))


@always_inline
def _curvature[W: DType, //](v: WPtr[W], i: Int, g: StiffArgsOf[W], c: Int, walls: WPtr[W], moving: Bool) -> Scalar[W]:
    """lap u_c at face i, which is in no wall. `walls` [directions, 2 ends, parts] the walls' velocities, read where `moving`."""
    var here = v[unsafe_offset=c * g.n + i]
    var sum = unum[W, 0.0]()
    for d in range(g.i3):  # small-loop(the directions)
        var beside = unum[W, 0.0]()
        for end in range(2):  # small-loop(the two sides)
            var j = neighbour_of(i, g, 2 - d, end == 1)
            var x = unum[W, 0.0]()
            if j >= 0:
                x = v[unsafe_offset=c * g.n + j]
            elif d != c:
                x = uneg(here)
                if moving:
                    x = ofma(unum[W, 2.0](), walls[unsafe_offset=(2 * d + end) * g.i3 + c], x)
            beside = oa(beside, x)
        var over = _over(g, d)
        sum = ofma(om(over, over), ofma(unum[W, -2.0](), here, beside), sum)
    return sum


struct Pushed[W: DType](StiffWordCell):
    """a = u* [members, i3 parts, n] of the velocities b: c the viscosities, d the walls' velocities (i6 1: given), e the forcing; i5 1: a viscosity a member,
    with 2 a forcing for all, or with 4 one a member; s3 dt."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var member = row // g.i3
        var own = row - member * g.i3
        if on_wall(i, g, own):
            a[unsafe_offset=u] = unum[Self.E, 0.0]()
            return
        var v = b.unsafe_offset(member * g.i3 * g.n)
        var rate = om(c[unsafe_offset=member * (g.i5 & 1)], _curvature(v, i, g, own, d, g.i6 != 0))
        for r in range(g.i3):  # small-loop(the directions)
            var high = neighbour_of(i, g, 2 - r, True)
            var leaves = unum[Self.E, 0.0]()
            var enters = unum[Self.E, 0.0]()
            if r == own:
                var here = v[unsafe_offset=own * g.n + i]
                var low = neighbour_of(i, g, 2 - r, False)
                var x = _mean(v[unsafe_offset=own * g.n + low], here)
                var y = _mean(here, v[unsafe_offset=own * g.n + high] if high >= 0 else unum[Self.E, 0.0]())
                enters = om(x, x)
                leaves = om(y, y)
            else:
                enters = _edge_product(v, i, g, own, r)
                if high >= 0:
                    leaves = _edge_product(v, high, g, own, r)
            rate = ofma(os(enters, leaves), _over(g, r), rate)
        if g.i5 >= 2:  # a forcing: 2 one for all, 4 one a member
            rate = oa(rate, e[unsafe_offset=(u if g.i5 >= 4 else own * g.n + i)])
        a[unsafe_offset=u] = ofma(g.s3, rate, v[unsafe_offset=own * g.n + i])


struct Inside[W: DType](StiffWordCell):
    """a = the velocities b, 0 in the walls."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        a[unsafe_offset=u] = unum[Self.E, 0.0]() if on_wall(u - row * g.n, g, row % g.i3) else b[unsafe_offset=u]


struct Outflow[W: DType](StiffWordCell):
    """a [members, n] = -div of the velocities b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var member = u // g.n
        var i = u - member * g.n
        var v = b.unsafe_offset(member * g.i3 * g.n)
        var sum = unum[Self.E, 0.0]()
        for r in range(g.i3):  # small-loop(the directions)
            var high = neighbour_of(i, g, 2 - r, True)
            var beyond = v[unsafe_offset=r * g.n + high] if high >= 0 else unum[Self.E, 0.0]()
            sum = ofma(os(v[unsafe_offset=r * g.n + i], beyond), _over(g, r), sum)
        a[unsafe_offset=u] = sum


struct Graded[W: DType](StiffWordCell):
    """a [members, i3 parts, n] = b - s3 grad c, c [members, n]; 0 in the walls."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var member = row // g.i3
        var own = row - member * g.i3
        if on_wall(i, g, own):
            a[unsafe_offset=u] = unum[Self.E, 0.0]()
            return
        var phi = c.unsafe_offset(member * g.n)
        var rise = om(os(phi[unsafe_offset=i], phi[unsafe_offset=neighbour_of(i, g, 2 - own, False)]), _over(g, own))
        a[unsafe_offset=u] = ofma(uneg(g.s3), rise, b[unsafe_offset=u])


@always_inline
def _edge_pull[W: DType, //](v: WPtr[W], l: WPtr[W], i: Int, g: StiffArgsOf[W], c: Int, d: Int) -> Scalar[W]:
    """A S / 2 of the edge below face i of part c along d (module note)."""
    var low = _edge_low(i, g, c, d)
    if low < 0:
        return unum[W, 0.0]()
    var before = neighbour_of(i, g, 2 - c, False)
    var s = om(os(l[unsafe_offset=c * g.n + i], l[unsafe_offset=c * g.n + low]), _over(g, d))
    s = ofma(os(l[unsafe_offset=d * g.n + i], l[unsafe_offset=d * g.n + before]), _over(g, c), s)
    return om(unum[W, 0.5](), om(_mean(v[unsafe_offset=d * g.n + i], v[unsafe_offset=d * g.n + before]), s))


struct PushedBack[W: DType](StiffWordCell):
    """a, the gradient in the velocities b of the one in u*, d, which is 0 in the walls; c the viscosities, i5 apart; s3 dt."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var member = row // g.i3
        var own = row - member * g.i3
        if on_wall(i, g, own):
            a[unsafe_offset=u] = unum[Self.E, 0.0]()
            return
        var v = b.unsafe_offset(member * g.i3 * g.n)
        var l = d.unsafe_offset(member * g.i3 * g.n)
        var sum = om(c[unsafe_offset=member * (g.i5 & 1)], _curvature(l, i, g, own, e, False))
        for r in range(g.i3):  # small-loop(the directions)
            var high = neighbour_of(i, g, 2 - r, True)
            if r == own:
                var low = neighbour_of(i, g, 2 - r, False)
                var here = v[unsafe_offset=own * g.n + i]
                var bar = l[unsafe_offset=own * g.n + i]
                var x = om(_mean(v[unsafe_offset=own * g.n + low], here), os(bar, l[unsafe_offset=own * g.n + low]))
                var y = om(_mean(here, v[unsafe_offset=own * g.n + high] if high >= 0 else unum[Self.E, 0.0]()),
                             os(l[unsafe_offset=own * g.n + high] if high >= 0 else unum[Self.E, 0.0](), bar))
                sum = ofma(oa(x, y), _over(g, r), sum)
            else:
                sum = oa(sum, _edge_pull(v, l, i, g, own, r))
                if high >= 0:
                    sum = oa(sum, _edge_pull(v, l, high, g, own, r))
        a[unsafe_offset=u] = ofma(g.s3, sum, l[unsafe_offset=own * g.n + i])


struct Spread[W: DType](StiffWordCell):
    """a += d lap(b), the walls' velocities in e (i6 1: given): each face's part in the gradient in the viscosity, over dt."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var i = u - row * g.n
        var member = row // g.i3
        var own = row - member * g.i3
        if not on_wall(i, g, own):
            a[unsafe_offset=u] = ofma(d[unsafe_offset=u], _curvature(b.unsafe_offset(member * g.i3 * g.n), i, g, own, e, g.i6 != 0), a[unsafe_offset=u])


struct WallPart[W: DType](StiffWordCell):
    """a [i3 parts, members, n], what the faces beside the wall i6 = 2 d + end give the gradient in its velocity: 2 nu / h_d^2 times b, dt times the sum over the steps
    of the gradient in u*; 0 for the part across the wall. c the viscosities; i5 twice the members, and 1 where each has its own."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var wide = (g.i5 // 2) * g.n
        var own = u // wide
        var at = u - own * wide
        var member = at // g.n
        var i = at - member * g.n
        var across = g.i6 // 2
        var made = unum[Self.E, 0.0]()
        if across != own and not on_wall(i, g, own) and neighbour_of(i, g, 2 - across, g.i6 % 2 == 1) < 0:
            var over = _over(g, across)
            var weight = om(om(unum[Self.E, 2.0](), c[unsafe_offset=member * (g.i5 % 2)]), om(over, over))
            made = om(weight, b[unsafe_offset=(member * g.i3 + own) * g.n + i])
        a[unsafe_offset=u] = made


struct Weighed[W: DType](StiffWordCell):
    """a += s3 b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = ofma(g.s3, b[unsafe_offset=u], a[unsafe_offset=u])


struct Scaled[W: DType](StiffWordCell):
    """a = s3 b."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        a[unsafe_offset=u] = om(g.s3, b[unsafe_offset=u])


struct WallCall[W: DType](Movable):
    """A call read and checked: what both directions share."""

    var where: String
    var axes: Int
    var field: Given[Self.W]
    var rate: Given[Self.W]
    var force: Given[Self.W]
    var walls: Given[Self.W]
    var lead: List[Int]
    var members: Int
    var box: List[Int]
    var grid: FlowGrid[Self.W]
    var over: SIMD[Self.W, 4]
    var sides: Int
    var dt: Float64
    var steps: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.where = where.copy()
        self.axes = axes_of(q, where)
        if self.axes < 2:
            raise Error("ValueError: " + where + ": a flow without divergence on one axis does not move: grid_axes must be 2 or 3")
        self.field = Given[Self.W](a, q, A_FIELD)
        self.rate = Given[Self.W](a, q, A_RATE)
        self.force = Given[Self.W](a, q, A_FORCING)
        self.walls = Given[Self.W](a, q, A_VELOCITY)
        var rank = len(self.field.shape)
        if rank < self.axes + 1 or self.field.shape[rank - self.axes - 1] != self.axes:
            refuse_shape(self.field, "velocity0", String("the shape (..., ") + String(self.axes) + ", grid), a part of the velocity an axis", where)
        self.lead = lead_of(self.field.shape, self.axes + 1)
        self.members = f5_count(self.lead)
        self.box = List[Int]()
        for k in range(rank - self.axes, rank):  # small-loop(the axes)
            if self.field.shape[k] < 2:
                refuse_shape(self.field, "velocity0", "two cells or more an axis", where)
            self.box.append(self.field.shape[k])
        if self.members < 1:
            refuse_shape(self.field, "velocity0", "a member or more", where)
        var side = lengths[Self.W](a, q, f, self.axes, where)
        self.grid = FlowGrid[Self.W](self.box, side)
        self.over = SIMD[Self.W, 4](unum[Self.W, 1.0]())
        for k in range(self.axes):  # small-loop(the axes)
            self.over[3 - self.axes + k] = oword[Self.W](Float64(self.box[k]) / side[k])
        # 0: walls on every side; 1: a channel, x periodic; 2: periodic
        var form = q[unsafe_offset=I_METHOD]
        var kinds = List[Int](length=self.axes, fill=BOX_PERIODIC if form == 2 else BOX_CLOSED)
        if form == 1:
            kinds[self.axes - 1] = BOX_PERIODIC
        self.sides = sides_word(kinds)
        if self.rate.count != 1 and not same_shape(self.rate.shape, self.lead):
            refuse_shape(self.rate, "viscosity", "one number, or the axes of the batch", where)
        if self.force.address != 0 and not same_shape(self.force.shape, self.field.shape) and not same_shape(self.force.shape, joined([self.axes], self.box)):
            refuse_shape(self.force, "forcing", "the shape of one member's velocity0, or of all of them", where)
        if self.walls.address != 0:
            if not same_shape(self.walls.shape, [self.axes, 2, self.axes]):
                refuse_shape(self.walls, "wall_velocity", "the shape (grid_axes, 2, grid_axes)", where)
            self.walls.checked("wall_velocity", where, True)
        self.dt = positive[Self.W](f[unsafe_offset=F_DT], "dt", where)
        self.steps = steps_of(q, where)
        self.field.checked("velocity0", where, True)
        self.rate.checked("viscosity", where, False)
        if self.force.address != 0:
            self.force.checked("forcing", where, True)

    def by_member(self) -> Int:
        return 1 if self.rate.count > 1 else 0

    def each_force(self) -> Bool:
        return self.force.count == self.field.count

    def there(self) -> Bool:
        return self.field.there or self.rate.there or self.force.there or self.walls.there


struct WallSteps[DEVICE: Bool, W: DType](MarchStep, Movable):
    comptime ON_DEVICE = Self.DEVICE
    comptime E = Self.W

    var box: BoxPoisson[Self.ON_DEVICE, Self.W]
    var g: StiffArgsOf[Self.W]
    var count: Int  # words of a state
    var members: Int
    var dt: Float64
    var steps: Int
    var rate: Int
    var walls: Int
    var force: Int
    var star: Int
    var outflow: Int
    var phi: Int
    var force_bar: Int  # the gradients gained a step: in a forcing, which the walls' is made of too; 0: not asked
    var rate_bar: Int
    var pressure_bar: Int  # the gradient in the last step's pressure; 0: none

    def __init__(out self, mut col: StiffColumn[Self.ON_DEVICE], call: WallCall[Self.W], forces: Bool, rates: Bool) raises:
        self.box = BoxPoisson[Self.ON_DEVICE, Self.W](col, call.grid, call.sides, call.over, call.members)
        self.members = call.members
        self.count = call.field.count
        self.dt = call.dt
        self.steps = call.steps
        self.rate = lent_words(col, call.rate)
        self.walls = lent_words(col, call.walls) if call.walls.address != 0 else 0
        self.force = lent_words(col, call.force) if call.force.address != 0 else 0
        self.g = self.box.g
        self.g.i5 = call.by_member()
        if self.force != 0:
            self.g.i5 += 4 if call.each_force() else 2
        self.g.i6 = 1 if self.walls != 0 else 0
        self.g.s3 = oword[Self.W](call.dt)
        self.star = col.room[Self.W](self.count)
        self.outflow = col.room[Self.W](call.members * call.grid.points)
        self.phi = col.room[Self.W](call.members * call.grid.points)
        self.force_bar = col.room[Self.W](self.count, True) if forces else 0
        self.rate_bar = col.room[Self.W](self.count, True) if rates else 0
        self.pressure_bar = 0

    def words(self) -> Int:
        return self.count

    def _graded(self, mut col: StiffColumn[Self.ON_DEVICE], src: Int, phi: Int, scale: Scalar[Self.W], into: Int) raises:
        var g = self.g
        g.s3 = scale
        col.word_cells[Graded[Self.W]](self.count, 8, g, StiffWords(a=into, b=src, c=phi))

    def projected(mut self, mut col: StiffColumn[Self.ON_DEVICE], src: Int, into: Int) raises:
        """into = src without the part that has a divergence, 0 in the walls; phi is left. The two may be one array."""
        col.word_cells[Inside[Self.W]](self.count, 2, self.g, StiffWords(a=into, b=src))
        self._freed(col, into, into)

    def _freed(mut self, mut col: StiffColumn[Self.ON_DEVICE], src: Int, into: Int) raises:
        """`projected` of a velocity that is 0 in the walls."""
        col.word_cells[Outflow[Self.W]](self.members * self.g.n, 12, self.g, StiffWords(a=self.outflow, b=src))
        self.box.solved(col, self.outflow, self.phi)
        self._graded(col, src, self.phi, unum[Self.W, 1.0](), into)

    def step(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, new: Int) raises:
        col.word_cells[Pushed[Self.W]](self.count, 80, self.g, StiffWords(a=self.star, b=y, c=self.rate, d=self.walls, e=self.force))
        self._freed(col, self.star, new)

    def step_back(mut self, mut col: StiffColumn[Self.ON_DEVICE], step: Int, y: Int, lam: Int) raises:
        self.projected(col, lam, self.star)
        if self.pressure_bar != 0 and step == self.steps - 1:
            # p = -(-lap)^-1 div u* / dt, whose transpose is grad (-lap)^-1 / dt
            self.box.solved(col, self.pressure_bar, self.phi)
            self._graded(col, self.star, self.phi, oword[Self.W](-1.0 / self.dt), self.star)
        if self.force_bar != 0:
            col.word_cells[Weighed[Self.W]](self.count, 1, self.g, StiffWords(a=self.force_bar, b=self.star))
        if self.rate_bar != 0:
            col.word_cells[Spread[Self.W]](self.count, 30, self.g, StiffWords(a=self.rate_bar, b=y, d=self.star, e=self.walls))
        col.word_cells[PushedBack[Self.W]](self.count, 100, self.g, StiffWords(a=lam, b=y, c=self.rate, d=self.star))

    def walls_gradient(self, mut col: StiffColumn[Self.ON_DEVICE], into: Int) raises:
        """That in the walls' velocities [directions, 2, parts], after the steps backward, out of `force_bar`. Once a call."""
        var axes = self.g.i3
        var wide = self.members * self.g.n
        var terms = col.room[Self.W](axes * wide)
        var sums = RowSums[Self.W](col, axes, wide)
        var g = self.g
        g.i5 = 2 * self.members + (self.g.i5 & 1)
        for wall in range(2 * axes):  # driver-loop: over the walls
            g.i6 = wall
            col.word_cells[WallPart[Self.W]](axes * wide, 12, g, StiffWords(a=terms, b=self.force_bar, c=self.rate))
            copied[Self.W](col, into + word_bytes[Self.W]() * wall * axes, sums.of(col, terms), axes)


def navier_stokes_walls[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = WallCall[W](a, q, f, String("mojolearn.pde.navier_stokes_walls"))
    var col = StiffColumn[DEVICE]()
    var there = call.there()
    var answers = FlowAnswers[W](there)
    var cells = call.members * call.grid.points
    var velocity = answers.place("velocity", call.field.shape)
    var pressure = answers.place("pressure", joined(call.lead, call.box))
    var run = WallSteps[DEVICE, W](col, call, False, False)
    var y = col.room[W](run.count)
    var other = col.room[W](run.count)
    var given = lent_words(col, call.field)
    run.projected(col, given, y)
    var last = marched(run, col, 0, call.steps, y, other)
    var velocity_words = answer_words[W](col, velocity, run.count, there)
    copied[W](col, velocity_words, last, run.count)
    var pressure_words = answer_words[W](col, pressure, cells, there)
    # (phi is the last step's; before any step there is no pressure)
    col.word_cells[Scaled[W]](cells, 1, StiffArgsOf[W](s3=oword[W](1.0 / call.dt) if call.steps > 0 else unum[W, 0.0]()), StiffWords(a=pressure_words, b=run.phi))
    landed[W](col, velocity_words, velocity, run.count, there)
    landed[W](col, pressure_words, pressure, cells, there)
    run.box.passes.release(col)
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what it converted)


def navier_stokes_walls_vjp[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The steps again and the transpose of each."""
    var call = WallCall[W](a, q, f, String("mojolearn.pde.navier_stokes_walls_vjp"))
    var by_velocity = Given[W](a, q, A_GRAD)
    var by_pressure = Given[W](a, q, A_GRAD_MORE)
    if by_velocity.address == 0 and by_pressure.address == 0:
        raise Error("TypeError: " + call.where + ": give grad_velocity or grad_pressure, or both")
    if by_velocity.address != 0 and not same_shape(by_velocity.shape, call.field.shape):
        refuse_shape(by_velocity, "grad_velocity", "the shape of velocity0", call.where)
    if by_pressure.address != 0 and not same_shape(by_pressure.shape, joined(call.lead, call.box)):
        refuse_shape(by_pressure, "grad_pressure", "the shape of the pressure answered", call.where)
    var every = every_of(q, call.where)
    var with_rate = q[unsafe_offset=I_WITH_RATE] != 0
    var with_force = call.force.address != 0
    var col = StiffColumn[DEVICE]()
    var there = call.there() or by_velocity.there or by_pressure.there
    var answers = FlowAnswers[W](there)
    var count = call.field.count
    var field_at = answers.place("grad_velocity0", call.field.shape)
    var rate_at = answers.place("grad_viscosity", call.rate.shape) if with_rate else 0
    var force_at = answers.place("grad_forcing", call.force.shape) if with_force else 0
    var walls_at = answers.place("grad_wall_velocity", call.walls.shape) if call.walls.address != 0 else 0
    var run = WallSteps[DEVICE, W](col, call, with_force or walls_at != 0, with_rate)
    var y = col.room[W](count)
    var other = col.room[W](count)
    var lam = col.room[W](count, by_velocity.address == 0)
    if by_velocity.address != 0:
        var given = lent_words(col, by_velocity)
        copied[W](col, lam, given, count)
    if by_pressure.address != 0:
        run.pressure_bar = lent_words(col, by_pressure)
    var start = lent_words(col, call.field)
    run.projected(col, start, y)
    marched_back(run, col, call.steps, every, y, other, lam)
    var field_words = answer_words[W](col, field_at, count, there)
    run.projected(col, lam, field_words)
    landed[W](col, field_words, field_at, count, there)
    if with_rate:
        var rate_words = answer_words[W](col, rate_at, call.rate.count, there)
        rates_summed(col, run.rate_bar, call.members, call.axes, call.grid.points, call.by_member() != 0, False, oword[W](call.dt), rate_words)
        landed[W](col, rate_words, rate_at, call.rate.count, there)
    if with_force:
        var force_words = answer_words[W](col, force_at, call.force.count, there)
        if call.each_force():
            copied[W](col, force_words, run.force_bar, count)
        else:
            col.word_cells[MembersAdded[W]](call.force.count, call.members, StiffArgsOf[W](i0=call.force.count, i1=call.members),
                                            StiffWords(a=force_words, b=run.force_bar))
        landed[W](col, force_words, force_at, call.force.count, there)
    if walls_at != 0:
        var walls_words = answer_words[W](col, walls_at, call.walls.count, there)
        run.walls_gradient(col, walls_words)
        landed[W](col, walls_words, walls_at, call.walls.count, there)
    run.box.passes.release(col)
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what they converted)
    _ = by_velocity^
    _ = by_pressure^
