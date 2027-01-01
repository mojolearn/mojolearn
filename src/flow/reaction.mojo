# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""REACTION, DIFFUSION AND ADVECTION OF SEVERAL SPECIES ON A PERIODIC BOX (lane S15): u_s' = rate_s lap u_s - c . grad u_s + R_s(t, u, args), by
flow/mode_steps.mojo's steps: pde.reaction_diffusion and its transpose behind the C interface.

R is the caller's saved program, run at every point of the grid (flow/point_program.mojo); its answers' kept modes are read off, so for a
reaction of products of two species nothing is aliased. Without R the equation is advection and diffusion alone. The transpose of the
multiplication by -i c . k is that by its conjugate; the gradient in c is the sum over the modes of conj(lambda) (-i k) u.

State: none."""
from cde.request import Answers, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from core.pinned_scalar import pk_a, pk_fma, pk_m, pk_s
from flow.mode_steps import FlowRight, ModeSteps, RateSum, rows_summed
from flow.point_program import PointProgram, point_plan
from flow.request import (
    A_ARGS, A_FIELD, A_GRAD, A_RATE, A_VELOCITY, F_DT, Given, I_AXES, I_METHOD, I_PROGRAM, I_WITH_RATE, answer_words, args_read, every_of,
    grid_checked, landed, lengths, lent_words, positive, refuse_shape, steps_of,
)
from flow.transform import FlowGrid, Laid, Transforms, mode_wave, pairs_of
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords


struct Advected(StiffCell):
    """a += s3 i (c . k) b, [rows, n] coefficients; c the velocity, x first; s3 is -1, or 1 for the transpose."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var i = u % g.n
        var turn = Float32(0)
        for r in range(g.i3):  # small-loop(the directions)
            turn = pk_fma(c[unsafe_offset=r], mode_wave(i, g, r), turn)
        turn = pk_m(g.s3, turn)
        var re = b[unsafe_offset=2 * u]
        var im = b[unsafe_offset=2 * u + 1]
        a[unsafe_offset=2 * u] = pk_s(a[unsafe_offset=2 * u], pk_m(turn, im))
        a[unsafe_offset=2 * u + 1] = pk_a(a[unsafe_offset=2 * u + 1], pk_m(turn, re))


struct VelocityGained(StiffCell):
    """a [directions, i4 words] += Re conj(b) (-i k_r c): a mode's part in the velocity's gradient, times n; b lambda, c the state."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var r = u // g.i4
        var at = u - r * g.i4
        var x = pk_s(pk_m(b[unsafe_offset=2 * at], c[unsafe_offset=2 * at + 1]), pk_m(b[unsafe_offset=2 * at + 1], c[unsafe_offset=2 * at]))
        a[unsafe_offset=u] = pk_fma(mode_wave(at % g.n, g, r), x, a[unsafe_offset=u])


struct Reacting[DEVICE: Bool](FlowRight, Movable):
    """The equation's N over a batch."""

    comptime ON_DEVICE = Self.DEVICE

    var passes: Transforms[Self.ON_DEVICE]
    var members: Int
    var species: Int
    var program: List[PointProgram[Self.ON_DEVICE, False]]  # the reaction, or none
    var velocity: Int  # 0: none
    var fields: Int  # the stages' fields for the program's transpose; 0: none
    var states: Int  # the stages' coefficients for the velocity's gradient; 0: not asked
    var velocity_bar: Int

    def __init__(out self, mut col: StiffColumn[Self.ON_DEVICE], grid: FlowGrid, members: Int, species: Int) raises:
        self.passes = Transforms[Self.ON_DEVICE](col, grid, members * pairs_of(species))
        self.members = members
        self.species = species
        self.program = List[PointProgram[Self.ON_DEVICE, False]]()
        self.velocity = 0
        self.fields = 0
        self.states = 0
        self.velocity_bar = 0

    def _wide(self) -> Int:
        """The coefficients of a state."""
        return self.members * self.species * self.passes.grid.points

    def _field_words(self) -> Int:
        return 2 * self.members * pairs_of(self.species) * self.passes.grid.points

    def value(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Float32, y: Int, into: Int, slot: Int) raises:
        if len(self.program) > 0:
            self.passes.joined(col, y, self.members, self.species)
            if slot >= 0:
                col.cells[Laid[1]](self._field_words(), 1, StiffArgs(),
                                   StiffWords(a=self.fields + 4 * slot * self._field_words(), b=self.passes.one))
            self.program[0].value(col, t, self.passes.one, self.passes.other)
            swap(self.passes.one, self.passes.other)
            self.passes.parted(col, self.members, self.species, into)
        else:
            col.cells[Laid[0]](2 * self._wide(), 1, StiffArgs(), StiffWords(a=into))
        if self.velocity != 0:
            col.cells[Advected](self._wide(), 12, self.passes.grid.args(s3=Float32(-1)), StiffWords(a=into, b=y, c=self.velocity))
            if slot >= 0 and self.states != 0:
                col.cells[Laid[1]](2 * self._wide(), 1, StiffArgs(), StiffWords(a=self.states + 8 * slot * self._wide(), b=y))

    def pulled(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Float32, lam: Int, into: Int, slot: Int) raises:
        if len(self.program) > 0:
            self.passes.joined(col, lam, self.members, self.species)
            self.program[0].pulled(col, t, self.fields + 4 * slot * self._field_words(), self.passes.one, self.passes.other)
            swap(self.passes.one, self.passes.other)
            self.passes.parted(col, self.members, self.species, into)
        else:
            col.cells[Laid[0]](2 * self._wide(), 1, StiffArgs(), StiffWords(a=into))
        if self.velocity != 0:
            col.cells[Advected](self._wide(), 12, self.passes.grid.args(s3=Float32(1)), StiffWords(a=into, b=lam, c=self.velocity))
            if self.states != 0:
                col.cells[VelocityGained](self.passes.grid.axes * self._wide(), 10, self.passes.grid.args(i4=self._wide()),
                                          StiffWords(a=self.velocity_bar, b=lam, c=self.states + 8 * slot * self._wide()))

    def velocity_gradient(mut self, mut col: StiffColumn[Self.ON_DEVICE], into: Int) raises:
        """A number a direction, after the steps backward."""
        var axes = self.passes.grid.axes
        var sums = rows_summed(col, self.velocity_bar, axes, self._wide())
        col.cells[RateSum](axes, axes, StiffArgs(i0=axes, i2=1, i3=1, s0=Float32(1.0 / Float64(self.passes.grid.points))), StiffWords(a=into, b=sums))


struct ReactionCall(Movable):
    """A call read and checked."""

    var where: String
    var field: Given
    var rate: Given
    var args: Given
    var velocity: Given
    var nargs: Int
    var each: Bool
    var plan: List[Float32]
    var length: List[Float64]
    var lead: List[Int]
    var members: Int
    var species: Int
    var grid: FlowGrid
    var dt: Float64
    var steps: Int
    var method: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.where = where.copy()
        self.field = Given(a, q, A_FIELD)
        self.rate = Given(a, q, A_RATE)
        self.args = Given(a, q, A_ARGS)
        self.velocity = Given(a, q, A_VELOCITY)
        var axes = q[unsafe_offset=I_AXES]
        if axes < 1 or axes > 3:
            raise Error("ValueError: " + where + ": grid_axes must be 1, 2 or 3, got " + String(axes))
        var rank = len(self.field.shape)
        if rank < axes + 1:
            refuse_shape(self.field, "u0", String("the species' axis before the ") + String(axes) + " of the grid, (..., species, grid)", where)
        self.lead = lead_of(self.field.shape, axes + 1)
        self.members = f5_count(self.lead)
        self.species = self.field.shape[rank - axes - 1]
        if self.members < 1 or self.species < 1:
            refuse_shape(self.field, "u0", "a member and a species or more", where)
        var box = List[Int]()
        for k in range(rank - axes, rank):  # small-loop(the axes)
            box.append(self.field.shape[k])
        grid_checked(box, "u0", where)
        self.length = lengths(a, q, f, axes, where)
        self.grid = FlowGrid(box, self.length)
        if self.rate.count != 1 and not same_shape(self.rate.shape, [self.species]):
            refuse_shape(self.rate, "diffusivity", "one number, or a number a species", where)
        if self.velocity.address != 0 and not same_shape(self.velocity.shape, [axes]):
            refuse_shape(self.velocity, "velocity", "a number an axis of the grid, x first", where)
        self.nargs = 0
        self.each = args_read(self.args, self.lead, where, self.nargs)
        self.plan = List[Float32]()
        if q[unsafe_offset=I_PROGRAM] != 0:
            self.plan = point_plan(q[unsafe_offset=I_PROGRAM], "reaction", self.species, self.nargs, self.species, where)
        elif self.args.address != 0:
            raise Error("ValueError: " + where + ": args are the reaction's numbers, and no reaction is given")
        self.dt = positive(f[unsafe_offset=F_DT], "dt", where)
        self.steps = steps_of(q, where)
        self.method = q[unsafe_offset=I_METHOD]
        self.field.checked("u0", where, True)
        self.rate.checked("diffusivity", where, False)
        if self.args.address != 0:
            self.args.checked("args", where, True)
        if self.velocity.address != 0:
            self.velocity.checked("velocity", where, True)

    def there(self) -> Bool:
        return self.field.there or self.rate.there or self.args.there or self.velocity.there


struct ReactionRun[DEVICE: Bool](Movable):
    var steps: ModeSteps[Reacting[Self.DEVICE]]
    var y: Int
    var other: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], call: ReactionCall, pulls: Bool, slopes: Bool) raises:
        var right = Reacting[Self.DEVICE](col, call.grid, call.members, call.species)
        var wide = call.members * call.species * call.grid.points
        if len(call.plan) > 0:
            var args = lent_words(col, call.args) if call.args.address != 0 else 0
            right.program.append(PointProgram[Self.DEVICE, False](col, call.plan.copy(), call.grid, call.length, call.members, call.species, args,
                                                                  call.nargs, call.each, pulls, pulls))
            if pulls:
                right.fields = col.rent(4 * right._field_words())
        if call.velocity.address != 0:
            right.velocity = lent_words(col, call.velocity)
            if pulls:
                right.states = col.rent(8 * wide)
                right.velocity_bar = col.rent(call.grid.axes * wide, True)
        self.y = col.rent(2 * wide)
        self.other = col.rent(2 * wide)
        var given = lent_words(col, call.field)
        right.passes.coefficients(col, given, call.members, call.species, self.y)
        var rate = lent_words(col, call.rate)
        self.steps = ModeSteps[Reacting[Self.DEVICE]](col, right^, call.grid, call.members, call.species, rate, call.rate.count, 0,
                                                      1 if call.rate.count > 1 else 0, call.method, call.dt, pulls, slopes)


def reaction_diffusion[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = ReactionCall(a, q, f, "mojolearn.pde.reaction_diffusion")
    var col = StiffColumn[DEVICE]()
    var there = call.there()
    var answers = Answers(there)
    var at = answers.place("u", call.field.shape)
    var run = ReactionRun[DEVICE](col, call, False, False)
    var last = run.steps.forward(col, 0, call.steps, run.y, run.other)
    var words = answer_words(col, at, call.field.count, there)
    run.steps.right.passes.fields_of(col, last, call.members, call.species, words)
    landed(col, words, at, call.field.count, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()


def reaction_diffusion_vjp[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = ReactionCall(a, q, f, "mojolearn.pde.reaction_diffusion_vjp")
    var given = Given(a, q, A_GRAD)
    if not same_shape(given.shape, call.field.shape):
        refuse_shape(given, "grad_u", "the shape of u0", call.where)
    var every = every_of(q, call.where)
    var with_rate = q[unsafe_offset=I_WITH_RATE] != 0
    var col = StiffColumn[DEVICE]()
    var there = call.there() or given.there
    var answers = Answers(there)
    var field_at = answers.place("grad_u0", call.field.shape)
    var rate_at = answers.place("grad_diffusivity", call.rate.shape) if with_rate else 0
    var args_at = answers.place("grad_args", call.args.shape) if call.nargs > 0 else 0
    var velocity_at = answers.place("grad_velocity", call.velocity.shape) if call.velocity.address != 0 else 0
    var run = ReactionRun[DEVICE](col, call, True, with_rate)
    var lam = col.rent(2 * call.field.count)
    var bar = lent_words(col, given)
    run.steps.right.passes.coefficients(col, bar, call.members, call.species, lam)
    run.steps.backward(col, call.steps, every, run.y, run.other, lam)
    var field_words = answer_words(col, field_at, call.field.count, there)
    run.steps.right.passes.fields_of(col, lam, call.members, call.species, field_words)
    landed(col, field_words, field_at, call.field.count, there)
    if with_rate:
        var words = answer_words(col, rate_at, call.rate.count, there)
        run.steps.rate_gradient(col, words)
        landed(col, words, rate_at, call.rate.count, there)
    if args_at != 0:
        var words = answer_words(col, args_at, call.args.count, there)
        run.steps.right.program[0].args_gradient(col, words)
        landed(col, words, args_at, call.args.count, there)
    if velocity_at != 0:
        var words = answer_words(col, velocity_at, call.velocity.count, there)
        run.steps.right.velocity_gradient(col, words)
        landed(col, words, velocity_at, call.velocity.count, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()
