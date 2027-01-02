# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""REACTION, DIFFUSION AND ADVECTION OF SEVERAL SPECIES ON A PERIODIC BOX (lane S15): u_s' = rate_s lap u_s - c . grad u_s + R_s(t, u, args), by
flow/mode_steps.mojo's steps: pde.reaction_diffusion and its transpose behind the C interface.

R is the caller's saved program, run at every point of the grid (flow/point_program.mojo); its answers' kept modes are read off, so for a
reaction of products of two species nothing is aliased. Without R the equation is advection and diffusion alone. The transpose of the
multiplication by -i c . k is that by its conjugate; the gradient in c is the sum over the modes of conj(lambda) (-i k) u.

Every number is a word W (pkpd/width_steps.mojo), chosen once a call. State: none."""
from cde.request import lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from core.width_words import unum
from flow.march import marched, marched_back
from flow.mode_steps import FlowRight, ModeSteps, rates_summed
from flow.point_program import READS_FIELDS, PointPlan, PointProgram
from flow.request import (
    A_ARGS, A_FIELD, A_GRAD, A_RATE, A_VELOCITY, F_DT, FlowAnswers, Given, I_METHOD, I_PROGRAM, I_WITH_RATE, answer_words, args_read, axes_of, every_of,
    grid_checked, landed, lengths, lent_words, positive, refuse_shape, steps_of,
)
from flow.transform import FlowGrid, Laid, Transforms, mode_wave, pairs_of
from pkpd.width_steps import WPtr, oa, ofma, om, os, oword
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords, word_bytes


struct Advected[W: DType](StiffWordCell):
    """a += s3 i (c . k) b, [rows, n] coefficients; c the velocity, x first; s3 is -1, or 1 for the transpose."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var i = u % g.n
        var turn = unum[Self.E, 0.0]()
        for r in range(g.i3):  # small-loop(the directions)
            turn = ofma(c[unsafe_offset=r], mode_wave(i, g, r), turn)
        turn = om(g.s3, turn)
        var re = b[unsafe_offset=2 * u]
        var im = b[unsafe_offset=2 * u + 1]
        a[unsafe_offset=2 * u] = os(a[unsafe_offset=2 * u], om(turn, im))
        a[unsafe_offset=2 * u + 1] = oa(a[unsafe_offset=2 * u + 1], om(turn, re))


struct VelocityGained[W: DType](StiffWordCell):
    """a [directions, i4 words] += Re conj(b) (-i k_r c): a mode's part in the velocity's gradient, times n; b lambda, c the state."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var r = u // g.i4
        var at = u - r * g.i4
        var x = os(om(b[unsafe_offset=2 * at], c[unsafe_offset=2 * at + 1]), om(b[unsafe_offset=2 * at + 1], c[unsafe_offset=2 * at]))
        a[unsafe_offset=u] = ofma(mode_wave(at % g.n, g, r), x, a[unsafe_offset=u])


struct Reacting[DEVICE: Bool, W: DType](FlowRight, Movable):
    """The equation's N over a batch."""

    comptime ON_DEVICE = Self.DEVICE
    comptime E = Self.W
    comptime Args = StiffArgsOf[Self.W]
    comptime BYTES = word_bytes[Self.W]()

    var passes: Transforms[Self.ON_DEVICE, Self.W]
    var members: Int
    var species: Int
    var program: List[PointProgram[Self.ON_DEVICE, Self.W, READS_FIELDS]]  # the reaction, or none
    var velocity: Int  # 0: none
    var fields: Int  # the stages' fields for the program's transpose; 0: none
    var states: Int  # the stages' coefficients for the velocity's gradient; 0: not asked
    var velocity_bar: Int

    def __init__(out self, mut col: StiffColumn[Self.ON_DEVICE], grid: FlowGrid[Self.W], members: Int, species: Int) raises:
        self.passes = Transforms[Self.ON_DEVICE, Self.W](col, grid, members * pairs_of(species))
        self.members = members
        self.species = species
        self.program = List[PointProgram[Self.ON_DEVICE, Self.W, READS_FIELDS]]()
        self.velocity = 0
        self.fields = 0
        self.states = 0
        self.velocity_bar = 0

    def _wide(self) -> Int:
        """The coefficients of a state."""
        return self.members * self.species * self.passes.grid.points

    def _field_words(self) -> Int:
        return 2 * self.members * pairs_of(self.species) * self.passes.grid.points

    def value(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Scalar[Self.W], y: Int, into: Int, slot: Int) raises:
        if len(self.program) > 0:
            self.passes.joined(col, y, self.members, self.species)
            if slot >= 0:
                col.word_cells[Laid[Self.W, 1]](self._field_words(), 1, Self.Args(),
                                                StiffWords(a=self.fields + Self.BYTES * slot * self._field_words(), b=self.passes.one))
            self.program[0].value(col, t, self.passes.one, self.passes.other)
            swap(self.passes.one, self.passes.other)
            self.passes.parted(col, self.members, self.species, into)
        else:
            col.word_cells[Laid[Self.W, 0]](2 * self._wide(), 1, Self.Args(), StiffWords(a=into))
        if self.velocity != 0:
            col.word_cells[Advected[Self.W]](self._wide(), 12, self.passes.grid.args(s3=unum[Self.W, -1.0]()), StiffWords(a=into, b=y, c=self.velocity))
            if slot >= 0 and self.states != 0:
                col.word_cells[Laid[Self.W, 1]](2 * self._wide(), 1, Self.Args(), StiffWords(a=self.states + 2 * Self.BYTES * slot * self._wide(), b=y))

    def pulled(mut self, mut col: StiffColumn[Self.ON_DEVICE], t: Scalar[Self.W], lam: Int, into: Int, slot: Int) raises:
        if len(self.program) > 0:
            self.passes.joined(col, lam, self.members, self.species)
            self.program[0].pulled(col, t, self.fields + Self.BYTES * slot * self._field_words(), self.passes.one, self.passes.other)
            swap(self.passes.one, self.passes.other)
            self.passes.parted(col, self.members, self.species, into)
        else:
            col.word_cells[Laid[Self.W, 0]](2 * self._wide(), 1, Self.Args(), StiffWords(a=into))
        if self.velocity != 0:
            col.word_cells[Advected[Self.W]](self._wide(), 12, self.passes.grid.args(s3=unum[Self.W, 1.0]()), StiffWords(a=into, b=lam, c=self.velocity))
            if self.states != 0:
                col.word_cells[VelocityGained[Self.W]](self.passes.grid.axes * self._wide(), 10, self.passes.grid.args(i4=self._wide()),
                                                       StiffWords(a=self.velocity_bar, b=lam, c=self.states + 2 * Self.BYTES * slot * self._wide()))

    def velocity_gradient(mut self, mut col: StiffColumn[Self.ON_DEVICE], into: Int) raises:
        """A number a direction, after the steps backward."""
        var scale = oword[Self.W](1.0 / Float64(self.passes.grid.points))
        rates_summed(col, self.velocity_bar, 1, self.passes.grid.axes, self._wide(), False, True, scale, into)


struct ReactionCall[W: DType](Movable):
    """A call read and checked."""

    var where: String
    var field: Given[Self.W]
    var rate: Given[Self.W]
    var args: Given[Self.W]
    var velocity: Given[Self.W]
    var nargs: Int
    var each: Bool
    var plan: PointPlan
    var length: List[Float64]
    var lead: List[Int]
    var members: Int
    var species: Int
    var grid: FlowGrid[Self.W]
    var dt: Float64
    var steps: Int
    var method: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.where = where.copy()
        self.field = Given[Self.W](a, q, A_FIELD)
        self.rate = Given[Self.W](a, q, A_RATE)
        self.args = Given[Self.W](a, q, A_ARGS)
        self.velocity = Given[Self.W](a, q, A_VELOCITY)
        var axes = axes_of(q, where)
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
        self.length = lengths[Self.W](a, q, f, axes, where)
        self.grid = FlowGrid[Self.W](box, self.length)
        if self.rate.count != 1 and not same_shape(self.rate.shape, [self.species]):
            refuse_shape(self.rate, "diffusivity", "one number, or a number a species", where)
        if self.velocity.address != 0 and not same_shape(self.velocity.shape, [axes]):
            refuse_shape(self.velocity, "velocity", "a number an axis of the grid, x first", where)
        self.nargs = 0
        self.each = args_read(self.args, self.lead, where, self.nargs)
        self.plan = PointPlan()
        if q[unsafe_offset=I_PROGRAM] != 0:
            self.plan = PointPlan(q[unsafe_offset=I_PROGRAM], "reaction", self.species, self.nargs, self.species, where)
        elif self.args.address != 0:
            raise Error("ValueError: " + where + ": args are the reaction's numbers, and no reaction is given")
        self.dt = positive[Self.W](f[unsafe_offset=F_DT], "dt", where)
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


struct ReactionRun[DEVICE: Bool, W: DType](Movable):
    var steps: ModeSteps[Reacting[Self.DEVICE, Self.W]]
    var y: Int
    var other: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], call: ReactionCall[Self.W], pulls: Bool, slopes: Bool) raises:
        var right = Reacting[Self.DEVICE, Self.W](col, call.grid, call.members, call.species)
        var wide = call.members * call.species * call.grid.points
        if call.plan.given():
            var args = lent_words(col, call.args) if call.args.address != 0 else 0
            right.program.append(PointProgram[Self.DEVICE, Self.W, READS_FIELDS](col, call.plan, call.grid, call.length, call.members, call.species, args,
                                                                                 call.nargs, call.each, pulls, pulls))
            if pulls:
                right.fields = col.room[Self.W](4 * right._field_words())
        if call.velocity.address != 0:
            right.velocity = lent_words(col, call.velocity)
            if pulls:
                right.states = col.room[Self.W](8 * wide)
                right.velocity_bar = col.room[Self.W](call.grid.axes * wide, True)
        self.y = col.room[Self.W](2 * wide)
        self.other = col.room[Self.W](2 * wide)
        var given = lent_words(col, call.field)
        right.passes.coefficients(col, given, call.members, call.species, self.y)
        var rate = lent_words(col, call.rate)
        self.steps = ModeSteps[Reacting[Self.DEVICE, Self.W]](col, right^, call.grid, call.members, call.species, rate, call.rate.count, 0,
                                                              1 if call.rate.count > 1 else 0, call.method, call.dt, pulls, slopes)


def reaction_diffusion[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = ReactionCall[W](a, q, f, "mojolearn.pde.reaction_diffusion")
    var col = StiffColumn[DEVICE]()
    var there = call.there()
    var answers = FlowAnswers[W](there)
    var at = answers.place("u", call.field.shape)
    var run = ReactionRun[DEVICE, W](col, call, False, False)
    var last = marched(run.steps, col, 0, call.steps, run.y, run.other)
    var words = answer_words[W](col, at, call.field.count, there)
    run.steps.right.passes.fields_of(col, last, call.members, call.species, words)
    landed[W](col, words, at, call.field.count, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what it converted)


def reaction_diffusion_vjp[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = ReactionCall[W](a, q, f, "mojolearn.pde.reaction_diffusion_vjp")
    var given = Given[W](a, q, A_GRAD)
    if not same_shape(given.shape, call.field.shape):
        refuse_shape(given, "grad_u", "the shape of u0", call.where)
    var every = every_of(q, call.where)
    var with_rate = q[unsafe_offset=I_WITH_RATE] != 0
    var col = StiffColumn[DEVICE]()
    var there = call.there() or given.there
    var answers = FlowAnswers[W](there)
    var field_at = answers.place("grad_u0", call.field.shape)
    var rate_at = answers.place("grad_diffusivity", call.rate.shape) if with_rate else 0
    var args_at = answers.place("grad_args", call.args.shape) if call.nargs > 0 else 0
    var velocity_at = answers.place("grad_velocity", call.velocity.shape) if call.velocity.address != 0 else 0
    var run = ReactionRun[DEVICE, W](col, call, True, with_rate)
    var lam = col.room[W](2 * call.field.count)
    var bar = lent_words(col, given)
    run.steps.right.passes.coefficients(col, bar, call.members, call.species, lam)
    marched_back(run.steps, col, call.steps, every, run.y, run.other, lam)
    var field_words = answer_words[W](col, field_at, call.field.count, there)
    run.steps.right.passes.fields_of(col, lam, call.members, call.species, field_words)
    landed[W](col, field_words, field_at, call.field.count, there)
    if with_rate:
        var words = answer_words[W](col, rate_at, call.rate.count, there)
        run.steps.rate_gradient(col, words)
        landed[W](col, words, rate_at, call.rate.count, there)
    if args_at != 0:
        var words = answer_words[W](col, args_at, call.args.count, there)
        run.steps.right.program[0].args_gradient(col, words, False)
        landed[W](col, words, args_at, call.args.count, there)
    if velocity_at != 0:
        var words = answer_words[W](col, velocity_at, call.velocity.count, there)
        run.steps.right.velocity_gradient(col, words)
        landed[W](col, words, velocity_at, call.velocity.count, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what they converted)
    _ = given^
