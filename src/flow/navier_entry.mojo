# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""pde.navier_stokes_2d, pde.navier_stokes_3d and their transposes behind the C interface: the call admitted, the fields carried to their Fourier
coefficients, the steps (flow/mode_steps.mojo over flow/incompressible.mojo), the answers.

On two axes the state given is the vorticity and the forcing is that of its equation; on three both are vectors, x first, and what has a
divergence is projected off. A batch is one launch set: the members stand one behind another in every array.

Once a call each, but for the steps. Every number is a word W (pkpd/width_steps.mojo), chosen once a call. State: none."""
from cde.request import joined, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from flow.incompressible import Curl, Incompressible, Invariants, InvariantsBack, OfStream, Picked
from flow.march import marched, marched_back
from flow.mode_steps import ModeSteps, rows_summed
from flow.point_program import READS_FIELDS, READS_PLACE, PointPlan, PointProgram
from flow.request import (
    A_ARGS, A_FIELD, A_FORCING, A_GRAD, A_GRAD_ENERGY, A_GRAD_ENSTROPHY, A_GRAD_MORE, A_RATE, F_DT, FlowAnswers, Given, I_CLOSURE, I_METHOD, I_PROGRAM, I_WITH_RATE, answer_words, args_read, every_of,
    grid_checked, landed, lengths, lent_words, positive, refuse_shape, steps_of,
)
from flow.transform import FlowGrid, Laid
from pkpd.width_steps import oword
from stiff.column import StiffArgsOf, StiffColumn, StiffWords


struct FlowCall[W: DType](Movable):
    """A call read and checked: what both directions share."""

    var where: String
    var axes: Int
    var field: Given[Self.W]
    var rate: Given[Self.W]
    var force: Given[Self.W]
    var args: Given[Self.W]
    var nargs: Int
    var each: Bool  # args has a row a member
    var plan: PointPlan  # the program that answers the forcing, or none
    var closure: PointPlan  # the one that answers the stress, or none
    var length: List[Float64]
    var lead: List[Int]
    var members: Int
    var parts: Int  # the numbers a point's state was given by: the vorticity, or the vector
    var box: List[Int]
    var grid: FlowGrid[Self.W]
    var dt: Float64
    var steps: Int
    var method: Int
    var force_by: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, where: String) raises:
        self.where = where.copy()
        self.axes = axes
        self.field = Given[Self.W](a, q, A_FIELD)
        self.rate = Given[Self.W](a, q, A_RATE)
        self.force = Given[Self.W](a, q, A_FORCING)
        self.args = Given[Self.W](a, q, A_ARGS)
        self.parts = 1 if axes == 2 else axes
        var name = String("vorticity0") if axes == 2 else String("velocity0")
        var core = axes if axes == 2 else axes + 1
        var rank = len(self.field.shape)
        if rank < core or (axes == 3 and self.field.shape[rank - core] != axes):
            refuse_shape(self.field, name, String("the shape (..., ny, nx)") if axes == 2 else String("the shape (..., 3, nz, ny, nx)"), where)
        self.lead = lead_of(self.field.shape, core)
        self.members = f5_count(self.lead)
        if self.members < 1:
            refuse_shape(self.field, name, "a member or more", where)
        self.box = List[Int]()
        for k in range(rank - axes, rank):  # small-loop(the axes)
            self.box.append(self.field.shape[k])
        grid_checked(self.box, name, where)
        self.length = lengths[Self.W](a, q, f, axes, where)
        self.grid = FlowGrid[Self.W](self.box, self.length)
        if self.rate.count != 1 and not same_shape(self.rate.shape, self.lead):
            refuse_shape(self.rate, "viscosity", "one number, or the axes of the batch", where)
        self.force_by = 0
        if self.force.address != 0:
            self.force_by = 1
            var own = joined([axes], self.box) if axes == 3 else self.box.copy()
            if not same_shape(self.force.shape, own):
                self.force_by = 2
                if not same_shape(self.force.shape, self.field.shape):
                    refuse_shape(self.force, "forcing", "the shape of one member's " + name + ", or of all of them", where)
        self.nargs = 0
        self.plan = PointPlan()
        var each = args_read(self.args, self.lead, where, self.nargs)
        if q[unsafe_offset=I_PROGRAM] != 0:
            if self.force.address != 0:
                raise Error("ValueError: " + where + ": give forcing or forcing_program, not both")
            self.plan = PointPlan(q[unsafe_offset=I_PROGRAM], "forcing_program", axes, self.nargs, self.parts, where)
            self.force_by = 2 if each else 1
        self.closure = PointPlan()
        if q[unsafe_offset=I_CLOSURE] != 0:
            self.closure = PointPlan(q[unsafe_offset=I_CLOSURE], "closure", axes * axes, self.nargs, axes * axes, where)
        if self.args.address != 0 and not self.plan.given() and not self.closure.given():
            raise Error("ValueError: " + where + ": args are the numbers of forcing_program and closure, and neither is given")
        self.each = each
        self.dt = positive[Self.W](f[unsafe_offset=F_DT], "dt", where)
        self.steps = steps_of(q, where)
        self.method = q[unsafe_offset=I_METHOD]
        self.field.checked(name, where, True)
        self.rate.checked("viscosity", where, False)
        if self.force.address != 0:
            self.force.checked("forcing", where, True)
        if self.args.address != 0:
            self.args.checked("args", where, True)

    def velocity_shape(self) -> List[Int]:
        return joined(joined(self.lead, [self.axes]), self.box)

    def by_member(self) -> Int:
        return 1 if self.rate.count > 1 else 0

    def there(self) -> Bool:
        return self.field.there or self.rate.there or self.force.there or self.args.there


struct FlowRun[DEVICE: Bool, W: DType](Movable):
    """A call's steps, with the forcing and the numbers on the column."""

    var steps: ModeSteps[Incompressible[Self.DEVICE, Self.W]]
    var start: Int  # the field given, where the column reads it
    var y: Int  # the state, and a second one the steps go between
    var other: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], call: FlowCall[Self.W], pulls: Bool, slopes: Bool) raises:
        var n = call.grid.points
        var right = Incompressible[Self.DEVICE, Self.W](col, call.grid, call.members, pulls, call.closure.given())
        var words = 2 * call.members * call.axes * n
        self.y = col.room[Self.W](words)
        self.other = col.room[Self.W](words)
        var args = lent_words(col, call.args) if call.args.address != 0 else 0
        if call.closure.given():
            right.closure.append(PointProgram[Self.DEVICE, Self.W, READS_FIELDS](col, call.closure, call.grid, call.length, call.members,
                                                                                 call.axes * call.axes, args, call.nargs, call.each, pulls, pulls))
        if call.force_by > 0:
            var members = call.members if call.force_by == 2 else 1
            right.force = col.room[Self.W](2 * members * call.axes * n)
            right.force_by = call.force_by
            if pulls:
                right.force_bar = col.room[Self.W](words, True)
            if call.force.address != 0:
                var made = lent_words(col, call.force)
                right.stated(col, made, members, right.force)
            else:
                right.program.append(PointProgram[Self.DEVICE, Self.W, READS_PLACE](col, call.plan, call.grid, call.length, members, call.parts, args,
                                                                                    call.nargs, call.force_by == 2, pulls, pulls))
        self.start = lent_words(col, call.field)
        right.stated(col, self.start, call.members, self.y)
        var rate = lent_words(col, call.rate)
        self.steps = ModeSteps[Incompressible[Self.DEVICE, Self.W]](col, right^, call.grid, call.members, call.axes, rate, call.rate.count,
                                                                    call.by_member(), 0, call.method, call.dt, pulls, slopes)


def navier_stokes[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, result: Int) raises:
    var call = FlowCall[W](a, q, f, axes, String("mojolearn.pde.navier_stokes_") + String(axes) + "d")
    var col = StiffColumn[DEVICE]()
    var there = call.there()
    var answers = FlowAnswers[W](there)
    var n = call.grid.points
    var m = call.members
    var vorticity = answers.place("vorticity", call.field.shape) if axes == 2 else 0
    var velocity = answers.place("velocity", call.velocity_shape())
    var energy = answers.place("energy", call.lead)
    var enstrophy = answers.place("enstrophy", call.lead)
    var run = FlowRun[DEVICE, W](col, call, False, False)
    var last = marched(run.steps, col, 0, call.steps, run.y, run.other)
    var room = run.other if last == run.y else run.y
    var terms = col.room[W](2 * m * n)
    col.word_cells[Invariants[W]](2 * m * n, 12, call.grid.args(s3=oword[W](1.0 / Float64(n))), StiffWords(a=terms, b=last))
    var sums = rows_summed[W](col, terms, 2 * m, n)
    var energy_words = answer_words[W](col, energy, m, there)
    var enstrophy_words = answer_words[W](col, enstrophy, m, there)
    col.word_cells[Picked[W]](m, 1, StiffArgsOf[W](i0=0, i1=2), StiffWords(a=energy_words, b=sums))
    col.word_cells[Picked[W]](m, 1, StiffArgsOf[W](i0=1, i1=2), StiffWords(a=enstrophy_words, b=sums))
    var velocity_words = answer_words[W](col, velocity, m * axes * n, there)
    run.steps.right.passes.fields_of(col, last, m, axes, velocity_words)
    if axes == 2:
        var words = answer_words[W](col, vorticity, m * n, there)
        col.word_cells[Curl[False, W]](m * n, 12, call.grid.args(), StiffWords(a=room, b=last))
        run.steps.right.passes.fields_of(col, room, m, 1, words)
        landed[W](col, words, vorticity, m * n, there)
    landed[W](col, velocity_words, velocity, m * axes * n, there)
    landed[W](col, energy_words, energy, m, there)
    landed[W](col, enstrophy_words, enstrophy, m, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what it converted)


def navier_stokes_vjp[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, result: Int) raises:
    """The steps again with what their transposes read, and the transposes."""
    var call = FlowCall[W](a, q, f, axes, String("mojolearn.pde.navier_stokes_") + String(axes) + "d_vjp")
    var by_velocity = Given[W](a, q, A_GRAD)
    var by_vorticity = Given[W](a, q, A_GRAD_MORE)
    var by_energy = Given[W](a, q, A_GRAD_ENERGY)
    var by_enstrophy = Given[W](a, q, A_GRAD_ENSTROPHY)
    if by_velocity.address == 0 and by_vorticity.address == 0 and by_energy.address == 0 and by_enstrophy.address == 0:
        raise Error("TypeError: " + call.where + ": give the gradient in one of the answers or more: grad_velocity, "
                    + (String("grad_vorticity, ") if axes == 2 else String("")) + "grad_energy or grad_enstrophy")
    if by_energy.address != 0 and by_energy.count != call.members:
        refuse_shape(by_energy, "grad_energy", "the shape of the energy answered", call.where)
    if by_enstrophy.address != 0 and by_enstrophy.count != call.members:
        refuse_shape(by_enstrophy, "grad_enstrophy", "the shape of the enstrophy answered", call.where)
    if by_velocity.address != 0 and not same_shape(by_velocity.shape, call.velocity_shape()):
        refuse_shape(by_velocity, "grad_velocity", "the shape of the velocity answered", call.where)
    if by_vorticity.address != 0 and not same_shape(by_vorticity.shape, call.field.shape):
        refuse_shape(by_vorticity, "grad_vorticity", "the shape of vorticity0", call.where)
    var every = every_of(q, call.where)
    var with_rate = q[unsafe_offset=I_WITH_RATE] != 0
    var col = StiffColumn[DEVICE]()
    var there = call.there() or by_velocity.there or by_vorticity.there or by_energy.there or by_enstrophy.there
    var answers = FlowAnswers[W](there)
    var n = call.grid.points
    var m = call.members
    var words = 2 * m * axes * n
    var field_at = answers.place(String("grad_vorticity0") if axes == 2 else String("grad_velocity0"), call.field.shape)
    var rate_at = answers.place("grad_viscosity", call.rate.shape) if with_rate else 0
    var force_at = answers.place("grad_forcing", call.force.shape) if call.force.address != 0 else 0
    var args_at = answers.place("grad_args", call.args.shape) if call.nargs > 0 else 0
    var run = FlowRun[DEVICE, W](col, call, True, with_rate)
    # the gradient in the last state's coefficients
    var lam = col.room[W](words, by_velocity.address == 0)
    var room = col.room[W](words)
    if by_velocity.address != 0:
        var given = lent_words(col, by_velocity)
        run.steps.right.passes.coefficients(col, given, m, axes, lam)
    if by_vorticity.address != 0:
        var given = lent_words(col, by_vorticity)
        run.steps.right.passes.coefficients(col, given, m, 1, room)
        var more = col.room[W](words)
        col.word_cells[OfStream[False, W]](m * n, 12, call.grid.args(), StiffWords(a=more, b=room))  # (the transpose of the curl)
        col.word_cells[Laid[W, 2]](words, 1, StiffArgsOf[W](), StiffWords(a=lam, b=lam, c=more))
    if by_energy.address != 0 or by_enstrophy.address != 0:  # (squares of the last state: the steps once more, before those with the transposes)
        var last = marched(run.steps, col, 0, call.steps, run.y, run.other)
        var g = call.grid.args(s3=oword[W](1.0 / Float64(n)))
        if by_energy.address != 0:
            var given = lent_words(col, by_energy)
            col.word_cells[InvariantsBack[False, W]](m * axes * n, 4, g, StiffWords(a=lam, b=last, c=given))
        if by_enstrophy.address != 0:
            var given = lent_words(col, by_enstrophy)
            col.word_cells[InvariantsBack[True, W]](m * axes * n, 12, g, StiffWords(a=lam, b=last, c=given))
        run.steps.right.stated(col, run.start, m, run.y)
    marched_back(run.steps, col, call.steps, every, run.y, run.other, lam)
    var field_words = answer_words[W](col, field_at, call.field.count, there)
    run.steps.right.stated_back(col, lam, m, field_words)
    landed[W](col, field_words, field_at, call.field.count, there)
    if with_rate:
        var rate_words = answer_words[W](col, rate_at, call.rate.count, there)
        run.steps.rate_gradient(col, rate_words)
        landed[W](col, rate_words, rate_at, call.rate.count, there)
    if call.force.address != 0:
        var bars = run.steps.right.force_bar
        if call.force_by == 1 and m > 1:
            run.steps.right.force_bar = col.room[W](2 * axes * n)
        var bar = run.steps.right.shared_bar(col, bars)
        var force_words = answer_words[W](col, force_at, call.force.count, there)
        run.steps.right.stated_back(col, bar, m if call.force_by == 2 else 1, force_words)
        landed[W](col, force_words, force_at, call.force.count, there)
    if args_at != 0:
        var args_words = answer_words[W](col, args_at, call.args.count, there)
        var forced = len(run.steps.right.program) > 0
        if forced:
            run.steps.right.program[0].args_gradient(col, args_words, False)
        if len(run.steps.right.closure) > 0:
            run.steps.right.closure[0].args_gradient(col, args_words, forced)
        landed[W](col, args_words, args_at, call.args.count, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what they converted)
    _ = by_velocity^
    _ = by_vorticity^
    _ = by_energy^
    _ = by_enstrophy^
