# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""pde.navier_stokes_2d, pde.navier_stokes_3d and their transposes behind the C interface: the call admitted, the fields carried to their Fourier
coefficients, the steps (flow/mode_steps.mojo over flow/incompressible.mojo), the answers.

On two axes the state given is the vorticity and the forcing is that of its equation; on three both are vectors, x first, and what has a
divergence is projected off. A batch is one launch set: the members stand one behind another in every array.

Once a call each, but for the steps. State: none."""
from cde.request import Answers, joined, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from flow.incompressible import Curl, Incompressible, Invariants, MembersAdded, OfStream, Picked, Projected
from flow.mode_steps import ModeSteps, rows_summed
from flow.request import (
    A_FIELD, A_FORCING, A_GRAD, A_GRAD_MORE, A_RATE, F_DT, Given, I_METHOD, I_WITH_RATE, answer_words, every_of, grid_checked, landed, lengths,
    lent_words, positive, refuse_shape, steps_of,
)
from flow.transform import FlowGrid
from stiff.cells import Added
from stiff.column import StiffArgs, StiffColumn, StiffWords


struct FlowCall(Movable):
    """A call read and checked: what both directions share."""

    var where: String
    var axes: Int
    var field: Given
    var rate: Given
    var force: Given
    var lead: List[Int]
    var members: Int
    var parts: Int  # the numbers a point's state was given by: the vorticity, or the vector
    var box: List[Int]
    var grid: FlowGrid
    var dt: Float64
    var steps: Int
    var method: Int
    var force_by: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, where: String) raises:
        self.where = where.copy()
        self.axes = axes
        self.field = Given(a, q, A_FIELD)
        self.rate = Given(a, q, A_RATE)
        self.force = Given(a, q, A_FORCING)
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
        self.grid = FlowGrid(self.box, lengths(a, q, f, axes, where))
        if len(self.rate.shape) > 0 and not same_shape(self.rate.shape, self.lead):
            refuse_shape(self.rate, "viscosity", "no axes, or those of the batch", where)
        self.force_by = 0
        if self.force.address != 0:
            self.force_by = 1
            var own = joined([axes], self.box) if axes == 3 else self.box.copy()
            if not same_shape(self.force.shape, own):
                self.force_by = 2
                if not same_shape(self.force.shape, self.field.shape):
                    refuse_shape(self.force, "forcing", "the shape of one member's " + name + ", or of all of them", where)
        self.dt = positive(f[unsafe_offset=F_DT], "dt", where)
        self.steps = steps_of(q, where)
        self.method = q[unsafe_offset=I_METHOD]
        self.field.checked(name, where, True)
        self.rate.checked("viscosity", where, False)
        if self.force.address != 0:
            self.force.checked("forcing", where, True)

    def velocity_shape(self) -> List[Int]:
        return joined(joined(self.lead, [self.axes]), self.box)

    def by_member(self) -> Int:
        return 1 if len(self.rate.shape) > 0 else 0


struct FlowRun[DEVICE: Bool](Movable):
    """A call's steps, with the forcing and the numbers on the column."""

    var steps: ModeSteps[Incompressible[Self.DEVICE]]
    var y: Int  # the state, and a second one the steps go between
    var other: Int

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], call: FlowCall, pulls: Bool, slopes: Bool) raises:
        var n = call.grid.points
        var right = Incompressible[Self.DEVICE](col, call.grid, call.members, pulls)
        var words = 2 * call.members * call.axes * n
        self.y = col.rent(words)
        self.other = col.rent(words)
        if call.force_by > 0:
            var members = call.members if call.force_by == 2 else 1
            right.force = col.rent(2 * members * call.axes * n)
            var made = lent_words(col, call.force)
            _stated(col, right, call, made, members, self.other, right.force)
            right.force_by = call.force_by
            if pulls:
                right.force_bar = col.rent(words, True)
        var given = lent_words(col, call.field)
        _stated(col, right, call, given, call.members, self.other, self.y)
        var rate = lent_words(col, call.rate)
        self.steps = ModeSteps[Incompressible[Self.DEVICE]](col, right^, call.grid, call.members, call.axes, rate, call.rate.count, call.by_member(),
                                                            0, call.method, call.dt, pulls, slopes)


def _stated[DEVICE: Bool](mut col: StiffColumn[DEVICE], mut right: Incompressible[DEVICE], call: FlowCall, fields: Int, members: Int, room: Int,
                          into: Int) raises:
    """The coefficients `into` of the velocities that the real fields given state: of a vorticity, or the vector's part without divergence."""
    var n = call.grid.points
    var g = call.grid.args()
    right.passes.coefficients(col, fields, members, call.parts, room)
    if call.axes == 2:
        col.cells[OfStream[True]](members * n, 16, g, StiffWords(a=into, b=room))
    else:
        col.cells[Projected[False]](members * n, 30, g, StiffWords(a=into, b=room))


def _stated_back[DEVICE: Bool](mut col: StiffColumn[DEVICE], mut right: Incompressible[DEVICE], call: FlowCall, spectra: Int, members: Int, room: Int,
                               into: Int) raises:
    """The transpose of `_stated`: the gradient in the real fields given, of the one in the velocities' coefficients."""
    var n = call.grid.points
    var g = call.grid.args()
    if call.axes == 2:
        col.cells[Curl[True]](members * n, 16, g, StiffWords(a=room, b=spectra))
    else:
        col.cells[Projected[False]](members * n, 30, g, StiffWords(a=room, b=spectra))
    right.passes.fields_of(col, room, members, call.parts, into)


def navier_stokes[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, result: Int) raises:
    var call = FlowCall(a, q, f, axes, String("mojolearn.pde.navier_stokes_") + String(axes) + "d")
    var col = StiffColumn[DEVICE]()
    var there = call.field.there or call.rate.there or call.force.there
    var answers = Answers(there)
    var n = call.grid.points
    var m = call.members
    var vorticity = answers.place("vorticity", call.field.shape) if axes == 2 else 0
    var velocity = answers.place("velocity", call.velocity_shape())
    var energy = answers.place("energy", call.lead)
    var enstrophy = answers.place("enstrophy", call.lead)
    var run = FlowRun[DEVICE](col, call, False, False)
    var last = run.steps.forward(col, 0, call.steps, run.y, run.other)
    var room = run.other if last == run.y else run.y
    var terms = col.rent(2 * m * n)
    col.cells[Invariants](2 * m * n, 12, call.grid.args(s3=Float32(1.0 / Float64(n))), StiffWords(a=terms, b=last))
    var sums = rows_summed(col, terms, 2 * m, n)
    var energy_words = answer_words(col, energy, m, there)
    var enstrophy_words = answer_words(col, enstrophy, m, there)
    col.cells[Picked](m, 1, StiffArgs(i0=0, i1=2), StiffWords(a=energy_words, b=sums))
    col.cells[Picked](m, 1, StiffArgs(i0=1, i1=2), StiffWords(a=enstrophy_words, b=sums))
    var velocity_words = answer_words(col, velocity, m * axes * n, there)
    run.steps.right.passes.fields_of(col, last, m, axes, velocity_words)
    if axes == 2:
        var words = answer_words(col, vorticity, m * n, there)
        col.cells[Curl[False]](m * n, 12, call.grid.args(), StiffWords(a=room, b=last))
        run.steps.right.passes.fields_of(col, room, m, 1, words)
        landed(col, words, vorticity, m * n, there)
    landed(col, velocity_words, velocity, m * axes * n, there)
    landed(col, energy_words, energy, m, there)
    landed(col, enstrophy_words, enstrophy, m, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()


def navier_stokes_vjp[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, axes: Int, result: Int) raises:
    """The steps again with what their transposes read, and the transposes."""
    var call = FlowCall(a, q, f, axes, String("mojolearn.pde.navier_stokes_") + String(axes) + "d_vjp")
    var by_velocity = Given(a, q, A_GRAD)
    var by_vorticity = Given(a, q, A_GRAD_MORE)
    if by_velocity.address == 0 and by_vorticity.address == 0:
        raise Error("TypeError: " + call.where + ": give grad_velocity" + (String(", grad_vorticity or both") if axes == 2 else String("")))
    if by_velocity.address != 0 and not same_shape(by_velocity.shape, call.velocity_shape()):
        refuse_shape(by_velocity, "grad_velocity", "the shape of the velocity answered", call.where)
    if by_vorticity.address != 0 and not same_shape(by_vorticity.shape, call.field.shape):
        refuse_shape(by_vorticity, "grad_vorticity", "the shape of vorticity0", call.where)
    var every = every_of(q, call.where)
    var with_rate = q[unsafe_offset=I_WITH_RATE] != 0
    var col = StiffColumn[DEVICE]()
    var there = call.field.there or call.rate.there or call.force.there or by_velocity.there or by_vorticity.there
    var answers = Answers(there)
    var n = call.grid.points
    var m = call.members
    var words = 2 * m * axes * n
    var field_at = answers.place(String("grad_vorticity0") if axes == 2 else String("grad_velocity0"), call.field.shape)
    var rate_at = answers.place("grad_viscosity", call.rate.shape) if with_rate else 0
    var force_at = answers.place("grad_forcing", call.force.shape) if call.force_by > 0 else 0
    var run = FlowRun[DEVICE](col, call, True, with_rate)
    # the gradient in the last state's coefficients
    var lam = col.rent(words, by_velocity.address == 0)
    var room = col.rent(words)
    if by_velocity.address != 0:
        var given = lent_words(col, by_velocity)
        run.steps.right.passes.coefficients(col, given, m, axes, lam)
    if by_vorticity.address != 0:
        var given = lent_words(col, by_vorticity)
        run.steps.right.passes.coefficients(col, given, m, 1, room)
        var more = col.rent(words)
        col.cells[OfStream[False]](m * n, 12, call.grid.args(), StiffWords(a=more, b=room))  # (the transpose of the curl)
        col.cells[Added](words, 1, StiffArgs(), StiffWords(a=lam, b=lam, c=more))
    run.steps.backward(col, call.steps, every, run.y, run.other, lam)
    var field_words = answer_words(col, field_at, call.field.count, there)
    _stated_back(col, run.steps.right, call, lam, m, room, field_words)
    landed(col, field_words, field_at, call.field.count, there)
    if with_rate:
        var rate_words = answer_words(col, rate_at, call.rate.count, there)
        run.steps.rate_gradient(col, rate_words)
        landed(col, rate_words, rate_at, call.rate.count, there)
    if call.force_by > 0:
        var bar = run.steps.right.force_bar
        var members = m
        if call.force_by == 1:
            members = 1
            if m > 1:
                bar = col.rent(2 * axes * n)
                col.cells[MembersAdded](2 * axes * n, m, StiffArgs(i0=2 * axes * n, i1=m), StiffWords(a=bar, b=run.steps.right.force_bar))
        var force_words = answer_words(col, force_at, call.force.count, there)
        _stated_back(col, run.steps.right, call, bar, members, room, force_words)
        landed(col, force_words, force_at, call.force.count, there)
    run.steps.right.passes.release(col)
    answers.mint(result)
    col.close()
