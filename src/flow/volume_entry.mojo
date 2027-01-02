# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""pde.finite_volume and its transpose behind the C interface: the call admitted, the steps of flow/volumes.mojo walked by flow/march.mojo, the answers.

Once a call each, but for the steps. Beside the word a given array has (flow/request.mojo `Given.checked`) two or three come home before the steps: whether the
density and the pressure, or the depth, are above 0, and a given gamma above 1 or g above 0. Every number is a word W (pkpd/width_steps.mojo), chosen once a call.
State: none."""
from cde.request import joined, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from flow.darcy import SharedRows
from flow.fluxes import SYSTEM_EULER
from flow.incompressible import MembersAdded
from flow.march import copied, marched, marched_back
from flow.mode_steps import rates_summed
from flow.request import (
    A_CORIOLIS, A_FIELD, A_FORCING, A_GAMMA, A_GRAD, A_GRAVITY, A_RATE, F_DT, FlowAnswers, Given, I_EDGE, I_FLUX, I_METHOD, I_SIDES, I_SYSTEM, above, answer_words, axes_of,
    by_member_or_one, every_of, landed, lengths, lent_words, positive, refuse_shape, steps_of,
)
from flow.transform import FlowGrid
from flow.volumes import NumbersLaid, Volumes, number_room
from pkpd.width_steps import oword
from stiff.column import StiffArgsOf, StiffColumn, StiffWords, word_bytes

# what the system's number is where none is given: air's gamma, and g in metres and seconds
comptime _GAMMA = Float64(1.4)
comptime _GRAVITY = Float64(9.81)


struct VolumeCall[W: DType](Movable):
    """A call read and checked: what both directions share."""

    var where: String
    var system: Int
    var axes: Int
    var fields: Int
    var field: Given[Self.W]
    var bed: Given[Self.W]
    var force: Given[Self.W]
    var number: Given[Self.W]  # gamma, or g
    var turn: Given[Self.W]  # the Coriolis parameter
    var lead: List[Int]
    var box: List[Int]
    var members: Int
    var g: StiffArgsOf[Self.W]
    var dt: Float64
    var steps: Int
    var flux: Int
    var edge: Int
    var stages: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.where = where.copy()
        self.system = q[unsafe_offset=I_SYSTEM]
        self.axes = axes_of(q, where)
        self.field = Given[Self.W](a, q, A_FIELD)
        self.bed = Given[Self.W](a, q, A_RATE)
        self.force = Given[Self.W](a, q, A_FORCING)
        var gas = self.system == SYSTEM_EULER
        self.number = Given[Self.W](a, q, A_GAMMA if gas else A_GRAVITY)
        self.turn = Given[Self.W](a, q, A_CORIOLIS)
        if not gas and self.axes > 2:
            raise Error("ValueError: " + where + ": the shallow water has one axis or two: grid_axes must be 1 or 2, got " + String(self.axes))
        if gas and a[unsafe_offset=A_GRAVITY] != 0:
            raise Error("ValueError: " + where + ": gravity is the shallow water's number: system='shallow_water'")
        if not gas and a[unsafe_offset=A_GAMMA] != 0:
            raise Error("ValueError: " + where + ": gamma is the gas' number: system='euler'")
        self.fields = self.axes + (2 if gas else 1)
        var rank = len(self.field.shape)
        if rank < self.axes + 1 or self.field.shape[rank - self.axes - 1] != self.fields:
            refuse_shape(self.field, "state0", String("the shape (..., ") + String(self.fields) + ", grid): " + (
                String("the density, the momentum along each axis and the energy") if gas else String("the depth and the momentum along each axis")), where)
        self.lead = lead_of(self.field.shape, self.axes + 1)
        self.members = f5_count(self.lead)
        if self.members < 1:
            refuse_shape(self.field, "state0", "a member or more", where)
        self.box = List[Int]()
        for k in range(rank - self.axes, rank):  # small-loop(the axes)
            if self.field.shape[k] < 4:
                refuse_shape(self.field, "state0", "four cells or more an axis", where)
            self.box.append(self.field.shape[k])
        var side = lengths[Self.W](a, q, f, self.axes, where)
        var grid = FlowGrid[Self.W](self.box, side)
        self.g = grid.args(i4=q[unsafe_offset=I_SIDES])
        var over = SIMD[Self.W, 4](oword[Self.W](1.0))
        for k in range(self.axes):  # small-loop(the axes)
            over[3 - self.axes + k] = oword[Self.W](Float64(self.box[k]) / side[k])
        self.g.s0 = over[0]
        self.g.s1 = over[1]
        self.g.s2 = over[2]
        if self.number.address != 0:
            var name = String("gamma") if gas else String("gravity")
            by_member_or_one(self.number, self.lead, name, where)
            self.number.checked(name, where, False)
        if self.turn.address != 0:
            if gas or self.axes != 2:
                raise Error("ValueError: " + where + ": coriolis turns the shallow water of two axes: system='shallow_water', grid_axes=2")
            by_member_or_one(self.turn, self.lead, "coriolis", where)
            self.turn.checked("coriolis", where, True)
        if self.bed.address != 0:
            if gas:
                raise Error("ValueError: " + where + ": bathymetry is the shallow water's bed: system='shallow_water'")
            if not same_shape(self.bed.shape, self.box) and not same_shape(self.bed.shape, joined(self.lead, self.box)):
                refuse_shape(self.bed, "bathymetry", "the grid's shape, or a grid for each member of the batch", where)
            self.bed.checked("bathymetry", where, True)
        if self.force.address != 0:
            if not same_shape(self.force.shape, self.field.shape) and not same_shape(self.force.shape, joined([self.fields], self.box)):
                refuse_shape(self.force, "forcing", "the shape of one member's state0, or of all of them", where)
            self.force.checked("forcing", where, True)
        self.dt = positive[Self.W](f[unsafe_offset=F_DT], "dt", where)
        self.steps = steps_of(q, where)
        self.flux = q[unsafe_offset=I_FLUX]
        self.edge = q[unsafe_offset=I_EDGE]
        self.stages = q[unsafe_offset=I_METHOD]
        self.field.checked("state0", where, True)

    def there(self) -> Bool:
        return self.field.there or self.bed.there or self.force.there or self.number.there or self.turn.there

    def cells(self) -> Int:
        return self.members * self.g.n

    def run[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], state: Int, pulls: Bool) raises -> Volumes[DEVICE, Self.W]:
        """The steps, with the systems' numbers, the bed (one a member) and the forcing on the column; refused where `state`, state0 there, is no state of the
        system."""
        var gas = self.system == SYSTEM_EULER
        var numbers = col.room[Self.W](2 * self.members)
        var number = lent_words(col, self.number) if self.number.address != 0 else 0
        var turn = lent_words(col, self.turn) if self.turn.address != 0 else 0
        var by_air = StiffArgsOf[Self.W](i0=1 if self.number.count > 1 else 0, i1=1 if self.turn.count > 1 else 0, i2=1 if number != 0 else 0,
                                         i3=1 if turn != 0 else 0, s0=oword[Self.W](_GAMMA if gas else _GRAVITY))
        col.word_cells[NumbersLaid[Self.W]](self.members, 2, by_air, StiffWords(a=numbers, b=number, c=turn))
        if number != 0:
            above[Self.W](col, number, 1, self.number.count, 0, 1 if gas else 0, String("gamma") if gas else String("gravity"), self.where)
        var bed = 0
        if self.bed.address != 0:
            var given = lent_words(col, self.bed)
            bed = given
            if self.bed.count != self.cells():
                bed = col.room[Self.W](self.cells())
                col.word_cells[SharedRows[Self.W]](self.cells(), 1, StiffArgsOf[Self.W](n=self.g.n), StiffWords(a=bed, b=given))
        var force = lent_words(col, self.force) if self.force.address != 0 else 0
        var by = 0
        if force != 0:
            by = 2 if self.force.count == self.field.count else 1
        var made = Volumes[DEVICE, Self.W](col, self.system, self.flux, self.edge, self.stages, self.members, self.fields, self.g, oword[Self.W](self.dt), numbers,
                                           turn != 0, bed, force, by, pulls, pulls and number != 0)
        var apart = self.fields * self.g.n
        above[Self.W](col, state, self.members, self.g.n, apart, 0, String("the density of state0") if gas else String("the depth of state0"), self.where)
        if gas:
            made.primitives(col, state)
            above[Self.W](col, made.q + word_bytes[Self.W]() * (self.fields - 1) * self.g.n, self.members, self.g.n, apart, 0, "the pressure of state0", self.where)
        return made^


def finite_volume[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = VolumeCall[W](a, q, f, String("mojolearn.pde.finite_volume"))
    var col = StiffColumn[DEVICE]()
    var there = call.there()
    var answers = FlowAnswers[W](there)
    var count = call.field.count
    var state = answers.place("state", call.field.shape)
    var given = lent_words(col, call.field)
    var run = call.run(col, given, False)
    var y = col.room[W](count)
    var other = col.room[W](count)
    copied[W](col, y, given, count)
    var last = marched(run, col, 0, call.steps, y, other)
    var words = answer_words[W](col, state, count, there)
    copied[W](col, words, last, count)
    landed[W](col, words, state, count, there)
    col.wait()
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what it converted)


def _summed[DEVICE: Bool, W: DType, //](mut col: StiffColumn[DEVICE], bars: Int, members: Int, given: Given[W], at: Int, there: Bool) raises:
    """The answer at `at`, the gradient in an argument that every member has of its own, or that they share, out of each member's, `bars`."""
    var words = answer_words[W](col, at, given.count, there)
    col.word_cells[MembersAdded[W]](given.count, members, StiffArgsOf[W](i0=given.count, i1=members), StiffWords(a=words, b=bars))
    landed[W](col, words, at, given.count, there)


def _number_summed[DEVICE: Bool, W: DType, //](mut col: StiffColumn[DEVICE], bars: Int, members: Int, wide: Int, given: Given[W], at: Int, there: Bool) raises:
    """The same of one number for all or one a member, out of `wide` parts a member."""
    var words = answer_words[W](col, at, given.count, there)
    rates_summed(col, bars, members, 1, wide, given.count > 1, False, oword[W](1.0), words)
    landed[W](col, words, at, given.count, there)


def finite_volume_vjp[DEVICE: Bool, W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The steps again and the transpose of each."""
    var call = VolumeCall[W](a, q, f, String("mojolearn.pde.finite_volume_vjp"))
    var bar = Given[W](a, q, A_GRAD)
    if not same_shape(bar.shape, call.field.shape):
        refuse_shape(bar, "grad_state", "the shape of state0", call.where)
    var every = every_of(q, call.where)
    var col = StiffColumn[DEVICE]()
    var there = call.there() or bar.there
    var answers = FlowAnswers[W](there)
    var count = call.field.count
    var gas = call.system == SYSTEM_EULER
    var state_at = answers.place("grad_state0", call.field.shape)
    var bed_at = answers.place("grad_bathymetry", call.bed.shape) if call.bed.address != 0 else 0
    var force_at = answers.place("grad_forcing", call.force.shape) if call.force.address != 0 else 0
    var number_at = answers.place(String("grad_gamma") if gas else String("grad_gravity"), call.number.shape) if call.number.address != 0 else 0
    var turn_at = answers.place("grad_coriolis", call.turn.shape) if call.turn.address != 0 else 0
    var given = lent_words(col, call.field)
    var run = call.run(col, given, True)
    var y = col.room[W](count)
    var other = col.room[W](count)
    var lam = col.room[W](count)
    copied[W](col, y, given, count)
    var bars = lent_words(col, bar)
    copied[W](col, lam, bars, count)
    marched_back(run, col, call.steps, every, y, other, lam)
    var words = answer_words[W](col, state_at, count, there)
    copied[W](col, words, lam, count)
    landed[W](col, words, state_at, count, there)
    if bed_at != 0:
        _summed(col, run.bed_bar, call.cells() // call.bed.count, call.bed, bed_at, there)
    if force_at != 0:
        _summed(col, run.force_bar, count // call.force.count, call.force, force_at, there)
    if number_at != 0:
        _number_summed(col, run.number_bar, call.members, number_room(call.g.n), call.number, number_at, there)
    if turn_at != 0:
        _number_summed(col, run.turn_bar, call.members, call.g.n, call.turn, turn_at, there)
    col.wait()
    answers.mint(result)
    col.close()
    _ = call^  # (the launches read what they converted)
    _ = bar^
