# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""pde.finite_volume and its transpose behind the C interface: the call admitted, the steps of flow/volumes.mojo walked by flow/march.mojo, the answers.

Once a call each, but for the steps. State: none."""
from checks.numerics import _nd_inf
from cde.request import Answers, joined, lead_of, same_shape
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count
from flow.darcy import SharedRows
from flow.fluxes import SYSTEM_EULER
from flow.incompressible import MembersAdded
from flow.march import copied, marched, marched_back
from flow.request import (
    A_FIELD, A_FORCING, A_GRAD, A_RATE, F_CORIOLIS, F_DT, F_GAMMA, F_GRAVITY, Given, I_EDGE, I_FLUX, I_METHOD, I_SIDES, I_SYSTEM, answer_words, axes_of, every_of, landed,
    lengths, lent_words, positive, refuse_shape, steps_of,
)
from flow.transform import FlowGrid
from flow.volumes import Volumes
from stiff.column import StiffArgs, StiffColumn, StiffWords


struct VolumeCall(Movable):
    """A call read and checked: what both directions share."""

    var where: String
    var system: Int
    var axes: Int
    var fields: Int
    var field: Given
    var bed: Given
    var force: Given
    var lead: List[Int]
    var box: List[Int]
    var members: Int
    var g: StiffArgs
    var dt: Float64
    var steps: Int
    var turn: Float32
    var flux: Int
    var edge: Int
    var stages: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.where = where.copy()
        self.system = q[unsafe_offset=I_SYSTEM]
        self.axes = axes_of(q, where)
        self.field = Given(a, q, A_FIELD)
        self.bed = Given(a, q, A_RATE)
        self.force = Given(a, q, A_FORCING)
        var gas = self.system == SYSTEM_EULER
        if not gas and self.axes > 2:
            raise Error("ValueError: " + where + ": the shallow water has one axis or two: grid_axes must be 1 or 2, got " + String(self.axes))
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
        var side = lengths(a, q, f, self.axes, where)
        var grid = FlowGrid(self.box, side)
        self.g = grid.args(i4=q[unsafe_offset=I_SIDES])
        var over = SIMD[DType.float32, 4](1.0)
        for k in range(self.axes):  # small-loop(the axes)
            over[3 - self.axes + k] = Float32(Float64(self.box[k]) / side[k])
        self.g.s0 = over[0]
        self.g.s1 = over[1]
        self.g.s2 = over[2]
        if gas:
            self.g.s3 = Float32(positive(f[unsafe_offset=F_GAMMA], "gamma", where))
            if not (self.g.s3 > Float32(1)):
                raise Error("ValueError: " + where + ": gamma must be above 1, got " + String(f[unsafe_offset=F_GAMMA]))
        else:
            self.g.s3 = Float32(positive(f[unsafe_offset=F_GRAVITY], "gravity", where))
        self.turn = Float32(f[unsafe_offset=F_CORIOLIS])
        if not (abs(self.turn) < _nd_inf()):
            raise Error("ValueError: " + where + ": coriolis must be finite")
        if self.turn != Float32(0) and (gas or self.axes != 2):
            raise Error("ValueError: " + where + ": coriolis turns the shallow water of two axes: system='shallow_water', grid_axes=2")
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
        self.dt = positive(f[unsafe_offset=F_DT], "dt", where)
        self.steps = steps_of(q, where)
        self.flux = q[unsafe_offset=I_FLUX]
        self.edge = q[unsafe_offset=I_EDGE]
        self.stages = q[unsafe_offset=I_METHOD]
        self.field.checked("state0", where, True)

    def there(self) -> Bool:
        return self.field.there or self.bed.there or self.force.there

    def cells(self) -> Int:
        return self.members * self.g.n

    def run[DEVICE: Bool](self, mut col: StiffColumn[DEVICE], pulls: Bool) raises -> Volumes[DEVICE]:
        """The steps, with the bed (one a member) and the forcing on the column."""
        var bed = 0
        if self.bed.address != 0:
            var given = lent_words(col, self.bed)
            bed = given
            if self.bed.count != self.cells():
                bed = col.rent(self.cells())
                col.cells[SharedRows](self.cells(), 1, StiffArgs(n=self.g.n), StiffWords(a=bed, b=given))
        var force = lent_words(col, self.force) if self.force.address != 0 else 0
        var by = 0
        if force != 0:
            by = 2 if self.force.count == self.field.count else 1
        return Volumes[DEVICE](col, self.system, self.flux, self.edge, self.stages, self.members, self.fields, self.g, Float32(self.dt), self.turn, bed, force, by, pulls)


def finite_volume[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var call = VolumeCall(a, q, f, String("mojolearn.pde.finite_volume"))
    var col = StiffColumn[DEVICE]()
    var there = call.there()
    var answers = Answers(there)
    var count = call.field.count
    var state = answers.place("state", call.field.shape)
    var run = call.run(col, False)
    var y = col.rent(count)
    var other = col.rent(count)
    var given = lent_words(col, call.field)
    copied(col, y, given, count)
    var last = marched(run, col, 0, call.steps, y, other)
    var words = answer_words(col, state, count, there)
    copied(col, words, last, count)
    landed(col, words, state, count, there)
    col.wait()
    answers.mint(result)
    col.close()


def _summed[DEVICE: Bool](mut col: StiffColumn[DEVICE], bars: Int, members: Int, given: Given, at: Int, there: Bool) raises:
    """The answer at `at`, the gradient in an argument that every member has of its own, or that they share, out of each member's, `bars`."""
    var words = answer_words(col, at, given.count, there)
    col.cells[MembersAdded](given.count, members, StiffArgs(i0=given.count, i1=members), StiffWords(a=words, b=bars))
    landed(col, words, at, given.count, there)


def finite_volume_vjp[DEVICE: Bool](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """The steps again and the transpose of each."""
    var call = VolumeCall(a, q, f, String("mojolearn.pde.finite_volume_vjp"))
    var bar = Given(a, q, A_GRAD)
    if not same_shape(bar.shape, call.field.shape):
        refuse_shape(bar, "grad_state", "the shape of state0", call.where)
    var every = every_of(q, call.where)
    var col = StiffColumn[DEVICE]()
    var there = call.there() or bar.there
    var answers = Answers(there)
    var count = call.field.count
    var state_at = answers.place("grad_state0", call.field.shape)
    var bed_at = answers.place("grad_bathymetry", call.bed.shape) if call.bed.address != 0 else 0
    var force_at = answers.place("grad_forcing", call.force.shape) if call.force.address != 0 else 0
    var run = call.run(col, True)
    var y = col.rent(count)
    var other = col.rent(count)
    var lam = col.rent(count)
    var given = lent_words(col, call.field)
    copied(col, y, given, count)
    var bars = lent_words(col, bar)
    copied(col, lam, bars, count)
    marched_back(run, col, call.steps, every, y, other, lam)
    var words = answer_words(col, state_at, count, there)
    copied(col, words, lam, count)
    landed(col, words, state_at, count, there)
    if bed_at != 0:
        _summed(col, run.bed_bar, call.cells() // call.bed.count, call.bed, bed_at, there)
    if force_at != 0:
        _summed(col, run.force_bar, count // call.force.count, call.force, force_at, there)
    col.wait()
    answers.mint(result)
    col.close()
