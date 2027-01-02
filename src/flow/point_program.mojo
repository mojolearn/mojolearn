# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S PROGRAM AT EVERY POINT OF A GRID (lane S15): a saved program of (t, values, args) that answers a few numbers, an evaluation a thread,
by the library's one evaluator (usermodel/eval.mojo), and its pullback. What the values are (`READS`):
  READS_FIELDS  the fields there, as many as it answers: a reaction, or a closure, whose fields are the velocity's gradient
  READS_PLACE   the point's own place, x first: a forcing
The fields are read and written two a complex number, as the transforms carry them (flow/transform.mojo).

WORDS: an evaluation's scratch is the program's slots, twice that where it is pulled back: as many as points. The plan's inputs are its first
slots in their order: t, the values, args.

CARE: one launch an evaluation; a pullback one, and one more where args' gradient is asked, which is summed once, at the end. State: none."""
from core.pinned_scalar import pk_a, pk_m
from flow.mode_steps import rows_summed
from flow.transform import FlowGrid, pairs_of
from optimize.asked_programs import GivenProgram
from optimize.stepper_call import stepper_checked, stepper_wrong
from pde.pde_body import pde_coord
from stiff.column import DPtr, FPtr, IPtr, StiffArgs, StiffCell, StiffColumn, StiffWords
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_ref
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUT, UH_OUTN, UH_SLOTS

comptime READS_FIELDS = 0
comptime READS_PLACE = 1


@always_inline
def _evaluated[READS: Int](u: Int, g: StiffArgs, fields: FPtr, args: FPtr, plan: FPtr, scr: FPtr):
    """The program at point u: n the points, i0 .. i3 the grid, i4 its answers, i5 twice args' numbers and 1 where each member has its own, i6 the
    scratch's words a point, s0 the time, s1 .. s3 the spacings along x, y and z."""
    var member = u // g.n
    var i = u - member * g.n
    scr[unsafe_offset=0] = g.s0
    var at = 1
    comptime if READS == READS_PLACE:
        for c in range(g.i3):  # small-loop(the directions)
            var wide = g.s1 if c == 0 else (g.s2 if c == 1 else g.s3)
            scr[unsafe_offset=at] = pk_m(Float32(pde_coord(i, g.i1, g.i2, 2 - c)), wide)
            at += 1
    else:
        var first = member * pairs_of(g.i4)
        for c in range(g.i4):  # small-loop(the fields)
            scr[unsafe_offset=at] = fields[unsafe_offset=2 * ((first + c // 2) * g.n + i) + c % 2]
            at += 1
    var count = g.i5 // 2
    var from_ = member * count if g.i5 % 2 == 1 else 0
    for j in range(count):  # small-loop(args' numbers)
        scr[unsafe_offset=at + j] = args[unsafe_offset=from_ + j]
    um_forward(plan, scr)


struct PointValue[READS: Int](StiffCell):
    """a [members, pairs, n] = s the program's answers at the fields b; c args, d the plan, e the scratch."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var scr = e.unsafe_offset(u * g.i6)
        _evaluated[Self.READS](u, g, b, c, d, scr)
        var made = um_ref(d, scr, um_header(d, UH_OUT))
        var member = u // g.n
        var i = u - member * g.n
        for k in range(2 * pairs_of(g.i4)):  # small-loop(the answers, and the empty half of an odd count)
            var at = 2 * ((member * pairs_of(g.i4) + k // 2) * g.n + i) + k % 2
            a[unsafe_offset=at] = made[unsafe_offset=k] if k < g.i4 else Float32(0)


struct PointPull[READS: Int](StiffCell):
    """The gradient a in the fields b of the one in the answers, f; those of every input stay in the scratch."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var scr = e.unsafe_offset(u * g.i6)
        _evaluated[Self.READS](u, g, b, c, d, scr)
        var adj = um_adjoints_zeroed(d, scr)
        var member = u // g.n
        var i = u - member * g.n
        var first = member * pairs_of(g.i4)
        var answer = um_header(d, UH_OUT)
        if answer >= 0:  # (else a constant of the program)
            for k in range(g.i4):  # small-loop(the answers)
                adj[unsafe_offset=answer + k] = f[unsafe_offset=2 * ((first + k // 2) * g.n + i) + k % 2]
            um_backward(d, scr)
        comptime if Self.READS == READS_FIELDS:
            for k in range(2 * pairs_of(g.i4)):  # small-loop(the fields)
                a[unsafe_offset=2 * ((first + k // 2) * g.n + i) + k % 2] = adj[unsafe_offset=1 + k] if k < g.i4 else Float32(0)


struct ArgsGained(StiffCell):
    """a [members, args, n] += a point's gradient in args, which stands at word i0 of its scratch b of i6 words; i5 args' numbers."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var member = row // g.i5
        var point = member * g.n + (u - row * g.n)
        a[unsafe_offset=u] = pk_a(a[unsafe_offset=u], b[unsafe_offset=point * g.i6 + g.i0 + row - member * g.i5])


struct ArgsSummed(StiffCell):
    """a [.., i5] = the sum over the members of b [i0, i5], or b where each has its own (i1); i2 1: added to a."""

    @staticmethod
    def run(u: Int, g: StiffArgs, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, p: IPtr, q: IPtr, w: DPtr):
        var sum = a[unsafe_offset=u] if g.i2 != 0 else Float32(0)
        if g.i1 != 0:
            a[unsafe_offset=u] = pk_a(sum, b[unsafe_offset=u])
            return
        for m in range(g.i0):  # small-loop(the members)
            sum = pk_a(sum, b[unsafe_offset=m * g.i5 + u])
        a[unsafe_offset=u] = sum


struct PointProgram[DEVICE: Bool, READS: Int](Movable):
    """A program over `members` grids."""

    var members: Int
    var shared: StiffArgs  # what every launch says but the time
    var args: Int
    var nargs: Int
    var inputs: Int  # the values
    var plan: Int
    var scratch: Int
    var gained: Int  # args' gradient a point; 0: not asked

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], var plan: List[Float32], grid: FlowGrid, length: List[Float64], members: Int,
                 answers: Int, args: Int, nargs: Int, each: Bool, pulls: Bool, with_args: Bool) raises:
        """`args`: where the nargs numbers, or those of every member (`each`), stand on the column."""
        var slots = um_plan_header(plan, UH_SLOTS)
        self.members = members
        self.shared = StiffArgs(n=grid.points, i0=grid.n0, i1=grid.n1, i2=grid.n2, i3=grid.axes, i4=answers, i5=2 * nargs + (1 if each else 0),
                                i6=2 * slots if pulls else slots)
        comptime if Self.READS == READS_PLACE:
            var wide: List[Float32] = [Float32(0), Float32(0), Float32(0)]
            for c in range(grid.axes):  # small-loop(the directions, x the last axis)
                var a = grid.axes - 1 - c
                wide[c] = Float32(length[a] / Float64(grid.extent(a)))
            self.shared.s1 = wide[0]
            self.shared.s2 = wide[1]
            self.shared.s3 = wide[2]
        self.args = args
        self.nargs = nargs
        self.inputs = grid.axes if Self.READS == READS_PLACE else answers
        self.plan = col.put(plan)
        self.scratch = col.rent(members * grid.points * self.shared.i6)
        self.gained = col.rent(members * nargs * grid.points, True) if with_args and nargs > 0 else 0

    def _at(self, t: Float32) -> StiffArgs:
        var g = self.shared
        g.s0 = t
        return g

    def value(self, mut col: StiffColumn[Self.DEVICE], t: Float32, fields: Int, into: Int) raises:
        """The answers at the time t, two a complex number."""
        col.cells[PointValue[Self.READS]](self.members * self.shared.n, 4 * self.shared.i6, self._at(t),
                                          StiffWords(a=into, b=fields, c=self.args, d=self.plan, e=self.scratch))

    def pulled(self, mut col: StiffColumn[Self.DEVICE], t: Float32, fields: Int, given: Int, into: Int) raises:
        """The gradient in the fields of the one in the answers; args' gains its part."""
        var points = self.members * self.shared.n
        col.cells[PointPull[Self.READS]](points, 8 * self.shared.i6, self._at(t),
                                         StiffWords(a=into, b=fields, c=self.args, d=self.plan, e=self.scratch, f=given))
        if self.gained != 0:
            var g = StiffArgs(n=self.shared.n, i0=self.shared.i6 // 2 + 1 + self.inputs, i5=self.nargs, i6=self.shared.i6)
            col.cells[ArgsGained](points * self.nargs, 2, g, StiffWords(a=self.gained, b=self.scratch))

    def args_gradient(self, mut col: StiffColumn[Self.DEVICE], into: Int, adds: Bool) raises:
        """Of args' own shape, after the last pullback; added to what is there (`adds`)."""
        var sums = rows_summed(col, self.gained, self.members * self.nargs, self.shared.n)
        var each = self.shared.i5 % 2
        var g = StiffArgs(i0=self.members, i1=each, i2=1 if adds else 0, i5=self.nargs)
        col.cells[ArgsSummed](self.nargs * (self.members if each == 1 else 1), self.members, g, StiffWords(a=into, b=sums))


def point_plan(handle: Int, name: String, values: Int, nargs: Int, answers: Int, where: String) raises -> List[Float32]:
    """The plan of a program of (t, `values` numbers, `nargs` numbers) that answers `answers`, or its refusal. Once a call."""
    var given = GivenProgram(handle)
    var plan = stepper_checked(given.take(where, stepper_wrong(name)), name, values, nargs, where, False)
    if um_plan_header(plan, UH_OUTN) != answers:
        raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(um_plan_header(plan, UH_OUTN)) + " numbers; a point takes "
                    + String(answers))
    return plan^
