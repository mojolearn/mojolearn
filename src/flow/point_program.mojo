# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A CALLER'S PROGRAM AT EVERY POINT OF A GRID (lane S15): a saved program of (t, values, args) that answers a few numbers, an evaluation a thread,
by the library's one evaluator (usermodel/eval.mojo), and its pullback. What the values are (`READS`):
  READS_FIELDS  the fields there, as many as it answers: a reaction, or a closure, whose fields are the velocity's gradient
  READS_PLACE   the point's own place, x first: a forcing
The fields are read and written two a complex number, as the transforms carry them (flow/transform.mojo).

WORDS: an evaluation's scratch is the program's slots, twice that where it is pulled back: as many as points. The plan's inputs are its first
slots in their order: t, the values, args. Every number is a word W (pkpd/width_steps.mojo); in float64 the program's own numbers are those that were
written and not what float32 made of them (`PointPlan`).

CARE: one launch an evaluation; a pullback one, and one more where args' gradient is asked, which is summed once, at the end. State: none."""
from autograd.program_literals import ProgramLiterals
from core.width_words import unum
from flow.mode_steps import rows_summed
from flow.transform import FlowGrid, pairs_of
from optimize.asked_programs import GivenProgram
from optimize.stepper_call import stepper_checked, stepper_plan, stepper_wrong
from pde.pde_body import pde_coord
from pkpd.width_steps import WPtr, oa, oint, om, oword
from stiff.column import DPtr, IPtr, StiffArgsOf, StiffColumn, StiffWordCell, StiffWords
from usermodel.eval import um_adjoints_zeroed, um_backward, um_forward, um_header, um_ref
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUT, UH_OUTN, UH_SLOTS

comptime READS_FIELDS = 0
comptime READS_PLACE = 1


@always_inline
def _evaluated[W: DType, //, READS: Int](u: Int, g: StiffArgsOf[W], fields: WPtr[W], args: WPtr[W], plan: WPtr[W], scr: WPtr[W]):
    """The program at point u: n the points, i0 .. i3 the grid, i4 its answers, i5 twice args' numbers and 1 where each member has its own, i6 the
    scratch's words a point, s0 the time, s1 .. s3 the spacings along x, y and z."""
    var member = u // g.n
    var i = u - member * g.n
    scr[unsafe_offset=0] = g.s0
    var at = 1
    comptime if READS == READS_PLACE:
        for c in range(g.i3):  # small-loop(the directions)
            var wide = g.s1 if c == 0 else (g.s2 if c == 1 else g.s3)
            scr[unsafe_offset=at] = om(oint[W](pde_coord(i, g.i1, g.i2, 2 - c)), wide)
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
    um_forward[W](plan, scr)


struct PointValue[W: DType, READS: Int](StiffWordCell):
    """a [members, pairs, n] = s the program's answers at the fields b; c args, d the plan, e the scratch."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var scr = e.unsafe_offset(u * g.i6)
        _evaluated[Self.READS](u, g, b, c, d, scr)
        var made = um_ref[Self.E](d, scr, um_header[Self.E](d, UH_OUT))
        var member = u // g.n
        var i = u - member * g.n
        for k in range(2 * pairs_of(g.i4)):  # small-loop(the answers, and the empty half of an odd count)
            var at = 2 * ((member * pairs_of(g.i4) + k // 2) * g.n + i) + k % 2
            a[unsafe_offset=at] = made[unsafe_offset=k] if k < g.i4 else unum[Self.E, 0.0]()


struct PointPull[W: DType, READS: Int](StiffWordCell):
    """The gradient a in the fields b of the one in the answers, f; those of every input stay in the scratch."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var scr = e.unsafe_offset(u * g.i6)
        _evaluated[Self.READS](u, g, b, c, d, scr)
        var adj = um_adjoints_zeroed[Self.E](d, scr)
        var member = u // g.n
        var i = u - member * g.n
        var first = member * pairs_of(g.i4)
        var answer = um_header[Self.E](d, UH_OUT)
        if answer >= 0:  # (else a constant of the program)
            for k in range(g.i4):  # small-loop(the answers)
                adj[unsafe_offset=answer + k] = f[unsafe_offset=2 * ((first + k // 2) * g.n + i) + k % 2]
            um_backward[Self.E](d, scr)
        comptime if Self.READS == READS_FIELDS:
            for k in range(2 * pairs_of(g.i4)):  # small-loop(the fields)
                a[unsafe_offset=2 * ((first + k // 2) * g.n + i) + k % 2] = adj[unsafe_offset=1 + k] if k < g.i4 else unum[Self.E, 0.0]()


struct ArgsGained[W: DType](StiffWordCell):
    """a [members, args, n] += a point's gradient in args, which stands at word i0 of its scratch b of i6 words; i5 args' numbers."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var row = u // g.n
        var member = row // g.i5
        var point = member * g.n + (u - row * g.n)
        a[unsafe_offset=u] = oa(a[unsafe_offset=u], b[unsafe_offset=point * g.i6 + g.i0 + row - member * g.i5])


struct ArgsSummed[W: DType](StiffWordCell):
    """a [.., i5] = the sum over the members of b [i0, i5], or b where each has its own (i1); i2 1: added to a."""

    comptime E = Self.W

    @staticmethod
    def run(u: Int, g: StiffArgsOf[Self.E], a: WPtr[Self.E], b: WPtr[Self.E], c: WPtr[Self.E], d: WPtr[Self.E], e: WPtr[Self.E], f: WPtr[Self.E],
            p: IPtr, q: IPtr, w: DPtr):
        var sum = a[unsafe_offset=u] if g.i2 != 0 else unum[Self.E, 0.0]()
        if g.i1 != 0:
            a[unsafe_offset=u] = oa(sum, b[unsafe_offset=u])
            return
        for m in range(g.i0):  # small-loop(the members)
            sum = oa(sum, b[unsafe_offset=m * g.i5 + u])
        a[unsafe_offset=u] = sum


struct PointPlan(Copyable, Movable):
    """A program's plan and the numbers that float32 rounded in it (optimize/asked_programs.mojo `GivenProgram`). Empty: not given."""

    var words: List[Float32]
    var wide: ProgramLiterals

    def __init__(out self):
        self.words = List[Float32]()
        self.wide = ProgramLiterals()

    def __init__(out self, handle: Int, name: String, values: Int, nargs: Int, answers: Int, where: String) raises:
        """Of a program of (t, `values` numbers, `nargs` numbers) that answers `answers`, or its refusal. Once a call."""
        var given = GivenProgram(handle)
        self.words = stepper_checked(given.take(where, stepper_wrong(name)), name, values, nargs, where, False)
        self.wide = given.wide.copy()
        var made = um_plan_header(self.words, UH_OUTN)
        if made != answers:
            raise Error("ValueError: " + where + ": the program of " + name + " answers " + String(made) + " numbers; a point takes " + String(answers))

    def given(self) -> Bool:
        return len(self.words) > 0


struct PointProgram[DEVICE: Bool, W: DType, READS: Int](Movable):
    """A program over `members` grids."""

    comptime Args = StiffArgsOf[Self.W]

    var members: Int
    var shared: StiffArgsOf[Self.W]  # what every launch says but the time
    var args: Int
    var nargs: Int
    var inputs: Int  # the values
    var plan: Int
    var scratch: Int
    var gained: Int  # args' gradient a point; 0: not asked

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], plan: PointPlan, grid: FlowGrid[Self.W], length: List[Float64], members: Int,
                 answers: Int, args: Int, nargs: Int, each: Bool, pulls: Bool, with_args: Bool) raises:
        """`args`: where the nargs numbers, or those of every member (`each`), stand on the column."""
        var slots = um_plan_header(plan.words, UH_SLOTS)
        self.members = members
        self.shared = Self.Args(n=grid.points, i0=grid.n0, i1=grid.n1, i2=grid.n2, i3=grid.axes, i4=answers, i5=2 * nargs + (1 if each else 0),
                                i6=2 * slots if pulls else slots)
        comptime if Self.READS == READS_PLACE:
            var wide = SIMD[Self.W, 4](unum[Self.W, 0.0]())
            for c in range(grid.axes):  # small-loop(the directions, x the last axis)
                var a = grid.axes - 1 - c
                wide[c] = oword[Self.W](length[a] / Float64(grid.extent(a)))
            self.shared.s1 = wide[0]
            self.shared.s2 = wide[1]
            self.shared.s3 = wide[2]
        self.args = args
        self.nargs = nargs
        self.inputs = grid.axes if Self.READS == READS_PLACE else answers
        var words = List[Scalar[Self.W]]()
        stepper_plan(words, plan.words, plan.wide)
        self.plan = col.put[Self.W](words)
        self.scratch = col.room[Self.W](members * grid.points * self.shared.i6)
        self.gained = col.room[Self.W](members * nargs * grid.points, True) if with_args and nargs > 0 else 0

    def _at(self, t: Scalar[Self.W]) -> StiffArgsOf[Self.W]:
        var g = self.shared
        g.s0 = t
        return g

    def value(self, mut col: StiffColumn[Self.DEVICE], t: Scalar[Self.W], fields: Int, into: Int) raises:
        """The answers at the time t, two a complex number."""
        col.word_cells[PointValue[Self.W, Self.READS]](self.members * self.shared.n, 4 * self.shared.i6, self._at(t),
                                                       StiffWords(a=into, b=fields, c=self.args, d=self.plan, e=self.scratch))

    def pulled(self, mut col: StiffColumn[Self.DEVICE], t: Scalar[Self.W], fields: Int, given: Int, into: Int) raises:
        """The gradient in the fields of the one in the answers; args' gains its part."""
        var points = self.members * self.shared.n
        col.word_cells[PointPull[Self.W, Self.READS]](points, 8 * self.shared.i6, self._at(t),
                                                      StiffWords(a=into, b=fields, c=self.args, d=self.plan, e=self.scratch, f=given))
        if self.gained != 0:
            var g = Self.Args(n=self.shared.n, i0=self.shared.i6 // 2 + 1 + self.inputs, i5=self.nargs, i6=self.shared.i6)
            col.word_cells[ArgsGained[Self.W]](points * self.nargs, 2, g, StiffWords(a=self.gained, b=self.scratch))

    def args_gradient(self, mut col: StiffColumn[Self.DEVICE], into: Int, adds: Bool) raises:
        """Of args' own shape, after the last pullback; added to what is there (`adds`)."""
        var sums = rows_summed[Self.W](col, self.gained, self.members * self.nargs, self.shared.n)
        var each = self.shared.i5 % 2
        var g = Self.Args(i0=self.members, i1=each, i2=1 if adds else 0, i5=self.nargs)
        col.word_cells[ArgsSummed[Self.W]](self.nargs * (self.members if each == 1 else 1), self.members, g, StiffWords(a=into, b=sums))
