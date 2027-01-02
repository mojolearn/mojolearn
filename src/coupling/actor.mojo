# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE PARTICIPANT ON THE COLUMN: its substep's programs (coupling/record.mojo) and their pullbacks, evaluated for every member at once, a thread an
element (stiff/program.mojo `StiffProgram`).

THE WORDS of an evaluation before its scratch: the time, the substep's length, the state, the reads at its start, those at its end (`inputs` numbers), args, and
of a pullback the cotangent. args are laid once a call; the others before each evaluation.

TWO PROGRAMS: the plain one answers the state alone, the full one what it writes too. The last substep of a window is the full one's; where the state is what
is written there is one program.

WITH MATRICES (coupling/implicit.mojo) the plain program answers h f, which a solve makes the state after the substep of, and the full one what is written at
that state. SOLVED says at compile time whether a participant of the run has any (coupling/coupling_entry.mojo reads it off the call once): a run without them
is compiled without a test for them.

CARE: a substep is one load, the program's stages and one or two copies out; nothing is allocated, waited for or read. State: none."""
from autograd.program_literals import ProgramLiterals
from coupling.ask import CoupledAsk
from coupling.cells import LoadSubstep, ReadsPulled
from coupling.implicit import PartSolve
from coupling.record import participant_step
from coupling.words import KIND_IMPLICIT
from stiff.cells import LoadEach, LoadShared
from stiff.column import StiffArgs, StiffColumn, StiffWords
from stiff.program import StiffProgram
from usermodel.lower import um_pull_plan


struct Substep(ImplicitlyCopyable, Movable):
    """Where one substep stands: its time and length, and what part of the window lies before each of its two ends, as the reads follow it."""

    var t: Float32
    var h: Float32
    var early: Float32
    var late: Float32

    def __init__(out self, t: Float32, h: Float32, early: Float32, late: Float32):
        self.t = t
        self.h = h
        self.early = early
        self.late = late


struct Actor[DEVICE: Bool, SOLVED: Bool](Movable):
    var members: Int
    var n: Int
    var reads: Int
    var writes: Int  # numbers the full program answers behind the state
    var written: Int
    var args: Int
    var at: Int  # where its reads begin among a member's `all_reads`
    var all_reads: Int
    var inputs: Int
    var programs: List[StiffProgram[Self.DEVICE]]  # the plain one, and where it writes more the full one
    var pulls: List[StiffProgram[Self.DEVICE]]
    var solves: List[PartSolve[Self.DEVICE]]  # its matrices, where it has them

    def __init__(out self, mut col: StiffColumn[Self.DEVICE], ask: CoupledAsk, which: Int, args: Int, grad: Bool) raises:
        """`args`: where args' numbers stand on the column, one row or a row a member; `grad`: the pullbacks too."""
        ref p = ask.people[which]
        self.members = ask.members
        self.n = p.n
        self.reads = p.reads
        self.writes = p.writes
        self.written = p.written()
        self.args = p.args
        self.at = ask.people[0].reads if which == 1 else 0
        self.all_reads = ask.reads
        self.inputs = 2 + p.n + 2 * p.reads
        self.programs = List[StiffProgram[Self.DEVICE]]()
        self.pulls = List[StiffProgram[Self.DEVICE]]()
        self.solves = List[PartSolve[Self.DEVICE]]()
        var state_too = p.n  # the numbers of the state among the full program's answer
        comptime if Self.SOLVED:
            if p.kind == KIND_IMPLICIT:
                var solve = PartSolve[Self.DEVICE](col, ask, which, grad)
                self.solves.append(solve^)
                state_too = 0
        for form in range(2 if p.writes > 0 else 1):  # small-loop(the plain program and the full one)
            var record = participant_step(p, ask.method, form == 1)
            var wide = ProgramLiterals()
            var plan = record.lowered(List[Int](), wide)
            self.programs.append(StiffProgram[Self.DEVICE](col, plan, 0, 0, self.inputs - 1, self.members, self.members, 0))
            self._lay_args(col, self.programs[form], args, ask.args.each)
            if grad:
                var back = um_pull_plan(record, state_too + p.writes if form == 1 else p.n)
                self.pulls.append(StiffProgram[Self.DEVICE](col, back, 0, 0, self.inputs - 1, self.members, self.members, 0))
                self._lay_args(col, self.pulls[form], args, ask.args.each)

    def _lay_args(self, mut col: StiffColumn[Self.DEVICE], program: StiffProgram[Self.DEVICE], args: Int, each: Bool) raises:
        if self.args < 1:
            return
        var g = StiffArgs(n=self.args, i0=program.slots, i1=self.inputs)
        var x = StiffWords(a=program.values, b=args)
        if each:
            col.cells[LoadEach](self.members * self.args, 1, g, x)
        else:
            col.cells[LoadShared](self.members * self.args, 1, g, x)

    def _load(self, mut col: StiffColumn[Self.DEVICE], program: StiffProgram[Self.DEVICE], s: Substep, state: Int, start: Int, end: Int) raises:
        col.cells[LoadSubstep](self.members * self.inputs, 2,
                               StiffArgs(n=self.n, i0=program.slots, i1=self.reads, i2=self.all_reads, i3=self.at, s0=s.t, s1=s.h, s2=s.early, s3=s.late),
                               StiffWords(a=program.values, b=state, c=start, d=end))

    def advance(mut self, mut col: StiffColumn[Self.DEVICE], s: Substep, last: Bool, state: Int, start: Int, end: Int, next: Int, wrote: Int) raises:
        """The states after a substep into `next`; where it is the `last` and the program writes more than its state, that into `wrote`. start, end: all
        members' reads at the window's two ends."""
        comptime if Self.SOLVED:
            if len(self.solves) > 0:
                self._advance_solved(col, s, last, state, start, end, next, wrote)
                return
        var form = 1 if last and self.writes > 0 else 0
        ref program = self.programs[form]
        self._load(col, program, s, state, start, end)
        program._run[False](col, self.members, program.values, self.members)
        program.answer[False](col, self.members, Float32(1), Float32(0), next, 0, self.n)
        if form == 1:
            program.answer[False](col, self.members, Float32(1), Float32(0), wrote, self.n, self.writes)

    def _advance_solved(mut self, mut col: StiffColumn[Self.DEVICE], s: Substep, last: Bool, state: Int, start: Int, end: Int, next: Int, wrote: Int) raises:
        """`advance` of a participant with matrices."""
        self._load(col, self.programs[0], s, state, start, end)
        self.programs[0]._run[False](col, self.members, self.programs[0].values, self.members)
        self.programs[0].answer[False](col, self.members, Float32(1), Float32(0), self.solves[0].right, 0, self.n)
        self.solves[0].forward(col, s.h, state, next)
        if last and self.writes > 0:
            self._load(col, self.programs[1], s, next, start, end)
            self.programs[1]._run[False](col, self.members, self.programs[1].values, self.members)
            self.programs[1].answer[False](col, self.members, Float32(1), Float32(0), wrote, 0, self.writes)

    def _retreat_solved(mut self, mut col: StiffColumn[Self.DEVICE], s: Substep, last: Bool, state: Int, start: Int, end: Int, slope: Int,
                        wrote_slope: Int, start_slope: Int, end_slope: Int, args_slope: Int) raises:
        """`retreat` of a participant with matrices."""
        var next = state + 4 * self.members * self.n  # (a move's states stand one substep after another)
        if last and self.writes > 0:  # what it wrote was made of the states after the substep
            self._pulled(col, 1, s, next, start, end, wrote_slope, self.writes)
            self.pulls[1].answer[True](col, self.members, Float32(1), Float32(1), slope, 1, self.n)
            self._gains(col, 1, s, start_slope, end_slope, args_slope)
        self.solves[0].backward(col, s.h, state, next, slope)
        self._pulled(col, 0, s, state, start, end, self.solves[0].right, self.n)
        self.pulls[0].answer[False](col, self.members, Float32(1), Float32(0), slope, 1, self.n)
        self._gains(col, 0, s, start_slope, end_slope, args_slope)
        self.solves[0].through_mass(col, slope)

    def _pulled(self, mut col: StiffColumn[Self.DEVICE], form: Int, s: Substep, state: Int, start: Int, end: Int, cotangent: Int, count: Int) raises:
        """The pullback of program `form` at `state`, for the `count` numbers a member has at `cotangent`."""
        ref program = self.pulls[form]
        self._load(col, program, s, state, start, end)
        col.cells[LoadEach](self.members * count, 1, StiffArgs(n=count, i0=program.slots, i1=self.inputs + self.args),
                            StiffWords(a=program.values, b=cotangent))
        program._run[False](col, self.members, program.values, self.members)

    @always_inline
    def _gains(self, mut col: StiffColumn[Self.DEVICE], form: Int, s: Substep, start_slope: Int, end_slope: Int, args_slope: Int) raises:
        """What the last pullback of program `form` gives the reads at the window's two ends and args, added."""
        ref program = self.pulls[form]
        if self.reads > 0:
            col.cells[ReadsPulled](self.members * self.reads, 8,
                                   StiffArgs(n=self.reads, i0=program.slots, i1=program.out, i2=self.all_reads, i3=self.at, i4=1 + self.n, s2=s.early,
                                             s3=s.late),
                                   StiffWords(a=start_slope, b=program.values, d=program.plan, e=end_slope))
        if self.args > 0:
            program.answer[True](col, self.members, Float32(1), Float32(1), args_slope, 1 + self.n + 2 * self.reads, self.args)

    def retreat(mut self, mut col: StiffColumn[Self.DEVICE], s: Substep, last: Bool, state: Int, start: Int, end: Int, slope: Int, wrote_slope: Int,
                start_slope: Int, end_slope: Int, args_slope: Int) raises:
        """`advance` turned round at the same place: `slope`, the gradient in the states after it, becomes that in the states before it; `wrote_slope` is the
        gradient in what was written; what the reads at the window's two ends and args get is added to start_slope, end_slope and args_slope."""
        comptime if Self.SOLVED:
            if len(self.solves) > 0:
                self._retreat_solved(col, s, last, state, start, end, slope, wrote_slope, start_slope, end_slope, args_slope)
                return
        var form = 1 if last and self.writes > 0 else 0
        ref program = self.pulls[form]
        self._load(col, program, s, state, start, end)
        var given = self.inputs + self.args
        col.cells[LoadEach](self.members * self.n, 1, StiffArgs(n=self.n, i0=program.slots, i1=given), StiffWords(a=program.values, b=slope))
        if form == 1:
            col.cells[LoadEach](self.members * self.writes, 1, StiffArgs(n=self.writes, i0=program.slots, i1=given + self.n),
                                StiffWords(a=program.values, b=wrote_slope))
        program._run[False](col, self.members, program.values, self.members)
        # its answer: the gradients in the substep's length, the state, the reads at its start and at its end, args
        program.answer[False](col, self.members, Float32(1), Float32(0), slope, 1, self.n)
        self._gains(col, form, s, start_slope, end_slope, args_slope)
