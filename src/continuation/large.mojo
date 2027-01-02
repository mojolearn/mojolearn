# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE BRANCH OF EQUILIBRIA OF A LARGE STATE: integrate.continuation(solver='krylov'). The steps, their lengths, the events and the cuts are those of
every branch (continuation/cells_step.mojo); what differs is who solves, and that every step is a launch of a thread a number of the state
(continuation/cells_large.mojo). The bordered system [J f_p; d'] is solved by blocks (H. B. Keller, 1977): two solves with J by sparse.linalg.gmres, whose
products are J's own (sparse.linalg.operator_jacobian), and a few sums; no matrix is formed. The correction is measured on f in float64, so what float32
solves leave of it the next correction takes.

The eigenvalues of a point are the `nev` of the largest real parts, by sparse.linalg.eigs. A fold is where the tangent's last number is 0, a Hopf point
where the real part of the pair beside the axis is, both by the cuts across a chord. The sign of a determinant is not known without a factorization, so
branch points are not looked for, and no normal form is made: the answer's `message` says so. Where the eigenvalues of a point do not converge, the
branch stays as it is: that point's are NaN, its counts -1, no Hopf point is looked for beside it, and `message` says how many they are.

WHAT THE HOST WAITS FOR: the two solves of a round, which return when they are done, and with them one number, whether the branch goes on.
CARE: a round finds no function and makes no operator again; its arrays and the numbers of its launches are made once; the eigenvalues at a cut are asked
once it is corrected, not in each of its rounds. No state outside the call."""
from std.memory import unsafe_memcpy
from continuation.ask import (
    Answers, CF_GMRES_RTOL, CQ_EIGS_MAXITER, CQ_MAXITER, CQ_NCV, CQ_NEV, CQ_RESTART, CT_EPS, Starts, ct_refused,
)
from continuation.cells import ContinuationCells
from continuation.cells_large import LOAD_NOW, LOAD_POINT, LOAD_SIGNS, LOAD_SLOPE
from continuation.found import Found
from continuation.library import Held, LargeSettings, LargeSolver
from continuation.program import ContinuedProgram
from continuation.systems import Settings, ct_header, ct_room
from continuation.words import (
    CH_E, CH_LARGE, CH_M, CH_NEV, CK_EQUILIBRIUM, CP_ASK, CP_DONE, CS_COUNT, CS_PHASE, CS_STATUS, CT_ANSWER, CT_BRACKET, CT_CHORD, CT_COUNT, CT_DECIDE,
    CT_EVENT, CT_GATHER, CT_JOIN, CT_JOIN_MEET, CT_JOIN_SUMS, CT_LAY, CT_LIMIT, CT_LINE, CT_LOAD, CT_MEET, CT_MOVE, CT_NARROW, CT_PART, CT_RUN, CT_SEEN,
    CT_SLOPE, CT_SPAN, CT_SPECTRUM, CT_STAGE, CT_TAKE, CT_TERMS, CT_TEST, CtRow, ct_found, ct_runs,
)
from core.cell_call import CellCall
from core.d64_words import dw
from core.fn_entry_kit import FnF64Ptr, FnIntPtr, field_text
from usermodel.stages import UM_RUN, um_runs, um_spare, um_stages


def large_settings(q: FnIntPtr, f: FnF64Ptr, n: Int, where: String) raises -> LargeSettings:
    """What the Krylov methods are asked with, for a state of n numbers."""
    if n < 3:
        raise ct_refused(where, "solver 'krylov' is for a large state, of 3 numbers at the least; use 'direct'")
    var s = LargeSettings()
    var asked = q[unsafe_offset=CQ_NEV]
    if asked < 1:
        raise ct_refused(where, "nev must be at least 1, got " + String(asked))
    s.nev = min(asked, n - 2)
    s.rtol = f[unsafe_offset=CF_GMRES_RTOL]
    if not (s.rtol > 0.0 and s.rtol < 1.0):
        raise ct_refused(where, "gmres_rtol must be between 0 and 1, got " + String(s.rtol))
    s.restart = q[unsafe_offset=CQ_RESTART]
    s.maxiter = q[unsafe_offset=CQ_MAXITER]
    if s.restart < 1 or s.maxiter < 1:
        raise ct_refused(where, "gmres_restart and gmres_maxiter must be at least 1, got " + String(s.restart) + " and " + String(s.maxiter))
    s.ncv = q[unsafe_offset=CQ_NCV]
    if s.ncv != 0 and (s.ncv <= s.nev + 1 or s.ncv > n):
        raise ct_refused(where, "eigs_ncv must be above nev + 1 = " + String(s.nev + 1) + " and at most the " + String(n) + " numbers of the state, got "
            + String(s.ncv))
    s.eigs_maxiter = q[unsafe_offset=CQ_EIGS_MAXITER]
    return s^


@fieldwise_init
struct ProgramPart(ImplicitlyCopyable, Movable):
    """One launch of an evaluation: its step, its units, an unit's work, its numbers, and whether it writes the evaluation's own words (else the sums')."""
    var step: Int
    var units: Int
    var work: Int
    var p: Int
    var own: Bool


struct LargeRun[DEVICE: Bool](Movable):
    """The arrays of a round. Every member but the counts is an array of the call."""
    var n: Int
    var k: Int
    var size: Int
    var p: Int
    var l: CtRow
    var plans: Int
    #: the launches of an evaluation of f, and of its slope
    var parts: List[ProgramPart]
    var values: Int
    var tangents: Int
    var sums: Int
    var point: Int    # (the state, args), two a word
    var right: Int    # f and f_p, two a word
    var right_p: Int
    var joined: Int
    var steps: Int    # the correction and the tangent, and two numbers behind them
    var seen: Int
    var word: Int
    var phase_at: Int
    var solver: LargeSolver

    def __init__(out self, mut call: CellCall[ContinuationCells, Self.DEVICE], program: ContinuedProgram, starts: Starts, s: Settings,
                 var asked: LargeSettings) raises:
        var n = program.n
        var h = ct_header(program, s, CK_EQUILIBRIUM, 1, starts.free, 1)
        h[CH_E] = UInt64(0)
        h[CH_M] = UInt64(0)
        h[CH_NEV] = UInt64(asked.nev)
        h[CH_LARGE] = UInt64(1)
        self.n = n
        self.k = program.k
        self.size = n + 1
        self.l = CtRow(n, program.k, n + 1, True)
        self.p = call.says(h^)
        self.plans = call.says(program.words.copy())
        var stages = um_stages[DType.uint64](program.words, 0)
        self.values = ct_room(call, 1, program.slots, starts.where)
        self.tangents = ct_room(call, 1, program.slots, starts.where)
        self.sums = call.room(um_spare(stages))
        self.parts = List[ProgramPart]()
        for g in range(len(stages)):  # driver-loop: over the program's stages
            var stage = stages[g]
            if stage.terms == 0:
                self.parts.append(ProgramPart(CT_STAGE, stage.elements, 8 * stage.work, call.says([UInt64(stage.first), UInt64(stage.count)]), True))
                continue
            var runs = um_runs(stage.terms)
            self.parts.append(ProgramPart(CT_TERMS, stage.elements * runs, 8 * UM_RUN,
                                          call.says([UInt64(stage.first), UInt64(runs), UInt64(stage.terms)]), False))
            var from_ = 0
            while runs > 1:  # driver-loop: over the levels of a long sum
                var terms = runs
                runs = um_runs(terms)
                var to = stage.into if runs == 1 else from_ + stage.elements * terms
                self.parts.append(ProgramPart(CT_MEET, stage.elements * runs, 4 * min(UM_RUN, terms),
                                              call.says([UInt64(from_), UInt64(runs), UInt64(terms), UInt64(to)]), runs == 1))
                from_ = to
        self.point = call.room((n + program.k + 1) // 2)
        self.right = call.room((n + 1) // 2)
        self.right_p = call.room((n + 1) // 2)
        self.joined = call.room(3 * ct_runs(n + 1))
        self.steps = ct_room(call, 1, 2 * n + 4, starts.where)
        self.seen = call.room(4 * ct_runs(n + 1))
        self.word = call.room(1)
        self.phase_at = call.says([UInt64(self.l.s + CS_PHASE), UInt64(0), UInt64(1)])
        self.solver = LargeSolver(program.record, n, program.k, asked^)

    def _swept[TANGENT: Int](self, mut call: CellCall[ContinuationCells, Self.DEVICE]) raises:
        """f at the inputs that `values` begins with, or (1) its slope there along the direction that `tangents` does."""
        var own = self.tangents if TANGENT == 1 else self.values
        for k in range(len(self.parts)):  # driver-loop: over the program's stages
            var g = self.parts[k]
            if g.step == CT_STAGE:
                call.run[CT_STAGE, TANGENT](g.units, g.work, g.p, self.values, 0, self.plans, own)
            elif g.step == CT_TERMS:
                call.run[CT_TERMS, TANGENT](g.units, g.work, g.p, self.values, self.tangents, self.plans, self.sums)
            else:
                call.run[CT_MEET](g.units, g.work, g.p, self.sums, 0, 0, own if g.own else self.sums)

    def directed[KIND: Int](self, mut call: CellCall[ContinuationCells, Self.DEVICE]) raises:
        """The direction of the slopes from here on: no stage writes over the inputs' own words."""
        call.run[CT_LOAD, KIND](1 + self.n + self.k, 1, self.p, 0, 0, 0, self.tangents)

    def solve(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held, state: Int) raises:
        """The correction and the tangent at the problem's point now, into `steps`."""
        var half = (self.n + 1) // 2
        call.run[CT_LOAD, LOAD_NOW](1 + self.n + self.k, 1, self.p, 0, state, 0, self.values)
        self._swept[0](call)
        self._swept[1](call)
        call.run[CT_ANSWER](half, 4, self.p, self.values, 0, self.plans, self.right)
        call.run[CT_ANSWER, 1](half, 4, self.p, self.tangents, 0, self.plans, self.right_p)
        call.run[CT_NARROW, LOAD_NOW]((self.n + self.k + 1) // 2, 4, self.p, 0, state, 0, self.point)
        var before = len(call.kept)
        var on = False
        var address = self.solver.solved(held, call.place(self.point), call.place(self.right), Self.DEVICE, on)
        var x = _halves(call, address, self.n, on)
        address = self.solver.solved(held, call.place(self.point), call.place(self.right_p), Self.DEVICE, on)
        var y = _halves(call, address, self.n, on)
        var runs = ct_runs(self.size)
        call.run[CT_JOIN_SUMS](runs, 6 * CT_RUN, self.p, state, x, y, self.joined)
        call.run[CT_JOIN_MEET](1, 3 * runs, self.p, state, self.joined, 0, self.steps)
        call.run[CT_JOIN](self.size, 4, self.p, 0, x, y, self.steps)
        call.drop(before)  # (waits: the solves' words are read no more)
        held.last_freed()
        held.last_freed()

    def follow[CUT: Int](self, mut call: CellCall[ContinuationCells, Self.DEVICE], state: Int, track: Int) raises:
        """What the correction says, and the problem's vectors moved so. CUT 1: of a cut across a chord."""
        var runs = ct_runs(self.size)
        call.run[CT_SEEN](runs, 10 * CT_RUN, self.p, state, self.steps, 0, self.seen)
        call.run[CT_DECIDE, CUT](1, 4 * runs + 64, self.p, self.seen, self.steps, 0, state, track)
        call.run[CT_MOVE](self.size, 8, self.p, self.steps, 0, 0, state, track)

    def measured(self, mut call: CellCall[ContinuationCells, Self.DEVICE], track: Int, state: Int, at: Int, bounds: Int) raises:
        """How near to the axis an eigenvalue of point at[0] is undecided, by one product with its J; the direction is LOAD_SIGNS'."""
        call.run[CT_LOAD, LOAD_POINT](1 + self.n + self.k, 1, self.p, track, state, at, self.values)
        self._swept[0](call)
        self._swept[1](call)
        call.run[CT_SLOPE](ct_runs(self.n), 2 * CT_RUN, self.p, self.tangents, 0, self.plans, self.seen)
        call.run[CT_LIMIT](1, 2 * ct_runs(self.n), self.p, self.seen, 0, at, bounds)

    def rightmost(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held, dst: Int, place: Int) raises -> Bool:
        """The eigenvalues at the point that `point` holds, which eigs makes in float32, as float64 pairs (re, im) from eigenvalue `place` of dst on;
        False, and words that are no numbers: they did not converge."""
        var nev = self.solver.asked.nev
        var on = False
        var address = self.solver.rightmost(held, call.place(self.point), Self.DEVICE, on)
        var before = len(call.kept)
        var to = call.says([UInt64(2 * place)])
        if address == 0:
            call.run[CT_LAY, 1](2 * nev, 1, to, 0, 0, 0, dst)
            call.drop(before)
            return False
        call.run[CT_LAY](2 * nev, 1, to, call.given(address, nev, on), 0, 0, dst)
        call.drop(before)
        held.last_freed()
        return True

    def phase(self, mut call: CellCall[ContinuationCells, Self.DEVICE], state: Int) raises -> Int:
        """Where the problem is (CP_*): the one number a round reads."""
        call.run[CT_TAKE](1, 1, self.phase_at, state, 0, 0, self.word)
        return Int(dw(call.home(self.word)[0]))  # (a whole number's word, which `home` hands over as a float64's)


def _halves[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], address: Int, n: Int, on: Bool) raises -> Int:
    """n float32 numbers of a RESULT as an array of two a word. On a device the field is whole words; of an odd count on the host the last word is
    not, and the numbers are copied."""
    if on or n % 2 == 0:
        return call.given(address, (n + 1) // 2, on)
    var words = List[UInt64](length=(n + 1) // 2, fill=UInt64(0))
    unsafe_memcpy(dest=words.unsafe_ptr().unsafe_bitcast[Float32](), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count=n)
    return call.says(words^)


def _message(detect: Bool, unknown: Int, count: Int) -> String:
    """What the answer does not hold, in words; empty: nothing."""
    var said = String("")
    if detect:
        said += "solver 'krylov' finds folds and Hopf points, no branch points and no normal forms: those need solver 'direct'"
    if unknown > 0:
        if said.byte_length() > 0:
            said += "; "
        said += "the eigenvalues of " + String(unknown) + " of " + String(count) + " points did not converge, and their stability is unknown: raise "
        said += "eigs_ncv or eigs_maxiter"
    return said^


def large_branch[DEVICE: Bool](program: ContinuedProgram, starts: Starts, given: Settings, var asked: LargeSettings, detect: Bool, result: Int) raises:
    """continuation(.., solver='krylov')."""
    var where = starts.where.copy()
    var n = program.n
    if starts.kind != CK_EQUILIBRIUM or starts.batch != 1:
        raise ct_refused(where, "solver 'krylov' follows one branch of kind 'equilibrium' a call")
    var nev = asked.nev
    var s = given.copy()
    # (eigs: a basis of so many vectors, and a residual below 8 eps sqrt(nev), both of J's norm)
    s.rounding = Float64(asked.basis(n) + 8 * nev) * CT_EPS + s.tol
    var held = Held()
    var call = CellCall[ContinuationCells, DEVICE]()
    var run = LargeRun[DEVICE](call, program, starts, s, asked^)
    var size = run.size
    var wide = 2 * size + 1
    var track = ct_room(call, s.points, wide, where)
    var state = starts.laid(call, run.p, run.l)
    run.directed[LOAD_SLOPE](call)
    while True:  # driver-loop: over the rounds of the corrector
        run.solve(call, held, state)
        run.follow[0](call, state, track)
        if run.phase(call, state) == CP_DONE:
            break
    # ---- the eigenvalues of each point
    var count_at = call.room(1)
    call.run[CT_TAKE](1, 1, call.says([UInt64(run.l.s + CS_COUNT), UInt64(0), UInt64(1)]), state, 0, 0, count_at)
    var count = Int(dw(call.home(count_at)[0]))  # (as `phase`)
    var spectrum = call.room(2 * s.points * nev)
    var bounds = call.room(s.points)
    var unknown = 0
    run.directed[LOAD_SIGNS](call)
    for j in range(count):  # driver-loop: over the branch's points, each one iteration of its own operator
        var at = call.says([UInt64(j)])
        call.run[CT_NARROW, LOAD_POINT]((n + program.k + 1) // 2, 4, run.p, track, state, at, run.point)
        run.measured(call, track, state, at, bounds)
        if not run.rightmost(call, held, spectrum, j * nev):
            unknown += 1
    run.directed[LOAD_SLOPE](call)
    # ---- the answers
    var made = Answers(starts.there)
    var p = run.p
    var dst = made.ask(call, String("y"), starts.shape([s.points, n]))
    call.run[CT_PART](s.points * n, 2, p, track, state, call.says([UInt64(0), UInt64(n)]), dst)
    dst = made.ask(call, String("parameter"), starts.shape([s.points]))
    call.run[CT_PART](s.points, 2, p, track, state, call.says([UInt64(n), UInt64(1)]), dst)
    dst = made.ask(call, String("tangent"), starts.shape([s.points, size]))
    call.run[CT_PART](s.points * size, 2, p, track, state, call.says([UInt64(size), UInt64(size)]), dst)
    var re = made.ask(call, String("eigenvalues_real"), starts.shape([s.points, nev]))
    var im = made.ask(call, String("eigenvalues_imag"), starts.shape([s.points, nev]))
    call.run[CT_SPECTRUM](s.points * nev, 2, p, spectrum, state, 0, re, im)
    var unstable = made.ask(call, String("n_unstable"), starts.shape([s.points]), True)
    var undecided = made.ask(call, String("n_undecided"), starts.shape([s.points]), True)
    call.run[CT_COUNT](s.points, 4 * nev, p, bounds, spectrum, state, unstable, undecided)
    call.run[CT_TAKE](1, 1, call.says([UInt64(run.l.s + CS_COUNT), UInt64(0), UInt64(1)]), state, 0, 0, made.ask(call, String("length"), [1], True))
    call.run[CT_TAKE](1, 1, call.says([UInt64(run.l.s + CS_STATUS), UInt64(0), UInt64(1)]), state, 0, 0, made.ask(call, String("status"), [1], True))
    # ---- the points found
    var found = Found()
    if detect:
        var marks = call.room(s.points - 1)
        call.run[CT_EVENT](s.points - 1, 8 * nev, p, track, spectrum, state, marks, bounds)
        found.read(call.home(marks), 1, s.points - 1)
    var table = call.room(found.count() * ct_found(n))
    var cut = call.room(run.l.width)
    var pair = call.room(2 * nev)
    for j in range(found.count()):  # driver-loop: over the points found, each with solves of its own
        var event = call.says([UInt64(0), UInt64(found.place[j]), UInt64(found.code[j]), UInt64(j)])
        var runs = ct_runs(size)
        call.run[CT_CHORD](runs, 3 * CT_RUN, p, track, 0, event, run.seen)
        call.run[CT_SPAN](1, runs, p, run.seen, 0, 0, cut)
        call.run[CT_BRACKET, 1](1, 8 * nev + 64, p, track, state, event, cut, spectrum)
        call.run[CT_LINE](size, 12, p, track, 0, event, cut)
        while True:  # driver-loop: over the rounds of its cuts
            var phase = run.phase(call, cut)
            if phase == CP_DONE:
                break
            if phase == CP_ASK:
                call.run[CT_NARROW, LOAD_NOW]((n + program.k + 1) // 2, 4, p, 0, cut, 0, run.point)
                _ = run.rightmost(call, held, pair, 0)
                call.run[CT_TEST](1, 4 * nev + 64, p, pair, 0, 0, cut)
                call.run[CT_MOVE](size, 8, p, run.steps, 0, 0, cut)
                continue
            run.solve(call, held, cut)
            run.follow[1](call, cut, 0)
        call.run[CT_GATHER](ct_found(n), 4, p, cut, 0, event, table)
    found.points(call, made, table, n)
    made.end(call)
    _ = held^
    _ = run^  # (its operator is read by every solve above)
    found.fields(made)
    var said: List[String] = [_message(detect, unknown, count)]
    made.fields.fields.append(field_text(String("message"), said))
    made.mint(result)
