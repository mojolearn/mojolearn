# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE BRANCH OF EQUILIBRIA OF A LARGE STATE: integrate.continuation(solver='krylov'). The steps, their lengths, the events and the cuts are those of
every branch (continuation/cells_step.mojo); what differs is who solves. The bordered system [J f_p; d'] is solved by blocks (H. B. Keller, 1977): two
solves with J by sparse.linalg.gmres, whose products are J's own (sparse.linalg.operator_jacobian), and a few sums (CT_JOIN); no matrix is formed. The
correction is measured on f in float64, so what float32 solves leave of it the next correction takes.

The eigenvalues of a point are the `nev` of the largest real parts, by sparse.linalg.eigs. A fold is where the tangent's last number is 0, a Hopf point
where the real part of the pair beside the axis is, both by the cuts across a chord. The sign of a determinant is not known without a factorization, so
branch points are not looked for, and no normal form is made.

WHAT THE HOST WAITS FOR: the two solves of a round, which return when they are done, and with them one number, whether the branch goes on.
CARE: a round finds no function and makes no operator again; its arrays are made once. No state outside the call."""
from std.memory import unsafe_memcpy
from continuation.ask import Answers, Starts, ct_refused
from continuation.cells import ContinuationCells
from continuation.library import Held, LargeSolver
from continuation.program import ContinuedProgram
from continuation.systems import Settings, ct_header, ct_room
from continuation.words import (
    CE_HOPF, CH_E, CH_LARGE, CH_M, CH_NEV, CK_EQUILIBRIUM, CS_COUNT, CS_STATUS, CT_BRACKET, CT_COUNT, CT_EVENT, CT_GATHER, CT_JOIN, CT_LARGE, CT_LAY,
    CT_LEFT, CT_LOCATE, CT_NARROW, CT_PART, CT_SPECTRUM, CT_STEP, CT_TAKE, CtRow, ct_found,
)
from continuation.found import Found
from core.cell_call import CellCall
from core.d64_words import dw

#: gmres: its tolerance, the steps of a cycle and the cycles
comptime _RTOL = 1e-5
comptime _CYCLE = 50
comptime _CYCLES = 20


struct LargeRun[DEVICE: Bool](Movable):
    """The arrays of a round. Every member but the counts is an array of the call."""
    var n: Int
    var k: Int
    var size: Int
    var work: Int
    var p: Int
    var l: CtRow
    var plans: Int
    var scratch: Int
    var values: Int   # f and f_p
    var point: Int    # (the state, args), two a word
    var right: Int    # f, two a word, and f_p
    var right_p: Int
    var steps: Int    # the correction and the tangent
    var of_f: Int     # the places of f and of f_p among `values`
    var of_p: Int
    var left: Int
    var solver: LargeSolver

    def __init__(out self, mut call: CellCall[ContinuationCells, Self.DEVICE], program: ContinuedProgram, starts: Starts, s: Settings, nev: Int) raises:
        var n = program.n
        var h = ct_header(program, s, CK_EQUILIBRIUM, 1, starts.free, 1)
        h[CH_E] = UInt64(0)
        h[CH_M] = UInt64(0)
        h[CH_NEV] = UInt64(nev)
        h[CH_LARGE] = UInt64(1)
        self.n = n
        self.k = program.k
        self.size = n + 1
        self.work = program.work
        self.l = CtRow(n, program.k, n + 1, True)
        self.p = call.says(h^)
        self.plans = call.says(program.words.copy())
        self.scratch = ct_room(call, 1, 2 * program.slots + 1 + 2 * n + program.k, starts.where)
        self.values = call.room(2 * n)
        self.point = call.room((n + program.k + 1) // 2)
        self.right = call.room((n + 1) // 2)
        self.right_p = call.room((n + 1) // 2)
        self.steps = call.room(2 * n + 2)
        self.of_f = call.says([UInt64(n), UInt64(0)])
        self.of_p = call.says([UInt64(n), UInt64(n)])
        self.left = call.room(1)
        self.solver = LargeSolver(program.record, n, program.k, _RTOL, _CYCLE, _CYCLES)

    def solve(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held, state: Int) raises:
        """The correction and the tangent at the problem's point now, into `steps`."""
        var half = (self.n + 1) // 2
        call.run[CT_LARGE](1, 3 * self.work, self.p, state, 0, self.plans, self.values, self.scratch)
        call.run[CT_NARROW, 1]((self.n + self.k + 1) // 2, 4, self.p, 0, state, 0, self.point)
        call.run[CT_NARROW](half, 4, self.of_f, self.values, 0, 0, self.right)
        call.run[CT_NARROW](half, 4, self.of_p, self.values, 0, 0, self.right_p)
        var before = len(call.kept)
        var on = False
        var address = self.solver.solved(held, call.place(self.point), call.place(self.right), Self.DEVICE, on)
        var x = _halves(call, address, self.n, on)
        address = self.solver.solved(held, call.place(self.point), call.place(self.right_p), Self.DEVICE, on)
        var y = _halves(call, address, self.n, on)
        call.run[CT_JOIN](1, 16 * self.n, self.p, state, x, y, self.steps)
        call.drop(before)  # (waits: the solves' words are read no more)
        held.last_freed()
        held.last_freed()

    def rightmost(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held, nev: Int, dst: Int, place: Int) raises:
        """The eigenvalues at the point that `point` holds, into words place .. of dst."""
        var on = False
        var address = self.solver.rightmost(held, call.place(self.point), Self.DEVICE, nev, on)
        var before = len(call.kept)
        var w = call.given(address, nev, on)
        call.run[CT_LAY](nev, 1, call.says([UInt64(place)]), w, 0, 0, dst)
        call.drop(before)
        held.last_freed()

    def going(self, mut call: CellCall[ContinuationCells, Self.DEVICE], state: Int) raises -> Bool:
        call.run[CT_LEFT](1, 1, self.p, state, 0, 0, self.left)
        return call.home(self.left)[0] != 0.0


def _halves[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], address: Int, n: Int, on: Bool) raises -> Int:
    """n float32 numbers of a RESULT as an array of two a word. On a device the field is whole words; of an odd count on the host the last word is
    not, and the numbers are copied."""
    if on or n % 2 == 0:
        return call.given(address, (n + 1) // 2, on)
    var words = List[UInt64](length=(n + 1) // 2, fill=UInt64(0))
    unsafe_memcpy(dest=words.unsafe_ptr().unsafe_bitcast[Float32](), src=MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=address), count=n)
    return call.says(words^)


def large_branch[DEVICE: Bool](program: ContinuedProgram, starts: Starts, s: Settings, asked: Int, detect: Bool, result: Int) raises:
    """continuation(.., solver='krylov')."""
    var where = starts.where.copy()
    var n = program.n
    if starts.kind != CK_EQUILIBRIUM or starts.batch != 1:
        raise ct_refused(where, "solver 'krylov' follows one branch of kind 'equilibrium' a call")
    if n < 3:
        raise ct_refused(where, "solver 'krylov' is for a large state, of 3 numbers at the least; use 'direct'")
    if asked < 1:
        raise ct_refused(where, "nev must be at least 1, got " + String(asked))
    var nev = min(asked, n - 2)
    var held = Held()
    var call = CellCall[ContinuationCells, DEVICE]()
    var run = LargeRun[DEVICE](call, program, starts, s, nev)
    var size = run.size
    var wide = 2 * size + 1
    var track = ct_room(call, s.points, wide, where)
    var state = starts.laid(call, run.p, run.l)
    while True:  # driver-loop: over the rounds of the corrector
        run.solve(call, held, state)
        call.run[CT_STEP, 1](1, 16 * size, run.p, 0, run.steps, 0, state, track)
        if not run.going(call, state):
            break
    # ---- the eigenvalues of each point
    var count_at = call.room(1)
    call.run[CT_TAKE](1, 1, call.says([UInt64(run.l.s + CS_COUNT), UInt64(0), UInt64(1)]), state, 0, 0, count_at)
    var count = Int(dw(call.home(count_at)[0]))  # (a whole number's word, which `home` hands over as a float64's)
    var spectrum = call.room(s.points * nev)
    for j in range(count):  # driver-loop: over the branch's points, each one iteration of its own operator
        call.run[CT_NARROW, 2]((n + program.k + 1) // 2, 4, run.p, track, state, call.says([UInt64(j)]), run.point)
        run.rightmost(call, held, nev, spectrum, j * nev)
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
    call.run[CT_COUNT](s.points, 2 * nev, p, 0, spectrum, state, made.ask(call, String("n_unstable"), starts.shape([s.points]), True))
    call.run[CT_TAKE](1, 1, call.says([UInt64(run.l.s + CS_COUNT), UInt64(0), UInt64(1)]), state, 0, 0, made.ask(call, String("length"), [1], True))
    call.run[CT_TAKE](1, 1, call.says([UInt64(run.l.s + CS_STATUS), UInt64(0), UInt64(1)]), state, 0, 0, made.ask(call, String("status"), [1], True))
    # ---- the points found
    var found = Found()
    if detect:
        var marks = call.room(s.points - 1)
        call.run[CT_EVENT](s.points - 1, 8 * nev, p, track, spectrum, state, marks)
        found.read(call.home(marks), 1, s.points - 1)
    var table = call.room(found.count() * ct_found(n))
    var cut = call.room(run.l.width)
    var pair = call.room(nev)
    for j in range(found.count()):  # driver-loop: over the points found, each with solves of its own
        var event = call.says([UInt64(0), UInt64(found.place[j]), UInt64(found.code[j]), UInt64(j)])
        call.run[CT_BRACKET](1, 16 * size, p, track, state, event, cut, spectrum)
        while run.going(call, cut):  # driver-loop: over the rounds of its cuts
            run.solve(call, held, cut)
            if found.code[j] == CE_HOPF:
                run.rightmost(call, held, nev, pair, 0)
            call.run[CT_LOCATE, 1](1, 16 * size, p, 0, run.steps, pair, cut)
        call.run[CT_GATHER](1, 4 * n, p, cut, 0, event, table)
    found.points(call, made, table, n)
    made.end(call)
    _ = held^
    _ = run^  # (its operator is read by every solve above)
    found.fields(made)
    made.mint(result)
