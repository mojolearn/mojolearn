# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""integrate.continuation AND integrate.bifurcation_point, staged. The mathematics stands in the steps (continuation/cells_*.mojo); the request and the
answers are continuation/ask.mojo's.

THE ROUNDS. Every branch of a call takes a round together: its system at its point now, one correction, and what follows from it. Each eighth round ONE
number is read for each 256 branches, how many of them go on: the device can not decide how many launches are made. THE READ DECIDES NO NUMBER OF THE ANSWER: a branch that has
ended stays as it is in every further round. So the host waits once in eight rounds (of orbits once a round, for the integrator), and no answer depends
on which branches share a launch.

THE POINTS. When the branches have ended, the eigenvalues of every point of all of them come from one call of linalg.eigvals; one launch marks the
intervals that hold something, and those marks are read: how many points are found decides the answers' shapes. Every found point is then a problem of its
own, and all of them are located together as the branches were followed.

CARE: the arrays of the rounds are made once; the loops below are over rounds and over the kinds of point. No state outside the call."""
from continuation.ask import (
    Answers, CF_ATOL, CF_RTOL, CF_TOL, CQ_CORRECTIONS, CQ_DETECT, CQ_FUN, CQ_ODE, CQ_SOLVER, CT_LEAST_RTOL, Starts, ct_refused, settings_of,
)
from continuation.cells import ContinuationCells
from continuation.cells_point import STACK_ORBITS, STACK_STATES, STACK_SYSTEMS, ct_flow_width
from continuation.found import Found
from continuation.large import large_branch, large_settings
from continuation.library import Held, OrbitSolver, eigenvalues_of
from continuation.program import ContinuedProgram
from continuation.systems import Settings, Systems, ct_room
from continuation.words import (
    CE_BRANCH, CE_DOUBLE, CE_FOLD, CE_HOPF, CK_EQUILIBRIUM, CK_FOLD, CK_HOPF, CK_ORBIT, CS_COUNT, CS_FOUND, CS_STATUS, CT_BRACKET, CT_COUNT, CT_DOUBLED,
    CT_BOUND, CT_EVENT, CT_FLOW, CT_GATHER, CT_GUESS, CT_LEFT, CT_LOCATE, CT_MOVES, CT_NEWTON, CT_NULLS, CT_PART, CT_REFINE, CT_RUN, CT_SPECTRUM, CT_STACK,
    CT_STEP, CT_SWITCH, CT_TAKE, CtEdge, EB_BOTH, EB_FIRST, EB_ONE, EB_SECOND, EB_TWO, ct_found, ct_runs,
)
from core.cell_call import CellCall
from core.fn_entry_kit import FnF64Ptr, FnIntPtr

#: each so many rounds the host asks how many problems go on
comptime _LOOK = 8


def _going[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], p: Int, rows: Int, state: Int, left: Int) raises -> Bool:
    """left: a word for each CT_RUN problems."""
    call.run[CT_LEFT](ct_runs(rows), min(rows, CT_RUN), p, state, 0, 0, left)
    var counts = call.home(left)
    for k in range(len(counts)):  # small-loop(one number for each CT_RUN problems: whether any of them goes on)
        if counts[k] != 0.0:
            return True
    return False


struct Branches[DEVICE: Bool](Movable):
    """The branches of a call, followed to their ends: the arrays that everything after reads."""
    var system: Systems[Self.DEVICE]
    var state: Int
    var track: Int
    var points: Int  # a branch's most
    var wide: Int    # a point's words
    #: the eigenvalues of every point, complex64, one word each; 0: not made
    var spectrum: Int
    #: how near to the axis they are undecided, a number a point; and of orbits their own motion (continuation/cells_point.mojo CT_FLOW)
    var bounds: Int
    var flow: Int

    def __init__(out self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held, orbits: List[OrbitSolver], program: ContinuedProgram,
                 plans: Int, starts: Starts, s: Settings) raises:
        var where = starts.where.copy()
        self.system = Systems[Self.DEVICE](call, program, plans, s, starts.kind, starts.batch, starts.free, len(starts.free), where)
        self.points = s.points
        self.wide = 2 * self.system.size + self.system.equations * self.system.columns + 1
        self.state = starts.laid(call, self.system.p, self.system.l)
        self.track = ct_room(call, starts.batch * self.points, self.wide, where)
        self.spectrum = 0
        self.bounds = 0
        self.flow = 0
        var left = call.room(ct_runs(starts.batch))
        var size = self.system.size
        var turn = 0
        while True:  # driver-loop: over the rounds of the corrector, which end: every failure shortens a step that has a least length
            self.system.make(call, held, orbits, self.state)
            call.run[CT_STEP](starts.batch, 4 * size * size * size, self.system.p, self.system.system, 0, 0, self.state, self.track)
            turn += 1
            if turn % _LOOK == 0 and not _going(call, self.system.p, starts.batch, self.state, left):
                break

    def stability(mut self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held) raises:
        """The eigenvalues of every point."""
        var n = self.system.n
        var count = self.system.rows * self.points
        var words = (count * n * n + 1) // 2
        var stack = call.room(words)
        self.bounds = call.room(count)
        if self.system.kind == CK_ORBIT:
            self.flow = call.room(count * ct_flow_width(n))
            call.run[CT_FLOW](count, 8 * n * n, self.system.p, self.track, self.state, 0, self.flow, self.bounds)
            call.run[CT_STACK, STACK_ORBITS](words, 24, self.system.p, self.track, self.state, self.flow, stack)
        else:
            call.run[CT_BOUND](count, 2 * n * n, self.system.p, self.track, self.state, 0, self.bounds)
            call.run[CT_STACK, STACK_STATES](words, 8, self.system.p, self.track, self.state, 0, stack)
        self.spectrum = _eigenvalues(call, held, stack, count, n)

    def answers(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut made: Answers, starts: Starts) raises:
        """The fields a point of every branch has."""
        var n = self.system.n
        var size = self.system.size
        var count = self.system.rows * self.points
        var p = self.system.p
        self._part(call, made, String("y"), starts, [self.points, n], 0, n)
        if len(starts.free) == 2:
            self._part(call, made, String("parameter"), starts, [self.points], size - 2, 1)
            self._part(call, made, String("parameter2"), starts, [self.points], size - 1, 1)
        else:
            self._part(call, made, String("parameter"), starts, [self.points], size - 1, 1)
        if self.system.kind == CK_HOPF:
            var at = call.says([UInt64(n), UInt64(1)])
            var dst = made.ask(call, String("period"), starts.shape([self.points]))
            call.run[CT_PART, 1](count, 8, p, self.track, self.state, at, dst)
        elif self.system.kind == CK_ORBIT:
            self._part(call, made, String("period"), starts, [self.points], n, 1)
        self._part(call, made, String("tangent"), starts, [self.points, size], size, size)
        var re = made.ask(call, String("eigenvalues_real"), starts.shape([self.points, n]))
        var im = made.ask(call, String("eigenvalues_imag"), starts.shape([self.points, n]))
        var unstable = made.ask(call, String("n_unstable"), starts.shape([self.points]), True)
        var undecided = made.ask(call, String("n_undecided"), starts.shape([self.points]), True)
        if self.system.kind == CK_ORBIT:
            call.run[CT_SPECTRUM, 1](count * n, 6 * n, p, self.spectrum, self.state, self.flow, re, im)
            call.run[CT_COUNT, 1](count, 16 * n, p, self.bounds, self.spectrum, self.state, unstable, undecided)
        else:
            call.run[CT_SPECTRUM](count * n, 2, p, self.spectrum, self.state, 0, re, im)
            call.run[CT_COUNT](count, 4 * n, p, self.bounds, self.spectrum, self.state, unstable, undecided)
        self.ends(call, made)

    def ends(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut made: Answers) raises:
        """How many points each branch has, and why it ended."""
        var l = self.system.l
        var batch = self.system.rows
        call.run[CT_TAKE](batch, 1, call.says([UInt64(l.s + CS_COUNT), UInt64(l.width), UInt64(1)]), self.state, 0, 0,
                          made.ask(call, String("length"), [batch], True))
        call.run[CT_TAKE](batch, 1, call.says([UInt64(l.s + CS_STATUS), UInt64(l.width), UInt64(1)]), self.state, 0, 0,
                          made.ask(call, String("status"), [batch], True))

    def _part(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut made: Answers, var name: String, starts: Starts, tail: List[Int], first: Int,
              each: Int) raises:
        var dst = made.ask(call, name^, starts.shape(tail))
        call.run[CT_PART](self.system.rows * self.points * each, 2, self.system.p, self.track, self.state, call.says([UInt64(first), UInt64(each)]), dst)


def _eigenvalues[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], mut held: Held, stack: Int, count: Int, n: Int) raises -> Int:
    var on = False
    var address = eigenvalues_of(held, call.place(stack), DEVICE, count, n, on)
    return call.given(address, count * n, on)


# ---------------------------------------------------------------- the points found


def _found_in[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], b: Branches[DEVICE]) raises -> Found:
    var made = Found()
    var intervals = b.points - 1
    var marks = call.room(b.system.rows * intervals)
    if b.system.kind == CK_ORBIT:
        call.run[CT_EVENT, 1](b.system.rows * intervals, 32 * b.system.n, b.system.p, b.track, b.spectrum, b.state, marks, b.bounds)
    else:
        call.run[CT_EVENT](b.system.rows * intervals, 8 * b.system.n, b.system.p, b.track, b.spectrum, b.state, marks, b.bounds)
    made.read(call.home(marks), b.system.rows, intervals)
    return made^


def _solved[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], mut held: Held, mut system: Systems[DEVICE], state: Int) raises:
    """The defining systems solved, and made once more where they ended: the null vectors and the matrices there."""
    var orbits = List[OrbitSolver]()
    var left = call.room(ct_runs(system.rows))
    var size = system.size
    var turn = 0
    while True:  # driver-loop: over the rounds of Newton's method, at most four times max_corrections
        system.make(call, held, orbits, state)
        call.run[CT_NEWTON](system.rows, 2 * size * size * size, system.p, system.system, 0, 0, state)
        turn += 1
        if turn % _LOOK == 0 and not _going(call, system.p, system.rows, state, left):
            break
    system.make(call, held, orbits, state)


def _located[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], mut held: Held, orbits: List[OrbitSolver], program: ContinuedProgram, plans: Int,
                           starts: Starts, s: Settings, b: Branches[DEVICE], found: Found) raises -> Int:
    """The table of the found points (continuation/words.mojo `ct_found`)."""
    var where = starts.where.copy()
    var n = program.n
    var count = found.count()
    var table = call.room(count * ct_found(n))
    if count == 0:
        return table
    # ---- the cuts
    var system = Systems[DEVICE](call, program, plans, s, starts.kind, count, starts.free, 1, where)
    var events = call.says(found.words(0))
    var state = ct_room(call, count, system.l.width, where)
    var size = system.size
    call.run[CT_BRACKET](count, 2 * size * size * size, system.p, b.track, b.state, events, state)
    var left = call.room(ct_runs(count))
    var turn = 0
    while True:  # driver-loop: over the rounds of the cuts, sixty of them at most, each of max_corrections
        system.make(call, held, orbits, state)
        call.run[CT_LOCATE](count, 4 * size * size * size, system.p, system.system, 0, 0, state)
        turn += 1
        if turn % _LOOK == 0 and not _going(call, system.p, count, state, left):
            break
    call.run[CT_GATHER](count * ct_found(n), 4, system.p, state, 0, events, table)
    if found.has(CE_BRANCH) and starts.kind == CK_EQUILIBRIUM or found.has(CE_DOUBLE):
        system.make(call, held, orbits, state)
        system.edge = system.borders(call, where)
        var lines = call.room(count * (n + 1))
        if starts.kind == CK_EQUILIBRIUM:
            var h = CtEdge(program.n, program.k, program.product_slots).h
            call.run[CT_NULLS](count, 32 * size * size * size, system.p, system.system, state, 0, 0, system.edge)
            system.along(call, h + EB_FIRST * n, h + EB_FIRST * n, h + EB_ONE * n, True)
            system.along(call, h + EB_FIRST * n, h + EB_SECOND * n, h + EB_BOTH * n, True)
            system.along(call, h + EB_SECOND * n, h + EB_SECOND * n, h + EB_TWO * n, True)
            call.run[CT_SWITCH](count, 16 * n, system.p, 0, state, 0, lines, system.edge)
            call.run[CT_GATHER, 2](count, 2 * n, call.says([UInt64(n), UInt64(CE_BRANCH)]), 0, lines, events, table)
        else:
            call.run[CT_DOUBLED](count, 16 * n * n * n, system.p, system.system, state, 0, lines, system.edge)
            call.run[CT_GATHER, 2](count, 2 * n, call.says([UInt64(n), UInt64(CE_DOUBLE)]), 0, lines, events, table)
    # ---- the defining systems of the folds and of the Hopf points
    if starts.kind == CK_EQUILIBRIUM:
        if found.has(CE_FOLD):
            _refined[CK_FOLD, DEVICE](call, held, program, plans, starts, s, b, found, state, table)
        if found.has(CE_HOPF):
            _refined[CK_HOPF, DEVICE](call, held, program, plans, starts, s, b, found, state, table)
    return table


def _refined[KIND: Int, DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], mut held: Held, program: ContinuedProgram, plans: Int, starts: Starts,
                                      s: Settings, b: Branches[DEVICE], found: Found, cuts: Int, table: Int) raises:
    """The folds, or the Hopf points, of `found` by their defining systems, from the rows `cuts`."""
    var n = program.n
    var chosen = found.words(CE_FOLD if KIND == CK_FOLD else CE_HOPF)
    var count = len(chosen) // 4
    var events = call.says(chosen^)
    var system = Systems[DEVICE](call, program, plans, s, KIND, count, starts.free, 1, starts.where)
    var state = ct_room(call, count, system.l.width, starts.where)
    call.run[CT_REFINE](count, 16 * n, system.p, cuts, b.spectrum, events, state)
    _solved(call, held, system, state)
    var form = system.normal_form[KIND](call, state)
    call.run[CT_GATHER, 1](count, 4 * n, system.p, state, form, events, table)


# ---------------------------------------------------------------- the two functions


def _integrator(q: FnIntPtr) -> String:
    var names: List[String] = [String("RK45"), String("RK23"), String("DOP853"), String("Radau"), String("BDF"), String("LSODA")]
    return names[q[unsafe_offset=CQ_ODE]].copy()


def continuation[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """continuation(fun, y0, args, ..): the branches, their stability, and the bifurcations on them."""
    var where = String("mojolearn.integrate.continuation")
    var starts = Starts(a, q, where.copy())
    starts.second(q)
    var s = settings_of(q, f, starts.kind, starts.n, where)
    if starts.kind == CK_EQUILIBRIUM or starts.kind == CK_FOLD:
        if starts.period.given():
            raise ct_refused(where, "period belongs to kind 'hopf', whose frequency it gives, and to kind 'periodic_orbit'")
    elif starts.kind == CK_ORBIT and not starts.period.given():
        raise ct_refused(where, "kind 'periodic_orbit' needs the period of the orbit that y0 is a point of")
    elif starts.kind == CK_HOPF and not starts.period.given():
        raise ct_refused(where, "kind 'hopf' needs the period 2 pi / w of the Hopf point that y0 and args are, as point_period and "
            + "bifurcation_point answer it")
    if starts.tangent.given() and len(starts.free) == 2:
        raise ct_refused(where, "tangent0 is a direction of the state and of one parameter: kind 'fold' and kind 'hopf' start from their own")
    var program = ContinuedProgram(q[unsafe_offset=CQ_FUN], starts.n, starts.k, where)
    if q[unsafe_offset=CQ_SOLVER] != 0:
        large_branch[DEVICE](program, starts, s, large_settings(q, f, starts.n, where), q[unsafe_offset=CQ_DETECT] != 0, result)
        return
    var detect = q[unsafe_offset=CQ_DETECT] != 0 and len(starts.free) == 1
    if starts.kind != CK_ORBIT and (detect or len(starts.free) == 2):
        program.derive()
    var held = Held()  # (let go after the call's arrays, which are views of its words)
    var orbits = List[OrbitSolver]()
    if starts.kind == CK_ORBIT:
        orbits.append(OrbitSolver(program.record, starts.n, starts.k, _integrator(q), max(f[unsafe_offset=CF_RTOL], CT_LEAST_RTOL),
                                  f[unsafe_offset=CF_ATOL], where))
    var call = CellCall[ContinuationCells, DEVICE]()
    var plans = call.says(program.words.copy())
    var made = Answers(starts.there)
    var b = Branches[DEVICE](call, held, orbits, program, plans, starts, s)
    b.stability(call, held)
    b.answers(call, made, starts)
    if len(starts.free) == 2:
        made.end(call)
        _ = held^  # (its words are read until the wait above)
        made.mint(result)
        return
    var found = Found()
    if detect:
        found = _found_in(call, b)
    var table = _located(call, held, orbits, program, plans, starts, s, b, found)
    found.points(call, made, table, starts.n)
    made.end(call)
    _ = held^  # (its words are read until the wait above)
    found.fields(made)
    made.mint(result)


def bifurcation_point[DEVICE: Bool](a: FnIntPtr, q: FnIntPtr, f: FnF64Ptr, result: Int) raises:
    """bifurcation_point(fun, y0, args, parameter, kind, period): the folds, or the Hopf points, near the guesses, and how they move with args."""
    var where = String("mojolearn.integrate.bifurcation_point")
    var starts = Starts(a, q, where.copy())
    if starts.kind == CK_FOLD and starts.period.given():
        raise ct_refused(where, "period is a guess of 2 pi / w of a Hopf point; a fold has none")
    var tol = f[unsafe_offset=CF_TOL]
    if not (tol > 0.0 and tol < 1.0):
        raise ct_refused(where, "tol must be between 0 and 1, got " + String(tol))
    var corrections = q[unsafe_offset=CQ_CORRECTIONS]
    if corrections < 1:
        raise ct_refused(where, "max_corrections must be at least 1, got " + String(corrections))
    var s = Settings(tol, corrections)
    var program = ContinuedProgram(q[unsafe_offset=CQ_FUN], starts.n, starts.k, where)
    program.derive()
    var held = Held()  # (let go after the call's arrays, which are views of its words)
    var call = CellCall[ContinuationCells, DEVICE]()
    var plans = call.says(program.words.copy())
    var made = Answers(starts.there)
    if starts.kind == CK_FOLD:
        _points_near[CK_FOLD, DEVICE](call, held, made, program, plans, starts, s)
    else:
        _points_near[CK_HOPF, DEVICE](call, held, made, program, plans, starts, s)
    made.end(call)
    _ = held^  # (its words are read until the wait above)
    made.mint(result)


def _points_near[KIND: Int, DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], mut held: Held, mut made: Answers, program: ContinuedProgram,
                                          plans: Int, starts: Starts, s: Settings) raises:
    var n = starts.n
    var k = starts.k
    var batch = starts.batch
    var system = Systems[DEVICE](call, program, plans, s, KIND, batch, starts.free, 1, starts.where)
    var l = system.l
    var state = starts.laid(call, system.p, l)
    comptime if KIND == CK_HOPF:
        if not starts.period.given():  # (the frequency of the pair of J's eigenvalues nearest to the axis)
            system.columns_made(call, state)
            var words = (batch * n * n + 1) // 2
            var stack = call.room(words)
            call.run[CT_STACK, STACK_SYSTEMS](words, 8, system.p, system.system, 0, 0, stack)
            call.run[CT_GUESS](batch, 4 * n, system.p, 0, _eigenvalues(call, held, stack, batch, n), 0, state)
    _solved(call, held, system, state)
    var form = system.normal_form[KIND](call, state)
    # ---- how the unknowns move with args: the same systems with a column for each of its numbers behind the unknowns'
    var every = starts.free.copy()
    for j in range(k):  # small-loop(args)
        every.append(j)
    var wider = Systems[DEVICE](call, program, plans, s, KIND, batch, every, 1, starts.where, system.edge)
    var none = List[OrbitSolver]()
    wider.make(call, held, none, state)
    var size = wider.equations
    var moves = ct_room(call, batch, size * k, starts.where)
    call.run[CT_MOVES](batch, 2 * size * size * (size + k), wider.p, wider.system, state, 0, moves, ct_room(call, batch, size * (size + 2), starts.where))
    # ---- the answers
    var width = UInt64(l.width)
    call.run[CT_TAKE](batch * n, 1, call.says([UInt64(l.y), width, UInt64(n)]), state, 0, 0, made.ask(call, String("y"), starts.shape([n])))
    call.run[CT_TAKE](batch, 1, call.says([UInt64(l.y + l.size - 1), width, UInt64(1)]), state, 0, 0,
                      made.ask(call, String("parameter"), starts.shape(List[Int]())))
    comptime if KIND == CK_HOPF:
        call.run[CT_TAKE, 1](batch, 8, call.says([UInt64(l.y + n), width, UInt64(1)]), state, 0, 0,
                             made.ask(call, String("period"), starts.shape(List[Int]())))
    var line = UInt64(1 + 2 * n)
    call.run[CT_TAKE](batch, 1, call.says([UInt64(0), line, UInt64(1)]), form, 0, 0, made.ask(call, String("normal_form"), starts.shape(List[Int]())))
    call.run[CT_TAKE](batch * n, 1, call.says([UInt64(1), line, UInt64(n)]), form, 0, 0, made.ask(call, String("vector"), starts.shape([n])))
    comptime if KIND == CK_HOPF:
        call.run[CT_TAKE](batch * n, 1, call.says([UInt64(1 + n), line, UInt64(n)]), form, 0, 0,
                          made.ask(call, String("vector_imag"), starts.shape([n])))
    var each = UInt64(size * k)
    call.run[CT_TAKE](batch * n * k, 1, call.says([UInt64(0), each, UInt64(n * k)]), moves, 0, 0, made.ask(call, String("dy"), starts.shape([n, k])))
    call.run[CT_TAKE](batch * k, 1, call.says([UInt64((size - 1) * k), each, UInt64(k)]), moves, 0, 0,
                      made.ask(call, String("dparameter"), starts.shape([k])))
    comptime if KIND == CK_HOPF:
        call.run[CT_TAKE](batch * k, 1, call.says([UInt64(n * k), each, UInt64(k)]), moves, 0, 0, made.ask(call, String("dperiod"), starts.shape([k])))
    call.run[CT_TAKE](batch, 1, call.says([UInt64(l.s + CS_FOUND), width, UInt64(1)]), state, 0, 0,
                      made.ask(call, String("found"), starts.shape(List[Int]()), True))
