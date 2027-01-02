# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE EQUATIONS OF EVERY PROBLEM OF A CALL, MADE TOGETHER: `Systems` stages the steps that leave each problem's matrix and values at its point now
(continuation/cells_system.mojo, cells_border.mojo), for the branches, the cuts and the defining systems alike; and the sweeps of the normal forms.

  an equilibrium's   one launch: a thread a column
  a singular one's   that, the two solves, one pullback (a fold) or four (a Hopf point), and the rows put together. The first time the border is
                     turned four times, so that it has the null vectors' direction before a step is taken by it
  an orbit's         the starts laid out, one call of integrate.forward_sensitivity, and two launches

CARE: the arrays of a run are made once, before its first round; a round allocates nothing but the integrator's own. No state outside the call."""
from continuation.cells import ContinuationCells
from continuation.library import Held, OrbitSolver
from continuation.program import ContinuedProgram
from continuation.words import (
    CH_DIRECTION, CH_E, CH_FREE, CH_HIGH, CH_K, CH_LEAST, CH_LOW, CH_M, CH_MOST, CH_N, CH_NATURAL, CH_NEAR, CH_NEV, CH_NEWTON, CH_POINTS, CH_PP, CH_PS, CH_PY,
    CH_ROUND, CH_ROWS, CH_SECANT, CH_SELF, CH_STABLE, CH_STEP, CH_TIMES, CH_TOL, CH_W, CH_Y, CK_EQUILIBRIUM, CK_FOLD, CK_HOPF, CK_ORBIT, CT_ALONG, CT_BORDER,
    CT_BORDERED, CT_COLUMN, CT_EDGE, CT_NORMAL, CT_ORBIT, CT_ORBIT_IN, CT_PHASE, CT_PULL, CT_RESPONSE, CT_THIRD, CT_VECTORS, CtEdge, CtRow, EH_II,
    EH_I_MEAN, EH_I_TWICE, EH_MEAN, EH_PI, EH_PR, EH_QI, EH_QR, EH_RI, EH_RR, EH_R_MEAN, EH_R_TWICE, EH_THIRDS, EH_TWICE,
)
from core.cell_call import CellCall
from core.d64_words import D64_INF, D64_NEG_INF, dfrom_int, dw

#: the most 64-bit words of one array
comptime CT_MOST_WORDS = 2147483647
#: the border's turns before a first correction
comptime _TURNS = 4


struct Settings(Copyable, Movable):
    """What every run of a call is asked with."""
    var step: Float64
    var least: Float64
    var most: Float64
    var low: UInt64
    var high: UInt64
    var tol: Float64
    var near: Float64      # a cut's place
    var stable: Float64
    var rounding: Float64  # an eigenvalue's, of its matrix' norm
    var corrections: Int
    var points: Int
    var secant: Bool
    var natural: Bool
    var direction: Int

    def __init__(out self, tol: Float64, corrections: Int):
        """Of a point alone: nothing moves along a branch."""
        self.step = 0.0
        self.least = 0.0
        self.most = 0.0
        self.low = D64_NEG_INF
        self.high = D64_INF
        self.tol = tol
        self.near = tol
        self.stable = 0.0
        self.rounding = 0.0
        self.corrections = corrections
        self.points = 1
        self.secant = False
        self.natural = False
        self.direction = 1


def ct_header(program: ContinuedProgram, s: Settings, kind: Int, rows: Int, free: List[Int], moving: Int) -> List[UInt64]:
    """A run's numbers (continuation/words.mojo CH_*): `free` the places in args of the parameters' columns, the first `moving` of them unknowns."""
    var n = program.n
    var beside = 1 if kind == CK_HOPF or kind == CK_ORBIT else 0
    var equations = n
    if kind == CK_FOLD or kind == CK_ORBIT:
        equations = n + 1
    elif kind == CK_HOPF:
        equations = n + 2
    var h = List[UInt64](length=CH_FREE, fill=UInt64(0))
    h[CH_N] = UInt64(n)
    h[CH_K] = UInt64(program.k)
    h[CH_W] = UInt64(beside)
    h[CH_PY] = UInt64(moving)
    h[CH_E] = UInt64(equations)
    h[CH_M] = UInt64(n + beside + len(free))
    h[CH_Y] = UInt64(n + beside + moving)
    h[CH_NEAR] = dw(s.near)
    h[CH_ROUND] = dw(s.rounding)
    h[CH_PP] = UInt64(program.product_at)
    h[CH_PS] = UInt64(program.product_slots)
    h[CH_TOL] = dw(s.tol)
    h[CH_STEP] = dw(s.step)
    h[CH_LEAST] = dw(s.least)
    h[CH_MOST] = dw(s.most)
    h[CH_LOW] = s.low
    h[CH_HIGH] = s.high
    h[CH_NEWTON] = UInt64(s.corrections)
    h[CH_POINTS] = UInt64(s.points)
    h[CH_SECANT] = UInt64(1 if s.secant else 0)
    h[CH_NATURAL] = UInt64(1 if s.natural else 0)
    h[CH_DIRECTION] = dfrom_int(s.direction)
    h[CH_STABLE] = dw(s.stable)
    h[CH_ROWS] = UInt64(rows)
    h[CH_SELF] = UInt64(free[0])
    h[CH_TIMES] = UInt64(n + 1 + program.k)
    h[CH_NEV] = UInt64(n)
    for j in range(len(free)):  # small-loop(the parameters)
        h.append(UInt64(free[j]))
    return h^


def ct_room[DEVICE: Bool](mut call: CellCall[ContinuationCells, DEVICE], rows: Int, each: Int, where: String) raises -> Int:
    """An array of `each` words a problem; refused in words past one array's."""
    if each > 0 and rows > CT_MOST_WORDS // each:
        raise Error("ValueError: " + where + ": " + String(rows) + " problems of " + String(each) + " words pass one array's "
                    + String(CT_MOST_WORDS) + ": ask fewer points, or fewer branches a call")
    return call.room(rows * each)


struct Systems[DEVICE: Bool](Movable):
    """The systems of `rows` problems of one kind (module note). Every member but the counts is an array of the call."""
    var kind: Int
    var rows: Int
    var n: Int
    var k: Int
    var size: Int    # the unknowns, the columns and the numbers of a row of the system
    var columns: Int
    var equations: Int
    var slots: Int   # the product's
    var work: Int
    var product_work: Int
    var times: Int
    #: the numbers of the run, and where a problem's own words stand
    var p: Int
    var l: CtRow
    var plans: Int
    var system: Int
    var scratch: Int
    var edge: Int
    var starts: Int
    #: the places that each pullback of the singular equation reads and writes
    var pulls: List[Int]
    var turned: Bool

    def __init__(out self, mut call: CellCall[ContinuationCells, Self.DEVICE], program: ContinuedProgram, plans: Int, s: Settings, kind: Int, rows: Int,
                 free: List[Int], moving: Int, where: String, edge: Int = 0) raises:
        """`edge`: another run's borders of the same problems, which are turned already."""
        var h = ct_header(program, s, kind, rows, free, moving)
        self.kind = kind
        self.rows = rows
        self.n = program.n
        self.k = program.k
        self.size = Int(h[CH_Y])
        self.columns = Int(h[CH_M])
        self.equations = Int(h[CH_E])
        self.slots = program.product_slots
        self.work = program.work
        self.product_work = program.product_work
        self.times = Int(h[CH_TIMES])
        self.l = CtRow(program.n, program.k, self.size)
        self.p = call.says(h^)
        self.plans = plans
        self.system = ct_room(call, rows, self.equations * (self.columns + 1), where)
        var threads = rows if kind == CK_ORBIT else rows * self.columns
        self.scratch = ct_room(call, threads, 2 * program.slots + 1 + 2 * program.n + program.k, where)
        self.edge = edge
        self.turned = edge != 0
        self.starts = 0
        if kind == CK_ORBIT:
            self.starts = ct_room(call, rows + 1, self.times, where)
        self.pulls = List[Int]()
        if kind != CK_FOLD and kind != CK_HOPF:
            return
        if edge == 0:
            self.edge = self.borders(call, where)
        # (v, the seed, where, whether it is taken off: of a Hopf point w^H dJ v, its real part, then its imaginary one)
        var n = program.n
        var e = CtEdge(program.n, program.k, program.product_slots)
        self.pulls.append(call.says([UInt64(e.v), UInt64(e.w), UInt64(e.pull), UInt64(1)]))
        if kind == CK_HOPF:
            self.pulls.append(call.says([UInt64(e.v + n), UInt64(e.w + n), UInt64(e.pull), UInt64(1)]))
            self.pulls.append(call.says([UInt64(e.v + n), UInt64(e.w), UInt64(e.pull + e.given), UInt64(1)]))
            self.pulls.append(call.says([UInt64(e.v), UInt64(e.w + n), UInt64(e.pull + e.given), UInt64(0)]))

    def borders(self, mut call: CellCall[ContinuationCells, Self.DEVICE], where: String) raises -> Int:
        """A border a problem, its first vectors laid."""
        var made = ct_room(call, self.rows, CtEdge(self.n, self.k, self.slots).width, where)
        call.run[CT_EDGE](self.rows, 4 * self.n, self.p, 0, 0, 0, 0, made)
        return made

    def make(mut self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held, orbits: List[OrbitSolver], state: Int) raises:
        """Every problem's system at its point now."""
        if self.kind == CK_ORBIT:
            self._returned(call, held, orbits, state)
            return
        self.columns_made(call, state)
        if self.kind == CK_EQUILIBRIUM:
            return
        for _ in range(1 if self.turned else _TURNS):  # driver-loop: over the border's turns, one after the first round
            if self.kind == CK_FOLD:
                self._singular[CK_FOLD](call, state)
            else:
                self._singular[CK_HOPF](call, state)
        self.turned = True

    def columns_made(self, mut call: CellCall[ContinuationCells, Self.DEVICE], state: Int) raises:
        call.run[CT_COLUMN](self.rows * self.columns, 3 * self.work + 8 * self.n, self.p, state, 0, self.plans, self.system, self.scratch)

    def _singular[KIND: Int](self, mut call: CellCall[ContinuationCells, Self.DEVICE], state: Int) raises:
        var n = self.n
        var m = 2 * n + 2
        call.run[CT_BORDER, KIND](self.rows, 2 * m * m * m, self.p, state, 0, 0, self.system, self.edge)
        for j in range(len(self.pulls)):  # small-loop(one pullback, or four)
            call.run[CT_PULL](self.rows, 4 * self.product_work, self.p, 0, self.pulls[j], self.plans, 0, self.edge)
        call.run[CT_BORDERED, KIND](self.rows, 16 * n, self.p, 0, 0, 0, self.system, self.edge)

    def along(self, mut call: CellCall[ContinuationCells, Self.DEVICE], v: Int, y: Int, dst: Int, whole: Bool) raises:
        """f''(v, y) of every problem, the three places in its border's words."""
        var places = call.says([UInt64(v), UInt64(y), UInt64(dst), UInt64(1 if whole else 0)])
        call.run[CT_ALONG](self.rows, 3 * self.product_work, self.p, 0, places, self.plans, 0, self.edge)

    def _third(self, mut call: CellCall[ContinuationCells, Self.DEVICE], v: Int, seed: Int, x: Int, dst: Int) raises:
        var places = call.says([UInt64(v), UInt64(seed), UInt64(x), UInt64(dst)])
        call.run[CT_THIRD](self.rows, 8 * self.product_work, self.p, 0, places, self.plans, 0, self.edge)

    def _returned(self, mut call: CellCall[ContinuationCells, Self.DEVICE], mut held: Held, orbits: List[OrbitSolver], state: Int) raises:
        # (two float32 a word: a batch of an odd count of numbers has its last orbit twice)
        var batch = self.rows + (self.rows * self.times) % 2
        call.run[CT_ORBIT_IN](batch * self.times // 2, 2, self.p, state, 0, 0, self.starts)
        var ends = 0
        var slopes = 0
        var on = False
        orbits[0].returns(held, call.place(self.starts), Self.DEVICE, batch, ends, slopes, on)
        var before = len(call.kept)
        var y = call.given(ends, batch * self.times // 2, on)
        var dy = call.given(slopes, batch * self.times * self.times // 2, on)
        call.run[CT_ORBIT](self.rows, 8 * self.n * self.n, self.p, state, y, dy, self.system)
        call.run[CT_PHASE](self.rows, self.work + 8 * self.n, self.p, state, 0, self.plans, self.system, self.scratch)
        call.drop(before)  # (waits: the integrator's words are read no more)
        held.last_freed()

    def normal_form[KIND: Int](self, mut call: CellCall[ContinuationCells, Self.DEVICE], state: Int) raises -> Int:
        """The array of every problem's normal form, 1 + 2 n numbers each (continuation/cells_form.mojo), of the systems made last."""
        var n = self.n
        var h = CtEdge(self.n, self.k, self.slots).h
        var made = call.room(self.rows * (1 + 2 * n))
        call.run[CT_VECTORS, KIND](self.rows, 16 * n, self.p, 0, state, 0, 0, self.edge)
        self.along(call, h + EH_QR * n, h + EH_QR * n, h + EH_RR * n, False)
        comptime if KIND == CK_HOPF:
            self.along(call, h + EH_QI * n, h + EH_QI * n, h + EH_II * n, False)
            self.along(call, h + EH_QR * n, h + EH_QI * n, h + EH_RI * n, False)
            call.run[CT_RESPONSE](self.rows, 16 * n * n * n, self.p, self.system, state, 0, 0, self.edge)
            for side in range(2):  # small-loop(the two parts of q)
                var q = h + (EH_QR if side == 0 else EH_QI) * n
                self.along(call, q, h + EH_MEAN * n, h + (EH_R_MEAN if side == 0 else EH_I_MEAN) * n, False)
                var to = h + (EH_R_TWICE if side == 0 else EH_I_TWICE) * n
                self.along(call, q, h + EH_TWICE * n, to, False)
                self.along(call, q, h + (EH_TWICE + 1) * n, to + n, False)
                self._third(call, q, h + EH_PR * n, h + EH_QR * n, h + EH_THIRDS * n + 2 * side)
                self._third(call, q, h + EH_PI * n, h + EH_QI * n, h + EH_THIRDS * n + 2 * side + 1)
        call.run[CT_NORMAL, KIND](self.rows, 16 * n, self.p, 0, state, 0, made, self.edge)
        return made
