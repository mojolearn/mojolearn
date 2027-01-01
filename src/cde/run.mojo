# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DRIVERS of this family over either column (cde/column.mojo): every trajectory of a solve forward and backward, a range of them a
launch; the sum of a batch's rows. A driver loops over ranges and launches and reads a trajectory's few ints between two of them, or
nothing where the number of steps is known (a fixed step); it never loops over an array's words.

A PROGRAM THAT CALLS THE LIBRARY is replayed between two launches for each trajectory that asked (optimize/asked_stepper.mojo).

THE WORD W of a solve forward (cde/solve_body.mojo): float32, or a binary64 in 64 bits. The gradients are float32.

CARE: once a call, or a fit: the workspaces, the plan, the ints. A launch allocates nothing. State: none."""
from std.math import ceildiv
from std.memory import ArcPointer
from cde.adjoint_body import CdeAdjointField
from cde.column import CdeArgs, CdeCell, CdeColumn, Words, word_singles
from cde.path_cells import FOLD_ROWS, Fold, PathCopy
from cde.pull_body import cd_pull
from cde.solve_body import CdeField, cd_solve, cd_solve_asked
from cde.words import (
    CDE_FIXED, CD_DONE, CD_LAUNCH, CD_PULLED, CD_RUNNING, CI_REPORT, CI_STATE, CI_TAKEN, CI_WIDE, CP_ASK_D, CP_ASK_ROOM, CP_ASK_ROWS,
    CP_AT_SOLVER, CP_K, CP_KEEP, CP_K_EACH, CP_LAUNCH, CP_METHOD, CP_N, CP_NT, CP_ROWS, CP_WORDS, CP_X_EACH, CP_X_WORDS, CP_Z_EACH, cd_layout,
    cd_row_words, cp,
)
from checks.numerics import _nd_nan
from core.fn_f5_shared import f5_words32
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from optimize.asked_stepper import AskedSteps, StepReplay, StepTapes
from optimize.words import opt_range
from pkpd.bodies import FPtr, IPtr
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK23, PK_METHOD_RK45
from pkpd.width_steps import WPtr

#: the operations one launch takes a float64 trajectory: on an Apple GPU each is integer work, and a launch may not run for seconds
#: (optimize/ivp_fn_entry.mojo `_launch_steps`, whose number this is). Where a launch ends changes no word of the answer.
comptime _WIDE_LAUNCH = 16777216


struct SolveCell[M: Int, ASKS: Bool, WORD: DType](CdeCell):
    """Trajectory `item` forward: a z0, b args, c the paths, d the float block, e the workspaces, f the kept steps, g the states; p the call's
    ints, q the trajectories'. k: 1 where the trajectories start, and twice the trajectories of the launch."""

    comptime W = Self.WORD

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: WPtr[Self.W], b: WPtr[Self.W], c: WPtr[Self.W], d: WPtr[Self.W], e: WPtr[Self.W], f: WPtr[Self.W],
            g: WPtr[Self.W], h: WPtr[Self.W], p: IPtr, q: IPtr):
        var n = cp(p, CP_N)
        var z0 = a.unsafe_offset(item * n * cp(p, CP_Z_EACH))
        var args = b.unsafe_offset(item * cp(p, CP_K) * cp(p, CP_K_EACH))
        var x = c.unsafe_offset(item * cp(p, CP_X_WORDS) * cp(p, CP_X_EACH))
        var ws = e.unsafe_offset(slot * cp(p, CP_WORDS))
        var iw = q.unsafe_offset(slot * CI_WIDE)
        var kept = f.unsafe_offset(slot * cp(p, CP_KEEP) * cd_row_words(n, cp(p, CP_ROWS)))
        var zs = g.unsafe_offset(item * cp(p, CP_NT) * n)
        comptime if Self.ASKS:
            comptime assert Self.W == DType.float32, "a program that calls the library is replayed in float32"
            cd_solve_asked[CdeField[True], Self.M](rebind[FPtr](z0), rebind[FPtr](args), rebind[FPtr](x), rebind[FPtr](d), p, rebind[FPtr](ws),
                                                   iw, rebind[FPtr](kept), rebind[FPtr](zs), (k & 1) != 0, slot, k >> 1)
        else:
            cd_solve[CdeField[False, Self.W], Self.M](z0, args, x, d, p, ws, iw, kept, zs, (k & 1) != 0)


struct PullCell[M: Int, ASKS: Bool](CdeCell):
    """Trajectory `item` backward: a the paths, b the gradient in the states, c z0's, d, e, f, p, q, k as in `SolveCell`, g args' and h the paths'
    gradient, a row a trajectory."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = cp(p, CP_N)
        var words = cp(p, CP_X_WORDS)
        cd_pull[Self.M, Self.ASKS](
            a.unsafe_offset(item * words * cp(p, CP_X_EACH)), d, p, e.unsafe_offset(slot * cp(p, CP_WORDS)), q.unsafe_offset(slot * CI_WIDE),
            f.unsafe_offset(slot * cp(p, CP_KEEP) * cd_row_words(n, cp(p, CP_ROWS))), b.unsafe_offset(item * cp(p, CP_NT) * n),
            c.unsafe_offset(item * n), g.unsafe_offset(item * cp(p, CP_K)), h.unsafe_offset(item * words), (k & 1) != 0, slot, k >> 1)


struct AdjointCell[M: Int, ASKS: Bool](CdeCell):
    """Trajectory `item`'s adjoint equations: a the paths, b args, c the gradient in the states, f the states, h the paths' gradient, a row a
    trajectory; d, e, p, q, k as in `SolveCell`. The other gradients stay in the workspace for `AdjointEnds`."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var rows = item * cp(p, CP_NT) * cp(p, CP_N)
        var args = b.unsafe_offset(item * cp(p, CP_K) * cp(p, CP_K_EACH))
        var x = a.unsafe_offset(item * cp(p, CP_X_WORDS) * cp(p, CP_X_EACH))
        var ws = e.unsafe_offset(slot * cp(p, CP_WORDS))
        var iw = q.unsafe_offset(slot * CI_WIDE)
        var own = h.unsafe_offset(item * cp(p, CP_X_WORDS))
        comptime if Self.ASKS:
            cd_solve_asked[CdeAdjointField[True], Self.M](c.unsafe_offset(rows), args, x, d, p, ws, iw, own, f.unsafe_offset(rows), (k & 1) != 0,
                                                          slot, k >> 1)
        else:
            cd_solve[CdeAdjointField[False], Self.M](c.unsafe_offset(rows), args, x, d, p, ws, iw, own, f.unsafe_offset(rows), (k & 1) != 0)


struct AdjointEnds(CdeCell):
    """What trajectory `item`'s adjoint equations came to: c z0's gradient, g args', a row a trajectory; NaN where they did not reach the first
    time."""

    comptime W = DType.float32

    @staticmethod
    def run(item: Int, slot: Int, k: Int, a: FPtr, b: FPtr, c: FPtr, d: FPtr, e: FPtr, f: FPtr, g: FPtr, h: FPtr, p: IPtr, q: IPtr):
        var n = cp(p, CP_N)
        var own = cp(p, CP_K)
        var y = e.unsafe_offset(slot * cp(p, CP_WORDS) + cp(p, CP_AT_SOLVER))
        var done = Int(q[unsafe_offset=slot * CI_WIDE + CI_STATE]) == CD_DONE
        for i in range(n):
            c[unsafe_offset=item * n + i] = y[unsafe_offset=n + i] if done else _nd_nan()
        for i in range(own):
            g[unsafe_offset=item * own + i] = y[unsafe_offset=2 * n + i] if done else _nd_nan()


struct CdeArrays(ImplicitlyCopyable, Movable):
    """The arrays of a solve where the column computes; the gradients hold a row a trajectory."""

    var z0: Words
    var args: Words
    var x: Words
    var zs: Words
    var given: Words
    var z0_bar: Words
    var args_bar: Words
    var x_bar: Words

    def __init__(out self):
        self.z0 = Words()
        self.args = Words()
        self.x = Words()
        self.zs = Words()
        self.given = Words()
        self.z0_bar = Words()
        self.args_bar = Words()
        self.x_bar = Words()


#: of float32: the ready model's, and every gradient's
comptime CdeSolver = CdeSolving[DType.float32]


struct CdeSolving[W: DType](Movable):
    """A solve laid out: its words, and what a launch of it needs (`begin` rents that once)."""

    var p: List[Int]
    var c: List[Scalar[Self.W]]
    var steps: Int  # a trajectory's steps, of a method with a fixed step; 0: they are chosen
    var work: Int   # a trajectory's scalar operations
    var each: Int   # a step's
    var asked: AskedSteps
    var replay: List[ArcPointer[StepReplay]]
    var tapes: List[ArcPointer[StepTapes]]
    var prm: Words
    var spec: Words
    var ws: Words
    var iw: Words
    var kept: Words
    var most: Int   # the trajectories of one launch

    def __init__(out self, var p: List[Int], var c: List[Scalar[Self.W]], steps: Int, work: Int, each: Int, var asked: AskedSteps):
        self.p = p^
        self.c = c^
        self.steps = steps
        self.work = work
        self.each = each
        self.asked = asked^
        self.replay = List[ArcPointer[StepReplay]]()
        self.tapes = List[ArcPointer[StepTapes]]()
        self.prm = Words()
        self.spec = Words()
        self.ws = Words()
        self.iw = Words()
        self.kept = Words()
        self.most = 1

    def begin[E: CdeColumn](mut self, mut col: E, total: Int) raises:
        """What the launches of `total` trajectories need. Again where CP_KEEP has changed since."""
        cd_layout(self.p)
        self.p[CP_LAUNCH] = CD_LAUNCH
        comptime if Self.W != DType.float32:
            self.p[CP_LAUNCH] = max(1, min(CD_LAUNCH, _WIDE_LAUNCH // max(self.each, 1)))
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            self.p[CP_LAUNCH] = 1 << 30  # (a host task has no time it must end in)
        if self.asked.on:
            self.p[CP_LAUNCH] = 1
            if len(self.replay) == 0:
                self.replay.append(ArcPointer(StepReplay(self.asked)))
        else:
            self.prm = col.put(self.c)
        var rows = self.p[CP_KEEP] * cd_row_words(self.p[CP_N], self.p[CP_ROWS])
        comptime SINGLES = word_singles[Self.W]()
        self.most = opt_range(SINGLES * (self.p[CP_WORDS] + rows) + CI_WIDE, total)
        self.spec = col.put_ints(self.p)
        self.ws = col.rent(SINGLES * self.most * self.p[CP_WORDS])
        self.iw = col.rent_ints(self.most * CI_WIDE)
        self.kept = Words()
        if rows > 0:
            self.kept = col.rent(SINGLES * self.most * rows)

    def launches(self) -> Int:
        """How many launches take every step; 0 where that is not known."""
        if self.steps == 0 or self.asked.on:
            return 0
        return ceildiv(self.steps, self.p[CP_LAUNCH])

    def round[E: CdeColumn](mut self, mut col: E) raises -> Words:
        """The float block of the next launch, of a call whose programs are replayed: the tapes lie behind it."""
        self.tapes[0][].round(self.asked.where)
        if self.p[CP_ASK_ROWS] != self.tapes[0][].rows:  # (the first round of a range, and one whose tapes grew)
            self.p[CP_ASK_ROWS] = self.tapes[0][].rows
            self.spec = col.put_ints(self.p)
        return Words(self.tapes[0][].block.base(), self.tapes[0][].block.count)

    def answered(mut self, ints: Int) raises -> Bool:
        """The programs replayed for the trajectories that asked. Whether one did."""
        return self.tapes[0][].answered(ints, CI_WIDE, CI_REPORT, self.asked, self.replay[0][])

    def end(mut self) raises:
        self.tapes.clear()
        for k in range(len(self.replay)):  # small-loop(none or one)
            self.replay[k][].end()
        self.replay.clear()

    def close(mut self):
        """On the way out of a call that failed."""
        for k in range(len(self.replay)):  # small-loop(none or one)
            self.replay[k][].close()
        self.replay.clear()


def _launched[W: DType, //, E: CdeColumn, F: CdeCell, ASKS: Bool](mut col: E, mut s: CdeSolving[W], given: CdeArgs, first: Int, count: Int,
                                                                   last: Int) raises -> Int:
    """Launches of F over a range until no trajectory of it is before state `last` (CD_RUNNING: until none runs; CD_PULLED: until each is
    pulled). Answers where the trajectories' ints are on the host as the last launch left them, until the next `home_ints`; 0: they were
    not asked home."""
    var known = s.launches()
    var args = given
    var start = 1
    var made = 0
    while True:  # driver-loop: over the launches of a range
        comptime if ASKS:
            args.d = s.round(col)
        args.p = s.spec
        col.cells[F](count, first, start | (count << 1), args, count * s.work)
        start = 0
        made += 1
        if known > 0:
            if made == known:
                return 0
            continue
        var ints = col.home_ints(s.iw.part(0, count * CI_WIDE))
        var wanted = False
        comptime if ASKS:
            wanted = s.answered(ints)
        for t in range(count):  # driver-loop: over the trajectories' states
            var state = Int(f5_words32(ints)[unsafe_offset=t * CI_WIDE + CI_STATE])
            wanted = wanted or (state == CD_RUNNING if last == CD_RUNNING else state != last)
        if not wanted:
            return ints


def _forward[W: DType, //, E: CdeColumn, M: Int, ASKS: Bool](mut col: E, mut s: CdeSolving[W], w: CdeArrays, first: Int, count: Int) raises -> Int:
    var args = CdeArgs()
    args.a = w.z0
    args.b = w.args
    args.c = w.x
    args.d = s.prm
    args.e = s.ws
    args.f = s.kept
    args.g = w.zs
    args.q = s.iw
    comptime if ASKS:
        s.tapes.clear()
        s.tapes.append(ArcPointer(StepTapes(rebind[List[Float32]](s.c), count, s.p[CP_ASK_D], s.p[CP_ASK_ROOM])))
        s.p[CP_ASK_ROWS] = 0
    return _launched[E, SolveCell[M, ASKS, W], ASKS](col, s, args, first, count, CD_RUNNING)


def _backward[W: DType, //, E: CdeColumn, M: Int, ASKS: Bool](mut col: E, mut s: CdeSolving[W], w: CdeArrays, first: Int, count: Int) raises:
    comptime assert W == DType.float32, "a gradient is float32"
    var args = CdeArgs()
    args.a = w.x
    args.b = w.given
    args.c = w.z0_bar
    args.d = s.prm
    args.e = s.ws
    args.f = s.kept
    args.g = w.args_bar
    args.h = w.x_bar
    args.q = s.iw
    _ = _launched[E, PullCell[M, ASKS], ASKS](col, s, args, first, count, CD_PULLED)


def _adjoint[E: CdeColumn, M: Int, ASKS: Bool](mut col: E, mut s: CdeSolver, w: CdeArrays, first: Int, count: Int) raises -> Int:
    var args = CdeArgs()
    args.a = w.x
    args.b = w.args
    args.c = w.given
    args.d = s.prm
    args.e = s.ws
    args.f = w.zs
    args.h = w.x_bar
    args.q = s.iw
    comptime if ASKS:
        s.tapes.clear()
        s.tapes.append(ArcPointer(StepTapes(s.c, count, s.p[CP_ASK_D], s.p[CP_ASK_ROOM])))
        s.p[CP_ASK_ROWS] = 0
    return _launched[E, AdjointCell[M, ASKS], ASKS](col, s, args, first, count, CD_RUNNING)


def cde_adjoint[E: CdeColumn](mut col: E, mut s: CdeSolver, w: CdeArrays, total: Int, mut counts: CdeCounts) raises:
    """The gradients of every trajectory by the continuous adjoint, from the states w.zs of a solve that is over; `s`, the adjoint equations'
    own solver, has begun."""
    var method = s.p[CP_METHOD]
    var ends = CdeArgs()
    ends.c = w.z0_bar
    ends.e = s.ws
    ends.g = w.args_bar
    ends.q = s.iw
    var first = 0
    while first < total:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(s.most, total - first)
        var ints: Int
        if s.asked.on:
            if method == CDE_FIXED:
                ints = _adjoint[E, CDE_FIXED, True](col, s, w, first, count)
            elif method == PK_METHOD_RK45:
                ints = _adjoint[E, PK_METHOD_RK45, True](col, s, w, first, count)
            elif method == PK_METHOD_RK23:
                ints = _adjoint[E, PK_METHOD_RK23, True](col, s, w, first, count)
            else:
                ints = _adjoint[E, PK_METHOD_DOP853, True](col, s, w, first, count)
        elif method == CDE_FIXED:
            ints = _adjoint[E, CDE_FIXED, False](col, s, w, first, count)
        elif method == PK_METHOD_RK45:
            ints = _adjoint[E, PK_METHOD_RK45, False](col, s, w, first, count)
        elif method == PK_METHOD_RK23:
            ints = _adjoint[E, PK_METHOD_RK23, False](col, s, w, first, count)
        else:
            ints = _adjoint[E, PK_METHOD_DOP853, False](col, s, w, first, count)
        ends.p = s.spec
        col.cells[AdjointEnds](count, first, 0, ends, 2 * count * (s.p[CP_N] + s.p[CP_K]))  # (it writes no int)
        _counted(col, s, ints, first, count, counts)
        first += count


def cde_forward[W: DType, //, E: CdeColumn](mut col: E, mut s: CdeSolving[W], w: CdeArrays, first: Int, count: Int) raises -> Int:
    """Trajectories first .. first + count - 1 (at most `s.most`) from their start to their end. Answers as `_launched`."""
    var method = s.p[CP_METHOD]
    comptime if W == DType.float32:  # (a program that calls the library has no float64 answer: cde/solve_entry.mojo)
        if s.asked.on:
            if method == CDE_FIXED:
                return _forward[E, CDE_FIXED, True](col, s, w, first, count)
            if method == PK_METHOD_RK45:
                return _forward[E, PK_METHOD_RK45, True](col, s, w, first, count)
            if method == PK_METHOD_RK23:
                return _forward[E, PK_METHOD_RK23, True](col, s, w, first, count)
            return _forward[E, PK_METHOD_DOP853, True](col, s, w, first, count)
    if method == CDE_FIXED:
        return _forward[E, CDE_FIXED, False](col, s, w, first, count)
    if method == PK_METHOD_RK45:
        return _forward[E, PK_METHOD_RK45, False](col, s, w, first, count)
    if method == PK_METHOD_RK23:
        return _forward[E, PK_METHOD_RK23, False](col, s, w, first, count)
    return _forward[E, PK_METHOD_DOP853, False](col, s, w, first, count)


def cde_backward[W: DType, //, E: CdeColumn](mut col: E, mut s: CdeSolving[W], w: CdeArrays, first: Int, count: Int) raises:
    """The gradient of the trajectories of the last `cde_forward`, whose steps were kept."""
    var method = s.p[CP_METHOD]
    if s.asked.on:
        if method == CDE_FIXED:
            _backward[E, CDE_FIXED, True](col, s, w, first, count)
        elif method == PK_METHOD_RK45:
            _backward[E, PK_METHOD_RK45, True](col, s, w, first, count)
        elif method == PK_METHOD_RK23:
            _backward[E, PK_METHOD_RK23, True](col, s, w, first, count)
        else:
            _backward[E, PK_METHOD_DOP853, True](col, s, w, first, count)
        return
    if method == CDE_FIXED:
        _backward[E, CDE_FIXED, False](col, s, w, first, count)
    elif method == PK_METHOD_RK45:
        _backward[E, PK_METHOD_RK45, False](col, s, w, first, count)
    elif method == PK_METHOD_RK23:
        _backward[E, PK_METHOD_RK23, False](col, s, w, first, count)
    else:
        _backward[E, PK_METHOD_DOP853, False](col, s, w, first, count)


struct CdeCounts(Movable):
    """What the trajectories' steps came to."""

    var state: List[Int32]
    var taken: List[Int32]

    def __init__(out self, total: Int):
        self.state = List[Int32](length=total, fill=Int32(0))
        self.taken = List[Int32](length=total, fill=Int32(0))

    def take(mut self, ints: Int, first: Int, count: Int):
        for t in range(count):  # PACK: the trajectories' numbers
            var own = f5_words32(ints).unsafe_offset(t * CI_WIDE)
            self.state[first + t] = own[unsafe_offset=CI_STATE]
            self.taken[first + t] = own[unsafe_offset=CI_TAKEN]


def _counted[W: DType, //, E: CdeColumn](mut col: E, s: CdeSolving[W], ints: Int, first: Int, count: Int, mut counts: CdeCounts) raises:
    """A range's counts, from the ints that its last launch's look brought home, or (0) brought home now."""
    if ints != 0:
        counts.take(ints, first, count)
    else:
        counts.take(col.home_ints(s.iw.part(0, count * CI_WIDE)), first, count)


def cde_solve_all[W: DType, //, E: CdeColumn](mut col: E, mut s: CdeSolving[W], w: CdeArrays, total: Int, pulls: Bool, mut counts: CdeCounts) raises:
    """Every trajectory forward and, `pulls` (of float32), its gradient. `s` has begun."""
    var first = 0
    while first < total:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(s.most, total - first)
        var ints = cde_forward(col, s, w, first, count)
        _counted(col, s, ints, first, count, counts)
        comptime if W == DType.float32:
            if pulls:
                cde_backward(col, s, w, first, count)
        first += count


# ---------------------------------------------------------------- the sum of a batch's rows
def fold_room(rows: Int, wide: Int) -> Int:
    """The words `fold_rows` needs beside its answer."""
    var room = 0
    var left = rows
    while left > FOLD_ROWS:  # small-loop(the levels)
        left = ceildiv(left, FOLD_ROWS)
        room += left * wide
    return room


def fold_rows[E: CdeColumn](mut col: E, src: Words, rows: Int, wide: Int, dst: Words, room: Words) raises:
    """dst (`wide` words) = the sum of src's `rows` rows, 256 rows a thread, then the sums of those: one order on every column."""
    if wide < 1:
        return
    var args = CdeArgs()
    args.a = src
    var left = rows
    var at = 0
    while True:  # driver-loop: over the levels
        var next = ceildiv(left, FOLD_ROWS)
        args.h = dst if next == 1 else room.part(at, next * wide)
        col.cells[Fold](next * wide, 0, (left << 32) | wide, args, left * wide)
        if next == 1:
            return
        at += next * wide
        args.a = args.h
        left = next


def copy_words[E: CdeColumn, W: DType = DType.float32](mut col: E, src: Words, dst: Words) raises:
    """The words W of `dst`, from `src`."""
    var args = CdeArgs()
    args.a = src
    args.h = dst
    var count = dst.count // word_singles[W]()
    col.cells[PathCopy[W]](count, 0, 0, args, count)
