# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""cdeint and cdeint_vjp behind the C interface: the caller's program admitted as solve_ivp's fun is (optimize/stepper_call.mojo), the stops
between which the path is one polynomial, the words of the solve (`solver_of`, which the ready model calls too), the answers. No Python
function is called.

IN FLOAT64 (dtype, cde/request.mojo THE WORD W): the same words and the same steps (cde/solve_body.mojo) in binary64, the program's numbers as
they were written; cdeint_vjp's steps backward and its adjoint equations too (lane w1464). A program that calls the library is float32's.

Once a call each; no state."""
from std.math import ceil
from checks.numerics import _nd_inf
from autograd.program_literals import ProgramLiterals
from cde.column import CdeColumn, Words, word_singles
from cde.request import (
    A_ARGS, A_GIVEN, A_TIMES, A_X, A_Z0, Answers, F_ATOL, F_FIRST, F_MAX, F_RTOL, F_STEP, Given, I_ADJOINT, I_FIRST_GIVEN, I_FUNC, I_LINEAR,
    I_METHOD, I_STEP_GIVEN, I_WITH_X, KnotGrid, PathShape, asks_wide, given_there, joined, lead_of, same_shape, word_text,
)
from cde.run import CdeArrays, CdeCounts, CdeSolving, cde_adjoint, cde_solve_all, fold_room, fold_rows
from cde.solve_body import CT_B, CT_C, CT_LEN
from cde.words import (
    CC_FIRST_STEP, CC_HEAD, CC_MAX_STEP, CC_SPAN, CC_T0, CDE_FIXED, CD_DONE, CP_ASKS, CP_ASK_D, CP_ASK_ROOM, CP_C, CP_F, CP_F_SLOTS, CP_K,
    CP_KEEP, CP_KNOTS, CP_K_EACH, CP_LEN, CP_LINEAR, CP_M, CP_METHOD, CP_N, CP_NT, CP_PB, CP_PULL, CP_ROWS, CP_STAGES, CP_STOPS, CP_STOP_T, CP_WIDTHS,
    CP_WORDS, CP_X_BAR, CP_X_EACH, CP_X_WORDS, CP_Z_EACH, CD_MOST_WORDS, CS_ANSWER, CS_LEN, CS_PIECE, CS_STEPS, cd_layout,
    cd_slopes,
)
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_shape_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from core.rk_tableau import dop853_words, rk23_words
from core.width_words import uabs, ueq, ugt, ult, upos_inf
from optimize.asked_programs import GivenProgram
from optimize.asked_step_cells import STEP_ASK_FUN
from optimize.asked_stepper import AskedSteps
from optimize.fn_shared import opt_shape
from optimize.program_work import program_work
from optimize.stepper_answer import stepper_rtol_floor, stepper_tiny
from optimize.stepper_call import stepper_checked, stepper_plan, stepper_wrong
from pkpd.codes import PK_METHOD_DOP853, PK_METHOD_RK23, PK_METHOD_RK45
from pkpd.width_steps import omax, onumber, oword
from usermodel.lower import um_plan_header
from usermodel.words import UH_OUTN, UH_SLOTS

#: the methods as the schema writes them
comptime METHOD_RK45 = 0
comptime METHOD_RK23 = 1
comptime METHOD_DOP853 = 2
comptime METHOD_EULER = 3
comptime METHOD_MIDPOINT = 4
comptime METHOD_RK4 = 5

comptime _MOST_STEPS = 1 << 24


def _fixed_table[W: DType](method: Int, mut stages: Int) -> List[Scalar[W]]:
    """A fixed step's a (four rows of four), b and c. 'rk4' is the classical one."""
    var t = List[Scalar[W]](length=CT_LEN, fill=Scalar[W](0))
    if method == METHOD_EULER:
        stages = 1
        t[CT_B] = oword[W](1.0)
    elif method == METHOD_MIDPOINT:
        stages = 2
        t[4] = oword[W](0.5)
        t[CT_B + 1] = oword[W](1.0)
        t[CT_C + 1] = oword[W](0.5)
    else:
        stages = 4
        t[4] = oword[W](0.5)
        t[9] = oword[W](0.5)
        t[14] = oword[W](1.0)
        t[CT_B] = oword[W](1.0 / 6.0)
        t[CT_B + 1] = oword[W](1.0 / 3.0)
        t[CT_B + 2] = oword[W](1.0 / 3.0)
        t[CT_B + 3] = oword[W](1.0 / 6.0)
        t[CT_C + 1] = oword[W](0.5)
        t[CT_C + 2] = oword[W](0.5)
        t[CT_C + 3] = oword[W](1.0)
    return t^


struct Stepping(Copyable, Movable):
    """How a solve steps: the method, the tolerances, the lengths."""

    var method: Int
    var rtol: Float64
    var atol: Float64
    var step: Float64   # a fixed step's; 0: the shortest piece
    var first: Float64  # 0: the solver's choice
    var most: Float64

    def __init__(out self, q: F5IntPtr, f: F5FloatPtr, where: String) raises:
        self.method = q[unsafe_offset=I_METHOD]
        self.rtol = f[unsafe_offset=F_RTOL]
        self.atol = f[unsafe_offset=F_ATOL]
        self.step = 0.0
        self.first = 0.0
        self.most = f[unsafe_offset=F_MAX]
        var fixed = self.method >= METHOD_EULER
        if q[unsafe_offset=I_STEP_GIVEN] != 0:
            self.step = f[unsafe_offset=F_STEP]
            if not fixed:
                raise Error("ValueError: " + where + ": step_size belongs to the methods with a fixed step, 'euler', 'midpoint' and 'rk4'; the others "
                            + "take first_step and max_step")
            if not (self.step > 0.0) or not (self.step < Float64(_nd_inf())):
                raise Error("ValueError: " + where + ": step_size must be a positive finite number, got " + String(self.step))
        if q[unsafe_offset=I_FIRST_GIVEN] != 0:
            self.first = f[unsafe_offset=F_FIRST]
            if fixed:
                raise Error("ValueError: " + where + ": first_step belongs to the methods that choose their steps, 'RK45', 'RK23' and 'DOP853'")
            if not (self.first > 0.0):
                raise Error("ValueError: `first_step` must be positive.")
        if not (self.most > 0.0):
            raise Error("ValueError: `max_step` must be positive.")
        if not (self.rtol >= 0.0) or not (self.rtol < Float64(_nd_inf())) or not (self.atol >= 0.0):
            raise Error("ValueError: " + where + ": rtol and atol must be finite and not negative")


def solver_of[W: DType, //](n: Int, k: Int, path: PathShape, grid: KnotGrid[W], times: List[Float64], by: Stepping, plan: List[Float32],
                            wide: ProgramLiterals, var asked: AskedSteps, mut notices: List[String], where: String) raises -> CdeSolving[W]:
    """The words of a solve of n components over `path`, whose program is `plan`, its numbers that float32 rounded in `wide`: from times[0]
    to the last of `times`, which increase strictly. `notices`: the warning of an rtol under the word's own (`stepper_rtol_floor`)."""
    var p = List[Int](length=CP_LEN, fill=0)
    var c = List[Scalar[W]](length=CC_HEAD, fill=Scalar[W](0))
    var fixed = by.method >= METHOD_EULER
    var stages = 0
    p[CP_N] = n
    p[CP_M] = n
    p[CP_C] = path.channels
    p[CP_K] = k
    p[CP_LINEAR] = 1 if path.linear else 0
    p[CP_X_WORDS] = path.words
    p[CP_NT] = len(times)
    p[CP_METHOD] = CDE_FIXED
    c[CC_T0] = oword[W](times[0])
    c[CC_MAX_STEP] = omax(oword[W](min(by.most, 1.7e308 if W == DType.uint64 else 3.4e38)), stepper_tiny[W]())
    if by.first > 0.0:
        c[CC_FIRST_STEP] = omax(oword[W](by.first), stepper_tiny[W]())
    p[CP_PB] = len(c)
    var rtol = List[Scalar[W]](length=1, fill=oword[W](by.rtol))
    if not fixed:  # (a fixed step reads none)
        stepper_rtol_floor(rtol, 1, notices)
    for _ in range(n):  # admission: the components
        c.append(rtol[0])
    for _ in range(n):  # admission: the components
        c.append(oword[W](by.atol))
    if fixed:
        c.extend(_fixed_table[W](by.method, stages))
    elif by.method == METHOD_RK23:
        p[CP_METHOD] = PK_METHOD_RK23
        c.extend(rk23_words[W]())
    elif by.method == METHOD_DOP853:
        p[CP_METHOD] = PK_METHOD_DOP853
        c.extend(dop853_words[W]())
    else:
        p[CP_METHOD] = PK_METHOD_RK45
    cd_slopes(p, stages)
    # the pieces, as times since the start
    p[CP_KNOTS] = len(c)
    var least = grid.times[1] - grid.times[0]
    for i in range(path.knots - 1):  # admission: the pieces
        c.append(oword[W](grid.times[i] - times[0]))
        least = min(least, grid.times[i + 1] - grid.times[i])
    p[CP_WIDTHS] = len(c)
    c.extend(grid.widths.copy())
    # the stops: the knots inside the interval and the times of the answer, in their order, two that W does not tell apart as one
    var step = by.step if by.step > 0.0 else least
    var stops = List[Scalar[W]]()
    var ints = List[Int]()
    var piece = grid.piece(times[0])
    var knot = piece + 1
    var now = times[0]
    var steps = 0
    for j in range(1, len(times)):  # admission: the times of the answer
        while True:  # admission: the knots before one
            var here = times[j]
            var at_knot = knot < path.knots - 1 and grid.times[knot] <= times[j]
            if at_knot:
                here = grid.times[knot]
            var answers = here == times[j]
            var off = oword[W](here - times[0])
            var before = stops[len(stops) - 1] if len(stops) > 0 else Scalar[W](0)
            if at_knot and not answers and ueq(oword[W](times[j] - times[0]), off):
                answers = True  # (the time of the answer is the knot, to W)
            if ugt(off, before):
                var count = 0
                if fixed:
                    var fits = (here - now) / step
                    if not (fits <= Float64(_MOST_STEPS)):
                        raise Error("ValueError: " + where + ": step_size makes more than 16777216 steps between two times")
                    count = max(Int(ceil(fits * (1.0 - 1e-9))), 1)
                    steps += count
                stops.append(off)
                ints.append(j if answers else -1)
                ints.append(piece)
                ints.append(count)
                now = here
            elif answers:
                raise Error("ValueError: " + where + ": two of the times are nearer than " + word_text[W]() + " resolves over the interval: "
                            + String(times[j - 1]) + " and " + String(times[j]))
            if at_knot:
                piece = knot
                knot += 1
            if answers:
                break
    if steps > CD_MOST_WORDS:
        raise Error("ValueError: " + where + ": step_size makes more than 2147483647 steps")
    p[CP_STOPS] = len(stops)
    if len(stops) > 0:
        c[CC_SPAN] = stops[len(stops) - 1]
    p[CP_STOP_T] = len(c)
    c.extend(stops^)
    # one trajectory's operations: a step's evaluations of the program and their shares of the later states
    var each = program_work(plan) + 3 * n * (p[CP_ROWS] + 2 * path.channels)
    var expected = steps if fixed else 3 * p[CP_STOPS] + 16
    var work = max(expected * p[CP_ROWS] * each, 1)
    p[CP_F_SLOTS] = um_plan_header(plan, UH_SLOTS)
    p[CP_F] = len(c)
    stepper_plan(c, plan, wide)
    if asked.on:
        # a program's scratch is its inputs, then its answer; the tapes stand behind the block (cde/solve_body.mojo)
        p[CP_F_SLOTS] = 1 + n + k + n * path.channels
        p[CP_ASKS] = len(c)
        p[CP_ASK_ROOM] = asked.room()
        p[CP_ASK_D] = asked.point_words() if asked.pulls else asked.points[STEP_ASK_FUN]
    p.extend(ints^)
    var a_step = p[CP_ROWS] * each
    return CdeSolving[W](p^, c^, steps, work, a_step, asked^)


def solver_pulls[W: DType, //](mut s: CdeSolving[W], with_x: Bool, where: String) raises:
    """The solve keeps CP_KEEP steps and is taken backward."""
    s.p[CP_PULL] = 1
    s.p[CP_X_BAR] = 1 if with_x else 0
    cd_layout(s.p)
    if s.p[CP_WORDS] + s.p[CP_KEEP] * (8 + (1 + s.p[CP_ROWS]) * s.p[CP_N]) > CD_MOST_WORDS:
        raise Error("MemoryError: " + where + ": the steps one trajectory has to keep for the gradient need more than 2147483647 " + word_text[W]()
                    + " words: a longer step, or looser tolerances")


def adjoint_of[W: DType, //](mut s: CdeSolving[W], with_x: Bool, where: String) raises -> CdeSolving[W]:
    """The solver of the adjoint equations (cde/adjoint_body.mojo) of a solve that is over: `s`'s words with a state of 2 n + k numbers, and 3 c
    more for the path's gradient, and its stops counted from the end. It has `s`'s programs from here on. The tolerances are the solve's, one
    pair for every component; first_step is the solve's own start's and is not taken."""
    var p = s.p.copy()
    var n = p[CP_N]
    var m = 2 * n + p[CP_K] + (3 * p[CP_C] if with_x else 0)
    var moved = 2 * (m - n)
    var c = List[Scalar[W]](capacity=len(s.c) + moved)
    for e in range(CC_HEAD):  # small-loop(the block's head)
        c.append(s.c[e])
    c[CC_FIRST_STEP] = Scalar[W](0)
    for part in range(2):  # small-loop(rtol, atol)
        for _ in range(m):  # admission: the components
            c.append(s.c[p[CP_PB] + part * n])
    for e in range(p[CP_PB] + 2 * n, len(s.c)):  # admission: the tableau, the pieces, the stops, the plan
        c.append(s.c[e])
    p[CP_M] = m
    p[CP_KNOTS] += moved
    p[CP_WIDTHS] += moved
    p[CP_STOP_T] += moved
    p[CP_F] += moved
    if p[CP_ASKS] != 0:
        p[CP_ASKS] += moved
    p[CP_PULL] = 1
    p[CP_X_BAR] = 1 if with_x else 0
    p[CP_KEEP] = 0
    # stop b leads to the forward's stop before the one it leaves, the last one to the start, over the piece and by the steps of the one it leaves
    var stops = p[CP_STOPS]
    var before = Scalar[W](0)
    for b in range(stops):  # admission: the stops
        var leaves = stops - 1 - b
        var time = s.c[s.p[CP_STOP_T] + leaves - 1] if leaves > 0 else Scalar[W](0)
        # The subtraction of the word W, rounded once: of two float64 it is that; of two float32 a >= b >= 0 it is the float32 a - b for every pair,
        # though it is rounded twice. Let u be b's spacing, so a and b are whole numbers of it and b < 2^24 u. Where a < 2^53 u the double holds
        # a - b exactly, and the one rounding is float32's. Else b < 2^-29 a, which is under a 16th of the spacing below a: the double's difference
        # and the exact one are both nearer to a than to any other float32, so both ways answer a.
        var since = oword[W](onumber(c[CC_SPAN]) - onumber(time))
        if not ugt(since, before):
            raise Error("ValueError: " + where + ": two of the times are nearer than " + word_text[W]() + " resolves from the last one, from "
                        + "which the continuous adjoint counts: adjoint='discrete'")
        before = since
        c[p[CP_STOP_T] + b] = since
        var at = CP_LEN + b * CS_LEN
        var own = CP_LEN + leaves * CS_LEN
        p[at + CS_ANSWER] = s.p[own - CS_LEN + CS_ANSWER] if leaves > 0 else 0
        p[at + CS_PIECE] = s.p[own + CS_PIECE]
        p[at + CS_STEPS] = s.p[own + CS_STEPS]
    if m > CD_MOST_WORDS // 32:
        raise Error("ValueError: " + where + ": the adjoint equations have more than 67108863 components")
    var asked = AskedSteps()
    swap(asked, s.asked)
    return CdeSolving[W](p^, c^, s.steps, 4 * s.work, 4 * s.each, asked^)


def _times[W: DType](a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[Float64]:
    if a[unsafe_offset=A_TIMES] == 0:
        raise Error("TypeError: " + where + ": t is required")
    var shape = opt_shape(q, A_TIMES)
    if len(shape) != 1 or shape[0] < 1:
        raise Error("ValueError: " + where + ": t must hold the times to answer at, the first that of z0, got shape " + f5_shape_text(shape))
    var src = f5_floats(a[unsafe_offset=A_TIMES])
    var times = List[Float64](capacity=shape[0])
    for k in range(shape[0]):  # admission: the times
        var t = src[unsafe_offset=k]
        if not ult(uabs(oword[W](t)), upos_inf[W]()):
            raise Error("ValueError: " + where + ": the times of t must be finite " + word_text[W]() + " numbers")
        if k > 0 and not (t > times[k - 1]):
            raise Error("ValueError: " + where + ": the times of t must increase strictly: the equation is followed toward later times")
        times.append(t)
    return times^


struct _Admitted[W: DType](Movable):
    """A call read and laid out."""

    var solver: CdeSolving[Self.W]
    var notices: List[String]
    var lead: List[Int]
    var total: Int
    var z_shape: List[Int]
    var x_shape: List[Int]
    var args_shape: List[Int]
    var there: Bool

    def __init__(out self, var solver: CdeSolving[Self.W], var notices: List[String], lead: List[Int], z_shape: List[Int], x_shape: List[Int],
                 args_shape: List[Int], there: Bool):
        self.solver = solver^
        self.notices = notices^
        self.lead = lead.copy()
        self.total = f5_count(lead)
        self.z_shape = z_shape.copy()
        self.x_shape = x_shape.copy()
        self.args_shape = args_shape.copy()
        self.there = there

    def answer_shape(self) -> List[Int]:
        return joined(self.lead, [self.solver.p[CP_NT], self.solver.p[CP_N]])


def _batched(own: List[Int], mut lead: List[Int], mut named: String, name: String, where: String) raises -> Bool:
    """One argument's axes of the batch beside those before it; whether it has any."""
    if len(own) == 0:
        return False
    if len(lead) > 0 and not same_shape(own, lead):
        raise Error("ValueError: " + where + ": " + name + " is a batch of shape " + f5_shape_text(own) + " and " + named + " one of " + f5_shape_text(lead))
    lead = own.copy()
    named = name.copy()
    return True


def _admit[W: DType](a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, pulls: Bool) raises -> _Admitted[W]:
    """cdeint's arguments, which cdeint_vjp shares."""
    if a[unsafe_offset=A_X] == 0 or a[unsafe_offset=A_Z0] == 0:
        raise Error("TypeError: " + where + ": X and z0 are required")
    var x_shape = opt_shape(q, A_X)
    var path = PathShape(x_shape, q[unsafe_offset=I_LINEAR] != 0, "X", where)
    var grid = KnotGrid[W](a, q, path.knots, where)
    var z_shape = opt_shape(q, A_Z0)
    if len(z_shape) < 1 or z_shape[len(z_shape) - 1] < 1:
        raise Error("ValueError: " + where + ": z0 must be the state at the first time, (..., hidden), got shape " + f5_shape_text(z_shape))
    var n = z_shape[len(z_shape) - 1]
    var lead = List[Int]()
    var named = String("")
    var x_each = _batched(path.lead, lead, named, "X", where)
    var z_each = _batched(lead_of(z_shape, 1), lead, named, "z0", where)
    var args_shape = List[Int]()
    var k = 0
    var k_each = False
    if a[unsafe_offset=A_ARGS] != 0:
        args_shape = opt_shape(q, A_ARGS)
        if len(args_shape) < 1:
            raise Error("ValueError: " + where + ": args must hold the numbers of func's inputs after t and z, (count,), or a row for each of the batch")
        k = args_shape[len(args_shape) - 1]
        k_each = _batched(lead_of(args_shape, 1), lead, named, "args", where)
    var total = f5_count(lead)
    if total < 1 or total > CD_MOST_WORDS:
        raise Error("ValueError: " + where + ": the batch is empty, or holds more than 2147483647 trajectories")
    # the program
    if q[unsafe_offset=I_FUNC] == 0:
        raise Error("TypeError: " + where + ": give func, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t and z that "
                    + "answers the matrix (hidden, channels)")
    var given = GivenProgram(q[unsafe_offset=I_FUNC])
    var asked = AskedSteps()
    var plan: List[Float32]
    if given.asks():
        if W != DType.float32:
            raise Error("ValueError: " + where + ": the program of func calls functions of the library, which is run in float32: leave dtype to "
                        + "its default")
        asked.on = True
        asked.where = where.copy()
        plan = asked.admit(STEP_ASK_FUN, given.handle, "func", n, k, "args")
        asked.points[STEP_ASK_FUN] = 1 + n + k  # (args are a trajectory's own: a point holds them all)
        if pulls:
            asked.whole_points(STEP_ASK_FUN, 0)
            asked.valued = True  # (cde/pull_body.mojo `cd_slope_back` reads F beside its pull)
    else:
        plan = stepper_checked(given.take(where, stepper_wrong("func")), "func", n, k, where, False)
    var answered = um_plan_header(plan, UH_OUTN)
    if answered != n * path.channels:
        raise Error("ValueError: " + where + ": the program of func answers " + String(answered) + " values; the vector field is a matrix of "
                    + String(n) + " rows, one a component of z, and " + String(path.channels) + " columns, one a channel of X: " + String(n * path.channels))
    var by = Stepping(q, f, where)
    var notices = List[String]()
    var solver = solver_of(n, k, path, grid, _times[W](a, q, where), by, plan, given.wide, asked^, notices, where)
    solver.p[CP_X_EACH] = 1 if x_each else 0
    solver.p[CP_Z_EACH] = 1 if z_each else 0
    solver.p[CP_K_EACH] = 1 if k_each else 0
    var arrays: List[Int] = [A_X, A_Z0, A_ARGS]
    var there = False
    for j in range(3):  # small-loop(the arrays)
        if a[unsafe_offset=arrays[j]] == 0:
            continue
        there = there or given_there(a, q, arrays[j])
    return _Admitted[W](solver^, notices^, lead, z_shape, x_shape, args_shape, there)


def _not_finite(where: String) -> Error:
    return Error("ValueError: " + where + ": X, z0 and args must be finite; a series' missing values are filled by the functions that make its "
                 + "coefficients")


def _lent[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, k: Int, shape: List[Int]) raises -> Words:
    if a[unsafe_offset=k] == 0:
        return Words()
    return col.lend(a[unsafe_offset=k], f5_count(shape), given_there(a, q, k))


def _tell(counts: CdeCounts, notices: List[String], mut answers: Answers, where: String, more: String, then: String) raises:
    """The call's warnings: `notices`, and that of the trajectories that failed, if any: `more` where else they may have stopped, `then` what
    their answers are."""
    var texts = notices.copy()
    var failed = 0
    for t in range(len(counts.state)):  # PACK: the trajectories' states
        if Int(counts.state[t]) != CD_DONE:
            failed += 1
    if failed > 0:
        texts.append(where + ": " + String(failed) + " of " + String(len(counts.state)) + " trajectories stopped before the last time"
                     + more + ": the state was no longer finite, or no step was short enough for the tolerances. " + then)
    if len(texts) > 0:
        result_notices_append(answers.fields, texts, List[Int](length=len(texts), fill=MEMBER_NOTICE_CATEGORY_USER))


def cde_integrate[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """cdeint."""
    if asks_wide(q):
        _integrate[E, DType.uint64](col, a, q, f, result)
    else:
        _integrate[E, DType.float32](col, a, q, f, result)


def _integrate[E: CdeColumn, W: DType](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String("mojolearn.cde.cdeint")
    var admitted = _admit[W](a, q, f, where, False)
    var in_x = Given[W](a, q, A_X)
    var in_z = Given[W](a, q, A_Z0)
    var in_args = Given[W](a, q, A_ARGS)
    if not in_x.finite() or not in_z.finite() or not in_args.finite():
        raise _not_finite(where)
    var shape = admitted.answer_shape()
    var answers = Answers(admitted.there)
    var at = answers.place[W]("z", shape)
    var w = CdeArrays()
    w.x = in_x.lent(col)
    w.z0 = in_z.lent(col)
    w.args = in_args.lent(col)
    w.zs = col.answer(at, f5_count(shape) * word_singles[W](), admitted.there)
    w.zs.wide = W == DType.uint64
    var counts = CdeCounts(admitted.total)
    try:
        admitted.solver.begin(col, admitted.total)
        cde_solve_all(col, admitted.solver, w, admitted.total, False, counts)
        admitted.solver.end()
    except problem:
        admitted.solver.close()
        col.finish()  # (a launch that is under way reads the converted arrays)
        _ = in_x^
        _ = in_z^
        _ = in_args^
        raise problem^
    col.land(w.zs, at, admitted.there)
    col.finish()
    _ = in_x^  # (what the launches read: a converted array is theirs to hold)
    _ = in_z^
    _ = in_args^
    answers.made.give_into(answers.fields)
    _tell(counts, admitted.notices, answers, where, "", "Their later states are NaN")
    answers.mint(result)


#: of a float32 call
comptime _Bar = _BarOf[DType.float32]


struct _BarOf[W: DType](Movable):
    """One argument's gradient, of words W: a row a trajectory where the argument has one, or the call has one trajectory; else the sum of the
    rows."""

    var place: Int
    var rows: Words    # a row a trajectory
    var answer: Words
    var sums: Bool
    var wide: Int

    def __init__(out self):
        self.place = 0
        self.rows = Words()
        self.answer = Words()
        self.sums = False
        self.wide = 0

    def lay[E: CdeColumn](mut self, mut col: E, mut answers: Answers, name: String, shape: List[Int], each: Bool, total: Int) raises:
        var count = f5_count(shape)
        self.place = answers.place[Self.W](name, shape)
        self.answer = col.answer(self.place, count * word_singles[Self.W](), answers.there)
        self.answer.wide = Self.W == DType.uint64
        self.rows = self.answer
        self.wide = count // total if each else count
        self.sums = total > 1 and not each
        if self.sums:
            self.rows = col.rent(total * self.wide * word_singles[Self.W]())

    def land[E: CdeColumn](mut self, mut col: E, total: Int, there: Bool) raises:
        if self.place == 0:
            return
        if self.sums:
            fold_rows[E, Self.W](col, self.rows, total, self.wide, self.answer, col.rent(fold_room(total, self.wide) * word_singles[Self.W]()))
        col.land(self.answer, self.place, there)


def _taken_back[W: DType, //, E: CdeColumn](mut col: E, mut solver: CdeSolving[W], w: CdeArrays, total: Int, continuous: Bool, with_x: Bool,
                                            mut counts: CdeCounts, where: String) raises:
    """The gradients of every trajectory into `w`'s. 'discrete': the solve again with every step kept, then backward; where the steps are chosen
    by the error they are counted first. `continuous`: the solve again, none kept, and the adjoint equations from its answered states."""
    if continuous:
        try:
            solver.begin(col, total)
            cde_solve_all(col, solver, w, total, False, counts)
            solver.end()
        except problem:
            solver.close()
            raise problem^
        var back = adjoint_of(solver, with_x, where)
        try:
            back.begin(col, total)
            cde_adjoint(col, back, w, total, counts)
            back.end()
        except problem:
            back.close()
            raise problem^
        return
    try:
        var most = solver.steps
        if most == 0 and solver.p[CP_STOPS] > 0:
            solver.begin(col, total)
            cde_solve_all(col, solver, w, total, False, counts)
            for t in range(total):  # PACK: the trajectories' counts
                most = max(most, Int(counts.taken[t]))
        solver.p[CP_KEEP] = max(most, 1)
        solver_pulls(solver, with_x, where)
        solver.begin(col, total)
        cde_solve_all(col, solver, w, total, True, counts)
        solver.end()
    except problem:
        solver.close()
        raise problem^


def cde_integrate_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """cdeint_vjp."""
    if asks_wide(q):
        _integrate_back[E, DType.uint64](col, a, q, f, result)
    else:
        _integrate_back[E, DType.float32](col, a, q, f, result)


def _integrate_back[E: CdeColumn, W: DType](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String("mojolearn.cde.cdeint_vjp")
    var admitted = _admit[W](a, q, f, where, True)
    var given_x = Given[W](a, q, A_X)
    var given_z = Given[W](a, q, A_Z0)
    var given_args = Given[W](a, q, A_ARGS)
    if not given_x.finite() or not given_z.finite() or not given_args.finite():
        raise _not_finite(where)
    var shape = admitted.answer_shape()
    var given = opt_shape(q, A_GIVEN)
    if a[unsafe_offset=A_GIVEN] == 0 or not same_shape(given, shape):
        raise Error("ValueError: " + where + ": grad_z has the shape of cdeint's answer, " + f5_shape_text(shape) + ", got " + f5_shape_text(given))
    var there = admitted.there or given_there(a, q, A_GIVEN)
    var total = admitted.total
    var answers = Answers(there)
    var w = CdeArrays()
    var given_bars = Given[W](a, q, A_GIVEN)
    w.x = given_x.lent(col)
    w.z0 = given_z.lent(col)
    w.args = given_args.lent(col)
    w.given = given_bars.lent(col)
    w.zs = col.rent(f5_count(shape) * word_singles[W]())
    var in_z = _BarOf[W]()
    var in_args = _BarOf[W]()
    var in_x = _BarOf[W]()
    in_z.lay(col, answers, "grad_z0", admitted.z_shape, admitted.solver.p[CP_Z_EACH] != 0, total)
    if admitted.solver.p[CP_K] > 0:
        in_args.lay(col, answers, "grad_args", admitted.args_shape, admitted.solver.p[CP_K_EACH] != 0, total)
    var with_x = q[unsafe_offset=I_WITH_X] != 0
    if with_x:
        in_x.lay(col, answers, "grad_X", admitted.x_shape, admitted.solver.p[CP_X_EACH] != 0, total)
    w.z0_bar = in_z.rows
    w.args_bar = in_args.rows
    w.x_bar = in_x.rows
    var counts = CdeCounts(total)
    var continuous = q[unsafe_offset=I_ADJOINT] != 0
    try:
        _taken_back(col, admitted.solver, w, total, continuous, with_x, counts, where)
        in_z.land(col, total, there)
        in_args.land(col, total, there)
        in_x.land(col, total, there)
    except problem:
        col.finish()  # (a launch that is under way reads the converted arrays)
        _ = given_x^
        _ = given_z^
        _ = given_args^
        _ = given_bars^
        raise problem^
    col.finish()
    _ = given_x^  # (what the launches read: a converted array is theirs to hold)
    _ = given_z^
    _ = given_args^
    _ = given_bars^
    answers.made.give_into(answers.fields)
    _tell(counts, admitted.notices, answers, where,
          " or the first one of the adjoint equations, which are followed back" if continuous else "", "Their gradients are NaN")
    answers.mint(result)
