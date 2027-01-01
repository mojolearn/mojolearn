# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""solve_hamiltonian, hamiltonian_nn_solve and their gradients behind the C interface: the energy admitted (a caller's saved program, or a network's
plan, mechanics/network.mojo), its two parts told apart (mechanics/split_plan.mojo), the method's table, the steps between the times, the answers.
No Python function is called.

THE COMPOSITION (Yoshida 1990; Suzuki 1990). From a symmetric method of the even order 2 k, three steps of z h, (1 - 2 z) h and z h with
z = 1 / (2 - 2^(1 / (2 k + 1))) are one of the order 2 k + 2. Of the leapfrog the kicks that meet are one kick.

Once a call each; no state."""
from std.math import ceil
from cde.column import CdeColumn
from cde.request import Answers, all_finite, given_there, joined, lead_of, same_shape
from cde.solve_entry import _Bar, _batched, _lent
from checks.numerics import _nd_inf
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_shape_text
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.result_array import result_notices_append
from mechanics.network import Network, network_plan
from mechanics.request import (
    MA_ARGS, MA_GIVEN, MA_T, MA_Y, MECH_EULER, MECH_MIDPOINT, MECH_RUTH3, MF_STEP, MF_TOL, MI_HAMILTONIAN, MI_METHOD,
    MI_ORDER, MI_ORDER_GIVEN, MI_REVERSIBLE, MI_STEP_GIVEN, MI_TOL_GIVEN, MI_TURNS, MI_TURNS_GIVEN, mech_there,
)
from mechanics.run import MechArrays, MechSolver, mech_solve_all
from mechanics.split_plan import OF_MIXED, OF_P, OF_Q, split_classes, split_without
from mechanics.words import (
    HC_HEAD, HC_TOL, HD_MOST_WORDS, HP_IMPLICIT, HP_INTERVALS, HP_K, HP_KEEP, HP_K_EACH, HP_LEN, HP_N, HP_PULL, HP_REVERSIBLE, HP_SINCE, HP_SLOTS, HP_STAGES,
    HP_STEP, HP_T, HP_TABLE, HP_TURNS, HP_V, HP_WORDS, HP_Y_EACH, hp_layout,
)
from optimize.asked_programs import GivenProgram
from optimize.fn_shared import opt_one_value, opt_shape
from optimize.program_work import program_work
from optimize.stepper_call import stepper_wrong
from usermodel.lower import um_plan_header
from usermodel.words import UH_D, UH_NIN, UH_SLOTS, uh_in_size

comptime _MOST_STEPS = 1 << 24


struct _Method(Movable):
    """A method's table (mechanics/words.mojo THE TABLE)."""

    var implicit: Bool
    var stages: Int
    var table: List[Float32]

    def __init__(out self, q: F5IntPtr, where: String) raises:
        var method = q[unsafe_offset=MI_METHOD]
        var own = 2
        if method == MECH_EULER:
            own = 1
        elif method == MECH_RUTH3:
            own = 3
        var order = own if q[unsafe_offset=MI_ORDER_GIVEN] == 0 else q[unsafe_offset=MI_ORDER]
        if own != 2 and order != own:
            raise Error("ValueError: " + where + ": order belongs to 'leapfrog' and 'implicit_midpoint', whose steps are composed; "
                        + "'symplectic_euler' has the order 1 and 'ruth3' the order 3, got " + String(order))
        if own == 2 and (order < 2 or order > 8 or order % 2 != 0):
            raise Error("ValueError: " + where + ": order must be 2, 4, 6 or 8, got " + String(order))
        self.implicit = method == MECH_MIDPOINT
        self.table = List[Float32]()
        var kicks: List[Float64]
        var drifts: List[Float64]
        if method == MECH_EULER:
            kicks = [1.0, 0.0]
            drifts = [1.0]
        elif method == MECH_RUTH3:
            kicks = [0.0, -1.0 / 24.0, 0.75, 7.0 / 24.0]
            drifts = [1.0, -2.0 / 3.0, 2.0 / 3.0]
        else:
            drifts = _composed(order)
            kicks = List[Float64](length=len(drifts) + 1, fill=0.0)
            for j in range(len(drifts)):  # small-loop(a method's substeps: 27 at most)
                kicks[j] += 0.5 * drifts[j]
                kicks[j + 1] += 0.5 * drifts[j]
        self.stages = len(drifts)
        if self.implicit:
            var begun = 0.0
            var middles = List[Float32]()
            for j in range(len(drifts)):  # small-loop(as above)
                self.table.append(Float32(drifts[j]))
                middles.append(Float32(begun + 0.5 * drifts[j]))
                begun += drifts[j]
            self.table.extend(middles^)
            return
        var kicked = 0.0
        var drifted = 0.0
        var kick_times = List[Float32]()
        var drift_times = List[Float32]()
        kick_times.append(Float32(0))
        for j in range(len(drifts)):  # small-loop(as above)
            kicked += kicks[j]
            drifted += drifts[j]
            drift_times.append(Float32(kicked))
            kick_times.append(Float32(drifted))
        for j in range(len(kicks)):  # small-loop(as above)
            self.table.append(Float32(kicks[j]))
        for j in range(len(drifts)):  # small-loop(as above)
            self.table.append(Float32(drifts[j]))
        self.table.extend(kick_times^)
        self.table.extend(drift_times^)


def _composed(order: Int) -> List[Float64]:
    """The substeps of a symmetric method of order 2 composed to `order` (module note THE COMPOSITION)."""
    var roots: List[Float64] = [1.2599210498948732, 1.148698354997035, 1.1040895136738123]  # 2^(1/3), 2^(1/5), 2^(1/7)
    var steps: List[Float64] = [1.0]
    for level in range((order - 2) // 2):  # small-loop(three levels at most)
        var outer = 1.0 / (2.0 - roots[level])
        var inner = 1.0 - 2.0 * outer
        var wider = List[Float64]()
        for part in range(3):  # small-loop(the three steps)
            for j in range(len(steps)):  # small-loop(a method's substeps)
                wider.append(steps[j] * (inner if part == 1 else outer))
        steps = wider^
    return steps^


struct _Iteration(ImplicitlyCopyable, Movable):
    """When the implicit midpoint's iteration ends (mechanics/step_body.mojo `midpoint_solved`)."""

    var tol: Float64
    var turns: Int

    def __init__(out self):
        self.tol = 2.384185791015625e-07  # two of float32's spacings
        self.turns = 30

    def __init__(out self, q: F5IntPtr, f: F5FloatPtr, implicit: Bool, where: String) raises:
        self = Self()
        var given = q[unsafe_offset=MI_TOL_GIVEN] != 0 or q[unsafe_offset=MI_TURNS_GIVEN] != 0
        if given and not implicit:
            raise Error("ValueError: " + where + ": tol and max_iter belong to 'implicit_midpoint', which solves an equation a step; the explicit methods "
                        + "have none")
        if q[unsafe_offset=MI_TOL_GIVEN] != 0:
            self.tol = f[unsafe_offset=MF_TOL]
            if not (self.tol > 0.0 and self.tol < 1.0):
                raise Error("ValueError: " + where + ": tol must be above 0 and below 1, got " + String(self.tol))
        if q[unsafe_offset=MI_TURNS_GIVEN] != 0:
            self.turns = q[unsafe_offset=MI_TURNS]
            if self.turns < 1 or self.turns > 1000000:
                raise Error("ValueError: " + where + ": max_iter must be in [1, 1000000], got " + String(self.turns))


def _times(a: F5IntPtr, q: F5IntPtr, where: String) raises -> List[Float64]:
    if a[unsafe_offset=MA_T] == 0:
        raise Error("TypeError: " + where + ": t is required")
    var shape = opt_shape(q, MA_T)
    if len(shape) != 1 or shape[0] < 1:
        raise Error("ValueError: " + where + ": t must hold the times to answer at, the first that of y0, got shape " + f5_shape_text(shape))
    var src = f5_floats(a[unsafe_offset=MA_T])
    var times = List[Float64](capacity=shape[0])
    for k in range(shape[0]):  # admission: the times
        var t = src[unsafe_offset=k]
        if not (abs(Float32(t)) < _nd_inf()):
            raise Error("ValueError: " + where + ": the times of t must be finite float32 numbers")
        if k > 0 and (Float32(t - times[0]) == Float32(times[k - 1] - times[0]) or (k > 1 and (t > times[k - 1]) != (times[1] > times[0]))):
            raise Error("ValueError: " + where + ": the times of t must increase strictly, or decrease strictly, by more than float32 resolves")
        times.append(t)
    return times^


def _solver(n: Int, k: Int, times: List[Float64], var plan: List[Float32], method: _Method, ends: _Iteration, step: Float64,
            where: String) raises -> MechSolver:
    """The words of a solve of n coordinates and as many momenta by `plan`, a program of (t, q, p, args)."""
    var p = List[Int](length=HP_LEN, fill=0)
    var c = List[Float32](length=HC_HEAD, fill=Float32(times[0]))
    c[HC_TOL] = Float32(ends.tol)
    p[HP_TURNS] = ends.turns
    p[HP_N] = n
    p[HP_K] = k
    p[HP_IMPLICIT] = 1 if method.implicit else 0
    p[HP_STAGES] = method.stages
    p[HP_SLOTS] = um_plan_header(plan, UH_SLOTS)
    p[HP_INTERVALS] = len(times) - 1
    p[HP_SINCE] = len(c)
    for j in range(len(times)):  # admission: the times
        c.append(Float32(times[j] - times[0]))
    p[HP_STEP] = len(c)
    var steps = 0
    for j in range(len(times) - 1):  # admission: the intervals
        var wide = times[j + 1] - times[j]
        var count = 1
        if step > 0.0:
            var fits = abs(wide) / step
            if not (fits <= Float64(_MOST_STEPS)):
                raise Error("ValueError: " + where + ": step_size makes more than 16777216 steps between two times")
            count = max(Int(ceil(fits * (1.0 - 1e-9))), 1)
        steps += count
        p.append(count)
        c.append(Float32(wide / Float64(count)))
    if steps > HD_MOST_WORDS:
        raise Error("ValueError: " + where + ": step_size makes more than 2147483647 steps")
    p[HP_TABLE] = len(c)
    c.extend(method.table.copy())
    var work = program_work(plan) + 8 * n
    p[HP_V] = len(c)
    if method.implicit:
        c.extend(plan^)
        p[HP_T] = p[HP_V]
        # (a turn is an evaluation, which is two sweeps; the first matrix 2 n products of four)
        return MechSolver(p^, c^, steps, max(steps, 1) * method.stages * (6 * work + 8 * n * work))
    var classes = List[Int]()
    if split_classes(plan, n, classes) == OF_MIXED:
        raise Error("ValueError: " + where + ": this method needs an energy that is a function of p and a function of q added, T(p) + V(q), and the "
                    + "program joins the two in another way: method='implicit_midpoint' takes any energy")
    c.extend(split_without(plan, classes, OF_P))
    p[HP_T] = len(c)
    c.extend(split_without(plan, classes, OF_Q))
    return MechSolver(p^, c^, steps, max(steps, 1) * method.stages * 3 * work)


struct _Asked(Movable):
    """A call read and laid out."""

    var solver: MechSolver
    var lead: List[Int]
    var total: Int
    var y_shape: List[Int]
    var args_shape: List[Int]

    def __init__(out self, var solver: MechSolver, lead: List[Int], y_shape: List[Int], args_shape: List[Int]):
        self.solver = solver^
        self.lead = lead.copy()
        self.total = f5_count(lead)
        self.y_shape = y_shape.copy()
        self.args_shape = args_shape.copy()

    def answer_shape(self) -> List[Int]:
        return joined(self.lead, [self.solver.p[HP_INTERVALS] + 1, 2 * self.solver.p[HP_N]])


def _program(q: F5IntPtr, n: Int, k: Int, where: String) raises -> List[Float32]:
    """The plan of the caller's energy, a program of (t, q, p, args)."""
    if q[unsafe_offset=MI_HAMILTONIAN] == 0:
        raise Error("TypeError: " + where + ": give hamiltonian, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program of t, q and p "
                    + "that answers the energy")
    var given = GivenProgram(q[unsafe_offset=MI_HAMILTONIAN])
    if given.asks():
        raise Error("ValueError: " + where + ": the program of hamiltonian calls functions of the library: its second derivatives are needed here, "
                    + "so it is written from the operations of a Session alone")
    var plan = given.take(where, stepper_wrong("hamiltonian"))
    if um_plan_header(plan, UH_NIN) < 3 or um_plan_header(plan, uh_in_size(0)) != 1 or um_plan_header(plan, uh_in_size(1)) != n or um_plan_header(plan, uh_in_size(2)) != n:
        raise Error("ValueError: " + where + ": y0 holds " + String(n) + " coordinates and as many momenta: the program of hamiltonian takes t (one value), "
                    + "q and p (" + String(n) + " values each) as its first three inputs, and args as the others")
    if um_plan_header(plan, UH_D) - 1 - 2 * n != k:
        raise Error("ValueError: " + where + ": args holds " + String(k) + " numbers; the program of hamiltonian takes "
                    + String(um_plan_header(plan, UH_D) - 1 - 2 * n) + " after t, q and p")
    opt_one_value(plan, where, "hamiltonian")
    return plan^


def _admit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, network: Bool, where: String) raises -> _Asked:
    if a[unsafe_offset=MA_Y] == 0:
        raise Error("TypeError: " + where + ": y0 is required")
    var y_shape = opt_shape(q, MA_Y)
    if len(y_shape) < 1 or y_shape[len(y_shape) - 1] < 2 or y_shape[len(y_shape) - 1] % 2 != 0:
        raise Error("ValueError: " + where + ": y0 must be the state at the first time, (..., 2 n), the coordinates and then as many momenta, got shape "
                    + f5_shape_text(y_shape))
    var n = y_shape[len(y_shape) - 1] // 2
    var lead = List[Int]()
    var named = String("")
    var y_each = _batched(lead_of(y_shape, 1), lead, named, "y0", where)
    var args_shape = List[Int]()
    var k = 0
    var k_each = False
    var plan: List[Float32]
    if a[unsafe_offset=MA_ARGS] != 0:
        args_shape = opt_shape(q, MA_ARGS)
    if network:
        var net = Network(q, Float32(0), where)
        if net.n != n:
            raise Error("ValueError: " + where + ": y0 holds " + String(n) + " coordinates and as many momenta; the network's dimension is "
                        + String(net.n))
        k = net.weights()
        if len(args_shape) != 1 or args_shape[0] != k:
            raise Error("ValueError: " + where + ": weights must hold the network's " + String(k) + " numbers, as hamiltonian_nn_init answers them, got shape "
                        + f5_shape_text(args_shape))
        plan = network_plan(net, 0)
    else:
        if a[unsafe_offset=MA_ARGS] != 0:
            if len(args_shape) < 1:
                raise Error("ValueError: " + where + ": args must hold the numbers of the program's inputs after t, q and p, (count,), or a row for each "
                            + "state of the batch")
            k = args_shape[len(args_shape) - 1]
            k_each = _batched(lead_of(args_shape, 1), lead, named, "args", where)
        plan = _program(q, n, k, where)
    var total = f5_count(lead)
    if total < 1 or total > HD_MOST_WORDS:
        raise Error("ValueError: " + where + ": the batch is empty, or holds more than 2147483647 states")
    var step = 0.0
    if q[unsafe_offset=MI_STEP_GIVEN] != 0:
        step = f[unsafe_offset=MF_STEP]
        if not (step > 0.0) or not (step < Float64(_nd_inf())):
            raise Error("ValueError: " + where + ": step_size must be a positive finite number, got " + String(step))
    var method = _Method(q, where)
    var solver = _solver(n, k, _times(a, q, where), plan^, method, _Iteration(q, f, method.implicit, where), step, where)
    solver.p[HP_Y_EACH] = 1 if y_each else 0
    solver.p[HP_K_EACH] = 1 if k_each else 0
    for j in range(2):  # small-loop(y0, args)
        if a[unsafe_offset=j] != 0 and not all_finite(a[unsafe_offset=j], f5_count(opt_shape(q, j)), given_there(a, q, j)):
            raise Error("ValueError: " + where + ": y0 and " + String("weights" if network else "args") + " must be finite")
    return _Asked(solver^, lead, y_shape, args_shape)


def _tell(failed: Int, total: Int, mut answers: Answers, where: String, then: String) raises:
    if failed > 0:
        var texts: List[String] = [where + ": " + String(failed) + " of " + String(total) + " trajectories stopped before the last time: the state was "
                                   + "no longer finite, or a substep's equation had no solution near it. " + then]
        result_notices_append(answers.fields, texts, List[Int](length=1, fill=MEMBER_NOTICE_CATEGORY_USER))


def mech_integrate[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, network: Bool, result: Int) raises:
    """solve_hamiltonian; `network`: hamiltonian_nn_solve."""
    var where = String("mojolearn.mechanics.hamiltonian_nn_solve") if network else String("mojolearn.mechanics.solve_hamiltonian")
    var asked = _admit(a, q, f, network, where)
    var there = mech_there(a, q)
    var shape = asked.answer_shape()
    var answers = Answers(there)
    var at = answers.place("y", shape)
    var w = MechArrays()
    w.y0 = _lent(col, a, q, MA_Y, asked.y_shape)
    w.args = _lent(col, a, q, MA_ARGS, asked.args_shape)
    w.ys = col.answer(at, f5_count(shape), there)
    var failed = mech_solve_all(col, asked.solver, w, asked.total, False)
    col.land(w.ys, at, there)
    col.finish()
    answers.made.give_into(answers.fields)
    _tell(failed, asked.total, answers, where, "Their later states are NaN")
    answers.mint(result)


def mech_integrate_back[E: CdeColumn](mut col: E, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, network: Bool, result: Int) raises:
    """solve_hamiltonian_vjp; `network`: hamiltonian_nn_solve_vjp. The solve again, then its steps backward (mechanics/pull_body.mojo)."""
    var where = String("mojolearn.mechanics.hamiltonian_nn_solve_vjp") if network else String("mojolearn.mechanics.solve_hamiltonian_vjp")
    var asked = _admit(a, q, f, network, where)
    var there = mech_there(a, q)
    var shape = asked.answer_shape()
    var given = opt_shape(q, MA_GIVEN)
    if a[unsafe_offset=MA_GIVEN] == 0 or not same_shape(given, shape):
        raise Error("ValueError: " + where + ": grad_y has the shape of the solve's answer, " + f5_shape_text(shape) + ", got " + f5_shape_text(given))
    asked.solver.p[HP_PULL] = 1
    if q[unsafe_offset=MI_REVERSIBLE] != 0:
        asked.solver.p[HP_REVERSIBLE] = 1
    else:
        var rows = asked.solver.p[HP_STAGES] if asked.solver.p[HP_IMPLICIT] != 0 else 1
        asked.solver.p[HP_KEEP] = max(asked.solver.steps, 1) * rows
        hp_layout(asked.solver.p)
        if asked.solver.p[HP_WORDS] + asked.solver.p[HP_KEEP] * 2 * asked.solver.p[HP_N] > HD_MOST_WORDS:
            raise Error("MemoryError: " + where + ": the steps one trajectory has to keep for the gradient need more than 2147483647 float32 words: a "
                        + "longer step, or adjoint='reversible'")
    var total = asked.total
    var answers = Answers(there)
    var w = MechArrays()
    w.y0 = _lent(col, a, q, MA_Y, asked.y_shape)
    w.args = _lent(col, a, q, MA_ARGS, asked.args_shape)
    w.given = _lent(col, a, q, MA_GIVEN, shape)
    w.ys = col.rent(f5_count(shape))
    var in_y = _Bar()
    var in_args = _Bar()
    in_y.lay(col, answers, "grad_y0", asked.y_shape, asked.solver.p[HP_Y_EACH] != 0, total)
    if asked.solver.p[HP_K] > 0:
        var name = String("grad_weights") if network else String("grad_args")
        in_args.lay(col, answers, name, asked.args_shape, asked.solver.p[HP_K_EACH] != 0, total)
    w.y_bar = in_y.rows
    w.args_bar = in_args.rows
    var failed = mech_solve_all(col, asked.solver, w, total, True)
    in_y.land(col, total, there)
    in_args.land(col, total, there)
    col.finish()
    answers.made.give_into(answers.fields)
    _tell(failed, total, answers, where, "Their gradients are NaN")
    answers.mint(result)
