# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""TRAJECTORY OPTIMIZATION AND NONLINEAR MODEL PREDICTIVE CONTROL behind the C interface (lane w1296): the table
"mojolearn.control.trajectory.v1" (core/schema/functions/control_trajectory.json).

  1 ilqr                the plan of least cost over a horizon, by iLQR or DDP
  2 ilqr_vjp            the gradient, in x0, args and the bounds, of a number whose gradient in the plan and in its cost is given
  3 mpc_step            a plan's first control, and the plan one stage on for the next step
  4 mpc_simulate        the closed loop: a plan a step, its first control applied
  5 mpc_simulate_vjp    the gradient, in x0, args and the bounds, of a number whose gradient in the closed loop is given

SERIAL BY NATURE: the stages of a plan, each state from the one before it and each value from the one after, and the steps of a closed loop. A
batch of problems, the step lengths tried and the stages' derivatives are one launch each.

The dynamics and the costs are UserObjectives over saved mojolearn.ops programs of (x, u, args) and of (x, args); no function of the caller's
language is called. A program that calls functions of the library is replayed (control/asked_cells.mojo).

THE REQUEST (TRAJ_FN_ADDRESSES, _INTS, _FLOATS):
  addresses 0 x0, 1 u_init, 2 args, 3 u_lower, 4 u_upper, 5 and 6 the gradients given in the states and in the controls, 7 mpc_step's last_plan,
            the controls it starts from in u_init's place, 8 the gradient given in the cost (float32)
            x_init, the states multiple shooting starts from: array 7 of ilqr and ilqr_vjp, array 5 of mpc_step
  ints      k array k's rank, 8 + 8 k .. its extents, 72 + k its dtype word, for k below 8; 80 the dynamics' handle, 81 the cost's, 82 the
            terminal cost's; 83 the method (0 iLQR, 1 DDP, 2 multiple shooting), 84 lqr_iter, 85 max_linesearch_iter, 86 full_output, 87 n_steps; 88 array 8's rank,
            89 .. its extents, 97 its dtype word
  floats    0 eps, 1 linesearch_decay

Python-free; no state; each function of this file once per call."""
from autograd.program_literals import ProgramLiterals
from checks.numerics import _nd_inf
from control.answers import ControlAnswers
from control.traj_run import CONTROL_MOST_SIZE, TrajectoryAsk, TrajectoryRun
from control.words import (
    CI_TURNS, CK_COST, CK_DYNAMICS, CK_END, CS_CROSSED, CS_DONE, CS_LIMIT, CS_STUCK, CS_WILD, CT_KEEP, CW_ARGS, CW_BAR, CW_CARRY, CW_CU,
    CW_CUBAR, CW_CX, CW_CXBAR, CW_HI, CW_HIBAR, CW_J, CW_LO, CW_LOBAR, CW_PRICE, CW_U, CW_X, CW_X0,
)
from core.device_write import on_device
from core.fn_f5_shared import F5FloatPtr, F5IntPtr, f5_count, f5_floats, f5_ints, f5_rank_shape, f5_shape_text
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from optimize.asked_programs import AskedProgram
from optimize.fn_shared import opt_objective_plan_wide, opt_shape
from optimize.points_asked_plan import points_asks, points_plan_of, points_weighed
from optimize.program_work import program_work
from optimize.stepper_call import stepper_wrong
from usermodel.lower import um_plan_header, um_widen_plan
from usermodel.words import UH_D, UH_NIN, UH_OUTN, UH_SLOTS, uh_in_size

comptime TRAJ_FN_ABI = "mojolearn.control.trajectory.v1"
comptime TRAJ_FN_ILQR = 1
comptime TRAJ_FN_ILQR_VJP = 2
comptime TRAJ_FN_STEP = 3
comptime TRAJ_FN_SIMULATE = 4
comptime TRAJ_FN_SIMULATE_VJP = 5
comptime TRAJ_FN_OPERATION_COUNT = 6  # one past the highest code
comptime TRAJ_FN_OPERATIONS = "1 ilqr -;2 ilqr_vjp -;3 mpc_step -;4 mpc_simulate -;5 mpc_simulate_vjp -"
comptime TRAJ_FN_ADDRESSES = 9
comptime TRAJ_FN_INTS = 98
comptime TRAJ_FN_FLOATS = 2

comptime _A_X0 = 0
comptime _A_U = 1
comptime _A_ARGS = 2
comptime _A_LOW = 3
comptime _A_HIGH = 4
comptime _A_GRAD_X = 5
comptime _A_GRAD_U = 6
comptime _A_LAST = 7
comptime _A_PRICE = 8
comptime _I_DTYPE = 72
comptime _I_HANDLES = 80     # the programs': the dynamics, the cost, the terminal cost
comptime _I_METHOD = 83
comptime _I_TURNS = 84
comptime _I_TRIES = 85
comptime _I_FULL = 86
comptime _I_STEPS = 87
comptime _I_PRICE = 88       # the cost's gradient: its rank, its eight extents, its dtype word
comptime _I_PRICE_DTYPE = 97

#: the least step tolerance over programs of float32 values, 2^-15: a second derivative by differences and a rounded slope leave steps of that size
comptime _ASKED_EPS = 3.0517578125e-05
comptime _MOST_TURNS = 1000000


@always_inline
def _there(q: F5IntPtr, which: Int) -> Bool:
    return on_device(q[unsafe_offset=_I_PRICE_DTYPE if which == _A_PRICE else _I_DTYPE + which])


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


def _positive(value: Float64, name: String, where: String) raises:
    if not (value > 0.0) or not (value < Float64(_nd_inf())):
        raise Error("ValueError: " + where + ": " + name + " must be a positive finite number, got " + String(value))


def _checked(plan: List[Float32], name: String, n: Int, m: Int, k: Int, where: String) raises:
    """A program's inputs: the state, the control (m 0: a terminal cost has none), then args' numbers."""
    var least = 2 if m > 0 else 1
    var takes = "x and u as its first two inputs" if m > 0 else "x as its first input"
    if um_plan_header(plan, UH_NIN) < least:
        raise Error("ValueError: " + where + ": the program of " + name + " takes " + takes + " and args as the others")
    if um_plan_header(plan, uh_in_size(0)) != n:
        raise Error("ValueError: " + where + ": x0 holds " + String(n) + " numbers a state; the first input of the program of " + name + ", x, holds "
                    + String(um_plan_header(plan, uh_in_size(0))))
    if m > 0 and um_plan_header(plan, uh_in_size(1)) != m:
        raise Error("ValueError: " + where + ": u_init holds " + String(m) + " numbers a control; the second input of the program of " + name
                    + ", u, holds " + String(um_plan_header(plan, uh_in_size(1))))
    var rest = um_plan_header(plan, UH_D) - n - m
    if rest != k:
        raise Error("ValueError: " + where + ": args holds " + String(k) + " numbers a stage; the program of " + name + " takes " + String(rest)
                    + " after " + ("x and u" if m > 0 else "x"))


def _programs(q: F5IntPtr, mut ask: TrajectoryAsk, where: String) raises:
    """The three programs as the steps run them. Where one calls functions of the library every one is replayed."""
    var names: List[String] = ["cost", "final_cost", "dynamics"]  # by CK_*
    var handles: List[Int] = [q[unsafe_offset=_I_HANDLES + 1], q[unsafe_offset=_I_HANDLES + 2], q[unsafe_offset=_I_HANDLES]]
    if handles[CK_COST] == 0 or handles[CK_DYNAMICS] == 0:
        raise Error("TypeError: " + where + ": give dynamics and cost, each a mojolearn.optimize.UserObjective over a saved mojolearn.ops program "
                    + "of x and u")
    for p in range(3):  # small-loop(the call's programs)
        ask.asked = ask.asked or points_asks(handles[p])
    for p in range(3):  # small-loop(the call's programs)
        if handles[p] == 0:  # (no terminal cost)
            ask.plans.append(List[UInt64]())
            ask.slots.append(0)
            ask.work.append(0)
            continue
        var wide = ProgramLiterals()
        var plan: List[Float32]
        if ask.asked:
            var own = AskedProgram(handles[p], names[p], where)
            # (a cost makes two evaluations a unit, each with its gradient; the dynamics one, with its matrix)
            plan = points_plan_of(own.path, own.inputs, own.outputs, 1, own.outputs, 2, True)
        else:
            plan = opt_objective_plan_wide(handles[p], where, stepper_wrong(names[p]), wide)
        _checked(plan, names[p], ask.n, 0 if p == CK_END else ask.m, ask.count, where)
        var answers = ask.n if p == CK_DYNAMICS else 1
        if um_plan_header(plan, UH_OUTN) != answers:
            raise Error("ValueError: " + where + ": the program of " + names[p] + " answers " + String(um_plan_header(plan, UH_OUTN)) + " values; "
                        + ("the next state has " + String(answers) if p == CK_DYNAMICS else String("a cost is one number")))
        ask.slots.append(um_plan_header(plan, UH_SLOTS))
        ask.work.append(max(program_work(plan), 8))
        ask.plans.append(um_widen_plan(plan, wide))
        if ask.asked and p == CK_DYNAMICS:
            var weighed = points_weighed(plan, 2)
            ask.slots.append(um_plan_header(weighed, UH_SLOTS))
            ask.work.append(8)
            ask.plans.append(um_widen_plan(weighed, wide))


struct _Call(Movable):
    """A call read: what its run is made from, and what its answers need of it."""

    var ask: TrajectoryAsk
    var batch: Bool
    var lent: Bool
    var states: Int  # which array x_init is (-1: the function has none)

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, steps: Int, gradient: Bool, where: String, states: Int = -1) raises:
        self.ask = TrajectoryAsk()
        self.states = states
        if a[unsafe_offset=_A_X0] == 0 or a[unsafe_offset=_A_U] == 0:
            raise Error("TypeError: " + where + ": x0 and u_init are required")
        var state = opt_shape(q, _A_X0)
        if len(state) != 1 and len(state) != 2:
            raise Error("ValueError: " + where + ": x0 must be one state, (n,), or a batch of them, (batch, n), got shape " + f5_shape_text(state))
        self.batch = len(state) == 2
        self.ask.problems = state[0] if self.batch else 1
        self.ask.n = state[len(state) - 1]
        var controls = opt_shape(q, _A_U)
        if len(controls) != 2 and not (len(controls) == 3 and self.batch):
            raise Error("ValueError: " + where + ": u_init must be the controls to start from, (horizon, m)" + (", or (batch, horizon, m)"
                        if self.batch else "") + ", got shape " + f5_shape_text(controls))
        if len(controls) == 3 and controls[0] != self.ask.problems:
            raise Error("ValueError: " + where + ": x0 holds " + String(self.ask.problems) + " problems and u_init " + String(controls[0]))
        self.ask.horizon = controls[len(controls) - 2]
        self.ask.m = controls[len(controls) - 1]
        if self.ask.problems < 1 or self.ask.n < 1 or self.ask.m < 1 or self.ask.horizon < 1:
            raise Error("ValueError: " + where + ": x0 and u_init must hold one problem, state, stage and control at least")
        if self.ask.n + self.ask.m > CONTROL_MOST_SIZE:
            raise Error("ValueError: " + where + ": a state and a control of " + String(self.ask.n + self.ask.m) + " numbers together are more than "
                        + String(CONTROL_MOST_SIZE))
        if a[unsafe_offset=_A_ARGS] != 0:
            var numbers = opt_shape(q, _A_ARGS)
            if len(numbers) > 2:
                raise Error("ValueError: " + where + ": args must be numbers every stage takes, (k,), or a row a stage, (stages, k), got shape "
                            + f5_shape_text(numbers))
            if len(numbers) == 2:
                self.ask.rows = numbers[0]
                if numbers[0] < 1:
                    raise Error("ValueError: " + where + ": args has no row")
            self.ask.count = numbers[len(numbers) - 1] if len(numbers) > 0 else 1
        self.ask.steps = steps
        self.ask.gradient = gradient
        self.ask.bounded = a[unsafe_offset=_A_LOW] != 0 or a[unsafe_offset=_A_HIGH] != 0
        self.ask.priced = gradient and a[unsafe_offset=_A_PRICE] != 0
        if gradient and a[unsafe_offset=_A_LOW] != 0:
            self.ask.lows = f5_count(opt_shape(q, _A_LOW))
        if gradient and a[unsafe_offset=_A_HIGH] != 0:
            self.ask.highs = f5_count(opt_shape(q, _A_HIGH))
        self.ask.second = q[unsafe_offset=_I_METHOD] == 1
        self.ask.gaps = q[unsafe_offset=_I_METHOD] == 2
        self.ask.given = states >= 0 and a[unsafe_offset=states] != 0
        if self.ask.given and not self.ask.gaps:
            raise Error("ValueError: " + where + ": x_init is where method 'multiple_shooting' starts; the other methods roll their states out from x0")
        self.ask.turns = q[unsafe_offset=_I_TURNS]
        self.ask.tries = q[unsafe_offset=_I_TRIES]
        self.ask.eps = f[unsafe_offset=0]
        self.ask.decay = f[unsafe_offset=1]
        if self.ask.turns < 1 or self.ask.turns > _MOST_TURNS:
            raise Error("ValueError: " + where + ": lqr_iter must be in [1, 1000000], got " + String(self.ask.turns))
        if self.ask.tries < 1 or self.ask.tries > 64:
            raise Error("ValueError: " + where + ": max_linesearch_iter must be in [1, 64], got " + String(self.ask.tries))
        _positive(self.ask.eps, "eps", where)
        if not (self.ask.decay > 0.0 and self.ask.decay < 1.0):
            raise Error("ValueError: " + where + ": linesearch_decay must be in (0, 1), got " + String(self.ask.decay))
        self.lent = False
        for k in range(TRAJ_FN_ADDRESSES):  # small-loop(the call's arrays)
            self.lent = self.lent or (a[unsafe_offset=k] != 0 and _there(q, k))
        _programs(q, self.ask, where)
        if self.ask.asked:
            self.ask.eps = max(self.ask.eps, _ASKED_EPS)

    def made(mut self, a: F5IntPtr, q: F5IntPtr, where: String) raises -> TrajectoryRun:
        """The run over the call's arrays."""
        var ask = TrajectoryAsk()
        swap(ask, self.ask)
        # (what the answers' shapes read stays)
        self.ask.problems = ask.problems
        self.ask.horizon = ask.horizon
        self.ask.n = ask.n
        self.ask.m = ask.m
        self.ask.rows = ask.rows
        self.ask.count = ask.count
        self.ask.steps = ask.steps
        self.ask.lows = ask.lows
        self.ask.highs = ask.highs
        var bounded = ask.bounded
        var run = TrajectoryRun(ask^, where)
        var stage = self.ask.horizon * self.ask.m
        run.load(a[unsafe_offset=_A_X0], self.ask.problems * self.ask.n, _there(q, _A_X0), CW_X0)
        if self.states >= 0 and a[unsafe_offset=self.states] != 0:
            var given = opt_shape(q, self.states)
            var one: List[Int] = [self.ask.horizon + 1, self.ask.n]
            var each: List[Int] = [self.ask.problems, self.ask.horizon + 1, self.ask.n]
            if not _same(given, one) and not (self.batch and _same(given, each)):
                raise Error("ValueError: " + where + ": x_init holds the states to start from, (horizon + 1, n)" + (", or (batch, horizon + 1, n)"
                            if self.batch else "") + ", got shape " + f5_shape_text(given))
            run.spread(a[unsafe_offset=self.states], f5_count(given), _there(q, self.states), CW_X, f5_count(each))
        var start = _A_U
        if a[unsafe_offset=_A_LAST] != 0 and self.states != _A_LAST:
            var last = opt_shape(q, _A_LAST)
            if not _same(last, [self.ask.horizon, self.ask.m]) and not _same(last, [self.ask.problems, self.ask.horizon, self.ask.m]):
                raise Error("ValueError: " + where + ": last_plan holds the u_next of the step before, for x0's " + String(self.ask.problems)
                            + " problems and u_init's stages and controls, got shape " + f5_shape_text(last))
            start = _A_LAST
        run.spread(a[unsafe_offset=start], f5_count(opt_shape(q, start)), _there(q, start), CW_U, self.ask.problems * stage)
        if self.ask.count > 0 and a[unsafe_offset=_A_ARGS] != 0:
            run.load(a[unsafe_offset=_A_ARGS], self.ask.rows * self.ask.count, _there(q, _A_ARGS), CW_ARGS)
        if bounded:
            self._bound(run, a, q, _A_LOW, CW_LO, String("u_lower"), where)
            self._bound(run, a, q, _A_HIGH, CW_HI, String("u_upper"), where)
        return run^

    def _bound(self, mut run: TrajectoryRun, a: F5IntPtr, q: F5IntPtr, which: Int, place: Int, name: String, where: String) raises:
        """A bound of every control of every stage; one that was not given is infinite."""
        var stage = self.ask.horizon * self.ask.m
        if a[unsafe_offset=which] == 0:
            var none: List[Float32] = [-_nd_inf() if which == _A_LOW else _nd_inf()]
            run.spread(Int(none.unsafe_ptr()), 1, False, place, stage)
            _ = len(none)  # read through its address above
            return
        var shape = opt_shape(q, which)
        var count = f5_count(shape)
        if not (len(shape) == 0 or (len(shape) == 1 and (count == self.ask.m or count == 1))
                or (len(shape) == 2 and shape[0] == self.ask.horizon and shape[1] == self.ask.m)):
            raise Error("ValueError: " + where + ": " + name + " must be one number, one a control, (" + String(self.ask.m) + ",), or one a stage and "
                        + "control, (" + String(self.ask.horizon) + ", " + String(self.ask.m) + "), got shape " + f5_shape_text(shape))
        run.spread(a[unsafe_offset=which], count, _there(q, which), place, stage)

    def shape(self, stages: Int, each: Int) -> List[Int]:
        """(batch, stages, each), without the batch of one problem and without `stages` where it is 0."""
        var made = List[Int]()
        if self.batch:
            made.append(self.ask.problems)
        if stages > 0:
            made.append(stages)
        made.append(each)
        return made^

    def one(self) -> List[Int]:
        var made = List[Int]()
        if self.batch:
            made.append(self.ask.problems)
        return made^


def _told(states: List[Int32], where: String, strict: Bool) raises -> List[String]:
    """What the caller is told of problems that did not end at a minimum; `strict`: refused, because a gradient is asked there."""
    var texts = List[String]()
    var limit = 0
    var stuck = 0
    for b in range(len(states)):  # PACK: the problems
        var state = Int(states[b])
        if state == CS_WILD:
            raise Error("ValueError: " + where + ": the cost of the trajectory of u_init (by 'multiple_shooting' that of a stage, or the state it leads to) is "
                        + "not a finite number for problem " + String(b))
        if state == CS_CROSSED:
            raise Error("ValueError: " + where + ": a number of u_lower is above that of u_upper, or is not a number")
        limit += 1 if state == CS_LIMIT else 0
        stuck += 1 if state == CS_STUCK else 0
    if limit > 0:
        texts.append(where + ": " + String(limit) + " of " + String(len(states)) + " problems met the limit of lqr_iter before a step was below eps")
    if stuck > 0:
        texts.append(where + ": of " + String(stuck) + " of " + String(len(states)) + " problems no step lowers the cost: a cost that is not "
                     + "convex in the controls near the plan, or a tolerance below what the programs' numbers can show")
    if strict and len(texts) > 0:
        raise Error("ValueError: " + texts[0] + "; the gradient is that of the solution, which was not reached: raise lqr_iter or start nearer")
    return texts^


def _ilqr(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, step: Bool, result: Int) raises:
    """ilqr, and mpc_step (`step`), whose first control and next start are read off the same plan."""
    var where = String("mojolearn.control.mpc_step" if step else "mojolearn.control.ilqr")
    var call = _Call(a, q, f, 1 if step else 0, False, where, _A_GRAD_X if step else _A_LAST)
    var run = call.made(a, q, where)
    run.solve(0)
    var states = run.ended()
    var told = _told(states, where, False)
    var turns = run.ints(CI_TURNS)
    var made = ControlAnswers(call.lent)
    var problems = call.ask.problems
    var T = call.ask.horizon
    var n = call.ask.n
    var m = call.ask.m
    var there = call.lent
    if step:
        var first = made.add("u0", call.shape(0, m))
        var after = made.add("u_next", call.shape(T, m))
        run.give(CW_X, problems * (T + 1) * n, made.add("x", call.shape(T + 1, n)), there)
        run.give(CW_U, problems * T * m, made.add("u", call.shape(T, m)), there)
        run.give(CW_J, problems, made.add("cost", call.one()), there)
        run._problems[CT_KEEP]((T + 1) * (n + m), 0, 0)
        run.give(CW_CU, problems * m, first, there)
        run.give(CW_U, problems * T * m, after, there)
    else:
        run.give(CW_X, problems * (T + 1) * n, made.add("x", call.shape(T + 1, n)), there)
        run.give(CW_U, problems * T * m, made.add("u", call.shape(T, m)), there)
        run.give(CW_J, problems, made.add("cost", call.one()), there)
    if step or q[unsafe_offset=_I_FULL] != 0:
        made.counts("iterations", turns, call.one())
        made.counts("status", states, call.one())
    made.mint(told, result)


def _given(a: F5IntPtr, q: F5IntPtr, which: Int, name: String, shape: List[Int], where: String) raises:
    """A gradient given has the shape of the answer it is taken in."""
    if a[unsafe_offset=which] == 0:
        raise Error("TypeError: " + where + ": " + name + " is required")
    var own = opt_shape(q, which)
    if not _same(own, shape):
        raise Error("ValueError: " + where + ": " + name + " has the shape of the answer, " + f5_shape_text(shape) + ", got " + f5_shape_text(own))


def _back_answers(mut run: TrajectoryRun, call: _Call, a: F5IntPtr, q: F5IntPtr, result: Int) raises:
    """grad_x0, and of args and of each bound given its own, of their shapes."""
    var made = ControlAnswers(call.lent)
    run.give(CW_CARRY, call.ask.problems * call.ask.n, made.add("grad_x0", opt_shape(q, _A_X0)), call.lent)
    if a[unsafe_offset=_A_ARGS] != 0:
        run.give(CW_BAR, call.ask.rows * call.ask.count, made.add("grad_args", opt_shape(q, _A_ARGS)), call.lent)
    if call.ask.lows > 0:
        run.give(CW_LOBAR, call.ask.lows, made.add("grad_u_lower", opt_shape(q, _A_LOW)), call.lent)
    if call.ask.highs > 0:
        run.give(CW_HIBAR, call.ask.highs, made.add("grad_u_upper", opt_shape(q, _A_HIGH)), call.lent)
    made.mint(List[String](), result)


def _ilqr_vjp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String("mojolearn.control.ilqr_vjp")
    var call = _Call(a, q, f, 0, True, where, _A_LAST)
    var T = call.ask.horizon
    var n = call.ask.n
    var m = call.ask.m
    _given(a, q, _A_GRAD_X, "grad_x", call.shape(T + 1, n), where)
    _given(a, q, _A_GRAD_U, "grad_u", call.shape(T, m), where)
    var priced = a[unsafe_offset=_A_PRICE] != 0
    if priced:
        var own = f5_rank_shape(q, _I_PRICE, _I_PRICE + 1)
        if not _same(own, call.one()):
            raise Error("ValueError: " + where + ": grad_cost has the shape of the answer, " + f5_shape_text(call.one()) + ", got "
                        + f5_shape_text(own))
    var problems = call.ask.problems
    var run = call.made(a, q, where)
    run.solve(0)
    _ = _told(run.ended(), where, True)
    if priced:
        run.load(a[unsafe_offset=_A_PRICE], problems, _there(q, _A_PRICE), CW_PRICE)
    run.asked_of_plan(a[unsafe_offset=_A_GRAD_X], _there(q, _A_GRAD_X), a[unsafe_offset=_A_GRAD_U], _there(q, _A_GRAD_U))
    run.pull(where)
    _back_answers(run, call, a, q, result)


def _steps(q: F5IntPtr, where: String) raises -> Int:
    var steps = q[unsafe_offset=_I_STEPS]
    if steps < 1 or steps > 16777216:
        raise Error("ValueError: " + where + ": n_steps must be at least 1, got " + String(steps))
    return steps


def _simulate(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, pulls: Bool, result: Int) raises:
    """mpc_simulate, and its gradient (`pulls`)."""
    var where = String("mojolearn.control.mpc_simulate_vjp" if pulls else "mojolearn.control.mpc_simulate")
    var steps = _steps(q, where)
    var call = _Call(a, q, f, steps, pulls, where)
    var problems = call.ask.problems
    var n = call.ask.n
    var m = call.ask.m
    if pulls:
        _given(a, q, _A_GRAD_X, "grad_x", call.shape(steps + 1, n), where)
        _given(a, q, _A_GRAD_U, "grad_u", call.shape(steps, m), where)
    var run = call.made(a, q, where)
    var ran = run.loop()
    var told = _told(ran[0], where, pulls)
    if pulls:
        run.load(a[unsafe_offset=_A_GRAD_X], problems * (steps + 1) * n, _there(q, _A_GRAD_X), CW_CXBAR)
        run.load(a[unsafe_offset=_A_GRAD_U], problems * steps * m, _there(q, _A_GRAD_U), CW_CUBAR)
        run.pull_loop(where)
        _back_answers(run, call, a, q, result)
        return
    var made = ControlAnswers(call.lent)
    run.give(CW_CX, problems * (steps + 1) * n, made.add("x", call.shape(steps + 1, n)), call.lent)
    run.give(CW_CU, problems * steps * m, made.add("u", call.shape(steps, m)), call.lent)
    if q[unsafe_offset=_I_FULL] != 0:
        made.counts("iterations", ran[1], call.one())
        made.counts("status", ran[0], call.one())
    made.mint(told, result)


def traj_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                     sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.control.trajectory.v1" (module note)."""
    try:
        if na != TRAJ_FN_ADDRESSES or np != TRAJ_FN_INTS or nf != TRAJ_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn control entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == TRAJ_FN_ILQR or operation == TRAJ_FN_STEP:
            _ilqr(a, q, f, operation == TRAJ_FN_STEP, result)
        elif operation == TRAJ_FN_ILQR_VJP:
            _ilqr_vjp(a, q, f, result)
        elif operation == TRAJ_FN_SIMULATE or operation == TRAJ_FN_SIMULATE_VJP:
            _simulate(a, q, f, operation == TRAJ_FN_SIMULATE_VJP, result)
        else:
            raise Error("RuntimeError: mojolearn control entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
