# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""mojolearn.dae behind the C interface: the table "mojolearn.dae.functions.v1" (core/schema/functions/dae.json).

  1 solve_dae                            F(t, y, y') = 0, or mass(t, y) y' = f(t, y), from t0 to tf
  2 solve_dae_vjp                        the gradient, in y0, yp0 and args, of a number whose gradient in its y is given
  3 consistent_initial_conditions        the pair (y0, y'0) a solve begins from
  4 consistent_initial_conditions_vjp    the gradient through it

fun, mass and events are UserObjectives over saved mojolearn.ops programs, admitted as solve_ivp's are
(optimize/stepper_call.mojo); no Python function is called. The four take programs that call functions of the library
(dae/system.mojo's note, ASKS). The run and the answer are solve_ivp's (optimize/stepper_answer.mojo) over
dae/table.mojo's operation.

THE REQUEST (DAE_FN_ADDRESSES, _INTS, _FLOATS):
  addresses 0 y0, 1 t_span (float64), 2 t_eval (float64), 3 args, 4 terminal, 5 direction (float64 twice; or 5 the gradient given in
            y'0), 6 yp0, 7 the gradient given in y or y0 (of solve_dae event_times, float64); 8 rtol, 9 atol, 10 mass, arrays (float64)
  ints      k array k's rank, 8 + 8 k .. its extents (k to 7); 72 to 76 the dtype words of y0, args, yp0, arrays 7 and 5 (of solve_dae 76 is reset's handle); 77 fun's
            handle, 78 events'; 79 the method; 80, 81 rtol's and atol's form, 82, 83 their lengths; 84 mass's form (DAE_NO_MASS, _PROGRAM,
            _MATRIX), 85 its handle, 86, 87 the matrix's length and columns; 88 first_step given; 89 dense_output
  floats    0 first_step, 1 max_step, 2 rtol, 3 atol, 4 t0

A start is made consistent before anything is integrated, on this library's device. Python-free; no state; each function of this
file once per call."""
from checks.numerics import _nd_inf
from core.device_lent import LentAnswers
from core.device_write import on_device
from core.fn_f5_shared import (
    F5FloatPtr, F5IntPtr, f5_addr, f5_count, f5_field, f5_floats, f5_ints, f5_mint, f5_shape_text, f5_singles,
)
from core.member_dtypes import MEMBER_F32
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST
from core.native_descriptor_abi import NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from core.result_array import result_notices_append
from core.result_store import ResultArray
from dae.call import DAE_ANSWERS, DAE_HOME, DaePull, DaeStart
from dae.pull_body import dae_back_saved_words
from dae.start_body import DAE_INDEX, DAE_START_OK, dae_start_room
from dae.stepper import dae_kept_words
from dae.system import (
    DAE_ASK_MASS, DAE_ASK_WHOLE, DAE_MASS_MATRIX, DAE_MASS_PROGRAM, DAE_NO_MASS, dae_ask_point, dae_ask_slope_at, dae_scratch_head,
)
from dae.table import DAE_KEEPS, DAE_WORK, dae_pulls, dae_starts, dae_table_v1, dae_turns
from optimize.asked_programs import GivenProgram
from optimize.asked_step_cells import STEP_ASK_EVENTS, STEP_ASK_FUN, step_scratch_words
from optimize.asked_stepper import AskedSteps
from optimize.fn_shared import opt_shape
from optimize.hybrid_call import resets_given, resets_laid, resets_scheduled
from optimize.hybrid_words import ResetsGiven
from optimize.ivp_body import ivp_record_words, ivp_saved_words
from optimize.ivp_lent import IvpHeld
from optimize.program_work import program_work
from optimize.stepper_answer import (
    IvpPlan, STEPPER_ROOM, STEPPER_STEPS, stepper_answer, stepper_finite, stepper_first_step, stepper_one_rtol,
    stepper_operation, stepper_rtol_floor, stepper_span, stepper_tiny,
)
from optimize.stepper_call import (
    StepperClock, stepper_attribute, stepper_checked, stepper_limits, stepper_times, stepper_tolerance, stepper_wrong,
)
from optimize.words import (
    IN_STATE, IN_STEPS, IVP_FINISHED, IVP_FULL, IV_ARGS, IV_ASKS, IV_ASK_HEAD, IV_ASK_POINT, IV_ASK_ROOM, IV_COUNT, IV_DENSE, IV_EVENTS, IV_EVENT_SLOTS, IV_FUN, IV_FUN_SLOTS, IV_JAC,
    IV_JAC_FORM, IV_JAC_SLOTS, IV_LEN, IV_LIMITS, IV_METHOD, IV_N, IV_NARGS, IV_NE, IV_NT, IV_PAIR, IV_PB, IV_RECORD, IV_RESUME,
    IV_ROOM, IV_SIGNS, IV_STEPS, IV_TIMES, opt_range,
)
from pkpd.codes import PK_METHOD_BDF
from usermodel.lower import um_plan_header
from usermodel.words import UH_NIN, UH_OUTN, UH_SLOTS, uh_in_size

comptime DAE_FN_ABI = "mojolearn.dae.functions.v1"
comptime DAE_FN_SOLVE = 1
comptime DAE_FN_SOLVE_VJP = 2
comptime DAE_FN_START = 3
comptime DAE_FN_START_VJP = 4
comptime DAE_FN_OPERATION_COUNT = 5  # one past the highest code
comptime DAE_FN_OPERATIONS = "1 solve_dae -;2 solve_dae_vjp -;3 consistent_initial_conditions -;4 consistent_initial_conditions_vjp -"
comptime DAE_FN_ADDRESSES = 11
comptime DAE_FN_INTS = 90
comptime DAE_FN_FLOATS = 5

comptime _A_Y0 = 0
comptime _A_SPAN = 1
comptime _A_EVAL = 2
comptime _A_ARGS = 3
comptime _A_TERMINAL = 4
comptime _A_DIRECTION = 5
comptime _A_GIVEN_YP = 5
comptime _A_YP0 = 6
comptime _A_GIVEN = 7
comptime _A_EVENT_TIMES = 7  # lane S5a: of a solve, which is given no gradient: event_times (float64, on the host), and reset's UserObjective where
comptime _I_RESET = 76       # a gradient's request has the dtype word of its array 5
comptime _A_RTOL = 8
comptime _A_ATOL = 9
comptime _A_MASS = 10
comptime _I_Y0 = 72
comptime _I_ARGS = 73
comptime _I_YP0 = 74
comptime _I_GIVEN = 75
comptime _I_GIVEN_YP = 76
comptime _I_FUN = 77
comptime _I_EVENTS = 78
comptime _I_METHOD = 79
comptime _I_RTOL = 80
comptime _I_ATOL = 81
comptime _I_RTOL_COUNT = 82
comptime _I_ATOL_COUNT = 83
comptime _I_MASS = 84
comptime _I_MASS_HANDLE = 85
comptime _I_MASS_COUNT = 86
comptime _I_MASS_COLS = 87
comptime _I_FIRST_GIVEN = 88
comptime _I_DENSE = 89
comptime _F_FIRST = 0
comptime _F_MAX = 1
comptime _F_RTOL = 2
comptime _F_ATOL = 3
comptime _F_T0 = 4

#: The steps a solve is counted as for the host's tasks: its own number is not known before it ends.
comptime _EXPECTED_STEPS = 100
comptime _MOST_WORK = 1073741824


def _same(a: List[Int], b: List[Int]) -> Bool:
    if len(a) != len(b):
        return False
    for k in range(len(a)):  # small-loop(the axes)
        if a[k] != b[k]:
            return False
    return True


struct _Admitted(Movable):
    """A call read and laid out, and the operations of its parts for a state (the host's task counts)."""

    var plan: IvpPlan
    var forward: Int
    var backward: Int
    var start: Int
    var lent: Bool

    def __init__(out self, var plan: IvpPlan, forward: Int, backward: Int, start: Int, lent: Bool):
        self.plan = plan^
        self.forward = forward
        self.backward = backward
        self.start = start
        self.lent = lent


def _program(mut asked: AskedSteps, kind: Int, mut given: GivenProgram, name: String, n: Int, nargs: Int, where: String,
             slopes: Bool = False) raises -> List[Float32]:
    """A program of the call as the kernels run it (`stepper_checked`), or, where the call's programs are replayed, the header that
    stands in its place. `slopes`: it takes yp, n words, before args. Once a program."""
    if asked.on:
        return asked.admit(kind, given.handle, name, n, nargs, "args", slopes)
    return stepper_checked(given.take(where, stepper_wrong(name)), name, n, n + nargs if slopes else nargs, where, False,
                           "yp with args" if slopes else "args")


def _admit(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, where: String, clock: StepperClock, method: Int, times: List[Float32],
           stepwise: Bool, turns: Bool, mut notices: List[String], resets: ResetsGiven) raises -> _Admitted:
    """What the four functions share: the starts, the tolerances, the programs, the mass matrix; and a solve's steps, events and resets, which
    a call without them leaves at their defaults. `turns`: the call is a gradient."""
    var shape = opt_shape(q, _A_Y0)
    if len(shape) != 1 and len(shape) != 2:
        raise Error("ValueError: " + where + ": y0 must be one state, (n,), or a batch of them, (B, n), got shape " + f5_shape_text(shape))
    var is_batch = len(shape) == 2
    var B = shape[0] if is_batch else 1
    var n = shape[len(shape) - 1]
    if B < 1 or n < 1:
        raise Error("ValueError: " + where + ": y0 is empty")
    var y0_there = on_device(q[unsafe_offset=_I_Y0])
    if not stepper_finite(a[unsafe_offset=_A_Y0], B * n, y0_there):
        raise Error("ValueError: All components of the initial state `y0` must be finite.")
    var yp0_there = False
    if a[unsafe_offset=_A_YP0] != 0:
        var slopes = opt_shape(q, _A_YP0)
        if not _same(slopes, shape):
            raise Error("ValueError: " + where + ": yp0 has the shape of y0, " + f5_shape_text(shape) + ", got " + f5_shape_text(slopes))
        yp0_there = on_device(q[unsafe_offset=_I_YP0])
        if not stepper_finite(a[unsafe_offset=_A_YP0], B * n, yp0_there):
            raise Error("ValueError: All components of the initial slope `yp0` must be finite.")
    var max_step = f[unsafe_offset=_F_MAX] if q[unsafe_offset=_I_METHOD] != 0 else Float64(1)  # (a start alone takes no step)
    if not (max_step > Float64(0)):
        raise Error("ValueError: `max_step` must be positive.")
    var tol = List[Float32](capacity=2 * n)
    stepper_tolerance(a[unsafe_offset=_A_RTOL], q[unsafe_offset=_I_RTOL], q[unsafe_offset=_I_RTOL_COUNT], f[unsafe_offset=_F_RTOL], n,
                      "ValueError: " + where + ": rtol must be a number or hold one for each of the " + String(n) + " components of y0", tol)
    stepper_rtol_floor(tol, n, notices)
    stepper_one_rtol(tol, n, String("BDF") if method == PK_METHOD_BDF else String("Radau"), where)
    stepper_tolerance(a[unsafe_offset=_A_ATOL], q[unsafe_offset=_I_ATOL], q[unsafe_offset=_I_ATOL_COUNT], f[unsafe_offset=_F_ATOL], n,
                      "ValueError: `atol` has wrong shape.", tol)
    for i in range(n, 2 * n):  # admission: atol
        if not (tol[i] >= Float32(0)):
            raise Error("ValueError: `atol` must be positive.")
    var first_step = stepper_first_step(q[unsafe_offset=_I_FIRST_GIVEN] != 0, f[unsafe_offset=_F_FIRST], clock)
    if q[unsafe_offset=_I_FUN] == 0:
        raise Error("TypeError: " + where + ": no function: give fun, a mojolearn.optimize.UserObjective over a saved mojolearn.ops program "
                    + "of t, y and yp that answers F(t, y, yp), or with mass one of t and y that answers mass times dy/dt")
    # the programs, after everything a call can be refused for without them
    var nargs = f5_count(opt_shape(q, _A_ARGS)) if a[unsafe_offset=_A_ARGS] != 0 else 0
    var form = q[unsafe_offset=_I_MASS]
    var implicit = form == DAE_NO_MASS
    var asked = AskedSteps()
    # once a call. Where one of the call's programs calls functions of the library, each of them is replayed (dae/system.mojo's
    # note, ASKS), given args there. Each program is looked up here, once, and its plan taken below
    var own_fun = GivenProgram(q[unsafe_offset=_I_FUN])
    var own_mass = GivenProgram(q[unsafe_offset=_I_MASS_HANDLE] if form == DAE_MASS_PROGRAM else 0)
    var own_events = GivenProgram(q[unsafe_offset=_I_EVENTS])
    var args_lent = nargs > 0 and on_device(q[unsafe_offset=_I_ARGS])
    if own_fun.asks() or own_mass.asks() or own_events.asks():
        asked.on = True
        asked.where = where.copy()
        # (lane w1265: every point of a gradient holds args, from the call's floats)
        if args_lent and not turns:
            asked.args_there = a[unsafe_offset=_A_ARGS]
        elif nargs > 0 and not turns:
            asked.args.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=_A_ARGS]), length=nargs))
    var fun = _program(asked, STEP_ASK_FUN, own_fun, "fun", n, nargs, where, implicit)
    if implicit and not asked.on and (um_plan_header(fun, UH_NIN) < 3 or um_plan_header(fun, uh_in_size(2)) != n):
        raise Error("ValueError: " + where + ": without mass the program of fun takes yp, " + String(n)
                    + " values, as its third input, after t and y and before args")
    if um_plan_header(fun, UH_OUTN) != n:
        raise Error("ValueError: " + where + ": the program of fun answers " + String(um_plan_header(fun, UH_OUTN)) + " values; there is one "
                    + "equation for each of the " + String(n) + " components of y0")
    var mass = List[Float32]()  # the program's plan, or the matrix's words, a row an equation
    var mass_slots = 0
    var evaluation = program_work(fun)
    if form == DAE_MASS_PROGRAM:
        mass = _program(asked, DAE_ASK_MASS, own_mass, "mass", n, nargs, where)
        if um_plan_header(mass, UH_OUTN) != n * n:
            raise Error("ValueError: " + where + ": the program of mass answers " + String(um_plan_header(mass, UH_OUTN))
                        + " values; the mass matrix of " + String(n) + " components has " + String(n * n) + ", a row an equation")
        mass_slots = um_plan_header(mass, UH_SLOTS)
        evaluation += program_work(mass)
    elif form == DAE_MASS_MATRIX:
        if q[unsafe_offset=_I_MASS_COLS] != n or q[unsafe_offset=_I_MASS_COUNT] != n * n:
            raise Error("ValueError: " + where + ": mass must be a (" + String(n) + ", " + String(n) + ") matrix, a row an equation, or a "
                        + "program that answers one, got " + String(q[unsafe_offset=_I_MASS_COUNT]) + " numbers")
        var numbers = f5_floats(a[unsafe_offset=_A_MASS])
        for k in range(n * n):  # admission: the matrix
            mass.append(Float32(numbers[unsafe_offset=k]))
            if not (abs(mass[k]) < _nd_inf()):
                raise Error("ValueError: " + where + ": mass must hold finite float32 numbers")
    var events = List[Float32]()
    var ne = 0
    if q[unsafe_offset=_I_EVENTS] != 0:
        events = _program(asked, STEP_ASK_EVENTS, own_events, "events", n, nargs, where)
        ne = um_plan_header(events, UH_OUTN)
    var limits = List[Float32]()
    var signs = List[Float64]()
    if ne > 0:
        var terminal_shape = opt_shape(q, _A_TERMINAL) if a[unsafe_offset=_A_TERMINAL] != 0 else List[Int]()
        var direction_shape = opt_shape(q, _A_DIRECTION) if a[unsafe_offset=_A_DIRECTION] != 0 else List[Int]()
        limits = stepper_limits(stepper_attribute(a[unsafe_offset=_A_TERMINAL], terminal_shape, ne, "terminal", where))
        signs = stepper_attribute(a[unsafe_offset=_A_DIRECTION], direction_shape, ne, "direction", where)
    var gates = ne  # lane S5a: the events of the program; the scheduled times are one more
    if resets.on:
        resets_scheduled(resets, asked.on, where, ne, signs, limits)
    # the call's floats: IC_*, then the parts the ints place
    var p = List[Int](length=IV_LEN, fill=0)
    var c = List[Float32]()
    c.append(Float32(clock.t0))
    c.append(Float32(1) if clock.tf >= clock.t0 else Float32(-1))
    c.append(clock.span)
    c.append(tol[0])
    c.append(max(Float32(max_step), stepper_tiny[DType.float32]()))
    c.append(first_step)
    p[IV_PB] = len(c)
    c.extend(tol^)
    # the scratch: M and two words, then each program's values and as many tangents or adjoints (dae/system.mojo)
    p[IV_FUN] = len(c)
    p[IV_FUN_SLOTS] = 2 * (um_plan_header(fun, UH_SLOTS) + mass_slots)
    p[IV_JAC_SLOTS] = dae_scratch_head(n)
    c.extend(fun^)
    p[IV_JAC_FORM] = form
    p[IV_JAC] = len(c)
    c.extend(mass^)
    p[IV_EVENTS] = len(c)
    if gates > 0:
        p[IV_EVENT_SLOTS] = um_plan_header(events, UH_SLOTS)
    c.extend(events^)
    p[IV_ARGS] = len(c)
    p[IV_NARGS] = nargs
    var args_there = a[unsafe_offset=_A_ARGS] if args_lent else 0
    if nargs > 0 and args_there == 0:
        c.extend(Span(unsafe_ptr=f5_singles(a[unsafe_offset=_A_ARGS]), length=nargs))
    elif nargs > 0 and asked.on and turns:
        asked.lay_args(c, args_there, nargs)  # (the asks' points hold args: copied there where the block lies)
    p[IV_TIMES] = len(c)
    c.extend(times.copy())
    p[IV_SIGNS] = len(c)
    for e in range(ne):  # small-loop(the events)
        c.append(Float32(signs[e]))
    p[IV_LIMITS] = len(c)
    c.extend(limits^)
    p[IV_N] = n
    p[IV_NT] = len(times)
    p[IV_NE] = ne
    p[IV_METHOD] = method
    p[IV_RECORD] = 1 if stepwise else 0
    p[IV_STEPS] = STEPPER_STEPS
    p[IV_ROOM] = (STEPPER_STEPS if B == 1 else STEPPER_ROOM) + ne
    p[IV_PAIR] = 1
    if resets.on:
        resets_laid(resets, resets.program, p, c, clock, n, nargs, gates, dae_start_room(n, p[IV_FUN_SLOTS]), where)
    # one state's operations. A step: about three Newton iterations and, every fourth, the matrices (a tangent sweep a column) and their
    # inverse, 16 n^3; Radau's iteration has three evaluations, and its two matrices the orders n and 2 n
    var columns = 2 * n if implicit else n
    var matrices = columns * evaluation + 16 * n * n * n * (1 if method == PK_METHOD_BDF else 9)
    var iteration = (evaluation + 8 * n * n) * (1 if method == PK_METHOD_BDF else 5)
    var forward = min(_EXPECTED_STEPS * (3 * iteration + matrices // 4), _MOST_WORK)
    var stages = 1 if method == PK_METHOD_BDF else 3
    var backward = min(_EXPECTED_STEPS * (stages * (columns + 4) * evaluation + 6 * stages * stages * stages * n * n * n), _MOST_WORK)
    var start = min(3 * (columns * evaluation + 48 * n * n * n), _MOST_WORK)
    p[DAE_WORK] = forward
    if asked.on:
        # the scratch of every program is the asking one, with the kept step, M in it; the tapes' place is set a round
        asked.sloped = STEP_ASK_FUN
        if form == DAE_MASS_PROGRAM:
            asked.turned = DAE_ASK_MASS
            asked.turns = n
            asked.turned_at = dae_ask_slope_at(n, nargs if turns else 0)
            asked.turned_step = -n
        var head = dae_scratch_head(n)
        var kept = ivp_saved_words(method, n, ne) + head
        if turns:  # lane w1265: the backward pass asks pulls, whose points hold args too (dae/system.mojo's note, THE GRADIENT)
            asked.whole_points(STEP_ASK_FUN, nargs)
            if form == DAE_MASS_PROGRAM:
                asked.whole_points(DAE_ASK_MASS, nargs)
            p[DAE_ASK_WHOLE] = 1
            kept = max(kept, dae_back_saved_words(n, nargs))
        p[IV_ASKS] = len(c)
        p[IV_ASK_POINT] = dae_ask_point(n, form, turns, nargs)
        p[IV_ASK_HEAD] = head
        p[IV_ASK_ROOM] = asked.room()
        p[IV_FUN_SLOTS] = head + step_scratch_words(p[IV_ASK_POINT], p[IV_ASK_ROOM], kept)
        p[IV_JAC_SLOTS] = 1
        p[DAE_WORK] = min(4 * p[IV_FUN_SLOTS] + matrices, _MOST_WORK)  # (a run: one step, its state kept and put back)
        var replayed = IvpPlan(p^, c^, clock, B, is_batch, y0_there, 0, False)
        swap(replayed.asked, asked)
        replayed.lay()
        return _Admitted(replayed^, forward, backward, start, y0_there or yp0_there or args_there != 0)
    var plan = IvpPlan(p^, c^, clock, B, is_batch, y0_there, args_there, False)
    plan.lay()
    return _Admitted(plan^, forward, backward, start, y0_there or yp0_there or args_there != 0)


def _started(status: List[Int32], where: String) raises:
    """The refusal of a start that no consistent pair was found for."""
    for b in range(len(status)):  # driver-loop: over the states' status words
        if Int(status[b]) == DAE_START_OK:
            continue
        var which = String("") if len(status) == 1 else " (state " + String(b) + " of y0)"
        if Int(status[b]) == DAE_INDEX:
            raise Error("ValueError: " + where + ": the system's index is above 1 at the start, as far as its matrices there show, or its algebraic "
                        + "equations are singular there" + which + ": they do not fix the algebraic components of y. Differentiate the algebraic "
                        + "equations in t until they contain those components, and give that system")
        raise Error("ValueError: " + where + ": no y0 and yp0 that satisfy the equations were found near the ones given" + which
                    + ": give a start closer to a solution of the algebraic equations")


def _start_of(a: F5IntPtr, q: F5IntPtr) -> DaeStart:
    return DaeStart(a[unsafe_offset=_A_Y0], on_device(q[unsafe_offset=_I_Y0]), a[unsafe_offset=_A_YP0],
                    a[unsafe_offset=_A_YP0] != 0 and on_device(q[unsafe_offset=_I_YP0]))


struct _Pairs(Movable):
    """The consistent starts of a call: a CPU library's in `home`, a GPU library's in rooms of the call's own device words."""

    var home: List[Float32]
    var pair: Int
    var first: Int

    def __init__(out self, a: F5IntPtr, q: F5IntPtr, mut admitted: _Admitted, mut rooms: LentAnswers, where: String) raises:
        var words = admitted.plan.B * admitted.plan.n
        self.home = List[Float32](unsafe_uninit_length=4 * words if MEMBER_ROUTE_COLUMN_HOST else 1)
        self.pair = Int(self.home.unsafe_ptr())
        self.first = self.pair + 8 * words
        var call = _start_of(a, q)
        comptime if MEMBER_ROUTE_COLUMN_HOST:
            call.slope = self.pair + 12 * words
        else:
            self.pair = rooms.room(2 * words)
            self.first = rooms.room(words)
            admitted.plan.lend(0, 0)
        call.pair = self.pair
        call.first = self.first
        _started(dae_starts(admitted.plan.p, admitted.plan.c, call, admitted.plan.B, admitted.start, admitted.plan.asked), where)
        # from here on the integration begins from the pairs, which lie where this library made them
        admitted.plan.y0_there = not MEMBER_ROUTE_COLUMN_HOST


def _solve_times(a: F5IntPtr, q: F5IntPtr, clock: StepperClock) raises -> List[Float32]:
    if a[unsafe_offset=_A_EVAL] == 0:
        return List[Float32]()
    return stepper_times(f5_floats(a[unsafe_offset=_A_EVAL]), opt_shape(q, _A_EVAL), clock.t0, clock.tf)


def _noted(mut fields: List[ResultArray], notices: List[String]) raises:
    if len(notices) > 0:
        result_notices_append(fields, notices, List[Int](length=len(notices), fill=MEMBER_NOTICE_CATEGORY_USER))


def _solve(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    var where = String("mojolearn.dae.solve_dae")
    if a[unsafe_offset=_A_Y0] == 0 or a[unsafe_offset=_A_SPAN] == 0:
        raise Error("TypeError: " + where + ": t_span and y0 are required")
    var clock = stepper_span(a[unsafe_offset=_A_SPAN], opt_shape(q, _A_SPAN), where)
    var times = _solve_times(a, q, clock)
    if q[unsafe_offset=_I_EVENTS] == 0 and (a[unsafe_offset=_A_TERMINAL] != 0 or a[unsafe_offset=_A_DIRECTION] != 0):
        raise Error("ValueError: " + where + ": terminal and direction describe events, and none are given")
    var resets = ResetsGiven()
    var scheduled = opt_shape(q, _A_EVENT_TIMES) if a[unsafe_offset=_A_EVENT_TIMES] != 0 else List[Int]()
    if a[unsafe_offset=_A_EVENT_TIMES] != 0 and (len(scheduled) != 1 or scheduled[0] < 1):
        raise Error("ValueError: " + where + ": event_times must be a 1-dimensional array of one time or more, got shape " + f5_shape_text(scheduled))
    resets_given(q[unsafe_offset=_I_RESET], a[unsafe_offset=_A_EVENT_TIMES], f5_count(scheduled), where, resets)
    var dense = q[unsafe_offset=_I_DENSE] != 0
    if dense and len(opt_shape(q, _A_Y0)) != 1:
        raise Error("ValueError: " + where + ": dense_output takes one initial state, y0 of shape (n,)")
    var notices = List[String]()
    var admitted = _admit(a, q, f, where, clock, q[unsafe_offset=_I_METHOD], times, a[unsafe_offset=_A_EVAL] == 0, False, notices, resets)
    var held = IvpHeld(admitted.lent)
    var pairs = _Pairs(a, q, admitted, held.made, where)
    var fields = stepper_answer(admitted.plan, pairs.first, pairs.pair, a[unsafe_offset=_A_EVAL], dae_table_v1, dense, False, held)
    _ = len(pairs.home)  # (read through its address by the integration)
    _noted(fields, notices)
    f5_mint(fields^, result)


def _gradients(admitted: _Admitted, y0_shape: List[Int], lent: Bool, mut there: LentAnswers, mut fields: List[ResultArray]) raises -> List[Int]:
    """The three answers of a gradient, grad_y0, grad_yp0 and, with args, grad_args (a row a state of a batch): their addresses."""
    var count = f5_count(y0_shape)
    var k = admitted.plan.p[IV_NARGS]
    var args_shape = List[Int]()
    if admitted.plan.is_batch:
        args_shape.append(admitted.plan.B)
    args_shape.append(k)
    var at: List[Int] = [0, 0, 0]
    if lent:
        at[0] = there.make(String("grad_y0"), MEMBER_F32, y0_shape, 4 * count, 0)
        at[1] = there.make(String("grad_yp0"), MEMBER_F32, y0_shape, 4 * count, 0)
        if k > 0:
            at[2] = there.make(String("grad_args"), MEMBER_F32, args_shape, 4 * admitted.plan.B * k, 0)
        return at^
    fields.append(f5_field("grad_y0", MEMBER_F32, y0_shape, False))
    fields.append(f5_field("grad_yp0", MEMBER_F32, y0_shape, False))
    if k > 0:
        fields.append(f5_field("grad_args", MEMBER_F32, args_shape, False))
    for g in range(len(fields)):  # small-loop(the two or three answers)
        at[g] = f5_addr(fields[g])
    return at^


def _solve_vjp(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int) raises:
    """solve_dae_vjp: the solve again with its steps kept, a range of states at a time, then each range backward."""
    var where = String("mojolearn.dae.solve_dae_vjp")
    if a[unsafe_offset=_A_Y0] == 0 or a[unsafe_offset=_A_SPAN] == 0 or a[unsafe_offset=_A_GIVEN] == 0:
        raise Error("TypeError: " + where + ": t_span, y0 and grad_y are required")
    var clock = stepper_span(a[unsafe_offset=_A_SPAN], opt_shape(q, _A_SPAN), where)
    var times = _solve_times(a, q, clock)
    var stepwise = a[unsafe_offset=_A_EVAL] == 0
    var y0_shape = opt_shape(q, _A_Y0)
    if stepwise and len(y0_shape) != 1:
        raise Error("ValueError: " + where + ": a batch of states needs t_eval, the times grad_y is given at")
    var notices = List[String]()
    var admitted = _admit(a, q, f, where, clock, q[unsafe_offset=_I_METHOD], times, True, True, notices, ResetsGiven())
    var shape = opt_shape(q, _A_GIVEN)
    var wanted = y0_shape.copy()
    wanted.append(len(times) if not stepwise else (shape[len(shape) - 1] if len(shape) > 0 else 0))
    if not _same(shape, wanted) or wanted[len(wanted) - 1] < 1:
        raise Error("ValueError: " + where + ": grad_y has the shape of solve_dae's y, " + ("a row a component and a column a step" if stepwise
                    else f5_shape_text(wanted)) + ", got " + f5_shape_text(shape))
    var m = wanted[len(wanted) - 1]
    var B = admitted.plan.B
    var n = admitted.plan.n
    var given_there = on_device(q[unsafe_offset=_I_GIVEN])
    var rooms = LentAnswers(False)
    var pairs = _Pairs(a, q, admitted, rooms, where)
    var fields = List[ResultArray]()
    var lent = admitted.lent or given_there
    var there = LentAnswers(lent)
    var at = _gradients(admitted, y0_shape, lent, there, fields)
    # the forward pass answers nothing: its record is the steps as they were
    var kept = dae_kept_words(admitted.plan.p[IV_METHOD], n)
    admitted.plan.p[IV_NT] = 0
    admitted.plan.p[IV_ROOM] = 0
    admitted.plan.p[IV_DENSE] = kept
    admitted.plan.p[DAE_KEEPS] = 1
    var row = ivp_record_words(n, 0, True, admitted.plan.p[IV_STEPS], 0, kept)
    var ints = admitted.plan.ints
    var words = admitted.plan.words
    var most = opt_range(words + ints + row, B)
    var iw = List[Int32](length=most * ints, fill=Int32(0))
    var ws = List[Float32](unsafe_uninit_length=most * words if MEMBER_ROUTE_COLUMN_HOST else 1)
    var pull = DaePull(_start_of(a, q), pairs.pair, a[unsafe_offset=_A_GIVEN], given_there, at[0], at[1], at[2], lent)
    var stopped = 0
    var first = 0
    while first < B:  # driver-loop: over the ranges of a batch (one unless it is huge)
        var count = min(most, B - first)
        var held = IvpHeld(False)  # this range's device words
        var ws_at = Int(ws.unsafe_ptr())
        comptime if not MEMBER_ROUTE_COLUMN_HOST:
            held.open(count * words, count * ints, 1)
            ws_at = held.ws
            admitted.plan.lend(1 << 3 | 1 << 4, held.iw)
        var home = List[List[Float32]]()  # a CPU library's chunks
        pull.first = first
        pull.count = count
        pull.chunks = List[Int]()
        pull.counts = List[List[Int32]]()
        pull.whole = List[Int32](length=count, fill=Int32(0))
        admitted.plan.p[IV_COUNT] = count
        admitted.plan.p[IV_RESUME] = 0
        var more = True
        while more:  # driver-loop: over the chunks of at most IV_STEPS steps a state
            var rows_at = 0
            comptime if MEMBER_ROUTE_COLUMN_HOST:
                home.append(List[Float32](unsafe_uninit_length=count * row))
                rows_at = Int(home[len(home) - 1].unsafe_ptr())
            else:
                rows_at = held.made.room(count * row)
            stepper_operation(dae_table_v1,  # (one test a chunk: the operation, or its rounds where the programs call the library)
                [pairs.pair + 8 * first * n, Int(admitted.plan.c.unsafe_ptr()), held.states, rows_at, ws_at, Int(iw.unsafe_ptr())],
                admitted.plan)
            var steps = List[Int32](capacity=count)
            more = False
            for t in range(count):  # driver-loop: over the states' status words
                steps.append(iw[t * ints + IN_STEPS])
                more = more or Int(iw[t * ints + IN_STATE]) == IVP_FULL
            pull.chunks.append(rows_at)
            pull.counts.append(steps^)
            admitted.plan.p[IV_RESUME] = 1
        for t in range(count):  # driver-loop: over the states' status words
            if Int(iw[t * ints + IN_STATE]) == IVP_FINISHED:
                pull.whole[t] = Int32(1)
            else:
                stopped += 1
        if stepwise:
            var taken = 1
            for which in range(len(pull.counts)):  # driver-loop: over the chunks
                taken += Int(pull.counts[which][0])
            if taken != m:
                raise Error("ValueError: " + where + ": grad_y has " + String(m) + " columns; without t_eval the solve answers its start and the "
                            + "end of each of its steps, " + String(taken) + " times")
        var backward = admitted.plan.p.copy()
        backward[IV_NT] = m
        backward[IV_RECORD] = 1 if stepwise else 0
        dae_pulls(backward, admitted.plan.c, pull, B, admitted.backward, admitted.plan.asked)
        _ = len(home)  # (read through their addresses until here)
        _ = held^
        first += count
    _ = len(ws)
    _ = len(iw)
    _ = len(pairs.home)
    if stopped > 0:
        notices.append(where + ": " + String(stopped) + " states did not reach the end of t_span: their gradients are NaN")
    there.give_into(fields)
    _noted(fields, notices)
    f5_mint(fields^, result)
    _ = rooms^


def _start(a: F5IntPtr, q: F5IntPtr, f: F5FloatPtr, result: Int, turns: Bool) raises:
    """consistent_initial_conditions and, `turns`, its gradient."""
    var where = String("mojolearn.dae.consistent_initial_conditions") + ("_vjp" if turns else "")
    if a[unsafe_offset=_A_Y0] == 0:
        raise Error("TypeError: " + where + ": y0 is required")
    if turns and (a[unsafe_offset=_A_GIVEN] == 0 or a[unsafe_offset=_A_GIVEN_YP] == 0):
        raise Error("TypeError: " + where + ": grad_y and grad_yp are required")
    var t0 = f[unsafe_offset=_F_T0]
    if not (abs(Float32(t0)) < _nd_inf()):
        raise Error("ValueError: " + where + ": t0 must be a finite float32 number")
    var notices = List[String]()
    var admitted = _admit(a, q, f, where, StepperClock(t0, t0), PK_METHOD_BDF, List[Float32](), False, turns, notices, ResetsGiven())
    var shape = opt_shape(q, _A_Y0)
    var call = _start_of(a, q)
    var lent = admitted.lent
    if turns:
        var given = opt_shape(q, _A_GIVEN)
        var given_yp = opt_shape(q, _A_GIVEN_YP)
        if not _same(given, shape) or not _same(given_yp, shape):
            raise Error("ValueError: " + where + ": grad_y and grad_yp have the shape of y0, " + f5_shape_text(shape) + ", got "
                        + f5_shape_text(given) + " and " + f5_shape_text(given_yp))
        call.given_y = a[unsafe_offset=_A_GIVEN]
        call.given_y_there = on_device(q[unsafe_offset=_I_GIVEN])
        call.given_yp = a[unsafe_offset=_A_GIVEN_YP]
        call.given_yp_there = on_device(q[unsafe_offset=_I_GIVEN_YP])
        lent = lent or call.given_y_there or call.given_yp_there
    call.end = DAE_ANSWERS if lent else DAE_HOME
    var fields = List[ResultArray]()
    var there = LentAnswers(lent)
    comptime if not MEMBER_ROUTE_COLUMN_HOST:
        admitted.plan.lend(0, 0)
    if turns:
        var at = _gradients(admitted, shape, lent, there, fields)
        call.first = at[0]
        call.slope = at[1]
        call.args_bar = at[2]
        _started(dae_turns(admitted.plan.p, admitted.plan.c, call, admitted.plan.B, 2 * admitted.start, admitted.plan.asked), where)
    else:
        if lent:
            call.first = there.make(String("y"), MEMBER_F32, shape, 4 * f5_count(shape), 0)
            call.slope = there.make(String("yp"), MEMBER_F32, shape, 4 * f5_count(shape), 0)
        else:
            fields.append(f5_field("y", MEMBER_F32, shape, False))
            fields.append(f5_field("yp", MEMBER_F32, shape, False))
            call.first = f5_addr(fields[0])
            call.slope = f5_addr(fields[1])
        _started(dae_starts(admitted.plan.p, admitted.plan.c, call, admitted.plan.B, admitted.start, admitted.plan.asked), where)
    there.give_into(fields)
    _noted(fields, notices)
    f5_mint(fields^, result)


def dae_fn_entry_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int, result: Int, context: Int,
                    sink: NativeDescriptorError) abi("C") -> Int:
    """The entry of "mojolearn.dae.functions.v1" (module note)."""
    try:
        if na != DAE_FN_ADDRESSES or np != DAE_FN_INTS or nf != DAE_FN_FLOATS or not aa or not pp or not ff or not result:
            raise Error("RuntimeError: mojolearn dae entry: the request layout differs")
        var a = f5_ints(aa)
        var q = f5_ints(pp)
        var f = f5_floats(ff)
        if operation == DAE_FN_SOLVE:
            _solve(a, q, f, result)
        elif operation == DAE_FN_SOLVE_VJP:
            _solve_vjp(a, q, f, result)
        elif operation == DAE_FN_START:
            _start(a, q, f, result, False)
        elif operation == DAE_FN_START_VJP:
            _start(a, q, f, result, True)
        else:
            raise Error("RuntimeError: mojolearn dae entry: unknown operation " + String(operation))
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1
